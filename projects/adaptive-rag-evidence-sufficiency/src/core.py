"""Shared components adapted from the four Adaptive RAG notebooks."""
from __future__ import annotations
import hashlib
import json
import random
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any

BASELINE_PROMPT = '''You must answer the original question using ONLY the retrieved evidence below.
Do not rely on outside knowledge.

Original question:
{question}

Retrieved evidence so far:
{evidence}

If the evidence is enough to answer, output:
ACTION: ANSWER
ANSWER: <short answer>

If more evidence is needed, output:
ACTION: SEARCH
QUERY: <one focused search query for the missing fact>

Output only those fields.'''
SUFFICIENCY_PROMPT = '''You must answer the original question using ONLY the retrieved evidence below.
Do not rely on outside knowledge.

Original question:
{question}

Retrieved evidence so far:
{evidence}

FIRST decide explicitly whether the evidence is sufficient.

If sufficient, output:
SUFFICIENT: YES
MISSING: NONE
ACTION: ANSWER
ANSWER: <short answer>

If not sufficient, output:
SUFFICIENT: NO
MISSING: <the key missing fact>
ACTION: SEARCH
QUERY: <one focused search query for that missing fact>

Output only those fields.'''
FORCED_PROMPT = '''Using ONLY the evidence below, give the best concise answer to the original question.
If the evidence is insufficient, still give the best answer you can from it; do not search again.

Original question:
{question}

Evidence:
{evidence}

ANSWER: <short answer>'''

def fingerprint(example: dict, hop: int) -> str:
    # Hash the complete source record to avoid unstable post-shuffle sequential IDs.
    value = json.dumps(example, sort_keys=True, ensure_ascii=False, default=str)
    return f'{hop}hop:' + hashlib.sha256(value.encode('utf-8')).hexdigest()

def docs_from_example(ex: dict) -> list[str]:
    docs = []
    i = 1
    while isinstance(ex.get(f'hop_{i}'), dict):
        doc = ex[f'hop_{i}'].get('doc')
        if doc:
            docs.append(doc)
        i += 1
    return docs

def load_data(cfg: dict) -> dict[int, Any]:
    from datasets import load_dataset
    result = {}
    for hop in cfg['source_hops']:
        path = cfg['dataset_urls'][str(hop)]
        result[hop] = load_dataset('json', data_files=path, split='train')
    return result

def select_records(data: dict, cfg: dict, prior_manifest: Path | None = None) -> tuple[list[dict], dict]:
    seed = cfg['seed']
    candidates = []
    trial_ids = set()
    development_ids = set()
    selections = cfg.get('counts', {})
    # The historical trial is reconstructed from exactly the old per-hop shuffle.
    for hop in (2, 3):
        if hop in data:
            ds = data[hop].shuffle(seed=42)
            n = 40 if hop == 2 else 10
            trial_ids.update(fingerprint(ex, hop) for ex in ds.select(range(min(n, len(ds)))))
    if prior_manifest:
        manifest = json.loads(prior_manifest.read_text(encoding='utf-8'))
        development_ids.update(manifest.get('exclude_ids', []))
    development_ids.update(trial_ids)
    for hop in cfg['source_hops']:
        shuffled = data[hop].shuffle(seed=seed)
        rows = list(shuffled)
        excluded = set() if cfg['mode'] == 'historical' else development_ids
        filtered = [{'id': fingerprint(ex, hop), 'hop_level': hop, 'data': ex} for ex in rows if fingerprint(ex, hop) not in excluded]
        if cfg['mode'] == 'historical':
            count = int(selections[str(hop)])
            filtered = filtered[:count]
        candidates.extend(filtered)
    ids = [x['id'] for x in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate source records detected; cannot guarantee disjoint evaluation')
    if cfg['mode'] == 'final' and set(ids) & development_ids:
        raise ValueError('Data leakage: final set contains development examples')
    return candidates, {'selected_ids': ids, 'trial_ids': sorted(trial_ids), 'excluded_ids': sorted(development_ids)}

def build_corpus(items: list[dict], data: dict, seed: int, distractor_count: int) -> list[str]:
    gold_docs = list(dict.fromkeys(d for item in items for d in docs_from_example(item['data'])))
    all_docs = list(dict.fromkeys(d for dataset in data.values() for ex in dataset for d in docs_from_example(ex)))
    distractors = [doc for doc in all_docs if doc not in set(gold_docs)]
    rng = random.Random(seed)
    rng.shuffle(distractors)
    if len(distractors) < distractor_count:
        raise ValueError(f'Not enough distractors: found {len(distractors)}, need {distractor_count}')
    corpus = gold_docs + distractors[:distractor_count]
    rng.shuffle(corpus)
    return corpus

class Retriever:
    """Exact normalized E5 cosine/inner-product search; deliberately NOT FAISS."""
    def __init__(self, corpus: list[str], model_name: str, device: str = 'cpu'):
        import numpy as np
        from sentence_transformers import SentenceTransformer
        self.corpus = corpus
        self.embedder = SentenceTransformer(model_name, device=device)
        self.embeddings = self.embedder.encode(['passage: ' + d for d in corpus], normalize_embeddings=True, batch_size=16, show_progress_bar=True).astype('float32')
        self.np = np
    def retrieve(self, query: str, k: int) -> list[dict]:
        q = self.embedder.encode(['query: ' + query], normalize_embeddings=True)[0].astype('float32')
        scores = self.embeddings @ q
        return [{'doc_id': int(i), 'score': float(scores[i]), 'doc': self.corpus[i]} for i in self.np.argsort(-scores)[:k]]

class Generator:
    def __init__(self, model_name: str, max_input_tokens: int = 4096):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto', low_cpu_mem_usage=True, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
        self.model.eval()
        self.max_input_tokens = max_input_tokens
    def ask(self, prompt: str, max_new_tokens: int = 120) -> dict:
        tok = self.tokenizer
        text = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors='pt', truncation=True, max_length=self.max_input_tokens).to(self.model.device)
        count = int(inputs['input_ids'].shape[1])
        start = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        # CUDA operations are async; synchronize before measuring elapsed time.
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        generated = out[0][count:]
        return {'text': tok.decode(generated, skip_special_tokens=True).strip(), 'input_tokens': count, 'output_tokens': len(generated), 'seconds': seconds}

def field(text: str, key: str) -> str | None:
    match = re.search(rf'(?im)^\s*{re.escape(key)}\s*:\s*(.+?)\s*$', text)
    return match.group(1).strip() if match else None

def parse_decision(text: str, condition: str) -> dict:
    action = (field(text, 'ACTION') or '').upper()
    answer, query = field(text, 'ANSWER'), field(text, 'QUERY')
    suff = (field(text, 'SUFFICIENT') or '').upper()
    if condition == 'sufficiency':
        if suff.startswith('YES') and answer:
            return {'action':'ANSWER','answer':answer,'query':None,'parse_ok':True}
        if suff.startswith('NO') and query:
            return {'action':'SEARCH','answer':None,'query':query,'parse_ok':True}
    if 'ANSWER' in action and answer:
        return {'action':'ANSWER','answer':answer,'query':None,'parse_ok':True}
    if 'SEARCH' in action and query:
        return {'action':'SEARCH','answer':None,'query':query,'parse_ok':True}
    return {'action':'PARSE_FAIL','answer':None,'query':None,'parse_ok':False}

def format_evidence(docs: list[str], max_docs: int, max_chars: int) -> str:
    return '\n\n'.join(f'[Document {i}]\n{doc[:max_chars]}' for i, doc in enumerate(docs[-max_docs:], 1)) or '(no evidence)'

def normalize(text: Any) -> str:
    s = str(text or '').lower()
    s = ''.join(ch for ch in s if ch not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())

def score(pred: str, ex: dict) -> dict:
    golds = [ex['final_answer']]
    hops = [k for k in ex if re.fullmatch(r'hop_\d+', k) and isinstance(ex[k], dict)]
    if hops:
        last = ex[max(hops, key=lambda k: int(k.split('_')[1]))]
        golds += last.get('optional_answers', []) or []
    def f1(gold: str) -> float:
        p, g = normalize(pred).split(), normalize(gold).split()
        if not p or not g:
            return float(p == g)
        overlap = sum((Counter(p) & Counter(g)).values())
        return 2 * overlap / (len(p) + len(g)) if overlap else 0.0
    return {'em': max(float(normalize(pred) == normalize(g)) for g in golds), 'f1': max(f1(g) for g in golds)}

def run_agent(item: dict, condition: str, retriever: Any, llm: Any, cfg: dict, target_retrievals: int | None = None) -> dict:
    if condition not in {'baseline', 'sufficiency', 'matched'}:
        raise ValueError('Unknown agent condition')
    budget, top_k = cfg['max_retrievals'], cfg['top_k']
    evidence, seen, trace = [], set(), []
    query, inp, out, model_time, parse_fail = item['data']['final_question'], 0, 0, 0.0, 0
    gold = set(docs_from_example(item['data']))
    prediction = None
    start = time.perf_counter()
    # Matched condition: fixed original-question re-query when agent would otherwise stop.
    # This is an approximate retrieval-count match, not exact query/context matching.
    if condition == 'matched' and (target_retrievals is None or not 1 <= target_retrievals <= budget):
        raise ValueError('Matched condition requires valid target retrieval count')
    count = 0
    for step in range(1, budget + 1):
        count = step
        found = retriever.retrieve(query, top_k)
        new_docs = 0
        for hit in found:
            if hit['doc_id'] not in seen:
                seen.add(hit['doc_id'])
                evidence.append(hit['doc'])
                new_docs += 1
        active = 'baseline' if condition == 'matched' else condition
        prompt = (BASELINE_PROMPT if active == 'baseline' else SUFFICIENCY_PROMPT).format(question=item['data']['final_question'], evidence=format_evidence(evidence, cfg['max_evidence_docs'], cfg['max_doc_chars']))
        response = llm.ask(prompt)
        inp += response['input_tokens']; out += response['output_tokens']; model_time += response['seconds']
        parsed = parse_decision(response['text'], active)
        if not parsed['parse_ok']:
            parse_fail += 1
        trace.append({'retrieval_no':step, 'query':query, 'support_hit_in_topk':any(h['doc'] in gold for h in found), 'new_docs_added':new_docs, 'raw_model_output':response['text'], 'parsed_action':parsed['action']})
        if condition == 'matched' and step < target_retrievals:
            # No extra LLM-based query generation; re-use the previous query after early ANSWER.
            query = parsed['query'] if parsed['action']=='SEARCH' else query
            continue
        if parsed['action'] == 'ANSWER':
            prediction = parsed['answer']
            break
        if parsed['action'] == 'SEARCH' and step < budget and (condition != 'matched' or step < target_retrievals):
            query = parsed['query']
            continue
        # Match original notebook fallback at ceiling, malformed output, or target limit.
        forced = llm.ask(FORCED_PROMPT.format(question=item['data']['final_question'], evidence=format_evidence(evidence, cfg['max_evidence_docs'], cfg['max_doc_chars'])))
        inp += forced['input_tokens']; out += forced['output_tokens']; model_time += forced['seconds']
        prediction = field(forced['text'], 'ANSWER') or forced['text'].strip()
        trace.append({'retrieval_no':step, 'query':query, 'parsed_action':'FORCED_ANSWER', 'raw_model_output':forced['text']})
        break
    return {'prediction':prediction or '', 'retrieval_calls':count, 'llm_calls':count + int(bool(trace and trace[-1]['parsed_action']=='FORCED_ANSWER')), 'input_tokens':inp, 'output_tokens':out, 'llm_seconds':model_time, 'wall_seconds':time.perf_counter()-start, 'parse_failures':parse_fail, 'trace':trace}
