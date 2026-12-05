"""One engine for historical baseline/sufficiency and retrieval-matched condition."""
import re
import time
from . import prompts
from .data import docs_from_example


def field(text, name):
    match = re.search(rf'(?im)^\s*{re.escape(name)}\s*:\s*(.+?)\s*$', text)
    return match.group(1).strip() if match else None


def parse_query(text):
    query = field(text, 'QUERY')
    if query and not query.startswith('<'):
        return query, 'labeled'
    # V4 frequently emitted a bare single-line interrogative instead of QUERY:.
    raw = text.strip()
    if '\n' not in raw and raw.endswith('?') and ':' not in raw and not raw.startswith('<'):
        return raw, 'bare_question'
    return None, 'invalid'



def parse_forced_answer(text):
    """Conservative format classification; never consult gold answers or extract prose."""
    raw = text.strip()
    if not raw:
        return raw, 'empty'
    labeled = re.fullmatch(r'ANSWER[ \t]*:[ \t]*(.+)', raw, re.I)
    candidate = labeled.group(1).strip() if labeled else raw
    if candidate.casefold().rstrip('.') in {'insufficient evidence', 'unknown', 'cannot determine', 'not enough information', 'i do not know', "i don't know"}:
        return candidate, 'insufficient_evidence'
    if (len(candidate.split()) > 12 or '\n' in candidate or '\r' in candidate
            or candidate.startswith(('<', '```')) or candidate.endswith('?')
            or re.search(r'(?i)\b(based on|according to|the evidence|the answer is|therefore|however|because|cannot determine|not possible|provided information)\b', candidate)
            or re.search(r'[.!?]\s+[A-Z]', candidate) and not re.fullmatch(r'(?:[A-Z]\.\s*)+[\w -]+', candidate)
            or re.search(r'(?i)\b(?:ACTION|QUERY|ANSWER|SUFFICIENT)\s*:', candidate)):
        return raw, 'ambiguous'
    return candidate, 'labeled' if labeled else 'bare_answer'

def parse_decision(text, condition):
    action, answer, query = field(text, 'ACTION'), field(text, 'ANSWER'), field(text, 'QUERY')
    action = action.upper() if action else None
    sufficient = field(text, 'SUFFICIENT') if condition == 'sufficiency' else None
    if sufficient:
        expected = {'YES':'ANSWER','NO':'SEARCH'}.get(sufficient.upper())
        if expected is None or (action is not None and action != expected):
            return 'PARSE_FAIL', None, False
        action = expected
    if action == 'ANSWER' and answer and not query:
        return 'ANSWER', answer, True
    if action == 'SEARCH' and query and not answer:
        return 'SEARCH', query, True
    return 'PARSE_FAIL', None, False


class AgentRunner:
    def __init__(self, retriever, llm, max_retrievals=3, top_k=2, max_doc_chars=1600, max_evidence_docs=6):
        if not (1 <= max_retrievals <= 3):
            raise ValueError('Final unified budget must be between 1 and 3')
        self.retriever, self.llm = retriever, llm
        self.max_retrievals, self.top_k = max_retrievals, top_k
        self.max_doc_chars, self.max_evidence_docs = max_doc_chars, max_evidence_docs

    def evidence_text(self, docs):
        return '\n\n'.join(f'[Document {i}]\n{d[:self.max_doc_chars]}' for i, d in enumerate(docs[-self.max_evidence_docs:], 1)) or '(no evidence)'

    def run(self, item, condition, matched_budget=None):
        if condition not in ('baseline', 'sufficiency', 'retrieval_matched', 'sufficiency_cot'):
            raise ValueError(f'Unknown condition: {condition}')
        if condition == 'retrieval_matched' and not (isinstance(matched_budget, int) and 1 <= matched_budget <= self.max_retrievals):
            raise ValueError('Retrieval-matched condition requires sufficiency retrieval count')
        start = time.perf_counter()
        question = item['data']['final_question']
        gold = set(docs_from_example(item['data']))
        query, docs, seen, trace = question, [], set(), []
        input_tokens = output_tokens = parse_failures = llm_calls = 0
        llm_seconds = 0.0
        retrieval_seconds = 0.0
        prediction = None
        forced_text = None
        forced_format = None
        failure_types = {'decision': 0, 'query': 0, 'forced_answer': 0}
        cap = matched_budget if condition == 'retrieval_matched' else self.max_retrievals

        def call(prompt):
            nonlocal input_tokens, output_tokens, llm_calls, llm_seconds
            result = self.llm.ask(prompt)
            llm_calls += 1
            input_tokens += result['input_tokens']
            output_tokens += result['output_tokens']
            llm_seconds += result['seconds']
            return result['text']

        for retrieval_no in range(1, cap + 1):
            retrieval_start = time.perf_counter()
            found = self.retriever.retrieve(query, k=self.top_k)
            retrieval_seconds += time.perf_counter() - retrieval_start
            new_docs = 0
            for doc in found:
                if doc['doc_id'] not in seen:
                    seen.add(doc['doc_id']); docs.append(doc['doc']); new_docs += 1
            evidence = self.evidence_text(docs)
            if condition == 'retrieval_matched' and retrieval_no < cap:
                # Force matched retrieval volume. No self-checking, even if the question is answerable.
                raw = call(prompts.QUERY_ONLY.format(question=question, evidence=evidence))
                new_query, query_format = parse_query(raw)
                if not new_query:
                    parse_failures += 1
                    failure_types['query'] += 1
                    new_query = question  # deterministic recovery; explicitly logged
                action = 'MATCHED_SEARCH'
                detail = new_query
            else:
                template = (prompts.SUFFICIENCY_COT if condition == 'sufficiency_cot' else
                            prompts.SUFFICIENCY if condition == 'sufficiency' else prompts.BASELINE)
                raw = call(template.format(question=question, evidence=evidence))
                action, detail, valid = parse_decision(raw, 'sufficiency' if condition == 'sufficiency_cot' else condition)
                if not valid:
                    parse_failures += 1
                    failure_types['decision'] += 1
                new_query = detail if action == 'SEARCH' else None
            trace.append({'retrieval_no': retrieval_no, 'query': query,
                          'doc_ids': [d['doc_id'] for d in found],
                          'support_hit_in_topk': any(d['doc'] in gold for d in found),
                          'new_docs_added': new_docs, 'raw_model_output': raw,
                          'parsed_action': action, 'next_query': new_query,
                          'query_format': query_format if action == 'MATCHED_SEARCH' else None,
                          'fallback_query': action == 'MATCHED_SEARCH' and query_format == 'invalid',
                          'unique_docs_total': len(seen)})
            if action == 'ANSWER':
                prediction = detail
                break
            if new_query and retrieval_no < cap:
                query = new_query
                continue
            # When matched: last step is baseline answering, fallback if it requests more.
            # When ordinary: budget exhausted or malformed output, original forced-answer fallback.
            forced_text = call(prompts.FORCED.format(question=question, evidence=evidence))
            prediction, forced_format = parse_forced_answer(forced_text)
            if forced_format in ('ambiguous', 'empty'):
                parse_failures += 1
                failure_types['forced_answer'] += 1
            break
        return {'prediction': prediction, 'retrieval_calls': retrieval_no, 'llm_calls': llm_calls,
                'input_tokens': input_tokens, 'output_tokens': output_tokens,
                'llm_seconds': llm_seconds, 'retrieval_seconds': retrieval_seconds,
                'wall_seconds': time.perf_counter()-start,
                'parse_failures': parse_failures, 'parse_failure_types': failure_types,
                'forced_answer_format': forced_format, 'trace': trace, 'forced_raw_output': forced_text}
