"""Reproducible RAG run. Example: python run_experiments.py --config config/final.yaml --download."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
import yaml
from src.data import load_sources, build_splits, select_historical, make_corpus, save_manifest, docs_from_example
from src.retrieval import E5Retriever
from src.llm import LocalLLM
from src.agents import AgentRunner
from src.evaluation import score_prediction, accepted_answers, normalize_answer


def sha256_json(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def load_completed(path, allowed_ids, conditions):
    """Load complete, unique outputs; reject ambiguous/corrupt result files."""
    completed = {}
    if not path.exists():
        return completed
    content = path.read_bytes()
    if content and not content.endswith(b'\n'):
        raise ValueError(f'{path} has a partial final line. Back up and repair it before resuming.')
    for line_num, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row['id'], row['condition'])
        if row['id'] not in allowed_ids or row['condition'] not in conditions:
            raise ValueError(f'Unexpected result at line {line_num}: {key}')
        if key in completed:
            raise ValueError(f'Duplicate result at line {line_num}: {key}')
        completed[key] = row
    return completed


def run(config_path, download=False, dry_run=False):
    raw = Path(config_path).read_bytes()
    cfg = yaml.safe_load(raw)
    if not isinstance(cfg, dict):
        raise ValueError('Config must be a mapping')
    if cfg.get('max_retrievals') != 3 or cfg.get('top_k') != 2 or cfg.get('seed') != 42 or cfg.get('distractors') != 200:
        raise ValueError('Frozen protocol requires max_retrievals=3, top_k=2, seed=42, distractors=200')
    conditions = cfg['conditions']
    if len(set(conditions)) != len(conditions):
        raise ValueError('Duplicate agent conditions')
    if 'retrieval_matched' in conditions and ('sufficiency' not in conditions or
            conditions.index('retrieval_matched') < conditions.index('sufficiency')):
        raise ValueError('Sufficiency must precede retrieval_matched')
    seed = int(cfg['seed'])
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    hops = tuple(int(h) for h in cfg['hops'])
    if cfg['split'] == 'historical' and (4 in hops or 4 in {int(k) for k in cfg.get('counts', {})}):
        raise ValueError('V6 prohibits four-hop development')
    sources = load_sources(cfg['data_dir'], hops, download=download)
    dev, test = build_splits(sources, seed=seed)
    outdir = Path(cfg['output_dir']) / cfg['name']
    outdir.mkdir(parents=True, exist_ok=True)
    if cfg['split'] == 'heldout':
        items = test
        if not cfg.get('v6_final') and any(item['hop_level'] not in (2, 3) for item in items):
            raise ValueError('Final primary test is 2-hop and 3-hop only')
    elif cfg['split'] == 'stress':
        if hops != (4,):
            raise ValueError('Stress test must use 4-hop questions exclusively')
        items = test
    elif cfg['split'] == 'historical':
        items = select_historical(sources, {int(k): int(v) for k, v in cfg['counts'].items()}, seed)
    else:
        raise ValueError('split must be heldout or historical')
    if cfg.get('limit'):
        items = items[:int(cfg['limit'])]
    if not items:
        raise ValueError('No evaluation questions selected')
    if cfg['split'] in ('heldout', 'stress') and ({x['id'] for x in items} & {x['id'] for x in dev}):
        raise AssertionError('Held-out leakage')
    if cfg.get('v5_corrective') or cfg.get('v6_final'):
        from validation.validate_sampling import guard
        guard(dev, items)
    run_config_hash = sha256_json(cfg)
    source_hashes = {}
    for h in hops:
        source_path = Path(cfg['data_dir']) / f'{h}hop_inference.jsonl'
        if source_path.exists():
            source_hashes[str(h)] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        else:
            # Offline mocked dataset tests; production always has downloaded JSONL.
            source_hashes[str(h)] = sha256_json(list(sources[h]))
    from src import prompts
    from pathlib import Path as _Path
    prompt_sha256 = hashlib.sha256(_Path(prompts.__file__).read_bytes()).hexdigest()
    question_ids = [x['id'] for x in items]
    snapshot = {'configuration': cfg, 'configuration_sha256': run_config_hash,
                'source_sha256': source_hashes, 'prompts_sha256': prompt_sha256,
                'question_ids': question_ids, 'sample_size': len(items),
                'note': 'Gold-present corpus plus 200 distractors; not blind retrieval; matched control uses sufficiency retrieval count' }
    snapshot['implementation_sha256'] = sha256_json({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('src').glob('*.py'))})
    if cfg.get('v5_corrective'):
        frozen = Path('results_v4/final_heldout')
        old = json.loads((frozen/'run_manifest.json').read_text())
        if source_hashes != old['source_sha256'] or question_ids != old['question_ids']:
            raise ValueError('V5 corrective final must match V4 source hashes and question IDs')
        old_split = json.loads((frozen/'split_manifest.json').read_text())
        if set(question_ids) & set(old_split['development_ids']):
            raise ValueError('Historical development overlap')
    if cfg.get('v6_final'):
        old = json.loads(Path('results/final_corrective_v511/run_manifest.json').read_text())
        if hops != (2,3,4) or conditions != ['baseline','sufficiency','retrieval_matched'] or cfg.get('limit') or not cfg.get('distractor_file'):
            raise ValueError('Invalid V6 final protocol')
        if [len(sources[h]) for h in hops] != [393,111,84] or [sum(x['hop_level']==h for x in items) for h in hops] != [313,76,84]:
            raise ValueError('Unexpected V6 source or final counts')
        if [x['id'] for x in items if x['hop_level'] in (2,3)] != old['question_ids'] or any(source_hashes[str(h)] != old['source_sha256'][str(h)] for h in (2,3)):
            raise ValueError('V6 must preserve V5.1.1 primary membership and source hashes')
        snapshot['historical_exposure'] = 'All four-hop questions potentially previously exposed: 35 development and 49 stress; not fresh held-out.'
    existing_manifest = outdir / 'run_manifest.json'
    if existing_manifest.exists():
        previous = json.loads(existing_manifest.read_text(encoding='utf-8'))
        if (previous.get('configuration_sha256') != run_config_hash or
                previous.get('question_ids') != question_ids or
                previous.get('source_sha256') != source_hashes or
                previous.get('prompts_sha256') != prompt_sha256 or
                previous.get('implementation_sha256') != snapshot['implementation_sha256']):
            raise ValueError('Existing run manifest differs: refusing to mix experiment settings')
    if cfg.get('distractor_file') and cfg['split'] not in ('heldout', 'stress'):
        raise ValueError('External distractors are reserved for final and 4-hop stress evaluation')
    if cfg.get('distractor_file'):
        candidate_file = Path(cfg['distractor_file'])
        manifest_file = candidate_file.with_name(candidate_file.stem + '.manifest.json')
        if not manifest_file.exists():
            raise FileNotFoundError(f'Frozen candidate manifest missing: {manifest_file}')
        expected_digest = json.loads(manifest_file.read_text(encoding='utf-8'))['sha256']
        actual_digest = hashlib.sha256(candidate_file.read_bytes()).hexdigest()
        if expected_digest != actual_digest:
            raise ValueError('Frozen distractor candidate file does not match its manifest SHA256')
    corpus = make_corpus(items, sources, seed, int(cfg['distractors']),
                         external_path=cfg.get('distractor_file'))
    if cfg.get('v5_corrective') and sha256_json(corpus) != json.loads((frozen/'corpus_sha256.json').read_text())['sha256']:
        raise ValueError('V5 corpus differs from V4')
    if dry_run:
        gold_doc_count = len(set(doc for item in items for doc in docs_from_example(item['data'])))
        print(json.dumps({'name': cfg['name'], 'selected': len(items),
            'by_hop': {str(h): sum(x['hop_level'] == h for x in items) for h in hops},
            'gold_documents': gold_doc_count, 'distractors': int(cfg['distractors']),
            'corpus_documents': len(corpus), 'external_distractors': cfg.get('distractor_file')}, indent=2))
        return
    corpus_hash = sha256_json(corpus)
    corpus_manifest = outdir / 'corpus_sha256.json'
    if corpus_manifest.exists():
        previous_corpus = json.loads(corpus_manifest.read_text(encoding='utf-8'))
        if previous_corpus.get('sha256') != corpus_hash:
            raise ValueError('Corpus changed since previous run; refusing unsafe resume')
    result_file = outdir / 'results.jsonl'
    completed = load_completed(result_file, set(question_ids), set(conditions))
    if completed and not cfg.get('allow_resume', True):
        raise FileExistsError('Existing result file; resume disabled in config')
    if completed:
        print(f'Resuming {len(completed)}/{len(items)*len(conditions)} completed conditions', flush=True)
    if len(completed) == len(items)*len(conditions):
        print('All requested conditions already completed; nothing to run', flush=True)
        return
    # Write manifests only after verifying any existing run/corpus matches.
    save_manifest(outdir / 'split_manifest.json', dev, test, sources)
    existing_manifest.write_text(json.dumps(snapshot, indent=2), encoding='utf-8')
    corpus_manifest.write_text(json.dumps({'sha256': corpus_hash, 'documents': len(corpus)}, indent=2), encoding='utf-8')
    start_init = time.perf_counter()
    retriever = E5Retriever(corpus, cfg['embedding_model'], cfg.get('embedding_device', 'auto'),
                            cache_dir=cfg.get('embedding_cache_dir', 'cache/embeddings'),
                            batch_size=cfg.get('embedding_batch_size', 32))
    llm = LocalLLM(cfg['llm_model'], cfg.get('max_input_tokens', 4096), revision=cfg['llm_revision']) if cfg.get('llm_revision') else LocalLLM(cfg['llm_model'], cfg.get('max_input_tokens', 4096))
    print(f'Model initialization total_seconds={time.perf_counter()-start_init:.1f}', flush=True)
    # Capture the *observed* software and model environment; do not invent pinned revisions.
    import torch, transformers, sentence_transformers
    env_info = {'python': sys.version.split()[0], 'torch': torch.__version__,
                'transformers': transformers.__version__, 'sentence_transformers': sentence_transformers.__version__,
                'cuda_available': bool(torch.cuda.is_available()),
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'llm_device_map': str(getattr(llm.model, 'hf_device_map', None)),
                'llm_resolved_revision': getattr(llm.model.config, '_commit_hash', None),
                'embedding_model': cfg['embedding_model'], 'llm_model': cfg['llm_model']}
    (outdir / 'environment.json').write_text(json.dumps(env_info, indent=2), encoding='utf-8')
    agent = AgentRunner(retriever, llm, cfg['max_retrievals'], cfg['top_k'],
                        cfg['max_doc_chars'], cfg['max_evidence_docs'])
    with result_file.open('a', encoding='utf-8') as file:
        for index, item in enumerate(items, 1):
            outcomes = {name: completed[(item['id'], name)] for name in conditions
                        if (item['id'], name) in completed}
            for condition in conditions:
                if condition in outcomes:
                    continue
                matched = outcomes['sufficiency']['retrieval_calls'] if condition == 'retrieval_matched' else None
                result = agent.run(item, condition, matched_budget=matched)
                result.update(score_prediction(result['prediction'], item['data']))
                result.update({'config_sha256': run_config_hash, 'corpus_sha256': corpus_hash,
                               'id': item['id'], 'hop_level': item['hop_level'], 'condition': condition,
                               'question': item['data']['final_question'], 'gold_answer': item['data']['final_answer'],
                               'shuffle_position': item['shuffle_position'], 'matched_budget': matched,
                               'accepted_answers': accepted_answers(item['data']),
                               'normalized_prediction': normalize_answer(result['prediction']),
                               'implementation_sha256': snapshot['implementation_sha256']})
                outcomes[condition] = result
                file.write(json.dumps(result, ensure_ascii=False) + '\n')
                file.flush()
                print(f'{index}/{len(items)} {condition} EM={result["em"]:.0f} F1={result["f1"]:.2f} '
                      f'retrievals={result["retrieval_calls"]} llm_s={result["llm_seconds"]:.2f} '
                      f'retrieval_s={result["retrieval_seconds"]:.2f} wall_s={result["wall_seconds"]:.2f}', flush=True)
    print(f'Saved {result_file}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--download', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    run(args.config, args.download, args.dry_run)
