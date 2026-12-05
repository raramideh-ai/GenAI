"""Reproduce original HuggingFace Dataset.shuffle(seed=42) sample positions."""
import hashlib
import json
import random
from pathlib import Path

URLS = {h: f'https://huggingface.co/datasets/YqjMartin/AgenticRAGTracer/raw/main/{h}hop_inference.jsonl' for h in (2, 3, 4)}
DEVELOPMENT_COUNTS = {2: 80, 3: 35, 4: 0}  # V6: four-hop reserved for final stress


def load_sources(data_dir: str, hops=(2, 3), download=False):
    from datasets import load_dataset
    sources = {}
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    for hop in hops:
        path = root / f'{hop}hop_inference.jsonl'
        if not path.exists() and not download:
            raise FileNotFoundError(f'{path}: supply source dataset or use --download')
        # Dataset.shuffle depends on the source row order. Never sort rows here.
        if not path.exists():
            ds = load_dataset('json', data_files=URLS[hop], split='train')
            ds.to_json(str(path), force_ascii=False)
        sources[hop] = load_dataset('json', data_files=str(path), split='train')
    return sources


def row_id(hop, row):
    raw = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
    return f'{hop}hop_' + hashlib.sha256(raw.encode()).hexdigest()[:24]


def build_splits(sources, seed=42):
    """Split using the original dataset.shuffle order; guard duplicate content IDs."""
    development, heldout = [], []
    for hop, ds in sources.items():
        limit = DEVELOPMENT_COUNTS[hop]
        if len(ds) < limit:
            raise ValueError(f'{hop}-hop dataset too small: {len(ds)} < {limit}')
        shuffled = ds.shuffle(seed=seed)
        for pos, ex in enumerate(shuffled):
            item = {'id': row_id(hop, ex), 'hop_level': hop, 'shuffle_position': pos, 'data': ex}
            (development if pos < limit else heldout).append(item)
    dev_ids = {x['id'] for x in development}
    test_ids = {x['id'] for x in heldout}
    if len(dev_ids) != len(development) or len(test_ids) != len(heldout):
        raise ValueError('Duplicate content detected: inspect source dataset before evaluating')
    if dev_ids & test_ids:
        raise ValueError('Leakage: development and held-out question overlap')
    return development, heldout


def select_historical(sources, counts, seed=42):
    items = []
    for hop, amount in counts.items():
        if amount > len(sources[hop]):
            raise ValueError('Requested more samples than available')
        for i, ex in enumerate(sources[hop].shuffle(seed=seed).select(range(amount))):
            items.append({'id': row_id(hop, ex), 'hop_level': hop, 'shuffle_position': i, 'data': ex})
    return items


def hop_keys(example):
    keys, i = [], 1
    while example.get(f'hop_{i}') is not None:
        keys.append(f'hop_{i}')
        i += 1
    return keys


def docs_from_example(example):
    return [example[k]['doc'] for k in hop_keys(example) if isinstance(example[k], dict) and example[k].get('doc')]


def make_corpus(items, sources, seed=42, distractor_count=200, external_path=None):
    """Build a gold-present evaluation corpus plus unique seeded distractors.

    Historical runs draw from their original hop sources. Final held-out runs
    use the frozen external pool, never 4-hop question or document examples.
    """
    if distractor_count < 0:
        raise ValueError('distractor_count cannot be negative')
    gold = list(dict.fromkeys(doc for item in items for doc in docs_from_example(item['data'])))
    if not gold:
        raise ValueError('Selected questions have no gold support documents')
    if external_path is not None:
        path = Path(external_path)
        if not path.is_file():
            raise FileNotFoundError(f'Frozen external distractors missing: {path}. '
                                    'Run python prepare_final.py --download first.')
        candidates = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(candidates, list) or not all(isinstance(d, str) for d in candidates):
            raise ValueError('External distractors must be a JSON list of strings')
    else:
        candidates = [doc for ds in sources.values() for ex in ds for doc in docs_from_example(ex)]

    normalize = lambda value: ' '.join(value.split()).casefold()
    gold_keys = {normalize(doc) for doc in gold}
    eligible, seen = [], set()
    for doc in candidates:
        key = normalize(doc)
        if not key or key in seen or key in gold_keys:
            continue
        seen.add(key)
        eligible.append(doc)
    if len(eligible) < distractor_count:
        raise ValueError(f'Only {len(eligible)} distractors available, need {distractor_count}. '
                         'The candidate source must contain sufficient unique non-gold text.')
    rng = random.Random(seed)
    rng.shuffle(eligible)
    corpus = gold + eligible[:distractor_count]
    rng.shuffle(corpus)
    return corpus


def save_manifest(path, development, heldout, sources):
    payload = {'source_lengths': {str(h): len(ds) for h, ds in sources.items()},
               'development_ids': [x['id'] for x in development],
               'heldout_ids': [x['id'] for x in heldout],
               'development_counts_by_hop': DEVELOPMENT_COUNTS,
               'note': 'Historical 150-sample runs exposed 80 2-hop and 35 3-hop questions.'}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
