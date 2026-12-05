"""Freeze reproducible real-text candidate distractors, separate from 4-hop stress tests.

Uses the parquet data files directly: the HF dataset builder may expose only
'default', not the named WikiText configuration. Network download is required
only the first time. A validated frozen pool is never silently regenerated.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

SOURCE = 'Salesforce/wikitext'
REVISION = '844b6323027b47fc4c54b8c88faf7e188b540d76'
PARTS = [f'wikitext-103-raw-v1/wikitext-train-{i:05d}-of-00002.parquet' for i in range(2)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_frozen(output: str | Path, expected_count: int = 1000):
    p = Path(output)
    m = p.with_name(p.stem + '.manifest.json')
    if not p.exists() or not m.exists():
        return False
    docs = json.loads(p.read_text(encoding='utf-8'))
    manifest = json.loads(m.read_text(encoding='utf-8'))
    if not isinstance(docs, list) or len(docs) != expected_count:
        raise ValueError(f'Invalid frozen distractor count at {p}')
    if any(not isinstance(x, str) or not x.strip() for x in docs):
        raise ValueError('Invalid distractor record')
    if len({' '.join(x.split()).casefold() for x in docs}) != len(docs):
        raise ValueError('Duplicated frozen distractors')
    if manifest.get('sha256') != sha256(p) or manifest.get('count') != expected_count:
        raise ValueError('Frozen distractor manifest/hash mismatch')
    return True


def candidate_passages(rows, count=1000, seed=42, min_chars=220, max_chars=1600):
    eligible, seen = [], set()
    for index, row in enumerate(rows, 1):
        if index % 10000 == 0:
            print(f'WikiText scan: rows={index}, eligible={len(eligible)}', flush=True)
        raw = row.get('text', '')
        if not isinstance(raw, str) or raw.lstrip().startswith('='):
            continue
        txt = re.sub(r'\s+', ' ', raw).strip()
        if len(txt) < min_chars:
            continue
        if len(txt) > max_chars:
            txt = txt[:max_chars].rsplit(' ', 1)[0]
        key = txt.casefold()
        if key in seen:
            continue
        seen.add(key)
        eligible.append(txt)
        if len(eligible) >= max(count * 3, count + 300):
            break
    if len(eligible) < count:
        raise ValueError(f'Only {len(eligible)} qualifying WikiText passages; need {count}')
    random.Random(seed).shuffle(eligible)
    return eligible[:count]


def make_candidates(output='data/wikitext_candidates.json', count=1000, seed=42):
    path = Path(output)
    if validate_frozen(path, count):
        print(f'PASS: existing frozen distractors reused: {path} SHA256={sha256(path)}', flush=True)
        return json.loads(path.with_name(path.stem + '.manifest.json').read_text())
    if path.exists() or path.with_name(path.stem + '.manifest.json').exists():
        raise ValueError('Incomplete frozen distractor file/manifest: archive or repair before continuing')
    from datasets import load_dataset
    from huggingface_hub import hf_hub_url
    urls = [hf_hub_url(repo_id=SOURCE, repo_type='dataset', filename=f, revision=REVISION) for f in PARTS]
    print('Streaming pinned WikiText Parquet; no GPU is needed...', flush=True)
    rows = load_dataset('parquet', data_files={'train': urls}, split='train', streaming=True)
    docs = candidate_passages(rows, count, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(docs, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)
    manifest = {'source': SOURCE, 'revision': REVISION, 'files': PARTS, 'count': count,
                'seed': seed, 'sha256': sha256(path), 'method': 'deterministic passage selection',
                'license_note': 'Review WikiText and underlying Wikipedia attribution before redistribution'}
    path.with_name(path.stem + '.manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    assert validate_frozen(path, count)
    print(f'PASS: created {count} candidates SHA256={manifest["sha256"]}', flush=True)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='data/wikitext_candidates.json')
    p.add_argument('--count', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    make_candidates(a.output, a.count, a.seed)
