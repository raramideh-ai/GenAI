import json, unicodedata
from pathlib import Path

def norm(q):
    return ' '.join(unicodedata.normalize('NFKC', q).casefold().split())

def guard(dev, items):
    ids=[x['id'] for x in items]; texts=[norm(x['data']['final_question']) for x in items]
    if len(ids)!=len(set(ids)) or len(texts)!=len(set(texts)):
        raise ValueError('Duplicate evaluation ID or normalized question')
    if set(ids)&{x['id'] for x in dev} or set(texts)&{norm(x['data']['final_question']) for x in dev}:
        raise ValueError('Development-to-test leakage')

def audit(root):
    root=Path(root); m=json.loads((root/'run_manifest.json').read_text()); s=json.loads((root/'split_manifest.json').read_text())
    rows=[json.loads(l) for l in (root/'results.jsonl').read_text().splitlines() if l.strip()]
    ids=m['question_ids']; dev=s['development_ids']; keys=[(r['id'],r['condition']) for r in rows]
    texts={r['id']:norm(r['question']) for r in rows}
    checks={'unique_manifest_ids':len(ids)==len(set(ids)), 'development_id_isolation':not set(ids)&set(dev), 'complete_pairs':len(keys)==len(set(keys)) and set(keys)=={(i,c) for i in ids for c in m['configuration']['conditions']}, 'unique_question_text':len(set(texts.values()))==len(texts), 'manifest_count':len(ids)==m['sample_size']}
    return {'checks':checks,'passed':all(checks.values()),'n':len(ids),'development_n':len(dev),'historical_run_overlap':'UNVERIFIABLE without historical manifests','development_text_overlap':'UNVERIFIABLE without source data','smoke_exposure':'Accepted limitation; sensitivity analysis provided'}
