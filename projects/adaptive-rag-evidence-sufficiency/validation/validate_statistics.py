import json, math, string, re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from analyze_results import read_grouped, analyze

def normalize(s):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',str(s or '').lower().translate(str.maketrans('','',string.punctuation))).split())

def rescore(pred, answers):
    p=normalize(pred); scores=[]
    for a in answers:
        g=normalize(a); x,y=p.split(),g.split(); n=sum((Counter(x)&Counter(y)).values()); scores.append((float(p==g),2*n/(len(x)+len(y)) if x or y else 1.0))
    return max(x[0] for x in scores),max(x[1] for x in scores)

def holm(ps):
    out={}; last=0
    for i,(k,p) in enumerate(sorted(ps.items(),key=lambda kv:kv[1])):
        last=max(last,min(1,p*(len(ps)-i))); out[k]=last
    return out

def paired(group):
    ids=sorted(group); arms=sorted(group[ids[0]]); result={}; ps={}
    for a,b in [('sufficiency','baseline'),('retrieval_matched','baseline'),('sufficiency','retrieval_matched'),('sufficiency_cot','sufficiency')]:
        if not {a,b}<=set(arms): continue
        key=f'{a}_minus_{b}'; r={}; rng=np.random.default_rng(42)
        hops=np.array([group[i][a]['hop_level'] for i in ids]); strata=[np.flatnonzero(hops==h) for h in sorted(set(hops))]
        idx=np.concatenate([rng.choice(s,(10000,len(s)),replace=True) for s in strata],axis=1)
        for metric in ['em','f1']:
            d=np.array([group[i][a][metric]-group[i][b][metric] for i in ids]); r[metric]={'difference':float(d.mean()),'ci95':np.percentile(d[idx].mean(axis=1),[2.5,97.5]).tolist()}
            if metric=='em':
                n=int(np.count_nonzero(d)); ps[key]=float(binomtest(int((d>0).sum()),n,.5).pvalue) if n else 1.; r['mcnemar_p']=ps[key]
        result[key]=r
    for k,p in holm(ps).items(): result[k]['holm_p']=p
    return result

def audit(root, source_answers=None):
    root=Path(root); g=read_grouped(root/'results.jsonl'); rows=[r for arms in g.values() for r in arms.values()]; errors=[]; missing=0; mismatch=0; canonical=Counter(); diagnostics={}
    for r in rows:
        k=(r['id'],r['condition']); t=r['trace']; seen=set(); d=diagnostics.setdefault(r['condition'],Counter()); d.update(evaluations=1,parse_events=r['parse_failures'],parse_evaluations=int(r['parse_failures']>0),calls=len(t))
        if r['em'] not in (0,1) or r['retrieval_calls'] not in (1,2,3) or len(t)!=r['retrieval_calls']: errors.append(str(k)+' invalid metrics/trace')
        for j,step in enumerate(t,1):
            new=set(step['doc_ids'])-seen; seen.update(step['doc_ids']); d['no_new_calls']+=not new
            if step['retrieval_no']!=j or len(new)!=step['new_docs_added']: errors.append(str(k)+' invalid trace accumulation')
        answers=r.get('accepted_answers') or (source_answers or {}).get(r['id'])
        if not answers:
            missing+=1; e,f=rescore(r['prediction'],[r['gold_answer']]); canonical['em']+=e!=r['em']; canonical['f1']+=not math.isclose(f,r['f1'],abs_tol=1e-12)
        else:
            e,f=rescore(r['prediction'],answers); mismatch+=int(e!=r['em'] or not math.isclose(f,r['f1'],abs_tol=1e-12))
    m=json.loads((root/'run_manifest.json').read_text()); c=json.loads((root/'corpus_sha256.json').read_text());
    for r in rows:
        if r.get('config_sha256')!=m['configuration_sha256'] or r.get('corpus_sha256')!=c['sha256']: errors.append('provenance mismatch '+r['id'])
    old=root/'statistics.json'; reproduction='UNAVAILABLE'
    if old.exists():
        a=analyze(root/'results.jsonl'); b=json.loads(old.read_text()); a.pop('source_jsonl',None); b.pop('source_jsonl',None); reproduction='PASS' if a==b else 'DIFFERENT'
    smoke=set(m['question_ids'][:3]); subset={i:v for i,v in g.items() if i not in smoke}
    return {'n':len(g),'records':len(rows),'errors':errors,'score_mismatches':mismatch,'score_unverifiable':missing,'canonical_only_differences':dict(canonical),'statistics_reproduction':reproduction,'diagnostics':{k:dict(v) for k,v in diagnostics.items()},'paired':paired(g),'by_hop':{str(h):paired({i:v for i,v in g.items() if next(iter(v.values()))['hop_level']==h}) for h in sorted({r['hop_level'] for r in rows})},'smoke_excluded':{'n':len(subset),'paired':paired(subset)} if subset else None}
