"""Paired, auditable analysis for Adaptive RAG; no GPU required."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, wilcoxon

METRICS = ('em','f1','retrieval_calls','llm_calls','input_tokens','output_tokens',
           'llm_seconds','retrieval_seconds','wall_seconds','parse_failures')
PAIR_METRICS = ('f1','retrieval_calls','llm_calls','input_tokens','output_tokens',
                'wall_seconds','retrieval_seconds')
PAIRS = [('sufficiency','baseline'),('retrieval_matched','baseline'),
         ('sufficiency','retrieval_matched'),('sufficiency_cot','sufficiency')]


def read_grouped(path):
    by_id = defaultdict(dict)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Missing results: {p}')
    for lineno, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key, cond = row['id'], row['condition']
        if cond in by_id[key]:
            raise ValueError(f'Duplicate result {key}/{cond} line {lineno}')
        for metric in METRICS:
            value = row.get(metric)
            if not isinstance(value, (int,float)) or not np.isfinite(value):
                raise ValueError(f'{key}/{cond}: missing/nonfinite {metric}')
            if metric in ('em','f1') and not 0 <= value <= 1:
                raise ValueError(f'{key}/{cond}: invalid {metric}={value}')
            if metric not in ('em','f1') and value < 0:
                raise ValueError(f'{key}/{cond}: negative {metric}')
        if row['retrieval_calls'] > 3:
            raise ValueError(f'{key}/{cond}: 3-call ceiling exceeded')
        by_id[key][cond] = row
    if not by_id:
        raise ValueError('No result records')
    sets = {tuple(sorted(v)) for v in by_id.values()}
    if len(sets) != 1:
        raise ValueError('Incomplete paired results or inconsistent conditions')
    for metric in ('config_sha256','corpus_sha256'):
        present = {r.get(metric) for v in by_id.values() for r in v.values()}
        if len(present) > 1:
            raise ValueError(f'Mismatched {metric} across result file')
    for id_, arms in by_id.items():
        if len({r.get('hop_level') for r in arms.values()}) != 1:
            raise ValueError(f'Mismatched hop level for {id_}')
        if 'retrieval_matched' in arms and 'sufficiency' in arms:
            if arms['retrieval_matched']['retrieval_calls'] != arms['sufficiency']['retrieval_calls']:
                raise ValueError(f'Control does not match retrieval count for {id_}')
    return dict(by_id)


def bootstrap_mean_difference(a,b,seed=42,reps=10000):
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if len(a)!=len(b) or len(a)<2 or reps<100:
        raise ValueError('Need >=2 paired points and >=100 resamples')
    delta=a-b
    rng=np.random.default_rng(seed)
    means=[]
    for start in range(0,reps,500):
        n=min(500,reps-start)
        idx=rng.integers(0,len(delta),(n,len(delta)))
        means.extend(delta[idx].mean(axis=1).tolist())
    return {'mean_difference':float(delta.mean()),
            'ci95':[float(x) for x in np.percentile(means,[2.5,97.5])],
            'method':'paired percentile bootstrap', 'resamples':reps}


def mcnemar_exact(a,b):
    if len(a)!=len(b):
        raise ValueError('Mismatched pairs')
    aw=sum(int(x==1 and y==0) for x,y in zip(a,b))
    bw=sum(int(x==0 and y==1) for x,y in zip(a,b))
    n=aw+bw
    return {'a_correct_b_wrong':aw,'a_wrong_b_correct':bw,
            'p_value':float(binomtest(aw,n,0.5).pvalue) if n else 1.0,
            'method':'exact two-sided McNemar'}


def paired_wilcoxon(a,b):
    diffs=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    if np.allclose(diffs,0,atol=0,rtol=0):
        return {'p_value':1.0,'note':'All paired differences are zero'}
    try:
        result=wilcoxon(diffs,zero_method='wilcox',alternative='two-sided')
        return {'p_value':float(result.pvalue), 'note':'Exploratory; requires appropriate symmetry of paired differences'}
    except ValueError as e:
        return {'p_value':None,'note':str(e)}


def analyze_group(by_id, seed=42):
    ids=sorted(by_id)
    conditions=sorted(next(iter(by_id.values())))
    summary={'n':len(ids),'conditions':{},'comparisons':{}}
    for cond in conditions:
        rows=[by_id[id_][cond] for id_ in ids]
        info={metric:float(np.mean([r[metric] for r in rows])) for metric in METRICS}
        info['latency_p50_seconds']=float(np.percentile([r['wall_seconds'] for r in rows],50))
        info['latency_p95_seconds']=float(np.percentile([r['wall_seconds'] for r in rows],95))
        info['parse_failure_evaluations']=sum(r['parse_failures']>0 for r in rows)
        info['parse_failure_rate']=info['parse_failure_evaluations']/len(rows)
        summary['conditions'][cond]=info
    if len(ids)<2:
        return summary
    for a,b in PAIRS:
        if a not in conditions or b not in conditions:
            continue
        comp={}
        for metric in PAIR_METRICS:
            aa=[by_id[i][a][metric] for i in ids]
            bb=[by_id[i][b][metric] for i in ids]
            comp[metric]=bootstrap_mean_difference(aa,bb,seed=seed)
            if metric in ('retrieval_calls','wall_seconds'):
                comp[metric]['wilcoxon_exploratory']=paired_wilcoxon(aa,bb)
        comp['mcnemar_em']=mcnemar_exact([by_id[i][a]['em'] for i in ids],
                                         [by_id[i][b]['em'] for i in ids])
        summary['comparisons'][f'{a}_minus_{b}']=comp
    return summary


def analyze(path,seed=42):
    by_id=read_grouped(path)
    summary=analyze_group(by_id,seed)
    hop_levels=sorted({row.get('hop_level') for v in by_id.values() for row in v.values()
                       if row.get('hop_level') is not None})
    summary['by_hop']={}
    for hop in hop_levels:
        subset={id_:v for id_,v in by_id.items() if next(iter(v.values())).get('hop_level')==hop}
        summary['by_hop'][str(hop)]=analyze_group(subset,seed)
    summary['source_jsonl']=str(Path(path).resolve())
    return summary


def export_failure_review(path,output,max_cases=60):
    by_id=read_grouped(path)
    cases=[]
    for id_,arms in by_id.items():
        if not {'baseline','sufficiency'}.issubset(arms):
            continue
        b,s=arms['baseline'],arms['sufficiency']
        priority=(0 if b['em']==1 and s['em']==0 else
                  1 if b['em']==0 and s['em']==1 else
                  2 if b['f1']!=s['f1'] else 3)
        cases.append((priority,id_,b,s))
    cases.sort(key=lambda x:(x[0],x[1]))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['id','hop_level','disagreement','question','gold_answer',
          'baseline_prediction','sufficiency_prediction','baseline_em','sufficiency_em',
          'baseline_retrievals','sufficiency_retrievals','baseline_trace_json','sufficiency_trace_json',
          'human_failure_category','human_notes'])
        writer.writeheader()
        for pri,id_,b,s in cases[:max_cases]:
            writer.writerow({'id':id_,'hop_level':b.get('hop_level'),
              'disagreement':('baseline_correct_sufficiency_wrong' if pri==0 else
                              'baseline_wrong_sufficiency_correct' if pri==1 else 'other'),
              'question':b.get('question',''),'gold_answer':b.get('gold_answer',''),
              'baseline_prediction':b.get('prediction',''),'sufficiency_prediction':s.get('prediction',''),
              'baseline_em':b['em'],'sufficiency_em':s['em'],
              'baseline_retrievals':b['retrieval_calls'],'sufficiency_retrievals':s['retrieval_calls'],
              'baseline_trace_json':json.dumps(b.get('trace',[]),ensure_ascii=False),
              'sufficiency_trace_json':json.dumps(s.get('trace',[]),ensure_ascii=False),
              'human_failure_category':'','human_notes':''})
    return len(cases[:max_cases])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('results');p.add_argument('--output');p.add_argument('--failures');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    summary=analyze(a.results,a.seed)
    out=Path(a.output) if a.output else Path(a.results).with_name('statistics.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(f'Wrote statistics: {out} (N={summary["n"]})')
    if a.failures:
        print(f'Exported {export_failure_review(a.results,a.failures)} traces for human review')
