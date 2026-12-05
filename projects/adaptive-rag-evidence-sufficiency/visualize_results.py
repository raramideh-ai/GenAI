"""Presentation-ready, reproducible figures, PNG and SVG from validated JSONL."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_results import analyze,read_grouped

COLORS={'baseline':'#225ea8','sufficiency':'#d95f02',
        'retrieval_matched':'#238b45','sufficiency_cot':'#984ea3'}


def render(results,output):
    results=Path(results)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summary=analyze(results)
    by_id=read_grouped(results)
    arms=sorted(summary['conditions'])
    colors=[COLORS.get(c,'#888888') for c in arms]
    entries=[]
    def save(name,description):
        plt.tight_layout()
        for ext in ('png','svg'):
            path=output/f'{name}.{ext}'
            plt.savefig(path,dpi=240,bbox_inches='tight')
        plt.close()
        entries.append({'id':name,'description':description,'files':[f'{name}.png',f'{name}.svg']})

    # 1: grouped accuracy
    fig,ax=plt.subplots(figsize=(8,4.5));xs=np.arange(len(arms))
    ax.bar(xs-.18,[summary['conditions'][c]['em']*100 for c in arms],width=.36,label='EM',color=colors,alpha=.9)
    ax.bar(xs+.18,[summary['conditions'][c]['f1']*100 for c in arms],width=.36,label='F1',color=colors,alpha=.45)
    ax.set_xticks(xs,arms);ax.set_ylabel('Score (%)');ax.set_ylim(0,100);ax.set_title(f'Accuracy comparison (N={summary["n"]})');ax.legend()
    save('01_accuracy','Mean EM and F1')

    # 2: accuracy / retrieval scatter, labels are required to interpret same-color points
    fig,ax=plt.subplots(figsize=(7,4.5))
    for c,col in zip(arms,colors):
        x=summary['conditions'][c]['retrieval_calls'];y=summary['conditions'][c]['f1']*100
        ax.scatter([x],[y],s=110,color=col,label=c)
        ax.annotate(c,(x,y),xytext=(5,6),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Average retrieval calls');ax.set_ylabel('Mean F1 (%)');ax.set_title('Accuracy versus retrieval effort');ax.legend(fontsize=8)
    save('02_accuracy_cost','F1 versus retrieval effort')

    # 3: by-hop F1
    hops=list(summary['by_hop'])
    fig,ax=plt.subplots(figsize=(8,4.5))
    x=np.arange(len(hops));barw=.8/len(arms)
    for j,c in enumerate(arms):
        vals=[100*summary['by_hop'][h]['conditions'][c]['f1'] for h in hops]
        ax.bar(x-.4+barw*(j+.5),vals,width=barw,label=c,color=colors[j])
    ax.set_xticks(x,[f'{h}-hop (N={summary["by_hop"][h]["n"]})' for h in hops])
    ax.set_ylabel('Mean F1 (%)');ax.set_ylim(0,100);ax.set_title('Accuracy by hop count');ax.legend(fontsize=8)
    save('03_by_hop','Mean F1 by reasoning depth')

    # 4: mean paired differences and bootstrap CI (only F1)
    comparisons=summary['comparisons']
    fig,ax=plt.subplots(figsize=(9,max(3,1.0*len(comparisons)+1.5)))
    names=list(comparisons)
    for j,name in enumerate(names):
        stat=comparisons[name]['f1'];d=stat['mean_difference']
        lo,hi=stat['ci95'];ax.plot([lo,hi],[j,j],color='#225ea8',linewidth=2)
        ax.plot([d],[j],marker='o',color='#225ea8')
    ax.axvline(0,color='#555555',linestyle='--');ax.set_yticks(range(len(names)),names)
    ax.set_xlabel('Mean paired F1 difference (95% bootstrap CI)');ax.set_title('Uncertainty in agent comparisons')
    save('04_paired_ci','Paired F1 differences with uncertainty')

    # 5: latency box plot
    fig,ax=plt.subplots(figsize=(8,4.5))
    vals=[[r[c]['wall_seconds'] for _,r in sorted(by_id.items())] for c in arms]
    ax.boxplot(vals,showfliers=True)
    ax.set_xticks(range(1,len(arms)+1),arms)
    ax.set_ylabel('Wall-clock seconds/question');ax.set_title('Latency distributions')
    save('05_latency','Wall-clock latency distributions')

    # 6: disagreements (observed, not human cause categories)
    if {'baseline','sufficiency'}.issubset(arms):
        counts=[0,0,0,0]
        for row in by_id.values():
            b,s=int(row['baseline']['em']),int(row['sufficiency']['em'])
            idx={(1,1):0,(1,0):1,(0,1):2,(0,0):3}[(b,s)];counts[idx]+=1
        fig,ax=plt.subplots(figsize=(8,4.5))
        labels=['Both correct','Baseline only','Sufficiency only','Both incorrect']
        ax.bar(labels,counts,color=['#5a9d72','#225ea8','#d95f02','#888888'])
        ax.set_ylabel('Questions');ax.set_title('Paired EM outcomes (not causal failure types)')
        ax.tick_params(axis='x',labelrotation=15)
        save('06_disagreement','Paired exact-match disagreement counts')

    # Optional retrieval histogram
    fig,ax=plt.subplots(figsize=(8,4.5))
    for c,col in zip(arms,colors):
        counts=[sum(int(row[c]['retrieval_calls'])==k for row in by_id.values()) for k in (1,2,3)]
        ax.plot([1,2,3],counts,'o-',label=c,color=col)
    ax.set_xticks([1,2,3]);ax.set_xlabel('Retrieval calls');ax.set_ylabel('Questions');ax.legend(fontsize=8)
    ax.set_title('Retrieval-count distributions')
    save('07_retrieval_distribution','Number of calls across questions')

    # Optional sequence stability (frozen sorted ID order; not independent replications)
    if len(by_id)>=5:
        fig,ax=plt.subplots(figsize=(8,4.5))
        sorted_ids=sorted(by_id)
        for c,col in zip(arms,colors):
            f1=np.asarray([by_id[i][c]['f1'] for i in sorted_ids])
            k=np.arange(1,len(f1)+1)
            ax.plot(k,np.cumsum(f1)/k,label=c,color=col)
        ax.set_xlabel('Number of included questions (sorted IDs)');ax.set_ylabel('Running mean F1')
        ax.legend(fontsize=8);ax.set_title('Descriptive sample-size stability, not independent runs')
        save('08_stability','Nested cumulative mean F1')

    # Plot validated, manually reviewed causes if a human has labeled traces.
    review=results.parent/'failure_review.csv'
    if review.exists():
        with review.open(encoding='utf-8',newline='') as fp:
            labels=[r.get('human_failure_category','').strip() for r in csv.DictReader(fp)]
        distribution=Counter(c for c in labels if c)
        if distribution:
            fig,ax=plt.subplots(figsize=(9,4.5))
            ax.bar(list(distribution),list(distribution.values()),color='#6a51a3')
            ax.set_ylabel('Manually reviewed traces');ax.set_title('Human-coded failure categories')
            ax.tick_params(axis='x',labelrotation=20)
            save('09_failure_types','Human-labeled failure mechanisms; only reviewed cases')

    manifest={'source_jsonl':str(results),'source_sha256':hashlib.sha256(results.read_bytes()).hexdigest(),
              'n':summary['n'], 'config_sha256':next(iter(next(iter(by_id.values())).values())).get('config_sha256'),
              'corpus_sha256':next(iter(next(iter(by_id.values())).values())).get('corpus_sha256'),
              'figures':entries,'note':'All plots are derived from the same validated paired results'}
    (output/'figures_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Created {len(entries)} figures as PNG/SVG: {output}',flush=True)
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('--output',required=True)
    a=p.parse_args();render(a.results,a.output)
