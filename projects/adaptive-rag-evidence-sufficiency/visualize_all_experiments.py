"""CPU-only plots from raw results and rounded historical logs."""
import re,json
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def render(root, audit, output):
    root=Path(root); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'): fig.savefig(output/f'{name}.{ext}',dpi=160)
        plt.close(fig)
    logs=root.parent/'logs'; data={}
    for name,pattern in [('60Q','*reconstructed_60*'),('150Q','*reconstructed_150*'),('CoT 150Q','*cot_150*'),('4-hop 49Q','*stress_4hop*')]:
        files=list(logs.glob(pattern)); groups=defaultdict(list)
        if files:
            for m in re.finditer(r'(\d+)/(\d+) (\w+) EM=(\d+) F1=([\d.]+) retrievals=(\d+) .*?wall_s=([\d.]+)',files[0].read_text()):
                i,n,c,e,f,r,w=m.groups(); groups[c].append([float(e),float(f),float(r),float(w)])
            data[name]={c:np.mean(v,axis=0).tolist() for c,v in groups.items()}
    rows=[json.loads(l) for l in (root/'results.jsonl').read_text().splitlines()]; groups=defaultdict(list)
    for r in rows: groups[r['condition']].append([r['em'],r['f1'],r['retrieval_calls'],r['wall_seconds']])
    data['Final '+str(audit['n'])+'Q']={c:np.mean(v,axis=0).tolist() for c,v in groups.items()}
    for j,label in enumerate(['EM','F1','Retrieval calls','Latency (s)']):
        fig,ax=plt.subplots(figsize=(9,4)); names=list(data); arms=sorted({c for v in data.values() for c in v}); x=np.arange(len(names)); width=.8/len(arms)
        for k,c in enumerate(arms): ax.bar(x+(k-(len(arms)-1)/2)*width,[data[n].get(c,[np.nan]*4)[j] for n in names],width,label=c)
        ax.set_xticks(x,names); ax.set_ylabel(label); ax.legend(fontsize=8); ax.set_title('Historical logs rounded; final raw results; development not independent'); save(fig,'cross_'+str(j))
    d=audit['diagnostics']; names=list(d)
    for key,num,den in [('parsing','parse_evaluations','evaluations'),('redundancy','no_new_calls','calls')]:
        fig,ax=plt.subplots(figsize=(7,4)); ax.bar(names,[100*d[c][num]/d[c][den] for c in names]); ax.set_ylabel('%'); ax.set_ylim(0,100); ax.set_title(key+' — final evaluation'); save(fig,key)
    for metric in ('em','f1'):
        fig,ax=plt.subplots(figsize=(9,4)); p=audit['paired']; names=list(p); vals=[p[k][metric]['difference']*100 for k in names]; ci=np.array([p[k][metric]['ci95'] for k in names])*100; ax.errorbar(vals,range(len(names)),xerr=[np.array(vals)-ci[:,0],ci[:,1]-np.array(vals)],fmt='o'); ax.axvline(0,color='gray'); ax.set_yticks(range(len(names)),names); ax.set_xlabel('Percentage-point difference (95% stratified paired CI)'); save(fig,'paired_'+metric)
    (output/'chart_data.json').write_text(json.dumps(data,indent=2))
