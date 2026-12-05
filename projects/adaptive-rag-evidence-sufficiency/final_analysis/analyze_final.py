import argparse,json,sys,hashlib,csv,collections, pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--run',default='final_v6');p.add_argument('--scope',choices=['all','primary','stress'],default='all');p.add_argument('--output',default='final_analysis/output');a=p.parse_args();root=pathlib.Path(a.project).resolve();out=pathlib.Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(root))
from src.data import row_id,make_corpus,docs_from_example
from src.evaluation import normalize_answer,token_f1
rdir=root/'results'/a.run; m=json.loads((rdir/'run_manifest.json').read_text()); split=json.loads((rdir/'split_manifest.json').read_text()); rows=[json.loads(l) for l in (rdir/'results.jsonl').read_text().splitlines()]; sources={row_id(h,r):r for h in m['configuration']['hops'] for r in map(json.loads,(root/f'data/{h}hop_inference.jsonl').read_text().splitlines())}; ids=m['question_ids']; corpus=make_corpus([{'data':sources[i]} for i in ids],{},42,200,str(root/'data/wikitext_candidates.json')); digest=hashlib.sha256(json.dumps(corpus,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest();assert digest==json.loads((rdir/'corpus_sha256.json').read_text())['sha256']; assert len(rows)==3*len(ids) and len(ids)==m['sample_size']; assert len(set(ids))==len(ids)
if a.run=='final_v6': assert len(ids)==473 and collections.Counter(r['hop_level'] for r in rows)=={2:939,3:228,4:252}
if a.scope!='all':
 rows=[r for r in rows if (r['hop_level']==4)==(a.scope=='stress')]; keep={r['id'] for r in rows};ids=[i for i in ids if i in keep]
n=len(ids)
assert n>0
for h in m['configuration']['hops']:
 assert hashlib.sha256((root/f'data/{h}hop_inference.jsonl').read_bytes()).hexdigest()==m['source_sha256'][str(h)]
for r in rows:
 assert r['config_sha256']==m['configuration_sha256'] and r['corpus_sha256']==digest
 assert r['retrieval_calls']==len(r['trace']) and 1<=r['retrieval_calls']<=3
 assert r['question']==sources[r['id']]['final_question']
arms=['baseline','sufficiency','retrieval_matched']; names=['Baseline','Sufficiency','Matched']; group={}; audit=[]; metrics={};
for r in rows:
 i=r['id']; c=r['condition']; assert c not in group.setdefault(i,{}); group[i][c]=r; gold=set(docs_from_example(sources[i])); seen=set(); first_full=None; no_new=0
 for j,t in enumerate(r['trace'],1):
  new=set(t['doc_ids'])-seen; assert len(new)==t['new_docs_added']; no_new+=not new; seen.update(t['doc_ids']); assert t['support_hit_in_topk']==any(corpus[k] in gold for k in t['doc_ids']);
  if gold<=set(corpus[k] for k in seen) and first_full is None:first_full=j
 hit=len(gold & set(corpus[k] for k in seen)); abst=r['forced_answer_format']=='insufficient_evidence'; forced=r['forced_raw_output'] is not None; wrong=not r['em']; last=r['trace'][-1]['parsed_action']; cap=r['matched_budget'] if c==arms[2] else 3
 assert max(float(normalize_answer(r['prediction'])==normalize_answer(x)) for x in r['accepted_answers'])==r['em']; assert abs(max(token_f1(r['prediction'],x) for x in r['accepted_answers'])-r['f1'])<1e-12
 category='correct' if not wrong else ('abstention' if abst else 'incorrect_full_support' if hit==len(gold) else 'incorrect_partial_support' if hit else 'incorrect_no_support')
 audit.append(dict(id=i,condition=c,hop=r['hop_level'],question=r['question'],gold=r['gold_answer'],prediction=r['prediction'],em=r['em'],f1=r['f1'],category=category,required_docs=len(gold),support_docs_hit=hit,full_support=hit==len(gold),first_full_step=first_full,retrievals=r['retrieval_calls'],no_new_calls=no_new,continued_after_full=first_full is not None and first_full<r['retrieval_calls'],forced=forced,abstention=abst,parse_events=r['parse_failures'],budget_search=forced and last=='SEARCH' and r['retrieval_calls']==cap,early_answer_incomplete=last=='ANSWER' and r['retrieval_calls']<cap and hit<len(gold),last_action=last,queries=json.dumps([t['query'] for t in r['trace']],ensure_ascii=False),retrieved_ids=json.dumps([t['doc_ids'] for t in r['trace']]),raw_outputs=json.dumps([t['raw_model_output'] for t in r['trace']],ensure_ascii=False),forced_raw=r['forced_raw_output'],human_category='',reviewer_notes=''))
assert set(group)==set(ids) and all(set(v)==set(arms) for v in group.values()); assert all(v[arms[1]]['retrieval_calls']==v[arms[2]]['retrieval_calls'] for v in group.values())
for c in arms:
 rr=[r for r in rows if r['condition']==c]; aa=[r for r in audit if r['condition']==c]; d={k:float(np.mean([r[k] for r in rr])) for k in ['em','f1','retrieval_calls','llm_calls','input_tokens','output_tokens','wall_seconds']};d.update({k:sum(r[k] for r in aa) for k in ['full_support','no_new_calls','continued_after_full','forced','abstention','parse_events','budget_search','early_answer_incomplete']});d['categories']=dict(collections.Counter(r['category'] for r in aa));d['abstain_full']=sum(r['abstention'] and r['full_support'] for r in aa);d['wrong_full']=sum(not r['em'] and r['full_support'] for r in aa);d['support_hit']=sum(r['support_docs_hit']>0 for r in aa);d['parse_types']={k:sum(r['parse_failure_types'][k] for r in rr) for k in ['decision','query','forced_answer']};metrics[c]=d
paired={}; order=sorted(ids); hops=np.array([group[i][arms[0]]['hop_level'] for i in order]); rng=np.random.default_rng(42); idx=np.concatenate([rng.choice(np.flatnonzero(hops==h),(10000,int(sum(hops==h))),replace=True) for h in sorted(set(hops))],axis=1)
for x,y in [(1,0),(2,0),(1,2)]:
 k=f'{x}-{y}'; d={};
 for metric in ['em','f1']:
  v=np.array([group[i][arms[x]][metric]-group[i][arms[y]][metric] for i in order]);d[metric]=[float(v.mean()),*np.percentile(v[idx].mean(axis=1),[2.5,97.5]).tolist()];
  if metric=='em':d['wins']=int(sum(v>0));d['losses']=int(sum(v<0));d['p']=binomtest(d['wins'],d['wins']+d['losses']).pvalue if d['wins']+d['losses'] else 1.0
 paired[k]=d
last=0
for j,k in enumerate(sorted(paired,key=lambda k:paired[k]['p'])):last=max(last,min(1,paired[k]['p']*(3-j)));paired[k]['holm']=last
am={(r['id'],r['condition']):r for r in audit}; disagreements={}
for x in [0,2]:
 subset=[am[i,arms[1]] for i in ids if group[i][arms[x]]['em'] and not group[i][arms[1]]['em']];disagreements[names[x]]={'n':len(subset),'categories':dict(collections.Counter(r['category'] for r in subset)),'full_support':sum(r['full_support'] for r in subset),'abstain_full':sum(r['abstention'] and r['full_support'] for r in subset),'parse':sum(r['parse_events']>0 for r in subset)}
with (out/'failure_indicators.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows(audit)
with (out/'paired_disagreements.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows([r for r in audit if r['condition']==arms[1] and not r['em'] and any(group[r['id']][c]['em'] for c in [arms[0],arms[2]])])
textnorm=lambda s:' '.join(s.split()).casefold(); dev=set(split['development_ids']); assert not dev&set(ids); overlap=set(textnorm(sources[i]['final_question']) for i in dev)&set(textnorm(sources[i]['final_question']) for i in ids); summary=dict(n=n,scope=a.scope,run=a.run,metrics=metrics,paired=paired,disagreements=disagreements,corpus_hash=digest,development_text_overlap=len(overlap),source_hashes={str(h):hashlib.sha256((root/f'data/{h}hop_inference.jsonl').read_bytes()).hexdigest() for h in m['configuration']['hops']});(out/'summary.json').write_text(json.dumps(summary,indent=2));
colors=['#426b91','#b65c32','#087f80'];plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
def bars(keys,labels,scale,name,ylabel):
 fig,ax=plt.subplots(figsize=(7.5,3.5));x=np.arange(len(keys));
 for j,c in enumerate(arms):
  b=ax.bar(x+(j-1)*.24,[metrics[c][k]*scale for k in keys],.23,label=names[j],color=colors[j]);ax.bar_label(b,fmt='%.1f',padding=3,fontsize=9)
 ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.18),frameon=False);ax.set_ylim(0,ax.get_ylim()[1]*1.15);save(fig,name)
bars(['em','f1'],['Exact Match','Token F1'],100,'accuracy','Mean score (%)');bars(['forced','abstention','full_support'],['Forced answer','Abstention','All support retrieved'],1,'diagnostics',f'Questions (out of {n})');
fig,ax=plt.subplots(figsize=(7.5,3.4));
for j,(k,label) in enumerate(zip(['1-0','2-0','1-2'],['Sufficiency − Baseline','Matched − Baseline','Sufficiency − Matched'])):
 v,l,h=np.array(paired[k]['f1'])*100;ax.errorbar(v,j,xerr=[[v-l],[h-v]],fmt='o',capsize=5,color=colors[1] if v<0 else colors[2]);ax.text(v,j-.16,f'{v:+.2f}',ha='center',fontsize=10)
ax.axvline(0,color='gray',ls='--');ax.set_yticks(range(3),['Sufficiency − Baseline','Matched − Baseline','Sufficiency − Matched']);ax.set_ylim(2.5,-.5);ax.set_xlabel('Mean paired F1 difference (percentage points)');ax.set_title('Negative: first condition worse  |  Positive: first condition better',fontsize=10);save(fig,'paired_f1')
fig,ax=plt.subplots(figsize=(7.5,3.5)); x=np.arange(3); total=[sum(r['retrieval_calls'] for r in rows if r['condition']==c) for c in arms]; nn=[metrics[c]['no_new_calls'] for c in arms];ax.bar(x,np.array(total)-nn,color='#426b91',label='Adds ≥1 new document');ax.bar(x,nn,bottom=np.array(total)-nn,color='#b65c32',label='Adds no new documents');
for j in range(3):ax.text(j,total[j]+12,f'{nn[j]/total[j]:.1%} no-new',ha='center',fontsize=10)
ax.set_xticks(x,names);ax.set_ylabel('Retrieval calls (total)');ax.set_ylim(0,max(total)*1.22);ax.legend(frameon=False,loc='upper center',ncol=2);save(fig,'retrieval')
fig,ax=plt.subplots(figsize=(7.5,3.6));cats=['correct','abstention','incorrect_full_support','incorrect_partial_support','incorrect_no_support'];bottom=np.zeros(3);labels=['EM correct','Abstention','Wrong: all support','Wrong: partial support','Wrong: no support'];
for k,l,col in zip(cats,labels,['#087f80','#b65c32','#d9a441','#7796b4','#777777']):
 vals=[metrics[c]['categories'].get(k,0) for c in arms];ax.bar(range(3),vals,bottom=bottom,label=l,color=col);bottom+=vals
ax.set_xticks(range(3),names);ax.set_ylabel(f'Questions (out of {n})');ax.legend(ncol=2,fontsize=9,frameon=False,bbox_to_anchor=(.5,1.27),loc='upper center');save(fig,'failure')
print(json.dumps(summary,indent=2))
