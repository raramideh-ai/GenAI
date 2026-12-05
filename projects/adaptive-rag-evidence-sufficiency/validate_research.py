import argparse,json
from pathlib import Path
from validation.validate_sampling import audit as sampling, guard
from validation.validate_statistics import audit as statistics
from visualize_all_experiments import render
from visualize_results import render as original_render

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',default='results_v4/final_heldout'); p.add_argument('--output',default='audit_v5'); p.add_argument('--data-dir'); a=p.parse_args(); root=Path(a.results); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); answers=None
    if a.data_dir:
        import hashlib
        from src.data import load_sources,build_splits
        from src.evaluation import accepted_answers
        m=json.loads((root/'run_manifest.json').read_text()); hops=tuple(m['configuration']['hops'])
        for h in hops:
            if hashlib.sha256((Path(a.data_dir)/f'{h}hop_inference.jsonl').read_bytes()).hexdigest()!=m['source_sha256'][str(h)]: raise ValueError('Source hash mismatch')
        dev,test=build_splits(load_sources(a.data_dir,hops),m['configuration']['seed']); guard(dev,test); answers={x['id']:accepted_answers(x['data']) for x in dev+test}
    s=sampling(root); t=statistics(root,answers)
    for name,obj in [('sampling',s),('statistics',t)]: (out/f'{name}.json').write_text(json.dumps(obj,indent=2))
    render(root,t,out/'consolidated'); original_render(root/'results.jsonl',out/'original_figures')
    if (root/'figures').exists():
        from PIL import Image, ImageChops
        checks={}
        for old in (root/'figures').glob('*.png'):
            new=out/'original_figures'/old.name
            if new.exists():
                x,y=Image.open(old).convert('RGB'),Image.open(new).convert('RGB'); checks[old.name]=x.size==y.size and ImageChops.difference(x,y).getbbox() is None
        (out/'figure_reproduction.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps({'sampling':s,'records':t['records'],'errors':t['errors'],'score_unverifiable':t['score_unverifiable'],'score_mismatches':t['score_mismatches'],'statistics_reproduction':t['statistics_reproduction']},indent=2))
    if not s['passed'] or t['errors'] or t['score_mismatches']: raise SystemExit(1)
if __name__=='__main__': main()
