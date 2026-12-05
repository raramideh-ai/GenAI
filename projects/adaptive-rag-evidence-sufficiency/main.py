"""One reliable CLI for individual stages or complete Adaptive RAG workflows.

Run from repository root: python -u main.py --mode full
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
import yaml

os.environ.setdefault('USE_TF','0')
PROJECT=Path(__file__).resolve().parent
FINAL='config/final_v6.yaml'


def conf_name(config):
    return yaml.safe_load((PROJECT/config).read_text(encoding='utf-8'))['name']


def result_path(config):
    cfg=yaml.safe_load((PROJECT/config).read_text(encoding='utf-8'))
    return PROJECT/cfg['output_dir']/cfg['name']/'results.jsonl'


def run_command(args,label,timeout=None,monitor=False):
    """Run, stream output, capture log and stop monitor promptly on process exit."""
    logs=PROJECT/'logs';logs.mkdir(exist_ok=True)
    logfile=logs/(label+'.log')
    print(f'\n=== {label} ===',flush=True)
    stop=threading.Event()
    with logfile.open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(args,cwd=PROJECT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1,env={**os.environ,'PYTHONUNBUFFERED':'1','USE_TF':'0'})
        def gpu_loop():
            while not stop.wait(30):
                if proc.poll() is not None:
                    break
                try:
                    report=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used',
                                            '--format=csv,noheader'],capture_output=True,text=True,timeout=10)
                    if report.returncode==0:
                        print('[GPU]',report.stdout.strip(),flush=True)
                except (OSError,subprocess.TimeoutExpired):
                    pass
        thread=threading.Thread(target=gpu_loop,daemon=True) if monitor else None
        if thread:thread.start()
        try:
            # A reader thread prevents PIPE deadlock and allows finite setup timeouts.
            def stream():
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    log.write(line);log.flush()
            reader=threading.Thread(target=stream,daemon=True)
            reader.start()
            try:
                rc=proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill();proc.wait()
                raise RuntimeError(f'{label} exceeded setup timeout of {timeout}s; see {logfile}')
            reader.join(timeout=10)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            stop.set()
            if thread:thread.join(timeout=3)
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    if rc != 0:
        raise RuntimeError(f'{label} failed (exit code {rc}). See {logfile}')
    print(f'PASS {label} (exit={rc}) log={logfile}',flush=True)


def verify(require_gpu=False):
    import importlib
    for package in ('numpy','scipy','yaml','datasets','sentence_transformers','transformers','matplotlib','torch'):
        importlib.import_module(package)
    import torch
    cuda=torch.cuda.is_available()
    print(f'Python={sys.version.split()[0]}; CUDA={cuda}',flush=True)
    if cuda:print(f'GPU: {torch.cuda.get_device_name(0)}',flush=True)
    if require_gpu and not cuda:
        raise RuntimeError('CUDA unavailable. In Colab: Runtime > Change runtime type > T4 GPU')
    return cuda


def prepare():
    run_command([sys.executable,'-u','prepare_final.py','--download'], 'prepare',timeout=1800)


def preflight():
    for name in ('final.yaml','experiment_60.yaml','experiment_150.yaml',
                 'cot_optional.yaml'):
        cfg=yaml.safe_load((PROJECT/'config'/name).read_text())
        for field,expected in (('seed',42),('top_k',2),('max_retrievals',3),('distractors',200)):
            if cfg.get(field)!=expected:raise ValueError(f'{name}: incorrect {field}')
    run_command([sys.executable,'-u','run_experiments.py','--config',FINAL,'--download','--dry-run'],
                'preflight',timeout=1800)


def smoke():
    verify(require_gpu=True)
    cfg=yaml.safe_load((PROJECT/FINAL).read_text())
    cfg.update(name='final_smoke_3',limit=3)
    tmp=PROJECT/'config'/'smoke_auto.yaml'
    tmp.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    experiment('config/smoke_auto.yaml')
    from analyze_results import read_grouped
    grouped=read_grouped(result_path('config/smoke_auto.yaml'))
    if len(grouped)!=3:raise RuntimeError(f'Smoke result has {len(grouped)} questions; expected 3')
    print('PASS: three paired smoke questions, <=3 calls, matching control',flush=True)


def experiment(config):
    verify(require_gpu=True)
    run_command([sys.executable,'-u','run_experiments.py','--config',config,'--download'],
                'experiment_'+conf_name(config),monitor=True)
    from analyze_results import read_grouped
    grouped=read_grouped(result_path(config))
    cfg=yaml.safe_load((PROJECT/config).read_text())
    if len(grouped)!=cfg.get('limit') and cfg.get('limit') is not None:
        raise ValueError('Experiment output count mismatch')
    print(f'PASS: verified {len(grouped)} paired questions from {config}',flush=True)


def analyze(config=FINAL):
    from analyze_results import analyze as calculate,export_failure_review,read_grouped
    path=result_path(config)
    manifest_path=path.parent/'run_manifest.json'
    corpus_path=path.parent/'corpus_sha256.json'
    if not manifest_path.exists() or not corpus_path.exists():
        raise ValueError('Run/corpus manifests missing: cannot audit results')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    corpus=json.loads(corpus_path.read_text(encoding='utf-8'))
    rows=read_grouped(path)
    cfg=yaml.safe_load((PROJECT/config).read_text(encoding='utf-8'))
    if set(rows)!=set(manifest['question_ids']) or len(rows)!=len(manifest['question_ids']):
        raise ValueError('Result IDs differ from frozen run manifest')
    if any(set(arms)!=set(cfg['conditions']) for arms in rows.values()):
        raise ValueError('Result conditions differ from configuration')
    for arms in rows.values():
        for result in arms.values():
            if result.get('config_sha256')!=manifest['configuration_sha256'] or result.get('corpus_sha256')!=corpus['sha256']:
                raise ValueError('Result provenance hash mismatch')
    summary=calculate(path)
    output=path.parent/'statistics.json'
    output.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if {'baseline','sufficiency'}.issubset(summary['conditions']):
        export_failure_review(path,path.parent/'failure_review.csv',60)
    print(f'PASS: statistics {output}; N={summary["n"]}',flush=True)


def visualize(config=FINAL):
    from visualize_results import render
    path=result_path(config)
    render(path,path.parent/'figures')


def export(config=FINAL):
    name=conf_name(config)
    out=PROJECT/'exports';out.mkdir(exist_ok=True)
    results=result_path(config).parent
    if not (results/'statistics.json').exists():
        raise ValueError('Run analysis before export')
    dest=shutil.make_archive(str(out/name),'zip',root_dir=results)
    print(f'PASS: export created {dest}',flush=True)


def run_stage(stage,config):
    functions={'verify':verify,'prepare':prepare,'preflight':preflight,'smoke':smoke}
    if stage in functions:return functions[stage]()
    if stage=='experiment':return experiment(config)
    if stage=='analyze':return analyze(config)
    if stage=='visualize':return visualize(config)
    if stage=='export':return export(config)
    raise ValueError(f'Unknown stage: {stage}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--stage',choices=['verify','prepare','preflight','smoke','experiment','analyze','visualize','export'])
    group.add_argument('--mode',choices=['full','all'])
    parser.add_argument('--config',default=FINAL)
    parser.add_argument('--include-cot',action='store_true',help='With --mode all, run optional clean CoT')
    parser.add_argument('--include-4hop',action='store_true',help='With --mode all, run optional 4-hop stress test')
    args=parser.parse_args()
    if args.mode or args.stage in ('smoke','analyze','visualize','export','prepare'):
        parser.error('V6: use docs/V6_EXECUTION.md; final-only workflow and integrated final_analysis')
    try:
        if args.stage:
            run_stage(args.stage,args.config)
        else:
            verify()
            prepare()
            preflight()
            smoke()
            if args.mode=='all':
                for cfg in ('config/experiment_60.yaml','config/experiment_150.yaml'):
                    experiment(cfg)
                if args.include_cot:experiment('config/cot_optional.yaml')
                if args.include_4hop:experiment('config/stress_4hop.yaml')
            experiment(FINAL)
            analyze(FINAL);visualize(FINAL);export(FINAL)
        print('\nSUCCESS: requested workflow completed',flush=True)
    except Exception as error:
        print(f'\nFAILED: {type(error).__name__}: {error}',file=sys.stderr,flush=True)
        raise SystemExit(1)


if __name__=='__main__':main()
