"""Prepare the final dataset and 200-distractor corpus before any GPU inference."""
import argparse
from pathlib import Path
import json
import yaml
from build_distractors import make_candidates, validate_frozen
from run_experiments import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--config', default='config/final.yaml')
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if cfg.get('split') != 'heldout' or not cfg.get('distractor_file'):
        raise ValueError('Provide a held-out configuration with distractor_file')
    path = Path(cfg['distractor_file'])
    if not path.exists():
        if not args.download:
            raise FileNotFoundError(f'{path} missing. Re-run with --download')
        make_candidates(path, count=1000, seed=int(cfg['seed']))
    if not validate_frozen(path):
        raise ValueError('Frozen candidate file or manifest missing: run with --download')
    print('Running full corpus preflight (no embedding or LLM loads)', flush=True)
    run(args.config, download=args.download, dry_run=True)
    print('PASS: final corpus can be constructed with 200 distractors', flush=True)


if __name__ == '__main__':
    main()
