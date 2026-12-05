"""Offline integration tests: no internet, no GPU, no model downloads."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from build_distractors import make_candidates, validate_frozen
from analyze_results import analyze, export_failure_review, read_grouped
from visualize_results import render
import main


def fixture_rows(path, n=6, matched=True):
    with Path(path).open('w', encoding='utf-8') as f:
        for i in range(n):
            for cond in ('baseline','sufficiency','retrieval_matched'):
                r = dict(id=f'question{i:03}', hop_level=2 if i%2==0 else 3,
                    condition=cond,em=float((i+int(cond!='baseline'))%3==0),
                    f1=float((i+int(cond!='baseline'))%5)/5,
                    retrieval_calls=(1 if cond=='baseline' else 2),
                    llm_calls=2, input_tokens=100, output_tokens=10,
                    llm_seconds=0.2, retrieval_seconds=0.02, wall_seconds=0.4+i*0.01,
                    parse_failures=0, prediction='x', gold_answer='y', question='q',
                    trace=[{'retrieval_no':1,'query':'q'}],
                    config_sha256='conf',corpus_sha256='corp')
                if cond=='retrieval_matched' and not matched:
                    r['retrieval_calls']=3
                f.write(json.dumps(r)+'\n')


class DistractorTests(unittest.TestCase):
    def test_existing_frozen_pool_reused_without_network(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'pool.json'
            from build_distractors import sha256
            p.write_text(json.dumps(['doc one','doc two']),encoding='utf-8')
            p.with_name('pool.manifest.json').write_text(json.dumps({'sha256':sha256(p),'count':2}))
            with patch.dict(sys.modules, {'datasets':None}):
                result=make_candidates(p,count=2)
            self.assertEqual(result['count'],2)
            self.assertTrue(validate_frozen(p,2))

    def test_frozen_manifest_rejects_modified_content(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'pool.json'
            p.write_text(json.dumps(['A','B']))
            p.with_name('pool.manifest.json').write_text(json.dumps({'sha256':'invalid','count':2}))
            with self.assertRaisesRegex(ValueError,'hash'):
                validate_frozen(p,2)


class AnalysisV4Tests(unittest.TestCase):
    def test_all_metrics_and_figures(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'results.jsonl';fixture_rows(path)
            info=analyze(path)
            self.assertEqual(info['n'],6)
            self.assertIn('2',info['by_hop']);self.assertIn('3',info['by_hop'])
            self.assertIn('output_tokens',info['comparisons']['sufficiency_minus_baseline'])
            self.assertEqual(export_failure_review(path,Path(d)/'failure_review.csv'),6)
            manifest=render(path,Path(d)/'figures')
            self.assertEqual(len(manifest['figures']),8)
            for row in manifest['figures']:
                self.assertTrue((Path(d)/'figures'/row['files'][0]).exists())
                self.assertTrue((Path(d)/'figures'/row['files'][1]).exists())

    def test_mismatched_retrieval_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'results.jsonl';fixture_rows(path,matched=False)
            with self.assertRaisesRegex(ValueError,'Control does not match'):
                read_grouped(path)

    def test_duplicate_pairs_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'results.jsonl';fixture_rows(path)
            with path.open('a') as f:f.write(path.read_text().splitlines()[0]+'\n')
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                read_grouped(path)


class RunnerTests(unittest.TestCase):
    def test_small_subprocess_finishes_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(main,'PROJECT',Path(d)):
                main.run_command([sys.executable,'-c','print("healthy_exit")'],'test_exit',timeout=10)
                self.assertIn('healthy_exit',(Path(d)/'logs'/'test_exit.log').read_text())

    def test_timeout_stops_process(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(main,'PROJECT',Path(d)):
                with self.assertRaisesRegex(RuntimeError,'timeout'):
                    main.run_command([sys.executable,'-c','import time;time.sleep(5)'],'test_timeout',timeout=.05)

    def test_legacy_orchestration_rejected_in_v6(self):
        from contextlib import redirect_stderr
        from io import StringIO
        for mode in ('full', 'all'):
            with self.subTest(mode=mode), \
                 patch.object(main,'verify') as verify,patch.object(main,'prepare') as prep, \
                 patch.object(main,'preflight') as pre,patch.object(main,'smoke') as smoke, \
                 patch.object(main,'experiment') as ex,patch.object(main,'analyze') as ana, \
                 patch.object(main,'visualize') as vis,patch.object(main,'export') as exp, \
                 patch.object(sys,'argv',['main.py','--mode',mode]), \
                 redirect_stderr(StringIO()) as err:
                with self.assertRaises(SystemExit) as raised:
                    main.main()
                self.assertEqual(raised.exception.code,2)
                self.assertIn('V6: use docs/V6_EXECUTION.md',err.getvalue())
                for mock in (verify,prep,pre,smoke,ex,ana,vis,exp):
                    mock.assert_not_called()

if __name__=='__main__':unittest.main()
