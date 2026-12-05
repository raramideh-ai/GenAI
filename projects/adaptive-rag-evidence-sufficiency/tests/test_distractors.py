"""CPU-only regression tests for final distractor pool, frozen corpus and validation."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_distractors import candidate_passages
from src.data import make_corpus
from run_experiments import run


class TestDistractorBuild(unittest.TestCase):
    def setUp(self):
        self.items = [
            {'data': {'final_question': 'q1', 'hop_1': {'doc': 'Document A'}}},
            {'data': {'final_question': 'q2', 'hop_1': {'doc': 'Document B'}}}
        ]
        self.sources = {2: []}

    def test_frozen_external_pool_selects_exactly_200(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pool.json'
            docs = ['Document A', 'document   B', 'Document A'] + [f'External document {i}' for i in range(250)]
            path.write_text(json.dumps(docs), encoding='utf-8')
            result1 = make_corpus(self.items, self.sources, 42, 200, external_path=path)
            result2 = make_corpus(self.items, self.sources, 42, 200, external_path=path)
            self.assertEqual(result1, result2)
            self.assertEqual(len(result1), 202)
            self.assertEqual(len(set(result1)), 202)
            self.assertIn('Document A', result1)
            self.assertIn('Document B', result1)
            self.assertNotIn('document   B', result1)

    def test_pool_shortage_fails_before_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pool.json'
            path.write_text(json.dumps(['Document A'] + [f'd{i}' for i in range(10)]))
            with self.assertRaisesRegex(ValueError, 'Only 10 distractors'):
                make_corpus(self.items, self.sources, 42, 200, external_path=path)

    def test_pool_file_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pool.json'
            path.write_text(json.dumps(['ok', 123]))
            with self.assertRaisesRegex(ValueError, 'list of strings'):
                make_corpus(self.items, self.sources, 42, 1, external_path=path)

    def test_historical_path_unchanged(self):
        sources = {2: [{'hop_1': {'doc': f'd{i}'}} for i in range(210)]}
        corpus = make_corpus(self.items, sources, 42, 200)
        self.assertEqual(len(corpus), 202)

    def test_candidate_determinism(self):
        rows = [{'text': f'An encyclopedic paragraph about a distinct topic number {i}. ' + 'This is informative text. '*20} for i in range(16)]
        rows += [{'text': 'short'}, {'text': '= HEADER ='}]
        a = candidate_passages(rows, 5, seed=42)
        b = candidate_passages(rows, 5, seed=42)
        self.assertEqual(a,b)
        self.assertEqual(len(set(a)), 5)


if __name__ == '__main__':
    unittest.main()

class FullRunnerPreflightTests(unittest.TestCase):
    def test_final_dry_run_checks_corpus_without_loading_gpu(self):
        import hashlib
        import yaml
        from src.data import build_splits

        class FakeDataset(list):
            def shuffle(self, seed):
                import random
                shuffled = list(self)
                random.Random(seed).shuffle(shuffled)
                return FakeDataset(shuffled)

        sources = {
            2: FakeDataset([{'final_question': f'2-{i}', 'final_answer': str(i),
                             'hop_1': {'doc': f'gold2-{i}'}} for i in range(90)]),
            3: FakeDataset([{'final_question': f'3-{i}', 'final_answer': str(i),
                             'hop_1': {'doc': f'gold3-{i}'}} for i in range(40)])
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool = root / 'candidates.json'
            pool.write_text(json.dumps([f'Wiki passage {i}' for i in range(240)]))
            (root / 'candidates.manifest.json').write_text(json.dumps({
                'sha256': __import__('hashlib').sha256(pool.read_bytes()).hexdigest()}))
            cfg = {'name': 'final_fake', 'split': 'heldout', 'hops': [2,3],
                   'data_dir': str(root / 'data'), 'output_dir': str(root / 'results'),
                   'seed': 42, 'conditions': ['baseline','sufficiency','retrieval_matched'],
                   'max_retrievals': 3, 'top_k': 2, 'distractors': 200,
                   'distractor_file': str(pool)}
            config = root / 'config.yaml'
            config.write_text(yaml.safe_dump(cfg))
            import io
            from contextlib import redirect_stdout
            with patch('run_experiments.load_sources', return_value=sources):
                with redirect_stdout(io.StringIO()) as buff:
                    run(str(config), download=False, dry_run=True)
            result = json.loads(buff.getvalue())
            self.assertEqual(result['selected'], 15)
            self.assertEqual(result['distractors'], 200)
            self.assertEqual(result['corpus_documents'], 215)
            self.assertFalse((root / 'results' / 'final_fake' / 'results.jsonl').exists())
