"""Regression checks for safe resume and embeddings cache without downloading a model."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from run_experiments import load_completed
from src.retrieval import corpus_fingerprint


class CheckpointTests(unittest.TestCase):
    def test_resume_only_complete_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'results.jsonl'
            p.write_text(json.dumps({'id': 'q1', 'condition': 'baseline', 'retrieval_calls': 1})+'\n')
            rows = load_completed(p, {'q1'}, {'baseline', 'sufficiency'})
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[('q1','baseline')]['retrieval_calls'], 1)
            with p.open('a') as f:
                f.write(json.dumps({'id': 'q1', 'condition': 'baseline'})+'\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                load_completed(p, {'q1'}, {'baseline'})

    def test_incomplete_line_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'results.jsonl'
            p.write_text('{"id":"q1","condition":"baseline"}')
            with self.assertRaisesRegex(ValueError, 'partial'):
                load_completed(p, {'q1'}, {'baseline'})

    def test_unknown_result_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'results.jsonl'
            p.write_text(json.dumps({'id': 'other', 'condition': 'baseline'})+'\n')
            with self.assertRaisesRegex(ValueError, 'Unexpected'):
                load_completed(p, {'q1'}, {'baseline'})

class CacheKeyTests(unittest.TestCase):
    def test_cache_separates_corpora_and_models(self):
        a = corpus_fingerprint(['a','b'],'model-A')
        self.assertEqual(a, corpus_fingerprint(['a','b'],'model-A'))
        self.assertNotEqual(a, corpus_fingerprint(['b','a'],'model-A'))
        self.assertNotEqual(a, corpus_fingerprint(['a','b'],'model-B'))

    def test_persisted_cache_reused(self):
        class FakeTorch:
            class cuda:
                @staticmethod
                def is_available(): return False
        class FakeSentenceTransformer:
            calls = 0
            def __init__(self, model, device):
                self.device = device
            def encode(self, items, **kwargs):
                FakeSentenceTransformer.calls += 1
                out = np.asarray([[float(len(item)),1.] for item in items], dtype=np.float32)
                return out / np.linalg.norm(out,axis=1,keepdims=True)
        import sys
        from types import ModuleType
        fake = ModuleType('sentence_transformers')
        fake.SentenceTransformer = FakeSentenceTransformer
        torch_fake = ModuleType('torch')
        torch_fake.cuda = FakeTorch.cuda
        from src.retrieval import E5Retriever
        with tempfile.TemporaryDirectory() as d:
            with patch.dict(sys.modules, {'sentence_transformers':fake, 'torch':torch_fake}):
                r1 = E5Retriever(['alpha','beta'], 'fake-model', cache_dir=d)
                r2 = E5Retriever(['alpha','beta'], 'fake-model', cache_dir=d)
                self.assertFalse(r1.cache_hit)
                self.assertTrue(r2.cache_hit)
                self.assertEqual(FakeSentenceTransformer.calls,1)
                self.assertTrue(np.array_equal(r1.embeddings,r2.embeddings))
                self.assertEqual(len(r2.retrieve('query',1)),1)

if __name__ == '__main__':
    unittest.main()
