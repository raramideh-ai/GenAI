"""Normalized E5 exact dot-product retriever with validated persistent corpus cache."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np


def corpus_fingerprint(corpus, model_name):
    payload = json.dumps({'model_name': model_name, 'passages': corpus,
                          'normalize_embeddings': True, 'prefix': 'passage: '},
                         ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


class E5Retriever:
    def __init__(self, corpus, model_name='intfloat/e5-base-v2', device='auto',
                 cache_dir='cache/embeddings', batch_size=32):
        from sentence_transformers import SentenceTransformer
        import torch
        self.corpus = corpus
        self.model_name = model_name
        self.device = 'cuda' if device == 'auto' and torch.cuda.is_available() else ('cpu' if device == 'auto' else device)
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested for E5, but PyTorch does not detect CUDA')
        self.cache_key = corpus_fingerprint(corpus, model_name)
        self.cache_hit = False
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_file = cache_root / f'{self.cache_key}.npy'
        self.cache_path = str(cache_file)
        start = time.perf_counter()
        self.embedder = SentenceTransformer(model_name, device=self.device)
        if cache_file.exists():
            arr = np.load(cache_file, allow_pickle=False)
            if arr.ndim != 2 or arr.shape[0] != len(corpus) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f'Invalid embedding cache: {cache_file}')
            self.embeddings = arr
            self.cache_hit = True
        else:
            embeddings = self.embedder.encode(['passage: ' + doc for doc in corpus],
                normalize_embeddings=True, batch_size=int(batch_size), show_progress_bar=True)
            self.embeddings = np.asarray(embeddings, dtype=np.float32)
            if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(corpus):
                raise ValueError('Embedding generation yielded unexpected shape')
            # Atomic cache write to avoid invalid files after an interrupted session.
            temp = cache_root / f'{self.cache_key}.{os.getpid()}.tmp'
            try:
                with temp.open('wb') as fh:
                    np.save(fh, self.embeddings, allow_pickle=False)
                os.replace(temp, cache_file)
            finally:
                temp.unlink(missing_ok=True)
        self.build_seconds = time.perf_counter() - start
        print(f'E5 device={self.device} cache_hit={self.cache_hit} corpus_size={len(corpus)} '
              f'init_seconds={self.build_seconds:.1f}', flush=True)

    def retrieve(self, query, k):
        q = self.embedder.encode(['query: ' + query], normalize_embeddings=True)[0].astype('float32')
        scores = self.embeddings @ q
        indices = np.argsort(-scores, kind='stable')[:k]
        return [{'doc_id': int(i), 'score': float(scores[i]), 'doc': self.corpus[i]} for i in indices]
