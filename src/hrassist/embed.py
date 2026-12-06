"""Embedders. 'hash' = offline feature-hashing (unigram+bigram, 384-d); 'bge' = sentence-transformers bge-small."""
import hashlib
import re

import numpy as np

from . import config

DIM = 384
STOP = set("a an the of to for is are what how do does can i my me in on at and or be it this that with".split())


def _tok(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def _h(tok):
    return int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)


class HashEmbedder:
    name = "local-hash"

    def embed(self, texts):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            w = _tok(t)
            feats = w + [a + "_" + b for a, b in zip(w, w[1:])]
            for f in feats:
                h = _h(f)
                out[i, h % DIM] += 1.0 if (h >> 20) & 1 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


class BgeEmbedder:
    name = "local-bge-small"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("BAAI/bge-small-en-v1.5")

    def embed(self, texts):
        return np.asarray(self.m.encode(texts, normalize_embeddings=True), dtype=np.float32)


_inst = None


def get_embedder():
    global _inst
    if _inst is None:
        _inst = BgeEmbedder() if config.EMBEDDER == "bge" else HashEmbedder()
    return _inst
