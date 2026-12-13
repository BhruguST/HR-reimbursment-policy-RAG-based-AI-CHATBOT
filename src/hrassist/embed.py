"""Local BGE-small-en-v1.5 embedder (384-d, normalized)."""
import numpy as np


class BgeEmbedder:
    name = "local-bge-small"
    dim = 384

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


_inst: BgeEmbedder | None = None


def get_embedder() -> BgeEmbedder:
    global _inst
    if _inst is None:
        _inst = BgeEmbedder()
    return _inst
