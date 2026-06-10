from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding
from config import EMBED_MODEL, SPARSE_MODEL

_dense_model = None
_sparse_model = None


def _get_dense():
    global _dense_model
    if _dense_model is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading dense model: {EMBED_MODEL} ({device.upper()})...")
        _dense_model = SentenceTransformer(EMBED_MODEL, device=device)
    return _dense_model


def _get_sparse():
    global _sparse_model
    if _sparse_model is None:
        print(f"Loading sparse model: {SPARSE_MODEL}...")
        _sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    return _sparse_model


def get_dense_embeddings(texts: list[str]) -> list[list[float]]:
    model = _get_dense()
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=False)
    return embeddings.tolist()


def get_sparse_embeddings(texts: list[str]):
    model = _get_sparse()
    return list(model.embed(texts))
