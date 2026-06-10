from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding
from config import EMBED_MODEL, SPARSE_MODEL

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading dense model: {EMBED_MODEL} ({device.upper()})...")
dense_model = SentenceTransformer(EMBED_MODEL, device=device)

print(f"Loading sparse model: {SPARSE_MODEL}...")
sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)


def get_dense_embeddings(texts: list[str]) -> list[list[float]]:
    embeddings = dense_model.encode(texts, batch_size=32, show_progress_bar=False)
    return embeddings.tolist()


def get_sparse_embeddings(texts: list[str]):
    return list(sparse_model.embed(texts))
