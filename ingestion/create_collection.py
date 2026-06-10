from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance,
    SparseVectorParams, SparseIndexParams,
)
from config import COLLECTION_NAME, EMBED_DIMENSIONS


def create_collection(client: QdrantClient):
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(
                size=EMBED_DIMENSIONS,
                distance=Distance.COSINE,
                on_disk=True,
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=True)
            )
        },
    )
    print(f"Collection '{COLLECTION_NAME}' created")
