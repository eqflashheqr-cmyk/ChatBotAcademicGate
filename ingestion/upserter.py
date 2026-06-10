import uuid
import hashlib
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector
from config import (
    COLLECTION_NAME, CSV_PATH, EMBED_BATCH_SIZE, MAX_RECORDS,
)
from ingestion.embedder import get_dense_embeddings, get_sparse_embeddings


def text_to_uuid(text_id: str) -> str:
    return str(uuid.UUID(hashlib.md5(text_id.encode()).hexdigest()))


def run_ingestion(client: QdrantClient, record_iter=None):
    if record_iter is None:
        record_iter = iter_records_prioritized(CSV_PATH)

    total = 0
    buffer_texts, buffer_payloads = [], []

    def flush_buffer():
        nonlocal total
        if not buffer_texts:
            return
        try:
            dense_vecs = get_dense_embeddings(buffer_texts)
            sparse_vecs = get_sparse_embeddings(buffer_texts)

            points = []
            for j, payload in enumerate(buffer_payloads):
                sv = sparse_vecs[j]
                points.append(PointStruct(
                    id=text_to_uuid(payload["id"]),
                    vector={
                        "dense": dense_vecs[j],
                        "sparse": SparseVector(
                            indices=sv.indices.tolist(),
                            values=sv.values.tolist(),
                        )
                    },
                    payload=payload,
                ))

            client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
            total += len(points)
        except Exception as e:
            print(f"  Warning: Batch error: {e}")
        finally:
            buffer_texts.clear()
            buffer_payloads.clear()

    with tqdm(desc="Ingesting", unit="records") as pbar:
        for text, payload in record_iter:
            buffer_texts.append(text)
            buffer_payloads.append(payload)

            if len(buffer_texts) >= EMBED_BATCH_SIZE:
                flush_buffer()
                pbar.update(EMBED_BATCH_SIZE)

        flush_buffer()
        remainder = total % EMBED_BATCH_SIZE
        if remainder:
            pbar.update(remainder)

    print(f"\nDone! Total uploaded: {total:,} records")
