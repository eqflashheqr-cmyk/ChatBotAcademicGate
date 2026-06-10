import gc
from qdrant_client import QdrantClient
from config import (
    QDRANT_URL, QDRANT_API_KEY, COLLECTION_NAME, NUM_CHUNKS,
)
from ingestion.create_collection import create_collection
from ingestion.upserter import run_ingestion
from ingestion.preprocessor import iter_records_prioritized
from ingestion.embedder import dense_model, sparse_model

INDEX_FIELDS = [
    ("country_code", "keyword"),
    ("continent_code", "keyword"),
    ("year", "integer"),
    ("position_types", "keyword"),
    ("research_areas", "keyword"),
    ("contract_type", "keyword"),
    ("working_time", "keyword"),
]


def create_indexes(client):
    print("Creating payload indexes...")
    for field, field_type in INDEX_FIELDS:
        try:
            client.create_payload_index(
                COLLECTION_NAME,
                field_name=field,
                field_type=field_type,
            )
            print(f"   Index: {field} ({field_type})")
        except Exception as e:
            print(f"   Index {field}: {e}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--indexes-only", action="store_true")
    args = parser.parse_args()

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=120)

    if args.indexes_only:
        create_indexes(client)
        print("\nIndexes created.")
    else:
        from config import CSV_PATH, MAX_RECORDS

        print("1. Creating collection...")
        create_collection(client)

        all_records = list(iter_records_prioritized(CSV_PATH))
        total = len(all_records)
        print(f"Total records: {total:,}")

        chunk_size = (total + NUM_CHUNKS - 1) // NUM_CHUNKS
        print(f"Splitting into {NUM_CHUNKS} chunks (~{chunk_size:,} records each)")

        for i in range(NUM_CHUNKS):
            chunk = all_records[i * chunk_size:(i + 1) * chunk_size]
            if not chunk:
                continue
            print(f"\n2.[{i+1}/{NUM_CHUNKS}] Processing chunk {i+1} ({len(chunk):,} records)...")
            run_ingestion(client, record_iter=iter(chunk))
            print(f"   Chunk {i+1} done.")

        create_indexes(client)
        print("\nAll done!")
