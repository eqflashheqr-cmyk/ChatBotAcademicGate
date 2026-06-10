from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchAny, Range,
    Prefetch, FusionQuery, Fusion,
    SparseVector,
)
from ingestion.embedder import get_dense_embeddings, get_sparse_embeddings
from config import COLLECTION_NAME, TOP_K


def build_filter(parsed: dict):
    conditions = []

    if parsed.get("continents"):
        conditions.append(FieldCondition(
            key="continent_code",
            match=MatchAny(any=parsed["continents"])
        ))
    if parsed.get("position_types"):
        conditions.append(FieldCondition(
            key="position_types",
            match=MatchAny(any=parsed["position_types"])
        ))
    if parsed.get("research_areas"):
        conditions.append(FieldCondition(
            key="research_areas",
            match=MatchAny(any=parsed["research_areas"])
        ))
    if parsed.get("year_min") or parsed.get("year_max"):
        conditions.append(FieldCondition(
            key="year",
            range=Range(gte=parsed.get("year_min"), lte=parsed.get("year_max"))
        ))
    if parsed.get("contract_types"):
        conditions.append(FieldCondition(
            key="contract_type",
            match=MatchAny(any=parsed["contract_types"])
        ))
    if parsed.get("working_time"):
        conditions.append(FieldCondition(
            key="working_time",
            match=MatchAny(any=[parsed["working_time"]])
        ))

    return Filter(must=conditions) if conditions else None


def hybrid_search(client: QdrantClient, query_text: str, parsed: dict) -> list:
    query_filter = build_filter(parsed)
    dense_vec = get_dense_embeddings([query_text])[0]
    sparse_vecs = get_sparse_embeddings([query_text])
    sv = sparse_vecs[0]

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(
                query=dense_vec,
                using="dense",
                filter=query_filter, limit=TOP_K * 2,
            ),
            Prefetch(
                query=SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist()),
                using="sparse",
                filter=query_filter, limit=TOP_K * 2,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=TOP_K,
        with_payload=True,
    )
    return results.points
