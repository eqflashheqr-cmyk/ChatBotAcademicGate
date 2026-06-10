# Kế Hoạch Xây Dựng RAG Chatbot – Academic Job Search
> Stack: Python · BAAI/bge-large-en-v1.5 (miễn phí, local) · Qdrant Cloud Free · Groq API (miễn phí) · Streamlit  
> **Tổng chi phí: $0** 🎉

---

## Phân tích giới hạn Qdrant Free & Chiến lược dữ liệu

| Thông số | Giá trị |
|---|---|
| Qdrant Free storage | ~1 GB |
| BAAI/bge-large-en-v1.5 dims | 1024 |
| Dung lượng mỗi record (vector + payload + HNSW) | ~8.5 KB |
| **Max records trong free tier** | **~125,000** |
| Jobs có research area (positions_researchareas.csv) | 37,094 → ~302 MB ✅ |

**Chiến lược:** Index theo thứ tự ưu tiên:
1. Tất cả jobs có research area (37K records) → chất lượng tìm kiếm tốt nhất
2. Fill thêm jobs mới nhất (year 2023-2024) cho đến khi gần 100K records
3. Dùng field `Abstract` (ngắn) thay `text_for_rag` (dài) cho payload để tiết kiệm không gian

---

## Tổng quan dữ liệu

| File | Vai trò | Ghi chú |
|---|---|---|
| `positions_final.csv` | Dữ liệu chính | ~500MB, cột `text_for_rag` đã chuẩn bị sẵn |
| `country_clean.csv` | Lookup quốc gia | code, tên, continent |
| `university_clean.csv` | Lookup trường đại học | ID, tên, link |
| `positiontype_clean.csv` | 10 loại vị trí | POSTDOC, PROFESSOR, LECTURER… |
| `researcharea_clean.csv` | 25 lĩnh vực nghiên cứu | Computer Science, Medicine… |
| `continents_clean.csv` | 7 lục địa | EU, NA, AS… |
| `positions_researchareas.csv` | Junction table | job ↔ research area (37K unique IDs) |
| `job_positiontype.csv` | Junction table | job ↔ position type |

---

## Phase 1 – Cài đặt môi trường · ~30 phút

### 1.1 Cấu trúc project

```
ChatBotAcademicGate/
├── .env                        # API keys (KHÔNG commit)
├── .gitignore
├── requirements.txt
├── config.py
│
├── ingestion/
│   ├── __init__.py
│   ├── preprocessor.py         # Đọc CSV, filter, build payload
│   ├── embedder.py             # BAAI/bge-large-en-v1.5 via fastembed
│   └── upserter.py             # Upload lên Qdrant Cloud
│
├── retrieval/
│   ├── __init__.py
│   ├── query_parser.py         # Groq LLM extract filters từ tiếng Việt/Anh
│   ├── searcher.py             # Hybrid search (dense + BM25)
│   └── reranker.py             # Simple score rerank
│
├── chatbot/
│   ├── __init__.py
│   ├── prompt_builder.py       # Xây dựng prompt
│   └── llm_client.py           # Groq API (Llama 3.3 70B – miễn phí)
│
├── app/
│   └── streamlit_app.py        # Giao diện chatbot
│
└── data/
    └── lookups/                # Copy các file CSV lookup nhỏ vào đây
```

### 1.2 Cài dependencies

```bash
pip install qdrant-client fastembed pandas streamlit \
            python-dotenv tqdm groq
```

**`requirements.txt`:**
```
qdrant-client==1.9.1
fastembed==0.3.1        # BAAI/bge-large-en-v1.5 + BM25, chạy ONNX, không cần GPU
pandas==2.2.2
streamlit==1.35.0
python-dotenv==1.0.1
tqdm==4.66.4
groq==0.9.0             # LLM miễn phí, Llama 3.3 70B
```

> **Không cần** `openai`, `anthropic`, `torch`, `sentence-transformers` — tiết kiệm disk và RAM!

### 1.3 Đăng ký Groq API (miễn phí)

1. Vào https://console.groq.com → tạo tài khoản miễn phí
2. Tạo API Key → copy vào `.env`
3. Free tier: **14,400 tokens/phút**, đủ dùng thoải mái

### 1.4 File cấu hình

**`.env`:**
```env
GROQ_API_KEY=gsk_...
QDRANT_URL=https://xxxx.qdrant.io
QDRANT_API_KEY=...
QDRANT_COLLECTION=academic_jobs
```

**`config.py`:**
```python
import os
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY       = os.getenv("GROQ_API_KEY")
QDRANT_URL         = os.getenv("QDRANT_URL")
QDRANT_API_KEY     = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME    = os.getenv("QDRANT_COLLECTION", "academic_jobs")

# Embedding – hoàn toàn miễn phí, chạy local
EMBED_MODEL        = "BAAI/bge-large-en-v1.5"   # 1024 dims, chất lượng cao
SPARSE_MODEL       = "Qdrant/bm25"              # 10MB, siêu nhẹ
EMBED_DIMENSIONS   = 1024
EMBED_BATCH_SIZE   = 64                          # fastembed xử lý batch hiệu quả

# Data
CSV_PATH           = r"E:\Projects\ChatBotAcademicGate\positions_final.csv"
LOOKUP_DIR         = "data/lookups"
CHUNK_SIZE         = 500                         # rows mỗi lần đọc CSV
MAX_RECORDS        = 100_000                     # giới hạn an toàn cho Qdrant free

# Search
TOP_K              = 20
RERANK_TOP_N       = 5

# LLM – Groq miễn phí
LLM_MODEL          = "llama-3.3-70b-versatile"  # chất lượng cao nhất trên Groq
MAX_TOKENS_ANSWER  = 1500
MAX_CONTEXT_CHARS  = 8000                        # giới hạn context gửi vào LLM
```

---

## Phase 2 – Thiết kế Qdrant Collection · ~20 phút

### 2.1 Schema metadata (payload)

Mỗi vector point sẽ có payload:

```python
{
    "id":              "00155d14...",
    "job_title":       "Postdoc in Computer Science",
    "country_code":    "LUX",
    "country_name":    "Luxembourg",
    "continent_code":  "EU",
    "university_name": "LIST – Luxembourg Institute",
    "position_types":  ["POSTDOC"],
    "research_areas":  ["COMPUTER", "ENGINEER"],
    "year":            2024,
    "month":           1,
    "contract_type":   "Contract",
    "working_time":    "Full time",
    "salary":          "Negotiation",
    "deadline":        "2024-02-07",
    "original_link":   "https://...",
    "abstract":        "Postdoc in CS focused on AI security...",  # ngắn ~500 ký tự
}
```

### 2.2 Tạo collection Hybrid Search

```python
# ingestion/create_collection.py
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance,
    SparseVectorParams, SparseIndexParams
)
from config import *

def create_collection(client: QdrantClient):
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(
                size=EMBED_DIMENSIONS,    # 1024
                distance=Distance.COSINE,
                on_disk=True,             # ⚠️ BẮT BUỘC với free tier để tiết kiệm RAM
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=True)
            )
        },
    )
    print(f"✅ Collection '{COLLECTION_NAME}' created")
```

---

## Phase 3 – Ingestion Pipeline · ~1–3 giờ chạy (tùy CPU)

### 3.1 Embedder – `ingestion/embedder.py`

```python
from fastembed import TextEmbedding, SparseTextEmbedding
from config import EMBED_MODEL, SPARSE_MODEL

# Load models một lần (model được cache sau lần đầu download)
print(f"Loading dense model: {EMBED_MODEL} (~1.2 GB download lần đầu)...")
dense_model  = TextEmbedding(model_name=EMBED_MODEL)

print(f"Loading sparse model: {SPARSE_MODEL} (~10 MB)...")
sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

def get_dense_embeddings(texts: list[str]) -> list[list[float]]:
    """fastembed tự chia batch và dùng ONNX – nhanh hơn PyTorch trên CPU"""
    embeddings = list(dense_model.embed(texts))
    return [e.tolist() for e in embeddings]

def get_sparse_embeddings(texts: list[str]):
    """BM25 – không cần model download nhiều, siêu nhẹ"""
    return list(sparse_model.embed(texts))
```

> **Lưu ý:** Lần đầu chạy sẽ tự download BAAI/bge-large-en-v1.5 (~1.2GB) về cache.  
> Từ lần 2 trở đi load ngay, không cần download lại.

### 3.2 Preprocessor – `ingestion/preprocessor.py`

```python
import pandas as pd
import os
from config import LOOKUP_DIR, CSV_PATH, MAX_RECORDS

# Load lookup tables vào memory
_country_df  = pd.read_csv(os.path.join(LOOKUP_DIR, "country_clean.csv"))
_univ_df     = pd.read_csv(os.path.join(LOOKUP_DIR, "university_clean.csv"))

COUNTRIES    = _country_df.set_index("ID_Country").to_dict("index")
UNIVERSITIES = _univ_df.set_index("ID_University")["UniversityName"].to_dict()

# Load junction tables để filter và enrich
print("Loading junction tables...")
RA_DF  = pd.read_csv(os.path.join(LOOKUP_DIR, "positions_researchareas.csv"))
PT_DF  = pd.read_csv(os.path.join(LOOKUP_DIR, "job_positiontype.csv"))

# Set có research area → ưu tiên index trước
PRIORITY_IDS = set(RA_DF["ID"].unique())  # 37,094 jobs
RA_MAP  = RA_DF.groupby("ID")["ID_ResearchArea"].apply(list).to_dict()
PT_MAP  = PT_DF.groupby("ID")["ID_PositionType"].apply(list).to_dict()

print(f"Priority IDs (with research area): {len(PRIORITY_IDS):,}")

def build_payload(row: pd.Series) -> dict:
    job_id       = str(row.get("ID", ""))
    country_code = str(row.get("ID_Country", ""))
    country_info = COUNTRIES.get(country_code, {})
    abstract     = str(row.get("Abstract", ""))[:500]

    return {
        "id":              job_id,
        "job_title":       str(row.get("JobTitle", ""))[:300],
        "country_code":    country_code,
        "country_name":    country_info.get("CountryName", country_code),
        "continent_code":  country_info.get("continent_code", ""),
        "university_name": UNIVERSITIES.get(str(row.get("ID_University", "")), ""),
        "position_types":  PT_MAP.get(job_id, [str(row.get("ID_Position", ""))]),
        "research_areas":  RA_MAP.get(job_id, []),
        "year":            int(row["Year"]) if pd.notna(row.get("Year")) else 0,
        "month":           int(row["Month"]) if pd.notna(row.get("Month")) else 0,
        "contract_type":   str(row.get("ContractType", "")),
        "working_time":    str(row.get("WorkingTime", "")),
        "salary":          str(row.get("Salary", ""))[:150],
        "deadline":        str(row.get("Deadline", "")),
        "original_link":   str(row.get("OriginalLink", "")),
        "abstract":        abstract,
    }

def iter_records_prioritized(csv_path: str, chunk_size: int = 500):
    """
    2 passes qua file:
    Pass 1: Chỉ lấy records có research area (PRIORITY_IDS) → 37K records
    Pass 2: Lấy thêm records mới nhất (2023-2024) cho đến MAX_RECORDS
    """
    indexed_ids  = set()
    total        = 0

    # Pass 1: Priority records (có research area)
    print("Pass 1: Indexing jobs with research areas...")
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False):
        for _, row in chunk.iterrows():
            if total >= MAX_RECORDS:
                return
            job_id = str(row.get("ID", ""))
            if job_id not in PRIORITY_IDS or job_id in indexed_ids:
                continue
            text_for_rag = str(row.get("text_for_rag", "")).strip()
            if not text_for_rag or len(text_for_rag) < 50:
                continue
            indexed_ids.add(job_id)
            total += 1
            yield (text_for_rag, build_payload(row))

    print(f"Pass 1 done: {total:,} records")
    remaining = MAX_RECORDS - total

    # Pass 2: Fill thêm records mới nhất
    if remaining > 0:
        print(f"Pass 2: Adding {remaining:,} more recent records...")
        for chunk in pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False):
            year_col = chunk.get("Year", pd.Series([0]*len(chunk)))
            chunk = chunk[year_col.fillna(0).astype(int) >= 2023]
            for _, row in chunk.iterrows():
                if total >= MAX_RECORDS:
                    return
                job_id = str(row.get("ID", ""))
                if job_id in indexed_ids:
                    continue
                text_for_rag = str(row.get("text_for_rag", "")).strip()
                if not text_for_rag or len(text_for_rag) < 50:
                    continue
                indexed_ids.add(job_id)
                total += 1
                yield (text_for_rag, build_payload(row))

    print(f"Pass 2 done. Total: {total:,} records")
```

### 3.3 Upserter – `ingestion/upserter.py`

```python
import uuid, hashlib
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector
from config import *
from ingestion.preprocessor import iter_records_prioritized
from ingestion.embedder import get_dense_embeddings, get_sparse_embeddings

def text_to_uuid(text_id: str) -> str:
    return str(uuid.UUID(hashlib.md5(text_id.encode()).hexdigest()))

def run_ingestion(client: QdrantClient):
    total = 0
    buffer_texts, buffer_payloads = [], []

    def flush_buffer():
        nonlocal total
        if not buffer_texts:
            return
        try:
            dense_vecs  = get_dense_embeddings(buffer_texts)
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

            client.upsert(collection_name=COLLECTION_NAME, points=points, wait=False)
            total += len(points)
        except Exception as e:
            print(f"  ⚠️ Batch error: {e}")
        finally:
            buffer_texts.clear()
            buffer_payloads.clear()

    with tqdm(desc="Ingesting", unit="records") as pbar:
        for text, payload in iter_records_prioritized(CSV_PATH):
            buffer_texts.append(text)
            buffer_payloads.append(payload)

            if len(buffer_texts) >= EMBED_BATCH_SIZE:
                flush_buffer()
                pbar.update(EMBED_BATCH_SIZE)

        flush_buffer()  # flush phần còn lại
        pbar.update(total % EMBED_BATCH_SIZE)

    print(f"\n✅ Done! Total uploaded: {total:,} records")
```

### 3.4 Script chạy ingestion – `run_ingestion.py`

```python
from qdrant_client import QdrantClient
from config import *
from ingestion.create_collection import create_collection
from ingestion.upserter import run_ingestion

if __name__ == "__main__":
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=120)

    print("1. Creating collection...")
    create_collection(client)

    print("2. Starting ingestion (lần đầu sẽ download model ~1.2GB)...")
    run_ingestion(client)

    print("3. Creating payload indexes...")
    for field in ["country_code", "continent_code", "year",
                  "position_types", "research_areas",
                  "contract_type", "working_time"]:
        client.create_payload_index(COLLECTION_NAME, field_name=field)
        print(f"   ✅ Index: {field}")

    print("\n🎉 All done!")
```

> **Ước tính thời gian:** fastembed ONNX trên CPU ≈ 50-150 records/giây  
> → 37K records ≈ **4–12 phút** (nhanh hơn nhiều so với dùng PyTorch!)  
> → 100K records ≈ **15–35 phút**

---

## Phase 4 – Retrieval Pipeline · ~2 giờ code

### 4.1 Query Parser – `retrieval/query_parser.py`

```python
import json
from groq import Groq
from config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

POSITION_TYPES = ["POSTDOC", "PROFESSOR", "LECTURER", "PHD", "MASTER",
                  "RESEARCH", "ADMIN", "STAFF", "UNDER", "OTHER"]
RESEARCH_AREAS = ["COMPUTER", "ENGINEER", "MEDIC", "LAW", "ECONOMIC",
                  "BIOLO", "PHYSIC", "MATH", "EDUCATION", "SOCIAL",
                  "PSYCH", "HISTORY", "ARTS", "AGRI", "CHEMIST",
                  "GEOSCIENCE", "LINGUISTIC", "LITERATURE", "PHILOSO",
                  "POLITIC", "SPACE", "THEOLOGY", "ANTHRO", "ARCHITEC"]

SYSTEM = f"""Extract structured filters from an academic job search query.
Return ONLY valid JSON, no explanation.

Available position_types: {POSITION_TYPES}
Available research_areas: {RESEARCH_AREAS}
Continents: AF (Africa), AS (Asia), EU (Europe), NA (North America), OC (Oceania), SA (South America)

JSON schema:
{{
  "search_text": "cleaned English query for semantic search",
  "continents": [],
  "position_types": [],
  "research_areas": [],
  "year_min": null,
  "year_max": null,
  "contract_types": [],
  "working_time": null
}}

Examples:
- "postdoc machine learning châu Âu 2024" → {{"search_text":"postdoc machine learning position","continents":["EU"],"position_types":["POSTDOC"],"research_areas":["COMPUTER","ENGINEER"],"year_min":2024,"year_max":2024}}
- "professor luật full time permanent" → {{"search_text":"professor law full time","position_types":["PROFESSOR"],"research_areas":["LAW"],"contract_types":["Permanent"],"working_time":"Full time"}}
"""

def parse_query(user_message: str) -> dict:
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",  # model mạnh nhất trên Groq, miễn phí
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_message}
            ],
            max_tokens=300,
            temperature=0,
        )
        result = json.loads(response.choices[0].message.content)
        result.setdefault("search_text", user_message)
        return result
    except Exception as e:
        print(f"Query parser error: {e}")
        return {"search_text": user_message}
```

### 4.2 Searcher – `retrieval/searcher.py`

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchAny, Range,
    PrefetchQuery, FusionQuery, Fusion,
    NamedVector, NamedSparseVector, SparseVector,
)
from ingestion.embedder import get_dense_embeddings, get_sparse_embeddings
from config import COLLECTION_NAME, TOP_K

def build_filter(parsed: dict):
    conditions = []

    if parsed.get("continents"):
        conditions.append(FieldCondition(key="continent_code", match=MatchAny(any=parsed["continents"])))
    if parsed.get("position_types"):
        conditions.append(FieldCondition(key="position_types", match=MatchAny(any=parsed["position_types"])))
    if parsed.get("research_areas"):
        conditions.append(FieldCondition(key="research_areas", match=MatchAny(any=parsed["research_areas"])))
    if parsed.get("year_min") or parsed.get("year_max"):
        conditions.append(FieldCondition(
            key="year",
            range=Range(gte=parsed.get("year_min"), lte=parsed.get("year_max"))
        ))
    if parsed.get("contract_types"):
        conditions.append(FieldCondition(key="contract_type", match=MatchAny(any=parsed["contract_types"])))
    if parsed.get("working_time"):
        conditions.append(FieldCondition(key="working_time", match=MatchAny(any=[parsed["working_time"]])))

    return Filter(must=conditions) if conditions else None

def hybrid_search(client: QdrantClient, query_text: str, parsed: dict) -> list:
    query_filter = build_filter(parsed)
    dense_vec    = get_dense_embeddings([query_text])[0]
    sparse_vecs  = get_sparse_embeddings([query_text])
    sv           = sparse_vecs[0]

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            PrefetchQuery(
                query=NamedVector(name="dense", vector=dense_vec),
                filter=query_filter, limit=TOP_K * 2,
            ),
            PrefetchQuery(
                query=NamedSparseVector(
                    name="sparse",
                    vector=SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())
                ),
                filter=query_filter, limit=TOP_K * 2,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),  # Reciprocal Rank Fusion
        limit=TOP_K,
        with_payload=True,
    )
    return results.points
```

### 4.3 Reranker – `retrieval/reranker.py`

```python
def rerank_results(results: list, parsed: dict, top_n: int = 5) -> list:
    scored = []
    for point in results:
        p     = point.payload
        score = point.score

        # Boost nếu có abstract đầy đủ (tin chất lượng cao)
        if len(p.get("abstract", "")) > 200:
            score += 0.03
        # Boost nếu có salary info
        if p.get("salary") and p["salary"] not in ("Negotiation", "N/A", ""):
            score += 0.02
        # Boost records mới
        year = p.get("year", 0)
        if year >= 2024:
            score += 0.04
        elif year >= 2023:
            score += 0.02

        scored.append((score, point))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [pt for _, pt in scored[:top_n]]
```

---

## Phase 5 – Groq LLM (miễn phí) · ~1 giờ

### 5.1 Prompt Builder – `chatbot/prompt_builder.py`

```python
from config import MAX_CONTEXT_CHARS

SYSTEM_PROMPT = """Bạn là trợ lý tìm kiếm việc làm học thuật thông minh và thân thiện.
Trả lời bằng ngôn ngữ người dùng dùng (Tiếng Việt hoặc Tiếng Anh).

Nhiệm vụ:
- Tóm tắt và giới thiệu các vị trí phù hợp với câu hỏi
- Nêu rõ: tên vị trí, trường, quốc gia, deadline, mức lương, yêu cầu chính
- So sánh các vị trí nếu người dùng muốn lựa chọn
- Trả lời câu hỏi follow-up về các job đã tìm được

Quy tắc:
- Chỉ dùng thông tin từ dữ liệu được cung cấp, không bịa thêm
- Nếu không tìm được kết quả phù hợp, thành thật nói và gợi ý query khác
- Luôn đính kèm link gốc để người dùng xem thêm chi tiết"""

def build_context(results: list) -> str:
    parts = []
    total_chars = 0
    for i, pt in enumerate(results, 1):
        p = pt.payload
        job_text = (
            f"--- [{i}] {p.get('job_title','N/A')} ---\n"
            f"Trường: {p.get('university_name','N/A')} | Quốc gia: {p.get('country_name','N/A')}\n"
            f"Loại: {', '.join(p.get('position_types',[]))} | "
            f"Lĩnh vực: {', '.join(p.get('research_areas',[]))}\n"
            f"Hợp đồng: {p.get('contract_type','N/A')} | "
            f"Thời gian: {p.get('working_time','N/A')}\n"
            f"Lương: {p.get('salary','N/A')} | Deadline: {p.get('deadline','N/A')}\n"
            f"Link: {p.get('original_link','N/A')}\n"
            f"Mô tả: {p.get('abstract','')}\n"
        )
        if total_chars + len(job_text) > MAX_CONTEXT_CHARS:
            break
        parts.append(job_text)
        total_chars += len(job_text)
    return "\n".join(parts)

def build_messages(user_query: str, context: str, history: list) -> list:
    messages = list(history)
    messages.append({
        "role": "user",
        "content": f"Câu hỏi: {user_query}\n\nKết quả tìm được:\n{context}\n\nHãy trả lời dựa trên dữ liệu trên."
    })
    return messages
```

### 5.2 LLM Client – `chatbot/llm_client.py`

```python
from groq import Groq
from chatbot.prompt_builder import SYSTEM_PROMPT, build_context, build_messages
from config import GROQ_API_KEY, LLM_MODEL, MAX_TOKENS_ANSWER

client = Groq(api_key=GROQ_API_KEY)

def generate_answer(user_query: str, search_results: list, chat_history: list) -> str:
    context  = build_context(search_results)
    messages = build_messages(user_query, context, chat_history)

    response = client.chat.completions.create(
        model=LLM_MODEL,          # llama-3.3-70b-versatile – miễn phí, rất nhanh
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        max_tokens=MAX_TOKENS_ANSWER,
        temperature=0.3,
    )
    return response.choices[0].message.content
```

---

## Phase 6 – Streamlit UI · ~2 giờ

**`app/streamlit_app.py`:**

```python
import streamlit as st
from qdrant_client import QdrantClient
from retrieval.query_parser import parse_query
from retrieval.searcher import hybrid_search
from retrieval.reranker import rerank_results
from chatbot.llm_client import generate_answer
from config import QDRANT_URL, QDRANT_API_KEY, RERANK_TOP_N

st.set_page_config(page_title="🎓 Academic Jobs", page_icon="🎓", layout="wide")
st.title("🎓 Academic Job Search")
st.caption("Tìm kiếm thông minh · Hỏi bằng tiếng Việt hoặc tiếng Anh")

# Sidebar bộ lọc nhanh
with st.sidebar:
    st.header("⚡ Bộ lọc nhanh")
    continents = st.multiselect("Lục địa",
        ["EU","NA","AS","OC","SA","AF"],
        format_func=lambda x: {"EU":"🇪🇺 Châu Âu","NA":"🌎 Bắc Mỹ","AS":"🌏 Châu Á",
                                "OC":"🌏 Châu Đại Dương","SA":"🌎 Nam Mỹ","AF":"🌍 Châu Phi"}[x])
    positions = st.multiselect("Loại vị trí",
        ["POSTDOC","PROFESSOR","LECTURER","PHD","MASTER","RESEARCH","STAFF"])
    areas = st.multiselect("Lĩnh vực",
        ["COMPUTER","ENGINEER","MEDIC","LAW","ECONOMIC","BIOLO",
         "PHYSIC","MATH","EDUCATION","SOCIAL","PSYCH","ARTS"])
    year_range = st.slider("Năm đăng", 2020, 2024, (2022, 2024))
    st.divider()
    st.info("💡 Bạn cũng có thể mô tả tất cả trong câu hỏi tự nhiên!")

# Khởi tạo Qdrant client
if "qdrant" not in st.session_state:
    st.session_state.qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Hiển thị lịch sử chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("VD: Tìm postdoc AI ở Đức năm 2024, lương tốt..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Đang tìm kiếm..."):
            # 1. Parse & merge sidebar filters
            parsed = parse_query(prompt)
            if continents:  parsed["continents"]    = continents
            if positions:   parsed["position_types"] = positions
            if areas:       parsed["research_areas"]  = areas
            parsed["year_min"] = year_range[0]
            parsed["year_max"] = year_range[1]

            # 2. Hybrid search
            raw = hybrid_search(st.session_state.qdrant,
                                parsed.get("search_text", prompt), parsed)

            # 3. Rerank
            top = rerank_results(raw, parsed, top_n=RERANK_TOP_N)

            # 4. Generate answer
            history = [{"role": m["role"], "content": m["content"]}
                       for m in st.session_state.messages[:-1]]
            answer = generate_answer(prompt, top, history)

        st.markdown(answer)

        # Kết quả thô (collapsible)
        if top:
            with st.expander(f"📋 {len(top)} kết quả tìm được"):
                for i, pt in enumerate(top, 1):
                    p = pt.payload
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**{i}. {p.get('job_title','N/A')}**")
                        st.caption(f"🏫 {p.get('university_name','')}  ·  🌍 {p.get('country_name','')}  ·  📅 {p.get('deadline','')}")
                    with col2:
                        if p.get("original_link"):
                            st.link_button("Xem chi tiết →", p["original_link"])
                    st.divider()

    st.session_state.messages.append({"role": "assistant", "content": answer})
```

### Chạy app:
```bash
streamlit run app/streamlit_app.py
```

---

## Phase 7 – Test & Tối ưu · ~1 ngày

### Test queries mẫu

| Câu hỏi | Mục tiêu kiểm tra |
|---|---|
| "Tìm postdoc computer science ở Đức" | Semantic + filter continent + position |
| "PhD scholarship về y học châu Á 2024" | Year + continent + research area |
| "Lecturer luật permanent ở Anh" | Contract type + research area |
| "Trường nào tuyển researcher AI nhiều nhất?" | Aggregation query |
| "So sánh 2 việc bạn vừa tìm cho tôi" | Multi-turn conversation |
| "Việc nào có lương rõ ràng không?" | Salary filtering |

### Tối ưu khi cần

| Vấn đề | Giải pháp |
|---|---|
| Tìm chậm | Dùng `BAAI/bge-base-en-v1.5` (768 dims) thay large |
| Ingestion chậm | Tăng `EMBED_BATCH_SIZE` lên 128 |
| Vượt 1GB Qdrant | Giảm `MAX_RECORDS` xuống 60K hoặc bỏ sparse vectors |
| Groq rate limit | Thêm `time.sleep(1)` giữa các requests |
| RAM máy yếu | Giảm `CHUNK_SIZE` xuống 200 |

---

## Timeline tổng thể

| Phase | Công việc | Thời gian |
|---|---|---|
| **1** | Setup môi trường, cấu trúc project, đăng ký Groq | 30 phút |
| **2** | Tạo Qdrant collection | 20 phút |
| **3** | Code ingestion + **chạy ingestion** (bao gồm download model lần đầu) | 1h code + 30–60 phút chạy |
| **4** | Retrieval pipeline | 2 giờ |
| **5** | LLM + prompt | 1 giờ |
| **6** | Streamlit UI | 2 giờ |
| **7** | Test & debug | 1 ngày |
| **Tổng** | | **~1.5 ngày làm việc** |

---

## Tổng chi phí = $0 🎉

| Thành phần | Chi phí |
|---|---|
| BAAI/bge-large-en-v1.5 embedding | **Miễn phí** (chạy local, ONNX) |
| Qdrant Cloud Free tier | **Miễn phí** (1GB, vĩnh viễn) |
| Groq API (llama-3.3-70b-versatile) | **Miễn phí** (14,400 tokens/phút) |
| Streamlit | **Miễn phí** |
| **Tổng** | **$0** |

