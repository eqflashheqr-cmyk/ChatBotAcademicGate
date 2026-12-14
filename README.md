# ChatBotAcademicGate

Chatbot RAG (Retrieval-Augmented Generation) hỗ trợ tìm kiếm việc làm học thuật. Người dùng đặt câu hỏi bằng tiếng Việt hoặc tiếng Anh, hệ thống tự trích xuất bộ lọc, tìm kiếm hybrid trên Qdrant và dùng LLM để tóm tắt, so sánh và giới thiệu các vị trí phù hợp kèm link gốc.

## Tính năng

- **Hỏi bằng ngôn ngữ tự nhiên** (VI/EN), ví dụ: *"Tìm postdoc AI ở Đức năm 2024, lương tốt"*.
- **Query parsing bằng LLM**: câu hỏi được chuyển thành bộ lọc có cấu trúc (`continents`, `position_types`, `research_areas`, `year_min/max`, `contract_types`, `working_time`) + `search_text` cho tìm kiếm ngữ nghĩa.
- **Hybrid search** trên Qdrant: vector dense (`BAAI/bge-large-en-v1.5`) + sparse BM25 (`Qdrant/bm25`), gộp kết quả bằng Reciprocal Rank Fusion (RRF).
- **Rerank** kết quả theo chất lượng abstract, thông tin lương và độ mới.
- **Trả lời có dẫn chứng**: chỉ dựa trên dữ liệu job tìm được, luôn kèm link gốc.
- **Giao diện Streamlit** với sidebar bộ lọc nhanh và lịch sử hội thoại nhiều lượt.

## Kiến trúc

![Sơ đồ kiến trúc](docs/images/architecture_diagram.png)

```mermaid
flowchart LR
    U[Người dùng] --> UI[Streamlit UI<br/>app.py]
    UI --> QP[Query Parser<br/>retrieval/query_parser.py]
    QP -->|JSON filters| HS[Hybrid Search<br/>retrieval/searcher.py]
    HS -->|dense + sparse, RRF| QD[(Qdrant Cloud<br/>academic_jobs)]
    HS --> RR[Reranker<br/>retrieval/reranker.py]
    RR --> PB[Prompt Builder<br/>chatbot/prompt_builder.py]
    PB --> LLM[LLM Client<br/>chatbot/llm_client.py]
    LLM -->|câu trả lời| UI

    CSV[(positions_final.csv<br/>+ lookup tables)] --> PP[Preprocessor]
    PP --> EMB[Embedder<br/>bge-large + bm25]
    EMB --> UP[Upserter] --> QD
```

## Cấu trúc thư mục

```
ChatBotAcademicGate/
├── app.py                     # Giao diện Streamlit
├── config.py                  # Cấu hình (đọc biến môi trường)
├── run_ingestion.py           # Script nạp dữ liệu vào Qdrant
├── requirements.txt
├── ingestion/
│   ├── create_collection.py   # Tạo collection hybrid (dense + sparse)
│   ├── embedder.py            # Sinh embedding dense/sparse
│   ├── preprocessor.py        # Đọc CSV, build payload, ưu tiên job có research area
│   └── upserter.py            # Upsert batch lên Qdrant
├── retrieval/
│   ├── query_parser.py        # LLM trích xuất bộ lọc từ câu hỏi
│   ├── searcher.py            # Hybrid search + filter
│   └── reranker.py            # Rerank kết quả
├── chatbot/
│   ├── prompt_builder.py      # Xây dựng context & messages
│   └── llm_client.py          # Gọi LLM sinh câu trả lời
├── app/streamlit_app.py       # Bản app Streamlit tham chiếu
└── data/lookups/              # CSV dữ liệu (không commit)
```

## Yêu cầu

- Python 3.10+
- Một Qdrant instance (dùng [Qdrant Cloud Free](https://cloud.qdrant.io/ hoặc Qdrant chạy local)
- API key của một nhà cung cấp LLM tương thích OpenAI (mặc định cấu hình cho [OpenRouter](https://openrouter.ai/))
- File dữ liệu CSV (`positions_final.csv` và các bảng lookup) đặt trong `data/lookups/` (không có trong repo vì dung lượng lớn)

## Cài đặt

```bash
git clone https://github.com/eqflashheqr-cmyk/ChatBotAcademicGate.git
cd ChatBotAcademicGate

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

## Cấu hình

Tạo file `.env` ở thư mục gốc:

```env
# LLM (API tương thích OpenAI)
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-...
LLM_MODEL=qwen/qwen3.6-flash
LLM_SITE_URL=https://github.com/eqflashheqr-cmyk/ChatBotAcademicGate
LLM_SITE_NAME=AcademicGate Chatbot

# Qdrant
QDRANT_URL=https://xxxx.cloud.qdrant.io
QDRANT_API_KEY=...
QDRANT_COLLECTION=academic_jobs
```

Dữ liệu CSV cần có trong `data/lookups/`, ít nhất gồm:

| File | Vai trò |
|---|---|
| `positions_final.csv` | Dữ liệu chính (có cột `text_for_rag`) |
| `country_clean.csv` | Lookup quốc gia (code, tên, lục địa) |
| `university_clean.csv` | Lookup trường đại học |
| `positions_researchareas.csv` | Junction job ↔ research area |
| `job_positiontype.csv` | Junction job ↔ position type |

## Nạp dữ liệu vào Qdrant

```bash
# Tạo collection, nạp dữ liệu và tạo payload indexes
python run_ingestion.py

# Chỉ tạo payload indexes (khi dữ liệu đã được nạp)
python run_ingestion.py --indexes-only
```

Quá trình nạp chia dữ liệu thành nhiều chunk, ưu tiên các job có research area trước, sau đó bổ sung các job mới nhất cho tới `MAX_RECORDS`.

## Chạy ứng dụng

```bash
streamlit run app.py
```

Mở trình duyệt tại `http://localhost:8501`, đặt câu hỏi hoặc dùng bộ lọc nhanh ở sidebar.

## Demo

![Demo](docs/images/demo_screenshot_1.png)

<p align="center">
  <img src="docs/images/rag_pipeline.png" alt="RAG pipeline" width="700">
</p>

## Luồng xử lý câu hỏi

1. **Parse**: LLM trích xuất bộ lọc có cấu trúc từ câu hỏi, gộp với bộ lọc ở sidebar.
2. **Search**: dense + sparse search song song trên Qdrant với filter, gộp bằng RRF.
3. **Rerank**: cộng điểm ưu tiên cho abstract đầy đủ, có lương, job mới.
4. **Generate**: dựng context từ top kết quả, gọi LLM trả lời bằng ngôn ngữ của người dùng.

## Ghi chú

- `positions_final.csv` và các file lookup bị `.gitignore` (dung lượng lớn) — cần tự cung cấp.
- Không commit file `.env` chứa API key.
- Kế hoạch chi tiết ban đầu xem tại [`RAG_Chatbot_Plan.md`](RAG_Chatbot_Plan.md).
