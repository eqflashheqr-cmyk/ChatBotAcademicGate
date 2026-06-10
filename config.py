import os
from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.6-flash")
LLM_SITE_URL = os.getenv("LLM_SITE_URL", "https://github.com/eqflashheqr-cmyk/ChatBotAcademicGate")
LLM_SITE_NAME = os.getenv("LLM_SITE_NAME", "AcademicGate Chatbot")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "academic_jobs")

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
EMBED_DIMENSIONS = 1024
EMBED_BATCH_SIZE = 32
NUM_CHUNKS = 20

CSV_PATH = r"E:\Projects\ChatBotAcademicGate\data\lookups\positions_final.csv"
LOOKUP_DIR = "data/lookups"
CHUNK_SIZE = 500
MAX_RECORDS = 100_000

TOP_K = 20
RERANK_TOP_N = 5

MAX_TOKENS_ANSWER = 1500
MAX_CONTEXT_CHARS = 8000
