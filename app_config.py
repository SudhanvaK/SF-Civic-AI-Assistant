import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4.1-mini"

DATA_RAW = BASE_DIR / "data" / "raw" / "civic_data.csv"
INDEX_DIR = BASE_DIR / "data" / "index"
FEEDBACK_FILE = BASE_DIR / "feedback" / "feedback_log.csv"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K = 10  # Increased from 5 for better coverage with hybrid search
