import os
from pathlib import Path

# Paths
ROOT = Path(__file__).parent
SCRIPTS_DIR = ROOT / "scripts"
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Files
FAISS_PATH = DATA_DIR / "index.faiss"
META_PATH = DATA_DIR / "meta.npy"
TEXT_PATH = DATA_DIR / "texts.npy"

# Embeddings model
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

# Retrieval
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 800))        # characters
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 120))  # characters
TOP_K = int(os.environ.get("TOP_K", 4))

# Optional LLM (OpenAI). If not set, we do extractive answers.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "groq-server-x2-large")
