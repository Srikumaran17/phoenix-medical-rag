from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

# Project root: D:\phoenix
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directory
DATA_DIR = BASE_DIR / "data"

# Trusted medical knowledge PDFs
KNOWLEDGE_BASE_DIR = DATA_DIR / "documents"

# Patient-uploaded PDFs
INCOMING_DIR = DATA_DIR / "incoming"

# FAISS index + metadata
INDEX_DIR = BASE_DIR / "index"

FAISS_INDEX_PATH = INDEX_DIR / "medical.index"

METADATA_PATH = INDEX_DIR / "metadata.json"


# =========================================================
# EMBEDDING MODEL
# =========================================================

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# =========================================================
# CHUNKING
# =========================================================

# Smaller chunks help keep individual clinical concepts
# more focused during semantic retrieval.

CHUNK_SIZE = 500

CHUNK_OVERLAP = 75


# =========================================================
# RETRIEVAL
# =========================================================

TOP_K = 5


# =========================================================
# CREATE DIRECTORIES
# =========================================================

KNOWLEDGE_BASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

INCOMING_DIR.mkdir(
    parents=True,
    exist_ok=True
)

INDEX_DIR.mkdir(
    parents=True,
    exist_ok=True
)