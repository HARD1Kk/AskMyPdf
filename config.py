from pathlib import Path
import os

# Base directory for your project
BASE_DIR = Path(__file__).resolve().parent

# Documents
DOCS_DIR = BASE_DIR / "documents"
DOCS_DIR.mkdir(exist_ok=True)

# Vector DB path (inside project, guaranteed writable)
VECTOR_DB_DIR = BASE_DIR / "chromadb_storage"
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

print(f"Using vector database at: {VECTOR_DB_DIR}")

# Models
OLLAMA_MODEL = "llama3.2:1b"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"

# OCR languages
EASYOCR_LANGS = ["en", "es", "fr", "ar", "hi", "ta", "te", "bn"]
