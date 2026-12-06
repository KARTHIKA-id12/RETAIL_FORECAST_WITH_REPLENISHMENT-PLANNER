"""Central configuration. Loads ../.env when present; every value can be overridden via environment variables."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent

try:
    from dotenv import load_dotenv
    env_file = ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)
except ImportError:
    pass

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./planner.db")  # postgresql+psycopg2://... for PostgreSQL
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")               # development | production
LOG_FORMAT = os.getenv("LOG_FORMAT", "json")                        # json | text
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
LOGIN_MAX_ATTEMPTS = int(os.getenv("LOGIN_MAX_ATTEMPTS", "10"))
LOGIN_WINDOW_SEC = int(os.getenv("LOGIN_WINDOW_SEC", "60"))
JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-change-me-at-least-32-bytes-key")
JWT_MINUTES = int(os.getenv("JWT_MINUTES", "480"))

# Open-source LLM through Hugging Face Transformers, run locally. "none" turns the LLM off (rules only).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "transformers")   # none | transformers
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")  # any HF chat model
LLM_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "90"))
LLM_PRELOAD = os.getenv("LLM_PRELOAD", "1") == "1"  # load the model in the background at start-up
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # open-source embeddings for RAG

CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
POLICY_DIR = Path(os.getenv("POLICY_DIR", BASE / "policies"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_store")
STATIC_DIR = Path(os.getenv("STATIC_DIR", ROOT / "frontend"))

# Business rules (documented in policies/inventory_policy.md)
SAFETY_PCT = float(os.getenv("SAFETY_PCT", "0.10"))            # buffer kept above forecast
MOQ = int(os.getenv("MOQ", "50"))                               # supplier minimum order quantity
TRANSFER_COST_PER_UNIT = float(os.getenv("TRANSFER_COST_PER_UNIT", "45"))
TRANSFER_MAX_COST_RATIO = 0.25                                  # transfer only if cost < 25% of purchase cost
LEAD_TIME_DAYS = 7

BRANCHES = ["Bengaluru", "Chennai", "Hyderabad", "Delhi"]
PRODUCTS = ["Headphones", "Sneakers", "Smartwatch", "Backpack", "Powerbank", "Earbuds"]
