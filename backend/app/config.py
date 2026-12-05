"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./planner.db")  # postgresql+psycopg2://... for PostgreSQL
JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-change-me")
JWT_MINUTES = int(os.getenv("JWT_MINUTES", "480"))
# Open-source LLM through Hugging Face Transformers, run locally. "none" turns the LLM off (rules only).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none")   # none | transformers
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")  # any HF chat model, e.g. Qwen/Qwen2.5-1.5B-Instruct
LLM_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "110"))
LLM_PRELOAD = os.getenv("LLM_PRELOAD", "1") == "1"  # load the model in the background at start-up
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # open-source embeddings for RAG
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
POLICY_DIR = Path(os.getenv("POLICY_DIR", BASE / "policies"))
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_store")
STATIC_DIR = Path(os.getenv("STATIC_DIR", BASE.parent.parent / "frontend"))

# Business rules (documented in policies/inventory_policy.md)
SAFETY_PCT = float(os.getenv("SAFETY_PCT", "0.10"))            # buffer kept above forecast
MOQ = int(os.getenv("MOQ", "50"))                               # supplier minimum order quantity
TRANSFER_COST_PER_UNIT = float(os.getenv("TRANSFER_COST_PER_UNIT", "45"))
TRANSFER_MAX_COST_RATIO = 0.25                                  # transfer only if cost < 25% of purchase cost
LEAD_TIME_DAYS = 7

BRANCHES = ["Bengaluru", "Chennai", "Hyderabad", "Delhi"]
PRODUCTS = ["Headphones", "Sneakers", "Smartwatch", "Backpack"]
