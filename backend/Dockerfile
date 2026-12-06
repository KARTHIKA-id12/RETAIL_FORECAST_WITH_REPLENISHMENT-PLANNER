# Retail planner API: FastAPI + LangGraph + open-source LLM (Hugging Face Transformers, CPU).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /srv

# 1) CPU-only PyTorch (about 200 MB instead of several GB of CUDA libraries)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2) Python dependencies
COPY requirements.txt requirements-llm.txt ./
RUN pip install -r requirements.txt -r requirements-llm.txt

# 3) Bake the open-source models into the image so the container runs fully offline
ARG LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct
ARG EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN python -c "import os; from huggingface_hub import snapshot_download as d; d('${LLM_MODEL}'); d('${EMBED_MODEL}')"
ENV LLM_MODEL=${LLM_MODEL} EMBED_MODEL=${EMBED_MODEL} LLM_PROVIDER=transformers HF_HUB_OFFLINE=1

COPY alembic.ini ./
COPY alembic alembic
COPY scripts scripts
COPY app app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
