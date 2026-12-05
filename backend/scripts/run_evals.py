"""CLI runner for StockSense RAG, ML Forecasting, and Guardrail evaluations."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import evals  # noqa: E402
from app.db import Base, SessionLocal, engine  # noqa: E402
from app.seed import seed  # noqa: E402


if __name__ == "__main__":
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed(db)
        report = evals.run_all(db)
    summary = {
        "rag": {k: v for k, v in report["rag"].items() if k != "cases"},
        "forecasting": {k: v for k, v in report["forecasting"].items() if k != "scorecard"},
        "guardrails": report["guardrails"],
    }
    print(json.dumps(summary, indent=2))
