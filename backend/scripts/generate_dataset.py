"""CLI script to generate the StockSense multi-table retail dataset in data/."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.dataset import generate_all  # noqa: E402


if __name__ == "__main__":
    info = generate_all()
    print(json.dumps(info, indent=2))
