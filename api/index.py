"""Vercel Python serverless entrypoint (FastAPI)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hrassist.cloud_app import app  # noqa: E402, F401
