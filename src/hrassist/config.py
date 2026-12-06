"""Settings, price table, and token counting."""
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env()

LLM_MODE = os.environ.get("LLM_MODE", "mock")
LARGE_MODEL = os.environ.get("LARGE_MODEL", "gemini/gemini-2.5-pro")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "gemini/gemini-2.5-flash")
EMBEDDER = os.environ.get("EMBEDDER", "hash")
DB_PATH = Path(os.environ.get("DB_PATH", str(ROOT / "data" / "hr.db")))
if not DB_PATH.is_absolute():
    DB_PATH = ROOT / DB_PATH


@lru_cache
def price_table() -> dict:
    return yaml.safe_load((ROOT / "config" / "price_table.yaml").read_text(encoding="utf-8"))


def resolve_model(role: str) -> str:
    """role: 'large' | 'small'. In mock mode returns the mock stand-in (same price class)."""
    if LLM_MODE == "mock":
        return f"mock-{role}"
    return LARGE_MODEL if role == "large" else SMALL_MODEL


_enc = None


def count_tokens(text: str) -> int:
    """tiktoken if its encoding is available offline, else ~4 chars/token."""
    global _enc
    if _enc is None:
        try:
            import tiktoken
            _enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _enc = False
    if _enc:
        return len(_enc.encode(text))
    return max(1, len(text) // 4)
