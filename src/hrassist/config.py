"""Settings, dated price table, and token counting."""
import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

_CANDIDATE_ROOTS = (Path(__file__).resolve().parents[2], Path.cwd())
ROOT = next(
    (p for p in _CANDIDATE_ROOTS if (p / "config" / "price_table.yaml").exists()),
    Path(__file__).resolve().parents[2],
)
load_dotenv(ROOT / ".env", override=False)

# Bridge common env var names to what LiteLLM expects
if os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
if os.environ.get("NVIDIA_API_KEY") and not os.environ.get("NVIDIA_NIM_API_KEY"):
    os.environ["NVIDIA_NIM_API_KEY"] = os.environ["NVIDIA_API_KEY"]

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://hr:hr@localhost:5432/hr")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

LARGE_MODEL = os.environ.get("LARGE_MODEL", "groq/openai/gpt-oss-120b")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "groq/openai/gpt-oss-20b")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "groq/qwen/qwen3.8-27b")
EMBEDDER = os.environ.get("EMBEDDER", "bge")


@lru_cache
def price_table() -> dict:
    return yaml.safe_load((ROOT / "config" / "price_table.yaml").read_text(encoding="utf-8"))


def resolve_model(role: str) -> str:
    if role == "large":
        return LARGE_MODEL
    if role == "small":
        return SMALL_MODEL
    if role == "judge":
        return JUDGE_MODEL
    raise ValueError(f"Unknown model role: {role}")


_enc = None
_tiktoken_checked = False


def count_tokens(text: str) -> int:
    global _enc, _tiktoken_checked
    s = text or ""
    if not s:
        return 0
    if not _tiktoken_checked:
        _tiktoken_checked = True
        try:
            import tiktoken
            _enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _enc = None
    if _enc is not None:
        return len(_enc.encode(s))
    return max(1, (len(s) + 3) // 4)
