"""Cost meter: every stage writes one cost_log row. All numbers in INR from the dated price table."""
import time
from contextlib import contextmanager

from . import config, store


def llm_cost(model: str, in_tok: int, out_tok: int) -> float:
    m = config.price_table()["models"][model]
    return (in_tok * m["in_per_m"] + out_tok * m["out_per_m"]) / 1e6


def embed_cost(embedder_name: str, tokens: int) -> float:
    return tokens * config.price_table()["embedding"].get(embedder_name, {"per_m": 0.0})["per_m"] / 1e6


def compute_cost(seconds: float) -> float:
    return seconds * config.price_table()["compute"]["inr_per_cpu_second"]


class Meter:
    """Per-turn meter bound to one config (baseline / optimised variant)."""

    def __init__(self, con, session_id, turn, config_id, domain="reimbursement", version="1.0"):
        self.con, self.sid, self.turn, self.cid = con, session_id, turn, config_id
        self.domain, self.version = domain, version
        self.total = 0.0

    def record(self, stage, cost, tier=None, model=None, in_tok=0, out_tok=0, latency_ms=0.0, cache_hit=0):
        self.total += cost
        store.log_cost(self.con, session_id=self.sid, turn=self.turn, stage=stage, tier=tier, model=model,
                       in_tokens=in_tok, out_tokens=out_tok, cost_inr=cost, latency_ms=latency_ms,
                       cache_hit=cache_hit, domain=self.domain, policy_version=self.version, config_id=self.cid)

    @contextmanager
    def timed(self, stage, **kw):
        """Meters CPU-time based compute cost for local stages (embed, retrieve, guardrails...)."""
        t = time.perf_counter()
        box = {"extra_cost": 0.0, "in_tok": 0}
        yield box
        dt = time.perf_counter() - t
        self.record(stage, compute_cost(dt) + box["extra_cost"], in_tok=box["in_tok"], latency_ms=dt * 1000, **kw)
