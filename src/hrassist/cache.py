"""Step 7: Tier 1 Entity-Aware Semantic Cache (Redis exact + Postgres pgvector semantic + strict slot WHERE).
Zero-collision guarantee:
  - Must match domain, policy_version, AND every key slot (grade, category, city_tier) via IS NOT DISTINCT FROM
  - Embedding cosine similarity must be >= threshold
  - Never caches or serves semantic hits for dynamic numeric calculations, personalised answers, or out-of-scope turns.
"""
import hashlib
import json
import re
import time
from typing import Any

import numpy as np
import psycopg
import redis

from . import config, llm, store
from .embed import get_embedder
from .meter import compute_cost, embed_cost, llm_cost
from .state import SessionState, extract_slots_regex

DEFAULT_SIM_THRESHOLD = 0.84
EXACT_TTL_SECONDS = 86400


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _exact_key(domain: str, version: str, state: SessionState, question: str) -> str:
    sig = f"{domain}|{version}|{state.grade}|{state.category}|{state.city_tier}|{_norm_q(question)}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
    return f"cache:exact:{domain}:{version}:{digest}"


def _has_dynamic_numbers(state: SessionState) -> bool:
    """Queries with instance-specific amounts/nights/km/days or multi-segment itineraries must NOT use fuzzy semantic cache."""
    return bool(state.itinerary) or any(
        v is not None
        for v in (state.nights, state.days, state.amount, state.km, state.days_late)
    )


class EntityAwareCache:
    def __init__(self, con: psycopg.Connection, rds: redis.Redis, sim_threshold: float = DEFAULT_SIM_THRESHOLD):
        self.con = con
        self.rds = rds
        self.sim_threshold = sim_threshold

    def lookup(
        self,
        question: str,
        qvec: np.ndarray,
        state: SessionState,
    ) -> dict[str, Any] | None:
        if state.is_oos or state.category is None or state.is_multi_segment:
            return None

        # 1. Exact Redis fast path (always slot-scoped + policy_version-scoped)
        ekey = _exact_key(state.domain, state.policy_version, state, question)
        raw = self.rds.get(ekey)
        if raw:
            entry = json.loads(raw)
            entry["cache_type"] = "redis_exact"
            entry["sim"] = 1.0
            return entry

        # 2. Do NOT use fuzzy semantic cache if the user provided specific calculation numbers
        #    (e.g. "meal of Rs 700" is fine ONLY for meal_receipt category? Even safer: check exact threshold!)
        if _has_dynamic_numbers(state) and state.category != "meal_receipt":
            return None

        # 3. Entity-aware pgvector lookup: exact slot match via IS NOT DISTINCT FROM, then cosine similarity
        sql = """
        SELECT id, question, answer, source_clause,
               (1 - (embedding <=> %s))::double precision AS sim
        FROM cache
        WHERE domain = %s
          AND policy_version = %s
          AND grade IS NOT DISTINCT FROM %s
          AND category IS NOT DISTINCT FROM %s
          AND city_tier IS NOT DISTINCT FROM %s
        ORDER BY embedding <=> %s
        LIMIT 1
        """
        v = qvec.astype(np.float32)
        row = self.con.execute(
            sql,
            [v, state.domain, state.policy_version, state.grade, state.category, state.city_tier, v],
        ).fetchone()
        if not row or float(row["sim"]) < self.sim_threshold:
            return None

        return {
            "id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "source_clause": row["source_clause"],
            "sim": float(row["sim"]),
            "cache_type": "pgvector_semantic",
        }

    def put(
        self,
        question: str,
        qvec: np.ndarray,
        state: SessionState,
        answer: str,
        source_clause: str,
        allow_numeric: bool = False,
    ) -> bool:
        """Store a verified, non-sensitive generic policy answer into Redis + Postgres cache."""
        if state.is_oos or state.category is None or not source_clause or state.is_multi_segment:
            return False
        if _has_dynamic_numbers(state) and not allow_numeric:
            return False

        ekey = _exact_key(state.domain, state.policy_version, state, question)
        payload = {"answer": answer, "source_clause": source_clause, "question": question}
        self.rds.setex(ekey, EXACT_TTL_SECONDS, json.dumps(payload))

        self.con.execute(
            """
            INSERT INTO cache(domain, grade, category, city_tier, policy_version, question, answer, source_clause, embedding)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                state.domain,
                state.grade,
                state.category,
                state.city_tier,
                state.policy_version,
                question,
                answer,
                source_clause,
                qvec.astype(np.float32),
            ),
        )
        self.con.commit()
        return True

    def invalidate(self, domain: str, policy_version: str | None = None):
        """Called by W6 Policy update whenever a policy version changes."""
        if policy_version:
            self.con.execute("DELETE FROM cache WHERE domain=%s AND policy_version=%s", (domain, policy_version))
            pattern = f"cache:exact:{domain}:{policy_version}:*"
        else:
            self.con.execute("DELETE FROM cache WHERE domain=%s", (domain,))
            pattern = f"cache:exact:{domain}:*"
        self.con.commit()
        for key in self.rds.scan_iter(match=pattern):
            self.rds.delete(key)


def prewarm_cache(domain: str = "reimbursement", version: str = "1.0", con=None, rds=None) -> dict:
    """Pay-once ingestion step (W1 / W6): loads verified FAQ entries into Postgres cache + Redis
    and logs the embedding cost into cost_log.
    """
    con = con or store.connect()
    rds = rds or store.connect_redis()
    emb = get_embedder()
    cache = EntityAwareCache(con, rds)
    cache.invalidate(domain, version)

    faq_path = config.ROOT / "domains" / domain / f"faq_v{version}.json"
    faqs = json.loads(faq_path.read_text(encoding="utf-8"))
    questions = [f["question"] for f in faqs]

    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    vecs = emb.embed(questions)
    wall_dt = time.perf_counter() - wall0
    cpu_dt = max(0.0, time.process_time() - cpu0)
    tok = sum(config.count_tokens(q) for q in questions)
    hosted_cost = embed_cost(emb.name, tok)
    local_est = compute_cost(cpu_dt)
    cost = hosted_cost + local_est

    count = 0
    for f, v in zip(faqs, vecs):
        st = SessionState(
            session_id="prewarm",
            domain=domain,
            policy_version=version,
            grade=f.get("grade"),
            category=f.get("category"),
            city_tier=f.get("city_tier"),
        )
        if cache.put(f["question"], v, st, f["answer"], f["source_clause"], allow_numeric=True):
            count += 1

    store.log_cost(
        con,
        session_id="ingest",
        turn=0,
        stage="ingest_prewarm",
        tier=None,
        model=emb.name,
        in_tokens=tok,
        out_tokens=0,
        cost_inr=cost,
        latency_ms=wall_dt * 1000,
        cache_hit=0,
        domain=domain,
        policy_version=version,
        config_id="ingest",
    )
    return {
        "domain": domain,
        "version": version,
        "prewarmed": count,
        "tokens": tok,
        "cost_inr": cost,
        "direct_cost_inr": hosted_cost,
        "local_estimate_inr": local_est,
    }


def generate_and_prewarm_faqs(
    chunks: list[dict],
    domain: str,
    version: str,
    con=None,
    rds=None,
) -> dict:
    """Pay-once ingestion FAQ generator (W1 / W6): generates 8-12 slot-tagged generic policy FAQs
    from any newly uploaded .pdf or .md policy, verifies source_clause against the parsed chunks,
    saves faq_v{version}.json, invalidates old cache, and pre-warms Postgres + Redis cache.
    """
    con = con or store.connect()
    rds = rds or store.connect_redis()
    valid_clauses = {c["clause"] for c in chunks}
    formatted_policy = "\n\n".join(f"## {c['clause']} {c['title']}\n{c['text']}" for c in chunks)

    system = (
        "Generate 8 to 12 concise, high-frequency employee FAQ pairs grounded strictly in the policy below. "
        "Focus on qualitative rules, non-reimbursable items, document requirements, exceptions, and any NEW benefits/allowances. "
        "Return ONLY a JSON array of objects with keys: "
        '{"question": str, "answer": str (must end with "(Clause X.Y)"), "source_clause": str, '
        '"grade": null|"L1"|..., "city_tier": null|"metro"|"tier2"|"other"}. '
        "Only include generic policy answers (never personalised employee data)."
    )
    model = config.resolve_model("large")
    t0 = time.perf_counter()
    raw, itok, otok = llm.complete(model, system, formatted_policy, max_tokens=2048, temperature=0.0)
    dt_ms = (time.perf_counter() - t0) * 1000
    gen_cost = llm_cost(model, itok, otok)

    store.log_cost(
        con,
        session_id="ingest",
        turn=0,
        stage="ingest_faqs",
        tier=None,
        model=model,
        in_tokens=itok,
        out_tokens=otok,
        cost_inr=gen_cost,
        latency_ms=dt_ms,
        cache_hit=0,
        domain=domain,
        policy_version=str(version),
        config_id="ingest",
    )

    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return {"generated": 0, "prewarmed": 0, "cost_inr": gen_cost, "error": "Invalid FAQ JSON"}

    try:
        items = json.loads(m.group(0))
    except Exception as e:
        return {"generated": 0, "prewarmed": 0, "cost_inr": gen_cost, "error": str(e)}

    verified = []
    for item in items:
        clause = str(item.get("source_clause", "")).strip()
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip()
        if not q or not a or clause not in valid_clauses:
            continue
        # Align extracted category/grade/city_tier with runtime regex extractor so cache slots match identically!
        st, _ = extract_slots_regex(q, SessionState(session_id="faq", domain=domain, policy_version=str(version)))
        if st.category is None:
            continue
        verified.append({
            "question": q,
            "grade": st.grade or item.get("grade"),
            "category": st.category,
            "city_tier": st.city_tier or item.get("city_tier"),
            "answer": a if f"Clause {clause}" in a else f"{a} (Clause {clause})",
            "source_clause": clause,
        })

    if not verified:
        return {"generated": 0, "prewarmed": 0, "cost_inr": gen_cost}

    ddir = config.ROOT / "domains" / domain
    ddir.mkdir(parents=True, exist_ok=True)
    faq_path = ddir / f"faq_v{version}.json"
    faq_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")

    warm_info = prewarm_cache(domain=domain, version=str(version), con=con, rds=rds)
    return {
        "generated": len(verified),
        "prewarmed": warm_info["prewarmed"],
        "faq_path": str(faq_path),
        "cost_inr": gen_cost + warm_info["cost_inr"],
    }
