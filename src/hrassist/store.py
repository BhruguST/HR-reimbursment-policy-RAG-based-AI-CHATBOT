"""Postgres+pgvector store and Redis session store."""
import json
from typing import Any

import numpy as np
import psycopg
import redis
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from . import config

ENSURE_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
  id serial PRIMARY KEY,
  domain text NOT NULL,
  policy_version text NOT NULL,
  clause text NOT NULL,
  title text NOT NULL,
  text text NOT NULL,
  embedding vector(384) NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(title,'') || ' ' || coalesce(text,''))) STORED
);
CREATE INDEX IF NOT EXISTS ix_chunks_filter ON chunks(domain, policy_version);
CREATE INDEX IF NOT EXISTS ix_chunks_tsv ON chunks USING gin(tsv);

CREATE TABLE IF NOT EXISTS cost_log (
  id bigserial PRIMARY KEY,
  session_id text NOT NULL,
  turn int NOT NULL,
  stage text NOT NULL,
  tier int,
  model text,
  in_tokens int DEFAULT 0,
  out_tokens int DEFAULT 0,
  cost_inr double precision DEFAULT 0.0,
  latency_ms double precision DEFAULT 0.0,
  cache_hit int DEFAULT 0,
  domain text,
  policy_version text,
  config_id text,
  ts timestamptz DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_cost_session ON cost_log(session_id, turn);
CREATE INDEX IF NOT EXISTS ix_cost_config ON cost_log(config_id);
CREATE INDEX IF NOT EXISTS ix_cost_domain ON cost_log(domain);

CREATE TABLE IF NOT EXISTS cache (
  id serial PRIMARY KEY,
  domain text NOT NULL,
  grade text,
  category text,
  city_tier text,
  policy_version text NOT NULL,
  question text NOT NULL,
  answer text NOT NULL,
  source_clause text NOT NULL,
  embedding vector(384) NOT NULL,
  created_at timestamptz DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_cache_slots ON cache(domain, grade, category, city_tier, policy_version);

CREATE TABLE IF NOT EXISTS domain_versions (
  domain text PRIMARY KEY,
  active_version text NOT NULL,
  source_file text,
  has_rules boolean DEFAULT false,
  updated_at timestamptz DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_runs (
  id serial PRIMARY KEY,
  config_id text NOT NULL,
  domain text NOT NULL,
  policy_version text NOT NULL,
  price_date text NOT NULL,
  conversations int NOT NULL,
  turns int NOT NULL,
  accuracy double precision NOT NULL,
  groundedness double precision NOT NULL,
  retrieval_hit_rate double precision NOT NULL,
  refusal_accuracy double precision NOT NULL,
  wrong_cache_hits int DEFAULT 0,
  cost_per_conv_inr double precision NOT NULL,
  cost_per_correct_inr double precision,
  tier0_pct double precision DEFAULT 0.0,
  tier1_pct double precision DEFAULT 0.0,
  tier2_pct double precision DEFAULT 0.0,
  tier3_pct double precision DEFAULT 0.0,
  gate_passed boolean NOT NULL,
  details jsonb,
  created_at timestamptz DEFAULT now()
);
ALTER TABLE eval_runs ALTER COLUMN cost_per_correct_inr DROP NOT NULL;
"""


def connect(dsn: str | None = None) -> psycopg.Connection:
    con = psycopg.connect(dsn or config.DATABASE_URL, row_factory=dict_row, autocommit=False, connect_timeout=5)
    con.execute(ENSURE_SCHEMA_SQL)
    con.commit()
    register_vector(con)
    return con


def ensure_connection(con: psycopg.Connection | None, dsn: str | None = None) -> psycopg.Connection:
    """Return a live Postgres connection, reconnecting transparently if Docker/PG restarted."""
    if con is not None and not con.closed:
        try:
            con.execute("SELECT 1")
            return con
        except Exception:
            try:
                con.close()
            except Exception:
                pass
    return connect(dsn)


def connect_redis(url: str | None = None) -> redis.Redis:
    return redis.Redis.from_url(url or config.REDIS_URL, decode_responses=True)


def clear_chunks(con: psycopg.Connection, domain: str, version: str):
    con.execute("DELETE FROM chunks WHERE domain=%s AND policy_version=%s", (domain, version))


def clear_domain_chunks(con: psycopg.Connection, domain: str):
    """Keep ONLY the current policy version in Postgres chunks for this domain."""
    con.execute("DELETE FROM chunks WHERE domain=%s", (domain,))


def clear_session_caches(rds: redis.Redis):
    """Flush stale Redis conversation states/histories when a policy version is replaced."""
    for pattern in ("state:*", "hist:*"):
        for key in rds.scan_iter(match=pattern):
            rds.delete(key)


def add_chunk(con: psycopg.Connection, domain: str, version: str, clause: str, title: str, text: str, emb: np.ndarray):
    con.execute(
        "INSERT INTO chunks(domain, policy_version, clause, title, text, embedding) VALUES(%s,%s,%s,%s,%s,%s)",
        (domain, version, clause, title, text, emb.astype(np.float32)),
    )


def search_vector(
    con: psycopg.Connection,
    qvec: np.ndarray,
    top_k: int = 10,
    domain: str | None = None,
    version: str | None = None,
) -> list[dict[str, Any]]:
    where, params = [], []
    if domain:
        where.append("domain=%s")
        params.append(domain)
    if version:
        where.append("policy_version=%s")
        params.append(version)
    wsql = ("WHERE " + " AND ".join(where)) if where else ""
    sql = (
        f"SELECT id, domain, policy_version, clause, title, text, "
        f"1 - (embedding <=> %s) AS sim "
        f"FROM chunks {wsql} ORDER BY embedding <=> %s LIMIT %s"
    )
    v = qvec.astype(np.float32)
    rows = con.execute(sql, [v, *params, v, top_k]).fetchall()
    return [dict(r) for r in rows]


def log_cost(con: psycopg.Connection, **kw):
    cols = [
        "session_id", "turn", "stage", "tier", "model",
        "in_tokens", "out_tokens", "cost_inr", "latency_ms",
        "cache_hit", "domain", "policy_version", "config_id",
    ]
    placeholders = ",".join(["%s"] * len(cols))
    con.execute(
        f"INSERT INTO cost_log({','.join(cols)}) VALUES({placeholders})",
        [kw.get(c) for c in cols],
    )
    con.commit()


def save_eval_run(con: psycopg.Connection, record: dict[str, Any]) -> int:
    cols = [
        "config_id", "domain", "policy_version", "price_date",
        "conversations", "turns", "accuracy", "groundedness",
        "retrieval_hit_rate", "refusal_accuracy", "wrong_cache_hits",
        "cost_per_conv_inr", "cost_per_correct_inr",
        "tier0_pct", "tier1_pct", "tier2_pct", "tier3_pct",
        "gate_passed", "details",
    ]
    vals = [json.dumps(record[c]) if c == "details" else record.get(c) for c in cols]
    row = con.execute(
        f"INSERT INTO eval_runs({','.join(cols)}) VALUES({','.join(['%s']*len(cols))}) RETURNING id",
        vals,
    ).fetchone()
    con.commit()
    return row["id"]


def get_history(r: redis.Redis, session_id: str, config_id: str) -> list[list[str]]:
    raw = r.get(f"hist:{config_id}:{session_id}")
    return json.loads(raw) if raw else []


def save_history(r: redis.Redis, session_id: str, config_id: str, hist: list[list[str]], ttl: int = 3600):
    r.setex(f"hist:{config_id}:{session_id}", ttl, json.dumps(hist))


def set_active_version(
    con: psycopg.Connection,
    domain: str,
    version: str,
    source_file: str | None = None,
    has_rules: bool = False,
):
    con.execute(
        """
        INSERT INTO domain_versions(domain, active_version, source_file, has_rules, updated_at)
        VALUES(%s, %s, %s, %s, now())
        ON CONFLICT (domain) DO UPDATE SET
          active_version = EXCLUDED.active_version,
          source_file = COALESCE(EXCLUDED.source_file, domain_versions.source_file),
          has_rules = EXCLUDED.has_rules,
          updated_at = now()
        """,
        (domain, str(version), source_file, has_rules),
    )
    con.commit()


def get_active_version(con: psycopg.Connection, domain: str = "reimbursement", default: str = "1.0") -> str:
    row = con.execute("SELECT active_version FROM domain_versions WHERE domain=%s", (domain,)).fetchone()
    return str(row["active_version"]) if row else default


def list_domain_versions(con: psycopg.Connection, domain: str = "reimbursement") -> list[str]:
    rows = con.execute(
        "SELECT DISTINCT policy_version FROM chunks WHERE domain=%s ORDER BY policy_version",
        (domain,),
    ).fetchall()
    return [str(r["policy_version"]) for r in rows]
