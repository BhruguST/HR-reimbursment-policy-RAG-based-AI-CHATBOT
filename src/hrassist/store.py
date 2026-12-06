"""SQLite store: chunks (with embeddings), cost_log. Swap for Postgres+pgvector in the docker stack."""
import sqlite3
import time

import numpy as np

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  domain TEXT, policy_version TEXT, clause TEXT, title TEXT, text TEXT, embedding BLOB
);
CREATE TABLE IF NOT EXISTS cost_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT, turn INTEGER, stage TEXT, tier INTEGER, model TEXT,
  in_tokens INTEGER, out_tokens INTEGER, cost_inr REAL, latency_ms REAL,
  cache_hit INTEGER, domain TEXT, policy_version TEXT, config_id TEXT, ts REAL
);
CREATE INDEX IF NOT EXISTS ix_cost_session ON cost_log(session_id, turn);
"""


def connect(path=None):
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def clear_chunks(con, domain, version):
    con.execute("DELETE FROM chunks WHERE domain=? AND policy_version=?", (domain, version))


def add_chunk(con, domain, version, clause, title, text, emb: np.ndarray):
    con.execute(
        "INSERT INTO chunks(domain,policy_version,clause,title,text,embedding) VALUES(?,?,?,?,?,?)",
        (domain, version, clause, title, text, emb.astype(np.float32).tobytes()),
    )


def load_chunks(con, domain=None, version=None):
    q, a = "SELECT * FROM chunks WHERE 1=1", []
    if domain:
        q += " AND domain=?"; a.append(domain)
    if version:
        q += " AND policy_version=?"; a.append(version)
    rows = con.execute(q, a).fetchall()
    if not rows:
        return [], np.zeros((0, 1), dtype=np.float32)
    mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    return rows, mat


def log_cost(con, **kw):
    kw.setdefault("ts", time.time())
    cols = ["session_id", "turn", "stage", "tier", "model", "in_tokens", "out_tokens", "cost_inr",
            "latency_ms", "cache_hit", "domain", "policy_version", "config_id", "ts"]
    con.execute(f"INSERT INTO cost_log({','.join(cols)}) VALUES({','.join('?'*len(cols))})",
                [kw.get(c) for c in cols])
    con.commit()
