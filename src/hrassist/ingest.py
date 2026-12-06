"""W1 ingestion: parse policy markdown into clause chunks, embed, store. Cost logged (allocated later)."""
import re
import sys
import time

import yaml

from . import config, store
from .embed import get_embedder
from .meter import embed_cost

CLAUSE_RE = re.compile(r"^## (\d+\.\d+) (.+)$", re.M)


def parse_policy(md: str):
    meta = {}
    m = re.match(r"^---\n(.*?)\n---\n", md, re.S)
    if m:
        meta = yaml.safe_load(m.group(1))
        md = md[m.end():]
    hits = list(CLAUSE_RE.finditer(md))
    chunks = []
    for i, h in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(md)
        chunks.append({"clause": h.group(1), "title": h.group(2).strip(), "text": md[h.end():end].strip()})
    return meta, chunks


def ingest_domain(domain="reimbursement", con=None):
    con = con or store.connect()
    ddir = config.ROOT / "domains" / domain
    dcfg = yaml.safe_load((ddir / "domain.yaml").read_text(encoding="utf-8"))
    emb = get_embedder()
    total_cost, total_tok, n = 0.0, 0, 0
    for fname in dcfg["policy_files"]:
        meta, chunks = parse_policy((ddir / fname).read_text(encoding="utf-8"))
        version = str(meta["version"])
        store.clear_chunks(con, domain, version)
        texts = [f"{c['clause']} {c['title']}. {c['text']}" for c in chunks]
        t0 = time.perf_counter()
        vecs = emb.embed(texts)
        dt = time.perf_counter() - t0
        tok = sum(config.count_tokens(t) for t in texts)
        cost = embed_cost(emb.name, tok)
        for c, v in zip(chunks, vecs):
            store.add_chunk(con, domain, version, c["clause"], c["title"], c["text"], v)
        store.log_cost(con, session_id="ingest", turn=0, stage="ingest_embed", model=emb.name, in_tokens=tok,
                       out_tokens=0, cost_inr=cost, latency_ms=dt * 1000, cache_hit=0, domain=domain,
                       policy_version=version, config_id="ingest")
        total_cost += cost; total_tok += tok; n += len(chunks)
    con.commit()
    return {"domain": domain, "chunks": n, "tokens": total_tok, "cost_inr": total_cost}


if __name__ == "__main__":
    print(ingest_domain(sys.argv[1] if len(sys.argv) > 1 else "reimbursement"))
