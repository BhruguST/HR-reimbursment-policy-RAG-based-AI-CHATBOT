"""W1 / W6 ingestion & live policy digestion pipeline:
- Parses ANY .md or .pdf (via PyMuPDF) into clause-numbered chunks.
- Guarantees Postgres `chunks` and `cache` (plus Redis cache/state) contain ONLY the current
  active version for a domain, even across repeated uploads or re-uploads.
- Optionally auto-compiles Tier 0 JSON rules and generates/pre-warms Tier 1 FAQs from the new file.
- Meters every one-time embedding and LLM call into `cost_log` (cost_log history is preserved for audits).
"""
import re
import sys
import time
from pathlib import Path

import yaml

from . import config, store
from .embed import get_embedder
from .meter import compute_cost, embed_cost

MD_CLAUSE_RE = re.compile(r"^##\s+(\d+(?:\.\d+)*)\s+(.+)$", re.M)
PDF_CLAUSE_RE = re.compile(r"(?m)^(?:Section\s+|Clause\s+)?(\d+\.\d+)\s+([^\n]{2,120})$")


def parse_markdown_policy(md: str) -> tuple[dict, list[dict]]:
    meta = {}
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", md, re.S)
    if m:
        meta = yaml.safe_load(m.group(1)) or {}
        md = md[m.end():]
    hits = list(MD_CLAUSE_RE.finditer(md))
    chunks = []
    if hits:
        for i, h in enumerate(hits):
            end = hits[i + 1].start() if i + 1 < len(hits) else len(md)
            body = md[h.end():end].strip()
            if body:
                chunks.append({"clause": h.group(1), "title": h.group(2).strip(), "text": body})
    else:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        for idx, part in enumerate(splitter.split_text(md), 1):
            chunks.append({"clause": f"1.{idx}", "title": f"Section {idx}", "text": part.strip()})
    return meta, chunks


def parse_pdf_policy(path: Path, default_domain: str = "reimbursement", default_version: str = "1.0") -> tuple[dict, list[dict]]:
    import pymupdf

    doc = pymupdf.open(path)
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text("text"))
    doc.close()
    full_text = "\n".join(pages_text)

    meta = {"domain": default_domain, "version": str(default_version)}
    hits = list(PDF_CLAUSE_RE.finditer(full_text))
    chunks = []
    if hits:
        for i, h in enumerate(hits):
            end = hits[i + 1].start() if i + 1 < len(hits) else len(full_text)
            body = full_text[h.end():end].strip()
            if body:
                chunks.append({"clause": h.group(1), "title": h.group(2).strip(), "text": body})
    else:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        for idx, part in enumerate(splitter.split_text(full_text), 1):
            chunks.append({"clause": f"1.{idx}", "title": f"Section {idx}", "text": part.strip()})
    return meta, chunks


def parse_policy_file(path: Path, default_domain: str = "reimbursement", default_version: str = "1.0") -> tuple[dict, list[dict]]:
    if path.suffix.lower() == ".pdf":
        return parse_pdf_policy(path, default_domain=default_domain, default_version=default_version)
    return parse_markdown_policy(path.read_text(encoding="utf-8"))


def ingest_file(
    path: Path,
    domain: str = "reimbursement",
    version: str | None = None,
    con=None,
    replace_domain: bool = True,
) -> tuple[dict, list[dict]]:
    """Parse & embed a policy file into Postgres chunks.
    When replace_domain=True (default), wipes ALL older versions in `chunks` for this domain
    so the database always contains ONLY the current active version.
    """
    con = con or store.connect()
    emb = get_embedder()
    meta, chunks = parse_policy_file(path, default_domain=domain, default_version=version or "1.0")
    ver = str(version or meta.get("version", "1.0"))
    if not chunks:
        raise ValueError(f"No readable text/clauses extracted from {path.name}")

    if replace_domain:
        store.clear_domain_chunks(con, domain)
    else:
        store.clear_chunks(con, domain, ver)

    texts = [f"{c['clause']} {c['title']}. {c['text']}" for c in chunks]
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    vecs = emb.embed(texts)
    wall_dt = time.perf_counter() - wall0
    cpu_dt = max(0.0, time.process_time() - cpu0)
    tok = sum(config.count_tokens(t) for t in texts)
    hosted_cost = embed_cost(emb.name, tok)
    local_est = compute_cost(cpu_dt)
    cost = hosted_cost + local_est

    for c, v in zip(chunks, vecs):
        store.add_chunk(con, domain, ver, c["clause"], c["title"], c["text"], v)

    store.log_cost(
        con,
        session_id="ingest",
        turn=0,
        stage="ingest_embed",
        tier=None,
        model=emb.name,
        in_tokens=tok,
        out_tokens=0,
        cost_inr=cost,
        latency_ms=wall_dt * 1000,
        cache_hit=0,
        domain=domain,
        policy_version=ver,
        config_id="ingest",
    )
    con.commit()
    info = {
        "domain": domain,
        "version": ver,
        "file": path.name,
        "chunks": len(chunks),
        "tokens": tok,
        "cost_inr": cost,
        "direct_cost_inr": hosted_cost,
        "local_estimate_inr": local_est,
    }
    return info, chunks


def digest_policy_upload(
    file_path: Path,
    domain: str = "reimbursement",
    version: str = "1.1",
    compile_rules: bool = True,
    prewarm_faqs: bool = True,
    con=None,
    rds=None,
) -> dict:
    """Complete W6 Policy Update pipeline for ANY uploaded .pdf or .md (supports repeated re-uploads):
    1. Wipes all old policy chunks for `domain` in Postgres so DB holds ONLY the current version.
    2. Wipes all old cache entries (Postgres + Redis) and stale Redis session states.
    3. Parses & embeds the new policy into pgvector.
    4. Auto-compiles Tier 0 JSON rules from the uploaded file (if compile_rules=True).
    5. Auto-generates & pre-warms Tier 1 FAQs (if prewarm_faqs=True).
    6. Sets `active_version` in Postgres `domain_versions` so live chat switches immediately.
    """
    from .cache import EntityAwareCache, generate_and_prewarm_faqs
    from .rules import compile_rules_from_chunks

    con = con or store.connect()
    rds = rds or store.connect_redis()
    ver = str(version)

    # 1 & 2. Clear ALL old cache entries & stale sessions for this domain first
    EntityAwareCache(con, rds).invalidate(domain)
    store.clear_session_caches(rds)

    # 3. Replace Postgres chunks strictly with the new uploaded file
    embed_info, chunks = ingest_file(file_path, domain=domain, version=ver, con=con, replace_domain=True)
    total_cost = embed_info["cost_inr"]

    # 4. Compile Tier 0 JSON rules from the new chunks
    rules_info = {"compiled": False, "skipped": True, "cost_inr": 0.0}
    rules_file = config.ROOT / "domains" / domain / f"rules_v{ver}.json"
    if compile_rules:
        rules_info = compile_rules_from_chunks(chunks, domain=domain, version=ver, con=con)
        total_cost += float(rules_info.get("cost_inr", 0.0))
        if not rules_info.get("compiled") and rules_file.exists():
            rules_file.unlink()  # never leave stale rules on failed re-compile
    elif rules_file.exists() and ver != "1.0":
        rules_file.unlink()

    # 5. Generate & pre-warm Tier 1 FAQs from the new chunks
    faq_info = {"generated": 0, "prewarmed": 0, "skipped": True, "cost_inr": 0.0}
    if prewarm_faqs:
        faq_info = generate_and_prewarm_faqs(chunks, domain=domain, version=ver, con=con, rds=rds)
        total_cost += float(faq_info.get("cost_inr", 0.0))

    # 6. Mark this version active in Postgres
    has_rules = bool(rules_info.get("compiled")) or rules_file.exists()
    store.set_active_version(con, domain, ver, source_file=file_path.name, has_rules=has_rules)

    return {
        "status": "digested",
        "domain": domain,
        "active_version": ver,
        "file": file_path.name,
        "db_chunks_replaced": True,
        "cache_invalidated": True,
        "embed": embed_info,
        "rules": rules_info,
        "faqs": faq_info,
        "total_ingestion_cost_inr": round(total_cost, 6),
    }


def ingest_domain(domain: str = "reimbursement", con=None) -> dict:
    """Seed/restore a domain from its domain.yaml policy file(s) and mark it active."""
    con = con or store.connect()
    ddir = config.ROOT / "domains" / domain
    dcfg = yaml.safe_load((ddir / "domain.yaml").read_text(encoding="utf-8"))
    store.clear_domain_chunks(con, domain)
    total_cost, total_tok, total_chunks, last_ver, last_file = 0.0, 0, 0, "1.0", ""
    for fname in dcfg["policy_files"]:
        info, _ = ingest_file(ddir / fname, domain=domain, con=con, replace_domain=False)
        total_cost += info["cost_inr"]
        total_tok += info["tokens"]
        total_chunks += info["chunks"]
        last_ver = info["version"]
        last_file = fname
    has_rules = (ddir / f"rules_v{last_ver}.json").exists()
    store.set_active_version(con, domain, last_ver, source_file=last_file, has_rules=has_rules)
    return {"domain": domain, "version": last_ver, "chunks": total_chunks, "tokens": total_tok, "cost_inr": total_cost}


if __name__ == "__main__":
    print(ingest_domain(sys.argv[1] if len(sys.argv) > 1 else "reimbursement"))
