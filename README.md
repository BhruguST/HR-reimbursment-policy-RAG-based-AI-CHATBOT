# CODERED'26 PS-01 — Cost-efficient HR assistant

Status: Steps 0–2 done (scaffold, policy v1.0, baseline RAG + cost meter). Next: golden set + `make eval` (step 3).

Run (from repo root, PowerShell):
    $env:PYTHONPATH="src"
    python -m unittest discover -s tests          # Gate 01 checks
    python -m hrassist.chat                       # CLI chat (baseline)
    python -m uvicorn hrassist.api:app            # POST /chat, GET /cost/{session}

Defaults to LLM_MODE=mock (offline, deterministic). Copy .env.example to .env and set LLM_MODE=live + key for real models.
Layout: domains/<name>/ (policy, slots, rules, golden) · src/hrassist/ (engine) · config/price_table.yaml (dated prices).
Dev store is SQLite; docker-compose.yml is the target Postgres/Redis/n8n/Grafana stack.
