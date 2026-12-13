<div align="center">

# HR Policy Assistant — Cost-Efficient AI Policy Engine
### CODERED'26 · Problem Statement 01 (a Galent product)

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](#environment--quick-start)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20%2B%20API-009688?logo=fastapi&logoColor=white)](#tech-stack--local-services)
[![PostgreSQL + pgvector](https://img.shields.io/badge/Postgres-pgvector-4169E1?logo=postgresql&logoColor=white)](#tech-stack--local-services)
[![Redis](https://img.shields.io/badge/Redis-State%20%26%20Cache-DC382D?logo=redis&logoColor=white)](#tech-stack--local-services)
[![Cost Accounting](https://img.shields.io/badge/Cost%20Reporting-4--Category%20Reconciled-10B981)](#transparent-4-category-cost-accounting)

A multi-turn, policy-grounded HR assistant engineered to minimize **cost per correct resolution** without compromising accuracy, citation groundedness, cache safety, or security guardrails.

[Quick Start](#environment--quick-start) · [Architecture](#architecture--answer-ladder) · [Cost Accounting](#transparent-4-category-cost-accounting) · [Project Structure](#repository-map) · [Codebase Mastery Plan](./STUDY_GUIDE.md)

</div>

---

## Highlights & Measured Evaluation Results

Evaluated on the `reimbursement v1.0` golden benchmark (**50 multi-turn conversations / 58 turns**, cross-family LLM judge `groq/qwen/qwen3.8-27b`, dated list prices `2026-12-07`):

| Metric | Unoptimised Baseline (`baseline-v1`) | Final Optimised Stack (`opt-7-final`) | Delta / Target |
|---|---:|---:|---|
| **Accuracy** | `100.0%` (50/50) | **`100.0%`** (50/50) | **+0.0 pp** (within 1 pp gate) |
| **Groundedness** | `100.0%` | **`100.0%`** | Every factual answer cites a policy clause |
| **Direct Variable Cost / Conv (LLM API)** | `₹0.023188` | **`₹0.000204`** | **99.1% reduction** |
| **Local Variable Estimate / Conv (Memo)** | `₹0.000090` | `₹0.000709` | Excluded from All-in (no double count) |
| **Allocated Fixed Infra / Conv (Assumed)** | `₹0.348000` | `₹0.348000` | `₹3,000/mo ÷ 10,000 q/mo × 58/50` |
| **Reconciled All-in Cost / Correct Conv** | `₹0.371188` | **`₹0.348204`** | **6.2% all-in reduction** at 10k/mo |
| **Zero-LLM Coverage (Tier 0 + Tier 1)** | `0.0%` | **`93.1%`** | Target: ≥ 50% |
| **Cache Collision Errors** | `0` | **`0`** | Strict slot + version match (Target: 0) |

> **Measurement & Scope Notice:** Direct LLM costs use provider-reported token usage multiplied by dated list prices in [`config/price_table.yaml`](./config/price_table.yaml). Local compute rates, monthly infrastructure allocation, policy lifetime query counts, and the 10k Zipf simulation are **explicit modeling assumptions** — not actual production cloud or vendor invoices. See [`reports/QUALITY_REPORT.md`](./reports/QUALITY_REPORT.md) for full reconciled tables and comparability limitations.

---

## Key Capabilities

- **Four-Tier Answer Ladder:** Resolves deterministic policy lookups, calculations, and multi-city itineraries at **Tier 0** (`₹0` LLM tokens) with Gate 01 `pgvector` clause verification, serves repeated generic FAQs from a **Tier 1** entity-aware cache with zero slot collisions, defaults complex queries to a **Tier 2** small LLM (`gpt-oss-20b`), and escalates to **Tier 3** (`gpt-oss-120b`) only when grounding or retrieval confidence fails.
- **Structured Multi-Turn Memory (No Transcript Replay):** Stores compact Pydantic state in Redis (`SessionState` + ordered `ItinerarySegment` list) so follow-ups like *"What about for L5?"* or *"L1"* preserve context and multi-city itineraries without re-billing conversation history.
- **Live Single-Version PDF / Markdown Policy Upload:** Upload any updated `.pdf` or `.md` in **Admin → Policy Upload** to replace Postgres `chunks` & `cache` cleanly with the new version, auto-compile Pydantic-validated Tier 0 JSON rules, pre-warm Tier 1 FAQs, and hot-reload live chat with zero restart.
- **Always-On Security Guardrails:** Presidio + regex PII masking (`EMP_ID`, `PAN`, email, phone, bank account), prompt-injection/secret-extraction/salary blocking, poisoned-document sanitization, and output leak checks — always metered in `cost_log`, never disabled for savings.
- **Plug-in Domain Packs:** Drop in new HR domains (such as [`domains/leave/`](./domains/leave/)) with zero engine changes via `DomainClassifier`.

---

## Architecture & Answer Ladder

```mermaid
flowchart TD
    U["Employee Chat UI / POST /chat"] --> G["Step 2: Input Guardrails\n(PII Masking + Injection Filter)"]
    G -->|Blocked| R0["Safe Refusal\n(₹0 LLM, metered in cost_log)"]
    G -->|Allowed| F["Friendly Zero-Cost Router\n(Greetings, Name Memory, Policy TOC)"]
    F -->|Policy Question| S["Structured State & Slot Extractor\n(Redis SessionState + Multi-City Itinerary)"]
    S --> E["Local BGE-Small Embedding\n(384-d normalized vector)"]
    E --> T0{"Tier 0: Compiled Rules\n+ pgvector Clause Verify"}
    T0 -->|Verified Match| OUT["Grounded Answer + Clause Citation"]
    T0 -->|Miss| T1{"Tier 1: Entity-Aware Cache\n(Redis Exact + pgvector Slot Match)"}
    T1 -->|Exact/Slot Hit| OUT
    T1 -->|Miss / Multi-Segment| RET["Hybrid Search (pgvector + FTS)\n+ Local BGE-Reranker (Top-3/4)"]
    RET --> OOS{"Out-of-Scope\nConfidence Gate"}
    OOS -->|Out of Scope| R1["Warm HR Refusal\n(₹0 LLM)"]
    OOS -->|In Scope| T2["Tier 2: Small LLM\n(groq/openai/gpt-oss-20b)"]
    T2 --> CHK{"Grounded &\nConfident?"}
    CHK -->|Yes| GO["Output Guardrail + Cache Write-Through"]
    CHK -->|No| T3["Tier 3: Large LLM Escalation\n(groq/openai/gpt-oss-120b)"]
    T3 --> GO
    GO --> OUT
    OUT --> M["4-Category Cost Meter\n(Postgres cost_log · Grafana · Langfuse)"]
```

---

## Tech Stack & Local Services

| Service / Component | Technology | Local Endpoint | Purpose |
|---|---|---|---|
| **Galent Web App + Core API** | FastAPI + Vanilla HTML/CSS/JS | `http://localhost:8000` | Employee Chat UI, Admin PDF Upload, Rules Editor, Cost & Analytics |
| **Vector + Hybrid + Cost Store** | PostgreSQL 16 + `pgvector` | `localhost:5432` (`hr`/`hr`) | `chunks` (vector + FTS), `cache`, `cost_log`, `domain_versions`, `eval_runs` |
| **Session & Exact Cache Store** | Redis 7 | `localhost:6379` | Structured `SessionState`, baseline history, exact Tier 1 cache |
| **Workflow Orchestration** | n8n (`W1`–`W7`) | `http://localhost:5678` | Automated ingest, chat, cost logging, eval, load sim, policy updates, alerts |
| **Live Cost Dashboard** | Grafana (auto-provisioned) | `http://localhost:3000` (`admin`/`hr`) | Real-time North Star KPI, stage cost breakdown, tier mix, eval history |
| **LLM Trace Verification** | Langfuse v2 | `http://localhost:3001` | Non-blocking REST traces cross-checking provider token counts |
| **Models & Local NLP** | LiteLLM, `BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`, Presidio | Groq API + local CPU | Generation/judge via Groq; embeddings, reranking & PII masking locally |

---

## Environment & Quick Start

> **Important:** All Python commands run through the `uv`-managed `.venv` (`pyproject.toml` + `uv.lock`). Never install project packages into global Python.

### 1. Configure Environment
```powershell
copy .env.example .env       # add GROQ_API_KEY (and optional GOOGLE_API_KEY)
```

### 2. Start Infrastructure & Launch App
```powershell
make up-all                  # start Postgres+pgvector, Redis, n8n, Grafana, Langfuse (requires Docker Desktop)
make n8n-import              # one-time import of n8n workflows W1..W7
make app                     # start Galent Web App + FastAPI -> open http://localhost:8000
```

> **Windows tip:** Open `http://localhost:8000` (not `0.0.0.0:8000`) in Chrome/Edge.

### 3. Useful Make Commands

| Category | Command | What It Does |
|---|---|---|
| **Infrastructure** | `make up` / `make up-all` / `make down` | Start Postgres+Redis, start full 5-container stack, or stop stack |
| **App & API** | `make app` / `make api` / `make ui` | Launch Galent Web App (`:8000`), dev reload API (`:8000`), or legacy Streamlit UI (`:8501`) |
| **Offline Tests** | `make test-unit` · `make test-guardrails` | Fast offline tests for rules, slots, guardrails (add `tests/test_cost_accounting.py` & `tests/test_multi_city_itinerary.py`) |
| **Full Tests** | `make test` | Run entire suite including live Postgres/Redis/LLM integration tests |
| **Evaluation** | `make eval CONFIG=baseline-v1` / `make eval-ablations` | Run golden benchmark on one config or the full isolated ablation suite |
| **Reports & Charts** | `make load-sim` · `make charts` · `make report` | Regenerate 10k Zipf simulation, Pareto/break-even PNGs, `summary.md`, and `QUALITY_REPORT.md` |
| **Models** | `make check-models` | Probe configured LLM endpoints and verify live model availability |

---

## Transparent 4-Category Cost Accounting

Every turn and ingestion step is logged to Postgres `cost_log` via [`src/hrassist/meter.py`](./src/hrassist/meter.py) and reconciled into four separate categories with **zero double counting**:

| Category | What's Included | Formula & Basis | Included in All-in? |
|---|---|---|---|
| **1. Direct Variable** | External LLM API calls (`llm`, LLM-fallback `slot`) + hosted embed/rerank fees | Provider-reported tokens × dated [`price_table.yaml`](./config/price_table.yaml) rates | **Yes** |
| **2. Local Estimate (Memo)** | Self-hosted `embed`, `retrieve`, `rerank`, `cache`, `guard_in`, `guard_out` | Measured Python process CPU time (`time.process_time()`) × assumed `₹0.0005/CPU-s` *(historical rows used wall-time proxy, flagged in reports)* | **No (Memo)** when `includes_local_compute=true` |
| **3. Allocated Fixed Infra** | Monthly host/container budget spread over query volume | **Assumed:** `₹3,000/mo ÷ 10,000 q/mo = ₹0.30/turn` | **Yes** |
| **4. One-Time Policy Ingestion** | Per-version `ingest_embed`, `ingest_rules`, `ingest_faqs`, `ingest_prewarm` | Deduplicated to latest event per stage per `(domain, version)`; amortized over `50,000` assumed lifetime queries | **Yes** (direct share) |

**Anti-Double-Counting Controls:**
1. **Context tokens** are already billed inside LLM `prompt_tokens`; `stage='context'` logs token counts for telemetry only and enforces `cost_inr == 0.0`.
2. **Local compute** runs on the allocated fixed infrastructure (`infra.includes_local_compute: true`), so local CPU estimates are shown separately as a memo and excluded from All-in totals.
3. **Zero-correct edge case:** `Cost / Correct = Total All-in Cost / correct_conversations` returns `N/A (0 correct)` (never `₹0.00`) when zero conversations are answered correctly.

---

## Repository Map

```text
Codered26/
├── config/
│   └── price_table.yaml            # Dated model prices (INR/1M tok) & explicit allocation assumptions
├── domains/
│   ├── reimbursement/              # Active domain pack: policy_v1.0.md, policy_v1.1.pdf, rules_v*.json, faq_v*.json, slots.yaml, golden.jsonl
│   └── leave/                      # Plug-in second domain pack (zero engine changes)
├── src/hrassist/
│   ├── config.py                   # Env/dotenv loader, price_table(), model resolver, tiktoken counter
│   ├── store.py                    # Postgres+pgvector schema, reconnect helper, vector search, cost_log & eval_runs SQL, Redis history
│   ├── embed.py                    # Local BAAI/bge-small-en-v1.5 (384-d) embedder singleton
│   ├── llm.py                      # LiteLLM wrapper (temperature=0, 429 retry/backoff, async Langfuse v2 REST tracer)
│   ├── meter.py                    # 4-category cost meter, CPU vs wall timing, deduplicated ingestion, reconciliation & comparability checker
│   ├── ingest.py                   # .md/.pdf (PyMuPDF) clause parser + single-version DB replacement pipeline
│   ├── state.py                    # Redis Pydantic SessionState, multi-city ItinerarySegment parser, policy city catalog, contextual query builder
│   ├── rules.py                    # Tier 0 deterministic rules engine, dynamic long-stay parser, multi-city evaluator, LLM rule compiler
│   ├── cache.py                    # Tier 1 Redis exact + pgvector slot/version-strict semantic cache + FAQ generator/pre-warmer
│   ├── retrieval.py                # Metadata-filtered hybrid search (pgvector + FTS), local BGE reranker, clause verifier, compressed prompt
│   ├── guardrails.py               # Presidio + regex PII masking, prompt-injection/secret filter, document sanitizer, output leak guard
│   ├── domain_router.py            # Keyword domain classifier for plug-in multi-domain routing
│   ├── baseline.py                 # Fair unoptimised RAG baseline (top-10 vector, transcript replay, large LLM every turn)
│   ├── assistant.py                # Unified Answer Ladder (opt-1-memory .. opt-7-final) with version/mtime hot-reload
│   ├── api.py                      # FastAPI service hosting Web UI + all chat, admin, cost & n8n endpoints
│   ├── web/                        # Dark-obsidian frontend (index.html, styles.css, app.js)
│   ├── eval_harness.py             # Golden set runner, cross-family LLM judge, accuracy gate, isolated workload fingerprinting
│   ├── run_ablations.py            # Sequential runner for baseline-v1 + opt-1-memory..opt-7-final + report/chart regeneration
│   ├── load_sim.py                 # Modeled 10,000-query Zipf scalability & break-even simulator
│   ├── charts.py                   # Pareto chart (pareto.png) & reconciled summary.md generator
│   ├── report_gen.py               # Reproducible QUALITY_REPORT.md generator
│   ├── issues_pdf.py               # Living Quality Issues & User Complaints PDF generator (QUALITY_ISSUES_LOG.pdf)
│   ├── check_models.py             # Live LLM provider probe & smoke test
│   └── ui.py                       # Legacy Streamlit UI (make ui)
├── infra/
│   ├── postgres-init/01_schema.sql # Initial Postgres+pgvector DDL
│   └── grafana/                    # Auto-provisioned Postgres datasource & live cost dashboard JSON
├── n8n/                            # 7 importable workflow JSONs (W1_ingest .. W7_alerts)
├── reports/                        # Generated eval JSONs, QUALITY_REPORT.md, QUALITY_ISSUES_LOG.pdf, summary.md, PNG charts
├── sample_uploads/                 # Sample Galent_Reimbursement_Policy_v1.1.pdf for live Admin upload demos
├── tests/                          # Unit, cost-accounting, multi-city itinerary, guardrail, ladder, policy-update & API tests
├── Makefile                        # One-command dev, test, eval, and report targets
├── docker-compose.yml              # 5-service local stack
├── STUDY_GUIDE.md                  # Complete zero-to-mastery study plan covering every file, class & function
└── pyproject.toml / uv.lock        # Locked uv virtual environment dependencies
```

---

## Want to Master Every File, Class & Function?

Follow the structured **[Codebase Mastery & Study Plan (`STUDY_GUIDE.md`)](./STUDY_GUIDE.md)** — a 7-phase, step-by-step walkthrough covering:
- **Every single Python module, class, method, and helper function** across `src/hrassist/` and `tests/`
- **Every database table, API endpoint, frontend controller, n8n workflow, and Grafana panel**
- **5 end-to-end runtime trace drills** (single-city calc, 3-city itinerary + `"L1"` follow-up, cache collision defense, prompt-injection block, live PDF hot-reload)
- **15 judge & technical-interview Q&A mastery checks** so you can explain any line of the system from first principles.
