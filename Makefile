# All Python commands run inside the project venv (.venv) only.
PY := .venv/Scripts/python.exe
CONFIG ?= baseline-v1

.PHONY: up up-all down n8n-import ingest test test-unit test-guardrails eval eval-opt eval-full eval-ablations load-sim charts report issues-pdf api app ui check-models

up:
	docker compose up -d postgres redis

up-all:
	docker compose up -d

down:
	docker compose down

n8n-import:
	docker compose exec n8n n8n import:workflow --separate --input=/workflows

ingest:
	$(PY) -m hrassist.ingest reimbursement

test-unit:
	$(PY) -m pytest tests/test_rules_and_slots.py -v

test-guardrails:
	$(PY) -m pytest tests/test_guardrails.py -v

test:
	$(PY) -m pytest tests/ -v

eval:
	$(PY) -m hrassist.eval_harness --config $(CONFIG)

eval-opt:
	$(PY) -m hrassist.eval_harness --config opt-5-router

eval-full:
	$(PY) -m hrassist.eval_harness --config opt-6-full

eval-ablations:
	$(PY) -m hrassist.run_ablations

load-sim:
	$(PY) -m hrassist.load_sim

charts:
	$(PY) -m hrassist.charts

report:
	$(PY) -m hrassist.report_gen

issues-pdf:
	$(PY) -m hrassist.issues_pdf

check-models:
	$(PY) -m hrassist.check_models

api:
	$(PY) -m uvicorn hrassist.api:app --reload --reload-dir src --port 8000

app:
	$(PY) -m uvicorn hrassist.api:app --reload --reload-dir src --host 0.0.0.0 --port 8000

ui:
	$(PY) -m streamlit run src/hrassist/ui.py --server.port 8501
