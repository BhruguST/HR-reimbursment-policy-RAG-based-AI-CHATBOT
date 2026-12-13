# Reconciled Evaluation & Cost Summary (price date: `2026-12-07`, `reimbursement v1.0`)

- **Workload:** `50` golden conversations (`58` turns), fingerprint `7cd60695c0a520a0`.
- **All-in formula (no double counting):** `All-in/Conv = Direct Variable + Fixed Infra (Assumed) + Amortized Direct Ingestion`.
- **Assumptions:** Fixed infra `₹3,000.00/mo ÷ 10,000 queries/mo = ₹0.3000/turn` (`includes_local_compute=true`); ingestion amortized over `50,000` lifetime queries.

| Config | Acc (Δ vs Base) | Grounded | Wrong Cache | T0+T1 % | Direct Var/Conv (₹) | Direct Sav | Local Est/Conv (₹, Memo) | Fixed Infra/Conv (₹) | Amort. Ingest/Conv (₹) | All-in/Conv (₹) | Cost/Correct (₹) | All-in Sav | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `baseline-v1` | 100.0% (base) | 100.0% | 0 | 0.0% | 0.023188 | 0.0% | 0.000090 | 0.348000 | 0.000000 | 0.371188 | ₹0.371188 | 0.0% | **PASS** |
| `opt-1-memory` | 96.0% (-4.0 pp) | 96.5% | 0 | 0.0% | 0.023698 | -2.2% | 0.000081 | 0.348000 | 0.000000 | 0.371698 | ₹0.387185 | -0.1% | **FAIL** |
| `opt-2-retrieval` | 100.0% (+0.0 pp) | 100.0% | 0 | 0.0% | 0.013870 | 40.2% | 0.001665 | 0.348000 | 0.000000 | 0.361870 | ₹0.361870 | 2.5% | **PASS** |
| `opt-3-rules` | 100.0% (+0.0 pp) | 100.0% | 0 | 75.9% | 0.002921 | 87.4% | 0.000328 | 0.348000 | 0.000000 | 0.350921 | ₹0.350921 | 5.5% | **PASS** |
| `opt-4-cache` | 100.0% (+0.0 pp) | 100.0% | 0 | 84.5% | 0.001993 | 91.4% | 0.000202 | 0.348000 | 0.000000 | 0.349993 | ₹0.349993 | 5.7% | **PASS** |
| `opt-5-router` | 100.0% (+0.0 pp) | 100.0% | 0 | 84.5% | 0.000536 | 97.7% | 0.000244 | 0.348000 | 0.000000 | 0.348536 | ₹0.348536 | 6.1% | **PASS** |
| `opt-6-full` | 100.0% (+0.0 pp) | 100.0% | 0 | 86.2% | 0.000908 | 96.1% | 0.000208 | 0.348000 | 0.000000 | 0.348908 | ₹0.348908 | 6.0% | **PASS** |
| `opt-7-final` | 100.0% (+0.0 pp) | 100.0% | 0 | 93.1% | 0.000204 | 99.1% | 0.000709 | 0.348000 | 0.000000 | 0.348204 | ₹0.348204 | 6.2% | **PASS** |

**Comparability notes:**
- opt-1-memory: 26/58 turns retrieved duplicate clause IDs (indicates unfiltered vector search saw another domain's chunks, e.g. leave policy, which were not present during the baseline-v1 run).
- Saved evaluation cost_log rows predating CPU-time instrumentation estimated local compute from elapsed wall time (time.perf_counter x ₹0.0005/s), not measured process CPU time; new runs record process CPU time (time.process_time) separately from wall latency.
- Saved opt-5-router and opt-6-full runs executed at different timestamps; opt-5-router refused all 5 out-of-scope turns without LLM calls, whereas opt-6-full invoked the small LLM on 4 out-of-scope turns (and blocked 1 at guard_in). Re-run `make eval-ablations` on a single commit for strictly contemporaneous isolation.
