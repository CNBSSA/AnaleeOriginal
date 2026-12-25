# Work #11033 — Ask Analee insights panel load (characterisation)

**Date:** 2026-12-09  
**Branch:** `wo-11033-insights-load`  
**Surface:** Ask Analee (`/icountant`) → browser `fetch('/api/icountant/<id>/insights')`  
**Reproduce:** Log in → **Ask Analee** → first waiting transaction → watch **AI Insights** card spinner until text appears.

## Claim

The insights panel takes ~18s to populate (sometimes >20s on first load).

## Method

Benchmark script (committed): `scripts/wo11033_insights_benchmark.py`

- File-backed SQLite, full `create_app()` stack (same as pytest canary).
- Company with **entity-provisioned chart** (~1 090 active accounts via `provision_chart_if_missing`).
- Waiting bank line + **100 / 500 / 2 000** decided lines (only the insights API line matters; counts barely affect the API).
- Anthropic **mocked** with configurable per-call sleep (`SIMULATED_AI_LATENCY_SEC`) to separate network/AI wait from Python/DB work.
- SQL counted via SQLAlchemy `before_cursor_execute` on the request boundary.

Environment for numbers below: develop @ `513e5f9`, no `ANTHROPIC_API_KEY` (mocks only).

## What consumes the time

| Stage | Measured (mock AI instant) | Notes |
|--------|---------------------------|--------|
| **GET `/icountant` (shell)** | ~6–28 ms, **7 SQL**, ~63 KB HTML | Page returns immediately with spinner; **not** the 18 s complaint. Grows slowly with account dropdown size (~1 090 `<option>`s). |
| **GET `/api/icountant/<id>/insights`** (pre-fix) | ~38–45 ms server + **2× Claude** | **Before fix:** `generate_transaction_insights` called `categorize_transaction` (1× `messages.create`) then `messages.create` again for narrative — **two sequential round-trips**. |
| **Simulated production AI** | **2 × 9 s ≈ 18.0 s** wall (pre-fix) | Matches Chairman/Ezra observation; server overhead negligible vs API. |
| **Statement analysis helper** | &lt;1 ms for one line | `analyze_statement_transactions` on a single transaction in `_prepare_transaction_summary` — not material. |
| **Rendering** | Client-side only after JSON returns | `icountant.html` sets `textContent` / builds suggestion list — sub-millisecond. |

### Growth with data volume

| Transactions in workspace | `/icountant` SQL | Insights API SQL (pre-fix) | Insights API SQL (post-fix) | Anthropic calls (pre → post) |
|----------------------------:|-----------------:|-----------------------------:|----------------------------:|-----------------------------:|
| 100 | 7 | 221 | 5 | 2 → **1** |
| 500 | 7 | 221 | 5 | 2 → **1** |
| 2 000 | 7 | 7 | 5 | 2 → **1** |

Insights latency **does not scale** with transaction count (always one current line). The dropdown scales with **chart size** (HTML bytes ~63 KB here).

Pre-fix **221 SQL** on the insights request was dominated by the **first** `categorize_transaction` hop (separate client path); collapsing to one API call dropped this to **5 SQL** in the same benchmark.

## Root cause (bounded)

**Two sequential Anthropic API calls per insights load** — not an N+1 over transactions, not trial-balance core, not OCR ingest.

Code path (pre-fix):

1. `nlp_utils.categorize_transaction` → `client.messages.create` (max_tokens≈150).  
2. `ai_insights.FinancialInsightsGenerator.generate_transaction_insights` → second `client.messages.create` (max_tokens≈300–500).

Frozen / out-of-scope modules were **not** involved (`ocr_ingest.py`, `trial_balance_service.py` untouched).

## Smallest high-impact change

**One combined Claude call** in `generate_transaction_insights` returning `category|confidence|explanation`, `---`, then narrative — same information, half the round-trips.

## Fix applied on this branch (mechanical)

- **File:** `ai_insights.py` — `generate_transaction_insights` only.  
- **Test:** `tests/test_wo11033_insights_load.py` (asserts exactly **one** mocked `messages.create`; fails on unfixed twin-call path).  
- **Before/after (same benchmark, `SIMULATED_AI_LATENCY_SEC=9`):**

| Metric | Pre-fix | Post-fix |
|--------|---------|----------|
| Anthropic calls per insights load | 2 | **1** |
| Simulated wall time | **~18.0 s** | **~9.0 s** |
| Server time (instant mock) | ~42 ms | ~7 ms |

Live latency will still track model + network latency for that single call; expect roughly **half** the prior insights wait when API latency dominates.

## Not in scope (design / follow-up)

- Caching insights across page revisits (session or DB) — product decision.  
- Replacing personal-finance `CATEGORIES` vocabulary with chart links — separate from load time.  
- Further HTML/dropdown optimisation for 1 000+ account `<select>` — affects page weight, not the 18 s panel.

## Re-run benchmark

```bash
python3 scripts/wo11033_insights_benchmark.py
SIMULATED_AI_LATENCY_SEC=9 python3 scripts/wo11033_insights_benchmark.py
```