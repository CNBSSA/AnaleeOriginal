# Work #11377 — Financial Insights truncation / section fragmentation (Stage 0 plan)

**Funnel:** CNBSSA/work-orders #851  
**Authority:** Chairman, 16 Dec 2026 — *plan first, recommended*; Keith launch terms — **no higher AI spend and no frozen-file code until the Chairman rules on this plan.**  
**Stage:** PLAN ONLY (no product code in this commit).

## Launch verification (first-hand, this branch)

| Check | Expected | Actual |
|-------|----------|--------|
| Repository | `CNBSSA/AnaleeOriginal` | Same |
| Branch | `wo-11377-insights-truncation-plan` | Same |
| `HEAD` | `b744a089d4bf0c68055d25cbdbaff94b498a313d` | Match |
| `HEAD^{tree}` | `bcdc9420decae364c240c6d81eb491e85ac3c8d0` | Match |
| Gated #11015 branch base | Same commit/tree as above | Confirmed at launch (Keith) |
| `develop` at launch | `a4d9d9fe162f793d59cd861c4297e204bb872ffd` (#11015 merge pending) | Not re-fetched in this docs-only stage |
| `main` at launch | `5038c3cdb4f002d93151ca0d96a99797287b2ce6` | Not re-fetched in this docs-only stage |

Keith ruled the **exact gated tree** suffices for this plan; Keith will re-prove against the merged tree at Gate 1. This branch must not interfere with #11015 merge sequencing.

**CI fence (read from `.github/workflows/ci.yml`, not run locally):** `test` → `pytest tests/ -q`; `migrate-postgres` → `flask db upgrade` then `pytest tests/test_postgres_migrations.py -q`. Local runs are not CI.

---

## 1. Defect summary (register + staging specimen)

**Register:** `product-defect-register.xlsx` (Analee sheet row 57), funnel #845 comment 7792802854.

**Chairman-approved staging TEST generation** (16 Dec 2026, ~21:22–21:23 EST), workspace **Riverside Trading (Pty) Ltd — TEST**:

| Surface | Figures (as reported) |
|---------|------------------------|
| Ledger-oriented summary (AI prompt input) | Income **R5,321.10**, Expenses **R1,533.33**, Net **R3,787.77**, **6** transactions |
| Bank statement analysis (deterministic) | Money in **R5,471.10**, out **R1,533.33**, net **R3,937.77**, **6** lines |
| Trial Balance | Dr = Cr = **R5,471.10** |

**Observed UI (human, one Generate click):**

- **Key Insights** — narrative ended abruptly (around “notable flags”).
- **Risk Factors** — repeated the opening, truncated mid-word.
- **Optimization Opportunities** — empty.
- **Strategic Recommendations** — only a single expense-total line (*Total Expenses: R1,533.33 across 3 transactions*).
- **Cash Flow Analysis** — populated (deterministic path).
- **Raw markdown** in the same specimen is **Work #11015** (plain-text cure) — separate; do not conflate.

**Unproved (must not be asserted in build or ops):** whether `max_tokens` actually fired; model id; environment (`FLASK_ENV`); API cost; whether categorisation succeeded on the latest transaction.

**Accounting invariants (unchanged by any fix):**

- Financial Insights **writes no journal / GL** — read-only narrative + deterministic statement/cash-flow blocks.
- Deterministic figures stay **R5,471.10 / R1,533.33 / R3,937.77 / 6** (statement) and Trial Balance **Dr = Cr = R5,471.10**.
- **s.86(4) / LPFF:** N/A (Analee standalone; no trust posting).

---

## 2. Reproduction on paper (code at plan head)

### 2.1 Data path for one Generate click

```mermaid
sequenceDiagram
    participant UI as financial_insights.html
    participant POST as routes.generate_insights
    participant AI as ai_insights.generate_insights
    participant CAT as nlp_utils.categorize_transaction
    participant ST as statement_insights
    participant X as routes._parse/_extract_*
    participant SESS as session.financial_advice

    UI->>POST: POST /generate-insights
    POST->>ST: analyze_statement_transactions + cash_flow_analysis_from_statement
    POST->>AI: generate_insights(transaction_data)
    AI->>ST: analyze_statement_transactions (again, inside generator)
    AI->>CAT: latest transaction description (extra API call)
    AI->>AI: Claude messages.create max_tokens 300 prod / 500 dev
    Note over AI: stop_reason not read; text only
    POST->>X: split one string into 4 sections
    X->>SESS: financial_advice dict
    UI->>UI: GET /financial-insights via sanitize_financial_advice_for_display
```

### 2.2 Generator: one free-text blob, tight cap, silent truncation

`ai_insights.FinancialInsightsGenerator.generate_insights` (`ai_insights.py:151-228`):

- Builds a **large user prompt** via `_prepare_transaction_summary` (`ai_insights.py:237-303`): ledger totals, income bridge, **full** `format_statement_analysis_for_prompt(analyze_statement_transactions(...))`, category breakdown, latest transaction line.
- **Separate paid call:** `categorize_transaction(latest_transaction['description'])` (`ai_insights.py:163-175`) — same pattern as held **#11033** (Analyze Data categorisation direction); coordinate, do not fold into this work without explicit scope.
- **Single** narrative call: user content `"Analyze these financial transactions and provide key insights: {transaction_summary}"` with **no section contract, no bullet schema, no length budget** (`ai_insights.py:190-198`).
- `max_tokens`: **300** if `FLASK_ENV == 'production'`, else **500** (`ai_insights.py:181-188`). Same pattern in `generate_transaction_insights` (`ai_insights.py:104-105`).
- Response handling: `insights = response.content[0].text` only — **`stop_reason` is never inspected** (`ai_insights.py:200-201`). A cap hit is **indistinguishable from a complete answer** downstream.

**Proven:** architecture makes silent truncation possible. **Inferred, not proven for Riverside:** the 300-token ceiling bit on that specimen (would need `stop_reason == 'max_tokens'` from a replay).

`generate_transaction_insights` (`ai_insights.py:65-141`) mirrors the same cap and no `stop_reason` check; adds the same categorisation pre-call. Used by iCountant and ancillary analyzers (see impact map).

### 2.3 Page: scrape one string into four sections

`routes.generate_insights` (`routes.py:1315-1327`) stores:

| Session key | Source |
|-------------|--------|
| `key_insights` | `_parse_insights(insights['insights'])` — essentially full text, plain-stripped |
| `risk_factors` | `_extract_risk_factors(insights['insights'])` |
| `optimization_opportunities` | `_extract_opportunities(insights['insights'])` |
| `strategic_recommendations` | `_extract_recommendations(insights['insights'])` |
| `statement_analysis` | Generator or route (deterministic) |
| `cash_flow_analysis` | `cash_flow_analysis_from_statement` (deterministic) |

Extractor behaviour (proven defects in **routing logic**, not #11015 markdown display):

**`_extract_risk_factors`** (`routes.py:1351-1376`):

- Enters “risk section” when any line contains `risk|concern|warning|caution|threat` (case-insensitive).
- Collects **only** lines starting with `- • * ·`.
- **Any other non-empty line ends the section** (`routes.py:1368-1369`).
- If **no bullets** were collected but `insights_text` is non-empty → **`return [plain_insights_text(insights_text[:200])]`** (`routes.py:1372-1373`). This **forces the first 200 characters of the full narrative into Risk Factors** — matches “repeated the opening, truncated mid-word” when Key Insights already shows the full (truncated) body.

**`_extract_opportunities`** (`routes.py:1378-1399`): keyword gate (`opportunit|optimiz|improve|saving|growth|potential`); same bullet-only rule; **no fallback** → `[]` if model used prose, numbered lists, or headings without bullet markers → matches **empty Optimization Opportunities**.

**`_extract_recommendations`** (`routes.py:1401-1422`): keywords include `recommend|suggest|action|strategy|consider|should`; same bullet-only rule. A lone summary line like *Total Expenses: R1,533.33 across 3 transactions* can enter the section via keyword overlap (e.g. text elsewhere containing “should”, or a bullet line copied from the prompt summary) while other recommendation bullets are dropped when prose breaks the section — matches **thin Strategic Recommendations**.

**`_parse_insights`** (`routes.py:1339-1349`): returns **entire** `insights_text` (plain). If the model output stops mid-sentence (cap or natural), Key Insights shows that **abrupt end** with no “incomplete” banner.

### 2.4 Deterministic surfaces (already truthful)

- `services.statement_insights.analyze_statement_transactions` — Bank statement analysis card (`templates/financial_insights.html:28-96`).
- `services.statement_insights.cash_flow_analysis_from_statement` (`statement_insights.py:252-303`) — Cash Flow section; populated in specimen independently of AI section scraping.
- `ai_insights._generate_fallback_insights` (`ai_insights.py:305-367`) — prose blocks with explicit “basic / no live AI”; still fed through the **same extractors** on the page path when AI is off but success path runs (extractor bugs still apply to fallback text).

### 2.5 Specimen-shaped narrative (synthetic trace)

Assume the model returns prose (no bullets) mentioning risks and opportunities, or mixed markdown from #11015-era raw output:

1. **Key Insights** shows the full string (possibly truncated by token cap) — ends mid-thought.
2. **Risk Factors** — no `-` lines captured → **`[:200]` fallback** duplicates the start → user sees repetition + truncation.
3. **Optimization Opportunities** — section toggles off on first prose line → **[]** → empty `<ul>` (`financial_insights.html:177-184`).
4. **Strategic Recommendations** — at most one bullet or mis-parsed fragment.
5. **Cash Flow** — unchanged deterministic copy.

This trace is **consistent with code and observation** without requiring the token cap to have fired.

---

## 3. Fix options (fix-only; no menus/sections removed)

All options **keep** all five AI section headings and the Generate control; empty sections must become **honest** (“nothing to add” / “response incomplete”), never duplicate Key Insights, never invent figures (only deterministic R amounts above).

### Option A — No token-cap increase (recommended first spend posture)

**Idea:** Keep `max_tokens` 300/500; fix **contract + honesty + extractors**.

| Area | Change |
|------|--------|
| `ai_insights.py` | Structured **prompt**: fixed section headers and **bullet-only** lines per section; instruct model to stay within output budget; read `stop_reason` and set e.g. `insights_complete: false` when `max_tokens`. Optionally shorten prompt by not duplicating statement block twice (summary builder already embeds statement analysis). |
| `routes.py` | Replace keyword/bullet scrapers with **parser for the contract** (header → bullets) OR map known headers to session keys; **delete `insights_text[:200]` fallback**; if section empty → explicit placeholder string in list or single honest line; if `insights_complete` false → banner on Key Insights (and suppress faux-complete sections). |
| `utils/insights_display.py` | Pass through completeness flag; plain-text rules unchanged (#11015). |
| `templates/financial_insights.html` | Optional: show incomplete badge (additive copy only). |

**Freeze:** `ai_insights.py` = **capability freeze** (analyze/suggest) — requires Chairman **scoped re-open** (see §8).  
**`routes.py` / `utils/insights_display.py` / template** = non-frozen surface.  
**Cost direction:** Same **2 API calls** per full-page Generate (categorise + insights); no extra calls; output tokens unchanged. Input tokens may **decrease** slightly if prompt duplication trimmed.

**Pros:** Cheapest; addresses proven extractor bugs; makes cap cuts visible.  
**Cons:** 300 tokens may still be tight for five sections; model may disobey bullet contract.

### Option B — Structured JSON (single call)

**Idea:** One call returning JSON `{"key_insights":[],"risk_factors":[],"...,"complete":bool}` with schema in prompt; validate parse; on failure → fall back to Option A parser or deterministic-only sections.

**Files:** `ai_insights.py` (prompt + parse), `routes.py` (consume dict), `utils/insights_display.py` (sanitize fields), tests.

**Freeze:** `ai_insights.py` re-open required.  
**Cost:** Same call count as today; often **higher output tokens** (JSON overhead). Price: **blank for Chairman**.

### Option C — Raise / rebalance `max_tokens`

Quantify only: e.g. raise production **300 → 800–1200** output tokens for `generate_insights` only; keep transaction insights at 300/500 unless iCountant fragmentation is in scope.

**Freeze:** `ai_insights.py` re-open required.  
**Cost direction:** **Higher output tokens per Generate** ( × generations ); still **2 calls** with categorisation. Chairman spend word required.

### Option D — Deterministic-first sections, AI narrative optional

**Idea:** Populate **Risk / Opportunities / Recommendations** from `statement_insights` + `cash_flow_analysis_from_statement` (drivers, unusual amounts, recurring payments, suggestions already exist — `statement_insights.py:252-303`). Use AI only for a short **Key Insights** paragraph (or skip AI section if `insights_complete` false).

**Files:** primarily `routes.py`; optional thin prompt in `ai_insights.py` if narrative kept.

**Freeze:** Minimal `ai_insights.py` touch if narrative shortened; could avoid generator change if AI paragraph removed when incomplete.  
**Cost:** Can **reduce** output tokens; categorisation call still runs today unless #11033 coordination removes it from insights path.

**Pros:** Figures in structured sections are **deterministic** to the cent; aligns with specimen (cash flow already good).  
**Cons:** “AI-generated” badges on sections may need copy tweak (additive) to distinguish deterministic vs AI.

### Option E — Multiple narrative calls

One call per section (5×) + categorisation → **6+ API calls** per Generate.

**Rejected as default:** conflicts with **#11033** one-call direction for categorisation/spend discipline unless Chairman explicitly approves multi-call budget.

---

## 4. Recommendation

**Primary:** **Option A** (structured prompt + `stop_reason` honesty + remove `[:200]` + contract-aware section parse), with **Option D** as a **fallback fill** for any section that is empty after parse **using only deterministic statement/cash-flow strings** (no invented narrative).

**Reasoning (cheapest truthful first):**

1. **Proven bugs** (`[:200]`, bullet-only scrapers) live in `routes.py` and explain empty/duplicated sections **without** assuming the token cap fired.
2. **`stop_reason`** is zero–marginal-cost honesty once `ai_insights.py` is re-opened.
3. Raising caps (Option C) without fixing extractors **does not** fix prose/table answers or duplicate risk text.
4. Deterministic backfill (Option D subset) ensures Riverside specimen sections say something **true** from statement analysis when AI output is thin — matches “fix only”, no removal.

**Not recommended without Chairman spend word:** Option C alone, Option E.

---

## 5. Interaction with Work #11015 (plain-text cure)

Plan head includes `utils/insights_display.plain_insights_text` and session/API sanitizers (`tests/test_wo11015_insights_raw_markdown.py`).

**#11377 build must:**

- Keep session `financial_advice` and `/api/generate-insights` narratives **plain text** (no restored `**`, tables, or `|safe` on AI fields).
- Preserve **byte-exact** deterministic labels/payees (`insights_display.py:241-242` contract).
- Add section/completeness behaviour **after** plain sanitization (or on structure before sanitize — order to be fixed in implementation plan).

**#11015 tests** remain regression fences; #11377 adds **parallel** tests for fragmentation, not edits to #11015 scope.

---

## 6. Impact map (callers / embedders)

Each row: **site** → **regression test for build stage** (named here; implement in `tests/test_wo11377_insights_truncation.py` unless an existing test already pins the embedder without borrowing).

| # | File:line | Role | Proposed regression test |
|---|-----------|------|---------------------------|
| 1 | `routes.py:1313` | `generate_insights(transaction_data)` — page Generate | `test_wo11377_post_generate_insights_session_sections_not_duplicated` |
| 2 | `routes.py:1318` | `_parse_insights` → `key_insights` | `test_wo11377_parse_insights_incomplete_banner_when_flag_set` |
| 3 | `routes.py:1319` | `_extract_risk_factors` | `test_wo11377_risk_factors_never_uses_first_200_chars_fallback` |
| 4 | `routes.py:1320` | `_extract_opportunities` | `test_wo11377_opportunities_prose_model_yields_deterministic_or_placeholder` |
| 5 | `routes.py:1321` | `_extract_recommendations` | `test_wo11377_recommendations_no_single_expense_total_only` |
| 6 | `routes.py:1324-1325` | `cash_flow_analysis_from_statement` | `test_wo11377_cash_flow_riverside_totals_unchanged` |
| 7 | `routes.py:1238-1240` | `sanitize_financial_advice_for_display` on GET | `test_wo11377_get_financial_insights_honest_empty_section_copy` |
| 8 | `routes.py:1254-1258` | `render_template('financial_insights.html', ...)` | `test_wo11377_financial_insights_template_all_five_section_headings_present` |
| 9 | `routes.py:1841` | `generate_insights_api` → raw dict | `test_wo11377_api_generate_insights_includes_completion_metadata` |
| 10 | `routes.py:1843-1845` | `sanitize_generate_insights_api_payload` | `test_wo11377_api_payload_stays_plain_text_with_sections_fix` |
| 11 | `routes.py:1654` | `generate_transaction_insights` — iCountant API | `test_wo11377_icountant_api_insights_respects_stop_reason` |
| 12 | `icountant.py:51` | `generate_transaction_insights` — class helper | `test_wo11377_icountant_class_transaction_insights_plain_complete` |
| 13 | `icountant.py:204` | `get_transaction_insights` orchestration | `test_wo11377_icountant_get_transaction_insights_shape_unchanged` |
| 14 | `predictive_analysis.py:156` | `generate_transaction_insights` in trends | `test_wo11377_predictive_analysis_ai_insights_no_section_scrape_regression` |
| 15 | `anomaly_detection.py:181` | `generate_transaction_insights` in anomalies | `test_wo11377_anomaly_detection_ai_insights_no_false_risk_factors_key` |
| 16 | `ai_insights.py:190-201` | `generate_insights` Claude call | `test_wo11377_generate_insights_records_stop_reason_max_tokens` |
| 17 | `ai_insights.py:107-114` | `generate_transaction_insights` Claude call | `test_wo11377_generate_transaction_insights_records_stop_reason` |
| 18 | `ai_insights.py:167` | `categorize_transaction` inside `generate_insights` | `test_wo11377_generate_insights_still_one_categorisation_call` |
| 19 | `ai_insights.py:305-367` | `_generate_fallback_insights` | `test_wo11377_fallback_insights_sections_not_duplicated` |
| 20 | `utils/insights_display.py:207-233` | `sanitize_financial_advice_for_display` | `test_wo11377_sanitize_financial_advice_preserves_completion_flag` |
| 21 | `utils/insights_display.py:260-274` | `sanitize_generate_insights_api_payload` | `test_wo11377_sanitize_api_payload_preserves_completion_flag` |
| 22 | `templates/financial_insights.html:105-204` | Renders five AI sections + cash flow | `test_wo11377_page_renders_placeholder_when_section_empty` |
| 23 | `templates/icountant.html:295-296` | `textContent = data.ai_insights` (not sectioned) | `test_wo11377_icountant_template_unaffected_single_blob` |
| 24 | `templates/financial_insights.html:20-24` | POST form to `generate_insights` | `test_generate_insights_form_submits_with_csrf_enforced` (existing — CSRF embedder) |

**Status-only / non-generation (no test unless generator `__init__` changes):**

- `errors/routes.py:23` — `FinancialInsightsGenerator()` for dashboard status.
- `maintenance_monitor.py:25` — `self.insights_generator` status probe.

**Import with no runtime call (code search):**

- `chat/routes.py:16` — `FinancialInsightsGenerator` import unused; optional hygiene only if Chairman approves drive-by.

**Not wired to `FinancialInsightsGenerator`:**

- `ai_utils.py:508` `generate_financial_advice` — **no callers** in repo at plan head.

---

## 7. Build-stage tests (named, not implemented here)

**Fixture:** Riverside-shaped `transaction_data` and a **synthetic AI string** matching specimen failure mode: prose risk paragraph, no bullets, truncated tail, optional `stop_reason='max_tokens'` mock.

| Test | Intent |
|------|--------|
| `test_wo11377_riverside_specimen_extractor_trace_on_paper` | Unit trace: one string → Key full, Risk not `[:200]`, Opp empty → deterministic fill, Rec not lone expense line |
| `test_wo11377_stop_reason_max_tokens_never_shown_as_complete` | With mocked Anthropic response `stop_reason='max_tokens'`, UI/API expose incomplete state |
| `test_wo11377_prose_response_no_bullet_sections_honest` | Model returns zero bullets; sections show placeholders or deterministic text, not duplication |
| `test_wo11377_malformed_json_option_b_if_selected` | If Option B: invalid JSON → safe degradation |
| `test_wo11377_fallback_no_client_success_path` | `client is None` → basic analysis; sections honest |
| `test_wo11377_figures_statement_R5471_10_R1533_33_R3937_77_six_lines` | Deterministic blocks unchanged |
| `test_wo11377_no_journal_mutation` | Generate does not create `Transaction` / posting side effects |
| `test_wo11377_tb_dr_cr_R5471_10_unchanged` | Trial balance service untouched (smoke import / existing TB suite, not reimplemented) |

**Biting mutations (must fail):**

- Restore `insights_text[:200]` in `_extract_risk_factors`.
- Omit `stop_reason` check after adding it.
- Pass through raw markdown to template (bypass `plain_insights_text`).

**Existing suites to run in CI fence:** full `pytest tests/ -q`; migration job unchanged.

---

## 8. Decisions for the Chairman

Plain choices (record approval on work-order #851):

1. **Spend / token cap:** Keep 300/500 (Option A) **or** raise to \<tokens\> for `generate_insights` only (Option C) — **price not estimated here**.
2. **Structured vs free text:** Fixed section headers + bullets (A) **vs** JSON schema (B) **vs** deterministic sections + short narrative (D).
3. **Section contract:** Exact header names and whether empty section shows placeholder vs deterministic fill.
4. **`ai_insights.py` re-open:** If Option A/B/C/D touches generator — approve scope: *Financial Insights narrative prompt, `stop_reason` handling, optional `insights_complete` flag; no chart/TB/analyze_processing/history_matching/bulk_suggestions changes.* Re-freeze on merge with CLAUDE.md scoped re-open entry.
5. **Fresh live Generate retest:** Any post-merge staging Generate with paid model requires **separate Chairman spend word** (not assumed by this plan).

**#11033 coordination:**

- `generate_insights` today always calls `categorize_transaction` on the **latest** transaction (`ai_insights.py:163-175`) though the UI does not surface `category_suggestion` on Financial Insights.
- Before build: confirm whether #11033 will **remove or gate** that call from the insights path; if removed, drop embedder test #18 or repurpose to assert **no** categorisation when flag off.
- Do not add a third parallel categorisation strategy without explicit work-order merge.

---

## 9. Build stages, gates, retest

| Stage | Owner | Deliverable |
|-------|-------|-------------|
| **0** | Cursor | This plan (`docs/wo-11377-insights-truncation-plan.md`) on `wo-11377-insights-truncation-plan` @ `b744a089` |
| **1** | Keith | Gate 1 — re-prove against merged `develop` + #11015; approve plan & option |
| **2** | Implementer | Branch `cursor/wo-11377-insights-truncation-<suffix>` off **approved** `develop`; Option A (+D fill); tests §6–7; `protected_assets.py --check` |
| **2b** | Ezra | Gate 2 — audit, full pytest + migrate-postgres CI jobs green |
| **3** | Chairman | Promotion / spend for live regeneration test if desired |

**By-use retest shape:** Unit tests with mocks first; optional one staging Generate **only after** spend approval; compare sections for duplication, empties, incomplete banner, deterministic R figures, TB unchanged.

**Controlled workflow:** Pre-engagement audit (this plan) → Gate 1 (Festus + Festie per corp workflow for implementation) → implement → post-engagement audit → Gate 2 → PR to **`develop` only** (never `main`).

---

## 10. Change-Impact Audit (planning)

| Surface | Risk |
|---------|------|
| Routes/menus | **None removed** — all section headings stay |
| `ai_insights.py` | Capability freeze — **blocked until re-open** |
| Chart / TB / analyze engine | **Untouched** |
| Session shape | Additive keys (`insights_complete` etc.); old sessions without keys treated as unknown/incomplete-safe |
| iCountant / anomalies / trends | Single-string insights unchanged in shape; completeness metadata optional in dict |
| Money / GL | **No posting** |

---

## 11. Post-engagement audit preview (implementation stage)

Implementation PR must report: files changed, option chosen, tests run with evidence, `protected_assets.py --check`, confirmation frozen engine + chart/TB core untouched, #11015 tests still pass, and explicit **READY / READY WITH RISKS / NOT READY**.

---

## 12. Builder report (Stage 0 — not Keith Gate 1)

| Item | Value |
|------|--------|
| Plan file | `docs/wo-11377-insights-truncation-plan.md` |
| Planned `HEAD` | `b744a089d4bf0c68055d25cbdbaff94b498a313d` |
| Planned tree | `bcdc9420decae364c240c6d81eb491e85ac3c8d0` |
| Recommendation | Option **A** + deterministic backfill **D**; avoid cap raise and multi-call unless Chairman chooses |
| Files changed this stage | **Only** the plan file |
| CI run this stage | **None** (docs only) |

**Status:** **READY** for Keith Gate 1 plan review (not implementation).