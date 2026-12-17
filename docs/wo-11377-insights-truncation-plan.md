# Work #11377 — Financial Insights truncation / section fragmentation (Stage 0 plan)

**Funnel:** CNBSSA/work-orders #851  
**Authority:** Chairman, 16 Dec 2026 — *plan first, recommended*; Keith launch terms — **no higher AI spend and no frozen-file code until the Chairman rules on this cured plan.**  
**Stage:** PLAN ONLY (docs cure on Gate 1 **NOT A PASS** — no product code in this commit).

## Launch verification (re-proved, docs cure, 17 Dec 2026)

| Check | Expected (Keith Gate 1) | Actual (this cure) |
|-------|-------------------------|-------------------|
| Repository | `CNBSSA/AnaleeOriginal` | Same |
| Branch | `wo-11377-insights-truncation-plan` | Same |
| Plan `HEAD` (40) | `dc6a851f6c97c5da63c7866b6cd1d59a62b30cb2` | Match |
| Plan branch `HEAD^{tree}` (40) | `78ec7ea12401b194cd140fed2c64a3a85ddeb1ae` | Match |
| Gated parent #11015 (40) | `b744a089d4bf0c68055d25cbdbaff94b498a313d` | Parent of `dc6a851` |
| Merged `develop` (40) | `c15dbf09c9d97d4c7f810c39a4796ea6ab45e4ad` | `origin/develop` match |
| `develop^{tree}` (40) | `bcdc9420decae364c240c6d81eb491e85ac3c8d0` | `origin/develop^{tree}` match |
| Code identity | Plan base tree = merged `develop` tree | **Identical** — re-proof valid |
| `main` (40) | `5038c3cdb4f002d93151ca0d96a99797287b2ce6` | Unchanged (not rechecked) |
| Diff vs `develop` | Docs only | **Only** `docs/wo-11377-insights-truncation-plan.md` (+lines; nothing deleted) |

**CI fence (from `.github/workflows/ci.yml`, not run locally, not claimed):** job `test` → `pytest tests/ -q`; job `migrate-postgres` → `flask db upgrade` then `pytest tests/test_postgres_migrations.py -q`.

---

## 1. Defect summary (register + staging specimen)

**Register:** `product-defect-register.xlsx` (Analee sheet row 57), funnel #845 comment 7792802854.

**Chairman-approved staging TEST generation** (16 Dec 2026), workspace **Riverside Trading (Pty) Ltd — TEST**:

| Surface | Figures (verified in QA copy, not invented) |
|---------|---------------------------------------------|
| Ledger-oriented summary (AI prompt input) | Income **R5,321.10**, Expenses **R1,533.33**, Net **R3,787.77**, **6** transactions |
| Bank statement analysis (deterministic) | Money in **R5,471.10**, out **R1,533.33**, net **R3,937.77**, **6** lines |
| Trial Balance | Dr = Cr = **R5,471.10** |

**Observed UI (human, one Generate click):**

- **Key Insights** — narrative ended abruptly (around “notable flags”).
- **Risk Factors** — repeated the opening, truncated mid-word.
- **Optimization Opportunities** — empty.
- **Strategic Recommendations** — only a single expense-total line (*Total Expenses: R1,533.33 across 3 transactions*).
- **Bank statement analysis** + **Cash Flow Analysis** — populated (deterministic paths).
- **Raw markdown** in the same specimen is **Work #11015** (plain-text cure) — separate; do not conflate.

**Template surfaces (four AI narrative sections, not five):**

`templates/financial_insights.html:105-204` — **Key Insights**, **Risk Factors**, **Optimization Opportunities**, **Strategic Recommendations** (each AI-labelled where Key Insights carries the badge).  
`templates/financial_insights.html:28-96` — **Bank statement analysis** card (deterministic `statement_analysis`).  
`templates/financial_insights.html:206+` — **Cash Flow Analysis** (deterministic `cash_flow_analysis`).

**Unproved (must not be asserted in build or ops):** whether `max_tokens` actually fired; model id; environment (`FLASK_ENV`); API cost; whether categorisation succeeded on the latest transaction.

**Accounting invariants (unchanged by any fix):**

- Financial Insights **writes no journal / GL** — read-only narrative + deterministic statement/cash-flow blocks.
- Deterministic figures stay **R5,471.10 / R1,533.33 / R3,937.77 / 6** (statement) and Trial Balance **Dr = Cr = R5,471.10**.
- **s.86(4) / LPFF:** N/A (Analee standalone; no trust posting).

---

## 2. Reproduction on paper (code at merged-tree `bcdc9420`)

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
    POST->>ST: analyze_statement_transactions (1st)
    POST->>AI: generate_insights(transaction_data)
    AI->>ST: analyze_statement_transactions (2nd, inside generator)
    AI->>CAT: latest transaction description (conditional)
    AI->>AI: Claude messages.create max_tokens 300 prod / 500 dev
    Note over AI: stop_reason not read; text only
    POST->>X: split one string into 4 AI sections
    X->>SESS: financial_advice dict (no category_suggestion)
    UI->>UI: GET /financial-insights via sanitize_financial_advice_for_display
```

**Note:** `POST /api/generate-insights` (`routes.py:1841-1848`) returns the **generator dict unsplit** (no `_parse_insights` / extractors on that path).

### 2.2 Generator: one free-text blob, tight cap, silent truncation

`ai_insights.FinancialInsightsGenerator.generate_insights` (`ai_insights.py:151-228`):

- Runs `analyze_statement_transactions` inside the generator (`ai_insights.py:154`) after the route already computed it (`routes.py:1305`) — duplicate **CPU** work, not duplicate prompt text.
- Builds user prompt via `_prepare_transaction_summary` (`ai_insights.py:237-303`): ledger totals, income bridge, **one** `format_statement_analysis_for_prompt(...)` block (`ai_insights.py:242-288`), category breakdown, latest transaction line. The statement block appears **once** in the prompt string (Keith correction: not twice).
- **Conditional paid call:** `categorize_transaction(latest_transaction['description'])` (`ai_insights.py:163-175`) when `self.client`, `latest_transaction`, and description exist — see §6. Same pattern as held **#11033**; coordinate, do not absorb.
- **Single** narrative call: free-text instruction, **no section contract** (`ai_insights.py:190-198`).
- `max_tokens`: **300** production / **500** otherwise (`ai_insights.py:181-188`). Same in `generate_transaction_insights` (`ai_insights.py:104-105`).
- Response: `insights = response.content[0].text` only — **`stop_reason` never read** (`ai_insights.py:200-201`).

`generate_transaction_insights` (`ai_insights.py:65-141`) mirrors cap and `stop_reason` omission. **Recommended build scope: Financial Insights page path only** (`generate_insights` + route extractors). **Expressly out of recommended scope** unless the Chairman widens the work order: `generate_transaction_insights` and iCountant / predictive / anomaly callers (see §7).

### 2.3 Extractor control flow (proven — cures blocker 1)

All three section scrapers share the same loop shape (`routes.py:1361-1369`, `1388-1396`, `1411-1419`):

```text
for each stripped line:
    if any(keyword in line.lower()): in_section = True
    if in_section and line is bullet (− • * ·): append
    elif in_section and line non-empty and not bullet: in_section = False
```

**Same-iteration cancellation (headings never open a section):** On a non-bullet line that contains a keyword (e.g. `Risk Factors` or `There is liquidity risk ahead` without a leading bullet):

1. First `if` sets `in_section = True`.
2. Bullet branch fails.
3. `elif in_section and line and not bullet` runs **in the same iteration** and sets `in_section = False`.

So a heading or prose keyword line **cannot** leave the section open for **subsequent** lines. The section is open only when a **prior** iteration left `in_section True` — which requires a **bullet line that contains a keyword** (or a run of bullets after such a line until broken by non-bullet prose).

**`_extract_risk_factors`** (`routes.py:1351-1376`):

- Collects bullets only while `in_risk_section` stays true under the rules above.
- If **no bullets** collected but text non-empty → **`[plain_insights_text(insights_text[:200])]`** (`routes.py:1372-1373`) — duplicates the **start of the full narrative** into Risk Factors → matches “repeated the opening, truncated mid-word” while Key Insights still shows the **entire** blob via `_parse_insights`.

**`_extract_opportunities`** (`routes.py:1378-1399`): same loop; **no `[:200]` fallback** → `[]` when the model uses prose, numbered lists, or headings → empty **Optimization Opportunities** `<ul>` (`financial_insights.html:177-184`).

**`_extract_recommendations`** (`routes.py:1401-1422`): same loop; no fallback.

**Thin Strategic Recommendations without speculative “keyword elsewhere” stories:** The only lines that can enter `recommendations` are **bullet lines** collected while `in_rec_section` is true. `in_rec_section` becomes true only when some **earlier line in the same scan** left it true — which, given same-line cancellation, means a **bullet whose text contains** `recommend|suggest|action|strategy|consider|should` (or bullets following such a bullet until a non-bullet line clears the flag). A lone echo like `- Total Expenses: R1,533.33 across 3 transactions` appears **only if** that exact bullet was collected during such a window (e.g. the bullet text itself contains `should` / `consider`, or it follows another qualifying bullet with no intervening non-bullet line). The plan **does not** claim that a keyword on a **non-bullet** heading admitted that line.

**`_parse_insights`** (`routes.py:1339-1349`): assigns **the entire** model string (plain-sanitized) to Key Insights — **not** “Key section only” — so the other three session fields are carved from the same blob by fragile scrapers while Key already shows everything → structural duplication / fragmentation.

### 2.4 Deterministic surfaces

- `services.statement_insights.analyze_statement_transactions` — bank card + prompt input.
- `services.statement_insights.cash_flow_analysis_from_statement` (`statement_insights.py:252-303`) — Cash Flow section; **does not** expose `unusual_amounts` / `recurring_payments` lists (those live on `statement_analysis` from `analyze_statement_transactions`).
- `routes._analyze_cash_flow` (`routes.py:1424-1429`) — thin wrapper around `cash_flow_analysis_from_statement`; **no callers** in repo at plan tree (dead helper; do not confuse with live path in `generate_insights` at `routes.py:1324-1325`).
- `ai_insights._generate_fallback_insights` (`ai_insights.py:305-367`) — still flows through the **same extractors** on the page POST path.

### 2.5 Specimen-shaped trace (synthetic, consistent with code)

Model returns mostly prose (no section bullets), optionally truncated by cap:

1. **Key Insights** — full string via `_parse_insights` → abrupt end if capped.
2. **Risk Factors** — no qualifying bullets → `[:200]` fallback → duplicate truncated opener.
3. **Optimization Opportunities** — `[]` → empty list UI.
4. **Strategic Recommendations** — at most bullets collected under the keyword/bullet rules above (often one fragment).
5. **Bank statement analysis** + **Cash Flow** — unchanged deterministic copy.

---

## 3. Section contract and parse/sanitize order (cures blocker 3)

`plain_insights_text` / `_strip_markdown_structure` (`utils/insights_display.py:107-180`) **removes** list markers and heading structure. Any design that scrapes sections **after** that sanitization on the raw model string would destroy the contract. **Decision for build:**

### 3.1 Parse order

1. **Parse the raw model string** (pre-`plain_insights_text`) into four section bodies using the agreed header contract.
2. **Run `plain_insights_text` on each section field** (and `plain_insights_list` on each bullet list) at assign-to-session time and inside `sanitize_financial_advice_for_display` for legacy rows.

### 3.2 Header / bullet contract (prompt + parser must match)

Exact display titles from `financial_insights.html` (parser accepts ATX `## Key Insights` variants and plain lines equal to these titles, case-insensitive):

| Session key | Section title | Content rule |
|-------------|---------------|--------------|
| `key_insights` | **Key Insights** | **Only** body under this header until the next section header — **never** the full model blob and **never** duplicate Risk/Opp/Rec bullets. Stored as `str` (or legacy `list` dict branch unchanged for old sessions). |
| `risk_factors` | **Risk Factors** | List of bullet lines under this header only. |
| `optimization_opportunities` | **Optimization Opportunities** | List under this header only. |
| `strategic_recommendations` | **Strategic Recommendations** | List under this header only. |

**Bullet rule for parser:** lines starting with `-`, `•`, `*`, or `·` after a header; numbered lists (`1.` / `1)`) map to bullets in parser (degradation). Prose paragraphs under a header → single plain string entry for that section **or** honest placeholder (see §3.3).

**Prompt rule (Option A):** Model must emit exactly those four headers in order, each followed by one-or-more `- ` bullets; no prose-only sections.

### 3.3 Malformed / degradation (no invented figures)

| Input shape | Parser behaviour |
|-------------|------------------|
| Missing header / wrong order | Best-effort split; unmatched trailing text **not** dumped into Key; surface `narrative_parse_warning` in session/API metadata |
| Prose-only section | Single-item list with neutral copy: *"No structured points were returned for this section."* |
| Markdown table in section | After per-field `plain_insights_text`, table rows become plain lines (existing #11015 behaviour) |
| Numbered list | Normalized to bullets before sanitize |
| Empty section after parse | See §5 deterministic / placeholder rules |
| Entire model string empty | Key: *"No insights available."*; lists empty; completeness per §4 |

### 3.4 Session and API shapes

**Page POST** (`routes.py:1317-1327`) today builds:

```python
financial_advice = {
    'key_insights': ...,
    'risk_factors': [...],
    'optimization_opportunities': [...],
    'strategic_recommendations': [...],
    'statement_analysis': ...,
    'analysis_type': ...,
    'cash_flow_analysis': ...,
}
```

**Build adds (additive keys):**

- `narrative_complete: bool | None` — `None` = legacy session (unknown); `False` = truncated/refusal/error path; `True` = normal model stop (not `max_tokens`).
- `narrative_stop_reason: str | None` — raw Anthropic `stop_reason` when narrative call ran; omitted on fallback with no call.

**Does not store** `category_suggestion` in session (generator returns it but route drops it) — #11033 coordination in §9.

**GET default** (`routes.py:1240-1252`): empty lists, `statement_analysis: None`, empty cash-flow dict — bank card hidden until Generate (`financial_insights.html:28`).

**API** (`/api/generate-insights`): continues to return generator dict under `insights` (includes `category_suggestion`, `insights` string, `statement_analysis`); sanitization (`utils/insights_display.py:260-274`) strips markdown on nested strings only. **Build:** add `narrative_complete` / `narrative_stop_reason` on generator return value; API sanitizer passes them through unchanged.

**Old sessions:** missing new keys → template treats as **unknown** (show optional “generation may be incomplete” only when flag explicitly `False`; do not assert complete when `None`).

---

## 4. Completeness metadata (cures blocker 4)

**Rule:** JSON `"complete": true` from a schema (Option B) is **not** a substitute for `stop_reason` + server-side `narrative_complete`. The generator must set flags from the **API response** and path.

| Path | `narrative_complete` | `narrative_stop_reason` | Notes |
|------|----------------------|-------------------------|-------|
| Narrative call OK, `stop_reason` end_turn (or provider “normal”) | `True` | value | Downstream may show no incomplete banner |
| `stop_reason == max_tokens` | `False` | `max_tokens` | Incomplete banner on Key Insights |
| Other stops (`refusal`, unknown, null) | `False` | as returned | Never treat as complete |
| `not self.client` → fallback (`ai_insights.py:155-158`) | `False` | `null` | `analysis_type: basic` |
| Categorize `APIError` / `RateLimitError` → fallback (`ai_insights.py:168-171`) | `False` | `null` | No narrative call |
| Categorize generic `Exception` → continue (`ai_insights.py:172-175`) | Set from **narrative** call only | — | Categorisation failure does not imply narrative complete |
| Narrative `anthropic.APIError` → fallback (`ai_insights.py:204-207`) | `False` | `null` |
| Narrative generic `Exception` → **still `success: True`** with placeholder string (`ai_insights.py:208-211`) | **`False`** | `null` | **Defect today:** looks successful; build must flag incomplete |
| Critical outer `Exception` → fallback (`ai_insights.py:230-235`) | `False` | `null` |
| `_generate_fallback_insights` | `False` | `null` | `analysis_type: basic` |

**Propagation:** `routes.generate_insights` copies flags from `insights` dict into `financial_advice` when `success`; `sanitize_financial_advice_for_display` must **preserve** these keys (not listed today — add explicit pass-through). **Page session construction** is in `routes.py:1317-1327`, not only sanitizers (sanitizer already `dict(advice)` copy).

**Out of recommended scope unless Chairman expands:** wiring the same flags through `generate_transaction_insights` return values and iCountant UI.

---

## 5. Deterministic backfill / placeholders (cures blocker 5)

`cash_flow_analysis_from_statement` (`statement_insights.py:252-303`) provides: `current_status` / `projected_trend` (trend text only), **at most one** `key_drivers` entry (top spending label), generic `improvement_suggestions` — **not** risk/opportunity narratives. **`unusual_amounts`, `recurring_payments`, full `top_spending`** come from `analyze_statement_transactions` on `statement_analysis` only.

**Option D cannot infer “AI incomplete” from deterministic data alone** — it must read `narrative_complete` / `stop_reason` from the generator (frozen re-open). Deterministic fill runs only when parser left a section empty **and** flags allow honest supplementation.

### 5.1 Per-section mapping (truthful only)

| Empty AI section | Allowed deterministic fill (from `statement_analysis` / cash flow) | Forbidden |
|------------------|------------------------------------------------------------------|-----------|
| **Risk Factors** | Bullets built from **factual** fields only: each `unusual_amounts[]` → `Unusually large outflow: {description} — {reason}`; if `cash_flow_trend == 'declining'` add trend line from analysis; if no facts → **one** placeholder: *"No specific risks extracted from your statement patterns."* | Invented risk narrative; copying cash-flow prose as “risk” |
| **Optimization Opportunities** | From `recurring_payments` (payee + typical amount); from `top_spending[1:]` as “review concentration in {label}”; if none → placeholder *"No optimization points derived from statement patterns."* | Generic AI-sounding advice; duplicating Cash Flow section verbatim |
| **Strategic Recommendations** | At most: reuse `cash_flow_analysis['improvement_suggestions']` **as recommendations** only if Cash Flow card already shows them **and** copy states they are monitoring steps (or **skip** to avoid duplicate — **Chairman choice** in §9); if none → placeholder *"No strategic recommendations from automated analysis; review Bank statement analysis above."* | Echo ledger `Total Expenses: R…` as if strategic advice |
| **Key Insights** (if empty parse) | Short deterministic summary: net + trend from `statement_analysis.totals` / `cash_flow_trend` **only** when `narrative_complete is False` | Full blob duplication of other sections |

**Badge/copy:** Deterministic-filled sections should carry additive subtitle *(from your bank statement patterns)* or retain section headings unchanged (#11015: no menu removal). Do not mark deterministic bullets as *AI-generated*.

---

## 6. Cost and call accounting (cures blocker 6)

Per **one** Financial Insights page Generate (`generate_insights` route), at merged-tree code:

| Call | When | Output cap (tokens) | Input notes |
|------|------|---------------------|-------------|
| `categorize_transaction` | `nlp_utils.py:58-89` — only if description non-empty, client available (`get_claude_client()`), and generator has `self.client` + latest row | **150** | Exceptions **swallowed** → `other, 0.1, Service error: …`; no call if no client / no latest / empty description |
| `generate_insights` narrative | `ai_insights.py:190-198` | **300** prod / **500** dev | Prompt includes statement block **once** via `_prepare_transaction_summary`; structured section contract **adds input tokens** (four headers + instructions) — net may rise vs today’s one-liner ask even if ledger duplication trimmed |
| `analyze_statement_transactions` | Twice (route + generator) | CPU only | Not billed as model tokens |

**Not counted as extra narrative calls:** `/api/generate-insights` uses the same generator; no per-section split.

**Option E (rejected default):** four extra narrative calls would be **5× narrative + 1× categorize** per click — not default.

**Output cap choice (for Chairman — not invented price):**

- Today **300** output tokens ≈ ~225 English words — tight for **four** bulleted sections.
- Structured contract with ~2 bullets × 4 sections ≈ **400–650** output tokens typical; add margin for truncation safety.
- **Reasoned range if raise approved (Option C subset):** production **550–750** tokens for `generate_insights` only; development **700–900**; keep `generate_transaction_insights` at 300/500 unless scope expanded.
- **If cap unchanged (Option A default):** prompt must demand **short** bullets; completeness metadata becomes essential when model hits cap.

**Direction with Option A:** same **1 or 2** paid API calls (0–1 categorize + 1 narrative); output tokens unchanged unless Chairman raises cap; input tokens may **increase** (contract) or **decrease** if ledger boilerplate trimmed — net unknown without metering.

---

## 7. Fix options (fix-only; nothing removed)

All options keep Generate, all headings, and bank/cash deterministic cards.

### Option A — Contract + honesty + parser (recommended first spend posture)

Structured prompt (§3), `stop_reason` → `narrative_complete`, replace scrapers with header parser, remove `[:200]`, per §4–5.

**Freeze:** `ai_insights.py` — scoped re-open §9. **`routes.py`**, **`utils/insights_display.py`**, **`templates/financial_insights.html`** — non-frozen.

### Option B — JSON single call

Schema in prompt; parse JSON; **`narrative_complete` still derived from `stop_reason`**, not from model `"complete"` field alone.

### Option C — Raise `max_tokens`

Chairman spend word; use §6 range; does not fix scraper without A.

### Option D — Deterministic-first

Only as **backfill** in §5 after A; requires generator flags for incompleteness.

### Option E — Multiple narrative calls

**5× narrative + categorize** — rejected unless Chairman approves budget (#11033 conflict).

### Recommendation

**Option A + §5 deterministic placeholders** when parse leaves empty sections. Option C only with Chairman token approval. Not C or E alone.

---

## 8. Impact map (cures blocker 7)

Each row: site → **#11377 regression test** in `tests/test_wo11377_insights_truncation.py` (new file). **Do not modify** #11015 tests; run them as CI fence.

| # | File:line | Role | #11377 test name |
|---|-----------|------|------------------|
| 1 | `routes.py:1265-1327` | POST `generate_insights` — session assembly | `test_wo11377_post_generate_insights_session_sections_not_duplicated` |
| 2 | `routes.py:1240-1252` | GET default `financial_advice` when no session | `test_wo11377_get_default_session_statement_analysis_none` |
| 3 | `routes.py:1318` | `_parse_insights` → key (today: full blob) | `test_wo11377_key_insights_section_only_not_full_blob` |
| 4 | `routes.py:1351-1376` | `_extract_risk_factors` same-line cancel + `[:200]` | `test_wo11377_risk_heading_same_line_clears_section_flag` + `test_wo11377_risk_factors_never_uses_first_200_chars_fallback` |
| 5 | `routes.py:1378-1399` | `_extract_opportunities` | `test_wo11377_opportunities_empty_when_prose_only` |
| 6 | `routes.py:1401-1422` | `_extract_recommendations` | `test_wo11377_recommendations_only_keyword_bullets_collected` |
| 7 | `routes.py:1322-1325` | `statement_analysis` + `cash_flow_analysis_from_statement` | `test_wo11377_cash_flow_riverside_totals_unchanged` |
| 8 | `routes.py:1424-1429` | `_analyze_cash_flow` **unused** | `test_wo11377_analyze_cash_flow_wrapper_matches_service` (documents dead path) |
| 9 | `routes.py:1238-1258` | GET sanitize + render | `test_wo11377_get_financial_insights_incomplete_banner_when_flag_false` |
| 10 | `routes.py:1841-1848` | API unsplit payload | `test_wo11377_api_generate_insights_includes_completion_metadata` |
| 11 | `ai_insights.py:151-228` | `generate_insights` | `test_wo11377_generate_insights_records_stop_reason_max_tokens` |
| 12 | `ai_insights.py:163-175` | categorize inside generator | `test_wo11377_categorize_conditional_and_150_cap` |
| 13 | `ai_insights.py:208-211` | narrative exception still success | `test_wo11377_narrative_exception_marks_incomplete` |
| 14 | `ai_insights.py:305-367` | fallback | `test_wo11377_fallback_narrative_complete_false` |
| 15 | `utils/insights_display.py:207-233` | session sanitize | `test_wo11377_sanitize_financial_advice_preserves_completion_flags` |
| 16 | `utils/insights_display.py:260-274` | API sanitize | `test_wo11377_sanitize_api_payload_preserves_completion_flags` |
| 17 | `templates/financial_insights.html:28-96` | Bank statement card | `test_wo11377_template_bank_statement_section_when_populated` |
| 18 | `templates/financial_insights.html:105-204` | Four AI sections | `test_wo11377_template_four_ai_section_headings_present` |
| 19 | `templates/icountant.html:72` | Server render `transaction_info.insights.ai_insights\|safe` | `test_wo11377_icountant_server_safe_field_documented` — **existing** `tests/test_icountant_insights_escaping.py` pins JS `textContent`; #11377 adds template `|safe` awareness only (no false claim of “no safe”) |
| 20 | `nlp_utils.py:58-89` | `categorize_transaction` | covered by #12 |

**Existing insight embedders (regression fences — run, do not borrow assertions):**

| Test module | Relevance to #11377 |
|-------------|---------------------|
| `tests/test_wo11015_insights_raw_markdown.py` | Plain-text session/API; extractor emphasis tests (`test_extractors_strip_inline_emphasis`) — **pre-fix behaviour** |
| `tests/test_generate_insights_csrf.py` | `test_generate_insights_form_submits_with_csrf_enforced`, `test_generate_insights_without_token_is_still_refused` |
| `tests/test_unit_2_3_ai_insights_statement.py` | Statement in session + cash flow status strings |
| `tests/test_insights_read_the_whole_year.py` | Whole-year data passed to generator |
| `tests/test_fy_workspace_default.py` | FY-scoped transactions on GET |
| `tests/test_wo_chairman_stage3.py` | `test_financial_insights_structured_totals_appear_once` |
| `tests/test_wo11031_ai_insights_figures.py` | Prompt figure semantics |
| `tests/test_icountant_insights_escaping.py` | JS `textContent` for `data.ai_insights` |
| `tests/test_icountant_insights_never_spin_forever.py` | Client request count / timeout copy |
| `tests/test_no_fabricated_confidence.py` | iCountant insights endpoint (separate from page sections) |

**Status-only (no generation test unless touched):** `errors/routes.py:23`, `maintenance_monitor.py:25` — `FinancialInsightsGenerator()` health.

**Optional hygiene (out of scope):** `chat/routes.py:16` unused import.

**Not wired:** `ai_utils.py:508` `generate_financial_advice` — no callers.

---

## 9. Build-stage tests and mutations (cures blocker 8)

**Fixture:** Riverside-shaped `transaction_data`; synthetic model strings for: same-line heading cancel, prose-only, table, numbered list, malformed headers, cap `stop_reason='max_tokens'`.

| Test | Intent |
|------|--------|
| `test_wo11377_contract_parser_success_four_sections` | Raw contract string → four session fields + no Key duplication |
| `test_wo11377_parser_prose_table_numbered_malformed` | Degradation table §3.3 |
| `test_wo11377_key_insights_never_contains_other_section_bullets` | Key non-duplication |
| `test_wo11377_same_line_heading_cancellation_unit` | Non-bullet `Risk Factors` line collects nothing |
| `test_wo11377_completeness_max_tokens` | `narrative_complete is False` |
| `test_wo11377_completeness_unknown_stop` | `refusal` / null → incomplete |
| `test_wo11377_completeness_narrative_exception_success_true` | Exception path §4 |
| `test_wo11377_completeness_fallback_no_client` | Fallback flags |
| `test_wo11377_old_session_missing_flags_unknown_safe` | Legacy `financial_advice` without keys |
| `test_wo11377_api_completion_metadata` | API JSON carries flags |
| `test_wo11377_deterministic_backfill_no_invented_risk` | §5 mapping only |
| `test_wo11377_figures_statement_R5471_10_R1533_33_R3937_77_six_lines` | Deterministic blocks |
| `test_wo11377_tb_dr_cr_5471_10_unchanged_after_generate` | **Real** `load_trial_balance` assertion on Riverside-shaped user (pattern from `tests/test_wo11025_account_activity_dr_cr_cure.py`), not import smoke |
| `test_wo11377_no_journal_mutation` | Generate creates no new `Transaction` rows |

**Biting mutations (must fail when reverted):**

1. Restore `insights_text[:200]` in `_extract_risk_factors` (or equivalent after parser).
2. Drop `narrative_complete` / `stop_reason` propagation.
3. Key Insights = full raw blob after parse.
4. Deterministic backfill invents figures or duplicates cash-flow as Risk.
5. Parse **after** `plain_insights_text` on whole blob.
6. Treat unknown `stop_reason` as complete.

---

## 10. Decisions and process (cures blocker 9)

### 10.1 Chairman decisions (work-order #851)

1. **Option / spend:** A (+§5) vs B vs C token range §6 vs expanded scope — **Chairman rules**; Keith does not approve spend.
2. **Cap value:** If C: pick within **550–750** prod (reasoned §6) or stay 300/500.
3. **Duplicate recommendation vs cash-flow suggestions:** Allow §5 duplication with label or suppress.
4. **`ai_insights.py` scoped re-open (exact):**  
   - **In:** `FinancialInsightsGenerator.generate_insights`, `_prepare_transaction_summary` (prompt only), narrative `messages.create` handling (`stop_reason`, `narrative_complete`, `narrative_stop_reason`).  
   - **Out:** `generate_transaction_insights`, `analyze_statement_transactions`, chart/TB, `analyze_processing`, `bulk_suggestions`, `history_matching`, `predictive_features`, `ai_utils` categorisation engine.  
   - **Re-freeze:** On merge, CLAUDE.md scoped re-open entry + `protected_assets.py --check` (generator not in machine lock; policy freeze only).
5. **Fresh staging Generate:** Separate Chairman **spend word** after merge; not assumed by this plan.

### 10.2 #11033 coordination

- Page session **drops** `category_suggestion`; generator and **API** still return it (`ai_insights.py:223-227`, `routes.py:1845-1848`).
- Build must not add a third categorisation strategy; if #11033 removes insights-path categorize, adjust tests #12 accordingly.

### 10.3 Implementation gates (no shortcut)

| Stage | Owner | Deliverable |
|-------|-------|-------------|
| **0** | Cursor | This cured plan @ `dc6a851f6c97c5da63c7866b6cd1d59a62b30cb2` |
| **1** | Keith | Gate 1 — plan approved |
| **2** | Cursor | Implement on `cursor/wo-11377-…` off approved `develop`; PR → **`develop` only** |
| **2b** | Ezra | Gate 2 — audit; CI `test` + `migrate-postgres` green |
| **3** | Keith | **Exact-head merge word** to `develop` |
| **4** | Ezra | Merge to `develop` |
| **5** | Chairman | Promotion `develop` → `main` (dual-key, overnight window per CLAUDE.md) only when separately authorized |
| **6** | Chairman | Live/staging **fresh generation** retest only on separate spend word |

Corp controlled workflow (Festus/Festie audits) applies to **implementation** work orders; this plan stage is Keith Gate 1 docs cure only.

---

## 11. Work #11015 interaction

- Keep AI narratives plain; no `|safe` on Financial Insights AI fields (`test_financial_insights_template_key_insights_not_safe`).
- Preserve deterministic label/payee contract (`utils/insights_display.py:241-242`).
- Parse raw structure **before** per-field `plain_insights_text` (§3).

---

## 12. Change-Impact Audit (planning)

| Surface | Risk |
|---------|------|
| Routes/menus | None removed |
| `ai_insights.py` | Policy capability freeze — Chairman re-open §10 |
| Chart / TB / analyze engine | Untouched |
| Session | Additive metadata keys |
| iCountant | Out of recommended scope |
| Money / GL | No posting |

---

## 13. Post-engagement audit preview (implementation)

PR must report: option chosen, files changed, pytest + migrate-postgres evidence, `protected_assets.py --check`, #11015 suite green, frozen engine untouched, **READY / READY WITH RISKS / NOT READY**.

---

## 14. Docs-cure report (Keith Gate 1 resubmission)

| Item | Value |
|------|--------|
| Plan file | `docs/wo-11377-insights-truncation-plan.md` |
| Base `develop` (40) | `c15dbf09c9d97d4c7f810c39a4796ea6ab45e4ad` |
| Code tree (40) | `bcdc9420decae364c240c6d81eb491e85ac3c8d0` |
| Branch `HEAD` (40) | `dc6a851f6c97c5da63c7866b6cd1d59a62b30cb2` |
| Branch `HEAD^{tree}` (40) | `78ec7ea12401b194cd140fed2c64a3a85ddeb1ae` |
| One-file diff vs `develop` | Plan markdown only (+/- lines in this file) |
| CI this stage | **Not run, not claimed** |
| Recommendation | Option **A** + §5 placeholders; cap raise **Chairman-only** §6 |

### Blocker cure index (Keith #851 comment 7794858792)

| # | Blocker | Plan section |
|---|---------|----------------|
| 1 | Extractor same-line cancel; thin Rec without speculative keyword | §2.3 |
| 2 | Four AI sections + deterministic bank/cash | §1, §8 row 18 |
| 3 | Parse-before-sanitize contract | §3 |
| 4 | Completeness on every path | §4 |
| 5 | Deterministic backfill truth table | §5 |
| 6 | Calls/output/input; cap range | §6 |
| 7 | Impact map + icountant `\|safe` + dead `_analyze_cash_flow` | §8 |
| 8 | Named tests + mutations | §9 |
| 9 | Decisions, re-freeze names, gates, #11033 session vs API | §10 |

**Residual risks:** Metered token totals unproved without staging replay; semantic quality of structured prompt at 300 tokens remains `?` until Generate retest with spend approval.

**Status:** **READY** for Keith Gate 1 re-review (plan only; no implementation).