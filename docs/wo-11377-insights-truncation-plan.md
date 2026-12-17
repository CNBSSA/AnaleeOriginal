# Work #11377 — Financial Insights truncation / section fragmentation (Stage 0 plan)

**Funnel:** CNBSSA/work-orders #851  
**Authority:** Chairman, 16 Dec 2026 — *plan first, recommended*; Keith launch terms — **no higher AI spend and no frozen-file code until the Chairman rules on this cured plan.**  
**Stage:** PLAN ONLY (docs cure #16 on Keith Gate 1 **NOT A PASS** — comment `7799392042`; no product code in this commit).

## Launch verification (re-proved, narrow docs cure #16, 17 Dec 2026)

| Check | Expected (Keith Gate 1 comment `7799392042`) | Actual (this cure) |
|-------|------------------------------------------|-------------------|
| Repository | `CNBSSA/AnaleeOriginal` | Same |
| Branch | `wo-11377-insights-truncation-plan` | Same |
| Gated branch tip before this commit (40) | `925509ac849b8d5e787b383ec9729c9b3361fb9e` | Parent of this docs commit (cure #15) |
| Gated branch `^{tree}` before this commit (40) | `d66633a9f43665a36bb23d92d22c0e0444ffa90b` | Parent `^{tree}` match |
| Merged `develop` (40) at Keith launch | `c15dbf09c9d97d4c7f810c39a4796ea6ab45e4ad` | Fetched `c15dbf09` — tree `bcdc9420decae364c240c6d81eb491e85ac3c8d0` (launch anchor; `origin/develop` may have advanced) |
| `develop^{tree}` at Keith launch | `bcdc9420decae364c240c6d81eb491e85ac3c8d0` | Match on `c15dbf09^{tree}` |
| Code identity | Plan narrative targets code tree `bcdc9420` @ Keith launch `develop` | **Re-verified** at cited line refs on that tree — material movement **none**; proceed |
| `main` (40) | `5038c3cdb4f002d93151ca0d96a99797287b2ce6` | `origin/main` match |
| Diff in this commit | Docs only | **Only** `docs/wo-11377-insights-truncation-plan.md` |

**CI at parent cure #15 tip `925509ac` (read first-hand, GitHub Actions run `50002738186`):** job `migrate-postgres` — `conclusion: success`; job `test` — `conclusion: success` (completed run only; pytest counts were not read — **no count claim** in this cure). **This cure #16 commit:** CI **not claimed** until pushed and a completed run is read. Gate 1 / Gate 2 reporters must cite counts from the **completed** run log for the tip under review when readable (§10.3).

**Implementation note:** Keith launch code anchor remains **`develop` `c15dbf09` / tree `bcdc9420`** (§10.3 step 3). The builder **does not** retarget to a newer `origin/develop` HEAD. If `develop` advances, Keith re-names and re-proofs before implementation launch.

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
    POST->>ST: analyze_statement_transactions (1st, routes.py:1305)
    POST->>AI: generate_insights(transaction_data)
    AI->>ST: analyze_statement_transactions (2nd, ai_insights.py:154)
    AI->>ST: analyze_statement_transactions (3rd, _prepare_transaction_summary ai_insights.py:242-243)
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

- Runs `analyze_statement_transactions` **three times** on the page POST path: route (`routes.py:1305`), generator entry (`ai_insights.py:154`), and again inside `_prepare_transaction_summary` (`ai_insights.py:242-243`) for `format_statement_analysis_for_prompt` — triple **CPU** work; the prompt embeds the statement block **once** (from the third call only).
- Builds user prompt via `_prepare_transaction_summary` (`ai_insights.py:237-303`): ledger totals, income bridge, **one** `format_statement_analysis_for_prompt(...)` block (`ai_insights.py:242-288`), category breakdown, latest transaction line. The statement block appears **once** in the prompt string (Keith correction: not twice).
- **Conditional paid call:** `categorize_transaction(latest_transaction['description'])` (`ai_insights.py:167`) uses **bracket access** (not `.get`). A missing `description` raises **`KeyError` before** `categorize_transaction` runs; it is caught by the generator’s **`except Exception` on the categorize block** (`ai_insights.py:172-175`), which sets `category, confidence, explanation = None, 0, "Categorization unavailable"` and **continues** to the narrative call — not the outer `generate_insights` handler and not inside `nlp_utils` (which never sees the `KeyError`). Build should use `.get('description', '')` when touching this line. Same pattern as held **#11033**; coordinate, do not absorb.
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

## 3. Section contract and parse/sanitize order

`plain_insights_text` / `_strip_markdown_structure` (`utils/insights_display.py:107-180`) **removes** list markers and heading structure. Any design that scrapes sections **after** that sanitization on the raw model string would destroy the contract. **Decision for build:**

### 3.0 Metadata ownership — who parses and who sets flags (cures blocker 1)

Today the **generator never parses sections** (`ai_insights.py:151-228` returns one `insights` string plus `analysis_type`, `statement_analysis` on some paths — see §4). The **page route** alone runs `_parse_insights` / `_extract_*` (`routes.py:1317-1321`). **`/api/generate-insights`** (`routes.py:1841-1848`) calls `generate_insights` then **`sanitize_generate_insights_api_payload` only** — it computes **no** route-level `statement_analysis` today; the JSON carries whatever the generator attached.

**Build — single shared helper** (recommended location: `utils/insights_display.py`):

- `parse_financial_insights_contract(raw_insights: str, *, analysis_type: str, narrative_stop_reason: str | None, statement_analysis: dict | None) -> dict` — section fields + **`narrative_complete`** + **`narrative_parse_warning`** + **`insights_badge`** (§5.2.1) only (never sets `narrative_stop_reason`).
- `assemble_financial_insights_payload(generator_dict: dict, *, statement_analysis: dict, cash_flow_analysis: dict | None = None, for_api: bool = False) -> dict` — **extends** the generator dict for API; builds **page session** subset for POST. Runs contract parse/backfill when `generator_dict.get('success')` is true; **always** writes **`statement_analysis=merged_stmt`** (route argument) and **`insights_badge`** onto the returned object (§3.0 merge).

**Merge / preservation (cures blocker 1 — API is extended, not replaced):**

| Surface | Algorithm | Keys preserved / added |
|---------|-----------|------------------------|
| **API** nested `insights` (`for_api=True`) | See **`statement_analysis` assignment** below. `parsed = parse_financial_insights_contract(…)` then `payload = {**generator_dict, **parsed_splits_and_flags}` where split keys include the four section fields, `narrative_complete`, `narrative_parse_warning`, **`insights_badge`**; **`narrative_stop_reason` always from `generator_dict`** (helper copies, never overwrites). Then **`payload['statement_analysis'] = merged_stmt`** (route argument — **always**, overwrites generator omission). | **Unchanged generator keys:** `success`, wire `insights` (raw model string until API sanitize), `generated_at`, `analysis_type`, `service_status`, `category_suggestion`. **Additive:** four splits + `narrative_complete` + `narrative_parse_warning` + **`insights_badge`**. **`cash_flow_analysis` is not added** — omit key when `None`, not `null`. |
| **Page session** (`for_api=False`) | Same `parsed` + **`payload['statement_analysis'] = merged_stmt`**; session dict = split fields + **`statement_analysis`** (always `merged_stmt`) + `cash_flow_analysis` (route) + `analysis_type` + **`narrative_stop_reason`** (generator) + **`narrative_complete`**, **`narrative_parse_warning`**, **`insights_badge`** (helper). **Does not** store raw `insights`, `M`, `generated_at`, `service_status`, `category_suggestion`. | Session shape §3.4 — **not** a wholesale generator replacement. Template/badge **reads `insights_badge` from session** (no re-derive from raw string on GET). |

| Responsibility | Owner | Keys / fields |
|----------------|-------|----------------|
| Anthropic narrative call, raw text, service errors | `FinancialInsightsGenerator` (`ai_insights.py`) | `success`, `insights` (raw string), `analysis_type`, `category_suggestion`, `service_status`, optional `error`; **`statement_analysis`** when that path attaches it (§4) |
| Read `response.stop_reason` after narrative `messages.create` | **Generator only** (scoped re-open §10.1.3) | **`narrative_stop_reason` only** on every generator return dict (all `_generate_fallback_insights` branches included) — `null` when no narrative call ran. Generator **does not** set `narrative_complete` or `narrative_parse_warning`. |
| Parse raw → four sections; completeness; badge; §5 backfill | **Shared helper** (routes call it; generator does **not**) | `key_insights`, list sections, `narrative_complete`, `narrative_parse_warning`, **`insights_badge`** |
| Bank / cash deterministic blocks | **Page route** | `route_stmt = analyze_statement_transactions(transaction_data)` (`routes.py:1305`); **`merged_stmt`** (below); `cash_flow_analysis` at `routes.py:1324-1325` |
| **`merged_stmt` (page + API)** | **Route** then **helper overwrite** | `route_stmt = analyze_statement_transactions(transaction_data)`. `gen_stmt = generator_dict.get('statement_analysis')`. **`merged_stmt = gen_stmt if gen_stmt is not None else route_stmt`** (same OR as page today `routes.py:1322`). Passed into `assemble_…(…, statement_analysis=merged_stmt)`; helper **always** sets `statement_analysis` on the returned payload to **`merged_stmt`** — never leaves generator omission on the wire when `success: True`. |
| API route `statement_analysis` for §5.1 | **API route (build)** | Same **`merged_stmt`** rule as page before `assemble_…(for_api=True)`; §5.1 Key summary uses the **`statement_analysis` argument**, not a second guess from `generator_dict`. |

**`not self.client` correction (merged tree):** at `ai_insights.py:155-158` the **generator** attaches `statement_analysis` on the basic fallback return — not the page route alone.

**Page POST** (`routes.py:1315-1327`): when `insights.get('success')`, `session['financial_advice'] = assemble_financial_insights_payload(insights, statement_analysis=merged_stmt, cash_flow_analysis=cash_flow, for_api=False)`. When `success` is **false**, behaviour unchanged: flash only, **no session write**, **no helper**, **no** metadata/split keys.

**API POST** (`routes.py:1841-1848`) — **wire order (build):**

1. `generator_dict = generate_insights(transaction_data)`.
2. `route_stmt = analyze_statement_transactions(transaction_data)`; `merged_stmt = generator_dict.get('statement_analysis') if generator_dict.get('statement_analysis') is not None else route_stmt`.
3. If `generator_dict.get('success')`: `insights_body = assemble_financial_insights_payload(generator_dict, statement_analysis=merged_stmt, for_api=True)` — **extends** per table above; **`insights_body['statement_analysis']` is always `merged_stmt`** (including when generator omitted `statement_analysis` on narrative API-error / basic fallback paths — §4.1); **does not** inject `cash_flow_analysis`.
4. If `success` is **false**: `insights_body = generator_dict` **unchanged** — assemble not run; nested shape §3.4.2 (`narrative_stop_reason` from generator only; no `insights_badge` / `narrative_complete` / splits / `narrative_parse_warning` from helper).
5. `return jsonify(sanitize_generate_insights_api_payload({'transactions': transaction_data, 'insights': insights_body}))`.

**Parse vs sanitize order:** contract parse and per-section `plain_insights_text` / `plain_insights_list` run **inside the helper on the raw model string** (`generator_dict['insights']`). **`sanitize_generate_insights_api_payload`** (`utils/insights_display.py:260-274`) still runs **after** assemble; it plain-sanitizes the **wire** narrative string keys `insights`, `error`, `message` only — **not** a substitute for contract parse. Split section fields and metadata keys are **pass-through** (already display-safe from the helper).

**Fallback / basic paths (`success: True`, `analysis_type: basic`):** helper **contract-off** branch — no legacy scrapers on the basic blob; Key = §5.1 summary `str` from the **`statement_analysis` argument**; three lists = §5.1 placeholders; `narrative_complete: False`; `narrative_parse_warning: null`.

### 3.1 Parse order

1. **Parse the raw model string** (pre-`plain_insights_text`) into four section bodies using the agreed header contract.
2. **Run `plain_insights_text` on each section field** (and `plain_insights_list` on each bullet list) at assign-to-session time and inside `sanitize_financial_advice_for_display` for legacy rows.

### 3.2 Header / bullet contract (prompt + parser must match)

Exact display titles from `financial_insights.html` (parser accepts ATX `## Key Insights` variants and plain lines equal to these titles, case-insensitive):

| Session key | Section title | Content rule |
|-------------|---------------|--------------|
| `key_insights` | **Key Insights** | **Only** body under this header until the next recognised section header — **never** the full model blob, **never** Risk/Opp/Rec bullets, **never** unmatched preamble/postamble. **New sessions:** always `str`: bullet bodies under this header joined with `\n\n` after sanitize (see Key prompt rule below). **Legacy sessions:** existing `list` of dicts branch in `financial_insights.html:115-149` unchanged. |
| `risk_factors` | **Risk Factors** | `list[str]` — bullet bodies only under this header. |
| `optimization_opportunities` | **Optimization Opportunities** | `list[str]` under this header only. |
| `strategic_recommendations` | **Strategic Recommendations** | `list[str]` under this header only. |

**Bullet rule for parser:** lines starting with `-`, `•`, `*`, or `·` after a header; numbered lists (`1.` / `1)`) normalised to bullet bodies before sanitize.

**Key prompt ↔ Key `str` (one rule):** Option A prompt requires **`- ` bullets under Key Insights** (same as the three list sections). Parser stores Key as **`str`** = sanitized bullet bodies joined with `\n\n`. No separate “prose paragraph Key” mode.

**Prose-only section (one rule everywhere):** non-empty prose with no bullets under a recognised header → interim **one** `list[str]` item (Risk/Opp/Rec) or Key `str` *"No structured points were returned for this section."* When the §5 gate applies, §5.1 placeholder text **replaces** that interim string/item (same rule for Key and the three lists — placeholders are not stacked on top of prose-only text). Do **not** stuff prose into Key Insights as a dump of the full blob.

**Markdown tables in a section:** table rows are **model-origin content** when extracted from the raw model string before per-field sanitize (§3.1). They count toward `narrative_complete` only if they are real parsed model output — not §5.1 placeholder paths. After extract, `#11015` behaviour applies: cells become plain lines via `plain_insights_text` per row/line (§3.3 table row).

**Table row counting (completeness — cure #4):** A markdown table contributes to `narrative_complete` **only** when the section has **≥1 data row after the separator row**. Parse steps: (1) locate table lines in the section body; (2) find the **separator** row (cells only `-`, `:`, spaces); (3) count **data rows** = lines **below** the separator where, after stripping outer `|`, at least one cell has non-whitespace that is **not** solely `-` / `:` / spaces. The **header label row** and **separator row alone** (table with no data rows beneath the separator) **do not** count — same as “header/separator-only table”. Non-table bullets/lines use the normal bullet rule. **Test:** `test_wo11377_contract_parser_table_header_separator_only_not_complete`.

**Duplicate headers (one rule):** **First occurrence of each section title wins.** Content before the first recognised header is discarded. If the same title appears again later, **ignore** the duplicate header and its body (do not replace or merge into the first block).

**Completeness vs placeholders (one rule):** Any section whose only content is the prose-only placeholder string, §5.1 deterministic placeholder, or honest empty `[]` after parse **does not** count toward `narrative_complete: True`. Placeholders and partial parse are **never** “complete”.

**Basic fallback blob** (`analysis_type: basic`, `ai_insights.py:339-347`): not markdown-contract-shaped. Parser treats it as **unstructured**: Key gets a **short** deterministic summary string from `statement_analysis` totals/trend (§5); three list sections get §5 placeholders only — **do not** run legacy keyword scrapers on the basic blob.

**Generic-exception placeholder string** (`ai_insights.py:208-211`, narrative path): today returns `success: True`, `analysis_type: 'ai_powered'`, placeholder in `insights`. **Build:** helper sets `narrative_complete: False`; UI badge §5.2 uses **Pattern-based summary** (not AI-generated) even though `analysis_type` stays `ai_powered`; §5.1 applies when gate allows.

**Prompt contract location (frozen re-open):** user message template at `ai_insights.py:197` and system string at `ai_insights.py:193-196` (replace with §3 header/bullet contract under Option A). Fallback string assembly at `ai_insights.py:339-347` is **out of prompt contract** but **in** scoped re-open for **`narrative_stop_reason` only** on every fallback return (§10.1.3).

**Prompt rule (Option A):** Model must emit exactly those four display titles as headers (ATX `##` or plain line), **in order**, each followed by one-or-more `- ` bullets (including Key Insights).

### 3.3 Malformed / degradation (no invented figures)

| Input shape | Parser behaviour |
|-------------|------------------|
| Missing header / wrong order | Best-effort split by recognised titles; preamble/postamble/trailing unmatched text **discarded** — **not** dumped into Key |
| Prose-only section | One list item: *"No structured points were returned for this section."* (§3.2) |
| Markdown table in section | Model-origin bullets/lines extracted pre-sanitize; then per-line `plain_insights_text` (#11015 table rows → plain lines) |
| Numbered list | Normalised to bullet bodies, then sanitize |
| Empty section after parse | §5.1 placeholder when gate allows (replaces prose-only interim); else honest `[]` (lists) or Key §5.1/`"No insights available."` `str`; **`narrative_complete` stays `False`** |
| Entire model string empty | Key: *"No insights available."*; lists `[]`; §5 gate → §5.1 fills lists and Key per §5.1 empty/absent rule; `narrative_complete: False` always |
| `narrative_stop_reason` eligible + parse incomplete | **`narrative_complete: False`** + `narrative_parse_warning`; incomplete banner — **never** “fully usable” |
| `narrative_stop_reason` eligible + parse OK | **`narrative_complete: True` only if** every section has ≥1 **model-origin** bullet/line (Key joined `str` when ≥1 Key bullet parsed) — **excluding** prose-only placeholder (before or after §5.1), §5.1 text, and honest empty `[]` |

**Normal `narrative_stop_reason` values (completeness):** treat **`end_turn`** as the only routine “model finished normally” value. **`narrative_complete: True`** is allowed **only when** `narrative_stop_reason == 'end_turn'` **and** the parse row above is satisfied. **Every other value** (`max_tokens`, `stop_sequence`, `tool_use`, `pause_turn`, `refusal`, etc.), **missing key**, and **`null`** (no narrative call) → **`narrative_complete: False`** before parse is even considered.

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

**Build adds (additive keys on session **and** nested `insights` in API JSON):**

- `narrative_complete: bool | None` — `None` = legacy session (unknown); `False` = truncated, refusal, error, fallback, parse-failure, `max_tokens`, placeholders, §5 fill, or partial parse; `True` = normal model stop **and** all four sections have model-origin bullets only (§3.3).
- `narrative_stop_reason: str | None` — raw Anthropic `stop_reason` when narrative `messages.create` ran; `null` when no narrative call.
- `narrative_parse_warning: str | None` — short machine-oriented hint when parse partial (e.g. `missing_header:Optimization Opportunities`); `null` when clean parse.
- `insights_badge: str` — helper-computed badge discriminator (§5.2.1); one of **`ai_generated`**, **`ai_incomplete`**, **`pattern_based`**, **`legacy_unknown`**. **Written to page session and nested API `insights` only when POST `success: True` after assemble.** On **API** POST with **`success: False`**, nested `insights` is the bare generator dict — **`insights_badge` absent** (§3.4.2). On **page** POST with **`success: False`**, the route **does not write** `session['financial_advice']` at all (`routes.py:1329-1332` — flash + redirect only; **does not clear** an existing session). **GET** therefore still shows **`insights_badge`** (and other §3.4 keys) **unchanged** when a **prior successful** Generate left them in session; only a **failed** POST attempt adds an error flash. **`sanitize_financial_advice_for_display`** (GET) and API sanitize **preserve** the key when present (pass-through); legacy normalisation §3.4.1.

**Does not store** `category_suggestion`, raw wire `insights`, or internal `M` counts in page session (generator returns raw/`category_suggestion` but page POST drops them) — #11033 coordination in §10.

**GET default** (`routes.py:1240-1252`): empty lists, `statement_analysis: None`, empty cash-flow dict — bank card hidden until Generate (`financial_insights.html:28`).

**API** (`routes.py:1806-1852`, `/api/generate-insights`): returns generator dict under `insights` (includes `category_suggestion`, raw `insights` string, `statement_analysis` when generator attached it). **`statement_analysis` is not universal on every generator return** — see §4. **Build:** same helper as page adds metadata + split section keys (§3.0); `sanitize_generate_insights_api_payload` (`utils/insights_display.py:260-274`) strips markdown on narrative strings only; metadata keys and section fields are **pass-through** (not stripped).

### 3.4.1 Legacy and partial metadata keys (who normalises what)

**Two surfaces — do not conflate:**

| Surface | Carries `success`? | When metadata keys exist | Legacy rows |
|---------|-------------------|--------------------------|-------------|
| **Page session** (`session['financial_advice']`, `routes.py:1317-1327`) | **No** — today’s POST dict has no `success` key (merged tree `routes.py:1317-1326`; build keeps that shape). | **Only** after a successful Generate POST once #11377 is built: assemble always writes **`insights_badge`** + **`narrative_complete: bool`** + other §3.4 keys. | Pre-build sessions: both keys absent. Corrupt partial: one key without the other (must not occur from assemble). |
| **API POST** nested `insights` (`routes.py:1841-1848`) | **Yes** — `success` stays on the generator dict. | **`success: True`:** assemble adds badge + `narrative_complete` + splits (§3.0). **`success: False`:** bare generator error dict — §3.4.2 (`narrative_stop_reason` only from generator; assemble-owned keys absent). | A nested API body **cannot** be a “legacy metadata” row after build on **`success: True`** — assemble always sets badge + `narrative_complete`. Legacy API consumers only see missing assemble keys on **`success: False`** or on pre-build deployments. |

| Phase | Owner | Behaviour |
|-------|-------|-----------|
| **Assemble after `success: True`** | `assemble_financial_insights_payload` → shared helper | **`narrative_complete` is always `bool`** (`True`/`False`, never `None`). **`insights_badge` is always set** to one of **`ai_generated` \| `ai_incomplete` \| `pattern_based`** (never `legacy_unknown` on POST). |
| **`success: False`** | Route only (no assemble) | **Page:** flash only — **no** `session['financial_advice']` assignment and **no** session clear (`routes.py:1329-1332`); prior session dict **byte-for-byte unchanged** when one already existed (§3.4.2 page rows). **API** nested `insights`: bare **generator** error dict only — **exact key inventory §3.4.2** (assemble-owned keys absent; generator may still carry **`narrative_stop_reason: null`**). |
| **GET `/financial-insights`** | `sanitize_financial_advice_for_display` (`utils/insights_display.py:207-233`) | **Only** normaliser for **legacy / corrupt page sessions**. Does **not** re-parse raw model text, re-run assemble, or re-count `M`. **Build extends** this function with the algorithm below **after** plain-text field sanitization. **Does not write `success`** (session never had it). |

**`sanitize_financial_advice_for_display` — metadata write-back algorithm (build):**

Let **`_HAS_B` = `'insights_badge' in advice`** (key presence — **not** `dict.get`, so a stored JSON/`None` value is **present**, not absent). Let **`B` = `advice['insights_badge']` when `_HAS_B` else _ABSENT**. Let **`N` = `advice.get('narrative_complete', _MISSING)`** where **`_MISSING`** means the key is **absent** (distinct from value **`None`**). Allowed stored badge **values**: `ai_generated`, `ai_incomplete`, `pattern_based`, `legacy_unknown` (each must be a **`str`**).

```text
if _HAS_B and isinstance(B, str) and B in {ai_generated, ai_incomplete, pattern_based, legacy_unknown}:
    cleaned['insights_badge'] = B                    # pass-through unchanged
    if N is _MISSING or N is None:
        cleaned['narrative_complete'] = None         # absent or explicit None → None
    else:
        cleaned['narrative_complete'] = bool(N)       # True / False preserved
elif _HAS_B:  # key present: None, non-str, or unrecognised str
    cleaned['insights_badge'] = 'legacy_unknown'
    cleaned['narrative_complete'] = None if (N is _MISSING or N is None) else bool(N)
else:  # key absent
    cleaned['insights_badge'] = 'legacy_unknown'
    cleaned['narrative_complete'] = None if (N is _MISSING or N is None) else bool(N)
# narrative_stop_reason and narrative_parse_warning: copy through unchanged when present (no rewrite)
```

**Banner visibility — single rule (algorithm, matrix below, §5.2.1, template, §9 agree):**

After sanitize, let **`B_eff` = `cleaned['insights_badge']`** and **`N_eff` = `cleaned.get('narrative_complete')`**.

- **Incomplete AI banner** — shown **iff** `B_eff == 'ai_incomplete'` **and** `N_eff is not True` (`False`, `None`, including corrupt partial where `N` was absent → `None`).
- **Pattern-based banner** — shown **iff** `B_eff == 'pattern_based'` **and** `N_eff is not True`.
- **Otherwise hidden** — includes `ai_generated`, `legacy_unknown`, default GET (`routes.py:1240-1252`), and corrupt pairs `ai_incomplete`+`True` / `pattern_based`+`True` (trust badge label; suppress contradictory banner).

**Effective template inputs (page GET only):** template reads **`insights_badge`**, **`narrative_complete`**, and applies the banner rule above — never from raw `insights` (not in session).

**Full combinatorial matrix (page session at GET — every `insights_badge` × `narrative_complete` input):**

| Input `insights_badge` (key / value) | Input `narrative_complete` | After sanitize: `insights_badge` | After sanitize: `narrative_complete` | Key badge label | Banner (§3.4.1 single rule) |
|----------------------------------------|--------------------------|-------------------------------------|--------------------------------------|-----------------|----------------------------|
| **key absent** | **key absent** | `legacy_unknown` | `None` | §5.2.1 `legacy_unknown` | Hidden |
| **key absent** | `None` | `legacy_unknown` | `None` | Same | Hidden |
| **key absent** | `True` | `legacy_unknown` | `True` | Same | Hidden |
| **key absent** | `False` | `legacy_unknown` | `False` | Same | Hidden |
| **key present**, value `None` | **key absent** | `legacy_unknown` | `None` | §5.2.1 row | Hidden |
| **key present**, value `None` | `None` | `legacy_unknown` | `None` | Same | Hidden |
| **key present**, value `None` | `True` | `legacy_unknown` | `True` | Same | Hidden |
| **key present**, value `None` | `False` | `legacy_unknown` | `False` | Same | Hidden |
| `ai_generated` | `True` | `ai_generated` | `True` | AI-generated | Hidden |
| `ai_generated` | `False` | `ai_generated` | `False` | AI-generated | Hidden (assemble must not emit this pair) |
| `ai_generated` | **key absent** | `ai_generated` | `None` | AI-generated | Hidden |
| `ai_generated` | `None` | `ai_generated` | `None` | AI-generated | Hidden |
| `ai_incomplete` | `False` | `ai_incomplete` | `False` | Incomplete AI summary | Incomplete AI banner **shown** |
| `ai_incomplete` | `True` | `ai_incomplete` | `True` | Incomplete AI summary | Hidden (corrupt `+True`) |
| `ai_incomplete` | **key absent** | `ai_incomplete` | `None` | Incomplete AI summary | Incomplete AI banner **shown** |
| `ai_incomplete` | `None` | `ai_incomplete` | `None` | Incomplete AI summary | Incomplete AI banner **shown** |
| `pattern_based` | `False` | `pattern_based` | `False` | Pattern-based summary | Pattern banner **shown** |
| `pattern_based` | `True` | `pattern_based` | `True` | Pattern-based summary | Hidden (corrupt `+True`) |
| `pattern_based` | **key absent** | `pattern_based` | `None` | Pattern-based summary | Pattern banner **shown** |
| `pattern_based` | `None` | `pattern_based` | `None` | Pattern-based summary | Pattern banner **shown** |
| `legacy_unknown` | absent | `legacy_unknown` | `None` | §5.2.1 row | Hidden |
| `legacy_unknown` | `None` | `legacy_unknown` | `None` | §5.2.1 row | Hidden |
| `legacy_unknown` | `True` | `legacy_unknown` | `True` | §5.2.1 row | Hidden |
| `legacy_unknown` | `False` | `legacy_unknown` | `False` | §5.2.1 row | Hidden |
| unrecognised `str` (e.g. `"bogus"`) | **key absent** | `legacy_unknown` | `None` | §5.2.1 row | Hidden |
| unrecognised `str` | `None` | `legacy_unknown` | `None` | Same | Hidden |
| unrecognised `str` | `True` | `legacy_unknown` | `True` | Same | Hidden |
| unrecognised `str` | `False` | `legacy_unknown` | `False` | Same | Hidden |
| non-`str` value (e.g. `int` **42**) | **key absent** | `legacy_unknown` | `None` | §5.2.1 row | Hidden |
| non-`str` value | `None` | `legacy_unknown` | `None` | Same | Hidden |
| non-`str` value | `True` | `legacy_unknown` | `True` | Same | Hidden |
| non-`str` value | `False` | `legacy_unknown` | `False` | Same | Hidden |

**Every GET input that yields effective `insights_badge == 'legacy_unknown'` after sanitize (exhaustive):**

1. **`insights_badge` key absent** — any `narrative_complete` input (key absent, value `None`, `True`, or `False`).
2. **`insights_badge` key present**, value **`None`** — any `narrative_complete` input (absent, `None`, `True`, or `False`).
3. **`insights_badge` key present**, value an **unrecognised `str`** (not one of the four allowed stored values) — any `narrative_complete` input.
4. **`insights_badge` key present**, value **not a `str`** (e.g. `int`) — any `narrative_complete` input.

**Does not map to `legacy_unknown` on GET:** key present with a **recognised stored `str`** (`ai_generated`, `ai_incomplete`, `pattern_based`, or `legacy_unknown`) — pass-through unchanged (including stored `legacy_unknown` with `narrative_complete` `True` or `False`).

### 3.4.2 Exact metadata key presence per surface (cures blocker 1 — stored session vs GET display)

**Do not conflate** (a) what is **stored** in `session['financial_advice']` with (b) what the user **sees on GET** after `sanitize_financial_advice_for_display` (`routes.py:1240-1252` passes the stored dict or the **in-memory GET default** through sanitize — the GET default is **never written** to session unless a successful POST assigns it).

Four metadata keys discussed throughout this plan:

| Key | Set by |
|-----|--------|
| `insights_badge` | Helper on assemble (`success: True` only); GET normalize may rewrite to `legacy_unknown` (§3.4.1) |
| `narrative_complete` | Helper on assemble (`success: True` — always `bool`); GET may set `None` (§3.4.1); never assembled on `success: False` |
| `narrative_stop_reason` | **Generator only** on every generator return dict (§10.1.3 — including `success: False`; `null` when no narrative call) |
| `narrative_parse_warning` | Helper on assemble (`success: True` only) |

**Page — stored `session['financial_advice']` (persisted dict only):**

| Condition | `insights_badge` | `narrative_complete` | `narrative_stop_reason` | `narrative_parse_warning` | Split section keys |
|-----------|------------------|----------------------|-------------------------|---------------------------|-------------------|
| After POST **`success: True`** + assemble | **present** (`ai_generated` \| `ai_incomplete` \| `pattern_based`) | **present** (`bool`) | **present** (copied from generator) | **present** (`str` or `null`) | **present** |
| **No prior successful POST** — key never assigned; user may only GET (`routes.py:1240-1252`) | **key absent** — session has **no** `financial_advice` entry | **key absent** | **key absent** | **key absent** | **key absent** (no stored section dict) |
| **Prior pre-build successful POST** (legacy: section keys + `statement_analysis` / `cash_flow_analysis` / `analysis_type`; **no** assemble metadata) — then POST **`success: False`** | **still absent** on stored dict (route did not write — `routes.py:1329-1332`) | **still absent** | **absent** — pre-build stored dict never carried generator `narrative_stop_reason` | **absent** — same | **unchanged** — same legacy section keys as before failed POST |
| **Prior post-build successful POST** (assemble wrote §3.4 metadata + splits) — then POST **`success: False`** | **still present** — same stored value as before failed POST | **still present** — same `bool` | **still present** — same stored value | **still present** — same stored value (`str` or `null`) | **unchanged** — route **does not** clear or overwrite |

**Page — GET display** (`financial_advice` passed to template **after** `sanitize_financial_advice_for_display`):

| Condition | `insights_badge` | `narrative_complete` | `narrative_stop_reason` | `narrative_parse_warning` | Split section keys / bank card |
|-----------|------------------|----------------------|-------------------------|---------------------------|-------------------------------|
| GET with **no** stored `financial_advice` — route supplies default dict (`routes.py:1240-1252`) | **`legacy_unknown`** (§3.4.1) | **`None`** | **absent** on cleaned dict | **absent** | Default empty lists / `statement_analysis: None`; bank card hidden (`financial_insights.html:28`) — **§9.4 case 33** |
| GET after **stored pre-build** successful session only (assemble metadata **absent** on stored dict) | **`legacy_unknown`** | **`None`** | **absent** (stored had no key — sanitize pass-through) | **absent** | Stored legacy section keys; bank card per legacy content |
| GET after **stored post-build** successful session (valid assemble metadata on stored dict) | **Pass-through** stored badge | **Pass-through** stored `bool` | **Pass-through** stored value | **Pass-through** stored value (`str` or `null`) | Stored splits |
| GET after POST **`success: False`** when **`financial_advice` never written** (stored row **no prior successful POST**) | **`legacy_unknown`** | **`None`** | **absent** | **absent** | Same as **GET with no stored `financial_advice`** row — failed POST adds flash only (`routes.py:1329-1332`) |
| GET after POST **`success: False`** with **prior pre-build** stored session (byte-unchanged stored dict) | **`legacy_unknown`** | **`None`** | **absent** | **absent** | Same legacy section keys as before failed POST |
| GET after POST **`success: False`** with **prior post-build** stored session (byte-unchanged stored dict) | **Pass-through** stored badge | **Pass-through** stored `bool` | **Pass-through** stored value | **Pass-through** stored value | Stored splits unchanged |

**API** nested `insights` (no GET sanitize on the same response):

| Condition | `insights_badge` | `narrative_complete` | `narrative_stop_reason` | `narrative_parse_warning` | Split section keys |
|-----------|------------------|----------------------|-------------------------|---------------------------|-------------------|
| `success: True` after assemble | **present** (same three values; never `legacy_unknown` on fresh POST) | **present** (`bool`) | **present** (from generator) | **present** | **present** + wire `insights` raw string preserved |
| **`success: False`** (bare generator — **no assemble**) | **absent** | **absent** | **present** on generator dict — build sets **`null`** on every `_generate_fallback_insights` / error return (§10.1.3) | **absent** | **absent**; generator may omit `insights` on hard error rows |

**Page POST `success: False` — biting tests (stored session only; GET default is not stored):** `test_wo11377_post_success_false_no_prior_session_still_unwritten` — **no** `session['financial_advice']` key before POST; mock generator `success: False`; POST `/generate-insights`; assert **`'financial_advice' not in session`** (unchanged — route assigns nothing, `routes.py:1329-1332`). `test_wo11377_post_success_false_prior_prebuild_session_byte_unchanged` — seed **pre-build** legacy dict (assemble keys absent); failed POST → stored dict **byte-for-byte** equals seed. `test_wo11377_post_success_false_prior_postbuild_session_byte_unchanged` — seed **post-build** dict (badge + `narrative_complete` + splits present); failed POST → stored dict **byte-for-byte** equals seed.

**`success: False` clarification (API only — resolves §3.4.1 vs §4.1 / §10.1.3):** on **API** nested `insights`, the generator **always** carries **`narrative_stop_reason`** (typically **`null`** on fallback/error paths with no narrative call). Assemble **does not run**, so **`insights_badge`**, **`narrative_complete`**, and **`narrative_parse_warning` are absent** on that nested body. **Page session** on failed POST is **not** the generator dict — it is either **unchanged prior session** (rows above) or **no session write** when none existed.

**API JSON after POST (no GET sanitize on the same request):** `sanitize_generate_insights_api_payload` **passes through** whichever of the four keys exist on nested `insights` unchanged (metadata not plain-text stripped). On **`success: True`** after assemble → `insights_badge` + `narrative_complete` + `narrative_parse_warning` + `narrative_stop_reason` all **present**. On **`success: False`** → **`narrative_stop_reason` only** (generator); **`insights_badge`**, **`narrative_complete`**, **`narrative_parse_warning` absent**.

---

## 4. Completeness metadata and generator return shapes (cures blockers 1 and 3)

**Rule:** JSON `"complete": true` from a schema (Option B) is **not** a substitute for server-side `narrative_complete` derived from `stop_reason` **and** parse outcome (§3.0 — helper sets `narrative_complete`; generator sets `narrative_stop_reason` on every dict return).

### 4.1 `insights_badge` classification at assemble (mutually exclusive — §5.2.1 order; cures blocker 2)

Evaluate **only** on `success: True` after contract parse. **`M`** = model-origin bullet/line count across four sections; **`RAW`** = `generator_dict['insights']`. **First match wins** (same order as §5.2.1).

| Order | Stored `insights_badge` | Predicate (mutually exclusive) |
|-------|-------------------------|--------------------------------|
| 1 | `pattern_based` | `analysis_type == 'basic'` **OR** (**`analysis_type == 'ai_powered'`** **AND** **`narrative_complete is False`** **AND** ((**generic-exception:** **`narrative_stop_reason is None`** **AND** `RAW.strip() == "AI insights currently unavailable. Using basic analysis."` — **both** required; rejects model `end_turn` + same sentence) **OR** (**`narrative_stop_reason == 'refusal'`** **AND** **`M == 0`**) **OR** (**`narrative_stop_reason == 'end_turn'`** **AND** `RAW.strip() == ''` **AND** **`M == 0`**))) |
| 2 | `ai_generated` | `analysis_type == 'ai_powered'` **AND** `narrative_complete is True` |
| 3 | `ai_incomplete` | `analysis_type == 'ai_powered'` **AND** `narrative_complete is False` **AND** order-1 did not match — includes `max_tokens`; `refusal` with **`M >= 1`**; `end_turn` partial parse with **`M >= 1`**; `end_turn` incomplete with **`M == 0`** and **non-empty** `RAW`; any other non-`end_turn` stop |

**Cross-check rows (badge outcome only — predicates do not overlap):**

| Scenario | `narrative_complete` | `insights_badge` | Banner after GET (§3.4.1) |
|----------|----------------------|------------------|---------------------------|
| Any `basic` path (§4.1.2) | `False` | `pattern_based` | Pattern shown |
| Generic-exception (null stop + exact RAW) | `False` | `pattern_based` | Pattern shown |
| `refusal`, `M == 0` | `False` | `pattern_based` | Pattern shown |
| `end_turn`, empty RAW, `M == 0` | `False` | `pattern_based` | Pattern shown |
| `end_turn`, full parse OK | `True` | `ai_generated` | Hidden |
| `max_tokens` | `False` | `ai_incomplete` | Incomplete shown |
| `refusal`, `M >= 1` | `False` | `ai_incomplete` | Incomplete shown |
| `end_turn`, partial / incomplete parse, `M >= 1` | `False` + warning | `ai_incomplete` | Incomplete shown |
| `end_turn`, incomplete, `M == 0`, non-empty RAW | `False` | `ai_incomplete` | Incomplete shown |
| Other non-`end_turn` stops | `False` | `ai_incomplete` | Incomplete shown |

### 4.1.2 Generator return inventory by code path (merged tree + build — not first-match; badge from §4.1)

Legend — **Gen** = object from `generate_insights` / `_generate_fallback_insights` before route merge. **Assemble** = helper when `success: True`. **`success: False`** shapes → §3.4.2 (generator `narrative_stop_reason` only).

| Code path | `success` | `analysis_type` | `insights` (raw on Gen) | `statement_analysis` on Gen | `category_suggestion` | Gen `narrative_stop_reason` (build) | After assemble: helper `narrative_complete` | Stored `insights_badge` (§4.1) |
|-----------|-----------|-----------------|-------------------------|-----------------------------|-------------------------|-------------------------------------|---------------------------------------------|-------------------------------|
| `not self.client` (`ai_insights.py:155-158`) | `True` | `basic` | basic blob | **yes** (generator) | from fallback | `null` | `False` | `pattern_based` |
| Categorize `APIError` / `RateLimitError` (`168-171`) — **unreachable** with merged-tree `nlp_utils` (§6.1) | `True` | `basic` | basic blob | **no** | from fallback | `null` | `False` | `pattern_based` |
| Missing `description` → `KeyError` at `167`; caught `172-175` — **categorize phase only** (common before any narrative exit) | — | — | — | — | **`category`, `confidence`, `explanation` locals** → `None`, `0`, `"Categorization unavailable"` (`172-175`); block **does not return**; when `self.client` is set, execution **continues** to narrative `messages.create` (`190-198`). All generator return fields → **KeyError narrative cross-ref** (§4.1.2 below) | — | — | — |
| `nlp_utils` swallow (`nlp_utils.py:87-89`) — narrative still runs | `True` | `ai_powered` | model text | yes | `Service error:…` | per narrative | per parse | per §4.1 |
| Narrative success (`ai_insights.py:218`) — `end_turn`, parse OK | `True` | `ai_powered` | model text | yes | yes | `end_turn` | `True` | `ai_generated` |
| Narrative `stop_reason == max_tokens` | `True` | `ai_powered` | truncated text | yes | yes | `max_tokens` | `False` | `ai_incomplete` |
| `refusal` + parse outcome (badge via `M`) | `True` | `ai_powered` | text or `''` | yes | yes | `refusal` | `False` | `pattern_based` if `M==0`; else `ai_incomplete` |
| `end_turn` + parse incomplete / partial (`M`, `RAW` per §4.1) | `True` | `ai_powered` | model text | yes | yes | `end_turn` | `False` (+ warning if partial) | `pattern_based` if empty RAW + `M==0`; `ai_incomplete` if non-empty RAW or `M>=1` |
| Other non-`end_turn` stops | `True` | `ai_powered` | text or empty | yes | yes | as returned | `False` | `ai_incomplete` |
| Generic-exception (`208-211`) — exact placeholder RAW, **no** narrative stop stored | `True` | `ai_powered` | exact unavailable sentence | yes | yes | **`null`** | `False` | `pattern_based` |
| Narrative `anthropic.APIError` → `_generate_fallback_insights`, **empty `list`** `transactions` — `transactions == []` on **`list[dict]` callers** only (`204-207` then `308-324`) — real FY-with-no-rows path (`routes.py:1285-1313`, `1824-1841`); `_prepare_transaction_summary([])` @ `239-240`; `latest_transaction` `None` @ `164-177`; narrative `messages.create` still attempted | `True` | `basic` | `"No transactions to analyze"` | **no** | `None` / `0` / `"No transaction to analyze"` | `null` | `False` | `pattern_based` |
| Narrative `anthropic.APIError` → `_generate_fallback_insights`, **non-empty `list`** `transactions` — `isinstance(transactions, list)` and `len(transactions) > 0` (`204-207`) | **`True`** (happy `352-366`) **or** **`False`** (except `380-396`) — **not** the empty-`list` or non-`list` APIError rows; with categorize KeyError preamble on **`list[dict]` callers** → **KeyError narrative cross-ref** (two APIError rows only) | **`basic`** or **`error`** | basic blob or **absent** on except | **no** | happy: `category_guess`·`0.5`; except: `None`·`0`·`"Error in fallback analysis: …"` | `null` (build) | happy: `False`; except: assemble **not run** — §3.4.2 | happy: `pattern_based`; except: — |
| Narrative `anthropic.APIError` → `_generate_fallback_insights`, **`transactions` not a `list`** — e.g. non-empty `tuple` of `dict` (`204-207` then `308-324` via `not isinstance(transactions, list)` @ `308`) — **out of scope** for empty-/non-empty-`list` split above; can follow categorize KeyError when callers pass a non-`list` iterable | `True` | `basic` | `"No transactions to analyze"` | **no** | `None` / `0` / `"No transaction to analyze"` | `null` | `False` | `pattern_based` |
| Critical outer (`230-235`) | `True` | `basic` | basic blob | yes on return (`234`) | yes | `null` | `False` | `pattern_based` |
| Fallback empty / non-list (`308-324`) — `_generate_fallback_insights` early return when `not transactions or not isinstance(transactions, list)`; **distinct from** the three narrative `APIError` rows above (**not** reachable via categorize `168-171` with merged-tree `nlp_utils` §6.1; fallback except `380-396` returns `success: False` only — **no** re-entry to `308-324`) | `True` | `basic` | `"No transactions to analyze"` | **no** | yes | `null` | `False` | `pattern_based` |
| Fallback happy (`352-367`) | `True` | `basic` | basic blob | **no** | yes | `null` | `False` | `pattern_based` |
| Fallback invalid format (`368-378`) | **`False`** | `error` | absent | **no** | **no** | **`null`** | assemble **not run** — §3.4.2 | — |
| Fallback except (`380-396`) | **`False`** | `error` | absent | **no** | yes | **`null`** | assemble **not run** — §3.4.2 | — |
| `routes.generate_insights` outer `except` (`1334-1337`) | — | — | — | — | — | — | flash; session unchanged | — |
| `routes.generate_insights_api` outer `except` (`1850-1852`) | — | — | — | — | — | — | HTTP 500 | — |
| `routes.generate_insights_api` unconfigured (`1814-1816`) | — | — | — | — | — | — | HTTP 400 | — |

**Missing `description` / `KeyError` (`167` → `172-175`) — narrative cross-ref (cure #15; **`list[dict]` callers only** — full generator shape per exit):** The categorize-phase row above is the **only** fixed preamble. Each narrative exit is a **full** inventory match — map by **first matching** exit from `messages.create` / its handlers. **`category_suggestion`** on the success-return path (`213-228`) uses the KeyError locals (`None` / `0` / `"Categorization unavailable"`). On **`anthropic.APIError` (`204-207`)** with **non-empty `list`** `transactions` the function **`return`s `_generate_fallback_insights(transactions, error=…)`** — **not** the `218` success dict — so **`statement_analysis` is never attached** on that exit and KeyError locals are **discarded**; the return is **either** fallback happy **`352-366`** **or** fallback except **`380-396`** (two rows below) — **not** empty-`list` **`308-324`** (inventory row **Narrative APIError + empty `list`**) and **not** **`308-324` via non-`list`** (inventory row **Narrative APIError + not a `list`** — e.g. non-empty `tuple` with missing `description` on `transactions[0]`). **`_generate_fallback_insights` invalid-format (`368-378`) is unreachable** on this KeyError path when `transactions` is a **non-empty `list`**: after categorize KeyError, `latest_transaction` was truthy (`165`) so `transactions[0]` is a **`dict`** — empty-`list` `308` is false and the `327` branch is taken. Inner except (`380-396`) remains reachable when fallback arithmetic raises — e.g. a **non-latest** row with a **numeric-string** `amount` (survives `float(t['amount'])` at `_prepare_transaction_summary` `265`, which runs for **every** row before narrative fallback); then `t.get('amount', 0) > 0` at `331` raises **`TypeError`** (`str` vs `int`). A non-latest **non-numeric** `amount` is **not** a reachable specimen: it fails at `265` before fallback. Outcome rows for fallback except are unchanged. **Non-`list` iterables are out of this table** — map `APIError` on those shapes to **Narrative APIError + not a `list`** → `308-324`.

| Narrative exit (code) | §4.1.2 inventory row name | `success` | `analysis_type` | `insights` (Gen) | `statement_analysis` on Gen | `category_suggestion` on Gen | Gen `narrative_stop_reason` (build) | Assemble `narrative_complete` | `insights_badge` |
|-----------------------|---------------------------|-----------|-----------------|------------------|----------------------------|------------------------------|-------------------------------------|-------------------------------|------------------|
| `messages.create` completes; parse OK | **Narrative success** (`218`) — `end_turn`, parse OK | `True` | `ai_powered` | model text | yes (`218`) | KeyError locals in nested dict | `end_turn` | `True` | `ai_generated` |
| `stop_reason == max_tokens` | **Narrative `stop_reason == max_tokens`** | `True` | `ai_powered` | truncated text | yes | KeyError locals | `max_tokens` | `False` | `ai_incomplete` |
| `refusal` (outcome via `M`) | **`refusal` + parse outcome (badge via `M`)** | `True` | `ai_powered` | text or `''` | yes | KeyError locals | `refusal` | `False` | `pattern_based` if `M==0`; else `ai_incomplete` |
| `end_turn` partial / incomplete | **`end_turn` + parse incomplete / partial** | `True` | `ai_powered` | model text | yes | KeyError locals | `end_turn` | `False` (+ warning if partial) | per §4.1 (`M`, `RAW`) |
| Other non-`end_turn` stop | **Other non-`end_turn` stops** | `True` | `ai_powered` | text or empty | yes | KeyError locals | as returned | `False` | `ai_incomplete` |
| `except Exception` on narrative (`208-211`) — placeholder string | **Generic-exception** (`208-211`) | `True` | `ai_powered` | exact unavailable sentence | yes (`218`) | KeyError locals | **`null`** | `False` | `pattern_based` |
| `anthropic.APIError` → fallback happy (`204-207` then `352-366`) | **Narrative `anthropic.APIError` → `_generate_fallback_insights`** + **Fallback happy** | `True` | `basic` | basic blob | **no** | `category_guess` / `0.5` / amount-based explanation | `null` | `False` | `pattern_based` |
| `anthropic.APIError` → fallback except (`204-207` then `380-396`) | **Narrative `anthropic.APIError` → `_generate_fallback_insights`** + **Fallback except** | **`False`** | **`error`** | **absent** | **no** | `None` / `0` / `"Error in fallback analysis: {e}"` | **`null`** | assemble **not run** (no `narrative_complete` / badge on generator dict — §3.4.2 API **`success: False`** row) | — |

**API JSON shape note:** Top-level `{ transactions, insights }` unchanged. When `success: True`, assemble adds splits + assemble-owned metadata (§3.4.2). When `success: False`, nested `insights` is the bare generator dict (§3.4.2).

### 4.2 Completeness decision table (helper)

| Path | `narrative_complete` | `narrative_parse_warning` |
|------|----------------------|---------------------------|
| `narrative_stop_reason == 'end_turn'` + all four sections have model-origin bullets/lines | `True` | `null` |
| `end_turn` + any placeholder, §5-only fill, empty section, or missing header | `False` | set (e.g. `missing_header:…`) |
| `max_tokens` | `False` | `null` |
| Any non-`end_turn` / `null` `narrative_stop_reason` | `False` | `null` if parse clean; else set |
| Fallback, basic, error placeholder, no narrative call (`narrative_stop_reason: null`) | `False` | `null` |

**Propagation:** when `insights.get('success')` on page POST, assemble copies **`narrative_stop_reason`** from the generator and **`narrative_complete`**, **`narrative_parse_warning`**, **`insights_badge`** from the helper into `financial_advice` (`routes.py:1317-1327`). `sanitize_financial_advice_for_display` (`utils/insights_display.py:207-233`) must **preserve all four** explicitly. On `success: False`, do not write partial `financial_advice` (today: flash only).

**`statement_analysis` on API when generator omits it (exact):**

| Generator path | `statement_analysis` on `generator_dict` before merge | **`merged_stmt` / API `insights.statement_analysis` after assemble** |
|----------------|--------------------------------------------------------|----------------------------------------------------------------------|
| Narrative success (`ai_insights.py:218`) | yes | `gen_stmt` (same as today when generator attached) |
| `not self.client` basic (`155-158`) | yes (generator) | `gen_stmt` |
| Narrative APIError → basic (`204-207`) | **no** | **`route_stmt`** (deterministic — was missing on API wire today) |
| Generic exception placeholder (`208-211`) | yes | `gen_stmt` |
| Critical outer basic (`230-235`) | yes on return | `gen_stmt` |
| Fallback empty / happy / invalid (`305-396`) | **no** on most branches | **`route_stmt`** when Gen omitted |
| `success: False` | varies | **assemble not run** — generator dict unchanged (no `statement_analysis` fix on error paths) |

**Out of recommended scope unless Chairman widens:** same flags on `generate_transaction_insights` (`ai_insights.py:65-141`) and iCountant JSON (`routes.py:1636-1711`) — impact rows §8 document no-touch / future.

---

## 5. Deterministic backfill / placeholders (cures blocker 6)

`cash_flow_analysis_from_statement` (`statement_insights.py:252-303`) provides trend text, one `key_drivers` line, and `improvement_suggestions` (generic monitoring lines tied to unusual/recurring **by reference**, not re-listing them). **`unusual_amounts`, `recurring_payments`, `top_spending`** already render under **Bank statement analysis** (`financial_insights.html:49-91`).

**Gate (parentheses explicit):** deterministic backfill runs when **`(narrative_complete is False) or (analysis_type == 'basic')`** **and** the parser left that section empty, prose-only interim, or placeholder-only. Never backfill when AI parse produced real model-origin bullets/lines for that section.

### 5.1 Per-section mapping (recommended — non-duplicative)

| Empty AI list section | Fill rule | Rationale |
|-----------------------|-----------|-----------|
| **Risk Factors** | **One** placeholder only: *"See unusual amounts under Bank statement analysis above; no additional risks were generated."* | **Do not** quote `cash_flow_trend` or `cash_flow_analysis_from_statement` trend copy (`statement_insights.py:268-273`, already shown under **Cash Flow Analysis** as `current_status` / `projected_trend`). **Do not** re-list `unusual_amounts[]`. |
| **Optimization Opportunities** | **One** placeholder only: *"See recurring payments and top spending under Bank statement analysis above."* | **Do not** emit “review concentration in {label}” advice bullets — that is interpretive, and top spend is already visible. |
| **Strategic Recommendations** | **One** placeholder: *"No separate strategic recommendations; use Cash Flow Analysis and Bank statement analysis above."* | **Do not** copy `improvement_suggestions` — same strings already appear under **Cash Flow Analysis** (`financial_insights.html:206+`). |
| **Key Insights** (empty / basic path) | Single `str` from **`statement_analysis`** via `_format_key_insights_summary(statement_analysis)` (§5.1.1) — field is **`cash_flow_trend`**, not `trend` (`services/statement_insights.py:15-24`, `:169-185`). Staging specimen copy when populated: *"Net R3,937.77 across 6 statement lines; month-on-month cash flow trend: stable."* (figures **R5,471.10 / R1,533.33 / R3,937.77 / 6** unchanged) | Never paste full basic AI blob or other sections’ bullets. |

### 5.1.1 Key Insights deterministic summary copy (`statement_analysis` dict)

`analyze_statement_transactions` always returns `totals` with numeric keys (including `net: 0.0`, `count: 0`) and `cash_flow_trend` (`unknown` when empty — `statement_insights.py:15-24`).

| Condition | Exact Key `str` (R formatting = bank card: `R{:,.2f}` on each amount) |
|-----------|---------------------------------------------------------------------|
| `empty is True` or `count == 0` | If `message` non-empty: that message alone (e.g. *"No bank statement transactions in this period."*). Else: *"No structured key insights; see Bank statement analysis above."* |
| Populated (`empty` false, `count >= 1`, `totals` present) | *"Net R{totals.net} across {totals.count} statement lines"* then trend suffix from `cash_flow_trend` only: **`improving`** → `"; month-on-month cash flow trend: improving."`; **`declining`** → `"; month-on-month cash flow trend: declining."`; **`stable`** → `"; month-on-month cash flow trend: stable."`; **`unknown`** or any other / missing value → **no trend suffix** (omit — do not guess) |
| Negative `totals.net` | Same template — negative appears inside `R{:,.2f}` (e.g. *"Net R-1,200.00 across 4 statement lines"*) |
| `statement_analysis` absent, not a dict, or `totals` missing / unusable | *"No structured key insights; see Bank statement analysis above."* (`count` is always inside `totals` on merged tree — `statement_insights.py:23`; there is no separate count-without-totals path) |

**Chairman choice (only if he rejects placeholders):** allow **one** cross-link bullet per section with different wording — default above is honest non-duplication.

### 5.2 Badge, incomplete banner, and placement (cures blockers 2 and 3)

**Template order (merged tree):** Bank statement analysis **`financial_insights.html:28-96`** → error branch **`:99-103`** → four AI sections **`:105-204`** → Cash Flow **`:206+`**. The incomplete banner cannot sit “before Bank statement analysis” — Bank is **above** the AI block.

**Exact banner placement:** one new `alert` row at **`financial_insights.html:104`** — immediately after `{% else %}` (line 103) and **before** `<!-- Key Insights -->` (line 105). Bank card stays above; Cash Flow stays below Strategic Recommendations.

Badge copy remains in the existing Key Insights badge element (`financial_insights.html:108-109`). **No** new menu item.

### 5.2.1 Badge discriminator — stored key `insights_badge` (mutually exclusive precedence)

The helper computes **`insights_badge`** once at assemble/parse time from `generator_dict` + parse output. **Session and API store this key**; `financial_insights.html` maps stored values to display copy — GET does **not** re-scan raw `insights` or re-count `M`.

Internal only (not stored): `RAW = generator_dict['insights']`; `M` = count of **model-origin** bullets/lines across four sections after contract parse (excludes §5.1 placeholders, prose-only interim *"No structured points…"*, honest empty fields, header/separator-only table rows per §3.2).

**Stored values:** `ai_generated` | `ai_incomplete` | `pattern_based` | `legacy_unknown`

**Precedence at assemble (first match wins — matches §4.1 mutually exclusive rows):**

| Order | `insights_badge` | Predicate (first match wins — same order as §4.1) |
|-------|------------------|-----------|
| 1 | `pattern_based` | `analysis_type == 'basic'` **OR** (**`analysis_type == 'ai_powered'`** **AND** **`narrative_complete is False`** **AND** ((**generic-exception:** **`narrative_stop_reason is None`** **AND** `RAW.strip() == "AI insights currently unavailable. Using basic analysis."` — **both** required; rejects model `end_turn` + same sentence) **OR** (**`narrative_stop_reason == 'refusal'`** **AND** **`M == 0`**) **OR** (**`narrative_stop_reason == 'end_turn'`** **AND** `RAW.strip() == ''` **AND** **`M == 0`**))) |
| 2 | `ai_generated` | `analysis_type == 'ai_powered'` and `narrative_complete is True` |
| 3 | `ai_incomplete` | `analysis_type == 'ai_powered'` and `narrative_complete is False` (all remaining `ai_powered` cases — includes `max_tokens`, `end_turn` partial parse with **`M >= 1`**, `end_turn` incomplete with **`M == 0`** and **non-empty `RAW`**, **`refusal` with `M >= 1`**, other non-`end_turn` stops) |

**`legacy_unknown` is never assembled on POST** — only applied on **GET** by `sanitize_financial_advice_for_display` per **§3.4.1 algorithm** (exhaustive list under the matrix): absent badge key; present **`None`**; unrecognised **`str`**; non-**`str`** value — each paired with any `narrative_complete` input. Stored **`legacy_unknown`** with explicit `True`/`False` **passes through** (does not re-map).

| `insights_badge` | Key badge label (template) | Banner (apply §3.4.1 rule using effective `narrative_complete` after GET sanitize) |
|------------------|----------------------------|-----------|
| `ai_generated` | **AI-generated** | Hidden |
| `ai_incomplete` | **Incomplete AI summary** | Incomplete AI alert **shown iff** `narrative_complete is not True` — copy: *"Some AI narrative sections are missing or truncated. Figures under Bank statement analysis and Cash Flow Analysis remain authoritative."* |
| `pattern_based` | **Pattern-based summary** | Pattern-based alert **shown iff** `narrative_complete is not True` — copy: *"This summary uses deterministic statement analysis, not a live AI narrative."* |
| `legacy_unknown` | **AI-generated** if `analysis_type == 'ai_powered'` else **Pattern-based summary** (today’s behaviour) | Hidden |

§4.1 “parse partial” → stored **`ai_incomplete`**, not `pattern_based`. Generic-exception → **`pattern_based`** even though `analysis_type` stays `ai_powered`.

Risk / Opportunities / Recommendations headings stay **without** an AI badge. §5.1 list placeholders render as plain text only — never labelled AI-generated.

Subtitles under Bank / Cash Flow cards stay as today (#11015 contract).

---

## 6. Cost and call accounting (cures blocker 4)

### 6.1 Paid model calls — attempted per path (`generate_insights` page + API)

**Rule:** count **attempted** `messages.create` calls (including those whose errors are caught), not “successful completions”. Categorise uses **`max_tokens=150`** (`nlp_utils.py:70`). Narrative caps §6.3.

**Merged-tree fact:** `nlp_utils.categorize_transaction` catches **every** `Exception` (`nlp_utils.py:87-89`) and returns `('other', 0.1, f"Service error: …")` — it does **not** re-raise `anthropic.APIError` / `RateLimitError`. Therefore `ai_insights.py:168-171` is **unreachable** for categorize failures today; categorize errors **do not** trigger basic fallback and **do not** skip the narrative call.

| Path | Categorise attempted | Narrative attempted | **Total attempted** |
|------|---------------------|---------------------|---------------------|
| `not self.client` (`ai_insights.py:155-158`) | 0 | 0 | **0** |
| Client OK, no transactions / no `latest_transaction` | 0 | 1 | **1** |
| Client OK, latest row, `description` missing → `KeyError` at `ai_insights.py:167` caught `172-175` (categorise **not** invoked) | 0 | 1 | **1** |
| Client OK, latest row, `categorize_transaction` invoked (any outcome: success, parse fail, or `Service error` from `nlp_utils` — narrative **still runs**) | 1 | 1 | **2** |
| Narrative `anthropic.APIError` → basic fallback (`204-207`) after categorize path above | 0 or 1 | 1 (failed) | **1–2** |
| Narrative generic `Exception` → placeholder (`208-211`) | 0 or 1 | 1 (attempted; may fail inside `messages.create`) | **1–2** |
| Outer critical → fallback (`230-235`) | per rows above before failure | 0 if failure before narrative | **0–2** |

**Dead branch (document only):** if `categorize_transaction` were changed to re-raise `APIError`/`RateLimitError`, `168-171` would be **1** categorise, **0** narrative, total **1** — not current behaviour.

There is **no** “always 1 narrative” on the no-client path. `/api/generate-insights` (`routes.py:1841`) uses the **same** generator — no extra route-level narrative.

**Not paid:** `analyze_statement_transactions` runs **3×** on page path (`routes.py:1305`, `ai_insights.py:154`, `ai_insights.py:242-243`) and **+1×** inside fallback text build (`ai_insights.py:337-338`) when fallback runs — CPU only.

### 6.2 Output ceilings — today (Option A), Option C, and Option E (one table)

**Paid calls:** Option A / today = **1** narrative + **0–1** categorise ⇒ **1–2** attempted (§6.1). Option E = **4** narratives + **0–1** categorise ⇒ **4–5** attempted. No fifth synthesis call in Option E unless Chairman adds one.

**Upper bound** = every attempted call returns output equal to its `max_tokens` ceiling (no price claims). Categorise **`max_tokens` = 150** (`nlp_utils.py:70`) on every path that invokes it.

| Environment | Design | Per narrative call (`max_tokens`) | Categorise (`max_tokens`, when run) | Narrative output sum (all narrative calls) | **Total max output (narrative + categorise)** |
|-------------|--------|-----------------------------------|-------------------------------------|---------------------------------------------|-----------------------------------------------|
| Production | **Today / Option A default** (1 narrative) | **300** | **150** | **300** | **450** (with categorise) / **300** (without categorise) |
| Production | **Option C** (1 narrative; Chairman picks one value in band) | **550–750** | **150** | same as per-call | **700–900** (with categorise) / **550–750** (without) |
| Production | **Option E** (4 narratives; per-call cap = Option A **or** Chairman-chosen Option C value) | **300** (Option A) or **550–750** (Option C) | **150** | **1 200** (4×300) or **2 200–3 000** (4×550–750) | **1 200** / **1 350** without / with categorise (4×300; +150 when categorise runs) or **2 200–3 000** / **2 350–3 150** without / with (4×550–750; +150 when categorise runs) |
| Development | **Today / Option A default** (1 narrative) | **500** | **150** | **500** | **650** (with categorise) / **500** (without) |
| Development | **Option C** (1 narrative) | **700–900** | **150** | same as per-call | **850–1 050** (with categorise) / **700–900** (without) |
| Development | **Option E** (4 narratives; same per-call as row’s Option A or C column) | **500** (Option A) or **700–900** (Option C) | **150** | **2 000** (4×500) or **2 800–3 600** (4×700–900) | **2 000** / **2 150** without / with categorise (4×500; +150 when categorise runs) or **2 800–3 600** / **2 950–3 750** without / with (4×700–900; +150 when categorise runs) |

Option E remains **rejected** unless the Chairman explicitly approves **4–5** attempted calls and the duplicated prompt input. Input/prompt tokens are additional and not claimed here.

### 6.3 Chairman summary pointer (tokens only — no invented price)

§10.1.2 and Gate 1 materials cite **§6.2** as the single authoritative output-ceiling table (per-call narrative, categorise **150**, narrative sums, and **total with/without categorise** for today/Option A, Option C bands, and Option E). Typical narrative **need** for four sections often exceeds **300** output tokens today → completeness flags essential.

Structured prompt **increases input** (four headers + rules); deduping the third `analyze_statement_transactions` in `_prepare_transaction_summary` is optional hygiene — **out of default scope** unless build audit approves.

---

## 7. Fix options (fix-only; nothing removed)

All options keep Generate, all headings, and bank/cash deterministic cards.

### Option A — Contract + honesty + parser (recommended first spend posture)

Structured prompt (§3), `stop_reason` → `narrative_complete`, replace scrapers with header parser, remove `[:200]`, per §4–5.

**Freeze:** `ai_insights.py` — scoped re-open §10.1.3. **`routes.py`**, **`utils/insights_display.py`**, **`templates/financial_insights.html`** — non-frozen.

### Option B — JSON single call

Schema in prompt; parse JSON; **`narrative_complete` still derived from `stop_reason`**, not from model `"complete"` field alone.

### Option C — Raise `max_tokens`

Chairman spend word; use §6 range; does not fix scraper without A.

### Option D — Deterministic-first

Only as **backfill** in §5 after A; requires generator flags for incompleteness.

### Option E — Multiple narrative calls

**4× section narratives + categorize (4–5 paid calls)** — rejected unless Chairman approves budget (#11033 conflict).

### Recommendation

**Option A + §5 deterministic placeholders** when parse leaves empty sections. Option C only with Chairman token approval. Not C or E alone.

---

## 8. Impact map (cures blocker 7)

Primary regression file: `tests/test_wo11377_insights_truncation.py` (new). **#11015 contract:** do not weaken plain-text guarantees — **repoint** the embedder tests listed in §8.3 inside `tests/test_wo11015_insights_raw_markdown.py` to the contract parser (same assertions, new entrypoint). Run full suite + `migrate-postgres` as CI fence.

### 8.1 In-scope touch sites (each row → own test)

| # | File:line | Role | #11377 test |
|---|-----------|------|-------------|
| 1 | `routes.py:1265-1332` | POST `generate_insights` | `test_wo11377_post_session_when_generator_success` |
| 2 | `routes.py:1329-1332` | `success: False` → flash only; **no** session write or clear | `test_wo11377_post_success_false_no_prior_session_still_unwritten`, `test_wo11377_post_success_false_prior_prebuild_session_byte_unchanged`, `test_wo11377_post_success_false_prior_postbuild_session_byte_unchanged` |
| 3 | `routes.py:1334-1337` | POST outer exception | `test_wo11377_post_outer_exception_flash_no_session` |
| 4 | `routes.py:1238-1258` | GET + sanitize + banner rule §3.4.1 | `test_wo11377_get_default_no_banner`, `test_wo11377_sanitize_*` (§9.4) |
| 5 | `routes.py:1240-1252` | GET default session | `test_wo11377_get_default_statement_analysis_none` |
| 6 | `routes.py:1339-1349` | `_parse_insights` removed from POST | `test_wo11377_post_uses_contract_parser_not_parse_insights` |
| 7 | `routes.py:1351-1376` | legacy `_extract_risk_factors` removed from POST | `test_wo11377_contract_parser_no_risk_first_200_fallback` (§9.1 biting mutation #1) |
| 8 | `routes.py:1372-1373` | `[:200]` fallback removed | `test_wo11377_no_risk_first_200_chars_fallback` |
| 9 | `routes.py:1378-1399` | legacy opportunities scraper removed | `test_wo11377_contract_parser_prose_only_section` |
| 10 | `routes.py:1401-1422` | legacy recommendations scraper removed from POST | `test_wo11377_post_uses_contract_parser_not_legacy_recommendations_scraper` |
| 11 | `routes.py:1305` | Route `analyze_statement_transactions` | `test_wo11377_statement_analysis_in_session` |
| 12 | `routes.py:1324-1325` | Cash flow in session | `test_wo11377_cash_flow_riverside_totals_unchanged` |
| 13 | `routes.py:1424-1429` | `_analyze_cash_flow` dead | `test_wo11377_analyze_cash_flow_no_callers` |
| 14 | `routes.py:1806-1852` | API generate | `test_wo11377_api_completion_metadata_pass_through` |
| 15 | `routes.py:1850-1852` | API HTTP 500 | `test_wo11377_api_outer_exception_returns_500` |
| 16 | `ai_insights.py:151-228` | `generate_insights` | `test_wo11377_generator_stop_reason_max_tokens` |
| 17 | `ai_insights.py:154` | Generator statement analysis | `test_wo11377_generator_calls_statement_analysis` |
| 18 | `ai_insights.py:237-303` | `_prepare_transaction_summary` | `test_wo11377_prepare_summary_statement_block_once_in_prompt` |
| 19 | `ai_insights.py:167` | `description` KeyError risk | `test_wo11377_generator_missing_description_no_keyerror` |
| 20 | `ai_insights.py:168-175` | Categorize in generator | `test_wo11377_generator_categorize_apierror_fallback` |
| 21 | `ai_insights.py:204-211` | Narrative errors | `test_wo11377_narrative_apierror_fallback`, `test_wo11377_narrative_generic_exception_incomplete` |
| 22 | `ai_insights.py:305-367` | Fallback OK | `test_wo11377_fallback_basic_flags` |
| 23 | `ai_insights.py:368-396` | Fallback `success: False` | `test_wo11377_fallback_success_false_shape` |
| 24 | `nlp_utils.py:58-89` | `categorize_transaction` | `test_wo11377_nlp_categorize_swallows_exception_returns_service_error` |
| 25 | `utils/insights_display.py:207-233` | Session sanitize | `test_wo11377_sanitize_session_preserves_metadata_and_insights_badge` |
| 26 | `utils/insights_display.py:260-274` | API sanitize | `test_wo11377_sanitize_api_preserves_metadata` |
| 27 | `templates/financial_insights.html:28-96` | Bank card | `test_wo11377_template_bank_lists_unchanged` |
| 28 | `templates/financial_insights.html:105-204` | AI sections + badge + banner | `test_wo11377_template_reads_stored_insights_badge_per_5_2` |
| 29 | `utils/insights_display.py` (helper) | `parse_financial_insights_contract` | `test_wo11377_contract_parser_success_four_sections` |
| 32 | `utils/insights_display.py` (helper) | `insights_badge` precedence §5.2.1 / §4.1 | `test_wo11377_insights_badge_precedence_mutually_exclusive`, `test_wo11377_assemble_refusal_m_zero_pattern_based`, `test_wo11377_assemble_refusal_m_ge_one_ai_incomplete`, `test_wo11377_assemble_end_turn_empty_raw_m_zero_pattern_based`, `test_wo11377_assemble_end_turn_m_zero_nonempty_raw_ai_incomplete`, `test_wo11377_generic_exception_requires_null_stop_reason` |
| 33 | `utils/insights_display.py:207-233` | GET sanitize matrix §3.4.1 | `test_wo11377_sanitize_*` enumerated in §9.4 |
| 30 | `utils/insights_display.py` (helper) | `assemble_financial_insights_payload` API extend | `test_wo11377_assemble_api_preserves_generator_keys` |
| 31 | `utils/insights_display.py` (helper) | `assemble_financial_insights_payload` session shape | `test_wo11377_assemble_session_includes_cash_flow` |

### 8.2 Out of recommended build (ungrouped)

| File:line | Disposition | #11377 test |
|-----------|-------------|-------------|
| `ai_insights.py:65-141` | No change | `test_wo11377_generate_transaction_insights_out_of_scope_unchanged` |
| `routes.py:1636-1711` | No change | `test_wo11377_icountant_api_out_of_scope_unchanged` |
| `templates/icountant.html:72` | No change | `test_wo11377_icountant_template_safe_documented` |
| `predictive_analysis.py:156` | No touch | `test_wo11377_predictive_embedder_no_touch` |
| `anomaly_detection.py:181` | No touch | `test_wo11377_anomaly_embedder_no_touch` |
| `icountant.py:25` init, `:51` `generate_transaction_insights` call | No change in #11377 scope | `test_wo11377_icountant_generate_transaction_insights_out_of_scope_unchanged` |
| `errors/routes.py:23` | No touch | `test_wo11377_errors_dashboard_no_touch` |
| `maintenance_monitor.py:25` | No touch | `test_wo11377_maintenance_monitor_no_touch` |
| `chat/routes.py:16` | Unused import | `test_wo11377_chat_import_unused_no_touch` |
| `ai_utils.py:508` | No callers | `test_wo11377_ai_utils_advice_unwired` |

### 8.3 Existing test embedders and legacy scraper disposition (cures blocker 5)

**Legacy keyword scrapers:** `_parse_insights`, `_extract_risk_factors`, `_extract_opportunities`, `_extract_recommendations` (`routes.py:1339-1422`) are **removed from the page POST path** when the contract parser lands; they are **not** retained as parallel POST paths. Regression coverage moves to **`tests/test_wo11377_insights_truncation.py`** contract-parser tests (§9.1) and biting mutations (§9.3) — including fixtures that reproduce same-line cancellation and `[:200]` risk duplication **without** calling deleted route functions.

**Generator dicts missing new metadata (fake mocks / legacy):** on `success: True` assemble, helper **copies** `narrative_stop_reason` from `generator_dict` (treat absent as **`null`**); helper **computes** `narrative_complete`, `narrative_parse_warning`, and **`insights_badge`** (never overwrites generator `narrative_stop_reason`). Old **sessions** without metadata: GET **`sanitize_financial_advice_for_display`** leaves `narrative_complete` as **`None`** → effective **`legacy_unknown`** (§3.4.1).

**#11015 embedder tests** (`tests/test_wo11015_insights_raw_markdown.py`, verified by repo search):

| Lines | Test | #11377 disposition |
|-------|------|-------------------|
| `127-132` | `test_parse_insights_strips_emphasis` | **Repoint** to `parse_financial_insights_contract` Key output (same plain-text guarantee, no `**`) |
| `135-152` | `test_extractors_strip_inline_emphasis` | **Repoint** to contract parser list sections (Risk/Opp/Rec bullets) |
| `426-437` | `test_parse_insights_empty_none_and_genuine_unavailable` | **Repoint** to contract parser empty-input handling |
| `489-498` | `test_mutation_parse_insights_passthrough_red` | **Replace** with §9.1 mutation on contract parser (no whole-blob Key) |
| `921-926` | `test_parse_insights_quoted_table_embedder_cure3` | **Repoint** to contract parser table-in-section |

**Other embedders (fence — must stay green; no assertion of legacy scrapers):**

| File:lines | Test | Touches |
|------------|------|---------|
| `tests/test_generate_insights_csrf.py:56-64` | `test_generate_insights_form_submits_with_csrf_enforced` | POST `/generate-insights` CSRF only |
| `tests/test_generate_insights_csrf.py:67-70` | `test_generate_insights_without_token_is_still_refused` | Same route |
| `tests/test_unit_2_3_ai_insights_statement.py:94-143` | `test_generate_insights_stores_statement_analysis_in_session` | Session `statement_analysis` + cash-flow via mocked generator (lines **94-143** at plan tree) |
| `tests/test_insights_read_the_whole_year.py:12-39` | `test_generate_insights_sends_every_transaction` | Full FY passed to `generate_insights` |
| `tests/test_wo_chairman_stage3.py:330-359` | `test_financial_insights_structured_totals_appear_once` | GET template totals (session injection) |
| `tests/test_wo11031_ai_insights_figures.py:29-61`, `:64-85`, `:88-109`, `:112-138`, `:141-163`, `:166-189`, `:192-213` | `test_insights_header_income_excludes_uncoded_bank_receipts`, `test_insights_bridge_specimen_r10k_ledger_r25k_money_in`, `test_statement_activity_labels_expense_gross_and_ledger_net`, `test_expense_refund_bank_bucket_label_does_not_claim_uncategorised`, `test_category_breakdown_uses_signed_net_on_income_not_abs`, `test_expenses_header_and_breakdown_net_payment_minus_refund`, `test_income_header_and_breakdown_still_net_receipts_minus_refunds` | `_prepare_transaction_summary` / prompt figures only — **no-touch** in #11377 unless prompt edited |
| `tests/test_wo11015_insights_raw_markdown.py:259-290` | `test_generate_insights_stores_display_safe_session` | End-to-end POST with fake generator (`MARKDOWN_NARRATIVE` mock, lines **259-290**) |
| `tests/test_no_fabricated_confidence.py:83-92` | `test_icountant_offers_nothing_rather_than_an_arbitrary_account` | iCountant `/api/icountant/…/insights` — out of #11377 Financial Insights POST scope |
| `tests/test_no_fabricated_confidence.py:95-102` | `test_icountant_never_emits_the_fabricated_half_confidence` | Same iCountant path — out of scope |
| `tests/test_no_fabricated_confidence.py:105-114` | `test_icountant_still_returns_a_genuine_category_match` | Same iCountant path — out of scope |
| `tests/test_fy_workspace_default.py:76-89` | `test_financial_insights_loads_transactions_from_default_fy` | FY wiring on GET/POST — **no-touch** scraper removal |
| `tests/test_icountant_insights_escaping.py:19-24`, `:27-30`, `:33-37` | `test_the_insight_text_is_not_assigned_to_innerhtml`, `test_the_error_branch_is_text_too`, `test_line_breaks_in_the_text_still_read` | iCountant — out of POST path |
| `tests/test_icountant_insights_never_spin_forever.py:45-47` | `test_the_insights_request_is_made_once_per_visit` | iCountant timeout — out of Financial Insights POST path |
| `tests/test_icountant_insights_never_spin_forever.py:50-54` | `test_a_slow_insights_request_gives_up_with_a_plain_message` | Same — out of scope |

---

## 9. Build-stage tests and mutations (cures blocker 8)

**Fixture:** Riverside-shaped `transaction_data`; mock Anthropic client for `stop_reason`; synthetic contract strings below.

### 9.1 Contract parser (split — not one grouped test)

| Test | Intent |
|------|--------|
| `test_wo11377_contract_parser_success_four_sections` | Happy path → four fields |
| `test_wo11377_contract_parser_prose_only_section` | Prose → single placeholder bullet (§3.2) |
| `test_wo11377_contract_parser_markdown_table_in_section` | Table with data rows → plain lines post-sanitize |
| `test_wo11377_contract_parser_table_header_separator_only_not_complete` | Header + separator only → §3.2 does not count toward complete |
| `test_wo11377_contract_parser_numbered_list_normalized` | `1.` → bullet bodies |
| `test_wo11377_contract_parser_malformed_missing_header` | `narrative_parse_warning` set; Key not blob |
| `test_wo11377_contract_parser_duplicate_header_first_wins` | §3.2 duplicate rule |
| `test_wo11377_contract_parser_empty_model_string` | §3.3 empty row |
| `test_wo11377_key_never_full_blob_or_other_section_bullets` | Key isolation |

### 9.2 Completeness and paths (split)

| Test | Intent |
|------|--------|
| `test_wo11377_completeness_normal_stop_parse_ok` | `narrative_complete True` only when parse OK |
| `test_wo11377_completeness_normal_stop_parse_partial` | Normal stop + bad parse → `False` + warning |
| `test_wo11377_completeness_max_tokens` | `stop_reason max_tokens` |
| `test_wo11377_completeness_narrative_apierror` | Fallback §4 |
| `test_wo11377_completeness_narrative_generic_exception_success_true` | §4 `ai_insights.py:208-211` |
| `test_wo11377_completeness_fallback_no_client` | `analysis_type basic` |
| `test_wo11377_completeness_fallback_empty_transactions` | `ai_insights.py:308-324` — no `statement_analysis` on Gen |
| `test_wo11377_completeness_fallback_success_false` | `ai_insights.py:368-396` |
| `test_wo11377_nlp_categorize_swallowed_error` | `nlp_utils.py:87-89` non-fatal |
| `test_wo11377_post_success_false_no_prior_session_still_unwritten` | `routes.py:1329-1332` — `'financial_advice' not in session` after failed POST |
| `test_wo11377_post_success_false_prior_prebuild_session_byte_unchanged` | `routes.py:1329-1332` — pre-build seeded dict unchanged on `success: False` |
| `test_wo11377_post_success_false_prior_postbuild_session_byte_unchanged` | `routes.py:1329-1332` — post-build seeded dict unchanged on `success: False` |
| `test_wo11377_api_outer_exception_500` | `routes.py:1850-1852` |
| `test_wo11377_old_session_missing_flags_unknown` | Legacy session: **badge key absent** + **narrative_complete absent** → `legacy_unknown` + `None` (§3.4.1 matrix row 1) |

### 9.3 Display, backfill, badge, embedders

| Test | Intent |
|------|--------|
| `test_wo11377_basic_fallback_display_key_summary` | Basic blob → Key summary not full text |
| `test_wo11377_insights_badge_precedence_mutually_exclusive` | §5.2.1 stored `insights_badge` first-match precedence (mutually exclusive with §4.1) |
| `test_wo11377_assemble_refusal_m_zero_pattern_based` | `refusal` + `M == 0` → `pattern_based` (not `ai_incomplete`) |
| `test_wo11377_assemble_refusal_m_ge_one_ai_incomplete` | `refusal` + `M >= 1` → `ai_incomplete` |
| `test_wo11377_assemble_end_turn_empty_raw_m_zero_pattern_based` | `end_turn` + `RAW.strip() == ''` + `M == 0` → `pattern_based` |
| `test_wo11377_assemble_end_turn_m_zero_nonempty_raw_ai_incomplete` | `end_turn` + incomplete parse + `M == 0` + non-empty `RAW` → `ai_incomplete` |
| `test_wo11377_generic_exception_requires_null_stop_reason` | Generic-exception: exact `RAW` **and** `narrative_stop_reason is None` → `pattern_based`; same `RAW` with `end_turn` → `ai_incomplete` |
| `test_wo11377_template_reads_stored_insights_badge_per_5_2` | Template maps stored badge; banners follow §3.4.1 (`N is not True` guard) |
| `test_wo11377_assemble_api_statement_analysis_always_merged_stmt` | API `insights.statement_analysis` = `merged_stmt` when Gen omitted |
| `test_wo11377_deterministic_backfill_no_duplicate_unusual_recurring` | §5.1 placeholders |
| `test_wo11377_deterministic_backfill_no_invented_figures` | Figures match statement only |
| `test_wo11377_contract_parser_same_line_heading_not_opened` | Contract parser must not reopen section on heading line (replaces scraper-only test) |
| `test_wo11377_figures_statement_R5471_10_R1533_33_R3937_77_six_lines` | Staging specimen numbers |
| `test_wo11377_tb_dr_cr_5471_10_unchanged_after_generate` | **Real** `load_trial_balance` (pattern `tests/test_wo11025_account_activity_dr_cr_cure.py`) |
| `test_wo11377_no_journal_mutation` | No new `Transaction` rows after Generate |
| `test_wo11377_sanitize_session_preserves_metadata_and_insights_badge` | Flags + `insights_badge` survive GET |
| `test_wo11377_api_metadata_pass_through` | API JSON |

**Biting mutations (must fail when reverted):**

1. Restore `insights_text[:200]` risk fallback (or equivalent).
2. Drop `narrative_complete` / `narrative_stop_reason` / `narrative_parse_warning` propagation.
3. Key Insights = full raw blob.
4. Backfill re-lists unusual/recurring or copies cash-flow suggestions.
5. Parse after whole-blob `plain_insights_text`.
6. Unknown `stop_reason` or partial parse → `narrative_complete True`.
7. Present partial parse with normal stop as fully usable (no banner).

### 9.4 GET `sanitize_financial_advice_for_display` matrix (§3.4.1 — **32** sanitize cases + **1** GET-default case)

**Count:** **32** pure `test_wo11377_sanitize_*` rows (cases **1–32** below — one test per row, no grouped “any” inputs) **plus** **1** GET-default integration row (case **33**) → **33** named tests total in this subsection.

Each test calls `sanitize_financial_advice_for_display` with the **input** session dict (plus minimal required section keys), asserts exact **output** `insights_badge` and `narrative_complete`, and banner visibility per §3.4.1 (`B_eff` + `N_eff is not True`).

| # | Test | Input `insights_badge` | Input `narrative_complete` | Output `insights_badge` | Output `narrative_complete` | Incomplete banner | Pattern banner |
|---|------|------------------------|----------------------------|-------------------------|-----------------------------|-------------------|----------------|
| 1 | `test_wo11377_sanitize_badge_key_absent_narrative_key_absent` | key absent | key absent | `legacy_unknown` | `None` | off | off |
| 2 | `test_wo11377_sanitize_badge_key_absent_narrative_none` | key absent | `None` | `legacy_unknown` | `None` | off | off |
| 3 | `test_wo11377_sanitize_badge_key_absent_narrative_true` | key absent | `True` | `legacy_unknown` | `True` | off | off |
| 4 | `test_wo11377_sanitize_badge_key_absent_narrative_false` | key absent | `False` | `legacy_unknown` | `False` | off | off |
| 5 | `test_wo11377_sanitize_badge_present_none_narrative_key_absent` | key present, value `None` | key absent | `legacy_unknown` | `None` | off | off |
| 6 | `test_wo11377_sanitize_badge_present_none_narrative_none` | key present, value `None` | `None` | `legacy_unknown` | `None` | off | off |
| 7 | `test_wo11377_sanitize_badge_present_none_narrative_true` | key present, value `None` | `True` | `legacy_unknown` | `True` | off | off |
| 8 | `test_wo11377_sanitize_badge_present_none_narrative_false` | key present, value `None` | `False` | `legacy_unknown` | `False` | off | off |
| 9 | `test_wo11377_sanitize_badge_ai_generated_narrative_true` | `ai_generated` | `True` | `ai_generated` | `True` | off | off |
| 10 | `test_wo11377_sanitize_badge_ai_generated_narrative_false` | `ai_generated` | `False` | `ai_generated` | `False` | off | off |
| 11 | `test_wo11377_sanitize_badge_ai_generated_narrative_key_absent` | `ai_generated` | key absent | `ai_generated` | `None` | off | off |
| 12 | `test_wo11377_sanitize_badge_ai_generated_narrative_none` | `ai_generated` | `None` | `ai_generated` | `None` | off | off |
| 13 | `test_wo11377_sanitize_badge_ai_incomplete_narrative_false` | `ai_incomplete` | `False` | `ai_incomplete` | `False` | **on** | off |
| 14 | `test_wo11377_sanitize_badge_ai_incomplete_narrative_true` | `ai_incomplete` | `True` | `ai_incomplete` | `True` | off | off |
| 15 | `test_wo11377_sanitize_badge_ai_incomplete_narrative_key_absent` | `ai_incomplete` | key absent | `ai_incomplete` | `None` | **on** | off |
| 16 | `test_wo11377_sanitize_badge_ai_incomplete_narrative_none` | `ai_incomplete` | `None` | `ai_incomplete` | `None` | **on** | off |
| 17 | `test_wo11377_sanitize_badge_pattern_based_narrative_false` | `pattern_based` | `False` | `pattern_based` | `False` | off | **on** |
| 18 | `test_wo11377_sanitize_badge_pattern_based_narrative_true` | `pattern_based` | `True` | `pattern_based` | `True` | off | off |
| 19 | `test_wo11377_sanitize_badge_pattern_based_narrative_key_absent` | `pattern_based` | key absent | `pattern_based` | `None` | off | **on** |
| 20 | `test_wo11377_sanitize_badge_pattern_based_narrative_none` | `pattern_based` | `None` | `pattern_based` | `None` | off | **on** |
| 21 | `test_wo11377_sanitize_badge_legacy_unknown_narrative_key_absent` | `legacy_unknown` | key absent | `legacy_unknown` | `None` | off | off |
| 22 | `test_wo11377_sanitize_badge_legacy_unknown_narrative_none` | `legacy_unknown` | `None` | `legacy_unknown` | `None` | off | off |
| 23 | `test_wo11377_sanitize_badge_legacy_unknown_narrative_true` | `legacy_unknown` | `True` | `legacy_unknown` | `True` | off | off |
| 24 | `test_wo11377_sanitize_badge_legacy_unknown_narrative_false` | `legacy_unknown` | `False` | `legacy_unknown` | `False` | off | off |
| 25 | `test_wo11377_sanitize_badge_unrecognised_str_narrative_key_absent` | `"bogus"` | key absent | `legacy_unknown` | `None` | off | off |
| 26 | `test_wo11377_sanitize_badge_unrecognised_str_narrative_none` | `"bogus"` | `None` | `legacy_unknown` | `None` | off | off |
| 27 | `test_wo11377_sanitize_badge_unrecognised_str_narrative_true` | `"bogus"` | `True` | `legacy_unknown` | `True` | off | off |
| 28 | `test_wo11377_sanitize_badge_unrecognised_str_narrative_false` | `"bogus"` | `False` | `legacy_unknown` | `False` | off | off |
| 29 | `test_wo11377_sanitize_badge_non_str_int_narrative_key_absent` | `42` (key present) | key absent | `legacy_unknown` | `None` | off | off |
| 30 | `test_wo11377_sanitize_badge_non_str_int_narrative_none` | `42` | `None` | `legacy_unknown` | `None` | off | off |
| 31 | `test_wo11377_sanitize_badge_non_str_int_narrative_true` | `42` | `True` | `legacy_unknown` | `True` | off | off |
| 32 | `test_wo11377_sanitize_badge_non_str_int_narrative_false` | `42` | `False` | `legacy_unknown` | `False` | off | off |
| 33 | `test_wo11377_get_default_session_no_banner` | (default `routes.py:1240-1252` — both keys absent) | key absent | `legacy_unknown` | `None` | off | off; bank card hidden |

*(Row 33 is the GET-default integration case; rows 1–32 are pure sanitize unit cases.)*

---

## 10. Decisions and process (cures blockers 1–2, 9)

### 10.1 Chairman decisions (work-order #851)

1. **Option / scoped frozen re-open / spend:** A (+§5) vs B vs C vs widened scope — **Chairman rules** before any build or frozen-file code (after Keith Gate 1 on this plan — §10.3).
2. **Placeholder wording (§5.1):** Accept default cross-link placeholders **or** direct non-duplicative bullets — Chairman only if he rejects defaults.
3. **`ai_insights.py` scoped re-open (exact file scope):**  
   - **In:** `FinancialInsightsGenerator.generate_insights` (`ai_insights.py:151-228`); `_prepare_transaction_summary` (`ai_insights.py:237-303`) — prompt/statement wiring only; **`_generate_fallback_insights` (`ai_insights.py:305-396`)** — set **`narrative_stop_reason` only** on **every** return dict (`null` when no narrative call), including `success: False` paths — **not** `narrative_complete` / `narrative_parse_warning`; narrative `messages.create` (`ai_insights.py:190-201`) — read `stop_reason`, structured prompt (system + user at `193-197`).  
   - **In-file out (unchanged by #11377):** `generate_transaction_insights` (`ai_insights.py:65-141`); class init / `ServiceStatus` / `_log_service_status`; chart/TB via `analyze_statement_transactions` only — **do not** edit `services/statement_insights.py`.  
   - **Re-freeze:** On merge to `develop`, CLAUDE.md scoped re-open record + `protected_assets.py --check` (policy freeze; file not in machine lock).
4. **Fresh AI generation spend:** Chairman **separate word** — only for Keith by-use staging retest (§10.3), not for plan approval.

### 10.1.2 Token / call ranges (Chairman — §6.2 only)

Present the full **§6.2** table: per-call narrative ceilings (today/Option A **300/500**, Option C bands), categorise **150**, narrative output sums, and **total max output with and without categorise** for Option A, Option C, and Option E rows. **Tokens and call counts only** — no price claims.

### 10.2 #11033 coordination

- Page session **drops** `category_suggestion`; generator and **API** still return it (`ai_insights.py:223-227`, `routes.py:1845-1848`).
- Build must not add a third categorisation strategy; if #11033 removes insights-path categorize, adjust §9 categorisation tests.

### 10.3 Implementation gates (authoritative — Keith Gate 1 cure #11)

| Order | Owner | Gate / action |
|-------|-------|----------------|
| 1 | **Keith** | **Gate 1 on this cured plan document** (plan-only; comment `7797692312` for cure #11) — **CI evidence (required):** GitHub Actions on the **plan branch tip under review**; jobs **`test`** and **`migrate-postgres`** each **`conclusion: success`** only when **completed** (never while `status: in_progress`); **pytest passed/failed counts** from the completed `test` job log when readable (same requirement at Ezra Gate 2) |
| 2 | Chairman | Rules option, §10.1.2 / §6.2 token/call ranges, scoped `ai_insights.py` re-open, placeholder copy (§5.1 defaults), spend posture — **before any product code** |
| 3 | Cursor / builder | **Implementation branch only:** at **implementation start**, `git fetch origin`. **Build base is fixed:** Keith launch **`develop` = `c15dbf09c9d97d4c7f810c39a4796ea6ab45e4ad`** (tree `bcdc9420decae364c240c6d81eb491e85ac3c8d0`). Branch `cursor/wo-11377-insights-build` from that **exact 40-char HEAD** — **the builder does not substitute a newer `origin/develop` tip**. If `develop` has advanced since Keith named this head, **stop** until Keith re-names the launch `develop` SHA and re-proofs; then branch from **that** Keith-named SHA only. Re-proof **all** plan line refs against `c15dbf09^{tree}` (or Keith’s replacement) before product commits. **`wo-11377-insights-truncation-plan`** stays **docs-only**; product commits on **`cursor/wo-11377-insights-build`**. **Cursor does not open a PR.** |
| 4 | **Keith** | **Gate 1 on the build** — implementation readiness vs this plan + required CI evidence (step 1) on **build branch tip** |
| 5 | Ezra | **Gate 2** — audit vs plan; **required CI** on **build branch tip** (jobs + pytest counts, same as step 1) |
| 6 | Keith | **Exact-head merge word** (40-char commit on the audited build branch tip) |
| 7 | **Ezra** | **Only after Keith Gate 1 on the build (step 4), Ezra Gate 2 (step 5), and Keith merge word (step 6):** open or update PR → **`develop` only**; merge after Keith merge word |
| 8 | Deploy | **Exact staging deployment** of the merged `develop` commit (record 40-char SHA + environment) |
| 9 | Keith | **By-use staging verification** on that deployed head; fresh Generate / API only if Chairman issued **separate spend word** (§10.1 item 4) |
| 10 | Promotion | **`develop` → `main` dual-key:** (a) **Ezra** written certification (Gate 2 + deployment id) **and** (b) **Keith** hands-on staging retest on the deployed head — **and** promotion only per **`CLAUDE.md:152-162`**: *“Promote `develop → main` (production) ONLY inside the low-usage window: 11:00 PM – 5:00 AM SAST”* after sufficient testing and boot-verify; *“A genuine live-incident hotfix (active data/security harm) may promote outside the window **only with Festus's explicit say-so on that specific fix.**”* |

**Explicitly not in this sequence:** product code before Chairman step 2; **any PR** on the plan doc before **Keith Gate 1 (step 1)** on that plan tip; **any PR** on the build before **Keith Gate 1 on the build (step 4)**; **Ezra** opening or updating a PR **before step 7** (i.e. before **both** Keith build Gate 1, Ezra Gate 2, **and** Keith merge word in step 6); Cursor opening any PR; treating plan Gate 1 as substituting for Ezra Gate 2; claiming CI green or quoting pytest totals while a job is **in progress** or without reading completed logs; fresh generation spend without Chairman word; **`develop` → `main` without both dual-key holders and the promotion window rule above.**

**Plan doc base:** code narrative proven against Keith-launch `develop` tree `bcdc9420` @ `c15dbf09`; plan branch adds **only** this markdown file relative to that code identity until `develop` advances (then re-proof per step 3).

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

## 14. Docs-cure submission note (Keith Gate 1 — comment `7799392042`)

| Item | In this file? |
|------|----------------|
| Plan file | `docs/wo-11377-insights-truncation-plan.md` (sole edit in cure #16 commit) |
| Branch `HEAD` / `HEAD^{tree}` after cure #16 | **Reported by builder in commit message / PR body — not self-recorded here** |
| Parent cure #15 tip (40) | `925509ac849b8d5e787b383ec9729c9b3361fb9e` / tree `d66633a9f43665a36bb23d92d22c0e0444ffa90b` |
| Parent cure #12 tip (40) | `2d5c686a79e9b98f451a87e08c5ad29ea0bfe4af` / tree `aa77974a3212039301a0ecdd5887df62e4aa2da4` |
| Parent cure #11 tip (40) | `04deeb747c5aab4464954213e49be8f7318dbdae` / tree `8c25718083ed467bbe9d333773e64e543e420008` |
| Parent cure #10 tip (40) | `ab2f7f0da2acc4a9665e71d027411655689f0cbb` / tree `b65f795e89bc5584ada1498db8ed03bbc2032acd` |
| Base `develop` at Keith launch (40) | `c15dbf09c9d97d4c7f810c39a4796ea6ab45e4ad` |
| `develop^{tree}` at Keith launch | `bcdc9420decae364c240c6d81eb491e85ac3c8d0` |
| `main` (40) | `5038c3cdb4f002d93151ca0d96a99797287b2ce6` |
| CI at parent cure #15 tip `925509ac` | Run `50002738186`: `migrate-postgres` **success**; `test` **success** (Keith first-hand; pytest counts not claimed) |
| CI at parent cure #14 tip `d86049a1` | Run `50000849799`: `migrate-postgres` **success**; `test` **success** (Keith first-hand; pytest counts not claimed) |
| CI at parent cure #13 tip `29ea6d06` | Run `49999535013`: `migrate-postgres` **success**; `test` **success** (Keith first-hand; pytest counts not claimed) |
| CI at parent cure #12 tip `2d5c686a` | Run `49996281349`: `migrate-postgres` **success**; `test` **success** (Keith first-hand; pytest counts not claimed) |
| Recommendation | Option **A** + §5.1 placeholders + §5.2 stored `insights_badge`; caps **Chairman-only** §6.2 / §10.1.2 |

### Blocker cure index (Keith #851 comment `7799392042` — cure #16)

| # | Blocker (Keith cure #15) | Cure location |
|---|---------|----------------|
| 1 | Generic **Fallback empty / non-list (`308-324`)** inventory row falsely claimed direct `_generate_fallback_insights` entry via unreachable categorize `168-171` and fallback except `380-396` “re-entry” — neither reaches `308-324` (`380-396` is `success: False` only) | **§4.1.2** — restore accepted generic `308-324` row/outcome (cure #14 substance + mutual-exclusion note vs three narrative `APIError` rows); **no** invented direct-entry examples |

### Blocker cure index (Keith #851 comment `7798866172` — cure #15, accepted except generic row corrected in cure #16)

| # | Blocker (Keith cure #14) | Cure location |
|---|---------|----------------|
| 1 | §4.1.2 **Narrative `anthropic.APIError`** split not mutually exclusive: **empty / non-list** row vs **non-empty** row both match a non-empty non-`list` (e.g. `tuple`) → `308-324`; KeyError cross-ref wrongly tied `308-324` to empty-only and inferred non-empty **`list`** from truthy `latest_transaction` | **§4.1.2** — **three** mutually exclusive narrative APIError rows: **empty `list`** → `308-324`; **non-empty `list`** → happy/except; **not a `list`** → `308-324`; KeyError cross-ref scoped to **`list[dict]` callers** with non-`list` mapped to the third row; generic **Fallback empty / non-list (`308-324`)** row (wording restored cure #16) |
| 2 | Cure #14 index row 1 wording still says **empty / non-list** (accepted substance preserved; scope label wrong) | **§14** cure #14 index retained as history; cure #15 supersedes the APIError **list** split wording only |

### Blocker cure index (Keith #851 comment `7798548984` — cure #14, accepted except scope labels superseded by cure #15 row 1)

| # | Blocker (Keith cure #13) | Cure location |
|---|---------|----------------|
| 1 | General §4.1.2 **Narrative `anthropic.APIError`** row wrongly implied **only** fallback happy/except (KeyError cross-ref shape) and omitted **empty-list** `308-324` after APIError on real FY-with-no-rows callers | **§4.1.2** — split inventory rows for narrative APIError (empty **`list`**, non-empty **`list`**, non-`list` per cure #15); KeyError cross-ref **happy/except** on non-empty **`list`** only |
| 2 | Fallback-except specimen claimed non-latest **non-numeric** `amount` at `331`; **`float(t['amount'])` at `_prepare_transaction_summary` `265` runs for every row first** | **§4.1.2** KeyError narrative cross-ref — reachable specimen is non-latest **numeric-string** `amount` → `TypeError` at fallback `331`; non-numeric fails at `265`; **outcome rows unchanged** |

### Blocker cure index (Keith #851 comment `7798354594` — cure #13, accepted)

| # | Blocker (Keith cure #12) | Cure location |
|---|---------|----------------|
| 1 | KeyError cross-ref fixed APIError exit to fallback happy only; omit fallback-except outcome and unreachable `308-324` / `368-378` after KeyError | **§4.1.2** — inventory **Narrative `anthropic.APIError`** row documents **both** fallback happy and except outcomes; **KeyError narrative cross-ref** adds **two** APIError rows with every column; preamble states why empty/non-list and invalid-format are unreachable after categorize KeyError |
| 2 | §3.4.2 GET-after-failed-POST row malformed (two cells, “e.g.”); pre-build `narrative_stop_reason` / `narrative_parse_warning` wrongly “unchanged — absent if never stored” | **§3.4.2** — GET display table **five columns**; **three** explicit failed-POST GET rows (no-session / pre-build / post-build); stored **pre-build** row **`absent`** for stop + parse keys |

**Prior cures (still accepted, unchanged in substance):** cure #15 three mutually exclusive narrative `APIError` rows + KeyError **`list[dict]`** scope; cure #13 APIError happy/except + KeyError cross-ref columns; cure #12 §3.4.2 stored vs GET split + KeyError cross-ref scaffold; cure #11 page `success: False` session + §4.1 parity; cure #10 API `success: False` vs `narrative_stop_reason`; cure #9–#10 matrix/§9.4 **32+1**; §4.1/§4.1.2 split; §5.2.1 parenthesisation; exhaustive `legacy_unknown`; Option E/C §6.2; §8.3 ranges; §10.3 `c15dbf09` build base; figures R5,471.10 / R1,533.33 / R3,937.77 / 6; TB Dr=Cr=R5,471.10.

**CI scope (honest):** Parent cure #15 tip **`925509ac`** — Keith reported GitHub Actions run **`50002738186`** (completed): **`test`** and **`migrate-postgres`** `conclusion: success`; **pytest counts not read** — **no count claim**. **This cure #16 commit:** CI **not claimed** until pushed and a completed run is read. **Local pytest/migrate is not CI.** Analee CI fence = **`test`** + **`migrate-postgres`** jobs only.

**Residual risks:** Metered token totals unproved without Chairman-authorized staging Generate; structured prompt quality at **300** output tokens remains `?` until by-use retest.

**Status:** **READY** for Keith Gate 1 re-review (plan-only cure #16; no implementation).