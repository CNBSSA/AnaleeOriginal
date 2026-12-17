# Work #11377 — Financial Insights truncation / section fragmentation (Stage 0 plan)

**Funnel:** CNBSSA/work-orders #851  
**Authority:** Chairman, 16 Dec 2026 — *plan first, recommended*; Keith launch terms — **no higher AI spend and no frozen-file code until the Chairman rules on this cured plan.**  
**Stage:** PLAN ONLY (docs cure on Gate 1 **NOT A PASS** — no product code in this commit).

## Launch verification (re-proved, narrow docs cure #2, 17 Dec 2026)

| Check | Expected (Keith Gate 1 comment 7795059530) | Actual (this cure) |
|-------|------------------------------------------|-------------------|
| Repository | `CNBSSA/AnaleeOriginal` | Same |
| Branch | `wo-11377-insights-truncation-plan` | Same |
| Gated branch tip before this commit (40) | `1885323f30caa82a3ad78c0b058871c696286848` | Parent of this docs commit |
| Prior plan parent / code base (40) | `dc6a851f6c97c5da63c7866b6cd1d59a62b30cb2` | Parent of `1885323f` |
| Prior plan tree (40) | `fded938a70fcd31d6ceb8903db32643554252d29` | `1885323f^{tree}` match |
| Merged `develop` (40) | `c15dbf09c9d97d4c7f810c39a4796ea6ab45e4ad` | `origin/develop` match |
| `develop^{tree}` (40) | `bcdc9420decae364c240c6d81eb491e85ac3c8d0` | `origin/develop^{tree}` match |
| Code identity | Plan narrative targets merged `develop` code tree | **Identical** — material movement **none**; proceed |
| `main` (40) | `5038c3cdb4f002d93151ca0d96a99797287b2ce6` | Unchanged (not rechecked) |
| Diff vs `develop` | Docs only | **Only** `docs/wo-11377-insights-truncation-plan.md` |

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
- **Conditional paid call:** `categorize_transaction(latest_transaction['description'])` (`ai_insights.py:167`) uses **bracket access** (not `.get`) — missing `description` raises `KeyError` into the outer handler; build should use `.get('description', '')` when touching this line. See §6 for `nlp_utils` swallow behaviour. Same pattern as held **#11033**; coordinate, do not absorb.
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
| `key_insights` | **Key Insights** | **Only** body under this header until the next recognised section header — **never** the full model blob, **never** Risk/Opp/Rec bullets, **never** unmatched preamble/postamble. **New sessions:** always `str` (joined plain lines). **Legacy sessions:** existing `list` of dicts branch in `financial_insights.html:115-149` unchanged. |
| `risk_factors` | **Risk Factors** | `list[str]` — bullet bodies only under this header. |
| `optimization_opportunities` | **Optimization Opportunities** | `list[str]` under this header only. |
| `strategic_recommendations` | **Strategic Recommendations** | `list[str]` under this header only. |

**Bullet rule for parser:** lines starting with `-`, `•`, `*`, or `·` after a header; numbered lists (`1.` / `1)`) normalised to bullet bodies before sanitize.

**Prose-only section (single rule — no §3.2 vs §3.3 split):** non-empty prose with no bullets under a recognised header → store **one** `list[str]` item: *"No structured points were returned for this section."* (then optional §5 deterministic fill if flags allow). Do **not** stuff prose into Key Insights.

**Duplicate / out-of-order headers:** first occurrence wins; content before the first recognised header is discarded (not appended to Key). A repeated header starts a fresh section body (later duplicate bodies replace earlier only if non-empty — prefer **first** non-empty block per title to avoid flip-flop).

**Basic fallback blob** (`analysis_type: basic`, `ai_insights.py:339-347`): not markdown-contract-shaped. Parser treats it as **unstructured**: Key gets a **short** deterministic summary string from `statement_analysis` totals/trend (§5); three list sections get §5 placeholders only — **do not** run legacy keyword scrapers on the basic blob.

**Generic-exception placeholder string** (`ai_insights.py:211`, narrative path): same as malformed — `narrative_complete: False`; parser yields placeholders + §5 where allowed; Key shows incompleteness banner, not “fully usable AI narrative”.

**Prompt contract location (frozen re-open):** user message template at `ai_insights.py:197` and system string at `ai_insights.py:193-196` (replace with §3 header/bullet contract under Option A). Fallback string assembly at `ai_insights.py:339-347` is **out of prompt contract** but **in** scoped re-open for flags (§10).

**Prompt rule (Option A):** Model must emit exactly those four display titles as headers (ATX `##` or plain line), **in order**, each followed by one-or-more `- ` bullets; no prose-only sections.

### 3.3 Malformed / degradation (no invented figures)

| Input shape | Parser behaviour |
|-------------|------------------|
| Missing header / wrong order | Best-effort split by recognised titles; preamble/postamble/trailing unmatched text **discarded** — **not** dumped into Key |
| Prose-only section | One list item: *"No structured points were returned for this section."* (§3.2) |
| Markdown table in section | Per-field `plain_insights_text` after extract (#11015 table rows → plain lines) |
| Numbered list | Normalised to bullet bodies, then sanitize |
| Empty section after parse | §5 placeholder or honest empty `[]` + optional deterministic fill |
| Entire model string empty | Key: *"No insights available."*; lists `[]`; `narrative_complete` per §4 |
| Normal `stop_reason` but parse incomplete | `narrative_complete: True` **only** if `stop_reason` is normal **and** all four sections parsed with at least one bullet or allowed placeholder; else `narrative_parse_warning` + incomplete UX (§4) — **must not** present as fully usable |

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

- `narrative_complete: bool | None` — `None` = legacy session (unknown); `False` = truncated, refusal, error, fallback, parse-failure, or `max_tokens`; `True` = normal model stop **and** contract parse satisfied (§3.3 last row).
- `narrative_stop_reason: str | None` — raw Anthropic `stop_reason` when narrative `messages.create` ran; `null` when no narrative call.
- `narrative_parse_warning: str | None` — short machine-oriented hint when parse partial (e.g. `missing_header:Optimization Opportunities`); `null` when clean parse.

**Does not store** `category_suggestion` in page session (generator returns it but `routes.generate_insights` drops it) — #11033 coordination in §10.

**GET default** (`routes.py:1240-1252`): empty lists, `statement_analysis: None`, empty cash-flow dict — bank card hidden until Generate (`financial_insights.html:28`).

**API** (`routes.py:1806-1852`, `/api/generate-insights`): returns generator dict under `insights` (includes `category_suggestion`, raw `insights` string, `statement_analysis`); `sanitize_generate_insights_api_payload` (`utils/insights_display.py:260-274`) strips markdown on narrative strings only. **Build:** copy all three metadata keys on every generator return path; sanitizer **pass-through** without stripping.

**Old sessions:** missing new keys → treat completeness as **unknown** (no “all good” banner; show incomplete banner only when `narrative_complete is False`).

---

## 4. Completeness metadata (cures blocker 4)

**Rule:** JSON `"complete": true` from a schema (Option B) is **not** a substitute for server-side `narrative_complete` derived from `stop_reason` **and** parse outcome. Every generator return and every route outcome must set or omit flags consistently.

| Path | `success` (today) | `narrative_complete` | `narrative_stop_reason` | `narrative_parse_warning` | Page / API behaviour |
|------|-------------------|----------------------|-------------------------|---------------------------|----------------------|
| Narrative OK, normal stop, parse OK | `True` | `True` | e.g. `end_turn` | `null` | Full UI; AI badge rules §5.2 |
| Narrative OK, normal stop, parse partial | `True` | **`False`** | normal | set | Incomplete banner; §5 placeholders; **not** “fully usable” |
| `stop_reason == max_tokens` | `True` | `False` | `max_tokens` | optional | Incomplete banner even if parser extracted partial sections |
| Other stops / null `stop_reason` | `True` | `False` | as returned | set if parse attempted | Never “complete” |
| `not self.client` → fallback (`ai_insights.py:155-158`) | `True` | `False` | `null` | `null` | `analysis_type: basic`; §5 Key summary |
| Categorize `APIError` / `RateLimitError` in **generator** (`ai_insights.py:168-171`) | `True` (fallback) | `False` | `null` | `null` | No narrative call |
| `categorize_transaction` API/generic failure **inside nlp_utils** (`nlp_utils.py:87-89`) — returns `other, 0.1, Service error:…` **without raising** | `True` (narrative continues) | From narrative + parse only | — | — | **Build test:** no false `True` on skipped narrative; categorisation degradation is **non-fatal** |
| Categorize generic `Exception` in generator (`ai_insights.py:172-175`) | `True` | From narrative | — | — | Continues with `Categorization unavailable` |
| Narrative `anthropic.APIError` → fallback (`ai_insights.py:204-207`) | `True` (fallback) | `False` | `null` | `null` |
| Narrative generic `Exception` (`ai_insights.py:208-211`) | **`True`** | **`False`** | `null` | `null` | Placeholder string; flash still “success” today — **build:** incomplete banner |
| Critical outer `Exception` (`ai_insights.py:230-235`) | `True` (fallback) | `False` | `null` | `null` |
| `_generate_fallback_insights` happy path (`ai_insights.py:352-367`) | `True` | `False` | `null` | `null` | `analysis_type: basic` |
| `_generate_fallback_insights` invalid format (`ai_insights.py:368-378`) | **`False`** | `False` | `null` | `null` | **Page:** `insights.get('success')` false → flash error, **no session update** (`routes.py:1329-1330`) — flags never reach session |
| `_generate_fallback_insights` except (`ai_insights.py:380-396`) | **`False`** | `False` | `null` | `null` | Same page flash; API still returns generator dict with `success: False` inside `insights` unless route maps it |
| `routes.generate_insights` outer `except` (`routes.py:1334-1337`) | — | — | — | — | Flash error; session unchanged |
| `routes.generate_insights_api` outer `except` (`routes.py:1850-1852`) | — | — | — | — | **HTTP 500** JSON `{error: …}`; no structured completion flags |
| `routes.generate_insights_api` unconfigured company (`routes.py:1814-1816`) | — | — | — | — | **HTTP 400** JSON |

**Propagation:** when `insights.get('success')` on page POST, copy all three metadata keys into `financial_advice` (`routes.py:1317-1327`). `sanitize_financial_advice_for_display` (`utils/insights_display.py:207-233`) must **preserve** them explicitly. On `success: False`, do not write partial `financial_advice` (today: flash only).

**Out of recommended scope unless Chairman widens:** same flags on `generate_transaction_insights` (`ai_insights.py:65-141`) and iCountant JSON (`routes.py:1636-1711`) — impact rows §8 document no-touch / future.

---

## 5. Deterministic backfill / placeholders (cures blocker 6)

`cash_flow_analysis_from_statement` (`statement_insights.py:252-303`) provides trend text, one `key_drivers` line, and `improvement_suggestions` (generic monitoring lines tied to unusual/recurring **by reference**, not re-listing them). **`unusual_amounts`, `recurring_payments`, `top_spending`** already render under **Bank statement analysis** (`financial_insights.html:49-91`).

**Gate:** deterministic backfill runs only when `narrative_complete is False` **or** `analysis_type == 'basic'` **and** the parser left the section empty or placeholder-only. Never backfill when AI parse produced real bullets for that section.

### 5.1 Per-section mapping (recommended — non-duplicative)

| Empty AI list section | Fill rule | Rationale |
|-----------------------|-----------|-----------|
| **Risk Factors** | If `cash_flow_trend == 'declining'`: one bullet quoting trend text from `statement_analysis` (factual). Else **one** placeholder: *"See unusual amounts under Bank statement analysis above; no additional risks were generated."* | **Do not** re-list `unusual_amounts[]` (already on page). |
| **Optimization Opportunities** | **One** placeholder only: *"See recurring payments and top spending under Bank statement analysis above."* | **Do not** emit “review concentration in {label}” advice bullets — that is interpretive, and top spend is already visible. |
| **Strategic Recommendations** | **One** placeholder: *"No separate strategic recommendations; use Cash Flow Analysis and Bank statement analysis above."* | **Do not** copy `improvement_suggestions` — same strings already appear under **Cash Flow Analysis** (`financial_insights.html:206+`). |
| **Key Insights** (empty / basic path) | Single `str`: period net + line count from `statement_analysis.totals` and trend label when present — e.g. *"Net R3,937.77 across 6 statement lines; trend stable."* (figures from real data only) | Never paste full basic AI blob or other sections’ bullets. |

**Chairman choice (only if he rejects placeholders):** allow **one** cross-link bullet per section with different wording — default above is honest non-duplication.

### 5.2 Badge and copy (resolved for build)

| Condition | Key Insights badge (`financial_insights.html:108-109`) | Other AI sections |
|-----------|--------------------------------------------------------|-------------------|
| `analysis_type == 'ai_powered'` **and** `narrative_complete is True` | Show **AI-generated** (unchanged) | No badge today — leave headings only |
| `analysis_type == 'basic'` **or** `narrative_complete is False` **or** deterministic Key summary | Show **Pattern-based summary** (replace badge text; same element — not a new menu) | No AI-generated implication |
| Deterministic list placeholders in §5.1 | — | Optional muted suffix on first bullet: *(from your statement patterns)* — **not** “AI-generated” |

Subtitles under Bank / Cash Flow cards stay as today (#11015 contract).

---

## 6. Cost and call accounting (cures blocker 5)

### 6.1 Paid model calls — Financial Insights page POST (`routes.generate_insights`)

| # | Call | Trigger (merged tree) | Output cap (tokens) |
|---|------|------------------------|---------------------|
| 0–1 | `nlp_utils.categorize_transaction` | `ai_insights.py:165-167` when `self.client`, `latest_transaction`, and non-empty description (after build: `.get('description')`) | **150** fixed (`nlp_utils.py:70`) |
| 1 | `FinancialInsightsGenerator.generate_insights` narrative `messages.create` | `ai_insights.py:190-198` after categorisation path | **300** prod / **500** dev |

**Total paid calls per page Generate:** **1 or 2** (always 1 narrative; +0 or +1 categorisation). Same for `/api/generate-insights` (`routes.py:1841`) — no extra route-level narrative.

**Not paid:** `analyze_statement_transactions` runs **3×** on page path (`routes.py:1305`, `ai_insights.py:154`, `ai_insights.py:242-243`) and **+1×** inside fallback text build (`ai_insights.py:337-338`) when fallback runs — CPU only.

### 6.2 Option E (rejected default)

Four **additional** narrative calls (one per section) ⇒ **5 narrative + (0–1) categorisation = 5–6 paid calls** per click — **not** “automatically 5×” of today’s single narrative **output** budget; it multiplies **call count** and input duplication. Rejected unless Chairman explicitly approves spend.

### 6.3 Output / input token posture (Chairman — no invented price)

| Item | Today | Option A (default) | Option C (if Chairman raises cap) |
|------|-------|-------------------|-----------------------------------|
| Narrative `max_tokens` | 300 prod / 500 dev | Unchanged unless C | **550–750** prod, **700–900** dev (`generate_insights` only) |
| Categorise `max_tokens` | 150 | 150 | 150 |
| Typical narrative **output** need (4 sections × ~2 short bullets) | Often exceeds 300 | Completeness flags essential | Margin for truncation |

Structured prompt **increases input** (four headers + rules); passing `statement_analysis` into `_prepare_transaction_summary` could **dedupe** the third `analyze_statement_transactions` — optional hygiene, **out of default scope** unless build audit approves.

---

## 7. Fix options (fix-only; nothing removed)

All options keep Generate, all headings, and bank/cash deterministic cards.

### Option A — Contract + honesty + parser (recommended first spend posture)

Structured prompt (§3), `stop_reason` → `narrative_complete`, replace scrapers with header parser, remove `[:200]`, per §4–5.

**Freeze:** `ai_insights.py` — scoped re-open §10.1.4. **`routes.py`**, **`utils/insights_display.py`**, **`templates/financial_insights.html`** — non-frozen.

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

Primary regression file: `tests/test_wo11377_insights_truncation.py` (new). **Do not modify** #11015 tests; run full suite + `migrate-postgres` as CI fence.

### 8.1 In-scope touch sites (each row → own test)

| # | File:line | Role | #11377 test |
|---|-----------|------|-------------|
| 1 | `routes.py:1265-1332` | POST `generate_insights` | `test_wo11377_post_session_when_generator_success` |
| 2 | `routes.py:1329-1330` | `success: False` → flash only | `test_wo11377_post_success_false_no_session_write` |
| 3 | `routes.py:1334-1337` | POST outer exception | `test_wo11377_post_outer_exception_flash_no_session` |
| 4 | `routes.py:1238-1258` | GET + sanitize | `test_wo11377_get_incomplete_banner_when_flag_false` |
| 5 | `routes.py:1240-1252` | GET default session | `test_wo11377_get_default_statement_analysis_none` |
| 6 | `routes.py:1318` | `_parse_insights` legacy | `test_wo11377_parse_insights_replaced_by_contract_parser` |
| 7 | `routes.py:1351-1376` | `_extract_risk_factors` | `test_wo11377_legacy_risk_same_line_cancel_documented` |
| 8 | `routes.py:1372-1373` | `[:200]` fallback | `test_wo11377_legacy_risk_no_first_200_fallback` |
| 9 | `routes.py:1378-1399` | `_extract_opportunities` | `test_wo11377_legacy_opportunities_prose_only_empty` |
| 10 | `routes.py:1401-1422` | `_extract_recommendations` | `test_wo11377_legacy_recommendations_keyword_bullets_only` |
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
| 25 | `utils/insights_display.py:207-233` | Session sanitize | `test_wo11377_sanitize_session_preserves_metadata` |
| 26 | `utils/insights_display.py:260-274` | API sanitize | `test_wo11377_sanitize_api_preserves_metadata` |
| 27 | `templates/financial_insights.html:28-96` | Bank card | `test_wo11377_template_bank_lists_unchanged` |
| 28 | `templates/financial_insights.html:105-204` | AI sections + badge | `test_wo11377_template_badge_pattern_based_when_incomplete` |
| 29 | Parser helper (new or `routes`) | Contract parse | §9.1 `test_wo11377_contract_parser_*` |

### 8.2 Out of recommended build (ungrouped)

| File:line | Disposition | #11377 test |
|-----------|-------------|-------------|
| `ai_insights.py:65-141` | No change | `test_wo11377_generate_transaction_insights_out_of_scope_unchanged` |
| `routes.py:1636-1711` | No change | `test_wo11377_icountant_api_out_of_scope_unchanged` |
| `templates/icountant.html:72` | No change | `test_wo11377_icountant_template_safe_documented` |
| `predictive_analysis.py:156` | No touch | `test_wo11377_predictive_embedder_no_touch` |
| `anomaly_detection.py:181` | No touch | `test_wo11377_anomaly_embedder_no_touch` |
| `icountant.py:25` | No touch | `test_wo11377_icountant_module_no_touch` |
| `errors/routes.py:23` | No touch | `test_wo11377_errors_dashboard_no_touch` |
| `maintenance_monitor.py:25` | No touch | `test_wo11377_maintenance_monitor_no_touch` |
| `chat/routes.py:16` | Unused import | `test_wo11377_chat_import_unused_no_touch` |
| `ai_utils.py:508` | No callers | `test_wo11377_ai_utils_advice_unwired` |

### 8.3 Existing test embedders (run unchanged)

| Test file | Representative test | Action |
|-----------|----------------------|--------|
| `tests/test_wo11015_insights_raw_markdown.py` | `test_extractors_strip_inline_emphasis` | Fence only |
| `tests/test_generate_insights_csrf.py:56-67` | CSRF tests | Fence only |
| `tests/test_unit_2_3_ai_insights_statement.py:94+` | Session `statement_analysis` | Fence only |
| `tests/test_insights_read_the_whole_year.py:12+` | Whole FY to generator | Fence only |
| `tests/test_fy_workspace_default.py` | FY GET scope | Fence only |
| `tests/test_wo_chairman_stage3.py:343+` | `test_financial_insights_structured_totals_appear_once` | Fence only |
| `tests/test_wo11031_ai_insights_figures.py` | Prompt figures | Fence only |
| `tests/test_icountant_insights_escaping.py:21-23` | `textContent` | Fence only |
| `tests/test_icountant_insights_never_spin_forever.py:40+` | Single fetch | Fence only |
| `tests/test_no_fabricated_confidence.py:76+` | iCountant API | Fence only |

---

## 9. Build-stage tests and mutations (cures blocker 8)

**Fixture:** Riverside-shaped `transaction_data`; mock Anthropic client for `stop_reason`; synthetic contract strings below.

### 9.1 Contract parser (split — not one grouped test)

| Test | Intent |
|------|--------|
| `test_wo11377_contract_parser_success_four_sections` | Happy path → four fields |
| `test_wo11377_contract_parser_prose_only_section` | Prose → single placeholder bullet (§3.2) |
| `test_wo11377_contract_parser_markdown_table_in_section` | Table → plain lines post-sanitize |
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
| `test_wo11377_completeness_fallback_success_false` | `ai_insights.py:368-396` |
| `test_wo11377_nlp_categorize_swallowed_error` | `nlp_utils.py:87-89` non-fatal |
| `test_wo11377_post_success_false_no_session` | `routes.py:1329-1330` |
| `test_wo11377_api_outer_exception_500` | `routes.py:1850-1852` |
| `test_wo11377_old_session_missing_flags_unknown` | Legacy session safe |

### 9.3 Display, backfill, badge, embedders

| Test | Intent |
|------|--------|
| `test_wo11377_basic_fallback_display_key_summary` | Basic blob → Key summary not full text |
| `test_wo11377_badge_pattern_based_when_incomplete` | §5.2 |
| `test_wo11377_deterministic_backfill_no_duplicate_unusual_recurring` | §5.1 placeholders |
| `test_wo11377_deterministic_backfill_no_invented_figures` | Figures match statement only |
| `test_wo11377_legacy_same_line_heading_cancellation` | Pre-parser scraper behaviour documented |
| `test_wo11377_figures_statement_R5471_10_R1533_33_R3937_77_six_lines` | Staging specimen numbers |
| `test_wo11377_tb_dr_cr_5471_10_unchanged_after_generate` | **Real** `load_trial_balance` (pattern `tests/test_wo11025_account_activity_dr_cr_cure.py`) |
| `test_wo11377_no_journal_mutation` | No new `Transaction` rows after Generate |
| `test_wo11377_sanitize_session_preserves_metadata` | Flags survive GET |
| `test_wo11377_api_metadata_pass_through` | API JSON |

**Biting mutations (must fail when reverted):**

1. Restore `insights_text[:200]` risk fallback (or equivalent).
2. Drop `narrative_complete` / `narrative_stop_reason` / `narrative_parse_warning` propagation.
3. Key Insights = full raw blob.
4. Backfill re-lists unusual/recurring or copies cash-flow suggestions.
5. Parse after whole-blob `plain_insights_text`.
6. Unknown `stop_reason` or partial parse → `narrative_complete True`.
7. Present partial parse with normal stop as fully usable (no banner).

---

## 10. Decisions and process (cures blockers 1–2, 9)

### 10.1 Chairman decisions (work-order #851)

1. **Option / scoped frozen re-open / spend:** A (+§5) vs B vs C (§6.3) vs widened scope — **Chairman rules** before any build or frozen-file code.
2. **Cap value:** If C: pick within **550–750** prod or stay **300/500**.
3. **Placeholder wording (§5.1):** Accept default cross-link placeholders **or** direct non-duplicative bullets — Chairman only if he rejects defaults.
4. **`ai_insights.py` scoped re-open (exact file scope):**  
   - **In:** `FinancialInsightsGenerator.generate_insights` (`ai_insights.py:151-228`); `_prepare_transaction_summary` (`ai_insights.py:237-303`) — prompt/statement wiring only; **`_generate_fallback_insights` (`ai_insights.py:305-396`)** — set `narrative_complete`, `narrative_stop_reason`, `narrative_parse_warning` on **every** return dict (including `success: False` paths); narrative `messages.create` block (`ai_insights.py:190-201`) — read `stop_reason`, structured prompt contract (system + user strings at `ai_insights.py:193-197`).  
   - **In-file out (unchanged by #11377):** `generate_transaction_insights` (`ai_insights.py:65-141`); class init / `ServiceStatus` / `_log_service_status`; chart/TB imports are call-only via `analyze_statement_transactions` — **do not** edit `services/statement_insights.py` for this work order.  
   - **Re-freeze:** On merge to `develop`, CLAUDE.md scoped re-open record + `protected_assets.py --check` (policy freeze; file not in machine lock).
5. **Fresh AI generation spend:** Chairman **separate word** — only for Keith by-use staging retest (§10.3), not for plan approval.

### 10.2 #11033 coordination

- Page session **drops** `category_suggestion`; generator and **API** still return it (`ai_insights.py:223-227`, `routes.py:1845-1848`).
- Build must not add a third categorisation strategy; if #11033 removes insights-path categorize, adjust §9 categorisation tests.

### 10.3 Implementation gates (authoritative — Keith Gate 1 cure)

| Order | Owner | Gate / action |
|-------|-------|----------------|
| 1 | Chairman | Rules option, token cap (if any), scoped `ai_insights.py` re-open, and spend posture |
| 2 | Cursor | Build on branch off **`develop`**; PR → **`develop` only** |
| 3 | **Keith** | **Gate 1** on build plan + implementation readiness (this document after cure) |
| 4 | Ezra | **Gate 2** — audit; CI jobs **`test`** + **`migrate-postgres`** green |
| 5 | Keith | **Exact-head merge word** (40-char commit on PR branch) |
| 6 | Ezra | Merge to `develop` |
| 7 | Deploy | **Exact staging deployment** of merged `develop` head (record commit + environment) |
| 8 | **Keith** | **By-use staging verification** — UI walkthrough; **fresh Generate / API calls only if Chairman issued separate spend word** for that retest |
| 9 | Promotion | **`develop` → `main` dual-key only:** Ezra **written certification** (Gate 2 evidence + deployment id) **and** Keith **hands-on staging retest** on the deployed head — inside overnight window per CLAUDE.md; **not** Chairman-alone promotion |

**Explicitly not in this sequence:** fresh generation **after** `main` promotion; Festus/Festie corp Stage 1/2 audits **replace** Keith/Ezra gates for this funnel unless Chairman re-attaches them to Work #11377.

**Plan doc base:** code narrative proven against `develop` tree `bcdc9420` @ `c15dbf09`; branch carries docs-only commits atop gated parent `dc6a851f6c97c5da63c7866b6cd1d59a62b30cb2` (external reports cite current branch `HEAD` after each push).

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

## 14. Docs-cure report (Keith Gate 1 resubmission — comment 7795059530)

| Item | Value |
|------|--------|
| Plan file | `docs/wo-11377-insights-truncation-plan.md` (sole edit) |
| Base `develop` (40) | `c15dbf09c9d97d4c7f810c39a4796ea6ab45e4ad` |
| `develop^{tree}` (40) | `bcdc9420decae364c240c6d81eb491e85ac3c8d0` |
| Gated code parent on branch (40) | `dc6a851f6c97c5da63c7866b6cd1d59a62b30cb2` |
| Prior branch tip before this cure (40) | `1885323f30caa82a3ad78c0b058871c696286848` |
| Branch `HEAD^{tree}` after push | Reported externally at push time |
| One-file diff vs `develop` | This markdown only |
| CI | **`test` + `migrate-postgres` not run, not claimed** |
| Recommendation | Option **A** + §5.1 placeholders + §5.2 badges; cap **Chairman-only** §6.3 |

### Blocker cure index (Keith #851 comment 7795059530)

| # | Blocker | Cure location |
|---|---------|----------------|
| 1 | §10.3 process wrong | §10.3 — Keith Gate 1 on build; staging deploy + Keith by-use; dual-key promotion; generation only on Chairman spend word; stale HEAD wording fixed |
| 2 | Frozen scope omits fallback | §10.1.4 — `_generate_fallback_insights` in; in-file out-list only; prompt at `ai_insights.py:193-197` |
| 3 | Contract contradictions | §3.2–3.4 — single prose rule; `narrative_parse_warning`; Key `str`; basic/exception paths; duplicate headers |
| 4 | Completeness paths incomplete | §4 — nlp swallow, KeyError, fallback `success: False`, page/API errors, partial parse vs normal stop |
| 5 | Call accounting (3× analyze) | §6.1 — 1–2 paid calls; 3× CPU analyze; Option E = 5–6 paid calls |
| 6 | Backfill/badge undecided | §5.1–5.2 — non-duplicative placeholders; badge rules |
| 7 | Impact map grouped | §8.1–8.3 — per-line rows; icountant/predictive/anomaly out; embedder tests named |
| 8 | Tests grouped/short | §9.1–9.3 — split parser/completeness/display tests |

**Residual risks:** Metered token totals unproved without Chairman-authorized staging Generate; structured prompt quality at **300** output tokens remains `?` until by-use retest.

**Status:** **READY** for Keith Gate 1 re-review (plan-only cure; no implementation).