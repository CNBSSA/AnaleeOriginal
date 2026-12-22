# Work #11358 — Privacy-safe browser JavaScript Sentry coverage

**Stage:** 0 (planning / evidence only — no product change)  
**Funnel:** CNBSSA/work-orders #788  
**Source:** product-defect-register.xlsx → Analee sheet → Work #11358  
**Chairman authorisation:** “Fix Sentry gaps now”, 13 Dec 2026 (per funnel order)  
**Prepared for:** Keith Modise — Gate 1 (pre-engagement)  
**Agent run:** 13 Dec 2026  

---

## 1. Ref integrity (STOP check)

| Ref | Expected | Verified at dispatch |
|-----|----------|----------------------|
| `develop` (base) | `edf021b99f73e3664fd74c10c93c9802e9113d64` | **MATCH** (`HEAD` = `origin/develop`) |
| `main` | `1e1debfe8dfe6271bdd003f82998ce141f2b2cef` | **MATCH** (`origin/main`) |
| Branch | `wo-11358-browser-sentry-stage0` (fresh off base) | **Present**; parent commit `edf021b` (*Merge pull request #206 from CNBSSA/main*) |

**Outcome:** refs did not move; gap was not disproven; work proceeds as planned.

**Scope guard (unchanged on this branch):** no edits to `ai_insights.py`, capability-frozen analysis/chart/TB engine files, branding, or held items #11033 / #11023 / #11037 / #11018 / #11032 / #11034.

---

## 2. Proven gap — browser Sentry absent at exact head

### 2.1 Full-repository grep (exact head)

Command (repo root, all common source types):

```text
rg -i 'sentry|@sentry|browserSentry|SENTRY_BROWSER|js\.sentry'
```

**Hits (complete — 11 lines across 2 files):**

| File | Role |
|------|------|
| `requirements.txt` | `sentry-sdk>=2.0` (Python server SDK only) |
| `app.py` | Server `sentry_sdk.init` behind `SENTRY_DSN`; `/health` reports `SENTRY_DSN` configured (boolean only) |

**Absent everywhere else:** no `package.json`, no `@sentry/browser` / CDN loader, no browser DSN env name, no matches under `static/` (14 JS modules), no matches in `templates/`, `tests/`, migrations, or workflows.

### 2.2 Package / client entry files checked

| Entry class | Paths checked | Browser Sentry |
|-------------|---------------|----------------|
| Node frontend manifest | *(none in repo)* | N/A |
| Root layout shells | `templates/base.html`, `templates/admin/layout.html`, `templates/client_explain/base_mobile.html` | **None** |
| Global static JS | `static/js/main.js`, `static/js/charts.js` | **None** |
| Analyze Data modules | `static/js/analyze/*.js` (12 files) + `templates/analyze.html` ES module bootstrap | **None** |
| Inline page scripts | All `templates/**/*.html` with `<script>` (grep) | **None** |

### 2.3 Server Sentry — intended design (from code comments)

`app.py` documents server behaviour explicitly:

- Opt-in: runs **only** when `SENTRY_DSN` is set **and** `sentry-sdk` imports successfully.
- `send_default_pii=False` (“no client PII”).
- `traces_sample_rate=0.0` (errors only, no performance tracing).
- Wrapped in broad `try/except` so a bad SDK never blocks boot.
- Unhandled errors are logged with `[ANALEE-500]`; comment states traceback goes to Railway logs **and Sentry when `SENTRY_DSN` is set** — **server-side only**.
- `/health` exposes `env.SENTRY_DSN` as **configured: true/false**, never the value.

**Gap statement (confirmed):** production has **server** error tracking; **browser** uncaught errors, failed `fetch` in heavy JS surfaces (Analyze Data, OCR review, chat), and extension-noise-filtered client failures are **not** reported to Sentry today.

No named user crash is claimed for this work order.

---

## 3. Impact map

### 3.1 HTML shell embedders (must all receive the same privacy-safe loader when enabled)

These are the **only** full-document roots that execute application JavaScript in the browser. Every other template inherits one of them.

| ID | Root template | Inheritance | Third-party script hosts already loaded | App JS loaded | Typical sensitive data on page |
|----|---------------|-------------|------------------------------------------|-----------------|--------------------------------|
| **E1** | `templates/base.html` | Extended by 50+ authenticated accountant pages (nav, forms, reports, upload, Analyze list, icountant, OCR, chat, etc.) | `cdn.jsdelivr.net` (Bootstrap CSS/JS, Chart.js, Plotly), `cdnjs.cloudflare.com` (Font Awesome) | `static/js/main.js` + per-page `{% block scripts %}` | CSRF meta, company switcher, bank/transaction grids, client explain link copy, financial amounts |
| **E2** | `templates/admin/layout.html` | `admin/base.html` → all admin pages; `admin/date_swap_audit.html` extends layout directly | Same CDN pattern as E1 | `static/js/main.js` + admin `{% block scripts %}` | Subscriber emails/status, TB approval metadata |
| **E3** | `templates/client_explain/base_mobile.html` | `client_explain/wizard.html`, `client_explain/done.html` | **None** (inline CSS only) | Inline `<script>` in `wizard.html` only | Tokenised public URL, transaction description/amount, client free-text explanation |

**Not embedders (no JS execution / not in scope for loader):**

| Template | Reason |
|----------|--------|
| `templates/email/password_reset.html` | Email body HTML |
| `templates/pdf_templates/forecast_pdf.html` | PDF render |

### 3.2 Client JS modules (callers — inherit shell from E1 unless noted)

| Module / surface | Loaded from | Notes for Sentry |
|------------------|-------------|-------------------|
| `static/js/main.js` | E1, E2 footers | AJAX forms, tooltips — uncaught errors possible |
| `static/js/analyze/main.js` (+ 11 siblings) | E1 via `analyze.html` `type="module"` | Highest complexity: batch auto-process, fan-out, account search |
| `static/js/charts.js` | Referenced from chart pages | Chart failures |
| Per-template inline scripts | e.g. `icountant.html`, `ocr/review.html`, `trial_balance.html`, `financial_insights.html`, … | Same E1 shell; errors bubble to `window.onerror` once SDK present |

**E3** does not load `main.js` or Analyze modules; regression test must hit a **client wizard** URL separately.

### 3.3 Adjacent flows

| Flow | Risk if browser Sentry leaks data |
|------|-------------------------------------|
| Auth (login/MFA/register) | Form fields, reset links with tokens in URL |
| Client explain (`/client-explain/...` token paths) | Token in path/query; PII in explanations |
| Analyze Data + “copy client link” | Signed URLs in clipboard handler |
| Workspace enter (`/workspace/enter?token=`) | Short-TTL login token in query |
| Trial balance / Send TB | Period params `as_at`, `financial_year` in query/hidden fields |
| `/health` | Must **not** gain browser DSN value exposure (server already bool-only) |

### 3.4 CSP / static-asset impact

- **Today:** no `Content-Security-Policy` header or meta tag found in repo.
- **If browser SDK loads from Sentry CDN** (`browser.sentry-cdn.com` / `*.ingest.sentry.io`): future CSP (if added) must allow `script-src` + `connect-src` for ingest; document for infra, do not add CSP in this work unless separately ordered.
- **Alternative (recommended for privacy + CSP simplicity):** vendor `sentry-browser` bundle under `static/js/vendor/` (pinned version, no npm build step required — single file commit) — still needs `connect-src` to ingest host when CSP appears.
- Existing CDN scripts (Bootstrap, Plotly, Chart.js) unchanged by this fix.

### 3.5 Stored data / migrations

| Area | Stage 0 finding |
|------|-----------------|
| Database schema | **No migration expected** for browser Sentry (env-gated script only) |
| New columns / models | **None** proposed |
| User/account/transaction tables | Unread/unwritten by this work |
| `migrations/versions/` | Unchanged in Stage 0; existing migrations unrelated |

**Accounting-rule tests (honest N/A):**

- **Trial-balance balances / double-entry:** not touched by browser observability; when browser DSN is **unset** (default), behaviour must be **byte-identical** to today. Proposed implementation pin: run existing suites `tests/test_trial_balance_*.py`, `tests/test_tb_approval_gate.py`, `tests/test_trial_balance_transmission.py` on Gate 2 with no new env vars — all green, same figures.
- **s86(4) interest to LPFF/Fidelity Fund:** **N/A** (TrustEasyGo product; not Analee).

---

## 4. Proposed design (Stage 1+ — Gate 1 approval required)

Fix-only: **add** privacy-safe browser error reporting; **remove nothing** (routes, menus, tests, server Sentry, features).

### 4.1 Architecture

1. **New Jinja partial** e.g. `templates/includes/sentry_browser.html` included once in **E1, E2, E3** `<head>` or early `<body>` (before app scripts).
2. **New static module** e.g. `static/js/sentry_browser.js` (and optionally `static/js/sentry_privacy.js` for pure scrub functions).
3. **Server config bridge** (in partial): pass **only** non-secret flags from env (`enabled`, `environment`, `sampleRate`, `testHookAllowed`) — **never** emit DSN into HTML in production tests without env; DSN supplied via env at deploy and injected only when set (see env names below).
4. **Preserve** existing `app.py` server `sentry_sdk.init` unchanged unless a bug is found (out of scope).

### 4.2 Sentry project: separate frontend vs existing backend project

| Option | Pros | Cons / cost |
|--------|------|-------------|
| **A — Separate browser project** (recommended default) | Clean quota/rate limits; no mixing Flask stack traces with `window.onerror`; easier alert routing; independent sampling | Second project to manage; second DSN secret in Railway |
| **B — Same project as server** | One DSN secret; unified issue stream | Browser volume can crowd out server issues; shared quota; harder to filter PII policies per platform |

**No billing action in Stage 0.** Keith should confirm org preference; either works if `sendDefaultPii=false` and scrubbers are enforced.

### 4.3 Environment variable names (exact proposal)

| Variable | Purpose | Default |
|----------|---------|---------|
| `SENTRY_DSN` | **Existing** — server Python SDK only | unset = off |
| `ANALEE_SENTRY_BROWSER_DSN` | Browser SDK DSN | **unset = inert** (no script tags, no init) |
| `ANALEE_SENTRY_BROWSER_ENABLED` | Optional hard off even if DSN set (`0`/`1`) | `1` when DSN set |
| `ENV` or `FLASK_ENV` | Environment tag (mirror server) | `production` |
| `ANALEE_SENTRY_BROWSER_SAMPLE_RATE` | Error sample rate `0.0–1.0` | `1.0` in staging, propose `0.25` prod (Gate 1) |
| `ANALEE_SENTRY_BROWSER_TEST_HOOK` | **CI only** — allow capture stub endpoint | unset off |

**Rules:**

- No hard-coded DSN or credentials in repo.
- Browser inert when `ANALEE_SENTRY_BROWSER_DSN` empty (matches server pattern).
- `/health` may add `ANALEE_SENTRY_BROWSER_DSN: bool` only (optional, Gate 1) — never values.

### 4.4 Browser SDK options (privacy-first)

Mirror server intent:

```javascript
Sentry.init({
  dsn: <from env via template, only if set>,
  environment: <same as server>,
  sendDefaultPii: false,
  autoSessionTracking: false,
  integrations: (defaults) => defaults.filter(
    (i) => !['BrowserTracing', 'Replay'].includes(i.name)
  ),
  tracesSampleRate: 0,
  replaysSessionSampleRate: 0,
  replaysOnErrorSampleRate: 0,
  beforeSend(event) { /* scrub */ return scrubbed; },
  beforeBreadcrumb(breadcrumb) { /* drop unsafe */ return crumb or null; },
  ignoreErrors: [ /* extension noise — see 4.5 */ ],
  denyUrls: [ /extensions\//i, /^chrome:\/\//i, /^moz-extension:\/\//i ],
});
```

**Scrub (mandatory):**

- URL: strip `query` + `hash` on `event.request.url` and transaction; drop `token`, `access_token`, `code`, `state`, `session` params by name.
- Headers/cookies: never attach.
- Form values / user input in breadcrumbs: drop or replace with `[Filtered]`.
- Free text matching email/phone patterns in exception messages: redact.
- Client explain paths: replace path segments after `/client-explain/` with `[token]`.
- Do not attach DOM snapshots or session replay.

### 4.5 Extension / noise handling (honest limits)

`ignoreErrors` / `denyUrls` should include common non-actionable patterns, e.g.:

- `ResizeObserver loop limit exceeded`
- `Non-Error promise rejection captured`
- `Loading chunk \d+ failed` (only if not actionable)
- Extension schemes and `google-analytics.com`

Document that **some** extension errors will still arrive; sampling caps volume.

### 4.6 Delivery mechanism

**Gate 1 choice:**

1. **Pinned static vendor file** (preferred): commit minified `@sentry/browser` X.Y.Z to `static/js/vendor/` — no new `package.json`, reproducible CI.
2. **Sentry CDN loader**: smaller diff but adds third host and CSP considerations.

---

## 5. Proposed tests + mutation REDs (fail on unfixed code at Gate 2)

New file (proposed): `tests/test_wo11358_browser_sentry.py`

### 5.1 Embedder coverage

| Test | Embedder | Assertion (disabled — default test env) |
|------|----------|-------------------------------------------|
| `test_browser_sentry_inert_on_login_page` | E1 | `GET /auth/login` — no `sentry`, no `browser.sentry-cdn`, no `ANALEE_SENTRY_BROWSER` marker |
| `test_browser_sentry_inert_on_analyze_page` | E1 + modules | Authenticated `GET` analyze route — same |
| `test_browser_sentry_inert_on_admin_dashboard` | E2 | Admin session — same |
| `test_browser_sentry_inert_on_client_explain_wizard` | E3 | Token fixture URL — same |

### 5.2 Enabled path + capture stub

With `monkeypatch.setenv('ANALEE_SENTRY_BROWSER_DSN', 'https://examplePublicKey@o0.ingest.sentry.io/0')` and `ANALEE_SENTRY_BROWSER_TEST_HOOK=1`:

| Test | Behaviour |
|------|-----------|
| `test_browser_sentry_enabled_renders_init_marker` | HTML contains data attribute or inline config signalling init (not necessarily real network) |
| `test_browser_sentry_test_hook_records_synthetic_error` | Rendered page includes test hook; pytest drives hook via **subprocess Node** or **Playwright** *(Gate 1: pick one — Node one-liner in CI is lighter than adding Playwright)* posting JSON to Flask test route `POST /__test__/sentry-browser-capture` (dark: only registered when `ANALEE_SENTRY_BROWSER_TEST_HOOK=1` and not production) |

*On unfixed code at `edf021b`: all “inert” tests **pass** (vacuously true today); “enabled” tests **fail** (no marker/hook).*

### 5.3 PII / token scrub (unit tests on scrub module)

Extract pure functions in `static/js/sentry_privacy.js` and test via **Node** in CI (`node tests/fixtures/wo11358_scrub_test.mjs`) **or** duplicate scrub logic in thin Python mirror used only in tests *(Gate 1: prefer single JS source tested by Node for no drift)*.

| Test | Input | Expected |
|------|-------|----------|
| `scrub_url_drops_query_and_token` | `https://app/analyze?token=abc&financial_year=2025` | path only; `token` gone |
| `scrub_client_explain_path` | `/client-explain/SECRET123/step` | `/client-explain/[token]/step` |
| `scrub_message_redacts_email` | `Error for user@firm.co.za` | email redacted |

**Mutation REDs (each must fail its test when applied to the approved copy):**

| Mutation ID | Change | Test that must go RED |
|-------------|--------|------------------------|
| M1 | Delete `sendDefaultPii: false` from init | `test_init_config_send_default_pii_false` |
| M2 | Remove `beforeSend` URL query stripping | `scrub_url_drops_query_and_token` |
| M3 | Stop redacting emails in `beforeSend` | `scrub_message_redacts_email` |
| M4 | Omit include partial from `admin/layout.html` only | `test_browser_sentry_inert_on_admin_dashboard` → enabled suite’s admin counterpart fails |
| M5 | Call `Sentry.init` when DSN env empty | `test_browser_sentry_inert_on_login_page` |
| M6 | Hard-code a real DSN string in template | `test_no_hardcoded_dsn_in_rendered_html` (regex for `@.ingest.sentry.io` in repo templates except docs) |

### 5.4 Accounting pin (browser off)

| Test | Purpose |
|------|---------|
| Re-run existing `tests/test_trial_balance_double_entry.py` (subset or full) with **no** browser env vars | Prove journal/GL figures unchanged |

No new money assertions required if full TB suite stays green.

### 5.5 Server Sentry preservation

| Test | Purpose |
|------|---------|
| `test_server_sentry_init_unchanged_with_browser_env` | With only `SENTRY_DSN` set, import `create_app` — server init still called; browser env alone does not break boot |
| Existing suite | No regression in `app` factory tests |

---

## 6. CI jobs (this repo — honest)

From `.github/workflows/ci.yml`:

| Job name | What it runs |
|----------|----------------|
| **`test`** | `pytest tests/ -q` on Ubuntu, Python 3.11 |
| **`migrate-postgres`** | `flask db upgrade` on Postgres 16 service, then `pytest tests/test_postgres_migrations.py -q` |

**Stage 0:** CI was **not** executed on this docs-only commit (local runs are not CI). Gate 2 must show both jobs green on the implementation PR.

If CI is missing or 403, that is **not** green.

Proposed new tests land in **`test`** job only; **no migration** job change expected.

Optional: add a CI step `node tests/fixtures/wo11358_scrub_test.mjs` under `test` job if JS scrub unit tests are approved.

---

## 7. Branch and push record

| Item | Value |
|------|-------|
| Branch | `wo-11358-browser-sentry-stage0` |
| Base | `edf021b99f73e3664fd74c10c93c9802e9113d64` |
| Stage 0 commit | *(see `git rev-parse HEAD` after push — docs only)* |
| PR | **Not created** (per order) |

---

## 8. Residuals / risks

| Risk | Mitigation |
|------|------------|
| Public client explain pages reporting errors with scrub misses | Aggressive path + beforeSend scrub; optional lower sample rate on E3 |
| DSN visible in “View source” if injected in HTML | Use loader that reads DSN from same-origin `GET /static/js/sentry_loader.js?config=...` with short-lived signed config, **or** accept public browser DSN pattern (Sentry public keys are designed for browsers) — Gate 1 |
| Volume / cost spike | Sample rate + separate project quotas |
| Duplicate issues (server + browser) | Tag `mechanism: browser` vs server; filter in Sentry UI |
| frozen/capability files | Do not touch; loader only in templates/static |

---

## 9. Decisions Keith must make at Gate 1

1. **Approve Stage 1 scope** — browser Sentry add-on only, server Sentry unchanged.
2. **Sentry project strategy** — separate browser project (recommended) vs shared with server.
3. **DSN delivery** — env `ANALEE_SENTRY_BROWSER_DSN` in Railway; who rotates/secrets.
4. **Bundle source** — vendored static file vs Sentry CDN.
5. **Production sample rate** — default proposal `0.25` errors (adjust).
6. **Client explain (E3)** — include browser Sentry on tokenised public pages yes/no (recommended yes with strict scrub).
7. **Test hook route** — allow dark `ANALEE_SENTRY_BROWSER_TEST_HOOK` + capture endpoint for CI yes/no.
8. **CI JS runner** — add Node scrub tests to `test` job yes/no.
9. **`/health` boolean** for browser DSN configured — add yes/no.
10. **Festus + Festie dual approval** per Controlled Software Development Workflow before implementation.

---

## 10. Stage 0 completion statement

| Criterion | Status |
|-----------|--------|
| Refs verified | Done |
| Browser absence proven at head | Done |
| Server design read from comments | Done |
| Impact map (all embedders) | Done |
| Design + env + privacy proposal | Done |
| Tests + mutation REDs named | Done |
| CI jobs named | Done |
| No product code changed except this doc | Done |
| Gate 1 decisions listed | Done |

**Final status: READY FOR KEITH GATE 1** (implementation blocked until approvals recorded).