# Work #11037 — Delete design report (design only)

**Register:** Analee #11037 (LOW) — Chairman test list, 2026-11-03  
**Repo:** `CNBSSA/AnaleeOriginal`  
**Branch basis:** `develop` @ `513e5f92a25f9b48830b75b82b90407eeb42e638` (report date: 2026-12-09)  
**Scope of this document:** impact map for a future build order. **No implementation** in this work order.

---

## Executive summary (Chairman claim vs code)

Festus’s register item says there is **no way** to delete a transaction line or an uploaded statement — e.g. four duplicate test uploads from 2026-11-03 remain because they cannot be removed.

**Verified today:**

| Capability | Backend | User-visible UI (primary flows) |
|------------|---------|----------------------------------|
| Delete **whole statement** (`UploadedFile` + all its `Transaction` rows) | **Yes** — `POST /file/<file_id>/delete` (`routes.py::delete_file`) | **No** on the surfaces users actually use: `bank_statements/upload.html`, `analyze_list.html`, `analyze.html`. Delete buttons exist only on **legacy** `templates/upload.html`, but `main.upload` **redirects** to `bank_statements.upload`, so that template is not served in normal navigation. |
| Delete **single transaction line** | **No** dedicated route or handler | **No** |
| “Reconcile Data” on Bank Statements | Detect-only | Does **not** delete (`bank_statements/reconciliation.py`; confirmed by tests) |

So the **user experience claim is accurate**: there is no discoverable, supported way to remove mistaken uploads or lines. A **latent** whole-file delete API remains from an older upload screen; it is not wired into the current Bank Statements / Analyze Data journey and has **no automated tests**.

A bounded fix family is therefore likely **“expose and harden whole-statement deletion”** rather than inventing deletion from scratch — subject to product and retention decisions below.

---

## 1. What an upload owns (models and derived effects)

Analee persists bank activity as **rows in `transaction`**, grouped under **`uploaded_file`**. Spreadsheet imports also create **`bank_statement_upload`** audit rows. PDF/OCR imports do **not** create `bank_statement_upload`.

### 1.1 Core models (precise relationships)

**`UploadedFile`** (`models.py`, table `uploaded_file`)

| Column | Notes |
|--------|--------|
| `id` | Primary key |
| `filename` | `secure_filename` at import |
| `upload_date` | Defaults `datetime.utcnow` |
| `user_id` | `FK → user.id`, `ondelete=CASCADE` |
| `bank_account_id` | `FK → account.id`, `ondelete=SET NULL` — **statement’s bank** for trial-balance bank leg (`reports/trial_balance_service.py`; additive 2026-09-28) |

**ORM:** `transactions` → `relationship('Transaction', back_populates='file')` — **no** `cascade` on delete from parent; cleanup is application code.

**`BankStatementUpload`** (`models.py`, table `bank_statement_upload`)

| Column | Notes |
|--------|--------|
| `id`, `filename`, `upload_date`, `status` (`pending` / `processing` / `completed` / `failed`) | Processing audit |
| `error_message`, `processing_notes` | User-facing / diagnostic text |
| `account_id` | `FK → account.id`, `ondelete=CASCADE` |
| `user_id` | `FK → user.id`, `ondelete=CASCADE` |

**There is no foreign key** from `bank_statement_upload` to `uploaded_file.id`. The spreadsheet service creates both in `bank_statements/services.py::process_upload` but only returns `upload_id` and `file_id` in JSON — the tables are **not linked in the database**.

**`Transaction`** (`models.py`, table `transaction`)

| Column | Notes |
|--------|--------|
| `id`, `date`, `description`, `amount` | One **bank-signed line** per row (single-legged, not double-entry GL) |
| `user_id` | `FK → user.id`, `ondelete=CASCADE`; `User.transactions` has `cascade='all, delete-orphan'` |
| `account_id` | `FK → account.id`, `ondelete=CASCADE` — **categorisation target** (import stamps bank account; analyse overwrites with income/expense/etc.) |
| `file_id` | `FK → uploaded_file.id`, **`ondelete=SET NULL`** — deleting `UploadedFile` via ORM **without** deleting children leaves orphan transactions with `file_id=NULL` |
| `explanation`, `explanation_source` | Human vs machine provenance (`''` / `SOURCE_AI` / accountant / client) |
| `ai_category`, `ai_confidence`, `ai_explanation` | iCountant / suggestion metadata |
| `category` | Legacy/spreadsheet column; not the chart category |

**Import paths that create `UploadedFile` + `Transaction`:**

1. **CSV/XLSX** — `bank_statements/services.py`: `BankStatementUpload` → parse → `UploadedFile` → `Transaction` rows (`file_id`, initial `account_id` = selected bank).
2. **PDF/OCR statement** — `ocr/routes.py`: `UploadedFile` + `Transaction` only (no `BankStatementUpload`).
3. **FileIt pull** — creates `UploadedFile` + transactions (see `tests/test_fileit_pull.py`); same ownership as (1)/(2) at the `UploadedFile` layer.

**Not owned by upload:** raw bytes are **not** stored long-term — only `filename` and parsed rows (`utils/date_parsing.py` documents temp-file behaviour).

### 1.2 What is *derived* from uploads (no separate “statement child” tables)

There are **no** child tables keyed by `file_id` or `transaction.id` except the `transaction` rows themselves. Downstream behaviour **re-reads** transactions:

| Consumer | Mechanism | Effect if upload/lines removed |
|----------|-----------|--------------------------------|
| **Analyze Data list** | `services/analyze_list_page.py::file_summaries_for_analyze_list` — `UploadedFile` list + `COUNT`/`GROUP BY file_id` on `Transaction` | File disappears after whole-file delete; counts drop after line delete |
| **Analyze work loop** | `services/analyze_processing.py` — paginated `Transaction` for `file_id`; batch AI/history (`process_transaction_batch` → frozen engine) | Fewer rows; auto-process may have nothing to fill |
| **History matching** (frozen) | `services/history_matching.py` — builds in-memory index from **all** prior `Transaction` rows for user | Deleted lines no longer precedents; may allow re-import of “same” payee |
| **Accountant fanout** (frozen) | `services/accountant_fanout.py` — matches within `file_id` | Counts change |
| **Ask Analee / iCountant** | `routes.py::icountant_interface` — queue = `Transaction` needing account/explanation | Queue shrinks |
| **Client explain portal** | `services/client_explanation.py`, signed URLs per `file_id` | Queue counts change; link may 404 if file gone |
| **All reports** | `reports/routes.py` aggregates on `Transaction` (income statement, cash flow, etc.) | Figures change for affected periods |
| **Trial balance** (frozen core) | `reports/trial_balance_service.py::load_trial_balance` — double-entry-style posting from each `Transaction` + `UploadedFile.bank_account_id` | **All** TB-facing reports change for periods containing those lines |
| **TB approval gate** | `reports/tb_approval.py` — fingerprint = hash of period end + sorted `ctx.rows` (`link`, `amount`) | Deletion **invalidates** fingerprint → status `stale`; Send TB / share / FileIt push **refused** until re-approved (`STALE_MESSAGE`) |
| **THE ACCOUNTANTS handoff** | No per-upload push record in Analee. Transmission is **period-level** TB JSON/xlsx via share token (`reports/tb_share_tokens.py`), `practice_layer.send_tb`, or FileIt (`fileit_push.py`) | If a TB was already fetched externally, Analee has **no** link to “which upload” was in that TB. Deletion changes **future** pulls; it does not recall data already staged in THE ACCOUNTANTS |
| **Entitlement funnel** | `entitlement.py` — first-statement cap: `UploadedFile.query.filter_by(user_id=uid).count() == 0` gates **new** uploads for non-entitled funnel users | Deleting the **only** `UploadedFile` **re-opens** one upload for funnel-capped users (side effect) |
| **Admin dashboard** | `admin/routes.py` — `total_files=UploadedFile.query.count()` | Count drops |
| **HistoricalData** | Separate table; **not** created from bank upload path | Unaffected by bank upload delete |
| **KeywordRule**, charts, `TrialBalanceApproval` rows | Not per-file | `TrialBalanceApproval` **rows remain** but become stale vs live TB |

**`BankStatementUpload` after delete:** Deleting via current `delete_file` does **not** remove `bank_statement_upload` rows. `bank_statements/upload` “recent uploads” can still list **completed** imports whose `UploadedFile` was deleted (misleading audit list).

---

## 2. What a single transaction line owns

A **line** is one `Transaction` row. It does not own subsidiary records.

### 2.1 Fields that define “work done” on the line

- **Categorisation:** `account_id` (and optional `category` string from spreadsheet).
- **Explanation:** `explanation` + `explanation_source` (machine vs human).
- **AI metadata:** `ai_*` columns — suggestions only; not separate entities.

### 2.2 Effects of deleting one line (hypothetical)

| Area | Effect |
|------|--------|
| **Statement completeness** | File still listed under Analyze Data; row count −1; page totals / “processed” badges change (`analyze_list_page` / `analyze_processing`). |
| **Bank vs categorised balance** | TB core posts **bank leg** from `UploadedFile.bank_account_id` and **opposite leg** on `account_id` per line. Removing one line changes **both** legs for that amount/date. |
| **P&L vs balance sheet semantics** | Movement in FY for Income/Expenses; cumulative for Assets/Liabilities/Equity (`trial_balance_service` — frozen). |
| **TB approval** | Same as upload-level: fingerprint changes → **stale** if an approval existed for that period. |
| **Duplicate upload detection** | `bank_statements/services.py` / OCR paths match **(user_id, date, amount, description)** against existing `Transaction` rows. Deleting a line may make a **full duplicate re-upload** succeed again (#11028 family). |
| **Reconciliation UI** | `ReconciliationService` only **reports** duplicates/future dates; no persisted reconciliation state to clear. |
| **Transfer double-count** | Known TB limitation: transfer categorised on **both** banks counts twice. Deleting one leg without the other **worsens** inconsistency — product risk for line-level delete. |
| **Practice / legal audit** | No row-level audit log in Analee; deletion is **silent** in-app except user messaging. |

**No “closed period” lock** exists on `save_transaction` or analyse today: users can edit lines in any financial year; reports accept `as_at` / `financial_year` for **closed** TB viewing but do not block mutation.

---

## 3. Safe deletion shapes

### 3.1 Whole-upload deletion (`UploadedFile` + all `Transaction` with that `file_id`)

**Intended cascade (minimum):**

1. `DELETE FROM transaction WHERE file_id = ? AND user_id = ?` (must scope `user_id` — current code filters by file owner only on the file row, not on transactions).
2. `DELETE FROM uploaded_file WHERE id = ? AND user_id = ?`.
3. **Recommended hygiene:** remove or mark related `bank_statement_upload` rows (today requires heuristic: same `user_id`, `filename`, time window — **no FK**).
4. **Do not** touch frozen `trial_balance_service.py`; staleness flows from `tb_approval.fingerprint`.

**Optional REFUSE / WARN gates (product + compliance — not all implemented today):**

| Gate | Rationale | Exists in code? |
|------|-----------|-----------------|
| TB **approved** for a period overlapping the upload’s transaction dates | Figures may have been sent to THE ACCOUNTANTS / FileIt / share consumers | Approval record exists; **no** block on `delete_file` |
| Non-entitled user | Writes blocked when `ANALEE_ENTITLEMENT_ENFORCED` | POST `delete_file` blocked by method rule |
| Retention policy (`models.py` / `DATA_RETENTION.md`) | User-initiated purge vs **must retain** accounting records (Companies Act / tax) | **Not** enforced on delete |
| Workspace / accountant vs client | Same `delete_file` for any logged-in owner of `user_id` | No role distinction |
| Auto-process still running | Thread may write into deleted file | Race — should cancel or no-op by `file_id` |

**User messaging (whole upload):**

- Name: **filename**, **upload_date**, **transaction count**, **date range** of lines (min/max `Transaction.date`).
- Warn: **Trial balance / reports for those periods will change**; any **TB approval** for overlapping periods becomes **stale** and must be re-requested before Send TB / share / FileIt.
- Clarify: **Does not** remove data already imported into THE ACCOUNTANTS from an earlier approved TB (Analee cannot recall external staging).
- If Chairman’s duplicates: deleting one of four **identical** uploads removes **one** copy’s rows only; TB double-count reduces only if all duplicate imports are removed.

**Existing implementation gap:** `delete_file` flashes success and redirects but does not mention TB approval or external systems.

### 3.2 Single-line deletion (`Transaction` by `id`)

**Cascade:** None required in DB — only the one row.

**REFUSE / WARN candidates:**

| Gate | Rationale |
|------|-----------|
| Line is **only** instance of a payee in history | Changes automation behaviour next month |
| Line in period with **approved** TB | Same staleness as whole upload |
| Line is part of a **matched transfer pair** | TB transfer double-count logic — asymmetric delete |
| Entitlement | POST blocked when enforcement on |

**User messaging:**

- Show line **date, description, amount**, and **file** it belonged to.
- Warn: statement no longer matches original bank PDF; TB and reports change; approval stale if applicable.

**Hard boundaries for a future build (from corp rules):**

- Do **not** implement line delete inside frozen analysis engine modules — only ingress/egress/routes surface unless Festus re-opens freeze.
- Do **not** change `reports/trial_balance_service.py` for delete.
- Do **not** change `analee/services/ocr_ingest.py` (if present in embedded copies) — OCR confirm path in `ocr/routes.py` is the standalone ingress.

---

## 4. Recommendation

### 4.1 Bounded build (fix-shaped — likely qualifies under fix-only)

**Expose and harden whole-statement deletion** on the surfaces users already use:

- **Analyze Data list** (`analyze_list.html`) — primary home for “my statements”.
- Optionally **Analyze** header for the open file.
- Reuse or replace `main.delete_file` with: strict `user_id` checks, transaction scoping, CSRF, confirmation copy from §3.1, and tests (none exist today).
- **Additive hygiene:** reconcile `bank_statement_upload` display after delete (orphan audit rows).
- **No** new “import anyway” / re-import override (per #11028).

This directly addresses the Chairman’s **duplicate-upload debris** (remove three of four copies, or all mistakes) without new business objects.

**Effort drivers:** mostly templates + routes + tests + messaging; TB staleness is **automatic** via existing fingerprint.

### 4.2 Product decisions the Chairman must take first

1. **Retention vs user delete** — `DATA_RETENTION.md` / `User.soft_delete` philosophy keeps books when the **person** is deleted. Should a **subscriber** be allowed to **purge** their own accounting rows, or only admins / support / time-based retention? Voluntary delete may conflict with statutory retention — **legal/product**, not engineering alone.

2. **THE ACCOUNTANTS already staged** — Analee cannot detect per-upload push. Options: (a) **warn only** when TB was approved in overlapping period; (b) **hard refuse** delete while `TrialBalanceApproval.status == 'approved'` and fingerprint still matches; (c) allow delete but require accountant to re-pull TB. Chairman must choose **warn vs block**.

3. **Single-line delete** — Bigger UX and integrity surface: partial statements, duplicate-upload policy interaction, transfer pairs, history matching. **Recommend deferring** until whole-upload delete is live and duplicate prevention (#11028) has stopped new harm. If line delete is required, treat as a **separate work order** with its own gates.

4. **Discoverability of latent `delete_file`** — If the Chairman wants **zero** delete until policy is set, the latent route should stay undocumented; if fix-only mandate is “make what exists work,” surfacing it is the minimal path.

### 4.3 Suggested build order (if approved)

| Step | Work |
|------|------|
| 1 | Chairman decisions: retention, TB-approved gate (warn/refuse), whole-upload-only vs line-level |
| 2 | WO: UI + hardened `POST` delete whole `UploadedFile` + transactions + audit cleanup + tests |
| 3 | (Optional later) WO: single-line delete with period/TB warnings and transfer/duplicate rules |

---

## Appendix — code references (verified paths)

| Topic | Location |
|-------|----------|
| Latent whole-file delete | `routes.py` — `@main.route('/file/<int:file_id>/delete')` |
| Legacy UI with Delete button (unreachable via redirect) | `templates/upload.html`; `main.upload` → redirect `bank_statements.upload` |
| Current upload UI (no delete) | `templates/bank_statements/upload.html` |
| Analyze list (no delete) | `templates/analyze_list.html`, `routes.py::analyze_list` |
| Spreadsheet import ownership | `bank_statements/services.py::process_upload` |
| OCR import ownership | `ocr/routes.py` confirm import block |
| TB fingerprint / stale | `reports/tb_approval.py` |
| Reconciliation detect-only | `bank_statements/reconciliation.py`, `bank_statements/routes.py::reconcile` |
| Entitlement funnel cap | `entitlement.py` — `UploadedFile` count |
| Transaction FK `ondelete` | `models.py` — `Transaction.file_id` → `SET NULL` |

---

*End of design report — Work #11037. No code changes beyond this document.*