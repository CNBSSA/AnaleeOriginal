# Project Working Agreement

## ⛔ STANDING DIRECTIVE — SA PRODUCTS ARE IN FIX-ONLY MODE (Festus, 2026-09-21)

Festus: *"For now, until I change it, no new development in all South African
products. We only fix existing features and functionalities. No removal of
features and menus, but fix all that are not working well."*

**Open-ended** — it runs until Festus lifts it, not to a date. The corporation-wide
authoritative copy is in `autonomusFV/CLAUDE.md`; this is its per-repo copy and
never overrides it.

**Allowed:** fixing an existing feature that does not work, or does not work well —
defect repair, correctness, reliability, performance, and the usability of what is
already there. **Finishing a feature that shipped half-working is a fix**, not a new
feature.

**Not allowed:** new features, new modules, new surfaces — however small, and
however good the idea. Capture it to the backlog, say so plainly, and return to
fixing. This includes ideas Festus himself raises mid-stream: surface the trade-off
rather than silently building it. He has named his own pattern before — *"I am
always new-features-triggered, I will try to avoid that"* — and asking us to hold
this line is him steering against it.

**Removal is still forbidden, and he said so again in the same breath.** The Iron
Rule is unchanged: no route, menu item, nav entry, view, template, button or
user-facing capability may disappear — not as a side effect, not as a
"simplification", not by hiding it behind a flag or a permission. A fix that
*implies* a removal still needs his explicit prior approval as its own decision.

**The mandate is ACTIVE, not passive.** *"Fix all that are not working well"* is an
instruction to go and find what is broken. The daily audits continue, and their
findings are there to be **fixed**, not merely logged.

**The grey edge, ruled in advance:** if you cannot tell whether something is a fix
or a new feature, treat it as a new feature and ask.

**REAFFIRMED — AND MENUS ADDED (Festus, 2026-09-30):** *"I hope you remember at
this stage we are not building anything. We go back to the rules of not removing
features and not changing menus or removing menus. So we just enhancing. Please
let's keep to that rule. No new development, no removal of the existing features,
and no changing or deleting of menus in all South African products. Save it
somewhere so that all agencies are aware of that."*

What this adds, for every agent and department:
- **Menus are not CHANGED either** — no menu or nav item renamed, moved,
  re-ordered, added or deleted, in any South African product, without Festus's
  explicit prior approval of that specific change. The older "prefer relabelling
  to removing" guidance does NOT apply to menus while this stands.
- **The work is enhancing:** making existing features work, and work better.
  Nothing new is built, nothing existing is removed.
- **A scoped exception ends with its scope.** An approval Festus gave for one named
  task (a tunnel, an unfreeze, a fix) is never read as permission for the next.





## STANDING RULE — EZRA IS THE ULTIMATE GATE TO `main`; CURSOR BUILDS, EZRA AUDITS AND CERTIFIES (Festus, 2026-12-05) — AUTHORITATIVE, ALL AGENTS

Festus, in his own words, 5 Dec 2026, in four messages in a row:
- *"I want you to be busy with code quality. You and Keith, we always audit the codes and make sure there's quality. In addition to that, you will be handling merging and promotions and all that after you finish your audit and you are satisfied with the codes done by Cursor."*
- *"No code will go live promoted to the main account without your certification."*
- *"you are the ultimate gate to our main branches."*
- *"Yes, save it for all agents"*

**The rule, for every product and every agent:**
1. **Cursor builds; Ezra audits.** Ezra's work on every build is code quality. He reads every changed line; runs the tests locally; proves the new tests bite by breaking the fix on purpose; reads the CI LOG, not the step's green tick (Work #11262); and checks the Iron Rule (nothing removed, renamed, moved or hidden) and the frozen assets. Keith audits alongside (Gate 1); Ezra's audit is Gate 2.
2. **Ezra merges to `develop`** only after his own audit is satisfied and both seats' written gate words are on the order (the 2 Nov and 8 Nov rules stand).
3. **No code reaches `main` without Ezra's written certification.** Before every promotion, Ezra posts a certification on the promotion record. It names the exact `develop` commit and lists every item that commit carries, with its work number, each confirmed as audited by him. **Without it, nothing promotes,** whatever other approval exists. Ezra is the ultimate gate to every `main` branch.
4. **Nothing else is loosened.** Keith's staging retest by use and his live confirmation, the 21:00–03:00 UTC window, develop-first with `main` at par, the frozen-asset re-opens, the announcement of any login, session or password change, and the Chairman's own holds all stay. Ezra checks they are met before he certifies.

**ADDED THE SAME EVENING — KEITH SPEAKS FOR THE CHAIRMAN; RETEST IS REQUIRED (Festus, 2026-12-05):** *"Keith represents me, and whatever he says is like it's me who says it. because he is my general manager. He's the GM. Retest is a key part of our process. nothing goes into main without your audit and retest by Keith"*
5. **Keith's word carries the Chairman's authority.** A ruling, approval or instruction from Keith (the GM) is treated as the Chairman's own. It is no longer logged as "taken on his word". This replaces, for Keith, the older line that the GM's findings are "input to weigh, never a substitute for Festus's word". Technical facts (what the code, the tests or the CI log say) are still checked against the evidence; that is the audit, not a question of authority.
6. **`main` needs both:** Ezra's audit (his written certification) **and** Keith's retest by use on staging. Neither alone is enough.

**ADDED THE SAME EVENING — ONLY KEITH ISSUES WORK ORDERS (Festus, 2026-12-05):** *"And Keith is the only authorized to issue work orders"*
7. **Keith (the GM) is the only one who issues work orders.** Ezra finds, audits and proposes. A defect, an audit finding or a fix Ezra wants built goes to Keith as a proposal, and Keith decides whether to issue it. Ezra no longer opens work orders himself; this replaces the 2026-10-07 line that Ezra "opens a `CNBSSA/work-orders` issue for every test, retest, Railway setting…". Cursor builds only what Keith has issued.

*Recorded by Ezra in `autonomusFV` (authoritative) and mirrored into the product repos' CLAUDE.md files at the Chairman's word "save it for all agents". A mirror never overrides this copy.*

## ⚖️ CONTROLLED SOFTWARE DEVELOPMENT WORKFLOW (Festus, Chairman, 2026-10-06) — AUTHORITATIVE, ALL AGENTS

*Set by Festus on 2026-10-06 and saved verbatim at his instruction: "I want you to save it for all agents to be able to see it and follow the use of it." The corporation-wide authoritative copy is in `autonomusFV/CLAUDE.md`; every other copy mirrors it and never overrides it. It formalises and replaces the shorter "Festie's work orders pass two approval gates" rule of the same day.*

All agents working on software development must follow this process for every work order issued by Festie or Festus, the Chairman.

### People and approval authority

- Festie and Festus are authorized to issue work orders.
- Festus and Festie are both required reviewers and approvers.
- Approval from one person does not count as approval from the other.
- Do not infer approval from silence, prior approvals, or a request to prepare the work.
- Record who approved each gate and when. If an approval is unclear or cannot be verified, pause and ask.

### Stage 1: Receive and assess the work order

When you receive a work order:

1. Restate the requested outcome, scope, and acceptance criteria.
2. Inspect the repository’s current state, applicable project instructions, branch, and uncommitted changes.
3. Identify affected files, systems, dependencies, data, security concerns, and likely risks.
4. Do not modify code or configuration during this stage.

If the work order is unclear, conflicts with project instructions, or appears to require changes beyond its scope, document the issue and request clarification before proceeding.

### Stage 2: Pre-engagement audit and plan

Prepare a pre-engagement audit and implementation plan containing:

- Work-order summary and acceptance criteria
- Current repository and branch status
- Proposed files and components to change
- Implementation approach and expected impact
- Dependencies, data changes, security considerations, and risks
- Verification plan, including relevant tests and checks
- Assumptions, blockers, and items requiring clarification

Submit the same audit and plan to both Festus and Festie. Then pause. Do not implement anything until both have explicitly approved the plan.

If either reviewer requests changes, revise the plan and resubmit it to both. Approval applies only to the plan and scope that were reviewed.

### Stage 3: Implement after approval

After both approvals are verified:

1. Confirm the working tree and branch are in a safe state.
2. Make changes only within the approved scope.
3. Work on an appropriate task branch, following the project’s branching rules. Do not merge directly to main.
4. Preserve unrelated user changes. Do not discard, overwrite, or reformat unrelated work.
5. Do not expose secrets, weaken security controls, or make unapproved changes to production systems.
6. If the implementation requires a broader scope or materially different plan, stop and obtain approval from both reviewers before continuing.
7. Run the relevant tests, checks, and builds. Report results accurately; never claim that a check passed if it was not run or failed.

Do not merge or deploy during implementation.

### Stage 4: Post-engagement audit

Before any merge, inspect the completed changes and prepare a post-engagement audit containing:

- Summary of what was implemented
- Files and components changed
- Differences from the approved plan, if any
- Tests and checks run, with results
- Security, data, dependency, and compatibility impacts
- Known issues, limitations, and remaining risks
- Confirmation that unrelated changes were preserved
- Proposed merge target and any required follow-up

Submit the post-engagement audit and review materials to both Festus and Festie. Include enough detail for each reviewer to assess the changes and verification results.

Then pause. Do not merge until both Festus and Festie have explicitly approved the completed work and audit. If either requests changes, make only approved revisions, rerun the relevant checks, update the audit, and resubmit it to both.

### Stage 5: Merge to develop

After both post-engagement approvals are verified:

1. Confirm that the approved changes and audit match the code being merged.
2. Merge the reviewed work into the develop branch, following the repository’s required merge process.
3. Do not merge to main, release, or deploy unless separately and explicitly authorized.
4. Report the merge result, commit or pull request reference, checks completed, and any follow-up work.

### Required control rules

- The pre-engagement approval gate must happen before implementation.
- The post-engagement approval gate must happen before merging.
- Both Festus and Festie must approve at both gates.
- Keep an auditable record of the work order, plan, approvals, changes, checks, audit, and merge.
- Never fabricate approval, test results, audit findings, or completion status.
- If you cannot submit materials to both reviewers or verify their approvals, stop at the relevant gate and report what is needed.

**How this is carried out in this estate (implementation notes, not part of Festus's text):** work orders and both submissions live on the `CNBSSA/work-orders` issue (Festie's copy) and in the reply to Festus (his copy, verbatim); each approval is recorded with name and time in `autonomusFV/docs/MASTER_PLAN.md` §22.0 and on the issue; audits are stored in `autonomusFV/docs/qa/work_orders/`. The existing rules still apply alongside it: fix-only mode, the Iron Rule, frozen assets, verified-real defects, no silent password changes, develop first with `main` only by promotion in the 23:00–05:00 SAST window.


## ⛔ STANDING RULE — MAIN-BRANCH PROMOTION WINDOW ONLY (Festus, 2026-08-06)

We now have live paying clients on the SA products. **Promote `develop → main`
(production) ONLY inside the low-usage window: 11:00 PM – 5:00 AM SAST** (South
Africa overnight; the SAST anchor is fixed across US DST). Always after sufficient
testing **and** a boot-verify (`manage.py check` + the suite). `develop` work and PR
merges into `develop` continue anytime — only `develop → main` is gated. A genuine
live-incident hotfix (active data/security harm) may promote outside the window
**only with Festus's explicit say-so on that specific fix.** Corporation-wide
authoritative copy + the US-Eastern equivalent (5–11 PM ET during EDT; 4–10 PM EST) — the SAME SA-anchored window, NOT a separate US clock (corrected Festus 2026-08-08) — and Nigeria (≈10 PM–4 AM WAT) +
rationale: `autonomusFV/agents/infra_facts.md`.

## ⚠️ OPEN DEFECTS — READ BEFORE CALLING THIS REPO HEALTHY (2026-09-04)

A green suite and a green deploy are **not** evidence that this product is
ready. As of 2026-09-04 there are verified open defects, including one that may
be a live incident. The standing register is **`docs/QA_AUDIT_2026-09-04.md`** —
read it before reporting on Analee's readiness, and update it when a finding is
fixed or a new one is verified.

GitHub **Issues are disabled on this repo**, so that file IS the issue tracker.
Do not let a finding live only in a chat transcript.

Two lessons from that audit worth carrying:
- **A security fix can exist in history and be on no branch.** `71eef5a` removed
  the hard-coded admin credential in June and is an ancestor of neither `main`
  nor `develop`. Checking recent CI would never have shown it.
- **"Not configured" that exits 0 reads as healthy.** Green automation is not
  evidence of availability.

## CNBSSA agent system (corp)

- **Corp agent system (context layers, memory, learning):** `autonomusFV/agents/CNBSSA_AGENT_SYSTEM.md` (workspace clone path); org conventions: `autonomusFV/org-conventions/`.

## ❄️ THE FREEZE — REDEFINED BY FESTUS, 2026-07-18: A CAPABILITY FREEZE, NOT A WHOLE-REPO FREEZE

Festus (voice note, 2026-07-18): *"I'm not freezing the entire application. I'm
just freezing those capacities because I lost it before, and I do not want to
lose it again. That is the analysis feature that I'm locking — the capacity to
analyze things and learn from the past and suggest things. I'm not locking the
upload, download, and all that."*

Festus (2026-07-19, with a screenshot of the **Analyze Data** page): *"This is
the feature I am freezing — here and everywhere it rears its head. And the rest
of AI agents, the data processing features must be preserved. It is the engine —
not how data get to the processing features or after the processing features."*

**What IS frozen (do not touch without Festus's explicit approval):**
1. **THE ENGINE — the Analyze Data processing pipeline**, concretely (as shown
   on the Financial Analysis → Analyze Data screen): the transaction work loop
   (assign accounts + explanations, **10 at a time**), **Auto-process next 10**
   (AI account suggestions), the **iCountant Assistant** guided one-by-one
   review, and the machinery beneath them — categorisation, the
   learn-from-past-transactions capability (Recall/similarity), and the
   suggestion logic. Any module whose job is to *analyze, learn, or suggest* is
   inside the freeze. **The freeze follows the engine everywhere it rears its
   head** — including the embedded `analee/` module in `CNBSSA/booksxpert` —
   and the same principle protects the data-processing features of every AI
   agent across the corporation's products (corporation-wide copy:
   `autonomusFV/CLAUDE.md` → "DATA-PROCESSING ENGINE FREEZE").
2. **The chart of accounts + trial-balance core** — already machine-enforced
   (see PROTECTED ASSETS below): `services/chart_of_accounts.py`,
   `services/chart_seed_data.py`, `services/entity_chart_rules.py`,
   `services/entity_chart_schema.py`, `utils/chart_of_accounts.py`,
   `reports/trial_balance_service.py`.

**What is NOT frozen (normal working surface — standard workflow applies, no
"scoped re-open" ceremony needed):** how data GETS TO the engine (upload/
download flows, ingress) and what happens AFTER it (trial-balance export,
transmission, reporting — reporting lives in BooksXperts/THE ACCOUNTANTS, never
here), pages/templates/navigation, auth/login/session, the `club_sso/` module,
`entitlement.py`, `provisioning.py` (the seam), and new accountant-companion
surfaces (e.g. the One-Login Practice Layer planned in
`autonomusFV/docs/analee_accountants_companion_redesign.md`). Every change
still runs the full Company Development Workflow below — audits are never
waived — but Festus's per-scope unfreeze approval is only required when a
change would touch the frozen capabilities above.

**Standing engineering rule:** any task that modifies the non-frozen surface
must *call* the frozen engine, never *change* it — and its Change-Impact Audit
must explicitly state "frozen analysis engine + chart/TB core untouched".

**TODO (next Analee coding task):** enumerate the engine's files (the Analyze
Data pipeline, Auto-process, iCountant Assistant, prediction/suggestion
services) and add them to `protected_assets.lock.json` so capability-freeze #1
is machine-enforced exactly like the chart freeze (#2), not just
policy-enforced. `?` — file list to be verified in-repo at that time.

### Historical note — the 2026-06-26 whole-repo freeze framing (superseded 2026-07-18)

The section below recorded a whole-repo "maintenance only" freeze on 2026-06-26,
when the embedded `analee/` module inside `CNBSSA/booksxpert` was designated the
canonical Analee. That framing is **superseded** by the capability freeze above:
Festus's 2026-07-15 "companion of the accountants" direction and 2026-07-18
Practice Layer decision place the accountant-facing Analee surface back in
active development **in this repo**. The text is retained as history; the
"scoped re-open + re-freeze" records that follow it remain accurate history of
work done while the whole-repo framing stood.

> **[Historical, 2026-06-26]** This standalone Analee repo is frozen. It is no
> longer the place for new feature work. The canonical Analee is the **embedded
> `analee/` module inside `CNBSSA/booksxpert`** (Django, multi-tenant, real
> GL/journal posting, plus the BooksXperts Assistant). Standalone Analee and the
> embedded one were investigated side by side (2026-06-26): the embedded version
> is equal-or-better on every capability, and the **one** thing standalone had
> that it lacked — **Recall** (similarity-based "find my similar past
> transactions", formerly *ERF*) — has been **harvested into
> `booksxpert/analee/services/recall.py`** with an agent tool and tests.
>
> Rules while frozen: **Allowed:** security fixes, dependency CVEs, and keeping
> the deployed instance running. **Not allowed without Festus re-opening the
> repo:** new features, refactors, or cosmetic churn — including the
> previously-planned internal ERF/ASF/ESF symbol rename (#3), formally DROPPED
> (see `docs/PERSONA_AND_TOOL_NAMING.md`). New ideas for Analee go to
> **booksxpert** (the embedded module), not here.

### Scoped re-open + re-freeze record (Festus, 2026-07-10)

Festus re-opened this repo for **ONE scope only**: The Practice Club SSO
consumer, so Analee joins the Club suite ("it's very important for accountants…
we have to just be very careful to work on it and move it into the group, then
we can freeze it back"). Delivered as the **sealed `club_sso/` module**: one
registration call in `app.py`, dark behind `CLUB_ENABLED`, fail-soft at boot,
per-user workspace mapping, env-guarded walkthrough seed
(`CLUB_WALKTHROUGH_SEED=1`), 9 tests in `tests/test_club_sso.py`.

**The repo is now RE-FROZEN with `club_sso/` inside the freeze.** The frozen
rules above apply to `club_sso/` exactly as to everything else. Festus's future
Analee ideas ("I'm going to build upon it") each require his explicit re-open,
scoped like this one. *(2026-07-18: under the redefined capability freeze,
`club_sso/` is now normal working surface.)*

### Scoped re-open + re-freeze record (Festus, 2026-07-13)

Festus re-opened this repo for **ONE scope only**: the **Analee bundle access
model** — "Analee is only available for users who is either a subscriber of The
Accountants or a member of the Practice Club" (the access rule that makes Club /
Accountants membership meaningful for Analee, completing the "move it into the
group" intent). Delivered, all **dark** and **additive** (no schema change):
- `entitlement.py` — single source of truth `analee_entitled(user)` = Club
  member (session `club_session`/`club_member_id`, set by `club_sso`) OR
  subscriber (`subscription_status in active/pending`). Binary — full access, no
  tier.
- `app.py` — `before_request` gate behind `ANALEE_ENTITLEMENT_ENFORCED` (default
  off); friendly `/entitlement-required` notice (`routes.py` +
  `templates/entitlement_required.html`).
- `provisioning.py` — sealed S2S endpoint `POST /api/provisioning/analee`, dark
  behind `ANALEE_PROVISIONING_ENABLED` (404 while off) + bearer secret
  `ANALEE_PROVISIONING_SECRET`; activates/deactivates a user by email via
  `subscription_status` (no schema change; `is_deleted` untouched); CSRF-exempt.
- 17 tests (`tests/test_entitlement_gate.py`, `tests/test_provisioning.py`);
  full suite 136 OK. Also fixed a latent bug carried in older app.py revisions
  (`session` used but not imported).

**The repo is RE-FROZEN with the entitlement gate + provisioning inside the
freeze.** The frozen rules apply to them exactly as to everything else. Any
further Analee work requires Festus's explicit, scoped re-open. *(2026-07-18:
under the redefined capability freeze, these are now normal working surface.)*

### Scoped re-open + re-freeze record (Festus, 2026-07-15)

Festus re-opened this repo for **ONE scope only**: the **client-workspace
provisioning seam** — Analee becomes "a companion of the accountants": THE
ACCOUNTANTS orchestrates one Analee workspace per firm client, so bank
statements are analysed per client and the trial balance flows back to the
right client over the existing share-URL import. Delivered entirely **inside
the sealed `provisioning.py` module** (same dark flag
`ANALEE_PROVISIONING_ENABLED`, same fail-closed bearer
`ANALEE_PROVISIONING_SECRET`), all **additive, no schema change**:
- `POST /api/provisioning/analee/workspace` — idempotent ensure: dedicated
  `User` under a deterministic alias email
  (`client+<ref>@ws.theaccountants.local`, random password nobody learns) +
  `CompanySettings` named after the client + entity-correct chart via the
  **frozen** chart service (called, never changed). Re-ensure renames /
  reactivates.
- `POST /api/provisioning/analee/workspace/login-link` — short-TTL
  (`ANALEE_WORKSPACE_LINK_TTL`, default 90 s) `itsdangerous`-signed login
  path, purpose-salted off the same secret; **refuses non-workspace
  accounts**, so it can never authenticate as a human user.
- `GET /workspace/enter?token=…` — verifies and logs the accountant into the
  client workspace (`session['workspace_session']`); expired/tampered/revoked
  → friendly redirect to login.
- 12 tests in `tests/test_workspace_provisioning.py`; full suite 149 OK;
  `protected_assets.py --check` clean.

**The repo is RE-FROZEN with the workspace seam inside the freeze.** The
frozen rules apply to it exactly as to everything else. The heavy lifting
(client mapping, buttons, orchestration) lives in `CNBSSA/accountants`, which
is not frozen — future workspace ideas land there, not here. *(2026-07-18:
under the redefined capability freeze, the seam is now normal working surface;
the Practice Layer plan builds on it.)*

### Scoped re-open + re-freeze record (Festus, 2026-07-17)

Festus re-opened this repo for **ONE scope only**: extending the existing
detect-only `services/chart_reconciliation.py` guard into an additive-only,
conflict-safe **propose + apply** sync from BooksXperts' live chart seed —
so a BooksXperts chart change can flow into Analee's own chart without
losing the existing safety net. Delivered:
- `services/chart_reconciliation.py` — `compute_sync_diff()` (reads
  BooksXperts' `seed_chart_of_accounts.py` via `ast`, no BooksXperts changes)
  classifies every link as **ADD** (safe, auto-proposed), **CONFLICT** (same
  link, different subcategory — never auto-applied, surfaced), **STALE**
  (Analee has it, BooksXperts no longer does — surfaced, never removed), or
  **out-of-scope** (a BooksXperts entity — Personal Liability Company, Trust —
  with no Analee `ENTITY_NAMES` counterpart). `apply_sync_diff()` writes
  ADD-only rows into `services/chart_seed_data.py`, insertion points located
  via `ast` (never guessed by hand); new account numbers auto-allocated
  per-subcategory, collision-checked.
- `scripts/sync_chart_from_booksxperts.py` — dry-run report by default;
  `--apply` writes.
- Ran `--apply` for real: **34 ADD rows, 0 conflicts, 0 stale** (the chart
  was already well-reconciled), 24 out-of-scope entries. No duplicate links
  in any entity's combined chart after the merge.
- 8 tests in `tests/test_chart_sync.py` (fixture-based diff classification +
  number-allocator collision safety + apply-writer correctness + a
  real-checkout smoke test); full suite 157 OK.

**The repo is RE-FROZEN with the sync machinery inside the freeze.** The
frozen rules apply to it exactly as to everything else. The equivalent
full-parity sync for THE ACCOUNTANTS' chart templates lives in
`CNBSSA/accountants` (`chart/booksxperts_sync.py`), which is not frozen the
same way — future chart-sync ideas for that repo land there, not here.
*(2026-07-18: chart-sync machinery touches the chart seed — it REMAINS inside
the capability freeze, per frozen item #2.)*

### Scoped re-open + re-freeze record (Festus, 2026-09-06)

Festus re-opened this repo for **ONE scope only**: **advancing automation** —
"more automation and more automation until nothing to automate". A review of
the whole Import → Categorize → Explain → Reconcile → Report pipeline found the
ceiling was not the AI but four defects plus a per-row call design. Delivered
in three stages, each through the full workflow:

**Tier 0 — unblock (maintenance, no re-open needed).** A row counted as
finished if it had EITHER an account OR an explanation, and both import paths
stamp the chosen bank account onto every row — so a statement was reported
"All processed" the instant it landed and its rows were invisible to
auto-processing (465 live transactions on Festus's own account). A row is now
done only with **both** halves. Also: the batch omitted `user_id`, sending every
tenant's chart to the model; auto-applied rows leaving the result set made the
offset window skip unassigned rows permanently; `save-transaction` and
`replicate-explanation` raised `TypeError` on every call
(`dict.get(key, type=int)` on a plain dict) so dropdown edits were lost
silently; and reconciliation reported "removed N duplicates, fixed N invalid
dates" while deleting and rewriting nothing. Removal stays un-automated by
design — the duplicate rule groups on date+amount+description, so two genuine
identical charges in a day are indistinguishable from a double capture.

**Honesty pass (maintenance).** Two places presented invented figures as
analysis, the rule already set by `57ee9a9`: `/api/icountant/<id>/insights`
returned the first three accounts in the chart at a fabricated `confidence: 0.5`
whenever the AI category did not map — which is nearly always, since the
category vocabulary is `nlp_utils`' personal-finance list while
`Account.category` only holds Assets/Liabilities/Equity/Income/Expenses — and
`icountant.html` auto-selected suggestion[0] into the dropdown, steering the
accountant into posting to Bank Cheque Account 1. The expense forecast carried
`overall_confidence: 0.85` / `reliability_score: 0.80` as literals nothing ever
computed, rendered as percentages on the page and in the client-facing PDF.

**Tier 1 — batched processing (this scope).** `services/bulk_suggestions.py`
replaces one Claude call per transaction (each carrying the user's entire
~1 000-account chart) with **one call per batch of 25** that returns the account
**and** the explanation, so a processed row comes back complete instead of
categorised but blank. Rules held: never invent an account (names are matched
against the real chart, never fuzzy-matched); never guess when the AI is offline
(returns nothing, so nothing is applied — the batch path previously consumed
`PredictiveFeatures`' SequenceMatcher fallback, whose ratio could clear the 0.85
gate); salvage a truncated reply row by row; write an account only into an empty
slot; write an explanation only into an empty slot, tagged with the new
`SOURCE_AI` so the books always show a machine wrote it, and
`save_explanation` refuses to let it overwrite anything a person wrote.

**Tier 2 — history first (this scope).** `services/history_matching.py` makes
the practice's own past treatment the FIRST signal, ahead of any AI call: what
this firm filed a payee under last month is free, instant, deterministic, and
consistent month to month. `normalize_description()` reduces an SA narration to
its payee by dropping every token containing a digit (references, dates, card
fragments), so "Magtape Credit Medihelp Smh0363383 20210204" and next month's
equivalent share one key; matching is an O(1) dict lookup against an index
built once per batch, replacing the old Recall's O(n) SequenceMatcher scan per
keystroke. Only rows with no precedent are sent to the model, so a recurring
payee costs nothing and the system gets more automatic the more the accountant
works. Ambiguity is refused rather than averaged: a payee historically split
across accounts returns a confidence below any auto-apply gate so a human
decides, and only rows carrying BOTH an account and an explanation count as
settled practice. A statement never teaches itself (`exclude_file_id`), so one
early mistake cannot propagate through the rest of the file.

**Tier 3 — no button (this scope).** `services/auto_process.py` starts the
categorise/explain pass the moment a statement is imported, from BOTH import
paths, so the accountant opens Analyze Data to find only the exceptions waiting
rather than a button to press. It runs **off-request on a daemon thread**: a
465-row statement is ~19 batched AI calls, and doing that inside the upload
request is exactly the mistake that made PDF extraction unusable for weeks —
gunicorn kills a slow worker from *outside* Flask, so no error handler runs and
the user sees a bare 500. The deploy runs `gthread` (3 workers × 4 threads), so
there are threads for it. Properties: never blocks the request; never crashes
the worker (every exception caught and logged); **idempotent**, since it only
fills empty slots, so a run cut short by a deploy can simply be re-run or
finished with the existing button; bounded by `MAX_BATCHES`; stops early when
no progress is possible (AI offline and no history) instead of spinning; and
switchable with `ANALEE_AUTOPROCESS_ON_IMPORT=0` for importing without spending
API credit.

**Tier 4 — leverage on what is left (this scope).**
`services/accountant_fanout.py` + "Apply to similar" on each analyze row: one
accountant decision is applied to every matching row on the statement.
Exceptions arrive in *families* (forty card purchases at one supermarket,
twelve identical debit orders), and deciding one then retyping it thirty-nine
times was the largest remaining piece of manual work. The client wizard already
had a fan-out (`services/client_erf.py`); the accountant — who does the
professional bulk of the work — had none, and the client version carries only
the explanation, never the account. Matching uses the same payee key as history
matching, so what the accountant fans out today is exactly what the system
recognises on its own next month. Refusals: a row **a person already decided**
(accountant or client) is never offered and never written, even if its id is
posted directly; ids are re-validated against file and user rather than
trusted; a foreign account is ignored rather than guessed around; a description
with no identifying payee fans out to nothing; bounded by `MAX_FANOUT`. It is
preview-then-confirm — the count is shown before anything is written.

**Tier 5 — the machine's work is visible (this scope).** Automation now writes
explanations at scale and every write was already tagged (`SOURCE_AI` for the
machine, accountant/client for people) — but the tag was **recorded and
displayed nowhere**, so an accountant had no way to tell a machine-written line
from their own. In a professional ledger that is not acceptable, and it makes
review impossible to target. Each row now carries an author badge (Analee / You
/ Client), the page summarises who explained what, and `?view=ai` shows **only**
what the machine wrote so its output can be spot-checked without re-reading the
statement. Corrections made there are kept and become next month's precedent
via history matching.

**The repo is RE-FROZEN with the automation work inside the freeze.** The
frozen rules apply to `services/bulk_suggestions.py`,
`services/history_matching.py`, `services/auto_process.py`,
`services/accountant_fanout.py` and the batch path exactly as to everything
else. The remaining ideas (wiring the dormant
keyword/rule engine — note its seeded rules are English personal-finance
categories that do not fit an SA business chart; a durable job queue that
survives a worker restart; bank feeds or email ingestion) each require Festus's
explicit, scoped re-open — or belong in the embedded `analee/` module in
`booksxpert`, which has real double-entry GL posting and so does not carry
standalone Analee's single-`account_id` limitation.

### Scoped re-open + re-freeze record (Festus, 2026-09-06) — THE AUTOMATION TIERS

SEVEN PRs were merged on 2026-09-06 (#106–#111 at 21:04, and #113 at 21:11)
**by the agent session, acting on Festus's instruction "Merge them all and
promote to main"**, under his GitHub account — which is why the merge commits
carry his name. Festus did **not** review them individually; the approval was
the blanket instruction, not a per-PR review. (Corrected 2026-09-07: an earlier
version of this entry said he merged them himself, overstating the human
scrutiny these changes received.) The seven: Tier 0
"unblock automation", "Refuse to show invented numbers as analysis", Tier 1
"one AI call per batch", Tier 2 "the practice's own history decides before the
model does", Tier 3 "importing a statement starts the work", Tier 4 "one
accountant decision, applied to the whole family", and Tier 5 "show who
decided each row, and let the machine's work be reviewed". Reviewed and
verified 2026-09-07.

**This work is inside the CAPABILITY freeze** — `services/analyze_processing.py`
IS the Analyze Data pipeline, `history_matching.py` is learn-from-the-past, and
`bulk_suggestions.py` is suggestion logic; the freeze covers "any module whose
job is to analyze, learn, or suggest". Festus's "merge them all and promote"
instruction is the approval; this entry is the record that was missing.

**What was CHANGED (the unfreeze scope):** `services/analyze_processing.py`,
`routes.py`, `templates/analyze.html`, `static/js/analyze/*`, plus five NEW
services — `bulk_suggestions.py`, `history_matching.py`, `auto_process.py`,
`accountant_fanout.py`, `client_explanation.py`.

**What stayed FROZEN and is untouched — machine-verified:**
`predictive_features.py`, `ai_utils.py`, `services/chart_of_accounts.py`,
`chart_seed_data.py`, `entity_chart_rules.py`, `entity_chart_schema.py`,
`utils/chart_of_accounts.py`, `reports/trial_balance_service.py`.
`protected_assets.py --check` passes; nothing in the lock drifted.

**Verified good (the reason this is worth having):**
- Two sources of FABRICATED CONFIDENCE were deleted — a hardcoded
  `overall_confidence: 0.85 / reliability_score: 0.80`, and a fallback that
  padded the suggestion list with arbitrary accounts at an invented
  `confidence: 0.5`. Same disease as the 2026-09-03 "Bank charges → Patents and
  Trademarks 0.42" report: never show an invented number as analysis.
- A real crash was fixed: `data.get('account_id', type=int)` — `dict.get()`
  takes no `type=` kwarg, so edits were not saving. That is Tier 0.
- Nothing removed: no route, no view function, no nav item, no menu.
- Full suite 331 passed / 0 failed (was 252 before the tiers).
- Tier 5 (#113) is PURE ADDITION: +218 lines, zero deletions, its own tests;
  protected_assets --check re-verified clean after it landed.

**⚠️ OPERATIVE WARNING — THESE TIERS ARE LIVE, NOT DARK.** Unlike every other
recent Analee change, most of this has no feature flag:
- `history_matching`, `bulk_suggestions`, `accountant_fanout` are called
  unconditionally — they change how Analee analyses the moment `main` deploys.
- `ANALEE_AUTOPROCESS_ON_IMPORT` shipped defaulting to `'1'` (ON) — importing a
  statement auto-started AI processing and spent Anthropic tokens without anyone
  asking. **Festus ruled it OFF on 2026-09-07 and the default is now `'0'`**, so
  it is dark like every other Analee capability. Set it to `1` to enable.

**On "Auto-process next 10" (checked, and it is HONEST):** the button label is
correct. `batchProcessor.js` still sends `batch_size: 10` and the route honours
it. `ANALYZE_BATCH_SIZE = 25` is only the server-side default for callers that
pass no size — in practice the auto-process-on-import path
(`auto_process.py` calls `process_transaction_batch` without a size), matching
`BULK_SUGGESTION_BATCH = 25`, one AI call per 25 rows. The frozen "10 at a time"
work loop is preserved as `ANALYZE_PAGE_SIZE = 10`.

**THE ENGINE IS RE-FROZEN** with these tiers inside the freeze. Any further
change to the analysis/learning/suggestion capability needs Festus's explicit,
scoped re-open, recorded here as this entry is.

### Scoped re-open + re-freeze record (Festus, 2026-09-07) — THE CLOSED-YEAR TRIAL BALANCE

Festus ("go ahead", 2026-09-07) re-opened `reports/trial_balance_service.py` —
a machine-locked chart/TB-core asset — for **ONE scope**: let the share link
and the xlsx export serve a financial year other than the current one (QA
register #6).

**Why.** `load_trial_balance` called `get_financial_year()` with no date, so
it always resolved to the year containing today. During AFS season (Mar–Aug
for a Feb year-end) THE ACCOUNTANTS received the *next* year's year-to-date
balance; before its wrong-year guard (Cursor #177 + its correction #178) that
balance was staged silently into the closed year's workspace. There was no
path at all for the year just closed.

**What changed in the frozen file — two things, both under the unfreeze:**
1. `load_trial_balance(user_id, *, as_at=None, year=None)`, a pass-through to
   `CompanySettings.get_financial_year(date=as_at, year=year)`. Both omitted →
   identical to before (locked by test).
2. **A latent defect, found by the first two-year test this loader ever had:**
   `_account_balance` summed EVERY transaction on the account, so only the
   *choice* of accounts was FY-scoped — the amounts were all-time. A balance
   "as at 28 Feb 2026" included April 2026. Now cumulative **up to and
   including the period end** (`t.date <= end_date`), the rule the
   financial-position report in the same module already applied. For the
   current year the end lies in the future, so the default output is
   byte-identical; for a closed year it is now honest.

**What changed outside the freeze (normal surface):** `reports/routes.py` — a
shared `_requested_period()` parser (`as_at=YYYY-MM-DD`, any date inside the
wanted year; or `financial_year=YYYY`, the start year, the selector the other
reports use) applied to the trial-balance page, the export and the share
endpoint; a malformed value is a 400 on the API and a flash on the page, never
the misleading "configure company settings" message. THE ACCOUNTANTS now
passes its workspace's own year-end as `as_at` on every fetch
(`fetch_analee_trial_balance(..., as_at=)`), so the two products agree on the
year without having to agree on how to label it.

**Untouched:** the analysis engine (`analyze_processing`, `bulk_suggestions`,
`history_matching`, `auto_process`, `accountant_fanout`,
`predictive_features`, `ai_utils`), the chart seed and rules,
`utils/chart_of_accounts.py`, `build_booksxperts_trial_balance_xlsx`,
`build_trial_balance_payload`, the share tokens.

**Open, deliberately, for Festus:** the balance is cumulative across ALL
earlier years for every account, income and expense included — the
pre-existing semantics, now merely bounded by the period end. Whether P&L
accounts should instead carry the year's *movement* only (true trial-balance
semantics; avoids double-counting prior years' income in THE ACCOUNTANTS' AFS
for a multi-year Analee client) is a money-semantics decision inside this
frozen file, not an agent's call. Single-year clients — the common case —
are unaffected either way.

Tests: `tests/test_trial_balance_transmission.py` (+3: closed year via `as_at`
and via `financial_year`; malformed `as_at` → 400; keyword selection with the
default unchanged). Full suite 337 passed; `protected_assets.py --check` clean
after re-lock. Re-locked with `protected_assets.py --authorized-by "Festus:
2026-09-07 …"` — the lock file carries the reason.

**THE FILE IS RE-FROZEN.** Any further change to it needs Festus's explicit,
scoped re-open, recorded here as this entry is.

### Scoped re-open + re-freeze record (Festus, 2026-09-11) — WHAT A YEAR'S TRIAL BALANCE MEANS

Festus ("Go ahead to fix these", 2026-09-11) re-opened
`reports/trial_balance_service.py` — a machine-locked chart/TB-core asset — for
**ONE scope**: the financial-year semantics left open by the 2026-09-07 entry
(QA register #13) and the account-selection defect that depends on them (#12).

**The question 09-07 left for Festus, and why it was answerable.** That entry
asked whether P&L accounts should carry the year's *movement* rather than a
cumulative total, and called it a money-semantics decision. Investigating it
properly this time removed the obstacle that had made it look risky: Analee's
transactions are **single-legged** — `bank_statements/services.py` and `routes.py`
each create ONE `Transaction` row per bank line, with one `account_id` — so there
is no contra entry, nothing balances debits against credits, and no
retained-earnings roll-forward is implied. (The page has always said so: *"a
cash-basis summary from categorised bank activity — not an accrual GL"*, and it
carries a "debits and credits do not match" warning.) The fear that movement-only
P&L would unbalance the trial balance was unfounded.

Two further facts settled it rather than leaving it to taste:
- the **income statement already scopes P&L by period** —
  `reports/routes.py` uses `Transaction.date.between(from_date, to_date)`. The
  trial balance was the report out of step, so this makes two reports agree;
- for a client whose data lies inside ONE financial year both rules give the
  **same number**, so the common case is arithmetically untouched (locked by
  `TestASingleYearClientIsUnaffected`).

**What changed in the frozen file — two things, both under the re-open:**
1. `_account_balance(account, start_date, end_date)` — **Income / Expenses** carry
   the movement inside the financial year; **Assets / Liabilities / Equity** stay
   cumulative to the period end, exactly as before. The discriminator is the
   chart's own five-value `category` vocabulary
   (`services/chart_seed_data.py`); anything unrecognised — a blank category, an
   older chart's value — falls to **cumulative**, so an account we cannot classify
   can never silently lose its prior years.
2. **Account selection (#12).** The query filtered the JOINED transactions table
   on `date >= start AND date <= end`, which turns an outer join into an effective
   INNER one: an account appeared only if it had activity *inside* the year, so a
   balance-sheet account carrying a prior-year balance with no current-year
   movement **disappeared from the trial balance while its balance was not
   zero** — a motor vehicle bought last year simply stopped existing. Selection is
   now by id through a distinct sub-select (so the row set cannot depend on how
   many transactions an account has), and a row is shown when it traded in the
   period **or** carries a balance into it.

**The row set only grows.** An account trading in the period still appears even
when it nets to zero (as `0.00`, as before); an account with no transactions at
all is still excluded, so the page does not render the whole ~1 000-line chart.
A dormant **P&L** account correctly stops appearing — under the new rule it has no
movement to report, which is the point.

**Untouched:** the analysis engine (`analyze_processing`, `bulk_suggestions`,
`history_matching`, `auto_process`, `accountant_fanout`, `predictive_features`,
`ai_utils`), the chart seed and rules, `utils/chart_of_accounts.py`,
`build_booksxperts_trial_balance_xlsx`, `build_trial_balance_payload`, the share
tokens, and `models.CompanySettings.get_financial_year` (its long-standing
December `start_year` convention is relied on by every other report — the
trial-balance selector now resolves through its date path instead, QA #11).

**Consequence Festus should know:** for a MULTI-YEAR client the trial balance
numbers change — that is the correction. THE ACCOUNTANTS will stop receiving prior
years' income and expenses in a closed-year pull. Single-year clients see no
change at all.

Tests: `tests/test_trial_balance_year_semantics.py` (16). Proven toothed —
restoring the cumulative rule and the inner-join selection fails 4 of them, while
the 12 safety twins keep passing. Full suite 371 → 387, 0 failures.
Re-locked with `protected_assets.py --authorized-by "Festus: 2026-09-11 …"`; the
lock file carries the reason.

**THE FILE IS RE-FROZEN.** Any further change to it needs Festus's explicit,
scoped re-open, recorded here as this entry is.

### Scoped re-open + re-freeze record (Festus, 2026-09-28) — THE TRIAL BALANCE IS DOUBLE ENTRY

Festus: *"the standalone trial balance decision (re-open the frozen file"* —
for ONE scope: `reports/trial_balance_service.py`, to fix the defect QA found
(income shown as Dr, expenses as Cr, no bank side, "DOES NOT BALANCE"; THE
ACCOUNTANTS imported R15 000 sales − R5 000 rent as a profit of −10 000).

**Why.** A Transaction is ONE bank-signed line (money in +) carrying the
account it was categorised to. The service summed that straight onto the
category, so every sign was the bank's, not the ledger's, and the bank leg
never existed. The 2026-09-11 record assumed this was harmless ("nothing here
balances debits against credits"); THE ACCOUNTANTS' import proved it was not.

**What changed in the frozen file:** each line in the period is posted as the
entry it is — bank **+amount**, categorised account **−amount** — so rows sum
to zero by construction. An uncategorised line (still on its bank, or with no
account) waits in the **Suspense Account** (`ca.900.000`). Earlier years'
income and expenses roll into **Retained Earnings** (`q.200.000`, else
`q.100.000`), so the #13 movement rule and the balance agree. Rows with no
Account behind them are `_SyntheticAccount` objects the page reads the same way.

**Where the bank comes from.** Categorising overwrites `Transaction.account_id`,
so the statement now records its bank: **`UploadedFile.bank_account_id`**
(additive nullable column; boot heal in `app.py` + migration `b7d2e9f4a1c3`),
set by the CSV path (`bank_statements/services.py`) and the PDF path
(`ocr/routes.py`). Older statements infer it — a line still stamped with a
bank-type account (`ca.810`/`ca.820`/`cl.810`), else the client's only bank in
use — and never guess between two banks: an unknowable bank goes to one named
row, `ca.810.000` "Bank (statement account not recorded)". A statement naming
another client's account is ignored (the account map is per user).

**Untouched:** the analysis engine, `predictive_features.py`, `ai_utils.py`,
the chart seed/rules/schema, `utils/chart_of_accounts.py`,
`build_booksxperts_trial_balance_xlsx`, `build_trial_balance_payload`, the share
tokens. Known limit: a transfer between two of the client's own banks that is
categorised on BOTH statements is counted twice — categorise one side only.

Tests: `tests/test_trial_balance_double_entry.py` (8), the OCR bank-recording
test, and the existing TB suites re-expressed with real bank-signed lines
(expected figures unchanged). Full suite 497 passed. Re-locked with
`protected_assets.py --authorized-by "Festus: 2026-09-28 …"`.

**THE FILE IS RE-FROZEN.**

### Admin approval before a trial balance goes to THE ACCOUNTANTS (Festus, 2026-09-28)

Festus: *"Approve before a standalone trial balance goes to THE ACCOUNTANTS."*
Every transmission path — the JSON API, the share link (minting AND fetching)
and Send TB — refuses with a plain message until an Analee administrator has
approved **these exact figures for this period** (`reports/tb_approval.py`,
`TrialBalanceApproval`). The approval is pinned to a fingerprint of the rows;
a recategorised line or a new statement makes it stale and the client must
request again. The client requests on the Trial Balance page ("Request approval
to send"); admins decide at `/admin/tb-approvals` (menu: TB Approvals). The
Excel download is a manual export and is NOT gated. Switch:
`ANALEE_TB_APPROVAL_REQUIRED` (default on). The frozen TB core is only called.
Tests: `tests/test_tb_approval_gate.py` (6).

### Scoped re-open + re-freeze record (Festus, 2026-09-30) — WHAT ASK ANALEE COUNTS AS WAITING

Festus: *"approve 1, 2, 5"* — item 1 re-opens ONE thing inside the capability
freeze: the queue of the iCountant / Ask Analee guided review
(`routes.icountant_interface`). It listed only lines with NO account, and both
import paths stamp the statement's bank on every line, so an imported statement
never appeared ("Nothing is waiting" every time). It now also lists lines whose
account is still a bank-type account (`BANK_LINK_PREFIXES`, read from the TB core
— called, not changed), and its processed count agrees. The review screen, the
suggestion machinery and how a choice is saved are unchanged. Items 2 (PDF import
offers/accepts bank-type accounts only) and 5 (Send TB carries the financial year
on screen) are ingress/egress, outside the freeze. Tests:
`tests/test_analee_approved_1_2_5.py` (8). `protected_assets.py --check` clean.

**THE ENGINE IS RE-FROZEN.**

### Scoped re-open + re-freeze record (Festus, 2026-10-07) — MONEY IN IS NEVER AN EXPENSE (work order #33)

Festus: *"Reopen Analee"* — for ONE scope: work order #33. The plan passed gate 1
with both approvers (Festus and Festie, 2026-10-07).

**The defect.** The rule "a receipt is never filed to an expense, a payment never
to income" lived only as a sentence in the AI prompt. Nothing checked the
answer, so a **+15,000** line came back **Salaries at 0.95**. That clears the 0.85
auto-apply gate, so "Auto-process next 10" would post it.

**What changed (the scope):** `services/bulk_suggestions.py` only.
- A new `_wrong_direction(row, account)` helper.
- After a suggested name is matched to the chart, money in meeting an
  **Expenses** account, or money out meeting an **Income** account, drops the
  account. The confidence becomes 0, the explanation is kept, the line stays open
  for a person, and one log line is written.
- Assets, Liabilities and Equity go either way (transfers, loans, owner money)
  and are never refused. Neither is a zero or unreadable amount. The category is
  matched ignoring case.

**Untouched:** `history_matching.py`, `auto_process.py`, `accountant_fanout.py`,
`analyze_processing.py`, `predictive_features.py`, `ai_utils.py`, the chart seed,
rules and schema, and `reports/trial_balance_service.py`.
`protected_assets.py --check` is clean, and no re-lock is needed
(`bulk_suggestions.py` is policy-frozen, not in the machine lock).

**Noted, NOT changed:** the history path can still apply a payee's past expense
account to a refund (money in). That is a separate, smaller risk inside the
freeze, and needs its own ruling.

Tests: `tests/test_wo33_direction_guard.py` (12; 3 fail without the guard).

**THE ENGINE IS RE-FROZEN.**

### Scoped re-open + re-freeze record (Keith for the Chairman, 2026-12-06) — AN EMPTY EXPLANATION (Work #11038)

Keith Modise, General Manager, carrying the Chairman's authority (work-orders
#595, comment 7457406673): *"Re-open the Analyze Data work loop's explanation
save for Work #11038 only (empty explanation stored as '' not NULL), then
re-freeze."*

**The defect.** Clearing a line's explanation in the Analyze Data work loop set
`explanation_source = None`. The column is `nullable=False, default=''`
(`models.py:224`), so the commit raised `NOT NULL constraint failed` and the
save answered 500.

**What changed (the scope):** one line in `routes.py`
`_save_accountant_explanation`: an empty explanation now stores
`explanation_source = ''`. That function is the save path of the work loop
(`save_transaction`, `update_explanation`), which is why the change needed a
named re-open even though the machine lock does not cover it.

**Untouched:** every engine service (`analyze_processing`, `bulk_suggestions`,
`history_matching`, `auto_process`, `accountant_fanout`, `predictive_features`,
`ai_utils`), the chart and TB core. `protected_assets.py --check` is clean, and
no re-lock was needed. Tests: `tests/test_wo11038_empty_explanation_save.py`
(2; both fail with `assert 500 == 200` on the previous code). Merged as
AnaleeOriginal#163 (`26648be7`) on Ezra's Gate 2 (7457286117).

**THE ENGINE IS RE-FROZEN.**

### Scoped re-open + re-freeze record (Festus, 2026-12-06) — THE SIMILARITY TIERS IN HISTORY MATCHING (Work #11289)

Festus, the Chairman, set the design in his own words (recorded on work-orders
#616): *"There was a percentage of similarities: 75% direct similarities and
85% semantics similarities."* The same day he assigned the build: *"Can you
issue Work #11289 to Ezra right now; to make it a priority"*, and, asked what
he wanted changed, chose **"Ezra builds it now"**. That is the named re-open for
ONE scope: the history leg of the Analyze Data batch path. It also sets aside,
for this order only, the 5 Dec arrangement that Cursor builds and Ezra audits;
the audit of this build is Keith's.

**The gap.** History matching was EXACT after normalisation. A payee worded a
little differently next month ("Checkers Sandton City" after "Checkers
Sandton") missed the practice's own precedent and fell through to the paid AI
leg.

**What changed (the scope):**
- `services/history_matching.py`. Exact match stays first, unchanged. A row
  that misses it is tried on two routes:
  - **Direct, >= 75%**: text similarity of the payee keys
    (`difflib.SequenceMatcher`, written fresh; nothing is copied from the
    `randtechusa/AnaleeOriginal` reference). A candidate must also be
    token-compatible (every word of the shorter key has a close partner in the
    other), because whole-narration similarity is dominated by bank
    boilerplate: "card purchase engen sandton" scores above 0.75 against "card
    purchase checkers sandton" and is a different payee.
  - **Semantic, >= 85%**: the model's judgement of which known payee an unknown
    one is. ONE call per batch over the distinct payee keys, cached, never
    offline guessing. It spends AI credit, so it ships **dark** behind
    `ANALEE_SEMANTIC_HISTORY` (default off).
- **The unambiguity guard, both routes.** A similarity match is offered at 0.86
  (just above the 0.85 auto-apply gate) and never above the matched payee's own
  confidence. If the candidates point to different accounts, or the matched
  payee is genuinely split, the row is surfaced at 0.40 and never auto-applied.
  The work order #33 direction rule applies (money in never lands on an
  expense account).
- `services/analyze_processing.py` (`process_transaction_batch` only): calls
  the semantic route for rows still unmatched, and each result now says which
  route decided it (`match`: exact, direct or semantic), how alike
  (`similarity`), and the payee on file (`matched_payee`).

**Untouched:** `bulk_suggestions.py` (its `RowSuggestion`, `_wrong_direction`,
`_parse_reply` and `_clamp_confidence` are CALLED, not changed),
`auto_process.py`, `accountant_fanout.py`, `predictive_features.py`,
`ai_utils.py`, the chart seed, rules and schema, and
`reports/trial_balance_service.py`. `protected_assets.py --check` is clean, and
no re-lock is needed (none of the changed files is in the machine lock). No
schema change, no route, menu, template or button change.

**To do when Work #11287 lands:** the semantic route should also sit behind
that order's per-user switch, so it never spends without the user asking.

Tests: `tests/test_wo11289_similarity_tiers.py` (19; 15 fail on the previous
code, the other 4 are "must not match" guards; each safeguard
is proven by a mutation that makes its test fail).

**THE ENGINE IS RE-FROZEN.**

### Scoped re-open + re-freeze record (Chairman, 23 Dec 2026 — work-orders funnel #934) — ANALYSE COMPLETION BANNER TRUTH (Work #11009 / #11042)

The Chairman granted a **named re-open** of `services/analyze_processing.py`
for **Work #11009 ONLY** (Keith dispatch, 23 Dec 2026; funnel #934 comment
8007125066). **Re-freeze on merge** — this entry is the audit record; the
engine is inside the capability freeze again once the order lands on
`develop`.

**The defect (cure round 2).** Round 1 recounted `remaining` from
`count_unprocessed_transactions` on non-empty batches, but an **extra empty**
batch at an advanced offset still returned `remaining: 0` and
`has_more: False`, so `batchProcessor.js` showed *"Done — every transaction
was placed"* while 1–12 lines still lacked an account or explanation and the
review link stayed hidden.

**What changed (the scope):** `process_transaction_batch` in
`services/analyze_processing.py` only — counting semantics, no explanation
auto-filling (Keith Part 2 ruling).
- Empty batch: `remaining` = `total_unprocessed`; `has_more` =
  `next_offset < remaining` (with `next_offset` = request offset).
- Non-empty batch: `has_more` = `next_offset < remaining` where `remaining`
  is the post-commit engine recount (unchanged from round 1).

**Untouched:** `bulk_suggestions.py`, `history_matching.py`, `auto_process.py`,
`accountant_fanout.py`, `predictive_features.py`, `ai_utils.py`, the chart/TB
core, routes, templates, menus. Semantic-matching switch and auto-process
default unchanged.

Tests: `tests/test_wo11009_analyze_banner.py` (round 1 retained; round 2 adds
whole-run banner loop + empty-batch mutation; three shape tests now pin
`has_more` false when the offset window has caught up while rows remain).

**THE ENGINE IS RE-FROZEN ON MERGE** — until this PR merges, agents treat
`analyze_processing.py` as open **only** for Work #11009.

### Scoped re-open + re-freeze record (Chairman's Option A, 21 Dec 2026; built 22 Dec) — FINANCIAL INSIGHTS CONTRACT AND HONESTY (Work #11377)

The Chairman adopted Option A on 21 Dec 2026, as recorded by Keith Modise (GM)
in the build dispatch (work-orders #851, comment 7948676659). The named re-open
is the plan's §10.1.3, for this order only.

**What changed inside `ai_insights.py`** (only `generate_insights`, its
narrative `messages.create` call and the fallback returns): a four-section
prompt; `narrative_stop_reason` returned on every path; the description read
with `.get`. Output ceilings (300/500) and call count are unchanged, and no
`temperature` is sent.

**Outside it:** `utils/insights_contract.py` (new: section parser, completeness
and badge), `utils/insights_display.py`, `routes.py` (page and API use the
contract; the first-200-characters fallback is gone) and
`templates/financial_insights.html` (badges and banners).

**Untouched:** `predictive_features.py`, `ai_utils.py`, the analysis services,
the chart seed and rules, `reports/trial_balance_service.py`.
`protected_assets.py --check` is clean and no re-lock was needed.

Tests: `tests/test_wo11377_insights_truncation.py`. Merged as AnaleeOriginal#229
(`9f397dfe`) on Keith's merge word 7955319377 after Ezra's Gate 2 (7954970644).

**THE ENGINE IS RE-FROZEN.**

---

## PROTECTED ASSETS — FROZEN (do not touch without Festus's explicit approval)

The **chart of accounts** (and the trial-balance core) is frozen and machine-
enforced — a critical asset Festus has lost before. Do NOT change these as a side
effect of another task; only a deliberate, Festus-approved re-freeze lands a
change.

Frozen: `services/chart_of_accounts.py`, `services/chart_seed_data.py`,
`services/entity_chart_rules.py`, `services/entity_chart_schema.py`,
`utils/chart_of_accounts.py`, `reports/trial_balance_service.py`.

Enforcement: `protected_assets.py` + `protected_assets.lock.json` +
`tests/test_protected_assets_lock.py` fail the build if any frozen asset drifts
(`python protected_assets.py --check` is the CLI gate). To land an APPROVED
change: `python protected_assets.py --authorized-by "Festus: <reason>"` then
commit the new lock. Full policy: `docs/PROTECTED_ASSETS.md`.

---

## Company development workflow (standing — Festus, 2026-05-17)

**Mandatory for every coding task. No step skipped.** The corporation-wide
authoritative copy lives in `autonomusFV/CLAUDE.md`.

| Step | Name | What the agent does |
|------|------|---------------------|
| 1 | **Planning Audit** | Inspect current state, dependencies, callers, and contracts that must be preserved. No guesses — file paths and shapes must be verified in the repo. |
| 2 | **Change-Impact Audit** | After drafting the plan, assess blast radius: routes/menus/features affected, migrations, runtime implications. Revise the plan until side effects are understood and controlled. |
| 3 | **Present Plan** | Present the plan to Festus with both audits stated explicitly. **Wait for approval** — no implementation begins without it. |
| 4 | **Implement** | Execute on a feature branch off **`develop`** only. One logical change per commit; avoid broad refactors inside a fix. |
| 5 | **Test** | Run targeted tests and checks. No success claims without evidence. Mark uncertain claims with `?`. |
| 6 | **Post-Engagement Audit** | Verify the task goal was met and nothing existing was damaged (imports, routes, menus, contracts). Report what was validated and what could not be validated here. |
| 7 | **Merge Control** | Open PR → **`develop`** only. **Festus decides** when to merge and when `develop` → `main` promotion happens — never by the agent without his explicit approval. |
| 8 | **Final Status** | Close every task with one of: **READY** / **READY WITH RISKS** / **NOT READY** — with brief justification. |

The three audits in steps 1, 2, and 6 are non-negotiable even under an
autonomous directive (see below).

**Honesty is non-negotiable.** Do not describe work as complete before
verification finishes.

## Git branches & pull requests (standing — Festus, 2026-06-28)

**Agents must NEVER open a PR against `main`.** All agent work targets
**`develop` only**.

Promotion flow:
1. Agent opens PR → **`develop`** (draft or ready, per instruction).
2. Festus reviews, merges, and tests on **`develop`** (e.g. Railway staging).
3. Only after Festus is satisfied does **`develop` → `main`** promotion happen —
   never by the agent without Festus's explicit approval.

Rules:
- **Do not** set `base_branch: main` on PRs.
- **Do not** push feature branches intended to merge straight into `main`.
- **Do** branch off `develop` using `cursor/<descriptive-name>-<suffix>`.
- If work was accidentally merged to `main` first, **stop** and report it to
  Festus; land the same changes on `develop` via a proper PR — do not repeat
  direct-to-main merges.

## Autonomous Directive (standing — non-negotiable)

When Festus issues an **autonomous directive** ("go on autonomously", "just do
it", "only ask what you cannot decide", etc.), that autonomy is **always
contingent on the Company Development Workflow above** — autonomy **never**
waives any step, especially the Planning Audit (1), Change-Impact Audit (2), and
Post-Engagement Audit (6).

**Each time Festus issues an autonomous directive, the agent MUST restate this
contingency in the reply** — this restatement is a rule, not a courtesy.

Operating under an autonomous directive means:
- **Do** proceed and decide what can be decided from the code or sensible defaults.
- **Still always** run the full workflow (audits in steps 1, 2, and 6 on every
  change) so existing application wins are not damaged.
- **Still** branch off `develop`, PR to `develop` only, and **never** promote
  `develop` → `main` without Festus's explicit approval.
- **Stop and ask only** for questions/decisions that genuinely cannot be made
  without Festus.

## Chart reconciliation with BooksXperts (trial-balance handoff)

Analee exports a trial balance that BooksXperts imports **by account link**; the
matched account's subcategory drives AFS classification. A guard keeps the two
charts reconciled: `services/chart_reconciliation.py` +
`reconciliation/booksxperts_chart_reference.json` +
`tests/test_chart_reconciliation.py` fail the build if Analee emits a link
BooksXperts lacks (→ suspense) or classifies a shared link differently
(→ misclassified). When BooksXperts' chart changes (Festus-approved), regenerate
the reference with `scripts/refresh_booksxperts_chart_reference.py`. Full detail:
`docs/CHART_RECONCILIATION.md`.
