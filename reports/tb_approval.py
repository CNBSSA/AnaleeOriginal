"""Admin approval before a standalone trial balance leaves Analee.

Festus, 2026-09-28: *"Approve before a standalone trial balance goes to THE
ACCOUNTANTS."* Every transmission path — the authenticated JSON API, the
24-hour share link (minting AND fetching) and the one-click Send TB — refuses
unless an Analee administrator has approved THIS trial balance for THIS
period. The Excel download is a manual export and is not gated.

An approval is pinned to a fingerprint of the rows it approved. If a line is
recategorised or a statement imported after approval, the fingerprint no
longer matches and the trial balance must be approved again — an approval can
never silently cover numbers nobody looked at.

The frozen ``trial_balance_service`` is only CALLED here, never changed.
Switch: ``ANALEE_TB_APPROVAL_REQUIRED`` (default on; ``0`` disables the gate).
"""
from __future__ import annotations

import hashlib
import os
from datetime import datetime

from models import CompanySettings, TrialBalanceApproval, User, db

STATUS_REQUESTED = 'requested'
STATUS_APPROVED = 'approved'
STATUS_DECLINED = 'declined'

NOT_APPROVED_MESSAGE = (
    'This trial balance has not been approved for sending. Request approval on '
    'the Trial Balance page; an Analee administrator approves it, and then it '
    'can go to THE ACCOUNTANTS.')
STALE_MESSAGE = (
    'This trial balance has changed since it was approved. Request approval '
    'again so an administrator can look at the current figures.')


class ApprovalRequired(ValueError):
    """Raised by ``require_approval`` when the trial balance may not be sent."""


def enabled() -> bool:
    return os.environ.get('ANALEE_TB_APPROVAL_REQUIRED', '1').strip().lower() not in (
        '0', 'false', 'no', 'off')


def _period_end(ctx):
    return CompanySettings.financial_year_period_end_inclusive(ctx.end_date)


def fingerprint(ctx) -> str:
    """A stable digest of what the trial balance says for its period."""
    h = hashlib.sha256()
    h.update(_period_end(ctx).strftime('%Y-%m-%d').encode())
    for row in sorted(ctx.rows, key=lambda r: r.link):
        h.update(f'|{row.link}={row.amount:.2f}'.encode())
    return h.hexdigest()


def latest(user_id: int, period_end) -> TrialBalanceApproval | None:
    return (TrialBalanceApproval.query
            .filter_by(user_id=user_id, period_end=_as_date(period_end))
            .order_by(TrialBalanceApproval.id.desc())
            .first())


def deciding_user_id() -> int | None:
    """Who may approve/decline while viewing this company's trial balance.

    An accountant working inside a client workspace is signed in as the
    workspace ``User`` (never ``is_admin``). The practice owner who opened the
    workspace is stored in ``session['practice_return_uid']``; when that
    account is an Analee administrator, it may decide here without leaving the
    client workspace.
    """
    from flask import session
    from flask_login import current_user

    if current_user.is_authenticated and current_user.is_admin:
        return int(current_user.id)
    raw = session.get('practice_return_uid')
    if raw is None:
        return None
    accountant = User.query.get(int(raw))
    if (accountant is None or accountant.is_deleted
            or not accountant.is_admin):
        return None
    return int(accountant.id)


def actor_can_decide() -> bool:
    return deciding_user_id() is not None


def status_for(user_id: int, ctx) -> dict:
    """What the Trial Balance page shows: state + the record behind it."""
    from flask import has_request_context

    record = latest(user_id, _period_end(ctx))
    if record is None:
        state = 'none'
    elif record.status == STATUS_APPROVED:
        state = 'approved' if record.tb_fingerprint == fingerprint(ctx) else 'stale'
    elif record.status == STATUS_REQUESTED:
        state = 'requested' if record.tb_fingerprint == fingerprint(ctx) else 'stale'
    else:
        state = 'declined'
    can_decide = actor_can_decide() if has_request_context() else False
    return {
        'state': state,
        'record': record,
        'required': enabled(),
        'can_decide': can_decide,
    }


def is_approved(user_id: int, ctx) -> bool:
    record = latest(user_id, _period_end(ctx))
    return (record is not None and record.status == STATUS_APPROVED
            and record.tb_fingerprint == fingerprint(ctx))


def require_approval(user_id: int, ctx) -> None:
    """Raise ``ApprovalRequired`` unless this exact trial balance is approved."""
    if not enabled():
        return
    record = latest(user_id, _period_end(ctx))
    if record is not None and record.status == STATUS_APPROVED:
        if record.tb_fingerprint == fingerprint(ctx):
            return
        raise ApprovalRequired(STALE_MESSAGE)
    raise ApprovalRequired(NOT_APPROVED_MESSAGE)


def request_approval(user_id: int, ctx, *, requested_by: int) -> TrialBalanceApproval:
    """Record a request for the current figures (idempotent for identical ones)."""
    record = latest(user_id, _period_end(ctx))
    fp = fingerprint(ctx)
    if record is not None and record.tb_fingerprint == fp and record.status in (
            STATUS_REQUESTED, STATUS_APPROVED):
        return record
    record = TrialBalanceApproval(
        user_id=user_id,
        period_end=_as_date(_period_end(ctx)),
        period_start=_as_date(ctx.start_date),
        tb_fingerprint=fp,
        row_count=len(ctx.rows),
        total_debits=float(ctx.total_debits),
        total_credits=float(ctx.total_credits),
        status=STATUS_REQUESTED,
        requested_by=requested_by,
        requested_at=datetime.utcnow(),
    )
    db.session.add(record)
    db.session.commit()
    return record


def decide(record: TrialBalanceApproval, *, admin_id: int, approve: bool,
           note: str = '') -> TrialBalanceApproval:
    record.status = STATUS_APPROVED if approve else STATUS_DECLINED
    record.decided_by = admin_id
    record.decided_at = datetime.utcnow()
    record.note = (note or '')[:500]
    db.session.commit()
    return record


def _as_date(value):
    return value.date() if isinstance(value, datetime) else value
