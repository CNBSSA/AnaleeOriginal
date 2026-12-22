"""Bank-type accounts for CSV/Excel statement upload (WO #11007).

Uses the same BANK_LINK_PREFIXES vocabulary as the trial balance core and PDF
import so every ingress path agrees on what counts as a bank account. The frozen
TB module is only imported for those constants — never modified here.
"""
from __future__ import annotations

import logging
from typing import List, Sequence, Tuple

from sqlalchemy import or_

from models import Account, db
from reports.trial_balance_service import BANK_LINK_PREFIXES

logger = logging.getLogger(__name__)


def ensure_entity_chart_for_upload(user_id: int) -> None:
    """Backfill the entity chart when settings exist but no accounts were provisioned.

    Mirrors the auto-provision on Charts of Accounts (routes.settings) so upload
    is not blocked after entity type was saved without a chart row copy.
    """
    try:
        from services.entity_chart_rules import provision_chart_if_missing

        provision_chart_if_missing(user_id)
    except Exception as exc:
        logger.warning('Chart backfill on bank-statement upload failed: %s', exc)
        try:
            db.session.rollback()
        except Exception:
            pass


def query_user_bank_accounts(user_id: int) -> List[Account]:
    """Active ledger accounts that can receive a bank statement import."""
    if not BANK_LINK_PREFIXES:
        return []
    try:
        return (
            Account.query.filter_by(user_id=user_id, is_active=True)
            .filter(or_(*[Account.link.like(f'{prefix}%') for prefix in BANK_LINK_PREFIXES]))
            .order_by(Account.link, Account.name)
            .all()
        )
    except Exception as exc:
        logger.error('Could not load bank accounts for user %s: %s', user_id, exc)
        try:
            db.session.rollback()
        except Exception:
            pass
        return []


def bank_account_select_choices(accounts: Sequence[Account]) -> List[Tuple[str, str]]:
    """WTForms SelectField choices — string ids for stable HTML/API round-trip."""
    return [(str(acc.id), f'{acc.link} - {acc.name}') for acc in accounts]