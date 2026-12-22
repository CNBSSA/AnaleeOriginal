"""Reconcile bank money in with ledger income buckets (Work #11031)."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

from services.analyze_processing import _account_link_is_bank

_INCOME = 'Income'
_NON_BANK_CATEGORIES = frozenset({'Assets', 'Liabilities', 'Equity'})

# Display only — bucket key ``deposits_still_on_bank_account`` unchanged.
BANK_STAMP_BUCKET_LABEL = (
    'Deposits in the bank-stamped split (bank-type account lines; may be categorised)'
)


def _row_category(row: Mapping[str, Any]) -> str:
    return str(row.get('category') or '').strip()


def _row_link(row: Mapping[str, Any]) -> str:
    return str(row.get('account_link') or '').strip()


def deposit_buckets_from_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """Split FY deposit lines into income-coded, bank-stamped, and other asset/loan."""
    income = bank = asset = 0.0
    for row in rows:
        amount = float(row.get('amount') or 0)
        if amount <= 0:
            continue
        category = _row_category(row)
        link = _row_link(row)
        if category == _INCOME:
            income += amount
        elif _account_link_is_bank(link):
            bank += amount
        elif category in _NON_BANK_CATEGORIES and link and not _account_link_is_bank(link):
            asset += amount
        elif category in _NON_BANK_CATEGORIES:
            asset += amount
        else:
            bank += amount
    bank_money_in = income + bank + asset
    return {
        'bank_money_in': round(bank_money_in, 2),
        'deposits_categorised_to_income': round(income, 2),
        'deposits_still_on_bank_account': round(bank, 2),
        'deposits_categorised_to_non_bank_asset_or_loan': round(asset, 2),
    }


def deposit_buckets_from_transactions(transactions) -> Dict[str, float]:
    """``Transaction`` ORM rows with ``account`` loaded."""
    rows = []
    for t in transactions:
        link = ''
        category = ''
        if t.account is not None:
            link = t.account.link or ''
            category = t.account.category or ''
        rows.append({
            'amount': float(t.amount),
            'category': category,
            'account_link': link,
        })
    return deposit_buckets_from_rows(rows)


def format_income_bridge_for_prompt(
    *,
    ledger_income: float,
    buckets: Mapping[str, float],
) -> str:
    """Human-readable reconciliation block for insights / chat prompts."""
    inc = float(buckets['deposits_categorised_to_income'])
    bank = float(buckets['deposits_still_on_bank_account'])
    asset = float(buckets['deposits_categorised_to_non_bank_asset_or_loan'])
    money_in = float(buckets['bank_money_in'])
    return (
        'Ledger income vs bank money in (NOT a discrepancy — different scopes):\n'
        f'- Ledger / categorised income (income accounts): R{ledger_income:,.2f}\n'
        f'- Bank money in (all deposit lines in this period): R{money_in:,.2f}\n'
        f'- Deposits categorised to income accounts: R{inc:,.2f}\n'
        f'- {BANK_STAMP_BUCKET_LABEL}: R{bank:,.2f}\n'
        f'- Deposits categorised to non-bank assets / loans: R{asset:,.2f}\n'
        f'- Bank money in = income deposits + bank-stamped + non-bank asset/loan '
        f'(R{inc:,.2f} + R{bank:,.2f} + R{asset:,.2f} = R{money_in:,.2f})\n'
    )