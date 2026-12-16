"""Caller-side trial-balance metrics for dashboard and reports (Work #11025).

Calls the locked ``load_trial_balance`` service; never reimplements TB math.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional

from models import Account, CompanySettings
from reports.routes import (
    ASSET_CATEGORY,
    EXPENSE_CATEGORY,
    INCOME_CATEGORY,
    _account_category,
)
from reports.trial_balance_service import (
    BANK_LINK_PREFIXES,
    SUSPENSE_LINK,
    SUSPENSE_NAME,
    load_trial_balance,
)
from services.workspace_fy import bounds_for_fy_start


def _link_is_bank(link: str) -> bool:
    prefix = (link or '').strip()
    return any(prefix.startswith(p) for p in BANK_LINK_PREFIXES)


def trial_balance_metrics_for_fy(
    user_id: int,
    company_settings: CompanySettings | None,
    start_year: int,
) -> Dict[str, Any]:
    """Income, expenses, net and bank balances for one financial year."""
    bounds = bounds_for_fy_start(company_settings, start_year)
    end_inclusive = bounds['end_inclusive']
    try:
        ctx = load_trial_balance(user_id, as_at=end_inclusive)
    except ValueError:
        return {
            'total_income': 0.0,
            'total_expenses': 0.0,
            'net': 0.0,
            'bank_balances_by_link': {},
            'suspense_liability': 0.0,
            'suspense_asset': 0.0,
            'ctx': None,
        }

    amounts_by_link = {row.link: row.amount for row in ctx.rows}
    link_to_category = {
        acct.link: _account_category(acct) for acct in ctx.accounts
    }

    total_income = Decimal('0')
    total_expenses = Decimal('0')
    bank_balances: Dict[str, float] = {}

    for link, amount in amounts_by_link.items():
        category = link_to_category.get(link, '')
        if category == INCOME_CATEGORY:
            total_income += -amount
        elif category == EXPENSE_CATEGORY:
            total_expenses += amount
        if category == ASSET_CATEGORY and _link_is_bank(link):
            bank_balances[link] = float(amount)

    suspense_amount = amounts_by_link.get(SUSPENSE_LINK, Decimal('0'))
    # TB suspense mirrors open bank lines: credit suspense (negative amount) is a
    # liability; debit suspense (positive) is an asset. Each side nets in net assets.
    suspense_liability = float(-suspense_amount) if suspense_amount < 0 else 0.0
    suspense_asset = float(suspense_amount) if suspense_amount > 0 else 0.0

    return {
        'total_income': float(total_income),
        'total_expenses': float(total_expenses),
        'net': float(total_income - total_expenses),
        'bank_balances_by_link': bank_balances,
        'suspense_liability': suspense_liability,
        'suspense_asset': suspense_asset,
        'suspense_name': SUSPENSE_NAME,
        'ctx': ctx,
    }


def _activity_row(link: str, name: str, category: str, amount: Decimal) -> Dict[str, Any]:
    """One Account Activity line from a TB-signed amount (debit +, credit −)."""
    amount = Decimal(str(amount))
    debits = float(amount) if amount > 0 else 0.0
    credits = float(-amount) if amount < 0 else 0.0
    return {
        'link': link,
        'name': name,
        'category': category or '',
        'debits': debits,
        'credits': credits,
        'balance': float(amount),  # == debits - credits; TB signed
    }


def account_activity_rows_for_fy(
    user_id: int,
    company_settings: CompanySettings | None,
    start_year: int,
    *,
    metrics: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Account Activity rows that tell the same story as the TB for ``start_year``.

    Dr/Cr follow the locked TB sign convention (income credit, expenses debit,
    bank movements on the bank leg, Suspense at its TB amount and side). Chart
    accounts are preserved; TB-only synthetics (e.g. Suspense) are added when
    present. Never reimplements TB math — reads amounts from
    ``trial_balance_metrics_for_fy`` / ``load_trial_balance`` only.

    Pass ``metrics`` when the caller already has a
    ``trial_balance_metrics_for_fy`` result for this FY (avoids a second load).
    """
    if metrics is None:
        metrics = trial_balance_metrics_for_fy(
            user_id, company_settings, start_year)
    ctx = metrics.get('ctx')
    amounts_by_link: Dict[str, Decimal] = {}
    holders_by_link: Dict[str, Any] = {}
    if ctx is not None:
        amounts_by_link = {row.link: row.amount for row in ctx.rows}
        for acct in ctx.accounts:
            holders_by_link[getattr(acct, 'link', '')] = acct

    chart_accounts = (
        Account.query.filter_by(user_id=user_id).order_by(Account.link).all()
    )
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for account in chart_accounts:
        amount = amounts_by_link.get(account.link, Decimal('0'))
        rows.append(_activity_row(
            account.link, account.name, account.category or '', amount))
        seen.add(account.link)

    for link, amount in amounts_by_link.items():
        if link in seen:
            continue
        holder = holders_by_link.get(link)
        name = getattr(holder, 'name', None) or (
            SUSPENSE_NAME if link == SUSPENSE_LINK else link)
        category = _account_category(holder) if holder is not None else (
            ASSET_CATEGORY if link == SUSPENSE_LINK else '')
        rows.append(_activity_row(link, name, category, amount))
        seen.add(link)

    rows.sort(key=lambda r: r['link'])
    return rows
