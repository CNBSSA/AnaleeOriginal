"""Caller-side trial-balance metrics for dashboard and reports (Work #11025).

Calls the locked ``load_trial_balance`` service; never reimplements TB math for
balances. Account Activity Debits/Credits accumulate the locked service's own
posting legs (via its exported helpers) so gross movements agree the TB balance
to the cent without editing the locked file.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Tuple

from sqlalchemy import and_

from models import Account, CompanySettings, Transaction, in_financial_period
from reports.routes import (
    ASSET_CATEGORY,
    EXPENSE_CATEGORY,
    INCOME_CATEGORY,
    _account_category,
)
from reports.trial_balance_service import (
    BANK_LINK_PREFIXES,
    RETAINED_LINKS,
    RETAINED_NAME,
    SUSPENSE_LINK,
    SUSPENSE_NAME,
    UNRECORDED_BANK_LINK,
    UNRECORDED_BANK_NAME,
    _SyntheticAccount,
    _first_by_link,
    _is_bank,
    _is_profit_or_loss,
    _quantize,
    _statement_banks,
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


def _gross_postings_by_link(
    user_id: int,
    start_date,
    end_date,
) -> Tuple[Dict[str, Decimal], Dict[str, Decimal], Dict[str, Any]]:
    """Gross Debits/Credits per link, mirroring locked ``load_trial_balance`` posts.

    Reuses the locked service's bank-inference and posting determinants
    (``_statement_banks``, ``_is_bank``, ``_is_profit_or_loss``, ``_first_by_link``,
    synthetics). Does not edit the locked file. Each post amount contributes to
    Debits (positive) or Credits (absolute of negative); Debits − Credits equals
    the TB signed balance for that link.
    """
    transactions = (
        Transaction.query.filter(
            and_(Transaction.user_id == user_id, Transaction.date < end_date))
        .order_by(Transaction.id)
        .all()
    )
    accounts_by_id = {a.id: a for a in Account.query.filter_by(user_id=user_id).all()}
    accounts_by_link = {a.link: a for a in accounts_by_id.values()}
    banks = _statement_banks(user_id, transactions)
    suspense = _first_by_link(accounts_by_link, (SUSPENSE_LINK,), SUSPENSE_NAME, 'Assets')
    retained = _first_by_link(accounts_by_link, RETAINED_LINKS, RETAINED_NAME, 'Equity')
    unrecorded_bank = _SyntheticAccount(
        link=UNRECORDED_BANK_LINK, name=UNRECORDED_BANK_NAME, category='Assets')

    debits: Dict[str, Decimal] = {}
    credits: Dict[str, Decimal] = {}
    holders: Dict[str, Any] = {}

    def post(holder, amount: Decimal) -> None:
        link = holder.link
        holders[link] = holder
        if amount > 0:
            debits[link] = debits.get(link, Decimal('0')) + amount
        elif amount < 0:
            credits[link] = credits.get(link, Decimal('0')) + abs(amount)

    for t in transactions:
        amount = Decimal(str(t.amount))
        in_period = in_financial_period(t.date, start_date, end_date)
        category = accounts_by_id.get(t.account_id)
        bank = banks.get(t.file_id)
        if bank is None:
            bank = category if category is not None and _is_bank(category) \
                else unrecorded_bank
        if category is None or getattr(category, 'link', None) == bank.link:
            category = suspense
        post(bank, amount)
        if _is_profit_or_loss(category) and not in_period:
            post(retained, -amount)
        else:
            post(category, -amount)

    # Quantize once per link so Debits − Credits matches the locked TB cent.
    for link in set(debits) | set(credits):
        if link in debits:
            debits[link] = _quantize(debits[link])
        if link in credits:
            credits[link] = _quantize(credits[link])

    return debits, credits, holders


def _activity_row(
    link: str,
    name: str,
    category: str,
    *,
    debits: Decimal,
    credits: Decimal,
    balance: Decimal,
) -> Dict[str, Any]:
    """One Account Activity line: gross Debits/Credits and locked TB balance."""
    debits = _quantize(Decimal(str(debits)))
    credits = _quantize(Decimal(str(credits)))
    balance = _quantize(Decimal(str(balance)))
    return {
        'link': link,
        'name': name,
        'category': category or '',
        'debits': float(debits),
        'credits': float(credits),
        'balance': float(balance),  # locked TB signed; == debits - credits
    }


def account_activity_rows_for_fy(
    user_id: int,
    company_settings: CompanySettings | None,
    start_year: int,
    *,
    metrics: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Account Activity rows that tell the same story as the TB for ``start_year``.

    Balance is the locked TB amount (via ``trial_balance_metrics_for_fy`` /
    ``load_trial_balance``). Total Debits / Total Credits are the gross posting
    legs that produce that balance (same bank inference, Suspense / unrecorded-
    bank synthetics, P&L FY movement, prior-year P&L → Retained Earnings). A
    moved zero-net row still appears with both sides non-zero and balance 0.00.

    Pass ``metrics`` when the caller already has a
    ``trial_balance_metrics_for_fy`` result for this FY (avoids a second load).
    """
    if metrics is None:
        metrics = trial_balance_metrics_for_fy(
            user_id, company_settings, start_year)
    ctx = metrics.get('ctx')

    amounts_by_link: Dict[str, Decimal] = {}
    tb_holders: Dict[str, Any] = {}
    gross_debits: Dict[str, Decimal] = {}
    gross_credits: Dict[str, Decimal] = {}
    gross_holders: Dict[str, Any] = {}

    if ctx is not None:
        amounts_by_link = {row.link: row.amount for row in ctx.rows}
        for acct in ctx.accounts:
            link = getattr(acct, 'link', '')
            tb_holders[link] = acct
            # Zero-net moved accounts are in ctx.accounts but omitted from rows.
            amounts_by_link.setdefault(link, Decimal('0'))
        gross_debits, gross_credits, gross_holders = _gross_postings_by_link(
            user_id, ctx.start_date, ctx.end_date)

    chart_accounts = (
        Account.query.filter_by(user_id=user_id).order_by(Account.link).all()
    )
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def _append(link: str, name: str, category: str, balance: Decimal) -> None:
        rows.append(_activity_row(
            link,
            name,
            category,
            debits=gross_debits.get(link, Decimal('0')),
            credits=gross_credits.get(link, Decimal('0')),
            balance=balance,
        ))
        seen.add(link)

    for account in chart_accounts:
        amount = amounts_by_link.get(account.link, Decimal('0'))
        _append(account.link, account.name, account.category or '', amount)

    # TB / gross synthetics not on the user's chart (Suspense, unrecorded bank, …)
    extra_links = (
        set(amounts_by_link) | set(gross_debits) | set(gross_credits)
    ) - seen
    for link in sorted(extra_links):
        holder = tb_holders.get(link) or gross_holders.get(link)
        name = getattr(holder, 'name', None) or (
            SUSPENSE_NAME if link == SUSPENSE_LINK else (
                UNRECORDED_BANK_NAME if link == UNRECORDED_BANK_LINK else link))
        category = _account_category(holder) if holder is not None else (
            ASSET_CATEGORY if link in (SUSPENSE_LINK, UNRECORDED_BANK_LINK) else '')
        balance = amounts_by_link.get(link, Decimal('0'))
        # Include when TB carries it or gross movements exist (zero-net moved).
        if balance == 0 and link not in gross_debits and link not in gross_credits:
            continue
        _append(link, name, category, balance)

    rows.sort(key=lambda r: r['link'])
    return rows
