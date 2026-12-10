"""Financial-year figures shown on the dashboard (Work #11031).

Mirrors ``main.dashboard`` income/expense/transaction-count logic so chat and
other surfaces can align without changing the dashboard route itself. Calls
the locked trial-balance loader only through ``trial_balance_metrics_for_fy``.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Set, Tuple

from datetime import datetime

from models import CompanySettings, Transaction, db, transaction_in_financial_period
from services.tb_workspace_metrics import trial_balance_metrics_for_fy
from services.workspace_fy import bounds_for_fy_start, default_fy_start_year


def financial_years_for_user(
    user_id: int, company_settings: CompanySettings | None,
) -> Tuple[list[int], int]:
    """Same year list convention as ``routes._dashboard_financial_years``."""
    fy_end = company_settings.financial_year_end if company_settings else 12

    def start_year(d: datetime) -> int:
        if fy_end == 12:
            return d.year
        return d.year if d.month > fy_end else d.year - 1

    years: Set[int] = {
        start_year(row[0])
        for row in db.session.query(Transaction.date)
        .filter(Transaction.user_id == user_id).distinct()
        if row[0]
    }
    years.add(start_year(datetime.now()))
    return sorted(years), fy_end


def resolve_selected_fy(
    user_id: int,
    company_settings: CompanySettings | None,
    financial_year: Optional[int] = None,
) -> int:
    years, _ = financial_years_for_user(user_id, company_settings)
    if financial_year is not None and financial_year in years:
        return financial_year
    return default_fy_start_year(user_id, company_settings)


def dashboard_fy_snapshot(
    user_id: int, financial_year: Optional[int] = None,
) -> Dict[str, Any]:
    """Total income, expenses, net and FY transaction count — dashboard scope."""
    settings = CompanySettings.query.filter_by(user_id=user_id).first()
    years, fy_end = financial_years_for_user(user_id, settings)
    selected_fy = resolve_selected_fy(user_id, settings, financial_year)
    bounds = bounds_for_fy_start(settings, selected_fy)
    fy_start = bounds['start']
    fy_finish = bounds['end_exclusive']
    fy_end_inclusive = bounds['end_inclusive']

    tb_metrics = trial_balance_metrics_for_fy(user_id, settings, selected_fy)
    transaction_count = Transaction.query.filter(
        Transaction.user_id == user_id,
        transaction_in_financial_period(Transaction.date, fy_start, fy_finish),
    ).count()

    if fy_end == 12:
        label = f'FY {selected_fy}'
    else:
        label = f'FY {selected_fy}/{selected_fy + 1}'

    return {
        'selected_fy': selected_fy,
        'financial_years': years,
        'financial_year_label': label,
        'period_start': fy_start,
        'period_end_inclusive': fy_end_inclusive,
        'period_start_str': fy_start.strftime('%Y-%m-%d'),
        'period_end_str': fy_end_inclusive.strftime('%Y-%m-%d'),
        'total_income': float(tb_metrics['total_income']),
        'total_expenses': float(tb_metrics['total_expenses']),
        'net': float(tb_metrics['net']),
        'transaction_count': transaction_count,
    }