"""Work #11031 — Financial Insights summary figures must match ledger breakdown."""
from __future__ import annotations

import re

from ai_insights import FinancialInsightsGenerator


def _parse_summary_line(summary: str, label: str) -> float | None:
    match = re.search(
        rf'{re.escape(label)}:\s*R([\d,]+\.\d{{2}})',
        summary,
    )
    if not match:
        return None
    return float(match.group(1).replace(',', ''))


def _category_total(summary: str, category: str) -> float | None:
    match = re.search(
        rf'- {re.escape(category)}:\s*R([\d,]+\.\d{{2}})',
        summary,
    )
    if not match:
        return None
    return float(match.group(1).replace(',', ''))


def test_insights_header_income_excludes_uncoded_bank_receipts():
    """Chairman specimen: R87,600 income + R15,000 still on bank (Assets)."""
    rows = [
        {
            'date': '2025-05-01',
            'description': 'Coded sales',
            'amount': 87600.0,
            'category': 'Income',
            'account_name': 'Sales',
            'account_link': 'i.100.000',
        },
        {
            'date': '2025-06-01',
            'description': 'Uncoded deposit',
            'amount': 15000.0,
            'category': 'Assets',
            'account_name': 'Bank Cheque Account 1',
            'account_link': 'ca.810.001',
        },
    ]
    summary = FinancialInsightsGenerator()._prepare_transaction_summary(rows)

    assert _parse_summary_line(summary, 'Total Income') == 87600.0
    assert _parse_summary_line(summary, 'Total Income') != 102600.0
    assert _category_total(summary, 'Income') == 87600.0
    assert _category_total(summary, 'Assets') == 15000.0
    assert _category_total(summary, 'Income') == _parse_summary_line(summary, 'Total Income')
    assert 'Bank money in (all deposit lines' in summary
    assert 'R102,600.00' in summary
    assert 'bank-stamped split' in summary
    assert 'uncategorised' not in summary.lower()
    assert 'R15,000.00' in summary
    assert 'R87,600.00 + R15,000.00 + R0.00 = R102,600.00' in summary


def test_insights_bridge_specimen_r10k_ledger_r25k_money_in():
    rows = [
        {
            'date': '2025-05-01',
            'description': 'Sale',
            'amount': 10000.0,
            'category': 'Income',
            'account_name': 'Sales',
            'account_link': 'i.100.000',
        },
        {
            'date': '2025-06-01',
            'description': 'Uncoded',
            'amount': 15000.0,
            'category': 'Assets',
            'account_name': 'Bank',
            'account_link': 'ca.810.001',
        },
    ]
    summary = FinancialInsightsGenerator()._prepare_transaction_summary(rows)
    assert 'Total Income: R10,000.00' in summary
    assert 'R10,000.00 + R15,000.00 + R0.00 = R25,000.00' in summary


def test_statement_activity_labels_expense_gross_and_ledger_net():
    rows = [
        {
            'date': '2025-04-10',
            'description': 'Rent paid',
            'amount': -1000.0,
            'category': 'Expenses',
        },
        {
            'date': '2025-04-11',
            'description': 'Rent credit',
            'amount': 400.0,
            'category': 'Expenses',
        },
    ]
    summary = FinancialInsightsGenerator()._prepare_transaction_summary(rows)
    assert _parse_summary_line(summary, 'Total Expenses') == 600.0
    assert 'Money out (gross payments on statement): R1,000.00' in summary
    assert 'Expense refunds / credits on statement: R400.00' in summary
    assert 'Money out (net of expense refunds — ledger-aligned): R600.00' in summary
    assert 'Top spending (gross payments on statement' in summary
    assert 'R1,000.00 gross' in summary


def test_expense_refund_bank_bucket_label_does_not_claim_uncategorised():
    """+R400 expense refund uses bank-stamped bucket — label must not say uncategorised."""
    rows = [
        {
            'date': '2025-04-10',
            'description': 'Rent paid',
            'amount': -1000.0,
            'category': 'Expenses',
            'account_link': 'e.400.000',
        },
        {
            'date': '2025-04-11',
            'description': 'Rent credit',
            'amount': 400.0,
            'category': 'Expenses',
            'account_link': 'e.400.000',
        },
    ]
    from services.deposit_reconciliation import deposit_buckets_from_rows

    buckets = deposit_buckets_from_rows(rows)
    assert buckets['deposits_still_on_bank_account'] == 400.0

    summary = FinancialInsightsGenerator()._prepare_transaction_summary(rows)
    assert 'uncategorised' not in summary.lower()
    assert 'bank-stamped split' in summary
    assert 'may be categorised' in summary


def test_category_breakdown_uses_signed_net_on_income_not_abs():
    """Prove latent abs() at ai_insights.py:252 — income refund must not inflate breakdown."""
    rows = [
        {
            'date': '2025-04-01',
            'description': 'Receipt',
            'amount': 10000.0,
            'category': 'Income',
            'account_name': 'Sales',
        },
        {
            'date': '2025-04-02',
            'description': 'Refund',
            'amount': -1500.0,
            'category': 'Income',
            'account_name': 'Sales',
        },
    ]
    summary = FinancialInsightsGenerator()._prepare_transaction_summary(rows)

    assert _parse_summary_line(summary, 'Total Income') == 8500.0
    assert _category_total(summary, 'Income') == 8500.0, (
        'abs() on each line would show R11,500.00 in the Income breakdown')


def test_expenses_header_and_breakdown_net_payment_minus_refund():
    """Paid R1,000 and refunded R400 on Expenses must show R600 (signed net)."""
    rows = [
        {
            'date': '2025-04-10',
            'description': 'Supplier paid',
            'amount': -1000.0,
            'category': 'Expenses',
            'account_name': 'Rent',
        },
        {
            'date': '2025-04-11',
            'description': 'Supplier credit',
            'amount': 400.0,
            'category': 'Expenses',
            'account_name': 'Rent',
        },
    ]
    summary = FinancialInsightsGenerator()._prepare_transaction_summary(rows)

    assert _parse_summary_line(summary, 'Total Expenses') == 600.0
    assert _category_total(summary, 'Expenses') == 600.0
    assert _category_total(summary, 'Expenses') == _parse_summary_line(
        summary, 'Total Expenses')


def test_income_header_and_breakdown_still_net_receipts_minus_refunds():
    """Mirror expense test — income direction stays signed net."""
    rows = [
        {
            'date': '2025-04-01',
            'description': 'Receipt',
            'amount': 1000.0,
            'category': 'Income',
            'account_name': 'Sales',
        },
        {
            'date': '2025-04-02',
            'description': 'Refund',
            'amount': -400.0,
            'category': 'Income',
            'account_name': 'Sales',
        },
    ]
    summary = FinancialInsightsGenerator()._prepare_transaction_summary(rows)

    assert _parse_summary_line(summary, 'Total Income') == 600.0
    assert _category_total(summary, 'Income') == 600.0