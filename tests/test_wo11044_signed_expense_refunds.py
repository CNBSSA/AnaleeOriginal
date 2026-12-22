"""Work #11044 — expense totals must follow signed trial-balance amounts.

Refund-heavy expense accounts carry a credit (negative) TB balance; taking the
absolute value inflated expenses and inverted net.
"""
from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal

from models import Account, CompanySettings, Transaction, UploadedFile, User, db
from reports.trial_balance_service import load_trial_balance
from services.dashboard_fy_snapshot import dashboard_fy_snapshot
from services.tb_workspace_metrics import trial_balance_metrics_for_fy

PASSWORD = 'Sup3rSecret!'
AS_AT = datetime(2026, 2, 28)
FY_START = 2025
_seq = iter(range(50_000, 60_000))


def _uid(app) -> tuple[int, CompanySettings]:
    with app.app_context():
        n = next(_seq)
        user = User(
            username=f'wo11044{n}',
            email=f'wo11044{n}@example.com',
            subscription_status='active',
        )
        user.set_password('password')
        db.session.add(user)
        db.session.commit()
        settings = CompanySettings(
            user_id=user.id, company_name='WO11044 Co', financial_year_end=2)
        db.session.add(settings)
        db.session.commit()
        return user.id, settings


def _account(uid, link, name, category):
    acc = Account(
        link=link, name=name, category=category, sub_category=category,
        user_id=uid)
    db.session.add(acc)
    db.session.flush()
    return acc


def _statement(uid, bank):
    f = UploadedFile(filename='s.csv', user_id=uid, bank_account_id=bank.id)
    db.session.add(f)
    db.session.flush()
    return f


def _line(uid, stmt, account, amount, when):
    db.session.add(Transaction(
        date=when, description='line', amount=amount, user_id=uid,
        account_id=account.id, file_id=stmt.id))


def _metrics(app, uid):
    with app.app_context():
        settings = CompanySettings.query.filter_by(user_id=uid).first()
        return trial_balance_metrics_for_fy(uid, settings, FY_START)


def _tb_rows(app, uid):
    with app.app_context():
        ctx = load_trial_balance(uid, as_at=AS_AT)
    return ctx, {r.link: r.amount for r in ctx.rows}


def _refund_heavy_fixture(app):
    with app.app_context():
        uid, settings = _uid(app)
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets')
        rent = _account(uid, 'e.400.000', 'Lease Rental - Premises', 'Expenses')
        stmt = _statement(uid, bank)
        _line(uid, stmt, rent, -1000.0, datetime(2025, 5, 1))
        _line(uid, stmt, rent, 1500.0, datetime(2025, 6, 1))
        db.session.commit()
    return uid


def test_trial_balance_balances_for_expense_refund_specimen(app):
    uid = _refund_heavy_fixture(app)
    ctx, rows = _tb_rows(app, uid)
    assert rows['e.400.000'] == Decimal('-500.00')
    assert sum(rows.values()) == Decimal('0')
    assert ctx.total_debits == ctx.total_credits == Decimal('500.00')


def test_refund_heavy_expense_reported_signed_and_net_positive(app):
    """R1 000 paid, R1 500 refunded → expenses -R500.00, net +R500.00."""
    uid = _refund_heavy_fixture(app)
    metrics = _metrics(app, uid)
    assert metrics['total_expenses'] == -500.00
    assert metrics['net'] == 500.00


def test_partial_refund_keeps_debit_expense_positive(app):
    with app.app_context():
        uid, settings = _uid(app)
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets')
        rent = _account(uid, 'e.400.000', 'Lease Rental - Premises', 'Expenses')
        stmt = _statement(uid, bank)
        _line(uid, stmt, rent, -1000.0, datetime(2025, 5, 1))
        _line(uid, stmt, rent, 400.0, datetime(2025, 6, 1))
        db.session.commit()

    _, rows = _tb_rows(app, uid)
    assert rows['e.400.000'] == Decimal('600.00')
    metrics = _metrics(app, uid)
    assert metrics['total_expenses'] == 600.00
    assert metrics['net'] == -600.00


def test_mixed_income_debit_and_credit_expense_accounts_net_correctly(app):
    with app.app_context():
        uid, settings = _uid(app)
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets')
        sales = _account(uid, 'i.100.000', 'Sales', 'Income')
        rent = _account(uid, 'e.400.000', 'Lease Rental - Premises', 'Expenses')
        misc = _account(uid, 'e.500.000', 'Misc Refunds', 'Expenses')
        stmt = _statement(uid, bank)
        _line(uid, stmt, sales, 20000.0, datetime(2025, 5, 1))
        _line(uid, stmt, rent, -5000.0, datetime(2025, 5, 2))
        _line(uid, stmt, misc, -1000.0, datetime(2025, 5, 3))
        _line(uid, stmt, misc, 1500.0, datetime(2025, 5, 4))
        db.session.commit()

    metrics = _metrics(app, uid)
    assert metrics['total_income'] == 20000.00
    assert metrics['total_expenses'] == Decimal('5000.00') - Decimal('500.00')
    assert metrics['total_expenses'] == 4500.00
    assert metrics['net'] == 15500.00


def test_bank_balances_unchanged_for_refund_specimen(app):
    uid = _refund_heavy_fixture(app)
    metrics = _metrics(app, uid)
    assert metrics['bank_balances_by_link'] == {'ca.810.001': 500.00}


def test_dashboard_route_shows_signed_expense_refund_net(canary_app):
    app = canary_app
    client = app.test_client()
    email = 'wo11044dash@example.com'
    client.post('/auth/register', data={
        'username': 'wo11044dash',
        'email': email,
        'password': PASSWORD,
        'confirm_password': PASSWORD,
    })
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})

    with app.app_context():
        user = User.query.filter_by(email=email).first()
        settings = CompanySettings.query.filter_by(user_id=user.id).first()
        if settings is None:
            settings = CompanySettings(user_id=user.id, company_name='Dash Co')
            db.session.add(settings)
        settings.financial_year_end = 2
        settings.company_name = 'Dash Co'
        uid = user.id
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets')
        rent = _account(uid, 'e.400.000', 'Lease Rental - Premises', 'Expenses')
        stmt = _statement(uid, bank)
        _line(uid, stmt, rent, -1000.0, datetime(2025, 5, 1))
        _line(uid, stmt, rent, 1500.0, datetime(2025, 6, 1))
        db.session.commit()
        metrics = trial_balance_metrics_for_fy(uid, settings, FY_START)

    assert metrics['total_expenses'] == -500.00
    assert metrics['net'] == 500.00

    body = client.get('/dashboard?financial_year=2025').get_data(as_text=True)
    assert re.search(r'Total Income[\s\S]*?R0\.00', body)
    assert re.search(r'Total Expenses[\s\S]*?R-500\.00', body)
    assert re.search(
        r'Net Position[\s\S]*?R500\.00', body)


def test_chat_ledger_expenses_matches_signed_trial_balance(app):
    from chat.routes import get_financial_context

    uid = _refund_heavy_fixture(app)
    metrics = _metrics(app, uid)
    with app.app_context():
        ctx = get_financial_context(uid)
    assert ctx['ledger_expenses'] == metrics['total_expenses'] == -500.00


def test_dashboard_fy_snapshot_matches_signed_metrics(app):
    uid = _refund_heavy_fixture(app)
    metrics = _metrics(app, uid)
    with app.app_context():
        snap = dashboard_fy_snapshot(uid, FY_START)
    assert snap['total_expenses'] == metrics['total_expenses'] == -500.00
    assert snap['net'] == metrics['net'] == 500.00