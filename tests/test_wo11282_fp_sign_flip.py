"""Work #11282 — Financial Position must not flip debit liability balances positive.

The FP builder lives in ``reports/routes.py`` as ``build_financial_position_accounts``.
It must present trial-balance signed figures: debit on a liability is contra
(negative on the statement); credit liability unchanged (positive); asset credit
symmetric (negative).
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from models import Account, CompanySettings, Transaction, UploadedFile, User, db
from reports.routes import build_financial_position_accounts
from reports.trial_balance_service import load_trial_balance


AS_AT = datetime(2025, 12, 31)
_seq = iter(range(20_000, 30_000))


def _user_id(app) -> int:
    with app.app_context():
        n = next(_seq)
        user = User(username=f'fp{n}', email=f'fp{n}@example.com',
                    subscription_status='active')
        user.set_password('password')
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='FP Sign Co', financial_year_end=12))
        db.session.commit()
        return user.id


def _account(uid, link, name, category, sub=''):
    acc = Account(link=link, name=name, category=category,
                  sub_category=sub or category, user_id=uid)
    db.session.add(acc)
    db.session.flush()
    return acc


def _statement(uid, bank):
    f = UploadedFile(filename='s.csv', user_id=uid, bank_account_id=bank.id)
    db.session.add(f)
    db.session.flush()
    return f


def _fp_balances(app, uid, to_date=AS_AT):
    with app.app_context():
        accounts = Account.query.filter_by(user_id=uid).all()
        ctx = load_trial_balance(uid, as_at=to_date)
        tb_amounts = {row.link: float(row.amount) for row in ctx.rows}
        tb_banks = {}
        by_link = {a.link: a for a in accounts}
        for link, amount in tb_amounts.items():
            acct = by_link.get(link)
            if acct and acct.category == 'Assets' and link.startswith('ca.'):
                tb_banks[link] = amount
        assets, liabilities, _, _ = build_financial_position_accounts(
            uid, accounts, to_date,
            tb_amounts_by_link=tb_amounts,
            tb_bank_balances_by_link=tb_banks,
        )
    return {a['name']: a['balance'] for a in assets}, {
        l['name']: l['balance'] for l in liabilities
    }, {r.link: r.amount for r in ctx.rows}


def test_debit_liability_presents_contra_not_positive_liability(app):
    """Trade Payables with a TB debit (+) must not appear as a positive liability."""
    with app.app_context():
        uid = _user_id(app)
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets', 'Current Asset')
        payables = _account(uid, 'cl.500.000', 'Trade Payables', 'Liabilities', 'Current Liability')
        stmt = _statement(uid, bank)
        # Payment out — TB posts a debit on payables (positive TB amount).
        db.session.add(Transaction(
            date=datetime(2025, 4, 10), description='supplier payment',
            amount=-9000.0, user_id=uid, account_id=payables.id, file_id=stmt.id))
        db.session.commit()

    _, liabilities, tb_rows = _fp_balances(app, uid)
    assert 'cl.500.000' in tb_rows
    assert tb_rows['cl.500.000'] == Decimal('9000.00'), 'TB truth: R9 000 debit on payables'
    assert liabilities['Trade Payables'] == -9000.00, (
        'debit liability must present as negative/contra, not a positive liability')


def test_credit_liability_presentation_unchanged(app):
    """Normal credit on payables stays a positive liability figure."""
    with app.app_context():
        uid = _user_id(app)
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets', 'Current Asset')
        payables = _account(uid, 'cl.500.000', 'Trade Payables', 'Liabilities', 'Current Liability')
        stmt = _statement(uid, bank)
        db.session.add(Transaction(
            date=datetime(2025, 4, 10), description='supplier on account',
            amount=9000.0, user_id=uid, account_id=payables.id, file_id=stmt.id))
        db.session.commit()

    _, liabilities, tb_rows = _fp_balances(app, uid)
    assert tb_rows['cl.500.000'] == Decimal('-9000.00'), 'TB truth: R9 000 credit on payables'
    assert liabilities['Trade Payables'] == 9000.00


def test_credit_asset_presents_contra(app):
    """A credit balance on an asset (TB negative) must show negative on the statement."""
    with app.app_context():
        uid = _user_id(app)
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets', 'Current Asset')
        stmt = _statement(uid, bank)
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description='overdrawn',
            amount=-12000.0, user_id=uid, account_id=bank.id, file_id=stmt.id))
        db.session.commit()

    assets, _, tb_rows = _fp_balances(app, uid)
    assert tb_rows['ca.810.001'] == Decimal('-12000.00')
    assert assets['Bank Cheque Account 1'] == -12000.00


def _money(text, label):
    import re
    pattern = (r'<t[dh][^>]*>\s*' + re.escape(label) +
               r'\s*</t[dh]>\s*<t[dh][^>]*>\s*(-?[\d,]+\.\d{2})\s*</t[dh]>')
    match = re.search(pattern, text)
    return float(match.group(1).replace(',', '')) if match else None


def test_fp_liability_matches_tb_sign_rule_via_route(canary_app):
    """End-to-end: rendered page matches TB for the debit-payables specimen."""
    app = canary_app
    email = 'fp11282route@example.com'
    password = 'TestPass123!'
    client = app.test_client()
    client.post('/auth/register', data={
        'username': 'fp11282route', 'email': email,
        'password': password, 'confirm_password': password})
    login = client.post('/auth/login', data={'email': email, 'password': password})
    assert '/login' not in login.headers.get('Location', '')

    with app.app_context():
        user = User.query.filter_by(email=email).first()
        assert user is not None
        uid = user.id
        settings = CompanySettings.query.filter_by(user_id=uid).first()
        if settings is None:
            settings = CompanySettings(user_id=uid)
            db.session.add(settings)
        settings.company_name = 'Route Co'
        settings.registration_number = 'R82'
        settings.financial_year_end = 12
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets', 'Current Asset')
        payables = _account(uid, 'cl.500.000', 'Trade Payables', 'Liabilities', 'Current Liability')
        stmt = _statement(uid, bank)
        db.session.add(Transaction(
            date=datetime(2025, 4, 10), description='supplier payment',
            amount=-9000.0, user_id=uid, account_id=payables.id, file_id=stmt.id))
        db.session.commit()

    resp = client.get('/financial-position?financial_year=2025')
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert 'Total Assets' in body
    assert _money(body, 'Trade Payables') == -9000.00