"""Work #11277 — Financial Position must list bank balances from the trial balance.

Proof target: ``build_financial_position_accounts`` in ``reports/routes.py``
(#11282 builder merged onto this branch from ``wo-11282-fp-sign-flip``).
Develop at branch start (``513e5f9``) used the same inclusion gate inline
in ``financial_position()`` — ``if not entries: continue`` — so the defect
is the same before and after the #11282 extract.
"""
from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal

from models import Account, CompanySettings, Transaction, UploadedFile, User, db
from reports.routes import _account_totals, build_financial_position_accounts
from reports.trial_balance_service import load_trial_balance

ROUTE_EMAIL = 'fp77route@example.com'
ROUTE_PASSWORD = 'Sup3rSecret!'


def _page(client, url, heading):
    resp = client.get(url)
    assert resp.status_code == 200, f'{url} did not render ({resp.status_code})'
    body = resp.get_data(as_text=True)
    assert heading in body, f'{url} rendered, but not as the expected report'
    return body


def _money(text, label):
    pattern = (r'<t[dh][^>]*>\s*' + re.escape(label) +
               r'\s*</t[dh]>\s*<t[dh][^>]*>\s*(-?[\d,]+\.\d{2})\s*</t[dh]>')
    match = re.search(pattern, text)
    if not match:
        return None
    return float(match.group(1).replace(',', ''))

AS_AT = datetime(2025, 6, 30)
_seq = iter(range(30_000, 40_000))


def _uid(app) -> int:
    with app.app_context():
        n = next(_seq)
        user = User(username=f'fp77{n}', email=f'fp77{n}@example.com',
                    subscription_status='active')
        user.set_password('password')
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='FP77 Co', financial_year_end=2))
        db.session.commit()
        return user.id


def _account(uid, link, name, category):
    acc = Account(link=link, name=name, category=category, sub_category=category,
                  user_id=uid)
    db.session.add(acc)
    db.session.flush()
    return acc


def _statement(uid, bank):
    f = UploadedFile(filename='s.csv', user_id=uid, bank_account_id=bank.id)
    db.session.add(f)
    db.session.flush()
    return f


def _line(uid, statement, account, amount, when=datetime(2025, 5, 1)):
    db.session.add(Transaction(
        date=when, description='line', amount=amount, user_id=uid,
        account_id=account.id, file_id=statement.id))


def _fp_assets(app, uid, to_date=AS_AT):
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
        assets, _, total_assets, _ = build_financial_position_accounts(
            uid, accounts, to_date,
            tb_amounts_by_link=tb_amounts,
            tb_bank_balances_by_link=tb_banks,
        )
    return {a['name']: a['balance'] for a in assets}, tb_amounts, total_assets


def test_fully_categorised_bank_appears_at_tb_figure(app):
    """Bank has TB balance but no lines on bank.account_id — must still show on FP."""
    with app.app_context():
        uid = _uid(app)
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets')
        sales = _account(uid, 'i.100.000', 'Sales', 'Income')
        rent = _account(uid, 'e.400.000', 'Lease Rental - Premises', 'Expenses')
        stmt = _statement(uid, bank)
        _line(uid, stmt, sales, 15000.0)
        _line(uid, stmt, rent, -5000.0)
        db.session.commit()
        bank_lines = Transaction.query.filter_by(
            user_id=uid, account_id=bank.id).count()

    assert bank_lines == 0, 'specimen: no direct bank account lines'
    assets, tb_amounts, total_assets = _fp_assets(app, uid)
    assert tb_amounts['ca.810.001'] == float(Decimal('10000.00'))
    assert assets.get('Bank Cheque Account 1') == 10000.00, (
        'FP omitted the bank row although the trial balance carries R10 000')
    assert total_assets == 10000.00


def test_account_with_no_tb_figure_and_no_movements_stays_off(app):
    with app.app_context():
        uid = _uid(app)
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets')
        sales = _account(uid, 'i.100.000', 'Sales', 'Income')
        dormant = _account(uid, 'ca.300.000', 'Trade Receivables', 'Assets')
        stmt = _statement(uid, bank)
        _line(uid, stmt, sales, 5000.0)
        db.session.commit()
        dormant_lines = Transaction.query.filter_by(
            user_id=uid, account_id=dormant.id).count()

    assets, tb_amounts, _ = _fp_assets(app, uid)
    assert dormant_lines == 0
    assert 'ca.300.000' not in tb_amounts
    assert 'Trade Receivables' not in assets, (
        'dormant asset with no TB row must stay off FP; an Expenses specimen '
        'cannot catch a regression because FP excludes that category')


def test_financial_position_route_lists_bank_row_and_total_assets(canary_app):
    """Fully categorised bank TB balance must appear on the real FP route."""
    app = canary_app
    client = app.test_client()
    client.post('/auth/register', data={
        'username': 'fp77route',
        'email': ROUTE_EMAIL,
        'password': ROUTE_PASSWORD,
        'confirm_password': ROUTE_PASSWORD,
    })
    resp = client.post('/auth/login', data={
        'email': ROUTE_EMAIL,
        'password': ROUTE_PASSWORD,
    })
    assert '/login' not in (resp.headers.get('Location') or '')

    with app.app_context():
        user = User.query.filter_by(email=ROUTE_EMAIL).first()
        settings = CompanySettings.query.filter_by(user_id=user.id).first()
        if settings is None:
            settings = CompanySettings(user_id=user.id)
            db.session.add(settings)
        settings.company_name = 'FP77 Route Co'
        settings.financial_year_end = 2
        db.session.commit()

        uid = user.id
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets')
        sales = _account(uid, 'i.100.000', 'Sales', 'Income')
        stmt = _statement(uid, bank)
        _line(uid, stmt, sales, 50000.0)
        db.session.commit()
        assert Transaction.query.filter_by(
            user_id=uid, account_id=bank.id).count() == 0

        ctx = load_trial_balance(uid, as_at=datetime(2025, 6, 30))
        tb_bank = {r.link: r.amount for r in ctx.rows if r.link == 'ca.810.001'}
        assert tb_bank['ca.810.001'] == Decimal('50000.00')

    body = _page(client, '/financial-position?financial_year=2025', 'Total Assets')
    assert _money(body, 'Bank Cheque Account 1') == 50000.00, (
        'route omitted the bank although the trial balance carries R50 000')
    assert _money(body, 'Total Assets') == 50000.00


def test_non_bank_asset_on_fp_uses_trial_balance_not_movement_sum(canary_app):
    """Mutation B guard: non-bank asset TB debit (+R25 000) ≠ movement (−R25 000)."""
    app = canary_app
    email = 'fp77motor@example.com'
    password = 'Sup3rSecret!'
    client = app.test_client()
    client.post('/auth/register', data={
        'username': 'fp77motor',
        'email': email,
        'password': password,
        'confirm_password': password,
    })
    client.post('/auth/login', data={'email': email, 'password': password})

    fy_end_exclusive = datetime(2026, 3, 1)
    with app.app_context():
        user = User.query.filter_by(email=email).first()
        settings = CompanySettings.query.filter_by(user_id=user.id).first()
        if settings is None:
            settings = CompanySettings(user_id=user.id)
            db.session.add(settings)
        settings.company_name = 'FP77 Motor Co'
        settings.financial_year_end = 2
        db.session.commit()

        uid = user.id
        bank = _account(uid, 'ca.810.001', 'Bank Cheque Account 1', 'Assets')
        motor = _account(uid, 'ca.500.000', 'Motor Vehicles', 'Assets')
        stmt = _statement(uid, bank)
        _line(uid, stmt, motor, -25000.0, when=datetime(2025, 5, 1))
        db.session.commit()
        movement, _ = _account_totals([motor.id], fy_end_exclusive).get(
            motor.id, (0, 0))
        ctx = load_trial_balance(uid, as_at=datetime(2026, 2, 28))
        tb_motor = {r.link: r.amount for r in ctx.rows}['ca.500.000']

    assert tb_motor == Decimal('25000.00')
    assert movement == -25000.0

    body = _page(client, '/financial-position?financial_year=2025', 'Total Assets')
    shown = _money(body, 'Motor Vehicles')
    assert shown == 25000.00, (
        'route must show R25 000.00 from the trial balance, not R-25 000 movement')
    assert shown != movement, (
        f'single-legged movement is {movement}; FP must not echo that figure')
    assert _money(body, 'Bank Cheque Account 1') == -25000.00
    assert _money(body, 'Total Assets') == 0.00, (
        'TB net for bank leg and motor must still foot; motor row alone carries the rule')