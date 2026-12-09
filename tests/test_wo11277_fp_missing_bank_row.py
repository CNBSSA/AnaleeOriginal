"""Work #11277 — Financial Position must list bank balances from the trial balance.

Proof target: ``build_financial_position_accounts`` in ``reports/routes.py``
(#11282 builder merged onto this branch from ``wo-11282-fp-sign-flip``).
Develop at branch start (``513e5f9``) used the same inclusion gate inline
in ``financial_position()`` — ``if not entries: continue`` — so the defect
is the same before and after the #11282 extract.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from models import Account, CompanySettings, Transaction, UploadedFile, User, db
from reports.routes import build_financial_position_accounts
from reports.trial_balance_service import load_trial_balance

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
        dormant = _account(uid, 'e.330.000', 'Cleaning', 'Expenses')
        stmt = _statement(uid, bank)
        _line(uid, stmt, sales, 5000.0)
        db.session.commit()
        dormant_lines = Transaction.query.filter_by(
            user_id=uid, account_id=dormant.id).count()

    assets, tb_amounts, _ = _fp_assets(app, uid)
    assert dormant_lines == 0
    assert 'e.330.000' not in tb_amounts
    assert 'Cleaning' not in assets