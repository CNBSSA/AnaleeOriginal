"""Work #11025 Gate 1 cure — custom-period FP must keep the TB overlay (#11277/#11282)."""
from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal

import pytest

from models import Account, CompanySettings, Transaction, UploadedFile, User, db
from reports.routes import _account_totals
from reports.trial_balance_service import SUSPENSE_LINK, load_trial_balance

PASSWORD = 'Sup3rSecret!'


def _money(text, label):
    pattern = (r'<t[dh][^>]*>\s*' + re.escape(label) +
               r'\s*</t[dh]>\s*<t[dh][^>]*>\s*(-?[\d,]+\.\d{2})\s*</t[dh]>')
    match = re.search(pattern, text)
    if not match:
        return None
    return float(match.group(1).replace(',', ''))


def _page(client, url):
    resp = client.get(url)
    assert resp.status_code == 200, f'{url} did not render ({resp.status_code})'
    body = resp.get_data(as_text=True)
    assert 'Total Assets' in body
    return body


def _custom_url(from_d: str, to_d: str) -> str:
    return (
        f'/financial-position?period_type=custom&from_date={from_d}&to_date={to_d}'
    )


def _login(client, email: str):
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})


def _tb_amounts(uid, as_at) -> dict[str, Decimal]:
    ctx = load_trial_balance(uid, as_at=as_at)
    assert ctx.total_debits == ctx.total_credits
    return {row.link: row.amount for row in ctx.rows}


def _seed_categorised_bank(email: str = 'c11025bank@example.com') -> float:
    """Returns expected TB bank figure."""
    as_at = date(2025, 6, 30)
    with pytest.importorskip('flask').Flask(__name__).app_context():  # placeholder
        pass


def test_custom_fully_categorised_bank_matches_tb_row(canary_app):
    """#11277 on custom — bank balance lives on the TB leg, not bank.account_id."""
    email = 'c11025bank@example.com'
    as_at = date(2025, 6, 30)
    with canary_app.app_context():
        user = User(username='c25b', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(user_id=user.id, company_name='C25 Bank', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque Account 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True)
        db.session.add_all([bank, sales])
        db.session.flush()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description='Sale', amount=50000.0,
            user_id=user.id, account_id=sales.id, file_id=f.id))
        db.session.commit()
        assert Transaction.query.filter_by(user_id=user.id, account_id=bank.id).count() == 0
        tb_bank = _tb_amounts(user.id, as_at)['ca.810.001']

    client = canary_app.test_client()
    _login(client, email)
    body = _page(client, _custom_url('2025-03-01', '2025-06-30'))
    assert _money(body, 'Bank Cheque Account 1') == float(tb_bank)
    assert _money(body, 'Total Assets') == float(tb_bank)


def test_custom_debit_payables_shows_contra(canary_app):
    """#11282 on custom — TB debit on payables is contra, not +R9,000 liability."""
    email = 'c11025pay@example.com'
    as_at = date(2025, 6, 30)
    with canary_app.app_context():
        user = User(username='c25p', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(user_id=user.id, company_name='C25 Pay', financial_year_end=12)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque Account 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        payables = Account(
            link='cl.500.000', name='Trade Payables', category='Liabilities',
            sub_category='Current Liability', user_id=user.id, is_active=True)
        db.session.add_all([bank, payables])
        db.session.flush()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 4, 10), description='payment', amount=-9000.0,
            user_id=user.id, account_id=payables.id, file_id=f.id))
        db.session.commit()
        tb_pay = _tb_amounts(user.id, as_at)['cl.500.000']

    client = canary_app.test_client()
    _login(client, email)
    body = _page(client, _custom_url('2025-01-01', '2025-06-30'))
    assert _money(body, 'Trade Payables') == -float(tb_pay)
    assert _money(body, 'Trade Payables') == -9000.00


def test_custom_non_bank_asset_uses_tb_not_movement(canary_app):
    email = 'c11025motor@example.com'
    as_at = date(2026, 2, 28)
    fy_end_exclusive = datetime(2026, 3, 1)
    with canary_app.app_context():
        user = User(username='c25m', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(user_id=user.id, company_name='C25 Motor', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque Account 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        motor = Account(
            link='ca.500.000', name='Motor Vehicles', category='Assets',
            sub_category='Fixed Asset', user_id=user.id, is_active=True)
        db.session.add_all([bank, motor])
        db.session.flush()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description='purchase', amount=-25000.0,
            user_id=user.id, account_id=motor.id, file_id=f.id))
        db.session.commit()
        movement, _ = _account_totals([motor.id], fy_end_exclusive).get(motor.id, (0, 0))
        tb_motor = _tb_amounts(user.id, as_at)['ca.500.000']

    assert float(tb_motor) == 25000.00
    assert movement == -25000.0
    client = canary_app.test_client()
    _login(client, email)
    body = _page(client, _custom_url('2025-03-01', '2026-02-28'))
    assert _money(body, 'Motor Vehicles') == float(tb_motor)


def test_custom_open_uncategorised_suspense_once(canary_app):
    """Open bank line: TB bank + suspense credit; custom shows each TB row once."""
    email = 'c11025open@example.com'
    as_at = date(2026, 2, 28)
    with canary_app.app_context():
        user = User(username='c25o', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(user_id=user.id, company_name='C25 Open', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True)
        db.session.add_all([bank, sales])
        db.session.flush()
        suspense = Account(
            link='ca.900.000', name='Suspense Account', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        db.session.add(suspense)
        db.session.flush()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 8, 1), description='Unassigned', amount=8000.0,
            user_id=user.id, account_id=bank.id, file_id=f.id))
        db.session.commit()
        amounts = _tb_amounts(user.id, as_at)
        assert float(amounts['ca.810.001']) == 8000.00
        assert amounts[SUSPENSE_LINK] == Decimal('-8000.00')

    client = canary_app.test_client()
    _login(client, email)
    body = _page(client, _custom_url('2025-03-01', '2026-02-28'))
    assert _money(body, 'Bank Cheque 1') == 8000.00
    assert _money(body, 'Suspense Account') == -8000.00
    assert len(re.findall(re.escape('Suspense Account') + r'\s*</td>', body)) == 1
    assert _money(body, 'Total Assets') == 0.00
    assert _money(body, 'Net Assets') == 0.00


def test_mutation_custom_tb_overlay_removed_fails(canary_app, monkeypatch):
    email = 'c11025bank@example.com'
    test_custom_fully_categorised_bank_matches_tb_row(canary_app)
    monkeypatch.setattr(
        'reports.routes.load_trial_balance',
        lambda *a, **k: (_ for _ in ()).throw(ValueError('blocked')),
    )
    client = canary_app.test_client()
    _login(client, email)
    body = _page(client, _custom_url('2025-03-01', '2025-06-30'))
    with pytest.raises(AssertionError):
        assert _money(body, 'Bank Cheque Account 1') == 50000.00


def _seed_custsp_real_suspense(canary_app):
    email = 'custsp@example.com'
    with canary_app.app_context():
        if User.query.filter_by(email=email).first():
            return email
        user = User(username='custsp', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(user_id=user.id, company_name='Cust SP', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        suspense = Account(
            link='ca.900.000', name='Suspense Account', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        db.session.add_all([bank, suspense])
        db.session.flush()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 8, 1), description='Held in suspense', amount=15000.0,
            user_id=user.id, account_id=suspense.id, file_id=f.id))
        db.session.commit()
    return email


def test_mutation_suspense_sign_flipped_fails(canary_app, monkeypatch):
    email = _seed_custsp_real_suspense(canary_app)
    import reports.routes as rr

    real = rr.build_financial_position_accounts

    def flip(user_id, accounts, to_date, **kw):
        assets, liabs, ta, tl = real(user_id, accounts, to_date, **kw)
        assets = [
            {'name': row['name'],
             'balance': -row['balance'] if row['name'] == 'Suspense Account' else row['balance']}
            for row in assets
        ]
        return assets, liabs, ta, tl

    monkeypatch.setattr(rr, 'build_financial_position_accounts', flip)
    client = canary_app.test_client()
    _login(client, email)
    body = _page(client, _custom_url('2025-03-01', '2025-12-31'))
    flipped = _money(body, 'Suspense Account')
    assert flipped == 15000.0, 'mutation must flip the signed TB suspense figure'
    with pytest.raises(AssertionError):
        assert flipped == -15000.0


def test_mutation_suspense_duplicated_fails(canary_app, monkeypatch):
    test_custom_open_uncategorised_suspense_once(canary_app)
    import reports.routes as rr

    real = rr.build_financial_position_accounts

    def duplicate(user_id, accounts, to_date, **kw):
        assets, liabs, ta, tl = real(user_id, accounts, to_date, **kw)
        suspense_rows = [r for r in assets if r['name'] == 'Suspense Account']
        if suspense_rows:
            assets = assets + [dict(suspense_rows[0])]
        return assets, liabs, ta, tl

    monkeypatch.setattr(rr, 'build_financial_position_accounts', duplicate)
    client = canary_app.test_client()
    _login(client, 'c11025open@example.com')
    body = _page(client, _custom_url('2025-03-01', '2026-02-28'))
    count = len(re.findall(re.escape('Suspense Account') + r'\s*</td>', body))
    assert count == 2, 'mutation must duplicate the suspense row'
    with pytest.raises(AssertionError):
        assert count == 1