"""Work #11045 — dashboard must explain categorised totals vs all statement lines."""
from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal

from models import Account, CompanySettings, Transaction, UploadedFile, User, db
from reports.trial_balance_service import load_trial_balance

PASSWORD = 'Sup3rSecret!'
FY = 2025
AS_AT = datetime(2026, 2, 28)

LABEL_TOTALS_CATEGORISED = (
    'Income, Expenses and Net are categorised trial-balance figures for the '
    'selected financial year (profit-and-loss movement in that period). '
    'Uncategorised statement lines are excluded until categorised.'
)
LABEL_TOTALS_NO_TRIAL_BALANCE = (
    'Income, Expenses and Net show R0.00 until company settings allow a trial '
    'balance to be loaded for the selected financial year. They are not '
    'categorised ledger totals in this state.'
)
LABEL_ACTIVITY_COUNT_AND_RECENT = (
    'Transaction Count includes all transactions in the selected financial '
    'year, whether categorised or not. Recent Transactions shows the latest '
    '20 of them.'
)


def _money_near_card(html: str, card_title: str) -> str:
    chunk = html.split(card_title, 1)[1].split('</div>', 1)[0]
    match = re.search(r'R(-?[\d,]+\.\d{2})', chunk)
    assert match, f'no amount near {card_title}'
    return match.group(1).replace(',', '')


def _login_dashboard(canary_app, email: str, username: str):
    client = canary_app.test_client()
    client.post('/auth/register', data={
        'username': username,
        'email': email,
        'password': PASSWORD,
        'confirm_password': PASSWORD,
    })
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client


def _ensure_settings(app, email: str, fy_end: int = 2):
    with app.app_context():
        user = User.query.filter_by(email=email).first()
        settings = CompanySettings.query.filter_by(user_id=user.id).first()
        if settings is None:
            settings = CompanySettings(user_id=user.id, company_name='Co')
            db.session.add(settings)
        settings.company_name = 'Co'
        settings.financial_year_end = fy_end
        db.session.commit()
        return user.id


def _bank_stmt(uid, bank):
    f = UploadedFile(filename='s.csv', user_id=uid, bank_account_id=bank.id)
    db.session.add(f)
    db.session.flush()
    return f


def test_uncategorised_specimen_zero_totals_count_three_labels_explain_basis(canary_app):
    """Keith staging shape: three bank-only lines, R0.00 cards, activity listed."""
    email = 'wo11045uncat@example.com'
    client = _login_dashboard(canary_app, email, 'wo11045uncat')
    app = canary_app
    uid = _ensure_settings(app, email)

    with app.app_context():
        bank = Account(
            link='ca.810.001', name='Bank Cheque Account 1', category='Assets',
            sub_category='Assets', user_id=uid, is_active=True)
        db.session.add(bank)
        db.session.flush()
        stmt = _bank_stmt(uid, bank)
        for amount, desc in ((1500.0, 'Deposit'), (-250.0, 'Fee'), (-50.0, 'Card')):
            db.session.add(Transaction(
                date=datetime(2025, 6, 1), description=desc, amount=amount,
                user_id=uid, account_id=bank.id, file_id=stmt.id))
        db.session.commit()

    html = client.get(f'/dashboard?financial_year={FY}').get_data(as_text=True)
    assert LABEL_TOTALS_CATEGORISED in html
    assert LABEL_ACTIVITY_COUNT_AND_RECENT in html
    assert _money_near_card(html, 'Total Income') == '0.00'
    assert _money_near_card(html, 'Total Expenses') == '0.00'
    assert _money_near_card(html, 'Net Position') == '0.00'
    assert re.search(r'Transaction Count[\s\S]*?<h2>\s*3\s*</h2>', html)
    assert 'R1500.00' in html.replace(',', '')
    assert 'R-250.00' in html.replace(',', '')
    assert 'R-50.00' in html.replace(',', '')


def test_categorised_specimen_totals_unchanged_and_trial_balance_balances(canary_app):
    email = 'wo11045cat@example.com'
    client = _login_dashboard(canary_app, email, 'wo11045cat')
    app = canary_app
    uid = _ensure_settings(app, email)

    with app.app_context():
        bank = Account(
            link='ca.810.001', name='Bank Cheque Account 1', category='Assets',
            sub_category='Assets', user_id=uid, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=uid, is_active=True)
        rent = Account(
            link='e.400.000', name='Lease Rental - Premises', category='Expenses',
            sub_category='Expenses', user_id=uid, is_active=True)
        db.session.add_all([bank, sales, rent])
        db.session.flush()
        stmt = _bank_stmt(uid, bank)
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description='Sale', amount=15000.0,
            user_id=uid, account_id=sales.id, file_id=stmt.id))
        db.session.add(Transaction(
            date=datetime(2025, 6, 2), description='Rent', amount=-5000.0,
            user_id=uid, account_id=rent.id, file_id=stmt.id))
        db.session.commit()
        ctx = load_trial_balance(uid, as_at=AS_AT)
        rows = {r.link: r.amount for r in ctx.rows}

    assert rows['i.100.000'] == Decimal('-15000.00')
    assert rows['e.400.000'] == Decimal('5000.00')
    assert sum(rows.values()) == Decimal('0')
    assert ctx.total_debits == ctx.total_credits

    html = client.get(f'/dashboard?financial_year={FY}').get_data(as_text=True)
    assert LABEL_TOTALS_CATEGORISED in html
    assert _money_near_card(html, 'Total Income') == '15000.00'
    assert _money_near_card(html, 'Total Expenses') == '5000.00'
    assert _money_near_card(html, 'Net Position') == '10000.00'


def test_mixed_categorised_and_uncategorised_totals_vs_activity(canary_app):
    email = 'wo11045mix@example.com'
    client = _login_dashboard(canary_app, email, 'wo11045mix')
    app = canary_app
    uid = _ensure_settings(app, email)

    with app.app_context():
        bank = Account(
            link='ca.810.001', name='Bank Cheque Account 1', category='Assets',
            sub_category='Assets', user_id=uid, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=uid, is_active=True)
        db.session.add_all([bank, sales])
        db.session.flush()
        stmt = _bank_stmt(uid, bank)
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description='Sale', amount=8000.0,
            user_id=uid, account_id=sales.id, file_id=stmt.id))
        db.session.add(Transaction(
            date=datetime(2025, 6, 2), description='Unreviewed', amount=1200.0,
            user_id=uid, account_id=bank.id, file_id=stmt.id))
        db.session.commit()

    html = client.get(f'/dashboard?financial_year={FY}').get_data(as_text=True)
    assert LABEL_TOTALS_CATEGORISED in html
    assert LABEL_ACTIVITY_COUNT_AND_RECENT in html
    assert _money_near_card(html, 'Total Income') == '8000.00'
    assert _money_near_card(html, 'Total Expenses') == '0.00'
    assert re.search(r'Transaction Count[\s\S]*?<h2>\s*2\s*</h2>', html)
    assert 'R1200.00' in html.replace(',', '')


def test_dashboard_without_company_settings_uses_honest_zero_wording(canary_app):
    """Trial balance cannot load; labels must not claim categorised TB totals."""
    app = canary_app
    with app.app_context():
        user = User(
            username='wo11045noset',
            email='wo11045noset@example.com',
            subscription_status='active',
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        uid = user.id
        bank = Account(
            link='ca.810.001', name='Bank Cheque Account 1', category='Assets',
            sub_category='Assets', user_id=uid, is_active=True)
        db.session.add(bank)
        db.session.flush()
        stmt = _bank_stmt(uid, bank)
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description='Line', amount=500.0,
            user_id=uid, account_id=bank.id, file_id=stmt.id))
        db.session.commit()
        assert CompanySettings.query.filter_by(user_id=uid).first() is None

    client = app.test_client()
    client.post('/auth/login', data={
        'email': 'wo11045noset@example.com', 'password': PASSWORD})
    html = client.get(f'/dashboard?financial_year={FY}').get_data(as_text=True)
    assert LABEL_TOTALS_NO_TRIAL_BALANCE in html
    assert LABEL_TOTALS_CATEGORISED not in html
    assert LABEL_ACTIVITY_COUNT_AND_RECENT in html
    assert _money_near_card(html, 'Total Income') == '0.00'


def test_recent_transactions_lists_latest_twenty_of_all_fy_transactions(canary_app):
    """Activity label must not claim the table lists every FY transaction."""
    email = 'wo11045recent@example.com'
    client = _login_dashboard(canary_app, email, 'wo11045recent')
    app = canary_app
    uid = _ensure_settings(app, email)

    oldest_desc = 'WO11045-OLDEST-FY-TXN'
    newest_desc = 'WO11045-NEWEST-FY-TXN'

    with app.app_context():
        bank = Account(
            link='ca.810.001', name='Bank Cheque Account 1', category='Assets',
            sub_category='Assets', user_id=uid, is_active=True)
        db.session.add(bank)
        db.session.flush()
        stmt = _bank_stmt(uid, bank)
        for day in range(1, 22):
            db.session.add(Transaction(
                date=datetime(2025, 6, day),
                description=newest_desc if day == 21 else (
                    oldest_desc if day == 1 else f'WO11045-mid-{day:02d}'),
                amount=float(day),
                user_id=uid,
                account_id=bank.id,
                file_id=stmt.id))
        db.session.commit()

    html = client.get(f'/dashboard?financial_year={FY}').get_data(as_text=True)
    assert LABEL_ACTIVITY_COUNT_AND_RECENT in html
    assert re.search(r'Transaction Count[\s\S]*?<h2>\s*21\s*</h2>', html)
    assert newest_desc in html
    assert oldest_desc not in html
    recent_block = html.split('Recent Transactions', 1)[1]
    tbody = recent_block.split('<tbody>', 1)[1].split('</tbody>', 1)[0]
    assert tbody.count('<tr>') == 20