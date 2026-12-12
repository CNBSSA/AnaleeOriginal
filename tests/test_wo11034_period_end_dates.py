"""Work #11034 — period-end labels use the last calendar day, not the day after.

``get_financial_year`` stores ``end_date`` as exclusive (start of the day after
the year closes). User-facing copy must use
``CompanySettings.financial_year_period_end_inclusive`` — never the raw bound.

Unfixed regressions (pre-965fe8e): dashboard passed ``fy_finish`` (exclusive)
to the template; ``trial_balance_export`` passed ``ctx.end_date`` into the
Excel meta while ``export_filename`` already used the inclusive day.
``trial_balance_service.py`` is frozen; callers fix labels only.
"""
from __future__ import annotations

import io
from datetime import datetime

import openpyxl

PASSWORD = 'Sup3rSecret!'


def _feb_fy_client(canary_app, email='pe34@test.com', username='pe34user'):
    from models import db, User, CompanySettings, Account
    from services.entity_chart_schema import prepare_subscriber_chart_access

    with canary_app.app_context():
        prepare_subscriber_chart_access()
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='PE34 Co', financial_year_end=2))
        bank = Account(
            link='ca.810.001', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            user_id=user.id, is_active=True)
        db.session.add_all([bank, sales])
        db.session.commit()
        bank_id = bank.id
        sales_id = sales.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, bank_id, sales_id


def _income_expense_caption(html: str) -> str:
    return html.split('Total Income')[1].split('Total Expenses')[0]


def test_dashboard_fy2026_caption_ends_28_feb_2027(canary_app):
    client, _, _ = _feb_fy_client(canary_app)
    html = client.get('/dashboard?financial_year=2026').get_data(as_text=True)
    cap = _income_expense_caption(html)
    assert '28 Feb 2027' in cap
    assert '01 Mar 2027' not in cap


def test_dashboard_fy2027_caption_ends_29_feb_2028_leap(canary_app):
    from models import db, Transaction, UploadedFile, User

    client, bank_id, sales_id = _feb_fy_client(
        canary_app, email='leap34@test.com', username='leap34user')
    with canary_app.app_context():
        uid = User.query.filter_by(email='leap34@test.com').first().id
        f = UploadedFile(filename='fy27.csv', user_id=uid, bank_account_id=bank_id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2027, 6, 1), description='FY27', amount=100.0,
            user_id=uid, account_id=sales_id, file_id=f.id))
        db.session.commit()
    html = client.get('/dashboard?financial_year=2027').get_data(as_text=True)
    cap = _income_expense_caption(html)
    assert '29 Feb 2028' in cap
    assert '01 Mar 2028' not in cap


def _export_meta_and_filename(client, *, as_at: str):
    resp = client.get(f'/trial-balance/export?as_at={as_at}')
    assert resp.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(resp.data))
    meta = ' '.join(
        str(c) for row in wb.active.iter_rows(values_only=True) for c in row if c)
    disp = resp.headers.get('Content-Disposition') or ''
    return meta, disp


def test_trial_balance_export_fy2026_as_at_matches_filename(canary_app):
    from models import db, Transaction, UploadedFile, User

    client, bank_id, sales_id = _feb_fy_client(
        canary_app, email='tb34@test.com', username='tb34')
    with canary_app.app_context():
        uid = User.query.filter_by(email='tb34@test.com').first().id
        f = UploadedFile(filename='t.csv', user_id=uid, bank_account_id=bank_id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2026, 6, 1), description='In', amount=100.0,
            user_id=uid, account_id=sales_id, file_id=f.id))
        db.session.commit()

    meta, disp = _export_meta_and_filename(client, as_at='2027-02-28')
    assert 'as at 2027-02-28' in meta
    assert 'as at 2027-03-01' not in meta
    assert 'analee-trial-balance-2027-02-28' in disp


def test_trial_balance_export_leap_as_at_29_feb_2028(canary_app):
    from models import db, Transaction, UploadedFile, User

    client, bank_id, sales_id = _feb_fy_client(
        canary_app, email='tbleap34@test.com', username='tbleap34')
    with canary_app.app_context():
        uid = User.query.filter_by(email='tbleap34@test.com').first().id
        f = UploadedFile(filename='t.csv', user_id=uid, bank_account_id=bank_id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2027, 6, 1), description='In', amount=50.0,
            user_id=uid, account_id=sales_id, file_id=f.id))
        db.session.commit()

    meta, disp = _export_meta_and_filename(client, as_at='2028-02-29')
    assert 'as at 2028-02-29' in meta
    assert 'as at 2028-03-01' not in meta
    assert 'analee-trial-balance-2028-02-29' in disp