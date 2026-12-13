"""Work #11034 — period-end labels use the last calendar day, not the day after.

``get_financial_year`` stores ``end_date`` as exclusive (start of the day after
the year closes). User-facing copy must use
``CompanySettings.financial_year_period_end_inclusive`` — never the raw bound.

Unfixed regressions (pre-965fe8e): dashboard passed ``fy_finish`` (exclusive)
to the template; ``trial_balance_export`` passed ``ctx.end_date`` into the
Excel meta while ``export_filename`` already used the inclusive day.
``fileit_push.file_trial_balance`` must send the same inclusive ``period_end``
in FileIt metadata. ``trial_balance_service.py`` is frozen; callers fix labels only.
"""
from __future__ import annotations

import io
import json
from datetime import datetime
from decimal import Decimal
from unittest import mock

import openpyxl
import pytest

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


def _fileit_wire(monkeypatch, *, capture: dict):
    """Mock FileIt POST and stash uploaded metadata (no network)."""
    monkeypatch.setenv('FILEIT_API_BASE_URL', 'https://fileit.test')
    monkeypatch.setenv('FILEIT_API_TOKEN', 'osk_test')
    monkeypatch.setenv('CLUB_PRACTICE_SYNC_URL', 'https://hub.test/practice/sync/')
    monkeypatch.setenv('CLUB_PRACTICE_SYNC_TOKEN', 'hub-token')

    class _R:
        status_code = 201

        def json(self):
            return {'id': 1}

    def post(url, **kw):
        if url == 'https://hub.test/practice/resolve/':
            return _R()
        if url.endswith('/auth/token'):
            return mock.Mock(status_code=200, json=lambda: {'access_token': 'tok', 'expires_in': 600})
        if url.endswith('/documents'):
            capture['metadata'] = json.loads(kw['data']['metadata'])
            capture['filename'] = kw['files']['file'][0]
            return _R()
        raise AssertionError(url)

    monkeypatch.setattr('fileit_pull.requests.post', mock.Mock(side_effect=post))
    monkeypatch.setattr('fileit_pull.resolve_folder', lambda ref: 'folder-1')
    monkeypatch.setattr('fileit_pull.configured', lambda: True)


def _fileit_metadata_for_period(canary_app, monkeypatch, *, as_at: str, email: str, username: str):
    """Load a real trial balance and file it; return FileIt JSON metadata."""
    from models import CompanySettings, Transaction, UploadedFile, User, db
    import fileit_push
    from reports.trial_balance_service import (
        build_booksxperts_trial_balance_xlsx,
        export_filename,
        load_trial_balance,
    )

    _client, bank_id, sales_id = _feb_fy_client(canary_app, email=email, username=username)
    with canary_app.app_context():
        uid = User.query.filter_by(email=email).first().id
        f = UploadedFile(filename='fileit.csv', user_id=uid, bank_account_id=bank_id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2026, 6, 1), description='Sale', amount=100.0,
            user_id=uid, account_id=sales_id, file_id=f.id))
        db.session.commit()
        ctx = load_trial_balance(uid, as_at=datetime.strptime(as_at, '%Y-%m-%d'))
        content = build_booksxperts_trial_balance_xlsx(
            ctx.rows, company_name='PE34 Co',
            period_end=CompanySettings.financial_year_period_end_inclusive(ctx.end_date))
        filename = export_filename(ctx.end_date)

    capture: dict = {}
    _fileit_wire(monkeypatch, capture=capture)
    fileit_push.file_trial_balance(
        'club-test', filename=filename, content=content, ctx=ctx, key='analee-tb-test')
    return capture['metadata'], ctx, content


def test_fileit_push_metadata_period_end_fy2026_inclusive_last_day(canary_app, monkeypatch):
    meta, ctx, _content = _fileit_metadata_for_period(
        canary_app, monkeypatch, as_at='2027-02-28',
        email='fi34@test.com', username='fi34')
    assert ctx.end_date == datetime(2027, 3, 1)
    assert meta['period_start'] == '2026-03-01'
    assert meta['period_end'] == '2027-02-28'
    assert meta['period_end'] != ctx.end_date.strftime('%Y-%m-%d')


def test_fileit_push_metadata_leap_fy2027_period_end_29_feb_2028(canary_app, monkeypatch):
    meta, ctx, _content = _fileit_metadata_for_period(
        canary_app, monkeypatch, as_at='2028-02-29',
        email='fileap34@test.com', username='fileap34')
    assert ctx.end_date == datetime(2028, 3, 1)
    assert meta['period_end'] == '2028-02-29'
    assert meta['period_end'] != ctx.end_date.strftime('%Y-%m-%d')


def test_fileit_filed_specimen_trial_balance_balances_to_the_cent(canary_app, monkeypatch):
    """Accounting fence: the workbook filed through ``file_trial_balance`` balances."""
    _meta, ctx, content = _fileit_metadata_for_period(
        canary_app, monkeypatch, as_at='2027-02-28',
        email='fibal34@test.com', username='fibal34')
    assert ctx.total_debits == ctx.total_credits
    wb = openpyxl.load_workbook(io.BytesIO(content))
    amounts = []
    for row in wb.active.iter_rows(min_row=2, values_only=True):
        if row[0] and row[2] is not None:
            amounts.append(Decimal(str(row[2])))
    debits = sum(a for a in amounts if a > 0)
    credits = -sum(a for a in amounts if a < 0)
    assert debits == credits, f'debits {debits} != credits {credits}, rows {amounts}'
    assert sum(amounts) == Decimal('0')


def test_mutation_fileit_period_end_exclusive_bound_fails(canary_app, monkeypatch):
    """Safeguard: reverting metadata to the raw exclusive end must fail the pin."""
    from models import CompanySettings

    monkeypatch.setattr(
        CompanySettings,
        'financial_year_period_end_inclusive',
        staticmethod(lambda end_exclusive: end_exclusive),
    )
    meta, ctx, _ = _fileit_metadata_for_period(
        canary_app, monkeypatch, as_at='2027-02-28',
        email='fimut34@test.com', username='fimut34')
    assert meta['period_end'] == '2027-03-01', (
        'mutation must leave the exclusive calendar bound in metadata')
    assert meta['period_end'] == ctx.end_date.strftime('%Y-%m-%d')
    with pytest.raises(AssertionError):
        assert meta['period_end'] == '2027-02-28'


def test_mutation_fileit_leap_period_end_exclusive_bound_fails(canary_app, monkeypatch):
    from models import CompanySettings

    monkeypatch.setattr(
        CompanySettings,
        'financial_year_period_end_inclusive',
        staticmethod(lambda end_exclusive: end_exclusive),
    )
    meta, ctx, _ = _fileit_metadata_for_period(
        canary_app, monkeypatch, as_at='2028-02-29',
        email='fimutleap34@test.com', username='fimutleap34')
    assert meta['period_end'] == '2028-03-01'
    assert meta['period_end'] == ctx.end_date.strftime('%Y-%m-%d')
    with pytest.raises(AssertionError):
        assert meta['period_end'] == '2028-02-29'