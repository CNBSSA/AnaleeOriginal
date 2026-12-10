"""Work #11013 — report settings gate must not bounce configured companies."""
from __future__ import annotations

import io
from datetime import datetime
from decimal import Decimal

import openpyxl
import pytest

PASSWORD = 'Sup3rSecret!'


def _user_with_books_no_settings_row(app, email='wo11013@test.com', username='wo11013'):
    """Active books (accounts + posted lines) but no ``company_settings`` row."""
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db

    with app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        assert CompanySettings.query.filter_by(user_id=user.id).first() is None

        bank = Account(
            link='ca.810.001', name='Bank Cheque', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True,
        )
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True,
        )
        db.session.add_all([bank, sales])
        db.session.flush()
        stmt = UploadedFile(filename='t.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description='Receipt', amount=Decimal('1000'),
            user_id=user.id, account_id=sales.id, file_id=stmt.id,
        ))
        db.session.commit()
        uid = user.id

    client = app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


@pytest.mark.parametrize('path', [
    '/trial-balance',
    '/trial-balance/export',
    '/cashbook',
    '/financial-insights',
])
def test_configured_books_without_settings_row_do_not_bounce(canary_app, path):
    client, uid = _user_with_books_no_settings_row(canary_app)
    resp = client.get(path, follow_redirects=False)
    assert resp.status_code == 200, (
        f'{path} bounced with {resp.status_code} -> {resp.headers.get("Location")}'
    )
    with canary_app.app_context():
        from models import CompanySettings
        assert CompanySettings.query.filter_by(user_id=uid).first() is not None


_REPORT_PATHS_NO_BOOKS = [
    '/trial-balance',
    '/trial-balance/export',
    '/cashbook',
    '/financial-insights',
]


def _login_empty_user(canary_app, email='empty@test.com', username='empty'):
    from models import CompanySettings, User, db

    with canary_app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        uid = user.id
        assert CompanySettings.query.filter_by(user_id=uid).first() is None

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


@pytest.mark.parametrize('path', _REPORT_PATHS_NO_BOOKS)
def test_unconfigured_user_without_books_redirects_without_materializing_settings(
    canary_app, path,
):
    client, uid = _login_empty_user(canary_app)
    resp = client.get(path, follow_redirects=False)
    assert resp.status_code in (301, 302), f'{path} returned {resp.status_code}'
    assert 'company-settings' in (resp.headers.get('Location') or '')
    with canary_app.app_context():
        from models import CompanySettings
        assert CompanySettings.query.filter_by(user_id=uid).first() is None


def test_api_generate_insights_unconfigured_returns_json_400(canary_app):
    client, _uid = _login_empty_user(
        canary_app, email='api-empty@test.com', username='apiempty',
    )
    resp = client.post('/api/generate-insights', follow_redirects=False)
    assert resp.status_code == 400
    assert resp.is_json
    assert resp.get_json() == {'error': 'Please configure company settings first.'}


def test_trial_balance_export_balances_for_configured_company(canary_app):
    client, _uid = _user_with_books_no_settings_row(
        canary_app, email='bal@test.com', username='baluser',
    )
    resp = client.get('/trial-balance/export?financial_year=2025')
    assert resp.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(resp.data))
    amounts = []
    for row in wb.active.iter_rows(min_row=2, values_only=True):
        if row[0] and row[2] is not None:
            amounts.append(Decimal(str(row[2])))
    debits = sum(a for a in amounts if a > 0)
    credits = -sum(a for a in amounts if a < 0)
    assert debits == credits, f'debits {debits} != credits {credits}, rows {amounts}'
    assert sum(amounts) == Decimal('0'), f'trial balance did not sum to zero: {amounts}'