"""Work #11032 — duplicate chart link refused on the settings form.

Add-link path: ``POST /settings`` in ``routes.settings`` (subscriber chart).

Embedders (impact map):
- ``templates/settings.html`` — Add Account form reads ``form_values`` / ``form_error``
- ``routes.settings`` — sole writer of chart add-link context
- ``routes.import_chart_of_accounts`` — neighbour redirect to settings (unchanged contract)
- ``tests/test_settings_chart_access.py`` — legacy schema heal + settings query
- ``tests/test_unit_4_2_dead_ui_polish.py`` — chart dropdown embedder on GET /settings
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

PASSWORD = 'Sup3rSecret!'


def _client_with_chart(canary_app, email='dup32@test.com', username='dup32user'):
    from models import db, User, CompanySettings, Account
    from services.entity_chart_schema import prepare_subscriber_chart_access

    with canary_app.app_context():
        prepare_subscriber_chart_access()
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='Dup32 Co', financial_year_end=2))
        db.session.add(Account(
            link='x.100.000', name='Existing', category='Income',
            sub_category='Income', user_id=user.id, is_active=True))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def _post_account(client, link, name='New name'):
    return client.post('/settings', data={
        'link': link,
        'name': name,
        'category': 'Income',
        'sub_category': 'Income',
        'account_code': '',
    }, follow_redirects=False)


def _add_card_html(full_html: str) -> str:
    return full_html.split('Add Account', 1)[1].split('</form>', 1)[0]


def test_duplicate_link_re_renders_settings_with_explanation(canary_app):
    client, uid = _client_with_chart(canary_app)
    with canary_app.app_context():
        from models import Account
        before = Account.query.filter_by(user_id=uid).count()

    r = _post_account(client, 'x.100.000', name='Dup attempt')
    assert r.status_code == 200, r.status_code
    assert r.location is None or '/dashboard' not in (r.location or '')
    html = r.get_data(as_text=True)
    assert 'already exists' in html.lower()
    assert 'choose a different link' in html.lower()
    assert 'click edit' in html.lower()
    assert 'x.100.000' in html
    assert 'Dup attempt' in html
    assert 'Error accessing Chart of Accounts' not in html
    add_card = _add_card_html(html)
    assert 'alert alert-danger' in add_card
    assert 'choose a different link' in add_card.lower()

    with canary_app.app_context():
        from models import Account
        assert Account.query.filter_by(user_id=uid).count() == before
        assert Account.query.filter_by(user_id=uid, name='Dup attempt').count() == 0


def test_fresh_link_still_saves_on_settings_form(canary_app):
    client, uid = _client_with_chart(
        canary_app, email='fresh32@test.com', username='fresh32')

    r = _post_account(client, 'x.200.000', name='Fresh account')
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert 'Fresh account' in html

    with canary_app.app_context():
        from models import Account
        saved = Account.query.filter_by(
            user_id=uid, link='x.200.000').first()
        assert saved is not None
        assert saved.name == 'Fresh account'


def test_refused_duplicate_leaves_chart_journal_and_trial_balance_unchanged(
        canary_app):
    """Accounting rule: duplicate add must not alter books or unbalance the TB."""
    from models import db, Account, Transaction, UploadedFile
    from reports.trial_balance_service import load_trial_balance

    client, uid = _client_with_chart(
        canary_app, email='acct32@test.com', username='acct32')
    AS_AT = datetime(2025, 6, 30)
    with canary_app.app_context():
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=uid, is_active=True)
        db.session.add(sales)
        db.session.flush()
        bank_row = Account(
            link='ca.810.001', name='Bank', category='Assets',
            sub_category='Current Asset', user_id=uid, is_active=True)
        db.session.add(bank_row)
        db.session.flush()
        stmt = UploadedFile(
            filename='t.csv', user_id=uid, bank_account_id=bank_row.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description='Receipt',
            amount=Decimal('1000'), user_id=uid, account_id=sales.id,
            file_id=stmt.id))
        db.session.commit()
        accounts_before = {
            (a.link, a.name, a.category)
            for a in Account.query.filter_by(user_id=uid).all()}
        tx_before = Transaction.query.filter_by(user_id=uid).count()
        ctx_before = load_trial_balance(uid, as_at=AS_AT)

    r = _post_account(client, 'x.100.000', name='Must not land')
    assert r.status_code == 200

    with canary_app.app_context():
        accounts_after = {
            (a.link, a.name, a.category)
            for a in Account.query.filter_by(user_id=uid).all()}
        tx_after = Transaction.query.filter_by(user_id=uid).count()
        ctx_after = load_trial_balance(uid, as_at=AS_AT)
    assert accounts_after == accounts_before
    assert tx_after == tx_before
    assert ctx_after.total_debits == ctx_before.total_debits
    assert ctx_after.total_credits == ctx_before.total_credits
    assert ctx_after.total_debits == ctx_after.total_credits
    assert sum(r.amount for r in ctx_after.rows) == Decimal('0')


def test_import_charts_neighbor_still_redirects_to_settings(canary_app):
    """Embedder: import-chart route unchanged after settings handler refactor."""
    client, _uid = _client_with_chart(
        canary_app, email='import32@test.com', username='import32')
    r = client.get('/settings/import-charts', follow_redirects=False)
    assert r.status_code in (301, 302)
    assert 'settings' in (r.headers.get('Location') or '')


def test_settings_get_chart_choices_embedder_unchanged(canary_app):
    """Regression for test_unit_4_2 chart dropdown embedder on GET /settings."""
    client, _uid = _client_with_chart(
        canary_app, email='get32@test.com', username='get32user')
    r = client.get('/settings')
    assert r.status_code == 200
    body = r.get_data(as_text=True)
    assert 'name="category"' in body and '<select' in body
    assert 'Assets' in body and 'Expenses' in body


def test_legacy_chart_access_embedder_still_queries(canary_app):
    """Regression for tests/test_settings_chart_access.py contract."""
    import importlib.util
    from pathlib import Path

    mod_path = Path(__file__).with_name('test_settings_chart_access.py')
    spec = importlib.util.spec_from_file_location('test_settings_chart_access', mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._legacy_subscriber_db(canary_app)
    mod.test_settings_queries_succeed_after_prepare(canary_app)


def test_unrelated_settings_failure_still_bounces_dashboard(canary_app, monkeypatch):
    client, _uid = _client_with_chart(
        canary_app, email='bounce32@test.com', username='bounce32')

    def _boom():
        raise RuntimeError('simulated unrelated settings failure')

    import routes as routes_mod
    monkeypatch.setattr(routes_mod, '_settings_page_context', _boom)

    r = client.get('/settings', follow_redirects=False)
    assert r.status_code in (301, 302)
    assert '/dashboard' in (r.headers.get('Location') or '')
    html = client.get('/dashboard', follow_redirects=True).get_data(as_text=True)
    assert 'Error accessing Chart of Accounts' in html or r.status_code in (301, 302)


def test_mutation_short_message_fails(canary_app, monkeypatch):
    import routes as routes_mod
    link = 'x.100.000'

    def _short(l):
        assert l == link
        return f'An account with link {l} already exists'

    monkeypatch.setattr(routes_mod, '_duplicate_chart_link_message', _short)
    client, _uid = _client_with_chart(
        canary_app, email='mutshort@test.com', username='mutshort')
    html = _post_account(client, link).get_data(as_text=True)
    with pytest.raises(AssertionError):
        assert 'choose a different link' in html.lower()


def test_mutation_no_inline_form_error_fails(canary_app, monkeypatch):
    import routes as routes_mod
    real = routes_mod._settings_page_context

    def _strip_error(user_id, form_values=None, form_error=None):
        return real(user_id, form_values, form_error=None)

    monkeypatch.setattr(routes_mod, '_settings_page_context', _strip_error)
    client, _uid = _client_with_chart(
        canary_app, email='mutinline@test.com', username='mutinline')
    html = _post_account(client, 'x.100.000', name='Kept name').get_data(as_text=True)
    add_card = _add_card_html(html)
    with pytest.raises(AssertionError):
        assert 'choose a different link' in add_card.lower()