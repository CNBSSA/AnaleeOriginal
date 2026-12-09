"""Work #11032 — duplicate chart link refused on the settings form.

Add-link path: ``POST /settings`` in ``routes.settings`` (subscriber chart).

Pre-965fe8e: ``db.session.commit()`` raised ``IntegrityError``, caught by the
route's outer ``except Exception`` → flash 'Error accessing Chart of Accounts'
→ redirect to dashboard (generic bounce, silent duplicate).
"""
from __future__ import annotations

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


def test_duplicate_link_re_renders_settings_with_explanation(canary_app):
    client, uid = _client_with_chart(canary_app)
    before = None
    with canary_app.app_context():
        from models import Account
        before = Account.query.filter_by(user_id=uid).count()

    r = _post_account(client, 'x.100.000', name='Dup attempt')
    assert r.status_code == 200, r.status_code
    assert r.location is None or '/dashboard' not in (r.location or '')
    html = r.get_data(as_text=True)
    assert 'already exists' in html.lower()
    assert 'choose a different link' in html.lower()
    assert 'alert alert-danger' in html
    assert 'x.100.000' in html
    assert 'Error accessing Chart of Accounts' not in html

    with canary_app.app_context():
        from models import Account
        assert Account.query.filter_by(user_id=uid).count() == before
        assert Account.query.filter_by(user_id=uid, name='Dup attempt').count() == 0


def test_fresh_link_still_saves_on_settings_form(canary_app):
    client, uid = _client_with_chart(canary_app, email='fresh32@test.com', username='fresh32')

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