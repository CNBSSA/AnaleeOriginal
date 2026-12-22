"""WO #11007 — CSV/Excel upload must offer provisioned bank accounts.

Regression: Company Settings can record entity type without copying chart rows
(migration / partial data). Upload showed an empty, blocking bank list even though
the warning pointed users at Company Settings — which had already been done.
"""
import io
import re

from models import Account, CompanySettings, Entity, User, db


def _register_user(app):
    with app.app_context():
        user = User(
            username='wo11007',
            email='wo11007@example.com',
            subscription_status='active',
        )
        user.set_password('Sup3rSecret!')
        db.session.add(user)
        db.session.commit()
        return user.id


def _login(client, email='wo11007@example.com'):
    resp = client.post(
        '/auth/login',
        data={'email': email, 'password': 'Sup3rSecret!'},
    )
    assert '/login' not in resp.headers.get('Location', '')


def test_upload_lists_bank_after_entity_on_settings_without_chart_rows(canary_app):
    """Entity type saved on settings, chart not copied — upload must backfill."""
    app = canary_app
    user_id = _register_user(app)
    with app.app_context():
        entity = Entity.query.order_by(Entity.name).first()
        assert entity is not None
        db.session.add(
            CompanySettings(
                user_id=user_id,
                company_name='Configured Co',
                financial_year_end=12,
                entity_id=entity.id,
            )
        )
        db.session.commit()
        assert Account.query.filter_by(user_id=user_id).count() == 0

    client = app.test_client()
    _login(client)
    resp = client.get('/bank-statements/upload')
    assert resp.status_code == 200
    html = resp.data.decode()
    assert 'No bank account yet' not in html
    options = re.findall(r'<option[^>]*value="([^"]*)"[^>]*>([^<]*)', html)
    assert any('Bank Cheque Account 1' in label for _, label in options)

    with app.app_context():
        bank = (
            Account.query.filter(
                Account.user_id == user_id,
                Account.link.like('ca.810%'),
                Account.is_active.is_(True),
            )
            .order_by(Account.link)
            .first()
        )
        assert bank is not None
        account_id = bank.id

    csv_bytes = (
        'Date,Amount,Description\n'
        '2025-04-03,-50.00,POS\n'
        '2025-04-04,1000.00,SALARY\n'
    ).encode()
    resp = client.post(
        '/bank-statements/upload',
        data={
            'account': str(account_id),
            'file': (io.BytesIO(csv_bytes), 'stmt.csv'),
        },
        content_type='multipart/form-data',
        headers={'X-Requested-With': 'XMLHttpRequest'},
    )
    body = resp.get_json()
    assert resp.status_code == 200, body
    assert body['success'] is True


def test_configured_company_one_bank_listed_and_csv_uploads(canary_app):
    """Required rule test: one bank account on screen, statement imports against it."""
    app = canary_app
    user_id = _register_user(app)
    with app.app_context():
        entity = Entity.query.order_by(Entity.name).first()
        bank = Account(
            name='Business Cheque',
            link='ca.810.099',
            category='Assets',
            user_id=user_id,
            is_active=True,
        )
        db.session.add(bank)
        db.session.add(
            CompanySettings(
                user_id=user_id,
                company_name='One Bank Co',
                financial_year_end=12,
                entity_id=entity.id,
            )
        )
        db.session.commit()
        account_id = bank.id

    client = app.test_client()
    _login(client)
    resp = client.get('/bank-statements/upload')
    assert resp.status_code == 200
    html = resp.data.decode()
    assert f'value="{account_id}"' in html
    assert 'Business Cheque' in html
    assert 'No bank account yet' not in html

    csv_bytes = b'Date,Amount,Description\n2025-06-01,-10.00,Fee\n'
    resp = client.post(
        '/bank-statements/upload',
        data={
            'account': str(account_id),
            'file': (io.BytesIO(csv_bytes), 'one.csv'),
        },
        content_type='multipart/form-data',
        headers={'X-Requested-With': 'XMLHttpRequest'},
    )
    body = resp.get_json()
    assert resp.status_code == 200, body
    assert body['success'] is True