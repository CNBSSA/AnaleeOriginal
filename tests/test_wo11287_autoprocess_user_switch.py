"""Work #11287 — per-user auto-process on import switch (default OFF)."""
from __future__ import annotations

import threading
import time

from sqlalchemy import text

from models import User, db
from services.auto_process import (
    schedule_file_autoprocess,
    user_autoprocess_on_import_enabled,
)


def _user(app, *, autoprocess_on_import=False, email='wo11287@test.com'):
    with app.app_context():
        user = User(
            username=email.split('@')[0],
            email=email,
            subscription_status='active',
            autoprocess_on_import=autoprocess_on_import,
        )
        user.set_password('password')
        db.session.add(user)
        db.session.commit()
        return user.id


def test_default_off_import_does_not_start_autoprocess(app, monkeypatch):
    """New users default OFF — global gate ON must not start work alone."""
    monkeypatch.setenv('ANALEE_AUTOPROCESS_ON_IMPORT', '1')
    uid = _user(app, autoprocess_on_import=False)
    assert schedule_file_autoprocess(app, file_id=99, user_id=uid) is False


def test_user_on_and_global_on_starts_autoprocess(app, monkeypatch):
    monkeypatch.setenv('ANALEE_AUTOPROCESS_ON_IMPORT', '1')
    started = threading.Event()

    def _fake_batch(file_id, user_id, offset=0, **kwargs):
        started.set()
        return {
            'processed': 0, 'applied': 0, 'explained': 0, 'from_history': 0,
            'has_more': False, 'next_offset': offset,
        }

    monkeypatch.setattr(
        'services.analyze_processing.process_transaction_batch', _fake_batch,
    )
    uid = _user(app, autoprocess_on_import=True, email='wo11287-on@test.com')
    assert schedule_file_autoprocess(app, file_id=1, user_id=uid) is True
    assert started.wait(timeout=5), 'background auto-process never ran'


def test_user_on_global_off_does_not_start(app, monkeypatch):
    monkeypatch.setenv('ANALEE_AUTOPROCESS_ON_IMPORT', '0')
    uid = _user(app, autoprocess_on_import=True, email='wo11287-global-off@test.com')
    assert schedule_file_autoprocess(app, file_id=2, user_id=uid) is False


def test_switch_is_per_user(app, monkeypatch):
    monkeypatch.setenv('ANALEE_AUTOPROCESS_ON_IMPORT', '1')

    def _noop_batch(file_id, user_id, offset=0, **kwargs):
        return {
            'processed': 0, 'applied': 0, 'explained': 0, 'from_history': 0,
            'has_more': False, 'next_offset': offset,
        }

    monkeypatch.setattr(
        'services.analyze_processing.process_transaction_batch', _noop_batch,
    )
    uid_off = _user(app, autoprocess_on_import=False, email='wo11287-a@test.com')
    uid_on = _user(app, autoprocess_on_import=True, email='wo11287-b@test.com')
    assert schedule_file_autoprocess(app, file_id=3, user_id=uid_off) is False
    assert schedule_file_autoprocess(app, file_id=4, user_id=uid_on) is True


def test_setting_persists_via_company_settings(canary_app, monkeypatch):
    """Toggle survives save and reload on Company Settings."""
    monkeypatch.setenv('ANALEE_ENTITLEMENT_ENFORCED', 'False')
    app = canary_app
    client = app.test_client()
    email = 'wo11287-settings@test.com'
    client.post('/auth/register', data={
        'username': 'wo11287settings',
        'email': email,
        'password': 'Sup3rSecret!',
        'confirm_password': 'Sup3rSecret!',
    })
    client.post('/auth/login', data={'email': email, 'password': 'Sup3rSecret!'})

    with app.app_context():
        from models import Entity
        ent = Entity.query.first()
        assert ent is not None

    page = client.get('/company-settings')
    assert page.status_code == 200
    assert 'Auto-process statements on import' in page.get_data(as_text=True)

    client.post('/company-settings', data={
        'company_name': 'WO11287 Co',
        'financial_year_end': '2',
        'entity_id': str(ent.id),
        'autoprocess_on_import': 'y',
    }, follow_redirects=False)

    with app.app_context():
        user = User.query.filter_by(email=email).first()
        assert user.autoprocess_on_import is True

    with app.app_context():
        again = User.query.filter_by(email=email).first()
        assert again.autoprocess_on_import is True
        again.autoprocess_on_import = False
        db.session.commit()

    with app.app_context():
        assert User.query.filter_by(email=email).first().autoprocess_on_import is False


def test_null_autoprocess_column_reads_as_off_for_legacy_user(app, monkeypatch):
    """Post-migration rows keep NULL (no backfill) — must behave as OFF, not on."""
    monkeypatch.setenv('ANALEE_AUTOPROCESS_ON_IMPORT', '1')
    with app.app_context():
        user = User(
            username='legacynull',
            email='wo11287-null@test.com',
            subscription_status='active',
        )
        user.set_password('password')
        db.session.add(user)
        db.session.flush()
        uid = user.id
        db.session.execute(
            text('UPDATE "user" SET autoprocess_on_import = NULL WHERE id = :id'),
            {'id': uid},
        )
        db.session.commit()
        db.session.expire_all()
        stored = db.session.execute(
            text('SELECT autoprocess_on_import FROM "user" WHERE id = :id'),
            {'id': uid},
        ).scalar()
        assert stored is None, 'fixture must be a real NULL column value'

        assert user_autoprocess_on_import_enabled(uid) is False
        assert schedule_file_autoprocess(app, file_id=50, user_id=uid) is False


def test_new_user_column_defaults_off(app):
    with app.app_context():
        user = User(
            username='defoff',
            email='defoff@test.com',
            subscription_status='active',
        )
        user.set_password('x')
        db.session.add(user)
        db.session.commit()
        db.session.refresh(user)
        assert user.autoprocess_on_import in (False, None)