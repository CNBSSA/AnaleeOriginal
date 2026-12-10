"""Work #11020 — CLUB_HUB_HOME_URL must be readable from env via app config.

The Practice Club nav link in base.html is club_session-only (unchanged here).
This row is only whether CLUB_HUB_HOME_URL in the environment reaches
app.config so staging can point at a non-live hub without a code change.
"""
import os
import re
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from test_club_sso import PUB, _token

_LIVE_DEFAULT = 'https://www.accountantsclubhouse.com/home/'
_PASSWORD = 'Sup3rSecret!'
_BASE_HTML = Path(__file__).resolve().parent.parent / 'templates' / 'base.html'
_CLUB_GUARD = "{% if session.get('club_session') %}"


def _base_boot_env(**extra):
    fd, db_path = tempfile.mkstemp(suffix='.db', prefix='wo11020_')
    os.close(fd)
    env = {
        'DATABASE_URL': f'sqlite:///{db_path}',
        'FLASK_SECRET_KEY': 'wo11020-test-secret',
        'HUB_JWT_PUBLIC_KEY': PUB,
        'CLUB_ENABLED': 'True',
    }
    env.update(extra)
    return env, db_path


def _create_booted_app(env, *, monkeypatch=None):
    """Boot create_app() with a fixed environment (reads env at call time)."""
    if monkeypatch is not None:
        monkeypatch.delenv('CLUB_HUB_HOME_URL', raising=False)
    with mock.patch.dict(os.environ, env, clear=False):
        from app import create_app

        app = create_app()
        app.config['WTF_CSRF_ENABLED'] = False
        app.config['TESTING'] = True
        return app


def _provision_direct_login_user(app):
    from models import CompanySettings, User, db

    with app.app_context():
        user = User(
            username='wo11020direct',
            email='wo11020-direct@example.com',
            subscription_status='active',
        )
        user.set_password(_PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(
            CompanySettings(
                user_id=user.id,
                company_name='Direct Login Co',
                financial_year_end=2,
            )
        )
        db.session.commit()


def _direct_login_dashboard(app):
    client = app.test_client()
    client.post(
        '/auth/login',
        data={'email': 'wo11020-direct@example.com', 'password': _PASSWORD},
    )
    resp = client.get('/dashboard')
    return resp.status_code, resp.get_data(as_text=True)


def test_app_config_reads_club_hub_home_url_from_environment():
    """Fails on unfixed code: CLUB_HUB_HOME_URL env never lands in app.config."""
    staging = 'https://staging-hub.example.com/home/'
    env, db_path = _base_boot_env(CLUB_HUB_HOME_URL=staging)
    try:
        app = _create_booted_app(env)
        assert app.config.get('CLUB_HUB_HOME_URL') == staging
    finally:
        os.remove(db_path)


def test_app_config_keeps_live_default_when_env_unset(monkeypatch):
    """Ambient CLUB_HUB_HOME_URL in the process must not affect the unset case."""
    bogus = 'https://bogus-ambient.example.com/home/'
    monkeypatch.setenv('CLUB_HUB_HOME_URL', bogus)
    env, db_path = _base_boot_env()
    try:
        app = _create_booted_app(env, monkeypatch=monkeypatch)
        resolved = app.config.get('CLUB_HUB_HOME_URL')
        assert resolved == _LIVE_DEFAULT
        assert resolved != bogus
    finally:
        os.remove(db_path)


def test_club_session_nav_href_uses_configured_hub_url():
    """Club SSO → dashboard must render the env-configured hub URL in the link."""
    staging = 'https://staging-hub.example.com/home/'
    env, db_path = _base_boot_env(CLUB_HUB_HOME_URL=staging)
    try:
        app = _create_booted_app(env)
        client = app.test_client()
        with mock.patch.dict(os.environ, env, clear=False):
            client.get(f"/sso/enter/?token={_token(member_id=9, seat_id=2)}")
        html = client.get('/dashboard', follow_redirects=True).get_data(as_text=True)
        assert 'href="' + staging + '"' in html or staging in html
        assert re.search(r'href="[^"]*staging-hub\.example\.com/home/"', html)
    finally:
        os.remove(db_path)


def test_direct_login_still_hides_practice_club_link(canary_app):
    """Visibility rule unchanged — direct auth, no club_session, no nav link."""
    _provision_direct_login_user(canary_app)
    status, html = _direct_login_dashboard(canary_app)
    assert status == 200
    assert 'Logout' in html
    assert '&larr; Practice Club' not in html

    original = _BASE_HTML.read_text(encoding='utf-8')
    assert _CLUB_GUARD in original
    mutated = original.replace(_CLUB_GUARD, '{% if true %}', 1)
    _BASE_HTML.write_text(mutated, encoding='utf-8')
    try:
        canary_app.jinja_env.cache.clear()
        _status_mut, html_mut = _direct_login_dashboard(canary_app)
        assert _status_mut == 200
        assert '&larr; Practice Club' in html_mut, (
            'mutation safeguard: dropping club_session guard must expose the link '
            'so this test fails on the real template if the guard is removed'
        )
    finally:
        _BASE_HTML.write_text(original, encoding='utf-8')
        canary_app.jinja_env.cache.clear()