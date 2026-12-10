"""Work #11020 — CLUB_HUB_HOME_URL must be readable from env via app config.

The Practice Club nav link in base.html is club_session-only (unchanged here).
This row is only whether CLUB_HUB_HOME_URL in the environment reaches
app.config so staging can point at a non-live hub without a code change.
"""
import os
import re
import tempfile
from unittest import mock

import pytest

from test_club_sso import PUB, _token

_LIVE_DEFAULT = 'https://www.accountantsclubhouse.com/home/'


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


def _create_booted_app(env):
    """Boot create_app() with a fixed environment (reads env at call time)."""
    with mock.patch.dict(os.environ, env, clear=False):
        from app import create_app

        app = create_app()
        app.config['WTF_CSRF_ENABLED'] = False
        app.config['TESTING'] = True
        return app


def test_app_config_reads_club_hub_home_url_from_environment():
    """Fails on unfixed code: CLUB_HUB_HOME_URL env never lands in app.config."""
    staging = 'https://staging-hub.example.com/home/'
    env, db_path = _base_boot_env(CLUB_HUB_HOME_URL=staging)
    try:
        app = _create_booted_app(env)
        assert app.config.get('CLUB_HUB_HOME_URL') == staging
    finally:
        os.remove(db_path)


def test_app_config_keeps_live_default_when_env_unset():
    env, db_path = _base_boot_env()
    env.pop('CLUB_HUB_HOME_URL', None)
    try:
        app = _create_booted_app(env)
        assert app.config.get('CLUB_HUB_HOME_URL') == _LIVE_DEFAULT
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
    """Visibility rule unchanged — no club_session, no nav link."""
    client = canary_app.test_client()
    html = client.get('/dashboard', follow_redirects=True).get_data(as_text=True)
    assert '&larr; Practice Club' not in html