"""Work #11002 — first login submit must accept the page's CSRF token."""
from __future__ import annotations

import re

import pytest

PASSWORD = 'Sup3rSecret!'
EMAIL = 'firstlogin@csrf.test'


def _login_form_hidden_fields(html: str) -> dict[str, str]:
    """Hidden inputs from the login POST form (attribute order tolerant)."""
    for match in re.finditer(r'<form\b([^>]*)>(.*?)</form>', html, re.S | re.I):
        attrs, body = match.group(1), match.group(2)
        if not re.search(r'method=["\']?post', attrs, re.I):
            continue
        if 'login' not in attrs and '/auth/login' not in attrs:
            continue
        fields = {}
        for inp in re.finditer(r'<input\b([^>]+)>', body, re.I):
            tag = inp.group(1)
            if not re.search(r'type=["\']?hidden', tag, re.I):
                continue
            nm = re.search(r'name=["\']([^"\']+)', tag)
            val = re.search(r'value=["\']([^"\']*)', tag)
            if nm:
                fields[nm.group(1)] = val.group(1) if val else ''
        return fields
    raise AssertionError('login POST form not found in page')


@pytest.fixture
def user_and_client(canary_app):
    from models import db, User

    app = canary_app
    app.config['WTF_CSRF_ENABLED'] = True
    with app.app_context():
        user = User(username='firstcsrf', email=EMAIL, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
    client = app.test_client()
    return app, client


def test_first_login_post_with_page_csrf_token_succeeds(user_and_client):
    """Fresh session: GET login, POST with that page's token — must not 400."""
    _app, client = user_and_client
    get_resp = client.get('/auth/login')
    assert get_resp.status_code == 200
    hidden = _login_form_hidden_fields(get_resp.get_data(as_text=True))
    assert 'csrf_token' in hidden, 'login page missing csrf_token hidden field'

    post_resp = client.post(
        '/auth/login',
        data={
            'email': EMAIL,
            'password': PASSWORD,
            **hidden,
        },
    )
    assert post_resp.status_code != 400, post_resp.get_data(as_text=True)[:500]
    assert '/login' not in (post_resp.headers.get('Location') or ''), (
        'first submit should log in, not bounce back to login'
    )


def test_login_survives_second_get_before_first_post(user_and_client):
    """A second GET to /auth/login must not break the first POST from the first page."""
    _app, client = user_and_client
    first_page = client.get('/auth/login')
    hidden = _login_form_hidden_fields(first_page.get_data(as_text=True))
    client.get('/auth/login')
    post_resp = client.post(
        '/auth/login',
        data={'email': EMAIL, 'password': PASSWORD, **hidden},
    )
    assert post_resp.status_code != 400, post_resp.get_data(as_text=True)[:500]
    assert '/login' not in (post_resp.headers.get('Location') or '')


def test_login_post_with_wrong_csrf_token_is_refused(user_and_client):
    _app, client = user_and_client
    client.get('/auth/login')
    assert client.post(
        '/auth/login',
        data={
            'email': EMAIL,
            'password': PASSWORD,
            'csrf_token': 'not-a-valid-token',
        },
    ).status_code == 400