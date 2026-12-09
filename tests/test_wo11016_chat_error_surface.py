"""Work #11016 — AI chat failure surface (characterise + pin).

Unfixed ``chat.routes.send_message`` (develop):
- Missing ``ANTHROPIC_API_KEY``: ``success: false``, ``error: 'AI service temporarily
  unavailable'`` → UI prefixes with ``Sorry, I encountered an error:`` (system bubble).
- ``messages.create`` raises: caught in ``generate_ai_response``, returned a generic
  apology with ``success: true`` (no mention of unavailability or unchanged records).
- Unexpected errors in ``send_message``: ``success: false``, ``error: str(exception)``
  (raw exception text to the browser).
- Code paths: ``send_message`` → ``get_openai_client`` / ``generate_ai_response``;
  outer ``except`` on line ~92 historically leaked ``str(e)``.
"""
from __future__ import annotations

import pytest

PASSWORD = 'Sup3rSecret!'


@pytest.fixture
def chat_user_client(canary_app):
    from models import db, User, CompanySettings

    email = 'chater16@test.com'
    with canary_app.app_context():
        user = User(username='chater16', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='Chat16', financial_year_end=2))
        db.session.commit()
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return canary_app, client


def _post(client, message='What is my total income?'):
    return client.post(
        '/chat/send',
        json={'message': message},
        headers={'Content-Type': 'application/json'},
    )


def test_success_path_response_text_unchanged_when_ai_works(chat_user_client, monkeypatch):
    app, client = chat_user_client
    expected = 'Your trial balance income for this year is R1,234.56.'

    class _Messages:
        @staticmethod
        def create(**_kw):
            class _Block:
                text = expected

            class _Resp:
                content = [_Block()]

            return _Resp()

    class _Client:
        messages = _Messages()

    monkeypatch.setattr('chat.routes.get_openai_client', lambda: _Client())
    body = _post(client).get_json()
    assert body['success'] is True
    assert body['response'] == expected


def test_missing_ai_client_returns_graceful_assistant_message_not_raw_error(
    chat_user_client, monkeypatch,
):
    _, client = chat_user_client
    monkeypatch.setattr('chat.routes.get_openai_client', lambda: None)
    body = _post(client).get_json()
    assert body['success'] is True
    msg = body['response']
    assert 'unavailable' in msg.lower()
    assert 'nothing' in msg.lower() and 'changed' in msg.lower()
    assert 'ANTHROPIC' not in msg
    assert 'Traceback' not in msg
    assert body.get('error') is None


def test_api_outage_returns_graceful_assistant_message(chat_user_client, monkeypatch):
    _, client = chat_user_client

    class _Client:
        class messages:
            @staticmethod
            def create(**_kw):
                raise RuntimeError('connection reset by peer')

    monkeypatch.setattr('chat.routes.get_openai_client', lambda: _Client())
    body = _post(client).get_json()
    assert body['success'] is True
    msg = body['response']
    assert 'unavailable' in msg.lower()
    assert 'connection reset' not in msg
    assert 'Traceback' not in msg


def test_context_build_failure_never_returns_raw_exception_string(
    chat_user_client, monkeypatch,
):
    _, client = chat_user_client

    def _boom(*_a, **_k):
        raise ValueError('database blew up internally')

    monkeypatch.setattr('chat.routes.get_openai_client', lambda: object())
    monkeypatch.setattr('chat.routes.get_financial_context', _boom)
    body = _post(client).get_json()
    assert body['success'] is True
    assert 'database blew up' not in body.get('response', '')
    assert 'database blew up' not in body.get('error', '')