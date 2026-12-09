"""Work #11033 — Ask Analee insights panel load characterisation guard."""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

PASSWORD = 'Sup3rSecret!'


def _seed_waiting_txn(canary_app):
    from datetime import datetime
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile, Entity
    from services.entity_chart_rules import provision_chart_if_missing

    with canary_app.app_context():
        user = User(username='i33', email='i33@test.com', subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        entity = Entity.query.first()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='I33', financial_year_end=2,
            entity_id=entity.id if entity else None))
        db.session.flush()
        provision_chart_if_missing(user.id)
        bank = Account.query.filter_by(
            user_id=user.id, is_active=True).filter(
            Account.link.like('ca.810%')).first()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2026, 5, 1), description='Checkers Sandton',
            amount=-250.0, user_id=user.id, account_id=bank.id, file_id=f.id))
        db.session.commit()
        tid = Transaction.query.filter_by(user_id=user.id).first().id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'i33@test.com', 'password': PASSWORD})
    return client, tid


def test_icountant_insights_uses_one_anthropic_call(canary_app):
  """Fails on unfixed code (categorize + insights = 2 calls)."""
  client, tid = _seed_waiting_txn(canary_app)
  calls = {'n': 0}

  def fake_create(*_a, **_k):
        calls['n'] += 1
        return SimpleNamespace(content=[SimpleNamespace(
            text='expenses|0.9|Retail spend\n---\nInsight text.')])

  with patch('nlp_utils.get_claude_client') as g1, patch('ai_insights.get_openai_client') as g2:
        stub = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
        g1.return_value = stub
        g2.return_value = stub
        t0 = time.perf_counter()
        resp = client.get(f'/api/icountant/{tid}/insights')
        elapsed = time.perf_counter() - t0

  assert resp.status_code == 200
  data = resp.get_json()
  assert data['success'] is True
  assert calls['n'] == 1, f'expected one API call, got {calls["n"]}'
  assert elapsed < 2.0