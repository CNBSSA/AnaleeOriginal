#!/usr/bin/env python3
"""Work #11033 — measure Ask Analee insights panel load (/api/icountant/…/insights).

Run from repo root:
  python3 scripts/wo11033_insights_benchmark.py
  SIMULATED_AI_LATENCY_SEC=9 python3 scripts/wo11033_insights_benchmark.py
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

PASSWORD = 'Sup3rSecret!'
SIM_LATENCY = float(os.environ.get('SIMULATED_AI_LATENCY_SEC', '0'))


class _QueryCounter:
    def __init__(self):
        self.count = 0

    def before_cursor_execute(self, conn, cursor, statement, parameters, context, executemany):
        self.count += 1


@contextmanager
def count_queries(engine):
    counter = _QueryCounter()
    from sqlalchemy import event
    event.listen(engine, 'before_cursor_execute', counter.before_cursor_execute)
    try:
        yield counter
    finally:
        event.remove(engine, 'before_cursor_execute', counter.before_cursor_execute)


def _mock_message(text: str):
    return SimpleNamespace(content=[SimpleNamespace(text=text)])


def _build_app():
    import tempfile
    fd, db_path = tempfile.mkstemp(suffix='.db', prefix='wo11033_')
    os.close(fd)
    os.environ['DATABASE_URL'] = f'sqlite:///{db_path}'
    os.environ.setdefault('FLASK_SECRET_KEY', 'wo11033-bench')
    os.environ.pop('ANTHROPIC_API_KEY', None)
    from app import create_app
    app = create_app()
    app.config['WTF_CSRF_ENABLED'] = False
    app.config['TESTING'] = True
    app._wo11033_db_path = db_path
    return app


def seed_company(app, *, txn_count: int, account_count_extra: int = 0):
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile
    from services.entity_chart_schema import prepare_subscriber_chart_access

    with app.app_context():
        db.create_all()
        prepare_subscriber_chart_access()
        user = User(username='wo11033', email='wo11033@test.com', subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        from services.entity_chart_rules import provision_chart_if_missing
        from models import Entity
        entity = Entity.query.first()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='WO11033 Co', financial_year_end=2,
            entity_id=entity.id if entity else None))
        db.session.flush()
        provision_chart_if_missing(user.id)
        bank = Account(
            link='ca.810.010', name='Main Bank', category='Assets',
            user_id=user.id, is_active=True)
        db.session.add(bank)
        db.session.flush()
        for i in range(account_count_extra):
            db.session.add(Account(
                link=f'e.9{i:03d}.000', name=f'Expense {i}', category='Expenses',
                user_id=user.id, is_active=True))
        f = UploadedFile(filename='stmt.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        expense = Account(
            link='e.100.000', name='General Expenses', category='Expenses',
            user_id=user.id, is_active=True)
        db.session.add(expense)
        db.session.flush()
        base = datetime(2026, 4, 1)
        for i in range(txn_count):
            waiting = (i == 0)
            db.session.add(Transaction(
                date=base + timedelta(days=i % 28),
                description=f'Payment {i} Checkers Sandton',
                amount=-(50.0 + (i % 7)),
                user_id=user.id,
                account_id=bank.id if waiting else expense.id,
                file_id=f.id,
                explanation='' if waiting else 'Monthly spend',
            ))
        db.session.commit()
        waiting = Transaction.query.filter_by(user_id=user.id, account_id=bank.id).first()
        account_n = Account.query.filter_by(user_id=user.id, is_active=True).count()
        return user.id, waiting.id, account_n


def _patch_ai(sim_latency: float):
    api_calls = {'n': 0, 'seconds': 0.0}

    def fake_create(*_args, **_kwargs):
        t0 = time.perf_counter()
        if sim_latency:
            time.sleep(sim_latency)
        api_calls['n'] += 1
        api_calls['seconds'] += time.perf_counter() - t0
        # Categorize-style vs insights-style by max_tokens heuristic
        max_tokens = _kwargs.get('max_tokens', 500)
        if max_tokens <= 200:
            text = 'expenses|0.88|Likely operating expense'
        else:
            text = (
                'expenses|0.88|Likely operating expense\n'
                '---\nShort narrative insight for the accountant.'
            )
        return _mock_message(text)

    return api_calls, fake_create


def _login(client, email='wo11033@test.com'):
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})


def measure(app, user_id: int, txn_id: int, sim_latency: float):
    from models import db

    api_calls, fake_create = _patch_ai(sim_latency)
    client = app.test_client()
    _login(client)
    with app.app_context():

        engine = db.engine
        with count_queries(engine) as qc:
            t0 = time.perf_counter()
            with patch('nlp_utils.get_claude_client') as get_client, \
                 patch('ai_insights.get_openai_client') as get_client2:
                client_obj = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
                get_client.return_value = client_obj
                get_client2.return_value = client_obj
                resp = client.get(f'/api/icountant/{txn_id}/insights')
            elapsed = time.perf_counter() - t0

    return {
        'status': resp.status_code,
        'wall_sec': elapsed,
        'sql_queries': qc.count,
        'anthropic_calls': api_calls['n'],
        'anthropic_sec': api_calls['seconds'],
    }


def measure_page(app, user_id: int):
    from models import db

    client = app.test_client()
    _login(client)
    with app.app_context():
        with count_queries(db.engine) as qc:
            t0 = time.perf_counter()
            resp = client.get('/icountant')
            elapsed = time.perf_counter() - t0
    return {'status': resp.status_code, 'wall_sec': elapsed, 'sql_queries': qc.count,
            'html_bytes': len(resp.data)}


def main():
    app = _build_app()
    rows = []
    for txn_count in (100, 500, 2000):
        uid, tid, acct_n = seed_company(app, txn_count=txn_count)
        page = measure_page(app, uid)
        api0 = measure(app, uid, tid, sim_latency=0)
        api_sim = measure(app, uid, tid, sim_latency=SIM_LATENCY) if SIM_LATENCY else None
        rows.append({
            'txn_count': txn_count,
            'accounts': acct_n,
            'page': page,
            'insights_api_no_ai_wait': api0,
            'insights_api_simulated': api_sim,
        })
        # fresh DB for next size
        with app.app_context():
            from models import db
            db.drop_all()

    print('WO11033_INSIGHTS_BENCHMARK')
    print(f'SIMULATED_AI_LATENCY_SEC={SIM_LATENCY}')
    for r in rows:
        print('---')
        print(f"transactions={r['txn_count']} accounts={r['accounts']}")
        print(f"  GET /icountant: status={r['page']['status']} {r['page']['wall_sec']:.3f}s "
              f"sql={r['page']['sql_queries']} html={r['page']['html_bytes']}B")
        a = r['insights_api_no_ai_wait']
        print(f"  GET /api/icountant/insights (mock AI instant): status={a['status']} "
              f"{a['wall_sec']:.3f}s sql={a['sql_queries']} anthropic_calls={a['anthropic_calls']}")
        if r['insights_api_simulated']:
            s = r['insights_api_simulated']
            print(f"  GET /api/icountant/insights (mock AI {SIM_LATENCY}s/call): "
                  f"{s['wall_sec']:.3f}s anthropic_calls={s['anthropic_calls']}")


if __name__ == '__main__':
    main()