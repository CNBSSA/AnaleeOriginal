"""Work #11026 — cashbook / statement-lines running balance (Chairman TEST Client 01).

View/builder: ``build_cashbook_rows`` in ``reports/routes.py``, rendered by
``templates/reports/cashbook.html`` via the ``reports.cashbook`` route.

Root cause (pre-965fe8e): Jinja ``{% set running_balance = running_balance + amount %}``
inside ``{% for transaction in transactions %}`` does not accumulate — each
row displayed only that line's amount and the footer closing balance was 0.00.
"""
from __future__ import annotations

import re
from datetime import datetime

import pytest
from flask import Flask, render_template_string


def test_proof_jinja_set_in_loop_does_not_accumulate():
    """Deliverable 1 — why the old template showed per-line amounts and 0 closing."""
    app = Flask(__name__)
    template = """
    {%- for amount in amounts -%}
    {%- set running_balance = running_balance + amount -%}
    |{{ '%.2f'|format(running_balance) }}|
    {%- endfor -%}
    CLOSE|{{ '%.2f'|format(running_balance) }}|
    """
    with app.app_context():
        body = render_template_string(
            template, amounts=[100.0, 150.0, -50.0], running_balance=0.0)

    assert body.strip() == '|100.00||150.00||-50.00|CLOSE|0.00|', (
        'each row shows only its own amount; closing stays 0.00 — the #11026 defect')


def test_build_cashbook_rows_running_and_closing(app):
    """Deliverable 2 — real builder: running total and closing match."""
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db
    from reports.routes import build_cashbook_rows

    with app.app_context():
        user = User(username='rb26', email='rb26@test.com', subscription_status='active')
        user.set_password('x')
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(user_id=user.id, company_name='RB26', financial_year_end=12))
        bank = Account(link='ca.810.001', name='Bank', category='Assets',
                       sub_category='Assets', user_id=user.id)
        db.session.add(bank)
        db.session.flush()
        f = UploadedFile(filename='stmt.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        amounts = [100.0, 150.0, -50.0]
        txns = []
        for i, amt in enumerate(amounts):
            t = Transaction(date=datetime(2025, 4, i + 1), description=f'L{i}',
                            amount=amt, user_id=user.id, account_id=bank.id, file_id=f.id)
            db.session.add(t)
            txns.append(t)
        db.session.commit()

        rows, closing = build_cashbook_rows(txns)

    assert [r['running_balance'] for r in rows] == [100.0, 250.0, 200.0]
    assert closing == 200.0
    assert closing == rows[-1]['running_balance']


def test_cashbook_route_renders_running_balance_and_closing(canary_app):
    """End-to-end through ``reports.cashbook`` (fails if template computes balance)."""
    from models import db, Transaction, UploadedFile

    client = canary_app.test_client()
    client.post('/auth/register', data={
        'username': 'rb26route', 'email': 'rb26route@test.com',
        'password': 'TestPass123!', 'confirm_password': 'TestPass123!'})
    login = client.post('/auth/login', data={
        'email': 'rb26route@test.com', 'password': 'TestPass123!'})
    assert '/login' not in login.headers.get('Location', '')

    with canary_app.app_context():
        from models import User, CompanySettings, Account
        user = User.query.filter_by(email='rb26route@test.com').first()
        uid = user.id
        settings = CompanySettings.query.filter_by(user_id=uid).first()
        if settings:
            settings.company_name = 'Route RB26'
            settings.registration_number = 'R26'
            settings.financial_year_end = 12
        bank = Account(link='ca.810.002', name='Bank 2', category='Assets',
                       sub_category='Assets', user_id=uid, is_active=True)
        db.session.add(bank)
        db.session.flush()
        bank_id = bank.id
        f = UploadedFile(filename='cb26.csv', user_id=uid, bank_account_id=bank_id)
        db.session.add(f)
        db.session.flush()
        for when, amt in [
            (datetime(2025, 4, 1), 1000.0),
            (datetime(2025, 4, 2), 500.0),
            (datetime(2025, 4, 3), -200.0),
        ]:
            db.session.add(Transaction(
                date=when, description='line', amount=amt,
                user_id=uid, account_id=bank_id, file_id=f.id))
        db.session.commit()

    html = client.get('/cashbook?financial_year=2025').get_data(as_text=True)
    row_balances = []
    for row in re.finditer(
            r'<tr>\s*<td>2025-\d{2}-\d{2}</td>.*?'
            r'<td class="text-end">(\d+\.\d{2})</td>\s*</tr>', html, re.S):
        cells = re.findall(r'<td class="text-end">([^<]+)</td>', row.group(0))
        if len(cells) >= 3:
            row_balances.append(cells[-1])

    assert row_balances == ['1000.00', '1500.00', '1300.00'], row_balances
    assert html.split('Closing Balance')[1].count('1300.00') >= 1