"""Work #11031 — chat figures must align with dashboard (ledger scope)."""
from __future__ import annotations

import re
from datetime import datetime

PASSWORD = 'Sup3rSecret!'


def _seed_company(canary_app, email='wo11031@test.com', username='wo11031'):
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile

    with canary_app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='Figures Co', financial_year_end=2))
        bank = Account(
            link='ca.810.031', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.031', name='Sales', category='Income',
            user_id=user.id, is_active=True)
        db.session.add_all([bank, sales])
        db.session.commit()

        stmt = UploadedFile(filename='seven-line.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()

        # Ledger income R102,600 — three sales on the income account (hand total).
        for i, amt in enumerate((30000.0, 30000.0, 42600.0)):
            db.session.add(Transaction(
                date=datetime(2025, 5, i + 1), description=f'Sale {i + 1}',
                amount=amt, user_id=user.id, account_id=sales.id, file_id=stmt.id,
                explanation='Revenue'))

        # Four extra FY bank deposits still on the bank account (not income ledger).
        for i, amt in enumerate((5000.0, 6000.0, 7000.0, 8000.0)):
            db.session.add(Transaction(
                date=datetime(2025, 6, i + 1), description=f'Unclassified in {i + 1}',
                amount=amt, user_id=user.id, account_id=bank.id, file_id=stmt.id))

        db.session.commit()
        uid = user.id
        bank_id = bank.id
        file_id = stmt.id

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid, file_id


def test_dashboard_ledger_differs_from_bank_money_in(canary_app):
    """Proof: bank 'money in' is not dashboard total income when deposits stay on bank."""
    from services.dashboard_fy_snapshot import dashboard_fy_snapshot
    from chat.routes import get_financial_context

    _client, uid, _fid = _seed_company(canary_app)

    with canary_app.app_context():
        dash = dashboard_fy_snapshot(uid, financial_year=2025)
        ctx = get_financial_context(uid, financial_year=2025)

    assert dash['total_income'] == 102600.0
    assert dash['transaction_count'] == 7
    # Bank-signed positives: 102600 + 5000+6000+7000+8000 = 126600 if all counted;
    # chairman saw R87,600 — our split shows ledger vs bank_activity diverge.
    assert ctx['income'] == sum(
        t for t in [30000, 30000, 42600, 5000, 6000, 7000, 8000])
    assert ctx['income'] != dash['total_income']
    assert ctx['dashboard_total_income'] == dash['total_income']
    assert ctx['dashboard_transaction_count'] == 7


def test_chat_context_dashboard_total_income_matches_dashboard_page(canary_app):
    from services.dashboard_fy_snapshot import dashboard_fy_snapshot
    from chat.routes import get_financial_context

    client, uid, _ = _seed_company(canary_app, email='c31b@test.com', username='c31b')
    with canary_app.app_context():
        dash = dashboard_fy_snapshot(uid, financial_year=2025)
        ctx = get_financial_context(uid, financial_year=2025)

    html = client.get('/dashboard?financial_year=2025').get_data(as_text=True)
    income_str = f"{dash['total_income']:.2f}"
    assert income_str in html.replace(',', '')

    assert ctx['dashboard_total_income'] == dash['total_income']
    assert ctx['ledger_income'] == dash['total_income']
    assert ctx['dashboard_transaction_count'] == dash['transaction_count']


def test_chat_prompt_pins_dashboard_totals_for_income_questions(canary_app):
    from chat.routes import generate_ai_response, get_financial_context

    _client, uid, _ = _seed_company(canary_app, email='c31c@test.com', username='c31c')
    with canary_app.app_context():
        ctx = get_financial_context(uid, financial_year=2025)
    seen = {}

    class _Client:
        class messages:
            @staticmethod
            def create(**kw):
                seen['prompt'] = kw['messages'][0]['content']
                class R:
                    content = [type('T', (), {'text': 'ok'})()]
                return R()

    generate_ai_response(_Client(), 'What is my total income?', ctx)
    prompt = seen['prompt']
    assert 'Dashboard totals' in prompt
    assert 'Total Income: R102,600.00' in prompt
    assert 'Transaction count in this financial year: 7' in prompt
    assert 'answer ONLY from the Dashboard totals' in prompt
    assert 'Bank activity (FY)' in prompt
    assert 'Trial balance (ledger view)' in prompt