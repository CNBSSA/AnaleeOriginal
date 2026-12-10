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


def _seed_bridge_specimen(canary_app, email='bridge11031@test.com', username='bridge11031'):
    """R10,000 ledger income + R15,000 bank-stamped deposit => R25,000 bank money in."""
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile

    with canary_app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='Bridge Co', financial_year_end=2))
        bank = Account(
            link='ca.810.032', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.032', name='Sales', category='Income',
            user_id=user.id, is_active=True)
        db.session.add_all([bank, sales])
        db.session.commit()
        stmt = UploadedFile(filename='bridge.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description='Coded sale',
            amount=10000.0, user_id=user.id, account_id=sales.id, file_id=stmt.id,
            explanation='Revenue'))
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description='Uncoded deposit',
            amount=15000.0, user_id=user.id, account_id=bank.id, file_id=stmt.id))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def test_chat_prompt_bridges_ledger_income_to_bank_money_in(canary_app):
    from chat.routes import generate_ai_response, get_financial_context
    from services.dashboard_fy_snapshot import dashboard_fy_snapshot

    _client, uid = _seed_bridge_specimen(canary_app)
    with canary_app.app_context():
        dash = dashboard_fy_snapshot(uid, financial_year=2025)
        ctx = get_financial_context(uid, financial_year=2025)

    assert dash['total_income'] == 10000.0
    assert ctx['bank_money_in'] == 25000.0
    assert ctx['bank_deposits_not_on_income_accounts'] == 15000.0

    seen = {}

    class _Client:
        class messages:
            @staticmethod
            def create(**kw):
                seen['prompt'] = kw['messages'][0]['content']
                class R:
                    content = [type('T', (), {'text': 'ok'})()]
                return R()

    generate_ai_response(_Client(), 'Why is income different?', ctx)
    prompt = seen['prompt']
    assert 'Ledger income vs bank money in' in prompt
    assert 'NOT a discrepancy' in prompt
    assert 'Total Income: R10,000.00' in prompt
    assert 'Money in: R25,000.00' in prompt
    assert 'R15,000.00' in prompt
    assert 'bank-stamped split' in prompt
    assert 'uncategorised' not in prompt.lower().split('bank lines')[0]
    assert 'R10,000.00 + R15,000.00 + R0.00 = R25,000.00' in prompt
    assert 'non-bank assets / loans' in prompt
    assert 'never call them inconsistent' in prompt.lower()


def test_chat_prompt_three_bucket_deposits_foot_to_bank_money_in(canary_app):
    """Loan/asset deposit + income + bank-stamped must sum to bank money in."""
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile
    from chat.routes import generate_ai_response, get_financial_context

    email = 'threebuck@test.com'
    with canary_app.app_context():
        user = User(username='threebuck', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='Buckets Co', financial_year_end=2))
        bank = Account(
            link='ca.810.033', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.033', name='Sales', category='Income',
            user_id=user.id, is_active=True)
        loan = Account(
            link='ca.340.033', name='Staff Loans', category='Assets',
            user_id=user.id, is_active=True)
        db.session.add_all([bank, sales, loan])
        db.session.commit()
        stmt = UploadedFile(filename='b.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description='Sale',
            amount=10000.0, user_id=user.id, account_id=sales.id, file_id=stmt.id,
            explanation='Revenue'))
        db.session.add(Transaction(
            date=datetime(2025, 5, 2), description='Loan repayment',
            amount=8000.0, user_id=user.id, account_id=loan.id, file_id=stmt.id,
            explanation='Repayment'))
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description='Uncoded',
            amount=7000.0, user_id=user.id, account_id=bank.id, file_id=stmt.id))
        db.session.commit()
        uid = user.id

    with canary_app.app_context():
        ctx = get_financial_context(uid, financial_year=2025)

    assert ctx['bank_money_in'] == 25000.0
    b = ctx['deposit_buckets']
    assert b['deposits_categorised_to_income'] == 10000.0
    assert b['deposits_categorised_to_non_bank_asset_or_loan'] == 8000.0
    assert b['deposits_still_on_bank_account'] == 7000.0
    assert (
        b['deposits_categorised_to_income']
        + b['deposits_still_on_bank_account']
        + b['deposits_categorised_to_non_bank_asset_or_loan']
    ) == b['bank_money_in']

    seen = {}

    class _Client:
        class messages:
            @staticmethod
            def create(**kw):
                seen['prompt'] = kw['messages'][0]['content']
                class R:
                    content = [type('T', (), {'text': 'ok'})()]
                return R()

    generate_ai_response(_Client(), 'Explain deposits?', ctx)
    prompt = seen['prompt']
    assert 'R8,000.00' in prompt
    assert 'R7,000.00' in prompt
    assert 'R10,000.00 + R7,000.00 + R8,000.00 = R25,000.00' in prompt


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