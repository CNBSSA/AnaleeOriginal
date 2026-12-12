"""Work #11025 — trial balance, Account Activity, Financial Position and dashboard agree.

Reproduces the Chairman defect shape: categorised statement lines (bank signed,
account_id on income/expense), statement bank recorded on UploadedFile, FY Feb
year-end. Asserts one story to the cent without touching the frozen TB core.
"""
from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal

PASSWORD = 'Sup3rSecret!'


def _chairman_fixture(canary_app):
    """TEST-company style data: multiple FY2025 lines, mixed categorisation."""
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile
    from reports.trial_balance_service import (
        load_trial_balance, BANK_LINK_PREFIXES, SUSPENSE_LINK)
    from services.tb_workspace_metrics import trial_balance_metrics_for_fy
    from reports.routes import (
        _financial_year_bounds,
        _account_totals,
        ASSET_CATEGORY,
        LIABILITY_CATEGORY,
        INCOME_CATEGORY,
        EXPENSE_CATEGORY,
        _account_category,
        _link_is_bank,
    )

    with canary_app.app_context():
        user = User(
            username='testclient01', email='testclient01@example.com',
            subscription_status='active',
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(
            user_id=user.id, company_name='TEST Client 01', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True)
        rent = Account(
            link='e.400.000', name='Rent', category='Expenses',
            sub_category='Expenses', user_id=user.id, is_active=True)
        db.session.add_all([bank, sales, rent])
        db.session.flush()

        def _stmt(filename):
            f = UploadedFile(
                filename=filename, user_id=user.id, bank_account_id=bank.id)
            db.session.add(f)
            db.session.flush()
            return f

        f1 = _stmt('stmt-a.csv')
        f2 = _stmt('stmt-b.csv')
        lines = [
            (datetime(2025, 4, 10), 'Customer A', 30000.0, sales.id, f1.id),
            (datetime(2025, 5, 11), 'Customer B', 27600.0, sales.id, f1.id),
            (datetime(2025, 6, 12), 'Customer C', 30000.0, sales.id, f2.id),
            (datetime(2025, 7, 13), 'Rent office', -6500.0, rent.id, f1.id),
            (datetime(2025, 8, 14), 'Rent office', -6495.0, rent.id, f2.id),
            (datetime(2025, 9, 15), 'Bank fee', -500.0, rent.id, f1.id),
            # Still on the bank until categorised — TB posts bank + suspense.
            (datetime(2025, 10, 1), 'Unassigned deposit', 15000.0, bank.id, f2.id),
        ]
        for when, desc, amt, acct, fid in lines:
            db.session.add(Transaction(
                date=when, description=desc, amount=amt,
                user_id=user.id, account_id=acct, file_id=fid))
        db.session.commit()
        uid = user.id
        fy = 2025

        bounds = _financial_year_bounds(cs, fy)
        tb_ctx = load_trial_balance(uid, as_at=bounds['end_inclusive'])
        metrics = trial_balance_metrics_for_fy(uid, cs, fy)
        amounts_by_link = {row.link: row.amount for row in tb_ctx.rows}

        bank_tb = sum(
            float(amounts_by_link[link])
            for link, amount in amounts_by_link.items()
            if any(link.startswith(p) for p in BANK_LINK_PREFIXES)
        )
        # Single bank link in fixture
        bank_tb_link = float(metrics['bank_balances_by_link'].get(bank.link, bank_tb))

        accounts = Account.query.filter_by(user_id=uid).all()
        to_date = bounds['end_exclusive']
        from_date = bounds['start']
        movements_period = _account_totals(
            [a.id for a in accounts], to_date, start_date=from_date)
        movements_cum = _account_totals([a.id for a in accounts], to_date)

        is_income = metrics['total_income']
        is_expense = metrics['total_expenses']
        is_net = metrics['net']

        raw_income = 0.0
        raw_expense = 0.0
        for account in accounts:
            bal, entries = movements_period.get(account.id, (0, 0))
            if not entries:
                continue
            cat = _account_category(account)
            if cat == INCOME_CATEGORY:
                raw_income += bal
            elif cat == EXPENSE_CATEGORY:
                raw_expense += -bal

        fp_assets = metrics.get('suspense_asset', 0.0)
        fp_liabs = metrics.get('suspense_liability', 0.0)
        tb_banks_fp = metrics['bank_balances_by_link']
        for account in accounts:
            if account.link == SUSPENSE_LINK:
                continue
            balance, entries = movements_cum.get(account.id, (0, 0))
            if not entries:
                continue
            cat = _account_category(account)
            if cat == ASSET_CATEGORY:
                if _link_is_bank(account.link):
                    balance = tb_banks_fp.get(account.link, balance)
                fp_assets += balance
            elif cat == LIABILITY_CATEGORY:
                fp_liabs += -balance

        net_assets = fp_assets - fp_liabs

    client = canary_app.test_client()
    client.post('/auth/login', data={
        'email': 'testclient01@example.com', 'password': PASSWORD})
    return {
        'client': client,
        'uid': uid,
        'fy': fy,
        'bank_tb': bank_tb_link,
        'metrics': metrics,
        'is_income': is_income,
        'is_expense': is_expense,
        'is_net': is_net,
        'raw_income': raw_income,
        'raw_expense': raw_expense,
        'net_assets': net_assets,
        'tb_balanced': tb_ctx.total_debits == tb_ctx.total_credits,
    }


def _gl_bank_balance(html: str, link: str) -> str | None:
    row = re.search(
        rf'<tr>.*?{re.escape(link)}.*?</tr>', html, re.S)
    if not row:
        return None
    balances = re.findall(r'<td class="text-end">\s*([\d.]+)\s*</td>', row.group(0))
    return balances[-1] if balances else None


def _fp_bank_total(html: str) -> float:
    """Sum asset lines that look like bank (fixture only has one bank name)."""
    assets_block = html.split('Total Assets', 1)[0]
    nums = re.findall(
        r'Bank Cheque 1</td>\s*<td class="text-end">([\d.]+)</td>', assets_block)
    return float(nums[0]) if nums else 0.0


def _dashboard_totals(html: str) -> tuple[str, str]:
    inc = re.search(
        r'Total Income</h5>\s*<h2[^>]*>\s*R\s*([\d,]+\.\d{2})', html)
    exp = re.search(
        r'Total Expenses</h5>\s*<h2[^>]*>\s*R\s*([\d,]+\.\d{2})', html)
    assert inc and exp, 'dashboard income/expense cards missing'
    return inc.group(1).replace(',', ''), exp.group(1).replace(',', '')


def test_wo11025_reports_tell_one_story(canary_app):
    data = _chairman_fixture(canary_app)
    bank_expected = f"{data['bank_tb']:.2f}"
    inc_expected = f"{data['is_income']:.2f}"
    exp_expected = f"{data['is_expense']:.2f}"
    net_expected = f"{data['is_net']:.2f}"

    assert data['tb_balanced']

    dash = data['client'].get('/dashboard?financial_year=2025').get_data(as_text=True)
    d_inc, d_exp = _dashboard_totals(dash)
    assert d_inc == inc_expected
    assert d_exp == exp_expected

    gl = data['client'].get('/general-ledger?financial_year=2025').get_data(as_text=True)
    gl_bank = _gl_bank_balance(gl, 'ca.810.001')
    assert gl_bank == bank_expected

    fp = data['client'].get(
        '/financial-position?financial_year=2025').get_data(as_text=True)
    assert f"{_fp_bank_total(fp):.2f}" == bank_expected

    is_page = data['client'].get(
        '/income-statement?financial_year=2025').get_data(as_text=True)
    is_inc = re.search(
        r'Total Income</th>\s*<th class="text-end">\s*([\d.]+)</th>', is_page)
    is_exp = re.search(
        r'Total Expenses</th>\s*<th class="text-end">\s*([\d.]+)</th>', is_page)
    assert is_inc and is_exp
    assert is_inc.group(1) == inc_expected
    assert is_exp.group(1) == exp_expected

    net_assets_html = re.search(
        r'Net Assets</th>\s*<th class="text-end">([\d.]+)</th>', fp)
    assert net_assets_html
    assert net_assets_html.group(1) == net_expected
    assert f"{data['net_assets']:.2f}" == net_expected
    assert data['raw_income'] == data['is_income']
    assert data['raw_expense'] == data['is_expense']


def _fp_label_count(html: str, label: str) -> int:
    return len(re.findall(re.escape(label) + r'\s*</td>', html))


def test_wo11025_debit_suspense_on_asset_side_aligns_net_assets(canary_app):
    """Payment still on the bank (debit suspense) must not leave FP and TB apart."""
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile
    from services.tb_workspace_metrics import trial_balance_metrics_for_fy
    from reports.routes import _financial_year_bounds

    with canary_app.app_context():
        user = User(
            username='debitsp', email='debitsp@example.com',
            subscription_status='active',
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(user_id=user.id, company_name='Debit SP', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True)
        db.session.add_all([bank, sales])
        db.session.flush()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description='Sale', amount=30000.0,
            user_id=user.id, account_id=sales.id, file_id=f.id))
        db.session.add(Transaction(
            date=datetime(2025, 7, 1), description='Still on bank', amount=-6500.0,
            user_id=user.id, account_id=bank.id, file_id=f.id))
        db.session.commit()
        uid = user.id
        fy = 2025
        bounds = _financial_year_bounds(cs, fy)
        metrics = trial_balance_metrics_for_fy(uid, cs, fy)
        assert metrics['suspense_asset'] == 6500.0
        assert metrics['suspense_liability'] == 0.0

        bank_tb = metrics['bank_balances_by_link']['ca.810.001']
        fp_assets = bank_tb + metrics['suspense_asset']
        net_assets = fp_assets - metrics['suspense_liability']
        assert abs(net_assets - metrics['net']) < 0.01

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'debitsp@example.com', 'password': PASSWORD})
    fp = client.get('/financial-position?financial_year=2025').get_data(as_text=True)
    assert _fp_label_count(fp, 'Suspense Account') == 1
    assert re.search(
        r'Suspense Account</td>\s*<td class="text-end">6500\.00</td>', fp)
    net_assets_html = re.search(
        r'Net Assets</th>\s*<th[^>]*>(-?[\d.]+)</th>', fp)
    assert net_assets_html
    assert net_assets_html.group(1) == f'{metrics["net"]:.2f}'


def test_wo11025_custom_period_shows_real_suspense_account_from_gl(canary_app):
    """Custom: ca.900.000 once at the signed TB figure; bank leg nets to R0."""
    from datetime import date
    from decimal import Decimal
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile
    from reports.trial_balance_service import SUSPENSE_LINK, load_trial_balance

    as_at = date(2025, 12, 31)
    with canary_app.app_context():
        user = User(
            username='custsp', email='custsp@example.com', subscription_status='active',
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(user_id=user.id, company_name='Cust SP', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        suspense = Account(
            link='ca.900.000', name='Suspense Account', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        db.session.add_all([bank, suspense])
        db.session.flush()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 8, 1), description='Held in suspense', amount=15000.0,
            user_id=user.id, account_id=suspense.id, file_id=f.id))
        db.session.commit()
        uid = user.id
        ctx = load_trial_balance(uid, as_at=as_at)
        amounts = {r.link: r.amount for r in ctx.rows}
        assert amounts['ca.810.001'] == Decimal('15000.00')
        assert amounts[SUSPENSE_LINK] == Decimal('-15000.00')
        assert ctx.total_debits == ctx.total_credits

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'custsp@example.com', 'password': PASSWORD})
    url = (
        '/financial-position?period_type=custom'
        '&from_date=2025-03-01&to_date=2025-12-31'
    )
    resp = client.get(url)
    assert resp.status_code == 200
    fp = resp.get_data(as_text=True)
    assert _money_fp(fp, 'Bank Cheque 1') == 15000.0
    assert _money_fp(fp, 'Suspense Account') == -15000.0
    assert _fp_label_count(fp, 'Suspense Account') == 1
    net_html = re.search(r'Net Assets</th>\s*<th[^>]*>(-?[\d.]+)</th>', fp)
    assert net_html and float(net_html.group(1)) == 0.0


def _money_fp(text, label):
    pattern = (
        r'<t[dh][^>]*>\s*' + re.escape(label) +
        r'\s*</t[dh]>\s*<t[dh][^>]*>\s*(-?[\d,]+\.\d{2})\s*</t[dh]>'
    )
    match = re.search(pattern, text)
    return float(match.group(1).replace(',', '')) if match else None


def test_wo11025_real_suspense_account_not_duplicated_on_financial_position(canary_app):
    """A line filed to ca.900.000 appears once (liability), not on assets and liabilities."""
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile
    from services.tb_workspace_metrics import trial_balance_metrics_for_fy

    with canary_app.app_context():
        user = User(
            username='dupsp', email='dupsp@example.com', subscription_status='active',
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(user_id=user.id, company_name='Dup SP', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        suspense = Account(
            link='ca.900.000', name='Suspense Account', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        db.session.add_all([bank, suspense])
        db.session.flush()
        f = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 8, 1), description='Held in suspense', amount=15000.0,
            user_id=user.id, account_id=suspense.id, file_id=f.id))
        db.session.commit()
        metrics = trial_balance_metrics_for_fy(user.id, cs, 2025)
        assert metrics['suspense_liability'] == 15000.0
        assert metrics['suspense_asset'] == 0.0

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'dupsp@example.com', 'password': PASSWORD})
    resp = client.get('/financial-position?financial_year=2025')
    assert resp.status_code == 200
    fp = resp.get_data(as_text=True)
    assert 'Total Assets' in fp
    assets_section = fp.split('<th colspan="2">Liabilities</th>', 1)[0]
    liabilities_section = fp.split('<th colspan="2">Liabilities</th>', 1)[1]
    assert 'Suspense Account' not in assets_section, (
        'real suspense must not duplicate on the asset side from GL + TB')
    assert _fp_label_count(liabilities_section, 'Suspense Account') == 1
    assert re.search(
        r'Suspense Account</td>\s*<td class="text-end">15000\.00</td>',
        liabilities_section)