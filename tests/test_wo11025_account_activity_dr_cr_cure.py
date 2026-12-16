"""Work #11025 residual — Account Activity gross Debits/Credits cure.

Pins the register-shape specimen (Sales credit, expenses debit, bank gross
Dr R5,471.10 / Cr R1,533.33 / Bal R3,937.77, Suspense Cr R150) and proves the
four named mutation REDs fail when the cure is undone. Calls locked TB only
through ``tb_workspace_metrics`` (and its reuse of locked posting helpers);
never edits frozen assets.

s86(4) interest to the LPFF/Fidelity Fund account: N/A for Analee (not a
legal-practice trust product). Diff scope is Account Activity presentation only
(``services/tb_workspace_metrics.py``, ``reports/routes.py`` general_ledger,
``templates/reports/general_ledger.html``) — no trust/fidelity surface.

Impact-map embedders (regression coverage):
- GL route/template → tests in this module (screen parse)
- templates/base.html Account Activity menu →
  ``test_wo11025_menu_doorway_account_activity_still_reachable``
- feature_manifest ``reports.general_ledger`` →
  ``tests/test_feature_manifest.py::test_no_manifested_feature_was_removed``
- ``trial_balance_metrics_for_fy`` dashboard ``routes.py`` /
  ``services/dashboard_fy_snapshot.py`` / FP ``reports/routes.py`` →
  ``test_wo11025_account_activity_tb_pl_fp_agree_same_period`` and
  ``tests/test_wo11025_report_agreement.py`` (metrics unchanged by this cure)
- ``account_activity_rows_for_fy`` →
  ``test_wo11025_helper_rows_match_tb_amounts_and_gross_to_cent``
- Prior-year P&L → Retained Earnings / current-FY-only P&L /
  Debits−Credits=TB balance (M2) →
  ``test_wo11025_prior_year_pl_rolls_to_retained_and_trial_balance_balances``
- Exclusive upper bound ``Transaction.date < end_date`` (M6) →
  ``test_wo11025_post_period_excluded_from_gross_and_balance``
- Off-chart zero-net Suspense synthetic still shown (M5) →
  ``test_wo11025_off_chart_zero_net_suspense_shows_both_sides``

Stored-data impact: none (presentation only; no migration).
"""
from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal

import pytest

PASSWORD = 'Sup3rSecret!'

# Register shape (Keith Gate 1): bank received R5,321.10 + R150.00 = R5,471.10
# and paid R1,533.33 → Dr R5,471.10 / Cr R1,533.33 / Balance R3,937.77.
SALES = Decimal('5321.10')
EXPENSES = Decimal('1533.33')
SUSPENSE_CR = Decimal('150.00')
BANK_DR = SALES + SUSPENSE_CR  # 5471.10
BANK_CR = EXPENSES  # 1533.33
BANK_BAL = BANK_DR - BANK_CR  # 3937.77
NET = SALES - EXPENSES  # 3787.77
TB_TOTAL = BANK_DR  # 5471.10

# Multi-year specimen (Feb year-end). FY 2025 = 2025-03-01 .. < 2026-03-01.
PRIOR_SALE = Decimal('1200.00')
PRIOR_EXPENSE = Decimal('450.00')
CUR_SALE = Decimal('800.50')
CUR_EXPENSE = Decimal('220.25')
RE_DR = PRIOR_EXPENSE  # 450.00
RE_CR = PRIOR_SALE  # 1200.00
RE_BAL = RE_DR - RE_CR  # -750.00
MULTI_BANK_DR = PRIOR_SALE + CUR_SALE  # 2000.50
MULTI_BANK_CR = PRIOR_EXPENSE + CUR_EXPENSE  # 670.25
MULTI_BANK_BAL = MULTI_BANK_DR - MULTI_BANK_CR  # 1330.25
MULTI_TB_TOTAL = MULTI_BANK_BAL + CUR_EXPENSE  # 1550.50

# Period-boundary specimen: in-FY counted; on/after exclusive end_date excluded.
# Service semantics (``_gross_postings_by_link`` / locked TB): ``date < end_date``.
BOUND_IN_SALE = Decimal('111.11')
BOUND_IN_EXPENSE = Decimal('44.44')  # last inclusive day 2026-02-28
BOUND_POST_EXPENSE = Decimal('999.99')  # exactly end_date 2026-03-01
BOUND_POST_SALE = Decimal('888.88')  # after end_date
BOUND_BANK_DR = BOUND_IN_SALE  # 111.11
BOUND_BANK_CR = BOUND_IN_EXPENSE  # 44.44
BOUND_BANK_BAL = BOUND_BANK_DR - BOUND_BANK_CR  # 66.67

# Off-chart Suspense synthetic (not an Account row): both sides, net 0.00.
OFFCHART_SUSPENSE = Decimal('175.50')


def _parse_activity(html: str) -> dict[str, dict[str, float]]:
    rows = {}
    for m in re.finditer(
        r'<tr>\s*<td>([^<]+)</td>\s*<td>([^<]+)</td>\s*<td>([^<]+)</td>\s*'
        r'<td class="text-end">\s*([-\d.]+)\s*</td>\s*'
        r'<td class="text-end">\s*([-\d.]+)\s*</td>\s*'
        r'<td class="text-end">\s*([-\d.]+)\s*</td>',
        html,
    ):
        link, name, cat, dr, cr, bal = m.groups()
        rows[link.strip()] = {
            'name': name.strip(),
            'category': cat.strip(),
            'debits': float(dr),
            'credits': float(cr),
            'balance': float(bal),
        }
    return rows


def _parse_tb_screen(html: str) -> tuple[dict[str, dict[str, float]], float, float]:
    """Parse TB screen rows (Account, Code, Debit, Credit) and footer totals."""
    rows = {}
    for m in re.finditer(
        r'<tr>\s*<td>([^<]+)</td>\s*<td>([^<]+)</td>\s*'
        r'<td class="text-end">\s*([-\d.]+)\s*</td>\s*'
        r'<td class="text-end">\s*([-\d.]+)\s*</td>',
        html,
    ):
        name, link, dr, cr = m.groups()
        link = link.strip()
        if link.lower() in ('account code',):
            continue
        rows[link] = {
            'name': name.strip(),
            'debits': float(dr),
            'credits': float(cr),
        }
    tot = re.search(
        r'Total</th>\s*'
        r'<th class="text-end">\s*([-\d.]+)\s*</th>\s*'
        r'<th class="text-end">\s*([-\d.]+)\s*</th>',
        html,
    )
    assert tot is not None, 'TB screen totals not found'
    return rows, float(tot.group(1)), float(tot.group(2))


def _seed_register_specimen(canary_app, *, email='reg11025@example.com'):
    """Fictitious register-shape specimen (TEST only)."""
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db

    with canary_app.app_context():
        user = User(
            username=email.split('@')[0], email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(
            user_id=user.id, company_name='TEST Register Specimen',
            financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True)
        expense = Account(
            link='e.400.000', name='Office expenses', category='Expenses',
            sub_category='Expenses', user_id=user.id, is_active=True)
        db.session.add_all([bank, sales, expense])
        db.session.flush()
        f = UploadedFile(filename='stmt.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        for when, desc, amt, acct in [
            (datetime(2025, 4, 10), 'Customer sale', float(SALES), sales.id),
            (datetime(2025, 5, 11), 'Office cost', -float(EXPENSES), expense.id),
            (datetime(2025, 6, 12), 'Unassigned deposit', float(SUSPENSE_CR), bank.id),
        ]:
            db.session.add(Transaction(
                date=when, description=desc, amount=amt,
                user_id=user.id, account_id=acct, file_id=f.id))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def _seed_empty_specimen(canary_app, *, email='empty11025@example.com'):
    from models import Account, CompanySettings, User, db

    with canary_app.app_context():
        user = User(
            username=email.split('@')[0], email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(
            user_id=user.id, company_name='TEST Empty', financial_year_end=2)
        db.session.add(cs)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        db.session.add(bank)
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def _seed_zero_net_bank(canary_app, *, email='znet11025@example.com'):
    """Bank receives R100 and pays R100 → balance 0 with both sides non-zero."""
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db

    with canary_app.app_context():
        user = User(
            username=email.split('@')[0], email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(
            user_id=user.id, company_name='TEST Zero-Net Bank',
            financial_year_end=2)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True)
        expense = Account(
            link='e.400.000', name='Office expenses', category='Expenses',
            sub_category='Expenses', user_id=user.id, is_active=True)
        db.session.add_all([cs, bank, sales, expense])
        db.session.flush()
        f = UploadedFile(filename='stmt.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 4, 1), description='in', amount=100.0,
            user_id=user.id, account_id=sales.id, file_id=f.id))
        db.session.add(Transaction(
            date=datetime(2025, 4, 2), description='out', amount=-100.0,
            user_id=user.id, account_id=expense.id, file_id=f.id))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def _seed_expense_refund(canary_app, *, email='refund11025@example.com'):
    """Expense R500 + refund R100 → Dr 500 / Cr 100 / Bal 400 (two-sided)."""
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db

    with canary_app.app_context():
        user = User(
            username=email.split('@')[0], email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(
            user_id=user.id, company_name='TEST Expense Refund',
            financial_year_end=2)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        expense = Account(
            link='e.400.000', name='Office expenses', category='Expenses',
            sub_category='Expenses', user_id=user.id, is_active=True)
        db.session.add_all([cs, bank, expense])
        db.session.flush()
        f = UploadedFile(filename='stmt.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 4, 1), description='cost', amount=-500.0,
            user_id=user.id, account_id=expense.id, file_id=f.id))
        db.session.add(Transaction(
            date=datetime(2025, 4, 2), description='refund', amount=100.0,
            user_id=user.id, account_id=expense.id, file_id=f.id))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def _seed_prior_and_current_year(canary_app, *, email='prior11025@example.com'):
    """Prior-year sale+expense and current-year sale+expense (Feb year-end)."""
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db

    with canary_app.app_context():
        user = User(
            username=email.split('@')[0], email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(
            user_id=user.id, company_name='TEST Prior+Current FY',
            financial_year_end=2)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True)
        expense = Account(
            link='e.400.000', name='Office expenses', category='Expenses',
            sub_category='Expenses', user_id=user.id, is_active=True)
        retained = Account(
            link='q.200.000', name='Retained Earnings', category='Equity',
            sub_category='Equity', user_id=user.id, is_active=True)
        db.session.add_all([cs, bank, sales, expense, retained])
        db.session.flush()
        f = UploadedFile(filename='stmt.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        for when, desc, amt, acct in [
            (datetime(2024, 6, 15), 'Prior-year sale', float(PRIOR_SALE), sales.id),
            (datetime(2024, 8, 20), 'Prior-year expense', -float(PRIOR_EXPENSE),
             expense.id),
            (datetime(2025, 4, 10), 'Current-year sale', float(CUR_SALE), sales.id),
            (datetime(2025, 5, 11), 'Current-year expense', -float(CUR_EXPENSE),
             expense.id),
        ]:
            db.session.add(Transaction(
                date=when, description=desc, amount=amt,
                user_id=user.id, account_id=acct, file_id=f.id))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def _seed_period_boundary(canary_app, *, email='bound11025@example.com'):
    """In-FY sale + last-inclusive expense; post-period on/after exclusive end_date.

    Locked / helper scope: ``Transaction.date < end_date`` with
    ``end_date == 2026-03-01`` for FY 2025 (Feb year-end). A line dated
    2026-02-28 is counted; 2026-03-01 and later are excluded from gross and
    balance. Unequal in/post amounts so leakage cannot hide.
    """
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db

    with canary_app.app_context():
        user = User(
            username=email.split('@')[0], email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(
            user_id=user.id, company_name='TEST Period Boundary',
            financial_year_end=2)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.000', name='Sales', category='Income',
            sub_category='Income', user_id=user.id, is_active=True)
        expense = Account(
            link='e.400.000', name='Office expenses', category='Expenses',
            sub_category='Expenses', user_id=user.id, is_active=True)
        db.session.add_all([cs, bank, sales, expense])
        db.session.flush()
        f = UploadedFile(filename='stmt.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        for when, desc, amt, acct in [
            (datetime(2025, 6, 1), 'In-FY sale', float(BOUND_IN_SALE), sales.id),
            (datetime(2026, 2, 28), 'In-FY expense last inclusive day',
             -float(BOUND_IN_EXPENSE), expense.id),
            (datetime(2026, 3, 1), 'Post-period expense on exclusive end_date',
             -float(BOUND_POST_EXPENSE), expense.id),
            (datetime(2026, 4, 1), 'Post-period sale after end_date',
             float(BOUND_POST_SALE), sales.id),
        ]:
            db.session.add(Transaction(
                date=when, description=desc, amount=amt,
                user_id=user.id, account_id=acct, file_id=f.id))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def _seed_off_chart_zero_net_suspense(canary_app, *, email='offchart11025@example.com'):
    """Genuine off-chart Suspense synthetic with both sides, net 0.00.

    Unassigned bank-stamped lines post bank ±amount and Suspense ∓amount. No
    ``ca.900.000`` Account is created — Suspense is the locked service's
    ``_SyntheticAccount`` / ``_first_by_link`` holder only.
    """
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db

    with canary_app.app_context():
        user = User(
            username=email.split('@')[0], email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        cs = CompanySettings(
            user_id=user.id, company_name='TEST Off-chart Suspense',
            financial_year_end=2)
        bank = Account(
            link='ca.810.001', name='Bank Cheque 1', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        db.session.add_all([cs, bank])
        db.session.flush()
        assert Account.query.filter_by(
            user_id=user.id, link='ca.900.000').first() is None
        f = UploadedFile(filename='stmt.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 4, 1), description='Unassigned deposit',
            amount=float(OFFCHART_SUSPENSE),
            user_id=user.id, account_id=bank.id, file_id=f.id))
        db.session.add(Transaction(
            date=datetime(2025, 4, 2), description='Unassigned payment',
            amount=-float(OFFCHART_SUSPENSE),
            user_id=user.id, account_id=bank.id, file_id=f.id))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


# ---------------------------------------------------------------------------
# Accounting-rule pins (money/reports) — figures to the cent
# ---------------------------------------------------------------------------


def test_wo11025_trial_balance_balances_register_specimen(canary_app):
    """Trial balance balances for the register-shape specimen (Dr=Cr R5,471.10)."""
    from reports.routes import _financial_year_bounds
    from reports.trial_balance_service import load_trial_balance
    from models import CompanySettings

    client, uid = _seed_register_specimen(canary_app)
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        bounds = _financial_year_bounds(cs, 2025)
        ctx = load_trial_balance(uid, as_at=bounds['end_inclusive'])
        assert ctx.total_debits == ctx.total_credits
        assert ctx.total_debits == TB_TOTAL


def test_wo11025_sales_credit_expenses_debit_on_account_activity(canary_app):
    """Sales credit and expenses debit in Account Activity (not bank-signed)."""
    client, _uid = _seed_register_specimen(
        canary_app, email='signs11025@example.com')
    html = client.get('/general-ledger?financial_year=2025').get_data(as_text=True)
    assert 'Cash-basis summary by account' in html
    rows = _parse_activity(html)
    sales = rows['i.100.000']
    expense = rows['e.400.000']
    assert sales['credits'] == float(SALES)
    assert sales['debits'] == 0.0
    assert sales['balance'] == -float(SALES)
    assert expense['debits'] == float(EXPENSES)
    assert expense['credits'] == 0.0
    assert expense['balance'] == float(EXPENSES)


def test_wo11025_bank_gross_dr_cr_and_balance_agree_tb_to_cent(canary_app):
    """Bank gross Debits/Credits and balance agree TB to the cent."""
    from models import CompanySettings
    from services.tb_workspace_metrics import trial_balance_metrics_for_fy

    client, uid = _seed_register_specimen(
        canary_app, email='bank11025@example.com')
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        metrics = trial_balance_metrics_for_fy(uid, cs, 2025)
        tb_bank = metrics['bank_balances_by_link']['ca.810.001']
    assert tb_bank == float(BANK_BAL)

    html = client.get('/general-ledger?financial_year=2025').get_data(as_text=True)
    bank = _parse_activity(html)['ca.810.001']
    assert bank['debits'] == float(BANK_DR)
    assert bank['credits'] == float(BANK_CR)
    assert bank['balance'] == pytest.approx(tb_bank, abs=0.005)
    assert bank['balance'] == float(BANK_BAL)
    assert abs(bank['debits'] - bank['credits'] - bank['balance']) < 0.005


def test_wo11025_zero_net_bank_shows_both_sides_non_zero(canary_app):
    """Zero-net bank with movements still appears: Dr and Cr non-zero, Bal 0.00."""
    client, _uid = _seed_zero_net_bank(canary_app)
    bank = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True)
    )['ca.810.001']
    assert bank['debits'] == 100.0
    assert bank['credits'] == 100.0
    assert bank['balance'] == 0.0
    assert abs(bank['debits'] - bank['credits'] - bank['balance']) < 0.005


def test_wo11025_two_sided_expense_refund_both_legs(canary_app):
    """Expense with refund shows both Debit and Credit legs (not net only)."""
    client, _uid = _seed_expense_refund(canary_app)
    rows = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True))
    expense = rows['e.400.000']
    assert expense['debits'] == 500.0
    assert expense['credits'] == 100.0
    assert expense['balance'] == 400.0
    assert abs(expense['debits'] - expense['credits'] - expense['balance']) < 0.005


def test_wo11025_suspense_cr_r150_on_account_activity(canary_app):
    """Suspense Cr R150 in the register-shape specimen (TB amount and side)."""
    client, _uid = _seed_register_specimen(
        canary_app, email='susp11025@example.com')
    html = client.get('/general-ledger?financial_year=2025').get_data(as_text=True)
    susp = _parse_activity(html).get('ca.900.000')
    assert susp is not None, 'Suspense Account must appear on Account Activity'
    assert susp['name'] == 'Suspense Account'
    assert susp['credits'] == float(SUSPENSE_CR)
    assert susp['debits'] == 0.0
    assert susp['balance'] == -float(SUSPENSE_CR)


def test_wo11025_account_activity_tb_pl_fp_agree_same_period(canary_app):
    """Account Activity, TB, P&L and Financial Position agree for the same period."""
    from models import CompanySettings
    from services.tb_workspace_metrics import trial_balance_metrics_for_fy

    client, uid = _seed_register_specimen(
        canary_app, email='agree11025@example.com')
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        metrics = trial_balance_metrics_for_fy(uid, cs, 2025)

    assert metrics['total_income'] == float(SALES)
    assert metrics['total_expenses'] == float(EXPENSES)
    assert metrics['net'] == float(NET)
    assert metrics['suspense_liability'] == float(SUSPENSE_CR)

    gl = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True))
    assert gl['i.100.000']['credits'] == metrics['total_income']
    assert gl['e.400.000']['debits'] == metrics['total_expenses']
    assert gl['ca.810.001']['balance'] == metrics['bank_balances_by_link']['ca.810.001']
    assert gl['ca.810.001']['debits'] == float(BANK_DR)
    assert gl['ca.810.001']['credits'] == float(BANK_CR)
    assert gl['ca.900.000']['credits'] == metrics['suspense_liability']

    pl = client.get('/income-statement?financial_year=2025').get_data(as_text=True)
    is_inc = re.search(
        r'Total Income</th>\s*<th class="text-end">\s*([\d.]+)</th>', pl)
    is_exp = re.search(
        r'Total Expenses</th>\s*<th class="text-end">\s*([\d.]+)</th>', pl)
    assert is_inc and is_exp
    assert float(is_inc.group(1)) == metrics['total_income']
    assert float(is_exp.group(1)) == metrics['total_expenses']

    fp = client.get('/financial-position?financial_year=2025').get_data(as_text=True)
    assert re.search(
        r'Suspense Account</td>\s*<td class="text-end">150\.00</td>', fp)
    bank_fp = re.search(
        r'Bank Cheque 1</td>\s*<td class="text-end">([\d.]+)</td>', fp)
    assert bank_fp and float(bank_fp.group(1)) == float(BANK_BAL)

    tb_html = client.get('/trial-balance?financial_year=2025').get_data(as_text=True)
    tb_rows, tb_dr, tb_cr = _parse_tb_screen(tb_html)
    assert tb_dr == float(TB_TOTAL) == tb_cr
    assert 'i.100.000' in tb_rows
    assert tb_rows['i.100.000']['credits'] == float(SALES)
    assert tb_rows['i.100.000']['debits'] == 0.0
    assert tb_rows['e.400.000']['debits'] == float(EXPENSES)
    assert tb_rows['ca.810.001']['debits'] == float(BANK_BAL)
    assert tb_rows['ca.900.000']['credits'] == float(SUSPENSE_CR)


def test_wo11025_zero_empty_specimen_stays_zero_and_balanced(canary_app):
    """A zero/empty specimen stays zero and balanced."""
    from models import CompanySettings
    from reports.routes import _financial_year_bounds
    from reports.trial_balance_service import load_trial_balance
    from services.tb_workspace_metrics import trial_balance_metrics_for_fy

    client, uid = _seed_empty_specimen(canary_app)
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        bounds = _financial_year_bounds(cs, 2025)
        ctx = load_trial_balance(uid, as_at=bounds['end_inclusive'])
        metrics = trial_balance_metrics_for_fy(uid, cs, 2025)
        assert ctx.total_debits == ctx.total_credits == Decimal('0.00')
        assert metrics['total_income'] == 0.0
        assert metrics['total_expenses'] == 0.0
        assert metrics['net'] == 0.0
        assert metrics['suspense_liability'] == 0.0

    rows = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True))
    bank = rows.get('ca.810.001')
    assert bank is not None
    assert bank['debits'] == 0.0
    assert bank['credits'] == 0.0
    assert bank['balance'] == 0.0
    assert 'ca.900.000' not in rows


def test_wo11025_menu_doorway_account_activity_still_reachable(canary_app):
    """Menu doorway Reports → Account Activity still reaches the screen."""
    client, _uid = _seed_empty_specimen(
        canary_app, email='menu11025@example.com')
    dash = client.get('/dashboard').get_data(as_text=True)
    assert '/general-ledger' in dash
    assert 'Account Activity' in dash
    resp = client.get('/general-ledger')
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert 'Account Activity' in body
    assert 'Cash-basis summary by account' in body


def test_wo11025_helper_rows_match_tb_amounts_and_gross_to_cent(canary_app):
    """Regression for account_activity_rows_for_fy: balance=TB, Dr−Cr=balance."""
    from models import CompanySettings
    from services.tb_workspace_metrics import (
        account_activity_rows_for_fy,
        trial_balance_metrics_for_fy,
    )

    _client, uid = _seed_register_specimen(
        canary_app, email='helper11025@example.com')
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        metrics = trial_balance_metrics_for_fy(uid, cs, 2025)
        rows = {
            r['link']: r
            for r in account_activity_rows_for_fy(uid, cs, 2025, metrics=metrics)
        }
        amounts = {row.link: float(row.amount) for row in metrics['ctx'].rows}
    assert rows['i.100.000']['balance'] == amounts['i.100.000']
    assert rows['e.400.000']['balance'] == amounts['e.400.000']
    assert rows['ca.810.001']['balance'] == amounts['ca.810.001']
    assert rows['ca.900.000']['balance'] == amounts['ca.900.000']
    assert rows['ca.810.001']['debits'] == float(BANK_DR)
    assert rows['ca.810.001']['credits'] == float(BANK_CR)
    for link in ('i.100.000', 'e.400.000', 'ca.810.001', 'ca.900.000'):
        r = rows[link]
        assert abs(r['debits'] - r['credits'] - r['balance']) < 0.005


def test_wo11025_prior_year_pl_rolls_to_retained_and_trial_balance_balances(canary_app):
    """Rule: trial balance balances; prior P&L → RE; current P&L FY-only (M2).

    Prior-year sale and expense roll into Retained Earnings; current-year Sales
    and Expenses carry current FY movement only; bank is cumulative; every
    Account Activity row keeps Debits − Credits = locked TB balance to the cent.
    """
    from models import CompanySettings
    from reports.routes import _financial_year_bounds
    from reports.trial_balance_service import load_trial_balance
    from services.tb_workspace_metrics import (
        account_activity_rows_for_fy,
        trial_balance_metrics_for_fy,
    )

    client, uid = _seed_prior_and_current_year(canary_app)
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        bounds = _financial_year_bounds(cs, 2025)
        ctx = load_trial_balance(uid, as_at=bounds['end_inclusive'])
        # Named accounting rule: the trial balance must balance.
        assert ctx.total_debits == ctx.total_credits
        assert ctx.total_debits == MULTI_TB_TOTAL
        tb_amounts = {row.link: float(row.amount) for row in ctx.rows}
        metrics = trial_balance_metrics_for_fy(uid, cs, 2025)
        helper = {
            r['link']: r
            for r in account_activity_rows_for_fy(uid, cs, 2025, metrics=metrics)
        }

    assert tb_amounts['q.200.000'] == float(RE_BAL)
    assert tb_amounts['i.100.000'] == -float(CUR_SALE)
    assert tb_amounts['e.400.000'] == float(CUR_EXPENSE)
    assert tb_amounts['ca.810.001'] == float(MULTI_BANK_BAL)

    re = helper['q.200.000']
    assert re['debits'] == float(RE_DR)
    assert re['credits'] == float(RE_CR)
    assert re['balance'] == float(RE_BAL)
    sales = helper['i.100.000']
    assert sales['credits'] == float(CUR_SALE)
    assert sales['debits'] == 0.0
    assert sales['balance'] == -float(CUR_SALE)
    expense = helper['e.400.000']
    assert expense['debits'] == float(CUR_EXPENSE)
    assert expense['credits'] == 0.0
    assert expense['balance'] == float(CUR_EXPENSE)
    bank = helper['ca.810.001']
    assert bank['debits'] == float(MULTI_BANK_DR)
    assert bank['credits'] == float(MULTI_BANK_CR)
    assert bank['balance'] == float(MULTI_BANK_BAL)

    for link, r in helper.items():
        assert abs(r['debits'] - r['credits'] - r['balance']) < 0.005, link
        if link in tb_amounts:
            assert r['balance'] == tb_amounts[link]

    screen = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True))
    assert screen['q.200.000']['debits'] == float(RE_DR)
    assert screen['q.200.000']['credits'] == float(RE_CR)
    assert screen['q.200.000']['balance'] == float(RE_BAL)
    assert screen['i.100.000']['credits'] == float(CUR_SALE)
    assert screen['e.400.000']['debits'] == float(CUR_EXPENSE)
    assert screen['ca.810.001']['balance'] == float(MULTI_BANK_BAL)


def test_wo11025_post_period_excluded_from_gross_and_balance(canary_app):
    """Exclusive upper bound: ``date < end_date``; post-period excluded (M6).

    In-FY sale R111.11 and last-inclusive-day expense R44.44 are counted.
    Post-period expense R999.99 dated exactly ``end_date`` (2026-03-01) and
    sale R888.88 after it are excluded from gross Debits/Credits and balance.
    Unequal amounts so leakage cannot hide inside a net.
    """
    from models import CompanySettings
    from reports.routes import _financial_year_bounds
    from reports.trial_balance_service import load_trial_balance
    from services.tb_workspace_metrics import (
        account_activity_rows_for_fy,
        trial_balance_metrics_for_fy,
    )

    client, uid = _seed_period_boundary(canary_app)
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        bounds = _financial_year_bounds(cs, 2025)
        assert bounds['end_exclusive'] == datetime(2026, 3, 1)
        assert bounds['end_inclusive'] == datetime(2026, 2, 28)
        ctx = load_trial_balance(uid, as_at=bounds['end_inclusive'])
        assert ctx.end_date == datetime(2026, 3, 1)
        assert ctx.total_debits == ctx.total_credits
        metrics = trial_balance_metrics_for_fy(uid, cs, 2025)
        helper = {
            r['link']: r
            for r in account_activity_rows_for_fy(uid, cs, 2025, metrics=metrics)
        }

    bank = helper['ca.810.001']
    assert bank['debits'] == float(BOUND_BANK_DR)
    assert bank['credits'] == float(BOUND_BANK_CR)
    assert bank['balance'] == float(BOUND_BANK_BAL)
    assert abs(bank['debits'] - bank['credits'] - bank['balance']) < 0.005
    # Leakage of the unequal post-period legs would break these exact cents.
    assert bank['debits'] != float(BOUND_IN_SALE + BOUND_POST_SALE)
    assert bank['credits'] != float(BOUND_IN_EXPENSE + BOUND_POST_EXPENSE)

    sales = helper['i.100.000']
    assert sales['credits'] == float(BOUND_IN_SALE)
    assert sales['debits'] == 0.0
    assert sales['balance'] == -float(BOUND_IN_SALE)
    expense = helper['e.400.000']
    assert expense['debits'] == float(BOUND_IN_EXPENSE)
    assert expense['credits'] == 0.0
    assert expense['balance'] == float(BOUND_IN_EXPENSE)
    # Post-period P&L must not land on current P&L or invent RE gross here.
    assert 'q.200.000' not in helper or (
        helper['q.200.000']['debits'] == 0.0
        and helper['q.200.000']['credits'] == 0.0
        and helper['q.200.000']['balance'] == 0.0)

    screen = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True))
    assert screen['ca.810.001']['debits'] == float(BOUND_BANK_DR)
    assert screen['ca.810.001']['credits'] == float(BOUND_BANK_CR)
    assert screen['ca.810.001']['balance'] == float(BOUND_BANK_BAL)
    assert screen['i.100.000']['credits'] == float(BOUND_IN_SALE)
    assert screen['e.400.000']['debits'] == float(BOUND_IN_EXPENSE)


def test_wo11025_off_chart_zero_net_suspense_shows_both_sides(canary_app):
    """Off-chart Suspense synthetic with Dr and Cr non-zero, net 0.00 (M5).

    Not an on-chart Account and not the on-chart zero-net bank already covered:
    unassigned bank-stamped lines create the locked Suspense synthetic only.
    """
    from models import Account, CompanySettings
    from services.tb_workspace_metrics import (
        account_activity_rows_for_fy,
        trial_balance_metrics_for_fy,
    )

    client, uid = _seed_off_chart_zero_net_suspense(canary_app)
    with canary_app.app_context():
        assert Account.query.filter_by(
            user_id=uid, link='ca.900.000').first() is None
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        metrics = trial_balance_metrics_for_fy(uid, cs, 2025)
        helper = {
            r['link']: r
            for r in account_activity_rows_for_fy(uid, cs, 2025, metrics=metrics)
        }

    susp = helper.get('ca.900.000')
    assert susp is not None, 'Off-chart Suspense must still appear at net 0.00'
    assert susp['name'] == 'Suspense Account'
    assert susp['debits'] == float(OFFCHART_SUSPENSE)
    assert susp['credits'] == float(OFFCHART_SUSPENSE)
    assert susp['balance'] == 0.0
    assert abs(susp['debits'] - susp['credits'] - susp['balance']) < 0.005
    # Distinct from the on-chart bank zero-net case already pinned elsewhere.
    bank = helper['ca.810.001']
    assert bank['debits'] == float(OFFCHART_SUSPENSE)
    assert bank['credits'] == float(OFFCHART_SUSPENSE)
    assert bank['balance'] == 0.0

    screen = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True))
    assert 'ca.900.000' in screen
    assert screen['ca.900.000']['debits'] == float(OFFCHART_SUSPENSE)
    assert screen['ca.900.000']['credits'] == float(OFFCHART_SUSPENSE)
    assert screen['ca.900.000']['balance'] == 0.0


# ---------------------------------------------------------------------------
# Named mutation REDs — each undoes one part of the cure; biting tests fail
# ---------------------------------------------------------------------------


def test_mutation_sign_convention_reverted_red(canary_app, monkeypatch):
    """MUTATION: sign convention reverted → Sales debit / expenses credit."""
    from services import tb_workspace_metrics as twm

    real_row = twm._activity_row

    def bank_signed_row(link, name, category, *, debits, credits, balance):
        # Swap sides and invert balance (broken bank-signed display).
        return real_row(
            link, name, category,
            debits=credits, credits=debits, balance=-balance)

    monkeypatch.setattr(twm, '_activity_row', bank_signed_row)
    client, _uid = _seed_register_specimen(
        canary_app, email='mutsign11025@example.com')
    rows = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True))
    with pytest.raises(AssertionError):
        assert rows['i.100.000']['credits'] == float(SALES)
        assert rows['i.100.000']['debits'] == 0.0
        assert rows['e.400.000']['debits'] == float(EXPENSES)
        assert rows['e.400.000']['credits'] == 0.0


def test_mutation_suspense_leg_dropped_red(canary_app, monkeypatch):
    """MUTATION: suspense leg dropped → ca.900.000 absent from Account Activity."""
    from services import tb_workspace_metrics as twm

    real_builder = twm.account_activity_rows_for_fy

    def drop_suspense(*args, **kwargs):
        rows = real_builder(*args, **kwargs)
        return [r for r in rows if r['link'] != 'ca.900.000']

    monkeypatch.setattr(twm, 'account_activity_rows_for_fy', drop_suspense)
    client, _uid = _seed_register_specimen(
        canary_app, email='mutsusp11025@example.com')
    rows = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True))
    with pytest.raises(AssertionError):
        assert 'ca.900.000' in rows
        assert rows['ca.900.000']['credits'] == float(SUSPENSE_CR)


def test_mutation_bank_movements_zeroed_red(canary_app, monkeypatch):
    """MUTATION: bank movements zeroed → Debits/Credits 0/0 while balance kept."""
    from services import tb_workspace_metrics as twm

    real_builder = twm.account_activity_rows_for_fy

    def zero_bank_movements(*args, **kwargs):
        rows = real_builder(*args, **kwargs)
        out = []
        for r in rows:
            if r['link'].startswith(('ca.810', 'ca.820', 'cl.810')):
                out.append({
                    **r,
                    'debits': 0.0,
                    'credits': 0.0,
                    # balance deliberately left
                })
            else:
                out.append(r)
        return out

    monkeypatch.setattr(twm, 'account_activity_rows_for_fy', zero_bank_movements)
    client, _uid = _seed_register_specimen(
        canary_app, email='mutbank11025@example.com')
    bank = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True)
    )['ca.810.001']
    with pytest.raises(AssertionError):
        assert bank['debits'] == float(BANK_DR)
        assert bank['credits'] == float(BANK_CR)
        assert bank['balance'] == float(BANK_BAL)
        assert not (bank['debits'] == 0.0 and bank['credits'] == 0.0)


def test_mutation_netting_to_one_side_red(canary_app, monkeypatch):
    """MUTATION: netting residual restored → bank Dr=balance / Cr=0.00 (RED)."""
    from decimal import Decimal as D
    from services import tb_workspace_metrics as twm

    real_builder = twm.account_activity_rows_for_fy

    def net_one_side(*args, **kwargs):
        rows = real_builder(*args, **kwargs)
        out = []
        for r in rows:
            bal = D(str(r['balance']))
            out.append({
                **r,
                'debits': float(bal) if bal > 0 else 0.0,
                'credits': float(-bal) if bal < 0 else 0.0,
            })
        return out

    monkeypatch.setattr(twm, 'account_activity_rows_for_fy', net_one_side)
    client, _uid = _seed_register_specimen(
        canary_app, email='mutnet11025@example.com')
    bank = _parse_activity(
        client.get('/general-ledger?financial_year=2025').get_data(as_text=True)
    )['ca.810.001']
    with pytest.raises(AssertionError):
        assert bank['debits'] == float(BANK_DR)
        assert bank['credits'] == float(BANK_CR)
        assert bank['balance'] == float(BANK_BAL)
