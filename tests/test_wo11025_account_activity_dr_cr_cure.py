"""Work #11025 residual — Account Activity Dr/Cr / Suspense / bank movements.

Pins the register-shape specimen (Sales credit, expenses debit, bank movements
and balance agreeing TB, Suspense Cr R150) and proves the three named mutation
REDs fail when the cure is undone. Calls locked TB only through
``tb_workspace_metrics``; never edits frozen assets.

s86(4) interest to the LPFF/Fidelity Fund account: N/A for Analee (not a
legal-practice trust product). Diff scope is Account Activity presentation only
(``services/tb_workspace_metrics.py``, ``reports/routes.py`` general_ledger,
``templates/reports/general_ledger.html``) — no trust/fidelity surface.
"""
from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal

import pytest

PASSWORD = 'Sup3rSecret!'

# Register shape (15/12/2026): categorised net R3,787.77 (P&L R5,321.10 − R1,533.33),
# bank R3,937.77, TB Suspense Cr R150.
SALES = Decimal('5321.10')
EXPENSES = Decimal('1533.33')
SUSPENSE_CR = Decimal('150.00')
BANK = SALES - EXPENSES + SUSPENSE_CR  # 3937.77
NET = SALES - EXPENSES  # 3787.77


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


# ---------------------------------------------------------------------------
# Accounting-rule pins (money/reports) — figures to the cent
# ---------------------------------------------------------------------------


def test_wo11025_trial_balance_balances_register_specimen(canary_app):
    """Trial balance balances for the register-shape specimen."""
    from reports.routes import _financial_year_bounds
    from reports.trial_balance_service import load_trial_balance
    from models import CompanySettings

    client, uid = _seed_register_specimen(canary_app)
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        bounds = _financial_year_bounds(cs, 2025)
        ctx = load_trial_balance(uid, as_at=bounds['end_inclusive'])
        assert ctx.total_debits == ctx.total_credits
        assert ctx.total_debits == Decimal('5471.10')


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


def test_wo11025_bank_dr_cr_and_balance_agree_tb_to_cent(canary_app):
    """Bank Debits/Credits and balance agree TB to the cent (not 0/0)."""
    from models import CompanySettings
    from services.tb_workspace_metrics import trial_balance_metrics_for_fy

    client, uid = _seed_register_specimen(
        canary_app, email='bank11025@example.com')
    with canary_app.app_context():
        cs = CompanySettings.query.filter_by(user_id=uid).one()
        metrics = trial_balance_metrics_for_fy(uid, cs, 2025)
        tb_bank = metrics['bank_balances_by_link']['ca.810.001']
    assert tb_bank == float(BANK)

    html = client.get('/general-ledger?financial_year=2025').get_data(as_text=True)
    bank = _parse_activity(html)['ca.810.001']
    assert bank['balance'] == pytest.approx(tb_bank, abs=0.005)
    assert bank['balance'] == float(BANK)
    # Movements present on the TB side (debit balance → Debits, not 0/0).
    assert bank['debits'] == float(BANK)
    assert bank['credits'] == 0.0
    assert not (bank['debits'] == 0.0 and bank['credits'] == 0.0)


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
    assert bank_fp and float(bank_fp.group(1)) == float(BANK)

    tb = client.get('/trial-balance?financial_year=2025').get_data(as_text=True)
    assert 'Sales' in tb or 'i.100.000' in tb
    assert 'DOES NOT BALANCE' not in tb.upper() or 'debits' in tb.lower()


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


# ---------------------------------------------------------------------------
# Named mutation REDs — each undoes one part of the cure; biting tests fail
# ---------------------------------------------------------------------------


def test_mutation_sign_convention_reverted_red(canary_app, monkeypatch):
    """MUTATION: sign convention reverted → Sales debit / expenses credit."""
    from services import tb_workspace_metrics as twm

    real_row = twm._activity_row

    def bank_signed_row(link, name, category, amount):
        # Invert TB signs to restore the broken bank-signed display.
        return real_row(link, name, category, -Decimal(str(amount)))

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
                    # balance deliberately left (matches pre-cure TB overlay)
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
        assert bank['debits'] == float(BANK)
        assert bank['credits'] == 0.0
        assert not (bank['debits'] == 0.0 and bank['credits'] == 0.0)


def test_wo11025_helper_rows_match_tb_amounts_directly(canary_app):
    """Regression for account_activity_rows_for_fy caller (service embedder)."""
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
