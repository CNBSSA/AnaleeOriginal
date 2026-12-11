"""Work #11335 — restore Net (dashboard) and bank money out in chat Financial Context."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

PASSWORD = 'Sup3rSecret!'
REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / 'templates' / 'chat' / 'chat_interface.html'
HARNESS = REPO_ROOT / 'tests' / 'chat_financial_context_panel_harness.js'


def _require_node():
    if shutil.which('node') is None:
        pytest.fail('Node.js is required for chat Financial Context panel harness')


def _render_panel(context: dict, template_path: Path | None = None) -> str:
    _require_node()
    tpl = template_path or TEMPLATE
    proc = subprocess.run(
        ['node', str(HARNESS), str(tpl)],
        input=json.dumps(context),
        capture_output=True,
        text=True,
        check=True,
        cwd=str(REPO_ROOT),
    )
    payload = json.loads(proc.stdout)
    return payload['summary']


def _money_label(html: str, label: str) -> float | None:
    pattern = (
        r'<strong>' + re.escape(label) + r':</strong>\s*R(-?[\d,]+\.\d{2})'
    )
    m = re.search(pattern, html)
    if not m:
        pattern2 = (
            r'>' + re.escape(label) + r':</strong>\s*R(-?[\d,]+\.\d{2})'
        )
        m = re.search(pattern2, html)
    if not m:
        pattern3 = (
            r'>' + re.escape(label) + r' \([^)]+\):</strong>\s*R(-?[\d,]+\.\d{2})'
        )
        m = re.search(pattern3, html)
    if not m:
        return None
    return float(m.group(1).replace(',', ''))


def _money_muted(html: str, prefix: str) -> float | None:
    m = re.search(
        r'text-muted">' + re.escape(prefix) + r':\s*R(-?[\d,]+\.\d{2})',
        html)
    if not m:
        m = re.search(
            r'text-muted">' + re.escape(prefix) + r' \([^)]+\):\s*R(-?[\d,]+\.\d{2})',
            html)
    return float(m.group(1).replace(',', '')) if m else None


def _seed_distinct_basis(canary_app, email='wo11335@example.com'):
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile

    with canary_app.app_context():
        user = User(username='wo11335', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='11335 Co', financial_year_end=2))
        bank = Account(
            link='ca.810.135', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.135', name='Sales', category='Income',
            user_id=user.id, is_active=True)
        rent = Account(
            link='e.400.135', name='Rent', category='Expenses',
            user_id=user.id, is_active=True)
        db.session.add_all([bank, sales, rent])
        db.session.commit()
        stmt = UploadedFile(filename='11335.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description='Sale',
            amount=12000.0, user_id=user.id, account_id=sales.id, file_id=stmt.id,
            explanation='Revenue'))
        db.session.add(Transaction(
            date=datetime(2025, 5, 2), description='Rent',
            amount=-4500.0, user_id=user.id, account_id=rent.id, file_id=stmt.id,
            explanation='Rent'))
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description='Uncoded deposit',
            amount=8000.0, user_id=user.id, account_id=bank.id, file_id=stmt.id))
        db.session.add(Transaction(
            date=datetime(2025, 6, 2), description='Card payment',
            amount=-1500.0, user_id=user.id, account_id=bank.id, file_id=stmt.id))
        db.session.commit()
        uid = user.id

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def test_reproduce_dispatch_template_missing_net_and_bank_out_before_fix():
    """Pins the defect at dispatch: unfixed panel JS had no Net or bank-money-out lines."""
    src = TEMPLATE.read_text(encoding='utf-8')
    fn = src.split('function updateFinancialContext(context)', 1)[1]
    fn = fn.split('\n    }\n});', 1)[0]
    assert 'Bank money in (deposits)' in fn
    assert 'Net (dashboard basis)' in fn, 'fix must restore dashboard Net line'
    assert 'Bank money out (payments)' in fn, 'fix must restore bank money out line'
    assert 'dashboard_net' in fn and 'bank_money_out' in fn


def test_panel_distinct_bases_render_from_real_context_route(canary_app):
    from chat.routes import get_financial_context
    from services.dashboard_fy_snapshot import dashboard_fy_snapshot

    _client, uid = _seed_distinct_basis(canary_app)
    with canary_app.app_context():
        dash = dashboard_fy_snapshot(uid, financial_year=2025)
        ctx = get_financial_context(uid, financial_year=2025)

    assert dash['total_income'] == 12000.0
    assert dash['total_expenses'] == 4500.0
    assert dash['net'] == 7500.0
    assert ctx['dashboard_net'] == dash['net']
    assert ctx['bank_money_in'] == 20000.0
    assert ctx['bank_money_out'] == 6000.0
    assert ctx['bank_money_out'] != dash['total_expenses']

    html = _render_panel(ctx)
    assert _money_label(html, 'Total Income') == 12000.00
    assert _money_label(html, 'Total Expenses') == 4500.00
    assert _money_label(html, 'Net (dashboard basis)') == 7500.00
    assert _money_muted(html, 'Bank money in') == 20000.00
    assert _money_muted(html, 'Bank money out') == 6000.00
    assert html.count('Transactions (FY):') == 1


def test_chat_context_route_payload_still_carries_restored_fields(canary_app):
    _client, uid = _seed_distinct_basis(canary_app, email='route11335@example.com')
    resp = _client.get('/chat/context?financial_year=2025')
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['success'] is True
    ctx = body['context']
    assert ctx['dashboard_net'] == 7500.0
    assert ctx['bank_money_out'] == 6000.0


def test_negative_dashboard_net_renders_with_minus_sign(canary_app):
    from chat.routes import get_financial_context
    from models import db, User, CompanySettings, Account, Transaction, UploadedFile

    email = 'neg11335@example.com'
    with canary_app.app_context():
        user = User(username='neg11335', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='Neg', financial_year_end=2))
        bank = Account(
            link='ca.810.136', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        sales = Account(
            link='i.100.136', name='Sales', category='Income',
            user_id=user.id, is_active=True)
        rent = Account(
            link='e.400.136', name='Rent', category='Expenses',
            user_id=user.id, is_active=True)
        db.session.add_all([bank, sales, rent])
        db.session.commit()
        stmt = UploadedFile(filename='n.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description='Rent spike',
            amount=-25000.0, user_id=user.id, account_id=rent.id, file_id=stmt.id,
            explanation='Rent'))
        db.session.add(Transaction(
            date=datetime(2025, 5, 2), description='Tiny sale',
            amount=1000.0, user_id=user.id, account_id=sales.id, file_id=stmt.id,
            explanation='Revenue'))
        db.session.commit()
        uid = user.id
        ctx = get_financial_context(uid, financial_year=2025)

    assert ctx['dashboard_net'] == -24000.0
    html = _render_panel(ctx)
    assert _money_label(html, 'Net (dashboard basis)') == -24000.00


def test_empty_context_fallback_does_not_crash_or_invent_figures(monkeypatch, canary_app):
    from chat import routes as chat_routes

    monkeypatch.setattr(
        chat_routes,
        'build_chat_context',
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError('no books')),
    )
    with canary_app.app_context():
        ctx = chat_routes.get_financial_context(1)
    html = _render_panel(ctx)
    assert _money_label(html, 'Net (dashboard basis)') == 0.00
    assert _money_muted(html, 'Bank money out') == 0.00
    assert 'Bank money in' in html


def test_mutation_remove_net_line_fails(canary_app):
    _client, uid = _seed_distinct_basis(canary_app, email='mutnet@example.com')
    with canary_app.app_context():
        from chat.routes import get_financial_context
        ctx = get_financial_context(uid, financial_year=2025)
    broken = TEMPLATE.read_text(encoding='utf-8').replace(
        '<p class="mb-1"><strong>Net (dashboard basis):</strong>', '<p class="mb-1 hidden">')
    tmp = REPO_ROOT / 'tests' / '_tmp_chat_interface_no_net.html'
    tmp.write_text(broken, encoding='utf-8')
    try:
        html = _render_panel(ctx, tmp)
        with pytest.raises(AssertionError):
            assert _money_label(html, 'Net (dashboard basis)') == 7500.00
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_remove_bank_money_out_line_fails(canary_app):
    _client, uid = _seed_distinct_basis(canary_app, email='mutout@example.com')
    with canary_app.app_context():
        from chat.routes import get_financial_context
        ctx = get_financial_context(uid, financial_year=2025)
    broken = TEMPLATE.read_text(encoding='utf-8').replace(
        '<p class="mb-1 small text-muted">Bank money out (payments):', '<p class="hidden">')
    tmp = REPO_ROOT / 'tests' / '_tmp_chat_interface_no_out.html'
    tmp.write_text(broken, encoding='utf-8')
    try:
        html = _render_panel(ctx, tmp)
        with pytest.raises(AssertionError):
            assert _money_muted(html, 'Bank money out') == 6000.00
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_net_wired_to_bank_balance_fails(canary_app):
    from chat.routes import get_financial_context

    _client, uid = _seed_distinct_basis(canary_app, email='mutbal@example.com')
    with canary_app.app_context():
        ctx = get_financial_context(uid, financial_year=2025)
    src = TEMPLATE.read_text(encoding='utf-8')
    wired = src.replace(
        '(context.dashboard_net ?? context.ledger_net ?? 0)',
        '(context.balance ?? 0)',
    )
    tmp = REPO_ROOT / 'tests' / '_tmp_chat_interface_net_balance.html'
    tmp.write_text(wired, encoding='utf-8')
    try:
        html = _render_panel(ctx, tmp)
        with pytest.raises(AssertionError):
            assert _money_label(html, 'Net (dashboard basis)') == ctx['dashboard_net']
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_bank_out_wired_to_dashboard_expenses_fails(canary_app):
    from chat.routes import get_financial_context

    _client, uid = _seed_distinct_basis(canary_app, email='mutexp@example.com')
    with canary_app.app_context():
        ctx = get_financial_context(uid, financial_year=2025)
    src = TEMPLATE.read_text(encoding='utf-8')
    wired = src.replace(
        '(context.bank_money_out ?? 0)',
        '(context.dashboard_total_expenses ?? context.ledger_expenses ?? 0)',
    )
    tmp = REPO_ROOT / 'tests' / '_tmp_chat_interface_out_expenses.html'
    tmp.write_text(wired, encoding='utf-8')
    try:
        html = _render_panel(ctx, tmp)
        with pytest.raises(AssertionError):
            assert _money_muted(html, 'Bank money out') == ctx['bank_money_out']
    finally:
        tmp.unlink(missing_ok=True)


def test_11031_dashboard_lines_unchanged_on_panel(canary_app):
    """#11031 lines remain on the panel with the same values."""
    from chat.routes import get_financial_context

    _client, uid = _seed_distinct_basis(canary_app, email='unch11335@example.com')
    with canary_app.app_context():
        ctx = get_financial_context(uid, financial_year=2025)
    html = _render_panel(ctx)
    assert _money_label(html, 'Total Income') == ctx['dashboard_total_income']
    assert _money_label(html, 'Total Expenses') == ctx['dashboard_total_expenses']
    assert 'Transactions (FY):' in html
    assert str(ctx['dashboard_transaction_count']) in html