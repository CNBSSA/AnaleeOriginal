"""Work #11006 — navbar company switcher (entitled companies only)."""
from __future__ import annotations

import re
from datetime import datetime

import pytest

from test_practice_layer import (
    RETURN_URL,
    SECRET,
    _enable,
    _login,
    _mk_accountant,
    _mk_workspace,
)

PASSWORD = "pw-123456"
SWITCHER_MENU_ID = 'id="company-switcher-menu"'
ACTIVE_LABEL_ID = 'id="company-switcher-active-label"'


def _income_on_dashboard(client, fy=2025):
    html = client.get(f"/dashboard?financial_year={fy}").get_data(as_text=True)
    chunk = html.split("Total Income", 1)[1].split("</div>", 1)[0]
    match = re.search(r"R(-?[\d,]+\.\d{2})", chunk)
    assert match, "Total Income amount missing on dashboard"
    return float(match.group(1).replace(",", ""))


def test_unauthenticated_login_page_has_no_company_switcher(canary_app):
    html = canary_app.test_client().get("/auth/login").get_data(as_text=True)
    assert SWITCHER_MENU_ID not in html


def test_single_company_direct_login_shows_only_current(canary_app):
    from models import CompanySettings, User, db

    with canary_app.app_context():
        user = User(
            username="solo@example.com", email="solo@example.com",
            subscription_status="active")
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name="Solo Trading (Pty) Ltd",
            financial_year_end=2))
        db.session.commit()

    client = canary_app.test_client()
    _login(client, email="solo@example.com", password=PASSWORD)
    html = client.get("/dashboard").get_data(as_text=True)
    assert SWITCHER_MENU_ID in html
    assert "Solo Trading (Pty) Ltd" in html
    assert html.count("(current)") == 1
    assert 'action="/company/switch/' not in html


def test_practice_accountant_sees_two_companies_and_switch_scopes_dashboard(
        canary_app, monkeypatch):
    _enable(monkeypatch)
    _mk_accountant(canary_app, firm_ref="acc-7", email="acct@firm.co.za")
    ws_a = _mk_workspace(canary_app, "acc-7-alpha", "Alpha Co")
    ws_b = _mk_workspace(canary_app, "acc-7-beta", "Beta Co")

    from models import Account, CompanySettings, Transaction, UploadedFile, db

    with canary_app.app_context():
        bank_a = Account.query.filter_by(user_id=ws_a, link="ca.810.001").first()
        sales_a = Account.query.filter_by(user_id=ws_a, link="i.100.000").first()
        stmt_a = UploadedFile(filename="a.csv", user_id=ws_a, bank_account_id=bank_a.id)
        db.session.add(stmt_a)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description="Sale A", amount=1000.0,
            user_id=ws_a, account_id=sales_a.id, file_id=stmt_a.id))

        bank_b = Account.query.filter_by(user_id=ws_b, link="ca.810.001").first()
        sales_b = Account.query.filter_by(user_id=ws_b, link="i.100.000").first()
        stmt_b = UploadedFile(filename="b.csv", user_id=ws_b, bank_account_id=bank_b.id)
        db.session.add(stmt_b)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 5, 1), description="Sale B", amount=9000.0,
            user_id=ws_b, account_id=sales_b.id, file_id=stmt_b.id))
        db.session.commit()

    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{ws_a}")
    html = client.get("/dashboard").get_data(as_text=True)
    assert "Alpha Co" in html and "Beta Co" in html
    assert _income_on_dashboard(client) == 1000.00

    client.post(f"/company/switch/{ws_b}")
    html2 = client.get("/dashboard").get_data(as_text=True)
    assert "Beta Co (current)" in html2 or ACTIVE_LABEL_ID in html2
    assert _income_on_dashboard(client) == 9000.00

    with client.session_transaction() as sess:
        assert sess.get("workspace_session") is True
        assert str(ws_b) == sess.get("_user_id")


def test_foreign_company_switch_refused_and_session_unchanged(
        canary_app, monkeypatch):
    _enable(monkeypatch)
    acct_id = _mk_accountant(canary_app, firm_ref="acc-7")
    own_ws = _mk_workspace(canary_app, "acc-7-1", "Mine")
    foreign_ws = _mk_workspace(canary_app, "acc-8-9", "Foreign Co")
    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{own_ws}")

    client.post(f"/company/switch/{foreign_ws}")
    with client.session_transaction() as sess:
        assert sess.get("_user_id") == str(own_ws)
        assert sess.get("practice_return_uid") == acct_id


def test_club_session_user_without_practice_sees_single_company_only(
        canary_app, monkeypatch):
    """Club SSO must not gain multi-company list without PracticeLink."""
    from test_club_sso import PUB, _token

    monkeypatch.setenv("CLUB_ENABLED", "True")
    monkeypatch.setenv("HUB_JWT_PUBLIC_KEY", PUB)
    client = canary_app.test_client()
    client.get(f"/sso/enter/?token={_token(member_id=3, seat_id=1)}")
    html = client.get("/dashboard").get_data(as_text=True)
    assert SWITCHER_MENU_ID in html
    assert html.count("(current)") == 1
    with client.session_transaction() as sess:
        assert sess.get("club_session") is True


def test_switched_company_trial_balance_debits_equal_credits(canary_app, monkeypatch):
    _enable(monkeypatch)
    _mk_accountant(canary_app, firm_ref="acc-7")
    ws_id = _mk_workspace(canary_app, "acc-7-tb", "TB Check Co")

    from models import Account, Transaction, UploadedFile, db
    from reports.trial_balance_service import load_trial_balance

    with canary_app.app_context():
        bank = Account.query.filter_by(user_id=ws_id, link="ca.810.001").first()
        sales = Account.query.filter_by(user_id=ws_id, link="i.100.000").first()
        stmt = UploadedFile(filename="s.csv", user_id=ws_id, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description="Sale", amount=15000.0,
            user_id=ws_id, account_id=sales.id, file_id=stmt.id))
        db.session.commit()

    client = canary_app.test_client()
    _login(client)
    client.post(f"/company/switch/{ws_id}")
    with canary_app.app_context():
        ctx = load_trial_balance(ws_id, as_at=datetime(2026, 2, 28))
    from decimal import Decimal
    assert ctx.total_debits == ctx.total_credits == Decimal("15000.00")