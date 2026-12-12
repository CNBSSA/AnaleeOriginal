"""Work #11006 — navbar company switcher (entitled companies only)."""
from __future__ import annotations

import re
from datetime import datetime

import pytest

from test_practice_layer import (
    _enable,
    _login,
    _mk_accountant,
    _mk_workspace,
)

PASSWORD = "pw-123456"
SWITCHER_MENU_ID = 'id="company-switcher-menu"'


def _income_on_dashboard(client, fy=2025):
    html = client.get(f"/dashboard?financial_year={fy}").get_data(as_text=True)
    chunk = html.split("Total Income", 1)[1].split("</div>", 1)[0]
    match = re.search(r"R(-?[\d,]+\.\d{2})", chunk)
    assert match, "Total Income amount missing on dashboard"
    return float(match.group(1).replace(",", ""))


def _session_snapshot(client):
    with client.session_transaction() as sess:
        return {
            "_user_id": sess.get("_user_id"),
            "practice_return_uid": sess.get("practice_return_uid"),
            "workspace_email": sess.get("workspace_email"),
            "workspace_session": sess.get("workspace_session"),
        }


def test_unauthenticated_login_page_has_no_company_switcher(canary_app):
    html = canary_app.test_client().get("/auth/login").get_data(as_text=True)
    assert SWITCHER_MENU_ID not in html


def test_unauthenticated_company_switch_post_redirects_login_without_session_user(
        canary_app):
    client = canary_app.test_client()
    r = client.post("/company/switch/99999")
    assert r.status_code == 302
    assert "/auth/login" in (r.location or "")
    with client.session_transaction() as sess:
        assert sess.get("_user_id") is None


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

    from models import Account, Transaction, UploadedFile, db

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
    assert "Beta Co (current)" in html2
    assert _income_on_dashboard(client) == 9000.00

    with client.session_transaction() as sess:
        assert sess.get("workspace_session") is True
        assert str(ws_b) == sess.get("_user_id")


def test_foreign_company_absent_from_menu_and_switch_refused(
        canary_app, monkeypatch):
    _enable(monkeypatch)
    acct_id = _mk_accountant(canary_app, firm_ref="acc-7")
    own_ws = _mk_workspace(canary_app, "acc-7-1", "Mine")
    foreign_ws = _mk_workspace(canary_app, "acc-8-9", "Foreign Co")
    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{own_ws}")

    html = client.get("/dashboard").get_data(as_text=True)
    assert "Foreign Co" not in html
    assert f'action="/company/switch/{foreign_ws}"' not in html

    before = _session_snapshot(client)
    r = client.post(f"/company/switch/{foreign_ws}")
    assert r.status_code == 302
    assert _session_snapshot(client) == before


def test_stale_practice_return_uid_in_foreign_workspace_own_company_only(
        canary_app, monkeypatch):
    """Stale return uid must not list another firm's companies or allow switch."""
    _enable(monkeypatch)
    acct_id = _mk_accountant(canary_app, firm_ref="acc-7", email="acct@firm.co.za")
    own_ws = _mk_workspace(canary_app, "acc-7-alpha", "Alpha Co")
    _mk_workspace(canary_app, "acc-7-beta", "Beta Co")
    foreign_ws = _mk_workspace(canary_app, "acc-8-9", "Foreign Co")

    from models import User

    with canary_app.app_context():
        foreign_user = User.query.get(foreign_ws)
        foreign_email = foreign_user.email

    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{own_ws}")
    # Leftover practice_return_uid after landing in an unrelated workspace session.
    with client.session_transaction() as sess:
        sess["_user_id"] = str(foreign_ws)
        sess["workspace_session"] = True
        sess["practice_return_uid"] = acct_id
        sess["workspace_email"] = foreign_email

    html = client.get("/dashboard").get_data(as_text=True)
    assert "Alpha Co" not in html
    assert "Beta Co" not in html
    assert "Foreign Co" in html
    assert 'action="/company/switch/' not in html

    target_ws = _mk_workspace(canary_app, "acc-7-gamma", "Gamma Co")
    before = _session_snapshot(client)
    r = client.post(f"/company/switch/{target_ws}")
    assert r.status_code == 302
    assert _session_snapshot(client) == before


def test_deleted_accountant_practice_return_uid_ignored(canary_app, monkeypatch):
    _enable(monkeypatch)
    acct_id = _mk_accountant(canary_app, firm_ref="acc-7")
    ws_a = _mk_workspace(canary_app, "acc-7-alpha", "Alpha Co")
    ws_b = _mk_workspace(canary_app, "acc-7-beta", "Beta Co")

    from models import User, db

    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{ws_a}")

    with canary_app.app_context():
        acct = User.query.get(acct_id)
        acct.is_deleted = True
        db.session.commit()

    html = client.get("/dashboard").get_data(as_text=True)
    assert "Beta Co" not in html
    assert html.count("(current)") == 1
    assert 'action="/company/switch/' not in html

    before = _session_snapshot(client)
    r = client.post(f"/company/switch/{ws_b}")
    assert r.status_code == 302
    assert _session_snapshot(client) == before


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
        assert sess.get("practice_return_uid") is None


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
    with client.session_transaction() as sess:
        assert sess.get("_user_id") == str(ws_id)
    with canary_app.app_context():
        ctx = load_trial_balance(ws_id, as_at=datetime(2026, 2, 28))
    from decimal import Decimal
    assert ctx.total_debits == ctx.total_credits == Decimal("15000.00")