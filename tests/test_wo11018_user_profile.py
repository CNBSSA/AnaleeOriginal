"""Work #11018 — own-profile settings (read-only identity + safe preferences)."""
from __future__ import annotations

import re

import pytest

from test_practice_layer import (
    _enable,
    _login,
    _mk_accountant,
    _mk_workspace,
)

PASSWORD = "pw-123456"
PROFILE_URL = "/profile"
PROFILE_FORM_ID = 'id="user-profile-form"'
NAV_PROFILE_HREF = 'href="/profile"'
RESET_REQUEST_PATH = "/auth/reset_password_request"
LOGIN_PATH = "/auth/login"
CHECKBOX_ID = 'id="profile_autoprocess"'


def _mk_human_user(app, email="human@example.com", **kwargs):
    from models import User, db

    with app.app_context():
        user = User(
            username=email,
            email=email,
            subscription_status=kwargs.get("subscription_status", "active"),
            is_admin=kwargs.get("is_admin", False),
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        return user.id, email


def _login_human(client, email):
    client.post(
        LOGIN_PATH,
        data={"email": email, "password": PASSWORD},
        follow_redirects=True,
    )


def _user_snapshot(app, uid):
    from models import User

    with app.app_context():
        u = User.query.get(uid)
        return {
            "email": u.email,
            "username": u.username,
            "password_hash": u.password_hash,
            "is_admin": u.is_admin,
            "is_deleted": u.is_deleted,
            "subscription_status": u.subscription_status,
            "autoprocess_on_import": u.autoprocess_on_import,
        }


def _profile_csrf_token(html: str) -> str:
    fields: dict[str, str] = {}
    for tag in re.findall(r"<input\b[^>]*>", html, re.I):
        if "hidden" not in tag.lower():
            continue
        name_m = re.search(r'name="([^"]+)"', tag, re.I)
        val_m = re.search(r'value="([^"]*)"', tag, re.I)
        if name_m and val_m:
            fields[name_m.group(1)] = val_m.group(1)
    assert "csrf_token" in fields, "profile form missing csrf_token"
    return fields["csrf_token"]


def test_unauthenticated_profile_get_redirects_to_login(canary_app):
    r = canary_app.test_client().get(PROFILE_URL)
    assert r.status_code == 302
    assert LOGIN_PATH in (r.location or "")


def test_unauthenticated_profile_post_redirects_to_login(canary_app):
    r = canary_app.test_client().post(PROFILE_URL, data={"autoprocess_on_import": "y"})
    assert r.status_code == 302
    assert LOGIN_PATH in (r.location or "")


def test_own_profile_shows_identity_and_nav_without_dead_reset_link(canary_app):
    _uid, email = _mk_human_user(canary_app, email="profile-me@example.com")
    client = canary_app.test_client()
    _login_human(client, email)
    dash = client.get("/dashboard").get_data(as_text=True)
    assert NAV_PROFILE_HREF in dash

    html = client.get(PROFILE_URL).get_data(as_text=True)
    assert PROFILE_FORM_ID in html
    assert email in html
    assert RESET_REQUEST_PATH not in html
    assert "Forgot Password?" in html
    assert "sign out" in html.lower() or "Logout" in html


def test_authenticated_reset_password_request_redirects_to_dashboard(canary_app):
    _, email = _mk_human_user(canary_app, email="signedin@example.com")
    client = canary_app.test_client()
    _login_human(client, email)
    r = client.get(RESET_REQUEST_PATH)
    assert r.status_code == 302
    assert "/dashboard" in (r.location or "")


def test_after_logout_login_page_offers_forgot_password_reset_form(canary_app):
    _, email = _mk_human_user(canary_app, email="logout-reset@example.com")
    client = canary_app.test_client()
    _login_human(client, email)
    client.get("/auth/logout", follow_redirects=True)
    html = client.get(LOGIN_PATH).get_data(as_text=True)
    assert "Forgot Password?" in html
    assert RESET_REQUEST_PATH in html
    r = client.get(RESET_REQUEST_PATH)
    assert r.status_code == 200
    assert "email" in r.get_data(as_text=True).lower()


def test_fresh_user_autoprocess_shown_off_unchecked_then_on_then_off(canary_app):
    from models import User

    uid, email = _mk_human_user(canary_app, email="toggle@example.com")
    client = canary_app.test_client()
    _login_human(client, email)

    def _checkbox_line(html):
        for line in html.splitlines():
            if "profile_autoprocess" in line and "checkbox" in line.lower():
                return line
        return ""

    html_off = client.get(PROFILE_URL).get_data(as_text=True)
    assert CHECKBOX_ID in html_off
    assert "checked" not in _checkbox_line(html_off)

    client.post(
        PROFILE_URL,
        data={"autoprocess_on_import": "y", "submit": "Save profile"},
        follow_redirects=True,
    )
    with canary_app.app_context():
        assert User.query.get(uid).autoprocess_on_import is True
    html_on = client.get(PROFILE_URL).get_data(as_text=True)
    assert "checked" in _checkbox_line(html_on)

    client.post(
        PROFILE_URL,
        data={"submit": "Save profile"},
        follow_redirects=True,
    )
    with canary_app.app_context():
        assert User.query.get(uid).autoprocess_on_import is False


def test_foreign_user_id_post_alone_leaves_both_users_fully_unchanged(canary_app):
    uid_a, email_a = _mk_human_user(canary_app, email="user-a@example.com")
    uid_b, email_b = _mk_human_user(canary_app, email="user-b@example.com")
    snap_a_before = _user_snapshot(canary_app, uid_a)
    snap_b_before = _user_snapshot(canary_app, uid_b)

    client = canary_app.test_client()
    _login_human(client, email_a)
    client.post(
        PROFILE_URL,
        data={
            "user_id": str(uid_b),
            "autoprocess_on_import": "y",
            "submit": "Save profile",
        },
        follow_redirects=True,
    )

    assert _user_snapshot(canary_app, uid_a) == snap_a_before
    assert _user_snapshot(canary_app, uid_b) == snap_b_before


def test_profile_get_query_foreign_user_id_still_shows_signed_in_user_only(canary_app):
    uid_a, email_a = _mk_human_user(canary_app, email="viewer-a@example.com")
    _uid_b, email_b = _mk_human_user(canary_app, email="viewer-b@example.com")
    client = canary_app.test_client()
    _login_human(client, email_a)
    html = client.get(f"{PROFILE_URL}?user_id={_uid_b}").get_data(as_text=True)
    assert email_a in html
    assert email_b not in html


@pytest.mark.parametrize(
    "field,value",
    [
        ("email", "attacker@evil.example"),
        ("username", "evil-user"),
        ("password", "TotallyNewSecret1!"),
        ("password_hash", "fake-hash-value"),
        ("is_admin", "true"),
        ("is_deleted", "true"),
        ("subscription_status", "inactive"),
    ],
)
def test_single_identity_field_post_refused_record_unchanged(
        canary_app, field, value):
    uid, email = _mk_human_user(canary_app, email=f"field-{field}@example.com")
    before = _user_snapshot(canary_app, uid)
    client = canary_app.test_client()
    _login_human(client, email)
    client.post(
        PROFILE_URL,
        data={
            field: value,
            "autoprocess_on_import": "y",
            "submit": "Save profile",
        },
        follow_redirects=True,
    )
    assert _user_snapshot(canary_app, uid) == before


def test_profile_post_without_csrf_refused_when_csrf_enabled(canary_app):
    uid, email = _mk_human_user(canary_app, email="csrf-off@example.com")
    before = _user_snapshot(canary_app, uid)
    app = canary_app
    client = app.test_client()
    _login_human(client, email)
    app.config["WTF_CSRF_ENABLED"] = True

    r = client.post(
        PROFILE_URL,
        data={"autoprocess_on_import": "y", "submit": "Save profile"},
    )
    assert r.status_code == 400
    assert _user_snapshot(app, uid) == before


def test_profile_post_with_csrf_token_accepted_when_csrf_enabled(canary_app):
    from models import User

    uid, email = _mk_human_user(canary_app, email="csrf-on@example.com")
    app = canary_app
    client = app.test_client()
    _login_human(client, email)
    app.config["WTF_CSRF_ENABLED"] = True

    html = client.get(PROFILE_URL).get_data(as_text=True)
    token = _profile_csrf_token(html)
    r = client.post(
        PROFILE_URL,
        data={
            "csrf_token": token,
            "autoprocess_on_import": "y",
            "submit": "Save profile",
        },
        follow_redirects=True,
    )
    assert r.status_code == 200
    with app.app_context():
        assert User.query.get(uid).autoprocess_on_import is True


def test_workspace_session_profile_own_workspace_only(canary_app, monkeypatch):
    _enable(monkeypatch)
    _mk_accountant(canary_app)
    ws_id = _mk_workspace(canary_app, "acc-7-prof", "Profile Client Ltd")
    from models import User

    with canary_app.app_context():
        ws_email = User.query.get(ws_id).email

    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{ws_id}")

    html = client.get(PROFILE_URL).get_data(as_text=True)
    assert ws_email in html
    assert "service account email" in html
    assert RESET_REQUEST_PATH not in html
    with client.session_transaction() as sess:
        assert sess.get("_user_id") == str(ws_id)


def test_club_session_can_open_profile_without_identity_leak(canary_app, monkeypatch):
    from test_club_sso import PUB, _token

    monkeypatch.setenv("CLUB_ENABLED", "True")
    monkeypatch.setenv("HUB_JWT_PUBLIC_KEY", PUB)
    client = canary_app.test_client()
    client.get(f"/sso/enter/?token={_token(member_id=3, seat_id=1)}")
    html = client.get(PROFILE_URL).get_data(as_text=True)
    assert PROFILE_FORM_ID in html
    assert NAV_PROFILE_HREF in client.get("/dashboard").get_data(as_text=True)
    with client.session_transaction() as sess:
        assert sess.get("club_session") is True


# --- Reconciliation pins (#11018 builder over develop + #11006 switcher) ---

SWITCHER_MENU_ID = 'id="company-switcher-menu"'


def _books_specimen(canary_app, email="books-pin@example.com"):
    """Minimal categorised bank line so trial balance debits equal credits."""
    from datetime import datetime

    from models import Account, CompanySettings, Transaction, UploadedFile, User, db

    with canary_app.app_context():
        user = User(
            username=email,
            email=email,
            subscription_status="active",
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(
            CompanySettings(
                user_id=user.id,
                company_name="Books Pin Co",
                financial_year_end=2,
            )
        )
        db.session.commit()
        uid = user.id
        bank = Account(
            link="ca.810.001",
            name="Bank Cheque Account 1",
            category="Assets",
            sub_category="Assets",
            user_id=uid,
        )
        sales = Account(
            link="i.100.000",
            name="Sales",
            category="Income",
            sub_category="Income",
            user_id=uid,
        )
        db.session.add_all([bank, sales])
        db.session.flush()
        stmt = UploadedFile(filename="pin.csv", user_id=uid, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(
            Transaction(
                date=datetime(2025, 5, 1),
                description="Sale pin",
                amount=1000.0,
                user_id=uid,
                account_id=sales.id,
                file_id=stmt.id,
            )
        )
        db.session.commit()
    return uid, email


def _transaction_rows(app, uid):
    from models import Transaction

    with app.app_context():
        rows = Transaction.query.filter_by(user_id=uid).order_by(Transaction.id).all()
        return [
            (r.id, r.date.isoformat(), r.description, r.amount, r.account_id, r.file_id)
            for r in rows
        ]


def _trial_balance_balanced(app, uid):
    from datetime import datetime

    from reports.trial_balance_service import load_trial_balance

    with app.app_context():
        ctx = load_trial_balance(uid, as_at=datetime(2025, 6, 30))
        return ctx.total_debits, ctx.total_credits


def test_reconcile_nav_renders_company_switcher_and_profile(canary_app, monkeypatch):
    _enable(monkeypatch)
    _mk_accountant(canary_app)
    ws_a = _mk_workspace(canary_app, "acc-7-recon-a", "Recon Alpha")
    ws_b = _mk_workspace(canary_app, "acc-7-recon-b", "Recon Beta")

    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{ws_a}")
    html = client.get("/dashboard").get_data(as_text=True)
    assert SWITCHER_MENU_ID in html
    assert NAV_PROFILE_HREF in html
    assert "Recon Alpha" in html and "Recon Beta" in html

    _ = ws_b  # both workspaces listed in switcher


def test_reconcile_company_switch_does_not_cross_change_workspace_preferences(
        canary_app, monkeypatch):
    from models import User

    _enable(monkeypatch)
    _mk_accountant(canary_app)
    ws_a = _mk_workspace(canary_app, "acc-7-pref-a", "Pref Alpha")
    ws_b = _mk_workspace(canary_app, "acc-7-pref-b", "Pref Beta")

    with canary_app.app_context():
        email_a = User.query.get(ws_a).email
        email_b = User.query.get(ws_b).email

    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{ws_a}")

    client.post(
        PROFILE_URL,
        data={"autoprocess_on_import": "y", "submit": "Save profile"},
        follow_redirects=True,
    )
    with canary_app.app_context():
        assert User.query.get(ws_a).autoprocess_on_import is True
        assert User.query.get(ws_b).autoprocess_on_import in (False, None)

    client.post(f"/company/switch/{ws_b}")
    html_b = client.get(PROFILE_URL).get_data(as_text=True)
    assert email_b in html_b
    assert email_a not in html_b

    with canary_app.app_context():
        assert User.query.get(ws_a).autoprocess_on_import is True
        assert User.query.get(ws_b).autoprocess_on_import in (False, None)


def test_reconcile_profile_post_does_not_change_active_company(canary_app, monkeypatch):
    _enable(monkeypatch)
    _mk_accountant(canary_app)
    ws_a = _mk_workspace(canary_app, "acc-7-sess-a", "Session Alpha")
    _mk_workspace(canary_app, "acc-7-sess-b", "Session Beta")

    client = canary_app.test_client()
    _login(client)
    client.post(f"/practice/open/{ws_a}")
    with client.session_transaction() as sess:
        active_before = sess.get("_user_id")

    client.post(
        PROFILE_URL,
        data={"autoprocess_on_import": "y", "submit": "Save profile"},
        follow_redirects=True,
    )
    with client.session_transaction() as sess:
        assert sess.get("_user_id") == active_before == str(ws_a)


def test_profile_post_accepted_and_refused_leaves_books_unchanged(canary_app):
    uid, email = _books_specimen(canary_app)
    tx_before = _transaction_rows(canary_app, uid)
    dr_before, cr_before = _trial_balance_balanced(canary_app, uid)
    assert dr_before == cr_before

    client = canary_app.test_client()
    _login_human(client, email)

    client.post(
        PROFILE_URL,
        data={"autoprocess_on_import": "y", "submit": "Save profile"},
        follow_redirects=True,
    )
    assert _transaction_rows(canary_app, uid) == tx_before
    dr_mid, cr_mid = _trial_balance_balanced(canary_app, uid)
    assert dr_mid == cr_before == cr_mid
    assert dr_mid == dr_before

    client.post(
        PROFILE_URL,
        data={
            "email": "attacker@evil.example",
            "autoprocess_on_import": "y",
            "submit": "Save profile",
        },
        follow_redirects=True,
    )
    assert _transaction_rows(canary_app, uid) == tx_before
    dr_after, cr_after = _trial_balance_balanced(canary_app, uid)
    assert dr_after == dr_before
    assert cr_after == cr_before