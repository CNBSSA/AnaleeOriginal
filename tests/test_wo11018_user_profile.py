"""Work #11018 — own-profile settings (read-only identity + safe preferences)."""
from __future__ import annotations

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


def test_unauthenticated_profile_get_redirects_to_login(canary_app):
    r = canary_app.test_client().get(PROFILE_URL)
    assert r.status_code == 302
    assert "/auth/login" in (r.location or "")


def test_unauthenticated_profile_post_redirects_to_login(canary_app):
    r = canary_app.test_client().post(PROFILE_URL, data={"autoprocess_on_import": "y"})
    assert r.status_code == 302
    assert "/auth/login" in (r.location or "")


def test_own_profile_shows_identity_and_nav_link(canary_app):
    _uid, email = _mk_human_user(canary_app, email="profile-me@example.com")
    client = canary_app.test_client()
    client.post(
        "/auth/login",
        data={"email": email, "password": PASSWORD},
        follow_redirects=True,
    )
    dash = client.get("/dashboard").get_data(as_text=True)
    assert NAV_PROFILE_HREF in dash

    html = client.get(PROFILE_URL).get_data(as_text=True)
    assert PROFILE_FORM_ID in html
    assert "profile-me@example.com" in html
    assert 'href="/auth/reset_password_request"' in html


def test_safe_autoprocess_preference_persists(canary_app):
    from models import User

    uid, email = _mk_human_user(canary_app, email="pref@example.com")
    client = canary_app.test_client()
    client.post(
        "/auth/login",
        data={"email": email, "password": PASSWORD},
        follow_redirects=True,
    )
    r = client.post(
        PROFILE_URL,
        data={"autoprocess_on_import": "y", "submit": "Save profile"},
        follow_redirects=True,
    )
    assert r.status_code == 200
    with canary_app.app_context():
        assert User.query.get(uid).autoprocess_on_import is True


def test_forged_foreign_user_id_and_email_refused_record_unchanged(canary_app):
    from models import User

    uid_a, email_a = _mk_human_user(canary_app, email="user-a@example.com")
    _uid_b, email_b = _mk_human_user(canary_app, email="user-b@example.com")
    client = canary_app.test_client()
    client.post(
        "/auth/login",
        data={"email": email_a, "password": PASSWORD},
        follow_redirects=True,
    )
    client.post(
        PROFILE_URL,
        data={
            "user_id": str(_uid_b),
            "email": email_b,
            "autoprocess_on_import": "y",
            "submit": "Save profile",
        },
        follow_redirects=True,
    )
    with canary_app.app_context():
        user = User.query.get(uid_a)
        assert user.email == email_a
        assert user.autoprocess_on_import is not True


def test_admin_and_subscription_post_ignored(canary_app):
    from models import User

    uid, email = _mk_human_user(
        canary_app, email="locked@example.com", subscription_status="active")
    client = canary_app.test_client()
    client.post(
        "/auth/login",
        data={"email": email, "password": PASSWORD},
        follow_redirects=True,
    )
    client.post(
        PROFILE_URL,
        data={
            "is_admin": "true",
            "subscription_status": "inactive",
            "autoprocess_on_import": "y",
            "submit": "Save profile",
        },
        follow_redirects=True,
    )
    with canary_app.app_context():
        user = User.query.get(uid)
        assert user.is_admin is False
        assert user.subscription_status == "active"
        assert user.autoprocess_on_import is not True


def test_workspace_session_profile_own_workspace_only(canary_app, monkeypatch):
    """Practice workspace identity: own email shown, no password-reset link."""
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
    assert 'href="/auth/reset_password_request"' not in html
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