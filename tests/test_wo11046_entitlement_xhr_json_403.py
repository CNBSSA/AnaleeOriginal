"""Work #11046 — non-entitled fetch/XHR gets JSON 403, navigation still redirects."""
from __future__ import annotations

import io
import re
from pathlib import Path
from unittest import mock

import pytest

from test_wo_11022_company_setup_round_trip import (
    PASSWORD,
    _csrf_fields,
    _xlsx_bytes,
)

_JSON_HEADERS = {"X-Requested-With": "XMLHttpRequest"}
_CHAT_JSON = {
    "Content-Type": "application/json",
    "X-Requested-With": "XMLHttpRequest",
}


def _enable_csrf(app):
    app.config["WTF_CSRF_ENABLED"] = True


def _csrf_headers(client, app, path="/dashboard"):
    _enable_csrf(app)
    html = client.get(path).get_data(as_text=True)
    match = re.search(r'<meta name="csrf-token" content="([^"]+)"', html)
    assert match, f"csrf-token meta missing on {path}"
    return {"X-CSRFToken": match.group(1)}


def _assert_json_entitlement_403(resp):
    assert resp.status_code == 403, resp.get_data(as_text=True)[:300]
    body = resp.get_json()
    assert body is not None
    assert body.get("success") is False
    assert body.get("error")
    assert "html" not in (resp.content_type or "")


def _register_login_only(client, email="wo11046@test.com"):
    client.post("/auth/register", data={
        "username": email.split("@")[0],
        "email": email,
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    client.post("/auth/login", data={"email": email, "password": PASSWORD})


def _finish_setup_with_one_upload(app, client, email):
    """login_only user with company + bank + exactly one UploadedFile."""
    from models import Account, Entity, UploadedFile, User

    app.config["WTF_CSRF_ENABLED"] = True
    with app.app_context():
        uid = User.query.filter_by(email=email).first().id
        entity_id = Entity.query.filter_by(name="Private Company").first().id

    page = client.get("/company-settings")
    fields = _csrf_fields(page.get_data(as_text=True))
    fields.update({
        "company_name": "WO11046 Co",
        "registration_number": "",
        "tax_number": "",
        "vat_number": "",
        "address": "",
        "financial_year_end": "2",
        "entity_id": str(entity_id),
    })
    client.post("/company-settings", data=fields, follow_redirects=False)

    with app.app_context():
        bank = Account.query.filter(
            Account.user_id == uid, Account.link.like("ca.810%"),
        ).first()
        bank_id = bank.id

    up_page = client.get("/bank-statements/upload")
    up_fields = _csrf_fields(up_page.get_data(as_text=True))
    up_fields["account"] = str(bank_id)
    up_fields["file"] = (io.BytesIO(_xlsx_bytes()), "first.xlsx")
    first = client.post(
        "/bank-statements/upload",
        data=up_fields,
        content_type="multipart/form-data",
        headers=_JSON_HEADERS,
    )
    assert first.status_code == 200
    body = first.get_json()
    assert body.get("success") is True
    assert body.get("requires_review") is True
    from spreadsheet_confirm_helpers import confirm_spreadsheet_review

    review = client.get(f'/bank-statements/upload/review/{body["staging_id"]}')
    csrf = _csrf_fields(review.get_data(as_text=True))['csrf_token']
    confirm_spreadsheet_review(client, bank_id, body, csrf_token=csrf)
    with app.app_context():
        assert UploadedFile.query.filter_by(user_id=uid).count() == 1
    return uid, bank_id


def test_wants_api_detection_unit(canary_app):
    import entitlement

    with canary_app.test_request_context(
            "/x", method="POST", headers={"X-Requested-With": "XMLHttpRequest"}):
        assert entitlement.wants_api_entitlement_response(
            __import__("flask").request) is True
    with canary_app.test_request_context(
            "/x", method="POST", content_type="application/json", data="{}"):
        assert entitlement.wants_api_entitlement_response(
            __import__("flask").request) is True
    with canary_app.test_request_context("/x", method="GET"):
        assert entitlement.wants_api_entitlement_response(
            __import__("flask").request) is False


def test_non_entitled_xhr_bank_upload_second_post_json_403_no_file_added(
        canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    from models import UploadedFile

    email = "xhr-second-upload@example.com"
    _register_login_only(client, email)
    uid, bank_id = _finish_setup_with_one_upload(app, client, email)

    refresh = client.get("/bank-statements/upload")
    token = _csrf_fields(refresh.get_data(as_text=True))["csrf_token"]
    blocked = client.post(
        "/bank-statements/upload",
        data={
            "csrf_token": token,
            "account": str(bank_id),
            "file": (io.BytesIO(_xlsx_bytes()), "second.xlsx"),
        },
        content_type="multipart/form-data",
        headers=_JSON_HEADERS,
        follow_redirects=False,
    )
    _assert_json_entitlement_403(blocked)
    with app.app_context():
        assert UploadedFile.query.filter_by(user_id=uid).count() == 1


def test_non_entitled_financial_chat_json_only_post_403(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    _register_login_only(client, "chat-blocked@example.com")
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    headers = {
        "Content-Type": "application/json",
        **_csrf_headers(client, app),
    }
    resp = client.post(
        "/chat/send",
        json={"message": "hello"},
        headers=headers,
    )
    _assert_json_entitlement_403(resp)
    assert resp.status_code != 400


def test_non_entitled_alerts_json_only_post_403(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    _register_login_only(client, "alerts-blocked@example.com")
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    headers = {
        "Content-Type": "application/json",
        **_csrf_headers(client, app),
    }
    resp = client.post("/alerts/acknowledge/1", headers=headers)
    _assert_json_entitlement_403(resp)
    assert resp.status_code != 400


def test_non_entitled_goals_formdata_xhr_403_goal_unchanged(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    from models import FinancialGoal, User, db

    email = "goals-blocked@example.com"
    _register_login_only(client, email)
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    with app.app_context():
        uid = User.query.filter_by(email=email).first().id
        goal = FinancialGoal(
            user_id=uid,
            name="Save",
            target_amount=1000.0,
            current_amount=50.0,
        )
        db.session.add(goal)
        db.session.commit()
        goal_id = goal.id

    headers = {
        "X-Requested-With": "XMLHttpRequest",
        **_csrf_headers(client, app, "/goals"),
    }
    resp = client.post(
        f"/goals/{goal_id}/update",
        data={"current_amount": "500.0"},
        headers=headers,
    )
    _assert_json_entitlement_403(resp)
    assert resp.status_code != 400
    with app.app_context():
        assert FinancialGoal.query.get(goal_id).current_amount == 50.0


def test_non_entitled_analyze_client_link_xhr_403_no_url(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    _register_login_only(client, "client-link-blocked@example.com")
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    resp = client.get(
        "/api/analyze/1/client-link",
        headers=_JSON_HEADERS,
    )
    _assert_json_entitlement_403(resp)
    body = resp.get_json()
    assert "url" not in (body or {})


def test_non_entitled_blocked_get_insights_xhr_403(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    client = canary_app.test_client()
    _register_login_only(client, "insights-blocked@example.com")
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    resp = client.get(
        "/api/icountant/1/insights",
        headers=_JSON_HEADERS,
    )
    _assert_json_entitlement_403(resp)


def test_non_entitled_analyze_save_json_post_403(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    _register_login_only(client, "analyze-save@example.com")
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    headers = {**_CHAT_JSON, **_csrf_headers(client, app)}
    resp = client.post(
        "/analyze/save-transaction/1",
        json={"account_id": 1, "explanation": "x"},
        headers=headers,
    )
    _assert_json_entitlement_403(resp)
    assert resp.status_code != 400


def test_non_entitled_navigation_post_still_redirects_html(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    client = canary_app.test_client()
    _register_login_only(client, "nav-blocked@example.com")
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    resp = client.post("/analyze", data={}, follow_redirects=False)
    assert resp.status_code == 302
    assert "/entitlement-required" in (resp.headers.get("Location") or "")


def test_non_entitled_read_get_dashboard_still_passes(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    client = canary_app.test_client()
    _register_login_only(client, "read-ok@example.com")
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    assert client.get("/dashboard").status_code == 200


def test_setup_funnel_first_xhr_upload_still_allowed(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    client = canary_app.test_client()
    email = "funnel-first@example.com"
    _register_login_only(client, email)
    _finish_setup_with_one_upload(canary_app, client, email)


def test_entitled_subscriber_chat_json_reaches_route_with_csrf(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    from models import User, db

    app = canary_app
    client = app.test_client()
    email = "subscriber-json@example.com"
    _register_login_only(client, email)
    with app.app_context():
        u = User.query.filter_by(email=email).first()
        u.subscription_status = "active"
        db.session.commit()
    headers = {
        "Content-Type": "application/json",
        **_csrf_headers(client, app),
    }
    resp = client.post(
        "/chat/send",
        json={"message": "hello"},
        headers=headers,
    )
    assert resp.status_code == 200
    assert resp.get_json().get("success") is True
    assert resp.status_code != 400


def test_entitled_subscriber_goals_update_reaches_route_with_csrf(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    from models import FinancialGoal, User, db

    app = canary_app
    client = app.test_client()
    email = "subscriber-goals@example.com"
    _register_login_only(client, email)
    with app.app_context():
        u = User.query.filter_by(email=email).first()
        u.subscription_status = "active"
        goal = FinancialGoal(
            user_id=u.id, name="Grow", target_amount=100.0, current_amount=10.0)
        db.session.add(goal)
        db.session.commit()
        goal_id = goal.id

    headers = {
        "X-Requested-With": "XMLHttpRequest",
        **_csrf_headers(client, app, "/goals"),
    }
    resp = client.post(
        f"/goals/{goal_id}/update",
        data={"current_amount": "25.0"},
        headers=headers,
    )
    assert resp.status_code == 200
    assert resp.get_json().get("success") is True


def test_entitled_subscriber_alerts_ack_post_reaches_route_404_json(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    from models import User, db

    app = canary_app
    client = app.test_client()
    email = "subscriber-alerts@example.com"
    _register_login_only(client, email)
    with app.app_context():
        u = User.query.filter_by(email=email).first()
        u.subscription_status = "active"
        db.session.commit()

    headers = {
        "Content-Type": "application/json",
        **_csrf_headers(client, app),
    }
    resp = client.post("/alerts/acknowledge/999999", headers=headers)
    assert resp.status_code == 404
    assert resp.get_json().get("error")
    assert resp.status_code != 400


def test_anonymous_dashboard_still_login_redirect(canary_app, monkeypatch):
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    resp = canary_app.test_client().get("/dashboard", follow_redirects=False)
    assert resp.status_code == 302
    assert "/auth/login" in (resp.headers.get("Location") or "")


def test_analyze_api_js_declares_xhr_header():
    text = Path("static/js/analyze/api.js").read_text(encoding="utf-8")
    assert "X-Requested-With" in text


def test_entitlement_read_get_predictions_still_allowed(canary_app, monkeypatch):
    """Genuine read under current policy (not blocked NON_READ GET)."""
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    client = canary_app.test_client()
    _register_login_only(client, "predictions-read@example.com")
    import entitlement

    monkeypatch.setattr(entitlement, "analee_entitled", lambda _u: False)
    resp = client.get("/api/predictions?months=3")
    assert resp.status_code != 403 or not (
        resp.is_json and resp.get_json().get("error") == entitlement.ENTITLEMENT_DENIED_MESSAGE
    )


@pytest.mark.parametrize("header_name,needles", [
    ("templates/analyze.html", ["X-Requested-With"]),
    ("templates/icountant.html", ["X-Requested-With"]),
    ("templates/goals_dashboard.html", ["X-Requested-With", "X-CSRFToken"]),
    ("templates/financial_chat.html", ["X-CSRFToken", "application/json"]),
    ("templates/alerts/alert_dashboard.html", ["X-CSRFToken", "application/json"]),
    ("templates/chat/chat_interface.html", ["X-CSRFToken", "application/json"]),
    ("templates/bank_statements/upload.html", ["X-Requested-With", "X-CSRFToken"]),
])
def test_affected_templates_fetch_carry_required_headers(header_name, needles):
    text = Path(header_name).read_text(encoding="utf-8")
    for needle in needles:
        assert needle in text, f"{needle} missing in {header_name}"