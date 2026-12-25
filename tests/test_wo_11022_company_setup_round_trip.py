"""Work #11022 — company setup round trip on the standalone door.

From no company: save entity + company settings, provision bank accounts, open
upload with an account offered — including when the entitlement gate is on and
the user is login_only (self-registration default).
"""
from __future__ import annotations

import io
import re
from unittest import mock

import pytest

openpyxl = pytest.importorskip("openpyxl")
from openpyxl import Workbook  # noqa: E402

PASSWORD = "Sup3rSecret!"
EMAIL = "setup-roundtrip@test.com"


def _xlsx_bytes():
    wb = Workbook()
    ws = wb.active
    ws.append(["Date", "Description", "Amount"])
    ws.append(["2025-06-01", "Coffee", 4.50])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _csrf_fields(html: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for tag in re.findall(r"<input\b[^>]*>", html, re.I):
        if "hidden" not in tag.lower():
            continue
        name_m = re.search(r'name="([^"]+)"', tag, re.I)
        val_m = re.search(r'value="([^"]*)"', tag, re.I)
        if name_m and val_m:
            fields[name_m.group(1)] = val_m.group(1)
    assert "csrf_token" in fields, "POST form missing csrf_token"
    return fields


def test_company_setup_round_trip_with_csrf(canary_app):
    """Regression: company save → bank accounts → upload page (CSRF on)."""
    app = canary_app
    client = app.test_client()
    from models import db, User, Entity, Account, CompanySettings

    client.post("/auth/register", data={
        "username": "roundtrip",
        "email": EMAIL,
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    client.post("/auth/login", data={"email": EMAIL, "password": PASSWORD})
    app.config["WTF_CSRF_ENABLED"] = True

    page = client.get("/company-settings")
    assert page.status_code == 200
    fields = _csrf_fields(page.get_data(as_text=True))
    with app.app_context():
        entity_id = Entity.query.order_by(Entity.name).first().id
        uid = User.query.filter_by(email=EMAIL).first().id

    fields.update({
        "company_name": "Round Trip Co",
        "registration_number": "",
        "tax_number": "",
        "vat_number": "",
        "address": "",
        "financial_year_end": "2",
        "entity_id": str(entity_id),
    })
    resp = client.post("/company-settings", data=fields, follow_redirects=False)
    assert resp.status_code == 302
    assert "/entitlement-required" not in (resp.headers.get("Location") or "")
    assert "bank-statements/upload" in (resp.headers.get("Location") or "")

    with app.app_context():
        settings = CompanySettings.query.filter_by(user_id=uid).first()
        assert settings is not None
        assert settings.entity_id == entity_id
        banks = Account.query.filter(
            Account.user_id == uid,
            Account.link.like("ca.810%"),
            Account.is_active.is_(True),
        ).all()
        assert banks, "entity save must provision at least one bank account"
        bank_names = [b.name for b in banks]

    upload = client.get("/bank-statements/upload")
    assert upload.status_code == 200
    html = upload.get_data(as_text=True)
    assert "No bank account yet" not in html
    assert any(name in html for name in bank_names)


def test_login_only_can_finish_setup_when_entitlement_enforced(canary_app, monkeypatch):
    """Regression: entitlement gate must not block the initial setup POSTs."""
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    from models import db, User, Entity, Account, CompanySettings

    client.post("/auth/register", data={
        "username": "loginonly",
        "email": "loginonly@test.com",
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    client.post("/auth/login", data={"email": "loginonly@test.com", "password": PASSWORD})
    app.config["WTF_CSRF_ENABLED"] = True

    with app.app_context():
        assert User.query.filter_by(email="loginonly@test.com").first().subscription_status == "login_only"

    page = client.get("/company-settings")
    fields = _csrf_fields(page.get_data(as_text=True))
    with app.app_context():
        entity_id = Entity.query.filter_by(name="Private Company").first().id
        uid = User.query.filter_by(email="loginonly@test.com").first().id
    fields.update({
        "company_name": "Login Only Co",
        "registration_number": "",
        "tax_number": "",
        "vat_number": "",
        "address": "",
        "financial_year_end": "2",
        "entity_id": str(entity_id),
    })
    resp = client.post("/company-settings", data=fields, follow_redirects=False)
    assert resp.status_code == 302
    assert "/entitlement-required" not in (resp.headers.get("Location") or "")

    with app.app_context():
        assert CompanySettings.query.filter_by(user_id=uid).first().entity_id == entity_id
        bank = Account.query.filter(
            Account.user_id == uid, Account.link.like("ca.810%")).first()
        assert bank is not None
        bank_id = bank.id

    upload_page = client.get("/bank-statements/upload")
    form_html = upload_page.get_data(as_text=True)
    up_fields = _csrf_fields(form_html)
    up_fields["account"] = str(bank_id)
    up_fields["file"] = (io.BytesIO(_xlsx_bytes()), "first.xlsx")
    up = client.post(
        "/bank-statements/upload",
        data=up_fields,
        content_type="multipart/form-data",
        headers={"X-Requested-With": "XMLHttpRequest"},
    )
    assert up.status_code == 200, up.get_data(as_text=True)[:400]
    up_body = up.get_json()
    assert up_body.get("success") is True
    assert up_body.get("requires_review") is True
    from spreadsheet_confirm_helpers import confirm_spreadsheet_review

    review = client.get(
        f'/bank-statements/upload/review/{up_body["staging_id"]}')
    csrf = _csrf_fields(review.get_data(as_text=True))['csrf_token']
    confirm_spreadsheet_review(client, bank_id, up_body, csrf_token=csrf)

    # Second upload is still blocked for a non-subscriber.
    refresh = client.get("/bank-statements/upload")
    token2 = _csrf_fields(refresh.get_data(as_text=True))["csrf_token"]
    up2 = client.post(
        "/bank-statements/upload",
        data={
            "csrf_token": token2,
            "account": str(bank_id),
            "file": (io.BytesIO(_xlsx_bytes()), "second.xlsx"),
        },
        content_type="multipart/form-data",
        headers={"X-Requested-With": "XMLHttpRequest"},
        follow_redirects=False,
    )
    assert up2.status_code == 403
    body = up2.get_json()
    assert body.get("success") is False
    assert body.get("error")


def test_trial_balance_readable_after_setup_when_entitlement_enforced(
    canary_app, monkeypatch,
):
    """Gate on + login_only: completed setup unlocks read-only trial balance GET."""
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    from models import User, Entity
    import entitlement

    client.post("/auth/register", data={
        "username": "tbsetup",
        "email": "tbsetup@test.com",
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    client.post("/auth/login", data={"email": "tbsetup@test.com", "password": PASSWORD})
    with app.app_context():
        uid = User.query.filter_by(email="tbsetup@test.com").first().id
        assert User.query.get(uid).subscription_status == "login_only"
        eid = Entity.query.filter_by(name="Private Company").first().id

    before = client.get("/trial-balance", follow_redirects=False)
    assert before.status_code == 302
    assert "/company-settings" in (before.headers.get("Location") or "")

    client.post("/company-settings", data={
        "company_name": "TB Co",
        "financial_year_end": "12",
        "entity_id": str(eid),
        "registration_number": "",
        "tax_number": "",
        "vat_number": "",
        "address": "",
    }, follow_redirects=True)
    with app.app_context():
        assert entitlement.company_setup_complete(uid) is True

    tb = client.get("/trial-balance", follow_redirects=False)
    assert tb.status_code == 200
    assert "/company-settings" not in (tb.headers.get("Location") or "")
    assert "/entitlement-required" not in (tb.headers.get("Location") or "")


def _ocr_extract_outcome():
    outcome = mock.Mock(
        ok=True,
        rows=[{
            "date": "2025-06-01",
            "description": "Coffee",
            "amount": -4.50,
            "confidence": 0.9,
        }],
        header=None,
        report_card=None,
        method="test-fixture",
        error="",
    )
    return outcome


def test_login_only_ocr_funnel_extract_confirm_then_closes(canary_app, monkeypatch):
    """Auditor probe: confirm in funnel; extraction + confirm close after first file."""
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    monkeypatch.setenv("ANALEE_AUTOPROCESS_ON_IMPORT", "0")
    app = canary_app
    client = app.test_client()
    from models import Entity, User, Account, UploadedFile
    import entitlement

    client.post("/auth/register", data={
        "username": "ocrfunnel",
        "email": "ocrfunnel@test.com",
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    client.post("/auth/login", data={"email": "ocrfunnel@test.com", "password": PASSWORD})

    with app.app_context():
        uid = User.query.filter_by(email="ocrfunnel@test.com").first().id
        eid = Entity.query.filter_by(name="Private Company").first().id

    client.post("/company-settings", data={
        "company_name": "OCR Funnel Co",
        "financial_year_end": "2",
        "entity_id": str(eid),
        "registration_number": "",
        "tax_number": "",
        "vat_number": "",
        "address": "",
    })
    with app.app_context():
        bank = Account.query.filter(
            Account.user_id == uid, Account.link.like("ca.810%"),
        ).first()
        assert bank is not None
        bank_id = bank.id
        assert entitlement.company_setup_complete(uid) is True
        assert UploadedFile.query.filter_by(user_id=uid).count() == 0

    pdf = (io.BytesIO(b"%PDF-1.4 minimal"), "stmt.pdf")
    with mock.patch(
        "ocr.routes.extract_bank_statement", return_value=_ocr_extract_outcome(),
    ) as extract_mock:
        ext = client.post(
            "/ocr/statement",
            data={"file": pdf, "account_id": str(bank_id)},
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        assert ext.status_code == 200
        assert extract_mock.call_count == 1

        conf = client.post("/ocr/statement/confirm", data={
            "date": ["2025-06-01"],
            "description": ["Coffee"],
            "amount": ["-4.50"],
            "filename": "stmt.pdf",
            "account_id": str(bank_id),
        }, follow_redirects=False)
        assert conf.status_code == 302
        assert "/entitlement-required" not in (conf.headers.get("Location") or "")

    with app.app_context():
        assert UploadedFile.query.filter_by(user_id=uid).count() == 1

    pdf2 = (io.BytesIO(b"%PDF-1.4 again"), "second.pdf")
    with mock.patch(
        "ocr.routes.extract_bank_statement", return_value=_ocr_extract_outcome(),
    ) as extract_mock2:
        blocked_ext = client.post(
            "/ocr/statement",
            data={"file": pdf2, "account_id": str(bank_id)},
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        assert blocked_ext.status_code == 302
        assert "/entitlement-required" in (blocked_ext.headers.get("Location") or "")
        assert extract_mock2.call_count == 0

    blocked_conf = client.post("/ocr/statement/confirm", data={
        "date": ["2025-06-02"],
        "description": ["Blocked"],
        "amount": ["-1.00"],
        "filename": "second.pdf",
        "account_id": str(bank_id),
    }, follow_redirects=False)
    assert blocked_conf.status_code == 302
    assert "/entitlement-required" in (blocked_conf.headers.get("Location") or "")