"""Work #11286 — first-file cap binds before company setup completes.

Non-entitled users must not bypass the one-statement funnel by skipping
company settings: OCR extract/confirm are capped on UploadedFile count alone.
"""
from __future__ import annotations

import io
from unittest import mock

import entitlement

PASSWORD = "Sup3rSecret!"


def _ocr_extract_outcome():
    return mock.Mock(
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


def _register_login_only(client, email: str):
    client.post("/auth/register", data={
        "username": email.split("@")[0],
        "email": email,
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    client.post("/auth/login", data={"email": email, "password": PASSWORD})


def test_incomplete_setup_first_ocr_extract_allowed(canary_app, monkeypatch):
    """Funnel: one OCR extract before any UploadedFile, setup not finished."""
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    app = canary_app
    client = app.test_client()
    from models import User

    email = "wo11286-first-extract@test.com"
    _register_login_only(client, email)

    with app.app_context():
        uid = User.query.filter_by(email=email).first().id
        assert entitlement.company_setup_complete(uid) is False

    pdf = (io.BytesIO(b"%PDF-1.4 minimal"), "stmt.pdf")
    with mock.patch(
        "ocr.routes.extract_bank_statement", return_value=_ocr_extract_outcome(),
    ) as extract_mock:
        ext = client.post(
            "/ocr/statement",
            data={"file": pdf},
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        assert ext.status_code == 200
        assert extract_mock.call_count == 1


def test_incomplete_setup_second_ocr_extract_refused(canary_app, monkeypatch):
    """After one stored file, second OCR extract redirects to entitlement."""
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    monkeypatch.setenv("ANALEE_AUTOPROCESS_ON_IMPORT", "0")
    app = canary_app
    client = app.test_client()
    from models import User, UploadedFile

    email = "wo11286-second-extract@test.com"
    _register_login_only(client, email)

    with app.app_context():
        uid = User.query.filter_by(email=email).first().id
        assert entitlement.company_setup_complete(uid) is False

    pdf = (io.BytesIO(b"%PDF-1.4 minimal"), "stmt.pdf")
    with mock.patch(
        "ocr.routes.extract_bank_statement", return_value=_ocr_extract_outcome(),
    ):
        client.post(
            "/ocr/statement",
            data={"file": pdf},
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        conf = client.post("/ocr/statement/confirm", data={
            "date": ["2025-06-01"],
            "description": ["Coffee"],
            "amount": ["-4.50"],
            "filename": "stmt.pdf",
        }, follow_redirects=False)
        assert conf.status_code == 302
        assert "/entitlement-required" not in (conf.headers.get("Location") or "")

    with app.app_context():
        assert UploadedFile.query.filter_by(user_id=uid).count() == 1

    pdf2 = (io.BytesIO(b"%PDF-1.4 again"), "second.pdf")
    with mock.patch(
        "ocr.routes.extract_bank_statement", return_value=_ocr_extract_outcome(),
    ) as extract_mock2:
        blocked = client.post(
            "/ocr/statement",
            data={"file": pdf2},
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        assert blocked.status_code == 302
        assert "/entitlement-required" in (blocked.headers.get("Location") or "")
        assert extract_mock2.call_count == 0


def test_incomplete_setup_ocr_confirm_refused_after_one_file(canary_app, monkeypatch):
    """Confirm is blocked once a file exists, even if setup is still incomplete."""
    monkeypatch.setenv("ANALEE_ENTITLEMENT_ENFORCED", "True")
    monkeypatch.setenv("ANALEE_AUTOPROCESS_ON_IMPORT", "0")
    app = canary_app
    client = app.test_client()
    from models import User, UploadedFile

    email = "wo11286-confirm-blocked@test.com"
    _register_login_only(client, email)

    with app.app_context():
        uid = User.query.filter_by(email=email).first().id
        assert entitlement.company_setup_complete(uid) is False

    with mock.patch(
        "ocr.routes.extract_bank_statement", return_value=_ocr_extract_outcome(),
    ):
        client.post(
            "/ocr/statement",
            data={"file": (io.BytesIO(b"%PDF-1.4"), "first.pdf")},
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        first_conf = client.post("/ocr/statement/confirm", data={
            "date": ["2025-06-01"],
            "description": ["First"],
            "amount": ["-1.00"],
            "filename": "first.pdf",
        }, follow_redirects=False)
        assert first_conf.status_code == 302
        assert "/entitlement-required" not in (first_conf.headers.get("Location") or "")

    with app.app_context():
        assert UploadedFile.query.filter_by(user_id=uid).count() == 1

    blocked_conf = client.post("/ocr/statement/confirm", data={
        "date": ["2025-06-02"],
        "description": ["Second"],
        "amount": ["-2.00"],
        "filename": "second.pdf",
    }, follow_redirects=False)
    assert blocked_conf.status_code == 302
    assert "/entitlement-required" in (blocked_conf.headers.get("Location") or "")