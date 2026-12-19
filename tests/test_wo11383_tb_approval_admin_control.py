"""Work #11383: trial-balance send approval must be actionable for administrators.

Defect (staging, 2026-12-19): approval was requested but an administrator in a
client workspace saw no control — workspace sessions sign in as the workspace
``User`` (``is_admin`` false), so ``/admin/tb-approvals`` rejects them and the
Trial Balance template offered no approve action while state was ``requested``.

Biting tests name the mutation that must turn RED.
"""
from __future__ import annotations

from datetime import datetime
from unittest import mock

from models import (
    Account,
    CompanySettings,
    PracticeLink,
    Transaction,
    TrialBalanceApproval,
    UploadedFile,
    User,
    db,
)
from provisioning import WORKSPACE_EMAIL_DOMAIN, ensure_workspace
from reports import tb_approval
from reports.trial_balance_service import load_trial_balance

FIRM_REF = "acc-11383"
CLIENT_REF = "acc-11383-1"
SECRET = "wo-11383-secret"


def _enable_practice(monkeypatch):
    monkeypatch.setenv("ANALEE_PRACTICE_LAYER_ENABLED", "True")
    monkeypatch.setenv("ANALEE_PROVISIONING_ENABLED", "True")
    monkeypatch.setenv("ANALEE_PROVISIONING_SECRET", SECRET)
    monkeypatch.setenv("ANALEE_FILEIT_PUSH_ENABLED", "True")
    monkeypatch.setenv("FILEIT_API_BASE_URL", "https://fileit.test")
    monkeypatch.setenv("FILEIT_API_TOKEN", "tok")
    monkeypatch.setenv("CLUB_PRACTICE_SYNC_URL", "https://hub.test/practice/sync/")
    monkeypatch.setenv("CLUB_PRACTICE_SYNC_TOKEN", "hub-tok")


def _seed_workspace_tb(app, *, amount=100.0):
    with app.app_context():
        ws = User.query.filter_by(
            email=f"client+{CLIENT_REF}@{WORKSPACE_EMAIL_DOMAIN}").one()
        if not Transaction.query.filter_by(user_id=ws.id).count():
            bank = Account.query.filter_by(user_id=ws.id, link="ca.810.001").first()
            sales = Account.query.filter_by(user_id=ws.id, link="i.100.000").first()
            f = UploadedFile(filename="s.csv", user_id=ws.id, bank_account_id=bank.id)
            db.session.add(f)
            db.session.flush()
            db.session.add(Transaction(
                date=datetime(2026, 3, 15), description="Sale", amount=amount,
                user_id=ws.id, account_id=sales.id, file_id=f.id))
            db.session.commit()
        return ws.id


def _mk_admin_accountant(app, *, admin=True):
    with app.app_context():
        acct = User(
            username="acct-11383",
            email="acct-11383@firm.co.za",
            subscription_status="active",
            is_admin=admin,
        )
        acct.set_password("pw-11383-abcdef")
        db.session.add(acct)
        db.session.flush()
        db.session.add(PracticeLink(
            accountant_user_id=acct.id, firm_ref=FIRM_REF, firm_name="Firm"))
        db.session.commit()
        ensure_workspace(CLIENT_REF, "Riverside Trading TEST", "Close Corporation")
        ws_id = _seed_workspace_tb(app)
        return acct.id, ws_id


def _open_workspace(client, ws_id):
    client.post("/auth/login", data={
        "email": "acct-11383@firm.co.za",
        "password": "pw-11383-abcdef",
    })
    client.post(f"/practice/open/{ws_id}", follow_redirects=True)


def _request_approval(app, ws_id):
    with app.app_context():
        ctx = load_trial_balance(ws_id)
        record = tb_approval.request_approval(ws_id, ctx, requested_by=ws_id)
        return record.id


def test_wo11383_requested_banner_survives_repeated_trial_balance_loads(canary_app, monkeypatch):
    """Mutation: stop passing ``approval`` from ``reports.trial_balance`` → RED."""
    _enable_practice(monkeypatch)
    _, ws_id = _mk_admin_accountant(canary_app, admin=True)
    client = canary_app.test_client()
    _open_workspace(client, ws_id)
    _request_approval(canary_app, ws_id)
    for _ in range(3):
        html = client.get("/trial-balance").get_data(as_text=True)
        assert 'id="tbApproval"' in html
        assert "Waiting for an administrator's approval" in html


def test_wo11383_delegated_admin_sees_approve_while_in_workspace(canary_app, monkeypatch):
    """Mutation: ``actor_can_decide()`` always false → RED (no Approve for send)."""
    _enable_practice(monkeypatch)
    _, ws_id = _mk_admin_accountant(canary_app, admin=True)
    client = canary_app.test_client()
    _open_workspace(client, ws_id)
    _request_approval(canary_app, ws_id)
    html = client.get("/trial-balance").get_data(as_text=True)
    assert "Approve for send" in html
    assert 'trial-balance/decide-approval' in html


def test_wo11383_non_admin_workspace_session_has_no_approve_action(canary_app, monkeypatch):
    """Mutation: show approve for everyone → RED (non-admin must not decide)."""
    _enable_practice(monkeypatch)
    _, ws_id = _mk_admin_accountant(canary_app, admin=False)
    client = canary_app.test_client()
    _open_workspace(client, ws_id)
    _request_approval(canary_app, ws_id)
    html = client.get("/trial-balance").get_data(as_text=True)
    assert "Approve for send" not in html
    assert "Waiting for an administrator's approval" in html


def test_wo11383_delegated_admin_approve_unblocks_fileit_send(canary_app, monkeypatch):
    """Mutation: skip ``decide`` after approve POST → RED (FileIt still refused)."""
    _enable_practice(monkeypatch)

    def _post(url, **kw):
        if url.endswith("/auth/token"):
            return mock.Mock(status_code=200, json=lambda: {"access_token": "t", "expires_in": 600})
        if url.endswith("/practice/resolve/"):
            return mock.Mock(
                status_code=200,
                json=lambda: {"found": True, "external_ref": "folder-1"},
            )
        if url.endswith("/documents"):
            return mock.Mock(status_code=201, json=lambda: {"id": 1})
        raise AssertionError(url)

    monkeypatch.setattr("fileit_pull.requests.post", mock.Mock(side_effect=_post))
    monkeypatch.setattr("fileit_pull.resolve_folder", lambda ref: "folder-1")

    _, ws_id = _mk_admin_accountant(canary_app, admin=True)
    client = canary_app.test_client()
    _open_workspace(client, ws_id)
    record_id = _request_approval(canary_app, ws_id)

    r = client.post(
        "/trial-balance/decide-approval",
        data={"approval_id": record_id, "decision": "approve", "note": "ok"},
        follow_redirects=True,
    )
    assert b"approved for sending" in r.data.lower()

    r = client.post("/fileit/trial-balance", follow_redirects=True)
    assert b"Filed analee-trial-balance-" in r.data


def test_wo11383_embedder_reports_route_registers_decide_approval(canary_app):
    """Embedder: ``reports.trial_balance_decide_approval`` must exist at boot."""
    endpoints = {rule.endpoint for rule in canary_app.url_map.iter_rules()}
    assert "reports.trial_balance_decide_approval" in endpoints


def test_wo11383_manifest_embedder_lists_decide_approval_route():
    """Embedder: feature_manifest.json records the decide-approval endpoint."""
    from feature_manifest import load_manifest

    assert "reports.trial_balance_decide_approval" in load_manifest()["routes"]


def test_wo11383_template_embedder_requested_state_keeps_tb_approval_block(canary_app):
    """Embedder: ``templates/reports/trial_balance.html`` must render ``#tbApproval`` for requested."""
    from pathlib import Path
    text = Path("templates/reports/trial_balance.html").read_text(encoding="utf-8")
    assert 'id="tbApproval"' in text
    assert "approval.state == 'requested'" in text
    assert "trial_balance_decide_approval" in text


def test_wo11383_tb_approval_status_for_sets_can_decide_from_practice_return_uid(
    canary_app, monkeypatch,
):
    """Reader: ``status_for`` must set ``can_decide`` when practice admin is delegated."""
    _enable_practice(monkeypatch)
    acct_id, ws_id = _mk_admin_accountant(canary_app, admin=True)
    _request_approval(canary_app, ws_id)
    client = canary_app.test_client()
    _open_workspace(client, ws_id)
    with canary_app.test_request_context("/trial-balance"):
        from flask import session
        from flask_login import login_user

        ws = User.query.get(ws_id)
        login_user(ws)
        session["workspace_session"] = True
        session["practice_return_uid"] = acct_id
        ctx = load_trial_balance(ws_id)
        status = tb_approval.status_for(ws_id, ctx)
        assert status["state"] == "requested"
        assert status["can_decide"] is True