"""Work #11005 — hub → Analee company resolution (issue work-orders #949).

Staging repro (24 Dec 2026): client tile empty books, product tile lands on
``My Company``, standalone Riverside Trading correct. Analee cure lives in
``club_sso/routes.py`` (Work #11001 on develop): signed ``target_client_ref``
opens the provisioned workspace; a hub client door that cannot resolve refuses
with 403 instead of silently opening the member alias.
"""
from __future__ import annotations

import pytest

from test_wo11001_hub_door_company import (
    CLIENT_ID,
    MEMBER_ID,
    REF,
    RIVERSIDE_NAME,
    SEAT_ID,
    _club_on,
    _provision_club_clients,
    _seed_riverside_income,
    _token,
)
from test_wo11006_company_switcher import _income_on_dashboard
from test_practice_layer import _enable as practice_enable


def test_wo11005_client_tile_signed_ref_lands_riverside_not_empty_alias(
        canary_app, monkeypatch):
    """Client door must open Riverside workspace with its books, not My Company."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)

    resp = client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    assert resp.status_code == 302
    html = client.get("/dashboard").get_data(as_text=True)
    assert RIVERSIDE_NAME in html
    assert "My Company" not in html
    assert _income_on_dashboard(client) == 5471.10


def test_wo11005_product_tile_without_client_context_lands_member_my_company(
        canary_app, monkeypatch):
    """Generic hub Analee enter (no client door) is the member practice — not the client."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)

    resp = client.get(f"/sso/enter/?token={_token()}")
    assert resp.status_code == 302
    html = client.get("/dashboard").get_data(as_text=True)
    name_block = html.split("dashboard-company-name", 1)[1].split("</p>", 1)[0]
    assert "My Company" in name_block
    assert RIVERSIDE_NAME not in name_block
    assert _income_on_dashboard(client) == 0.0
    assert RIVERSIDE_NAME in html  # switcher may list firm clients; active name must not


def test_wo11005_orphan_signed_ref_refuses_plainly_not_silent_wrong_company(
        canary_app, monkeypatch):
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    orphan = f"club-{MEMBER_ID}-8675309"
    resp = client.get(f"/sso/enter/?token={_token(target_client_ref=orphan)}")
    assert resp.status_code == 403
    assert b"client workspace not available" in resp.data


def test_wo11005_bare_company_id_without_signed_ref_refuses(
        canary_app, monkeypatch):
    """Hub numeric company id alone must not invent a workspace ref."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    resp = client.get(
        f"/sso/enter/?token={_token(target_client_company_id=CLIENT_ID)}")
    assert resp.status_code == 403


def test_wo11005_query_client_param_without_jwt_signed_ref_refuses(
        canary_app, monkeypatch):
    """Untrusted ?client= on the URL cannot open a workspace without JWT ref."""
    practice_enable(monkeypatch)
    _club_on(monkeypatch)
    client = canary_app.test_client()
    resp = client.get(f"/sso/enter/?token={_token()}&client={REF}")
    assert resp.status_code == 403


def test_wo11005_mutation_silent_alias_fallback_red(canary_app, monkeypatch):
    """Pre-#11001 fall-through opened My Company when the client workspace was missing."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    orphan = f"club-{MEMBER_ID}-99999"
    resp = client.get(f"/sso/enter/?token={_token(target_client_ref=orphan)}")
    with pytest.raises(AssertionError):
        assert resp.status_code == 302 and "My Company" in client.get(
            "/dashboard").get_data(as_text=True)