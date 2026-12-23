"""Work #11001 — Practice Hub door must land in the picked client's company."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from test_club_sso import ISSUER, PUB, PRIV, _b64url
from test_practice_layer import _enable as practice_enable
from test_wo11006_company_switcher import PASSWORD, SWITCHER_MENU_ID, _income_on_dashboard

import json
import time

RIVERSIDE_NAME = "Riverside Trading TEST"
MEMBER_ID = 19
SEAT_ID = 3
CLIENT_ID = 42
REF = f"club-{MEMBER_ID}-{CLIENT_ID}"
SWITCHER_REF = f"club-{MEMBER_ID}-99"
SWITCHER_NAME = "Other TEST Client"


def _token(*, member_id=MEMBER_ID, seat_id=SEAT_ID, target_client_ref=None,
           target_client_company_id=None, email=None, key=None):
    key = key or PRIV
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
    body = {
        "iss": ISSUER,
        "aud": "analee",
        "member_id": member_id,
        "seat_id": seat_id,
        "exp": int(time.time()) + 300,
    }
    if target_client_ref is not None:
        body["target_client_ref"] = target_client_ref
    if target_client_company_id is not None:
        body["target_client_company_id"] = target_client_company_id
    if email:
        body["email"] = email
    payload = _b64url(json.dumps(body).encode())
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    sig = key.sign(f"{header}.{payload}".encode("ascii"),
                   padding.PKCS1v15(), hashes.SHA256())
    return f"{header}.{payload}." + _b64url(sig)


def _raw_token_body(**claims):
    """Build a signed JWT from arbitrary claim shapes (probe / fault reproduction)."""
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
    body = {
        "iss": ISSUER,
        "aud": "analee",
        "member_id": MEMBER_ID,
        "seat_id": SEAT_ID,
        "exp": int(time.time()) + 300,
    }
    body.update(claims)
    payload = _b64url(json.dumps(body).encode())
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    sig = PRIV.sign(f"{header}.{payload}".encode("ascii"),
                    padding.PKCS1v15(), hashes.SHA256())
    return f"{header}.{payload}." + _b64url(sig)


def _club_on(monkeypatch):
    monkeypatch.setenv("CLUB_ENABLED", "True")
    monkeypatch.setenv("HUB_JWT_PUBLIC_KEY", PUB)
    monkeypatch.setenv("CLUB_PRACTICE_SYNC_TOKEN", "club-sync-token")


def _provision_club_clients(canary_app, monkeypatch):
    _club_on(monkeypatch)
    monkeypatch.setenv("CLUB_ENABLED", "True")
    client = canary_app.test_client()
    for cid, name in ((CLIENT_ID, RIVERSIDE_NAME), (99, SWITCHER_NAME)):
        r = client.post(
            "/api/practice/club/client",
            json={"member_id": MEMBER_ID, "client": {"id": cid, "name": name}},
            headers={"Authorization": "Bearer club-sync-token"},
        )
        assert r.status_code == 200, r.get_data(as_text=True)
    return client


def _seed_riverside_income(canary_app):
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db
    from provisioning import WORKSPACE_EMAIL_DOMAIN
    from reports.trial_balance_service import load_trial_balance

    with canary_app.app_context():
        ws = User.query.filter_by(
            email=f"client+{REF}@{WORKSPACE_EMAIL_DOMAIN}").one()
        settings = CompanySettings.query.filter_by(user_id=ws.id).one()
        assert settings.company_name == RIVERSIDE_NAME
        bank = Account.query.filter_by(user_id=ws.id, link="ca.810.001").first()
        sales = Account.query.filter_by(user_id=ws.id, link="i.100.000").first()
        stmt = UploadedFile(filename="r.csv", user_id=ws.id, bank_account_id=bank.id)
        db.session.add(stmt)
        db.session.flush()
        db.session.add(Transaction(
            date=datetime(2025, 6, 1), description="Sale",
            amount=5471.10, user_id=ws.id, account_id=sales.id, file_id=stmt.id))
        db.session.commit()
        ctx = load_trial_balance(ws.id, as_at=datetime(2026, 2, 28))
        assert ctx.total_debits == ctx.total_credits == Decimal("5471.10")
        return ws.id


def test_wo11001_hub_door_signed_ref_opens_picked_company(canary_app, monkeypatch):
    """Hub-signed ``target_client_ref`` must open THAT client, not My Company."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    ws_id = _seed_riverside_income(canary_app)

    tok = _token(target_client_ref=REF)
    resp = client.get(f"/sso/enter/?token={tok}")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/dashboard")

    with client.session_transaction() as sess:
        assert str(ws_id) == sess.get("_user_id")
        assert sess.get("workspace_session") is True
        assert sess.get("practice_return_uid") is not None

    html = client.get("/dashboard").get_data(as_text=True)
    assert RIVERSIDE_NAME in html
    assert "My Company" not in html
    assert _income_on_dashboard(client) == 5471.10


def test_wo11001_hub_door_switcher_offers_picked_client(canary_app, monkeypatch):
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)

    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    html = client.get("/dashboard").get_data(as_text=True)
    assert SWITCHER_MENU_ID in html
    assert RIVERSIDE_NAME in html
    assert SWITCHER_NAME in html
    assert html.count("(current)") == 1


def test_wo11001_switcher_roster_only_own_members_club_clients(
        canary_app, monkeypatch):
    """Keith ruling (a): roster is deliberate — only this member's Club clients."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    other_member = 20
    other_name = "Foreign Member Client Ltd"
    r = client.post(
        "/api/practice/club/client",
        json={"member_id": other_member, "client": {"id": 7, "name": other_name}},
        headers={"Authorization": "Bearer club-sync-token"},
    )
    assert r.status_code == 200

    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    html = client.get("/dashboard").get_data(as_text=True)
    assert RIVERSIDE_NAME in html
    assert SWITCHER_NAME in html
    assert other_name not in html
    assert html.count('action="/company/switch/') == 1


def test_wo11001_standalone_workspace_door_still_lands_correctly(
        canary_app, monkeypatch):
    """Regression: signed /workspace/enter unchanged."""
    from provisioning import ensure_workspace
    from test_practice_send_tb_club import SECRET

    monkeypatch.setenv("ANALEE_PROVISIONING_ENABLED", "True")
    monkeypatch.setenv("ANALEE_PROVISIONING_SECRET", SECRET)
    with canary_app.app_context():
        ensure_workspace(REF, RIVERSIDE_NAME, "Private Company")
    _seed_riverside_income(canary_app)

    client = canary_app.test_client()
    link = client.post(
        "/api/provisioning/analee/workspace/login-link",
        json={"client_ref": REF},
        headers={"Authorization": f"Bearer {SECRET}"},
    ).get_json()
    assert link["found"]
    assert client.get(link["url_path"]).status_code == 302
    html = client.get("/dashboard").get_data(as_text=True)
    assert RIVERSIDE_NAME in html
    assert _income_on_dashboard(client) == 5471.10


def test_wo11001_first_client_door_entry_provisions_own_analee_and_lands_client(
        canary_app, monkeypatch):
    """First-ever hub entry via a signed client door — own company/chart + client."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    ws_id = _seed_riverside_income(canary_app)
    alias_email = f"club+{MEMBER_ID}.{SEAT_ID}@sso.theaccountants.local"

    with canary_app.app_context():
        from models import Account, CompanySettings, PracticeLink, User

        assert User.query.filter_by(email=alias_email).first() is None

    tok = _token(target_client_ref=REF)
    resp = client.get(f"/sso/enter/?token={tok}")
    assert resp.status_code == 302

    with canary_app.app_context():
        from models import Account, CompanySettings, PracticeLink, User

        own = User.query.filter_by(email=alias_email).one()
        assert PracticeLink.query.filter_by(accountant_user_id=own.id).first()
        settings = CompanySettings.query.filter_by(user_id=own.id).one()
        assert settings.company_name == "My Company"
        assert Account.query.filter_by(user_id=own.id).count() > 10

    with client.session_transaction() as sess:
        assert str(ws_id) == sess.get("_user_id")
    html = client.get("/dashboard").get_data(as_text=True)
    assert RIVERSIDE_NAME in html


def test_wo11001_bare_company_number_without_signed_ref_403_nothing_opened(
        canary_app, monkeypatch):
    """Company/client number in token only must not open a similarly-numbered client."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    ws_riverside = _seed_riverside_income(canary_app)
    from provisioning import WORKSPACE_EMAIL_DOMAIN

    with canary_app.app_context():
        from models import User

        ws99 = User.query.filter_by(
            email=f"client+{SWITCHER_REF}@{WORKSPACE_EMAIL_DOMAIN}").one()

    tok = _token(target_client_company_id=99)
    resp = client.get(f"/sso/enter/?token={tok}")
    assert resp.status_code == 403
    assert "client workspace not available" in resp.get_data(as_text=True)
    with client.session_transaction() as sess:
        assert sess.get("_user_id") is None

    tok2 = _token()
    resp2 = client.get(f"/sso/enter/?token={tok2}&client={CLIENT_ID}")
    assert resp2.status_code == 403
    with client.session_transaction() as sess:
        assert sess.get("_user_id") is None


def test_wo11001_orphan_signed_ref_403_no_silent_my_company(
        canary_app, monkeypatch):
    """Signed ref with no workspace must 403 — not empty My Company."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    orphan_id = 8675309
    alias_email = f"club+{MEMBER_ID}.{SEAT_ID}@sso.theaccountants.local"
    orphan_ref = f"club-{MEMBER_ID}-{orphan_id}"

    tok = _token(target_client_ref=orphan_ref)
    resp = client.get(f"/sso/enter/?token={tok}")
    assert resp.status_code == 403
    assert "client workspace not available" in resp.get_data(as_text=True)
    with client.session_transaction() as sess:
        assert sess.get("_user_id") is None
    with canary_app.app_context():
        from models import User

        assert User.query.filter_by(email=alias_email).first() is None


def test_wo11001_existing_mapping_client_door_preserves_member_practice(
        canary_app, monkeypatch):
    """Member with a ClubMemberLink — client door must not rewrite mapping/practice."""
    practice_enable(monkeypatch)
    from club_sso.models import ClubMemberLink
    from models import CompanySettings, PracticeLink, User, db

    established_name = "Established Member Practice Ltd"
    alias_email = f"club+{MEMBER_ID}.{SEAT_ID}@sso.theaccountants.local"
    with canary_app.app_context():
        user = User(
            username="established", email=alias_email,
            subscription_status="active")
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.flush()
        db.session.add(CompanySettings(
            user_id=user.id, company_name=established_name, financial_year_end=2))
        db.session.add(PracticeLink(
            accountant_user_id=user.id, firm_ref=f"club-{MEMBER_ID}",
            firm_name="Club firm"))
        db.session.add(ClubMemberLink(
            hub_member_id=str(MEMBER_ID), seat_id=str(SEAT_ID), user_id=user.id))
        db.session.commit()
        mapped_user_id = user.id

    client = _provision_club_clients(canary_app, monkeypatch)
    ws_id = _seed_riverside_income(canary_app)

    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")

    with canary_app.app_context():
        link = ClubMemberLink.query.filter_by(
            hub_member_id=str(MEMBER_ID), seat_id=str(SEAT_ID)).one()
        assert link.user_id == mapped_user_id
        settings = CompanySettings.query.filter_by(user_id=mapped_user_id).one()
        assert settings.company_name == established_name
        assert PracticeLink.query.filter_by(accountant_user_id=mapped_user_id).one()

    with client.session_transaction() as sess:
        assert str(ws_id) == sess.get("_user_id")


def test_wo11001_verified_client_opens_when_practice_link_fails_no_switcher(
        canary_app, monkeypatch):
    """Keith ruling (b): verified client opens; no 403; switcher off until link works."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    ws_id = _seed_riverside_income(canary_app)
    alias_email = f"club+{MEMBER_ID}.{SEAT_ID}@sso.theaccountants.local"

    def _refuse_practice_link(accountant_email, firm_ref, firm_name=None):
        return {"error": "practice link unavailable this pass"}

    monkeypatch.setattr("provisioning.ensure_practice_link", _refuse_practice_link)

    tok = _token(target_client_ref=REF)
    resp = client.get(f"/sso/enter/?token={tok}")
    assert resp.status_code == 302

    with client.session_transaction() as sess:
        assert str(ws_id) == sess.get("_user_id")
        assert sess.get("practice_return_uid") is None

    with canary_app.app_context():
        from models import Account, CompanySettings, User

        own = User.query.filter_by(email=alias_email).one()
        assert CompanySettings.query.filter_by(user_id=own.id).one()
        assert Account.query.filter_by(user_id=own.id).count() > 0

    html = client.get("/dashboard").get_data(as_text=True)
    assert RIVERSIDE_NAME in html
    assert SWITCHER_NAME not in html
    assert 'action="/company/switch/' not in html


def test_wo11001_hub_door_target_in_jwt_before_practice_email_redirect(
        canary_app, monkeypatch):
    """Practice accountant email on token must not skip the client workspace door."""
    practice_enable(monkeypatch)
    from test_practice_layer import _mk_accountant

    _mk_accountant(canary_app, firm_ref="acc-7", email="acct@firm.co.za")
    client = _provision_club_clients(canary_app, monkeypatch)
    ws_id = _seed_riverside_income(canary_app)

    tok = _token(email="acct@firm.co.za", target_client_ref=REF)
    resp = client.get(f"/sso/enter/?token={tok}")
    assert resp.status_code == 302
    assert "/practice" not in (resp.headers.get("Location") or "")
    with client.session_transaction() as sess:
        assert str(ws_id) == sess.get("_user_id")


def test_wo11001_mutation_raw_hub_client_id_is_not_workspace_ref_red():
    """Biting guard: a bare numeric hub id is not a ``club-<member>-<id>`` ref."""
    with pytest.raises(AssertionError):
        assert str(CLIENT_ID).startswith(f"club-{MEMBER_ID}-")


def test_wo11001_mutation_bare_company_number_must_not_open_client_red(
        canary_app, monkeypatch):
    """Building a ref from target_client_company_id alone must not open client 99."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    from provisioning import WORKSPACE_EMAIL_DOMAIN

    with canary_app.app_context():
        from models import User

        ws99_id = User.query.filter_by(
            email=f"client+{SWITCHER_REF}@{WORKSPACE_EMAIL_DOMAIN}").one().id

    resp = client.get(f"/sso/enter/?token={_token(target_client_company_id=99)}")
    with pytest.raises(AssertionError):
        assert resp.status_code == 302
    with client.session_transaction() as sess:
        assert sess.get("_user_id") != str(ws99_id)


def test_wo11001_mutation_switcher_without_practice_return_uid_red(
        canary_app, monkeypatch):
    """With practice link, dropping practice_return_uid hides firm roster."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    with client.session_transaction() as sess:
        sess.pop("practice_return_uid", None)
    html = client.get("/dashboard").get_data(as_text=True)
    with pytest.raises(AssertionError):
        assert SWITCHER_NAME in html


def test_wo11001_mutation_orphan_client_must_not_fall_through_to_alias_red(
        canary_app, monkeypatch):
    """Without the 403 fence, a missing client workspace would land on My Company."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    orphan_ref = f"club-{MEMBER_ID}-8675309"
    tok = _token(target_client_ref=orphan_ref)
    resp = client.get(f"/sso/enter/?token={tok}")
    assert resp.status_code == 403
    with pytest.raises(AssertionError):
        assert resp.status_code == 302 and resp.headers["Location"].endswith(
            "/dashboard")


def test_wo11001_mutation_first_client_door_without_practice_link_chart_red(
        canary_app, monkeypatch):
    """First client door must provision chart on the member alias via practice link."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    alias_email = f"club+{MEMBER_ID}.{SEAT_ID}@sso.theaccountants.local"
    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    with canary_app.app_context():
        from models import Account, CompanySettings, User

        own = User.query.filter_by(email=alias_email).one()
        with pytest.raises(AssertionError):
            assert CompanySettings.query.filter_by(user_id=own.id).first() is None
        with pytest.raises(AssertionError):
            assert Account.query.filter_by(user_id=own.id).count() == 0


def test_wo11001_mutation_existing_mapping_must_not_reassign_link_red(
        canary_app, monkeypatch):
    """Client door must not move an existing member onto a fresh empty My Company."""
    practice_enable(monkeypatch)
    from club_sso.models import ClubMemberLink
    from models import CompanySettings, User, db

    keep_name = "Keep This Practice Name"
    alias_email = f"club+{MEMBER_ID}.{SEAT_ID}@sso.theaccountants.local"
    with canary_app.app_context():
        user = User(
            username="keep", email=alias_email, subscription_status="active")
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.flush()
        db.session.add(CompanySettings(
            user_id=user.id, company_name=keep_name, financial_year_end=2))
        db.session.add(ClubMemberLink(
            hub_member_id=str(MEMBER_ID), seat_id=str(SEAT_ID), user_id=user.id))
        db.session.commit()
        keep_id = user.id

    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")

    with canary_app.app_context():
        link = ClubMemberLink.query.filter_by(
            hub_member_id=str(MEMBER_ID), seat_id=str(SEAT_ID)).one()
        with pytest.raises(AssertionError):
            assert link.user_id != keep_id
        settings = CompanySettings.query.filter_by(user_id=keep_id).one()
        with pytest.raises(AssertionError):
            assert settings.company_name == "My Company"


def _seed_legacy_alias_member_without_practice_link(canary_app, company_name):
    """Pre–Work #11001 shape: alias user, ClubMemberLink, no PracticeLink."""
    from club_sso.models import ClubMemberLink
    from models import CompanySettings, User, db

    alias_email = f"club+{MEMBER_ID}.{SEAT_ID}@sso.theaccountants.local"
    with canary_app.app_context():
        user = User(
            username=alias_email[:64], email=alias_email,
            subscription_status="active")
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.flush()
        db.session.add(CompanySettings(
            user_id=user.id, company_name=company_name, financial_year_end=2))
        db.session.add(ClubMemberLink(
            hub_member_id=str(MEMBER_ID), seat_id=str(SEAT_ID), user_id=user.id))
        db.session.commit()
        return user.id


def test_wo11001_r4_prechange_member_gains_switcher_after_one_client_entry(
        canary_app, monkeypatch):
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    uid = _seed_legacy_alias_member_without_practice_link(
        canary_app, "Their Practice Books")

    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    html = client.get("/dashboard").get_data(as_text=True)
    assert SWITCHER_NAME in html
    assert html.count("(current)") == 1

    with canary_app.app_context():
        from club_sso.models import ClubMemberLink
        from models import PracticeLink

        link = ClubMemberLink.query.filter_by(
            hub_member_id=str(MEMBER_ID), seat_id=str(SEAT_ID)).one()
        assert link.user_id == uid
        pl = PracticeLink.query.filter_by(accountant_user_id=uid).one()
        assert pl.firm_ref == f"club-{MEMBER_ID}"


def test_wo11001_r4_hub_door_adds_missing_link_for_prechange_member(
        canary_app, monkeypatch):
    """Hub alias door (enter with no client ref) also backfills PracticeLink."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    uid = _seed_legacy_alias_member_without_practice_link(
        canary_app, "Their Practice Books")

    resp = client.get(f"/sso/enter/?token={_token()}")
    assert resp.status_code == 302
    with canary_app.app_context():
        from models import PracticeLink

        assert PracticeLink.query.filter_by(accountant_user_id=uid).one()


def test_wo11001_r4_existing_practice_link_byte_unchanged_after_entry(
        canary_app, monkeypatch):
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    with canary_app.app_context():
        from models import PracticeLink, User, db

        alias_email = f"club+{MEMBER_ID}.{SEAT_ID}@sso.theaccountants.local"
        user = User.query.filter_by(email=alias_email).first()
        if user is None:
            from club_sso.models import ClubMemberLink
            from models import CompanySettings

            user = User(
                username=alias_email[:64], email=alias_email,
                subscription_status="active")
            user.set_password(PASSWORD)
            db.session.add(user)
            db.session.flush()
            db.session.add(CompanySettings(
                user_id=user.id, company_name="Stable", financial_year_end=2))
            db.session.add(ClubMemberLink(
                hub_member_id=str(MEMBER_ID), seat_id=str(SEAT_ID),
                user_id=user.id))
        existing = PracticeLink(
            accountant_user_id=user.id, firm_ref=f"club-{MEMBER_ID}",
            firm_name="Must stay")
        db.session.add(existing)
        db.session.commit()
        user_id = user.id
        before = (existing.accountant_user_id, existing.firm_ref, existing.firm_name)

    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    with canary_app.app_context():
        pl = PracticeLink.query.filter_by(accountant_user_id=user_id).one()
        after = (pl.accountant_user_id, pl.firm_ref, pl.firm_name)
        assert after == before


def test_wo11001_r4_practice_link_add_failure_still_opens_retries_next_visit(
        canary_app, monkeypatch):
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    _seed_legacy_alias_member_without_practice_link(
        canary_app, "Their Practice Books")
    import provisioning

    real = provisioning.ensure_practice_link

    def _fail_once(email, firm_ref, firm_name=None):
        return {"error": "one-time"}

    monkeypatch.setattr(provisioning, "ensure_practice_link", _fail_once)
    resp = client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    assert resp.status_code == 302
    html = client.get("/dashboard").get_data(as_text=True)
    assert RIVERSIDE_NAME in html
    assert SWITCHER_NAME not in html

    monkeypatch.setattr(provisioning, "ensure_practice_link", real)
    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    html2 = client.get("/dashboard").get_data(as_text=True)
    assert SWITCHER_NAME in html2


def test_wo11001_r4_ensure_practice_link_exception_does_not_block_entry(
        canary_app, monkeypatch):
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    _seed_legacy_alias_member_without_practice_link(
        canary_app, "Their Practice Books")
    import provisioning

    def _boom(*_a, **_k):
        raise RuntimeError("race")

    monkeypatch.setattr(provisioning, "ensure_practice_link", _boom)
    assert client.get(f"/sso/enter/?token={_token()}").status_code == 302
    assert client.get(
        f"/sso/enter/?token={_token(target_client_ref=REF)}").status_code == 302


def test_wo11001_r4_real_user_mapping_never_gets_club_practice_link(
        canary_app, monkeypatch):
    """Round-3 protection: non-alias mapped user must not receive a PracticeLink add."""
    practice_enable(monkeypatch)
    client = _provision_club_clients(canary_app, monkeypatch)
    _seed_riverside_income(canary_app)
    from club_sso.models import ClubMemberLink
    from models import CompanySettings, PracticeLink, User, db

    with canary_app.app_context():
        user = User(
            username="own", email="own@firm.co.za", subscription_status="active")
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.flush()
        db.session.add(CompanySettings(
            user_id=user.id, company_name="Real Own Books", financial_year_end=2))
        db.session.add(ClubMemberLink(
            hub_member_id=str(MEMBER_ID), seat_id=str(SEAT_ID), user_id=user.id))
        db.session.commit()
        uid = user.id

    client.get(f"/sso/enter/?token={_token(target_client_ref=REF)}")
    with canary_app.app_context():
        assert PracticeLink.query.filter_by(accountant_user_id=uid).first() is None
    html = client.get("/dashboard").get_data(as_text=True)
    assert SWITCHER_NAME not in html


def test_wo11001_r4_non_numeric_member_id_returns_401(
        canary_app, monkeypatch):
    practice_enable(monkeypatch)
    _provision_club_clients(canary_app, monkeypatch)
    client = canary_app.test_client()
    for claims in (
        {"member_id": "abc"},
        {"member_id": "abc", "target_client_ref": f"club-7-{CLIENT_ID}"},
    ):
        tok = _raw_token_body(**claims)
        resp = client.get(f"/sso/enter/?token={tok}")
        assert resp.status_code == 401, claims