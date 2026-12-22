"""Cross-product Analee provisioning (dark, Slice 5b — Festus 2026-07-13).

THE ACCOUNTANTS and Analee are priced together: buying THE ACCOUNTANTS as a
standalone grants **full** Analee access (policy D-F). Analee learns "this
person is an Accountants subscriber" via a **server-to-server** provisioning
call from THE ACCOUNTANTS that activates (or deactivates) the matching Analee
user **by email** — and, for a first-time buyer with no Analee account yet,
**creates** one (G10 / B-A1) so the bundle promise holds from day one.

Ships **DARK** + **fail-closed**:
- ``ANALEE_PROVISIONING_ENABLED`` (default off) gates the endpoint entirely →
  404 while off, so the surface does not exist until Festus turns it on.
- ``ANALEE_PROVISIONING_SECRET`` must be set; a missing secret → 503; a
  wrong/absent bearer token → 401. Compared in constant time.

Reversible: ``entitled=false`` deactivates. **No schema change** — it reuses the
existing ``subscription_status`` (active/inactive), i.e. the same
``is_active`` gate Analee already uses. ``is_deleted`` is never touched.

IDENTITY = **email** (the natural cross-product key). *Flagged for Festus:*
confirm email-matching, or switch to an explicit account-link, before enabling.

CLIENT WORKSPACES (scoped re-open, Festus 2026-07-15 — "a companion of the
accountants"): THE ACCOUNTANTS orchestrates one Analee workspace **per firm
client** so bank statements can be analysed per client and the trial balance
flows back to the right client. Same seam, same flags, same fail-closed bearer:

- ``POST /api/provisioning/analee/workspace`` — idempotently create (or fetch)
  a client workspace: a dedicated Analee ``User`` under a deterministic alias
  email (``client+<ref>@ws.theaccountants.local``) with a random password no
  one ever learns, plus ``CompanySettings`` named after the client and the
  entity-correct chart of accounts via the frozen chart service (called, never
  changed). **No schema change** — the one-company-per-user model is reused
  as one-workspace-per-client.
- ``POST /api/provisioning/analee/workspace/login-link`` — mint a short-TTL
  (default 90 s) signed login path for a workspace, so the accountant clicks
  straight into the client's Analee. Signed with ``itsdangerous`` off the same
  ``ANALEE_PROVISIONING_SECRET`` (purpose-salted); refuses to mint for any
  non-workspace account, so it can never become an account-takeover vector.
- ``GET /workspace/enter?token=…`` — the browser lands here; the token is
  verified (TTL-bounded, not single-use — the window is seconds and only
  workspace aliases are eligible) and the accountant is logged into the
  client workspace.

CLUB PRACTICE (Phase C, 2026-07): the hub pushes a ``PracticeClient`` profile
to ``POST /api/practice/club/client`` (bearer ``CLUB_PRACTICE_SYNC_TOKEN``,
gated by ``CLUB_ENABLED``). Workspaces use deterministic refs
``club-<member_id>-<practice_client_id>`` so roster **Open** chips can deep-link
via SSO ``target_client_ref``.
"""
import hmac
import logging
import os

from config import env_flag
import re
import secrets

from flask import Blueprint, current_app, flash, jsonify, redirect, request, session, url_for

logger = logging.getLogger(__name__)

provisioning = Blueprint("provisioning", __name__)


def enabled():
    """True when the provisioning endpoint is switched on for this environment."""
    return env_flag("ANALEE_PROVISIONING_ENABLED")


def _secret():
    return os.environ.get("ANALEE_PROVISIONING_SECRET", "") or ""


def _bearer_ok(header_value):
    """Constant-time check of an ``Authorization: Bearer <secret>`` header."""
    secret = _secret()
    if not secret:
        return None  # signals "not configured" → 503
    prefix = "Bearer "
    token = header_value[len(prefix):] if (header_value or "").startswith(prefix) else ""
    return hmac.compare_digest(token, secret)


def _club_enabled():
    return (os.environ.get("CLUB_ENABLED", "") or "").strip().lower() in (
        "1", "true", "yes")


def _club_sync_secret():
    return (os.environ.get("CLUB_PRACTICE_SYNC_TOKEN", "") or "").strip()


def _club_sync_bearer_ok(header_value):
    secret = _club_sync_secret()
    if not secret:
        return None
    prefix = "Bearer "
    token = header_value[len(prefix):] if (header_value or "").startswith(prefix) else ""
    return hmac.compare_digest(token, secret)


# Hub ``PracticeClient.entity_type`` → Analee Entity.name (frozen chart).
_HUB_ENTITY_MAP = {
    "company": "Private Company",
    "cc": "Close Corporation",
    "soleprop": "Sole Proprietor",
    "individual": "Sole Proprietor",
    "trust": None,
}


def club_practice_client_ref(member_id, practice_client_id):
    """Stable idempotency key for a hub ``PracticeClient`` (Phase C)."""
    return f"club-{int(member_id)}-{int(practice_client_id)}"


def club_practice_firm_ref(member_id):
    """Prefix for listing every workspace owned by one Club member."""
    return f"club-{int(member_id)}"


def _create_entitled_user(email):
    """Create a first-time buyer's own Analee account (G10 / B-A1).

    The "buy THE ACCOUNTANTS → get Analee" promise must be real for someone who
    has NEVER used Analee: when the provisioning call names an email with no
    matching account, we create it — active, with a random password nobody
    learns (the buyer signs in with their real email via Analee's normal
    login / password-reset), plus a default company + chart so the account is
    usable on first login. The chart comes from the FROZEN chart service —
    called, never changed (same pattern as ``ensure_workspace`` and club_sso).

    Returns the new ``User`` (committed), or ``None`` if creation was refused
    (e.g. a workspace-alias email, which only ``ensure_workspace`` may mint).
    """
    from models import db, User, CompanySettings

    if _is_workspace_email(email):
        # Real buyers never use the workspace alias domain; those identities are
        # owned exclusively by ensure_workspace. Refuse to mint one here.
        return None
    user = User(username=email[:64], email=email, subscription_status="active")
    user.set_password(secrets.token_urlsafe(32))  # random, never shared
    db.session.add(user)
    db.session.flush()  # assign user.id
    settings = CompanySettings(
        user_id=user.id,
        company_name="My Company",  # editable in-app on first login
        financial_year_end=2,       # SA default (Feb year-end); editable in-app
    )
    db.session.add(settings)
    db.session.flush()
    try:
        # Default chart via the FROZEN service — called, never modified.
        User.create_default_accounts(user.id)
    except Exception:  # noqa: BLE001 — a chart hiccup must not lose the account
        logger.exception("provisioning: default chart failed for new user %s "
                         "(account kept; chart heals on first use)", user.id)
    db.session.commit()
    logger.info("provisioning: created Analee account for new buyer (user %s)", user.id)
    return user


def provision_by_email(email, entitled):
    """Activate/deactivate — and now auto-CREATE (G10) — the Analee user for
    ``email``.

    Returns a small result dict. Reuses ``subscription_status`` (no migration);
    leaves ``is_deleted`` untouched.

    - Match found → set active/inactive as before.
    - No match + ``entitled`` → **create** the buyer's account (B-A1) so the
      bundle promise holds for a first-time buyer. ``created=True`` in the result.
    - No match + not entitled → nothing to revoke; ``found=False`` (unchanged).
    """
    from models import db, User

    user = User.query.filter(db.func.lower(User.email) == (email or "").strip().lower()).first()
    if user is None:
        if not entitled:
            # Deactivation for someone who never had an account — nothing to do.
            logger.info("provisioning: no Analee user for email (entitled=False)")
            return {"found": False, "entitled": False}
        created = _create_entitled_user((email or "").strip())
        if created is None:
            return {"found": False, "created": False, "entitled": True}
        return {"found": False, "created": True, "entitled": True,
                "subscription_status": created.subscription_status}
    user.subscription_status = "active" if entitled else "inactive"
    db.session.commit()
    logger.info("provisioning: user %s set subscription_status=%s",
                user.id, user.subscription_status)
    return {"found": True, "entitled": bool(entitled),
            "subscription_status": user.subscription_status}


@provisioning.route("/api/provisioning/analee", methods=["POST"])
def provision_analee():
    """S2S entry point for THE ACCOUNTANTS to grant/revoke Analee access."""
    if not enabled():
        # Dark: the surface does not exist until explicitly enabled.
        return jsonify({"error": "not found"}), 404
    ok = _bearer_ok(request.headers.get("Authorization", ""))
    if ok is None:
        return jsonify({"error": "provisioning not configured"}), 503
    if not ok:
        return jsonify({"error": "unauthorized"}), 401
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip()
    if not email:
        return jsonify({"error": "email is required"}), 400
    entitled = bool(data.get("entitled", True))
    result = provision_by_email(email, entitled)
    return jsonify(result), 200


# --------------------------------------------------------------------------
# Client workspaces (scoped re-open, Festus 2026-07-15)
# --------------------------------------------------------------------------

WORKSPACE_EMAIL_DOMAIN = "ws.theaccountants.local"
_WORKSPACE_LOGIN_SALT = "analee-workspace-login-v1"
DEFAULT_LINK_TTL_SECONDS = 90


def _link_ttl():
    try:
        return int(os.environ.get("ANALEE_WORKSPACE_LINK_TTL",
                                  DEFAULT_LINK_TTL_SECONDS))
    except (TypeError, ValueError):
        return DEFAULT_LINK_TTL_SECONDS


def workspace_email(client_ref):
    """Deterministic alias email for a firm client — the idempotency key.

    ``client_ref`` is THE ACCOUNTANTS' stable identifier for the client (it
    owns the mapping). Sanitised to a safe local-part; empty/oversized refs
    are rejected so a malformed caller can't mint junk identities."""
    safe = re.sub(r"[^a-z0-9]+", "-", (client_ref or "").strip().lower()).strip("-")
    if not safe or len(safe) > 60:
        return None
    return f"client+{safe}@{WORKSPACE_EMAIL_DOMAIN}"


def _is_workspace_email(email):
    return (email or "").lower().endswith("@" + WORKSPACE_EMAIL_DOMAIN)


def _upsert_client_number(workspace_user_id, client_number):
    """P2: keep the visible ACC-number in step (display metadata only)."""
    from models import db, PracticeClientMeta

    number = (client_number or "").strip()[:16]
    if not number:
        return
    meta = PracticeClientMeta.query.filter_by(
        workspace_user_id=workspace_user_id).first()
    if meta is None:
        db.session.add(PracticeClientMeta(
            workspace_user_id=workspace_user_id, client_number=number))
    elif meta.client_number != number:
        meta.client_number = number


def ensure_workspace(client_ref, client_name, entity_name=None,
                     client_number=None):
    """Idempotently create (or fetch) the Analee workspace for a firm client.

    Creates a dedicated ``User`` (random password nobody learns — the only way
    in is the signed login link), ``CompanySettings`` carrying the client's
    real name, and the entity-correct chart via the frozen chart service
    (called, never modified). Re-ensuring an existing workspace refreshes the
    company name (and the visible ACC-number, P2) and reactivates it if it had
    been revoked.
    """
    from models import db, Entity, User, CompanySettings

    email = workspace_email(client_ref)
    if email is None:
        return {"error": "client_ref is required (letters/digits)"}

    user = User.query.filter(
        db.func.lower(User.email) == email).first()
    if user is not None:
        # Idempotent re-ensure: reactivate + keep the client name in step.
        user.subscription_status = "active"
        settings = CompanySettings.query.filter_by(user_id=user.id).first()
        if settings is None:
            settings = CompanySettings(
                user_id=user.id,
                company_name=(client_name or "").strip() or "Client Workspace",
                financial_year_end=2,
            )
            db.session.add(settings)
        elif client_name and settings.company_name != client_name:
            settings.company_name = client_name
        _upsert_client_number(user.id, client_number)
        db.session.commit()
        return {"created": False, "workspace_user_id": user.id, "email": email,
                "company": settings.company_name if settings else None}

    user = User(username=email[:64], email=email, subscription_status="active")
    user.set_password(secrets.token_urlsafe(32))  # random, never shared
    db.session.add(user)
    db.session.flush()  # assign user.id

    settings = CompanySettings(
        user_id=user.id,
        company_name=(client_name or "").strip() or "Client Workspace",
        financial_year_end=2,  # SA default (Feb year-end); editable in-app
    )
    db.session.add(settings)
    db.session.flush()

    chart_provisioned = True
    entity_used = None
    try:
        # Chart via the FROZEN service — called, never changed (same pattern
        # as club_sso JIT provisioning). Unknown entity names fall back to the
        # service default (Private Company) rather than failing the ensure.
        from services.chart_of_accounts import set_entity_for_user
        entity = None
        if entity_name:
            entity = Entity.query.filter(
                db.func.lower(Entity.name) == entity_name.strip().lower()).first()
        if entity is not None:
            set_entity_for_user(user.id, entity.id)
            entity_used = entity.name
        else:
            User.create_default_accounts(user.id)
            entity_used = "Private Company"
    except Exception:  # noqa: BLE001 — a chart hiccup must not lose the workspace
        chart_provisioned = False
        logger.exception("workspace provisioning: chart failed for user %s "
                         "(workspace kept; re-ensure heals)", user.id)
    _upsert_client_number(user.id, client_number)
    db.session.commit()
    logger.info("workspace provisioning: created workspace user %s (%s)",
                user.id, email)
    return {"created": True, "workspace_user_id": user.id, "email": email,
            "company": settings.company_name, "entity": entity_used,
            "chart_provisioned": chart_provisioned}


def _login_serializer():
    from itsdangerous import URLSafeTimedSerializer
    return URLSafeTimedSerializer(_secret(), salt=_WORKSPACE_LOGIN_SALT)


@provisioning.route("/api/provisioning/analee/workspace", methods=["POST"])
def workspace_ensure():
    """S2S: THE ACCOUNTANTS ensures a client workspace exists."""
    if not enabled():
        return jsonify({"error": "not found"}), 404
    ok = _bearer_ok(request.headers.get("Authorization", ""))
    if ok is None:
        return jsonify({"error": "provisioning not configured"}), 503
    if not ok:
        return jsonify({"error": "unauthorized"}), 401
    data = request.get_json(silent=True) or {}
    result = ensure_workspace(
        data.get("client_ref"), data.get("client_name"),
        data.get("entity_name"), data.get("client_number"))
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result), 200


@provisioning.route("/api/practice/club/client", methods=["POST"])
def club_practice_client():
    """S2S: Club hub Phase C — ensure a per-client workspace from the roster."""
    if not _club_enabled():
        return jsonify({"error": "not found"}), 404
    ok = _club_sync_bearer_ok(request.headers.get("Authorization", ""))
    if ok is None:
        return jsonify({"error": "club practice sync not configured"}), 503
    if not ok:
        return jsonify({"error": "unauthorized"}), 401
    data = request.get_json(silent=True) or {}
    member_id = data.get("member_id")
    client = data.get("client") or {}
    client_id = client.get("id")
    if member_id is None or client_id is None:
        return jsonify({"error": "member_id and client.id are required"}), 400
    ref = club_practice_client_ref(member_id, client_id)
    entity_key = (client.get("entity_type") or "").strip().lower()
    entity_name = _HUB_ENTITY_MAP.get(entity_key, "Private Company")
    if entity_key == "trust":
        entity_name = None
    result = ensure_workspace(
        ref,
        client.get("name"),
        entity_name,
        client.get("client_number") or client.get("practice_number"),
    )
    if "error" in result:
        return jsonify(result), 400
    return jsonify({"external_ref": ref, **result}), 200


@provisioning.route("/api/provisioning/analee/workspace/login-link",
                    methods=["POST"])
def workspace_login_link():
    """S2S: mint a short-TTL signed login path into a client workspace.

    Only workspace-alias accounts are eligible — a regular user's email is
    refused outright, so this can never authenticate as a human account."""
    if not enabled():
        return jsonify({"error": "not found"}), 404
    ok = _bearer_ok(request.headers.get("Authorization", ""))
    if ok is None:
        return jsonify({"error": "provisioning not configured"}), 503
    if not ok:
        return jsonify({"error": "unauthorized"}), 401
    from models import db, User

    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    if not email and data.get("client_ref"):
        email = workspace_email(data.get("client_ref")) or ""
    if not _is_workspace_email(email):
        return jsonify({"error": "not a workspace account"}), 400
    user = User.query.filter(db.func.lower(User.email) == email).first()
    if user is None or user.is_deleted or user.subscription_status != "active":
        return jsonify({"found": False}), 200
    token = _login_serializer().dumps({"uid": user.id})
    return jsonify({"found": True,
                    "url_path": f"/workspace/enter?token={token}",
                    "expires_in": _link_ttl()}), 200


def practice_firm_ref(raw_ref):
    """Sanitise THE ACCOUNTANTS' firm ref (e.g. ``acc-7``) the same way client
    refs are sanitised, so prefix matching against workspace alias emails is
    exact. Returns None for empty/oversized junk."""
    safe = re.sub(r"[^a-z0-9]+", "-", (raw_ref or "").strip().lower()).strip("-")
    if not safe or len(safe) > 40:
        return None
    return safe


def ensure_practice_link(accountant_email, firm_ref, firm_name=None):
    """Idempotently bind an accountant's own Analee account to their firm.

    Creates the accountant ``User`` if absent (random password — they set their
    own via the normal password reset; the alias-domain is refused so this can
    never bind a hidden workspace identity as an accountant). One firm per
    accountant (P1); re-ensuring updates firm name and re-points the ref."""
    from models import db, User, PracticeLink

    email = (accountant_email or "").strip().lower()
    if not email or "@" not in email or _is_workspace_email(email):
        return {"error": "a real accountant email is required"}
    ref = practice_firm_ref(firm_ref)
    if ref is None:
        return {"error": "firm_ref is required (letters/digits)"}

    user = User.query.filter(db.func.lower(User.email) == email).first()
    created_user = False
    if user is None:
        user = User(username=email[:64], email=email, subscription_status="active")
        user.set_password(secrets.token_urlsafe(32))  # they reset to their own
        db.session.add(user)
        db.session.flush()
        created_user = True
    elif user.is_deleted:
        return {"error": "account is deleted"}

    link = PracticeLink.query.filter_by(accountant_user_id=user.id).first()
    if link is None:
        link = PracticeLink(accountant_user_id=user.id, firm_ref=ref,
                            firm_name=(firm_name or "").strip() or None)
        db.session.add(link)
    else:
        link.firm_ref = ref
        if firm_name:
            link.firm_name = firm_name.strip()
    db.session.commit()
    logger.info("practice link: user %s bound to firm %s (created_user=%s)",
                user.id, ref, created_user)
    return {"linked": True, "accountant_user_id": user.id,
            "firm_ref": ref, "created_user": created_user}


@provisioning.route("/api/provisioning/analee/practice", methods=["POST"])
def practice_link_ensure():
    """S2S: THE ACCOUNTANTS binds an accountant's one Analee login to their
    firm, so /practice lists all the firm's client workspaces. Same dark flag
    + fail-closed bearer as every other seam endpoint."""
    if not enabled():
        return jsonify({"error": "not found"}), 404
    ok = _bearer_ok(request.headers.get("Authorization", ""))
    if ok is None:
        return jsonify({"error": "provisioning not configured"}), 503
    if not ok:
        return jsonify({"error": "unauthorized"}), 401
    data = request.get_json(silent=True) or {}
    result = ensure_practice_link(
        data.get("accountant_email"), data.get("firm_ref"),
        data.get("firm_name"))
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result), 200


@provisioning.route("/workspace/enter", methods=["GET"])
def workspace_enter():
    """Browser lands here from THE ACCOUNTANTS; verify and log into the workspace."""
    if not enabled():
        return jsonify({"error": "not found"}), 404
    if not _secret():
        # Unconfigured → behave as if dark (nothing can have been minted).
        return jsonify({"error": "not found"}), 404
    from flask_login import login_user
    from itsdangerous import BadSignature, SignatureExpired
    from models import User

    try:
        payload = _login_serializer().loads(
            request.args.get("token", ""), max_age=_link_ttl())
    except (SignatureExpired, BadSignature):
        flash("That secure link has expired — please reopen this client "
              "from The Accountants.", "info")
        return redirect(url_for("auth.login"))
    user = User.query.get(payload.get("uid")) if isinstance(payload, dict) else None
    if (user is None or user.is_deleted
            or not _is_workspace_email(user.email)
            or user.subscription_status != "active"):
        flash("That workspace is not available — please reopen it "
              "from The Accountants.", "info")
        return redirect(url_for("auth.login"))
    login_user(user)
    session["workspace_session"] = True
    session["workspace_email"] = user.email
    return redirect(url_for("main.dashboard"))
