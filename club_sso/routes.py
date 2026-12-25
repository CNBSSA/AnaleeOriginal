"""The Practice Club — SSO consumer entry for Analee.

A Club Member already signed in at the hub (`clubhub`) opens Analee. The hub
mints a short-lived RS256 access token (audience ``analee``) and redirects
here: ``GET /sso/enter/?token=…``. This view validates the token, maps the
member to their own Analee user (JIT-provisioned on first entry, chart
included), logs them in, and lands them on their dashboard.

Ships DARK behind ``CLUB_ENABLED`` (default off → this view 404s; the existing
login and every direct flow are unaffected — Iron Rule).

Analee tenancy: PER-USER for the member alias, but a hub ``target_client_ref``
(Phase C workspace ref, e.g. ``club-7-42``) opens that client's dedicated
workspace when it belongs to the signed-in member.

Security invariants (mirror the other five consumers):
- Analee stores only the hub **public** key; tokens are short-lived; the
  algorithm is pinned to RS256 in ``jwt_util``.
- The SSO user gets a random password it never learns, so the email/password
  login path can never authenticate as it.
"""
from __future__ import annotations

import logging
import os
import secrets

from flask import Blueprint, abort, redirect, request, session, url_for
from flask_login import login_user

from club_sso import jwt_util
from club_sso.models import ClubMemberLink
from models import User, db

bp = Blueprint("club_sso", __name__, url_prefix="/sso")
logger = logging.getLogger(__name__)

AUDIENCE = "analee"
_PRACTICE_RETURN_KEY = "practice_return_uid"


def _enabled() -> bool:
    return (os.environ.get("CLUB_ENABLED", "") or "").strip().lower() in (
        "1", "true", "yes")


def _trusted_public_keys() -> list:
    """The hub public keys this consumer trusts.

    Zero-downtime rotation (mirrors clubhub #141): during a hub key overlap the
    multi-key var may hold several concatenated PEM blocks — the new key and the
    previous one — and a token signed by EITHER is accepted. The multi-key var is
    read as ``HUB_JWT_PUBLIC_KEYS`` (matching this repo's existing
    ``HUB_JWT_PUBLIC_KEY``), and also as ``CLUB_JWT_PUBLIC_KEYS`` for parity with
    the hub's env naming. When neither is set the trusted set is exactly
    ``[HUB_JWT_PUBLIC_KEY]`` — byte-identical to before this change (dark until
    the multi-key var is set). Empty → ``[]`` → the caller stays dark (404)."""
    multi = (os.environ.get("HUB_JWT_PUBLIC_KEYS")
             or os.environ.get("CLUB_JWT_PUBLIC_KEYS") or "").strip()
    if multi:
        keys = jwt_util.split_pem_blocks(multi)
        if keys:
            return keys
    single = (os.environ.get("HUB_JWT_PUBLIC_KEY", "") or "").strip()
    return [single] if single else []


def _member_alias_email(member_id, seat_id) -> str:
    return f"club+{member_id}.{seat_id}@sso.theaccountants.local"


def _ensure_member_practice_identity(member_id, seat_id):
    """JIT the member's own practice Analee (PracticeLink + company + chart).

    Used on first SSO entry and before opening a client door so a member whose
    first-ever entry is via a client workspace still owns a provisioned My Company.

    An existing ``ClubMemberLink`` is never rewritten — same user, same practice."""
    from models import Account, CompanySettings
    from provisioning import club_practice_firm_ref, ensure_practice_link

    link = ClubMemberLink.query.filter_by(
        hub_member_id=str(member_id), seat_id=str(seat_id)).first()
    if link is not None:
        return link.user_id

    email = _member_alias_email(member_id, seat_id)
    result = ensure_practice_link(email, club_practice_firm_ref(member_id))
    if "error" in result:
        logger.warning(
            "club_sso: could not ensure practice link for %s: %s",
            email, result.get("error"))
        return None
    uid = result["accountant_user_id"]
    user = db.session.get(User, uid)
    if user is None:
        return None

    if CompanySettings.query.filter_by(user_id=uid).first() is None:
        db.session.add(CompanySettings(
            user_id=uid,
            company_name="My Company",
            financial_year_end=2,
        ))
        db.session.flush()

    if Account.query.filter_by(user_id=uid).first() is None:
        try:
            User.create_default_accounts(uid)
        except Exception:  # noqa: BLE001 — chart hiccup must not block entry
            logger.exception(
                "club_sso: chart provisioning failed for user %s "
                "(login proceeds; seed-charts can heal later)", uid)

    db.session.add(ClubMemberLink(
        hub_member_id=str(member_id), seat_id=str(seat_id), user_id=uid))
    db.session.commit()
    return uid


def _add_missing_practice_link(link, member_id, seat_id):
    """A member mapped before Work #11001 has no PracticeLink, so the client
    switcher would stay empty for good. ADD the missing link, and only for the
    member's own Club alias account: an existing PracticeLink, a real Analee
    user and the member's mapping are never changed."""
    from models import PracticeLink
    from provisioning import club_practice_firm_ref, ensure_practice_link

    if PracticeLink.query.filter_by(
            accountant_user_id=link.user_id).first() is not None:
        return link.user_id
    alias = _member_alias_email(member_id, seat_id)
    if link.user is None or (link.user.email or "").lower() != alias.lower():
        return None
    user_id = link.user_id
    try:
        result = ensure_practice_link(alias, club_practice_firm_ref(member_id))
    except Exception:  # noqa: BLE001 — two first visits at once: entry must go on
        db.session.rollback()
        logger.exception("club_sso: adding practice link failed for %s", alias)
        return None
    if "error" in result:
        logger.warning("club_sso: could not add practice link for %s: %s",
                       alias, result.get("error"))
        return None
    return user_id


def _provision_member_own_analee_fallback(member_id, seat_id) -> None:
    """Company + chart when PracticeLink could not be ensured (no mapping yet)."""
    from models import Account, CompanySettings

    link = ClubMemberLink.query.filter_by(
        hub_member_id=str(member_id), seat_id=str(seat_id)).first()
    if link is not None:
        return

    email = _member_alias_email(member_id, seat_id)
    user = User.query.filter_by(email=email).first()
    if user is None:
        user = User(username=email[:64], email=email, subscription_status="active")
        user.set_password(secrets.token_urlsafe(32))
        db.session.add(user)
        db.session.flush()
    if CompanySettings.query.filter_by(user_id=user.id).first() is None:
        db.session.add(CompanySettings(
            user_id=user.id, company_name="My Company", financial_year_end=2))
        db.session.flush()
    if Account.query.filter_by(user_id=user.id).first() is None:
        try:
            User.create_default_accounts(user.id)
        except Exception:  # noqa: BLE001
            logger.exception(
                "club_sso: fallback chart provisioning failed for user %s",
                user.id)
    db.session.add(ClubMemberLink(
        hub_member_id=str(member_id), seat_id=str(seat_id), user_id=user.id))
    db.session.commit()


def _resolve_user(member_id, seat_id) -> User:
    """Map a hub (member, seat) to an Analee user, JIT-provisioning one (with
    their chart of accounts) on first SSO entry."""
    link = ClubMemberLink.query.filter_by(
        hub_member_id=str(member_id), seat_id=str(seat_id)).first()
    if link is not None:
        _add_missing_practice_link(link, member_id, seat_id)
        return link.user

    uid = _ensure_member_practice_identity(member_id, seat_id)
    if uid is not None:
        return db.session.get(User, uid)

    # Last-resort path if practice-link provisioning refused (must stay rare).
    email = _member_alias_email(member_id, seat_id)
    user = User.query.filter_by(email=email).first()
    if user is None:
        user = User(username=email[:64], email=email,
                    subscription_status="active")
        user.set_password(secrets.token_urlsafe(32))  # random, never shared
        db.session.add(user)
        db.session.flush()  # assign user.id
        try:
            User.create_default_accounts(user.id)
        except Exception:  # noqa: BLE001
            logger.exception(
                "club_sso: chart provisioning failed for user %s", user.id)

    db.session.add(ClubMemberLink(
        hub_member_id=str(member_id), seat_id=str(seat_id), user_id=user.id))
    db.session.commit()
    return user


def _signed_target_client_ref(member_id, payload) -> str:
    """Hub-signed workspace ref only — never invent a ref from a bare number."""
    raw = (payload.get("target_client_ref") or "").strip()
    if not raw or raw.isdigit():
        return ""
    prefix = f"club-{int(member_id)}-"
    if not raw.startswith(prefix):
        return ""
    return raw


def _hub_requested_client_door(payload) -> bool:
    if (payload.get("target_client_ref") or "").strip():
        return True
    company_id = payload.get("target_client_company_id")
    if company_id is not None and str(company_id).strip():
        return True
    return bool((request.args.get("client") or "").strip())


def _club_member_practice_accountant_id(member_id, seat_id):
    """PracticeLink owner for this hub member's Club client roster (switcher)."""
    link = ClubMemberLink.query.filter_by(
        hub_member_id=str(member_id), seat_id=str(seat_id)).first()
    if link is not None:
        return _add_missing_practice_link(link, member_id, seat_id)
    return _ensure_member_practice_identity(member_id, seat_id)


def _enter_member_workspace(member_id, seat_id, client_ref: str):
    """Open a Club-provisioned client workspace when the ref is scoped to member."""
    from provisioning import _is_workspace_email, workspace_email

    ref = (client_ref or "").strip()
    prefix = f"club-{int(member_id)}-"
    if not ref.startswith(prefix):
        return None
    email = workspace_email(ref)
    if not email:
        return None
    ws = User.query.filter(db.func.lower(User.email) == email.lower()).first()
    if (ws is None or ws.is_deleted
            or not _is_workspace_email(ws.email)
            or ws.subscription_status != "active"):
        return None
    # Verified client workspace — open it even when PracticeLink fails this pass
    # (switcher stays off until the link resolves). Own Analee is still provisioned
    # whenever the member alias email allows.
    accountant_id = _club_member_practice_accountant_id(member_id, seat_id)
    if accountant_id is None:
        _provision_member_own_analee_fallback(member_id, seat_id)
    login_user(ws)
    session["club_session"] = True
    session["club_member_id"] = str(member_id)
    session["workspace_session"] = True
    session["workspace_email"] = ws.email
    if accountant_id is not None:
        session[_PRACTICE_RETURN_KEY] = accountant_id
    else:
        session.pop(_PRACTICE_RETURN_KEY, None)
    return redirect(url_for("main.dashboard"))


@bp.route("/enter/")
def enter():
    """Validate a hub token and drop the member into their Analee workspace."""
    if not _enabled():
        abort(404)

    keys = _trusted_public_keys()
    if not keys:
        abort(404)  # not configured → behave as if dark

    token = request.args.get("token", "")
    try:
        payload = jwt_util.verify_rs256(
            token, keys, audience=AUDIENCE,
            issuer=os.environ.get("HUB_ISSUER", "the-accountants-hub"))
    except jwt_util.JWTError:
        return "invalid token", 401

    member_id = payload.get("member_id")
    seat_id = payload.get("seat_id")
    if member_id is None or seat_id is None:
        return "incomplete token", 401
    try:
        int(member_id)
    except (TypeError, ValueError):
        return "invalid token", 401

    # Hub client door first (Work #11001): only a signed ``target_client_ref``
    # may open a workspace; bare company/client numbers without it are 403.
    hub_requested = _hub_requested_client_door(payload)
    client_ref = _signed_target_client_ref(member_id, payload)
    if hub_requested and not client_ref:
        return "client workspace not available", 403
    if client_ref:
        ws_redirect = _enter_member_workspace(member_id, seat_id, client_ref)
        if ws_redirect is not None:
            return ws_redirect
    if hub_requested:
        return "client workspace not available", 403

    # P4 (One-Login Practice Layer, Festus 2026-07-19): a practice
    # accountant's Club identity IS their Analee identity. When the
    # hub-verified email (a signed claim; hub emails are mailbox-verified at
    # §25 onboarding) matches a real accountant account that carries a
    # PracticeLink, log them into THAT account and land on My Clients — one
    # identity across the estate. Ordinary members keep the existing
    # per-member alias path unchanged; alias-domain emails are excluded so a
    # hidden workspace/SSO identity can never be entered this way.
    try:
        import practice_layer
        email = (payload.get("email") or "").strip().lower()
        if practice_layer.enabled() and email and "@" in email \
                and not email.endswith(".theaccountants.local"):
            from models import PracticeLink
            real = User.query.filter(
                db.func.lower(User.email) == email).first()
            if (real is not None and not real.is_deleted
                    and PracticeLink.query.filter_by(
                        accountant_user_id=real.id).first() is not None):
                login_user(real)
                session["club_session"] = True
                session["club_member_id"] = str(member_id)
                return redirect("/practice")
    except Exception:  # noqa: BLE001 — never let P4 break plain SSO entry
        logger.exception("club_sso: practice one-login check failed "
                         "(falling back to member alias entry)")

    user = _resolve_user(member_id, seat_id)
    login_user(user)
    session["club_session"] = True
    session["club_member_id"] = str(member_id)
    return redirect(url_for("main.dashboard"))
