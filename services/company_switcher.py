"""Company switcher (Work #11006) — list and switch only already-entitled companies.

A tenant is a ``User`` row with optional ``CompanySettings``. Practice
accountants may switch among client workspaces their ``PracticeLink`` firm
already owns (same rules as ``practice_layer.open_client``). Direct logins
see only their own company; no cross-tenant access is granted here.
"""
from __future__ import annotations

from typing import Any

from flask import flash, redirect, session, url_for
from flask_login import current_user, login_user

_RETURN_KEY = "practice_return_uid"


def _trusted_firm_accountant_id() -> int | None:
    """PracticeLink owner allowed to list/switch firm workspaces, or None.

    ``practice_return_uid`` is used only when the signed-in workspace user
    belongs to that accountant's firm. Stale or forged return keys (e.g. left
    in session after club SSO or provisioning workspace entry) are ignored.
    """
    if not current_user.is_authenticated:
        return None

    import practice_layer

    if session.get("workspace_session"):
        raw = session.get(_RETURN_KEY)
        if raw is None:
            return None
        accountant_id = int(raw)
        from models import PracticeLink, User

        accountant = User.query.get(accountant_id)
        if accountant is None or accountant.is_deleted:
            return None

        link = PracticeLink.query.filter_by(
            accountant_user_id=accountant_id).first()
        if link is None or not practice_layer.enabled():
            return None

        ws = current_user
        if (ws.is_deleted or ws.subscription_status != "active"
                or not practice_layer._workspace_belongs_to_firm(
                    ws, link.firm_ref)):
            return None

        return accountant_id

    return int(current_user.id)


def _single_company_option() -> list[dict[str, Any]]:
    from models import CompanySettings

    settings = CompanySettings.query.filter_by(user_id=current_user.id).first()
    name = (settings.company_name if settings and settings.company_name
            else "My company")
    return [{
        "user_id": current_user.id,
        "company_name": name,
        "is_current": True,
    }]


def list_switchable_companies() -> list[dict[str, Any]]:
    """Companies the session may switch among, derived from existing records only."""
    from models import PracticeLink

    if not current_user.is_authenticated:
        return []

    accountant_id = _trusted_firm_accountant_id()
    if accountant_id is None:
        return _single_company_option()

    import practice_layer

    link = PracticeLink.query.filter_by(accountant_user_id=accountant_id).first()
    if practice_layer.enabled() and link is not None:
        options = []
        for row in practice_layer._firm_workspaces(link.firm_ref):
            options.append({
                "user_id": row["workspace_user_id"],
                "company_name": row["company_name"],
                "is_current": row["workspace_user_id"] == current_user.id,
            })
        return options

    return _single_company_option()


def active_company_name() -> str:
    options = list_switchable_companies()
    for row in options:
        if row.get("is_current"):
            return row["company_name"]
    from models import CompanySettings
    settings = CompanySettings.query.filter_by(user_id=current_user.id).first()
    if settings and settings.company_name:
        return settings.company_name
    return "My company"


def switcher_template_context() -> dict[str, Any]:
    if not current_user.is_authenticated:
        return {
            "company_switcher_options": [],
            "active_company_name": "",
            "company_switcher_visible": False,
        }
    options = list_switchable_companies()
    return {
        "company_switcher_options": options,
        "active_company_name": active_company_name(),
        "company_switcher_visible": bool(options),
    }


def perform_company_switch(target_user_id: int):
    """Switch into ``target_user_id`` only when already entitled; else refuse."""
    from models import User, PracticeLink
    import practice_layer

    if not current_user.is_authenticated:
        return redirect(url_for("auth.login"))

    if int(target_user_id) == int(current_user.id):
        return redirect(url_for("main.dashboard"))

    accountant_id = _trusted_firm_accountant_id()
    if accountant_id is None:
        flash("That company is not available.", "error")
        return redirect(url_for("main.dashboard"))

    link = PracticeLink.query.filter_by(accountant_user_id=accountant_id).first()
    if not (practice_layer.enabled() and link is not None):
        flash("That company is not available.", "error")
        return redirect(url_for("main.dashboard"))

    ws = User.query.get(int(target_user_id))
    if (ws is None or ws.is_deleted or ws.subscription_status != "active"
            or not practice_layer._workspace_belongs_to_firm(ws, link.firm_ref)):
        flash("That company is not available.", "error")
        return redirect(url_for("main.dashboard"))

    login_user(ws)
    session["workspace_session"] = True
    session["workspace_email"] = ws.email
    session[_RETURN_KEY] = accountant_id
    return redirect(url_for("main.dashboard"))