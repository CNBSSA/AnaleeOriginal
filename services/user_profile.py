"""Own-profile read/update helpers (Work #11018).

Updates always target ``current_user`` loaded from the session — never a user id
from the request. Only ``autoprocess_on_import`` is writable here.
"""
from __future__ import annotations

from typing import Any

from flask_login import current_user

from models import User, db

# POST keys that must never change via the profile surface.
_IDENTITY_AND_ADMIN_KEYS = frozenset({
    "email",
    "username",
    "password",
    "password_hash",
    "is_admin",
    "is_deleted",
    "subscription_status",
    "user_id",
    "id",
})


def profile_display(user: User) -> dict[str, Any]:
    from provisioning import _is_workspace_email

    return {
        "email": user.email,
        "username": user.username,
        "autoprocess_on_import": bool(user.autoprocess_on_import),
        "is_workspace_identity": _is_workspace_email(user.email),
    }


def apply_profile_preferences(*, autoprocess_on_import: bool) -> User:
    user = db.session.get(User, current_user.id)
    if user is None or user.is_deleted:
        raise ValueError("profile user unavailable")
    user.autoprocess_on_import = bool(autoprocess_on_import)
    db.session.commit()
    return user


def identity_fields_unchanged(user: User, posted: dict[str, Any]) -> bool:
    """Return False if POST tries to change identity, admin flags, or credentials."""
    if not posted:
        return True
    if any(k in posted for k in ("password", "password_hash")):
        return False
    for key in ("user_id", "id"):
        if key in posted and str(posted.get(key)) != str(user.id):
            return False
    checks = {
        "email": user.email,
        "username": user.username,
        "is_admin": user.is_admin,
        "is_deleted": user.is_deleted,
        "subscription_status": user.subscription_status,
    }
    for key, stored in checks.items():
        if key not in posted:
            continue
        raw = posted.get(key)
        if key in ("is_admin", "is_deleted"):
            val = raw in ("true", "True", "1", "on", True)
            if val != bool(stored):
                return False
        elif str(raw) != str(stored):
            return False
    return True