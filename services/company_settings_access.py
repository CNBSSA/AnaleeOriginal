"""Load company settings for report and insight routes.

Reports must not bounce a user who already has books in Analee only because
the ``company_settings`` row is missing — that can happen when chart
provisioning failed after SSO (the user row exists) or when an old workspace
was re-ensured without creating settings. Those users are configured for
reporting; only a user with no settings and no chart activity is genuinely
unconfigured.
"""
from __future__ import annotations

from models import Account, CompanySettings, Transaction, db
from services.entity_chart_schema import ensure_company_settings_schema

_CONFIGURATION_MESSAGE = 'Company settings are not configured.'


class CompanySettingsRequired(ValueError):
    """Raised when reporting cannot proceed without company settings."""


def _normalize_financial_year_end(raw) -> int:
    try:
        month = int(raw)
    except (TypeError, ValueError):
        month = 2
    if month < 1 or month > 12:
        month = 2
    return month


def _has_bookkeeping_activity(user_id: int) -> bool:
    if db.session.query(Account.id).filter_by(user_id=user_id).first() is not None:
        return True
    return db.session.query(Transaction.id).filter_by(user_id=user_id).first() is not None


def _materialize_default_settings(user_id: int) -> CompanySettings:
    """Create minimal settings for a user who already has chart or statement data."""
    settings = CompanySettings(
        user_id=user_id,
        company_name='My Company',
        financial_year_end=2,
    )
    db.session.add(settings)
    db.session.commit()
    return settings


def get_company_settings(user_id: int, *, materialize: bool = True) -> CompanySettings | None:
    """Return settings for ``user_id``, healing a missing row when allowed."""
    ensure_company_settings_schema()
    settings = CompanySettings.query.filter_by(user_id=user_id).first()
    if settings is None:
        if materialize and _has_bookkeeping_activity(user_id):
            return _materialize_default_settings(user_id)
        return None

    # Heal legacy rows that block FY math (null/invalid month).
    fy = settings.financial_year_end
    normalized = _normalize_financial_year_end(fy)
    if fy != normalized:
        settings.financial_year_end = normalized
        db.session.commit()
    name = (settings.company_name or '').strip()
    if not name and materialize and _has_bookkeeping_activity(user_id):
        settings.company_name = 'My Company'
        db.session.commit()
    return settings


def company_settings_configured(settings: CompanySettings | None) -> bool:
    if settings is None:
        return False
    if not (settings.company_name or '').strip():
        return False
    return settings.financial_year_end is not None


def require_company_settings(user_id: int) -> CompanySettings:
    """Settings for reporting, or raise ``CompanySettingsRequired``."""
    settings = get_company_settings(user_id)
    if not company_settings_configured(settings):
        raise CompanySettingsRequired(_CONFIGURATION_MESSAGE)
    return settings


def configuration_error_message(exc: BaseException) -> str | None:
    """The user-facing configure-first message, if ``exc`` is that case."""
    if isinstance(exc, CompanySettingsRequired):
        return str(exc)
    if isinstance(exc, ValueError) and str(exc) == _CONFIGURATION_MESSAGE:
        return _CONFIGURATION_MESSAGE
    return None


def configuration_redirect(exc: BaseException):
    """Return a Company Settings redirect response, or ``None``."""
    if not configuration_error_message(exc):
        return None
    from flask import flash, redirect, url_for

    flash('Please configure company settings first.')
    return redirect(url_for('main.company_settings'))