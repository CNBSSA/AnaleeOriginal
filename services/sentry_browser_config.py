"""Browser Sentry template context (Work #11358).

Fleet env: SENTRY_BROWSER_DSN, SENTRY_BROWSER_ENVIRONMENT,
SENTRY_BROWSER_RELEASE (optional), SENTRY_BROWSER_SAMPLE_RATE (optional).

Completely inert (enabled=False) unless DSN and an allowlisted environment are
set and values pass basic validation. Never reads server SENTRY_DSN.

Future CSP (not added here): allow ``script-src`` / ``connect-src`` for
``browser.sentry-cdn.com`` and ``*.ingest.sentry.io`` when a policy is introduced.
"""
from __future__ import annotations

import math
import os
import re

_ALLOWED_ENVIRONMENTS = frozenset({"development", "staging", "production"})
_DSN_RE = re.compile(
    r"^https://[^:@/?#\s]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ingest"
    r"(?:\.[a-z0-9-]+)?\.sentry\.io/\d+/?$",
    re.IGNORECASE,
)


def _parse_sample_rate(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return 1.0
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        return None
    return value


def sentry_browser_template_context() -> dict:
    """Context dict for ``templates/includes/sentry_browser.html``."""
    dsn = (os.environ.get("SENTRY_BROWSER_DSN") or "").strip()
    environment = (os.environ.get("SENTRY_BROWSER_ENVIRONMENT") or "").strip().lower()
    if not dsn or environment not in _ALLOWED_ENVIRONMENTS:
        return {"sentry_browser": {"enabled": False}}
    if not _DSN_RE.match(dsn):
        return {"sentry_browser": {"enabled": False}}
    sample_rate = _parse_sample_rate(os.environ.get("SENTRY_BROWSER_SAMPLE_RATE"))
    if sample_rate is None:
        return {"sentry_browser": {"enabled": False}}
    payload: dict = {
        "enabled": True,
        "dsn": dsn,
        "environment": environment,
        "sampleRate": sample_rate,
    }
    release = (os.environ.get("SENTRY_BROWSER_RELEASE") or "").strip()
    if release:
        payload["release"] = release
    return {"sentry_browser": payload}