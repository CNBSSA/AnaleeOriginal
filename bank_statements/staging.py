"""Server-side staging for spreadsheet imports awaiting user confirm (Work #11011).

Parsed rows sit in a private temp JSON file keyed by ``BankStatementUpload.id``
until confirm or abandonment. Nothing is written to ``Transaction`` until confirm.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import tempfile
from datetime import datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

_PREFIX = "analee-staged-"
# Abandoned review sessions (never confirmed) — limit disk retention and readability.
STAGING_MAX_AGE_HOURS = 48


def staging_max_age() -> timedelta:
    return timedelta(hours=STAGING_MAX_AGE_HOURS)


def _path(upload_id: int) -> str:
    return os.path.join(tempfile.gettempdir(), f"{_PREFIX}{int(upload_id)}.json")


def save_staging(upload_id: int, payload: dict[str, Any]) -> None:
    path = _path(upload_id)
    body = dict(payload)
    body.setdefault('staged_at', datetime.utcnow().isoformat() + 'Z')
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(body, handle)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError as exc:
        logger.warning("Could not chmod staging file %s: %s", path, exc)


def load_staging(upload_id: int, user_id: int) -> dict[str, Any] | None:
    path = _path(upload_id)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read staging file %s: %s", path, exc)
        return None
    if int(payload.get("user_id", -1)) != int(user_id):
        return None
    return payload


def delete_staging(upload_id: int) -> None:
    path = _path(upload_id)
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError as exc:
        logger.warning("Could not remove staging file %s: %s", path, exc)


def cleanup_abandoned_staged_uploads(*, max_age: timedelta | None = None) -> int:
    """Drop stale ``processing`` uploads and their temp JSON (opportunistic cleanup)."""
    from models import BankStatementUpload, db

    cutoff = datetime.utcnow() - (max_age or staging_max_age())
    stale = BankStatementUpload.query.filter(
        BankStatementUpload.status == 'processing',
        BankStatementUpload.upload_date < cutoff,
    ).all()
    count = 0
    for upload in stale:
        delete_staging(upload.id)
        upload.set_error(
            'Review session expired before import — upload the spreadsheet again.')
        count += 1
    if count:
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
            logger.exception("Could not commit abandoned staging cleanup")
            return 0
    return count