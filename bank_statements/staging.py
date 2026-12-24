"""Server-side staging for spreadsheet imports awaiting user confirm (Work #11011).

Parsed rows sit in a private temp JSON file keyed by ``BankStatementUpload.id``
until confirm or abandonment. Nothing is written to ``Transaction`` until confirm.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from typing import Any

logger = logging.getLogger(__name__)

_PREFIX = "analee-staged-"


def _path(upload_id: int) -> str:
    return os.path.join(tempfile.gettempdir(), f"{_PREFIX}{int(upload_id)}.json")


def save_staging(upload_id: int, payload: dict[str, Any]) -> None:
    path = _path(upload_id)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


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