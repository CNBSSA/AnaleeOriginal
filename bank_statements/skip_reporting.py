"""User-visible reporting for spreadsheet rows skipped during import (Work #11029)."""

from __future__ import annotations


def user_skip_label(reason: str) -> str:
    """Map internal skip reasons to the labels shown on the upload result."""
    text = (reason or '').strip().lower()
    if text.startswith('invalid date') or text == 'missing or blank date':
        return 'bad date'
    if 'amount' in text:
        return 'blank amount'
    return reason or 'invalid row'


def processing_notes_from_skips(skipped: list[dict[str, str]]) -> list[str]:
    """One note per skipped row: row number (when known) and why."""
    notes: list[str] = []
    for item in skipped:
        label = user_skip_label(item.get('reason', ''))
        row = item.get('row')
        if row is not None:
            notes.append(f'Row {row} skipped — {label}')
        else:
            notes.append(f'Skipped row — {label}')
    return notes


def import_result_summary(transactions_processed: int, rows_skipped: int,
                          processing_notes: list[str]) -> str:
    """Single line for the same surface as the processed row count."""
    base = f'Processed {transactions_processed} row(s)'
    if not rows_skipped:
        return base
    detail = '; '.join(processing_notes) if processing_notes else f'{rows_skipped} invalid row(s)'
    return f'{base}; skipped {rows_skipped} — {detail}'