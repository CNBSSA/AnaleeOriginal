"""Spreadsheet import review screen (Work #11011) — mirrors OCR review pattern."""
from __future__ import annotations

from decimal import Decimal

from flask import render_template, url_for

from bank_statements.staging import load_staging
from bank_statements.user_bank_accounts import query_user_bank_accounts
from ocr.statement_integrity import ReportCard


def spreadsheet_report_card(rows) -> ReportCard:
    total = sum(Decimal(str(r.get('amount') or 0)) for r in rows)
    return ReportCard(
        reconciled=True,
        status='spreadsheet',
        balances_provided=False,
        computed_net=total.quantize(Decimal('0.01')),
        line_count=len(rows),
    )


def render_spreadsheet_review(
    *,
    staging_id: int,
    rows: list,
    filename: str,
    account_id: int,
    user_id: int,
    processing_notes: list | None = None,
):
    bank_accounts = query_user_bank_accounts(user_id)
    report_card = spreadsheet_report_card(rows)
    return render_template(
        'ocr/review.html',
        rows=rows,
        accounts=bank_accounts,
        account_id=str(account_id),
        filename=filename,
        statement_header=None,
        report_card=report_card,
        extraction_method=None,
        confirm_url=url_for('bank_statements.confirm_upload'),
        cancel_url=url_for(
            'bank_statements.cancel_staged_upload', staging_id=staging_id),
        spreadsheet_cancel_post=True,
        staging_id=staging_id,
        spreadsheet_processing_notes=processing_notes or [],
        review_intro=(
            'Check every row read from your spreadsheet. Edit anything that is wrong, '
            'then confirm to import. Nothing is saved until you click Confirm & import.'
        ),
    )


def load_staged_review(staging_id: int, user_id: int):
    staged = load_staging(staging_id, user_id)
    if staged is None:
        return None
    return staged