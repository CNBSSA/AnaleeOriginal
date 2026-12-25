"""
Routes for handling bank statement uploads
Implements secure file handling and validation
"""
import logging
import os
from datetime import datetime

from flask import render_template, request, redirect, url_for, flash, jsonify, current_app, send_file
from werkzeug.utils import secure_filename
from flask_login import login_required, current_user

from . import bank_statements
from .forms import BankStatementUploadForm
from .services import BankStatementService
from .review_flow import load_staged_review, render_spreadsheet_review
from .user_bank_accounts import (
    bank_account_select_choices,
    ensure_entity_chart_for_upload,
    query_user_bank_accounts,
)


def _resolve_spreadsheet_confirm_account(staged_account_id: int, user_id: int):
    """Honor the review form's bank account, like ``ocr.confirm_receipt``.

    A non-empty ``account_id`` in the POST must belong to the user and be a
    bank-type account; otherwise nothing is imported. Blank falls back to the
    account chosen at upload (staged).
    """
    raw = (request.form.get('account_id') or '').strip()
    if raw:
        try:
            chosen_id = int(raw)
        except (TypeError, ValueError):
            return None, (
                'Nothing was imported: choose a valid bank account on the '
                'review screen, or leave the selector blank to use the account '
                'from upload.'
            )
        bank_by_id = {
            acc.id: acc for acc in query_user_bank_accounts(user_id)}
        account = bank_by_id.get(chosen_id)
        if account is None:
            return None, (
                'Nothing was imported: that bank account is not yours or is '
                'not available for statement import.'
            )
        return account, None

    account = Account.query.filter_by(
        id=staged_account_id, user_id=user_id).first()
    if account is None:
        return None, (
            'Nothing was imported: the bank account is no longer available.'
        )
    return account, None
from .reconciliation import ReconciliationService
from models import Account, BankStatementUpload, db, Transaction

# Configure logging
logger = logging.getLogger(__name__)

@bank_statements.route('/reconcile', methods=['POST'])
@login_required
def reconcile():
    """Handle one-click reconciliation request"""
    try:
        # Initialize reconciliation service
        service = ReconciliationService(current_user.id)
        success, result = service.perform_cleanup()

        if success:
            stats = result['cleanup_stats']
            # Report what was FOUND. This service only inspects — it deletes
            # nothing and rewrites nothing — so it must not claim repairs.
            duplicates = stats['duplicates_found']
            invalid_dates = stats['invalid_dates_found']
            if duplicates or invalid_dates:
                flash(
                    f"Reconciliation check complete: scanned "
                    f"{stats['total_processed']} transactions and found "
                    f"{duplicates} possible duplicate(s) and "
                    f"{invalid_dates} future-dated row(s). "
                    f"Nothing has been changed — review them before editing.",
                    'warning'
                )
            else:
                flash(
                    f"Reconciliation check complete: scanned "
                    f"{stats['total_processed']} transactions and found no "
                    f"duplicates or future-dated rows.",
                    'success'
                )

            # If it's an AJAX request, return JSON response
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({
                    'success': True,
                    'stats': stats,
                    'reconciliation_report': result['reconciliation_report']
                })

        else:
            error_msg = result.get('error', 'Reconciliation failed')
            flash(f'Error during reconciliation: {error_msg}', 'error')

            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({
                    'success': False,
                    'error': error_msg
                }), 400

        return redirect(url_for('bank_statements.upload'))

    except Exception as e:
        logger.error(f"Error in reconciliation route: {str(e)}", exc_info=True)
        error_msg = 'An unexpected error occurred during reconciliation'
        flash(error_msg, 'error')

        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({
                'success': False,
                'error': error_msg,
                'details': [str(e)]
            }), 500

        return redirect(url_for('bank_statements.upload'))

@bank_statements.route('/download-template')
@login_required
def download_template():
    """Serve the blank bank-statement Excel template (headers + sample + instructions)."""
    from bank_statements.sample_template import build_bank_statement_template
    return send_file(
        build_bank_statement_template(),
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name='Analee-bank-statement-template.xlsx',
    )


@bank_statements.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    """Handle bank statement upload with enhanced validation and error handling"""
    logger.info(f"Bank statement upload request for user {current_user.id}")
    try:
        ensure_entity_chart_for_upload(current_user.id)
        form = BankStatementUploadForm()
        logger.info(f"Processing bank statement upload request for user {current_user.id}")

        bank_accounts = query_user_bank_accounts(current_user.id)
        form.account.choices = bank_account_select_choices(bank_accounts)

        if request.method == 'POST':
            # Check if it's an AJAX request
            is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'

            if not form.validate_on_submit():
                error_messages = []
                for field, errors in form.errors.items():
                    error_messages.extend(errors)
                    logger.error(f"Form validation error in {field}: {errors}")

                if is_ajax:
                    return jsonify({
                        'success': False,
                        'error': 'Form validation failed',
                        'details': error_messages
                    }), 400

                for error in error_messages:
                    flash(error, 'error')
                return redirect(url_for('bank_statements.upload'))

            try:
                # Get selected bank account with validation
                account_id = int(form.account.data)
                account = Account.query.filter_by(id=account_id, user_id=current_user.id).first()

                if not account:
                    error_msg = 'Invalid bank account selected'
                    logger.error(f"Invalid account access attempt: {account_id} by user {current_user.id}")
                    if is_ajax:
                        return jsonify({
                            'success': False,
                            'error': error_msg
                        }), 400
                    flash(error_msg, 'error')
                    return redirect(url_for('bank_statements.upload'))

                # Validate file
                file = form.file.data
                if not file or not file.filename:
                    error_msg = 'Please select a file to upload'
                    logger.error("No file selected for upload")
                    if is_ajax:
                        return jsonify({
                            'success': False,
                            'error': error_msg
                        }), 400
                    flash(error_msg, 'error')
                    return redirect(url_for('bank_statements.upload'))

                service = BankStatementService()
                success, response = service.prepare_spreadsheet_upload(
                    file=file,
                    account_id=account_id,
                    user_id=current_user.id,
                )

                if not success and response.get('duplicate_refused'):
                    logger.info(
                        'Duplicate statement upload refused (user %s)',
                        current_user.id,
                    )
                    if is_ajax:
                        return jsonify(response), 409
                    flash(response.get('error', 'This statement is already imported.'), 'warning')
                    return redirect(url_for('bank_statements.upload'))

                if success and response.get('requires_review'):
                    staging_id = response['staging_id']
                    review_url = url_for(
                        'bank_statements.review_upload', staging_id=staging_id)
                    response['review_url'] = review_url
                    if is_ajax:
                        return jsonify(response)
                    return render_spreadsheet_review(
                        staging_id=staging_id,
                        rows=response['review_rows'],
                        filename=response['filename'],
                        account_id=account_id,
                        user_id=current_user.id,
                        processing_notes=response.get('processing_notes'),
                    )
                else:
                    logger.error(f"Upload processing failed: {response.get('error')}")
                    if is_ajax:
                        return jsonify(response), 400
                    flash(response.get('error', 'Upload processing failed'), 'error')
                    if response.get('details'):
                        for detail in response['details']:
                            flash(detail, 'warning')

                return redirect(url_for('bank_statements.upload'))

            except Exception as e:
                error_msg = f"Error processing upload: {str(e)}"
                logger.error(error_msg, exc_info=True)
                if is_ajax:
                    return jsonify({
                        'success': False,
                        'error': 'An error occurred during upload. Please try again.',
                    }), 500
                flash('An error occurred during upload. Please try again.', 'error')
                return redirect(url_for('bank_statements.upload'))

        # Get recent uploads with status
        recent_uploads = BankStatementUpload.query.filter_by(
            user_id=current_user.id
        ).order_by(BankStatementUpload.upload_date.desc()).limit(10).all()

        return render_template('bank_statements/upload.html',
                            form=form,
                            bank_accounts=bank_accounts,
                            recent_uploads=recent_uploads)

    except Exception as e:
        logger.error(f"Error in upload route: {str(e)}", exc_info=True)
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({
                'success': False,
                'error': 'An unexpected error occurred',
                'details': [str(e)]
            }), 500
        flash('An unexpected error occurred. Please try again.', 'error')
        return redirect(url_for('bank_statements.upload'))


@bank_statements.route('/upload/review/<int:staging_id>/cancel', methods=['POST'])
@login_required
def cancel_staged_upload(staging_id):
    """Discard a staged spreadsheet without importing any rows (POST + CSRF only)."""
    staged = load_staged_review(staging_id, current_user.id)
    if staged is None:
        flash('That review session has expired — upload the file again.', 'error')
        return redirect(url_for('bank_statements.upload'))

    service = BankStatementService()
    success, response = service.cancel_staged_spreadsheet(
        current_user.id, staging_id)
    if success:
        flash('Import cancelled — nothing was saved.', 'info')
    else:
        flash(response.get('error', 'Could not cancel that review.'), 'error')
    return redirect(url_for('bank_statements.upload'))


@bank_statements.route('/upload/review/<int:staging_id>', methods=['GET'])
@login_required
def review_upload(staging_id):
    """Show the review screen for a staged spreadsheet import."""
    staged = load_staged_review(staging_id, current_user.id)
    if staged is None:
        flash('That review session has expired — upload the file again.', 'error')
        return redirect(url_for('bank_statements.upload'))
    return render_spreadsheet_review(
        staging_id=staging_id,
        rows=staged['rows'],
        filename=staged['filename'],
        account_id=staged['account_id'],
        user_id=current_user.id,
        processing_notes=staged.get('processing_notes'),
    )


def _parse_spreadsheet_confirm_rows():
    """Read ticked rows from the shared OCR-style review form."""
    dates = request.form.getlist('date')
    descriptions = request.form.getlist('description')
    amounts = request.form.getlist('amount')
    has_include_filter = bool(request.form.get('has_include_filter'))
    included_indexes = set(request.form.getlist('include'))

    parsed = []
    for index, (raw_date, raw_desc, raw_amount) in enumerate(
            zip(dates, descriptions, amounts)):
        row_included = (not has_include_filter
                        or str(index) in included_indexes)
        if not row_included:
            continue
        description = (raw_desc or '').strip()
        if not description:
            continue
        if str(raw_amount or '').strip() == '':
            continue
        try:
            amount = float(str(raw_amount).replace(',', '').replace('$', '').strip())
        except (TypeError, ValueError):
            continue
        try:
            date_value = datetime.strptime((raw_date or '').strip(), '%Y-%m-%d')
        except (TypeError, ValueError):
            continue
        parsed.append((date_value, description, amount))
    return parsed


@bank_statements.route('/upload/confirm', methods=['POST'])
@login_required
def confirm_upload():
    """Import only the user-ticked spreadsheet rows."""
    try:
        staging_id = int(request.form.get('staging_id') or '0')
    except (TypeError, ValueError):
        flash('Nothing was imported — start from the upload page again.', 'error')
        return redirect(url_for('bank_statements.upload'))

    staged = load_staged_review(staging_id, current_user.id)
    if staged is None:
        flash('That review session has expired — upload the file again.', 'error')
        return redirect(url_for('bank_statements.upload'))

    account, account_error = _resolve_spreadsheet_confirm_account(
        staged['account_id'], current_user.id)
    if account is None:
        flash(account_error, 'error')
        return redirect(url_for(
            'bank_statements.review_upload', staging_id=staging_id))
    account_id = account.id

    parsed_rows = _parse_spreadsheet_confirm_rows()
    if not parsed_rows:
        flash('No valid rows to import. Please review the spreadsheet.', 'error')
        return redirect(url_for(
            'bank_statements.review_upload', staging_id=staging_id))

    service = BankStatementService()
    success, response = service.confirm_staged_spreadsheet(
        current_user.id,
        staging_id,
        parsed_rows,
        account_id=account_id,
        filename=staged['filename'],
        rows_skipped=int(staged.get('rows_skipped') or 0),
        processing_notes=staged.get('processing_notes'),
    )
    if not success:
        flash(response.get('error', 'Import failed.'), 'error')
        return redirect(url_for(
            'bank_statements.review_upload', staging_id=staging_id))

    started = False
    if response.get('file_id'):
        try:
            from services.auto_process import schedule_file_autoprocess
            started = schedule_file_autoprocess(
                current_app._get_current_object(),
                response['file_id'], current_user.id)
        except Exception:
            logger.exception('Could not schedule auto-process')

    flash(
        f'Imported {response.get("transactions_processed", 0)} transaction(s).',
        'success',
    )
    for note in response.get('processing_notes') or []:
        flash(note, 'info')
    if response.get('rows_skipped'):
        flash(
            f'Skipped {response["rows_skipped"]} invalid row(s) while reading '
            f'the file (see notes above).',
            'warning',
        )
    if started:
        flash('Analee is categorising and explaining the rows now — refresh '
              'Analyze Data in a minute to see what needs your eye.', 'info')
    return redirect(url_for('main.analyze', file_id=response['file_id']))