"""
Routes for handling bank statement uploads
Implements secure file handling and validation
"""
import logging
import os
from flask import render_template, request, redirect, url_for, flash, jsonify, current_app, send_file
from werkzeug.utils import secure_filename
from flask_login import login_required, current_user

from . import bank_statements
from .forms import BankStatementUploadForm
from .services import BankStatementService
from .user_bank_accounts import (
    bank_account_select_choices,
    ensure_entity_chart_for_upload,
    query_user_bank_accounts,
)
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

                # Process upload using service
                service = BankStatementService()
                confirm_duplicates = request.form.get('confirm_duplicates', '').lower() in (
                    '1', 'true', 'yes', 'on')
                success, response = service.process_upload(
                    file=file,
                    account_id=account_id,
                    user_id=current_user.id,
                    confirm_duplicates=confirm_duplicates,
                )

                if not success and response.get('requires_confirmation'):
                    logger.info(
                        'Upload paused for duplicate confirmation (user %s)',
                        current_user.id,
                    )
                    if is_ajax:
                        return jsonify(response), 409
                    flash(response.get('error', 'Possible duplicate rows detected.'), 'warning')
                    for note in response.get('processing_notes') or []:
                        flash(note, 'info')
                    return render_template(
                        'bank_statements/upload.html',
                        form=form,
                        bank_accounts=bank_accounts,
                        recent_uploads=BankStatementUpload.query.filter_by(
                            user_id=current_user.id
                        ).order_by(BankStatementUpload.upload_date.desc()).limit(10).all(),
                        pending_duplicate_upload=True,
                        duplicate_message=response.get('error'),
                    )

                if success:
                    logger.info(f"Successfully processed upload for user {current_user.id}")
                    # Start categorising/explaining immediately, off-request —
                    # the upload returns now and the work continues on a
                    # background thread (services/auto_process.py).
                    started = False
                    if response.get('file_id'):
                        try:
                            from services.auto_process import schedule_file_autoprocess
                            started = schedule_file_autoprocess(
                                current_app._get_current_object(),
                                response['file_id'], current_user.id)
                        except Exception:
                            logger.exception("Could not schedule auto-process")
                    response['autoprocess_started'] = started
                    if is_ajax:
                        return jsonify(response)
                    flash('Bank statement uploaded and processed successfully!', 'success')
                    for note in response.get('processing_notes') or []:
                        flash(note, 'info')
                    if response.get('rows_skipped'):
                        flash(
                            f"Imported {response.get('transactions_processed', 0)} row(s); "
                            f"skipped {response['rows_skipped']} invalid row(s).",
                            'warning',
                        )
                    if started:
                        flash('Analee is categorising and explaining the rows now — '
                              'refresh this page in a minute to see what needs '
                              'your eye.', 'info')
                    if response.get('file_id'):
                        # Open the statement just uploaded, not an empty form.
                        return redirect(url_for('main.analyze', file_id=response['file_id']))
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