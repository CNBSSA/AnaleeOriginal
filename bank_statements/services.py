"""
Service layer for bank statement processing
Handles business logic separately from routes
Enhanced with user-friendly error notifications
"""
import logging
import os
import tempfile
from datetime import datetime, timedelta
from typing import Tuple, Dict, Any, List, Optional
from werkzeug.utils import secure_filename
from sqlalchemy.exc import SQLAlchemyError
from .models import BankStatementUpload, Transaction, UploadedFile
from .excel_reader import BankStatementExcelReader
from .skip_reporting import import_result_summary
from . import staging as spreadsheet_staging
from models import db
import pandas as pd
from utils.date_parsing import parse_statement_date_or_raise
from ocr.service import mark_duplicates

logger = logging.getLogger(__name__)

class BankStatementService:
    """Service for handling bank statement uploads and processing"""

    def __init__(self):
        self.excel_reader = BankStatementExcelReader()
        self.errors = []

    def get_friendly_error_message(self, error_type: str, details: str = None) -> str:
        """
        Convert technical errors into user-friendly messages
        """
        error_messages = {
            'file_type': "Please upload only Excel (.xlsx) or CSV (.csv) files.",
            'missing_columns': "Your file is missing required columns. Please ensure it includes: Date, Description, and Amount.",
            'invalid_date': "Some dates in your statement are not in the correct format. Please check the date format.",
            'invalid_amount': "Some amounts are not in the correct format. Please ensure amounts are numbers.",
            'future_date': "We noticed some future dates in your statement. Please check the dates.",
            'empty_file': "The uploaded file appears to be empty. Please check the file contents.",
            'unreadable': "We could not read the transactions in this file.",
            'processing_error': "We encountered an issue while processing your file. Please try again.",
            'db_error': "There was a problem saving your data. Please try again.",
            'unknown': "An unexpected error occurred. Please try again or contact support.",
            'file_save_error': "Failed to save the uploaded file. Please try again."
        }
        base_message = error_messages.get(error_type, error_messages['unknown'])
        # Only a problem with the FILE (our own validation) is worth showing the
        # user; database and unexpected errors carry internal text, so they are
        # logged and the plain sentence is shown (2026-09-30).
        if details and error_type == 'processing_error':
            return f"{base_message} Details: {details}"
        return base_message

    def create_uploaded_file_record(
        self,
        filename: str,
        user_id: int,
        bank_account_id: Optional[int] = None,
        *,
        commit: bool = True,
    ) -> UploadedFile:
        """
        Create a record for the uploaded file
        """
        uploaded_file = UploadedFile(
            filename=secure_filename(filename),
            user_id=user_id,
            bank_account_id=bank_account_id,
        )
        db.session.add(uploaded_file)
        if commit:
            db.session.commit()
        else:
            db.session.flush()
        return uploaded_file

    def create_transactions(
        self,
        df: pd.DataFrame,
        account_id: int,
        user_id: int,
        file_id: int
    ) -> List[Transaction]:
        """
        Create transaction records from the processed DataFrame
        """
        transactions = []
        for _, row in df.iterrows():
            try:
                txn_date = parse_statement_date_or_raise(row['Date']).to_pydatetime()
                transaction = Transaction(
                    date=txn_date,
                    description=str(row['Description'])[:200],
                    amount=float(row['Amount']),
                    user_id=user_id,
                    account_id=account_id,
                    file_id=file_id,
                    category=row.get('Category', None)
                )
                transactions.append(transaction)
            except (ValueError, KeyError) as e:
                logger.error(f"Error processing transaction row: {str(e)}", exc_info=True)
                raise ValueError(f"Error processing transaction: {str(e)}")

        return transactions

    def save_transactions(
        self, transactions: List[Transaction], *, commit: bool = True,
    ) -> bool:
        """
        Save transactions to database with error handling
        """
        try:
            db.session.add_all(transactions)
            if commit:
                db.session.commit()
            return True
        except SQLAlchemyError as e:
            db.session.rollback()
            logger.error(f"Database error while saving transactions: {str(e)}", exc_info=True)
            raise

    def _lock_staged_upload(
        self, user_id: int, staging_id: int,
    ) -> Optional[BankStatementUpload]:
        """Row-lock a staged upload; return it only while still ``processing``."""
        upload = (BankStatementUpload.query.filter_by(
            id=staging_id, user_id=user_id)
            .with_for_update()
            .first())
        if upload is None or upload.status != 'processing':
            db.session.rollback()
            return None
        return upload

    def _dataframe_to_review_rows(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        return [
            {
                'date': row['Date'].strftime('%Y-%m-%d')
                if hasattr(row['Date'], 'strftime')
                else str(row['Date']),
                'description': str(row['Description']),
                'amount': float(row['Amount']),
                'confidence': 1.0,
                'statement_notice': False,
            }
            for _, row in df.iterrows()
        ]

    def prepare_spreadsheet_upload(
        self,
        file,
        account_id: int,
        user_id: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Parse a spreadsheet and stage rows for user review — no transactions yet."""
        temp_path = None
        upload = None
        try:
            logger.info(
                "Staging spreadsheet upload for user %s, account %s", user_id, account_id)
            spreadsheet_staging.cleanup_abandoned_staged_uploads()

            upload = BankStatementUpload(
                filename=secure_filename(file.filename),
                account_id=account_id,
                user_id=user_id,
                status='processing',
            )
            db.session.add(upload)
            db.session.commit()

            file_ext = os.path.splitext(secure_filename(file.filename))[1].lower()
            if file_ext not in ['.csv', '.xlsx']:
                error_msg = self.get_friendly_error_message('file_type')
                upload.set_error(error_msg)
                db.session.commit()
                return False, {
                    'success': False,
                    'error': error_msg,
                    'error_type': 'file_type',
                }

            try:
                fd, temp_path = tempfile.mkstemp(
                    prefix='analee-upload-', suffix=file_ext)
                os.close(fd)
                file.save(temp_path)
            except Exception as e:
                error_msg = self.get_friendly_error_message('file_save_error', str(e))
                upload.set_error(error_msg)
                db.session.commit()
                return False, {
                    'success': False,
                    'error': error_msg,
                    'error_type': 'file_save_error',
                }

            try:
                df = self.excel_reader.read_excel(temp_path)
                rows_skipped = len(self.excel_reader.last_rows_skipped)
                processing_notes = list(self.excel_reader.last_processing_notes)

                if df is None or df.empty:
                    reader_errors = self.excel_reader.get_errors()
                    error_type = 'unreadable' if reader_errors else 'empty_file'
                    details = '; '.join(reader_errors) or 'No readable rows'
                    error_msg = self.get_friendly_error_message(error_type, details)
                    upload.set_error(error_msg)
                    db.session.commit()
                    return False, {
                        'success': False,
                        'error': error_msg,
                        'error_type': error_type,
                        'details': reader_errors,
                    }

                review_rows = self._dataframe_to_review_rows(df)
                review_rows = self._flag_spreadsheet_duplicates(
                    review_rows, user_id, account_id)
                duplicate_count = sum(1 for r in review_rows if r.get('duplicate'))

                if duplicate_count == len(review_rows):
                    existing = self._existing_import_for_row(
                        user_id, review_rows[0])
                    error_msg = self._duplicate_statement_refusal_message(
                        file.filename, existing)
                    upload.set_error(error_msg)
                    db.session.commit()
                    return False, {
                        'success': False,
                        'duplicate_refused': True,
                        'duplicate_count': duplicate_count,
                        'error': error_msg,
                        'existing_file_id': existing['file_id'] if existing else None,
                        'existing_filename': existing['filename'] if existing else None,
                        'existing_upload_date': existing['upload_date'] if existing else None,
                        'rows_skipped': rows_skipped,
                        'processing_notes': processing_notes,
                    }

                spreadsheet_staging.save_staging(upload.id, {
                    'user_id': user_id,
                    'account_id': account_id,
                    'filename': secure_filename(file.filename),
                    'rows': review_rows,
                    'rows_skipped': rows_skipped,
                    'processing_notes': processing_notes,
                    'skipped_rows': list(self.excel_reader.last_rows_skipped),
                })

                return True, {
                    'success': True,
                    'requires_review': True,
                    'staging_id': upload.id,
                    'transactions_processed': 0,
                    'rows_parsed': len(review_rows),
                    'rows_skipped': rows_skipped,
                    'processing_notes': processing_notes,
                    'duplicate_count': duplicate_count,
                    'skipped_rows': list(self.excel_reader.last_rows_skipped),
                    'review_rows': review_rows,
                    'filename': secure_filename(file.filename),
                }

            except ValueError as e:
                error_msg = self.get_friendly_error_message('processing_error', str(e))
                upload.set_error(error_msg)
                db.session.commit()
                return False, {
                    'success': False,
                    'error': error_msg,
                    'error_type': 'processing_error',
                }
            except SQLAlchemyError as e:
                error_msg = self.get_friendly_error_message('db_error', str(e))
                upload.set_error(error_msg)
                db.session.commit()
                return False, {
                    'success': False,
                    'error': error_msg,
                    'error_type': 'db_error',
                }

        except Exception as e:
            logger.error("Error staging bank statement: %s", e, exc_info=True)
            error_msg = self.get_friendly_error_message('unknown', str(e))
            if upload is not None:
                upload.set_error(error_msg)
                db.session.commit()
            return False, {
                'success': False,
                'error': error_msg,
                'error_type': 'unknown',
            }
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def cancel_staged_spreadsheet(
        self, user_id: int, staging_id: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Abandon a staged spreadsheet review — remove temp rows and processing record."""
        staged = spreadsheet_staging.load_staging(staging_id, user_id)
        if staged is None:
            return False, {
                'success': False,
                'error': 'That review session has expired — upload the file again.',
            }
        _SESSION_GONE = {
            'success': False,
            'error': 'That review session is no longer available.',
        }
        try:
            upload = self._lock_staged_upload(user_id, staging_id)
            if upload is None:
                return False, _SESSION_GONE
            upload.set_error('Import cancelled before confirm.')
            db.session.commit()
            spreadsheet_staging.delete_staging(staging_id)
            return True, {'success': True, 'cancelled': True}
        except SQLAlchemyError as e:
            db.session.rollback()
            logger.error("Database error on spreadsheet cancel: %s", e, exc_info=True)
            return False, {
                'success': False,
                'error': self.get_friendly_error_message('db_error', str(e)),
            }

    def confirm_staged_spreadsheet(
        self,
        user_id: int,
        staging_id: int,
        parsed_rows: List[Tuple[datetime, str, float]],
        *,
        account_id: int,
        filename: str,
        rows_skipped: int = 0,
        processing_notes: Optional[List[str]] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Persist ticked spreadsheet rows after user confirm."""
        staged = spreadsheet_staging.load_staging(staging_id, user_id)
        if staged is None:
            return False, {
                'success': False,
                'error': 'That review session has expired — upload the file again.',
            }

        if not parsed_rows:
            return False, {
                'success': False,
                'error': 'No valid rows to import. Please review the spreadsheet.',
            }

        _SESSION_GONE = {
            'success': False,
            'error': 'That review session is no longer available.',
        }

        try:
            upload = self._lock_staged_upload(user_id, staging_id)
            if upload is None:
                return False, _SESSION_GONE

            # Claim the staging row before any other commit can release the lock.
            upload.status = 'completed'
            upload.processing_notes = 'Spreadsheet import in progress'
            db.session.flush()

            uploaded_file = self.create_uploaded_file_record(
                filename, user_id, bank_account_id=account_id, commit=False)
            transactions = []
            for txn_date, description, amount in parsed_rows:
                transactions.append(Transaction(
                    date=txn_date,
                    description=description[:200],
                    amount=float(amount),
                    user_id=user_id,
                    account_id=account_id,
                    file_id=uploaded_file.id,
                ))
            self.save_transactions(transactions, commit=False)
            upload.set_success(
                f"Imported {len(transactions)} transaction(s) after review")
            db.session.commit()
            spreadsheet_staging.delete_staging(staging_id)

            notes = list(processing_notes or staged.get('processing_notes') or [])
            skipped = rows_skipped if rows_skipped else int(staged.get('rows_skipped') or 0)
            processed = len(transactions)
            return True, {
                'success': True,
                'transactions_processed': processed,
                'upload_id': upload.id,
                'file_id': uploaded_file.id,
                'rows_skipped': skipped,
                'processing_notes': notes,
                'import_result_summary': import_result_summary(
                    processed, skipped, notes),
            }
        except SQLAlchemyError as e:
            db.session.rollback()
            logger.error("Database error on spreadsheet confirm: %s", e, exc_info=True)
            return False, {
                'success': False,
                'error': self.get_friendly_error_message('db_error', str(e)),
            }

    def process_upload(
        self,
        file,
        account_id: int,
        user_id: int,
        *,
        confirm_duplicates: bool = False,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Stage a spreadsheet for review (legacy name — import happens on confirm)."""
        _ = confirm_duplicates  # removed; duplicates handled on review screen
        return self.prepare_spreadsheet_upload(file, account_id, user_id)

    def _existing_import_for_row(
        self, user_id: int, row: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """UploadedFile that already holds a matching transaction, if any."""
        try:
            when = datetime.strptime(str(row['date']), '%Y-%m-%d')
            amount = float(row['amount'])
            desc = str(row.get('description') or '')
            match = Transaction.query.filter(
                Transaction.user_id == user_id,
                Transaction.date >= when,
                Transaction.date < when + timedelta(days=1),
                Transaction.amount == amount,
                Transaction.description == desc,
            ).order_by(Transaction.id.asc()).first()
            if match is None or not match.file_id:
                return None
            stmt = UploadedFile.query.filter_by(
                id=match.file_id, user_id=user_id).first()
            if stmt is None:
                return None
            uploaded = stmt.upload_date
            if uploaded is not None and hasattr(uploaded, 'strftime'):
                uploaded_label = uploaded.strftime('%Y-%m-%d')
            else:
                uploaded_label = str(uploaded) if uploaded else ''
            return {
                'file_id': stmt.id,
                'filename': stmt.filename,
                'upload_date': uploaded_label,
            }
        except Exception as exc:
            logger.error('Could not resolve existing import for duplicate: %s', exc)
            return None

    @staticmethod
    def _duplicate_statement_refusal_message(
        attempted_filename: str, existing: Optional[Dict[str, Any]],
    ) -> str:
        name = (attempted_filename or 'this file').strip()
        if existing and existing.get('filename'):
            prior = existing['filename']
            when = existing.get('upload_date') or 'an earlier date'
            return (
                f'Nothing was imported — every row in {name} is already in your books '
                f'from the statement imported as "{prior}" on {when}. '
                f'Open Analyze Data to review that import. '
                f'Uploading the same file again would double-count your reports.'
            )
        return (
            f'Nothing was imported — every row in {name} matches transactions '
            f'already in your books (same date, amount and description). '
            f'Open Analyze Data to find the existing import.'
        )

    def _flag_spreadsheet_duplicates(
        self,
        rows: List[Dict[str, Any]],
        user_id: int,
        account_id: int,
    ) -> List[Dict[str, Any]]:
        """Flag rows that match existing transactions (same semantics as PDF OCR)."""
        if not rows:
            return rows
        try:
            date_strings = {r['date'] for r in rows if r.get('date')}
            if not date_strings:
                for r in rows:
                    r['duplicate'] = False
                return rows
            date_objs = [datetime.strptime(d, '%Y-%m-%d') for d in date_strings]
            existing_q = Transaction.query.filter(
                Transaction.user_id == user_id,
                Transaction.date >= min(date_objs),
                Transaction.date < max(date_objs) + timedelta(days=1),
            ).all()
            existing = [
                (t.date.strftime('%Y-%m-%d'), t.amount, (t.description or ''))
                for t in existing_q
            ]
            return mark_duplicates(rows, existing)
        except Exception as exc:
            logger.error('Spreadsheet duplicate check skipped: %s', exc)
            for r in rows:
                r.setdefault('duplicate', False)
            return rows