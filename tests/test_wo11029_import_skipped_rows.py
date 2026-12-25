"""Work #11029 — spreadsheet import must report skipped rows (Chairman TEST Client 01).

Import path: ``bank_statements/services.BankStatementService.process_upload`` →
``bank_statements/excel_reader.BankStatementExcelReader`` →
``normalize_bank_statement_dataframe`` (``collect_skips=True``).
"""
from __future__ import annotations

import io

PASSWORD = 'Sup3rSecret!'


def _confirm_all_rows(client, bank_id, body):
    from spreadsheet_confirm_helpers import confirm_spreadsheet_review

    confirm_spreadsheet_review(client, bank_id, body)


def _login_client(app, email='wo11029@test.com', username='wo11029user'):
    from models import db, User, CompanySettings, Account

    with app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='WO Co', financial_year_end=2))
        bank = Account(
            link='ca.810.001', name='Bank Cheque', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        db.session.add(bank)
        db.session.commit()
        uid = user.id
        bank_id = bank.id
    client = app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid, bank_id


MIXED_CSV = (
    b'Date,Description,Amount\n'
    b'2025-04-01,OK1,10.00\n'
    b'bad-date,OK2,20.00\n'
    b'2025-04-03,OK3,30.00\n'
    b'2025-04-04,BLANK AMOUNT,\n'
    b'2025-04-05,OK5,50.00\n'
    b'2025-04-06,OK6,60.00\n'
    b'2025-04-07,OK7,70.00\n'
    b'2025-04-08,OK8,80.00\n'
)


def test_csv_import_reports_skipped_count_reasons_and_valid_rows(canary_app):
    client, uid, bank_id = _login_client(
        canary_app, email='wo11029@test.com', username='wo11029user')

    resp = client.post(
        '/bank-statements/upload',
        data={'account': str(bank_id), 'file': (io.BytesIO(MIXED_CSV), 'mixed.csv')},
        content_type='multipart/form-data',
        headers={'X-Requested-With': 'XMLHttpRequest'},
    )
    body = resp.get_json()
    assert body.get('success') is True, body
    assert body.get('requires_review') is True, body

    assert body.get('rows_skipped') == 2, (
        'silent skip: response must name how many rows were dropped')
    notes = ' '.join(body.get('processing_notes') or []).lower()
    assert 'bad date' in notes, notes
    assert 'blank amount' in notes, notes

    _confirm_all_rows(client, bank_id, body)

    from models import db, Transaction
    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == 6

    notes_text = ' '.join(body.get('processing_notes') or [])
    assert 'Row 3 skipped' in notes_text, (
        'bad-date is sheet row 3 when header is row 1 (not post-header ordinal 2)')
    assert 'Row 5 skipped' in notes_text, (
        'blank amount is sheet row 5 (not post-header ordinal 4)')


PREAMBLE_CSV = (
    b'FNB Current Account,123456\n'
    b'Statement period,April 2025\n'
    b'Date,Description,Amount\n'
    b'2025-04-01,OK1,10.00\n'
    b'bad-date,BAD LINE,20.00\n'
    b'2025-04-03,OK3,30.00\n'
)


def test_csv_with_preamble_reports_true_sheet_row_on_bad_line(canary_app):
    """Header on row 3, bad date on row 5 — skip note must say row 5, not 2."""
    client, _uid, bank_id = _login_client(
        canary_app, email='wo11029pre@test.com', username='wo11029pre')

    resp = client.post(
        '/bank-statements/upload',
        data={'account': str(bank_id), 'file': (io.BytesIO(PREAMBLE_CSV), 'preamble.csv')},
        content_type='multipart/form-data',
        headers={'X-Requested-With': 'XMLHttpRequest'},
    )
    body = resp.get_json()
    assert body.get('success') is True, body
    assert body.get('requires_review') is True, body
    assert body.get('rows_skipped') == 1, body
    _confirm_all_rows(client, bank_id, body)

    notes_text = ' '.join(body.get('processing_notes') or [])
    assert 'Row 5 skipped' in notes_text, notes_text
    assert 'Row 2 skipped' not in notes_text, notes_text


def test_skip_reporting_helpers():
    from bank_statements.skip_reporting import (
        import_result_summary, processing_notes_from_skips, user_skip_label)

    assert user_skip_label('invalid date: bad-date') == 'bad date'
    assert user_skip_label('unreadable or missing amount') == 'blank amount'
    notes = processing_notes_from_skips([
        {'reason': 'invalid date: x', 'row': '2'},
        {'reason': 'unreadable or missing amount', 'row': '4'},
    ])
    assert notes == ['Row 2 skipped — bad date', 'Row 4 skipped — blank amount']
    assert 'Processed 6' in import_result_summary(6, 2, notes)
    assert 'skipped 2' in import_result_summary(6, 2, notes)