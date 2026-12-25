"""Work #11028 — duplicate CSV refusal must not promise "Import anyway"."""
from __future__ import annotations

import io

PASSWORD = 'Sup3rSecret!'


def _client_with_bank(canary_app, email='d28@test.com', username='d28user'):
    from models import db, User, CompanySettings, Account

    with canary_app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='D28 Co', financial_year_end=2))
        bank = Account(
            link='ca.810.001', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        db.session.add(bank)
        db.session.commit()
        bank_id = bank.id
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, bank_id, uid


def _upload_csv(client, bank_id, name, content: bytes):
    return client.post(
        '/bank-statements/upload',
        data={'account': str(bank_id), 'file': (io.BytesIO(content), name)},
        content_type='multipart/form-data',
        headers={'X-Requested-With': 'XMLHttpRequest'},
    )


def _confirm_staged(client, bank_id, body):
    from spreadsheet_confirm_helpers import confirm_spreadsheet_review

    return confirm_spreadsheet_review(client, bank_id, body)


def test_duplicate_upload_refused_with_truthful_existing_import_message(canary_app):
    from models import Transaction, UploadedFile, db

    client, bank_id, uid = _client_with_bank(canary_app)
    csv_bytes = (
        b'Date,Description,Amount\n'
        b'2025-04-01,DUP LINE,100.00\n'
    )
    first = _upload_csv(client, bank_id, 'april-stmt.csv', csv_bytes).get_json()
    assert first.get('success') is True
    assert first.get('requires_review') is True
    _confirm_staged(client, bank_id, first)

    with canary_app.app_context():
        count_after_first = Transaction.query.filter_by(user_id=uid).count()
        existing = UploadedFile.query.filter_by(filename='april-stmt.csv').first()
        assert existing is not None
        prior_name = existing.filename
        prior_date = existing.upload_date.strftime('%Y-%m-%d')

    r2 = _upload_csv(client, bank_id, 'april-stmt.csv', csv_bytes)
    assert r2.status_code == 409
    body = r2.get_json()
    assert body.get('duplicate_refused') is True
    msg = body.get('error', '')
    assert 'Import anyway' not in msg
    assert prior_name in msg
    assert prior_date in msg
    assert 'already' in msg.lower()
    assert body.get('existing_file_id') == existing.id

    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == count_after_first

    with open('templates/bank_statements/upload.html', encoding='utf-8') as f:
        upload_html = f.read()
    assert 'Import anyway' not in upload_html
    assert 'confirm_duplicates' not in upload_html


def test_partial_duplicate_csv_imports_new_rows_with_skip_note(canary_app):
    """One duplicate row + one new row must import the new row without confirmation."""
    from models import Transaction, db

    client, bank_id, uid = _client_with_bank(
        canary_app, email='d28part@test.com', username='d28part')
    first = (
        b'Date,Description,Amount\n'
        b'2025-04-01,OLD LINE,100.00\n'
    )
    second = (
        b'Date,Description,Amount\n'
        b'2025-04-01,OLD LINE,100.00\n'
        b'2025-04-02,NEW LINE,50.00\n'
    )
    r1 = _upload_csv(client, bank_id, 'first.csv', first)
    assert r1.status_code == 200
    _confirm_staged(client, bank_id, r1.get_json())

    with canary_app.app_context():
        count_after_first = Transaction.query.filter_by(user_id=uid).count()
        assert count_after_first == 1

    r2 = _upload_csv(client, bank_id, 'mixed.csv', second)
    assert r2.status_code == 200, r2.get_json()
    body = r2.get_json()
    assert body.get('success') is True, body
    assert body.get('duplicate_refused') is not True
    assert body.get('requires_review') is True, body

    from spreadsheet_confirm_helpers import confirm_spreadsheet_review

    include = {
        i for i, row in enumerate(body['review_rows'])
        if row['description'] == 'NEW LINE'
    }
    confirm_spreadsheet_review(client, bank_id, body, include_indexes=include)

    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == count_after_first + 1
        assert Transaction.query.filter_by(
            user_id=uid, description='NEW LINE').count() == 1
        assert Transaction.query.filter_by(
            user_id=uid, description='OLD LINE').count() == 1


def test_different_file_still_imports(canary_app):
    from models import Transaction, db

    client, bank_id, uid = _client_with_bank(canary_app, email='d28b@test.com', username='d28b')
    first = (
        b'Date,Description,Amount\n'
        b'2025-04-01,LINE A,10.00\n'
    )
    second = (
        b'Date,Description,Amount\n'
        b'2025-04-02,LINE B,20.00\n'
    )
    a_body = _upload_csv(client, bank_id, 'a.csv', first).get_json()
    assert a_body.get('success') is True
    _confirm_staged(client, bank_id, a_body)
    r = _upload_csv(client, bank_id, 'b.csv', second)
    assert r.status_code == 200
    _confirm_staged(client, bank_id, r.get_json())
    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == 2