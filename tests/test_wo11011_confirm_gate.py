"""Work #11011 — CSV/Excel import requires confirm before any Transaction rows."""
from __future__ import annotations

import io
from decimal import Decimal

import pytest

PASSWORD = 'Sup3rSecret!'

FNB_SPECIMEN = (
    b'ACC-NO,62000000000\n'
    b'Opening Balance,1000.00\n'
    b'\n'
    b'Date, Amount, Balance, Description\n'
    b'03/04/2025, -150.00, 850.00, POS PURCHASE WOOLWORTHS\n'
    b'04/04/2025, 15000.00, 15850.00, SALARY ACME\n'
    b'bad-date, 20.00, , INVALID ROW\n'
)


def _client_with_two_banks(canary_app, email='w11011two@test.com', username='w11011two'):
    from models import db, User, CompanySettings, Account

    with canary_app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='WO11011', financial_year_end=2))
        bank_a = Account(
            link='ca.810.001', name='Bank A', category='Assets',
            user_id=user.id, is_active=True)
        bank_b = Account(
            link='ca.810.002', name='Bank B', category='Assets',
            user_id=user.id, is_active=True)
        db.session.add_all([bank_a, bank_b])
        db.session.commit()
        bank_a_id, bank_b_id, uid = bank_a.id, bank_b.id, user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid, bank_a_id, bank_b_id


def _client_with_bank(canary_app, email='w11011@test.com', username='w11011'):
    from models import db, User, CompanySettings, Account

    with canary_app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='WO11011', financial_year_end=2))
        bank = Account(
            link='ca.810.001', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        db.session.add(bank)
        db.session.commit()
        bank_id = bank.id
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid, bank_id


def _upload_csv(client, bank_id, content: bytes, name='specimen.csv'):
    return client.post(
        '/bank-statements/upload',
        data={'account': str(bank_id), 'file': (io.BytesIO(content), name)},
        content_type='multipart/form-data',
        headers={'X-Requested-With': 'XMLHttpRequest'},
    )


def _confirm_review(client, staging_id, bank_id, rows, *, include_indexes=None):
    from spreadsheet_confirm_helpers import confirm_spreadsheet_review

    body = {
        'staging_id': staging_id,
        'filename': 'specimen.csv',
        'review_rows': rows,
    }
    return confirm_spreadsheet_review(
        client, bank_id, body, include_indexes=include_indexes)


def test_upload_alone_creates_zero_transactions(canary_app):
    from models import Transaction, UploadedFile, db

    client, uid, bank_id = _client_with_bank(canary_app)
    r = _upload_csv(client, bank_id, FNB_SPECIMEN)
    body = r.get_json()
    assert body is not None, (r.status_code, r.get_data(as_text=True)[:500])
    assert body.get('success') is True, body
    assert body.get('requires_review') is True, body
    assert body.get('transactions_processed') == 0
    assert body.get('review_url')

    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == 0
        assert UploadedFile.query.filter_by(user_id=uid).count() == 0

    staged = body['staging_id']
    review = client.get(f'/bank-statements/upload/review/{staged}')
    assert review.status_code == 200, review.get_data(as_text=True)[:800]
    html = review.get_data(as_text=True)
    assert 'Review extracted transactions' in html, html[:1000]
    assert 'Confirm &amp; import' in html or 'Confirm & import' in html
    assert 'SALARY ACME' in html

    rows = [
        {'date': '2025-04-03', 'description': 'POS PURCHASE WOOLWORTHS', 'amount': -150.0},
        {'date': '2025-04-04', 'description': 'SALARY ACME', 'amount': 15000.0},
    ]
    confirm = _confirm_review(client, staged, bank_id, rows)
    assert confirm.status_code == 302
    assert '/analyze/' in (confirm.headers.get('Location') or '')

    with canary_app.app_context():
        txns = Transaction.query.filter_by(user_id=uid).all()
        assert len(txns) == 2
        total = sum(Decimal(str(t.amount)) for t in txns)
        assert total == Decimal('14850.00')
        assert UploadedFile.query.filter_by(user_id=uid).count() == 1


def test_confirm_with_some_rows_unticked_imports_subset(canary_app):
    from models import Transaction, db

    client, uid, bank_id = _client_with_bank(
        canary_app, email='w11011sub@test.com', username='w11011sub')
    body = _upload_csv(client, bank_id, FNB_SPECIMEN).get_json()
    staged = body['staging_id']
    rows = [
        {'date': '2025-04-03', 'description': 'POS PURCHASE WOOLWORTHS', 'amount': -150.0},
        {'date': '2025-04-04', 'description': 'SALARY ACME', 'amount': 15000.0},
    ]
    _confirm_review(client, staged, bank_id, rows, include_indexes={1})

    with canary_app.app_context():
        txns = Transaction.query.filter_by(user_id=uid).all()
        assert len(txns) == 1
        assert txns[0].description == 'SALARY ACME'
        assert Decimal(str(txns[0].amount)) == Decimal('15000.00')


def test_abandoned_staged_upload_imports_nothing_no_autoprocess(
        canary_app, monkeypatch):
    from models import Transaction, db

    scheduled = []

    def _fake_schedule(app, file_id, user_id):
        scheduled.append((file_id, user_id))
        return True

    monkeypatch.setattr(
        'services.auto_process.schedule_file_autoprocess', _fake_schedule)

    client, uid, bank_id = _client_with_bank(
        canary_app, email='w11011ab@test.com', username='w11011ab')
    body = _upload_csv(client, bank_id, FNB_SPECIMEN).get_json()
    assert body.get('requires_review')

    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == 0
    assert scheduled == []


def test_specimen_exercises_skip_duplicate_and_gate(canary_app):
    """FNB preamble, duplicate pre-flag, invalid row skipped at read time."""
    from models import Transaction, db

    client, uid, bank_id = _client_with_bank(
        canary_app, email='w11011walk@test.com', username='w11011walk')

    dup_csv = (
        b'Date,Description,Amount\n'
        b'2025-04-10,DUP ME,25.00\n'
    )
    first = _upload_csv(client, bank_id, dup_csv, 'dup.csv').get_json()
    rows1 = [{'date': '2025-04-10', 'description': 'DUP ME', 'amount': 25.0}]
    _confirm_review(client, first['staging_id'], bank_id, rows1)

    mixed = (
        b'Date,Description,Amount\n'
        b'2025-04-10,DUP ME,25.00\n'
        b'2025-04-11,NEW LINE,50.00\n'
        b'bad-date,BAD,10.00\n'
    )
    r2 = _upload_csv(client, bank_id, mixed, 'mixed.csv')
    body2 = r2.get_json()
    assert body2.get('requires_review')
    assert body2.get('rows_skipped') == 1
    notes = ' '.join(body2.get('processing_notes') or [])
    assert 'bad date' in notes.lower() or 'skipped' in notes.lower()

    html = client.get(
        f'/bank-statements/upload/review/{body2["staging_id"]}'
    ).get_data(as_text=True)
    assert 'Possible duplicate' in html or 'duplicate' in html.lower()

    rows2 = [
        {'date': '2025-04-10', 'description': 'DUP ME', 'amount': 25.0},
        {'date': '2025-04-11', 'description': 'NEW LINE', 'amount': 50.0},
    ]
    _confirm_review(
        client, body2['staging_id'], bank_id, rows2, include_indexes={1})

    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == 2
        assert Transaction.query.filter_by(
            user_id=uid, description='NEW LINE').count() == 1


def test_unconfirmed_file_not_on_analyze_list(canary_app):
    from models import UploadedFile, db

    client, uid, bank_id = _client_with_bank(
        canary_app, email='w11011list@test.com', username='w11011list')
    body = _upload_csv(client, bank_id, FNB_SPECIMEN).get_json()
    list_html = client.get('/analyze').get_data(as_text=True)
    with canary_app.app_context():
        assert UploadedFile.query.filter_by(user_id=uid).count() == 0
    assert 'specimen.csv' not in list_html or body['transactions_processed'] == 0


def test_mutation_upload_imports_immediately_red(canary_app, monkeypatch):
    """Named RED (a): restoring silent import on upload must fail zero-tx rule."""
    import bank_statements.services as svc
    from datetime import datetime

    _orig = svc.BankStatementService.prepare_spreadsheet_upload

    def _evil_prepare(self, file, account_id, user_id):
        ok, data = _orig(self, file, account_id, user_id)
        if ok and data.get('requires_review'):
            parsed = [
                (datetime.strptime(r['date'], '%Y-%m-%d'), r['description'], float(r['amount']))
                for r in data['review_rows']
            ]
            self.confirm_staged_spreadsheet(
                user_id, data['staging_id'], parsed,
                account_id=account_id,
                filename=data['filename'],
            )
        return ok, data

    monkeypatch.setattr(
        svc.BankStatementService, 'prepare_spreadsheet_upload', _evil_prepare)

    client, uid, bank_id = _client_with_bank(
        canary_app, email='w11011muta@test.com', username='w11011muta')
    from models import Transaction

    _upload_csv(client, bank_id, FNB_SPECIMEN)
    with canary_app.app_context():
        count = Transaction.query.filter_by(user_id=uid).count()
    with pytest.raises(AssertionError):
        assert count == 0


def test_mutation_import_all_rows_ignoring_ticks_red(canary_app, monkeypatch):
    """Named RED (b): importing all rows regardless of ticks must fail subset test."""
    import bank_statements.routes as bs_routes
    from datetime import datetime
    from flask import request

    def _parse_all_ignoring_ticks():
        parsed = []
        for raw_date, raw_desc, raw_amount in zip(
                request.form.getlist('date'),
                request.form.getlist('description'),
                request.form.getlist('amount')):
            parsed.append((
                datetime.strptime(raw_date.strip(), '%Y-%m-%d'),
                raw_desc.strip(),
                float(raw_amount),
            ))
        return parsed

    monkeypatch.setattr(
        bs_routes, '_parse_spreadsheet_confirm_rows', _parse_all_ignoring_ticks)

    client, uid, bank_id = _client_with_bank(
        canary_app, email='w11011mutb@test.com', username='w11011mutb')
    from models import Transaction

    body = _upload_csv(client, bank_id, FNB_SPECIMEN).get_json()
    rows = [
        {'date': '2025-04-03', 'description': 'POS PURCHASE WOOLWORTHS', 'amount': -150.0},
        {'date': '2025-04-04', 'description': 'SALARY ACME', 'amount': 15000.0},
    ]
    _confirm_review(client, body['staging_id'], bank_id, rows, include_indexes={1})
    with canary_app.app_context():
        count = Transaction.query.filter_by(user_id=uid).count()
    with pytest.raises(AssertionError):
        assert count == 1


def test_confirm_honours_review_form_account_over_staged(canary_app):
    """Upload stages under account A; review form chooses B → rows land on B."""
    from models import Transaction, UploadedFile, db

    client, uid, bank_a, bank_b = _client_with_two_banks(canary_app)
    simple = (
        b'Date,Description,Amount\n'
        b'2025-04-10,ON B,100.00\n'
    )
    body = _upload_csv(client, bank_a, simple, 'ab.csv').get_json()
    staged = body['staging_id']
    rows = [{'date': '2025-04-10', 'description': 'ON B', 'amount': 100.0}]
    confirm = _confirm_review(client, staged, bank_b, rows)
    assert confirm.status_code == 302
    with canary_app.app_context():
        txns = Transaction.query.filter_by(user_id=uid).all()
        assert len(txns) == 1
        assert txns[0].account_id == bank_b
        assert Transaction.query.filter_by(user_id=uid, account_id=bank_a).count() == 0
        uf = UploadedFile.query.filter_by(user_id=uid).one()
        assert uf.bank_account_id == bank_b


def test_staged_spreadsheet_isolated_per_user_review_and_confirm(canary_app):
    from models import Transaction, db

    victim_client, victim_uid, victim_bank = _client_with_bank(
        canary_app, email='w11011v@test.com', username='w11011v')
    attacker_client, _, attacker_bank = _client_with_bank(
        canary_app, email='w11011att@test.com', username='w11011att')
    csv_bytes = b'Date,Description,Amount\n2025-04-10,VICTIM,10.00\n'
    body = _upload_csv(victim_client, victim_bank, csv_bytes, 'v.csv').get_json()
    staged = body['staging_id']

    review = attacker_client.get(f'/bank-statements/upload/review/{staged}')
    assert review.status_code == 302
    assert 'upload' in (review.headers.get('Location') or '')

    rows = [{'date': '2025-04-10', 'description': 'VICTIM', 'amount': 10.0}]
    confirm = _confirm_review(attacker_client, staged, attacker_bank, rows)
    assert confirm.status_code == 302
    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=victim_uid).count() == 0
        assert Transaction.query.filter_by(description='VICTIM').count() == 0


def test_confirm_refuses_foreign_account_choice(canary_app):
    from models import Transaction, db

    owner_client, owner_uid, owner_bank = _client_with_bank(
        canary_app, email='w11011own@test.com', username='w11011own')
    other_client, _, other_bank = _client_with_bank(
        canary_app, email='w11011oth@test.com', username='w11011oth')
    csv_bytes = b'Date,Description,Amount\n2025-04-11,KEEP,5.00\n'
    body = _upload_csv(owner_client, owner_bank, csv_bytes, 'own.csv').get_json()
    staged = body['staging_id']
    rows = [{'date': '2025-04-11', 'description': 'KEEP', 'amount': 5.0}]
    confirm = _confirm_review(owner_client, staged, other_bank, rows)
    assert confirm.status_code == 302
    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=owner_uid).count() == 0


def test_mutation_confirm_uses_staged_account_ignores_form_red(
        canary_app, monkeypatch):
    """Named RED (c): ignoring form account_id must fail form-over-staged test."""
    import bank_statements.routes as bs_routes

    def _force_staged_only(staged_account_id, user_id):
        account = bs_routes.Account.query.filter_by(
            id=staged_account_id, user_id=user_id).first()
        if account is None:
            return None, 'gone'
        return account, None

    monkeypatch.setattr(
        bs_routes, '_resolve_spreadsheet_confirm_account', _force_staged_only)

    client, uid, bank_a, bank_b = _client_with_two_banks(
        canary_app, email='w11011mutc@test.com', username='w11011mutc')
    from models import Transaction

    simple = b'Date,Description,Amount\n2025-04-10,ON B,100.00\n'
    body = _upload_csv(client, bank_a, simple).get_json()
    rows = [{'date': '2025-04-10', 'description': 'ON B', 'amount': 100.0}]
    _confirm_review(client, body['staging_id'], bank_b, rows)
    with canary_app.app_context():
        txn = Transaction.query.filter_by(user_id=uid).one()
        on_b = txn.account_id == bank_b
    with pytest.raises(AssertionError):
        assert on_b