"""Work #11492 — one staged spreadsheet import, exactly once (confirm race + lifecycle)."""
from __future__ import annotations

import io
import os
import stat
import threading
from datetime import datetime, timedelta

import pytest

from bank_statements import staging as spreadsheet_staging
from bank_statements.services import BankStatementService
from test_wo11011_confirm_gate import (
    FNB_SPECIMEN,
    PASSWORD,
    _client_with_bank,
    _confirm_review,
    _upload_csv,
)

requires_postgres = pytest.mark.skipif(
    os.environ.get('ANALEE_POSTGRES_MIGRATION_TEST') != '1',
    reason='PostgreSQL race tests run in CI migrate-postgres job only',
)


@pytest.fixture(scope='module')
def postgres_app():
    if os.environ.get('ANALEE_POSTGRES_MIGRATION_TEST') != '1':
        pytest.skip('PostgreSQL race tests run in CI migrate-postgres job only')
    url = os.environ.get('DATABASE_URL', '')
    if not url.startswith('postgresql'):
        pytest.skip('DATABASE_URL is not PostgreSQL')
    os.environ.setdefault('FLASK_SECRET_KEY', 'wo11492-pg-test-secret')
    from app import create_app
    from models import db

    app = create_app()
    app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)
    with app.app_context():
        db.create_all()
    yield app
    with app.app_context():
        db.drop_all()


def _pg_user_bank(app):
    from models import Account, CompanySettings, User, db

    with app.app_context():
        user = User(
            username='wo11492pg', email='wo11492pg@test.com',
            subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.flush()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='WO11492', financial_year_end=2))
        bank = Account(
            link='ca.810.001', name='Bank', category='Assets',
            user_id=user.id, is_active=True)
        db.session.add(bank)
        db.session.commit()
        return user.id, bank.id


def _stage_upload(app, user_id, bank_id):
    from models import BankStatementUpload, db

    with app.app_context():
        service = BankStatementService()
        class _File:
            filename = 'race.csv'

            def save(self, path):
                with open(path, 'wb') as handle:
                    handle.write(FNB_SPECIMEN)

        ok, data = service.prepare_spreadsheet_upload(_File(), bank_id, user_id)
        assert ok, data
        staging_id = data['staging_id']
        upload = db.session.get(BankStatementUpload, staging_id)
        assert upload is not None and upload.status == 'processing'
        rows = data['review_rows']
        parsed = [
            (datetime.strptime(r['date'], '%Y-%m-%d'), r['description'], float(r['amount']))
            for r in rows
            if not r.get('duplicate')
        ]
        return staging_id, parsed, len(parsed)


@requires_postgres
def test_wo11492_rule_concurrent_confirms_exactly_one_import(postgres_app):
    """Rule: concurrent confirms — exactly one imports; txn count equals staged rows."""
    user_id, bank_id = _pg_user_bank(postgres_app)
    staging_id, parsed_rows, expected_count = _stage_upload(
        postgres_app, user_id, bank_id)
    barrier = threading.Barrier(2)
    results: list[tuple[bool, dict]] = []
    lock = threading.Lock()

    def _worker():
        with postgres_app.app_context():
            barrier.wait()
            ok, resp = BankStatementService().confirm_staged_spreadsheet(
                user_id,
                staging_id,
                parsed_rows,
                account_id=bank_id,
                filename='race.csv',
            )
            with lock:
                results.append((ok, resp))

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert len(results) == 2
    successes = [r for r in results if r[0]]
    failures = [r for r in results if not r[0]]
    assert len(successes) == 1
    assert len(failures) == 1
    assert failures[0][1].get('error') == 'That review session is no longer available.'
    with postgres_app.app_context():
        from models import Transaction

        assert Transaction.query.filter_by(user_id=user_id).count() == expected_count


def test_wo11492_rule_sequential_second_confirm_imports_nothing(canary_app):
    """Rule: a second confirm after success imports nothing."""
    client, uid, bank_id = _client_with_bank(
        canary_app, email='wo11492seq@test.com', username='wo11492seq')
    body = _upload_csv(client, bank_id, FNB_SPECIMEN).get_json()
    staged = body['staging_id']
    rows = [
        {'date': '2025-04-03', 'description': 'POS PURCHASE WOOLWORTHS', 'amount': -150.0},
        {'date': '2025-04-04', 'description': 'SALARY ACME', 'amount': 15000.0},
    ]
    first = _confirm_review(client, staged, bank_id, rows)
    assert first.status_code == 302
    second = _confirm_review(client, staged, bank_id, rows)
    assert second.status_code == 302
    assert 'upload' in (second.headers.get('Location') or '')
    with canary_app.app_context():
        from models import Transaction

        assert Transaction.query.filter_by(user_id=uid).count() == 2


def test_wo11492_cancel_removes_staging_file_and_processing_record(canary_app):
    client, uid, bank_id = _client_with_bank(
        canary_app, email='wo11492cancel@test.com', username='wo11492cancel')
    body = _upload_csv(client, bank_id, FNB_SPECIMEN).get_json()
    staged = body['staging_id']
    path = spreadsheet_staging._path(staged)
    assert os.path.isfile(path)

    resp = client.get(f'/bank-statements/upload/review/{staged}/cancel')
    assert resp.status_code == 302
    assert not os.path.isfile(path)
    with canary_app.app_context():
        from models import BankStatementUpload, Transaction, db

        assert Transaction.query.filter_by(user_id=uid).count() == 0
        upload = db.session.get(BankStatementUpload, staged)
        assert upload is not None
        assert upload.status == 'failed'


def test_wo11492_staged_temp_file_owner_only_mode(canary_app):
    client, _uid, bank_id = _client_with_bank(
        canary_app, email='wo11492mode@test.com', username='wo11492mode')
    body = _upload_csv(client, bank_id, FNB_SPECIMEN).get_json()
    path = spreadsheet_staging._path(body['staging_id'])
    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == 0o600


def test_wo11492_abandoned_staging_cleaned_after_max_age(canary_app):
    from models import BankStatementUpload, db

    client, _uid, bank_id = _client_with_bank(
        canary_app, email='wo11492age@test.com', username='wo11492age')
    body = _upload_csv(client, bank_id, FNB_SPECIMEN).get_json()
    staged = body['staging_id']
    path = spreadsheet_staging._path(staged)
    with canary_app.app_context():
        upload = db.session.get(BankStatementUpload, staged)
        upload.upload_date = (
            datetime.utcnow()
            - spreadsheet_staging.staging_max_age()
            - timedelta(hours=1))
        db.session.commit()
        removed = spreadsheet_staging.cleanup_abandoned_staged_uploads()
        assert removed == 1
        upload = db.session.get(BankStatementUpload, staged)
        assert upload.status == 'failed'
    assert not os.path.isfile(path)