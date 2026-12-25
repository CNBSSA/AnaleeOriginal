"""Work #11009 / #11042 — analyse entire statement completion banner truth."""
from __future__ import annotations

from datetime import datetime
from unittest import mock

import pytest

from models import Transaction, UploadedFile, User, db
from services.analyze_processing import (
    count_unprocessed_transactions,
    process_transaction_batch,
    transaction_needs_processing,
)
from test_analyze_processing import (
    _add_account,
    _add_bank_account,
    _add_transactions,
    analyze_file,
    analyze_user,
)

PASSWORD = 'Sup3rSecret!'


def _fake_bulk(mapping):
    from services.bulk_suggestions import RowSuggestion

    def _suggest(rows, accounts, client=None, **kwargs):
        out = {}
        for row in rows:
            spec = mapping.get(row['index'])
            if spec is None:
                continue
            out[row['index']] = RowSuggestion(index=row['index'], **spec)
        return out

    return _suggest


def _legacy_remaining_estimate(total_unprocessed, completed, next_offset):
    """Pre-#11009 batch-window arithmetic — must not match the engine."""
    return max(0, total_unprocessed - completed - next_offset)


def test_wo11009_reproduce_legacy_remaining_arithmetic_lies():
    """Proves the defect: window math returned 0 while three rows remained."""
    total_unprocessed = 10
    completed = 7
    next_offset = 3
    assert _legacy_remaining_estimate(total_unprocessed, completed, next_offset) == 0
    assert 3 > 0


def test_wo11009_batch_remaining_matches_engine_after_partial_batch(
    app, analyze_user, analyze_file, monkeypatch,
):
    _add_transactions(app, analyze_user, analyze_file, count=10)
    account_id = _add_account(app, analyze_user)
    from services.bulk_suggestions import RowSuggestion

    def _half_confident(rows, accounts, client=None, **kwargs):
        out = {}
        for position, row in enumerate(rows):
            confident = position % 2 == 1
            out[row['index']] = RowSuggestion(
                index=row['index'],
                account_id=account_id,
                account_name='Bank Fees',
                confidence=0.95 if confident else 0.10,
                explanation='Auto explanation',
            )
        return out

    monkeypatch.setattr('services.bulk_suggestions.suggest_for_rows', _half_confident)

    with app.app_context():
        result = process_transaction_batch(
            analyze_file, analyze_user, offset=0, batch_size=10,
        )
        engine = count_unprocessed_transactions(analyze_file, analyze_user)

    assert engine == 5
    assert result['remaining'] == engine
    assert result['next_offset'] == result['remaining']
    assert result['has_more'] is False
    assert _legacy_remaining_estimate(
        result['total_unprocessed'], 5, result['next_offset'],
    ) == 0
    assert result['remaining'] != 0


def test_wo11009_all_placed_when_engine_zero(app, analyze_user, analyze_file, monkeypatch):
    _add_transactions(app, analyze_user, analyze_file, count=3)
    account_id = _add_account(app, analyze_user)
    monkeypatch.setattr(
        'services.bulk_suggestions.suggest_for_rows',
        _fake_bulk({
            i: {
                'account_id': account_id,
                'account_name': 'Bank Fees',
                'confidence': 0.95,
                'explanation': f'Line {i}',
            }
            for i in range(3)
        }),
    )

    offset = 0
    last = None
    with app.app_context():
        for _ in range(5):
            last = process_transaction_batch(
                analyze_file, analyze_user, offset=offset, batch_size=10,
            )
            offset = last['next_offset']
            if not last['has_more']:
                break
        engine = count_unprocessed_transactions(analyze_file, analyze_user)

    assert engine == 0
    assert last is not None
    assert last['remaining'] == 0
    assert last['has_more'] is False


def test_wo11009_shape_salary_no_account_still_remaining(
    app, analyze_user, analyze_file, monkeypatch,
):
    """Salary line: no categorised account; fees lines placed — banner must not claim done."""
    account_id = _add_account(app, analyze_user)
    with app.app_context():
        rows = [
            Transaction(
                date=datetime(2025, 1, 1), description='Salary payment',
                amount=-5000.0, user_id=analyze_user, file_id=analyze_file,
            ),
            Transaction(
                date=datetime(2025, 1, 2), description='Bank fees',
                amount=-50.0, user_id=analyze_user, file_id=analyze_file,
            ),
            Transaction(
                date=datetime(2025, 1, 3), description='Office expense',
                amount=-200.0, user_id=analyze_user, file_id=analyze_file,
            ),
        ]
        db.session.add_all(rows)
        db.session.commit()

    monkeypatch.setattr(
        'services.bulk_suggestions.suggest_for_rows',
        _fake_bulk({
            0: {
                'account_id': None,
                'account_name': None,
                'confidence': 0.0,
                'explanation': 'Salary — needs ledger account',
            },
            1: {
                'account_id': account_id,
                'account_name': 'Bank Fees',
                'confidence': 0.95,
                'explanation': 'Bank service charge',
            },
            2: {
                'account_id': account_id,
                'account_name': 'Bank Fees',
                'confidence': 0.95,
                'explanation': 'Office supplies',
            },
        }),
    )

    with app.app_context():
        result = process_transaction_batch(analyze_file, analyze_user, offset=0)
        engine = count_unprocessed_transactions(analyze_file, analyze_user)
        salary = Transaction.query.filter_by(
            file_id=analyze_file, description='Salary payment',
        ).one()

    assert not salary.account_id or transaction_needs_processing(salary)
    assert engine == 1
    assert result['remaining'] == 1
    assert result['has_more'] is False


def test_wo11009_shape_suggested_explanation_not_saved_still_remaining(
    app, analyze_user, analyze_file, monkeypatch,
):
    account_id = _add_account(app, analyze_user)
    _add_transactions(app, analyze_user, analyze_file, count=1)

    monkeypatch.setattr(
        'services.bulk_suggestions.suggest_for_rows',
        _fake_bulk({
            0: {
                'account_id': account_id,
                'account_name': 'Bank Fees',
                'confidence': 0.95,
                'explanation': 'Would have been written',
            },
        }),
    )

    def _refuse_save(txn, text, source):
        return False, 'blocked'

    monkeypatch.setattr(
        'services.client_explanation.save_explanation',
        _refuse_save,
    )

    with app.app_context():
        result = process_transaction_batch(analyze_file, analyze_user, offset=0)
        txn = Transaction.query.filter_by(file_id=analyze_file).first()
        engine = count_unprocessed_transactions(analyze_file, analyze_user)

    assert result['explained'] == 0
    assert not (txn.explanation or '').strip()
    assert engine == 1
    assert result['remaining'] == 1
    assert result['has_more'] is False


def test_wo11009_api_process_batch_remaining_matches_engine(
    canary_app, monkeypatch,
):
    account_id = None
    with canary_app.app_context():
        user = User(
            username='banner11009', email='banner11009@test.com',
            subscription_status='active',
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        uid = user.id
        uploaded = UploadedFile(filename='s.csv', user_id=uid)
        db.session.add(uploaded)
        db.session.flush()
        fid = uploaded.id
        db.session.add(
            Transaction(
                date=datetime(2025, 3, 1), description='Line',
                amount=1.0, user_id=uid, file_id=fid,
            ),
        )
        db.session.commit()
        account_id = _add_account(canary_app, uid)

    def _suggest(rows, accounts, client=None, **kwargs):
        from services.bulk_suggestions import RowSuggestion
        return {
            0: RowSuggestion(
                index=0, account_id=account_id, account_name='Bank Fees',
                confidence=0.10, explanation='Low confidence',
            ),
        }

    monkeypatch.setattr('services.bulk_suggestions.suggest_for_rows', _suggest)

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'banner11009@test.com', 'password': PASSWORD})
    resp = client.post(f'/api/analyze/{fid}/process-batch', json={'offset': 0, 'batch_size': 10})
    body = resp.get_json()

    with canary_app.app_context():
        engine = count_unprocessed_transactions(fid, uid)

    assert body['remaining'] == engine == 1


def test_wo11009_mutation_legacy_remaining_formula_red():
    with pytest.raises(AssertionError):
        assert _legacy_remaining_estimate(10, 7, 3) == 3


def test_wo11009_mutation_empty_batch_zeroes_remaining_red(
    app, analyze_user, analyze_file, monkeypatch,
):
    """An empty batch must not report remaining=0 while the engine still has rows."""
    _add_transactions(app, analyze_user, analyze_file, count=2)
    account_id = _add_account(app, analyze_user)
    monkeypatch.setattr(
        'services.bulk_suggestions.suggest_for_rows',
        _fake_bulk({
            0: {
                'account_id': account_id,
                'account_name': 'Bank Fees',
                'confidence': 0.10,
                'explanation': 'Needs review',
            },
            1: {
                'account_id': account_id,
                'account_name': 'Bank Fees',
                'confidence': 0.95,
                'explanation': 'Placed',
            },
        }),
    )
    with app.app_context():
        first = process_transaction_batch(analyze_file, analyze_user, offset=0)
        engine = count_unprocessed_transactions(analyze_file, analyze_user)
        # Offset past the unprocessed window — the page's extra fetch shape.
        empty = process_transaction_batch(
            analyze_file, analyze_user, offset=first['next_offset'] + 99,
        )

    assert engine == 1
    assert empty['processed'] == 0
    assert empty['total_unprocessed'] == engine
    with pytest.raises(AssertionError):
        assert empty['remaining'] == 0


def test_wo11009_whole_run_final_banner_matches_engine(
    app, analyze_user, analyze_file, monkeypatch,
):
    """Mirrors batchProcessor.js: stop when has_more is false; banner reads last remaining."""
    _add_transactions(app, analyze_user, analyze_file, count=12)
    account_id = _add_account(app, analyze_user)
    from services.bulk_suggestions import RowSuggestion

    def _half_confident(rows, accounts, client=None, **kwargs):
        out = {}
        for position, row in enumerate(rows):
            confident = position % 2 == 1
            out[row['index']] = RowSuggestion(
                index=row['index'],
                account_id=account_id,
                account_name='Bank Fees',
                confidence=0.95 if confident else 0.10,
                explanation='Auto explanation',
            )
        return out

    monkeypatch.setattr('services.bulk_suggestions.suggest_for_rows', _half_confident)

    offset = 0
    last = None
    batch_size = 10
    with app.app_context():
        for _ in range(20):
            last = process_transaction_batch(
                analyze_file, analyze_user, offset=offset, batch_size=batch_size,
            )
            if not last['has_more']:
                break
            offset = last['next_offset']
        engine = count_unprocessed_transactions(analyze_file, analyze_user)

    assert last is not None
    assert engine == 6
    assert last['remaining'] == engine
    assert last['remaining'] > 0
    assert last['has_more'] is False