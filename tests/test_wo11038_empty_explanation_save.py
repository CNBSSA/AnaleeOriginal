"""Work #11038 — saving an account with an empty explanation must not 500.

Repro: account dropdown auto-save posts explanation '' when the textarea is
blank; _save_accountant_explanation clears provenance and must persist '' not
None (NOT NULL on transaction.explanation_source).
"""
from datetime import datetime

import pytest

pytest.importorskip("flask_sqlalchemy")

from models import Account, Transaction, UploadedFile, User, db


def _seed(app, *, explanation='', explanation_source=''):
    with app.app_context():
        user = User(username='wo11038', email='wo11038@x.test', subscription_status='active')
        user.set_password('pw12345!')
        db.session.add(user)
        db.session.commit()

        account = Account(link='ca.810.002', name='Bank Savings', category='Assets', user_id=user.id)
        other = Account(link='i.100.001', name='Sales', category='Income', user_id=user.id)
        uploaded = UploadedFile(filename='stmt.csv', user_id=user.id, upload_date=datetime.utcnow())
        db.session.add_all([account, other, uploaded])
        db.session.commit()

        txn = Transaction(
            date=datetime(2026, 3, 1),
            description='Card purchase',
            amount=-150.0,
            user_id=user.id,
            file_id=uploaded.id,
            explanation=explanation,
            explanation_source=explanation_source,
        )
        db.session.add(txn)
        db.session.commit()
        return user.id, account.id, other.id, txn.id


def _payload(response):
    if isinstance(response, tuple):
        return response[0].get_json(), response[1]
    return response.get_json(), response.status_code


def test_save_transaction_account_only_empty_explanation_succeeds(canary_app):
    """Regression for defect register Analee row 40 / Work #11038."""
    user_id, _bank_id, income_id, txn_id = _seed(canary_app)

    from flask_login import login_user
    from routes import save_transaction

    with canary_app.test_request_context(
            f'/analyze/save-transaction/{txn_id}', method='POST',
            json={'account_id': income_id, 'explanation': ''}):
        login_user(db.session.get(User, user_id))
        body, status = _payload(save_transaction(txn_id))

    assert status == 200, body
    assert body.get('success') is True

    with canary_app.app_context():
        saved = db.session.get(Transaction, txn_id)
        assert saved.account_id == income_id
        assert saved.explanation == ''
        assert saved.explanation_source == ''


def test_update_explanation_clear_does_not_store_none(canary_app):
    """update_explanation uses the same helper when clearing a line."""
    user_id, _bank_id, income_id, txn_id = _seed(
        canary_app, explanation='Old note', explanation_source='accountant')

    from flask_login import login_user
    from routes import update_explanation

    with canary_app.test_request_context('/update_explanation', method='POST',
                                         json={'transaction_id': txn_id,
                                               'explanation': '',
                                               'description': 'Card purchase'}):
        login_user(db.session.get(User, user_id))
        body, status = _payload(update_explanation())

    assert status == 200, body
    assert body.get('success') is True

    with canary_app.app_context():
        saved = db.session.get(Transaction, txn_id)
        assert saved.explanation == ''
        assert saved.explanation_source == ''