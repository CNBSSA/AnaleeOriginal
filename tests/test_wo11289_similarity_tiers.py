"""Work #11289 — history matching gains the Chairman's similarity tiers.

The Chairman's design parameters (6 Dec 2026): *"There was a percentage of
similarities: 75% direct similarities and 85% semantics similarities."*

Before this order the history leg was EXACT after normalisation, so a payee
worded slightly differently next month ("Checkers Sandton City" after
"Checkers Sandton") missed the practice's own precedent and fell through to the
paid AI leg. These tests pin the two similarity routes and — more importantly —
the safeguards that stop a 75% text score from filing one payee under another
payee's account.
"""
from datetime import datetime

import pytest

pytest.importorskip("flask_sqlalchemy")

from models import Account, Transaction, UploadedFile, User, db
from services import history_matching as hm
from services.history_matching import HistoryEntry, build_history_index, match_rows


class _Acct:
    """A stand-in chart account for the pure (no database) tests."""

    def __init__(self, id, name, category):
        self.id, self.name, self.category = id, name, category


GROCERIES = _Acct(11, 'Groceries', 'Expenses')
FUEL = _Acct(12, 'Motor Vehicle Fuel', 'Expenses')
MEDICAL = _Acct(13, 'Medical Aid', 'Expenses')
INSURANCE = _Acct(14, 'Insurance', 'Expenses')
SALES = _Acct(15, 'Sales', 'Income')
ACCOUNTS = [GROCERIES, FUEL, MEDICAL, INSURANCE, SALES]


def _entry(key, account, times=3, explanation='Settled practice'):
    return HistoryEntry(
        key=key,
        account_counts={account.id: times},
        account_names={account.id: account.name},
        explanation=explanation,
        total=times,
    )


def _index(*entries):
    return {entry.key: entry for entry in entries}


def _row(description, amount=-100.0, index=0):
    return {'index': index, 'description': description, 'amount': amount}


# --- (a) direct route: a reworded payee above 75% matches history ----------

def test_branch_variant_above_75_matches_history_without_ai():
    """'Checkers Sandton City' next month is the same payee as 'Checkers Sandton'."""
    index = _index(_entry('card purchase checkers sandton', GROCERIES,
                          explanation='Groceries for the office'))

    matches = match_rows(
        [_row('Card Purchase Checkers Sandton City 4410')], index, ACCOUNTS)

    assert 0 in matches, "a branch variant of a known payee was not recognised"
    assert matches[0].account_id == GROCERIES.id
    assert matches[0].confidence >= 0.85, "an unambiguous similarity match must clear the gate"
    assert matches[0].explanation == 'Groceries for the office'
    assert matches[0].match_type == 'direct'
    assert matches[0].similarity >= 0.75
    assert matches[0].matched_key == 'card purchase checkers sandton'


def test_spelling_variant_matches_history():
    index = _index(_entry('magtape credit medihelp', MEDICAL))
    matches = match_rows([_row('Magtape Credit Medi Help 0099', amount=-2500.0)],
                         index, ACCOUNTS)
    assert 0 in matches
    assert matches[0].account_id == MEDICAL.id
    assert matches[0].match_type == 'direct'


def test_exact_match_keeps_its_own_ladder_and_label():
    """The exact route is unchanged: same confidence, labelled 'exact'."""
    index = _index(_entry('card purchase checkers sandton', GROCERIES, times=4))
    matches = match_rows([_row('Card Purchase Checkers Sandton 9987')], index, ACCOUNTS)
    assert matches[0].confidence >= 0.95
    assert matches[0].match_type == 'exact'


# --- (b) below 75% does not match on the direct route ----------------------

def test_payee_below_75_does_not_match_direct():
    index = _index(_entry('card purchase checkers sandton', GROCERIES))
    matches = match_rows([_row('Debit Order Outsurance Premium')], index, ACCOUNTS)
    assert matches == {}, "an unrelated payee must fall through, not be matched"


def test_direct_similarity_threshold_is_the_chairmans_number():
    assert hm.DIRECT_SIMILARITY_THRESHOLD == 0.75
    assert hm.SEMANTIC_SIMILARITY_THRESHOLD == 0.85


# --- safeguard: shared bank boilerplate is not a payee match ---------------

def test_different_payees_sharing_bank_boilerplate_do_not_match():
    """'card purchase engen sandton' scores above 0.75 against 'card purchase
    checkers sandton' on raw text, yet it is a different payee. Fuel must never
    be filed under Groceries because the two narrations share a prefix."""
    index = _index(_entry('card purchase checkers sandton', GROCERIES))
    matches = match_rows([_row('Card Purchase Engen Sandton 5521')], index, ACCOUNTS)
    assert matches == {}, "a different merchant was filed under another payee's account"


def test_same_supplier_different_product_is_not_matched_across():
    index = _index(_entry('debit order discovery health', MEDICAL))
    matches = match_rows([_row('Debit Order Discovery Life 7781')], index, ACCOUNTS)
    assert matches == {}, "Discovery Life is not Discovery Health"


# --- (d) + safeguard: ambiguity is surfaced, never auto-applied ------------

def test_similarity_match_against_a_split_payee_is_surfaced_not_applied():
    split = HistoryEntry(
        key='card purchase checkers sandton',
        account_counts={GROCERIES.id: 5, FUEL.id: 4},
        account_names={GROCERIES.id: 'Groceries', FUEL.id: 'Motor Vehicle Fuel'},
        explanation='Mixed use', total=9)
    matches = match_rows(
        [_row('Card Purchase Checkers Sandton City 4410')], _index(split), ACCOUNTS)
    assert 0 in matches, "a split payee should still be surfaced for the accountant"
    assert matches[0].confidence < 0.85, "a split payee must never be auto-applied"


def test_candidates_pointing_to_different_accounts_are_surfaced_not_applied():
    """Two known payees both resemble the row but were filed differently."""
    index = _index(
        _entry('card purchase checkers sandton', GROCERIES),
        _entry('card purchase checkers sandton city', FUEL),
    )
    matches = match_rows(
        [_row('Card Purchase Checkers Sandton Cty 1200')], index, ACCOUNTS)
    assert 0 in matches
    assert matches[0].confidence < 0.85, "conflicting candidates must go to a person"


def test_similarity_never_files_money_in_to_an_expense_account():
    index = _index(_entry('card purchase checkers sandton', GROCERIES))
    matches = match_rows(
        [_row('Card Purchase Checkers Sandton City 4410', amount=250.0)],
        index, ACCOUNTS)
    assert matches == {}, "a refund (money in) must not reuse an Expenses precedent"


# --- (c) semantic route: 85%, model-judged, over distinct payee keys -------

class _Reply:
    def __init__(self, text):
        self.content = [type('Block', (), {'text': text})()]


class _FakeClient:
    """Records every call so a test can prove how many were made."""

    def __init__(self, text):
        self.calls = []
        self._text = text
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _Reply(self._text)


@pytest.fixture
def semantic_on(monkeypatch):
    monkeypatch.setenv('ANALEE_SEMANTIC_HISTORY', '1')
    hm.clear_semantic_cache()
    yield
    hm.clear_semantic_cache()


def test_semantic_match_at_85_matches_history(semantic_on):
    index = _index(_entry('city johannesburg municipal account', INSURANCE,
                          explanation='Rates and water'))
    client = _FakeClient('[{"i": 0, "known": "city johannesburg municipal account", "score": 0.91}]')

    matches = hm.semantic_match_rows(
        [_row('COJ Rates And Taxes 220011')], index, ACCOUNTS, client=client)

    assert 0 in matches
    assert matches[0].account_id == INSURANCE.id
    assert matches[0].match_type == 'semantic'
    assert matches[0].similarity == pytest.approx(0.91)
    assert matches[0].confidence >= 0.85
    assert len(client.calls) == 1, "the semantic route must be ONE call per batch"


def test_semantic_match_below_85_does_not_match(semantic_on):
    index = _index(_entry('city johannesburg municipal account', INSURANCE))
    client = _FakeClient('[{"i": 0, "known": "city johannesburg municipal account", "score": 0.84}]')
    matches = hm.semantic_match_rows(
        [_row('COJ Rates And Taxes 220011')], index, ACCOUNTS, client=client)
    assert matches == {}, "0.84 is below the Chairman's 85% semantic threshold"


def test_semantic_route_is_dark_by_default(monkeypatch):
    """No flag, no call: this route spends AI credit, so it ships OFF."""
    monkeypatch.delenv('ANALEE_SEMANTIC_HISTORY', raising=False)
    hm.clear_semantic_cache()
    index = _index(_entry('city johannesburg municipal account', INSURANCE))
    client = _FakeClient('[{"i": 0, "known": "city johannesburg municipal account", "score": 0.99}]')
    matches = hm.semantic_match_rows(
        [_row('COJ Rates And Taxes 220011')], index, ACCOUNTS, client=client)
    assert matches == {}
    assert client.calls == [], "the semantic route made an AI call while switched off"


def test_semantic_route_never_guesses_offline(semantic_on, monkeypatch):
    import nlp_utils
    monkeypatch.setattr(nlp_utils, 'get_claude_client', lambda: None)
    index = _index(_entry('city johannesburg municipal account', INSURANCE))
    matches = hm.semantic_match_rows(
        [_row('COJ Rates And Taxes 220011')], index, ACCOUNTS)
    assert matches == {}


def test_semantic_match_naming_an_unknown_key_is_discarded(semantic_on):
    """The model may only point at a payee this practice really has on file."""
    index = _index(_entry('city johannesburg municipal account', INSURANCE))
    client = _FakeClient('[{"i": 0, "known": "eskom holdings", "score": 0.97}]')
    matches = hm.semantic_match_rows(
        [_row('COJ Rates And Taxes 220011')], index, ACCOUNTS, client=client)
    assert matches == {}, "a payee the practice never filed was accepted as precedent"


def test_semantic_match_against_a_split_payee_is_surfaced_not_applied(semantic_on):
    split = HistoryEntry(
        key='city johannesburg municipal account',
        account_counts={INSURANCE.id: 5, FUEL.id: 4},
        account_names={INSURANCE.id: 'Insurance', FUEL.id: 'Motor Vehicle Fuel'},
        total=9)
    client = _FakeClient('[{"i": 0, "known": "city johannesburg municipal account", "score": 0.95}]')
    matches = hm.semantic_match_rows(
        [_row('COJ Rates And Taxes 220011')], _index(split), ACCOUNTS, client=client)
    assert 0 in matches
    assert matches[0].confidence < 0.85


def test_semantic_asks_once_per_distinct_payee_and_caches(semantic_on):
    """Cost discipline: distinct payee keys, not rows; a repeat costs nothing."""
    index = _index(_entry('city johannesburg municipal account', INSURANCE))
    client = _FakeClient('[{"i": 0, "known": "city johannesburg municipal account", "score": 0.9}]')
    rows = [_row('COJ Rates And Taxes 220011', index=0),
            _row('COJ Rates And Taxes 220012', index=1)]

    first = hm.semantic_match_rows(rows, index, ACCOUNTS, client=client)
    assert set(first) == {0, 1}, "both rows share one payee key and one answer"
    prompt = client.calls[0]['messages'][0]['content']
    assert prompt.count('coj rates taxes') == 1, "the payee key was sent once per row, not once"

    again = hm.semantic_match_rows(rows, index, ACCOUNTS, client=client)
    assert set(again) == {0, 1}
    assert len(client.calls) == 1, "a payee already judged was sent to the model again"


def test_a_failed_semantic_call_is_not_remembered_as_no_match(semantic_on):
    """An outage must not teach the cache that a payee has no precedent."""
    index = _index(_entry('city johannesburg municipal account', INSURANCE))
    rows = [_row('COJ Rates And Taxes 220011')]

    class _Broken:
        messages = None

        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            raise RuntimeError('service unavailable')

    assert hm.semantic_match_rows(rows, index, ACCOUNTS, client=_Broken()) == {}

    client = _FakeClient('[{"i": 0, "known": "city johannesburg municipal account", "score": 0.9}]')
    matches = hm.semantic_match_rows(rows, index, ACCOUNTS, client=client)
    assert 0 in matches, "the payee was never judged, yet it was cached as unmatched"


# --- the batch path: decided by history, no AI call, and it says why -------

@pytest.fixture
def practice(app):
    with app.app_context():
        user = User(username='sim', email='sim@x.test', subscription_status='active')
        user.set_password('pw12345!')
        db.session.add(user)
        db.session.commit()

        bank = Account(link='ca.810.001', name='Bank Cheque Account 1',
                       category='Assets', user_id=user.id)
        groceries = Account(link='e.400.000', name='Groceries',
                            category='Expenses', user_id=user.id)
        old_file = UploadedFile(filename='jan.pdf', user_id=user.id,
                                upload_date=datetime(2026, 1, 31))
        new_file = UploadedFile(filename='feb.pdf', user_id=user.id,
                                upload_date=datetime(2026, 2, 28))
        db.session.add_all([bank, groceries, old_file, new_file])
        db.session.commit()

        db.session.add_all([
            Transaction(date=datetime(2026, 1, 5),
                        description='Card Purchase Checkers Sandton 4021',
                        amount=-410.0, user_id=user.id, file_id=old_file.id,
                        account_id=groceries.id, explanation='Office groceries',
                        explanation_source='accountant'),
            Transaction(date=datetime(2026, 1, 19),
                        description='Card Purchase Checkers Sandton 9987',
                        amount=-380.0, user_id=user.id, file_id=old_file.id,
                        account_id=groceries.id, explanation='Office groceries',
                        explanation_source='accountant'),
            # Next month's statement: the branch is worded differently.
            Transaction(date=datetime(2026, 2, 6),
                        description='Card Purchase Checkers Sandton City 1177',
                        amount=-455.0, user_id=user.id, file_id=new_file.id,
                        account_id=bank.id),
        ])
        db.session.commit()
        return {'user_id': user.id, 'groceries': groceries.id, 'new_file': new_file.id}


def test_batch_decides_a_reworded_payee_from_history_without_an_ai_call(
        app, practice, monkeypatch):
    from services import bulk_suggestions
    from services.analyze_processing import process_transaction_batch

    ai_calls = []

    def _no_ai(*args, **kwargs):
        ai_calls.append(args)
        return {}

    monkeypatch.setattr(bulk_suggestions, 'suggest_for_rows', _no_ai)
    monkeypatch.delenv('ANALEE_SEMANTIC_HISTORY', raising=False)

    with app.app_context():
        payload = process_transaction_batch(practice['new_file'], practice['user_id'])
        row = Transaction.query.filter_by(file_id=practice['new_file']).one()
        assert row.account_id == practice['groceries'], \
            "the reworded payee was not filed the way the practice filed it last month"
        assert (row.explanation or '') == 'Office groceries'

    assert ai_calls == [], "a row decided by history must never reach the AI leg"
    assert payload['applied'] == 1
    assert payload['from_history'] == 1
    suggestion = payload['results'][0]['suggestion']
    assert suggestion['source'] == 'history'
    assert suggestion['match'] == 'direct'
    assert suggestion['similarity'] >= 0.75
    assert suggestion['matched_payee'] == 'card purchase checkers sandton'
