"""History-first matching — reuse what this practice already decided.

For a bookkeeping practice the strongest predictor of how a line should be
filed is not a model: it is *what the same payee was filed under last month*.
That signal is free, instant, deterministic, and it compounds — every row the
accountant completes makes the next statement more automatic.

This module builds an index of the user's already-completed rows and matches
new rows against it **before** any AI call is made, so a recurring payee costs
nothing and cannot be re-interpreted differently each month.

How a description is matched
----------------------------
SA bank narrations carry a stable payee plus per-transaction noise::

    "Magtape Credit Medihelp Smh0363383 20210204"
    "Card Purchase Checkers Sandton 4021"

:func:`normalize_description` drops every token containing a digit (references,
card fragments, dates, branch codes) and lowercases the rest, leaving
``"magtape credit medihelp"`` — the part that actually identifies the payee.
Exact match on that key is an O(1) dict lookup, not the O(n) SequenceMatcher
scan the old Recall did on every keystroke.

Similarity tiers (Work #11289 — the Chairman's parameters, 6 Dec 2026)
---------------------------------------------------------------------
*"There was a percentage of similarities: 75% direct similarities and 85%
semantics similarities."* Exact match stays first. A row that misses it is then
tried on two routes, in order:

* **Direct, >= 75%** — text similarity between the row's payee key and a known
  payee key (``difflib.SequenceMatcher``). Whole-narration similarity is
  dominated by bank boilerplate ("card purchase ... sandton"), so a candidate
  must also be *token-compatible*: every word of the shorter key needs a close
  partner in the other. That is what stops Engen being filed under Checkers.
* **Semantic, >= 85%** — the model's judgement of which known payee an unknown
  one is, asked ONCE per batch over the distinct payee keys (never per row) and
  cached. It spends AI credit, so it ships dark behind
  ``ANALEE_SEMANTIC_HISTORY`` and never guesses offline.

A similarity match is only ever *offered* just above the auto-apply gate, never
above the matched payee's own confidence, and never when the candidates
disagree about the account.

Ambiguity is refused, not averaged
----------------------------------
If the same payee has historically been filed to more than one account, the
match is only trusted when one account clearly dominates. A genuinely split
payee (a card used for two purposes) returns a low confidence so the caller
leaves it for the accountant instead of silently picking the more common one.
"""
from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

from models import Transaction, db
from services.bulk_suggestions import RowSuggestion, _wrong_direction

logger = logging.getLogger(__name__)

#: Rows whose payee has been seen this many times, always filed the same way,
#: are treated as settled practice.
_REPEAT_CONFIDENCE = 0.97
#: Seen once before, unambiguous.
_SINGLE_CONFIDENCE = 0.90
#: Seen several times but not always the same account; one account dominates.
_DOMINANT_CONFIDENCE = 0.86
#: Share of occurrences one account needs before it counts as dominant.
_DOMINANCE_RATIO = 0.8
#: Genuinely split payee — surfaced, never auto-applied.
_AMBIGUOUS_CONFIDENCE = 0.40

#: The Chairman's parameters (Work #11289): a payee worded at least this much
#: like a known payee, by text, is the same payee.
DIRECT_SIMILARITY_THRESHOLD = 0.75
#: ...and at least this much like it by meaning (the model's judgement).
SEMANTIC_SIMILARITY_THRESHOLD = 0.85
#: What a similarity match is offered at: just above the caller's 0.85
#: auto-apply gate, and never above the matched payee's own confidence. A
#: near-match is good evidence, not settled practice.
_SIMILAR_CONFIDENCE = 0.86
#: Each word of the shorter key needs a partner at least this close.
_TOKEN_SIMILARITY = 0.75
#: Known payees put in one semantic prompt (most-used first).
MAX_KNOWN_KEYS_IN_PROMPT = 300
_SEMANTIC_FLAG = 'ANALEE_SEMANTIC_HISTORY'
_SEMANTIC_REPLY_TOKENS = 2000
#: Answers remembered in this process before the cache is emptied.
_SEMANTIC_CACHE_LIMIT = 5000

#: A key shorter than this is too generic to identify a payee ("payment", "fee").
_MIN_KEY_LENGTH = 4

_NOISE_TOKENS = frozenset({
    'the', 'and', 'for', 'ref', 'reference', 'payment', 'pmt', 'trf', 'transfer',
})


def normalize_description(text: Optional[str]) -> str:
    """Reduce a bank narration to the part that identifies the payee.

    Drops tokens containing digits (reference numbers, dates, card fragments)
    and generic noise words, lowercases, and collapses whitespace. Returns ''
    when nothing identifying survives, which callers must treat as "no key".
    """
    if not text:
        return ''
    cleaned = re.sub(r'[^\w\s]', ' ', str(text).lower())
    tokens = []
    for token in cleaned.split():
        if any(ch.isdigit() for ch in token):
            continue
        if token in _NOISE_TOKENS:
            continue
        if len(token) < 2:
            continue
        tokens.append(token)
    key = ' '.join(tokens).strip()
    return key if len(key) >= _MIN_KEY_LENGTH else ''


@dataclass
class HistoryEntry:
    """What the practice has previously done with one payee."""
    key: str
    account_counts: Dict[int, int] = field(default_factory=dict)
    account_names: Dict[int, str] = field(default_factory=dict)
    explanation: str = ''
    total: int = 0

    def verdict(self) -> tuple[Optional[int], Optional[str], float]:
        """(account_id, account_name, confidence) for this payee."""
        if not self.account_counts:
            return None, None, 0.0
        best_id, best_count = max(self.account_counts.items(), key=lambda kv: kv[1])
        name = self.account_names.get(best_id)

        if len(self.account_counts) == 1:
            confidence = _REPEAT_CONFIDENCE if best_count > 1 else _SINGLE_CONFIDENCE
            return best_id, name, confidence

        if best_count / self.total >= _DOMINANCE_RATIO:
            return best_id, name, _DOMINANT_CONFIDENCE

        # Genuinely split: surface the most common one but well below any
        # sane auto-apply gate, so a human decides.
        return best_id, name, _AMBIGUOUS_CONFIDENCE


def build_history_index(
    user_id: int,
    exclude_file_id: Optional[int] = None,
) -> Dict[str, HistoryEntry]:
    """Index this user's completed rows by normalised payee.

    Only rows carrying BOTH an account and an explanation count as settled
    practice. One query builds the whole index, so a batch pays for it once.
    ``exclude_file_id`` keeps the statement being processed from teaching
    itself off its own half-finished rows.
    """
    query = (
        db.session.query(
            Transaction.description,
            Transaction.account_id,
            Transaction.explanation,
        )
        .filter(
            Transaction.user_id == user_id,
            Transaction.account_id.isnot(None),
            Transaction.explanation.isnot(None),
            Transaction.explanation != '',
        )
    )
    if exclude_file_id is not None:
        query = query.filter(
            (Transaction.file_id.is_(None)) | (Transaction.file_id != exclude_file_id))

    index: Dict[str, HistoryEntry] = {}
    names = _account_names(user_id)

    for description, account_id, explanation in query.all():
        key = normalize_description(description)
        if not key:
            continue
        entry = index.get(key)
        if entry is None:
            entry = HistoryEntry(key=key)
            index[key] = entry
        entry.total += 1
        entry.account_counts[account_id] = entry.account_counts.get(account_id, 0) + 1
        if account_id in names:
            entry.account_names[account_id] = names[account_id]
        if not entry.explanation and explanation:
            entry.explanation = explanation.strip()[:500]

    logger.info("History index for user %s: %d distinct payee(s)", user_id, len(index))
    return index


def _account_names(user_id: int) -> Dict[int, str]:
    from models import Account
    return {
        account.id: account.name
        for account in Account.query.filter_by(user_id=user_id).all()
    }


def _account_lookup(
    accounts: Optional[Sequence],
    account_id: int,
    cache: Dict[int, Any],
) -> Any:
    if account_id in cache:
        return cache[account_id]
    if accounts is not None:
        for account in accounts:
            if account.id == account_id:
                cache[account_id] = account
                return account
    from models import Account
    account = Account.query.get(account_id)
    if account is not None:
        cache[account_id] = account
    return account


@dataclass
class HistorySuggestion(RowSuggestion):
    """A history match, with how it was reached.

    Same shape as the AI suggester's :class:`RowSuggestion` (the caller merges
    the two), plus the route that decided it so the accountant can see WHY a
    row was filled: ``exact``, ``direct`` (text similarity) or ``semantic``.
    """
    match_type: str = 'exact'
    similarity: float = 1.0
    matched_key: str = ''


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def direct_similarity(key: str, other: str) -> float:
    """Text similarity of two normalised payee keys, 0.0 to 1.0."""
    if not key or not other:
        return 0.0
    return _ratio(key, other)


def _tokens_compatible(key: str, other: str) -> bool:
    """True when every word of the shorter key has a close partner in the other.

    A partner is one word, or two adjacent words read as one ("medi help" for
    "medihelp"). Each word of the longer key is used at most once. This is the
    guard against bank boilerplate: "card purchase engen sandton" scores above
    0.75 against "card purchase checkers sandton" as a whole string, but
    "engen" has no partner there, so it is a different payee.
    """
    a, b = key.split(), other.split()
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    used = [False] * len(long_)
    for token in short:
        best_score, best_span = 0.0, None
        for i, candidate in enumerate(long_):
            if used[i]:
                continue
            score = _ratio(token, candidate)
            if score > best_score:
                best_score, best_span = score, (i,)
            if i + 1 < len(long_) and not used[i + 1]:
                joined = _ratio(token, candidate + long_[i + 1])
                if joined > best_score:
                    best_score, best_span = joined, (i, i + 1)
        if best_span is None or best_score < _TOKEN_SIMILARITY:
            return False
        for i in best_span:
            used[i] = True
    return True


def _direct_candidates(
    key: str,
    index: Dict[str, HistoryEntry],
) -> List[Tuple[float, HistoryEntry]]:
    """Known payees at least 75% like ``key`` by text, best first."""
    candidates: List[Tuple[float, HistoryEntry]] = []
    matcher = SequenceMatcher(None)
    matcher.set_seq2(key)
    for known_key, entry in index.items():
        matcher.set_seq1(known_key)
        # The cheap upper bounds first: most payees are nothing alike.
        if matcher.real_quick_ratio() < DIRECT_SIMILARITY_THRESHOLD:
            continue
        if matcher.quick_ratio() < DIRECT_SIMILARITY_THRESHOLD:
            continue
        score = matcher.ratio()
        if score < DIRECT_SIMILARITY_THRESHOLD:
            continue
        if not _tokens_compatible(key, known_key):
            continue
        candidates.append((score, entry))
    candidates.sort(key=lambda pair: (-pair[0], pair[1].key))
    return candidates


def _similarity_suggestion(
    row: Dict[str, Any],
    candidates: Sequence[Tuple[float, HistoryEntry]],
    match_type: str,
    accounts: Optional[Sequence],
    account_cache: Dict[int, Any],
) -> Optional[HistorySuggestion]:
    """Turn similarity candidates into one suggestion, or none.

    The unambiguity guard lives here, for both routes: a near-match is
    auto-applicable only when the matched payee's own history is single-account
    or dominant AND every candidate agrees on the account. Otherwise the row is
    surfaced at the ambiguous confidence, for a person to decide.
    """
    verdicts = []
    for score, entry in candidates:
        account_id, account_name, confidence = entry.verdict()
        if account_id is None:
            continue
        verdicts.append((score, entry, account_id, account_name, confidence))
    if not verdicts:
        return None

    score, entry, account_id, account_name, confidence = verdicts[0]
    account = _account_lookup(accounts, account_id, account_cache)
    if account is not None and _wrong_direction(row, account):
        logger.info(
            "History %s match refused for %r: wrong direction for amount %s",
            match_type, account_name, row.get('amount'),
        )
        return None

    candidates_disagree = len({v[2] for v in verdicts}) > 1
    if candidates_disagree:
        offered = _AMBIGUOUS_CONFIDENCE
    else:
        # Never above the matched payee's own confidence: a genuinely split
        # payee (0.40) stays surfaced, never auto-applied.
        offered = min(confidence, _SIMILAR_CONFIDENCE)

    return HistorySuggestion(
        index=row['index'],
        account_id=account_id,
        account_name=account_name,
        confidence=offered,
        explanation=entry.explanation,
        match_type=match_type,
        similarity=round(float(score), 4),
        matched_key=entry.key,
    )


def match_rows(
    rows: Sequence[Dict[str, Any]],
    index: Dict[str, HistoryEntry],
    accounts: Optional[Sequence] = None,
):
    """Match rows against the history index.

    Returns ``{row index: HistorySuggestion}`` using the same shape as the AI
    suggester, so the caller can merge the two without special-casing either.
    Rows with no history match are simply absent.

    Exact match on the payee key first; a row that misses it is tried on the
    direct-similarity route (>= 75%, Work #11289). The semantic route is a
    separate call, :func:`semantic_match_rows`, because it costs an AI call.

    When the historical account would violate the same direction rule as the AI
    path (work order #33), the match is skipped so the row can fall through to
    ``suggest_for_rows``.
    """
    matches = {}
    if not index:
        return matches

    account_cache: Dict[int, Any] = {}
    direct_cache: Dict[str, List[Tuple[float, HistoryEntry]]] = {}

    for row in rows:
        key = normalize_description(row.get('description'))
        if not key:
            continue
        entry = index.get(key)
        if entry is None:
            if key not in direct_cache:
                direct_cache[key] = _direct_candidates(key, index)
            suggestion = _similarity_suggestion(
                row, direct_cache[key], 'direct', accounts, account_cache)
            if suggestion is not None:
                matches[row['index']] = suggestion
            continue
        account_id, account_name, confidence = entry.verdict()
        if account_id is None:
            continue
        account = _account_lookup(accounts, account_id, account_cache)
        if account is not None and _wrong_direction(row, account):
            logger.info(
                "History match refused for %r: wrong direction for amount %s",
                account_name, row.get('amount'),
            )
            continue
        matches[row['index']] = HistorySuggestion(
            index=row['index'],
            account_id=account_id,
            account_name=account_name,
            confidence=confidence,
            explanation=entry.explanation,
            match_type='exact',
            similarity=1.0,
            matched_key=entry.key,
        )
    return matches


# --- semantic route --------------------------------------------------------

_SEMANTIC_PROMPT = """You are matching payee names from South African bank statements.

Below are payees this bookkeeping practice has ALREADY filed (the known list),
and new payee names it has not seen in exactly this wording. For each new
payee, decide whether it is the SAME payee as one on the known list — the same
supplier, customer, institution or kind of charge, worded differently (an
abbreviation, a trading name, a branch, a different bank's wording).

Known payees (answer ONLY with these exact strings):
{known}

New payees:
{unknown}

Respond with JSON ONLY — no markdown fences, no commentary — exactly this shape:
[
  {{"i": <the new payee number>,
    "known": "<the exact known payee string, or null if none is the same payee>",
    "score": <0.0 to 1.0 — how sure you are it is the SAME payee>}}
]

Rules:
- Copy the known payee string exactly as printed. Never invent one.
- A different supplier in the same line of business is NOT the same payee.
- If you are not sure, answer null with a low score. Do not guess.
- Return one object for EVERY new payee number listed.
"""

#: (unknown key, signature of the known list) -> (known key, score) or None.
_semantic_cache: Dict[Tuple[str, int], Optional[Tuple[str, float]]] = {}


def clear_semantic_cache() -> None:
    _semantic_cache.clear()


def semantic_history_enabled() -> bool:
    """The semantic route spends AI credit, so it is OFF unless switched on."""
    return (os.environ.get(_SEMANTIC_FLAG, '0') or '0').strip().lower() in (
        '1', 'true', 'yes')


def _ask_semantic(
    unknown_keys: Sequence[str],
    known_keys: Sequence[str],
    client,
) -> Optional[Dict[str, Tuple[str, float]]]:
    """ONE model call: which known payee, if any, is each unknown payee?

    Returns None when the call itself failed, so the caller does not remember
    "no match" for payees that were never actually judged.
    """
    from config import CLAUDE_MODEL
    from services.bulk_suggestions import _clamp_confidence, _parse_reply

    prompt = _SEMANTIC_PROMPT.format(
        known="\n".join(f"- {key}" for key in known_keys),
        unknown="\n".join(f"{i}. {key}" for i, key in enumerate(unknown_keys)),
    )
    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=_SEMANTIC_REPLY_TOKENS,
            system="You are a meticulous South African bookkeeper.",
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text
    except Exception as exc:
        logger.error("Semantic history call failed (%s: %s)", type(exc).__name__, exc)
        return None

    answers: Dict[str, Tuple[str, float]] = {}
    for item in _parse_reply(text):
        try:
            position = int(item.get('i'))
        except (TypeError, ValueError):
            continue
        if not 0 <= position < len(unknown_keys):
            continue
        named = item.get('known')
        if named in (None, '', 'null'):
            continue
        named = str(named).strip().lower()
        answers[unknown_keys[position]] = (named, _clamp_confidence(item.get('score')))
    return answers


def semantic_match_rows(
    rows: Sequence[Dict[str, Any]],
    index: Dict[str, HistoryEntry],
    accounts: Optional[Sequence] = None,
    client=None,
) -> Dict[int, HistorySuggestion]:
    """Match rows to known payees by MEANING (>= 85%, Work #11289).

    For rows the exact and direct routes did not decide. One AI call covers the
    whole batch and asks about each DISTINCT payee key once; answers are cached,
    so a payee already judged costs nothing. Returns nothing — never a guess —
    when the route is switched off, no AI client is configured, or the call
    fails.
    """
    if not rows or not index or not semantic_history_enabled():
        return {}

    keyed_rows: List[Tuple[Dict[str, Any], str]] = []
    for row in rows:
        key = normalize_description(row.get('description'))
        if key and key not in index:
            keyed_rows.append((row, key))
    if not keyed_rows:
        return {}

    known_keys = [
        entry.key for entry in sorted(
            index.values(), key=lambda entry: (-entry.total, entry.key)
        )[:MAX_KNOWN_KEYS_IN_PROMPT]
    ]
    signature = hash(tuple(known_keys))

    distinct = list(dict.fromkeys(key for _row, key in keyed_rows))
    to_ask = [key for key in distinct if (key, signature) not in _semantic_cache]
    if to_ask:
        if client is None:
            from nlp_utils import get_claude_client
            client = get_claude_client()
        if client is None:
            logger.info("Semantic history skipped: no AI client configured")
            return {}
        answers = _ask_semantic(to_ask, known_keys, client)
        if answers is None:
            return {}
        if len(_semantic_cache) > _SEMANTIC_CACHE_LIMIT:
            _semantic_cache.clear()
        for key in to_ask:
            _semantic_cache[(key, signature)] = answers.get(key)

    matches: Dict[int, HistorySuggestion] = {}
    account_cache: Dict[int, Any] = {}
    for row, key in keyed_rows:
        answer = _semantic_cache.get((key, signature))
        if not answer:
            continue
        known_key, score = answer
        if score < SEMANTIC_SIMILARITY_THRESHOLD:
            continue
        entry = index.get(known_key)
        if entry is None:
            # The model may only point at a payee the practice really filed.
            logger.info("Semantic history named a payee not on file: %r", known_key)
            continue
        suggestion = _similarity_suggestion(
            row, [(score, entry)], 'semantic', accounts, account_cache)
        if suggestion is not None:
            matches[row['index']] = suggestion
    return matches
