"""Shared fence gate probes for WO-11015 shipped-code mutation runs (not pytest collection)."""
from __future__ import annotations

from typing import Callable

RIVERSIDE_FENCED_SNIPPET = (
    'Totals in R5,471.10 out R1,533.33 net R3,937.77\n'
    '```\n'
    'Nov In R1,000.00 | Out R200.00 | Net R800.00\n'
    'Dec In R4,471.10 | Out R1,333.33 | Net R3,137.77\n'
    '```\n'
)

CLOSER_EDGE_CASES: list[tuple[str, str, str]] = [
    (
        'shorter_marker_not_closer',
        '`````\ninner line\n````\nafter\n',
        'inner line\n````\nafter\n',
    ),
    (
        'other_fence_char_not_closer',
        '```\ninner\n~~~\n',
        'inner\n~~~\n',
    ),
    (
        'trailing_text_on_closer_not_closer',
        '```\ninner\n```note\n',
        'inner\n```note\n',
    ),
]

INNER_MARKER_CASES: list[tuple[str, str, str]] = [
    (
        'inner_triple_backtick_line',
        '```\n```\nvisible\n```\n',
        'visible\n',
    ),
    (
        'inner_double_backtick_preserved',
        '```\n``\n```\n',
        '``\n',
    ),
]


def run_fence_gate_probes(plain_fn: Callable[[str], str]) -> dict[str, str]:
    """Return probe name → error message for each failed probe (empty dict = all green)."""
    failures: dict[str, str] = {}

    def fail(name: str, msg: str) -> None:
        failures[name] = msg

    out = plain_fn(RIVERSIDE_FENCED_SNIPPET)
    if '```' in out:
        fail('riverside_fenced_snippet', 'fence markers survived')
    if 'Nov In R1,000.00 | Out R200.00 | Net R800.00' not in out:
        fail('riverside_fenced_snippet', 'monthly pipe line missing')

    raw_table = (
        '```\n'
        '| Cat | Amt |\n'
        '| --- | --- |\n'
        '| Lease Rental - Premises | R1,111.11 |\n'
        '```\n'
    )
    table_out = plain_fn(raw_table)
    if '|' in table_out or '---' in table_out:
        fail('table_inside_fence', 'table punctuation survived fence path')
    if 'Lease Rental - Premises R1,111.11' not in table_out:
        fail('table_inside_fence', 'expected plain table cells missing')

    bq_raw = '> ```\n> fenced body R1.00\n> ```\n'
    bq_out = plain_fn(bq_raw)
    if bq_out != 'fenced body R1.00\n':
        fail('blockquote_fenced_inner', f'expected exact peeled inner, got {bq_out!r}')
    if bq_out.strip() == '':
        fail('blockquote_fenced_inner', 'inner collapsed to empty')

    for probe_id, raw, expected in CLOSER_EDGE_CASES + INNER_MARKER_CASES:
        got = plain_fn(raw)
        if got != expected:
            fail(probe_id, f'expected {expected!r}, got {got!r}')

    unclosed = '```\ninside line\nAfter fence narrative R3,937.77\n'
    unclosed_out = plain_fn(unclosed)
    if 'After fence narrative R3,937.77' not in unclosed_out:
        fail('unclosed_keeps_following_narrative', 'narrative after unclosed fence lost')

    tilde_raw = '~~~\ntilde fenced\n~~~\n'
    if '~~~' in plain_fn(tilde_raw):
        fail('tilde_fence', 'tilde fence markers survived')

    info_raw = '```python\nimport os\n```\n'
    info_out = plain_fn(info_raw)
    if '```' in info_out:
        fail('info_string_opener', 'info-string fence markers survived')
    if 'import os' not in info_out:
        fail('info_string_opener', 'info-string inner missing')

    indented = '  ```\n  two-space indent\n  ```\n'
    if '```' in plain_fn(indented):
        fail('indented_fence', 'indented fence markers survived')

    longer_close = '`````\nlonger close\n``````\n'
    longer_out = plain_fn(longer_close)
    if longer_out != 'longer close\n':
        fail(
            'longer_closer_must_allow_extra_length',
            f'expected only inner line, got {longer_out!r}',
        )

    return failures


# Keith Gate 1: which probes must RED per shipped-code mutant (survivors = shorter-closes, any-char).
MUTANT_EXPECTED_RED: dict[str, tuple[str, ...]] = {
    'disable_fence_strip': ('riverside_fenced_snippet',),
    'exact_length_closer_only': ('longer_closer_must_allow_extra_length',),
    'no_tilde_fences': ('tilde_fence',),
    'no_blockquote_fence_peel': ('blockquote_fenced_inner',),
    'no_indented_fence': ('indented_fence',),
    'unclosed_swallows_narrative': ('unclosed_keeps_following_narrative',),
    'reject_info_string_fence': ('info_string_opener',),
    'any_character_closes_fence': ('other_fence_char_not_closer',),
    'shorter_marker_closes_fence': ('shorter_marker_not_closer',),
}

MUTANT_API_PROBE = 'api_sanitizer_skips_fence'
MUTANT_SESSION_PROBE = 'session_sanitizer_skips_fence'