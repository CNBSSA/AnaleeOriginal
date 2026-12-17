"""Work #11015 — shipped-code mutations on utils/insights_display.py (Keith Gate 1 #845)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
INSIGHTS_DISPLAY = REPO_ROOT / 'utils' / 'insights_display.py'

_probe_spec = importlib.util.spec_from_file_location(
    'wo11015_fence_probes', TESTS_DIR / 'wo11015_fence_probes.py')
assert _probe_spec and _probe_spec.loader
_probes = importlib.util.module_from_spec(_probe_spec)
_probe_spec.loader.exec_module(_probes)
MUTANT_API_PROBE = _probes.MUTANT_API_PROBE
MUTANT_SESSION_PROBE = _probes.MUTANT_SESSION_PROBE
MUTANT_EXPECTED_RED = _probes.MUTANT_EXPECTED_RED
RIVERSIDE_FENCED_SNIPPET = _probes.RIVERSIDE_FENCED_SNIPPET
run_fence_gate_probes = _probes.run_fence_gate_probes


def _mutant_disable_fence_strip(src: str) -> str:
    old = "    out = _strip_fenced_code_blocks(text)\n"
    new = "    out = text  # mutant: fence strip disabled\n"
    assert old in src
    return src.replace(old, new, 1)


def _mutant_exact_length_closer_only(src: str) -> str:
    old = "    return char == open_char and length >= open_len and trail == ''\n"
    new = "    return char == open_char and length == open_len and trail == ''\n"
    assert old in src
    return src.replace(old, new, 1)


def _mutant_no_tilde_fences(src: str) -> str:
    old = "    r'(?P<mark>(`{3,}|~{3,}))'\n"
    new = "    r'(?P<mark>`{3,})'\n"
    assert old in src
    return src.replace(old, new, 1)


def _mutant_no_blockquote_fence_peel(src: str) -> str:
    old = "    r'(?P<bq>(?:>\\s*)*)'\n"
    new = "    r'(?P<bq>)'\n"
    assert old in src
    return src.replace(old, new, 1)


def _mutant_no_indented_fence(src: str) -> str:
    old = "    r'^(?P<indent> {0,3})'\n"
    new = "    r'^(?P<indent> )'\n"
    assert old in src
    return src.replace(old, new, 1)


def _mutant_unclosed_swallows_narrative(src: str) -> str:
    old = (
        "        else:\n"
        "            # Unclosed fence: opener dropped; inner lines stay visible plain text.\n"
        "            out_lines.extend(inner)\n"
    )
    new = "        else:\n            pass  # mutant: drop unclosed inner and following lines\n"
    assert old in src
    return src.replace(old, new, 1)


def _mutant_reject_info_string_fence(src: str) -> str:
    old = "        _indent, _bq, open_char, open_len, _open_trail = parsed\n"
    new = (
        "        _indent, _bq, open_char, open_len, open_trail = parsed\n"
        "        if open_trail.strip():  # mutant: reject info-string openers\n"
        "            out_lines.append(lines[idx]); idx += 1; continue\n"
    )
    assert old in src
    return src.replace(old, new, 1)


def _mutant_any_character_closes_fence(src: str) -> str:
    old = "    return char == open_char and length >= open_len and trail == ''\n"
    new = "    return length >= open_len and trail == ''  # mutant: any fence char closes\n"
    assert old in src
    return src.replace(old, new, 1)


def _mutant_shorter_marker_closes_fence(src: str) -> str:
    old = "    return char == open_char and length >= open_len and trail == ''\n"
    new = "    return char == open_char and length <= open_len and trail == ''\n"
    assert old in src
    return src.replace(old, new, 1)


def _mutant_session_sanitizer_skips_fence(src: str) -> str:
    old = "        cleaned['key_insights'] = _plain_insights_key_insights(cleaned.get('key_insights'))\n"
    new = (
        "        cleaned['key_insights'] = cleaned.get('key_insights')  "
        "# mutant: session key_insights bypass\n"
    )
    assert old in src
    return src.replace(old, new, 1)


def _mutant_api_sanitizer_skips_fence(src: str) -> str:
    old = "                ins[key] = plain_insights_text(ins[key])\n"
    new = "                ins[key] = ins[key]  # mutant: API bypass plain_insights_text\n"
    assert old in src
    return src.replace(old, new, 1)


_MUTANT_BUILDERS = {
    'disable_fence_strip': _mutant_disable_fence_strip,
    'exact_length_closer_only': _mutant_exact_length_closer_only,
    'no_tilde_fences': _mutant_no_tilde_fences,
    'no_blockquote_fence_peel': _mutant_no_blockquote_fence_peel,
    'no_indented_fence': _mutant_no_indented_fence,
    'unclosed_swallows_narrative': _mutant_unclosed_swallows_narrative,
    'reject_info_string_fence': _mutant_reject_info_string_fence,
    'any_character_closes_fence': _mutant_any_character_closes_fence,
    'shorter_marker_closes_fence': _mutant_shorter_marker_closes_fence,
    'session_sanitizer_skips_fence': _mutant_session_sanitizer_skips_fence,
    'api_sanitizer_skips_fence': _mutant_api_sanitizer_skips_fence,
}


def _exec_mutant_module(mutant_src: str) -> ModuleType:
    module = ModuleType('_wo11015_mutant_insights_display')
    sys.modules[module.__name__] = module
    exec(compile(mutant_src, str(INSIGHTS_DISPLAY), 'exec'), module.__dict__)
    return module


def _load_shipped_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        '_wo11015_shipped_insights_display', INSIGHTS_DISPLAY)
    shipped_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(shipped_mod)
    return shipped_mod


@pytest.mark.parametrize('mutant_key', list(_MUTANT_BUILDERS.keys()))
def test_shipped_insights_display_mutant_reds_expected_probes(mutant_key: str):
    shipped = INSIGHTS_DISPLAY.read_text(encoding='utf-8')
    builder = _MUTANT_BUILDERS[mutant_key]
    mutant_src = builder(shipped)
    assert mutant_src != shipped, f'{mutant_key}: mutant must change shipped source'
    mod = _exec_mutant_module(mutant_src)

    if mutant_key == MUTANT_API_PROBE:
        payload = mod.sanitize_generate_insights_api_payload({
            'insights': {'success': True, 'insights': RIVERSIDE_FENCED_SNIPPET},
        })
        text = payload['insights']['insights']
        assert '```' in text, f'{mutant_key}: API bypass mutant must leave fence markers'
        failures = {'api_bypass': 'markers present'}
    elif mutant_key == MUTANT_SESSION_PROBE:
        cleaned = mod.sanitize_financial_advice_for_display({
            'key_insights': RIVERSIDE_FENCED_SNIPPET,
        })
        assert '```' in cleaned['key_insights'], (
            f'{mutant_key}: session bypass mutant must leave fence markers on key_insights'
        )
    else:
        failures = run_fence_gate_probes(mod.plain_insights_text)
        expected = MUTANT_EXPECTED_RED[mutant_key]
        assert failures, f'{mutant_key}: mutant must RED at least one probe'
        for probe in expected:
            assert probe in failures, (
                f'{mutant_key}: expected probe {probe!r} to fail; '
                f'failures={list(failures)!r}'
            )

    shipped_mod = _load_shipped_module()
    assert not run_fence_gate_probes(shipped_mod.plain_insights_text)
    if mutant_key == MUTANT_API_PROBE:
        clean = shipped_mod.sanitize_generate_insights_api_payload({
            'insights': {'success': True, 'insights': RIVERSIDE_FENCED_SNIPPET},
        })
        assert '```' not in clean['insights']['insights']
    if mutant_key == MUTANT_SESSION_PROBE:
        clean_sess = shipped_mod.sanitize_financial_advice_for_display({
            'key_insights': RIVERSIDE_FENCED_SNIPPET,
        })
        assert '```' not in clean_sess['key_insights']