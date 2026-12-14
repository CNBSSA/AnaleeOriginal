"""Work #11358 cure 19 — per-number segmentation, whitespace phones, stable timings (Keith Gate 1 cure18)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"

# Keith cure19 — exact expected scrub outputs (not substring needles only).
CURE19_EXACT_OUTPUT_SPECIMENS: list[tuple[str, str]] = [
    (
        "0825551234 0835551234 0845551234",
        "[phone_redacted] [phone_redacted] [phone_redacted]",
    ),
    (
        "8001015009087 8001025009088 8001035009089",
        "[phone_redacted] [phone_redacted] [phone_redacted]",
    ),
    (
        "+27 82 555 1234 +27 83 555 1234 +27 84 555 1234",
        "[phone_redacted] [phone_redacted] [phone_redacted]",
    ),
    ("2026-12-13 2026-12-14", "2026-12-13 2026-12-14"),
    ("082\t555\t1234", "[phone_redacted]"),
    ("082\n555\n1234", "[phone_redacted]"),
    ("082\r\n555\r\n1234", "[phone_redacted]"),
    ("082  555  1234", "[phone_redacted]"),
    ("082 \t555 1234", "[phone_redacted]"),
    ("082-555-1234", "[phone_redacted]"),
    (
        "0825551234 083 555 1234",
        "[phone_redacted] [phone_redacted]",
    ),
    (
        "082 555 1234 0835551234",
        "[phone_redacted] [phone_redacted]",
    ),
    (
        "0825551234 +27 83 555 1234",
        "[phone_redacted] [phone_redacted]",
    ),
    (
        "+27 83 555 1234 0825551234",
        "[phone_redacted] [phone_redacted]",
    ),
    (
        "2026-12-13 0825551234",
        "2026-12-13 [phone_redacted]",
    ),
    (
        "0825551234 2026-12-13 0835551234",
        "[phone_redacted] 2026-12-13 [phone_redacted]",
    ),
    ("0825551234 123", "[phone_redacted] 123"),
    (
        "1 2 3 4 5 6 7 8 9 0 082 555 1234",
        "[phone_redacted] [phone_redacted]",
    ),
]

CURE19_MIXED_SEGMENT_MUTATION_SPECIMENS = [
    "0825551234 083 555 1234",
    "0825551234 2026-12-13 0835551234",
    "082 555 1234 0835551234",
]
CURE19_MIXED_SEGMENT_MUTATION_COUNT = len(CURE19_MIXED_SEGMENT_MUTATION_SPECIMENS)

CURE19_SHORTEST_MATCH_MUTATION_COUNT = 3
CURE19_SHORTEST_MATCH_MUTATION_SPECIMENS = [
    "0825551234 083 555 1234",
    "0825551234 +27 83 555 1234",
    "082 555 1234 0835551234",
]

# cure17 prior-matrix specimen (must stay two redactions).
CURE17_PREFIX_MATRIX_SPECIMEN = (
    "1 2 3 4 5 6 7 8 9 0 082 555 1234",
    "[phone_redacted] [phone_redacted]",
)

def _run_node_snippet(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["node", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _load_shipped_api_snippet(body: str) -> str:
    return f"""
const api = require({json.dumps(str(SENTRY_JS))});
{body}
""".strip()


def test_cure19_gate_exact_whole_phone_and_date_specimens():
    pairs_js = json.dumps(CURE19_EXACT_OUTPUT_SPECIMENS)
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const pairs = {pairs_js};
for (const [input, expected] of pairs) {{
  const out = api.scrubMessageRedactsEmail(input);
  if (out !== expected) {{
    console.error(JSON.stringify({{ input, expected, out }}));
    process.exit(1);
  }}
}}
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure19_gate_cure17_prefix_matrix_two_redactions():
    inp, expected = CURE17_PREFIX_MATRIX_SPECIMEN
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const out = api.scrubMessageRedactsEmail({json.dumps(inp)});
if (out !== {json.dumps(expected)}) {{
  console.error(JSON.stringify({{ out, expected: {json.dumps(expected)} }}));
  process.exit(1);
}}
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _cure19_digit_run_tail_mutant_source(src: str) -> str:
    needle = """    if (core.charAt(0) === "+" || compact.charAt(0) === "+") {
      return /^\\+27\\d{9}$/.test(compact);
    }
    if (/^[0-9]+$/.test(core)) {"""
    insert = """    if (core.charAt(0) === "+" || compact.charAt(0) === "+") {
      return /^\\+27\\d{9}$/.test(compact);
    }
    if (/^[1-9]\\d{9,11}$/.test(compact)) {
      return false;
    }
    if (/^[0-9]+$/.test(core)) {"""
    if needle not in src:
        pytest.fail("cure-19 digit-run mutant anchor not found in shipped JS")
    mutant = src.replace(needle, insert, 1)
    block_old = """        if (digitRunEnd > bestEnd) {
          var digitOnlyCore = span.substring(pos, digitRunEnd);
          if (
            /^[0-9]+$/.test(digitOnlyCore) &&
            phoneWireCoreIsRedactable(digitOnlyCore)
          ) {
            bestEnd = digitRunEnd;
          }
        }
"""
    if block_old not in mutant:
        pytest.fail("cure-19 digit-run extension anchor not found in shipped JS")
    return mutant.replace(block_old, "", 1)


def _cure19_mixed_cluster_mutant_source(src: str) -> str:
    old = """        pos = bestEnd;
        while (pos < slen && isPhoneWireWhitespace(span.charCodeAt(pos))) {"""
    new = """        pos = bestEnd;
        pos = slen;
        while (false && pos < slen && isPhoneWireWhitespace(span.charCodeAt(pos))) {"""
    if old not in src:
        pytest.fail("cure-19 mixed-cluster mutant anchor not found in shipped JS")
    return src.replace(old, new, 1)


CURE19_DIGIT_TAIL_MUTATION_SPECIMENS = [
    "1234567890",
    "12345678901",
    "123456789012",
]


def test_mutation_cure19_shortest_inline_phone_match_leaks_digit_tails():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = _cure19_digit_run_tail_mutant_source(src)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure19_shortest_phone.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(CURE19_DIGIT_TAIL_MUTATION_SPECIMENS)
    try:
        proc = _run_node_snippet(
            f"""
const shipped = require({json.dumps(str(SENTRY_JS))});
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
let leaks = 0;
for (const input of specimens) {{
  const good = shipped.scrubMessageRedactsEmail(input);
  const bad = api.scrubMessageRedactsEmail(input);
  if (good !== bad) leaks += 1;
}}
if (leaks !== {CURE19_SHORTEST_MATCH_MUTATION_COUNT}) process.exit(0);
process.exit(57);
"""
        )
        assert proc.returncode == 57, (
            f"shortest-match mutant must leak digit tails on "
            f"{CURE19_SHORTEST_MATCH_MUTATION_COUNT} specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure19_mixed_segmentation_leaves_digit_tails():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = _cure19_mixed_cluster_mutant_source(src)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure19_mixed_segment.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(CURE19_MIXED_SEGMENT_MUTATION_SPECIMENS)
    try:
        proc = _run_node_snippet(
            f"""
const shipped = require({json.dumps(str(SENTRY_JS))});
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
let leaks = 0;
for (const input of specimens) {{
  const good = shipped.scrubMessageRedactsEmail(input);
  const bad = api.scrubMessageRedactsEmail(input);
  if (good !== bad) leaks += 1;
}}
if (leaks !== {CURE19_MIXED_SEGMENT_MUTATION_COUNT}) process.exit(0);
process.exit(58);
"""
        )
        assert proc.returncode == 58, (
            "mixed-segmentation mutant must change "
            f"{CURE19_MIXED_SEGMENT_MUTATION_COUNT} mixed-run specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)