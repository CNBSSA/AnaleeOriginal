"""Work #11358 cure 18 — whole-phone segmentation, whitespace phones, stable timings (Keith Gate 1)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"

# Keith cure18 (b) — exact expected scrub outputs (not substring needles only).
CURE18_EXACT_OUTPUT_SPECIMENS: list[tuple[str, str]] = [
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
]

CURE18_SHORTEST_MATCH_MUTATION_COUNT = 3  # compact, ID, +27 exact-output triples
CURE18_SHORTEST_MATCH_MUTATION_SPECIMENS = [
    s for s, _ in CURE18_EXACT_OUTPUT_SPECIMENS[:3]
]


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


def test_cure18_gate_exact_whole_phone_and_date_specimens():
    pairs_js = json.dumps(CURE18_EXACT_OUTPUT_SPECIMENS)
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


def test_mutation_cure18_shortest_inline_phone_match_leaks_digit_tails():
    src = SENTRY_JS.read_text(encoding="utf-8")
    loop_old = """        if (piece.core && phoneWireCoreIsComplete(piece.core)) {
          bestEnd = end;
          break;
        }"""
    loop_new = """        if (piece.core && spanLooksLikeInlinePhone(piece.core)) {
          bestEnd = end;
          break;
        }"""
    fast_old = """    var compactTokens = redactSpaceSeparatedCompactPhoneTokens(span);
    if (compactTokens) {
      return compactTokens;
    }
    var plus27Tokens = redactSpaceSeparatedPlus27Phones(span);
    if (plus27Tokens) {
      return plus27Tokens;
    }"""
    fast_new = """    var compactTokens = null;
    if (compactTokens) {
      return compactTokens;
    }
    var plus27Tokens = null;
    if (plus27Tokens) {
      return plus27Tokens;
    }"""
    if loop_old not in src or fast_old not in src:
        pytest.fail("cure-18 shortest-match mutant anchors not found in shipped JS")
    mutant = src.replace(loop_old, loop_new, 1).replace(fast_old, fast_new, 1)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure18_shortest_phone.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(CURE18_SHORTEST_MATCH_MUTATION_SPECIMENS)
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
  if (good === bad) continue;
  if (bad !== good && /\\d/.test(bad.replace(/\\[phone_redacted\\]/g, ""))) leaks += 1;
}}
if (leaks !== {CURE18_SHORTEST_MATCH_MUTATION_COUNT}) process.exit(0);
process.exit(57);
"""
        )
        assert proc.returncode == 57, (
            f"shortest-match mutant must leak digit tails on "
            f"{CURE18_SHORTEST_MATCH_MUTATION_COUNT} specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_cure18_shipped_js_phone_wire_complete_and_digit_free_fast_path():
    text = SENTRY_JS.read_text(encoding="utf-8")
    assert "phoneWireCoreIsComplete" in text
    assert "phoneWireClusterHasDigit" in text
    assert "isPhoneWireWhitespace" in text