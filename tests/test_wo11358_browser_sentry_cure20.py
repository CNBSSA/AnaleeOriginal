"""Work #11358 cure 21 — whole contiguous digit runs (16–21+), exact mutation proof (Keith Gate 1 cure20)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = Path(__file__).resolve()
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"

MARK = "CURE20EMBEDMARK97"


def _resolved_sentry_js() -> Path:
    override = os.environ.get("WO11358_SENTRY_JS_OVERRIDE", "").strip()
    if override:
        return Path(override)
    return SENTRY_JS


def _run_node_snippet(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["node", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _load_shipped_api_snippet(body: str) -> str:
    js_path = _resolved_sentry_js()
    return f"""
const api = require({json.dumps(str(js_path))});
{body}
""".strip()


# Keith cure20 — exact expected outputs (count pinned: 22 specimens; +6 unicode in gate unicode test).
CURE20_EXACT_OUTPUT_SPECIMENS: list[tuple[str, str]] = [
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
    (
        "082-555-1234 083-555-1234 084-555-1234",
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
    ("1234567890", "[phone_redacted]"),
    ("12345678901", "[phone_redacted]"),
    ("123456789012", "[phone_redacted]"),
    ("invoice 1234567890", "invoice [phone_redacted]"),
]

CURE20_EXACT_OUTPUT_SPECIMEN_COUNT = len(CURE20_EXACT_OUTPUT_SPECIMENS)
assert CURE20_EXACT_OUTPUT_SPECIMEN_COUNT == 22

CURE20_UNICODE_WHITESPACE_SPECIMENS: list[tuple[str, str]] = [
    ("082\u00a0555\u00a01234", "[phone_redacted]"),
    ("+27\u00a082\u00a0555\u00a01234", "[phone_redacted]"),
    ("082\u2003555\u20031234", "[phone_redacted]"),
    ("082\u202f555\u202f1234", "[phone_redacted]"),
    ("082\v555\v1234", "[phone_redacted]"),
    ("082\f555\f1234", "[phone_redacted]"),
]

CURE20_CONTIGUOUS_DIGIT_SPECIMENS: list[tuple[str, str]] = [
    ("1234567890", "[phone_redacted]"),
    ("12345678901", "[phone_redacted]"),
    ("123456789012", "[phone_redacted]"),
    ("invoice 1234567890", "invoice [phone_redacted]"),
    ("1234567890123456", "[phone_redacted]"),
    ("12345678901234567", "[phone_redacted]"),
    ("123456789012345678", "[phone_redacted]"),
    ("1234567890123456789", "[phone_redacted]"),
    ("12345678901234567890", "[phone_redacted]"),
    ("123456789012345678901", "[phone_redacted]"),
    ("invoice 1234567890123456 failed", "invoice [phone_redacted] failed"),
    ("4111111111111111", "[phone_redacted]"),
    ("0825551234567890", "[phone_redacted]"),
]

CURE20_CONTIGUOUS_DIGIT_SPECIMEN_COUNT = len(CURE20_CONTIGUOUS_DIGIT_SPECIMENS)
assert CURE20_CONTIGUOUS_DIGIT_SPECIMEN_COUNT == 13

CURE20_SHORT_DIAGNOSTIC_SPECIMENS: list[tuple[str, str]] = [
    ("123", "123"),
    ("5", "5"),
    ("status 500 in 2026", "status 500 in 2026"),
    ("2026-12-13", "2026-12-13"),
]

CURE17_PREFIX_MATRIX_SPECIMEN = (
    "1 2 3 4 5 6 7 8 9 0 082 555 1234",
    "[phone_redacted] [phone_redacted]",
)

CURE20_DASHED_TRIPLE_SPECIMEN = (
    "082-555-1234 083-555-1234 084-555-1234",
    "[phone_redacted] [phone_redacted] [phone_redacted]",
)

CURE20_GATE_TEST_IDS = [
    "test_cure20_gate_exact_output_specimens",
    "test_cure20_gate_unicode_whitespace_phones",
    "test_cure20_gate_contiguous_digit_runs_whole",
    "test_cure20_gate_dashed_triple_phones",
    "test_cure20_gate_cure17_prefix_matrix_two_redactions",
    "test_cure20_gate_short_diagnostics_and_dates_preserved",
]

CURE20_NON_MUTATION_PYTEST_K = "not test_cure20_external_mutation"
CURE20_NON_MUTATION_TEST_COUNT = 9

CURE20_EXTERNAL_MUTATION_PYTEST_TIMEOUT_S = 120


def _pairs_gate_script(pairs: list[tuple[str, str]]) -> str:
    pairs_js = json.dumps(pairs)
    return f"""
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


def test_cure20_gate_exact_output_specimens():
    proc = _run_node_snippet(_load_shipped_api_snippet(_pairs_gate_script(CURE20_EXACT_OUTPUT_SPECIMENS)))
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure20_gate_unicode_whitespace_phones():
    proc = _run_node_snippet(
        _load_shipped_api_snippet(_pairs_gate_script(CURE20_UNICODE_WHITESPACE_SPECIMENS))
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure20_gate_contiguous_digit_runs_whole():
    proc = _run_node_snippet(
        _load_shipped_api_snippet(_pairs_gate_script(CURE20_CONTIGUOUS_DIGIT_SPECIMENS))
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure20_gate_dashed_triple_phones():
    inp, expected = CURE20_DASHED_TRIPLE_SPECIMEN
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


def test_cure20_gate_cure17_prefix_matrix_two_redactions():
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


def test_cure20_gate_short_diagnostics_and_dates_preserved():
    proc = _run_node_snippet(
        _load_shipped_api_snippet(_pairs_gate_script(CURE20_SHORT_DIAGNOSTIC_SPECIMENS))
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _parse_pytest_summary(combined: str) -> tuple[int, int, int, list[str]]:
    failed = errors = passed = 0
    labels: list[str] = []
    summary_line = ""
    for line in combined.splitlines():
        stripped = line.strip()
        if (
            stripped.startswith("=")
            and " in " in stripped
            and re.search(r"\d+ (passed|failed|error)", stripped)
        ):
            summary_line = stripped
    if summary_line:
        m_failed = re.search(r"(\d+) failed", summary_line)
        m_passed = re.search(r"(\d+) passed", summary_line)
        m_error = re.search(r"(\d+) error", summary_line)
        if m_failed:
            failed = int(m_failed.group(1))
        if m_passed:
            passed = int(m_passed.group(1))
        if m_error:
            errors = int(m_error.group(1))
    ran = passed + failed + errors
    for line in combined.splitlines():
        if line.startswith("FAILED "):
            label = line.split(" - ", 1)[0].replace("FAILED ", "").strip()
            labels.append(label)
    return ran, failed, errors, labels


def _run_external_module_pytest(
    js_path: Path | None,
    *,
    k_expr: str = CURE20_NON_MUTATION_PYTEST_K,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if js_path is not None:
        env["WO11358_SENTRY_JS_OVERRIDE"] = str(js_path)
    else:
        env.pop("WO11358_SENTRY_JS_OVERRIDE", None)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(MODULE_PATH),
            "-k",
            k_expr,
            "--tb=line",
            "-v",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=CURE20_EXTERNAL_MUTATION_PYTEST_TIMEOUT_S,
    )


def _mutant_whitespace_ascii_only(src: str) -> str:
    anchor = "  function isPhoneWireWhitespace(code) {"
    if anchor not in src:
        pytest.fail("cure-20 whitespace mutant anchor not found")
    start = src.index(anchor)
    end = src.index("  function isPhoneWireChar(code) {", start)
    replacement = """  function isPhoneWireWhitespace(code) {
    return code === 32 || code === 9 || code === 10 || code === 13;
  }

"""
    return src[:start] + replacement + src[end:]


def _mutant_digit_run_tail_leak(src: str) -> str:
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
        pytest.fail("cure-20 digit-run mutant anchor not found")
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
        pytest.fail("cure-20 digit-run extension anchor not found")
    return mutant.replace(block_old, "", 1)


def _mutant_mixed_segmentation_shortest(src: str) -> str:
    old = """        pos = bestEnd;
        while (pos < slen && isPhoneWireWhitespace(span.charCodeAt(pos))) {"""
    new = """        pos = bestEnd;
        pos = slen;
        while (false && pos < slen && isPhoneWireWhitespace(span.charCodeAt(pos))) {"""
    if old not in src:
        pytest.fail("cure-20 mixed-segmentation mutant anchor not found")
    return src.replace(old, new, 1)


def _mutant_dashed_hyphen_compact(src: str) -> str:
    anchor = "  function phoneWireCoreIsComplete(core) {"
    insert = """  function phoneWireCoreIsComplete(core) {
    if (core && core.indexOf("-") !== -1) {
      return false;
    }"""
    if anchor not in src:
        pytest.fail("cure-20 dashed mutant anchor not found")
    return src.replace(anchor, insert, 1)


# (mutant_key, label, expected_failed_count, expected_red_test_ids)
CURE20_EXTERNAL_MUTATION_SPECS: list[tuple[str, str, int, list[str]]] = [
    (
        "whitespace_ascii_only",
        "M-WS",
        1,
        [
            "test_cure20_gate_unicode_whitespace_phones",
        ],
    ),
    (
        "digit_run_tail",
        "M-DIG",
        2,
        [
            "test_cure20_gate_contiguous_digit_runs_whole",
            "test_cure20_gate_exact_output_specimens",
        ],
    ),
    (
        "mixed_segmentation_shortest",
        "M-MIX",
        3,
        [
            "test_cure20_gate_exact_output_specimens",
            "test_cure20_gate_cure17_prefix_matrix_two_redactions",
            "test_cure20_gate_dashed_triple_phones",
        ],
    ),
    (
        "dashed_hyphen_compact",
        "M-DASH",
        2,
        [
            "test_cure20_gate_dashed_triple_phones",
            "test_cure20_gate_exact_output_specimens",
        ],
    ),
]

_MUTANT_BUILDERS = {
    "whitespace_ascii_only": _mutant_whitespace_ascii_only,
    "digit_run_tail": _mutant_digit_run_tail_leak,
    "mixed_segmentation_shortest": _mutant_mixed_segmentation_shortest,
    "dashed_hyphen_compact": _mutant_dashed_hyphen_compact,
}


@pytest.mark.parametrize(
    "mutant_key,label,expected_failed,expected_red",
    CURE20_EXTERNAL_MUTATION_SPECS,
)
def test_cure20_external_mutation_entire_gate_module_red_then_green(
    mutant_key: str, label: str, expected_failed: int, expected_red: list[str]
):
    src = SENTRY_JS.read_text(encoding="utf-8")
    builder = _MUTANT_BUILDERS[mutant_key]
    mutant_src = builder(src)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".js",
        prefix=f"_wo11358_cure20_{mutant_key}_",
        dir=REPO_ROOT / "tests/fixtures",
        delete=False,
        encoding="utf-8",
    ) as tmp:
        tmp.write(mutant_src)
        tmp_path = Path(tmp.name)
    try:
        red_proc = _run_external_module_pytest(tmp_path)
        combined = red_proc.stdout + red_proc.stderr
        ran, failed, errors, red_labels = _parse_pytest_summary(combined)
        assert red_proc.returncode != 0, f"{label}: mutant must RED (got exit 0)"
        assert errors == 0, f"{label}: unexpected errors: {combined}"
        assert ran == CURE20_NON_MUTATION_TEST_COUNT, (
            f"{label}: expected ran={CURE20_NON_MUTATION_TEST_COUNT}, got {ran}; output:\n{combined}"
        )
        assert failed == expected_failed, (
            f"{label}: expected failed={expected_failed}, got {failed}; output:\n{combined}"
        )
        assert len(red_labels) == expected_failed
        matched_red: set[str] = set()
        for name in expected_red:
            hits = [lbl for lbl in red_labels if name in lbl]
            assert len(hits) == 1, (
                f"{label}: expected exactly one RED label containing {name!r}; "
                f"got {hits!r} from {red_labels!r}"
            )
            matched_red.add(hits[0])
        assert len(matched_red) == len(expected_red), (
            f"{label}: duplicate RED mapping; labels={red_labels!r} expected={expected_red!r}"
        )
        green_proc = _run_external_module_pytest(None)
        g_combined = green_proc.stdout + green_proc.stderr
        g_ran, g_failed, g_errors, _ = _parse_pytest_summary(g_combined)
        assert green_proc.returncode == 0, f"{label} restored GREEN failed:\n{g_combined}"
        assert g_ran == CURE20_NON_MUTATION_TEST_COUNT
        assert g_failed == 0 and g_errors == 0, (
            f"{label} restored: failed={g_failed} errors={g_errors} ran={g_ran}"
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def test_cure20_impact_map_embedder_regression_e1_base_html():
    specimen = "alice@firm.%FFc%2om"
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const out = api.scrubMessageRedactsEmail({json.dumps(specimen)});
if (!out.includes("[email_redacted]")) process.exit(1);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    text = (REPO_ROOT / "templates/base.html").read_text(encoding="utf-8")
    assert "includes/sentry_browser.html" in text
    assert MARK not in text


def test_cure20_impact_map_embedder_regression_e2_admin_layout():
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            """
if (typeof api.bootFromDom !== "function") process.exit(1);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    text = (REPO_ROOT / "templates/admin/layout.html").read_text(encoding="utf-8")
    assert "includes/sentry_browser.html" in text


def test_cure20_impact_map_embedder_regression_e3_client_explain_mobile():
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            """
const u = api.scrubUrlDropsQueryAndToken("https://x.example/p?t=1");
if (u.includes("t=1")) process.exit(1);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    text = (REPO_ROOT / "templates/client_explain/base_mobile.html").read_text(encoding="utf-8")
    assert "includes/sentry_browser.html" in text