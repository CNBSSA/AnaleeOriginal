"""Work #11358 cure 5 — allowlist event rebuild, decode/padding segments, real M10."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

JWT_P1 = "P" * 36
JWT_P2 = "Q" * 48
JWT_P3 = "R" * 43
JWT_SEG = f"{JWT_P1}.{JWT_P2}.{JWT_P3}"
PADDED_B64 = "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dmd3eXoxMjM0NTY3ODkw=="
SPECIMEN = "CURE5SPECIMEN99"


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 5 gate")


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


def test_cure5_node_fixture_gate_executes_shipped_js():
    _require_node()
    proc = subprocess.run(
        ["node", str(NODE_FIXTURE)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    m = re.search(r"wo11358_sentry_browser_node: (\d+) assertions OK", proc.stdout)
    assert m, proc.stdout
    src = NODE_FIXTURE.read_text(encoding="utf-8")
    derived = len(re.findall(r"^\s*assert\(", src, re.MULTILINE))
    assert int(m.group(1)) == derived


def test_cure5_percent_encoded_and_padded_segments_redacted_in_url():
    script = _load_shipped_api_snippet(
        f"""
const pct = {json.dumps(JWT_P1 + "%2E" + JWT_P2 + "%2E" + JWT_P3)};
const url = api.scrubUrlDropsQueryAndToken("https://app.example/" + pct + "/z");
const padded = {json.dumps(PADDED_B64)};
const url2 = api.scrubUrlDropsQueryAndToken("https://app.example/x/" + padded + "/end");
if (url.includes({json.dumps(JWT_P1)}) || url2.includes({json.dumps(PADDED_B64[:16])})) process.exit(1);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure5_allowlist_event_drops_retained_key_leaks():
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const jwt = {json.dumps(JWT_SEG)};
const ev = opts.beforeSend({{
  event_id: "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
  timestamp: 1,
  platform: "javascript",
  level: "error",
  fingerprint: [jwt, {json.dumps(SPECIMEN)}],
  debug_meta: {{ images: [{{ code_file: jwt }}] }},
  threads: {{ values: [{{ stacktrace: {{ frames: [{{ filename: jwt }}] }} }}] }},
  contexts: {{
    browser: {{ name: "Chrome" }},
    custom: {{ token: jwt, email: "a@b.co" }},
  }},
  request: {{
    url: "https://app.example/p",
    method: "POST",
    fragment: jwt,
    unknown_request_key: {json.dumps(SPECIMEN)},
  }},
  exception: {{
    values: [{{
      type: "T",
      value: jwt + " user@leak.example +27821234567 8001015009087",
      mechanism: {{ type: "x", handled: false, data: {{ jwt }} }},
      stacktrace: {{
        frames: [{{ filename: "static/js/analyze.js", lineno: 9, unknown_frame_key: jwt }}],
      }},
    }}],
  }},
  unknown_top_level: jwt,
}});
const ser = JSON.stringify(ev);
const needles = {json.dumps([JWT_P1[:16], SPECIMEN, "fingerprint", "debug_meta", "threads", "custom", "unknown_top_level", "unknown_request_key", "unknown_frame_key", "user@leak.example", "+27821234567", "8001015009087"])};
for (const n of needles) {{
  if (ser.includes(n)) process.exit(2);
}}
if (!ser.includes('"lineno":9')) process.exit(3);
if (!ser.includes("analyze.js")) process.exit(4);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure5_allowlist_removed_leaks_fingerprint_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    start = src.index("  function scrubEvent(event) {")
    end = src.index("  function isValidDsn(dsn) {", start)
    mutant = (
        src[:start]
        + """  function scrubEvent(event) {
    if (!event || typeof event !== "object") {
      return event;
    }
    delete event.user;
    delete event.breadcrumbs;
    return event;
  }

"""
        + src[end:]
    )
    assert mutant != src
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure5_m_allow.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const jwt = {json.dumps(JWT_SEG)};
const ev = opts.beforeSend({{ fingerprint: [jwt], unknown_top_level: jwt }});
const ser = JSON.stringify(ev);
if (!ser.includes('fingerprint') || !ser.includes({json.dumps(JWT_P1[:20])})) process.exit(5);
process.exit(0);
"""
        )
        assert proc.returncode == 0, "allowlist-bypass mutant must leak fingerprint/JWT"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ok = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{ fingerprint: [{json.dumps(JWT_SEG)}] }});
if (JSON.stringify(ev).includes('fingerprint')) process.exit(6);
"""
        )
    )
    assert proc_ok.returncode == 0


def _revert_cure13_email_classification(mutant: str) -> str:
    return mutant.replace(
        "    var decoded = decodeSegmentForClassification(candidate);\n",
        "    var decoded = candidate;\n",
    ).replace(
        "    var normalized = normalizePercentObstaclesForEmailClassification(decoded);\n",
        "    var normalized = decoded;\n",
    ).replace(
        "    EMAIL_CLASSIFICATION_RE.lastIndex = 0;\n    return EMAIL_CLASSIFICATION_RE.test(normalized);",
        "    EMAIL_RE.lastIndex = 0;\n    return EMAIL_RE.test(normalized);",
    )


def test_mutation_cure5_percent_decode_removed_leaks_encoded_jwt_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "      var decodedPathSeg = decodeSegmentForClassification(parts[i]);\n",
        "      var decodedPathSeg = parts[i];\n",
        1,
    )
    mutant = mutant.replace(
        "      var decodedStackSeg = decodeSegmentForClassification(parts[i]);\n",
        "      var decodedStackSeg = parts[i];\n",
        1,
    )
    mutant = _revert_cure13_email_classification(mutant)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure5_m_decode.js"
    tmp.write_text(mutant, encoding="utf-8")
    double_email_seg = "gate5%2540leak.example"
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubUrlDropsQueryAndToken("https://app.example/p/" + {json.dumps(double_email_seg)} + "/z");
if (!out.includes("leak.example")) process.exit(0);
process.exit(7);
"""
        )
        assert proc.returncode == 7, "decode mutant must leak double-encoded email segment"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ship = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const out = api.scrubUrlDropsQueryAndToken("https://app.example/p/" + {json.dumps(double_email_seg)} + "/z");
if (out.includes("leak.example")) process.exit(8);
"""
        )
    )
    assert proc_ship.returncode == 0