"""Work #11358 cure 6 — message/context allowlist, scalar shape validation, double decode."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

JWT_P1 = "M" * 36
JWT_P2 = "N" * 48
JWT_P3 = "O" * 43
JWT_SEG = f"{JWT_P1}.{JWT_P2}.{JWT_P3}"
PHONE = "+27825551234"
EMAIL = "cure6@leak.example"
ID_NUM = "9001015009087"
CURE6_MARK = "CURE6MARKER88"


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 6 gate")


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


def test_cure6_node_fixture_gate_executes_shipped_js():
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


def test_cure6_double_percent_encoded_segment_absent_from_request_url():
    double_pct = f"{JWT_P1}%252E{JWT_P2}%252E{JWT_P3}"
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const ev = opts.beforeSend({{
  event_id: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  timestamp: 1,
  platform: "javascript",
  level: "error",
  request: {{ url: "https://app.example/x/" + {json.dumps(double_pct)} + "/end", method: "GET" }},
}});
const ser = JSON.stringify(ev);
if (ser.includes({json.dumps(JWT_P1)})) process.exit(1);
if (!ser.includes("/end")) process.exit(2);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure6_message_and_context_allowlist_scrubs_specimens():
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const jwt = {json.dumps(JWT_SEG)};
const ev = opts.beforeSend({{
  event_id: "cccccccccccccccccccccccccccccccc",
  timestamp: 2,
  platform: "javascript",
  level: "error",
  contexts: {{
    browser: {{
      name: "Chrome",
      version: "1",
      user_agent: "ua {PHONE}",
      [jwt]: "field-name-leak",
      screen_dpi: 120,
    }},
  }},
  message: {{
    formatted: "x {EMAIL}",
    message: "y",
    params: [{{ key: {json.dumps(CURE6_MARK)} }}, "z {PHONE}"],
    secret_key: jwt,
    email: {json.dumps(EMAIL)},
  }},
}});
const ser = JSON.stringify(ev);
const needles = {json.dumps([JWT_P1[:20], CURE6_MARK, EMAIL, PHONE, "secret_key", "user_agent", "screen_dpi"])};
for (const n of needles) {{
  if (ser.includes(n)) process.exit(3);
}}
if (!ser.includes('"params"')) process.exit(4);
if (!ser.includes('"browser"')) process.exit(5);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure6_invalid_scalars_dropped_valid_diagnostics_kept():
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const ev = opts.beforeSend({{
  event_id: {json.dumps(JWT_SEG)},
  timestamp: NaN,
  platform: "node",
  level: "urgent",
  environment: "preview",
  request: {{ url: "https://app.example/p", method: "TRACEZ" }},
  exception: {{
    values: [{{
      type: "E",
      value: "v",
      mechanism: {{ type: "x", handled: 1 }},
      stacktrace: {{
        frames: [{{ filename: "static/js/analyze.js", lineno: 12, colno: 3, in_app: true }}],
      }},
    }}],
  }},
}});
const ser = JSON.stringify(ev);
if (ser.includes({json.dumps(JWT_P1[:12])})) process.exit(6);
if (ser.includes('"event_id"')) process.exit(7);
if (ser.includes("node")) process.exit(8);
if (ser.includes("preview")) process.exit(9);
if (ser.includes("TRACEZ")) process.exit(10);
if (!ser.includes('"lineno":12')) process.exit(11);
if (!ser.includes("analyze.js")) process.exit(12);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure6_message_allowlist_bypass_leaks_unknown_keys_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    start = src.index("  function buildAllowedMessage(message) {")
    end = src.index("  function scrubStringField(val) {", start)
    mutant = (
        src[:start]
        + """  function buildAllowedMessage(message) {
    if (typeof message === "string") {
      return scrubMessageRedactsEmail(message);
    }
  if (message && typeof message === "object") {
    if (message.params !== undefined) {
      message.params = scrubDeepValue(message.params);
    }
    return message;
  }
  return message;
}

"""
        + src[end:]
    )
    assert mutant != src
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure6_m_message.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{
  message: {{ formatted: 'ok', secret_key: {json.dumps(CURE6_MARK)}, params: [{{ jwt: {json.dumps(JWT_P1)} }}] }},
}});
if (!JSON.stringify(ev).includes({json.dumps(CURE6_MARK)})) process.exit(13);
process.exit(0);
"""
        )
        assert proc.returncode == 0, "message allowlist bypass mutant must leak unknown keys"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ok = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{ message: {{ secret_key: {json.dumps(CURE6_MARK)} }} }});
if (JSON.stringify(ev).includes({json.dumps(CURE6_MARK)})) process.exit(14);
"""
        )
    )
    assert proc_ok.returncode == 0


def test_mutation_cure6_scalar_validation_removed_leaks_jwt_event_id_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    if (event.event_id != null && isValidEventId(event.event_id)) {",
        "    if (event.event_id != null) {",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure6_m_scalar.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const jwt = {json.dumps(JWT_SEG)};
const ev = opts.beforeSend({{ event_id: jwt, timestamp: 1, platform: 'javascript', level: 'error' }});
const ser = JSON.stringify(ev);
if (!ser.includes({json.dumps(JWT_P1[:20])})) process.exit(15);
process.exit(0);
"""
        )
        assert proc.returncode == 0, "scalar-validation mutant must leak JWT event_id"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure6_single_decode_only_leaks_double_encoded_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    start = src.index("  function decodeSegmentForClassification(seg) {")
    end = src.index("  function safePercentDecode(seg) {", start)
    mutant = (
        src[:start]
        + """  function decodeSegmentForClassification(seg) {
    if (!seg || typeof seg !== "string") {
      return seg;
    }
    try {
      return decodeURIComponent(seg);
    } catch (_e) {
      return seg;
    }
  }

"""
        + src[end:]
    )
    mutant = mutant.replace(
        "    var decoded = decodeSegmentForClassification(candidate);\n",
        "    var decoded = candidate;\n",
    ).replace(
        "    var normalized = normalizePercentObstaclesForEmailClassification(decoded);\n",
        "    var normalized = decoded;\n",
    ).replace(
        "    EMAIL_CLASSIFICATION_RE.lastIndex = 0;\n    return EMAIL_CLASSIFICATION_RE.test(normalized);",
        "    EMAIL_RE.lastIndex = 0;\n    return EMAIL_RE.test(normalized);",
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure6_m_decode.js"
    tmp.write_text(mutant, encoding="utf-8")
    double_email_seg = "user%2540leak.example"
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubUrlDropsQueryAndToken("https://app.example/p/" + {json.dumps(double_email_seg)} + "/z");
if (!out.includes("leak.example")) process.exit(0);
process.exit(16);
"""
        )
        assert proc.returncode == 16, "single-decode mutant must leak double-encoded email segment"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ship = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const out = api.scrubUrlDropsQueryAndToken("https://app.example/p/" + {json.dumps(double_email_seg)} + "/z");
if (out.includes("leak.example")) process.exit(17);
"""
        )
    )
    assert proc_ship.returncode == 0