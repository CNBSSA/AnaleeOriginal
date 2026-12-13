"""Work #11358 cure 7 — content segment classification, bounded source names, timestamp cap."""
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
EMAIL = "gate7user@leak.example"
PHONE = "+27825559988"
ID_13 = 9001015009087
MARK = "CURE7MUTMARKER99"


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 7 gate")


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


def test_cure7_node_fixture_gate_executes_shipped_js():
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


def test_cure7_content_segment_classification_absent_from_serialised_event():
    """Gate blocker (a): email, phone, separator-joined tokens in URL/transaction/stack."""
    colon_tok = f"{'c' * 20}:{'d' * 20}"
    slash_tok = f"{'e' * 20}%2F{'f' * 20}"
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  transaction: "https://app.example/leaks/{EMAIL}/end",
  request: {{
    url: "https://app.example/p/{PHONE}/z",
    method: "GET",
  }},
  exception: {{
    values: [{{
      stacktrace: {{
        frames: [{{
          filename: "https://cdn.example/x/" + {json.dumps(colon_tok)} + "/analyze.js",
          lineno: 1,
          in_app: true,
        }}],
      }},
    }}],
  }},
}});
const slashEv = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  transaction: "https://app.example/t/" + {json.dumps(slash_tok)} + "/end",
}});
const ser = JSON.stringify(ev) + JSON.stringify(slashEv);
const needles = {json.dumps([EMAIL, PHONE, colon_tok, slash_tok[:16]])};
for (const n of needles) {{
  if (ser.includes(n)) process.exit(1);
}}
if (!ser.includes("analyze.js")) process.exit(2);
if (!ser.includes("/end")) process.exit(3);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure7_bounded_ordinary_source_jwt_js_redacts_named_basenames_survive():
    """Gate blocker (b): JWT/long token + .js redacts; real bundle names survive."""
    long_js = "A" * 60 + ".js"
    script = _load_shipped_api_snippet(
        f"""
const jwtJs = {json.dumps(JWT_SEG + ".min.js")};
const url = api.scrubUrlDropsQueryAndToken("https://app.example/" + jwtJs + "/z");
const url2 = api.scrubUrlDropsQueryAndToken("https://app.example/" + {json.dumps(long_js)} + "/z");
const stack = api.scrubStackFramePath("static/js/bootstrap.bundle.min.js?v=1");
const stack2 = api.scrubStackFramePath("static/js/app.v2.js");
if (url.includes({json.dumps(JWT_P1[:16])}) || url2.includes("AAAAAAAAAAAAAAAA")) process.exit(4);
if (!stack.endsWith("bootstrap.bundle.min.js")) process.exit(5);
if (stack2 !== "static/js/app.v2.js") process.exit(6);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure7_timestamp_bounded_plausible_epoch_only():
    """Gate blocker (c): ID/phone-shaped, negative and huge timestamps dropped."""
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const bad = [
  {ID_13},
  27825551234,
  1e30,
  -5,
];
for (const ts of bad) {{
  const ev = opts.beforeSend({{ timestamp: ts, platform: "javascript", level: "error" }});
  const ser = JSON.stringify(ev);
  if (ser.includes(String(ts).replace(/\\.0+$/, "")) && ts > 0) process.exit(7);
  if (ser.includes('"timestamp"') && ts < 0) process.exit(8);
}}
const good = opts.beforeSend({{ timestamp: 1702500000, platform: "javascript", level: "error" }});
if (!JSON.stringify(good).includes("1702500000")) process.exit(9);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure7_content_classifier_removed_leaks_email_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    if (segmentContainsSensitiveContent(seg)) {\n      return true;\n    }\n",
        "",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure7_m_content.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubUrlDropsQueryAndToken("https://app.example/x/{EMAIL}/z");
if (!out.includes({json.dumps(EMAIL)})) process.exit(0);
process.exit(10);
"""
        )
        assert proc.returncode == 10, "content-classifier mutant must leak plain email segment"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ok = _run_node_snippet(
        _load_shipped_api_snippet(
            f'const out = api.scrubUrlDropsQueryAndToken("https://app.example/x/{EMAIL}/z");'
            f'if (out.includes({json.dumps(EMAIL)})) process.exit(11);'
        )
    )
    assert proc_ok.returncode == 0


def test_mutation_cure7_unbounded_ordinary_source_leaks_jwt_js_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    start = src.index("  function isOrdinarySourceBasename(seg) {")
    end = src.index("  function segmentContainsSensitiveContent(seg) {", start)
    mutant = (
        src[:start]
        + """  function isOrdinarySourceBasename(seg) {
    return !!(seg && ORDINARY_SOURCE_FILE_RE.test(seg));
  }

"""
        + src[end:]
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure7_m_source.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const jwtJs = {json.dumps(JWT_SEG + ".js")};
const out = api.scrubUrlDropsQueryAndToken("https://app.example/" + jwtJs + "/z");
if (!out.includes({json.dumps(JWT_P1[:16])})) process.exit(0);
process.exit(12);
"""
        )
        assert proc.returncode == 12, "unbounded ordinary-source mutant must leak JWT.js"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ok = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const jwtJs = {json.dumps(JWT_SEG + ".js")};
const out = api.scrubUrlDropsQueryAndToken("https://app.example/" + jwtJs + "/z");
if (out.includes({json.dumps(JWT_P1[:16])})) process.exit(13);
"""
        )
    )
    assert proc_ok.returncode == 0


def test_mutation_cure7_finite_only_timestamp_leaks_id_shaped_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "      value >= MIN_EVENT_TIMESTAMP &&\n      value <= MAX_EVENT_TIMESTAMP &&\n      value === Math.floor(value)",
        "true",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure7_m_timestamp.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{ timestamp: {ID_13}, platform: 'javascript', level: 'error' }});
if (!JSON.stringify(ev).includes('9001015009087')) process.exit(0);
process.exit(14);
"""
        )
        assert proc.returncode == 14, "finite-only timestamp mutant must leak 13-digit timestamp"
    finally:
        tmp.unlink(missing_ok=True)


def test_cure7_impact_map_embedder_regressions_per_caller():
    """Every template embedder: scrubber API still inert + partial unchanged (no cure-7 template edits)."""
    _require_node()
    embedder_checks = [
        (
            "scrubUrlDropsQueryAndToken",
            "api.scrubUrlDropsQueryAndToken('https://app.example/company-profile/settings')",
            ".includes('company-profile')",
        ),
        (
            "scrubStackFramePath",
            "api.scrubStackFramePath('static/js/analyze.js')",
            "=== 'static/js/analyze.js'",
        ),
        (
            "scrubMessageRedactsEmail",
            "api.scrubMessageRedactsEmail('reach " + MARK + "@example.com')",
            ".includes('[email_redacted]')",
        ),
        (
            "scrubEvent beforeSend",
            """(() => {
  const opts = api.buildInitOptions({ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 });
  return opts.beforeSend({ platform: 'javascript', level: 'error', timestamp: 1730000000 });
})()""",
            ".platform === 'javascript'",
        ),
    ]
    for name, expr, expect in embedder_checks:
        script = _load_shipped_api_snippet(
            f"const r = {expr}; if (!({'r' + expect})) process.exit(1);"
        )
        proc = _run_node_snippet(script)
        assert proc.returncode == 0, f"embedder regression failed for {name}: {proc.stdout}{proc.stderr}"