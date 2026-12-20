"""Work #11358 cure 9 — bounded-decode encoded emails; content-aware ordinary diagnostics."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

ID_13 = "9001015009087"
CHUNK15A = "A" * 15
CHUNK15B = "B" * 15
FRAC_TS = 1702500000.456
MARK = "CURE9EMBEDMARK88"
ORDINARY_HOST = "staging-production-app"
ORDINARY_HOST_24 = "twentyfourcharwordhostxx"
ORDINARY_ROUTE = "twenty-four-char-word-here"

ENC_SHORT_LOCAL_PCT = "short%40firm%2Eco.za"
ENC_DBL = "user%2540firm%252eco.za"
ENC_TRIPLE = "tri%252540evil.co.za"
ENC_MIN = "a%40b.co.za"


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 9 gate")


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


def test_cure9_node_fixture_gate_derived_count_matches_shipped_js():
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
    derived = len(re.findall(r"^\s*assert\(", NODE_FIXTURE.read_text(encoding="utf-8"), re.MULTILINE))
    assert int(m.group(1)) == derived


def test_cure9_gate_a_bounded_decode_removes_encoded_email_whole_span():
    """(a) %40+%2E, double- and triple-encoded @ survive neither as local part nor encoded tail."""
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const specimens = {json.dumps([ENC_SHORT_LOCAL_PCT, ENC_DBL, ENC_TRIPLE, ENC_MIN])};
for (const enc of specimens) {{
  const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
  if (/firm|evil|user|tri%|%40|%252540|%2E|%252E/i.test(msg)) process.exit(1);
  if (!msg.includes("[email_redacted]")) process.exit(2);
}}
const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  timestamp: {FRAC_TS},
  logger: "lg.{ENC_TRIPLE}",
  release: "rel-{ENC_DBL}",
  message: {{ formatted: "m {ENC_SHORT_LOCAL_PCT}", message: "x" }},
  exception: {{
    values: [{{
      type: "TypeError",
      value: "ordinary analyze failure",
      mechanism: {{ type: "generic", handled: false }},
      stacktrace: {{
        frames: [{{
          filename: "static/js/analyze.js",
          function: "run_{ENC_SHORT_LOCAL_PCT}",
          module: "mod.{ENC_DBL}",
          lineno: 4,
          in_app: true,
        }}],
      }},
    }}],
  }},
  contexts: {{
    browser: {{ name: "Chrome", version: "ctx-{ENC_TRIPLE}" }},
    rogue: {{ secret: "drop" }},
  }},
}});
const ser = JSON.stringify(ev);
const needles = ["firm", "evil.co", "user", "tri%", "%40", "%252540", "%2Eco", "%252eco"];
for (const n of needles) {{
  if (ser.includes(n)) process.exit(3);
}}
if (!ser.includes("TypeError") || !ser.includes("ordinary analyze failure")) process.exit(4);
if (!ser.includes(String({FRAC_TS}))) process.exit(5);
if (!ser.includes("analyze.js")) process.exit(6);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure9_gate_b_ordinary_diagnostics_survive_sensitive_still_redact():
    """(b) Ordinary hyphenated hosts/routes/basenames survive; ID/phone/chunk/ID-host still scrub."""
    script = _load_shipped_api_snippet(
        f"""
const ordinary = [
  ["host", api.scrubUrlDropsQueryAndToken("https://{ORDINARY_HOST}.example.com/p")],
  ["host24", api.scrubUrlDropsQueryAndToken("https://{ORDINARY_HOST_24}.example.com/p")],
  ["route", api.scrubUrlDropsQueryAndToken("https://app.example/{ORDINARY_ROUTE}/z")],
  ["bootstrap", api.scrubStackFramePath("static/js/bootstrap.bundle.min.js")],
  ["plotly", api.scrubStackFramePath("https://cdn.plot.ly/plotly-latest.min.js")],
  ["appv2", api.scrubStackFramePath("static/js/app.v2.js")],
  ["analyze", api.scrubStackFramePath("static/js/analyze.js")],
  ["company", api.scrubUrlDropsQueryAndToken("https://app.example/company-profile/settings")],
  ["arith", api.scrubMessageRedactsEmail("sum a+b ok")],
  ["client", api.scrubClientExplainPath("/client-explain/SECRETTOKEN99/step")],
];
if (!ordinary[0][1].includes({json.dumps(ORDINARY_HOST)})) process.exit(10);
if (!ordinary[1][1].includes({json.dumps(ORDINARY_HOST_24)})) process.exit(11);
if (!ordinary[2][1].includes({json.dumps(ORDINARY_ROUTE)})) process.exit(12);
if (ordinary[3][1] !== "static/js/bootstrap.bundle.min.js") process.exit(13);
if (ordinary[4][1] !== "https://cdn.plot.ly/plotly-latest.min.js") process.exit(14);
if (ordinary[5][1] !== "static/js/app.v2.js") process.exit(15);
if (ordinary[6][1] !== "static/js/analyze.js") process.exit(16);
if (!ordinary[7][1].includes("company-profile/settings")) process.exit(17);
if (!ordinary[8][1].includes("a+b")) process.exit(18);
if (ordinary[9][1] !== "/client-explain/[token]/step") process.exit(19);

const longLabel = "x" + "Z".repeat(20);
const idHost = {json.dumps(ID_13)} + ".evil.example.com";
if (!api.scrubUrlDropsQueryAndToken("https://" + longLabel + ".example.com/r").includes("[host_redacted]")) {{
  process.exit(20);
}}
if (api.scrubUrlDropsQueryAndToken("https://" + idHost + "/r").includes({json.dumps(ID_13)})) process.exit(21);
const chunkJs = {json.dumps(CHUNK15A + "-" + CHUNK15B + ".js")};
if (api.scrubUrlDropsQueryAndToken("https://app.example/" + chunkJs + "/z").includes("AAAA")) process.exit(22);
if (!api.scrubUrlDropsQueryAndToken("https://app.example/{ID_13}.js/z").includes("[segment_redacted]")) process.exit(23);
const phoneJs = "0825551234567.js";
if (api.scrubUrlDropsQueryAndToken("https://app.example/" + phoneJs + "/z").includes("082555")) process.exit(24);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure9_bounded_encoded_email_disabled_leaks_encoded_local():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    return redactBoundedEncodedEmails(text);\n",
        "    return text;\n",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure9_m_bounded_email.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubMessageRedactsEmail("z {ENC_SHORT_LOCAL_PCT} q");
if (!out.includes("short") || !out.includes("%40")) process.exit(0);
if (out.includes("[email_redacted]")) process.exit(0);
process.exit(25);
"""
        )
        assert proc.returncode == 25, "bounded-email mutant must leave encoded local/domain fragment"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure9_ordinary_stem_classifier_removed_overredacts_host():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    if (stemIsOrdinaryHyphenatedAlphaWords(stem)) {\n      return false;\n    }\n",
        "",
        1,
    )
    mutant = mutant.replace(
        "        if (stemIsOrdinaryHyphenatedAlphaWords(splitPieces[si])) {\n          continue;\n        }\n",
        "",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure9_m_ordinary_stem.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const url = api.scrubUrlDropsQueryAndToken("https://{ORDINARY_HOST}.example.com/p");
if (url.includes({json.dumps(ORDINARY_HOST)})) process.exit(0);
process.exit(26);
"""
        )
        assert proc.returncode == 26, "ordinary-stem mutant must over-redact hyphenated host label"
    finally:
        tmp.unlink(missing_ok=True)


def test_cure9_impact_map_embedder_regression_e1_base_html():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const route = api.scrubUrlDropsQueryAndToken('https://app.example/company-profile/settings');
if (!route.includes('company-profile')) process.exit(1);
const msg = api.scrubMessageRedactsEmail({json.dumps(MARK + '@example.com')});
if (!msg.includes('[email_redacted]')) process.exit(2);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/base.html").read_text()


def test_cure9_impact_map_embedder_regression_e2_admin_layout():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            """
const s = api.scrubStackFramePath('static/js/app.v2.js');
if (s !== 'static/js/app.v2.js') process.exit(3);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/admin/layout.html").read_text()


def test_cure9_impact_map_embedder_regression_e3_client_explain_mobile():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            """
const p = api.scrubClientExplainPath('/client-explain/SECRET123/step');
if (p !== '/client-explain/[token]/step') process.exit(4);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (
        "includes/sentry_browser.html"
        in (REPO_ROOT / "templates/client_explain/base_mobile.html").read_text()
    )