"""Work #11358 cure 10 — encoded email without literal dot; ordinary alpha .js boundary aligned with host."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

FRAC_TS = 1702500000.456
MARK = "CURE10EMBEDMARK77"
ORDINARY_HOST_24 = "twentyfourcharwordhostxx"
ORDINARY_JS_24 = "twentyfourcharwordherexx.js"
ORDINARY_JS_20 = "ordinarylongwordname.js"

# Gate (a) — no literal @ or dot on the wire for these specimens
ENC_NO_DOT_SINGLE = "alice%40firm%2Ecom"
ENC_NO_DOT_DOUBLE = "alice%2540firm%252Ecom"
ENC_NO_DOT_TRIPLE = "alice%252540firm%25252Ecom"
ENC_NO_DOT_LOWER = "alice%40firm%2ecom"
ENC_MIN = "a%40b%2Eco"
ENC_PLUS_LOCAL = "user%2Bdot%40firm%2Eco"
ENC_SUBDOMAIN = "alice%40mail.firm%2Eco"
ENC_AT_ENCODED_DOT = "alice@firm%2Ecom"

ID_13 = "9001015009087"
CHUNK15A = "A" * 15
CHUNK15B = "B" * 15


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 10 gate")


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


def test_cure10_node_fixture_gate_derived_count_matches_shipped_js():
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


def test_cure10_gate_a_no_literal_dot_encoded_email_absent_whole_serialised_event():
    """(a) Bounded-decode candidates need no literal dot; whole span redacted; ordinary percent text kept."""
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const specimens = {json.dumps([
    ENC_NO_DOT_SINGLE,
    ENC_NO_DOT_DOUBLE,
    ENC_NO_DOT_TRIPLE,
    ENC_NO_DOT_LOWER,
    ENC_MIN,
    ENC_PLUS_LOCAL,
    ENC_SUBDOMAIN,
    ENC_AT_ENCODED_DOT,
])};
for (const enc of specimens) {{
  const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
  if (/alice|firm|%40|%2E|%2e|%2540|mail\\.firm/i.test(msg)) process.exit(1);
  if (!msg.includes("[email_redacted]")) process.exit(2);
}}
const pct = api.scrubMessageRedactsEmail("rate 100%25 and space%20ok");
if (!pct.includes("100%25") || !pct.includes("%20")) process.exit(3);

const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  timestamp: {FRAC_TS},
  logger: "lg.{ENC_NO_DOT_TRIPLE}",
  release: "rel-{ENC_NO_DOT_DOUBLE}",
  message: {{
    formatted: "m {ENC_NO_DOT_SINGLE}",
    params: ["{ENC_AT_ENCODED_DOT}", "{ENC_PLUS_LOCAL}"],
  }},
  exception: {{
    values: [{{
      type: "TypeError",
      value: "ordinary analyze failure",
      mechanism: {{ type: "generic", handled: false, data: {{ note: "{ENC_SUBDOMAIN}" }} }},
      stacktrace: {{
        frames: [{{
          filename: "static/js/analyze.js",
          function: "run_{ENC_MIN}",
          module: "mod.{ENC_NO_DOT_LOWER}",
          lineno: 4,
          in_app: true,
        }}],
      }},
    }}],
  }},
  contexts: {{
    browser: {{ name: "Chrome", version: "ctx-{ENC_NO_DOT_SINGLE}" }},
    rogue: {{ secret: "drop" }},
  }},
}});
const ser = JSON.stringify(ev);
const needles = [
  "alice", "firm", "%40", "%2E", "%2e", "%2540", "%252540", "mail.firm", "mail%2E",
];
for (const n of needles) {{
  if (ser.includes(n)) process.exit(4);
}}
if (!ser.includes("TypeError") || !ser.includes("ordinary analyze failure")) process.exit(5);
if (!ser.includes(String({FRAC_TS}))) process.exit(6);
if (!ser.includes("analyze.js")) process.exit(7);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure10_gate_b_unhyphenated_ordinary_alpha_js_survives_sensitive_still_redacts():
    """(b) 24-char alpha .js basename aligns with host/route cap; tokens/ID/chunk still scrub."""
    script = _load_shipped_api_snippet(
        f"""
const js24 = {json.dumps(ORDINARY_JS_24)};
const js20 = {json.dumps(ORDINARY_JS_20)};
const stack24 = api.scrubStackFramePath("/static/" + js24);
const stack20 = api.scrubStackFramePath("/static/js/" + js20);
if (stack24 !== "/static/" + js24) process.exit(10);
if (stack20 !== "/static/js/" + js20) process.exit(11);
const urlJs = api.scrubUrlDropsQueryAndToken("https://app.example/static/" + js24 + "/z");
if (!urlJs.includes(js24)) process.exit(12);
const inline20 = api.scrubMessageRedactsEmail("from " + js20 + " ok");
if (!inline20.includes(js20)) process.exit(12);
const host24 = api.scrubUrlDropsQueryAndToken(
  "https://{ORDINARY_HOST_24}.example.com/p",
);
if (!host24.includes({json.dumps(ORDINARY_HOST_24)})) process.exit(13);

const overCap = "a".repeat(25) + ".js";
if (api.scrubStackFramePath("/static/" + overCap).includes("aaaa")) process.exit(14);
const idJs = api.scrubUrlDropsQueryAndToken("https://app.example/{ID_13}.js/z");
if (idJs.includes({json.dumps(ID_13)})) process.exit(15);
const chunkJs = {json.dumps(CHUNK15A + "-" + CHUNK15B + ".js")};
if (api.scrubUrlDropsQueryAndToken("https://app.example/" + chunkJs + "/z").includes("AAAA")) {{
  process.exit(16);
}}
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure10_literal_dot_required_in_candidate_regex_leaks_no_dot_encoded():
    """Encoded-@ separator in linear span gate must leak alice%40firm%2Ecom when removed."""
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        """  function emailCandidateSpanMightEncodeAt(span) {
    if (span.indexOf("@") !== -1) {
      return true;
    }
    return /%(?:[0-9A-Fa-f]{2})+/.test(span);
  }""",
        """  function emailCandidateSpanMightEncodeAt(span) {
    return span.indexOf("@") !== -1;
  }""",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure10_m_no_dot_candidate.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubMessageRedactsEmail("z {ENC_NO_DOT_SINGLE} q");
if (!out.includes("alice%40firm%2Ecom")) process.exit(0);
if (out.includes("[email_redacted]")) process.exit(0);
process.exit(27);
"""
        )
        assert proc.returncode == 27, "mutant must leak no-literal-dot encoded email"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure10_source_long_part_16_gate_restored_overredacts_js24():
    """Restoring ORDINARY_SOURCE_LONG_PART_RE 16+ check must over-redact 24-char alpha .js."""
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "      if (segmentHasSensitiveLongRun(nameParts[ni])) {\n        return false;\n      }",
        "      if (/[A-Za-z0-9_]{16,}/.test(nameParts[ni])) {\n        return false;\n      }",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure10_m_long_part.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const js24 = {json.dumps(ORDINARY_JS_24)};
const stack = api.scrubStackFramePath("/static/" + js24);
if (stack.includes(js24)) process.exit(0);
process.exit(28);
"""
        )
        assert proc.returncode == 28, "long-part mutant must over-redact 24-char .js"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure10_bounded_email_disabled_leaks_no_dot_specimen():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    return redactBoundedEncodedEmails(text);\n",
        "    return text;\n",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure10_m_bounded_email.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubMessageRedactsEmail("z {ENC_NO_DOT_SINGLE} q");
if (!out.includes("%40")) process.exit(0);
process.exit(29);
"""
        )
        assert proc.returncode == 29, "bounded-email bypass must leak encoded @ span"
    finally:
        tmp.unlink(missing_ok=True)


def test_cure10_impact_map_embedder_regression_e1_base_html():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const route = api.scrubUrlDropsQueryAndToken('https://app.example/company-profile/settings');
if (!route.includes('company-profile')) process.exit(1);
const enc = api.scrubMessageRedactsEmail({json.dumps(ENC_NO_DOT_SINGLE)});
if (enc.includes('alice') || enc.includes('%40')) process.exit(2);
if (!enc.includes('[email_redacted]')) process.exit(3);
const mark = api.scrubMessageRedactsEmail({json.dumps(MARK + '@example.com')});
if (!mark.includes('[email_redacted]')) process.exit(4);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/base.html").read_text()


def test_cure10_impact_map_embedder_regression_e2_admin_layout():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const s = api.scrubStackFramePath('static/js/{ORDINARY_JS_20}');
if (s !== 'static/js/{ORDINARY_JS_20}') process.exit(5);
const v2 = api.scrubStackFramePath('static/js/app.v2.js');
if (v2 !== 'static/js/app.v2.js') process.exit(6);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/admin/layout.html").read_text()


def test_cure10_impact_map_embedder_regression_e3_client_explain_mobile():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            """
const p = api.scrubClientExplainPath('/client-explain/SECRET123/step');
if (p !== '/client-explain/[token]/step') process.exit(7);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (
        "includes/sentry_browser.html"
        in (REPO_ROOT / "templates/client_explain/base_mobile.html").read_text()
    )