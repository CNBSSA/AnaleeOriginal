"""Work #11358 cure 8 — digit-total segments, stem bounds, origin scrub, encoded email, fractional ts."""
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
ENC_EMAIL = "user%40firm.co.za"
ENC_EMAIL_DBL = "user%2540firm.co.za"
MARK = "CURE8EMBEDMARK99"
FRAC_TS = 1702500000.456


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 8 gate")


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


def test_cure8_node_fixture_gate_executes_shipped_js():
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


def test_cure8_digit_total_phone_and_id_segments_absent_from_serialised_event():
    """Gate (a): separator/embedded phone and hyphenated SA ID in URL/transaction/stack."""
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const needles = {json.dumps(["082-555-1234", "+27-82-555-1234", "900101-5009087", ID_13])};
const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  transaction: "https://app.example/p/082-555-1234/view",
  request: {{ url: "https://app.example/id/{ID_13}/z", method: "GET" }},
  exception: {{
    values: [{{
      stacktrace: {{
        frames: [{{
          filename: "https://cdn.example/stack/900101-5009087/app.js",
          lineno: 1,
          in_app: true,
        }}],
      }},
    }}],
  }},
}});
const ser = JSON.stringify(ev);
for (const n of needles) {{
  if (ser.includes(n)) process.exit(1);
}}
if (!ser.includes("app.js")) process.exit(2);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure8_stem_total_content_bounds_source_tokens_named_basenames_survive():
    """Gate (b): ID/phone .js and joined 15-char chunks redact; M10 basenames survive."""
    script = _load_shipped_api_snippet(
        f"""
const specimens = [
  {json.dumps(ID_13 + ".js")},
  "0825551234567.js",
  {json.dumps(CHUNK15A + "-" + CHUNK15B + ".js")},
  {json.dumps(CHUNK15A + "~" + CHUNK15B)},
];
for (const seg of specimens) {{
  const url = api.scrubUrlDropsQueryAndToken("https://app.example/" + seg + "/z");
  if (url.includes({json.dumps(CHUNK15A[:8])}) || url.includes({json.dumps(ID_13[:8])})) process.exit(3);
}}
const m10 = api.scrubStackFramePath("static/js/bootstrap.bundle.min.js?v=1");
if (!m10.endsWith("bootstrap.bundle.min.js")) process.exit(4);
const analyze = api.scrubStackFramePath("static/js/analyze.js");
if (analyze !== "static/js/analyze.js") process.exit(5);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure8_origin_host_scrub_ordinary_cdn_survives():
    """Gate (c): sensitive host labels redact; ordinary origins survive."""
    script = _load_shipped_api_snippet(
        f"""
const longLabel = "x" + "Z".repeat(20);
const idHost = {json.dumps(ID_13)} + ".evil.example.com";
const url1 = api.scrubUrlDropsQueryAndToken("https://" + longLabel + ".example.com/path");
const url2 = api.scrubUrlDropsQueryAndToken("https://" + idHost + "/r");
const stack = api.scrubStackFramePath("https://" + idHost + "/static/app.js");
if (url1.includes("ZZZZ") || url2.includes({json.dumps(ID_13)})) process.exit(6);
if (!url1.includes("[host_redacted]")) process.exit(7);
const cdn = api.scrubStackFramePath("https://cdn.plot.ly/plotly-latest.min.js");
if (cdn !== "https://cdn.plot.ly/plotly-latest.min.js") process.exit(8);
const app = api.scrubUrlDropsQueryAndToken("https://app.example/company-profile/settings");
if (!app.includes("app.example")) process.exit(9);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure8_encoded_email_removed_from_text_metadata_fractional_timestamp_kept():
    """Gate (d)+(e): encoded email spans in message/logger; fractional epoch kept."""
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const msg = api.scrubMessageRedactsEmail("x {ENC_EMAIL} and {ENC_EMAIL_DBL} z");
if (msg.includes("user") || msg.includes("firm")) process.exit(10);
const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  timestamp: {FRAC_TS},
  logger: "log.{ENC_EMAIL}",
  message: {{ formatted: "see {ENC_EMAIL_DBL} now" }},
  exception: {{
    values: [{{
      type: "Err",
      value: "ctx {ENC_EMAIL}",
      stacktrace: {{
        frames: [{{ filename: "static/js/app.js", function: "fn_{ENC_EMAIL}", lineno: 1, in_app: true }}],
      }},
    }}],
  }},
}});
const ser = JSON.stringify(ev);
if (ser.includes("user") || ser.includes("firm.co")) process.exit(11);
if (!ser.includes(String({FRAC_TS}))) process.exit(12);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure8_digit_total_classifier_removed_phone_segment_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    digit_fn_start = src.index("  function segmentIsDigitHeavyPhoneOrId(seg) {")
    digit_fn_end = src.index("  function stemFailsTotalContentBound(stem) {", digit_fn_start)
    mutant = (
        src[:digit_fn_start]
        + """  function segmentIsDigitHeavyPhoneOrId(seg) {
    return false;
  }

"""
        + src[digit_fn_end:]
    )
    mutant = mutant.replace(
        "    if (countDigits(stem) >= PHONE_DIGIT_MIN) {\n      return true;\n    }\n",
        "",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure8_m_digit.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubUrlDropsQueryAndToken("https://app.example/082-555-1234/z");
if (!out.includes("082-555")) process.exit(0);
process.exit(15);
"""
        )
        assert proc.returncode == 15, "digit-total mutant must leak hyphen-phone segment"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure8_stem_total_bound_removed_id_js_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    if (stemFailsTotalContentBound(stem)) {\n      return false;\n    }\n",
        "",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure8_m_stem.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubUrlDropsQueryAndToken("https://app.example/{ID_13}.js/z");
if (!out.includes({json.dumps(ID_13)})) process.exit(0);
process.exit(16);
"""
        )
        assert proc.returncode == 16, "stem-total mutant must leak 13-digit.js"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure8_origin_scrub_removed_id_host_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace("        prefix = scrubOriginHost(u.origin);\n", "        prefix = u.origin;\n", 1)
    mutant = mutant.replace(
        "      return scrubOriginHost(u.origin) + path;\n",
        "      return u.origin + path;\n",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure8_m_origin.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubUrlDropsQueryAndToken("https://{ID_13}.evil.example.com/r");
if (!out.includes({json.dumps(ID_13)})) process.exit(0);
process.exit(17);
"""
        )
        assert proc.returncode == 17, "origin-scrub mutant must leak ID host label"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure8_encoded_email_pattern_removed_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    return redactBoundedEncodedEmails(text);\n",
        "    return text;\n",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure8_m_enc_email.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubMessageRedactsEmail("x {ENC_EMAIL} y");
if (!out.includes("user")) process.exit(0);
process.exit(18);
"""
        )
        assert proc.returncode == 18, "encoded-email mutant must leak local part"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure8_fractional_timestamp_floor_restored_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "      value >= MIN_EVENT_TIMESTAMP &&\n      value <= MAX_EVENT_TIMESTAMP\n    );",
        "      value >= MIN_EVENT_TIMESTAMP &&\n      value <= MAX_EVENT_TIMESTAMP &&\n      value === Math.floor(value)\n    );",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure8_m_frac_ts.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{ timestamp: {FRAC_TS}, platform: 'javascript', level: 'error' }});
if (JSON.stringify(ev).includes(String({FRAC_TS}))) process.exit(0);
process.exit(19);
"""
        )
        assert proc.returncode == 19, "fractional-timestamp mutant must drop fractional epoch"
    finally:
        tmp.unlink(missing_ok=True)


def test_cure8_impact_map_embedder_regression_e1_base_html_partial():
    """E1 templates/base.html — shipped scrubber APIs unchanged for core surfaces."""
    _require_node()
    script = _load_shipped_api_snippet(
        f"""
const route = api.scrubUrlDropsQueryAndToken('https://app.example/company-profile/settings');
if (!route.includes('company-profile')) process.exit(1);
const msg = api.scrubMessageRedactsEmail('{MARK}@example.com');
if (!msg.includes('[email_redacted]')) process.exit(2);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/base.html").read_text()


def test_cure8_impact_map_embedder_regression_e2_admin_layout():
    """E2 templates/admin/layout.html — admin stack paths still bounded."""
    _require_node()
    script = _load_shipped_api_snippet(
        """
const s = api.scrubStackFramePath('static/js/app.v2.js');
if (s !== 'static/js/app.v2.js') process.exit(3);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/admin/layout.html").read_text()


def test_cure8_impact_map_embedder_regression_e3_client_explain_mobile():
    """E3 client_explain/base_mobile.html — client-explain token path rule preserved."""
    _require_node()
    script = _load_shipped_api_snippet(
        """
const p = api.scrubClientExplainPath('/client-explain/SECRET123/step');
if (p !== '/client-explain/[token]/step') process.exit(4);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (
        "includes/sentry_browser.html"
        in (REPO_ROOT / "templates/client_explain/base_mobile.html").read_text()
    )