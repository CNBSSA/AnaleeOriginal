"""Work #11358 cure 11 — unified encoded-email candidate (percent local + literal/encoded @)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

FRAC_TS = 1702500000.789
MARK = "CURE11EMBEDMARK91"
ORDINARY_JS_24 = "twentyfourcharwordherexx.js"
ORDINARY_JS_20 = "ordinarylongwordname.js"

# Cross-product: encoded local variants × literal @ × encoded domain (Keith blocker set)
MIXED_LITERAL_AT_ENC_DOMAIN = [
    "%61lice@firm%2Ecom",
    "alice%2Bdot@firm%2Ecom",
    "alice%2Esmith@firm%2Ecom",
    "alice%5Fsmith@firm%2Ecom",
    "alice%2Dsmith@firm%2Ecom",
    "alice%252Bdot@firm%252Ecom",
]

# Prior cure-10 no-literal-dot + plain local + subdomain + encoded @ + minimal
ENC_AT_DOMAIN = "alice%40firm%2Ecom"
ENC_AT_DBL_DOMAIN = "alice%2540firm%252Ecom"
PLAIN_AT_ENC = "plain@firm%2Ecom"
SUBDOMAIN = "alice@mail.firm%2Eco"
MINIMAL = "a%40b%2Eco"
ENC_SUBDOMAIN_DEEP = "z%40sub.mail%2Efirm%2Ecom"

CURE10_JS_BOUNDARY = "twentyfourcharwordherexx.js"
ID_13 = "9001015009087"

# Biting mutation count: one RED check per mixed specimen (exact tally)
CURE11_MIXED_MUTATION_COUNT = len(MIXED_LITERAL_AT_ENC_DOMAIN)


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 11 gate")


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


def test_cure11_node_fixture_gate_derived_count_matches_shipped_js():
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


def test_cure11_gate_unified_candidate_cross_product_absent_whole_serialised_event():
    """Percent on both sides of literal/encoded @; whole serialised event; ordinary percent kept."""
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const mixed = {json.dumps(MIXED_LITERAL_AT_ENC_DOMAIN)};
const also = {json.dumps([ENC_AT_DOMAIN, ENC_AT_DBL_DOMAIN, PLAIN_AT_ENC, SUBDOMAIN, MINIMAL, ENC_SUBDOMAIN_DEEP])};
const specimens = mixed.concat(also);
const needles = [
  "alice", "plain@", "mail.firm", "sub.mail", "%61lice", "%2B", "%2E", "%5F", "%5D",
  "%252B", "%252E", "%2540", "firm%2E", "firm%252E",
];
for (const enc of specimens) {{
  const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
  for (const n of needles) {{
    if (msg.includes(n)) process.exit(1);
  }}
  if (!msg.includes("[email_redacted]")) process.exit(2);
}}
const pct = api.scrubMessageRedactsEmail("rate 100%25 and space%20ok path%2Fstatic%2Fapp.js");
if (!pct.includes("100%25") || !pct.includes("%20") || !pct.includes("path%2Fstatic")) process.exit(3);

const lead = mixed[0];
const dbl = mixed[5];
const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  timestamp: {FRAC_TS},
  logger: "lg." + dbl,
  release: "rel-" + mixed[1],
  message: {{
    formatted: "m " + lead,
    params: [mixed[2], mixed[3], mixed[4], also[2]],
  }},
  exception: {{
    values: [{{
      type: "TypeError",
      value: lead,
      mechanism: {{ type: dbl, handled: false, data: {{ note: also[4] }} }},
      stacktrace: {{
        frames: [{{
          filename: "static/js/analyze.js",
          function: "run_" + mixed[2],
          module: "mod." + mixed[3],
          lineno: 4,
          in_app: true,
        }}],
      }},
    }}],
  }},
  contexts: {{
    browser: {{ name: "Chrome", version: "ctx-" + also[5] }},
    rogue: {{ secret: "drop" }},
  }},
}});
const ser = JSON.stringify(ev);
for (const n of needles) {{
  if (ser.includes(n)) process.exit(4);
}}
if (!ser.includes("TypeError") || !ser.includes("analyze.js")) process.exit(5);
if (!ser.includes(String({FRAC_TS}))) process.exit(6);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure11_gate_b_cure10_js_boundary_unchanged():
    script = _load_shipped_api_snippet(
        f"""
const js24 = {json.dumps(ORDINARY_JS_24)};
if (api.scrubStackFramePath("/static/" + js24) !== "/static/" + js24) process.exit(10);
const overCap = "a".repeat(25) + ".js";
if (api.scrubStackFramePath("/static/" + overCap).includes("aaaa")) process.exit(11);
const idJs = api.scrubUrlDropsQueryAndToken("https://app.example/{ID_13}.js/z");
if (idJs.includes({json.dumps(ID_13)})) process.exit(12);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure11_two_arm_regex_restored_leaks_mixed_local_literal_at():
    """Restoring cure-10 split candidate arms must leak percent-local + literal @ specimens."""
    src = SENTRY_JS.read_text(encoding="utf-8")
    linear_block = re.search(
        r"  /\*\* O\(n\) connected-span scan[\s\S]*?return out;\n  \}",
        src,
    )
    if not linear_block:
        pytest.fail("expected cure-14 linear redactBoundedEncodedEmails in shipped JS")
    split_arms = (
        "/(?:[A-Za-z0-9._+-]*@[A-Za-z0-9._%+-]*(?:%[0-9A-Fa-f]{2})+[A-Za-z0-9._%-]*)"
        "|(?:(?:[A-Za-z0-9._%+-]*%[0-9A-Fa-f]{2})+[A-Za-z0-9._%+-]*)/gi"
    )
    regex_redact = f"""  function redactBoundedEncodedEmails(text) {{
    if (!text || typeof text !== "string") {{
      return text;
    }}
  var SPLIT_ARM_ENCODED_EMAIL_RE = {split_arms};
    return text.replace(SPLIT_ARM_ENCODED_EMAIL_RE, function (m) {{
      if (decodedSpanLooksLikeEmail(m)) {{
        return "[email_redacted]";
      }}
      return m;
    }});
  }}"""
    mutant = src.replace(linear_block.group(0), regex_redact, 1)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure11_m_two_arm.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(MIXED_LITERAL_AT_ENC_DOMAIN)
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
let leaks = 0;
for (const enc of specimens) {{
  const out = api.scrubMessageRedactsEmail("z " + enc + " q");
  if (out.includes("alice") || out.includes("%61lice") || out.includes("%2Bdot")) leaks += 1;
}}
if (leaks !== {CURE11_MIXED_MUTATION_COUNT}) process.exit(0);
process.exit(37);
"""
        )
        assert proc.returncode == 37, (
            f"two-arm mutant must leak all {CURE11_MIXED_MUTATION_COUNT} mixed specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure11_bounded_email_disabled_leaks_mixed_specimen():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    return redactBoundedEncodedEmails(text);\n",
        "    return text;\n",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure11_m_bounded_email.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimen = MIXED_LITERAL_AT_ENC_DOMAIN[0]
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubMessageRedactsEmail("z {specimen} q");
if (!out.includes("%61lice")) process.exit(0);
process.exit(38);
"""
        )
        assert proc.returncode == 38, "bounded-email bypass must leak mixed specimen"
    finally:
        tmp.unlink(missing_ok=True)


def test_cure11_impact_map_embedder_regression_e1_base_html():
    _require_node()
    specimen = MIXED_LITERAL_AT_ENC_DOMAIN[1]
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const enc = api.scrubMessageRedactsEmail({json.dumps(specimen)});
if (enc.includes("alice") || enc.includes("%2B")) process.exit(1);
if (!enc.includes("[email_redacted]")) process.exit(2);
const route = api.scrubUrlDropsQueryAndToken('https://app.example/company-profile/settings');
if (!route.includes('company-profile')) process.exit(3);
const mark = api.scrubMessageRedactsEmail({json.dumps(MARK + '@example.com')});
if (!mark.includes('[email_redacted]')) process.exit(4);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/base.html").read_text()


def test_cure11_impact_map_embedder_regression_e2_admin_layout():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const s = api.scrubStackFramePath('static/js/{ORDINARY_JS_20}');
if (s !== 'static/js/{ORDINARY_JS_20}') process.exit(5);
const js24 = api.scrubStackFramePath('static/js/{ORDINARY_JS_24}');
if (js24 !== 'static/js/{ORDINARY_JS_24}') process.exit(6);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/admin/layout.html").read_text()


def test_cure11_impact_map_embedder_regression_e3_client_explain_mobile():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            """
const p = api.scrubClientExplainPath('/client-explain/SECRET123/step');
if (p !== '/client-explain/[token]/step') process.exit(7);
const msg = api.scrubMessageRedactsEmail('a+b@c.com');
if (!msg.includes('[email_redacted]')) process.exit(8);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (
        "includes/sentry_browser.html"
        in (REPO_ROOT / "templates/client_explain/base_mobile.html").read_text()
    )