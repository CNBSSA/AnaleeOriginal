"""Work #11358 cure 12 — tolerant bounded decode for classification (malformed % never aborts)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

FRAC_TS = 1702500000.891
MARK = "CURE12EMBEDMARK93"
ORDINARY_JS_24 = "twentyfourcharwordherexx.js"
ORDINARY_JS_20 = "ordinarylongwordname.js"

# Keith Gate 1 cure-12 malformed × position (prefix / infix / suffix) × literal/encoded @
MALFORMED_EMAIL_SPECIMENS = [
    "alice%2Bdot@firm%2Ecom%",
    "alice%2Bdot@firm%2Ecom%ZZ",
    "alice%2Bdot@firm%2Ecom%2",
    "alice@firm%2Ecom%FF",
    "%ZZalice@firm%2Ecom",
    "alice%ZZ@firm%2Ecom",
    "%FFalice@firm%2Ecom",
    "alice%40firm%2Ecom%",
    "alice%2Bdot@firm%2Ecom-100%",
]

# Prior cure-11 cross-product + cure-10 arms (unchanged classes)
MIXED_LITERAL_AT_ENC_DOMAIN = [
    "%61lice@firm%2Ecom",
    "alice%2Bdot@firm%2Ecom",
    "alice%2Esmith@firm%2Ecom",
    "alice%5Fsmith@firm%2Ecom",
    "alice%2Dsmith@firm%2Ecom",
    "alice%252Bdot@firm%252Ecom",
]
ENC_AT_DOMAIN = "alice%40firm%2Ecom"
ENC_AT_DBL_DOMAIN = "alice%2540firm%252Ecom"
PLAIN_AT_ENC = "plain@firm%2Ecom"
SUBDOMAIN = "alice@mail.firm%2Eco"
MINIMAL = "a%40b%2Eco"
ENC_SUBDOMAIN_DEEP = "z%40sub.mail%2Efirm%2Ecom"

ID_13 = "9001015009087"

CURE12_MALFORMED_MUTATION_COUNT = len(MALFORMED_EMAIL_SPECIMENS)

MALFORMED_NEEDLES = [
    "alice",
    "%2B",
    "%2E",
    "%40",
    "firm%2E",
    "%61lice",
    "firm%252E",
]

PRIOR_NEEDLES = [
    "alice",
    "plain@",
    "mail.firm",
    "sub.mail",
    "%61lice",
    "%2B",
    "%2E",
    "%5F",
    "%252B",
    "%252E",
    "%2540",
    "firm%2E",
    "firm%252E",
]


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 12 gate")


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


def test_cure12_node_fixture_gate_derived_count_unchanged():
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


def test_cure12_gate_malformed_percent_absent_whole_serialised_event_incl_filename():
    """Tolerant decode: emails beside malformed % never leak; stack segment filename included."""
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const malformed = {json.dumps(MALFORMED_EMAIL_SPECIMENS)};
const needles = {json.dumps(MALFORMED_NEEDLES)};
for (const enc of malformed) {{
  const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
  for (const n of needles) {{
    if (msg.includes(n)) process.exit(1);
  }}
  if (!msg.includes("[email_redacted]")) process.exit(2);
  const path = api.scrubStackFramePath("static/" + enc + ".js");
  for (const n of needles) {{
    if (path.includes(n)) process.exit(3);
  }}
}}
const lead = malformed[0];
const mid = malformed[4];
const suf = malformed[8];
const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  timestamp: {FRAC_TS},
  logger: "lg." + mid,
  release: "rel-" + lead,
  message: {{
    formatted: "m " + suf,
    params: [malformed[1], malformed[2], malformed[3]],
  }},
  exception: {{
    values: [{{
      type: "TypeError",
      value: lead,
      mechanism: {{ type: mid, handled: false, data: {{ note: suf }} }},
      stacktrace: {{
        frames: [{{
          filename: "static/" + mid + ".js",
          function: "run_" + malformed[1],
          module: "mod." + malformed[2],
          lineno: 4,
          in_app: true,
        }}],
      }},
    }}],
  }},
  contexts: {{
    browser: {{ name: "Chrome", version: "ctx-" + malformed[3] }},
    rogue: {{ secret: "drop" }},
  }},
}});
const ser = JSON.stringify(ev);
for (const n of needles) {{
  if (ser.includes(n)) process.exit(4);
}}
if (!ser.includes("TypeError") || ser.includes("static/alice")) process.exit(5);
if (!ser.includes(String({FRAC_TS}))) process.exit(6);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure12_gate_ordinary_percent_and_malformed_non_email_preserved():
    script = _load_shipped_api_snippet(
        """
const plain = api.scrubMessageRedactsEmail("err 100% tail");
if (!plain.includes("100%")) process.exit(10);
const enc = api.scrubMessageRedactsEmail("rate 100%25 and sale-50%25");
if (!enc.includes("100%25") || !enc.includes("sale-50%25")) process.exit(11);
const alone = api.scrubMessageRedactsEmail("bad %ZZ token");
if (!alone.includes("%ZZ")) process.exit(12);
const path = api.scrubMessageRedactsEmail("path%2Fstatic%2Fapp.js width%3D100%25 %40media");
if (!path.includes("path%2Fstatic%2Fapp.js") || !path.includes("width%3D100%25")) process.exit(13);
if (!path.includes("%40media")) process.exit(14);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure12_gate_prior_cure11_cross_product_and_cure10_boundary_unchanged():
    script = _load_shipped_api_snippet(
        f"""
const mixed = {json.dumps(MIXED_LITERAL_AT_ENC_DOMAIN)};
const also = {json.dumps([ENC_AT_DOMAIN, ENC_AT_DBL_DOMAIN, PLAIN_AT_ENC, SUBDOMAIN, MINIMAL, ENC_SUBDOMAIN_DEEP])};
const specimens = mixed.concat(also);
const needles = {json.dumps(PRIOR_NEEDLES)};
for (const enc of specimens) {{
  const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
  for (const n of needles) {{
    if (msg.includes(n)) process.exit(20);
  }}
  if (!msg.includes("[email_redacted]")) process.exit(21);
}}
const js24 = {json.dumps(ORDINARY_JS_24)};
if (api.scrubStackFramePath("/static/" + js24) !== "/static/" + js24) process.exit(22);
const idJs = api.scrubUrlDropsQueryAndToken("https://app.example/{ID_13}.js/z");
if (idJs.includes({json.dumps(ID_13)})) process.exit(23);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure12_all_or_nothing_decodeURIComponent_leaks_malformed_forms():
    """Restoring cure-11 all-or-nothing decode must leak every malformed specimen (exact tally)."""
    src = SENTRY_JS.read_text(encoding="utf-8")
    shipped_decode_seg = """  /** Repeated decode for segment sensitivity checks only — path `+` is not mapped to space. */
  function decodeSegmentForClassification(seg) {
    if (!seg || typeof seg !== "string") {
      return seg;
    }
    var current = seg;
    for (var round = 0; round < MAX_PERCENT_DECODE_ROUNDS; round++) {
      var next = decodePercentTolerantOneRound(current);
      if (next === current) {
        break;
      }
      current = next;
    }
    return current;
  }"""
    all_or_nothing_decode_seg = """  /** Repeated decode for segment sensitivity checks only — path `+` is not mapped to space. */
  function decodeSegmentForClassification(seg) {
    if (!seg || typeof seg !== "string") {
      return seg;
    }
    var current = seg;
    for (var round = 0; round < MAX_PERCENT_DECODE_ROUNDS; round++) {
      var next = current;
      try {
        next = decodeURIComponent(current);
      } catch (_e) {
        break;
      }
      if (next === current) {
        break;
      }
      current = next;
    }
    return current;
  }"""
    if shipped_decode_seg not in src:
        pytest.fail("cure-12 all-or-nothing decode mutant anchor not found in shipped JS")
    mutant = src.replace(shipped_decode_seg, all_or_nothing_decode_seg, 1)
    mutant = mutant.replace(
        "    var normalized = normalizePercentObstaclesForEmailClassification(decoded);\n",
        "    var normalized = decoded;\n",
    ).replace(
        "    EMAIL_CLASSIFICATION_RE.lastIndex = 0;\n    return EMAIL_CLASSIFICATION_RE.test(normalized);",
        "    EMAIL_RE.lastIndex = 0;\n    return EMAIL_RE.test(normalized);",
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure12_m_all_or_nothing_decode.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(MALFORMED_EMAIL_SPECIMENS)
    needles_js = json.dumps(MALFORMED_NEEDLES)
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
const needles = {needles_js};
let leaks = 0;
for (const enc of specimens) {{
  const out = api.scrubMessageRedactsEmail("z " + enc + " q");
  for (const n of needles) {{
    if (out.includes(n)) {{ leaks += 1; break; }}
  }}
}}
if (leaks !== {CURE12_MALFORMED_MUTATION_COUNT}) process.exit(0);
process.exit(49);
"""
        )
        assert proc.returncode == 49, (
            f"all-or-nothing decode mutant must leak all {CURE12_MALFORMED_MUTATION_COUNT} "
            "malformed specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_cure12_impact_map_embedder_regression_e1_base_html():
    _require_node()
    specimen = MALFORMED_EMAIL_SPECIMENS[1]
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const enc = api.scrubMessageRedactsEmail({json.dumps(specimen)});
const needles = {json.dumps(MALFORMED_NEEDLES)};
for (const n of needles) {{
  if (enc.includes(n)) process.exit(1);
}}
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


def test_cure12_impact_map_embedder_regression_e2_admin_layout():
    _require_node()
    stack_seg = MALFORMED_EMAIL_SPECIMENS[0]
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const s = api.scrubStackFramePath('static/js/{ORDINARY_JS_20}');
if (s !== 'static/js/{ORDINARY_JS_20}') process.exit(5);
const js24 = api.scrubStackFramePath('static/js/{ORDINARY_JS_24}');
if (js24 !== 'static/js/{ORDINARY_JS_24}') process.exit(6);
const red = api.scrubStackFramePath('static/' + {json.dumps(stack_seg)} + '.js');
if (red.includes('alice') || red.includes('firm%2E')) process.exit(7);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/admin/layout.html").read_text()


def test_cure12_impact_map_embedder_regression_e3_client_explain_mobile():
    _require_node()
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            """
const p = api.scrubClientExplainPath('/client-explain/SECRET123/step');
if (p !== '/client-explain/[token]/step') process.exit(8);
const msg = api.scrubMessageRedactsEmail('a+b@c.com');
if (!msg.includes('[email_redacted]')) process.exit(9);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (
        "includes/sentry_browser.html"
        in (REPO_ROOT / "templates/client_explain/base_mobile.html").read_text()
    )