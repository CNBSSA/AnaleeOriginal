"""Work #11358 cure 13 — domain/TLD tolerant classification decode + linear UTF-8 (Keith Gate 1)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

FRAC_TS = 1702500000.913
MARK = "CURE13EMBEDMARK94"
ORDINARY_JS_24 = "twentyfourcharwordherexx.js"
ORDINARY_JS_20 = "ordinarylongwordname.js"
ID_13 = "9001015009087"

# Cure-12 local-side malformed (unchanged class)
MALFORMED_LOCAL_SPECIMENS = [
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

# 3 malformed kinds × literal/encoded @ × 7 positions (domain + local positions)
MALFORMED_42_SPECIMENS = [
    "%ZZalice@firm%2Ecom",
    "alice%ZZ@firm%2Ecom",
    "alice@%ZZfirm%2Ecom",
    "alice@fi%ZZrm%2Ecom",
    "alice@firm%ZZ%2Ecom",
    "alice@firm%2Ec%ZZom",
    "alice@firm%2Ecom%ZZ",
    "%ZZalice%40firm%2Ecom",
    "alice%ZZ%40firm%2Ecom",
    "alice%40%ZZfirm%2Ecom",
    "alice%40fi%ZZrm%2Ecom",
    "alice%40firm%ZZ%2Ecom",
    "alice%40firm%2Ec%ZZom",
    "alice%40firm%2Ecom%ZZ",
    "%FFalice@firm%2Ecom",
    "alice%FF@firm%2Ecom",
    "alice@fi%FFrm%2Ecom",
    "alice@firm%2E%FFcom",
    "alice@firm%2Ec%FFom",
    "alice@firm%2Ecom%FF",
    "%FFalice%40firm%2Ecom",
    "alice%FF%40firm%2Ecom",
    "alice%40fi%FFrm%2Ecom",
    "alice%40firm%2E%FFcom",
    "alice%40firm%2Ec%FFom",
    "alice%40firm%2Ecom%FF",
    "ali%ce@firm%2Ecom",
    "alice%@firm%2Ecom",
    "alice@%firm%2Ecom",
    "alice@fi%rm%2Ecom",
    "alice@firm%%2Ecom",
    "alice@firm%2Ec%om",
    "alice@firm%2Ecom%",
    "ali%ce%40firm%2Ecom",
    "alice%40%firm%2Ecom",
    "alice%40fi%rm%2Ecom",
    "alice%40firm%%2Ecom",
    "alice%40firm%2Ec%om",
    "alice%40firm%2Ecom%",
]

MALFORMED_42_EXTRA = [
    "alice%2540firm%ZZ%252Ecom",
    "alice@mail%ZZ%2Efirm%2Ecom",
]

UTF8_EMAIL_SPECIMENS = [
    "alice@f%C3%A9rm%2Ecom",
    "alice@firm%C3%A9%2Ecom",
    "alice@férm.com",
    "alice@firm.cöm",
    "a%C3%A4lice@firm%2Ecom",
    "alice@firm%2Ecom",
]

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

MALFORMED_NEEDLES = [
    "alice",
    "%2B",
    "%2E",
    "%40",
    "firm%2E",
    "%61lice",
    "firm%252E",
    "f%C3%A9",
    "férm",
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

# Cure-12 gate leaked 24 of 42 domain-matrix positions with ASCII-only EMAIL_RE; re-derived on shipped JS.
CURE13_MALFORMED_42_MUTATION_COUNT = 24
CURE13_BREAK_ON_THROW_MUTATION_COUNT = 4
CURE13_UTF8_MUTATION_SPECIMENS = [
    "alice@f%C3%A9rm%2Ecom",
    "alice@firm%C3%A9%2Ecom",
    "alice@férm.com",
    "alice@firm.cöm",
]

# Long-span timing ceiling (ms) — generous; linear decode must stay under on shipped JS.
TIMING_MS_CEILING_4K = 2500


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 13 gate")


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


def test_cure13_node_fixture_gate_derived_count_unchanged():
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


def test_cure13_gate_malformed_42_matrix_absent_whole_serialised_event_incl_filename():
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const malformed = {json.dumps(MALFORMED_42_SPECIMENS + MALFORMED_42_EXTRA + MALFORMED_LOCAL_SPECIMENS)};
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
const mid = malformed[10];
const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  timestamp: {FRAC_TS},
  logger: "lg." + mid,
  release: "rel-" + lead,
  message: {{
    formatted: "m " + malformed[5],
    params: [malformed[1], malformed[2], malformed[3]],
  }},
  exception: {{
    values: [{{
      type: "TypeError",
      value: lead,
      mechanism: {{ type: mid, handled: false, data: {{ note: malformed[4] }} }},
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


def test_cure13_gate_utf8_domain_tld_encoded_and_plain_redacted():
    script = _load_shipped_api_snippet(
        f"""
const specimens = {json.dumps(UTF8_EMAIL_SPECIMENS)};
const needles = ["alice", "férm", "f%C3%A9", "firm.c", "firm%C3%A9", "älice"];
for (const enc of specimens) {{
  const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
  for (const n of needles) {{
    if (msg.includes(n)) process.exit(10);
  }}
  if (!msg.includes("[email_redacted]")) process.exit(11);
  const path = api.scrubStackFramePath("static/" + enc + ".js");
  if (path.includes("alice") || path.includes("férm")) process.exit(12);
}}
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure13_gate_ordinary_percent_malformed_non_email_utf8_diagnostics_preserved():
    script = _load_shipped_api_snippet(
        """
const cases = [
  ["err 100% tail", "100%"],
  ["rate 100%25 and sale-50%25", "100%25"],
  ["sale-50%25 only", "sale-50%25"],
  ["bad %ZZ token", "%ZZ"],
  ["byte %FF here", "%FF"],
  ["path%2Fstatic%2Fapp.js", "path%2Fstatic%2Fapp.js"],
  ["width%3D100%25", "width%3D100%25"],
  ["lead %40media", "%40media"],
  ["caf%C3%A9 shop", "caf%C3%A9"],
  ["file caf%C3%A9.js", "caf%C3%A9.js"],
];
for (const [inp, needle] of cases) {
  const out = api.scrubMessageRedactsEmail(inp);
  if (!out.includes(needle)) process.exit(20);
}
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure13_gate_288_cross_product_and_cure10_boundary_unchanged():
    script = _load_shipped_api_snippet(
        f"""
const locals = [
  "alice", "%61lice", "alice%2Bdot", "alice%2Esmith", "alice%5Fsmith",
  "alice%2Dsmith", "alice%252Bdot", "plain", "z",
];
const atForms = ["@", "%40", "%2540", "%252540"];
const domains = [
  "firm%2Ecom", "firm%252Ecom", "firm.com", "mail.firm%2Eco",
  "b%2Eco", "sub.mail%2Efirm%2Ecom", "firm%2Eco", "mail%2Efirm%2Ecom",
];
const needles = {json.dumps(PRIOR_NEEDLES)};
let count = 0;
for (const loc of locals) {{
  for (const at of atForms) {{
    for (const dom of domains) {{
      count += 1;
      const enc = loc + at + dom;
      const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
      for (const n of needles) {{
        if (msg.includes(n)) process.exit(30);
      }}
      if (!msg.includes("[email_redacted]")) process.exit(31);
    }}
  }}
}}
if (count !== 288) process.exit(32);
const js24 = {json.dumps(ORDINARY_JS_24)};
if (api.scrubStackFramePath("/static/" + js24) !== "/static/" + js24) process.exit(33);
const idJs = api.scrubUrlDropsQueryAndToken("https://app.example/{ID_13}.js/z");
if (idJs.includes({json.dumps(ID_13)})) process.exit(34);
const ord = api.scrubStackFramePath("static/js/bootstrap.bundle.min.js");
if (ord !== "static/js/bootstrap.bundle.min.js") process.exit(35);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure13_gate_long_spans_timing_bounded():
    script = _load_shipped_api_snippet(
        f"""
const {{ performance }} = require("perf_hooks");
const ceiling = {TIMING_MS_CEILING_4K};
const n = 4000;
function msFor(field) {{
  let input;
  if (field === "valid") input = Array(n).fill("%41").join("");
  else if (field === "invalid") input = Array(n).fill("%FF").join("");
  else input = Array(n).fill("%C3%A9").join("");
  const t0 = performance.now();
  api.scrubMessageRedactsEmail(input);
  return performance.now() - t0;
}}
const validMs = msFor("valid");
const invalidMs = msFor("invalid");
const utf8Ms = msFor("utf8");
if (validMs > ceiling || invalidMs > ceiling || utf8Ms > ceiling) {{
  console.error(JSON.stringify({{ validMs, invalidMs, utf8Ms, ceiling }}));
  process.exit(40);
}}
const doubled = Array(n * 2).fill("%41").join("");
const t0 = performance.now();
api.scrubMessageRedactsEmail(doubled);
const doubleMs = performance.now() - t0;
if (doubleMs > ceiling * 4.5) process.exit(41);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mutation_cure13_skip_normalize_obstacles_leaks_domain_malformed_matrix():
    src = SENTRY_JS.read_text(encoding="utf-8")
    needle = "    var normalized = normalizePercentObstaclesForEmailClassification(decoded);\n"
    assert needle in src
    mutant = src.replace(
        needle,
        "    var normalized = decoded;\n",
    ).replace(
        "    EMAIL_CLASSIFICATION_RE.lastIndex = 0;\n    return EMAIL_CLASSIFICATION_RE.test(normalized);",
        "    EMAIL_RE.lastIndex = 0;\n    return EMAIL_RE.test(normalized);",
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure13_no_normalize.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(list(dict.fromkeys(MALFORMED_42_SPECIMENS + MALFORMED_42_EXTRA)))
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
if (leaks !== {CURE13_MALFORMED_42_MUTATION_COUNT}) process.exit(0);
process.exit(49);
"""
        )
        assert proc.returncode == 49, (
            f"normalize obstacles mutant must leak all {CURE13_MALFORMED_42_MUTATION_COUNT} "
            "domain-matrix specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure13_break_on_first_utf8_throw_leaks_utf8_emails():
    src = SENTRY_JS.read_text(encoding="utf-8")
    fn_start = src.index("  function decodePercentTolerantOneRound(str) {")
    fn_end = src.index("  /**\n   * Classification-only: drop malformed percent", fn_start)
    cure12_block = """  function decodePercentTolerantOneRound(str) {
    var out = "";
    var i = 0;
    while (i < str.length) {
      if (str.charCodeAt(i) !== 37) {
        out += str.charAt(i);
        i += 1;
        continue;
      }
      if (i + 2 >= str.length) {
        out += str.substring(i);
        break;
      }
      var h1 = str.charAt(i + 1);
      var h2 = str.charAt(i + 2);
      if (!HEX_PAIR_RE.test(h1 + h2)) {
        out += str.charAt(i);
        i += 1;
        continue;
      }
      var tripletCount = 0;
      var scan = i;
      while (scan + 2 < str.length && str.charCodeAt(scan) === 37) {
        var a = str.charAt(scan + 1);
        var b = str.charAt(scan + 2);
        if (!HEX_PAIR_RE.test(a + b)) {
          break;
        }
        tripletCount += 1;
        scan += 3;
      }
      var bestLen = 0;
      var bestDecoded = null;
      var t;
      for (t = 1; t <= tripletCount; t++) {
        try {
          var chunk = str.substring(i, i + t * 3);
          var decoded = decodeURIComponent(chunk);
          bestDecoded = decoded;
          bestLen = t;
        } catch (_e) {
          break;
        }
      }
      if (bestLen > 0 && bestDecoded !== null) {
        out += bestDecoded;
        i += bestLen * 3;
      } else {
        out += str.charAt(i);
        i += 1;
      }
    }
    return out;
  }

"""
    mutant = (
        src[:fn_start]
        + cure12_block
        + src[fn_end:].replace(
            "    var normalized = normalizePercentObstaclesForEmailClassification(decoded);\n",
            "    var normalized = decoded;\n",
        ).replace(
            "    EMAIL_CLASSIFICATION_RE.lastIndex = 0;\n    return EMAIL_CLASSIFICATION_RE.test(normalized);",
            "    EMAIL_RE.lastIndex = 0;\n    return EMAIL_RE.test(normalized);",
        )
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure13_break_throw.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(CURE13_UTF8_MUTATION_SPECIMENS)
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
let leaks = 0;
for (const enc of specimens) {{
  const out = api.scrubMessageRedactsEmail("x " + enc + " y");
  if (
    out.includes("alice")
    || out.includes("f%C3%A9")
    || out.includes("firm%C3%A9")
    || out.includes("f\\u00e9rm")
  ) {{
    leaks += 1;
  }}
}}
if (leaks !== {CURE13_BREAK_ON_THROW_MUTATION_COUNT}) process.exit(0);
process.exit(49);
"""
        )
        assert proc.returncode == 49, (
            f"break-on-throw mutant must leak all {CURE13_BREAK_ON_THROW_MUTATION_COUNT} UTF-8 specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_cure13_impact_map_embedder_regression_e1_base_html():
    _require_node()
    specimen = MALFORMED_42_SPECIMENS[3]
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


def test_cure13_impact_map_embedder_regression_e2_admin_layout():
    _require_node()
    stack_seg = UTF8_EMAIL_SPECIMENS[0]
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const s = api.scrubStackFramePath('static/js/{ORDINARY_JS_20}');
if (s !== 'static/js/{ORDINARY_JS_20}') process.exit(5);
const js24 = api.scrubStackFramePath('static/js/{ORDINARY_JS_24}');
if (js24 !== 'static/js/{ORDINARY_JS_24}') process.exit(6);
const red = api.scrubStackFramePath('static/' + {json.dumps(stack_seg)} + '.js');
if (red.includes('alice') || red.includes('f%C3%A9')) process.exit(7);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/admin/layout.html").read_text()


def test_cure13_impact_map_embedder_regression_e3_client_explain_mobile():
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


def test_cure13_five_round_cap_stated_in_shipped_js():
    text = SENTRY_JS.read_text(encoding="utf-8")
    assert "MAX_PERCENT_DECODE_ROUNDS = 5" in text
    assert "decodeSegmentForClassification" in text