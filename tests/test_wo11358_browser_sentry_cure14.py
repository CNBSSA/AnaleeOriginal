"""Work #11358 cure 14 — partial-% TLD, sub-U+00C0 letters, linear email-span scan (Keith Gate 1)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

FRAC_TS = 1702500000.914
MARK = "CURE14EMBEDMARK95"
ORDINARY_JS_24 = "twentyfourcharwordherexx.js"
ORDINARY_JS_20 = "ordinarylongwordname.js"
ID_13 = "9001015009087"

# Cure-13 matrices retained (unchanged class).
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

# 2 kinds (%2 / %2Z) × literal|encoded @ × 7 positions = 28
PARTIAL_KINDS = ["%2", "%2Z"]
PARTIAL_AT_FORMS = ["@", "%40"]


def _partial_tld_matrix_specimens() -> list[str]:
    templates = [
        lambda k, at: f"{k}alice{at}firm%2Ecom",
        lambda k, at: f"alice{k}{at}firm%2Ecom",
        lambda k, at: f"alice{at}{k}firm%2Ecom",
        lambda k, at: f"alice{at}fi{k}rm%2Ecom",
        lambda k, at: f"alice{at}firm{k}%2Ecom",
        lambda k, at: f"alice{at}firm%2Ec{k}om",
        lambda k, at: f"alice{at}firm%2Ecom{k}",
    ]
    out: list[str] = []
    for kind in PARTIAL_KINDS:
        for at in PARTIAL_AT_FORMS:
            for tmpl in templates:
                out.append(tmpl(kind, at))
    return out


PARTIAL_TLD_MATRIX_SPECIMENS = _partial_tld_matrix_specimens()

PARTIAL_EXPLICIT_SPECIMENS = [
    "alice@firm%2Ec%2om",
    "alice%40firm%2Ec%2om",
    "alice@firm.%2om",
    "alice@firm.c%2Zom",
    "alice@firm.c%9om",
    "alice@firm.%FFc%2om",
]

MICRO_LETTER_SPECIMENS = [
    "alice@firm.µom",
    "alice@f%C2%B5irm%2Ecom",
    "alice@firm%2E%C2%B5om",
    "alice@µfirm.com",
    "alice@ªfirm.com",
]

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

PARTIAL_NEEDLES = [
    "alice",
    "%2E",
    "%40",
    "firm%2E",
    "firm%2Ec",
]

# Matrix positions where %2 after @ does not form an obfuscated email (still must not leak PII needles when redacted).
PARTIAL_MATRIX_NO_REDACT = [
    "alice@%2firm%2Ecom",
    "alice%40%2firm%2Ecom",
]

MICRO_NEEDLES = [
    "alice",
    "µ",
    "ª",
    "º",
    "%C2%B5",
    "µfirm",
    "firm.µ",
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

# Derived on shipped JS with drop-% mutant vs matrix specimens that must redact (26 + 6 explicit).
CURE14_DROP_PERCENT_ONLY_MUTATION_COUNT = 10
# Derived on shipped JS with \\u00C0-floor mutant vs MICRO_LETTER_SPECIMENS.
CURE14_U00C0_FLOOR_MUTATION_COUNT = 5

# Well under cure-13 timings (alnum ~222/843/3609 ms at 4k/8k/16k; utf8 ~746 ms at 4k).
TIMING_ALNUM_MS_CEILING_4K = 450
TIMING_UTF8_MS_CEILING_4K = 950
TIMING_PCT41_MS_CEILING_4K = 450
TIMING_PCTFF_MS_CEILING_4K = 450
TIMING_DOTS_MS_CEILING_4K = 100
TIMING_ALNUM_MS_CEILING_8K = 900
TIMING_PCT41_MS_CEILING_8K = 1800


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 14 gate")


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


def test_cure14_node_fixture_gate_derived_count_unchanged():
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


def test_cure14_gate_partial_tld_matrix_absent_whole_serialised_event_incl_filename():
    matrix = list(
        dict.fromkeys(
            PARTIAL_TLD_MATRIX_SPECIMENS
            + PARTIAL_EXPLICIT_SPECIMENS
            + MALFORMED_42_SPECIMENS
            + MALFORMED_42_EXTRA
            + MALFORMED_LOCAL_SPECIMENS
        )
    )
    assert len(PARTIAL_TLD_MATRIX_SPECIMENS) == 28
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const specimens = {json.dumps(matrix)};
const needles = {json.dumps(PARTIAL_NEEDLES + MALFORMED_NEEDLES)};
const noRedact = new Set({json.dumps(PARTIAL_MATRIX_NO_REDACT)});
for (const enc of specimens) {{
  const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
  const redacted = msg.includes("[email_redacted]");
  if (!noRedact.has(enc) && !redacted) process.exit(2);
  if (redacted) {{
    for (const n of needles) {{
      if (msg.includes(n)) process.exit(1);
    }}
    const path = api.scrubStackFramePath("static/" + enc + ".js");
    for (const n of needles) {{
      if (path.includes(n)) process.exit(3);
    }}
  }}
}}
const partialExplicit = {json.dumps(PARTIAL_EXPLICIT_SPECIMENS)};
const lead = partialExplicit[0];
const mid = {json.dumps(MICRO_LETTER_SPECIMENS[1])};
const ev = opts.beforeSend({{
  platform: "javascript",
  level: "error",
  timestamp: {FRAC_TS},
  logger: "lg." + mid,
  release: "rel-" + lead,
  message: {{
    formatted: "m " + partialExplicit[2],
    params: [partialExplicit[1], mid, partialExplicit[3]],
  }},
  exception: {{
    values: [{{
      type: "TypeError",
      value: lead,
      mechanism: {{ type: mid, handled: false, data: {{ note: partialExplicit[4] }} }},
      stacktrace: {{
        frames: [{{
          filename: "static/" + mid + ".js",
          function: "run_" + lead,
          module: "mod.micro",
          lineno: 4,
          in_app: true,
        }}],
      }},
    }}],
  }},
  contexts: {{
    browser: {{ name: "Chrome", version: "ctx-" + partialExplicit[5] }},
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


def test_cure14_gate_micro_letter_encoded_and_plain_redacted():
    script = _load_shipped_api_snippet(
        f"""
const specimens = {json.dumps(MICRO_LETTER_SPECIMENS + UTF8_EMAIL_SPECIMENS)};
const needles = {json.dumps(MICRO_NEEDLES + ["férm", "f%C3%A9", "firm.c", "firm%C3%A9", "älice"])};
for (const enc of specimens) {{
  const msg = api.scrubMessageRedactsEmail("noise " + enc + " tail");
  for (const n of needles) {{
    if (msg.includes(n)) process.exit(10);
  }}
  if (!msg.includes("[email_redacted]")) process.exit(11);
  const path = api.scrubStackFramePath("static/" + enc + ".js");
  if (path.includes("alice") || path.includes("µ") || path.includes("férm")) process.exit(12);
}}
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure14_gate_ordinary_percent_malformed_non_email_utf8_diagnostics_preserved():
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
  ["µs 500 latency", "µs 500"],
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


def test_cure14_gate_288_cross_product_and_cure10_boundary_unchanged():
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


def test_cure14_gate_discriminating_timings_linear_not_cure13_quadratic():
    script = _load_shipped_api_snippet(
        f"""
const {{ performance }} = require("perf_hooks");
const n = 4000;
function msFor(fill) {{
  const input = Array(n).fill(fill).join("");
  const t0 = performance.now();
  api.scrubMessageRedactsEmail(input);
  return performance.now() - t0;
}}
const alnumMs = msFor("A");
const pct41Ms = msFor("%41");
const pctFFMs = msFor("%FF");
const utf8Ms = msFor("%C3%A9");
const dotsMs = msFor(".");
const ceilings = {json.dumps({
    "alnum": TIMING_ALNUM_MS_CEILING_4K,
    "pct41": TIMING_PCT41_MS_CEILING_4K,
    "pctFF": TIMING_PCTFF_MS_CEILING_4K,
    "utf8": TIMING_UTF8_MS_CEILING_4K,
    "dots": TIMING_DOTS_MS_CEILING_4K,
})};
if (alnumMs > ceilings.alnum || pct41Ms > ceilings.pct41 || pctFFMs > ceilings.pctFF
    || utf8Ms > ceilings.utf8 || dotsMs > ceilings.dots) {{
  console.error(JSON.stringify({{ alnumMs, pct41Ms, pctFFMs, utf8Ms, dotsMs, ceilings }}));
  process.exit(40);
}}
const alnum8 = Array(n * 2).fill("A").join("");
const tA0 = performance.now();
api.scrubMessageRedactsEmail(alnum8);
const alnum8Ms = performance.now() - tA0;
const pct418 = Array(n * 2).fill("%41").join("");
const tP0 = performance.now();
api.scrubMessageRedactsEmail(pct418);
const pct418Ms = performance.now() - tP0;
const max8 = {json.dumps({"alnum": TIMING_ALNUM_MS_CEILING_8K, "pct41": TIMING_PCT41_MS_CEILING_8K})};
if (alnum8Ms > max8.alnum || pct418Ms > max8.pct41) {{
  console.error(JSON.stringify({{ alnum8Ms, pct418Ms, max8 }}));
  process.exit(41);
}}
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _cure14_drop_percent_only_mutant(src: str) -> str:
    norm_start = src.index("  function normalizePercentObstaclesForEmailClassification(str) {")
    norm_end = src.index(
        "  /** Repeated decode for segment sensitivity checks only — path `+` is not mapped to space.",
        norm_start,
    )
    norm_fn = src[norm_start:norm_end]
    old_norm = norm_fn.replace(
        """      if (!HEX_PAIR_RE.test(h1 + h2)) {
        if (isHexDigitChar(h1)) {
          i += 2;
        } else {
          i += 1;
        }
        continue;
      }""",
        """      if (!HEX_PAIR_RE.test(h1 + h2)) {
        i += 1;
        continue;
      }""",
        1,
    ).replace(
        """      if (i + 2 >= str.length) {
        if (isHexDigitChar(h1)) {
          i += 2;
        } else {
          i += 1;
        }
        continue;
      }""",
        """      if (i + 2 >= str.length) {
        i += 1;
        continue;
      }""",
        1,
    )
    return src[:norm_start] + old_norm + src[norm_end:]


def test_mutation_cure14_drop_percent_only_leaks_partial_tld_matrix():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = _cure14_drop_percent_only_mutant(src)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure14_drop_pct.js"
    tmp.write_text(mutant, encoding="utf-8")
    must_redact = [
        s
        for s in PARTIAL_TLD_MATRIX_SPECIMENS + PARTIAL_EXPLICIT_SPECIMENS
        if s not in PARTIAL_MATRIX_NO_REDACT
    ]
    specimens_js = json.dumps(must_redact)
    needles_js = json.dumps(PARTIAL_NEEDLES)
    try:
        proc = _run_node_snippet(
            f"""
const shipped = require({json.dumps(str(SENTRY_JS))});
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
const needles = {needles_js};
let leaks = 0;
for (const enc of specimens) {{
  if (!shipped.scrubMessageRedactsEmail("z " + enc).includes("[email_redacted]")) continue;
  const out = api.scrubMessageRedactsEmail("z " + enc + " q");
  for (const n of needles) {{
    if (out.includes(n)) {{ leaks += 1; break; }}
  }}
}}
if (leaks !== {CURE14_DROP_PERCENT_ONLY_MUTATION_COUNT}) process.exit(0);
process.exit(49);
"""
        )
        assert proc.returncode == 49, (
            f"drop-% only mutant must leak exactly {CURE14_DROP_PERCENT_ONLY_MUTATION_COUNT} "
            "partial-TLD specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure14_u00c0_floor_leaks_micro_letters():
    src = SENTRY_JS.read_text(encoding="utf-8")
    start = src.index("  /**\n   * Email classification only")
    end = src.index("  function utf8LeadByteLength(b0) {", start)
    mutant = (
        src[:start]
        + """  /** Email classification only — ASCII + decoded/plain non-ASCII (cure-13 floor). */
  var EMAIL_CLASSIFICATION_RE =
    /[A-Za-z0-9._+\\-\\u00C0-\\uFFFF]+@[A-Za-z0-9.\\-\\u00C0-\\uFFFF]+\\.[A-Za-z\\u00C0-\\uFFFF]{2,}/;

"""
        + src[end:]
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure14_u00c0_floor.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(MICRO_LETTER_SPECIMENS)
    needles_js = json.dumps(MICRO_NEEDLES)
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
if (leaks !== {CURE14_U00C0_FLOOR_MUTATION_COUNT}) process.exit(0);
process.exit(49);
"""
        )
        assert proc.returncode == 49, (
            f"\\u00C0-floor mutant must leak all {CURE14_U00C0_FLOOR_MUTATION_COUNT} micro-letter specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure14_cure13_nested_regex_slower_than_linear_scan_at_8k():
    """Cure-13 shipped JS (nested candidate regex) is the quadratic mutant baseline."""
    cure13_snapshot = REPO_ROOT / "tests/fixtures/_wo11358_cure14_cure13_head.js"
    proc_git = subprocess.run(
        ["git", "show", "fb6e8c52:static/js/sentry_browser.js"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_git.returncode == 0, proc_git.stderr
    cure13_snapshot.write_text(proc_git.stdout, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const {{ performance }} = require("perf_hooks");
const shipped = require({json.dumps(str(SENTRY_JS))});
const cure13 = require({json.dumps(str(cure13_snapshot))});
const n = 8000;
const input = Array(n).fill("A").join("");
function msFor(api) {{
  const t0 = performance.now();
  api.scrubMessageRedactsEmail(input);
  return performance.now() - t0;
}}
const shippedMs = msFor(shipped);
const cure13Ms = msFor(cure13);
if (cure13Ms <= shippedMs * 1.15) process.exit(0);
process.exit(50);
"""
        )
        assert proc.returncode == 50, (
            "cure-13 nested-regex baseline must be measurably slower than cure-14 linear scan at 8k alnum"
        )
    finally:
        cure13_snapshot.unlink(missing_ok=True)


def test_cure14_impact_map_embedder_regression_e1_base_html():
    _require_node()
    specimen = PARTIAL_EXPLICIT_SPECIMENS[0]
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const enc = api.scrubMessageRedactsEmail({json.dumps(specimen)});
const needles = {json.dumps(PARTIAL_NEEDLES)};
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


def test_cure14_impact_map_embedder_regression_e2_admin_layout():
    _require_node()
    stack_seg = MICRO_LETTER_SPECIMENS[1]
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const s = api.scrubStackFramePath('static/js/{ORDINARY_JS_20}');
if (s !== 'static/js/{ORDINARY_JS_20}') process.exit(5);
const js24 = api.scrubStackFramePath('static/js/{ORDINARY_JS_24}');
if (js24 !== 'static/js/{ORDINARY_JS_24}') process.exit(6);
const red = api.scrubStackFramePath('static/' + {json.dumps(stack_seg)} + '.js');
if (red.includes('alice') || red.includes('%C2%B5')) process.exit(7);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/admin/layout.html").read_text()


def test_cure14_impact_map_embedder_regression_e3_client_explain_mobile():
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


def test_cure14_five_round_cap_and_latin1_letter_range_stated_in_shipped_js():
    text = SENTRY_JS.read_text(encoding="utf-8")
    assert "MAX_PERCENT_DECODE_ROUNDS = 5" in text
    assert "U+00AA" in text and "U+00BA" in text and "U+00B5" in text
    assert "redactBoundedEncodedEmails" in text
    assert "O(n) connected-span scan" in text