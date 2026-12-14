"""Work #11358 cure 16 — phones, linear triggers, email window, encoded-@ depth (Keith Gate 1)."""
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
MARK = "CURE16EMBEDMARK95"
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

# Linear/bounded whole-message scrub (cure-14 unguarded EMAIL/DOTTED regexes were ~4× per 2× input at 4k/8k/16k).
TIMING_SPAN_4K = 4000
TIMING_SPAN_8K = 8000
TIMING_SPAN_16K = 16000
TIMING_MAX_CONSECUTIVE_RATIO = 2.75
TIMING_MS_CEILING_BY_FILL_4K = {
    "A": 120,
    "%41": 120,
    "%FF": 120,
    "%C3%A9": 120,
    ".": 80,
    "1": 120,
}
TIMING_MS_CEILING_BY_FILL_16K = {
    "A": 350,
    "%41": 350,
    "%FF": 350,
    "%C3%A9": 350,
    ".": 250,
    "1": 350,
}

# Spaced/separated SA phones (cure-15 \\d{{10}} guard leaked these).
PHONE_MESSAGE_SPECIMENS = [
    "+27 82 555 1234",
    "082 555 1234",
    "082-555-1234",
    "(082) 555 1234",
    "082555 1234",
    "800101 5009087",
    "082555123",
]

PLAIN_EMAIL_WINDOW_SPECIMENS = [
    ("foo@bar", "foo@bar"),
    ("x@y", "x@y"),
    ("john@@example.com", "john@@[token_redacted]"),
]

ENC_AT_DEPTH_SPECIMENS = [
    "user%252540example.com",
    "user%25252540example.com",
]

# Enumerated %40/%2540/%252540 list misses depth-4+ encodings (cure-15 blocker 4).
ENC_AT_DEPTH_ENUM_LEAK_SPECIMENS = [
    "user%25252540example.com",
]

# Trigger-bearing fills — cure-15 timings were homogeneous-only; these RED on cure-15 head.
TIMING_TRIGGER_FILLS = {
    "A.": lambda n: "A" * n + ".",
    "A.B": lambda n: "A" * n + "." + "B" * n,
    "A@": lambda n: "A" * n + "@",
    "@A": lambda n: "@" + "A" * n,
    "A@b.": lambda n: "A" * n + "@b.",
    "A%40b.": lambda n: "A" * n + "%40b.",
}

TIMING_SPAN_32K = 32000
TIMING_MS_CEILING_TRIGGER_4K = 180
TIMING_MS_CEILING_TRIGGER_32K = 900

# Mutations (executed on shipped JS): counts of specimens that must leak when broken.
CURE16_PHONE_GUARD_MUTATION_COUNT = len(PHONE_MESSAGE_SPECIMENS)
CURE16_EMAIL_DUP_MUTATION_COUNT = 2  # foo@bar, x@y amplify local part when duplication returns
CURE16_ENCODED_AT_DEPTH_MUTATION_COUNT = len(ENC_AT_DEPTH_ENUM_LEAK_SPECIMENS)


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 16 gate")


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


def test_cure16_node_fixture_gate_derived_count_unchanged():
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


def test_cure16_gate_partial_tld_matrix_absent_whole_serialised_event_incl_filename():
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


def test_cure16_gate_micro_letter_encoded_and_plain_redacted():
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


def test_cure16_gate_ordinary_percent_malformed_non_email_utf8_diagnostics_preserved():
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


def test_cure16_gate_288_cross_product_and_cure10_boundary_unchanged():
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


def test_cure16_gate_spaced_sa_phones_redacted_message_and_scrub_event():
    specimens_js = json.dumps(PHONE_MESSAGE_SPECIMENS)
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const specimens = {specimens_js};
for (const phone of specimens) {{
  const msg = api.scrubMessageRedactsEmail("err " + phone + " tail");
  if (msg.includes(phone)) process.exit(1);
  if (!msg.includes("[phone_redacted]")) process.exit(2);
  const ev = api.scrubEvent({{
    message: {{ formatted: "fail " + phone }},
    exception: {{ values: [{{ value: phone }}] }},
  }});
  const ser = JSON.stringify(ev);
  if (ser.includes(phone)) process.exit(3);
}}
const diag = api.scrubMessageRedactsEmail("status 500 in 2026");
if (!diag.includes("500") || !diag.includes("2026")) process.exit(4);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure16_gate_plain_email_window_exact_no_duplication():
    pairs_js = json.dumps(PLAIN_EMAIL_WINDOW_SPECIMENS)
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const pairs = {pairs_js};
for (const [inp, expected] of pairs) {{
  const out = api.scrubMessageRedactsEmail(inp);
  if (out !== expected) {{
    console.error(JSON.stringify({{ inp, out, expected }}));
    process.exit(1);
  }}
}}
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure16_gate_encoded_at_general_depth_five_rounds():
    specimens_js = json.dumps(ENC_AT_DEPTH_SPECIMENS)
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const specimens = {specimens_js};
for (const enc of specimens) {{
  const out = api.scrubMessageRedactsEmail(enc);
  if (!out.includes("[email_redacted]")) process.exit(1);
  if (out.includes("user%") || out.includes("user@")) process.exit(2);
}}
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure16_gate_discriminating_timings_linear_bounded_whole_message():
    """Absolute ceilings + consecutive 2× span ratio — reds on cure-14 quadratic whole-message scrub."""
    script = _load_shipped_api_snippet(
        f"""
const {{ performance }} = require("perf_hooks");
const n4 = {TIMING_SPAN_4K};
const n8 = {TIMING_SPAN_8K};
const n16 = {TIMING_SPAN_16K};
const maxRatio = {TIMING_MAX_CONSECUTIVE_RATIO};
const ceil4 = {json.dumps(TIMING_MS_CEILING_BY_FILL_4K)};
const ceil16 = {json.dumps(TIMING_MS_CEILING_BY_FILL_16K)};
const fills = ["A", "%41", "%FF", "%C3%A9", ".", "1"];
const TIMING_WHOLE_WARMUP_ROUNDS = 2;
const TIMING_WHOLE_MEDIAN_ROUNDS = 7;
const TIMING_WHOLE_BATCH_REPEATS = 8;
const TIMING_WHOLE_RATIO_FLOOR_MS = 0.05;
function timingRatioWhole(numer, denom) {{
  return numer / Math.max(denom, TIMING_WHOLE_RATIO_FLOOR_MS);
}}
function medianMs(n, fill, rounds, warmup, batch) {{
  const input = Array(n).fill(fill).join("");
  for (let w = 0; w < warmup; w += 1) {{
    api.scrubMessageRedactsEmail(input);
  }}
  const samples = [];
  for (let r = 0; r < rounds; r += 1) {{
    const t0 = performance.now();
    for (let b = 0; b < batch; b += 1) {{
      api.scrubMessageRedactsEmail(input);
    }}
    samples.push((performance.now() - t0) / batch);
  }}
  samples.sort((a, b) => a - b);
  return samples[Math.floor(samples.length / 2)];
}}
for (const fill of fills) {{
  const m4 = medianMs(n4, fill, TIMING_WHOLE_MEDIAN_ROUNDS, TIMING_WHOLE_WARMUP_ROUNDS, TIMING_WHOLE_BATCH_REPEATS);
  const m8 = medianMs(n8, fill, TIMING_WHOLE_MEDIAN_ROUNDS, TIMING_WHOLE_WARMUP_ROUNDS, TIMING_WHOLE_BATCH_REPEATS);
  const m16 = medianMs(n16, fill, TIMING_WHOLE_MEDIAN_ROUNDS, TIMING_WHOLE_WARMUP_ROUNDS, TIMING_WHOLE_BATCH_REPEATS);
  if (m4 > ceil4[fill] || m16 > ceil16[fill]) {{
    console.error(JSON.stringify({{ fill, m4, m8, m16, ceil4: ceil4[fill], ceil16: ceil16[fill] }}));
    process.exit(40);
  }}
  if (
    timingRatioWhole(m8, m4) > maxRatio ||
    timingRatioWhole(m16, m8) > maxRatio
  ) {{
    console.error(JSON.stringify({{ fill, m4, m8, m16, ratio8: m8 / m4, ratio16: m16 / m8, maxRatio }}));
    process.exit(41);
  }}
}}
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure16_gate_discriminating_timings_trigger_bearing_shapes():
    """Median timings on @ / . / %40 shapes — RED on cure-15 quadratic trigger guard pattern."""
    fills_js = json.dumps(list(TIMING_TRIGGER_FILLS.keys()))
    script = _load_shipped_api_snippet(
        f"""
const {{ performance }} = require("perf_hooks");
const makers = {{
  "A.": (n) => "A".repeat(n) + ".",
  "A.B": (n) => "A".repeat(n) + "." + "B".repeat(n),
  "A@": (n) => "A".repeat(n) + "@",
  "@A": (n) => "@" + "A".repeat(n),
  "A@b.": (n) => "A".repeat(n) + "@b.",
  "A%40b.": (n) => "A".repeat(n) + "%40b.",
  "A": (n) => "A".repeat(n),
  "1": (n) => "1".repeat(n),
  "phoneSep": (n) => "A".repeat(n) + " 082 555 1234",
}};
const fillNames = {fills_js};
const n4 = {TIMING_SPAN_4K};
const n8 = {TIMING_SPAN_8K};
const n16 = {TIMING_SPAN_16K};
const n32 = {TIMING_SPAN_32K};
const maxRatio = {TIMING_MAX_CONSECUTIVE_RATIO};
const ceil4 = {TIMING_MS_CEILING_TRIGGER_4K};
const ceil32 = {TIMING_MS_CEILING_TRIGGER_32K};
const TIMING_WARMUP_ROUNDS = 2;
const TIMING_MEDIAN_ROUNDS = 7;
const TIMING_BATCH_REPEATS = 8;
const TIMING_RATIO_FLOOR_MS = 0.05;
function timingRatio(numer, denom) {{
  return numer / Math.max(denom, TIMING_RATIO_FLOOR_MS);
}}
function medianMs(n, fill, rounds, warmup) {{
  const input = makers[fill](n);
  for (let w = 0; w < warmup; w += 1) {{
    api.scrubMessageRedactsEmail(input);
  }}
  const samples = [];
  for (let r = 0; r < rounds; r += 1) {{
    const t0 = performance.now();
    for (let b = 0; b < TIMING_BATCH_REPEATS; b += 1) {{
      api.scrubMessageRedactsEmail(input);
    }}
    samples.push((performance.now() - t0) / TIMING_BATCH_REPEATS);
  }}
  samples.sort((a, b) => a - b);
  return samples[Math.floor(samples.length / 2)];
}}
function failTiming(code, payload) {{
  console.error(JSON.stringify({{ code, shape: payload.fill || payload.name, ...payload }}));
  process.exit(code);
}}
for (const fill of fillNames) {{
  const m4 = medianMs(n4, fill, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m8 = medianMs(n8, fill, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m16 = medianMs(n16, fill, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m32 = medianMs(n32, fill, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  if (m4 > ceil4 || m32 > ceil32) {{
    failTiming(42, {{ fill, m4, m8, m16, m32, ceil4, ceil32 }});
  }}
  if (
    timingRatio(m8, m4) > maxRatio ||
    timingRatio(m16, m8) > maxRatio ||
    timingRatio(m32, m16) > maxRatio
  ) {{
    failTiming(43, {{ fill, m4, m8, m16, m32, maxRatio }});
  }}
}}
for (const name of ["A", "1", "phoneSep"]) {{
  const m4 = medianMs(n4, name, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m8 = medianMs(n8, name, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m16 = medianMs(n16, name, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m32 = medianMs(n32, name, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  if (m4 > ceil4 || m32 > ceil32) {{
    failTiming(44, {{ name, m4, m8, m16, m32, ceil4, ceil32 }});
  }}
  if (
    timingRatio(m8, m4) > maxRatio ||
    timingRatio(m16, m8) > maxRatio ||
    timingRatio(m32, m16) > maxRatio
  ) {{
    failTiming(45, {{ name, m4, m8, m16, m32, maxRatio }});
  }}
}}
makers.digitFreeSep = (n) => "-".repeat(n);
makers.digitFreeMixedSep = (n) => ("()+-".repeat(Math.ceil(n / 4))).slice(0, n);
for (const fill of ["digitFreeSep", "digitFreeMixedSep"]) {{
  const m4 = medianMs(n4, fill, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m8 = medianMs(n8, fill, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m16 = medianMs(n16, fill, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  const m32 = medianMs(n32, fill, TIMING_MEDIAN_ROUNDS, TIMING_WARMUP_ROUNDS);
  if (m4 > ceil4 || m32 > ceil32) {{
    failTiming(46, {{ fill, m4, m8, m16, m32, ceil4, ceil32 }});
  }}
  if (m32 > ceil32 * 1.5) {{
    failTiming(47, {{ fill, m4, m8, m16, m32, ceil4, ceil32 }});
  }}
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


def _cure16_cure14_quadratic_scrub_mutant(src: str) -> str:
    mutant = src.replace(
        "if (spanMightContainEmailAt(span) && decodedSpanLooksLikeEmail(span)) {",
        "if (emailCandidateSpanMightEncodeAt(span) && decodedSpanLooksLikeEmail(span)) {",
        1,
    )
    old_after = """  function redactTokenishAfterBounded(text) {
    var out = redactPlainAsciiEmailsBounded(text);
    if (/https?:\\/\\//i.test(out)) {
      URL_INLINE_RE.lastIndex = 0;
      out = out.replace(URL_INLINE_RE, "[url_redacted]");
    }
    if (
      /[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}/i.test(
        out,
      )
    ) {
      UUID_RE.lastIndex = 0;
      out = out.replace(UUID_RE, "[id_redacted]");
    }
    out = redactInlinePhonesBounded(out);
    out = redactDottedTokensBounded(out);
    TOKENISH_RE.lastIndex = 0;
    out = out.replace(TOKENISH_RE, "[token_redacted]");
    SHORT_URLSAFE_SECRET_RE.lastIndex = 0;
    out = out.replace(SHORT_URLSAFE_SECRET_RE, function (m) {
      if (/[A-Za-z]/.test(m) && /\\d/.test(m)) {
        return "[token_redacted]";
      }
      return m;
    });
    return out;
  }"""
    cure14_after = """  function redactTokenishAfterBounded(text) {
    return text
      .replace(EMAIL_RE, "[email_redacted]")
      .replace(URL_INLINE_RE, "[url_redacted]")
      .replace(UUID_RE, "[id_redacted]")
      .replace(PHONE_RE, "[phone_redacted]")
      .replace(DOTTED_SIGNED_TOKEN_RE, "[token_redacted]")
      .replace(DOTTED_TWO_PART_TOKEN_INLINE_RE, inlineTwoPartTokenReplacer)
      .replace(TOKENISH_RE, "[token_redacted]")
      .replace(SHORT_URLSAFE_SECRET_RE, function (m) {
        if (/[A-Za-z]/.test(m) && /\\d/.test(m)) {
          return "[token_redacted]";
        }
        return m;
      });
  }"""
    if old_after not in mutant:
        raise AssertionError("cure-16 redactTokenishAfterBounded block not found for mutant")
    return mutant.replace(old_after, cure14_after, 1)


def test_mutation_cure16_cure14_quadratic_scrub_fails_timing_ratio():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = _cure16_cure14_quadratic_scrub_mutant(src)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure16_quadratic_scrub.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const {{ performance }} = require("perf_hooks");
const n = {TIMING_SPAN_4K};
const input4 = Array(n).fill("%41").join("");
const input8 = Array(n * 2).fill("%41").join("");
const t0 = performance.now();
api.scrubMessageRedactsEmail(input4);
const m4 = performance.now() - t0;
const t1 = performance.now();
api.scrubMessageRedactsEmail(input8);
const m8 = performance.now() - t1;
if (m8 / m4 <= {TIMING_MAX_CONSECUTIVE_RATIO}) process.exit(0);
process.exit(50);
"""
        )
        assert proc.returncode == 50, (
            "cure-14-style whole-message scrub mutant must exceed linear ratio on %41 spans"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure16_phone_ten_digit_guard_leaks_spaced_phones():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "out = redactInlinePhonesBounded(out);",
        """if (/\\d{10}/.test(out)) {
      PHONE_RE.lastIndex = 0;
      out = out.replace(PHONE_RE, "[phone_redacted]");
    }""",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure16_phone_guard.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(PHONE_MESSAGE_SPECIMENS)
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
let leaks = 0;
for (const phone of specimens) {{
  const out = api.scrubMessageRedactsEmail("z " + phone + " q");
  if (out.includes(phone)) leaks += 1;
}}
if (leaks !== {CURE16_PHONE_GUARD_MUTATION_COUNT}) process.exit(0);
process.exit(51);
"""
        )
        assert proc.returncode == 51, (
            f"cure-15 phone guard mutant must leak all {CURE16_PHONE_GUARD_MUTATION_COUNT} specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure16_plain_email_window_duplication_corrupts_output():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "out += text.substring(i, left);",
        "out += text.substring(i, at);",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure16_email_dup.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const pairs = {json.dumps(PLAIN_EMAIL_WINDOW_SPECIMENS[:2])};
let bad = 0;
for (const [inp, expected] of pairs) {{
  const out = api.scrubMessageRedactsEmail(inp);
  if (out !== expected) bad += 1;
}}
if (bad !== {CURE16_EMAIL_DUP_MUTATION_COUNT}) process.exit(0);
process.exit(52);
"""
        )
        assert proc.returncode == 52, (
            f"email window duplication mutant must corrupt {CURE16_EMAIL_DUP_MUTATION_COUNT} outputs"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure16_enumerated_encoded_at_depth_leaks_deep_specimens():
    src = SENTRY_JS.read_text(encoding="utf-8")
    start = src.index("  /** O(rounds × len) — any decode depth up to MAX_PERCENT_DECODE_ROUNDS")
    end = src.index("  var MAX_PLAIN_EMAIL_WIRE_WINDOW = 320;", start)
    enumerated = """  function spanMightContainEmailAt(span) {
    if (!span) {
      return false;
    }
    if (span.indexOf("@") !== -1) {
      return true;
    }
    if (!emailCandidateSpanMightEncodeAt(span)) {
      return false;
    }
    var lower = span.toLowerCase();
    return (
      lower.indexOf("%40") !== -1 ||
      lower.indexOf("%2540") !== -1 ||
      lower.indexOf("%252540") !== -1
    );
  }

"""
    mutant = src[:start] + enumerated + src[end:]
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure16_enc_depth.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(ENC_AT_DEPTH_ENUM_LEAK_SPECIMENS)
    try:
        proc = _run_node_snippet(
            f"""
const shipped = require({json.dumps(str(SENTRY_JS))});
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
let leaks = 0;
for (const enc of specimens) {{
  if (!shipped.scrubMessageRedactsEmail(enc).includes("[email_redacted]")) continue;
  const out = api.scrubMessageRedactsEmail(enc);
  if (out.includes("user%") || out.includes("user@")) leaks += 1;
}}
if (leaks !== {CURE16_ENCODED_AT_DEPTH_MUTATION_COUNT}) process.exit(0);
process.exit(53);
"""
        )
        assert proc.returncode == 53, (
            f"enumerated encoded-@ mutant must leak {CURE16_ENCODED_AT_DEPTH_MUTATION_COUNT} depth specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure16_trigger_timing_fails_on_cure15_head_shape():
    """Quadratic mutant must blow trigger-shape ratio ceiling (A.B at 4k/8k)."""
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = _cure16_cure14_quadratic_scrub_mutant(src)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure16_trigger_timing.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const {{ performance }} = require("perf_hooks");
const n = {TIMING_SPAN_4K};
const inp4 = "A".repeat(n) + "." + "B".repeat(n);
const inp8 = "A".repeat(n * 2) + "." + "B".repeat(n * 2);
function med(input) {{
  const s = [];
  for (let r = 0; r < 3; r += 1) {{
    const t0 = performance.now();
    api.scrubMessageRedactsEmail(input);
    s.push(performance.now() - t0);
  }}
  s.sort((a,b)=>a-b);
  return s[1];
}}
const m4 = med(inp4);
const m8 = med(inp8);
if (m8 / m4 <= {TIMING_MAX_CONSECUTIVE_RATIO}) process.exit(0);
process.exit(54);
"""
        )
        assert proc.returncode == 54, "quadratic mutant must fail A.B trigger timing ratio"
    finally:
        tmp.unlink(missing_ok=True)


def test_cure16_impact_map_embedder_regression_e1_base_html():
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


def test_cure16_impact_map_embedder_regression_e2_admin_layout():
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


def test_cure16_impact_map_embedder_regression_e3_client_explain_mobile():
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


def test_cure16_five_round_cap_phones_and_bounded_triggers_stated_in_shipped_js():
    text = SENTRY_JS.read_text(encoding="utf-8")
    assert "MAX_PERCENT_DECODE_ROUNDS = 5" in text
    assert "U+00AA" in text and "U+00BA" in text and "U+00B5" in text
    assert "redactBoundedEncodedEmails" in text
    assert "spanMightContainEmailAt" in text
    assert "redactPlainAsciiEmailsBounded" in text
    assert "redactInlinePhonesBounded" in text
    assert "redactDottedTokensBounded" in text
    assert "decode depth up to MAX_PERCENT_DECODE_ROUNDS" in text