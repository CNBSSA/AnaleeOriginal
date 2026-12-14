"""Work #11358 cure 4 — unbounded dotted segment/text scrub (Keith Gate 1)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

JWT_P1 = "A" * 36
JWT_P2 = "B" * 48
JWT_P3 = "C" * 43
JWT_SEG = f"{JWT_P1}.{JWT_P2}.{JWT_P3}"
TWO_30 = f"{'D' * 30}.{'E' * 30}"
THREE_30 = f"{'F' * 30}.{'G' * 30}.{'H' * 30}"
ALPHA_TWO = "abcdefghijkl.mnopqrstuvwx"


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 4 gate")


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


def test_cure4_node_fixture_gate_executes_shipped_js():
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


def test_cure4_long_jwt_segment_absent_from_url_and_stack():
    script = _load_shipped_api_snippet(
        f"""
const jwt = {json.dumps(JWT_SEG)};
const url = api.scrubUrlDropsQueryAndToken("https://app.example/" + jwt + "/page");
const stack = api.scrubStackFramePath("/x/" + jwt + "/main.js");
if (url.includes({json.dumps(JWT_P1)}) || stack.includes({json.dumps(JWT_P1)})) process.exit(1);
if (!stack.endsWith("/main.js")) process.exit(2);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure4_two_part_30_redacted_in_transaction_and_stack():
    script = _load_shipped_api_snippet(
        f"""
const seg = {json.dumps(TWO_30)};
const tx = api.scrubUrlDropsQueryAndToken("https://app.example/" + seg + "/end");
const stack = api.scrubStackFramePath("/bundles/" + seg + "/app.js");
if (tx.includes("DDDD") || stack.includes("DDDD")) process.exit(3);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure4_three_part_30_and_alpha_two_part_redacted_in_url():
    script = _load_shipped_api_snippet(
        f"""
const u1 = api.scrubUrlDropsQueryAndToken("https://app.example/" + {json.dumps(THREE_30)} + "/a");
const u2 = api.scrubUrlDropsQueryAndToken("https://app.example/" + {json.dumps(ALPHA_TWO)} + "/b");
if (u1.includes("FFFFF") || u2.includes("abcdefghijkl")) process.exit(4);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure4_ordinary_route_and_source_basenames_kept():
    script = _load_shipped_api_snippet(
        """
const route = api.scrubUrlDropsQueryAndToken(
  "https://app.example/company-profile/settings?q=1",
);
if (!route.includes("/company-profile/settings")) process.exit(5);
const names = [
  ["static/js/bootstrap.bundle.min.js?v=1", "static/js/bootstrap.bundle.min.js"],
  ["static/js/app.v2.js", "static/js/app.v2.js"],
  ["/assets/main.js?x=1", "/assets/main.js"],
];
for (const [raw, want] of names) {
  if (api.scrubStackFramePath(raw) !== want) process.exit(6);
}
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure4_long_inline_dotted_whole_absent_from_serialised_event():
    inline = f"{JWT_P1}.{JWT_P2}"
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const ev = opts.beforeSend({{
  message: {{ formatted: "x {inline}", params: ["{inline}"] }},
  culprit: "c {inline}",
  exception: {{
    values: [{{
      type: "T{inline}",
      value: "{inline}",
      stacktrace: {{ frames: [{{ function: "f{inline}", module: "m{inline}" }}] }},
    }}],
  }},
  request: {{ url: "https://app.example/{JWT_SEG}/p" }},
  transaction: "GET /{TWO_30}/",
}});
const ser = JSON.stringify(ev);
const needles = {json.dumps([JWT_P1[:20], JWT_P2[:20], JWT_P1, JWT_P2, "DDDDDDDDDDDDDDDDDDDDDDDDDDDDDD"])};
for (const n of needles) {{
  if (n && ser.includes(n)) process.exit(7);
}}
if (ser.match(/[AB]{{10,}}/)) process.exit(8);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _mutated_js(replacements: list[tuple[str, str]]) -> str:
    text = SENTRY_JS.read_text(encoding="utf-8")
    for old, new in replacements:
        assert old in text, f"mutant anchor missing: {old[:80]!r}"
        text = text.replace(old, new, 1)
    return text


def test_mutation_cure4_m10_ordinary_basename_destroyed_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    anchor = """      if (
        isOrdinarySourceBasename(decodedStackSeg) ||
        isOrdinarySourceBasename(parts[i])
      ) {
        continue;
      }"""
    mutant = src.replace(anchor, "      /* M10: ordinary-source exemption removed */", 1)
    assert mutant != src, "M10 mutant must change stack-frame ordinary basename guard"
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure4_m10.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubStackFramePath("static/js/bootstrap.bundle.min.js?v=1");
if (out.includes("bootstrap.bundle.min.js")) process.exit(10);
process.exit(0);
"""
        )
        assert proc.returncode == 0, "M10 mutant must lose bootstrap.bundle.min.js"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ok = _run_node_snippet(
        _load_shipped_api_snippet(
            'const out = api.scrubStackFramePath("static/js/bootstrap.bundle.min.js?v=2");'
            'if (!out.endsWith("bootstrap.bundle.min.js")) process.exit(12);'
        )
    )
    assert proc_ok.returncode == 0, "M10 GREEN on shipped JS"


def test_mutation_cure4_long_segment_cap_restored_goes_red():
    """RED: capped segment classifier lets long JWT path segments leak."""
    src = SENTRY_JS.read_text(encoding="utf-8")
    segment_start = src.index("  function segmentIsDottedToken(seg)")
    segment_end = src.index("  function inlineTwoPartTokenReplacer", segment_start)
    old_fn = src[segment_start:segment_end]
    capped_fn = """  function segmentIsDottedToken(seg) {
    if (!seg || ORDINARY_SOURCE_FILE_RE.test(seg)) {
      return false;
    }
    if (/(?:[A-Za-z0-9_-]{1,23}\\.){2,}[A-Za-z0-9_-]{1,23}/.test(seg)) {
      return true;
    }
    return /^[A-Za-z0-9_-]{6,23}\\.[A-Za-z0-9_-]{6,23}$/.test(seg)
      && /[A-Za-z]/.test(seg.split(".")[0]) && /\\d/.test(seg.split(".")[0])
      && /[A-Za-z]/.test(seg.split(".")[1]) && /\\d/.test(seg.split(".")[1]);
  }"""
    mutant = src.replace(old_fn, capped_fn, 1)
    mutant = mutant.replace(
        "    if (segmentContainsSensitiveContent(seg)) {\n      return true;\n    }\n",
        "",
        1,
    )
    assert mutant != src
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure4_m_longseg.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const jwt = {json.dumps(JWT_SEG)};
const out = api.scrubUrlDropsQueryAndToken("https://app.example/" + jwt + "/z");
if (out.includes({json.dumps(JWT_P1)})) process.exit(20);
process.exit(0);
"""
        )
        assert proc.returncode == 20, "long-segment cap mutant must leak JWT (RED)"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ship = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const out = api.scrubUrlDropsQueryAndToken("https://app.example/" + {json.dumps(JWT_SEG)} + "/z");
if (out.includes({json.dumps(JWT_P1)})) process.exit(21);
"""
        )
    )
    assert proc_ship.returncode == 0


def test_mutation_cure4_long_inline_cap_restored_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "  var DOTTED_SIGNED_TOKEN_RE =\n    /(?:[A-Za-z0-9_-]+\\.){2,}[A-Za-z0-9_-]+/g;\n",
        "  var DOTTED_SIGNED_TOKEN_RE =\n"
        "    /(?:[A-Za-z0-9_-]{1,23}\\.){2,}[A-Za-z0-9_-]{1,23}/g;\n",
        1,
    )
    mutant = mutant.replace(
        "  var DOTTED_TWO_PART_TOKEN_INLINE_RE = /[A-Za-z0-9_-]+\\.[A-Za-z0-9_-]+/g;\n",
        "  var DOTTED_TWO_PART_TOKEN_INLINE_RE = /[A-Za-z0-9_-]{1,23}\\.[A-Za-z0-9_-]{1,23}/g;\n",
        1,
    )
    mutant = mutant.replace(
        "      .replace(TOKENISH_RE, \"[token_redacted]\")\n",
        "      /* mutant: skip TOKENISH_RE so capped dotted regex leak is visible */\n",
        1,
    )
    inline = f"{JWT_P1}.{JWT_P2}"
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure4_m_longtext.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        proc = _run_node_snippet(
            f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{ message: {{ formatted: {json.dumps(inline)} }} }});
const ser = JSON.stringify(ev);
if (/A{{10,}}/.test(ser) || /B{{10,}}/.test(ser)) process.exit(22);
process.exit(0);
"""
        )
        assert proc.returncode == 22, "capped inline regex must leave JWT fragment (RED)"
    finally:
        tmp.unlink(missing_ok=True)

    proc_ok = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{ message: {{ formatted: {json.dumps(inline)} }} }});
const ser = JSON.stringify(ev);
if (/A{{10,}}/.test(ser) || /B{{10,}}/.test(ser)) process.exit(23);
"""
        )
    )
    assert proc_ok.returncode == 0