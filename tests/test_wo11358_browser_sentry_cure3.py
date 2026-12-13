"""Work #11358 cure 3 — dotted-token state, stack basenames, frame/type scrub (Keith Gate 1)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"

SPECIMEN = "SECRETTOKEN123"
TWO_PART = "abc123def456.ghi789jkl012"
MULTI_DOTTED_URL = (
    "https://app.example/aaa111.bbb222.ccc333/ddd444.eee555.fff666/page"
)


def _require_node() -> str:
    from shutil import which

    node = which("node")
    if node is None:
        pytest.fail("node required for WO #11358 cure 3 gate")
    return node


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


def test_cure3_blocker1_consecutive_dotted_url_segments_redacted():
    """Stateful /g lastIndex must not leave later path segments whole."""
    script = _load_shipped_api_snippet(
        f"""
const out = api.scrubUrlDropsQueryAndToken({json.dumps(MULTI_DOTTED_URL)});
if (out.includes("ddd444") || out.includes("aaa111")) process.exit(1);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure3_blocker1_two_part_dotted_url_segment_redacted():
    script = _load_shipped_api_snippet(
        f"""
const url = "https://app.example/path/{TWO_PART}/end";
const out = api.scrubUrlDropsQueryAndToken(url);
if (out.includes("abc123def456") || out.includes("ghi789jkl012")) process.exit(2);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "raw,expected_tail",
    [
        ("static/js/bootstrap.bundle.min.js?v=1", "static/js/bootstrap.bundle.min.js"),
        ("https://cdn.plot.ly/plotly-latest.min.js", "https://cdn.plot.ly/plotly-latest.min.js"),
        ("static/js/app.v2.js", "static/js/app.v2.js"),
        ("/assets/main.js?hash=deadbeef", "/assets/main.js"),
    ],
)
def test_cure3_blocker2_ordinary_source_basenames_preserved(raw, expected_tail):
    script = _load_shipped_api_snippet(
        f"""
const out = api.scrubStackFramePath({json.dumps(raw)});
if (out !== {json.dumps(expected_tail)}) process.exit(3);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, f"{raw!r} -> {proc.stdout}{proc.stderr}"


def test_cure3_blocker3_specimen_absent_from_whole_serialised_event():
    dotted = f"signed.eyJhbGciOiJIUzI1NiJ9.{SPECIMEN}.sig"
    script = _load_shipped_api_snippet(
        f"""
const opts = api.buildInitOptions({{
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
}});
const ev = {{
  message: {{
    formatted: "m {SPECIMEN}",
    message: "p %s",
    params: [{{ nested: "{dotted}" }}, "{TWO_PART}"],
  }},
  culprit: "/client-explain/{SPECIMEN}/{dotted}",
  request: {{
    url: "https://app.example/workspace/enter?token={SPECIMEN}",
    env: {{ LEAK: "{SPECIMEN}" }},
  }},
  transaction: "GET /path/{TWO_PART}/",
  exception: {{
    values: [{{
      type: "Err{SPECIMEN}",
      value: "v {SPECIMEN} {dotted}",
      stacktrace: {{
        frames: [{{
          filename: "https://app.example/files/{dotted}/x",
          abs_path: "static/js/analyze.js?v=1",
          function: "fn_{SPECIMEN}",
          module: "mod_{SPECIMEN}",
          context_line: "ctx {SPECIMEN}",
          vars: {{ k: "{SPECIMEN}" }},
        }}],
      }},
    }}],
  }},
}};
const scrubbed = opts.beforeSend(ev);
const serialized = JSON.stringify(scrubbed);
const needles = {json.dumps([SPECIMEN, "abc123def456", "ghi789jkl012", "eyJhbGciOi"])};
for (const n of needles) {{
  if (serialized.includes(n)) process.exit(4);
}}
if (!serialized.includes("analyze.js")) process.exit(5);
process.exit(0);
"""
    )
    proc = _run_node_snippet(script)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure3_node_fixture_gate_executes_shipped_js():
    _require_node()
    proc = subprocess.run(
        ["node", str(NODE_FIXTURE)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "52 assertions OK" in proc.stdout


def _mutated_js(replacements: list[tuple[str, str]]) -> str:
    text = SENTRY_JS.read_text(encoding="utf-8")
    for old, new in replacements:
        assert old in text, f"mutant anchor missing: {old[:60]!r}"
        text = text.replace(old, new, 1)
    return text


def _run_cure3_check_on_js(js_text: str, exit_code_on_fail: int) -> int:
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure3_mutation_tmp.js"
    tmp.write_text(js_text, encoding="utf-8")
    try:
        script = f"""
const api = require({json.dumps(str(tmp))});
const url = {json.dumps(MULTI_DOTTED_URL)};
const out = api.scrubUrlDropsQueryAndToken(url);
if (out.includes("ddd444")) process.exit({exit_code_on_fail});
process.exit(0);
""".strip()
        proc = subprocess.run(
            ["node", "-e", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        return proc.returncode
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure3_m9_stateful_dotted_test_goes_red():
    """RED: segmentLooksSensitive uses stateful /g DOTTED_SIGNED_TOKEN_RE.test."""
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "if (segmentIsDottedToken(seg)) {",
        'if (DOTTED_SIGNED_TOKEN_RE.test(seg)) {',
        1,
    )
    assert _run_cure3_check_on_js(mutant, 9) == 9, "M9 must RED when /g test bleeds lastIndex"
    assert _run_cure3_check_on_js(src, 9) == 0, "M9 GREEN on shipped JS"


def test_mutation_cure3_m10_stack_dotted_before_ordinary_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "      if (ORDINARY_SOURCE_FILE_RE.test(parts[i])) {\n        continue;\n      }\n"
        "      if (segmentIsDottedToken(parts[i]) || segmentLooksSensitive(parts[i])) {",
        "      if (segmentIsDottedToken(parts[i])) {\n"
        "        parts[i] = \"[segment_redacted]\";\n"
        "      } else if (ORDINARY_SOURCE_FILE_RE.test(parts[i])) {\n"
        "        continue;\n"
        "      } else if (segmentLooksSensitive(parts[i])) {",
        1,
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure3_m10.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        script = f"""
const api = require({json.dumps(str(tmp))});
const out = api.scrubStackFramePath("static/js/bootstrap.bundle.min.js?v=1");
if (out.includes("bootstrap.bundle.min.js")) process.exit(10);
process.exit(0);
""".strip()
        proc = subprocess.run(["node", "-e", script], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert proc.returncode == 10, "M10 must RED when dotted runs before ordinary source"
    finally:
        tmp.unlink(missing_ok=True)
    proc_ok = subprocess.run(
        ["node", "-e", _load_shipped_api_snippet(
            'const out = api.scrubStackFramePath("static/js/bootstrap.bundle.min.js");'
            'if (!out.endsWith("bootstrap.bundle.min.js")) process.exit(11);'
        )],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, "M10 GREEN on shipped JS"


def test_mutation_cure3_m11_exception_type_and_frame_fields_unscrubbed_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace("        if (val.type) {\n          val.type = scrubMessageRedactsEmail(String(val.type));\n        }\n", "")
    mutant = mutant.replace(
        "            if (frame.function) {\n              frame.function = scrubMessageRedactsEmail(String(frame.function));\n            }\n"
        "            if (frame.module) {\n              frame.module = scrubMessageRedactsEmail(String(frame.module));\n            }\n",
        "",
    )
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure3_m11.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        script = f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{
  exception: {{ values: [{{ type: '{SPECIMEN}', stacktrace: {{ frames: [{{ function: '{SPECIMEN}', module: '{SPECIMEN}' }}] }} }}] }},
}});
if (JSON.stringify(ev).includes('{SPECIMEN}')) process.exit(11);
process.exit(0);
""".strip()
        proc = subprocess.run(["node", "-e", script], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert proc.returncode == 11, "M11 must RED when type/function/module not scrubbed"
    finally:
        tmp.unlink(missing_ok=True)