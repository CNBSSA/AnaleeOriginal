"""Work #11358 cure 17 — long phone runs, encoded-@ round 5, cure15 mutant helper (Keith Gate 1)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"

MARK = "CURE17EMBEDMARK95"
ORDINARY_JS_24 = "twentyfourcharwordherexx.js"
ORDINARY_JS_20 = "ordinarylongwordname.js"

# Keith blocker 2 — multiple phones / digit prefix inside one digit-separator run.
PHONE_CLUSTER_SPECIMENS = [
    "082 555 1234 083 555 1234 084 555 1234",
    "1 2 3 4 5 6 7 8 9 0 082 555 1234",
]

# Keith blocker 3 — exact depth 1..5 encoded @ (local part must not leak).
ENC_AT_DEPTH_1_TO_5 = [
    "user%40example.com",
    "user%2540example.com",
    "user%252540example.com",
    "user%25252540example.com",
    "user%2525252540example.com",
]

CURE17_PHONE_CLUSTER_MUTATION_COUNT = len(PHONE_CLUSTER_SPECIMENS)
CURE17_ENCODED_AT_DEPTH5_MUTATION_COUNT = 1  # depth-5 specimen only

PARTIAL_EXPLICIT_SPECIMENS = ["alice@firm.%FFc%2om"]
PARTIAL_NEEDLES = ["alice", "%2E", "%40", "firm%2E", "firm%2Ec"]
MICRO_LETTER_SPECIMENS = ["alice@f%C2%B5irm%2Ecom"]


def _require_node() -> None:
    from shutil import which

    if which("node") is None:
        pytest.fail("node required for WO #11358 cure 17 gate")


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


def test_cure17_gate_long_phone_clusters_redact_every_phone():
    specimens_js = json.dumps(PHONE_CLUSTER_SPECIMENS)
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const specimens = {specimens_js};
for (const phone of specimens) {{
  const msg = api.scrubMessageRedactsEmail("err " + phone + " tail");
  if (msg.includes("082") || msg.includes("083") || msg.includes("084")) process.exit(1);
  if (msg.includes("555")) process.exit(2);
  if (!msg.includes("[phone_redacted]")) process.exit(3);
  const ev = api.scrubEvent({{
    message: {{ formatted: phone }},
    exception: {{ values: [{{ value: phone }}] }},
  }});
  const ser = JSON.stringify(ev);
  if (ser.includes("082") || ser.includes("555")) process.exit(4);
}}
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure17_gate_diagnostics_status_and_date_preserved():
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            """
const diag = api.scrubMessageRedactsEmail("status 500 in 2026");
if (!diag.includes("500") || !diag.includes("2026")) process.exit(1);
const d = api.scrubMessageRedactsEmail("2026-12-13");
if (d !== "2026-12-13") process.exit(2);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cure17_gate_encoded_at_exact_depth_one_through_five():
    specimens_js = json.dumps(ENC_AT_DEPTH_1_TO_5)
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


def test_mutation_cure17_truncated_phone_cluster_scan_leaks_specimens():
    src = SENTRY_JS.read_text(encoding="utf-8")
    old = """      var j = i + 1;
      while (j < len && isPhoneWireChar(text.charCodeAt(j))) {
        j += 1;
      }
      out += redactPhoneWireCluster(text.substring(i, j));"""
    new = """      var j = i + 1;
      while (
        j < len &&
        isPhoneWireChar(text.charCodeAt(j)) &&
        j - i <= MAX_PHONE_WIRE_SPAN
      ) {
        j += 1;
      }
      var span = text.substring(i, j);
      var lead = 0;
      while (lead < span.length && span.charCodeAt(lead) === 32) {
        lead += 1;
      }
      var trail = span.length;
      while (trail > lead && span.charCodeAt(trail - 1) === 32) {
        trail -= 1;
      }
      var core = span.substring(lead, trail);
      if (core && spanLooksLikeInlinePhone(core)) {
        out += span.substring(0, lead) + "[phone_redacted]" + span.substring(trail);
      } else {
        out += span;
      }"""
    if old not in src:
        pytest.fail("cure-17 phone-cluster mutant anchor not found in shipped JS")
    mutant = src.replace(old, new, 1)
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure17_phone_cluster.js"
    tmp.write_text(mutant, encoding="utf-8")
    specimens_js = json.dumps(PHONE_CLUSTER_SPECIMENS)
    try:
        proc = _run_node_snippet(
            f"""
const shipped = require({json.dumps(str(SENTRY_JS))});
const api = require({json.dumps(str(tmp))});
const specimens = {specimens_js};
let leaks = 0;
for (const phone of specimens) {{
  if (!shipped.scrubMessageRedactsEmail(phone).includes("[phone_redacted]")) continue;
  const out = api.scrubMessageRedactsEmail(phone);
  if (out.includes("082") || out.includes("555")) leaks += 1;
}}
if (leaks !== {CURE17_PHONE_CLUSTER_MUTATION_COUNT}) process.exit(0);
process.exit(55);
"""
        )
        assert proc.returncode == 55, (
            f"truncated phone-cluster mutant must leak {CURE17_PHONE_CLUSTER_MUTATION_COUNT} specimens"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_cure17_encoded_at_fifth_round_check_removed_leaks_depth_five():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "    return cur.indexOf(\"@\") !== -1;",
        "    return false;",
        1,
    )
    if mutant == src:
        pytest.fail("cure-17 encoded-@ fifth-round mutant anchor not found")
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_cure17_enc_depth5.js"
    tmp.write_text(mutant, encoding="utf-8")
    depth5 = ENC_AT_DEPTH_1_TO_5[4]
    try:
        proc = _run_node_snippet(
            f"""
const shipped = require({json.dumps(str(SENTRY_JS))});
const api = require({json.dumps(str(tmp))});
const enc = {json.dumps(depth5)};
let leaks = 0;
if (shipped.scrubMessageRedactsEmail(enc).includes("[email_redacted]")) {{
  const out = api.scrubMessageRedactsEmail(enc);
  if (out.includes("user%") || out.includes("user@")) leaks += 1;
}}
if (leaks !== {CURE17_ENCODED_AT_DEPTH5_MUTATION_COUNT}) process.exit(0);
process.exit(56);
"""
        )
        assert proc.returncode == 56, (
            "fifth-round @ check removal must leak depth-5 encoded-@ local part"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_cure17_impact_map_embedder_regression_e1_base_html():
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
const mark = api.scrubMessageRedactsEmail({json.dumps(MARK + '@example.com')});
if (!mark.includes('[email_redacted]')) process.exit(3);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/base.html").read_text()


def test_cure17_impact_map_embedder_regression_e2_admin_layout():
    _require_node()
    stack_seg = MICRO_LETTER_SPECIMENS[0]
    proc = _run_node_snippet(
        _load_shipped_api_snippet(
            f"""
const s = api.scrubStackFramePath('static/js/{ORDINARY_JS_20}');
if (s !== 'static/js/{ORDINARY_JS_20}') process.exit(4);
const js24 = api.scrubStackFramePath('static/js/{ORDINARY_JS_24}');
if (js24 !== 'static/js/{ORDINARY_JS_24}') process.exit(5);
const red = api.scrubStackFramePath('static/' + {json.dumps(stack_seg)} + '.js');
if (red.includes('alice') || red.includes('%C2%B5')) process.exit(6);
process.exit(0);
"""
        )
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "includes/sentry_browser.html" in (REPO_ROOT / "templates/admin/layout.html").read_text()


def test_cure17_impact_map_embedder_regression_e3_client_explain_mobile():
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


def test_cure17_shipped_js_states_phone_cluster_and_fifth_round_at_check():
    text = SENTRY_JS.read_text(encoding="utf-8")
    assert "redactPhoneWireCluster" in text
    assert "return cur.indexOf(\"@\") !== -1;" in text