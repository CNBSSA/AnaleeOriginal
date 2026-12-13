"""WO #11358 mutation gate — each mutation must RED the named check, then GREEN when restored."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

from models import User, db
from services.sentry_browser_config import sentry_browser_template_context

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"
ADMIN_LAYOUT = REPO_ROOT / "templates/admin/layout.html"
PARTIAL = REPO_ROOT / "templates/includes/sentry_browser.html"
_HARDCODED_INGEST_DSN = re.compile(
    r"https?://[^@\s\"']+@[^/\"\s]+\.ingest(?:\.[a-z0-9-]+)?\.sentry\.io",
    re.IGNORECASE,
)


def _partial_has_hardcoded_ingest_dsn(text: str) -> bool:
    """True when partial embeds a literal ingest DSN (refused)."""
    if "{{ sentry_browser | tojson }}" not in text:
        return True
    return bool(_HARDCODED_INGEST_DSN.search(text))


def _scan_template_tree_for_hardcoded_ingest_dsn(templates_root: Path) -> list[str]:
    """Scan the Sentry embed partial under *templates_root* for a hardcoded ingest DSN."""
    partial = templates_root / "includes/sentry_browser.html"
    if not partial.is_file():
        return ["includes/sentry_browser.html"]
    if _partial_has_hardcoded_ingest_dsn(partial.read_text(encoding="utf-8")):
        return ["includes/sentry_browser.html"]
    return []


def _run_node_boot_inert(js_text: str) -> int:
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_mutation_boot_tmp.js"
    tmp.write_text(js_text, encoding="utf-8")
    try:
        script = f"""
global.document = {{
  getElementById: () => ({{
    textContent: JSON.stringify({{
      enabled: true,
      dsn: '',
      environment: 'staging',
      sampleRate: 1,
    }}),
  }}),
}};
let initCalls = 0;
global.Sentry = {{
  init: () => {{ initCalls += 1; }},
  inboundFiltersIntegration: (cfg) => ({{ name: 'InboundFilters', __cfg: cfg }}),
}};
const api = require({json.dumps(str(tmp))});
api.bootFromDom(globalThis);
if (initCalls !== 0) process.exit(5);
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


def _run_node_on_js(js_text: str) -> subprocess.CompletedProcess:
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_mutation_tmp.js"
    tmp.write_text(js_text, encoding="utf-8")
    try:
        # Node requires the same factory; patch exports path via symlink-style copy
        script = f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
if (opts.sendDefaultPii !== false) process.exit(2);
if (api.scrubUrlDropsQueryAndToken('https://a/x?token=1').includes('token=')) process.exit(3);
if (api.scrubMessageRedactsEmail('a@b.co').includes('@')) process.exit(4);
process.exit(0);
""".strip()
        return subprocess.run(
            ["node", "-e", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
    finally:
        if tmp.exists():
            tmp.unlink()


def test_mutation_m1_send_default_pii_removed_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace("sendDefaultPii: false", "sendDefaultPii: true")
    proc = _run_node_on_js(mutant)
    assert proc.returncode == 2, "M1 must RED when sendDefaultPii is not false"
    proc_ok = _run_node_on_js(src)
    assert proc_ok.returncode == 0, "M1 GREEN when restored"


def test_mutation_m2_url_scrub_removed_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "function scrubUrlDropsQueryAndToken(url) {\n    return originAndPathOnly(url);\n  }",
        "function scrubUrlDropsQueryAndToken(url) {\n    return url;\n  }",
    )
    proc = _run_node_on_js(mutant)
    assert proc.returncode == 3, "M2 must RED when query stripping removed"
    assert _run_node_on_js(src).returncode == 0


def test_mutation_m3_email_scrub_removed_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "function scrubMessageRedactsEmail(message) {\n    return redactTokenish(message);\n  }",
        "function scrubMessageRedactsEmail(message) {\n    return message;\n  }",
    )
    proc = _run_node_on_js(mutant)
    assert proc.returncode == 4, "M3 must RED when email redaction removed"
    assert _run_node_on_js(src).returncode == 0


def test_mutation_m4_admin_embedder_dropped_goes_red(canary_app, monkeypatch):
    _enable = {
        "SENTRY_BROWSER_DSN": "https://examplePublicKey@o0.ingest.sentry.io/0",
        "SENTRY_BROWSER_ENVIRONMENT": "staging",
    }
    for k, v in _enable.items():
        monkeypatch.setenv(k, v)
    text = ADMIN_LAYOUT.read_text(encoding="utf-8")
    assert "includes/sentry_browser.html" in text
    mutant = text.replace("{% include 'includes/sentry_browser.html' %}\n", "")
    assert "includes/sentry_browser.html" not in mutant
    from flask import Flask
    from jinja2 import DictLoader

    app = Flask(__name__)
    app.jinja_env.globals["url_for"] = lambda _endpoint, **_kwargs: "/"
    app.jinja_loader = DictLoader(
        {
            "admin/layout.html": mutant,
            "includes/sentry_browser.html": PARTIAL.read_text(encoding="utf-8"),
        }
    )
    with app.test_request_context("/admin/dashboard"):
        from services.sentry_browser_config import sentry_browser_template_context

        html = app.jinja_env.get_template("admin/layout.html").render(
            **sentry_browser_template_context(),
            current_user=type("U", (), {"is_authenticated": True, "is_admin": True})(),
            request=type("R", (), {"endpoint": "admin.dashboard"})(),
        )
    assert 'name="analee-sentry-browser"' not in html, "M4 RED without admin include"
    client = canary_app.test_client()
    with canary_app.app_context():
        admin = User(
            username="m4admin",
            email="m4admin@example.com",
            subscription_status="active",
            is_admin=True,
        )
        admin.set_password("M4Admin!pw")
        db.session.add(admin)
        db.session.commit()
    client.post("/auth/login", data={"email": "m4admin@example.com", "password": "M4Admin!pw"})
    html_ok = client.get("/admin/dashboard").get_data(as_text=True)
    assert 'name="analee-sentry-browser"' in html_ok, "M4 GREEN when embedder restored"


def test_mutation_m5_boot_init_when_disabled_config_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace(
        "      if (!isValidRuntimeConfig(config)) {\n        return;\n      }\n",
        "",
    )
    assert mutant != src, "M5 mutant must change shipped JS"
    assert _run_node_boot_inert(src) == 0, "M5 GREEN: invalid runtime config must not init"
    assert _run_node_boot_inert(mutant) == 5, "M5 RED when config guard removed"


def test_mutation_m8_frame_context_not_deleted_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    anchor = """    if (frame.in_app != null && isValidBoolean(frame.in_app)) {
      out.in_app = frame.in_app;
    }
    return Object.keys(out).length ? out : undefined;"""
    leaked = """    if (frame.in_app != null && isValidBoolean(frame.in_app)) {
      out.in_app = frame.in_app;
    }
    if (frame.context_line != null) {
      out.context_line = String(frame.context_line);
    }
    return Object.keys(out).length ? out : undefined;"""
    mutant = src.replace(anchor, leaked, 1)
    assert mutant != src, "M8 mutant must extend allowlisted frame shape"
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_m8.js"
    tmp.write_text(mutant, encoding="utf-8")
    try:
        script = f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const ev = opts.beforeSend({{
  exception: {{ values: [{{ stacktrace: {{ frames: [{{ context_line: 'leak' }}] }} }}] }},
}});
if (JSON.stringify(ev).includes('"context_line"')) process.exit(8);
process.exit(0);
""".strip()
        proc = subprocess.run(
            ["node", "-e", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 8, "M8 RED when context_line not deleted"
    finally:
        tmp.unlink(missing_ok=True)


def test_mutation_m7_breadcrumbs_enabled_goes_red():
    src = SENTRY_JS.read_text(encoding="utf-8")
    mutant = src.replace('name !== "Breadcrumbs" &&', "")
    tmp = REPO_ROOT / "tests/fixtures/_wo11358_mutation_tmp_b.js"
    tmp.write_text(mutant, encoding="utf-8")
    proc = subprocess.run(
        [
            "node",
            "-e",
            f"""
const api = require({json.dumps(str(tmp))});
const opts = api.buildInitOptions({{ dsn: 'https://x@o0.ingest.sentry.io/0', environment: 'staging', sampleRate: 1 }});
const names = opts.integrations([{{ name: 'Breadcrumbs' }}, {{ name: 'InboundFilters' }}]).map(i => i.name);
if (names.includes('Breadcrumbs')) process.exit(7);
process.exit(0);
""".strip(),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    tmp.unlink(missing_ok=True)
    assert proc.returncode == 7, "breadcrumbs mutation must RED"
    assert _run_node_on_js(src).returncode == 0


def test_mutation_m6_hardcoded_dsn_in_partial_refused():
    text = PARTIAL.read_text(encoding="utf-8")
    assert _scan_template_tree_for_hardcoded_ingest_dsn(REPO_ROOT / "templates") == [], (
        "M6 GREEN: live template tree uses tojson only"
    )
    with tempfile.TemporaryDirectory(prefix="wo11358_m6_") as tmp:
        templates_root = Path(tmp)
        includes = templates_root / "includes"
        includes.mkdir(parents=True)
        mutant = text.replace(
            "{{ sentry_browser | tojson }}",
            '"https://leak@o0.ingest.sentry.io/0"',
        )
        (includes / "sentry_browser.html").write_text(mutant, encoding="utf-8")
        assert _partial_has_hardcoded_ingest_dsn(mutant), "mutant must embed literal DSN"
        hits = _scan_template_tree_for_hardcoded_ingest_dsn(templates_root)
        assert hits == ["includes/sentry_browser.html"], "M6 RED: scanner flags mutant tree"