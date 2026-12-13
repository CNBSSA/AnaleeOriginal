"""Work #11358 — privacy-safe browser JavaScript Sentry coverage."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from client_explain_tokens import create_client_explain_token
from models import UploadedFile, User, db
from services.sentry_browser_config import sentry_browser_template_context

pytest.importorskip("flask_sqlalchemy")


@pytest.fixture(autouse=True)
def _wo11358_clear_browser_sentry_env(monkeypatch):
    for name in (
        "SENTRY_BROWSER_DSN",
        "SENTRY_BROWSER_ENVIRONMENT",
        "SENTRY_BROWSER_SAMPLE_RATE",
        "SENTRY_BROWSER_RELEASE",
    ):
        monkeypatch.delenv(name, raising=False)


REPO_ROOT = Path(__file__).resolve().parents[1]
SENTRY_JS = REPO_ROOT / "static/js/sentry_browser.js"
NODE_FIXTURE = REPO_ROOT / "tests/fixtures/wo11358_sentry_browser_node.mjs"
TEST_DSN = "https://examplePublicKey@o0.ingest.sentry.io/0"

_INGEST_DSN_IN_TEMPLATES = re.compile(
    r"@[^@\s]+\.ingest(?:\.[a-z0-9-]+)?\.sentry\.io",
    re.IGNORECASE,
)


def _inert_markers(html: str) -> list[str]:
    found = []
    if "browser.sentry-cdn.com" in html:
        found.append("browser.sentry-cdn.com")
    if 'name="analee-sentry-browser"' in html:
        found.append("analee-sentry-browser meta")
    if "sentry_browser.js" in html:
        found.append("sentry_browser.js")
    return found


def _enable_browser_sentry(monkeypatch):
    monkeypatch.setenv("SENTRY_BROWSER_DSN", TEST_DSN)
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "staging")


def _login_subscriber(client, email="wo11358@example.com", password="Wo11358!Secret"):
    client.post(
        "/auth/register",
        data={
            "username": "wo11358user",
            "email": email,
            "password": password,
            "confirm_password": password,
        },
    )
    client.post("/auth/login", data={"email": email, "password": password})


def _login_admin(client, canary_app, email="wo11358admin@example.com"):
    with canary_app.app_context():
        user = User(
            username="wo11358admin",
            email=email,
            subscription_status="active",
            is_admin=True,
        )
        user.set_password("Wo11358!Admin")
        db.session.add(user)
        db.session.commit()
    client.post("/auth/login", data={"email": email, "password": "Wo11358!Admin"})


# ---- config unit -----------------------------------------------------------


def test_sentry_browser_inert_when_dsn_unset(monkeypatch):
    monkeypatch.delenv("SENTRY_BROWSER_DSN", raising=False)
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "staging")
    ctx = sentry_browser_template_context()["sentry_browser"]
    assert ctx["enabled"] is False


def test_sentry_browser_inert_when_environment_not_allowlisted(monkeypatch):
    monkeypatch.setenv("SENTRY_BROWSER_DSN", TEST_DSN)
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "productionish")
    assert sentry_browser_template_context()["sentry_browser"]["enabled"] is False


def test_sentry_browser_inert_when_sample_rate_invalid(monkeypatch):
    monkeypatch.setenv("SENTRY_BROWSER_DSN", TEST_DSN)
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "production")
    monkeypatch.setenv("SENTRY_BROWSER_SAMPLE_RATE", "2.5")
    assert sentry_browser_template_context()["sentry_browser"]["enabled"] is False


def test_sentry_browser_inert_when_sample_rate_nan(monkeypatch):
    monkeypatch.setenv("SENTRY_BROWSER_DSN", TEST_DSN)
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "staging")
    monkeypatch.setenv("SENTRY_BROWSER_SAMPLE_RATE", "nan")
    assert sentry_browser_template_context()["sentry_browser"]["enabled"] is False


def test_sentry_browser_inert_when_dsn_http(monkeypatch):
    monkeypatch.setenv("SENTRY_BROWSER_DSN", "http://examplePublicKey@o0.ingest.sentry.io/0")
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "staging")
    assert sentry_browser_template_context()["sentry_browser"]["enabled"] is False


def test_sentry_browser_inert_when_dsn_trailing_slash(monkeypatch):
    monkeypatch.setenv("SENTRY_BROWSER_DSN", f"{TEST_DSN}/")
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "staging")
    assert sentry_browser_template_context()["sentry_browser"]["enabled"] is False


def test_sentry_browser_inert_when_dsn_public_key_not_alphanumeric(monkeypatch):
    monkeypatch.setenv("SENTRY_BROWSER_DSN", "https://key_with_underscore@o0.ingest.sentry.io/0")
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "staging")
    assert sentry_browser_template_context()["sentry_browser"]["enabled"] is False


def test_sentry_browser_inert_when_dsn_has_secret(monkeypatch):
    monkeypatch.setenv(
        "SENTRY_BROWSER_DSN",
        "https://publickey:secretkey@o0.ingest.sentry.io/0",
    )
    monkeypatch.setenv("SENTRY_BROWSER_ENVIRONMENT", "staging")
    assert sentry_browser_template_context()["sentry_browser"]["enabled"] is False


def test_sentry_browser_enabled_with_valid_env(monkeypatch):
    _enable_browser_sentry(monkeypatch)
    ctx = sentry_browser_template_context()["sentry_browser"]
    assert ctx["enabled"] is True
    assert ctx["dsn"] == TEST_DSN
    assert ctx["environment"] == "staging"
    assert ctx["sampleRate"] == 1.0


# ---- embedder matrix (disabled — default test env) -------------------------


def test_browser_sentry_inert_on_login_page(canary_app):
    html = canary_app.test_client().get("/auth/login").get_data(as_text=True)
    assert _inert_markers(html) == []


def test_browser_sentry_inert_on_analyze_list_authenticated(canary_app):
    client = canary_app.test_client()
    _login_subscriber(client)
    html = client.get("/analyze").get_data(as_text=True)
    assert _inert_markers(html) == []


def test_browser_sentry_inert_on_admin_dashboard(canary_app):
    client = canary_app.test_client()
    _login_admin(client, canary_app)
    html = client.get("/admin/dashboard").get_data(as_text=True)
    assert _inert_markers(html) == []


def test_browser_sentry_inert_on_client_explain_wizard(canary_app):
    with canary_app.app_context():
        user = User(
            username="ceowner",
            email="ceowner@example.com",
            subscription_status="active",
        )
        user.set_password("x")
        db.session.add(user)
        db.session.commit()
        uploaded = UploadedFile(filename="t.csv", user_id=user.id)
        db.session.add(uploaded)
        db.session.commit()
        token = create_client_explain_token(
            uploaded.id, user.id, secret_key=canary_app.config["SECRET_KEY"]
        )
    html = canary_app.test_client().get(f"/client-explain/{token}/").get_data(as_text=True)
    assert _inert_markers(html) == []


def test_email_template_excludes_browser_sentry():
    html = (REPO_ROOT / "templates/email/password_reset.html").read_text(encoding="utf-8")
    assert "sentry_browser" not in html
    assert "browser.sentry-cdn.com" not in html


def test_pdf_template_excludes_browser_sentry():
    html = (REPO_ROOT / "templates/pdf_templates/forecast_pdf.html").read_text(encoding="utf-8")
    assert "sentry_browser" not in html


@pytest.mark.parametrize(
    "template_path",
    (
        "templates/base.html",
        "templates/admin/layout.html",
        "templates/client_explain/base_mobile.html",
    ),
)
def test_e1_e2_e3_embedders_include_sentry_partial(template_path):
    text = (REPO_ROOT / template_path).read_text(encoding="utf-8")
    assert "includes/sentry_browser.html" in text


def test_shipped_sentry_js_inits_synchronously_not_on_domcontentloaded():
    src = SENTRY_JS.read_text(encoding="utf-8")
    assert "captureSyntheticForTest" not in src
    assert "DOMContentLoaded" not in src
    assert "api.bootFromDom(root)" in src


def test_no_hardcoded_ingest_dsn_in_product_templates():
    hits = []
    for path in (REPO_ROOT / "templates").rglob("*.html"):
        if "WO-11358" in path.name:
            continue
        text = path.read_text(encoding="utf-8")
        if _INGEST_DSN_IN_TEMPLATES.search(text):
            hits.append(str(path.relative_to(REPO_ROOT)))
    assert hits == []


# ---- enabled rendered matrix -----------------------------------------------


@pytest.mark.parametrize(
    "path,setup",
    [
        ("/auth/login", None),
        ("/analyze", "_login_subscriber"),
        ("/admin/dashboard", "_login_admin"),
    ],
)
def test_browser_sentry_enabled_renders_on_embedders(canary_app, monkeypatch, path, setup):
    _enable_browser_sentry(monkeypatch)
    client = canary_app.test_client()
    if setup == "_login_subscriber":
        _login_subscriber(client)
    elif setup == "_login_admin":
        _login_admin(client, canary_app)
    html = client.get(path).get_data(as_text=True)
    assert 'name="analee-sentry-browser"' in html
    assert "browser.sentry-cdn.com/8.55.0/bundle.min.js" in html
    assert "sha384-BlRl+vkcjdIA/AKRb8zWtiqlVVXepUsSv0+vho7ZMUTsNudEyQjGUKo9W86Hc1EC" in html
    assert "sentry_browser.js" in html
    assert TEST_DSN in html


def test_browser_sentry_enabled_on_client_explain_wizard(canary_app, monkeypatch):
    _enable_browser_sentry(monkeypatch)
    with canary_app.app_context():
        user = User(
            username="ce2",
            email="ce2@example.com",
            subscription_status="active",
        )
        user.set_password("x")
        db.session.add(user)
        db.session.commit()
        uploaded = UploadedFile(filename="t2.csv", user_id=user.id)
        db.session.add(uploaded)
        db.session.commit()
        token = create_client_explain_token(
            uploaded.id, user.id, secret_key=canary_app.config["SECRET_KEY"]
        )
    html = canary_app.test_client().get(f"/client-explain/{token}/").get_data(as_text=True)
    assert 'name="analee-sentry-browser"' in html
    assert "referrerpolicy=\"no-referrer\"" in html


# ---- server preservation ---------------------------------------------------


def test_server_sentry_init_unchanged_with_browser_env(monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "https://server@o0.ingest.sentry.io/1")
    _enable_browser_sentry(monkeypatch)
    import sentry_sdk

    recorded: list[dict] = []

    def _record_init(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(sentry_sdk, "init", _record_init)
    from app import create_app

    app = create_app()
    assert app is not None
    assert len(recorded) == 1
    assert recorded[0]["dsn"] == "https://server@o0.ingest.sentry.io/1"
    assert recorded[0]["send_default_pii"] is False


def test_browser_env_alone_does_not_touch_server_sentry_init(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    _enable_browser_sentry(monkeypatch)
    import sentry_sdk

    recorded: list[dict] = []
    monkeypatch.setattr(sentry_sdk, "init", lambda **kwargs: recorded.append(kwargs))
    from app import create_app

    assert create_app() is not None
    assert recorded == []


# ---- Node executes shipped JS (CI gate) ------------------------------------


def test_node_fixture_executes_shipped_sentry_browser_js():
    if shutil_which("node") is None:
        pytest.fail("node required for WO #11358 gate — install Node or add setup-node in CI")
    proc = subprocess.run(
        ["node", str(NODE_FIXTURE)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "assertions OK" in proc.stdout
    assert re.search(r"wo11358_sentry_browser_node: \d+ assertions OK", proc.stdout)


def shutil_which(name: str):
    from shutil import which

    return which(name)


# ---- accounting pin (browser env unset — conftest default) -----------------
# Full TB suites run in the main pytest invocation; spot-check import with TB module.


def test_trial_balance_loader_importable_with_browser_env_unset(monkeypatch):
    monkeypatch.delenv("SENTRY_BROWSER_DSN", raising=False)
    from reports.trial_balance_service import load_trial_balance

    assert callable(load_trial_balance)