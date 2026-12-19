"""Work #11383 — administrator doorway to trial-balance approvals (ordinary nav)."""
from __future__ import annotations

import os
import re
from datetime import datetime

import pytest

from models import Account, CompanySettings, Transaction, TrialBalanceApproval, UploadedFile, User, db
from reports import tb_approval
from reports.trial_balance_service import load_trial_balance

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TB_APPROVALS_HREF = re.compile(
    r'href="[^"]*/admin/tb-approvals"|href="' + re.escape('/admin/tb-approvals') + r'"')
PENDING_BADGE = re.compile(
    r'TB Approvals\s*<span class="badge bg-danger">(\d+)</span>')


def _read_base_html() -> str:
    with open(os.path.join(HERE, 'templates/base.html'), encoding='utf-8') as fh:
        return fh.read()


def _login_client(app, *, admin: bool, n: int):
    tag = f'w11383{n}{"a" if admin else ""}'
    with app.app_context():
        user = User(
            username=tag,
            email=f'{tag}@x.com',
            subscription_status='active',
            is_admin=admin,
        )
        user.set_password('pw12345678')
        db.session.add(user)
        db.session.commit()
        uid = user.id
        if not admin:
            db.session.add(
                CompanySettings(user_id=uid, company_name=f'CO {n}', financial_year_end=2))
            db.session.commit()
    client = app.test_client()
    client.post('/auth/login', data={'email': f'{tag}@x.com', 'password': 'pw12345678'})
    return client, uid


def _request_approvals(app, uids: list[int]) -> None:
    with app.app_context():
        for uid in uids:
            ctx = load_trial_balance(uid)
            tb_approval.request_approval(uid, ctx, requested_by=uid)


def _seed_client_with_tb(app, n: int) -> int:
    tag = f'w11383c{n}'
    with app.app_context():
        user = User(
            username=tag,
            email=f'{tag}@x.com',
            subscription_status='active',
            is_admin=False,
        )
        user.set_password('pw12345678')
        db.session.add(user)
        db.session.commit()
        uid = user.id
        db.session.add(
            CompanySettings(user_id=uid, company_name=f'CLIENT {n}', financial_year_end=2))
        bank = Account(
            link=f'ca.810.{n:03d}',
            name='Bank',
            category='Assets',
            sub_category='Current Asset',
            user_id=uid,
        )
        sales = Account(
            link=f'i.100.{n:03d}',
            name='Sales',
            category='Income',
            sub_category='Income',
            user_id=uid,
        )
        db.session.add_all([bank, sales])
        db.session.flush()
        f = UploadedFile(filename=f's{n}.csv', user_id=uid, bank_account_id=bank.id)
        db.session.add(f)
        db.session.flush()
        db.session.add(
            Transaction(
                date=datetime.now(),
                description='Sale',
                amount=100.0,
                user_id=uid,
                account_id=sales.id,
                file_id=f.id,
            ))
        db.session.commit()
        return uid


def _nav_tb_snippet(html: str) -> str:
    start = html.find('TB Approvals')
    assert start != -1, 'TB Approvals nav label missing'
    return html[start:start + 200]


def _waiting_list_snippet(html: str) -> str:
    start = html.find('Waiting for approval')
    assert start != -1, 'Waiting for approval section missing'
    end = html.find('Recent decisions', start)
    assert end != -1, 'Recent decisions section missing'
    return html[start:end]


def test_non_administrator_never_sees_tb_approvals_nav_link(canary_app):
    client, _uid = _login_client(canary_app, admin=False, n=1)
    html = client.get('/dashboard').get_data(as_text=True)
    assert 'TB Approvals' not in html
    assert not TB_APPROVALS_HREF.search(html)


def test_administrator_sees_tb_approvals_link_without_badge_when_none_pending(canary_app):
    client, _uid = _login_client(canary_app, admin=True, n=2)
    html = client.get('/dashboard').get_data(as_text=True)
    assert TB_APPROVALS_HREF.search(html)
    snippet = _nav_tb_snippet(html)
    assert 'badge bg-danger' not in snippet


def test_administrator_nav_shows_pending_count_one(canary_app):
    uid = _seed_client_with_tb(canary_app, n=1)
    _request_approvals(canary_app, [uid])
    admin, _aid = _login_client(canary_app, admin=True, n=3)
    html = admin.get('/analyze').get_data(as_text=True)
    match = PENDING_BADGE.search(html)
    assert match and match.group(1) == '1'
    with canary_app.app_context():
        assert tb_approval.pending_count() == 1


def test_administrator_nav_shows_pending_count_two(canary_app):
    uid_a = _seed_client_with_tb(canary_app, n=10)
    uid_b = _seed_client_with_tb(canary_app, n=11)
    _request_approvals(canary_app, [uid_a, uid_b])
    admin, _aid = _login_client(canary_app, admin=True, n=4)
    html = admin.get('/dashboard').get_data(as_text=True)
    match = PENDING_BADGE.search(html)
    assert match and match.group(1) == '2'


def test_administrator_doorway_link_opens_approvals_screen(canary_app):
    uid = _seed_client_with_tb(canary_app, n=20)
    _request_approvals(canary_app, [uid])
    admin, _aid = _login_client(canary_app, admin=True, n=5)
    html = admin.get('/dashboard').get_data(as_text=True)
    assert TB_APPROVALS_HREF.search(html)
    listing = admin.get('/admin/tb-approvals')
    assert listing.status_code == 200
    assert b'CLIENT 20' in listing.data


def test_embedder_analyze_list_renders_admin_doorway(canary_app):
    admin, _aid = _login_client(canary_app, admin=True, n=6)
    html = admin.get('/analyze').get_data(as_text=True)
    assert TB_APPROVALS_HREF.search(html)


def test_embedder_bank_statements_upload_renders_admin_doorway(canary_app):
    admin, _aid = _login_client(canary_app, admin=True, n=7)
    html = admin.get('/bank-statements/upload').get_data(as_text=True)
    assert TB_APPROVALS_HREF.search(html)


def test_pending_excludes_approved_and_declined_from_count_badge_and_waiting_list(canary_app):
    """M4 guard: decided rows must not inflate pending_count() or the waiting list."""
    uid_open = _seed_client_with_tb(canary_app, n=50)
    uid_yes = _seed_client_with_tb(canary_app, n=51)
    uid_no = _seed_client_with_tb(canary_app, n=52)
    _request_approvals(canary_app, [uid_open, uid_yes, uid_no])

    admin, _admin_id = _login_client(canary_app, admin=True, n=9)
    with canary_app.app_context():
        rec_yes = TrialBalanceApproval.query.filter_by(user_id=uid_yes).one()
        rec_no = TrialBalanceApproval.query.filter_by(user_id=uid_no).one()

    admin.post(
        f'/admin/tb-approvals/{rec_yes.id}/decide',
        data={'decision': 'approve', 'note': 'ok'},
        follow_redirects=True,
    )
    admin.post(
        f'/admin/tb-approvals/{rec_no.id}/decide',
        data={'decision': 'decline', 'note': 'incomplete'},
        follow_redirects=True,
    )

    with canary_app.app_context():
        assert tb_approval.pending_count() == 1

    nav_html = admin.get('/dashboard').get_data(as_text=True)
    match = PENDING_BADGE.search(nav_html)
    assert match and match.group(1) == '1'

    listing = admin.get('/admin/tb-approvals')
    assert listing.status_code == 200
    page = listing.get_data(as_text=True)
    assert 'Waiting for approval (1)' in page
    waiting = _waiting_list_snippet(page)
    assert 'CLIENT 50' in waiting
    assert 'CLIENT 51' not in waiting
    assert 'CLIENT 52' not in waiting


def test_tb_approval_pending_count_matches_requested_rows(canary_app):
    uid_a = _seed_client_with_tb(canary_app, n=30)
    uid_b = _seed_client_with_tb(canary_app, n=31)
    with canary_app.app_context():
        assert tb_approval.pending_count() == 0
    _request_approvals(canary_app, [uid_a])
    with canary_app.app_context():
        assert tb_approval.pending_count() == 1
        assert (
            TrialBalanceApproval.query.filter_by(status=tb_approval.STATUS_REQUESTED).count()
            == 1
        )
    _request_approvals(canary_app, [uid_b])
    with canary_app.app_context():
        assert tb_approval.pending_count() == 2


def test_template_gates_tb_approvals_nav_on_is_admin():
    base = _read_base_html()
    idx = base.find('admin.tb_approvals')
    assert idx != -1
    window = base[max(0, idx - 400): idx + 120]
    assert 'current_user.is_admin' in window


# --- Mutation RED guards ----------------------------------------------------


def test_mutation_is_admin_guard_removed_goes_red():
    base = _read_base_html()
    mutant = base.replace('{% if current_user.is_admin %}', '{% if true %}', 1)
    idx = mutant.find('admin.tb_approvals')
    window = mutant[max(0, idx - 400): idx + 120]
    with pytest.raises(AssertionError):
        assert 'current_user.is_admin' in window


def test_mutation_pending_count_stub_zero_goes_red(canary_app, monkeypatch):
    uid = _seed_client_with_tb(canary_app, n=40)
    _request_approvals(canary_app, [uid])
    monkeypatch.setattr('reports.tb_approval.pending_count', lambda: 0)
    admin, _aid = _login_client(canary_app, admin=True, n=8)
    html = admin.get('/dashboard').get_data(as_text=True)
    with pytest.raises(AssertionError):
        assert PENDING_BADGE.search(html) and PENDING_BADGE.search(html).group(1) == '1'