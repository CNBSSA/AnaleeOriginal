"""Work #11027 (remaining) — unticked notice rows must not block OCR import.

The confirm route already skipped unchecked rows, but review.html marked every
amount input ``required``, so the browser refused submit when an unticked
notice row had a blank amount (HTML5 constraint validation before POST).
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

PASSWORD = 'Sup3rSecret!'
REVIEW_HTML = Path('templates/ocr/review.html')
HARNESS_JS = Path('tests/ocr_review_submit_harness.js')


def _confirm_client(canary_app, email='u27@test.com', username='u27user'):
    from models import db, User

    with canary_app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def _mixed_confirm_payload():
    return {
        'date': ['2026-03-01', '2026-03-02'],
        'description': ['EFT payment in', 'Fee waiver notice'],
        'amount': ['150.00', ''],
        'include': ['0'],
        'has_include_filter': '1',
        'filename': 'mixed.pdf',
    }


def test_unticked_blank_notice_row_does_not_block_import(canary_app):
    from models import Transaction, UploadedFile, db

    client, uid = _confirm_client(canary_app)
    resp = client.post('/ocr/statement/confirm', data=_mixed_confirm_payload())
    assert resp.status_code == 302
    assert resp.location and 'analyze' in resp.location
    with canary_app.app_context():
        txs = Transaction.query.filter_by(user_id=uid).all()
        assert len(txs) == 1
        assert txs[0].description == 'EFT payment in'
        assert float(txs[0].amount) == 150.0
        assert UploadedFile.query.filter_by(user_id=uid).count() == 1


def test_ticked_blank_notice_beside_good_row_imports_nothing(canary_app):
    from models import Transaction, UploadedFile, db

    client, uid = _confirm_client(
        canary_app, email='mixedblank27@test.com', username='mixedblank27')
    resp = client.post('/ocr/statement/confirm', data={
        'date': ['2026-03-01', '2026-03-02'],
        'description': ['EFT payment in', 'Fee waiver notice'],
        'amount': ['150.00', ''],
        'include': ['0', '1'],
        'has_include_filter': '1',
        'filename': 'mixed-ticked-blank.pdf',
    }, follow_redirects=False)
    assert resp.status_code == 302
    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == 0
        assert UploadedFile.query.filter_by(user_id=uid).count() == 0
    with client.session_transaction() as sess:
        flashes = ' '.join(m for _, m in sess.get('_flashes', []))
    assert 'Nothing was imported' in flashes
    assert '2' in flashes


def test_ticked_row_with_blank_amount_still_refused(canary_app):
    from models import Transaction, db

    client, uid = _confirm_client(canary_app, email='blank27@test.com', username='blank27')
    resp = client.post('/ocr/statement/confirm', data={
        'date': ['2026-03-01'],
        'description': ['Missing amount'],
        'amount': [''],
        'include': ['0'],
        'has_include_filter': '1',
        'filename': 'blank.pdf',
    }, follow_redirects=False)
    assert resp.status_code == 302
    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == 0
    with client.session_transaction() as sess:
        flashes = ' '.join(m for _, m in sess.get('_flashes', []))
    assert 'Nothing was imported' in flashes
    assert 'amount' in flashes.lower()


def test_review_amount_not_unconditionally_required_on_notice_row(canary_app):
    """Fails on unfixed review.html (``required`` on every amount field)."""
    from flask import render_template

    rows = [
        {'date': '2026-03-01', 'description': 'EFT in', 'amount': 100.0,
         'confidence': 0.9, 'statement_notice': False, 'duplicate': False},
        {'date': '2026-03-02', 'description': 'Notice line', 'amount': None,
         'confidence': 0.8, 'statement_notice': True, 'duplicate': False},
    ]
    with canary_app.test_request_context():
        with canary_app.app_context():
            html = render_template(
                'ocr/review.html',
                rows=rows,
                accounts=[],
                account_id='',
                filename='t.pdf',
                statement_header=None,
                report_card=None,
                extraction_method='digital_pdf',
            )
    notice_chunk = html.split('Notice line')[1].split('</tr>')[0]
    assert 'js-row-amount' in notice_chunk
    assert not re.search(r'<input[^>]*name="amount"[^>]*\srequired', notice_chunk)


def test_review_submit_script_node_harness_executes_actual_script():
    """Runs templates/ocr/review.html script in Node (stdlib only)."""
    node_bin = shutil.which('node')
    assert node_bin, (
        'node executable is required for OCR review submit harness tests'
    )
    result = subprocess.run(
        [node_bin, str(HARNESS_JS)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_review_submit_script_has_prevent_default_and_validity_clearing():
    text = REVIEW_HTML.read_text(encoding='utf-8')
    script = text.split('<script>', 1)[-1].rsplit('</script>', 1)[0]
    assert 'ocr-review-form' in script
    assert 'event.preventDefault' in script
    assert "addEventListener('input'" in script
    assert "addEventListener('change'" in script
    assert "setCustomValidity('')" in script
    assert "input[name=\"include\"]" in script
    assert '.js-row-amount' in script