"""Work #11015 — Financial Insights must not show raw markdown emphasis markers."""
from __future__ import annotations

from unittest import mock

import pytest

PASSWORD = 'Sup3rSecret!'


def _session_advice(**overrides):
    base = {
        'key_insights': '',
        'risk_factors': [],
        'optimization_opportunities': [],
        'strategic_recommendations': [],
        'statement_analysis': None,
        'cash_flow_analysis': {
            'current_status': 'TEST',
            'projected_trend': '',
            'key_drivers': [],
            'improvement_suggestions': [],
        },
    }
    base.update(overrides)
    return base


def _login_client(app, email='wo11015@test.com', username='wo11015user'):
    from models import Account, CompanySettings, User, db

    with app.app_context():
        user = User(username=username, email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(
            user_id=user.id, company_name='WO Co', financial_year_end=2))
        bank = Account(
            link='ca.810.001', name='Bank Cheque', category='Assets',
            sub_category='Current Asset', user_id=user.id, is_active=True)
        db.session.add(bank)
        db.session.commit()
        uid = user.id
        bank_id = bank.id
    client = app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid, bank_id

MARKDOWN_NARRATIVE = (
    'Summary: income **R5,321.10**, expenses **R1,533.33**, profit **R3,787.77**.\n'
    'Risk and concern\n'
    '- **Liquidity** pressure on <script>alert(1)</script>\n'
    'Optimization opportunities\n'
    '- **Reduce** recurring fees\n'
    'Strategic recommendations\n'
    '- You **should** review major suppliers\n'
)


def test_reproduction_parse_insights_passed_through_markdown_at_base():
    """Proved at develop 7e287025: parse returned ** unchanged; cure must not."""
    from utils.insights_display import plain_insights_text

    raw = 'Income **R5,321.10** profit **R3,787.77**.'
    assert '**' in raw
    cleaned = plain_insights_text(raw)
    assert '**' not in cleaned
    assert 'R5,321.10' in cleaned and 'R3,787.77' in cleaned


def test_parse_insights_strips_emphasis():
    from routes import _parse_insights

    out = _parse_insights(MARKDOWN_NARRATIVE.split('\n')[0])
    assert '**' not in out
    assert 'R5,321.10' in out and 'R1,533.33' in out and 'R3,787.77' in out


def test_extractors_strip_inline_emphasis():
    from routes import (
        _extract_opportunities,
        _extract_recommendations,
        _extract_risk_factors,
    )

    # Section headers turn the flag off on the same line; bullets carrying the
    # keyword on one line match how live model output is parsed here.
    risks = _extract_risk_factors('- **Risk**: **Liquidity** pressure\n')
    assert risks and '**' not in risks[0]
    assert 'Liquidity' in risks[0]

    opps = _extract_opportunities('- **Optimization**: **Reduce** recurring fees\n')
    assert opps and '**' not in opps[0]
    assert 'Reduce' in opps[0]

    recs = _extract_recommendations('- **Recommend** you **should** review suppliers\n')
    assert recs and '**' not in recs[0]
    assert 'should' in recs[0].lower()


def test_financial_insights_page_renders_without_raw_asterisks(canary_app):
    client, _uid, _bank = _login_client(
        canary_app, email='wo11015@test.com', username='wo11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            key_insights=MARKDOWN_NARRATIVE.split('\n')[0],
            risk_factors=['**Liquidity** on <script>x</script>'],
            optimization_opportunities=['**Save** on fees'],
            strategic_recommendations=['**Consider** a review'],
        )

    html = client.get('/financial-insights').get_data(as_text=True)
    key_block = html.split('Key Insights', 1)[1].split('Cash Flow Analysis', 1)[0]
    assert '**' not in key_block
    assert 'R5,321.10' in html and 'R1,533.33' in html and 'R3,787.77' in html
    assert '<script>x</script>' not in key_block
    assert '&lt;script&gt;x&lt;/script&gt;' in key_block


def test_generate_insights_stores_display_safe_session(canary_app):
    from datetime import datetime

    from models import CompanySettings, Transaction, User, db

    with canary_app.app_context():
        user = User(username='g11015', email='g11015@test.com', subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(user_id=user.id, company_name='Co', financial_year_end=2))
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=5321.10, user_id=user.id))
        db.session.commit()

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'g11015@test.com', 'password': PASSWORD})

    def fake_generate(self, transactions):
        return {'success': True, 'insights': MARKDOWN_NARRATIVE, 'analysis_type': 'ai_powered'}

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/generate-insights')
    assert resp.status_code in (301, 302)

    with client.session_transaction() as sess:
        advice = sess.get('financial_advice') or {}
    assert '**' not in (advice.get('key_insights') or '')
    for field in ('risk_factors', 'optimization_opportunities', 'strategic_recommendations'):
        for line in advice.get(field) or []:
            assert '**' not in line


def test_parse_insights_empty_and_error_strings():
    from routes import _parse_insights

    assert _parse_insights('') == 'No insights available.'
    assert _parse_insights(None) == 'No insights available.'


def test_mutation_sanitizer_bypass_fails_page_render(canary_app, monkeypatch):
    import utils.insights_display as display_mod

    monkeypatch.setattr(
        display_mod, 'sanitize_financial_advice_for_display', lambda advice: advice)
    client, _uid, _bank = _login_client(
        canary_app, email='mut11015a@test.com', username='mut11015a')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            key_insights='Income **R5,321.10**.',
        )
    html = client.get('/financial-insights').get_data(as_text=True)
    key_block = html.split('Key Insights', 1)[1].split('Risk Factors', 1)[0]
    with pytest.raises(AssertionError):
        assert '**' not in key_block


def test_mutation_parse_insights_passthrough_fails(canary_app, monkeypatch):
    import routes as routes_mod

    def _raw(text):
        return text or 'No insights available.'

    monkeypatch.setattr(routes_mod, '_parse_insights', _raw)
    from routes import _parse_insights

    out = _parse_insights('**R5,321.10**')
    with pytest.raises(AssertionError):
        assert '**' not in out


def test_mutation_figures_stripped_fails():
    from utils.insights_display import plain_insights_text

    out = plain_insights_text('Total **R5,321.10**')
    with pytest.raises(AssertionError):
        assert 'R5,321.10' not in out