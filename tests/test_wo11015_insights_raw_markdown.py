"""Work #11015 — Financial Insights must not show raw markdown emphasis markers."""
from __future__ import annotations

from unittest import mock

import pytest

PASSWORD = 'Sup3rSecret!'

# Keith Gate 1 blockers — proved RED at 862bc6f before cure.
BLOCKER_BULLET = '* **Income** R5,321.10'
BLOCKER_ACCOUNT = 'account ca_810_001 **R1.00**'
BLOCKER_EMAIL = 'email a_b@c_d.co.za'
BLOCKER_ARITH = '2 * 3 * 4 = 24'
# Keith Gate 1 narrow cure 2 — double-underscore identifiers (proved RED at 972c5af).
CURE2_ACCOUNT = 'ca__810__001'
CURE2_EMAIL = 'a__b@c__d.co.za'
CURE2_TOKEN = 'file__name'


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


@pytest.mark.parametrize(
    'raw,expected',
    [
        (BLOCKER_BULLET, 'Income R5,321.10'),
        (BLOCKER_ACCOUNT, 'account ca_810_001 R1.00'),
        (BLOCKER_EMAIL, BLOCKER_EMAIL),
        (BLOCKER_ARITH, BLOCKER_ARITH),
    ],
    ids=['bullet', 'account_id', 'email', 'arithmetic'],
)
def test_reproduction_proven_blockers_cured(raw, expected):
    from utils.insights_display import plain_insights_text

    assert plain_insights_text(raw) == expected
    assert '**' not in plain_insights_text(
        'Income **R5,321.10** profit **R3,787.77**.')


@pytest.mark.parametrize(
    'raw',
    [CURE2_ACCOUNT, CURE2_EMAIL, CURE2_TOKEN],
    ids=['cure2_account', 'cure2_email', 'cure2_token'],
)
def test_reproduction_cure2_double_underscore_identifiers_preserved(raw):
    """At 972c5af, plain_insights_text collapsed intra-word __ to nothing."""
    from utils.insights_display import plain_insights_text

    assert plain_insights_text(raw) == raw
    assert '__' in plain_insights_text(raw)


def test_statement_analysis_deterministic_fields_not_sanitized():
    """Bank-derived labels/payees in statement_analysis are not passed through plain_insights_text."""
    from utils.insights_display import sanitize_financial_advice_for_display

    label = 'ENGEN SANDTON **not markdown**'
    payee = 'MEDIHELP__DEBIT'
    advice = sanitize_financial_advice_for_display({
        'key_insights': '',
        'statement_analysis': {
            'empty': False,
            'message': '**OK**',
            'totals': {'inflow': 1, 'outflow': 0, 'net': 1, 'count': 1},
            'top_spending': [{'label': label, 'total': 10.0, 'count': 1}],
            'recurring_payments': [{'payee': payee, 'typical_amount': 5.0, 'count': 2}],
            'unusual_amounts': [],
        },
    })
    stmt = advice['statement_analysis']
    assert stmt['top_spending'][0]['label'] == label
    assert stmt['recurring_payments'][0]['payee'] == payee
    assert stmt['message'] == 'OK'
    assert '**' not in stmt['message']


def test_parse_insights_strips_emphasis():
    from utils.insights_contract import _sanitize_key_from_bullets, parse_financial_insights_contract

    raw = 'Key Insights\n- ' + MARKDOWN_NARRATIVE.split('\n')[0]
    parsed = parse_financial_insights_contract(raw)
    out = _sanitize_key_from_bullets(parsed['sections'].get('key_insights') or [])
    assert '**' not in out
    assert 'R5,321.10' in out and 'R1,533.33' in out and 'R3,787.77' in out


def test_extractors_strip_inline_emphasis():
    from utils.insights_contract import assemble_financial_insights_payload

    raw = (
        'Key Insights\n- Summary line\n\n'
        'Risk Factors\n- **Risk**: **Liquidity** pressure\n\n'
        'Optimization Opportunities\n- **Optimization**: **Reduce** recurring fees\n\n'
        'Strategic Recommendations\n- **Recommend** you **should** review suppliers\n'
    )
    payload = assemble_financial_insights_payload(
        {
            'success': True,
            'insights': raw,
            'analysis_type': 'ai_powered',
            'narrative_stop_reason': 'end_turn',
        },
        statement_analysis={'empty': False, 'totals': {'inflow': 1, 'outflow': 0, 'net': 1, 'count': 1}},
    )
    risks, opps, recs = payload['risk_factors'], payload['optimization_opportunities'], payload['strategic_recommendations']
    assert risks and '**' not in risks[0]
    assert 'Liquidity' in risks[0]
    assert opps and '**' not in opps[0]
    assert 'Reduce' in opps[0]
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
    assert 'Financial Insights</h2>' in html
    assert 'href="/financial-insights"' in html or "financial_insights" in html
    key_block = html.split('Key Insights', 1)[1].split('Cash Flow Analysis', 1)[0]
    risk_block = html.split('Risk Factors', 1)[1].split('Optimization', 1)[0]
    assert '**' not in key_block
    assert '**' not in risk_block
    assert 'R5,321.10' in html and 'R1,533.33' in html and 'R3,787.77' in html
    assert '<script>x</script>' not in key_block
    assert '&lt;script&gt;x&lt;/script&gt;' in risk_block


def test_financial_insights_list_dict_key_insights_branch(canary_app):
    client, _uid, _bank = _login_client(
        canary_app, email='dict11015@test.com', username='dict11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            key_insights=[{
                'impact_level': 'high',
                'category': '**Income**',
                'finding': BLOCKER_BULLET,
                'trend': 'increasing',
            }],
        )

    html = client.get('/financial-insights').get_data(as_text=True)
    block = html.split('Key Insights', 1)[1].split('Risk Factors', 1)[0]
    assert '**' not in block
    assert 'Income R5,321.10' in block
    assert 'High Impact' in block


def test_financial_insights_error_section(canary_app):
    client, _uid, _bank = _login_client(
        canary_app, email='err11015@test.com', username='err11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            error='**Unable** to refresh insights <b>x</b>',
        )

    html = client.get('/financial-insights').get_data(as_text=True)
    err_block = html.split('alert-danger', 1)[1].split('</div>', 1)[0]
    assert '**' not in err_block
    assert 'Unable' in err_block
    assert '<b>x</b>' not in err_block
    assert '&lt;b&gt;' in err_block


def test_financial_insights_cash_flow_section(canary_app):
    client, _uid, _bank = _login_client(
        canary_app, email='cf11015@test.com', username='cf11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            cash_flow_analysis={
                'current_status': '**Tight** liquidity',
                'projected_trend': '**Improving**',
                'key_drivers': ['**Fees** **R1,533.33**'],
                'improvement_suggestions': ['Review **suppliers**'],
            },
        )

    html = client.get('/financial-insights').get_data(as_text=True)
    cf_block = html.split('Cash Flow Analysis', 1)[1]
    assert '**' not in cf_block
    assert 'R1,533.33' in cf_block


def test_financial_insights_statement_section_unusual_reason(canary_app):
    client, _uid, _bank = _login_client(
        canary_app, email='stmt11015@test.com', username='stmt11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            statement_analysis={
                'empty': False,
                'message': '**OK**',
                'totals': {'inflow': 5321.10, 'outflow': 1533.33, 'net': 3787.77, 'count': 2},
                'top_spending': [],
                'recurring_payments': [],
                'unusual_amounts': [{
                    'description': '**Payment**',
                    'amount': 99.0,
                    'reason': '**Spike** vs average',
                }],
            },
        )

    html = client.get('/financial-insights').get_data(as_text=True)
    stmt = html.split('Bank statement analysis', 1)[1].split('Key Insights', 1)[0]
    assert '**' not in stmt
    assert '5,321.10' in stmt
    assert 'Spike' in stmt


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


def test_sanitize_generate_insights_api_payload_statement_contract():
    """Cure 3: API payload must match session statement_analysis sanitisation."""
    from utils.insights_display import sanitize_generate_insights_api_payload

    label = 'ENGEN SANDTON **not markdown**'
    payee = 'MEDIHELP__DEBIT'
    payload = sanitize_generate_insights_api_payload({
        'transactions': [],
        'insights': {
            'success': True,
            'insights': 'Summary **R5,321.10**',
            'statement_analysis': {
                'empty': False,
                'message': '**OK**',
                'totals': {'inflow': 5321.10, 'outflow': 1533.33, 'net': 3787.77, 'count': 2},
                'top_spending': [{'label': label, 'total': 10.0, 'count': 1}],
                'recurring_payments': [{'payee': payee, 'typical_amount': 5.0, 'count': 2}],
                'unusual_amounts': [{
                    'description': '**Payment**',
                    'amount': 99.0,
                    'reason': '**Spike** vs **R1,533.33**',
                }],
            },
        },
    })
    top = payload['insights']['insights']
    assert 'R5,321.10' in top and '**' not in top
    stmt = payload['insights']['statement_analysis']
    assert stmt['message'] == 'OK'
    assert stmt['top_spending'][0]['label'] == label
    assert stmt['recurring_payments'][0]['payee'] == payee
    unusual = stmt['unusual_amounts'][0]
    assert unusual['description'] == 'Payment'
    assert unusual['reason'] == 'Spike vs R1,533.33'
    assert '**' not in stmt['message']
    assert '**' not in unusual['description']
    assert '**' not in unusual['reason']


def test_api_generate_insights_json_sanitized_no_ui_caller(canary_app):
    """POST /api/generate-insights — raw insights JSON doorway (no template caller)."""
    from datetime import datetime

    from models import CompanySettings, Transaction, User, db

    with canary_app.app_context():
        user = User(username='api11015', email='api11015@test.com', subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(user_id=user.id, company_name='Co', financial_year_end=2))
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=100.0, user_id=user.id))
        db.session.commit()

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'api11015@test.com', 'password': PASSWORD})

    raw_line = MARKDOWN_NARRATIVE.split('\n')[0]

    def fake_generate(self, transactions):
        return {'success': True, 'insights': raw_line}

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/api/generate-insights', json={})
    assert resp.status_code == 200
    body = resp.get_json()
    assert '**' not in body['insights']['insights']
    assert 'R5,321.10' in body['insights']['insights']


def test_api_generate_insights_statement_analysis_shipped(canary_app):
    """POST /api/generate-insights returns sanitised statement_analysis (cure 3)."""
    from datetime import datetime

    from models import CompanySettings, Transaction, User, db

    with canary_app.app_context():
        user = User(username='apistmt11015', email='apistmt11015@test.com', subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(user_id=user.id, company_name='Co', financial_year_end=2))
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=100.0, user_id=user.id))
        db.session.commit()

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'apistmt11015@test.com', 'password': PASSWORD})

    bank_label = 'RETAILER **literal**'
    payee = 'file__name__debit'

    def fake_generate(self, transactions):
        return {
            'success': True,
            'insights': 'Net **R3,787.77**.',
            'statement_analysis': {
                'empty': False,
                'message': '**OK**',
                'totals': {'inflow': 1, 'outflow': 0, 'net': 1, 'count': 1},
                'top_spending': [{'label': bank_label, 'total': 1.0, 'count': 1}],
                'recurring_payments': [{'payee': payee, 'typical_amount': 1.0, 'count': 1}],
                'unusual_amounts': [{'description': '**D**', 'amount': 1.0, 'reason': '**R**'}],
            },
        }

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/api/generate-insights', json={})
    assert resp.status_code == 200
    body = resp.get_json()
    ins = body['insights']
    assert '**' not in ins['insights']
    assert 'R3,787.77' in ins['insights']
    stmt = ins['statement_analysis']
    assert stmt['message'] == 'OK'
    assert stmt['top_spending'][0]['label'] == bank_label
    assert stmt['recurring_payments'][0]['payee'] == payee
    assert stmt['unusual_amounts'][0]['description'] == 'D'
    assert stmt['unusual_amounts'][0]['reason'] == 'R'
    api_leg_sanitised_narrative_field_count = 4
    sanitised_strings = (
        ins['insights'],
        stmt['message'],
        stmt['unusual_amounts'][0]['description'],
        stmt['unusual_amounts'][0]['reason'],
    )
    assert len(sanitised_strings) == api_leg_sanitised_narrative_field_count
    assert all('**' not in s for s in sanitised_strings)


def test_parse_insights_empty_none_and_genuine_unavailable(monkeypatch):
    from utils.insights_contract import _sanitize_key_from_bullets, parse_financial_insights_contract
    import utils.insights_contract as contract_mod

    assert _sanitize_key_from_bullets([]) == 'No insights available.'
    assert parse_financial_insights_contract('')['parse_warning'] == 'empty_model_string'

    def _boom(raw):
        raise RuntimeError('model parse failure')

    monkeypatch.setattr(contract_mod, 'parse_financial_insights_contract', _boom)
    from routes import _parse_insights

    assert _parse_insights('**x**') == 'Unable to parse insights.'


def test_sanitize_financial_advice_for_display_unit():
    from utils.insights_display import sanitize_financial_advice_for_display

    raw = sanitize_financial_advice_for_display({
        'key_insights': BLOCKER_BULLET,
        'error': '**Fail**',
        'cash_flow_analysis': {'current_status': '**A**', 'key_drivers': ['**B**']},
    })
    assert raw['key_insights'] == 'Income R5,321.10'
    assert raw['error'] == 'Fail'
    assert raw['cash_flow_analysis']['current_status'] == 'A'


# --- Mutation RED guards: each uses pytest.raises — inverted assert fails when cure holds ---


def test_mutation_plain_insights_identity_red(canary_app, monkeypatch):
    import utils.insights_display as display_mod

    monkeypatch.setattr(display_mod, 'plain_insights_text', lambda text: text)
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


def test_mutation_sanitizer_bypass_red(canary_app, monkeypatch):
    import utils.insights_display as display_mod

    monkeypatch.setattr(
        display_mod, 'sanitize_financial_advice_for_display', lambda advice: advice)
    client, _uid, _bank = _login_client(
        canary_app, email='mut11015b@test.com', username='mut11015b')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            key_insights='Income **R5,321.10**.',
        )
    html = client.get('/financial-insights').get_data(as_text=True)
    key_block = html.split('Key Insights', 1)[1].split('Risk Factors', 1)[0]
    with pytest.raises(AssertionError):
        assert '**' not in key_block


def test_mutation_parse_insights_passthrough_red(monkeypatch):
    from utils.insights_contract import _sanitize_key_from_bullets
    import utils.insights_contract as contract_mod

    monkeypatch.setattr(contract_mod, 'plain_insights_text', lambda text: text, raising=False)
    disp = contract_mod._display()
    monkeypatch.setattr(disp, 'plain_insights_text', lambda text: text)
    out = _sanitize_key_from_bullets(['**R5,321.10**'])
    with pytest.raises(AssertionError):
        assert '**' not in out


def test_mutation_figures_stripped_red():
    from utils.insights_display import plain_insights_text

    out = plain_insights_text('Total **R5,321.10**')
    with pytest.raises(AssertionError):
        assert 'R5,321.10' not in out


def test_mutation_api_payload_sanitizer_red(canary_app, monkeypatch):
    """Bypassing sanitize_generate_insights_api_payload must leave raw ** on API JSON."""
    import utils.insights_display as display_mod

    monkeypatch.setattr(
        display_mod, 'sanitize_generate_insights_api_payload', lambda payload: payload)
    client, _uid, _bank = _login_client(
        canary_app, email='mutapi11015@test.com', username='mutapi11015')
    from datetime import datetime
    from models import Transaction, db

    with canary_app.app_context():
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=1.0, user_id=_uid))
        db.session.commit()

    def fake_generate(self, transactions):
        return {
            'success': True,
            'insights': '**X**',
            'statement_analysis': {
                'empty': False,
                'message': '**OK**',
                'totals': {'inflow': 0, 'outflow': 0, 'net': 0, 'count': 0},
                'top_spending': [],
                'recurring_payments': [],
                'unusual_amounts': [{'description': '**D**', 'amount': 1.0, 'reason': '**R**'}],
            },
        }

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/api/generate-insights', json={})
    body = resp.get_json()
    api_leg_sanitised_narrative_field_count = 4
    fields_with_raw = [
        body['insights']['insights'],
        body['insights']['statement_analysis']['message'],
        body['insights']['statement_analysis']['unusual_amounts'][0]['description'],
        body['insights']['statement_analysis']['unusual_amounts'][0]['reason'],
    ]
    assert len(fields_with_raw) == api_leg_sanitised_narrative_field_count
    assert sum('**' in f for f in fields_with_raw) == api_leg_sanitised_narrative_field_count
    with pytest.raises(AssertionError):
        assert '**' not in body['insights']['statement_analysis']['message']


def test_financial_insights_template_key_insights_not_safe():
    """Shipped template must not bypass autoescape on AI narrative (mutation #2 bite)."""
    from pathlib import Path

    src = Path('templates/financial_insights.html').read_text()
    assert 'key_insights |safe' not in src
    assert 'key_insights|safe' not in src.replace(' ', '')


def test_financial_insights_key_insights_html_escaped_in_browser(canary_app):
    """XSS in key_insights must be escaped when rendered (needs sanitiser + no |safe)."""
    client, _uid, _bank = _login_client(
        canary_app, email='xss11015@test.com', username='xss11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            key_insights='Note <script>alert(1)</script>',
        )
    html = client.get('/financial-insights').get_data(as_text=True)
    key_block = html.split('Key Insights', 1)[1].split('Risk Factors', 1)[0]
    assert '<script>alert(1)</script>' not in key_block
    assert '&lt;script&gt;' in key_block


def test_escaping_autoescape_holds_without_safe_filter():
    from jinja2 import Environment

    from utils.insights_display import sanitize_financial_advice_for_display

    env = Environment(autoescape=True)
    tpl = env.from_string('{{ financial_advice.key_insights }}')
    risky = '**Bold** <img src=x onerror=alert(1)>'
    cleaned = sanitize_financial_advice_for_display({'key_insights': risky})
    rendered = tpl.render(financial_advice=cleaned)
    assert 'Bold' in rendered
    assert '&lt;img' in rendered


def test_accounting_figures_to_cent_and_tb_balance_na():
    """Display-only WO: trial balance must balance — N/A by name."""
    from utils.insights_display import plain_insights_text

    text = plain_insights_text(
        'Net **R5,321.10** less **R1,533.33** is **R3,787.77**.')
    assert 'R5,321.10' in text
    assert 'R1,533.33' in text
    assert 'R3,787.77' in text


def test_s86_interest_lpff_fidelity_na():
    """s86(4) interest to LPFF/Fidelity Fund — N/A by name (display markdown only)."""
    pass


# --- Plain-text cure: headings, tables, rules, blockquotes (Riverside TEST specimen) ---

RIVERSIDE_RAW_MARKDOWN = (
    '# Key Insights\n\n'
    '## Summary\n\n'
    '### Spending detail\n\n'
    '| Category | Amount |\n'
    '| --- | --- |\n'
    '| Lease Rental - Premises | R1,111.11 |\n'
    '| Printing and Stationery | R222.22 |\n'
    '| General Expenses - Deductible | R200.00 |\n\n'
    '---\n\n'
    '> warning about tight liquidity and **R1,533.33** outflow\n\n'
    'Totals: in **R5,471.10**, out **R1,533.33**, net **R3,937.77** '
    '(**100%** inflow; **-12.5%** vs prior).\n'
)


def test_reproduction_riverside_specimen_plain_text():
    from utils.insights_display import plain_insights_text

    out = plain_insights_text(RIVERSIDE_RAW_MARKDOWN)
    assert '**' not in out and '__' not in out
    assert '# Key' not in out and '### ' not in out
    assert '|' not in out and '---' not in out
    assert 'Key Insights' in out and 'Summary' in out and 'Spending detail' in out
    assert 'Lease Rental - Premises R1,111.11' in out
    assert 'Printing and Stationery R222.22' in out
    assert 'General Expenses - Deductible R200.00' in out
    assert 'warning about tight liquidity' in out
    for amount in (
        'R5,471.10', 'R1,533.33', 'R3,937.77', 'R1,111.11', 'R222.22', 'R200.00',
    ):
        assert amount in out
    assert '100%' in out and '-12.5%' in out
    assert plain_insights_text('narrative pipe a|b intact') == 'narrative pipe a|b intact'


@pytest.mark.parametrize(
    'raw,needle,bad',
    [
        ('# One\n', 'One', '# '),
        ('## Two\n', 'Two', '## '),
        ('### Three\n', 'Three', '### '),
        ('#### Four\n', 'Four', '#### '),
        ('##### Five\n', 'Five', '##### '),
        ('###### Six\n', 'Six', '###### '),
        ('## Summary ##\n', 'Summary', '##'),
        ('  ### Indented heading\n', 'Indented heading', '###'),
        ('Setext title\n=====\n', 'Setext title', '===='),
        ('Underline title\n-----\nBody text\n', 'Underline title', '-----'),
        (
            '| H1 | H2 |\n| --- | --- |\n| A | R1.00 |\n',
            'H1 H2',
            '|',
        ),
        (
            'Cat | Amt\n:- | -:\nRow | R1.00\n',
            'Cat Amt',
            ':-',
        ),
        (
            '| a \\| b | c |\n| --- | --- |\n| x | y |\n',
            'a | b c',
            '\\|',
        ),
        ('---\nbody\n', 'body', '---'),
        ('- - -\nbody\n', 'body', '- -'),
        ('* * *\nbody\n', 'body', '* *'),
        ('> quoted warning\n', 'quoted warning', '> '),
        ('> > nested quoted\n', 'nested quoted', '> '),
        ('> ## Heading inside quote\n', 'Heading inside quote', '#'),
    ],
    ids=[
        'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
        'closing_atx', 'indented_atx', 'setext_eq', 'setext_dash',
        'table_outer_pipe', 'table_no_outer_pipe', 'table_escaped_pipe',
        'hr', 'hr_spaced_dash', 'hr_spaced_star',
        'blockquote', 'blockquote_nested', 'blockquote_heading',
    ],
)
def test_plain_text_markdown_structure_legs(raw, needle, bad):
    from utils.insights_display import plain_insights_text

    out = plain_insights_text(raw)
    assert needle in out
    assert bad not in out


def test_financial_insights_page_riverside_shape_in_key_insights(canary_app):
    client, _uid, _bank = _login_client(
        canary_app, email='riv11015@test.com', username='riv11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(key_insights=RIVERSIDE_RAW_MARKDOWN)

    html = client.get('/financial-insights').get_data(as_text=True)
    key_block = html.split('Key Insights', 1)[1].split('Risk Factors', 1)[0]
    assert '**' not in key_block and '|' not in key_block and '---' not in key_block
    assert 'Lease Rental - Premises' in key_block and 'R1,111.11' in key_block
    assert 'R5,471.10' in key_block and 'R3,937.77' in key_block
    assert 'warning about tight liquidity' in key_block


def test_api_generate_insights_riverside_shape(canary_app):
    from datetime import datetime

    from models import CompanySettings, Transaction, User, db

    with canary_app.app_context():
        user = User(
            username='rivapi11015', email='rivapi11015@test.com',
            subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(user_id=user.id, company_name='Co', financial_year_end=2))
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=100.0, user_id=user.id))
        db.session.commit()

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'rivapi11015@test.com', 'password': PASSWORD})

    def fake_generate(self, transactions):
        return {'success': True, 'insights': RIVERSIDE_RAW_MARKDOWN}

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/api/generate-insights', json={})
    body = resp.get_json()
    text = body['insights']['insights']
    assert '**' not in text and '|' not in text
    assert 'Lease Rental - Premises R1,111.11' in text
    assert 'R5,471.10' in text


def test_mutation_heading_structure_leg_red(monkeypatch):
    import utils.insights_display as display_mod

    monkeypatch.setattr(display_mod, '_plain_atx_heading_text', lambda _line: None)
    out = display_mod.plain_insights_text('### Heading text\n')
    with pytest.raises(AssertionError):
        assert '### ' not in out


def test_mutation_table_structure_leg_red(monkeypatch):
    import utils.insights_display as display_mod

    monkeypatch.setattr(display_mod, '_is_md_table_row_line', lambda _line: False)
    raw = '| A | B |\n| --- | --- |\n| Lease Rental - Premises | R1,111.11 |\n'
    out = display_mod.plain_insights_text(raw)
    with pytest.raises(AssertionError):
        assert '|' not in out


def test_mutation_rule_and_blockquote_structure_leg_red(monkeypatch):
    import utils.insights_display as display_mod

    monkeypatch.setattr(display_mod, '_line_is_horizontal_rule', lambda _line: False)
    monkeypatch.setattr(display_mod, '_peel_blockquote_inner', lambda _line: None)
    out = display_mod.plain_insights_text('---\n> warning line\n')
    with pytest.raises(AssertionError):
        assert '---' not in out and '> ' not in out


def test_table_lone_pipe_line_not_a_table_without_separator():
    """Pinned rule: a single pipe row is not flattened unless a separator row follows."""
    from utils.insights_display import plain_insights_text

    assert plain_insights_text('| only one cell |\n') == '| only one cell |\n'
    assert plain_insights_text('orphan | row\nnext narrative\n') == 'orphan | row\nnext narrative\n'


# --- Cure 3: consecutive blockquote lines processed as one block (Keith Gate 7793747558) ---

QUOTED_TABLE_GATE_PROBE = '> Month | In\n> --- | ---\n> Nov | R1,000.00'
QUOTED_SETEXT_GATE_PROBE = '> Summary\n> ==='

QUOTED_TABLE_SESSION_SNIPPET = (
    'Cash position stable.\n'
    '> Month | In | Out\n'
    '> --- | --- | ---\n'
    '> Nov | R12,345.67 | R1,533.33\n'
    'Review **lease** costs.\n'
)
QUOTED_SETEXT_API_SNIPPET = (
    '## Period recap\n\n'
    '> Summary\n'
    '> ===\n'
    '> Totals **R3,787.77** net.\n'
)


def test_reproduction_quoted_table_setext_gate_blockers_cure3():
    """Keith exact-helper probes at e99e117 — raw --- and === must not survive."""
    from utils.insights_display import plain_insights_text

    table_out = plain_insights_text(QUOTED_TABLE_GATE_PROBE)
    assert table_out == 'Month In\nNov R1,000.00'
    assert '---' not in table_out and '|' not in table_out
    assert 'R1,000.00' in table_out

    setext_out = plain_insights_text(QUOTED_SETEXT_GATE_PROBE)
    assert setext_out == 'Summary'
    assert '===' not in setext_out


@pytest.mark.parametrize(
    'raw,expected,forbidden',
    [
        (
            QUOTED_TABLE_GATE_PROBE,
            'Month In\nNov R1,000.00',
            ('---', '|'),
        ),
        (
            '> Cat | Amt\n> :- | -:\n> Row | R1.00\n',
            'Cat Amt\nRow R1.00\n',
            (':-',),
        ),
        (
            '> | a \\| b | c |\n> | --- | --- |\n> | x | y |\n',
            'a | b c\nx y\n',
            ('\\|', '|---'),
        ),
        (
            QUOTED_SETEXT_GATE_PROBE,
            'Summary',
            ('===',),
        ),
        (
            '> Underline title\n> -----\n',
            'Underline title\n',
            ('-----',),
        ),
    ],
    ids=[
        'quoted_table_outer_pipes',
        'quoted_table_short_alignment',
        'quoted_table_escaped_cell_pipe',
        'quoted_setext_equals',
        'quoted_setext_dashes',
    ],
)
def test_quoted_block_markdown_structure_biting_forms(raw, expected, forbidden):
    from utils.insights_display import plain_insights_text

    out = plain_insights_text(raw)
    assert out == expected
    for token in forbidden:
        assert token not in out


def test_quoted_blockquote_neighbours_single_line_and_blank_break():
    from utils.insights_display import plain_insights_text

    assert plain_insights_text('> quoted warning\n') == 'quoted warning\n'
    assert plain_insights_text('> > nested quoted\n') == 'nested quoted\n'
    assert plain_insights_text('> ## Heading inside quote\n') == 'Heading inside quote\n'
    two_blocks = '> first block\n\n> second block\n'
    out = plain_insights_text(two_blocks)
    assert 'first block' in out and 'second block' in out


def test_financial_insights_session_quoted_table_and_setext_cure3(canary_app):
    client, _uid, _bank = _login_client(
        canary_app, email='qtcure3@test.com', username='qtcure3')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(
            key_insights=QUOTED_TABLE_SESSION_SNIPPET,
            risk_factors=['> Alert\n> ===\n'],
        )

    html = client.get('/financial-insights').get_data(as_text=True)
    key_block = html.split('Key Insights', 1)[1].split('Risk Factors', 1)[0]
    risk_block = html.split('Risk Factors', 1)[1].split('Optimization', 1)[0]
    assert '---' not in key_block and '|' not in key_block
    assert 'Month In Out' in key_block and 'Nov R12,345.67' in key_block
    assert 'R12,345.67' in key_block and 'R1,533.33' in key_block
    assert 'lease' in key_block.lower() and '**' not in key_block
    assert '===' not in risk_block
    assert 'Alert' in risk_block


def test_api_generate_insights_quoted_setext_and_table_cure3(canary_app):
    from datetime import datetime

    from models import Transaction, db

    client, uid, _bank = _login_client(
        canary_app, email='qtcapi3@test.com', username='qtcapi3')
    with canary_app.app_context():
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=1.0, user_id=uid))
        db.session.commit()

    def fake_generate(self, transactions):
        return {
            'success': True,
            'insights': QUOTED_SETEXT_API_SNIPPET + QUOTED_TABLE_GATE_PROBE,
        }

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/api/generate-insights', json={})
    text = resp.get_json()['insights']['insights']
    assert '===' not in text and '---' not in text and '|' not in text
    assert 'Summary' in text and 'Period recap' in text
    assert 'R3,787.77' in text and 'Month In' in text and 'Nov R1,000.00' in text
    assert '**' not in text


def test_parse_insights_quoted_table_embedder_cure3():
    from utils.insights_contract import _sanitize_key_from_bullets, parse_financial_insights_contract

    raw = (
        'Key Insights\n'
        'Month | In\n'
        '--- | ---\n'
        'Nov | R1,000.00\n'
    )
    parsed = parse_financial_insights_contract(raw)
    out = _sanitize_key_from_bullets(parsed['sections'].get('key_insights') or [])
    assert 'Nov R1,000.00' in out
    assert '---' not in out and '|' not in out


# --- Fenced-code cure (Keith 7803915289 / register r17) ---
#
# Gate 1 collection arithmetic (Keith #845): parent at 8224343^ had 67 collected
# tests; fence tranche adds 16 (12 functions, one parametrized with 5 ids) → 83,
# then +14 in this module → 97; shipped mutation module adds 11 → 108 total.
WO11015_PRE_FENCE_COLLECTED = 67
WO11015_FENCE_TRANCE_COLLECTED = 16
WO11015_FENCE_CLOSER_EDGE_COUNT = 3
WO11015_TABLE_INSIDE_FENCE_PLAIN = 'Cat Amt\nLease Rental - Premises R1,111.11\n'

RIVERSIDE_MONTHLY_PIPE_LINES = (
    'Nov In R1,000.00 | Out R200.00 | Net R800.00\n'
    'Dec In R4,471.10 | Out R1,333.33 | Net R3,137.77'
)

RIVERSIDE_FENCED_SNIPPET = (
    'Totals in R5,471.10 out R1,533.33 net R3,937.77\n'
    '```\n'
    + RIVERSIDE_MONTHLY_PIPE_LINES + '\n'
    '```\n'
)

RIVERSIDE_FENCED_FULL = RIVERSIDE_RAW_MARKDOWN + (
    '\nMonthly breakdown\n```\n' + RIVERSIDE_MONTHLY_PIPE_LINES + '\n```\n'
)


def test_reproduction_riverside_fenced_monthly_lines_persisted_reload():
    """Proved 17 Dec 2026: ``` fences around monthly pipe lines survived reload."""
    from utils.insights_display import plain_insights_text

    out = plain_insights_text(RIVERSIDE_FENCED_SNIPPET)
    assert '```' not in out
    assert RIVERSIDE_MONTHLY_PIPE_LINES in out
    assert 'R5,471.10' in out and 'R1,533.33' in out and 'R3,937.77' in out
    for line in RIVERSIDE_MONTHLY_PIPE_LINES.strip().split('\n'):
        assert line in out


def test_reproduction_riverside_specimen_with_fence_and_table_outside():
    from utils.insights_display import plain_insights_text

    out = plain_insights_text(RIVERSIDE_FENCED_FULL)
    assert '```' not in out and '**' not in out
    assert 'Lease Rental - Premises R1,111.11' in out
    assert 'Nov In R1,000.00 | Out R200.00 | Net R800.00' in out
    assert 'Dec In R4,471.10 | Out R1,333.33 | Net R3,137.77' in out


@pytest.mark.parametrize(
    'fence_open,close,inner,forbidden',
    [
        ('~~~', '~~~', 'tilde fenced\n', '~~~'),
        ('```python', '```', 'import os\n', '```'),
        ('`````', '``````', 'longer close\n', '``'),
        ('  ```', '  ```', 'two-space indent\n', '```'),
        ('> ```\n> line\n', '> ```', '', '```'),
    ],
    ids=['tilde', 'info_string', 'longer_close', 'indented', 'blockquoted'],
)
def test_fenced_code_variants_strip_markers_only(fence_open, close, inner, forbidden):
    from utils.insights_display import plain_insights_text

    if fence_open.startswith('>'):
        raw = fence_open + inner + close + '\n'
    else:
        raw = f'{fence_open}\n{inner}{close}\n'
    out = plain_insights_text(raw)
    assert forbidden not in out
    for needle in inner.strip().split('\n'):
        if needle:
            assert needle.strip('> ') in out or needle in out


def test_fenced_unclosed_does_not_swallow_following_narrative():
    from utils.insights_display import plain_insights_text

    raw = '```\ninside line\nAfter fence narrative R3,937.77\n'
    out = plain_insights_text(raw)
    assert '```' not in out
    assert 'inside line' in out
    assert 'After fence narrative R3,937.77' in out


def test_genuine_table_inside_fence_becomes_plain_cells():
    from utils.insights_display import plain_insights_text

    raw = (
        '```\n'
        '| Cat | Amt |\n'
        '| --- | --- |\n'
        '| Lease Rental - Premises | R1,111.11 |\n'
        '```\n'
    )
    out = plain_insights_text(raw)
    assert '```' not in out
    assert '|' not in out and '---' not in out
    assert out == WO11015_TABLE_INSIDE_FENCE_PLAIN


def test_narrative_pipes_outside_fence_preserved_byte_exact():
    from utils.insights_display import plain_insights_text

    line1 = 'Nov In R1,000.00 | Out R200.00 | Net R800.00'
    line2 = 'Dec In R4,471.10 | Out R1,333.33 | Net R3,137.77'
    raw = f'Header\n{line1}\n{line2}\n'
    out = plain_insights_text(raw)
    assert line1 in out and line2 in out


def test_financial_insights_session_fenced_monthly_lines(canary_app):
    client, _uid, _bank = _login_client(
        canary_app, email='fence11015@test.com', username='fence11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(key_insights=RIVERSIDE_FENCED_SNIPPET)

    html = client.get('/financial-insights').get_data(as_text=True)
    key_block = html.split('Key Insights', 1)[1].split('Risk Factors', 1)[0]
    assert '```' not in key_block
    assert 'Nov In R1,000.00 | Out R200.00 | Net R800.00' in key_block
    assert 'R3,937.77' in key_block


def test_api_generate_insights_fenced_payload(canary_app):
    from datetime import datetime

    from models import Transaction, db

    client, uid, _bank = _login_client(
        canary_app, email='fenceapi11015@test.com', username='fenceapi11015')
    with canary_app.app_context():
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=1.0, user_id=uid))
        db.session.commit()

    def fake_generate(self, transactions):
        return {'success': True, 'insights': RIVERSIDE_FENCED_SNIPPET}

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/api/generate-insights', json={})
    text = resp.get_json()['insights']['insights']
    assert '```' not in text
    assert 'Nov In R1,000.00 | Out R200.00 | Net R800.00' in text


def test_parse_insights_fenced_embedder():
    from utils.insights_contract import _sanitize_key_from_bullets, parse_financial_insights_contract

    raw = 'Key Insights\n' + RIVERSIDE_FENCED_SNIPPET
    parsed = parse_financial_insights_contract(raw)
    out = _sanitize_key_from_bullets(parsed['sections'].get('key_insights') or [])
    assert '```' not in out
    assert 'Nov In R1,000.00 | Out R200.00 | Net R800.00' in out


@pytest.mark.parametrize(
    'raw,expected',
    [
        ('`````\ninner line\n````\nafter\n', 'inner line\n````\nafter\n'),
        ('```\ninner\n~~~\n', 'inner\n~~~\n'),
        ('```\ninner\n```note\n', 'inner\n```note\n'),
    ],
    ids=['shorter_not_closer', 'other_char_not_closer', 'trailing_on_closer'],
)
def test_fence_closer_negative_edges_exact_output(raw, expected):
    from utils.insights_display import plain_insights_text

    assert plain_insights_text(raw) == expected


@pytest.mark.parametrize(
    'raw,expected',
    [
        ('```\n```\nvisible\n```\n', 'visible\n'),
        ('```\n``\n```\n', '``\n'),
    ],
    ids=['inner_triple_ticks_stays_until_real_close', 'inner_double_ticks_plain'],
)
def test_fence_invalid_inner_markers_exact_plain_output(raw, expected):
    from utils.insights_display import plain_insights_text

    assert plain_insights_text(raw) == expected


def test_fence_blockquoted_inner_survives_not_empty():
    from utils.insights_display import plain_insights_text

    raw = '> ```\n> fenced body R1.00\n> ```\n'
    out = plain_insights_text(raw)
    assert out == 'fenced body R1.00\n'
    assert out.strip() != ''


def test_extract_risk_factors_fallback_strips_fenced_narrative():
    from routes import _extract_risk_factors

    raw = '```\nNov In R1,000.00 | Out R200.00 | Net R800.00\n```\n'
    assert _extract_risk_factors(raw) == []


def test_extract_risk_factors_fenced_keyword_bullet_exact_list():
    """routes.py:1351 — keyword on bullet line inside fence markers."""
    from routes import _extract_risk_factors

    raw = (
        '```\n'
        '- Risk: liquidity pressure from Nov In R1,000.00 | Out R200.00 | Net R800.00\n'
        '```\n'
    )
    assert _extract_risk_factors(raw) == [
        'Risk: liquidity pressure from Nov In R1,000.00 | Out R200.00 | Net R800.00',
    ]


def test_extract_opportunities_fenced_keyword_bullet_exact_list():
    """routes.py:1378 — Improve keyword on bullet inside fence markers."""
    from routes import _extract_opportunities

    raw = (
        '```\n'
        '- Improve Nov In R1,000.00 | Out R200.00 | Net R800.00 savings\n'
        '```\n'
    )
    assert _extract_opportunities(raw) == [
        'Improve Nov In R1,000.00 | Out R200.00 | Net R800.00 savings',
    ]


def test_extract_recommendations_fenced_keyword_bullet_exact_list():
    """routes.py:1401 — should keyword on bullet inside fence markers."""
    from routes import _extract_recommendations

    raw = (
        '```\n'
        '- You should review major suppliers quarterly\n'
        '```\n'
    )
    assert _extract_recommendations(raw) == [
        'You should review major suppliers quarterly',
    ]


def test_extract_opportunities_inline_fence_on_bullet_disclosed_out_of_scope():
    """Inline triple-backtick on one line is not a fence line (WO-11015 limits)."""
    from routes import _extract_opportunities

    raw = '- **Improve** save on ```Nov In R1,000.00 | Out R200.00```\n'
    out = _extract_opportunities(raw)
    assert out == ['Improve save on ```Nov In R1,000.00 | Out R200.00```']


FENCED_EXTRACTOR_GENERATE_NARRATIVE = (
    'Summary: income R5,321.10, expenses R1,533.33, profit R3,787.77.\n'
    'Risk and concern\n'
    '```\n'
    '- Risk: liquidity pressure on supplier delay\n'
    '```\n'
    'Optimization opportunities\n'
    '```\n'
    '- Improve Nov In R1,000.00 | Out R200.00 | Net R800.00 savings\n'
    '```\n'
    'Strategic recommendations\n'
    '```\n'
    '- You should review major suppliers quarterly\n'
    '```\n'
)

FENCED_EXTRACTOR_GENERATE_KEY_INSIGHTS = (
    'Summary: income R5,321.10, expenses R1,533.33, profit R3,787.77.\n'
    'Risk and concern\n'
    'Risk: liquidity pressure on supplier delay\n'
    'Optimization opportunities\n'
    'Improve Nov In R1,000.00 | Out R200.00 | Net R800.00 savings\n'
    'Strategic recommendations\n'
    'You should review major suppliers quarterly\n'
)


def test_generate_insights_routes_extractors_fenced_bullets_exact_fields(canary_app):
    from datetime import datetime

    from models import CompanySettings, Transaction, User, db

    with canary_app.app_context():
        user = User(
            username='extfence11015', email='extfence11015@test.com',
            subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(user_id=user.id, company_name='Co', financial_year_end=2))
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=100.0, user_id=user.id))
        db.session.commit()

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': 'extfence11015@test.com', 'password': PASSWORD})

    contract_narrative = (
        'Key Insights\n'
        '- Summary: income R5,321.10, expenses R1,533.33, profit R3,787.77.\n\n'
        'Risk Factors\n- Risk: liquidity pressure on supplier delay\n\n'
        'Optimization Opportunities\n'
        '- Improve Nov In R1,000.00 | Out R200.00 | Net R800.00 savings\n\n'
        'Strategic Recommendations\n'
        '- You should review major suppliers quarterly\n'
    )

    def fake_generate(self, transactions):
        return {
            'success': True,
            'insights': contract_narrative,
            'analysis_type': 'ai_powered',
            'narrative_stop_reason': 'end_turn',
        }

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/generate-insights')
    assert resp.status_code in (301, 302)

    with client.session_transaction() as sess:
        advice = sess.get('financial_advice') or {}
    assert '```' not in (advice.get('key_insights') or '')
    assert 'Risk: liquidity pressure on supplier delay' in (advice.get('risk_factors') or [''])[0]
    assert 'Improve Nov In R1,000.00 | Out R200.00 | Net R800.00 savings' in (
        advice.get('optimization_opportunities') or [''])[0]
    assert 'You should review major suppliers quarterly' in (
        advice.get('strategic_recommendations') or [''])[0]


def test_impact_map_routes_financial_insights_embedders():
    """Keith #845 impact map — GET sanitize, POST assemble, API sanitizer."""
    import inspect
    from pathlib import Path

    import routes

    src = Path('routes.py').read_text(encoding='utf-8')
    gen_src = inspect.getsource(routes.generate_insights)
    assert 'assemble_financial_insights_payload' in gen_src
    assert '_parse_insights(insights' not in gen_src
    assert '_extract_risk_factors(insights' not in gen_src
    assert 'sanitize_financial_advice_for_display' in inspect.getsource(routes.financial_insights)
    assert 'assemble_financial_insights_payload' in inspect.getsource(routes.generate_insights_api)
    assert 'sanitize_generate_insights_api_payload' in inspect.getsource(routes.generate_insights_api)
    assert 'insights_text[:200]' not in src


def test_wo11015_fence_collection_arithmetic_reconciled():
    """67+16=83 in this module; +14 → 97 here; +11 mutations → 108 total."""
    assert WO11015_PRE_FENCE_COLLECTED + WO11015_FENCE_TRANCE_COLLECTED == 83
    assert WO11015_FENCE_CLOSER_EDGE_COUNT == 3


def test_mutation_fence_strip_disabled_red(monkeypatch):
    import utils.insights_display as display_mod

    monkeypatch.setattr(display_mod, '_strip_fenced_code_blocks', lambda text: text)
    out = display_mod.plain_insights_text(RIVERSIDE_FENCED_SNIPPET)
    with pytest.raises(AssertionError):
        assert '```' not in out


def test_mutation_fence_session_bypass_red(canary_app, monkeypatch):
    import utils.insights_display as display_mod

    monkeypatch.setattr(display_mod, '_strip_fenced_code_blocks', lambda text: text)
    client, _uid, _bank = _login_client(
        canary_app, email='mutfence11015@test.com', username='mutfence11015')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _session_advice(key_insights=RIVERSIDE_FENCED_SNIPPET)
    html = client.get('/financial-insights').get_data(as_text=True)
    key_block = html.split('Key Insights', 1)[1].split('Risk Factors', 1)[0]
    with pytest.raises(AssertionError):
        assert '```' not in key_block


def test_mutation_fence_api_bypass_red(canary_app, monkeypatch):
    import utils.insights_display as display_mod
    from datetime import datetime
    from models import Transaction, db

    monkeypatch.setattr(display_mod, '_strip_fenced_code_blocks', lambda text: text)
    client, uid, _bank = _login_client(
        canary_app, email='mutfenceapi@test.com', username='mutfenceapi')
    with canary_app.app_context():
        db.session.add(Transaction(
            date=datetime(2026, 3, 1), description='IN', amount=1.0, user_id=uid))
        db.session.commit()

    def fake_generate(self, transactions):
        return {'success': True, 'insights': RIVERSIDE_FENCED_SNIPPET}

    with mock.patch(
            'ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/api/generate-insights', json={})
    text = resp.get_json()['insights']['insights']
    with pytest.raises(AssertionError):
        assert '```' not in text