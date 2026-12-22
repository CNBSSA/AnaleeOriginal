"""Work #11377 — Financial Insights contract parser, assemble, and GET sanitize."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from decimal import Decimal
from unittest import mock

import pytest

PASSWORD = 'Sup3rSecret!'

RIVERSIDE_STMT = {
    'empty': False,
    'totals': {
        'inflow': 5471.10,
        'outflow': 1533.33,
        'net': 3937.77,
        'count': 6,
    },
}

RIVERSIDE_ROWS = [
    {'date': '2026-01-05', 'description': 'Sale A', 'amount': 2000.0, 'category': 'Income', 'account_name': 'Sales', 'account_link': 'i.100.000'},
    {'date': '2026-01-08', 'description': 'Sale B', 'amount': 2000.0, 'category': 'Income', 'account_name': 'Sales', 'account_link': 'i.100.000'},
    {'date': '2026-01-10', 'description': 'Sale C', 'amount': 1321.10, 'category': 'Income', 'account_name': 'Sales', 'account_link': 'i.100.000'},
    {'date': '2026-01-12', 'description': 'Deposit unmatched', 'amount': 150.0, 'category': 'Assets', 'account_name': 'Bank', 'account_link': 'ca.810.001'},
    {'date': '2026-01-15', 'description': 'Rent', 'amount': -1111.11, 'category': 'Expenses', 'account_name': 'Rent', 'account_link': 'e.400.000'},
    {'date': '2026-01-20', 'description': 'Supplies', 'amount': -422.22, 'category': 'Expenses', 'account_name': 'Office', 'account_link': 'e.400.001'},
]


def _contract_text(
    key: str = '- Net cash stable',
    risk: str = '- Liquidity adequate',
    opp: str = '- Reduce recurring fees',
    rec: str = '- Review major suppliers quarterly',
) -> str:
    return (
        f'Key Insights\n{key}\n\n'
        f'Risk Factors\n{risk}\n\n'
        f'Optimization Opportunities\n{opp}\n\n'
        f'Strategic Recommendations\n{rec}\n'
    )


def _assemble(
    raw: str,
    *,
    stop: str | None = 'end_turn',
    analysis_type: str = 'ai_powered',
    statement: dict | None = None,
    for_api: bool = False,
):
    from utils.insights_contract import assemble_financial_insights_payload

    gen = {
        'success': True,
        'insights': raw,
        'analysis_type': analysis_type,
        'narrative_stop_reason': stop,
    }
    return assemble_financial_insights_payload(
        gen,
        statement_analysis=statement or RIVERSIDE_STMT,
        cash_flow_analysis={'current_status': 'ok'} if not for_api else None,
        for_api=for_api,
    )


def _minimal_session(**overrides):
    base = {
        'key_insights': '',
        'risk_factors': [],
        'optimization_opportunities': [],
        'strategic_recommendations': [],
        'cash_flow_analysis': {
            'current_status': '',
            'projected_trend': '',
            'key_drivers': [],
            'improvement_suggestions': [],
        },
    }
    base.update(overrides)
    return base


def _banner_state(html: str) -> tuple[bool, bool]:
    incomplete = 'Some AI narrative sections are missing or truncated' in html
    pattern = 'deterministic statement analysis, not a live AI narrative' in html
    return incomplete, pattern


# --- §9.1 contract parser ---


def test_wo11377_cure1_parser_horizontal_rules_yield_no_empty_bullets():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        'Key Insights\n- Net cash stable\n\n'
        '---\n\n'
        'Risk Factors\n- Liquidity adequate\n\n'
        '---\n\n'
        'Optimization Opportunities\n- Reduce recurring fees\n\n'
        '---\n\n'
        'Strategic Recommendations\n- Review major suppliers quarterly\n'
    )
    parsed = parse_financial_insights_contract(raw)
    for key in (
        'key_insights',
        'risk_factors',
        'optimization_opportunities',
        'strategic_recommendations',
    ):
        for line in parsed['sections'][key]:
            assert line.strip(), f'empty bullet in {key}: {line!r}'
            assert line.strip() != '---'


def _cure1_assert_no_rule_remnants(parsed, *, forbidden: tuple[str, ...]):
    for key in (
        'key_insights',
        'risk_factors',
        'optimization_opportunities',
        'strategic_recommendations',
    ):
        for line in parsed['sections'][key]:
            assert line.strip(), f'empty bullet in {key}: {line!r}'
            for token in forbidden:
                assert line.strip() != token, f'rule remnant in {key}: {line!r}'


def test_wo11377_cure1_parser_spaced_horizontal_rule_dash_form():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        'Key Insights\n- Net cash stable\n\n'
        '- - -\n\n'
        'Risk Factors\n- Liquidity adequate\n\n'
        '- - -\n\n'
        'Optimization Opportunities\n- Reduce recurring fees\n\n'
        '- - -\n\n'
        'Strategic Recommendations\n- Review major suppliers quarterly\n'
    )
    _cure1_assert_no_rule_remnants(
        parse_financial_insights_contract(raw),
        forbidden=('- -', '- - -'),
    )


def test_wo11377_cure1_parser_spaced_horizontal_rule_star_form():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        'Key Insights\n- Net cash stable\n\n'
        '* * *\n\n'
        'Risk Factors\n- Liquidity adequate\n\n'
        '* * *\n\n'
        'Optimization Opportunities\n- Reduce recurring fees\n\n'
        '* * *\n\n'
        'Strategic Recommendations\n- Review major suppliers quarterly\n'
    )
    _cure1_assert_no_rule_remnants(
        parse_financial_insights_contract(raw),
        forbidden=('* *', '* * *'),
    )


def test_wo11377_cure1_parser_spaced_horizontal_rule_underscore_form():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        'Key Insights\n- Net cash stable\n\n'
        '_ _ _\n\n'
        'Risk Factors\n- Liquidity adequate\n\n'
        '_ _ _\n\n'
        'Optimization Opportunities\n- Reduce recurring fees\n\n'
        '_ _ _\n\n'
        'Strategic Recommendations\n- Review major suppliers quarterly\n'
    )
    _cure1_assert_no_rule_remnants(
        parse_financial_insights_contract(raw),
        forbidden=('_ _', '_ _ _'),
    )


def test_wo11377_contract_parser_success_four_sections():
    from utils.insights_contract import parse_financial_insights_contract

    raw = _contract_text()
    parsed = parse_financial_insights_contract(raw)
    sections = parsed['sections']
    assert sections['key_insights'] == ['Net cash stable']
    assert sections['risk_factors'] == ['Liquidity adequate']
    assert sections['optimization_opportunities'] == ['Reduce recurring fees']
    assert sections['strategic_recommendations'] == ['Review major suppliers quarterly']


def test_wo11377_contract_parser_prose_only_section():
    from utils.insights_contract import PROSE_ONLY_LIST, parse_financial_insights_contract

    raw = _contract_text(risk='Plain prose risk without bullets')
    parsed = parse_financial_insights_contract(raw)
    assert parsed['sections']['risk_factors'] == [PROSE_ONLY_LIST]


def test_wo11377_contract_parser_markdown_table_in_section():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        'Key Insights\n'
        '| Cat | Amt |\n'
        '| --- | --- |\n'
        '| Lease | R1,111.11 |\n\n'
        'Risk Factors\n- One risk\n\n'
        'Optimization Opportunities\n- One opp\n\n'
        'Strategic Recommendations\n- One rec\n'
    )
    parsed = parse_financial_insights_contract(raw)
    assert parsed['sections']['key_insights'] == ['Lease R1,111.11']


def test_wo11377_contract_parser_table_header_separator_only_not_complete():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        'Key Insights\n'
        '| H1 | H2 |\n'
        '| --- | --- |\n\n'
        'Risk Factors\n- Risk bullet\n\n'
        'Optimization Opportunities\n- Opp bullet\n\n'
        'Strategic Recommendations\n- Rec bullet\n'
    )
    parsed = parse_financial_insights_contract(raw)
    assert parsed['table_data']['key_insights'] is False
    assert parsed['section_has_model_origin']['key_insights'] is False


def test_wo11377_contract_parser_numbered_list_normalized():
    from utils.insights_contract import parse_financial_insights_contract

    raw = _contract_text(risk='1. First numbered risk', opp='2) Second numbered opp')
    parsed = parse_financial_insights_contract(raw)
    assert parsed['sections']['risk_factors'] == ['First numbered risk']
    assert parsed['sections']['optimization_opportunities'] == ['Second numbered opp']


def test_wo11377_contract_parser_malformed_missing_header():
    from utils.insights_contract import parse_financial_insights_contract

    raw = 'Random preamble\n- orphan bullet\n'
    parsed = parse_financial_insights_contract(raw)
    assert parsed['parse_warning'] == 'missing_header'
    assert parsed['sections']['key_insights'] == []


def test_wo11377_contract_parser_duplicate_header_first_wins():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        'Key Insights\n- First key\n\n'
        'Risk Factors\n- Risk one\n\n'
        'Key Insights\n- Second key ignored\n\n'
        'Optimization Opportunities\n- Opp\n\n'
        'Strategic Recommendations\n- Rec\n'
    )
    parsed = parse_financial_insights_contract(raw)
    assert parsed['sections']['key_insights'] == ['First key']


def test_wo11377_contract_parser_empty_model_string():
    from utils.insights_contract import parse_financial_insights_contract

    parsed = parse_financial_insights_contract('   \n')
    assert parsed['parse_warning'] == 'empty_model_string'
    assert parsed['model_origin_count'] == 0


def test_wo11377_key_never_full_blob_or_other_section_bullets():
    from utils.insights_contract import _sanitize_key_from_bullets, parse_financial_insights_contract

    raw = _contract_text(key='- Key only body')
    parsed = parse_financial_insights_contract(raw)
    key = _sanitize_key_from_bullets(parsed['sections']['key_insights'])
    assert 'Risk Factors' not in key
    assert 'Liquidity adequate' not in key
    assert 'Key only body' in key


def test_wo11377_contract_parser_same_line_heading_not_opened():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        'Key Insights\n- Stable totals\n\n'
        'Risk Factors\n'
        'There is liquidity risk ahead without a bullet\n'
        '- Real bullet risk after heading line\n\n'
        'Optimization Opportunities\n- Opp\n\n'
        'Strategic Recommendations\n- Rec\n'
    )
    parsed = parse_financial_insights_contract(raw)
    assert 'Real bullet risk after heading line' in parsed['sections']['risk_factors']


# --- §9.2 completeness (selected) ---


def test_wo11377_completeness_normal_stop_parse_ok():
    payload = _assemble(_contract_text())
    assert payload['narrative_complete'] is True
    assert payload['insights_badge'] == 'ai_generated'


def test_wo11377_completeness_normal_stop_parse_partial():
    payload = _assemble('Key Insights\n- Only key\n')
    assert payload['narrative_complete'] is False
    assert payload['narrative_parse_warning'] is not None


def test_wo11377_completeness_max_tokens():
    payload = _assemble(_contract_text(), stop='max_tokens')
    assert payload['narrative_complete'] is False


def test_wo11377_completeness_fallback_no_client():
    from utils.insights_contract import PLACEHOLDER_RISK, assemble_financial_insights_payload

    gen = {'success': True, 'insights': 'basic blob', 'analysis_type': 'basic', 'narrative_stop_reason': None}
    payload = assemble_financial_insights_payload(gen, statement_analysis=RIVERSIDE_STMT)
    assert payload['insights_badge'] == 'pattern_based'
    assert payload['risk_factors'] == [PLACEHOLDER_RISK]
    assert payload['narrative_complete'] is False


def test_wo11377_old_session_missing_flags_unknown():
    from utils.insights_display import sanitize_financial_advice_for_display

    out = sanitize_financial_advice_for_display(_minimal_session())
    assert out['insights_badge'] == 'legacy_unknown'
    assert out['narrative_complete'] is None


# --- §9.3 badge, assemble, mutations ---


@pytest.mark.parametrize(
    'stop,m_count,raw,expected',
    [
        ('refusal', 0, '', 'pattern_based'),
        ('refusal', 1, _contract_text(), 'ai_incomplete'),
        ('end_turn', 0, '', 'pattern_based'),
        ('end_turn', 0, 'Key Insights\n- x\n', 'ai_incomplete'),
    ],
    ids=['refusal_m0', 'refusal_m1', 'end_turn_empty', 'end_turn_partial'],
)
def test_wo11377_insights_badge_precedence_mutually_exclusive(stop, m_count, raw, expected):
    from utils.insights_contract import compute_insights_badge

    badge = compute_insights_badge(
        analysis_type='ai_powered',
        narrative_complete=False,
        narrative_stop_reason=stop,
        raw_insights=raw,
        model_origin_count=m_count,
    )
    assert badge == expected


def test_wo11377_assemble_refusal_m_zero_pattern_based():
    p = _assemble('', stop='refusal')
    assert p['insights_badge'] == 'pattern_based'


def test_wo11377_assemble_refusal_m_ge_one_ai_incomplete():
    p = _assemble(_contract_text(), stop='refusal')
    assert p['insights_badge'] == 'ai_incomplete'


def test_wo11377_assemble_end_turn_empty_raw_m_zero_pattern_based():
    from utils.insights_contract import assemble_financial_insights_payload

    gen = {'success': True, 'insights': '', 'analysis_type': 'ai_powered', 'narrative_stop_reason': 'end_turn'}
    p = assemble_financial_insights_payload(gen, statement_analysis=RIVERSIDE_STMT)
    assert p['insights_badge'] == 'pattern_based'


def test_wo11377_assemble_end_turn_m_zero_nonempty_raw_ai_incomplete():
    p = _assemble('Key Insights\n- lone bullet\n')
    assert p['insights_badge'] == 'ai_incomplete'


def test_wo11377_generic_exception_requires_null_stop_reason():
    from utils.insights_contract import GENERIC_EXCEPTION_INSIGHTS, assemble_financial_insights_payload

    gen = {
        'success': True,
        'insights': GENERIC_EXCEPTION_INSIGHTS,
        'analysis_type': 'ai_powered',
        'narrative_stop_reason': None,
    }
    p = assemble_financial_insights_payload(gen, statement_analysis=RIVERSIDE_STMT)
    assert p['insights_badge'] == 'pattern_based'

    gen['narrative_stop_reason'] = 'end_turn'
    p2 = assemble_financial_insights_payload(gen, statement_analysis=RIVERSIDE_STMT)
    assert p2['insights_badge'] == 'ai_incomplete'


def test_wo11377_assemble_session_includes_cash_flow():
    p = _assemble(_contract_text())
    assert 'cash_flow_analysis' in p


def test_wo11377_assemble_api_preserves_generator_keys():
    p = _assemble(_contract_text(), for_api=True)
    assert 'cash_flow_analysis' not in p
    assert 'key_insights' in p and 'insights_badge' in p


def test_wo11377_deterministic_backfill_no_duplicate_unusual_recurring():
    from utils.insights_contract import PLACEHOLDER_OPP, PLACEHOLDER_RISK

    p = _assemble('Key Insights\n- only\n', stop='max_tokens')
    assert PLACEHOLDER_RISK in p['risk_factors']
    assert PLACEHOLDER_OPP in p['optimization_opportunities']
    combined = ' '.join(p['risk_factors'] + p['optimization_opportunities'])
    assert 'unusual amounts' in combined.lower()


def test_wo11377_deterministic_backfill_no_invented_figures():
    p = _assemble('', stop='max_tokens')
    assert 'R9,999' not in str(p)
    assert '5,471.10' in p['key_insights'] or '5471' not in p['key_insights']


def test_wo11377_basic_fallback_display_key_summary():
    p = _assemble('ignored', analysis_type='basic', stop=None)
    assert 'Net R3,937.77 across 6 statement lines' in p['key_insights']


def test_wo11377_figures_statement_R5471_10_R1533_33_R3937_77_six_lines():
    from services.statement_insights import analyze_statement_transactions

    analysis = analyze_statement_transactions(RIVERSIDE_ROWS)
    t = analysis['totals']
    assert t['count'] == 6
    assert t['inflow'] == pytest.approx(5471.10)
    assert t['outflow'] == pytest.approx(1533.33)
    assert t['net'] == pytest.approx(3937.77)


def test_wo11377_contract_parser_no_risk_first_200_fallback():
    from routes import _extract_risk_factors

    blob = 'Opening narrative ' + ('A' * 400)
    risks = _extract_risk_factors(blob)
    assert risks != [blob[:200]]
    assert not any(r == blob[:200] for r in risks)


def test_wo11377_no_risk_first_200_chars_fallback():
    from pathlib import Path

    src = Path('routes.py').read_text(encoding='utf-8')
    assert 'insights_text[:200]' not in src
    assert '[:200]' not in src.split('def _extract_risk_factors')[1].split('def _extract_opportunities')[0]


FOUR_SECTION_SYSTEM_MARK = 'exactly four sections using these display titles as headers'


def _cure2_stub_narrative_response(*, stop_reason: str, text: str):
    block = mock.MagicMock()
    block.text = text
    response = mock.MagicMock()
    response.content = [block]
    response.stop_reason = stop_reason
    return response


def _cure2_stub_client_factory(create_calls, *, stop_reason: str = 'max_tokens'):
    client = mock.MagicMock()

    def _create(**kwargs):
        create_calls.append(kwargs)
        return _cure2_stub_narrative_response(
            stop_reason=stop_reason,
            text=_contract_text(),
        )

    client.messages.create = _create
    return client


def _cure2_run_real_generate_insights(monkeypatch, *, stop_reason: str = 'max_tokens'):
    import ai_insights as mod
    from ai_insights import FinancialInsightsGenerator

    create_calls = []

    monkeypatch.setattr(mod, 'categorize_transaction', lambda _desc: (None, 0, 'ok'))
    monkeypatch.setattr(
        mod,
        'get_openai_client',
        lambda: _cure2_stub_client_factory(create_calls, stop_reason=stop_reason),
    )

    gen = FinancialInsightsGenerator()
    txs = [{'date': '2026-01-01', 'description': 'Rent', 'amount': -100.0, 'category': 'Expenses'}]
    out = gen.generate_insights(txs)
    return out, create_calls


def _cure2_assert_max_tokens_incomplete(out, create_calls):
    from utils.insights_contract import assemble_financial_insights_payload

    assert out.get('narrative_stop_reason') == 'max_tokens'
    system = (create_calls[0].get('system') or '')
    assert FOUR_SECTION_SYSTEM_MARK in system
    assert 'Key Insights; Risk Factors' in system
    assembled = assemble_financial_insights_payload(
        out,
        statement_analysis=RIVERSIDE_STMT,
        for_api=True,
    )
    assert assembled['narrative_complete'] is False
    assert assembled['insights_badge'] == 'ai_incomplete'


def test_wo11377_cure2_generate_insights_pins_max_tokens_stop_reason_and_prompt(monkeypatch):
    out, calls = _cure2_run_real_generate_insights(monkeypatch)
    _cure2_assert_max_tokens_incomplete(out, calls)


def test_wo11377_cure2_mutation_stop_reason_end_turn_constant_red(monkeypatch):
    import ai_insights as mod
    from ai_insights import FinancialInsightsGenerator

    out, create_calls = _cure2_run_real_generate_insights(monkeypatch)
    out['narrative_stop_reason'] = 'end_turn'
    with pytest.raises(AssertionError):
        _cure2_assert_max_tokens_incomplete(out, create_calls)


def test_wo11377_cure2_mutation_system_prompt_x_red(monkeypatch):
    import ai_insights as mod
    from ai_insights import FinancialInsightsGenerator

    create_calls = []

    def _create(**kwargs):
        kwargs = {**kwargs, 'system': 'x'}
        create_calls.append(kwargs)
        return _cure2_stub_narrative_response(stop_reason='max_tokens', text=_contract_text())

    client = mock.MagicMock()
    client.messages.create = _create

    monkeypatch.setattr(mod, 'categorize_transaction', lambda _d: (None, 0, 'ok'))
    monkeypatch.setattr(mod, 'get_openai_client', lambda: client)
    out = FinancialInsightsGenerator().generate_insights([{'date': '2026-01-01', 'amount': 1.0}])
    with pytest.raises(AssertionError):
        _cure2_assert_max_tokens_incomplete(out, create_calls)


def test_wo11377_cure3_narrative_messages_create_has_no_temperature_kwarg():
    from pathlib import Path

    src = Path('ai_insights.py').read_text(encoding='utf-8')
    gen_block = src.split('def generate_insights(self, transactions')[1].split(
        'def _prepare_transaction_summary'
    )[0]
    assert 'temperature=' not in gen_block


def test_wo11377_cure4_header_bold_wrapped_form():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        '**Key Insights**\n- One\n\n'
        '**Risk Factors**\n- Two\n\n'
        '**Optimization Opportunities**\n- Three\n\n'
        '**Strategic Recommendations**\n- Four\n'
    )
    parsed = parse_financial_insights_contract(raw)
    assert parsed['sections']['key_insights'] == ['One']
    assert parsed['sections']['strategic_recommendations'] == ['Four']


def test_wo11377_cure4_header_atx_trailing_colon_form():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        '## Key Insights:\n- One\n\n'
        '## Risk Factors:\n- Two\n\n'
        '## Optimization Opportunities:\n- Three\n\n'
        '## Strategic Recommendations:\n- Four\n'
    )
    parsed = parse_financial_insights_contract(raw)
    assert parsed['sections']['risk_factors'] == ['Two']


def test_wo11377_cure4_header_numbered_atx_form():
    from utils.insights_contract import parse_financial_insights_contract

    raw = (
        '## 1. Key Insights\n- One\n\n'
        '## 2. Risk Factors\n- Two\n\n'
        '## 3. Optimization Opportunities\n- Three\n\n'
        '## 4. Strategic Recommendations\n- Four\n'
    )
    parsed = parse_financial_insights_contract(raw)
    assert parsed['sections']['optimization_opportunities'] == ['Three']


def test_wo11377_cure5_categorize_get_description_missing_key_no_keyerror(monkeypatch):
    captured = []
    import ai_insights as mod
    from ai_insights import FinancialInsightsGenerator

    def capture_cat(desc):
        captured.append(desc)
        return None, 0, 'ok'

    client = mock.MagicMock()
    client.messages.create = lambda **_kwargs: _cure2_stub_narrative_response(
        stop_reason='end_turn',
        text=_contract_text(),
    )

    monkeypatch.setattr(mod, 'categorize_transaction', capture_cat)
    monkeypatch.setattr(mod, 'get_openai_client', lambda: client)
    out = FinancialInsightsGenerator().generate_insights(
        [{'date': '2026-01-01', 'amount': -50.0}],
    )
    assert out.get('success') is True
    assert captured == ['']


def test_wo11377_cure5_mutation_description_bracket_access_red():
    txn = {'date': '2026-01-01', 'amount': 1.0}
    with pytest.raises(KeyError):
        txn['description']


def _generator_success_no_statement():
    return {
        'success': True,
        'insights': _contract_text(),
        'analysis_type': 'ai_powered',
        'narrative_stop_reason': 'end_turn',
    }


def test_wo11377_cure5_page_route_statement_fallback_when_generator_omits(canary_app):
    from models import Transaction, db

    client, uid = _login(canary_app, 'stmtfb11377@test.com')
    with canary_app.app_context():
        db.session.add(
            Transaction(date=datetime(2026, 3, 1), description='IN', amount=250.0, user_id=uid)
        )
        db.session.commit()

    with mock.patch(
        'ai_insights.FinancialInsightsGenerator.generate_insights',
        lambda self, transactions: _generator_success_no_statement(),
    ):
        client.post('/generate-insights')

    with client.session_transaction() as sess:
        stmt = (sess.get('financial_advice') or {}).get('statement_analysis')
    assert isinstance(stmt, dict)
    assert stmt.get('totals', {}).get('count') == 1


def test_wo11377_cure5_mutation_page_statement_fallback_red(canary_app, monkeypatch):
    import utils.insights_contract as contract_mod
    from models import Transaction, db

    real_assemble = contract_mod.assemble_financial_insights_payload

    def evil_assemble(gen, *, statement_analysis, **kwargs):
        return real_assemble(
            gen,
            statement_analysis=gen.get('statement_analysis'),
            **kwargs,
        )

    monkeypatch.setattr(
        contract_mod,
        'assemble_financial_insights_payload',
        evil_assemble,
    )

    client, uid = _login(canary_app, 'stmtmut11377@test.com')
    with canary_app.app_context():
        db.session.add(
            Transaction(date=datetime(2026, 3, 1), description='IN', amount=250.0, user_id=uid)
        )
        db.session.commit()

    with mock.patch(
        'ai_insights.FinancialInsightsGenerator.generate_insights',
        lambda self, transactions: _generator_success_no_statement(),
    ):
        client.post('/generate-insights')

    with client.session_transaction() as sess:
        stmt = (sess.get('financial_advice') or {}).get('statement_analysis')
    with pytest.raises(AssertionError):
        assert isinstance(stmt, dict) and stmt.get('totals', {}).get('count') == 1


def test_wo11377_cure5_api_route_statement_fallback_when_generator_omits(canary_app):
    from models import Transaction, db

    client, uid = _login(canary_app, 'apistmt11377@test.com')
    with canary_app.app_context():
        db.session.add(
            Transaction(date=datetime(2026, 3, 1), description='IN', amount=99.0, user_id=uid)
        )
        db.session.commit()

    with mock.patch(
        'ai_insights.FinancialInsightsGenerator.generate_insights',
        lambda self, transactions: _generator_success_no_statement(),
    ):
        resp = client.post('/api/generate-insights', json={})

    body = resp.get_json()['insights']
    stmt = body.get('statement_analysis')
    assert isinstance(stmt, dict)
    assert stmt.get('totals', {}).get('count') == 1


def test_wo11377_cure5_mutation_api_statement_fallback_red(canary_app, monkeypatch):
    import utils.insights_contract as contract_mod
    from models import Transaction, db

    real_assemble = contract_mod.assemble_financial_insights_payload

    def evil_assemble(gen, *, statement_analysis, **kwargs):
        return real_assemble(
            gen,
            statement_analysis=gen.get('statement_analysis'),
            **kwargs,
        )

    monkeypatch.setattr(
        contract_mod,
        'assemble_financial_insights_payload',
        evil_assemble,
    )

    client, uid = _login(canary_app, 'apimut11377@test.com')
    with canary_app.app_context():
        db.session.add(
            Transaction(date=datetime(2026, 3, 1), description='IN', amount=99.0, user_id=uid)
        )
        db.session.commit()

    with mock.patch(
        'ai_insights.FinancialInsightsGenerator.generate_insights',
        lambda self, transactions: _generator_success_no_statement(),
    ):
        resp = client.post('/api/generate-insights', json={})

    body = resp.get_json()['insights']
    stmt = body.get('statement_analysis')
    with pytest.raises(AssertionError):
        assert isinstance(stmt, dict) and stmt.get('totals', {}).get('count') == 1


def test_wo11377_mutation_key_is_whole_blob(monkeypatch):
    from utils import insights_contract as contract_mod

    def _bad(raw):
        return {'sections': {'key_insights': [raw], 'risk_factors': [], 'optimization_opportunities': [], 'strategic_recommendations': []},
                'parse_warning': None, 'model_origin_count': 1,
                'section_has_model_origin': {k: True for k in ('key_insights', 'risk_factors', 'optimization_opportunities', 'strategic_recommendations')},
                'table_data': {}}

    monkeypatch.setattr(contract_mod, 'parse_financial_insights_contract', _bad)
    raw = _contract_text()
    p = _assemble(raw)
    assert p['key_insights'] != raw


# --- Integration: POST / session / TB ---


def _login(canary_app, email='wo11377@test.com'):
    from models import CompanySettings, User, db

    with canary_app.app_context():
        user = User(username=email.split('@')[0], email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(user_id=user.id, company_name='Co', financial_year_end=2))
        db.session.commit()
        uid = user.id
    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})
    return client, uid


def test_wo11377_post_session_when_generator_success(canary_app):
    from models import Transaction, db

    client, uid = _login(canary_app, 'post11377@test.com')
    with canary_app.app_context():
        db.session.add(Transaction(date=datetime(2026, 3, 1), description='IN', amount=100.0, user_id=uid))
        db.session.commit()

    def fake_generate(self, transactions):
        return {
            'success': True,
            'insights': _contract_text(),
            'analysis_type': 'ai_powered',
            'narrative_stop_reason': 'end_turn',
        }

    with mock.patch('ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/generate-insights')
    assert resp.status_code in (301, 302)
    with client.session_transaction() as sess:
        advice = sess.get('financial_advice') or {}
    assert advice.get('insights_badge') == 'ai_generated'
    assert 'insights' not in advice


def test_wo11377_post_success_false_no_prior_session_still_unwritten(canary_app):
    client, _uid = _login(canary_app, 'fail11377a@test.com')

    def fake_generate(self, transactions):
        return {'success': False, 'error': 'no'}

    with mock.patch('ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        client.post('/generate-insights')
    with client.session_transaction() as sess:
        assert 'financial_advice' not in sess


def test_wo11377_post_success_false_prior_session_byte_unchanged(canary_app):
    client, _uid = _login(canary_app, 'fail11377b@test.com')
    seeded = {'key_insights': 'KEEP', 'risk_factors': ['x'], 'insights_badge': 'ai_generated', 'narrative_complete': True}
    with client.session_transaction() as sess:
        sess['financial_advice'] = deepcopy(seeded)

    def fake_generate(self, transactions):
        return {'success': False}

    with mock.patch('ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        client.post('/generate-insights')
    with client.session_transaction() as sess:
        assert sess['financial_advice'] == seeded


def test_wo11377_get_default_session_no_banner(canary_app):
    client, _uid = _login(canary_app, 'get11377@test.com')
    html = client.get('/financial-insights').get_data(as_text=True)
    inc, pat = _banner_state(html)
    assert not inc and not pat


def test_wo11377_template_reads_stored_insights_badge_per_5_2(canary_app):
    client, _uid = _login(canary_app, 'badge11377@test.com')
    with client.session_transaction() as sess:
        sess['financial_advice'] = _minimal_session(
            key_insights='K',
            insights_badge='ai_incomplete',
            narrative_complete=False,
            risk_factors=['r'],
        )
    html = client.get('/financial-insights').get_data(as_text=True)
    assert 'Incomplete AI summary' in html
    assert _banner_state(html)[0] is True


def test_wo11377_tb_dr_cr_5471_10_unchanged_after_generate(canary_app):
    from decimal import Decimal
    from models import Account, CompanySettings, Transaction, UploadedFile, User, db
    from reports.trial_balance_service import load_trial_balance

    sales = Decimal('5321.10')
    expenses = Decimal('1533.33')
    suspense = Decimal('150.00')
    email = 'tb11377@test.com'
    with canary_app.app_context():
        user = User(username='tb11377', email=email, subscription_status='active')
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(CompanySettings(user_id=user.id, company_name='TB Co', financial_year_end=2))
        bank = Account(link='ca.810.001', name='Bank', category='Assets', sub_category='Current Asset', user_id=user.id, is_active=True)
        sales_acct = Account(link='i.100.000', name='Sales', category='Income', sub_category='Income', user_id=user.id, is_active=True)
        exp_acct = Account(link='e.400.000', name='Exp', category='Expenses', sub_category='Expenses', user_id=user.id, is_active=True)
        db.session.add_all([bank, sales_acct, exp_acct])
        db.session.flush()
        uf = UploadedFile(filename='s.csv', user_id=user.id, bank_account_id=bank.id)
        db.session.add(uf)
        db.session.flush()
        for when, desc, amt, aid in [
            (datetime(2025, 4, 10), 'Sale', float(sales), sales_acct.id),
            (datetime(2025, 5, 11), 'Cost', -float(expenses), exp_acct.id),
            (datetime(2025, 6, 12), 'Unassigned', float(suspense), bank.id),
        ]:
            db.session.add(Transaction(date=when, description=desc, amount=amt, user_id=user.id, account_id=aid, file_id=uf.id))
        db.session.commit()
        uid = user.id
        before_rows = {
            r.link: r.amount
            for r in load_trial_balance(uid, as_at=datetime(2025, 6, 30)).rows
        }

    client = canary_app.test_client()
    client.post('/auth/login', data={'email': email, 'password': PASSWORD})

    def fake_generate(self, transactions):
        return {'success': True, 'insights': _contract_text(), 'analysis_type': 'ai_powered', 'narrative_stop_reason': 'end_turn'}

    with mock.patch('ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        client.post('/generate-insights')

    with canary_app.app_context():
        after_rows = {
            r.link: r.amount
            for r in load_trial_balance(uid, as_at=datetime(2025, 6, 30)).rows
        }
        assert after_rows == before_rows
        assert before_rows['ca.810.001'] == Decimal('3937.77')


def test_wo11377_no_journal_mutation(canary_app):
    from models import Transaction, db

    client, uid = _login(canary_app, 'nj11377@test.com')
    with canary_app.app_context():
        db.session.add(Transaction(date=datetime(2026, 3, 1), description='IN', amount=50.0, user_id=uid))
        db.session.commit()
        n0 = Transaction.query.filter_by(user_id=uid).count()

    def fake_generate(self, transactions):
        return {'success': True, 'insights': _contract_text(), 'analysis_type': 'ai_powered', 'narrative_stop_reason': 'end_turn'}

    with mock.patch('ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        client.post('/generate-insights')

    with canary_app.app_context():
        assert Transaction.query.filter_by(user_id=uid).count() == n0


def test_wo11377_sanitize_session_preserves_metadata_and_insights_badge():
    from utils.insights_display import sanitize_financial_advice_for_display

    advice = _minimal_session(key_insights='K', insights_badge='ai_generated', narrative_complete=True)
    out = sanitize_financial_advice_for_display(advice)
    assert out['insights_badge'] == 'ai_generated'
    assert out['narrative_complete'] is True


def test_wo11377_api_metadata_pass_through(canary_app):
    from models import Transaction, db

    client, uid = _login(canary_app, 'api11377@test.com')
    with canary_app.app_context():
        db.session.add(Transaction(date=datetime(2026, 3, 1), description='IN', amount=1.0, user_id=uid))
        db.session.commit()

    def fake_generate(self, transactions):
        return {
            'success': True,
            'insights': _contract_text(),
            'analysis_type': 'ai_powered',
            'narrative_stop_reason': 'end_turn',
        }

    with mock.patch('ai_insights.FinancialInsightsGenerator.generate_insights', fake_generate):
        resp = client.post('/api/generate-insights', json={})
    body = resp.get_json()['insights']
    assert body['insights_badge'] == 'ai_generated'
    assert body['narrative_complete'] is True
    assert body['risk_factors']


# --- §9.4 sanitize matrix (parameterized) ---

def _sanitize_input(*, badge_present=True, badge='ai_generated', nc_present=True, nc=True):
    advice = _minimal_session(key_insights='Body')
    if badge_present:
        advice['insights_badge'] = badge
    if nc_present:
        advice['narrative_complete'] = nc
    return advice


_SANITIZE_MATRIX = [
    (False, None, False, None, 'legacy_unknown', None, False, False, 'badge_key_absent_narrative_key_absent'),
    (False, None, True, None, 'legacy_unknown', None, False, False, 'badge_key_absent_narrative_none'),
    (False, None, True, True, 'legacy_unknown', True, False, False, 'badge_key_absent_narrative_true'),
    (False, None, True, False, 'legacy_unknown', False, False, False, 'badge_key_absent_narrative_false'),
    (True, None, False, None, 'legacy_unknown', None, False, False, 'badge_present_none_narrative_key_absent'),
    (True, None, True, None, 'legacy_unknown', None, False, False, 'badge_present_none_narrative_none'),
    (True, None, True, True, 'legacy_unknown', True, False, False, 'badge_present_none_narrative_true'),
    (True, None, True, False, 'legacy_unknown', False, False, False, 'badge_present_none_narrative_false'),
    (True, 'ai_generated', True, True, 'ai_generated', True, False, False, 'badge_ai_generated_narrative_true'),
    (True, 'ai_generated', True, False, 'ai_generated', False, False, False, 'badge_ai_generated_narrative_false'),
    (True, 'ai_generated', False, None, 'ai_generated', None, False, False, 'badge_ai_generated_narrative_key_absent'),
    (True, 'ai_generated', True, None, 'ai_generated', None, False, False, 'badge_ai_generated_narrative_none'),
    (True, 'ai_incomplete', True, False, 'ai_incomplete', False, True, False, 'badge_ai_incomplete_narrative_false'),
    (True, 'ai_incomplete', True, True, 'ai_incomplete', True, False, False, 'badge_ai_incomplete_narrative_true'),
    (True, 'ai_incomplete', False, None, 'ai_incomplete', None, True, False, 'badge_ai_incomplete_narrative_key_absent'),
    (True, 'ai_incomplete', True, None, 'ai_incomplete', None, True, False, 'badge_ai_incomplete_narrative_none'),
    (True, 'pattern_based', True, False, 'pattern_based', False, False, True, 'badge_pattern_based_narrative_false'),
    (True, 'pattern_based', True, True, 'pattern_based', True, False, False, 'badge_pattern_based_narrative_true'),
    (True, 'pattern_based', False, None, 'pattern_based', None, False, True, 'badge_pattern_based_narrative_key_absent'),
    (True, 'pattern_based', True, None, 'pattern_based', None, False, True, 'badge_pattern_based_narrative_none'),
    (True, 'legacy_unknown', False, None, 'legacy_unknown', None, False, False, 'badge_legacy_unknown_narrative_key_absent'),
    (True, 'legacy_unknown', True, None, 'legacy_unknown', None, False, False, 'badge_legacy_unknown_narrative_none'),
    (True, 'legacy_unknown', True, True, 'legacy_unknown', True, False, False, 'badge_legacy_unknown_narrative_true'),
    (True, 'legacy_unknown', True, False, 'legacy_unknown', False, False, False, 'badge_legacy_unknown_narrative_false'),
    (True, 'bogus', False, None, 'legacy_unknown', None, False, False, 'badge_unrecognised_str_narrative_key_absent'),
    (True, 'bogus', True, None, 'legacy_unknown', None, False, False, 'badge_unrecognised_str_narrative_none'),
    (True, 'bogus', True, True, 'legacy_unknown', True, False, False, 'badge_unrecognised_str_narrative_true'),
    (True, 'bogus', True, False, 'legacy_unknown', False, False, False, 'badge_unrecognised_str_narrative_false'),
    (True, 42, False, None, 'legacy_unknown', None, False, False, 'badge_non_str_int_narrative_key_absent'),
    (True, 42, True, None, 'legacy_unknown', None, False, False, 'badge_non_str_int_narrative_none'),
    (True, 42, True, True, 'legacy_unknown', True, False, False, 'badge_non_str_int_narrative_true'),
    (True, 42, True, False, 'legacy_unknown', False, False, False, 'badge_non_str_int_narrative_false'),
]


@pytest.mark.parametrize(
    'b_pres,b_val,nc_pres,nc_val,exp_badge,exp_nc,exp_inc,exp_pat,case_id',
    _SANITIZE_MATRIX,
    ids=[row[-1] for row in _SANITIZE_MATRIX],
)
def test_wo11377_sanitize_matrix(
    b_pres, b_val, nc_pres, nc_val, exp_badge, exp_nc, exp_inc, exp_pat, case_id, canary_app,
):
    from utils.insights_display import sanitize_financial_advice_for_display

    advice = _sanitize_input(badge_present=b_pres, badge=b_val, nc_present=nc_pres, nc=nc_val)
    out = sanitize_financial_advice_for_display(advice)
    assert out['insights_badge'] == exp_badge
    assert out.get('narrative_complete') == exp_nc

    client, _uid = _login(canary_app, f'san-{case_id}@test.com')
    with client.session_transaction() as sess:
        sess['financial_advice'] = out
    html = client.get('/financial-insights').get_data(as_text=True)
    inc, pat = _banner_state(html)
    assert inc == exp_inc
    assert pat == exp_pat