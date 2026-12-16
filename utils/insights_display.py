"""Display helpers for Financial Insights AI narrative (no engine changes)."""
from __future__ import annotations

import re

# Bold / strong — narrative and currency figures inside are preserved.
_BOLD_STAR = re.compile(r'\*\*(.+?)\*\*', re.DOTALL)
# Underscore-bold only when not part of identifiers (account links, emails).
_BOLD_UNDER = re.compile(r'(?<![a-zA-Z0-9])__(.+?)__(?![a-zA-Z0-9])', re.DOTALL)
# Single-asterisk emphasis only (not list bullets or spaced arithmetic).
_ITALIC_STAR = re.compile(r'(?<!\*)\*(?!\s|\*)([^*\n]+?)(?<!\s)\*(?!\*)', re.DOTALL)
# Underscore emphasis only when not part of identifiers (emails, account links).
_ITALIC_UNDER = re.compile(
    r'(?<![_a-zA-Z0-9])_(?!_)([^_\n]+?)(?<!_)_(?![_a-zA-Z0-9])', re.DOTALL)
_LINE_BULLET = re.compile(r'^\s*[-*+]\s+')


def plain_insights_text(text: str) -> str:
    """Strip markdown list bullets and emphasis markers; keep visible text unchanged."""
    if not text:
        return text
    out = text
    for pattern in (_BOLD_STAR, _BOLD_UNDER):
        out = pattern.sub(r'\1', out)
    lines = []
    for line in out.split('\n'):
        line = _LINE_BULLET.sub('', line)
        for pattern in (_ITALIC_STAR, _ITALIC_UNDER):
            line = pattern.sub(r'\1', line)
        lines.append(line)
    out = '\n'.join(lines)
    # Orphaned emphasis markers the model sometimes leaves unpaired.
    out = out.replace('**', '')
    # Do not strip __ inside identifiers (ca__810__001, a__b@c__d.co.za).
    return re.sub(r'(?<![a-zA-Z0-9])__|__(?![a-zA-Z0-9])', '', out)


def plain_insights_list(items: list) -> list:
    return [plain_insights_text(item) if isinstance(item, str) else item for item in items]


def _plain_insights_key_insights(value):
    if isinstance(value, str):
        return plain_insights_text(value)
    if isinstance(value, list):
        cleaned = []
        for item in value:
            if isinstance(item, dict):
                row = dict(item)
                for key in ('category', 'finding'):
                    if isinstance(row.get(key), str):
                        row[key] = plain_insights_text(row[key])
                cleaned.append(row)
            elif isinstance(item, str):
                cleaned.append(plain_insights_text(item))
            else:
                cleaned.append(item)
        return cleaned
    return value


def sanitize_financial_advice_for_display(advice: dict) -> dict:
    """Return a copy of session financial_advice safe for auto-escaped templates."""
    if not advice or not isinstance(advice, dict):
        return advice
    cleaned = dict(advice)
    if 'key_insights' in cleaned:
        cleaned['key_insights'] = _plain_insights_key_insights(cleaned.get('key_insights'))
    for field in ('risk_factors', 'optimization_opportunities', 'strategic_recommendations'):
        value = cleaned.get(field)
        if isinstance(value, list):
            cleaned[field] = plain_insights_list(value)
    if isinstance(cleaned.get('error'), str):
        cleaned['error'] = plain_insights_text(cleaned['error'])
    cash = cleaned.get('cash_flow_analysis')
    if isinstance(cash, dict):
        cash = dict(cash)
        for field in ('current_status', 'projected_trend'):
            if isinstance(cash.get(field), str):
                cash[field] = plain_insights_text(cash[field])
        for field in ('key_drivers', 'improvement_suggestions'):
            if isinstance(cash.get(field), list):
                cash[field] = plain_insights_list(cash[field])
        cleaned['cash_flow_analysis'] = cash
    statement = cleaned.get('statement_analysis')
    if isinstance(statement, dict):
        cleaned['statement_analysis'] = _sanitize_statement_analysis(statement)
    return cleaned


def _sanitize_statement_analysis(statement: dict) -> dict:
    """Session and API share this statement_analysis display contract."""
    statement = dict(statement)
    if isinstance(statement.get('message'), str):
        statement['message'] = plain_insights_text(statement['message'])
    # Contract: top_spending[].label and recurring_payments[].payee are
    # deterministic bank extractors — never run through plain_insights_text.
    for list_field in ('unusual_amounts',):
        rows = statement.get(list_field)
        if isinstance(rows, list):
            new_rows = []
            for row in rows:
                if isinstance(row, dict):
                    r = dict(row)
                    for key in ('description', 'reason'):
                        if isinstance(r.get(key), str):
                            r[key] = plain_insights_text(r[key])
                    new_rows.append(r)
                else:
                    new_rows.append(row)
            statement[list_field] = new_rows
    return statement


def sanitize_generate_insights_api_payload(payload: dict) -> dict:
    """Strip markdown from AI narrative fields in /api/generate-insights JSON."""
    if not payload or not isinstance(payload, dict):
        return payload
    cleaned = dict(payload)
    insights = cleaned.get('insights')
    if isinstance(insights, dict):
        ins = dict(insights)
        for key in ('insights', 'error', 'message'):
            if isinstance(ins.get(key), str):
                ins[key] = plain_insights_text(ins[key])
        stmt = ins.get('statement_analysis')
        if isinstance(stmt, dict):
            ins['statement_analysis'] = _sanitize_statement_analysis(stmt)
        cleaned['insights'] = ins
    return cleaned