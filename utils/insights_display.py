"""Display helpers for Financial Insights AI narrative (no engine changes)."""
from __future__ import annotations

import re

# Inline markdown emphasis only — narrative and currency figures are preserved.
_BOLD_STAR = re.compile(r'\*\*(.+?)\*\*', re.DOTALL)
_BOLD_UNDER = re.compile(r'__(.+?)__', re.DOTALL)
_ITALIC_STAR = re.compile(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', re.DOTALL)
_ITALIC_UNDER = re.compile(r'(?<!_)_(?!_)(.+?)(?<!_)_(?!_)', re.DOTALL)


def plain_insights_text(text: str) -> str:
    """Strip inline markdown emphasis markers; keep visible text unchanged."""
    if not text:
        return text
    out = text
    for pattern in (_BOLD_STAR, _BOLD_UNDER, _ITALIC_STAR, _ITALIC_UNDER):
        out = pattern.sub(r'\1', out)
    # Drop orphaned emphasis markers the model sometimes leaves unpaired.
    return out.replace('**', '').replace('__', '')


def plain_insights_list(items: list) -> list:
    return [plain_insights_text(item) if isinstance(item, str) else item for item in items]


def sanitize_financial_advice_for_display(advice: dict) -> dict:
    """Return a copy of session financial_advice safe for auto-escaped templates."""
    if not advice or not isinstance(advice, dict):
        return advice
    cleaned = dict(advice)
    key = cleaned.get('key_insights')
    if isinstance(key, str):
        cleaned['key_insights'] = plain_insights_text(key)
    for field in ('risk_factors', 'optimization_opportunities', 'strategic_recommendations'):
        value = cleaned.get(field)
        if isinstance(value, list):
            cleaned[field] = plain_insights_list(value)
    return cleaned