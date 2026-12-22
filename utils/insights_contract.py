"""Work #11377 — structured Financial Insights narrative contract (Option A)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


SECTION_SPEC: Tuple[Tuple[str, str], ...] = (
    ('key_insights', 'Key Insights'),
    ('risk_factors', 'Risk Factors'),
    ('optimization_opportunities', 'Optimization Opportunities'),
    ('strategic_recommendations', 'Strategic Recommendations'),
)

TITLE_TO_KEY = {title.lower(): key for key, title in SECTION_SPEC}

PROSE_ONLY_LIST = 'No structured points were returned for this section.'

PLACEHOLDER_RISK = (
    'See unusual amounts under Bank statement analysis above; '
    'no additional risks were generated.')
PLACEHOLDER_OPP = (
    'See recurring payments and top spending under Bank statement analysis above.')
PLACEHOLDER_REC = (
    'No separate strategic recommendations; use Cash Flow Analysis and '
    'Bank statement analysis above.')
KEY_FALLBACK_NO_STMT = 'No structured key insights; see Bank statement analysis above.'

GENERIC_EXCEPTION_INSIGHTS = (
    'AI insights currently unavailable. Using basic analysis.')

def _display():
    from utils import insights_display as _mod

    return _mod


_BULLET_RE = re.compile(r'^\s*[-*+·•]\s+(.+)$')
_NUMBERED_RE = re.compile(r'^\s*\d+[\.)]\s+(.+)$')
_ATX_RE = re.compile(r'^\s{0,3}#{1,6}\s+(.+)$')
_HRULE_RE = re.compile(r'^(\*{3,}|-{3,}|_{3,})$')
_HRULE_CHARS = ('-', '*', '_')


def _is_horizontal_rule_line(stripped: str) -> bool:
    """Plain or spaced rules (e.g. ---, - - -); never treat as section content."""
    if _HRULE_RE.match(stripped):
        return True
    compact = stripped.replace(' ', '')
    if len(compact) < 3:
        return False
    for ch in _HRULE_CHARS:
        if all(c == ch for c in compact):
            return True
    return False


def _title_text_from_header_line(line: str) -> str:
    stripped = line.strip()
    m = _ATX_RE.match(stripped)
    text = (m.group(1) if m else stripped).strip()
    if text.startswith('**') and text.endswith('**') and len(text) > 4:
        text = text[2:-2].strip()
    elif not m and stripped.startswith('**') and stripped.endswith('**'):
        text = stripped[2:-2].strip()
    text = re.sub(r'^\d+\.\s+', '', text).strip()
    if text.endswith(':'):
        text = text[:-1].strip()
    text = re.sub(r'\s+#+\s*$', '', text).strip()
    return text


def _normalize_title(line: str) -> Optional[str]:
    stripped = line.strip()
    if not stripped:
        return None
    text = _title_text_from_header_line(line)
    if not text:
        return None
    return TITLE_TO_KEY.get(text.lower())


def _extract_section_lines(body: str) -> Tuple[List[str], bool, bool]:
    """Return (content lines, has_table_data_row, had_bullet_or_numbered)."""
    items: List[str] = []
    has_table_data = False
    had_list_markers = False
    if not body or not body.strip():
        return items, False, False
    lines = body.split('\n')
    disp = _display()
    _is_md_table_separator_line = disp._is_md_table_separator_line
    _md_table_row_plain = disp._md_table_row_plain
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped:
            idx += 1
            continue
        if _is_horizontal_rule_line(stripped):
            idx += 1
            continue
        if (
            _display()._is_md_table_row_line(lines[idx])
            and idx + 1 < len(lines)
            and _is_md_table_separator_line(lines[idx + 1].strip())
        ):
            idx += 2
            while idx < len(lines) and lines[idx].strip():
                row_line = lines[idx]
                if _is_md_table_separator_line(row_line.strip()):
                    idx += 1
                    continue
                plain_row = _md_table_row_plain(row_line)
                if plain_row is None:
                    break
                has_table_data = True
                items.append(plain_row)
                idx += 1
            continue
        if _is_md_table_separator_line(stripped):
            idx += 1
            while idx < len(lines) and lines[idx].strip():
                row_line = lines[idx]
                if _is_md_table_separator_line(row_line.strip()):
                    idx += 1
                    continue
                plain_row = _md_table_row_plain(row_line)
                if plain_row is None:
                    break
                has_table_data = True
                items.append(plain_row)
                idx += 1
            continue
        bullet = _BULLET_RE.match(stripped)
        if bullet:
            had_list_markers = True
            body = bullet.group(1).strip()
            if body:
                items.append(body)
            idx += 1
            continue
        numbered = _NUMBERED_RE.match(stripped)
        if numbered:
            had_list_markers = True
            body = numbered.group(1).strip()
            if body:
                items.append(body)
            idx += 1
            continue
        if stripped:
            items.append(stripped)
        idx += 1
    return items, has_table_data, had_list_markers


def _is_model_origin_line(line: str, *, has_table_data: bool) -> bool:
    if not line or not line.strip():
        return False
    if line.strip() in (PROSE_ONLY_LIST,):
        return False
    if has_table_data:
        return True
    return bool(line.strip())


def parse_financial_insights_contract(raw: str) -> Dict[str, Any]:
    sections: Dict[str, List[str]] = {key: [] for key, _ in SECTION_SPEC}
    table_flags: Dict[str, bool] = {key: False for key, _ in SECTION_SPEC}
    list_marker_flags: Dict[str, bool] = {key: False for key, _ in SECTION_SPEC}
    seen_headers: set[str] = set()
    parse_warning: Optional[str] = None

    if not raw or not str(raw).strip():
        return {
            'sections': sections,
            'table_data': table_flags,
            'parse_warning': 'empty_model_string',
            'model_origin_count': 0,
            'section_has_model_origin': {key: False for key, _ in SECTION_SPEC},
        }

    current_key: Optional[str] = None
    current_body: List[str] = []

    def _flush():
        nonlocal current_key, current_body
        if current_key:
            joined = '\n'.join(current_body)
            lines, has_table, had_markers = _extract_section_lines(joined)
            sections[current_key] = lines
            table_flags[current_key] = has_table
            list_marker_flags[current_key] = had_markers
        current_key = None
        current_body = []

    found_any_header = False
    for line in str(raw).split('\n'):
        title_key = _normalize_title(line)
        if title_key and title_key not in seen_headers:
            _flush()
            seen_headers.add(title_key)
            found_any_header = True
            current_key = title_key
            continue
        if current_key:
            current_body.append(line)
    _flush()

    if not found_any_header:
        parse_warning = 'missing_header'

    section_has_model: Dict[str, bool] = {}
    model_origin_count = 0
    for key, _title in SECTION_SPEC:
        lines = sections.get(key) or []
        has_table = table_flags.get(key, False)
        had_markers = list_marker_flags.get(key, False)
        if not lines:
            section_has_model[key] = False
            continue
        if len(lines) == 1 and lines[0] == PROSE_ONLY_LIST:
            section_has_model[key] = False
            continue
        if key != 'key_insights' and len(lines) == 1 and not has_table and not had_markers:
            lines = [PROSE_ONLY_LIST]
            sections[key] = lines
            section_has_model[key] = False
            continue
        if key == 'key_insights' and len(lines) == 1 and not _BULLET_RE.match(lines[0]):
            section_has_model[key] = bool(lines[0].strip() and lines[0] != PROSE_ONLY_LIST)
        else:
            origin_lines = [
                ln for ln in lines
                if _is_model_origin_line(ln, has_table_data=has_table)
            ]
            section_has_model[key] = len(origin_lines) > 0 and not (
                len(lines) == 1 and lines[0] == PROSE_ONLY_LIST
            )
        if section_has_model[key]:
            model_origin_count += sum(
                1 for ln in lines if _is_model_origin_line(ln, has_table_data=has_table))

    return {
        'sections': sections,
        'table_data': table_flags,
        'parse_warning': parse_warning,
        'model_origin_count': model_origin_count,
        'section_has_model_origin': section_has_model,
    }


def format_key_insights_summary(statement_analysis: Any) -> str:
    if not isinstance(statement_analysis, dict):
        return KEY_FALLBACK_NO_STMT
    if statement_analysis.get('empty'):
        msg = statement_analysis.get('message') or ''
        return msg.strip() or KEY_FALLBACK_NO_STMT
    totals = statement_analysis.get('totals')
    if not isinstance(totals, dict):
        return KEY_FALLBACK_NO_STMT
    count = int(totals.get('count') or 0)
    if count == 0:
        msg = statement_analysis.get('message') or ''
        return msg.strip() or KEY_FALLBACK_NO_STMT
    net = float(totals.get('net') or 0.0)
    base = f'Net R{net:,.2f} across {count} statement lines'
    trend = statement_analysis.get('cash_flow_trend')
    if trend == 'improving':
        return base + '; month-on-month cash flow trend: improving.'
    if trend == 'declining':
        return base + '; month-on-month cash flow trend: declining.'
    if trend == 'stable':
        return base + '; month-on-month cash flow trend: stable.'
    return base + '.'


def _section_empty_or_prose_only(raw_lines: List[str]) -> bool:
    if not raw_lines:
        return True
    if len(raw_lines) == 1 and raw_lines[0] == PROSE_ONLY_LIST:
        return True
    return False


def _sanitize_key_from_bullets(raw_lines: List[str]) -> str:
    disp = _display()
    if not raw_lines:
        return 'No insights available.'
    if len(raw_lines) == 1 and raw_lines[0] == PROSE_ONLY_LIST:
        return PROSE_ONLY_LIST
    if len(raw_lines) == 1 and not _BULLET_RE.match(f'- {raw_lines[0]}'):
        return disp.plain_insights_text(raw_lines[0])
    bullets = disp.plain_insights_list(raw_lines)
    return '\n\n'.join(b for b in bullets if b)


def compute_insights_badge(
    *,
    analysis_type: str,
    narrative_complete: bool,
    narrative_stop_reason: Optional[str],
    raw_insights: str,
    model_origin_count: int,
) -> str:
    raw = (raw_insights or '').strip()
    stop = narrative_stop_reason
    if analysis_type == 'basic':
        return 'pattern_based'
    if analysis_type != 'ai_powered':
        return 'pattern_based'
    if not narrative_complete:
        if stop is None and raw == GENERIC_EXCEPTION_INSIGHTS:
            return 'pattern_based'
        if stop == 'refusal' and model_origin_count == 0:
            return 'pattern_based'
        if stop == 'end_turn' and raw == '' and model_origin_count == 0:
            return 'pattern_based'
    if narrative_complete:
        return 'ai_generated'
    return 'ai_incomplete'


def compute_narrative_complete(
    *,
    narrative_stop_reason: Optional[str],
    parse_result: Dict[str, Any],
) -> Tuple[bool, Optional[str]]:
    if narrative_stop_reason != 'end_turn':
        warn = parse_result.get('parse_warning')
        return False, warn
    if parse_result.get('parse_warning'):
        return False, parse_result['parse_warning']
    section_ok = parse_result.get('section_has_model_origin') or {}
    for key, _ in SECTION_SPEC:
        if not section_ok.get(key):
            return False, parse_result.get('parse_warning') or 'incomplete_sections'
    if int(parse_result.get('model_origin_count') or 0) < 1:
        return False, 'no_model_origin'
    return True, None


def assemble_financial_insights_payload(
    generator_dict: Dict[str, Any],
    *,
    statement_analysis: Any,
    cash_flow_analysis: Optional[Dict[str, Any]] = None,
    for_api: bool = False,
) -> Dict[str, Any]:
    analysis_type = generator_dict.get('analysis_type', 'ai_powered')
    raw = generator_dict.get('insights') or ''
    stop = generator_dict.get('narrative_stop_reason')

    if analysis_type == 'basic':
        key_insights = format_key_insights_summary(statement_analysis)
        risk_factors = [PLACEHOLDER_RISK]
        optimization_opportunities = [PLACEHOLDER_OPP]
        strategic_recommendations = [PLACEHOLDER_REC]
        narrative_complete = False
        narrative_parse_warning = None
        model_origin_count = 0
    else:
        parsed = parse_financial_insights_contract(raw)
        secs = parsed['sections']
        disp = _display()
        key_insights = _sanitize_key_from_bullets(secs.get('key_insights') or [])
        risk_factors = disp.plain_insights_list(secs.get('risk_factors') or [])
        optimization_opportunities = disp.plain_insights_list(
            secs.get('optimization_opportunities') or [])
        strategic_recommendations = disp.plain_insights_list(
            secs.get('strategic_recommendations') or [])
        model_origin_count = int(parsed.get('model_origin_count') or 0)
        narrative_parse_warning = parsed.get('parse_warning')

        narrative_complete, narrative_parse_warning = compute_narrative_complete(
            narrative_stop_reason=stop,
            parse_result=parsed,
        )

        backfill_gate = (not narrative_complete) or (analysis_type == 'basic')
        if backfill_gate:
            if _section_empty_or_prose_only(secs.get('risk_factors') or []):
                risk_factors = [PLACEHOLDER_RISK]
            if _section_empty_or_prose_only(secs.get('optimization_opportunities') or []):
                optimization_opportunities = [PLACEHOLDER_OPP]
            if _section_empty_or_prose_only(secs.get('strategic_recommendations') or []):
                strategic_recommendations = [PLACEHOLDER_REC]
            if not (parsed.get('section_has_model_origin') or {}).get('key_insights'):
                key_insights = format_key_insights_summary(statement_analysis)

    badge = compute_insights_badge(
        analysis_type=analysis_type,
        narrative_complete=narrative_complete,
        narrative_stop_reason=stop,
        raw_insights=str(raw),
        model_origin_count=model_origin_count,
    )

    payload: Dict[str, Any] = {
        'key_insights': key_insights,
        'risk_factors': risk_factors,
        'optimization_opportunities': optimization_opportunities,
        'strategic_recommendations': strategic_recommendations,
        'statement_analysis': statement_analysis,
        'analysis_type': analysis_type,
        'narrative_stop_reason': stop,
        'narrative_complete': narrative_complete,
        'narrative_parse_warning': narrative_parse_warning,
        'insights_badge': badge,
    }
    if not for_api and cash_flow_analysis is not None:
        payload['cash_flow_analysis'] = cash_flow_analysis
    return payload