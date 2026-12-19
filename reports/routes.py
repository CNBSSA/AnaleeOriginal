"""
Reports module for financial reporting functionality
Handles generation and display of various financial reports including cashbook,
general ledger, and trial balance.
"""

import logging
import calendar
from datetime import date, datetime, timedelta
from io import BytesIO
from flask import Blueprint, render_template, request, redirect, url_for, flash, send_file, jsonify, current_app
from flask_login import login_required, current_user
from models import (
    db, Transaction, Account, CompanySettings,
    transaction_in_financial_period,
)
from sqlalchemy import text, and_
from sqlalchemy.sql import func
from sqlalchemy.orm import contains_eager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import the blueprint instance from __init__.py
from . import reports
from . import tb_approval
from .trial_balance_service import (
    PROFIT_AND_LOSS_CATEGORIES,
    SUSPENSE_LINK,
    SUSPENSE_NAME,
    BANK_LINK_PREFIXES,
    build_booksxperts_trial_balance_xlsx,
    build_trial_balance_payload,
    export_filename,
    load_trial_balance,
)

# ---------------------------------------------------------------------------
# The chart's own category vocabulary — QA #15.
#
# ``services/chart_seed_data.py`` gives every account one of exactly five
# categories: Assets, Liabilities, Equity, Income, Expenses. The income
# statement and the statement of financial position below classified accounts
# with strings that DO NOT EXIST in that vocabulary — 'Expense' and 'Revenue'
# (singular), plus 'Cost of Sales', 'Current Asset', 'Fixed Asset', 'Liability',
# 'Current Liability' and 'Long Term Liability', which are *sub_category*
# values, not categories. No account could ever match, so the expense side of
# the income statement was ALWAYS empty — profit was reported equal to
# revenue — and BOTH sides of the financial position were always empty.
#
# 'Cost of Sales' accounts (5000-5070) carry category 'Expenses', so they are
# included by the category test and need no special case.
# ---------------------------------------------------------------------------
INCOME_CATEGORY = 'Income'
EXPENSE_CATEGORY = 'Expenses'
ASSET_CATEGORY = 'Assets'
LIABILITY_CATEGORY = 'Liabilities'

# Cross-check against the chart/TB core, which owns the same vocabulary. Read
# only — the frozen service is called, never changed.
assert {INCOME_CATEGORY, EXPENSE_CATEGORY} == set(PROFIT_AND_LOSS_CATEGORIES), (
    'the income-statement categories have drifted from the trial balance\'s'
)


def _account_category(account):
    """The account's category, tolerant of blanks and stray whitespace."""
    return (getattr(account, 'category', '') or '').strip()


def _link_is_bank(link: str) -> bool:
    prefix = (link or '').strip()
    return any(prefix.startswith(p) for p in BANK_LINK_PREFIXES)


def _period_end_exclusive(end) -> datetime:
    """Normalize a period end to the exclusive bound ``get_financial_year`` uses."""
    if isinstance(end, datetime):
        return end
    if isinstance(end, date):
        return datetime.combine(end, datetime.min.time()) + timedelta(days=1)
    raise TypeError(f'unsupported period end type: {type(end)!r}')


def _financial_year_bounds(settings: CompanySettings | None, start_year: int) -> dict:
    """Bounds for a financial year that starts in ``start_year`` (dashboard convention)."""
    if settings is None:
        # Calendar-year default — matches ``_dashboard_financial_years`` when the
        # user has not configured company settings yet.
        settings = CompanySettings(company_name='', user_id=0, financial_year_end=12)
    fy_end = int(settings.financial_year_end or 12)
    bounds = settings.get_financial_year(date=_fy_probe_date(start_year, fy_end))
    last_day = CompanySettings.financial_year_period_end_inclusive(bounds['end_date'])
    return {
        'start': bounds['start_date'],
        'end_exclusive': bounds['end_date'],
        'end_inclusive': last_day,
    }


def _account_totals(account_ids, end_date, start_date=None):
    """``{account_id: (signed_total, entry_count)}`` in ONE query.

    Both reports previously ran a separate ``SUM`` per account — about a
    thousand queries per page view on a seeded chart. Same arithmetic, one
    round trip.

    ``start_date`` omitted means cumulative to strictly before ``end_date``
    (balance-sheet behaviour); supplied means movement within the period
    (income-statement behaviour). ``end_date`` may be an exclusive ``datetime``
    (as from ``get_financial_year``) or an inclusive calendar ``date`` (custom
    range), which is normalised to the same exclusive rule.

    The count is returned so a caller can tell "no activity" from "nets to
    zero" without a second query.
    """
    if not account_ids:
        return {}
    end_exclusive = _period_end_exclusive(end_date)
    query = db.session.query(
        Transaction.account_id,
        func.sum(Transaction.amount),
        func.count(Transaction.id),
    ).filter(Transaction.account_id.in_(account_ids))
    if start_date is not None:
        start = start_date if isinstance(start_date, datetime) else datetime.combine(
            start_date, datetime.min.time())
        query = query.filter(
            transaction_in_financial_period(Transaction.date, start, end_exclusive))
    else:
        query = query.filter(Transaction.date < end_exclusive)
    return {
        account_id: (total or 0, count)
        for account_id, total, count in query.group_by(Transaction.account_id).all()
    }


def build_cashbook_rows(transactions, *, opening_balance: float = 0.0):
    """Running balance per statement line for the cashbook report.

    Computed in Python — not in the Jinja template — because ``{% set %}`` inside
    a ``{% for %}`` loop does not accumulate across iterations (Work #11026), so
    each row showed only its own amount and the closing balance stayed 0.00.
    """
    running_total = float(opening_balance)
    rows = []
    for txn in transactions:
        running_total += float(txn.amount)
        rows.append({
            'transaction': txn,
            'running_balance': running_total,
        })
    return rows, running_total


def build_financial_position_accounts(
    user_id: int,
    accounts,
    to_date,
    *,
    tb_amounts_by_link: dict | None = None,
    tb_bank_balances_by_link: dict | None = None,
):
    """Build asset/liability rows for the statement of financial position.

    Balances follow the trial balance's signed convention (positive = debit,
    negative = credit). Liability rows are negated for presentation so normal
    issuer-credit balances stay positive; a debit on a liability or credit on an
    asset shows as a negative contra amount. Single-legged movement sums are
    only a fallback when no trial-balance figure exists for the link.

    An account is listed when it has movement lines on its own id **or** a
    trial-balance row (including zero; ``None`` means absent — e.g. a fully
    categorised bank whose balance lives only on the TB bank leg).
    """
    tb_amounts_by_link = tb_amounts_by_link or {}
    tb_bank_balances_by_link = tb_bank_balances_by_link or {}
    movements = _account_totals([a.id for a in accounts], to_date)

    asset_accounts = []
    liability_accounts = []
    total_assets = 0
    total_liabilities = 0

    for account in accounts:
        balance, entries = movements.get(account.id, (0, 0))
        category = _account_category(account)
        tb_signed = tb_amounts_by_link.get(account.link)
        if not entries and tb_signed is None:
            continue

        if category == ASSET_CATEGORY:
            if _link_is_bank(account.link):
                signed = tb_bank_balances_by_link.get(account.link)
                if signed is None:
                    signed = tb_signed if tb_signed is not None else balance
            else:
                signed = tb_signed if tb_signed is not None else balance
            asset_accounts.append({'name': account.name, 'balance': signed})
            total_assets += signed
        elif category == LIABILITY_CATEGORY:
            if tb_signed is not None:
                signed = -tb_signed
            else:
                signed = -balance
            liability_accounts.append({'name': account.name, 'balance': signed})
            total_liabilities += signed

    return asset_accounts, liability_accounts, total_assets, total_liabilities


from .tb_share_tokens import create_share_token, verify_share_token, DEFAULT_MAX_AGE_SECONDS
from services.company_settings_access import (
    configuration_redirect,
    get_company_settings,
    require_company_settings,
)

def get_last_day_of_month(year: int, month: int) -> int:
    """
    Helper function to get the last day of a given month
    Args:
        year (int): The year
        month (int): The month (1-12)
    Returns:
        int: The last day of the month
    """
    return calendar.monthrange(year, month)[1]

@reports.route('/cashbook')
@login_required
def cashbook():
    """
    Display bank statement cashbook report with financial year and custom period filtering
    """
    try:
        try:
            company_settings = require_company_settings(current_user.id)
        except ValueError as exc:
            bounced = configuration_redirect(exc)
            if bounced:
                return bounced
            raise

        # Get the earliest and latest transaction dates
        date_range = db.session.query(
            func.min(Transaction.date).label('min_date'),
            func.max(Transaction.date).label('max_date')
        ).filter(Transaction.user_id == current_user.id).first()

        # Set default dates if no transactions exist
        min_date = date_range.min_date or datetime.now()
        max_date = date_range.max_date or datetime.now()

        # Get available financial years based on data range
        financial_years = set()
        transactions = Transaction.query.filter_by(user_id=current_user.id).all()
        for t in transactions:
            if t.date.month > company_settings.financial_year_end:
                financial_years.add(t.date.year)
            else:
                financial_years.add(t.date.year - 1)
        financial_years = sorted(list(financial_years))

        # Default to current financial year if none selected
        if not financial_years:
            current_date = datetime.now()
            if current_date.month > company_settings.financial_year_end:
                financial_years = [current_date.year]
            else:
                financial_years = [current_date.year - 1]

        # Determine filtering mode and dates
        period_type = request.args.get('period_type', 'fy')
        selected_fy = None
        end_exclusive = None

        if period_type == 'custom':
            # Custom period filtering
            from_date = request.args.get('from_date')
            to_date = request.args.get('to_date')

            if from_date:
                from_date = datetime.strptime(from_date, '%Y-%m-%d').date()
            else:
                from_date = min_date

            if to_date:
                to_date = datetime.strptime(to_date, '%Y-%m-%d').date()
            else:
                to_date = max_date
        else:
            # Financial year filtering
            selected_fy = request.args.get('financial_year')
            if selected_fy:
                selected_fy = int(selected_fy)
            else:
                selected_fy = max(financial_years)

            fy_bounds = _financial_year_bounds(company_settings, selected_fy)
            from_date = fy_bounds['start']
            to_date = fy_bounds['end_inclusive']
            end_exclusive = fy_bounds['end_exclusive']

        # Get transactions for the specified period
        if end_exclusive is not None:
            transactions = Transaction.query.filter(
                Transaction.user_id == current_user.id,
                transaction_in_financial_period(
                    Transaction.date, from_date, end_exclusive),
            ).order_by(Transaction.date).all()
            display_end = to_date.date() if isinstance(to_date, datetime) else to_date
            display_start = from_date.date() if isinstance(from_date, datetime) else from_date
        else:
            transactions = Transaction.query.filter(
                Transaction.user_id == current_user.id,
                transaction_in_financial_period(
                    Transaction.date,
                    datetime.combine(from_date, datetime.min.time()),
                    _period_end_exclusive(to_date),
                ),
            ).order_by(Transaction.date).all()
            display_start, display_end = from_date, to_date

        cashbook_rows, closing_running_balance = build_cashbook_rows(transactions)

        return render_template('reports/cashbook.html',
                             transactions=transactions,
                             cashbook_rows=cashbook_rows,
                             closing_running_balance=closing_running_balance,
                             start_date=display_start,
                             end_date=display_end,
                             min_date=min_date,
                             max_date=max_date,
                             financial_years=financial_years,
                             current_fy=selected_fy)

    except Exception as e:
        logger.error(f"Error generating cashbook report: {str(e)}")
        flash('Error generating cashbook report')
        return redirect(url_for('main.dashboard'))

@reports.route('/general-ledger')
@login_required
def general_ledger():
    """Display general ledger report (Account Activity).

    Dr/Cr and balances come from the locked TB via
    ``account_activity_rows_for_fy`` (Work #11025 residual) so the screen
    agrees with the trial balance for the selected financial year.
    """
    try:
        try:
            company_settings = require_company_settings(current_user.id)
        except ValueError as exc:
            bounced = configuration_redirect(exc)
            if bounced:
                return bounced
            raise

        from services.workspace_fy import default_fy_start_year
        from services.tb_workspace_metrics import (
            account_activity_rows_for_fy,
            trial_balance_metrics_for_fy,
        )

        selected_fy = request.args.get('financial_year', type=int)
        if selected_fy is None:
            selected_fy = default_fy_start_year(current_user.id, company_settings)
        tb_metrics = trial_balance_metrics_for_fy(
            current_user.id, company_settings, selected_fy,
        )
        # Bank balances kept for any embedder that still reads the name; rows
        # already carry the same TB figures in Debits/Credits/Balance.
        tb_bank_balances = tb_metrics.get('bank_balances_by_link', {})
        activity_rows = account_activity_rows_for_fy(
            current_user.id, company_settings, selected_fy, metrics=tb_metrics,
        )

        return render_template('reports/general_ledger.html',
                             activity_rows=activity_rows,
                             tb_bank_balances=tb_bank_balances,
                             financial_year=selected_fy)

    except Exception as e:
        logger.error(f"Error generating general ledger: {str(e)}")
        flash('Error generating general ledger')
        return redirect(url_for('main.dashboard'))

class BadPeriodError(ValueError):
    """A period selector on a trial-balance request could not be read."""


def _fy_probe_date(year: int, financial_year_end: int) -> datetime:
    """A date guaranteed to fall INSIDE the financial year starting in ``year``.

    QA register #11. ``CompanySettings.get_financial_year`` keeps ``start_year``
    one LESS than the calendar year it represents when the year-end is December
    (``start_date = datetime(start_year + 1, 1, 1)``). Its date-derived path
    compensates for that; the ``year=`` keyword does not, so asking for
    ``financial_year=2025`` on a calendar-year client returned calendar 2026.

    Rather than change that long-standing convention — every other Analee report
    depends on it, and it lives in a frozen module — this converts the request
    into a probe date and lets the already-correct date-derived path resolve it.
    """
    if financial_year_end == 12:
        return datetime(year, 6, 30)          # mid-calendar-year
    return datetime(year, financial_year_end + 1, 15)   # just after the year-end


def _requested_period(user_id: int | None = None, args=None) -> dict:
    """Optional period selectors shared by the trial-balance page, the export, the
    JSON API and the share endpoint, passed through to ``load_trial_balance``:

    - ``as_at=YYYY-MM-DD`` — any date inside the wanted financial year. A
      consumer that knows its own year-end (THE ACCOUNTANTS) passes exactly
      that date and receives that year's balance.
    - ``financial_year=YYYY`` — the year the financial year STARTS in. For a
      December year-end that is simply the calendar year.

    Both are resolved to an ``as_at`` date, so one code path decides the year
    (#11). ``financial_year`` still wins when both are supplied, as before.

    Nothing given → the client's current financial year, exactly as before.
    """
    period: dict = {}
    args = request.args if args is None else args  # Send TB posts them as a form
    raw_as_at = (args.get('as_at') or '').strip()
    raw_year = (args.get('financial_year') or '').strip()
    if raw_as_at:
        try:
            period['as_at'] = datetime.strptime(raw_as_at, '%Y-%m-%d')
        except ValueError:
            raise BadPeriodError('as_at must be a date in the form YYYY-MM-DD.')
    if raw_year:
        try:
            year = int(raw_year)
        except ValueError:
            raise BadPeriodError('financial_year must be a four-digit year.')
        if not 1900 <= year <= 2999:
            raise BadPeriodError('financial_year must be a four-digit year.')
        settings = get_company_settings(user_id, materialize=False) \
            if user_id is not None else None
        if settings is None:
            # No settings to read the year-end from: keep the old keyword so the
            # caller still gets a period rather than a silently wrong one, and let
            # load_trial_balance raise its own "configure company settings" error.
            period.pop('as_at', None)
            period['year'] = year
        else:
            period['as_at'] = _fy_probe_date(
                year, int(settings.financial_year_end or 12))
    return period


def _period_query_string() -> dict:
    """The period selectors as the page received them, for re-attaching to the
    page's own actions (#10). The Excel, JSON and share-link controls built their
    URLs with no query string, so acting on a closed year silently served the
    current one."""
    out = {}
    for key in ('as_at', 'financial_year'):
        value = (request.args.get(key) or '').strip()
        if value:
            out[key] = value
    return out


def _period_options(user_id: int, selected_end: datetime, *, back: int = 5) -> list[dict]:
    """Years offered by the page's period selector (#10).

    The capability to ask for a closed year landed on 2026-09-07 but was reachable
    only by hand-editing the URL, which is not a path an accountant should need.
    Labels come from ``get_financial_year`` itself so they can never describe a
    range the report would not actually return.
    """
    settings = get_company_settings(user_id, materialize=False)
    if settings is None:
        return []
    fy_end = int(settings.financial_year_end or 12)
    current = settings.get_financial_year()
    current_start_year = current['start_date'].year if fy_end == 12 \
        else current['start_date'].year
    options = []
    for year in range(current_start_year, current_start_year - back - 1, -1):
        dates = settings.get_financial_year(date=_fy_probe_date(year, fy_end))
        last_day = CompanySettings.financial_year_period_end_inclusive(dates['end_date'])
        options.append({
            'value': year,
            'label': (f"{dates['start_date'].strftime('%d %b %Y')} – "
                      f"{last_day.strftime('%d %b %Y')}"),
            'selected': dates['end_date'] == selected_end,
        })
    return options


@reports.route('/trial-balance')
@login_required
def trial_balance():
    """Display trial balance report"""
    try:
        require_company_settings(current_user.id)
        ctx = load_trial_balance(current_user.id, **_requested_period(current_user.id))
        # QA register #9: the template used to re-derive each row by summing
        # `account.transactions` — the whole ORM relationship, with no period bound
        # — while the totals came from the service. Once the service was correctly
        # bounded to the period end (2026-09-07) the page contradicted itself.
        # `ctx.rows` is the service's own answer, keyed by link, which is unique per
        # user (ix_account_user_link). Accounts absent from it have a zero balance
        # and still render as 0.00, so the row set is unchanged.
        amounts_by_link = {row.link: row.amount for row in ctx.rows}
        suspense_balance = abs(amounts_by_link.get(SUSPENSE_LINK, 0) or 0)
        approval = tb_approval.status_for(current_user.id, ctx)
        return render_template(
            'reports/trial_balance.html',
            approval=approval,
            accounts=ctx.accounts,
            amounts_by_link=amounts_by_link,
            suspense_balance=suspense_balance,
            suspense_name=SUSPENSE_NAME,
            analyze_list_url=url_for('main.analyze_list'),
            start_date=ctx.start_date,
            end_date=CompanySettings.financial_year_period_end_inclusive(ctx.end_date),
            total_debits=ctx.total_debits,
            total_credits=ctx.total_credits,
            tb_balanced=ctx.total_debits == ctx.total_credits,
            period_options=_period_options(current_user.id, ctx.end_date),
            period_query=_period_query_string(),
        )
    except BadPeriodError as exc:
        flash(str(exc))
        return redirect(url_for('reports.trial_balance'))
    except ValueError as exc:
        bounced = configuration_redirect(exc)
        if bounced:
            return bounced
        flash(str(exc))
        return redirect(url_for('reports.trial_balance'))
    except Exception as e:
        logger.error(f"Error generating trial balance: {str(e)}, Stack trace: {str(e.__traceback__)}")
        flash('The trial balance could not be prepared just now. Please try again.', 'error')
        return redirect(url_for('main.dashboard'))


@reports.route('/trial-balance/request-approval', methods=['POST'])
@login_required
def trial_balance_request_approval():
    """Ask an Analee administrator to approve this trial balance for sending
    to THE ACCOUNTANTS (Festus, 2026-09-28). Records the exact figures shown."""
    try:
        period = _requested_period(current_user.id)
        ctx = load_trial_balance(current_user.id, **period)
        if not ctx.rows:
            flash('There is nothing to approve yet: this period has no trial balance amounts.')
            return redirect(url_for('reports.trial_balance', **_period_query_string()))
        tb_approval.request_approval(current_user.id, ctx, requested_by=current_user.id)
        flash('Approval requested. An Analee administrator will review this trial '
              'balance; once approved, it can be sent to THE ACCOUNTANTS.', 'success')
    except ValueError as exc:
        flash(str(exc))
    return redirect(url_for('reports.trial_balance', **_period_query_string()))


@reports.route('/trial-balance/decide-approval', methods=['POST'])
@login_required
def trial_balance_decide_approval():
    """Approve or decline a pending trial balance from the Trial Balance page.

    An administrator may decide while viewing a client workspace when the
    practice owner in ``practice_return_uid`` is ``is_admin``, or when signed
    in directly as an administrator.
    """
    from models import TrialBalanceApproval

    back = url_for('reports.trial_balance', **_period_query_string())
    admin_id = tb_approval.deciding_user_id()
    if admin_id is None:
        flash('Only an Analee administrator can approve trial balances.', 'error')
        return redirect(back)

    record_id = request.form.get('approval_id', type=int)
    if not record_id:
        flash('Missing approval request.', 'error')
        return redirect(back)
    record = TrialBalanceApproval.query.get_or_404(record_id)
    if record.user_id != current_user.id:
        flash('That approval request is not for this company.', 'error')
        return redirect(back)

    try:
        ctx = load_trial_balance(current_user.id, **_requested_period(current_user.id))
    except (BadPeriodError, ValueError) as exc:
        flash(str(exc))
        return redirect(back)

    if record.status != tb_approval.STATUS_REQUESTED:
        flash('That request has already been decided.', 'warning')
        return redirect(back)
    if (record.tb_fingerprint != tb_approval.fingerprint(ctx)
            or record.period_end != tb_approval._as_date(
                tb_approval._period_end(ctx))):
        flash('The figures on screen have changed since this was requested. '
              'Request approval again for the current trial balance.')
        return redirect(back)

    approve = request.form.get('decision') == 'approve'
    tb_approval.decide(record, admin_id=admin_id, approve=approve,
                       note=request.form.get('note', ''))
    if approve:
        flash('Trial balance approved for sending.', 'success')
    else:
        flash('Trial balance approval declined.', 'info')
    return redirect(back)


@reports.route('/trial-balance/export')
@login_required
def trial_balance_export():
    """Download trial balance as BooksXperts-compatible Excel."""
    try:
        try:
            company_settings = require_company_settings(current_user.id)
        except ValueError as exc:
            bounced = configuration_redirect(exc)
            if bounced:
                return bounced
            raise

        ctx = load_trial_balance(current_user.id, **_requested_period(current_user.id))
        if not ctx.rows:
            flash('No trial balance amounts to export for this period.')
            return redirect(url_for('reports.trial_balance'))

        xlsx = build_booksxperts_trial_balance_xlsx(
            ctx.rows,
            company_name=company_settings.company_name,
            period_end=CompanySettings.financial_year_period_end_inclusive(ctx.end_date),
        )
        return send_file(
            BytesIO(xlsx),
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=export_filename(ctx.end_date),
        )
    except BadPeriodError as exc:
        flash(str(exc))
        return redirect(url_for('reports.trial_balance'))
    except ValueError as exc:
        bounced = configuration_redirect(exc)
        if bounced:
            return bounced
        flash(str(exc))
        return redirect(url_for('reports.trial_balance'))
    except Exception as e:
        logger.error(f"Error exporting trial balance: {str(e)}, Stack trace: {str(e.__traceback__)}")
        flash('Could not export trial balance. Please try again.')
        return redirect(url_for('reports.trial_balance'))


def _trial_balance_payload_for_user(user_id: int, *, for_transmission: bool = True,
                                    **period) -> tuple[dict, CompanySettings]:
    """The JSON contract. With ``for_transmission`` (every path that hands the
    figures to another product) an administrator's approval of these exact
    figures is required — ``ApprovalRequired`` is a ValueError, so callers'
    existing 400 handling applies."""
    company_settings = require_company_settings(user_id)
    ctx = load_trial_balance(user_id, **period)
    if not ctx.rows:
        raise ValueError('No trial balance amounts for this period.')
    if for_transmission:
        tb_approval.require_approval(user_id, ctx)
    payload = build_trial_balance_payload(
        ctx,
        user_id=user_id,
        company_name=company_settings.company_name,
        registration_number=company_settings.registration_number,
    )
    return payload, company_settings


@reports.route('/api/trial-balance')
@login_required
def trial_balance_api():
    """Authenticated JSON trial balance for downstream import (BooksXperts / Accountants)."""
    try:
        payload, _ = _trial_balance_payload_for_user(
            current_user.id, **_requested_period(current_user.id))
        return jsonify(payload)
    except tb_approval.ApprovalRequired as exc:
        return jsonify({'error': str(exc), 'approval_required': True}), 403
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as e:
        logger.error(f"Error serving trial balance API: {str(e)}")
        return jsonify({'error': 'Could not load trial balance.'}), 500


@reports.route('/api/trial-balance/share')
@login_required
def trial_balance_share_link():
    """Create a time-limited signed URL for trial balance JSON (24h)."""
    try:
        period = _requested_period(current_user.id)
        _trial_balance_payload_for_user(current_user.id, **period)
        token = create_share_token(current_user.id, secret_key=current_app.config['SECRET_KEY'])
        # #10: the token names only the company, so without this the copied link
        # always meant "current financial year" however the page was filtered.
        share_kwargs = {}
        if 'as_at' in period:
            share_kwargs['as_at'] = period['as_at'].strftime('%Y-%m-%d')
        elif 'year' in period:
            share_kwargs['financial_year'] = period['year']
        share_url = url_for('reports.trial_balance_shared', token=token,
                            _external=True, **share_kwargs)
        return jsonify({
            'share_url': share_url,
            'expires_in_seconds': DEFAULT_MAX_AGE_SECONDS,
            'format': 'application/json',
        })
    except tb_approval.ApprovalRequired as exc:
        return jsonify({'error': str(exc), 'approval_required': True}), 403
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as e:
        logger.error(f"Error creating trial balance share link: {str(e)}")
        return jsonify({'error': 'Could not create share link.'}), 500


@reports.route('/api/trial-balance/shared/<token>')
def trial_balance_shared(token):
    """Fetch trial balance JSON via signed share token (no login required)."""
    from itsdangerous import BadSignature, SignatureExpired

    try:
        user_id = verify_share_token(token, secret_key=current_app.config['SECRET_KEY'])
        # The token names the company; the consumer names the year (or gets the
        # current one). A BadPeriodError is a ValueError → 400 below.
        payload, _ = _trial_balance_payload_for_user(user_id, **_requested_period(user_id))
        response = jsonify(payload)
        response.headers['Cache-Control'] = 'no-store'
        return response
    except SignatureExpired:
        return jsonify({'error': 'Share link has expired. Generate a new link from Analee.'}), 410
    except BadSignature:
        return jsonify({'error': 'Invalid share link.'}), 403
    except tb_approval.ApprovalRequired as exc:
        # Checked at fetch time too, so a link minted earlier cannot hand over
        # figures that were changed, or never approved, since.
        return jsonify({'error': str(exc), 'approval_required': True}), 403
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as e:
        logger.error(f"Error serving shared trial balance: {str(e)}")
        return jsonify({'error': 'Could not load trial balance.'}), 500


@reports.route('/financial-position')
@login_required
def financial_position():
    """Display statement of financial position"""
    try:
        try:
            company_settings = require_company_settings(current_user.id)
        except ValueError as exc:
            bounced = configuration_redirect(exc)
            if bounced:
                return bounced
            raise

        # Get the earliest and latest transaction dates
        date_range = db.session.query(
            func.min(Transaction.date).label('min_date'),
            func.max(Transaction.date).label('max_date')
        ).filter(Transaction.user_id == current_user.id).first()

        # Set default dates if no transactions exist
        min_date = date_range.min_date or datetime.now()
        max_date = date_range.max_date or datetime.now()

        # Get available financial years based on data range
        financial_years = set()
        transactions = Transaction.query.filter_by(user_id=current_user.id).all()
        for t in transactions:
            if t.date.month > company_settings.financial_year_end:
                financial_years.add(t.date.year)
            else:
                financial_years.add(t.date.year - 1)
        financial_years = sorted(list(financial_years))

        # Default to current financial year if none selected
        if not financial_years:
            current_date = datetime.now()
            if current_date.month > company_settings.financial_year_end:
                financial_years = [current_date.year]
            else:
                financial_years = [current_date.year - 1]

        # Determine filtering mode and dates
        period_type = request.args.get('period_type', 'fy')
        selected_fy = None

        if period_type == 'custom':
            # Custom period filtering
            from_date = request.args.get('from_date')
            to_date = request.args.get('to_date')

            if from_date:
                from_date = datetime.strptime(from_date, '%Y-%m-%d').date()
            else:
                from_date = min_date

            if to_date:
                to_date = datetime.strptime(to_date, '%Y-%m-%d').date()
            else:
                to_date = max_date
            display_start, display_end = from_date, to_date
        else:
            # Financial year filtering
            selected_fy = request.args.get('financial_year')
            if selected_fy:
                selected_fy = int(selected_fy)
            else:
                selected_fy = max(financial_years)

            fy_bounds = _financial_year_bounds(company_settings, selected_fy)
            to_date = fy_bounds['end_exclusive']
            display_start = fy_bounds['start'].date()
            display_end = fy_bounds['end_inclusive'].date()

        from services.tb_workspace_metrics import trial_balance_metrics_for_fy
        tb_suspense_liability = 0.0
        tb_suspense_asset = 0.0
        tb_suspense_name = SUSPENSE_NAME
        if selected_fy is not None:
            tb_metrics = trial_balance_metrics_for_fy(
                current_user.id, company_settings, selected_fy,
            )
            tb_suspense_liability = tb_metrics.get('suspense_liability', 0.0)
            tb_suspense_asset = tb_metrics.get('suspense_asset', 0.0)
            tb_suspense_name = tb_metrics.get('suspense_name', SUSPENSE_NAME)

        accounts = Account.query.filter_by(user_id=current_user.id).all()
        fp_accounts = accounts
        if selected_fy is not None:
            # FY view: TB open-suspense rows below replace the ca.900.000 GL line.
            fp_accounts = [a for a in accounts if a.link != SUSPENSE_LINK]

        tb_amounts_by_link = {}
        tb_bank_balances_by_link = {}
        try:
            ctx = load_trial_balance(current_user.id, as_at=display_end)
            for row in ctx.rows:
                tb_amounts_by_link[row.link] = float(row.amount)
            accounts_by_link = {a.link: a for a in fp_accounts}
            for link, amount in tb_amounts_by_link.items():
                acct = accounts_by_link.get(link)
                if acct is not None and _account_category(acct) == ASSET_CATEGORY \
                        and _link_is_bank(link):
                    tb_bank_balances_by_link[link] = amount
        except ValueError:
            pass

        asset_accounts, liability_accounts, total_assets, total_liabilities = (
            build_financial_position_accounts(
                current_user.id,
                fp_accounts,
                to_date,
                tb_amounts_by_link=tb_amounts_by_link,
                tb_bank_balances_by_link=tb_bank_balances_by_link,
            ))

        # FY only: open-suspense side rows from metrics replace the ca.900.000 GL
        # line (excluded above). Custom keeps ca.900.000 in the builder at the
        # signed TB figure — no second suspense row appended here.
        if selected_fy is not None:
            if tb_suspense_asset:
                asset_accounts.append(
                    {'name': tb_suspense_name, 'balance': tb_suspense_asset})
                total_assets += tb_suspense_asset
            if tb_suspense_liability:
                liability_accounts.append(
                    {'name': tb_suspense_name, 'balance': tb_suspense_liability})
                total_liabilities += tb_suspense_liability

        return render_template('reports/financial_position.html',
                             start_date=display_start,
                             end_date=display_end,
                             min_date=min_date,
                             max_date=max_date,
                             financial_years=financial_years,
                             current_fy=selected_fy,
                             asset_accounts=asset_accounts,
                             liability_accounts=liability_accounts,
                             total_assets=total_assets,
                             total_liabilities=total_liabilities)

    except Exception as e:
        logger.error(f"Error generating financial position: {str(e)}")
        flash('Error generating financial position statement')
        return redirect(url_for('main.dashboard'))

@reports.route('/income-statement')
@login_required
def income_statement():
    """Display income statement"""
    try:
        try:
            company_settings = require_company_settings(current_user.id)
        except ValueError as exc:
            bounced = configuration_redirect(exc)
            if bounced:
                return bounced
            raise

        # Get the earliest and latest transaction dates
        date_range = db.session.query(
            func.min(Transaction.date).label('min_date'),
            func.max(Transaction.date).label('max_date')
        ).filter(Transaction.user_id == current_user.id).first()

        # Set default dates if no transactions exist
        min_date = date_range.min_date or datetime.now()
        max_date = date_range.max_date or datetime.now()

        # Get available financial years based on data range
        financial_years = set()
        transactions = Transaction.query.filter_by(user_id=current_user.id).all()
        for t in transactions:
            if t.date.month > company_settings.financial_year_end:
                financial_years.add(t.date.year)
            else:
                financial_years.add(t.date.year - 1)
        financial_years = sorted(list(financial_years))

        # Default to current financial year if none selected
        if not financial_years:
            current_date = datetime.now()
            if current_date.month > company_settings.financial_year_end:
                financial_years = [current_date.year]
            else:
                financial_years = [current_date.year - 1]

        # Determine filtering mode and dates
        period_type = request.args.get('period_type', 'fy')
        selected_fy = None

        if period_type == 'custom':
            # Custom period filtering
            from_date = request.args.get('from_date')
            to_date = request.args.get('to_date')

            if from_date:
                from_date = datetime.strptime(from_date, '%Y-%m-%d').date()
            else:
                from_date = min_date

            if to_date:
                to_date = datetime.strptime(to_date, '%Y-%m-%d').date()
            else:
                to_date = max_date
            display_start, display_end = from_date, to_date
        else:
            # Financial year filtering
            selected_fy = request.args.get('financial_year')
            if selected_fy:
                selected_fy = int(selected_fy)
            else:
                selected_fy = max(financial_years)

            fy_bounds = _financial_year_bounds(company_settings, selected_fy)
            from_date = fy_bounds['start']
            to_date = fy_bounds['end_exclusive']
            display_start = from_date.date()
            display_end = fy_bounds['end_inclusive'].date()

        # Get accounts with their transactions for the period
        accounts = Account.query.filter_by(user_id=current_user.id).all()

        # Initialize income and expense accounts with balances
        income_accounts = []
        expense_accounts = []
        total_income = 0
        total_expenses = 0

        # Movement inside the period only — an income statement reports a
        # period's trading, never a carried-forward total.
        movements = _account_totals([a.id for a in accounts], to_date,
                                    start_date=from_date)

        for account in accounts:
            balance, entries = movements.get(account.id, (0, 0))
            if not entries:
                # Did not trade in this period, so it has nothing to report.
                continue

            # Single-legged rows carry the bank's own sign: a receipt is
            # positive, a payment negative. Each total is the sum of the rows
            # actually DISPLAYED — the old code displayed abs(balance) but added
            # only same-signed accounts, so a refund-heavy income account or a
            # supplier credit could show on the page yet be absent from the
            # total. Netting it is also the correct answer: a credit note
            # reduces income, it does not vanish.
            if _account_category(account) == INCOME_CATEGORY:
                income_accounts.append({'name': account.name, 'balance': balance})
                total_income += balance
            elif _account_category(account) == EXPENSE_CATEGORY:
                # Show spend as a positive figure.
                expense_accounts.append({'name': account.name, 'balance': -balance})
                total_expenses += -balance

        return render_template('reports/income_statement.html',
                            start_date=display_start,
                            end_date=display_end,
                            min_date=min_date,
                            max_date=max_date,
                            financial_years=financial_years,
                            current_fy=selected_fy,
                            income_accounts=income_accounts,
                            expense_accounts=expense_accounts,
                            total_income=total_income,
                            total_expenses=total_expenses)

    except Exception as e:
        logger.error(f"Error generating income statement: {str(e)}")
        flash('Error generating income statement')
        return redirect(url_for('main.dashboard'))
