"""Main application routes including core functionality"""
import logging
import os
import pandas as pd
from datetime import datetime
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, jsonify
from flask_login import current_user, login_required, logout_user
from sqlalchemy import text
from werkzeug.utils import secure_filename
from flask_wtf import FlaskForm
from wtforms import FileField, SelectField, SubmitField
from wtforms.validators import DataRequired
from datetime import datetime
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from models import Transaction
from bank_statements.services import BankStatementService
from utils.date_parsing import parse_statement_date_or_raise
from predictive_features import PredictiveFeatures
from config import CLAUDE_MODEL
from ai_utils import predict_account as ai_predict_account


from models import (
    db, User, CompanySettings, Account, Transaction,
    UploadedFile, Entity,
    AlertHistory, AlertConfiguration, FinancialGoal,
    FinancialRecommendation, RiskAssessment,
    BankStatementUpload, HistoricalData,
)
from forms.company import CompanySettingsForm
from services.analyze_list_page import file_summaries_for_analyze_list
from services.analyze_processing import (
    ANALYZE_PAGE_SIZE,
    count_file_transactions,
    count_unprocessed_transactions,
    get_file_for_user,
    get_paginated_transactions,
    has_real_account_assignment,
    process_transaction_batch,
    provenance_summary,
    save_analyze_form_transactions,
    transaction_needs_processing,
)
from services.chart_of_accounts import set_entity_for_user, seed_entities, seed_admin_charts
from services.entity_chart_rules import (
    EntityChangeBlocked,
    ENTITY_CHANGE_LOCKED_MESSAGE,
    apply_entity_change,
    provision_chart_if_missing,
    user_has_posted_transactions,
)
from services.entity_chart_schema import (
    ensure_company_settings_schema,
    ensure_entity_chart_schema,
    prepare_subscriber_chart_access,
)
from services.company_settings_access import (
    configuration_error_message,
    configuration_redirect,
    require_company_settings,
)
from ai_insights import FinancialInsightsGenerator
from maintenance_monitor import MaintenanceMonitor
from alert_system import AlertSystem
from anomaly_detection import AnomalyDetectionService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UploadForm(FlaskForm):
    """Form for handling file uploads with CSRF protection"""
    account = SelectField('Bank Account', validators=[DataRequired()],
                         description='Select the bank account for this statement')
    file = FileField('Statement File', validators=[DataRequired()])
    submit = SubmitField('Upload')

    def __init__(self, *args, **kwargs):
        """Initialize form with user's bank accounts"""
        super(UploadForm, self).__init__(*args, **kwargs)
        if current_user.is_authenticated:
            try:
                accounts = Account.query.filter(
                    Account.user_id == current_user.id,
                    #Account.link.like('ca.810%'),
                    #Account.is_active == True
                ).order_by(Account.link).all()

                logger.info(f"Found {len(accounts)} active bank accounts for user {current_user.id}")
                self.account.choices = [(str(acc.id), f"{acc.link} - {acc.name}") 
                                     for acc in accounts]

                if not self.account.choices:
                    logger.warning(f"No active bank accounts found for user {current_user.id}")
            except Exception as e:
                logger.error(f"Error loading bank accounts: {str(e)}")
                self.account.choices = []

main = Blueprint('main', __name__)

@main.route('/')
def index():
    """Root route - redirects to appropriate dashboard based on authentication status"""
    try:
        if current_user.is_authenticated:
            if current_user.is_deleted:
                logout_user()
                flash('This account has been deleted. Please contact support to restore your account.', 'error')
                return redirect(url_for('auth.login'))

            if current_user.is_admin:
                return redirect(url_for('admin.dashboard'))
            return redirect(url_for('main.dashboard'))

        return redirect(url_for('auth.login'))
    except Exception as e:
        logger.error(f"Error in index route: {str(e)}")
        return redirect(url_for('auth.login'))

@main.route('/entitlement-required')
def entitlement_required():
    """Friendly notice shown when the Analee entitlement gate blocks a user.

    Analee access requires either a Practice Club membership or an Accountants /
    Analee subscription (see ``entitlement.analee_entitled``). This page explains
    that and offers the next steps. Public (no ``login_required``) so a gated
    user is never trapped in a redirect loop.
    """
    return render_template('entitlement_required.html')


def _dashboard_financial_years(user_id, company_settings):
    """The financial years this user's transactions fall in, as start years.

    Same convention as the reports' ``financial_year=`` selector (cashbook,
    income statement): for a December year-end the year IS the calendar year;
    otherwise it is the year the financial year starts in. Without company
    settings the dashboard falls back to calendar years. The year containing
    today is always offered, so a new user still sees a selected year.
    """
    fy_end = company_settings.financial_year_end if company_settings else 12

    def start_year(d):
        if fy_end == 12:
            return d.year
        return d.year if d.month > fy_end else d.year - 1

    years = {start_year(row[0]) for row in db.session.query(Transaction.date)
             .filter(Transaction.user_id == user_id).distinct() if row[0]}
    years.add(start_year(datetime.now()))
    return sorted(years), fy_end, start_year


@main.route('/dashboard')
@login_required
def dashboard():
    # Get current month's transactions
    current_month = datetime.now().month
    current_year = datetime.now().year

    # The financial-year cards. Before 2026-09-28 the template asked for
    # financial_years / current_year / transaction_count and the route passed
    # none of them, so the year selector was empty and Transaction Count blank,
    # while Income/Expenses (labelled "For current financial year") summed the
    # current calendar MONTH only.
    company_settings = CompanySettings.query.filter_by(user_id=current_user.id).first()
    financial_years, fy_end, start_year_of = _dashboard_financial_years(
        current_user.id, company_settings)
    selected_fy = request.args.get('financial_year', type=int)
    if selected_fy is None or selected_fy not in financial_years:
        from services.workspace_fy import default_fy_start_year
        selected_fy = default_fy_start_year(current_user.id, company_settings)
    from reports.routes import _financial_year_bounds
    from models import transaction_in_financial_period

    fy_bounds = _financial_year_bounds(company_settings, selected_fy)
    fy_start = fy_bounds['start']
    fy_finish = fy_bounds['end_exclusive']
    fy_end_date = fy_bounds['end_inclusive']

    from services.tb_workspace_metrics import trial_balance_metrics_for_fy
    tb_metrics = trial_balance_metrics_for_fy(
        current_user.id, company_settings, selected_fy)

    fy_transactions = Transaction.query.filter(
        Transaction.user_id == current_user.id,
        transaction_in_financial_period(Transaction.date, fy_start, fy_finish),
    ).order_by(Transaction.date.desc()).all()

    total_income = tb_metrics['total_income']
    total_expenses = tb_metrics['total_expenses']
    financial_year_labels = {
        y: (f'FY {y}' if fy_end == 12 else f'FY {y}/{y + 1}') for y in financial_years
    }
    
    # Get last 6 months labels and data
    monthly_labels = []
    monthly_income = []
    monthly_expenses = []
    
    for i in range(5, -1, -1):
        month = (current_month - i) if current_month > i else (12 - (i - current_month))
        year = current_year if current_month > i else current_year - 1
        month_name = datetime(year, month, 1).strftime('%B')
        monthly_labels.append(month_name)
        
        month_transactions = Transaction.query.filter(
            Transaction.user_id == current_user.id,
            func.extract('month', Transaction.date) == month,
            func.extract('year', Transaction.date) == year
        ).all()
        
        income = sum(t.amount for t in month_transactions if t.amount > 0)
        expenses = sum(abs(t.amount) for t in month_transactions if t.amount < 0)
        monthly_income.append(income)
        monthly_expenses.append(expenses)
    
    # Expense distribution for the selected year, per account (the chart's
    # data — the canvas existed but nothing ever drew on it, QA 2026-09-28).
    expense_by_account = {}
    for t in fy_transactions:
        if t.amount < 0:
            name = t.account.name if t.account else 'Not yet categorised'
            expense_by_account[name] = expense_by_account.get(name, 0.0) + abs(float(t.amount))
    category_pairs = sorted(expense_by_account.items(), key=lambda kv: kv[1], reverse=True)[:8]
    category_labels = [k for k, _ in category_pairs]
    category_totals = [round(v, 2) for _, v in category_pairs]

    return render_template('dashboard.html',
        total_income=total_income,
        total_expenses=total_expenses,
        dashboard_tb_totals_available=tb_metrics.get('ctx') is not None,
        monthly_labels=monthly_labels,
        monthly_income=[float(v) for v in monthly_income],
        monthly_expenses=[float(v) for v in monthly_expenses],
        category_labels=category_labels,
        category_totals=category_totals,
        transactions=fy_transactions[:20],
        transaction_count=len(fy_transactions),
        financial_years=financial_years,
        financial_year_labels=financial_year_labels,
        current_year=selected_fy,
        fy_start=fy_start,
        fy_end_date=fy_end_date,
        company_name=company_settings.company_name if company_settings else '',
    )


def _settings_page_context(user_id, form_values=None, form_error=None):
    from utils.chart_form_choices import CHART_CATEGORIES, CHART_SUBCATEGORIES
    return {
        'accounts': Account.query.filter_by(user_id=user_id, is_active=True).all(),
        'chart_categories': CHART_CATEGORIES,
        'chart_subcategories': CHART_SUBCATEGORIES,
        'form_values': form_values or {},
        'form_error': form_error,
    }


def _duplicate_chart_link_message(link: str) -> str:
    return (
        f'An account with link {link} already exists on your chart of accounts. '
        'Choose a different link, or click Edit on that account in the list below '
        'to change its name or category.'
    )


@main.route('/company/switch/<int:target_user_id>', methods=['POST'])
@login_required
def company_switch(target_user_id):
    """Switch company/workspace within existing entitlements only (Work #11006)."""
    from services.company_switcher import perform_company_switch
    return perform_company_switch(target_user_id)


@main.route('/profile', methods=['GET', 'POST'])
@login_required
def user_profile():
    """Own-profile preferences and read-only identity (Work #11018)."""
    from forms.profile import UserProfileForm
    from services.user_profile import (
        apply_profile_preferences,
        identity_fields_unchanged,
        profile_display,
    )

    user = db.session.get(User, current_user.id)
    if user is None or user.is_deleted:
        flash('Profile is not available for this session.', 'error')
        return redirect(url_for('main.dashboard'))

    form = UserProfileForm()
    if request.method == 'POST':
        if not identity_fields_unchanged(user, request.form):
            flash(
                'Account identity and status cannot be changed on this page.',
                'error',
            )
            return redirect(url_for('main.user_profile'))
        if form.validate_on_submit():
            apply_profile_preferences(
                autoprocess_on_import=bool(form.autoprocess_on_import.data),
            )
            flash('Profile updated.', 'success')
            return redirect(url_for('main.user_profile'))
        flash('Nothing was saved. Please try again.', 'error')

    form.autoprocess_on_import.data = bool(user.autoprocess_on_import)
    prof = profile_display(user)
    return render_template(
        'profile.html',
        form=form,
        profile=prof,
    )


@main.route('/settings', methods=['GET', 'POST'])
@login_required
def settings():
    """Protected Chart of Accounts management"""
    form_values = {}
    try:
        if not prepare_subscriber_chart_access():
            flash(
                'Chart of accounts is temporarily unavailable. Please try again shortly.',
                'warning',
            )
            return redirect(url_for('main.dashboard'))

        if request.method == 'POST':
            form_values = {
                'link': request.form.get('link', ''),
                'name': request.form.get('name', ''),
                'category': request.form.get('category', ''),
                'sub_category': request.form.get('sub_category', ''),
                'account_code': request.form.get('account_code', ''),
            }
            link = (form_values['link'] or '').strip()
            form_values['link'] = link
            if Account.query.filter_by(
                    user_id=current_user.id, link=link).first():
                msg = _duplicate_chart_link_message(link)
                flash(msg, 'error')
                return render_template(
                    'settings.html',
                    **_settings_page_context(
                        current_user.id, form_values, form_error=msg),
                ), 200

            account = Account(
                link=link,
                name=form_values['name'],
                category=form_values['category'],
                sub_category=form_values.get('sub_category', ''),
                account_code=form_values.get('account_code', ''),
                user_id=current_user.id
            )
            try:
                db.session.add(account)
                db.session.commit()
                flash('Account added successfully', 'success')
                logger.info(f'New account added: {account.name}')
                form_values = {}
            except IntegrityError:
                db.session.rollback()
                msg = _duplicate_chart_link_message(link)
                flash(msg, 'error')
                return render_template(
                    'settings.html',
                    **_settings_page_context(
                        current_user.id, form_values, form_error=msg),
                ), 200

        # Auto-provision when user has an entity but no accounts yet (post-deploy).
        company = CompanySettings.query.filter_by(user_id=current_user.id).first()
        if company and company.entity_id:
            if Account.query.filter_by(user_id=current_user.id).count() == 0:
                try:
                    provision_chart_if_missing(current_user.id)
                except Exception as prov_exc:
                    logger.warning(
                        'Auto chart provision on settings failed: %s', prov_exc
                    )
                    db.session.rollback()

        return render_template(
            'settings.html',
            **_settings_page_context(current_user.id, form_values),
        )
    except Exception as e:
        logger.exception('Error in settings route: %s', e)
        db.session.rollback()
        flash('Error accessing Chart of Accounts', 'error')
        return redirect(url_for('main.dashboard'))

@main.route('/settings/import-charts', methods=['GET'])
@login_required
def import_chart_of_accounts():
    if not prepare_subscriber_chart_access():
        flash('Could not import Chart of Accounts. Please try again.', 'error')
        return redirect(url_for('main.settings'))
    settings = CompanySettings.query.filter_by(user_id=current_user.id).first()
    if not settings or not settings.entity_id:
        flash('Choose your entity type in Company Settings first.', 'warning')
        return redirect(url_for('main.company_settings'))
    try:
        added = provision_chart_if_missing(current_user.id)
        flash(
            f'Chart of Accounts updated — {added} account(s) available for your entity.',
            'success',
        )
    except Exception as exc:
        logger.error('import_chart_of_accounts failed: %s', exc)
        flash('Could not import Chart of Accounts. Please try again.', 'error')
        db.session.rollback()
    return redirect(url_for('main.settings'))


def _display_optional_company_value(value):
    """Optional CompanySettings fields: SQL NULL and legacy literal 'None' → empty."""
    if value is None or value == 'None':
        return ''
    return value or ''


@main.route('/company-settings', methods=['GET', 'POST'])
@login_required
def company_settings():
    """Handle company settings with CSRF protection"""
    try:
        if not prepare_subscriber_chart_access():
            flash(
                'Chart of accounts is temporarily unavailable. '
                'If this persists, contact support.',
                'warning',
            )
        ensure_company_settings_schema()
        ensure_entity_chart_schema()
        seed_entities()
        entities = Entity.query.order_by(Entity.name).all()
        entity_choices = [(e.id, e.name) for e in entities]

        form = CompanySettingsForm()
        form.entity_id.choices = entity_choices
        settings = CompanySettings.query.filter_by(user_id=current_user.id).first()

        if request.method == 'POST' and form.validate_on_submit():
            try:
                new_entity_id = form.entity_id.data
                if settings and settings.entity_id and settings.entity_id != new_entity_id:
                    if user_has_posted_transactions(current_user.id):
                        flash(ENTITY_CHANGE_LOCKED_MESSAGE, 'error')
                        return redirect(url_for('main.company_settings'))

                if not settings:
                    settings = CompanySettings(
                        user_id=current_user.id,
                        company_name=form.company_name.data,
                        financial_year_end=int(form.financial_year_end.data),
                    )
                    db.session.add(settings)

                settings.company_name = form.company_name.data
                settings.registration_number = (form.registration_number.data or '').strip()
                settings.tax_number = (form.tax_number.data or '').strip()
                settings.vat_number = (form.vat_number.data or '').strip()
                settings.address = (form.address.data or '').strip()
                settings.financial_year_end = int(form.financial_year_end.data)
                current_user.autoprocess_on_import = bool(form.autoprocess_on_import.data)
                db.session.flush()

                added, chart_rebuilt = apply_entity_change(current_user.id, new_entity_id)
                if chart_rebuilt:
                    flash(
                        f'Entity type updated and chart of accounts refreshed ({added} account(s)).',
                        'success',
                    )
                elif added:
                    flash(
                        f'Company settings updated. Chart of accounts provisioned '
                        f'({added} new account(s) added).',
                        'success',
                    )
                else:
                    flash('Company settings updated.', 'success')
                flash('Next: upload a bank statement (CSV or Excel).', 'info')
                return redirect(url_for('bank_statements.upload'))

            except EntityChangeBlocked as exc:
                flash(str(exc), 'error')
                db.session.rollback()
            except Exception as e:
                logger.error(f'Error updating company settings: {str(e)}')
                flash('Error updating company settings', 'error')
                db.session.rollback()
        elif request.method == 'POST':
            # A failed check used to reload the page with no message and the
            # typed values replaced by the saved ones (2026-09-30).
            problems = []
            for name, errs in form.errors.items():
                if name == 'csrf_token':
                    problems.append('your session expired — reload the page and try again')
                    continue
                label = getattr(getattr(form, name, None), 'label', None)
                problems.extend(f"{label.text if label else name}: {e}" for e in errs)
            flash('Nothing was saved. Please fix: ' + '; '.join(problems or ['the highlighted fields']), 'error')

        if settings:
            form.company_name.data = settings.company_name
            form.registration_number.data = _display_optional_company_value(
                settings.registration_number)
            form.tax_number.data = _display_optional_company_value(settings.tax_number)
            form.vat_number.data = _display_optional_company_value(settings.vat_number)
            form.address.data = _display_optional_company_value(settings.address)
            if settings.financial_year_end is not None:
                form.financial_year_end.data = str(settings.financial_year_end)
            if settings.entity_id:
                form.entity_id.data = settings.entity_id

        fresh_user = User.query.get(current_user.id)
        form.autoprocess_on_import.data = bool(
            fresh_user and fresh_user.autoprocess_on_import
        )

        months = [
            (1, 'January'), (2, 'February'), (3, 'March'),
            (4, 'April'), (5, 'May'), (6, 'June'),
            (7, 'July'), (8, 'August'), (9, 'September'),
            (10, 'October'), (11, 'November'), (12, 'December')
        ]

        return render_template(
            'company_settings.html',
            form=form,
            settings=settings,
            months=months,
            entity_change_locked=user_has_posted_transactions(current_user.id),
            entity_change_locked_message=ENTITY_CHANGE_LOCKED_MESSAGE,
        )
    except Exception as e:
        logger.exception('company_settings page failed: %s', e)
        flash('Error loading company settings. Please try again.', 'error')
        return redirect(url_for('main.dashboard'))

@main.route('/analyze')
@login_required
def analyze_list():
    """Show list of files available for analysis"""
    try:
        file_summaries = file_summaries_for_analyze_list(current_user.id)
        return render_template('analyze_list.html', file_summaries=file_summaries)
    except Exception as e:
        logger.error(f"Error loading files for analysis: {str(e)}")
        flash('Error loading files', 'error')
        return redirect(url_for('bank_statements.upload'))

@main.route('/analyze/<int:file_id>', methods=['GET', 'POST'])
@login_required
def analyze(file_id):
    """Analyze file transactions in manageable pages (10 rows at a time)."""
    logger.info(f"Starting analysis for file_id: {file_id} for user {current_user.id}")
    page = request.args.get('page', 1, type=int)

    try:
        file = get_file_for_user(file_id, current_user.id)
        if not file:
            flash('File not found or unauthorized access')
            return redirect(url_for('main.analyze_list'))

        total_count = count_file_transactions(file_id, current_user.id)
        if total_count == 0:
            flash(
                'No transactions found for this file. Re-upload using Date plus Amount '
                'or Debit/Credit columns, then analyze again.',
                'warning',
            )
            return redirect(url_for('bank_statements.upload'))

        if request.method == 'POST':
            page = request.form.get('page', page, type=int)
            saved = save_analyze_form_transactions(current_user.id, request.form)
            flash(f'Saved changes for {saved} transaction(s).', 'success')
            return redirect(url_for('main.analyze', file_id=file_id, page=page))

        # Exceptions view (Festus 2026-08-27): ?view=exceptions shows ONLY the
        # rows that still need an account/explanation after a whole-statement
        # pass — additive, default is the full list exactly as before.
        exceptions_view = request.args.get('view') == 'exceptions'
        # ?view=ai shows only what the machine wrote, so its output can be
        # spot-checked without wading through rows a person already decided.
        ai_view = request.args.get('view') == 'ai'
        transactions, total_count, total_pages = get_paginated_transactions(
            file_id,
            current_user.id,
            page,
            ANALYZE_PAGE_SIZE,
            only_unprocessed=exceptions_view,
            only_ai_written=ai_view,
        )
        page = min(max(1, page), total_pages)

        accounts = Account.query.filter_by(
            user_id=current_user.id,
            is_active=True,
        ).all()

        unprocessed_count = count_unprocessed_transactions(file_id, current_user.id)
        transaction_insights = {
            transaction.id: {
                'needs_processing': transaction_needs_processing(transaction),
                'has_ledger_account': has_real_account_assignment(transaction),
            }
            for transaction in transactions
        }

        return render_template(
            'analyze.html',
            file=file,
            transactions=transactions,
            accounts=accounts,
            transaction_insights=transaction_insights,
            unprocessed_count=unprocessed_count,
            total_count=total_count,
            page=page,
            total_pages=total_pages,
            per_page=ANALYZE_PAGE_SIZE,
            ai_available=True,
            exceptions_view=exceptions_view,
            ai_view=ai_view,
            provenance=provenance_summary(file_id, current_user.id),
        )

    except Exception as e:
        logger.error(f"Error in analyze route: {str(e)}")
        logger.exception("Full analyze route error:")
        flash('Error loading transaction data')
        return redirect(url_for('main.analyze_list'))


@main.route('/api/analyze/<int:file_id>/client-link')
@login_required
def analyze_client_link(file_id):
    """Signed URL for the business owner to explain transactions (no login)."""
    from services.client_explanation import queue_counts
    uploaded = get_file_for_user(file_id, current_user.id)
    if not uploaded:
        return jsonify({'error': 'File not found'}), 404
    from client_explain_routes import build_client_explain_url
    remaining, _total = queue_counts(file_id, current_user.id)
    return jsonify({
        'url': build_client_explain_url(file_id, current_user.id),
        'remaining': remaining,
    })


@main.route('/api/analyze/<int:file_id>/process-batch', methods=['POST'])
@login_required
def analyze_process_batch(file_id):
    """Process unassigned transactions in small batches with AI suggestions."""
    try:
        file = get_file_for_user(file_id, current_user.id)
        if not file:
            return jsonify({'error': 'File not found'}), 404

        data = request.get_json(silent=True) or {}
        offset = data.get('offset', 0)
        batch_size = data.get('batch_size', ANALYZE_PAGE_SIZE)

        result = process_transaction_batch(
            file_id=file_id,
            user_id=current_user.id,
            offset=offset,
            batch_size=batch_size,
        )
        return jsonify(result)

    except Exception as e:
        logger.error(f"Error in batch analyze processing: {str(e)}")
        db.session.rollback()
        return jsonify({'error': str(e)}), 500
    
    
def _save_accountant_explanation(transaction, text):
    """A person's edit on the Analyze page: recorded as theirs (so the row stops
    saying "Analee"), and never over an explanation the client wrote — the same
    rule every other accountant path already follows (2026-09-30).
    Returns (saved, reason)."""
    from services.client_explanation import (
        CLIENT_SOURCES, SOURCE_ACCOUNTANT, save_explanation)
    if not (text or '').strip():
        if (transaction.explanation_source or '') in CLIENT_SOURCES:
            return False, 'client_locked'
        transaction.explanation = ''
        # Column is NOT NULL (models.Transaction default ''); None → 500 on commit.
        transaction.explanation_source = ''
        return True, 'cleared'
    return save_explanation(transaction, text, SOURCE_ACCOUNTANT)


CLIENT_LOCKED_MESSAGE = ("Your client explained this line, so their explanation "
                         "was kept.")


@main.route('/analyze/save-transaction/<int:transaction_id>', methods=['POST'])
@login_required
def save_transaction(transaction_id):
    """Save transaction details with enhanced error handling"""
    try:
        data = request.get_json() or {}
        # request.get_json() returns a plain dict, and dict.get() takes no
        # keyword arguments — `data.get('account_id', type=int)` raised
        # TypeError on EVERY call, so this endpoint 500'd every time an
        # accountant changed the account dropdown. The JS catch only logged to
        # the console, so the edit was lost with no visible error.
        try:
            account_id = int(data.get('account_id'))
        except (TypeError, ValueError):
            account_id = None
        explanation = (data.get('explanation') or '').strip()

        if not account_id:
            return jsonify({'error': 'Account is required'}), 400

        transaction = Transaction.query.filter_by(
            id=transaction_id,
            user_id=current_user.id
        ).first()

        if not transaction:
            return jsonify({'error': 'Transaction not found'}), 404

        # The filter above scopes the TRANSACTION, not the ACCOUNT: an id from
        # another user's chart was stored as sent (2026-09-30). Every other
        # path that sets an account already refuses one that is not the user's.
        account = Account.query.filter_by(id=account_id, user_id=current_user.id).first()
        if account is None:
            logger.warning("save_transaction refused account %s: not user %s's",
                           account_id, current_user.id)
            return jsonify({'error': 'That account is not in your chart of accounts'}), 400

        transaction.account_id = account.id
        saved, reason = _save_accountant_explanation(transaction, explanation)
        db.session.commit()

        return jsonify({
            'success': True,
            'message': ('Transaction details saved successfully' if saved
                        else 'Account saved. ' + CLIENT_LOCKED_MESSAGE),
        })

    except Exception as e:
        logger.error(f"Error saving transaction: {str(e)}")
        db.session.rollback()
        return jsonify({'error': 'Not saved — please try again.'}), 500

@main.route('/analyze/<int:file_id>/similar-rows/<int:transaction_id>', methods=['GET'])
@login_required
def fanout_preview(file_id, transaction_id):
    """Rows on this statement that share a payee with the given row.

    Preview only — nothing is written. Rows a person already decided are
    excluded, so the accountant is never offered the chance to overwrite
    someone's considered judgement.
    """
    try:
        from services.accountant_fanout import find_matching_rows, serialize_rows

        found = find_matching_rows(file_id, current_user.id, transaction_id)
        if found['source'] is None:
            return jsonify({'success': False, 'error': 'Transaction not found'}), 404

        return jsonify({
            'success': True,
            'key': found['key'],
            'count': len(found['rows']),
            'rows': serialize_rows(found['rows']),
        })
    except Exception as e:
        logger.error(f"Error finding rows to fan out to: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


@main.route('/analyze/<int:file_id>/apply-to-similar', methods=['POST'])
@login_required
def fanout_apply(file_id):
    """Apply one decision (account and/or explanation) to the chosen rows."""
    try:
        from services.accountant_fanout import apply_to_rows

        data = request.get_json() or {}
        ids = data.get('transaction_ids') or []
        if not isinstance(ids, list) or not ids:
            return jsonify({'success': False, 'error': 'No rows selected'}), 400

        result = apply_to_rows(
            file_id=file_id,
            user_id=current_user.id,
            transaction_ids=ids,
            account_id=data.get('account_id'),
            explanation=data.get('explanation') or '',
        )
        return jsonify({'success': True, **result})
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error applying to similar rows: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


@main.route('/analyze/similar-transactions', methods=['POST'])
@login_required
def find_similar_transactions_api():
    """ERF: Find similar transactions based on description and explanation"""
    try:
        data = request.get_json()
        description = data.get('description', '').strip()
        explanation = data.get('explanation', '').strip()

        if not description:
            return jsonify({'error': 'Description is required'}), 400

        predictor = PredictiveFeatures()
        result = predictor.find_similar_transactions(
            description,
            explanation,
            user_id=current_user.id,
        )

        similar_transactions = (
            result.get('similar_transactions', [])
            if isinstance(result, dict)
            else []
        )

        return jsonify({
            'success': True,
            'similar_transactions': similar_transactions,
        })

    except Exception as e:
        logger.error(f"Error finding similar transactions: {str(e)}")
        return jsonify({'error': str(e)}), 500

# --- ASF degradation guard (boundary only — the frozen engine is untouched) ---
#
# When the AI call cannot be made or fails, the frozen engine falls back to
# `_basic_account_matching`: raw character similarity between
# "<description> - <explanation>" and "<account name> <category>". On a real
# statement line the user's explanation is a fifth of that string, so the
# comparison is dominated by the bank's own reference text and the winner is
# effectively noise — Festus's 2026-09-03 report: explanation "Bank charges",
# suggestion "Patents and Trademarks - Amortisation, 42% match", while a
# "Bank Charges" account existed. It returns success=True with a confidence
# number, so it LOOKS like an answer. That is worse than no answer.
#
# We detect that state at the boundary and decline. Three doors, all closed:
#   1. no API key configured at all;
#   2. a key is present but the client did not construct (the engine logs
#      "AI client initialized successfully" regardless — it cannot be trusted,
#      so we check the client itself rather than the log);
#   3. the engine answered, but with its fallback rather than the AI.
#
# Search, Recall and manual selection never needed the AI and are unaffected.
_ASF_FALLBACK_MARKER = 'Best text match with account name and category'

_ASF_OFFLINE_MESSAGE = (
    'AI account suggestions are offline right now, so no suggestion is shown '
    'rather than a guessed one. Use the search box, a recalled similar '
    'transaction, or pick the account manually — your saved rules and locked '
    'items are unaffected.'
)


def _asf_is_degraded(suggestion):
    """True if this result came from the crude text-matching fallback."""
    if not isinstance(suggestion, dict):
        return False
    reasoning = suggestion.get('reasoning')
    if isinstance(reasoning, (list, tuple)):
        reasoning = ' | '.join(str(part) for part in reasoning)
    return _ASF_FALLBACK_MARKER in (reasoning or '')


@main.route('/analyze/suggest-account', methods=['POST'])
@login_required
def suggest_account():
    """ASF: Suggest account based on description and explanation"""
    try:
        data = request.get_json()
        description = data.get('description', '').strip()
        explanation = data.get('explanation', '').strip()

        if not description:
            return jsonify({'error': 'Description is required'}), 400

        # Door 1 — no key at all. The engine is not called in this state.
        if not (os.environ.get('ANTHROPIC_API_KEY') or '').strip():
            logger.warning('ASF declined: ANTHROPIC_API_KEY is not set')
            return jsonify({
                'success': False,
                'ai_online': False,
                'message': _ASF_OFFLINE_MESSAGE,
            })

        from nlp_utils import get_claude_client
        from services.bulk_suggestions import suggest_for_rows
        from services.history_matching import build_history_index

        # Door 2 — a key is set but the client did not construct.
        if get_claude_client() is None:
            logger.error(
                'ASF declined: ANTHROPIC_API_KEY is set but the AI client did '
                'not initialise. Check the key is valid and that CLAUDE_MODEL '
                '(%s) is available on it.', CLAUDE_MODEL,
            )
            return jsonify({
                'success': False,
                'ai_online': False,
                'message': _ASF_OFFLINE_MESSAGE,
            })

        try:
            amount = float(data.get('amount', 0) or 0)
        except (TypeError, ValueError):
            amount = 0.0

        accounts = Account.query.filter_by(
            user_id=current_user.id,
            is_active=True,
        ).all()
        rows = [{
            'index': 0,
            'date': '',
            'description': description,
            'amount': amount,
        }]
        # Same JSON batched suggester as auto-process — never the frozen engine's
        # pipe parser or its text-matching fallback (Festus 2026-09-03).
        history_index = build_history_index(current_user.id)
        suggestions = suggest_for_rows(rows, accounts, history_index=history_index)
        if not suggestions:
            logger.error(
                'ASF declined: bulk suggester returned nothing (API unreachable '
                'or call failed). CLAUDE_MODEL=%s', CLAUDE_MODEL,
            )
            return jsonify({
                'success': False,
                'ai_online': False,
                'message': _ASF_OFFLINE_MESSAGE,
            })

        suggestion = suggestions[0]
        if not suggestion.account_name:
            return jsonify({
                'success': False,
                'ai_online': True,
                'message': (
                    'The AI could not match a ledger account for this line with '
                    'enough confidence. Pick the account manually or use Recall.'
                ),
            })

        return jsonify({
            'success': True,
            'account': suggestion.account_name,
            'confidence': suggestion.confidence,
            'reasoning': suggestion.explanation or explanation,
        })

    except Exception as e:
        logger.error(f"Error suggesting account: {str(e)}")
        return jsonify({'error': str(e)}), 500

@main.route('/analyze/replicate-explanation', methods=['POST'])
@login_required
def replicate_explanation_api():
    """ERF: Copy an explanation from a similar transaction."""
    try:
        data = request.get_json() or {}
        # Same dict.get(type=int) TypeError as save_transaction — Recall
        # ("copy the explanation from a similar past transaction") 500'd on
        # every use.
        def _as_int(value):
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        transaction_id = _as_int(data.get('transaction_id'))
        similar_transaction_id = _as_int(data.get('similar_transaction_id'))

        if not transaction_id or not similar_transaction_id:
            return jsonify({'error': 'transaction_id and similar_transaction_id are required'}), 400

        target = Transaction.query.filter_by(
            id=transaction_id,
            user_id=current_user.id,
        ).first()
        source = Transaction.query.filter_by(
            id=similar_transaction_id,
            user_id=current_user.id,
        ).first()

        if not target or not source:
            return jsonify({'error': 'Transaction not found'}), 404

        target.explanation = source.explanation
        db.session.commit()

        return jsonify({
            'success': True,
            'explanation': target.explanation,
        })

    except Exception as e:
        logger.error(f"Error replicating explanation: {str(e)}")
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@main.route('/analyze/suggest-explanation', methods=['POST'])
@login_required
def suggest_explanation():
    """ESF: Suggest explanation based on transaction description"""
    try:
        data = request.get_json()
        description = data.get('description', '').strip()

        if not description:
            return jsonify({'error': 'Description is required'}), 400

        predictor = PredictiveFeatures()
        suggestion = predictor.suggest_explanation(description)

        return jsonify(suggestion)

    except Exception as e:
        logger.error(f"Error suggesting explanation: {str(e)}")
        return jsonify({'error': str(e)}), 500

@main.route('/account/<int:account_id>/edit', methods=['GET', 'POST'])
@login_required
def edit_account(account_id):
    try:
        account = Account.query.get_or_404(account_id)
        if account.user_id != current_user.id:
            flash('Access denied', 'error')
            return redirect(url_for('main.settings'))

        if request.method == 'POST':
            account.link = request.form['link']
            account.name = request.form['name']
            account.category = request.form['category']
            account.sub_category = request.form.get('sub_category', '')
            try:
                db.session.commit()
                flash('Account updated successfully', 'success')
                return redirect(url_for('main.settings'))
            except Exception as e:
                logger.error(f'Error updating account: {str(e)}')
                flash(f'Error updating account: {str(e)}', 'error')
                db.session.rollback()

        from utils.chart_form_choices import CHART_CATEGORIES, CHART_SUBCATEGORIES
        return render_template(
            'edit_account.html',
            account=account,
            chart_categories=CHART_CATEGORIES,
            chart_subcategories=CHART_SUBCATEGORIES,
        )
    except Exception as e:
        logger.error(f'Error in edit_account route: {str(e)}')
        flash('Error accessing account', 'error')
        return redirect(url_for('main.settings'))

@main.route('/account/<int:account_id>/delete', methods=['POST'])
@login_required
def delete_account(account_id):
    account = Account.query.get_or_404(account_id)
    if account.user_id != current_user.id:
        flash('Access denied')
        return redirect(url_for('main.settings'))

    # Deleting an account used to cascade to every transaction and statement
    # upload posted to it (Account.transactions is delete-orphan), so one
    # click erased bank lines from the books without a word (2026-09-28).
    # An account in use is refused, with the count, and the lines stay.
    posted = Transaction.query.filter_by(account_id=account.id).count()
    uploads = (BankStatementUpload.query.filter_by(account_id=account.id).count()
               + UploadedFile.query.filter_by(bank_account_id=account.id).count())
    if posted or uploads:
        parts = []
        if posted:
            parts.append(f'{posted} transaction{"s" if posted != 1 else ""}')
        if uploads:
            parts.append(f'{uploads} bank statement{"s" if uploads != 1 else ""}')
        flash(f'"{account.name}" cannot be deleted while it holds '
              f'{" and ".join(parts)}. Move them to another account first, '
              'then delete it.', 'error')
        return redirect(url_for('main.settings'))

    try:
        # Historical Data rows only remember an account; they are not the
        # books, so the reference is cleared rather than blocking the delete
        # (PostgreSQL refused it with a foreign-key error).
        HistoricalData.query.filter_by(account_id=account.id).update(
            {'account_id': None}, synchronize_session=False)
        db.session.delete(account)
        db.session.commit()
        flash('Account deleted successfully')
    except Exception as e:
        logger.error(f'Error deleting account: {str(e)}')
        flash(f'Error deleting account: {str(e)}')
        db.session.rollback()
    return redirect(url_for('main.settings'))


@main.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    """Legacy upload URL — consolidated on bank statement upload."""
    return redirect(url_for('bank_statements.upload'))

@main.route('/file/<int:file_id>/delete', methods=['POST'])
@login_required
def delete_file(file_id):
    try:
        file = UploadedFile.query.filter_by(id=file_id, user_id=current_user.id).first_or_404()
        Transaction.query.filter_by(file_id=file.id).delete()
        db.session.delete(file)
        db.session.commit()
        flash('File and associated transactions deleted successfully')
        return redirect(url_for('bank_statements.upload'))
    except Exception as e:
        logger.error(f'Error deleting file: {str(e)}')
        db.session.rollback()
        flash('Error deleting file')
        return redirect(url_for('bank_statements.upload'))

@main.route('/update_explanation', methods=['POST'])
@login_required
def update_explanation():
    try:
        data = request.get_json()
        transaction_id = data.get('transaction_id')
        explanation = data.get('explanation', '').strip()
        description = data.get('description', '').strip()

        if not transaction_id or not description:
            return jsonify({'error': 'Missing required fields'}), 400

        transaction = Transaction.query.filter_by(
            id=transaction_id,
            user_id=current_user.id
        ).first()

        if not transaction:
            return jsonify({'error': 'Transaction not found'}), 404

        saved, reason = _save_accountant_explanation(transaction, explanation)
        if not saved:
            return jsonify({'error': CLIENT_LOCKED_MESSAGE, 'reason': reason}), 409
        db.session.commit()

        return jsonify({
            'success': True,
            'message': 'Explanation updated successfully'
        })

    except Exception as e:
        logger.error(f"Error updating explanation: {str(e)}")
        db.session.rollback()
        return jsonify({'error': 'Not saved — please try again.'}), 500

@main.route('/predict_account', methods=['POST'])
@login_required
def predict_account_route():
    try:
        data = request.get_json()
        description = data.get('description', '').strip()
        explanation = data.get('explanation', '').strip()

        if not description:
            return jsonify({'error': 'Description is required'}), 400

        available_accounts = Account.query.filter_by(
            user_id=current_user.id,
            is_active=True
        ).all()

        if not available_accounts:
            return jsonify({'error': 'No active accounts found'}), 400

        account_data = [{
            'name': acc.name,
            'category': acc.category,
            'link': acc.link,
        } for acc in available_accounts]

        # Run the real account predictor (ASF). Returns a list of
        # {account: {...}, account_name, confidence, reasoning, ...} which is the
        # exact shape static/js/analyze/accountSuggestions.js renders.
        suggestions = ai_predict_account(description, explanation, account_data)

        return jsonify(suggestions)

    except Exception as e:
        logger.error(f"Error predicting account: {str(e)}")
        return jsonify({'error': str(e)}), 500

@main.route('/financial-insights')
@login_required
def financial_insights():
    """Financial insights view showing detailed analysis"""
    try:
        try:
            company_settings = require_company_settings(current_user.id)
        except ValueError as exc:
            bounced = configuration_redirect(exc)
            if bounced:
                return bounced
            raise

        from models import transaction_in_financial_period
        from services.workspace_fy import current_financial_year_period

        start_date, end_exclusive, end_date, _start_year = current_financial_year_period(
            current_user.id, company_settings)

        transactions = Transaction.query.filter(
            Transaction.user_id == current_user.id,
            transaction_in_financial_period(Transaction.date, start_date, end_exclusive),
        ).order_by(Transaction.date.desc()).all()

        # Initialize financial insights generator
        insights_generator = FinancialInsightsGenerator()

        # Get AI-generated insights if available
        from utils.insights_display import sanitize_financial_advice_for_display

        financial_advice = sanitize_financial_advice_for_display(session.get('financial_advice', {
            'key_insights': [],
            'risk_factors': [],
            'optimization_opportunities': [],
            'strategic_recommendations': [],
            'statement_analysis': None,
            'cash_flow_analysis': {
                'current_status': '',
                'projected_trend': '',
                'key_drivers': [],
                'improvement_suggestions': []
                    }
        }))

        return render_template('financial_insights.html',
                             transactions=transactions,
                             start_date=start_date,
                             end_date=end_date,
                             financial_advice=financial_advice)

    except Exception as e:
        logger.error(f"Error in financialinsights: {str(e)}")
        flash('Error generating financial insights')
        return redirect(url_for('main.dashboard'))

@main.route('/generate-insights', methods=['POST'])
@login_required
def generate_insights():
    """Generate AI-powered financial insights"""
    try:
        # Get transactions for the current financial year
        try:
            company_settings = require_company_settings(current_user.id)
        except ValueError as exc:
            bounced = configuration_redirect(exc)
            if bounced:
                return bounced
            raise

        from models import transaction_in_financial_period
        from services.workspace_fy import current_financial_year_period

        start_date, end_exclusive, _end_inclusive, _start_year = (
            current_financial_year_period(current_user.id, company_settings))

        transactions = Transaction.query.filter(
            Transaction.user_id == current_user.id,
            transaction_in_financial_period(Transaction.date, start_date, end_exclusive),
        ).order_by(Transaction.date.desc()).all()

        from services.statement_insights import (
            analyze_statement_transactions,
            cash_flow_analysis_from_statement,
        )

        # Convert transactions to dictionary format for AI processing
        transaction_data = [{
            'date': t.date.isoformat(),
            'description': t.description,
            'amount': float(t.amount),
            'category': t.account.category if t.account else 'Uncategorized',
            'account_name': t.account.name if t.account else '',
            'account_link': t.account.link if t.account else '',
        } for t in transactions]

        statement_analysis = analyze_statement_transactions(transaction_data)

        # Generate insights using AI
        insights_generator = FinancialInsightsGenerator()
        # generate_insights reads the whole year. generate_transaction_insights
        # (called here before 2026-09-28) analyses transaction_data[0] only, so
        # the narrative described one line out of ten and flagged the rest as
        # an inconsistency with its own cash-flow figures.
        insights = insights_generator.generate_insights(transaction_data)

        if insights.get('success'):
            from utils.insights_contract import assemble_financial_insights_payload

            gen_stmt = insights.get('statement_analysis')
            merged_stmt = gen_stmt if gen_stmt is not None else statement_analysis
            financial_advice = assemble_financial_insights_payload(
                insights,
                statement_analysis=merged_stmt,
                cash_flow_analysis=cash_flow_analysis_from_statement(
                    transaction_data, merged_stmt),
                for_api=False,
            )
            session['financial_advice'] = financial_advice
            flash('Financial insights generated successfully', 'success')
        else:
            flash('Unable to generate insights at this time', 'error')

        return redirect(url_for('main.financial_insights'))

    except Exception as e:
        logger.error(f"Error generating AI insights: {str(e)}")
        flash('Error generating financial insights')
        return redirect(url_for('main.financial_insights'))

def _parse_insights(insights_text):
    """Return Key Insights display text via the §3 contract parser (embedder tests)."""
    from utils.insights_contract import parse_financial_insights_contract, _sanitize_key_from_bullets

    try:
        if not insights_text:
            return "No insights available."
        parsed = parse_financial_insights_contract(insights_text)
        return _sanitize_key_from_bullets(parsed['sections'].get('key_insights') or [])
    except Exception as e:
        logger.error(f"Error parsing insights: {str(e)}")
        return "Unable to parse insights."

def _extract_risk_factors(insights_text):
    """Extract risk factor bullet points from AI insights text."""
    from utils.insights_display import plain_insights_list, plain_insights_text

    try:
        if not insights_text:
            return []
        lines = insights_text.split('\n')
        risk_factors = []
        in_risk_section = False
        for line in lines:
            line = line.strip()
            lower = line.lower()
            if any(kw in lower for kw in ('risk', 'concern', 'warning', 'caution', 'threat')):
                in_risk_section = True
            if in_risk_section and line.startswith(('-', '•', '*', '·')) and len(line) > 3:
                risk_factors.append(line.lstrip('-•*· '))
            elif in_risk_section and line and not line.startswith(('-', '•', '*', '·')):
                in_risk_section = False
        if risk_factors:
            return plain_insights_list(risk_factors)
        return []
    except Exception:
        return []

def _extract_opportunities(insights_text):
    """Extract optimization opportunity bullet points from AI insights text."""
    from utils.insights_display import plain_insights_list

    try:
        if not insights_text:
            return []
        lines = insights_text.split('\n')
        opportunities = []
        in_opp_section = False
        for line in lines:
            line = line.strip()
            lower = line.lower()
            if any(kw in lower for kw in ('opportunit', 'optimiz', 'improve', 'saving', 'growth', 'potential')):
                in_opp_section = True
            if in_opp_section and line.startswith(('-', '•', '*', '·')) and len(line) > 3:
                opportunities.append(line.lstrip('-•*· '))
            elif in_opp_section and line and not line.startswith(('-', '•', '*', '·')):
                in_opp_section = False
        return plain_insights_list(opportunities) if opportunities else []
    except Exception:
        return []

def _extract_recommendations(insights_text):
    """Extract strategic recommendation bullet points from AI insights text."""
    from utils.insights_display import plain_insights_list

    try:
        if not insights_text:
            return []
        lines = insights_text.split('\n')
        recommendations = []
        in_rec_section = False
        for line in lines:
            line = line.strip()
            lower = line.lower()
            if any(kw in lower for kw in ('recommend', 'suggest', 'action', 'strategy', 'consider', 'should')):
                in_rec_section = True
            if in_rec_section and line.startswith(('-', '•', '*', '·')) and len(line) > 3:
                recommendations.append(line.lstrip('-•*· '))
            elif in_rec_section and line and not line.startswith(('-', '•', '*', '·')):
                in_rec_section = False
        return plain_insights_list(recommendations) if recommendations else []
    except Exception:
        return []

def _analyze_cash_flow(transaction_data):
    """Analyze cash flow patterns from statement transaction data."""
    from services.statement_insights import cash_flow_analysis_from_statement

    try:
        return cash_flow_analysis_from_statement(transaction_data)
    except Exception as e:
        logger.error(f"Error analyzing cash flow: {str(e)}")
        return {
            'current_status': "Unable to analyze cash flow",
            'projected_trend': "Analysis unavailable",
            'key_drivers': [],
            'improvement_suggestions': []
        }

@main.route('/expense-forecast')
@login_required
def expense_forecast():
    """Handle expense forecastview with proper error handling and data structure"""
    try:
        # Initialize the forecast structure with required attributes
        # 'overall_confidence': 0.85 and 'reliability_score': 0.80 used to sit
        # here as hardcoded literals. Nothing ever recomputed them, yet they
        # were rendered as "85.0%" and "80.0%" on the page AND in
        # pdf_templates/forecast_pdf.html — a confidence figure with no
        # relationship to the data, on a document an accountant can hand to a
        # client. They are replaced by months_observed, which is counted from
        # the actual transactions below; the template states the basis instead
        # of asserting a precision this forecast does not have.
        forecast = {
            'confidence_metrics': {
                'months_observed': 0,
                'variance_range': {
                    'min': 0.0,
                    'max': 0.0
                },
            },
            'forecast_factors': {
                'key_drivers': []
            },
            'recommendations': []
        }

        # Get all transactions for analysis
        transactions = Transaction.query.filter_by(user_id=current_user.id).order_by(Transaction.date.desc()).all()

        if not transactions:
            flash('No transaction data available for forecasting')
            return redirect(url_for('main.dashboard'))

        # Process transaction data for monthly analysis
        monthly_data = {}
        for transaction in transactions:
            month_key = transaction.date.strftime('%Y-%m')
            if month_key not in monthly_data:
                monthly_data[month_key] = {'amount': 0, 'count': 0}
            monthly_data[month_key]['amount'] += transaction.amount
            monthly_data[month_key]['count'] += 1

        # Prepare data for charts
        sorted_months = sorted(monthly_data.keys())
        monthly_labels = [datetime.strptime(m, '%Y-%m').strftime('%b %Y') for m in sorted_months]
        monthly_amounts = [monthly_data[m]['amount'] for m in sorted_months]
        # Calculate confidence intervals
        import statistics
        mean_amount = sum(monthly_amounts) / len(monthly_amounts) if monthly_amounts else 0
        std_dev = statistics.stdev(monthly_amounts) if len(monthly_amounts) > 1 else 0
        confidence_upper = [amount + std_dev for amount in monthly_amounts]
        confidence_lower = [amount - std_dev for amount in monthly_amounts]

        # Update the measured facts in forecast: how many months of history
        # this is based on, and the observed range. Both come from the data.
        forecast['confidence_metrics']['months_observed'] = len(monthly_amounts)
        if monthly_amounts:
            forecast['confidence_metrics']['variance_range'] = {
                'min': min(monthly_amounts),
                'max': max(monthly_amounts)
            }

        # Process category data
        category_data = {}
        for transaction in transactions:
            if transaction.account:
                category = transaction.account.category or 'Uncategorized'
                if category not in category_data:
                    category_data[category] = 0
                category_data[category] += transaction.amount

        category_labels = list(category_data.keys())
        category_amounts = [category_data[cat] for cat in category_labels]

        return render_template('expense_forecast.html',
                             forecast=forecast,
                             monthly_labels=monthly_labels,
                             monthly_amounts=monthly_amounts,
                             confidence_upper=confidence_upper,
                             confidence_lower=confidence_lower,
                             category_labels=category_labels,
                             category_amounts=category_amounts)

    except Exception as e:
        logger.error(f"Error in expense forecast: {str(e)}")
        flash('Error generating expense forecast')
        return redirect(url_for('main.dashboard'))

@main.route('/upload-progress')
@login_required
def upload_progress():
    """Get the current upload progress"""
    progress = session.get('upload_progress', {})
    return jsonify(progress)

@main.route('/icountant', methods=['GET', 'POST'])
@login_required
def icountant_interface():
    """Handle the iCountant interface — AI insights load asynchronously per transaction."""
    logger.info(f"Starting iCountant interface for user {current_user.id}")

    try:
        total_count = Transaction.query.filter_by(user_id=current_user.id).count()

        # Festus 2026-09-30 ("approve 1"): a line still carrying only the bank
        # account the statement came from is waiting too. Both import paths
        # stamp that bank on every line, so a queue of account-less lines only
        # never showed a single imported statement. Only the queue changed.
        from sqlalchemy import or_
        from reports.trial_balance_service import BANK_LINK_PREFIXES
        bank_ids = [a.id for a in Account.query.filter(
            Account.user_id == current_user.id,
            or_(*[Account.link.like(f'{p}%') for p in BANK_LINK_PREFIXES]),
        ).all()]
        waiting = or_(Transaction.account_id.is_(None),
                      Transaction.account_id.in_(bank_ids)) if bank_ids \
            else Transaction.account_id.is_(None)
        decided = ~waiting

        transactions = Transaction.query.filter(
            Transaction.user_id == current_user.id,
            waiting,
        ).order_by(Transaction.date).all()

        accounts = Account.query.filter_by(
            user_id=current_user.id,
            is_active=True,
        ).order_by(Account.category, Account.name).all()

        if request.method == 'POST':
            transaction_id = request.form.get('transaction_id', type=int)
            selected_account = request.form.get('selected_account', type=int)

            if transaction_id and selected_account is not None:
                transaction = Transaction.query.get(transaction_id)
                if transaction and transaction.user_id == current_user.id:
                    if 0 <= selected_account < len(accounts):
                        transaction.account_id = accounts[selected_account].id
                        db.session.commit()
                        flash('Transaction processed successfully')
                        return redirect(url_for('main.icountant_interface'))

        current_transaction = next((t for t in transactions), None)
        if current_transaction:
            transaction_info = {
                'insights': {
                    'amount_formatted': f"R{abs(current_transaction.amount):,.2f}",
                    # Plain words for a bank line (the old labels had the signs
                    # backwards against the PDF page's own convention).
                    'transaction_type': 'money out' if current_transaction.amount < 0 else 'money in',
                    'ai_insights': (
                        '<p class="text-muted mb-0">'
                        '<span class="spinner-border spinner-border-sm me-2" role="status"></span>'
                        'Loading AI insights...</p>'
                    ),
                    'suggested_accounts': [],
                    'loading': True,
                }
            }
            message = None
        else:
            current_transaction = None
            transaction_info = None
            message = ("Nothing is waiting here — every line has an account. To review "
                       "explanations too, open "
                       f'<a href="{url_for("main.analyze_list")}">Analyze Data</a>.')

        recently_processed = Transaction.query.filter(
            Transaction.user_id == current_user.id,
            decided,
        ).order_by(Transaction.date.desc()).limit(5).all()

        processed_count = Transaction.query.filter(
            Transaction.user_id == current_user.id,
            decided,
        ).count()

        return render_template(
            'icountant.html',
            transaction=current_transaction,
            transaction_info=transaction_info,
            accounts=accounts,
            message=message,
            recently_processed=recently_processed,
            processed_count=processed_count,
            total_count=total_count,
        )

    except Exception as e:
        logger.error(f"Error in iCountant interface: {str(e)}")
        db.session.rollback()
        flash('Error processing transaction')
        return redirect(url_for('main.dashboard'))


@main.route('/api/icountant/<int:transaction_id>/insights', methods=['GET'])
@login_required
def icountant_transaction_insights(transaction_id):
    """Load AI insights for a single transaction without blocking the page."""
    try:
        transaction = Transaction.query.filter_by(
            id=transaction_id,
            user_id=current_user.id,
        ).first()
        if not transaction:
            return jsonify({'error': 'Transaction not found'}), 404

        accounts = Account.query.filter_by(
            user_id=current_user.id,
            is_active=True,
        ).order_by(Account.category, Account.name).all()

        insights_generator = FinancialInsightsGenerator()
        insights = insights_generator.generate_transaction_insights([{
            'date': transaction.date.isoformat(),
            'description': transaction.description,
            'amount': float(transaction.amount),
            'category': transaction.account.category if transaction.account else None,
        }])

        transaction.ai_category = insights['category_suggestion']['category']
        transaction.ai_confidence = insights['category_suggestion']['confidence']
        transaction.ai_explanation = insights['category_suggestion']['explanation']
        db.session.commit()

        suggested_accounts = []
        category = insights['category_suggestion'].get('category')
        if category:
            matching_accounts = [
                acc for acc in accounts
                if acc.category.lower() == category.lower()
            ]
            suggested_accounts = [{
                'account_id': acc.id,
                'account_name': acc.name,
                'account_category': acc.category,
                'confidence': insights['category_suggestion']['confidence'],
                'reason': insights['category_suggestion']['explanation'],
            } for acc in matching_accounts[:3]]

        # NO fabricated fallback. This used to hand back the first three
        # accounts in the chart with an invented confidence of 0.5 and the
        # reason "Alternative suggestion based on available accounts" whenever
        # the category did not map to anything.
        #
        # It fired almost always: the category vocabulary is nlp_utils'
        # personal-finance list (groceries, dining, personal_care, ...) while
        # Account.category only ever holds Assets / Liabilities / Equity /
        # Income / Expenses, so only "income" can ever match. The first three
        # accounts in a seeded chart are Bank Cheque Account 1/2/3 — and
        # icountant.html AUTO-SELECTS suggestion[0] into the account dropdown,
        # so an accountant clicking through was being steered into posting
        # transactions to a bank account.
        #
        # Same rule as the ASF guard (57ee9a9): decline rather than guess.
        suggestion_message = ''
        if not suggested_accounts:
            suggestion_message = (
                'No account could be matched with confidence — please choose '
                'the account yourself.'
            )

        return jsonify({
            'success': True,
            'transaction_id': transaction.id,
            'ai_insights': insights.get('insights', ''),
            'suggested_accounts': suggested_accounts,
            'suggestion_message': suggestion_message,
            'category': category,
            'confidence': insights['category_suggestion'].get('confidence', 0),
        })

    except Exception as e:
        logger.error(f"Error loading icountant insights: {str(e)}")
        db.session.rollback()
        return jsonify({'error': str(e)}), 500
        
class ICountant:
    def __init__(self, accounts):
        self.accounts = accounts
        
    def process_transaction(self, transaction_data):
        # Placeholder for actual iCountant logic
        message = "Analee is processing this transaction. Please select an account."
        transaction_info = {}
        return message, transaction_info
        
    def complete_transaction(self, selected_account_index):
        # Placeholder for actual iCountant logic
        if 0 <= selected_account_index < len(self.accounts):
            message = "Transaction completed successfully!"
            success = True
            completed = True
        else:
            message = "Invalid account selection."
            success = False
            completed = False
        return success, message, completed
        
def process_uploaded_file(file, status):
    """Process the uploaded file and return dataframe and total rows."""
    import pandas as pd
    try:
        if file.filename.endswith('.xlsx'):
            df = pd.read_excel(file)
        elif file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            raise ValueError('Invalid file format')
            
        total_rows = len(df)
        return df, total_rows
    except Exception as e:
        logger.error(f"Error processing file: {str(e)}")
        raise
        
def init_upload_status(filename):
    """Initialize the upload status dictionary."""
    return {
        'status': 'processing',
        'filename': filename,
        'total_rows': 0,
        'processed_rows': 0,
        'current_chunk': 0,
        'progress': 0,
        'last_update': datetime.utcnow().isoformat(),
        'errors': []
    }
    
def process_transaction_rows(df, uploaded_file, user):
    """Process transaction rows from dataframe."""
    from services.extraction_junk_filter import JunkVerdict, classify_extraction_row

    processed_rows = 0
    error_rows = []
    
    try:
        for index, row in df.iterrows():
            try:
                verdict = classify_extraction_row(row.get('Description'), row.get('Amount'))
                if verdict == JunkVerdict.DROP:
                    continue
                transaction = Transaction(
                    date=parse_statement_date_or_raise(row['Date']).date(),
                    description=str(row['Description']),
                    amount=float(row['Amount']),
                    file_id=uploaded_file.id,
                    user_id=user.id
                )
                db.session.add(transaction)
                processed_rows += 1
            except Exception as e:
                error_rows.append({
                    'row': index + 2,  # +2 for Excel row number (header + 1-based index)
                    'error': str(e)
                })
                
        db.session.commit()
        return processed_rows, error_rows
        
    except Exception as e:
        logger.error(f"Error processing transactions: {str(e)}")
        db.session.rollback()
        raise
        
@main.route('/api/generate-insights', methods=['POST'])
@login_required
def generate_insights_api():
    try:
        # Get transactions for the current financial year
        try:
            company_settings = require_company_settings(current_user.id)
        except ValueError as exc:
            if configuration_error_message(exc):
                return jsonify({'error': 'Please configure company settings first.'}), 400
            raise

        from models import transaction_in_financial_period
        from services.workspace_fy import current_financial_year_period

        start_date, end_exclusive, _end_inclusive, _start_year = (
            current_financial_year_period(current_user.id, company_settings))

        transactions = Transaction.query.filter(
            Transaction.user_id == current_user.id,
            transaction_in_financial_period(Transaction.date, start_date, end_exclusive),
        ).order_by(Transaction.date.desc()).all()
        
        # Format transactions for response
        transaction_data = [{
            'id': t.id,
            'date': t.date.strftime('%Y-%m-%d'),
            'description': t.description,
            'amount': float(t.amount),
            'category': t.account.category if t.account else 'Uncategorized',
            'account_name': t.account.name if t.account else '',
        } for t in transactions]
        
        # Generate insights using AI
        insights_generator = FinancialInsightsGenerator()
        from services.statement_insights import analyze_statement_transactions
        from utils.insights_contract import assemble_financial_insights_payload
        from utils.insights_display import sanitize_generate_insights_api_payload

        generator_dict = insights_generator.generate_insights(transaction_data)
        route_stmt = analyze_statement_transactions(transaction_data)
        gen_stmt = generator_dict.get('statement_analysis')
        merged_stmt = gen_stmt if gen_stmt is not None else route_stmt
        if generator_dict.get('success'):
            assembled = assemble_financial_insights_payload(
                generator_dict, statement_analysis=merged_stmt, for_api=True)
            insights_body = {**generator_dict, **assembled}
        else:
            insights_body = generator_dict

        return jsonify(sanitize_generate_insights_api_payload({
            'transactions': transaction_data,
            'insights': insights_body,
        }))
        
    except Exception as e:
        logger.error(f"Error generating AI insights: {str(e)}")
        return jsonify({'error': str(e)}), 500
        
@main.route('/system-maintenance')
@login_required
def system_maintenance():
    """
    Display system maintenance dashboard with AI-powered predictions
    Monitors core modules without modifying their functionality
    """
    try:
        # Initialize maintenance monitor
        monitor = MaintenanceMonitor()
        
        # Get health metrics for current user
        health_metrics = monitor.check_module_health(current_user.id)
        
        # Get maintenance predictions
        maintenance_needs = monitor.predict_maintenance_needs()
        
        return render_template('system_maintenance.html',
                             health_metrics=health_metrics,
                             maintenance_needs=maintenance_needs)
        
    except Exception as e:
        logger.error(f"Error in system maintenance: {str(e)}")
        flash('Error checking system health')
        return redirect(url_for('main.dashboard'))
        
@main.route('/alerts')
@login_required
def alert_dashboard():
    """Display financial alert dashboard with configurations and active alerts"""
    try:
        # Get active alerts and configurations for the user
        active_alerts = AlertHistory.query.filter(
            AlertHistory.user_id == current_user.id,
            AlertHistory.status != 'resolved'
        ).order_by(AlertHistory.created_at.desc()).all()
        
        configurations = AlertConfiguration.query.filter_by(
            user_id=current_user.id
        ).order_by(AlertConfiguration.created_at.desc()).all()
        
        return render_template('alerts/alert_dashboard.html',
                             active_alerts=active_alerts,
                             configurations=configurations)
        
    except Exception as e:
        logger.error(f"Error loading alert dashboard: {str(e)}")
        flash('Error loading alert dashboard')
        return redirect(url_for('main.dashboard'))
        
@main.route('/alerts/create', methods=['POST'])
@login_required
def create_alert_config():
    """Create new alert configuration"""
    try:
        threshold_value = float(request.form['threshold_value'])
        if threshold_value < 0:
            raise ValueError("Threshold value must be non-negative")
        config = AlertConfiguration(
            user_id=current_user.id,
            name=request.form['name'][:100],
            alert_type=request.form['alert_type'],
            threshold_type=request.form['threshold_type'],
            threshold_value=threshold_value,
            notification_method=request.form.get('notification_method', 'web')
        )
        db.session.add(config)
        db.session.commit()
        flash('Alert configuration created successfully')
        return redirect(url_for('main.alert_dashboard'))
        
    except ValueError as ve:
        logger.error(f"Invalid alert configuration values: {str(ve)}")
        flash('Invalid configuration values')
        return redirect(url_for('main.alert_dashboard'))
    except Exception as e:
        logger.error(f"Error creating alert configuration: {str(e)}")
        db.session.rollback()
        flash('Error creating alert configuration')
        return redirect(url_for('main.alert_dashboard'))
        
@main.route('/alerts/acknowledge/<int:alert_id>', methods=['POST'])
@login_required
def acknowledge_alert(alert_id):
    """Mark an alert as acknowledged"""
    try:
        alert_system = AlertSystem()
        success = alert_system.acknowledge_alert(alert_id, current_user.id)
        
        if success:
            return jsonify({'success': True})
        return jsonify({'error': 'Alert not found or unauthorized'}), 404
        
    except Exception as e:
        logger.error(f"Error acknowledging alert: {str(e)}")
        return jsonify({'error': str(e)}), 500
        
@main.route('/alerts/check')
@login_required
def check_alerts():
    """Check for new anomalies and generate alerts"""
    try:
        alert_system = AlertSystem()
        anomalies = alert_system.check_anomalies(current_user.id)
        
        created_alerts = []
        for anomaly in anomalies:
            alert = alert_system.create_alert(
                user_id=current_user.id,
                anomaly=anomaly,
                config_id=anomaly.get('config_id')
            )
            if alert:
                created_alerts.append(alert)
                
        return jsonify({
            'success': True,
            'alerts_created': len(created_alerts)
        })
        
    except Exception as e:
        logger.error(f"Error checking alerts: {str(e)}")
        return jsonify({'error': str(e)}), 500
        
@main.route('/goals')
@login_required
def goals_dashboard():
    """Display financial goals dashboard"""
    try:
        goals = FinancialGoal.query.filter_by(
            user_id=current_user.id
        ).order_by(FinancialGoal.created_at.desc()).all()
        
        # Calculate overall progress statistics
        total_goals = len(goals)
        completed_goals = sum(1 for g in goals if g.status == 'completed')
        active_goals = sum(1 for g in goals if g.status == 'active')
        
        # Group goals by category
        goals_by_category = {}
        for goal in goals:
            category = goal.category or 'Uncategorized'
            if category not in goals_by_category:
                goals_by_category[category] = []
            goals_by_category[category].append(goal)
            
        return render_template('goals_dashboard.html',
                            goals=goals,
                            total_goals=total_goals,
                            completed_goals=completed_goals,
                            active_goals=active_goals,
                            goals_by_category=goals_by_category)
        
    except Exception as e:
        logger.error(f"Error loading goals dashboard: {str(e)}")
        flash('Error loading goals dashboard')
        return redirect(url_for('main.dashboard'))
        
@main.route('/goals/create', methods=['GET', 'POST'])
@login_required
def create_goal():
    """Create a new financial goal"""
    if request.method == 'POST':
        try:
            target_amount = float(request.form['target_amount'])
            current_amount = float(request.form.get('current_amount', 0))
            if target_amount <= 0:
                raise ValueError("Target amount must be positive")
            deadline = None
            if request.form.get('deadline'):
                try:
                    deadline = datetime.strptime(request.form['deadline'], '%Y-%m-%d')
                except ValueError:
                    raise ValueError("Invalid deadline date format. Use YYYY-MM-DD.")
            goal = FinancialGoal(
                user_id=current_user.id,
                name=request.form['name'][:100],
                description=request.form.get('description'),
                target_amount=target_amount,
                current_amount=current_amount,
                category=request.form.get('category'),
                deadline=deadline,
                is_recurring=bool(request.form.get('is_recurring')),
                recurrence_period=request.form.get('recurrence_period')
            )
            db.session.add(goal)
            db.session.commit()
            flash('Financial goal created successfully')
            return redirect(url_for('main.goals_dashboard'))
            
        except Exception as e:
            logger.error(f"Error creating financial goal: {str(e)}")
            db.session.rollback()
            flash('Error creating financial goal')
            return redirect(url_for('main.goals_dashboard'))
            
    return render_template('create_goal.html')
    
@main.route('/goals/<int:goal_id>/update', methods=['POST'])
@login_required
def update_goal(goal_id):
    """Update goal progress"""
    try:
        goal = FinancialGoal.query.filter_by(
            id=goal_id,
            user_id=current_user.id
        ).first_or_404()
        
        # Update goal progress
        goal.current_amount = float(request.form['current_amount'])
        
        # Update status if goal is completed
        if goal.calculate_progress() >= 100:
            goal.status = 'completed'
            
        db.session.commit()
        return jsonify({
            'success': True,
            'progress': goal.calculate_progress(),
            'status': goal.status
        })
        
    except Exception as e:
        logger.error(f"Error updating goal: {str(e)}")
        db.session.rollback()
        return jsonify({'error': str(e)}), 500
        
@main.route('/suggest-explanation', methods=['POST'])
@login_required
def suggest_explanation_api():
    """API endpoint for ESF (Explanation Suggestion Feature)"""
    try:
        data = request.get_json()
        description = data.get('description', '').strip()

        if not description:
            return jsonify({'error': 'Description is required'}), 400

        # Use the real predictor (Claude with a similar-transaction fallback)
        # instead of the former hardcoded placeholder string.
        predictor = PredictiveFeatures()
        result = predictor.suggest_explanation(description)

        return jsonify(result)

    except Exception as e:
        logger.error(f"Error in ESF: {str(e)}")
        return jsonify({'error': str(e)}), 500
        

@main.route('/analyze/anomalies')
@login_required
def analyze_anomalies():
    """Analyze transactions for anomalies"""
    try:
        days_back = request.args.get('days', default=90, type=int)
        
        # Initialize anomaly detection service
        detector = AnomalyDetectionService(current_user.id)
        result = detector.detect_anomalies(days_back=days_back)
        
        if result['status'] == 'success':
            return render_template(
                'anomaly_analysis.html',
                anomalies=result['anomalies'],
                summary=result['summary'],
                analysis_period=result['analysis_period']
            )
        else:
            flash(result['message'], 'error')
            return redirect(url_for('main.dashboard'))
        
    except Exception as e:
        logger.error(f"Error in anomaly analysis route: {str(e)}")
        flash('Error analyzing anomalies', 'error')
        return redirect(url_for('main.dashboard'))
        
@main.route('/api/anomalies')
@login_required
def get_anomalies():
    """API endpoint for anomaly detection results"""
    try:
        days_back = request.args.get('days', default=90, type=int)
        
        detector = AnomalyDetectionService(current_user.id)
        result = detector.detect_anomalies(days_back=days_back)
        
        if result['status'] == 'success':
            return jsonify(result)
        else:
            return jsonify({'error': result['message']}), 400
        
    except Exception as e:
        logger.error(f"Error in anomaly API route: {str(e)}")
        return jsonify({'error': str(e)}), 500
