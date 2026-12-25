import os
import logging
from typing import Dict, List, Optional
from datetime import datetime
import anthropic
from anthropic import APIError, RateLimitError
from nlp_utils import get_claude_client as get_openai_client, categorize_transaction
from config import CLAUDE_MODEL
from services.deposit_reconciliation import (
    deposit_buckets_from_rows,
    format_income_bridge_for_prompt,
)
from services.statement_insights import (
    analyze_statement_transactions,
    format_statement_analysis_for_prompt,
)

# Enhanced logging configuration
logger = logging.getLogger(__name__)

class AIServiceStatus:
    """Track AI service status and errors"""
    def __init__(self):
        self.last_error = None
        self.error_count = 0
        self.last_success = None
        self.consecutive_failures = 0

    def record_error(self, error: Exception) -> None:
        """Record an error occurrence"""
        self.last_error = {
            'timestamp': datetime.now(),
            'error_type': type(error).__name__,
            'message': str(error)
        }
        self.error_count += 1
        self.consecutive_failures += 1

    def record_success(self) -> None:
        """Record a successful operation"""
        self.last_success = datetime.now()
        self.consecutive_failures = 0

class FinancialInsightsGenerator:
    """
    Class responsible for generating financial insights using AI.
    Handles both OpenAI-powered and fallback basic analysis.
    """
    def __init__(self):
        self.client = get_openai_client()
        self.env = os.environ.get('FLASK_ENV', 'development')
        self.service_status = AIServiceStatus()

    def _log_service_status(self, operation: str) -> None:
        """Log current service status"""
        status_info = {
            'operation': operation,
            'error_count': self.service_status.error_count,
            'consecutive_failures': self.service_status.consecutive_failures,
            'last_error': self.service_status.last_error,
            'last_success': self.service_status.last_success
        }
        logger.info(f"AI Service Status: {status_info}")

    def generate_transaction_insights(self, transaction_data: List[Dict]) -> Dict:
        """
        Generate AI-powered insights for transactions with enhanced error handling.

        Args:
            transaction_data (List[Dict]): List of transaction information

        Returns:
            Dict: Generated insights and analysis results with error status
        """
        try:
            if not isinstance(transaction_data, list) or not transaction_data:
                logger.error("Invalid or empty transaction data provided")
                return self._generate_fallback_insights([], error="No valid transaction data provided")

            # For single transaction analysis, use the first transaction
            transaction = transaction_data[0]

            if not self.client:
                logger.warning("AI service client unavailable, using fallback analysis")
                return self._generate_fallback_insights([transaction], error="AI service temporarily unavailable")

            # Prepare transaction for analysis
            transaction_summary = self._prepare_transaction_summary([transaction])

            # One Claude round-trip for Ask Analee (work-order #11033). The old path
            # called categorize_transaction and then messages.create — two
            # sequential API waits (~18s total in production).
            category, confidence, explanation = None, 0, "Categorization unavailable"
            insights = "AI insights currently unavailable. Using basic analysis."
            try:
                from nlp_utils import CATEGORIES as NLP_CATEGORIES
                max_tokens = 400 if self.env == 'production' else 550
                combined_prompt = (
                    f"Analyze this financial transaction for an accountant.\n\n"
                    f"{transaction_summary}\n\n"
                    "Reply using exactly this format:\n"
                    f"Line 1 — category suggestion: one of {', '.join(NLP_CATEGORIES)} "
                    "as category|confidence(0-1)|short explanation\n"
                    "Line 2: ---\n"
                    "Line 3 onward: short narrative insights for the accountant."
                )
                response = self.client.messages.create(
                    model=CLAUDE_MODEL,
                    max_tokens=max_tokens,
                    system=("You are a financial analyst for South African bank "
                            "statement lines. Follow the output format exactly."),
                    messages=[{"role": "user", "content": combined_prompt}],
                )
                body = response.content[0].text.strip()
                parts = body.split('---', 1)
                header = parts[0].strip().splitlines()[0] if parts else ''
                insights = (parts[1].strip() if len(parts) > 1 else body) or insights
                fields = header.split('|')
                if len(fields) == 3:
                    cat = fields[0].strip().lower()
                    if cat in NLP_CATEGORIES:
                        category = cat
                    try:
                        confidence = max(0.0, min(1.0, float(fields[1].strip())))
                    except ValueError:
                        confidence = 0.5
                    explanation = fields[2].strip()
                self.service_status.record_success()
                self._log_service_status("generate_transaction_insights")

            except (APIError, RateLimitError, anthropic.APIError) as e:
                logger.error(f"Claude API Error: {str(e)}")
                self.service_status.record_error(e)
                return self._generate_fallback_insights([transaction], error=f"AI service error: {str(e)}")
            except Exception as e:
                logger.error(f"Unexpected error generating insights: {str(e)}")
                self.service_status.record_error(e)

            return {
                'success': True,
                'insights': insights,
                'generated_at': datetime.now().isoformat(),
                'analysis_type': 'ai_powered',
                'service_status': {
                    'error_count': self.service_status.error_count,
                    'last_success': self.service_status.last_success.isoformat() if self.service_status.last_success else None
                },
                'category_suggestion': {
                    'category': category,
                    'confidence': confidence,
                    'explanation': explanation
                }
            }

        except Exception as e:
            logger.error(f"Critical error in insight generation: {str(e)}")
            self.service_status.record_error(e)
            return self._generate_fallback_insights(
                [transaction_data[0]] if transaction_data else [], 
                error=f"Critical error: {str(e)}"
            )

    def generate_insights(self, transactions: List[Dict]) -> Dict:
        """Generate insights from transaction data using AI."""
        try:
            statement_analysis = analyze_statement_transactions(transactions or [])
            if not self.client:
                result = self._generate_fallback_insights(transactions)
                result['statement_analysis'] = statement_analysis
                result.setdefault('narrative_stop_reason', None)
                return result

            # Prepare transaction data for analysis
            transaction_summary = self._prepare_transaction_summary(transactions)

            # Get AI categorization for the latest transaction
            latest_transaction = transactions[0] if transactions else None
            if latest_transaction:
                try:
                    category, confidence, explanation = categorize_transaction(
                        latest_transaction.get('description', ''))
                except (APIError, RateLimitError) as e:
                    logger.error(f"AI API Error in categorization: {str(e)}")
                    self.service_status.record_error(e)
                    return self._generate_fallback_insights(transactions, error=f"AI service error during categorization: {str(e)}")
                except Exception as e:
                    logger.error(f"Unexpected error in categorization: {str(e)}")
                    self.service_status.record_error(e)
                    category, confidence, explanation = None, 0, "Categorization unavailable"
            else:
                category, confidence, explanation = None, 0, "No transaction to analyze"

            narrative_stop_reason = None
            # Generate combined insights using OpenAI with environment-specific handling
            try:
                if self.env == 'production':
                    # Production: More conservative token usage and caching
                    max_tokens = 300
                else:
                    # Development: More experimental
                    max_tokens = 500

                narrative_system = (
                    "You are a financial analyst. Amounts are South African rand (R). "
                    "Reply with exactly four sections using these display titles as headers "
                    "(ATX ## or plain line), in this order only, each followed by one or more "
                    "\"- \" bullets: Key Insights; Risk Factors; Optimization Opportunities; "
                    "Strategic Recommendations. Base each bullet on the figures given.")
                narrative_user = (
                    "Analyze these financial transactions and provide the four sections:\n\n"
                    f"{transaction_summary}")

                response = self.client.messages.create(
                    model=CLAUDE_MODEL,
                    max_tokens=max_tokens,
                    system=narrative_system,
                    messages=[{"role": "user", "content": narrative_user}],
                )

                insights = response.content[0].text
                narrative_stop_reason = getattr(response, 'stop_reason', None)
                self.service_status.record_success()
                self._log_service_status("generate_insights")

            except anthropic.APIError as e:
                logger.error(f"Claude API Error: {str(e)}")
                self.service_status.record_error(e)
                return self._generate_fallback_insights(transactions, error=f"AI service error: {str(e)}")
            except Exception as e:
                logger.error(f"Unexpected error generating insights: {str(e)}")
                self.service_status.record_error(e)
                insights = "AI insights currently unavailable. Using basic analysis."
                narrative_stop_reason = None

            return {
                'success': True,
                'insights': insights,
                'generated_at': datetime.now().isoformat(),
                'analysis_type': 'ai_powered',
                'narrative_stop_reason': narrative_stop_reason,
                'statement_analysis': statement_analysis,
                'service_status': {
                    'error_count': self.service_status.error_count,
                    'last_success': self.service_status.last_success.isoformat() if self.service_status.last_success else None
                },
                'category_suggestion': {
                    'category': category,
                    'confidence': confidence,
                    'explanation': explanation
                }
            }

        except Exception as e:
            logger.error(f"Critical error generating insights: {str(e)}")
            self.service_status.record_error(e)
            result = self._generate_fallback_insights(transactions, error=f"Critical error: {str(e)}")
            result['statement_analysis'] = analyze_statement_transactions(transactions or [])
            return result

    def _prepare_transaction_summary(self, transactions: List[Dict]) -> str:
        """Prepare transaction data for AI analysis."""
        if not transactions:
            return "No transactions to analyze"

        statement_block = format_statement_analysis_for_prompt(
            analyze_statement_transactions(transactions))

        income_category = 'Income'
        expense_category = 'Expenses'

        def _category_name(raw: object) -> str:
            return str(raw or 'Uncategorized').strip() or 'Uncategorized'

        total_income = sum(
            float(t['amount']) for t in transactions
            if _category_name(t.get('category')) == income_category
        )
        total_expenses = sum(
            -float(t['amount']) for t in transactions
            if _category_name(t.get('category')) == expense_category
        )
        transaction_count = len(transactions)

        # Ledger category breakdown — same rules as the header totals above.
        categories = {}
        for t in transactions:
            category = _category_name(t.get('category'))
            amount = float(t['amount'])
            if category not in categories:
                categories[category] = {'count': 0, 'total': 0.0}
            categories[category]['count'] += 1
            if category == income_category:
                categories[category]['total'] += amount
            elif category == expense_category:
                categories[category]['total'] += -amount
            else:
                categories[category]['total'] += abs(amount)

        buckets = deposit_buckets_from_rows(transactions)
        bridge_block = format_income_bridge_for_prompt(
            ledger_income=total_income,
            buckets=buckets,
        )

        summary = (
            f"Financial Summary:\n"
            f"Total Income: R{total_income:,.2f}\n"
            f"Total Expenses: R{total_expenses:,.2f}\n"
            f"Transaction Count: {transaction_count}\n\n"
            f"{bridge_block}\n"
            f"{statement_block}\n\n"
            f"Ledger category breakdown:\n"
        )

        for category, data in categories.items():
            summary += f"- {category}: R{data['total']:,.2f} ({data['count']} transactions)\n"

        # Add latest transaction details for better context
        if transactions:
            latest = transactions[0]
            summary += f"\nLatest Transaction:\n"
            summary += f"Description: {latest.get('description', 'N/A')}\n"
            summary += f"Amount: R{abs(latest.get('amount', 0)):,.2f} "
            summary += "money out" if latest.get('amount', 0) < 0 else "money in"

        return summary

    def _generate_fallback_insights(self, transactions: List[Dict], error: Optional[str] = None) -> Dict:
        """Generate basic insights without AI when service is unavailable."""
        try:
            if not transactions or not isinstance(transactions, list):
                return {
                    'success': True,
                    'insights': "No transactions to analyze",
                    'generated_at': datetime.now().isoformat(),
                    'analysis_type': 'basic',
                    'narrative_stop_reason': None,
                    'error': error,
                    'service_status': {
                        'error_count': self.service_status.error_count,
                        'last_error': self.service_status.last_error
                    },
                    'category_suggestion': {
                        'category': None,
                        'confidence': 0,
                        'explanation': "No transaction to analyze"
                    }
                }

            # Process valid transaction data
            if isinstance(transactions[0], dict):
                latest = transactions[0]
                amount = latest.get('amount', 0)

                total_income = sum(t.get('amount', 0) for t in transactions if t.get('amount', 0) > 0)
                total_expenses = sum(abs(t.get('amount', 0)) for t in transactions if t.get('amount', 0) < 0)
                net_change = total_income - total_expenses

                category_guess = "expense" if amount < 0 else "income"

                statement_block = format_statement_analysis_for_prompt(
                    analyze_statement_transactions(transactions))
                insights = (
                    f"Basic Financial Analysis (read-only, no live AI):\n"
                    f"- Total Income: R{total_income:,.2f}\n"
                    f"- Total Expenses: R{total_expenses:,.2f}\n"
                    f"- Net Change: R{net_change:,.2f}\n\n"
                    f"{statement_block}\n\n"
                    f"Latest line appears to be an {category_guess}.\n"
                    f"This is a basic analysis generated without AI assistance."
                )

                if error:
                    insights += f"\n\nNote: {error}"

                return {
                    'success': True,
                    'insights': insights,
                    'generated_at': datetime.now().isoformat(),
                    'analysis_type': 'basic',
                    'narrative_stop_reason': None,
                    'error': error,
                    'service_status': {
                        'error_count': self.service_status.error_count,
                        'last_error': self.service_status.last_error
                    },
                    'category_suggestion': {
                        'category': category_guess,
                        'confidence': 0.5,
                        'explanation': f"Basic categorization based on amount being {'negative' if amount < 0 else 'positive'}"
                    }
                }
            else:
                logger.error("Invalid transaction data format")
                return {
                    'success': False,
                    'error': "Invalid transaction data format",
                    'analysis_type': 'error',
                    'narrative_stop_reason': None,
                    'service_status': {
                        'error_count': self.service_status.error_count,
                        'last_error': self.service_status.last_error
                    }
                }

        except Exception as e:
            logger.error(f"Critical error in fallback analysis: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'generated_at': datetime.now().isoformat(),
                'analysis_type': 'error',
                'narrative_stop_reason': None,
                'service_status': {
                    'error_count': self.service_status.error_count,
                    'last_error': self.service_status.last_error
                },
                'category_suggestion': {
                    'category': None,
                    'confidence': 0,
                    'explanation': f"Error in fallback analysis: {str(e)}"
                }
            }
