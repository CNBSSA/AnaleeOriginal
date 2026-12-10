"""User profile form — only non-identity preferences (Work #11018)."""
from flask_wtf import FlaskForm
from wtforms import BooleanField, SubmitField


class UserProfileForm(FlaskForm):
    autoprocess_on_import = BooleanField(
        "Auto-process statements on import",
    )
    submit = SubmitField("Save profile")