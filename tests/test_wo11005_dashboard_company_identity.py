"""Work #11005 — dashboard shows the signed-in workspace's company name."""

PASSWORD = 'Sup3rSecret!'


def _user_with_company(app, *, email, company_name, username=None):
    from models import db, User, CompanySettings

    username = username or email.split('@')[0]
    with app.app_context():
        user = User(
            username=username,
            email=email,
            subscription_status='active',
        )
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
        db.session.add(
            CompanySettings(
                user_id=user.id,
                company_name=company_name,
                financial_year_end=2,
            )
        )
        db.session.commit()
        return user.id


def _login(client, email):
    return client.post(
        '/auth/login',
        data={'email': email, 'password': PASSWORD},
    )


def test_dashboard_shows_signed_in_users_company_name(canary_app):
    """Fails on unfixed code: route loads company_settings but never passes it."""
    _user_with_company(
        canary_app,
        email='wo11005-a@example.com',
        company_name='WO11005 Acme Trading (Pty) Ltd',
    )
    client = canary_app.test_client()
    _login(client, 'wo11005-a@example.com')
    html = client.get('/dashboard').get_data(as_text=True)
    assert 'WO11005 Acme Trading (Pty) Ltd' in html


def test_dashboard_company_name_matches_session_user_not_another(canary_app):
    """Company identity must be current_user's settings, not another tenant's."""
    _user_with_company(
        canary_app,
        email='wo11005-b@example.com',
        company_name='WO11005 Other Firm Holdings',
        username='user_b',
    )
    _user_with_company(
        canary_app,
        email='wo11005-c@example.com',
        company_name='WO11005 My Client Co',
        username='user_c',
    )
    client = canary_app.test_client()
    _login(client, 'wo11005-c@example.com')
    html = client.get('/dashboard').get_data(as_text=True)
    assert 'WO11005 My Client Co' in html
    assert 'WO11005 Other Firm Holdings' not in html


def test_dashboard_company_name_escapes_html(canary_app):
    """Rendered name must not break markup if settings contain special chars."""
    _user_with_company(
        canary_app,
        email='wo11005-d@example.com',
        company_name='O\'Reilly & <Script> Ltd',
    )
    client = canary_app.test_client()
    _login(client, 'wo11005-d@example.com')
    html = client.get('/dashboard').get_data(as_text=True)
    assert 'O&#39;Reilly &amp; &lt;Script&gt; Ltd' in html
    assert '<Script>' not in html.split('dashboard-company-name', 1)[1].split('</p>', 1)[0]