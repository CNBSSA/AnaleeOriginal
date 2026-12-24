"""Shared helpers for spreadsheet import confirm in tests (Work #11011)."""


def confirm_spreadsheet_review(
    client, bank_id, body, *, include_indexes=None, csrf_token=None,
):
    """POST /bank-statements/upload/confirm with OCR-style parallel fields."""
    rows = body.get('review_rows') or []
    data = {
        'staging_id': str(body['staging_id']),
        'has_include_filter': '1',
        'filename': body.get('filename') or 'upload.csv',
        'account_id': str(bank_id),
        'date': [],
        'description': [],
        'amount': [],
        'include': [],
    }
    for i, row in enumerate(rows):
        if include_indexes is None:
            tick = not row.get('duplicate')
        else:
            tick = i in include_indexes
        if tick:
            data['include'].append(str(i))
        data['date'].append(row['date'])
        data['description'].append(row['description'])
        data['amount'].append(f"{float(row['amount']):.2f}")
    if csrf_token:
        data['csrf_token'] = csrf_token
    return client.post('/bank-statements/upload/confirm', data=data)