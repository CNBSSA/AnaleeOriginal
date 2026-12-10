#!/usr/bin/env node
/**
 * Executes the inline submit-guard script from templates/ocr/review.html
 * against a minimal DOM mock (Node stdlib only).
 *
 * Submit listeners run only when no field carries custom validity — modelling
 * native constraint validation before the submit event handler runs.
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const reviewPath = process.env.OCR_REVIEW_HTML_PATH
  || path.join(__dirname, '..', 'templates', 'ocr', 'review.html');
const html = fs.readFileSync(reviewPath, 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const script = scripts[scripts.length - 1];
if (!script || !script.includes('ocr-review-form')) {
  console.error('Could not extract OCR review submit script');
  process.exit(2);
}

function makeInput(attrs = {}) {
  return {
    name: attrs.name || '',
    type: attrs.type || 'text',
    value: attrs.value ?? '',
    checked: attrs.checked ?? false,
    className: attrs.className || '',
    _row: null,
    _listeners: {},
    _validity: '',
    setCustomValidity(msg) {
      this._validity = msg || '';
    },
    get validityMessage() {
      return this._validity;
    },
    reportValidity() {
      return this._validity === '';
    },
    addEventListener(type, fn) {
      (this._listeners[type] ||= []).push(fn);
    },
    dispatchEvent(type) {
      (this._listeners[type] || []).forEach((fn) => fn({ type }));
    },
    closest() {
      return this._row;
    },
    querySelector(sel) {
      return this._row ? this._row.querySelector(sel) : null;
    },
    querySelectorAll() {
      return [];
    },
  };
}

function rowFields(row) {
  return row.querySelectorAll('.js-row-amount, input[name="description"], input[name="date"]');
}

function makeRow({ ticked, amount, description, date }) {
  const include = makeInput({ name: 'include', type: 'checkbox', checked: ticked });
  const amountEl = makeInput({ name: 'amount', className: 'form-control js-row-amount', value: amount });
  const descEl = makeInput({ name: 'description', value: description });
  const dateEl = makeInput({ name: 'date', value: date });
  const row = {
    querySelector(sel) {
      if (sel === 'input[name="include"]') return include;
      if (sel === '.js-row-amount') return amountEl;
      if (sel === 'input[name="description"]') return descEl;
      if (sel === 'input[name="date"]') return dateEl;
      return null;
    },
    querySelectorAll(sel) {
      if (sel === '.js-row-amount, input[name="description"], input[name="date"]') {
        return [amountEl, descEl, dateEl];
      }
      return [];
    },
  };
  [include, amountEl, descEl, dateEl].forEach((el) => {
    el._row = row;
  });
  return row;
}

function buildForm(rows) {
  const tbody = {
    querySelectorAll(sel) {
      return sel === 'tr' ? rows : [];
    },
  };
  rows.forEach((row) => {
    const include = row.querySelector('input[name="include"]');
    include.closest = function (tag) {
      if (tag === 'tbody') return tbody;
      return row;
    };
  });
  return {
    id: 'ocr-review-form',
    _rows: rows,
    _listeners: {},
    addEventListener(type, fn) {
      (this._listeners[type] ||= []).push(fn);
    },
    querySelectorAll(sel) {
      if (sel === 'input[name="include"]') {
        return rows.map((r) => r.querySelector('input[name="include"]'));
      }
      if (sel === 'tbody tr') {
        return rows;
      }
      return [];
    },
    fieldsWithCustomValidity() {
      const bad = [];
      rows.forEach((row) => {
        rowFields(row).forEach((el) => {
          if (el._validity) bad.push(el);
        });
      });
      return bad;
    },
    dispatchSubmit() {
      const blocked = this.fieldsWithCustomValidity();
      if (blocked.length) {
        return {
          type: 'submit',
          defaultPrevented: false,
          nativeValidationBlocked: true,
          listenersRan: false,
        };
      }
      const event = {
        type: 'submit',
        defaultPrevented: false,
        nativeValidationBlocked: false,
        listenersRan: true,
        preventDefault() {
          this.defaultPrevented = true;
        },
      };
      (this._listeners.submit || []).forEach((fn) => fn(event));
      return event;
    },
  };
}

function loadScriptOnForm(form) {
  const context = {
    document: {
      getElementById(id) {
        return id === 'ocr-review-form' ? form : null;
      },
    },
    console,
  };
  vm.createContext(context);
  vm.runInContext(script, context);
}

function assertSubmitBlocked(form, label) {
  const ev = form.dispatchSubmit();
  if (ev.nativeValidationBlocked) {
    return;
  }
  if (!ev.listenersRan || !ev.defaultPrevented) {
    console.error(`Expected submit blocked: ${label}`);
    process.exit(1);
  }
}

function assertSubmitAllowed(form, label) {
  const invalid = form.fieldsWithCustomValidity();
  if (invalid.length) {
    console.error(
      `Expected no custom validity before submit (${label}); still: ${invalid[0]._validity}`,
    );
    process.exit(1);
  }
  const ev = form.dispatchSubmit();
  if (ev.nativeValidationBlocked) {
    console.error(`Native validation blocked submit unexpectedly: ${label}`);
    process.exit(1);
  }
  if (ev.defaultPrevented) {
    console.error(`Expected submit allowed: ${label}`);
    process.exit(1);
  }
}

const formUnticked = buildForm([
  makeRow({ ticked: true, amount: '150.00', description: 'EFT in', date: '2026-03-01' }),
  makeRow({ ticked: false, amount: '', description: 'Notice', date: '2026-03-02' }),
]);
loadScriptOnForm(formUnticked);
assertSubmitAllowed(formUnticked, 'unticked blank notice');

const formTickedBlank = buildForm([
  makeRow({ ticked: true, amount: '', description: 'Notice', date: '2026-03-02' }),
]);
loadScriptOnForm(formTickedBlank);
assertSubmitBlocked(formTickedBlank, 'ticked blank notice');
const tickedRow = formTickedBlank.querySelectorAll('tbody tr')[0];
const amountEl = tickedRow.querySelector('.js-row-amount');
amountEl.value = '10.00';
amountEl.dispatchEvent('input');
assertSubmitAllowed(formTickedBlank, 'amount typed after block');

const formUntick = buildForm([
  makeRow({ ticked: true, amount: '', description: 'Notice', date: '2026-03-02' }),
]);
loadScriptOnForm(formUntick);
assertSubmitBlocked(formUntick, 'before untick');
const includeEl = formUntick.querySelectorAll('tbody tr')[0].querySelector('input[name="include"]');
includeEl.checked = false;
includeEl.dispatchEvent('change');
assertSubmitAllowed(formUntick, 'unticked after block');

if (!script.includes('event.preventDefault')) {
  console.error('Script missing preventDefault');
  process.exit(1);
}

console.log('ocr_review_submit_harness: ok');