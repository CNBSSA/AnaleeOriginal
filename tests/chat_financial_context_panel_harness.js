#!/usr/bin/env node
/**
 * Execute updateFinancialContext from templates/chat/chat_interface.html
 * against a JSON context on stdin. Prints { "summary": "<innerHTML>" }.
 */
const fs = require('fs');
const vm = require('vm');

const templatePath = process.argv[2];
if (!templatePath) {
  console.error('usage: chat_financial_context_panel_harness.js <chat_interface.html>');
  process.exit(2);
}

const context = JSON.parse(fs.readFileSync(0, 'utf8'));
const src = fs.readFileSync(templatePath, 'utf8');
const marker = 'function updateFinancialContext(context)';
const start = src.indexOf(marker);
if (start < 0) {
  console.error('updateFinancialContext not found');
  process.exit(2);
}
const end = src.indexOf('\n    }\n});', start);
if (end < 0) {
  console.error('updateFinancialContext end not found');
  process.exit(2);
}
const fnSource = src.slice(start, end + '\n    }'.length);

let summaryHtml = '';
let transactionsHtml = '';
const document = {
  getElementById(id) {
    if (id === 'financial-summary') {
      return {
        set innerHTML(v) { summaryHtml = v; },
        get innerHTML() { return summaryHtml; },
      };
    }
    if (id === 'recent-transactions') {
      return {
        set innerHTML(v) { transactionsHtml = v; },
        get innerHTML() { return transactionsHtml; },
      };
    }
    return { set innerHTML(_v) {}, get innerHTML() { return ''; } };
  },
};

vm.runInNewContext(`${fnSource}\nupdateFinancialContext(context);`, {
  document,
  context,
  console,
});

process.stdout.write(JSON.stringify({ summary: summaryHtml, transactions: transactionsHtml }));