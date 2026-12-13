/**
 * WO #11358 — executes shipped static/js/sentry_browser.js under Node with a stub Sentry.
 */
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";

const require = createRequire(import.meta.url);
const root = path.resolve(fileURLToPath(import.meta.url), "../../..");
const api = require(path.join(root, "static/js/sentry_browser.js"));

function assert(cond, msg) {
  if (!cond) {
    console.error("FAIL:", msg);
    process.exit(1);
  }
}

const url = "https://app.example/analyze?token=abc&financial_year=2025";
const scrubbedUrl = api.scrubUrlDropsQueryAndToken(url);
assert(!scrubbedUrl.includes("token"), "query token must be stripped");
assert(!scrubbedUrl.includes("financial_year"), "query params removed");
assert(scrubbedUrl.includes("/analyze"), "path preserved");

const pathScrub = api.scrubClientExplainPath("/client-explain/SECRET123/step");
assert(pathScrub === "/client-explain/[token]/step", "client explain token segment");

const msg = api.scrubMessageRedactsEmail("Error for user@firm.co.za");
assert(!msg.includes("user@firm.co.za"), "email redacted");
assert(msg.includes("[email_redacted]"), "email placeholder");

const opts = api.buildInitOptions({
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
});
assert(opts.sendDefaultPii === false, "sendDefaultPii false");
const integrationNames = opts
  .integrations([{ name: "Breadcrumbs" }, { name: "InboundFilters" }])
  .map((i) => i.name);
assert(!integrationNames.includes("Breadcrumbs"), "breadcrumbs integration dropped");

const { scrubbedEvent } = api.captureSyntheticForTest({}, opts);
const serialized = JSON.stringify(scrubbedEvent);
assert(!serialized.includes("SECRETTOKEN123"), "E3 token absent from event");
assert(!serialized.includes("user@firm.co.za"), "email absent");
assert(!serialized.includes("Bearer secret"), "headers stripped");
assert(!serialized.includes('"breadcrumbs"'), "breadcrumbs removed");
assert(!serialized.includes("abc123"), "workspace query token absent");

console.log("wo11358_sentry_browser_node: 9 assertions OK");
process.exit(0);