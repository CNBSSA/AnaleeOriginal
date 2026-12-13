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

const numericPath = api.scrubUrlDropsQueryAndToken(
  "https://app.example/company/123/analyze/9876",
);
assert(!numericPath.includes("/123/"), "short numeric path segment redacted");
assert(!numericPath.includes("/9876"), "four-digit numeric segment redacted");

const dottedToken = api.scrubClientExplainPath(
  "/files/signed.eyJhbGciOiJIUzI1NiJ9.payload.sig/step",
);
assert(!dottedToken.includes("eyJhbGciOi"), "dotted signed token segment redacted");

const pathScrub = api.scrubClientExplainPath("/client-explain/SECRET123/step");
assert(pathScrub === "/client-explain/[token]/step", "client explain token segment");

const shortTokenMsg = api.scrubMessageRedactsEmail(
  "x".repeat(28) + " leaked",
);
assert(shortTokenMsg.includes("[token_redacted]"), "24–31 char token redacted in message");

const msg = api.scrubMessageRedactsEmail("Error for user@firm.co.za");
assert(!msg.includes("user@firm.co.za"), "email redacted");
assert(msg.includes("[email_redacted]"), "email placeholder");

assert(api.isValidDsn("https://examplePublicKey@o0.ingest.sentry.io/0"), "valid https DSN");
assert(!api.isValidDsn("http://examplePublicKey@o0.ingest.sentry.io/0"), "http DSN rejected");
assert(
  !api.isValidDsn("https://pub:secret@o0.ingest.sentry.io/0"),
  "secret DSN rejected",
);
assert(!api.isValidRuntimeConfig({ enabled: true, dsn: "https://x@o0.ingest.sentry.io/0", environment: "staging", sampleRate: NaN }), "NaN rate inert");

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

globalThis.Sentry = {
  inboundFiltersIntegration: (cfg) => ({ name: "InboundFilters", __cfg: cfg }),
};
const inbound = opts
  .integrations([{ name: "InboundFilters" }, { name: "Breadcrumbs" }])
  .find((i) => i.name === "InboundFilters");
assert(inbound.__cfg && inbound.__cfg.disableErrorDefaults === true, "Script error kept via disableErrorDefaults");
assert(
  opts.ignoreErrors.length === 2 &&
    opts.ignoreErrors.every((e) => String(e).includes("ResizeObserver")),
  "only ResizeObserver ignoreErrors",
);

const syntheticEvent = {
  exception: {
    values: [
      {
        value: "Synthetic WO-11358 for user@firm.co.za",
        stacktrace: {
          frames: [
            {
              filename: "https://app.example/client-explain/SECRETTOKEN123/step?q=1",
              context_line: "var t = " + "a".repeat(28) + ";",
              vars: { secret: "nope" },
            },
          ],
        },
      },
    ],
  },
  request: {
    url: "https://app.example/workspace/enter?token=abc123&financial_year=2025",
    cookies: { session: "x" },
    headers: { Authorization: "Bearer secret" },
    data: { explanation: "private" },
  },
  user: { email: "leak@example.com" },
  breadcrumbs: [{ message: "unsafe" }],
  tags: { tenant_id: "42" },
  extra: { token: "nope" },
  message: {
    formatted: "Reset " + "b".repeat(26),
    message: "param %s",
    params: ["user@leak.example"],
  },
  transaction: "GET /client-explain/SECRETTOKEN123/",
};
const scrubbedEvent = opts.beforeSend(structuredClone(syntheticEvent));
const serialized = JSON.stringify(scrubbedEvent);
assert(!serialized.includes("SECRETTOKEN123"), "E3 token absent from event");
assert(!serialized.includes("user@firm.co.za"), "email absent");
assert(!serialized.includes("Bearer secret"), "headers stripped");
assert(!serialized.includes('"breadcrumbs"'), "breadcrumbs removed");
assert(!serialized.includes('"tags"'), "tags removed");
assert(!serialized.includes('"vars"'), "frame vars removed");
assert(!serialized.includes("abc123"), "workspace query token absent");
assert(!serialized.includes("tenant_id"), "tenant tags removed");

const srcJs = require("node:fs").readFileSync(
  path.join(root, "static/js/sentry_browser.js"),
  "utf8",
);
assert(!srcJs.includes("captureSyntheticForTest"), "no runtime test hook in product JS");
assert(!srcJs.includes("DOMContentLoaded"), "init is synchronous, not deferred");

console.log("wo11358_sentry_browser_node: 25 assertions OK");
process.exit(0);