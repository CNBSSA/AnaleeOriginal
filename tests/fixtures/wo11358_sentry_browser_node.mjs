/**
 * WO #11358 — executes shipped static/js/sentry_browser.js under Node with a stub Sentry.
 */
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";

const require = createRequire(import.meta.url);
const root = path.resolve(fileURLToPath(import.meta.url), "../../..");
const api = require(path.join(root, "static/js/sentry_browser.js"));

let assertionCalls = 0;

function assert(cond, msg) {
  assertionCalls += 1;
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

const JWT_P1 = "Q".repeat(36);
const JWT_P2 = "R".repeat(48);
const JWT_P3 = "S".repeat(43);
const JWT_SEG = `${JWT_P1}.${JWT_P2}.${JWT_P3}`;
const jwtUrl = api.scrubUrlDropsQueryAndToken(`https://app.example/${JWT_SEG}/page`);
assert(!jwtUrl.includes(JWT_P1), "long JWT-shaped path segment redacted in URL");
const jwtStack = api.scrubStackFramePath(`/bundles/${JWT_SEG}/main.js`);
assert(!jwtStack.includes(JWT_P1), "long JWT-shaped segment redacted in stack path");
assert(jwtStack.endsWith("/main.js"), "ordinary main.js basename kept beside JWT segment");

const two30 = `${"T".repeat(30)}.${"U".repeat(30)}`;
const tx30 = api.scrubUrlDropsQueryAndToken(`https://app.example/path/${two30}/end`);
assert(!tx30.includes("T".repeat(30)), "30.30 segment redacted in URL/transaction");
const stack30 = api.scrubStackFramePath(`/static/${two30}/app.js`);
assert(!stack30.includes("T".repeat(30)), "30.30 segment redacted in stack");

const three30 = `${"V".repeat(30)}.${"W".repeat(30)}.${"X".repeat(30)}`;
assert(
  !api.scrubUrlDropsQueryAndToken(`https://app.example/${three30}/z`).includes("V".repeat(30)),
  "30.30.30 segment redacted",
);

const alphaTwo = "abcdefghijkl.mnopqrstuvwx";
assert(
  !api.scrubUrlDropsQueryAndToken(`https://app.example/${alphaTwo}/end`).includes("abcdefghijkl"),
  "alpha-only two-part dotted segment redacted",
);

const ordinaryRoute = api.scrubUrlDropsQueryAndToken(
  "https://app.example/company-profile/settings?tab=1",
);
assert(ordinaryRoute.includes("/company-profile/settings"), "ordinary hyphenated route kept");

const longInline = `${JWT_P1}.${JWT_P2}`;
const inlineScrub = api.scrubMessageRedactsEmail(`boom ${longInline} done`);
assert(!inlineScrub.includes(JWT_P1.slice(0, 10)), "long dotted inline token redacted whole in message");
assert(!inlineScrub.match(/[QR]{10,}/), "no 10+ char fragment from long inline token");

const dottedInMsg = api.scrubMessageRedactsEmail(
  "fail token signed.eyJhbGciOiJIUzI1NiJ9.payload.sig here",
);
assert(!dottedInMsg.includes("eyJhbGciOi"), "dotted signed token redacted in message");

const stackJs = api.scrubStackFramePath("static/js/app.js?v=1");
assert(stackJs === "static/js/app.js", "ordinary .js filename preserved, query stripped");
const bootStack = api.scrubStackFramePath("static/js/bootstrap.bundle.min.js?v=1");
assert(
  bootStack === "static/js/bootstrap.bundle.min.js",
  "bootstrap.bundle.min.js basename preserved",
);
const plotlyStack = api.scrubStackFramePath("https://cdn.plot.ly/plotly-latest.min.js");
assert(
  plotlyStack === "https://cdn.plot.ly/plotly-latest.min.js",
  "plotly-latest.min.js preserved on origin URL",
);
const appV2 = api.scrubStackFramePath("static/js/app.v2.js");
assert(appV2 === "static/js/app.v2.js", "app.v2.js preserved");
const mainJs = api.scrubStackFramePath("/assets/main.js?hash=deadbeef");
assert(mainJs === "/assets/main.js", "main.js preserved, query stripped");

const pctJwtSeg = `${JWT_P1}%2E${JWT_P2}%2E${JWT_P3}`;
const pctJwtUrl = api.scrubUrlDropsQueryAndToken(`https://app.example/${pctJwtSeg}/page`);
assert(!pctJwtUrl.includes(JWT_P1), "percent-encoded JWT segment redacted in URL");
const doublePctJwtSeg = `${JWT_P1}%252E${JWT_P2}%252E${JWT_P3}`;
const doublePctUrl = api.scrubUrlDropsQueryAndToken(
  `https://app.example/${doublePctJwtSeg}/page`,
);
assert(!doublePctUrl.includes(JWT_P1), "double percent-encoded JWT segment redacted in URL");
const doublePctTx = api.scrubUrlDropsQueryAndToken(
  `https://app.example/tx/${doublePctJwtSeg}/end`,
);
assert(!doublePctTx.includes(JWT_P1), "double-encoded segment redacted in transaction path");
const doublePctStack = api.scrubStackFramePath(`/bundles/${doublePctJwtSeg}/analyze.js`);
assert(!doublePctStack.includes(JWT_P1), "double-encoded segment redacted in stack");
assert(doublePctStack.includes("analyze.js"), "analyze.js kept beside double-encoded segment");
const plusPath = api.scrubUrlDropsQueryAndToken("https://app.example/a+b/c/route");
assert(plusPath.includes("a+b"), "path plus not turned into space during decode");
const paddedB64 = "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dmd3eXoxMjM0NTY3ODkw==";
assert(paddedB64.length >= 16 && paddedB64.includes("=="), "padded specimen shape");
const paddedUrl = api.scrubUrlDropsQueryAndToken(`https://app.example/tok/${paddedB64}/end`);
assert(!paddedUrl.includes(paddedB64.slice(0, 16)), "padded base64 path segment redacted");

const consecutiveDottedUrl = api.scrubUrlDropsQueryAndToken(
  "https://app.example/aaa111.bbb222.ccc333/ddd444.eee555.fff666/page",
);
assert(!consecutiveDottedUrl.includes("ddd444"), "second dotted path segment redacted");
assert(!consecutiveDottedUrl.includes("aaa111"), "first dotted path segment redacted");
const twoPartUrl = api.scrubUrlDropsQueryAndToken(
  "https://app.example/path/abc123def456.ghi789jkl012/end",
);
assert(!twoPartUrl.includes("abc123def456"), "two-part dotted path segment redacted");
const stackSigned = api.scrubStackFramePath(
  "/bundles/signed.eyJhbGciOiJIUzI1NiJ9.payload.sig/app.js",
);
assert(!stackSigned.includes("eyJhbGciOi"), "signed segment redacted in stack path");
assert(stackSigned.includes("app.js"), "ordinary .js basename preserved");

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
assert(
  !api.isValidDsn("https://examplePublicKey@o0.ingest.sentry.io/0/"),
  "trailing slash rejected",
);
assert(
  !api.isValidDsn("https://key_with_underscore@o0.ingest.sentry.io/0"),
  "non-alphanumeric public key rejected",
);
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

const E3_SPECIMEN = "SECRETTOKEN123";
const DOTTED_E3 =
  "signed.eyJhbGciOiJIUzI1NiJ9." + E3_SPECIMEN + ".sig";
const TWO_PART_E3 = "abc123def456.ghi789jkl012";

const PHONE_SPEC = "+27821234567";
const ID_SPEC = "8001015009087";
const syntheticEvent = {
  event_id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  timestamp: 1730000000,
  platform: "javascript",
  level: "error",
  logger: "test.logger." + E3_SPECIMEN,
  release: "rel-" + DOTTED_E3,
  environment: "staging",
  fingerprint: [JWT_SEG, E3_SPECIMEN],
  debug_meta: {
    images: [{ code_file: "/x/" + JWT_SEG + "/main.js", type: "source" }],
  },
  threads: {
    values: [
      {
        stacktrace: {
          frames: [
            {
              filename: "https://leak/" + JWT_SEG,
              function: "thr_" + E3_SPECIMEN,
              vars: { jwt: JWT_SEG },
            },
          ],
        },
      },
    ],
  },
  contexts: {
    browser: { name: "Chrome", version: "120", user_agent: "ua " + PHONE_SPEC },
    os: { name: "Linux" },
    device: { family: "Other" },
    custom: { jwt: JWT_SEG, email: "user@firm.co.za" },
    trace: { data: { tenant: E3_SPECIMEN } },
  },
  exception: {
    values: [
      {
        type: "Err" + E3_SPECIMEN,
        value: "Synthetic WO-11358 for user@firm.co.za " + DOTTED_E3 + " id " + ID_SPEC,
        mechanism: {
          type: "generic",
          handled: true,
          data: { jwt: JWT_SEG, phone: PHONE_SPEC },
        },
        stacktrace: {
          frames: [
            {
              filename:
                "https://app.example/client-explain/" + E3_SPECIMEN + "/step?q=1",
              abs_path: "static/js/analyze.js?v=2",
              function: "fn_" + E3_SPECIMEN,
              module: "mod_" + E3_SPECIMEN,
              lineno: 42,
              colno: 7,
              in_app: true,
              context_line: "var t = " + "a".repeat(28) + ";",
              pre_context: ["line " + DOTTED_E3, "user@firm.co.za"],
              post_context: [E3_SPECIMEN],
              vars: { secret: "nope" },
              unknown_frame_key: JWT_SEG,
            },
          ],
        },
      },
    ],
  },
  culprit: "/client-explain/" + E3_SPECIMEN + "/" + DOTTED_E3,
  request: {
    url: "https://app.example/workspace/enter?token=abc123&financial_year=2025",
    method: "GET",
    fragment: JWT_SEG,
    env: { CLIENT_EXPLAIN: E3_SPECIMEN, nested: { token: DOTTED_E3 } },
    cookies: { session: "x" },
    headers: { Authorization: "Bearer secret" },
    data: { explanation: "private" },
    unknown_request_key: "leak@example.com",
  },
  user: { email: "leak@example.com" },
  breadcrumbs: [{ message: "unsafe" }],
  tags: { tenant_id: "42" },
  extra: { token: "nope" },
  unknown_top_level: { nested: JWT_SEG },
  message: {
    formatted: "Reset " + "b".repeat(26) + " " + PHONE_SPEC,
    message: "param %s",
    params: [{ leak: E3_SPECIMEN }, ["nested", DOTTED_E3], "user@leak.example"],
  },
  transaction:
    "GET /path/" + TWO_PART_E3 + "/client-explain/" + E3_SPECIMEN + "/",
};
const scrubbedEvent = opts.beforeSend(structuredClone(syntheticEvent));
const serialized = JSON.stringify(scrubbedEvent);
assert(!serialized.includes("SECRETTOKEN123"), "E3 token absent from event");
assert(!serialized.includes("abc123def456"), "two-part specimen absent from event");
assert(!serialized.includes("ghi789jkl012"), "two-part specimen tail absent from event");
assert(serialized.includes("[token_redacted]"), "frame function/module/type scrubbed to placeholder");
assert(!serialized.includes("ErrSECRET"), "exception type specimen scrubbed");
assert(!serialized.includes("eyJhbGciOi"), "dotted specimen absent from event");
assert(!serialized.includes('"context_line"'), "frame context_line deleted");
assert(!serialized.includes('"pre_context"'), "frame pre_context deleted");
assert(!serialized.includes('"post_context"'), "frame post_context deleted");
assert(serialized.includes("analyze.js"), "ordinary stack .js filename kept");
assert(!serialized.includes("analyze.js?v"), "query stripped from stack path");
assert(!serialized.includes("user@firm.co.za"), "email absent");
assert(!serialized.includes("Bearer secret"), "headers stripped");
assert(!serialized.includes('"breadcrumbs"'), "breadcrumbs removed");
assert(!serialized.includes('"tags"'), "tags removed");
assert(!serialized.includes('"vars"'), "frame vars removed");
assert(!serialized.includes("abc123"), "workspace query token absent");
assert(!serialized.includes("tenant_id"), "tenant tags removed");
assert(!serialized.includes('"fingerprint"'), "fingerprint dropped by allowlist");
assert(!serialized.includes('"debug_meta"'), "debug_meta dropped");
assert(!serialized.includes('"threads"'), "threads dropped");
assert(!serialized.includes('"custom"'), "custom context dropped");
assert(!serialized.includes("unknown_top_level"), "unknown top-level key dropped");
assert(!serialized.includes("unknown_request_key"), "unknown request key dropped");
assert(!serialized.includes("unknown_frame_key"), "unknown frame key dropped");
assert(!serialized.includes(JWT_P1.slice(0, 12)), "JWT absent from allowlisted event");
assert(!serialized.includes(PHONE_SPEC), "phone specimen absent from event");
assert(!serialized.includes(ID_SPEC), "SA id specimen absent from event");
assert(serialized.includes('"lineno":42'), "frame lineno preserved");
assert(serialized.includes('"colno":7'), "frame colno preserved");
assert(serialized.includes('"method":"GET"'), "request method preserved");
assert(serialized.includes("analyze.js"), "ordinary stack .js filename kept");

const CURE6_JWT_FIELD =
  JWT_P1 + "." + JWT_P2 + "." + JWT_P3;
const cure6MessageEvent = opts.beforeSend({
  event_id: CURE6_JWT_FIELD,
  timestamp: "not-a-number",
  platform: "python",
  level: "super-critical",
  environment: "qa-leak",
  request: { url: "https://app.example/safe", method: "FETCH", fragment: CURE6_JWT_FIELD },
  contexts: {
    browser: {
      name: "Chrome",
      version: "120",
      user_agent: "ua " + PHONE_SPEC,
      [CURE6_JWT_FIELD]: "browser-jwt-field",
      screen_width: 1920,
    },
    os: { name: "Linux", build: ID_SPEC },
    device: { family: "Other", battery_level: 0.9 },
  },
  message: {
    formatted: "ok " + PHONE_SPEC,
    message: "detail user@firm.co.za",
    params: [
      { leak: E3_SPECIMEN, email: "k@l.co" },
      ["nested", DOTTED_E3],
      "plain " + PHONE_SPEC,
    ],
    unknown_message_key: CURE6_JWT_FIELD,
    nested_secret: { jwt: CURE6_JWT_FIELD, email: "a@b.co" },
  },
  exception: {
    values: [
      {
        type: "Err",
        value: "v",
        mechanism: { type: "generic", handled: "yes" },
        stacktrace: {
          frames: [
            {
              filename: "static/js/analyze.js",
              lineno: "42",
              colno: -1,
              in_app: "true",
            },
          ],
        },
      },
    ],
  },
});
const c6 = JSON.stringify(cure6MessageEvent);
assert(!c6.includes(CURE6_JWT_FIELD), "synthetic JWT absent from cure6 scrubbed event");
assert(!c6.includes("user@firm.co.za"), "email absent from message allowlist rebuild");
assert(!c6.includes(PHONE_SPEC), "phone absent from cure6 event");
assert(!c6.includes(ID_SPEC), "id-shaped number absent from contexts");
assert(!c6.includes("unknown_message_key"), "unknown message keys dropped");
assert(!c6.includes('"leak"'), "object message params dropped");
assert(!c6.includes("user_agent"), "non-allowlisted browser context field dropped");
assert(!c6.includes("screen_width"), "numeric browser context field dropped");
assert(!c6.includes('"event_id"'), "invalid JWT event_id dropped");
assert(!c6.includes('"timestamp"'), "invalid timestamp dropped");
assert(!c6.includes("python"), "invalid platform dropped");
assert(!c6.includes("super-critical"), "invalid level dropped");
assert(!c6.includes("qa-leak"), "non-allowlisted environment dropped");
assert(!c6.includes("FETCH"), "invalid request method dropped");
assert(!c6.includes('"lineno"'), "non-integer lineno dropped");
assert(!c6.includes('"colno"'), "negative colno dropped");
assert(!c6.includes('"in_app"'), "non-boolean in_app dropped");
assert(c6.includes("plain "), "scrubbed string param kept in message params");
assert(c6.includes('"browser"'), "allowlisted browser name/version kept");
assert(c6.includes("analyze.js"), "analyze.js kept under scalar validation");

const CURE7_EMAIL = "cure7user@leak.example";
const CURE7_PHONE = "+27829998877";
const cure7EmailUrl = api.scrubUrlDropsQueryAndToken(
  `https://app.example/leaks/${CURE7_EMAIL}/end`,
);
assert(!cure7EmailUrl.includes(CURE7_EMAIL), "plain email path segment redacted (cure7a)");
const cure7PhoneUrl = api.scrubUrlDropsQueryAndToken(
  `https://app.example/p/${CURE7_PHONE}/z`,
);
assert(!cure7PhoneUrl.includes(CURE7_PHONE), "plain plus-phone path segment redacted (cure7a)");
const cure7Tilde = `${"a".repeat(20)}~${"b".repeat(20)}`;
const cure7TildeUrl = api.scrubUrlDropsQueryAndToken(
  `https://app.example/x/${cure7Tilde}/end`,
);
assert(!cure7TildeUrl.includes(cure7Tilde), "tilde-joined token path segment redacted (cure7a)");
const CURE7_JWT = `${"J".repeat(36)}.${"K".repeat(48)}.${"L".repeat(43)}`;
const cure7JwtJsUrl = api.scrubUrlDropsQueryAndToken(
  `https://app.example/${CURE7_JWT}.js/z`,
);
assert(!cure7JwtJsUrl.includes(CURE7_JWT.slice(0, 12)), "JWT with .js suffix redacted (cure7b)");
assert(
  api.scrubStackFramePath(`https://cdn.example/${CURE7_JWT}.min.js`).includes(
    "[segment_redacted]",
  ),
  "JWT.min.js segment redacted in stack (cure7b)",
);
assert(
  api.scrubStackFramePath("static/js/plotly-latest.min.js") ===
    "static/js/plotly-latest.min.js",
  "plotly-latest.min.js survives bounded source exemption (cure7b)",
);
const cure7Opts = api.buildInitOptions({
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
});
const cure7BadTs = cure7Opts.beforeSend({
  timestamp: 9001015009087,
  platform: "javascript",
  level: "error",
});
const cure7BadSer = JSON.stringify(cure7BadTs);
assert(!cure7BadSer.includes("9001015009087"), "13-digit ID-shaped timestamp dropped (cure7c)");
assert(
  !cure7BadSer.includes("27825551234") &&
    JSON.stringify(
      cure7Opts.beforeSend({ timestamp: 1e30, platform: "javascript", level: "error" }),
    ).includes('"timestamp"') === false,
  "huge timestamp dropped (cure7c)",
);
const cure7Good = JSON.stringify(
  cure7Opts.beforeSend({ timestamp: 1730000000, platform: "javascript", level: "error" }),
);
assert(cure7Good.includes("1730000000"), "plausible epoch timestamp kept (cure7c)");

const CURE8_ID = "9001015009087";
const CURE8_CHUNK_A = "P".repeat(15);
const CURE8_CHUNK_B = "Q".repeat(15);
const cure8PhoneUrl = api.scrubUrlDropsQueryAndToken(
  "https://app.example/082-555-1234/z",
);
assert(!cure8PhoneUrl.includes("082-555"), "hyphen-local phone segment redacted (cure8a)");
const cure8IdHyphenUrl = api.scrubUrlDropsQueryAndToken(
  `https://app.example/${CURE8_ID.slice(0, 6)}-${CURE8_ID.slice(6)}/z`,
);
assert(!cure8IdHyphenUrl.includes(CURE8_ID.slice(0, 6)), "hyphenated 13-digit ID redacted (cure8a)");
const cure8IdJs = api.scrubUrlDropsQueryAndToken(
  `https://app.example/${CURE8_ID}.js/z`,
);
assert(!cure8IdJs.includes(CURE8_ID), "13-digit.js path segment redacted (cure8b)");
const cure8JoinTilde = api.scrubUrlDropsQueryAndToken(
  `https://app.example/${CURE8_CHUNK_A}~${CURE8_CHUNK_B}/z`,
);
assert(!cure8JoinTilde.includes(CURE8_CHUNK_A.slice(0, 8)), "tilde-joined alnum totals redacted (cure8b)");
const cure8LongHost = api.scrubUrlDropsQueryAndToken(
  `https://x${"Y".repeat(20)}.example.com/path`,
);
assert(cure8LongHost.includes("[host_redacted]"), "long-token host label redacted (cure8c)");
assert(!cure8LongHost.includes("YYYY"), "long host fragment absent (cure8c)");
const cure8IdHost = api.scrubUrlDropsQueryAndToken(
  `https://${CURE8_ID}.evil.example.com/r`,
);
assert(cure8IdHost.includes("[host_redacted]"), "13-digit host label redacted (cure8c)");
const cure8EncEmail = api.scrubMessageRedactsEmail("fail user%40firm.co.za end");
assert(!cure8EncEmail.includes("user"), "percent-encoded email fully redacted (cure8d)");
assert(cure8EncEmail.includes("[email_redacted]"), "encoded email placeholder (cure8d)");
const cure8Frac = api.buildInitOptions({
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
});
const cure8FracEv = cure8Frac.beforeSend({
  timestamp: 1702500000.789,
  platform: "javascript",
  level: "error",
});
assert(
  JSON.stringify(cure8FracEv).includes("1702500000.789"),
  "fractional plausible timestamp kept (cure8e)",
);

const CURE10_ENC_NODOT = "alice%40firm%2Ecom";
const CURE10_ENC_DBL = "alice%2540firm%252Ecom";
const CURE10_JS_24 = "twentyfourcharwordherexx.js";
const cure10Msg = api.scrubMessageRedactsEmail("fail " + CURE10_ENC_NODOT + " end");
assert(!cure10Msg.includes("alice"), "no-literal-dot encoded email redacted (cure10a)");
assert(!cure10Msg.includes("%40"), "encoded @ absent after cure10a redaction");
assert(cure10Msg.includes("[email_redacted]"), "cure10a email placeholder");
assert(
  api.scrubMessageRedactsEmail("pct 100%25 fine").includes("100%25"),
  "ordinary percent encoding not destroyed (cure10a)",
);
const cure10Opts = api.buildInitOptions({
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
});
const cure10Ev = cure10Opts.beforeSend({
  platform: "javascript",
  level: "error",
  timestamp: 1730000001,
  logger: "lg-" + CURE10_ENC_DBL,
  message: { formatted: "x " + CURE10_ENC_NODOT },
  exception: {
    values: [{ value: CURE10_ENC_NODOT, mechanism: { type: CURE10_ENC_DBL } }],
  },
});
const cure10Ser = JSON.stringify(cure10Ev);
assert(!cure10Ser.includes("alice"), "encoded email absent from serialised event (cure10a)");
assert(!cure10Ser.includes("%2540"), "double-encoded fragment absent (cure10a)");
assert(
  api.scrubStackFramePath("/static/" + CURE10_JS_24) === "/static/" + CURE10_JS_24,
  "24-char alpha .js basename survives stack scrub (cure10b)",
);
assert(
  api
    .scrubUrlDropsQueryAndToken(
      "https://app.example/static/" + CURE10_JS_24 + "/z",
    )
    .includes(CURE10_JS_24),
  "24-char alpha .js survives URL path scrub (cure10b)",
);

/* cure 11 — percent local + literal @ + encoded domain (and cross-product tails) */
const CURE11_A = "%61lice@firm%2Ecom";
const CURE11_B = "alice%2Bdot@firm%2Ecom";
const CURE11_C = "alice%2Esmith@firm%2Ecom";
const CURE11_D = "alice%5Fsmith@firm%2Ecom";
const CURE11_E = "alice%2Dsmith@firm%2Ecom";
const CURE11_F = "alice%252Bdot@firm%252Ecom";
const CURE11_G = "alice@mail.firm%2Eco";
const CURE11_H = "plain@firm%2Ecom";
const CURE11_I = "alice%40firm%252Ecom";
const CURE11_J = "z%40sub.mail%2Efirm%2Ecom";
const cure11LineA = api.scrubMessageRedactsEmail("noise " + CURE11_A + " tail");
assert(!cure11LineA.includes("alice"), "cure11 a no alice wire leak");
assert(!cure11LineA.includes("%61lice"), "cure11 a encoded-letter local absent");
assert(!cure11LineA.includes("%2B"), "cure11 a plus-encoding absent");
assert(!cure11LineA.includes("%2E"), "cure11 a domain dot-encoding absent");
assert(!cure11LineA.includes("plain@"), "cure11 a plain local literal absent");
assert(!cure11LineA.includes("mail.firm"), "cure11 a subdomain literal absent");
assert(cure11LineA.includes("[email_redacted]"), "cure11 a email placeholder");
const cure11LineB = api.scrubMessageRedactsEmail("noise " + CURE11_B + " tail");
assert(!cure11LineB.includes("alice"), "cure11 b no alice wire leak");
assert(!cure11LineB.includes("%61lice"), "cure11 b encoded-letter local absent");
assert(!cure11LineB.includes("%2B"), "cure11 b plus-encoding absent");
assert(!cure11LineB.includes("%2E"), "cure11 b domain dot-encoding absent");
assert(!cure11LineB.includes("plain@"), "cure11 b plain local literal absent");
assert(!cure11LineB.includes("mail.firm"), "cure11 b subdomain literal absent");
assert(cure11LineB.includes("[email_redacted]"), "cure11 b email placeholder");
const cure11LineC = api.scrubMessageRedactsEmail("noise " + CURE11_C + " tail");
assert(!cure11LineC.includes("alice"), "cure11 c no alice wire leak");
assert(!cure11LineC.includes("%61lice"), "cure11 c encoded-letter local absent");
assert(!cure11LineC.includes("%2B"), "cure11 c plus-encoding absent");
assert(!cure11LineC.includes("%2E"), "cure11 c domain dot-encoding absent");
assert(!cure11LineC.includes("plain@"), "cure11 c plain local literal absent");
assert(!cure11LineC.includes("mail.firm"), "cure11 c subdomain literal absent");
assert(cure11LineC.includes("[email_redacted]"), "cure11 c email placeholder");
const cure11LineD = api.scrubMessageRedactsEmail("noise " + CURE11_D + " tail");
assert(!cure11LineD.includes("alice"), "cure11 d no alice wire leak");
assert(!cure11LineD.includes("%61lice"), "cure11 d encoded-letter local absent");
assert(!cure11LineD.includes("%2B"), "cure11 d plus-encoding absent");
assert(!cure11LineD.includes("%2E"), "cure11 d domain dot-encoding absent");
assert(!cure11LineD.includes("plain@"), "cure11 d plain local literal absent");
assert(!cure11LineD.includes("mail.firm"), "cure11 d subdomain literal absent");
assert(cure11LineD.includes("[email_redacted]"), "cure11 d email placeholder");
const cure11LineE = api.scrubMessageRedactsEmail("noise " + CURE11_E + " tail");
assert(!cure11LineE.includes("alice"), "cure11 e no alice wire leak");
assert(!cure11LineE.includes("%61lice"), "cure11 e encoded-letter local absent");
assert(!cure11LineE.includes("%2B"), "cure11 e plus-encoding absent");
assert(!cure11LineE.includes("%2E"), "cure11 e domain dot-encoding absent");
assert(!cure11LineE.includes("plain@"), "cure11 e plain local literal absent");
assert(!cure11LineE.includes("mail.firm"), "cure11 e subdomain literal absent");
assert(cure11LineE.includes("[email_redacted]"), "cure11 e email placeholder");
const cure11LineF = api.scrubMessageRedactsEmail("noise " + CURE11_F + " tail");
assert(!cure11LineF.includes("alice"), "cure11 f no alice wire leak");
assert(!cure11LineF.includes("%61lice"), "cure11 f encoded-letter local absent");
assert(!cure11LineF.includes("%2B"), "cure11 f plus-encoding absent");
assert(!cure11LineF.includes("%2E"), "cure11 f domain dot-encoding absent");
assert(!cure11LineF.includes("plain@"), "cure11 f plain local literal absent");
assert(!cure11LineF.includes("mail.firm"), "cure11 f subdomain literal absent");
assert(cure11LineF.includes("[email_redacted]"), "cure11 f email placeholder");
const cure11LineG = api.scrubMessageRedactsEmail("noise " + CURE11_G + " tail");
assert(!cure11LineG.includes("alice"), "cure11 g no alice wire leak");
assert(!cure11LineG.includes("%61lice"), "cure11 g encoded-letter local absent");
assert(!cure11LineG.includes("%2B"), "cure11 g plus-encoding absent");
assert(!cure11LineG.includes("%2E"), "cure11 g domain dot-encoding absent");
assert(!cure11LineG.includes("plain@"), "cure11 g plain local literal absent");
assert(!cure11LineG.includes("mail.firm"), "cure11 g subdomain literal absent");
assert(cure11LineG.includes("[email_redacted]"), "cure11 g email placeholder");
const cure11LineH = api.scrubMessageRedactsEmail("noise " + CURE11_H + " tail");
assert(!cure11LineH.includes("alice"), "cure11 h no alice wire leak");
assert(!cure11LineH.includes("%61lice"), "cure11 h encoded-letter local absent");
assert(!cure11LineH.includes("%2B"), "cure11 h plus-encoding absent");
assert(!cure11LineH.includes("%2E"), "cure11 h domain dot-encoding absent");
assert(!cure11LineH.includes("plain@"), "cure11 h plain local literal absent");
assert(!cure11LineH.includes("mail.firm"), "cure11 h subdomain literal absent");
assert(cure11LineH.includes("[email_redacted]"), "cure11 h email placeholder");
const cure11LineI = api.scrubMessageRedactsEmail("noise " + CURE11_I + " tail");
assert(!cure11LineI.includes("alice"), "cure11 i no alice wire leak");
assert(!cure11LineI.includes("%61lice"), "cure11 i encoded-letter local absent");
assert(!cure11LineI.includes("%2B"), "cure11 i plus-encoding absent");
assert(!cure11LineI.includes("%2E"), "cure11 i domain dot-encoding absent");
assert(!cure11LineI.includes("plain@"), "cure11 i plain local literal absent");
assert(!cure11LineI.includes("mail.firm"), "cure11 i subdomain literal absent");
assert(cure11LineI.includes("[email_redacted]"), "cure11 i email placeholder");
const cure11LineJ = api.scrubMessageRedactsEmail("noise " + CURE11_J + " tail");
assert(!cure11LineJ.includes("alice"), "cure11 j no alice wire leak");
assert(!cure11LineJ.includes("%61lice"), "cure11 j encoded-letter local absent");
assert(!cure11LineJ.includes("%2B"), "cure11 j plus-encoding absent");
assert(!cure11LineJ.includes("%2E"), "cure11 j domain dot-encoding absent");
assert(!cure11LineJ.includes("plain@"), "cure11 j plain local literal absent");
assert(!cure11LineJ.includes("mail.firm"), "cure11 j subdomain literal absent");
assert(cure11LineJ.includes("[email_redacted]"), "cure11 j email placeholder");
assert(
  api.scrubMessageRedactsEmail("pct 100%25 fine").includes("100%25"),
  "cure11 ordinary percent encoding preserved",
);
assert(
  api.scrubMessageRedactsEmail("path%2Fstatic%2Fapp.js ok").includes("path%2Fstatic"),
  "cure11 path percent segments not wholesale-destroyed",
);
const cure11Opts = api.buildInitOptions({
  dsn: "https://example@o0.ingest.sentry.io/0",
  environment: "staging",
  sampleRate: 1.0,
});
const CURE11_SER_SPEC = CURE11_A;
const CURE11_SER_DBL = CURE11_F;
const cure11Ev = cure11Opts.beforeSend({
  platform: "javascript",
  level: "error",
  timestamp: 1730000002,
  logger: "lg-" + CURE11_SER_DBL,
  release: "rel-" + CURE11_B,
  message: { formatted: "m " + CURE11_SER_SPEC, params: [CURE11_E] },
  exception: {
    values: [
      {
        type: "TypeError",
        value: CURE11_SER_SPEC,
        mechanism: { type: CURE11_SER_DBL },
        stacktrace: {
          frames: [
            {
              filename: "static/js/analyze.js",
              function: "run_" + CURE11_C,
              module: "mod." + CURE11_D,
              lineno: 4,
              in_app: true,
            },
          ],
        },
      },
    ],
  },
  contexts: {
    browser: { name: "Chrome", version: "ctx-" + CURE11_F },
    rogue: { secret: "drop" },
  },
});
const cure11Ser = JSON.stringify(cure11Ev);
assert(!cure11Ser.includes("alice"), "cure11 serialised event absent alice");
assert(!cure11Ser.includes("%61lice"), "cure11 serialised event absent %61lice");
assert(!cure11Ser.includes("%2B"), "cure11 serialised event absent %2B");
assert(!cure11Ser.includes("%2E"), "cure11 serialised event absent %2E");
assert(!cure11Ser.includes("%252B"), "cure11 serialised event absent %252B");
assert(!cure11Ser.includes("%252E"), "cure11 serialised event absent %252E");
assert(!cure11Ser.includes("plain@"), "cure11 serialised event absent plain@");
assert(!cure11Ser.includes("mail.firm"), "cure11 serialised event absent mail.firm");
assert(cure11Ser.includes("TypeError"), "cure11 ordinary type kept");
assert(cure11Ser.includes("analyze.js"), "cure11 ordinary js basename kept (cure10b)");

const srcJs = require("node:fs").readFileSync(
  path.join(root, "static/js/sentry_browser.js"),
  "utf8",
);
assert(!srcJs.includes("captureSyntheticForTest"), "no runtime test hook in product JS");
assert(!srcJs.includes("DOMContentLoaded"), "init is synchronous, not deferred");

const fixtureSrc = require("node:fs").readFileSync(fileURLToPath(import.meta.url), "utf8");
const derivedAssertCount = (fixtureSrc.match(/^\s*assert\(/gm) || []).length;
assert(
  assertionCalls === derivedAssertCount - 1,
  `assertion tally ${assertionCalls} !== derived ${derivedAssertCount - 1}`,
);
console.log(`wo11358_sentry_browser_node: ${derivedAssertCount} assertions OK`);
process.exit(0);