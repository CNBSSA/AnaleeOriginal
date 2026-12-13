/**
 * Work #11358 — privacy-safe browser Sentry (errors only).
 * Loaded only when SENTRY_BROWSER_DSN + allowlisted SENTRY_BROWSER_ENVIRONMENT are set.
 */
(function (root, factory) {
  var api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.AnaleeSentryBrowser = api;
    try {
      api.bootFromDom(root);
    } catch (_bootErr) {
      /* CDN/init must never break the page */
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var EMAIL_RE = /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g;
  var URL_INLINE_RE = /https?:\/\/[^\s"'<>]+/gi;
  var TOKENISH_RE = /[A-Za-z0-9_-]{24,}/g;
  /** Short URL-safe secrets (e.g. client-explain path tokens) — letters and digits both present. */
  var SHORT_URLSAFE_SECRET_RE = /[A-Za-z0-9_-]{12,23}/g;
  var UUID_RE =
    /[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}/gi;
  var PHONE_RE = /(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3}[\s-]?\d{4,}/g;

  var STRICT_DSN_RE =
    /^https:\/\/[A-Za-z0-9]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ingest(?:\.[a-z0-9-]+)?\.sentry\.io\/\d+$/i;

  /** itsdangerous/JWT-shaped tokens with short dotted segments (each part may be <24 chars). */
  var DOTTED_SIGNED_TOKEN_RE =
    /(?:[A-Za-z0-9_-]{1,23}\.){2,}[A-Za-z0-9_-]{1,23}/g;
  /** Non-global: safe for .test() on a single segment without lastIndex bleed. */
  var DOTTED_SIGNED_TOKEN_TEST_RE =
    /(?:[A-Za-z0-9_-]{1,23}\.){2,}[A-Za-z0-9_-]{1,23}/;
  var DOTTED_TWO_PART_TOKEN_TEST_RE = /^[A-Za-z0-9_-]{6,23}\.[A-Za-z0-9_-]{6,23}$/;
  var DOTTED_TWO_PART_TOKEN_INLINE_RE =
    /[A-Za-z0-9_-]{6,23}\.[A-Za-z0-9_-]{6,23}/g;

  var ORDINARY_SOURCE_FILE_RE =
    /^[A-Za-z0-9_.-]+\.(?:js|mjs|cjs|jsx|ts|tsx|css|html|map)$/i;

  function twoPartSegmentLooksLikeToken(seg) {
    if (!DOTTED_TWO_PART_TOKEN_TEST_RE.test(seg)) {
      return false;
    }
    var halves = seg.split(".");
    if (halves.length !== 2) {
      return false;
    }
    return (
      /[A-Za-z]/.test(halves[0]) &&
      /\d/.test(halves[0]) &&
      /[A-Za-z]/.test(halves[1]) &&
      /\d/.test(halves[1])
    );
  }

  function segmentIsDottedToken(seg) {
    if (!seg || ORDINARY_SOURCE_FILE_RE.test(seg)) {
      return false;
    }
    if (DOTTED_SIGNED_TOKEN_TEST_RE.test(seg)) {
      return true;
    }
    return twoPartSegmentLooksLikeToken(seg);
  }

  function inlineTwoPartTokenReplacer(m) {
    if (ORDINARY_SOURCE_FILE_RE.test(m)) {
      return m;
    }
    if (twoPartSegmentLooksLikeToken(m)) {
      return "[token_redacted]";
    }
    return m;
  }

  function redactTokenish(text) {
    if (!text || typeof text !== "string") {
      return text;
    }
    return text
      .replace(EMAIL_RE, "[email_redacted]")
      .replace(URL_INLINE_RE, "[url_redacted]")
      .replace(UUID_RE, "[id_redacted]")
      .replace(PHONE_RE, "[phone_redacted]")
      .replace(DOTTED_SIGNED_TOKEN_RE, "[token_redacted]")
      .replace(DOTTED_TWO_PART_TOKEN_INLINE_RE, inlineTwoPartTokenReplacer)
      .replace(TOKENISH_RE, "[token_redacted]")
      .replace(SHORT_URLSAFE_SECRET_RE, function (m) {
        if (/[A-Za-z]/.test(m) && /\d/.test(m)) {
          return "[token_redacted]";
        }
        return m;
      });
  }

  function segmentLooksSensitive(seg) {
    if (!seg || seg === "[token]" || seg === "[segment_redacted]") {
      return false;
    }
    if (/^\d+$/.test(seg)) {
      return true;
    }
    if (
      /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(
        seg,
      )
    ) {
      return true;
    }
    if (ORDINARY_SOURCE_FILE_RE.test(seg)) {
      return false;
    }
    if (seg.indexOf(".") !== -1 && /^[A-Za-z0-9_.+-]+$/.test(seg) && seg.length >= 6) {
      if (segmentIsDottedToken(seg)) {
        return true;
      }
      return false;
    }
    if (seg.length >= 24 && seg.length <= 31 && /^[A-Za-z0-9_-]+$/.test(seg)) {
      return true;
    }
    if (seg.length >= 16 && /^[A-Za-z0-9_-]+$/.test(seg)) {
      return true;
    }
    return false;
  }

  function scrubPathSegments(path) {
    if (!path || typeof path !== "string") {
      return path;
    }
    var parts = path.split("/");
    for (var i = 0; i < parts.length; i++) {
      if (parts[i] === "client-explain" && i + 1 < parts.length && parts[i + 1]) {
        parts[i + 1] = "[token]";
      }
      if (parts[i] === "reset_password" && i + 1 < parts.length && parts[i + 1]) {
        parts[i + 1] = "[token]";
      }
      if (parts[i] === "reset" && i + 1 < parts.length && parts[i + 1]) {
        parts[i + 1] = "[token]";
      }
      if (parts[i] === "workspace" && i + 1 < parts.length && parts[i + 1] === "enter") {
        /* query stripped separately */
      }
      if (parts[i] && segmentLooksSensitive(parts[i])) {
        parts[i] = "[segment_redacted]";
      }
    }
    return parts.join("/");
  }

  function stripQueryAndFragment(raw) {
    if (!raw || typeof raw !== "string") {
      return raw;
    }
    return raw.split("#")[0].split("?")[0];
  }

  function scrubStackFramePath(rawPath) {
    if (!rawPath || typeof rawPath !== "string") {
      return rawPath;
    }
    var bare = stripQueryAndFragment(rawPath);
    var pathOnly = bare;
    var prefix = "";
    try {
      if (/^https?:\/\//i.test(bare)) {
        var u = new URL(bare);
        prefix = u.origin;
        pathOnly = u.pathname || "";
      }
    } catch (_e) {
      pathOnly = bare;
    }
    var parts = pathOnly.split("/");
    for (var i = 0; i < parts.length; i++) {
      if (!parts[i]) {
        continue;
      }
      if (parts[i] === "client-explain" && i + 1 < parts.length && parts[i + 1]) {
        parts[i + 1] = "[token]";
      }
      if (parts[i] === "reset_password" && i + 1 < parts.length && parts[i + 1]) {
        parts[i + 1] = "[token]";
      }
      if (parts[i] === "reset" && i + 1 < parts.length && parts[i + 1]) {
        parts[i + 1] = "[token]";
      }
      if (ORDINARY_SOURCE_FILE_RE.test(parts[i])) {
        continue;
      }
      if (segmentIsDottedToken(parts[i]) || segmentLooksSensitive(parts[i])) {
        parts[i] = "[segment_redacted]";
      }
    }
    var joined = parts.join("/");
    if (prefix) {
      return prefix + joined;
    }
    return joined;
  }

  function scrubDeepValue(value) {
    if (typeof value === "string") {
      return scrubMessageRedactsEmail(value);
    }
    if (Array.isArray(value)) {
      return value.map(function (item) {
        return scrubDeepValue(item);
      });
    }
    if (value && typeof value === "object") {
      var out = {};
      Object.keys(value).forEach(function (key) {
        out[key] = scrubDeepValue(value[key]);
      });
      return out;
    }
    return "[redacted]";
  }

  function originAndPathOnly(rawUrl) {
    if (!rawUrl || typeof rawUrl !== "string") {
      return rawUrl;
    }
    try {
      var u = new URL(rawUrl, "https://placeholder.invalid");
      var path = scrubPathSegments(u.pathname);
      return u.origin + path;
    } catch (_e) {
      var noHash = rawUrl.split("#")[0].split("?")[0];
      return redactTokenish(scrubPathSegments(noHash));
    }
  }

  function scrubUrlDropsQueryAndToken(url) {
    return originAndPathOnly(url);
  }

  function scrubClientExplainPath(path) {
    return scrubPathSegments(path);
  }

  function scrubMessageRedactsEmail(message) {
    return redactTokenish(message);
  }

  function scrubMessageValue(message) {
    if (typeof message === "string") {
      return scrubMessageRedactsEmail(message);
    }
    if (message && typeof message === "object") {
      if (message.formatted) {
        message.formatted = scrubMessageRedactsEmail(String(message.formatted));
      }
      if (message.message) {
        message.message = scrubMessageRedactsEmail(String(message.message));
      }
      if (message.params !== undefined) {
        message.params = scrubDeepValue(message.params);
      }
    }
    return message;
  }

  function scrubEvent(event) {
    if (!event || typeof event !== "object") {
      return event;
    }
    delete event.user;
    delete event.breadcrumbs;
    delete event.tags;
    delete event.extra;
    if (event.culprit) {
      if (typeof event.culprit === "string") {
        event.culprit = scrubMessageRedactsEmail(
          scrubPathSegments(String(event.culprit)),
        );
      } else {
        delete event.culprit;
      }
    }
    if (event.request) {
      delete event.request.cookies;
      delete event.request.headers;
      delete event.request.data;
      delete event.request.env;
      if (event.request.url) {
        event.request.url = originAndPathOnly(event.request.url);
      }
      if (event.request.query_string) {
        delete event.request.query_string;
      }
    }
    if (event.transaction) {
      event.transaction = originAndPathOnly(String(event.transaction));
    }
    if (event.contexts && event.contexts.trace && event.contexts.trace.data) {
      delete event.contexts.trace.data;
    }
    if (event.exception && event.exception.values) {
      event.exception.values.forEach(function (val) {
        if (val.type) {
          val.type = scrubMessageRedactsEmail(String(val.type));
        }
        if (val.value) {
          val.value = scrubMessageRedactsEmail(val.value);
        }
        if (val.stacktrace && val.stacktrace.frames) {
          val.stacktrace.frames.forEach(function (frame) {
            if (frame.filename) {
              frame.filename = scrubStackFramePath(frame.filename);
            }
            if (frame.abs_path) {
              frame.abs_path = scrubStackFramePath(frame.abs_path);
            }
            if (frame.function) {
              frame.function = scrubMessageRedactsEmail(String(frame.function));
            }
            if (frame.module) {
              frame.module = scrubMessageRedactsEmail(String(frame.module));
            }
            delete frame.context_line;
            delete frame.pre_context;
            delete frame.post_context;
            delete frame.vars;
          });
        }
      });
    }
    if (event.message) {
      event.message = scrubMessageValue(event.message);
    }
    return event;
  }

  function isValidDsn(dsn) {
    if (!dsn || typeof dsn !== "string") {
      return false;
    }
    var trimmed = dsn.trim();
    if (trimmed.indexOf("?") !== -1 || trimmed.indexOf("#") !== -1) {
      return false;
    }
    if (trimmed.indexOf(":") !== -1) {
      /* https:// — reject secret DSN public:secret@ */
      var schemeEnd = trimmed.indexOf("://");
      if (schemeEnd !== -1) {
        var authAt = trimmed.indexOf("@", schemeEnd + 3);
        if (authAt !== -1) {
          var auth = trimmed.slice(schemeEnd + 3, authAt);
          if (auth.indexOf(":") !== -1) {
            return false;
          }
        }
      }
    }
    return STRICT_DSN_RE.test(trimmed);
  }

  function isValidSampleRate(rate) {
    return typeof rate === "number" && isFinite(rate) && rate >= 0 && rate <= 1;
  }

  function isValidRuntimeConfig(config) {
    if (!config || config.enabled !== true) {
      return false;
    }
    if (!isValidDsn(config.dsn)) {
      return false;
    }
    if (!isValidSampleRate(config.sampleRate)) {
      return false;
    }
    var env = config.environment;
    if (typeof env !== "string" || !/^(development|staging|production)$/.test(env)) {
      return false;
    }
    return true;
  }

  function buildInitOptions(config) {
    return {
      dsn: config.dsn,
      environment: config.environment,
      release: config.release,
      sampleRate: config.sampleRate,
      sendDefaultPii: false,
      autoSessionTracking: false,
      tracesSampleRate: 0,
      replaysSessionSampleRate: 0,
      replaysOnErrorSampleRate: 0,
      integrations: function (defaults) {
        var SentryRef =
          (typeof globalThis !== "undefined" && globalThis.Sentry) ||
          (typeof window !== "undefined" && window.Sentry);
        return defaults
          .filter(function (integration) {
            var name = integration && integration.name;
            return (
              name !== "Breadcrumbs" &&
              name !== "BrowserTracing" &&
              name !== "Replay"
            );
          })
          .map(function (integration) {
            if (
              integration &&
              integration.name === "InboundFilters" &&
              SentryRef &&
              typeof SentryRef.inboundFiltersIntegration === "function"
            ) {
              return SentryRef.inboundFiltersIntegration({
                disableErrorDefaults: true,
              });
            }
            return integration;
          });
      },
      beforeSend: function (event) {
        return scrubEvent(event);
      },
      ignoreErrors: [
        "ResizeObserver loop limit exceeded",
        "ResizeObserver loop completed with undelivered notifications",
      ],
      denyUrls: [
        /extensions\//i,
        /^chrome-extension:\/\//i,
        /^moz-extension:\/\//i,
        /^safari-extension:\/\//i,
      ],
    };
  }

  function bootFromDom(global) {
    try {
      var el = document.getElementById("analee-sentry-browser-config");
      if (!el || !el.textContent) {
        return;
      }
      var config = JSON.parse(el.textContent);
      if (!isValidRuntimeConfig(config)) {
        return;
      }
      if (typeof global.Sentry === "undefined" || !global.Sentry.init) {
        return;
      }
      global.Sentry.init(buildInitOptions(config));
    } catch (_err) {
      /* CDN/init must never break the page */
    }
  }

  return {
    scrubUrlDropsQueryAndToken: scrubUrlDropsQueryAndToken,
    scrubStackFramePath: scrubStackFramePath,
    scrubClientExplainPath: scrubClientExplainPath,
    scrubMessageRedactsEmail: scrubMessageRedactsEmail,
    scrubEvent: scrubEvent,
    buildInitOptions: buildInitOptions,
    bootFromDom: bootFromDom,
    isValidDsn: isValidDsn,
    isValidRuntimeConfig: isValidRuntimeConfig,
  };
});