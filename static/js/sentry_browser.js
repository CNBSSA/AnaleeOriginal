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
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", function () {
        api.bootFromDom(root);
      });
    } else {
      api.bootFromDom(root);
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var EMAIL_RE = /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g;
  var URL_INLINE_RE = /https?:\/\/[^\s"'<>]+/gi;
  var TOKENISH_RE = /[A-Za-z0-9_-]{24,}/g;
  var UUID_RE =
    /[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}/gi;
  var PHONE_RE = /(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3}[\s-]?\d{4,}/g;

  var SENSITIVE_QUERY_KEYS =
    /^(token|access_token|code|state|session|reset_token|password|secret|csrf)$/i;

  function redactTokenish(text) {
    if (!text || typeof text !== "string") {
      return text;
    }
    return text
      .replace(EMAIL_RE, "[email_redacted]")
      .replace(URL_INLINE_RE, "[url_redacted]")
      .replace(UUID_RE, "[id_redacted]")
      .replace(PHONE_RE, "[phone_redacted]")
      .replace(TOKENISH_RE, function (m) {
        return m.length >= 32 ? "[token_redacted]" : m;
      });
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
      if (parts[i] === "workspace" && parts[i + 1] === "enter") {
        /* query stripped separately */
      }
      if (parts[i] && parts[i] !== "[token]") {
        var seg = parts[i];
        var uuidLike = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(
          seg,
        );
        if (uuidLike || (seg.length >= 16 && /^[A-Za-z0-9_-]+$/.test(seg))) {
          parts[i] = "[segment_redacted]";
        }
      }
    }
    return parts.join("/");
  }

  function originAndPathOnly(rawUrl) {
    if (!rawUrl || typeof rawUrl !== "string") {
      return rawUrl;
    }
    try {
      var u = new URL(rawUrl, "https://placeholder.invalid");
      var path = scrubPathSegments(u.pathname);
      path = path.replace(/\/\d{5,}/g, "/[id_redacted]");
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
    var scrubbed = scrubPathSegments(path);
    return scrubbed;
  }

  function scrubMessageRedactsEmail(message) {
    return redactTokenish(message);
  }

  function scrubEvent(event) {
    if (!event || typeof event !== "object") {
      return event;
    }
    delete event.user;
    delete event.breadcrumbs;
    if (event.request) {
      delete event.request.cookies;
      delete event.request.headers;
      delete event.request.data;
      if (event.request.url) {
        event.request.url = originAndPathOnly(event.request.url);
      }
      if (event.request.query_string) {
        delete event.request.query_string;
      }
    }
    delete event.extra;
    if (event.transaction) {
      event.transaction = originAndPathOnly(String(event.transaction));
    }
    if (event.contexts && event.contexts.trace && event.contexts.trace.data) {
      delete event.contexts.trace.data;
    }
    if (event.exception && event.exception.values) {
      event.exception.values.forEach(function (val) {
        if (val.value) {
          val.value = scrubMessageRedactsEmail(val.value);
        }
        if (val.stacktrace && val.stacktrace.frames) {
          val.stacktrace.frames.forEach(function (frame) {
            if (frame.filename) {
              frame.filename = originAndPathOnly(frame.filename);
            }
            if (frame.abs_path) {
              frame.abs_path = originAndPathOnly(frame.abs_path);
            }
          });
        }
      });
    }
    if (event.message && typeof event.message === "string") {
      event.message = scrubMessageRedactsEmail(event.message);
    }
    return event;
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
        return defaults.filter(function (integration) {
          var name = integration && integration.name;
          return (
            name !== "Breadcrumbs" &&
            name !== "BrowserTracing" &&
            name !== "Replay"
          );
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
      if (!config || !config.enabled || !config.dsn) {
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

  function captureSyntheticForTest(SentryStub, config) {
    var opts = buildInitOptions(config);
    var captured = null;
    SentryStub.init = function (initOpts) {
      captured = initOpts;
    };
    var event = {
      exception: {
        values: [
          {
            value: "Synthetic WO-11358 for user@firm.co.za",
            stacktrace: {
              frames: [
                {
                  filename:
                    "https://app.example/client-explain/SECRETTOKEN123/step?q=1",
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
      extra: { token: "nope" },
      transaction: "GET /client-explain/SECRETTOKEN123/",
    };
    var scrubbed = opts.beforeSend(event);
    SentryStub.captureException = function () {};
    return { initOptions: opts, scrubbedEvent: scrubbed };
  }

  return {
    scrubUrlDropsQueryAndToken: scrubUrlDropsQueryAndToken,
    scrubClientExplainPath: scrubClientExplainPath,
    scrubMessageRedactsEmail: scrubMessageRedactsEmail,
    scrubEvent: scrubEvent,
    buildInitOptions: buildInitOptions,
    bootFromDom: bootFromDom,
    captureSyntheticForTest: captureSyntheticForTest,
  };
});