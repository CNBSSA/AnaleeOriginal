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

  /** Dotted url-safe tokens (3+ parts); part length unbounded (JWT / itsdangerous). */
  var DOTTED_SIGNED_TOKEN_RE =
    /(?:[A-Za-z0-9_-]+\.){2,}[A-Za-z0-9_-]+/g;
  var DOTTED_TWO_PART_TOKEN_INLINE_RE = /[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+/g;

  var ORDINARY_SOURCE_FILE_RE =
    /^[A-Za-z0-9_.-]+\.(?:js|mjs|cjs|jsx|ts|tsx|css|html|map)$/i;
  var MAX_ORDINARY_SOURCE_BASENAME_LEN = 64;
  var MAX_ORDINARY_SOURCE_PART_LEN = 32;

  var SEGMENT_EMAIL_INLINE_RE =
    /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/;
  var SEGMENT_PLUS_PHONE_RE = /\+[0-9]{9,15}/;
  var SEGMENT_UUID_INLINE_RE =
    /[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}/i;
  var SEGMENT_LONG_RUN_RE = /[A-Za-z0-9_]{16,}/;
  var SEGMENT_TOKEN_FRAGMENT_RE = /^[A-Za-z0-9_=+\-]{16,}$/;

  var MIN_EVENT_TIMESTAMP = 0;
  /** Unix seconds through 2100-01-01 00:00:00 UTC — plausible browser error timestamps only. */
  var MAX_EVENT_TIMESTAMP = 4102444800;

  var SA_ID_DIGIT_COUNT = 13;
  var PHONE_DIGIT_MIN = 10;
  var PHONE_DIGIT_MAX = 15;
  var SENSITIVE_STEM_ALNUM_TOTAL = 24;
  var ORDINARY_ALPHA_WORD_MAX_RUN = 24;
  var SENSITIVE_LONG_RUN_MIN = 16;
  var SENSITIVE_CHUNK_MIN_ALNUM = 15;

  function countDigits(str) {
    if (!str) {
      return 0;
    }
    var n = 0;
    for (var di = 0; di < str.length; di++) {
      var cc = str.charCodeAt(di);
      if (cc >= 48 && cc <= 57) {
        n++;
      }
    }
    return n;
  }

  function segmentContainsSaIdDigitRun(seg) {
    return /\d{13}/.test(seg);
  }

  /** Digit-total classification — separators and embedding, not per-run only (cure 8a). */
  function segmentIsDigitHeavyPhoneOrId(seg) {
    if (!seg || typeof seg !== "string") {
      return false;
    }
    var decoded = decodeSegmentForClassification(seg);
    var digits = countDigits(decoded);
    if (digits === SA_ID_DIGIT_COUNT) {
      return true;
    }
    if (segmentContainsSaIdDigitRun(decoded)) {
      return true;
    }
    if (digits >= PHONE_DIGIT_MIN && digits <= PHONE_DIGIT_MAX) {
      var phoneBody = decoded.replace(/[^0-9+]/g, "");
      if (
        /^\+/.test(phoneBody) ||
        /^0/.test(phoneBody) ||
        /^[\d\s\-+_().]+$/.test(decoded)
      ) {
        return true;
      }
    }
    return false;
  }

  function stemFailsTotalContentBound(stem) {
    if (!stem) {
      return true;
    }
    if (countDigits(stem) >= PHONE_DIGIT_MIN) {
      return true;
    }
    if (segmentHasSensitiveLongRun(stem)) {
      return true;
    }
    if (stemIsOrdinaryHyphenatedAlphaWords(stem)) {
      return false;
    }
    var alnumOnly = stem.replace(/[^A-Za-z0-9]/g, "");
    if (
      alnumOnly.length >= SENSITIVE_STEM_ALNUM_TOTAL &&
      (countDigits(stem) > 0 || /[^A-Za-z]/.test(stem.replace(/[-.]/g, "")))
    ) {
      return true;
    }
    if (
      alnumOnly.length >= SENSITIVE_STEM_ALNUM_TOTAL &&
      !/[-.]/.test(stem) &&
      countDigits(stem) === 0 &&
      alnumOnly.length > ORDINARY_ALPHA_WORD_MAX_RUN
    ) {
      return true;
    }
    var chunks = stem.split(/[-.~!]+/);
    if (chunks.length >= 2) {
      var maxChunkAlnum = 0;
      var combined = 0;
      for (var ci = 0; ci < chunks.length; ci++) {
        var chunkAlnum = (chunks[ci] || "").replace(/[^A-Za-z0-9]/g, "").length;
        combined += chunkAlnum;
        if (chunkAlnum > maxChunkAlnum) {
          maxChunkAlnum = chunkAlnum;
        }
      }
      if (
        maxChunkAlnum >= SENSITIVE_CHUNK_MIN_ALNUM &&
        combined >= SENSITIVE_STEM_ALNUM_TOTAL
      ) {
        return true;
      }
    }
    if (segmentIsDigitHeavyPhoneOrId(stem)) {
      return true;
    }
    return false;
  }

  function distinctCharCount(str) {
    var seen = {};
    var n = 0;
    for (var i = 0; i < str.length; i++) {
      var ch = str.charAt(i);
      if (!seen[ch]) {
        seen[ch] = true;
        n++;
      }
    }
    return n;
  }

  /** Long runs of 16+ alnum: redact digit/underscore/repetitive/high-entropy tokens, not ordinary alpha words ≤24. */
  function segmentHasSensitiveLongRun(seg) {
    if (!seg) {
      return false;
    }
    var re = /[A-Za-z0-9_]+/g;
    var m;
    while ((m = re.exec(seg)) !== null) {
      var run = m[0];
      if (run.length < SENSITIVE_LONG_RUN_MIN) {
        continue;
      }
      if (/\d/.test(run) || /_/.test(run)) {
        return true;
      }
      if (distinctCharCount(run) < 4) {
        return true;
      }
      if (run.length > ORDINARY_ALPHA_WORD_MAX_RUN) {
        return true;
      }
    }
    return false;
  }

  function stemIsOrdinaryHyphenatedAlphaWords(stem) {
    if (!stem || countDigits(stem) > 0) {
      return false;
    }
    if (!/^[A-Za-z]+(?:-[A-Za-z]+)*$/.test(stem)) {
      return false;
    }
    var parts = stem.split("-");
    for (var pi = 0; pi < parts.length; pi++) {
      if (!parts[pi] || parts[pi].length > MAX_ORDINARY_SOURCE_PART_LEN) {
        return false;
      }
      if (parts[pi].length >= SENSITIVE_CHUNK_MIN_ALNUM) {
        return false;
      }
    }
    return true;
  }

  function hostLabelLooksSensitive(label) {
    if (!label) {
      return false;
    }
    var decoded = decodeSegmentForClassification(label);
    if (segmentIsDigitHeavyPhoneOrId(decoded)) {
      return true;
    }
    if (segmentContainsSensitiveContent(decoded)) {
      return true;
    }
    return segmentLooksSensitiveStrict(decoded);
  }

  function scrubOriginHost(origin) {
    if (!origin || typeof origin !== "string") {
      return origin;
    }
    var m = origin.match(/^(https?:\/\/)([^/]+)/i);
    if (!m) {
      return origin;
    }
    var scheme = m[1];
    var authority = m[2];
    var port = "";
    var hostname = authority;
    var colonIdx = authority.lastIndexOf(":");
    if (colonIdx > 0 && authority.indexOf("]") === -1) {
      hostname = authority.slice(0, colonIdx);
      port = authority.slice(colonIdx);
    }
    var labels = hostname.split(".");
    for (var hi = 0; hi < labels.length; hi++) {
      if (hostLabelLooksSensitive(labels[hi])) {
        labels[hi] = "[host_redacted]";
      }
    }
    return scheme + labels.join(".") + port;
  }

  function isOrdinarySourceBasename(seg) {
    if (!seg || typeof seg !== "string") {
      return false;
    }
    if (seg.length > MAX_ORDINARY_SOURCE_BASENAME_LEN) {
      return false;
    }
    if (!ORDINARY_SOURCE_FILE_RE.test(seg)) {
      return false;
    }
    var dot = seg.lastIndexOf(".");
    if (dot <= 0) {
      return false;
    }
    var stem = seg.slice(0, dot);
    if (stemFailsTotalContentBound(stem)) {
      return false;
    }
    var nameParts = stem.split(".");
    for (var ni = 0; ni < nameParts.length; ni++) {
      if (!nameParts[ni] || nameParts[ni].length > MAX_ORDINARY_SOURCE_PART_LEN) {
        return false;
      }
      if (segmentHasSensitiveLongRun(nameParts[ni])) {
        return false;
      }
    }
    return true;
  }

  function segmentWireStemForEmailCheck(seg) {
    if (!seg || typeof seg !== "string") {
      return seg;
    }
    var dot = seg.lastIndexOf(".");
    if (dot <= 0) {
      return seg;
    }
    var ext = seg.slice(dot);
    if (/^\.(?:js|mjs|cjs|jsx|ts|tsx|css|html|map)$/i.test(ext)) {
      return seg.slice(0, dot);
    }
    return seg;
  }

  function segmentContainsSensitiveContent(seg) {
    if (!seg || typeof seg !== "string") {
      return false;
    }
    if (stemFailsTotalContentBound(seg)) {
      return true;
    }
    if (
      decodedSpanLooksLikeEmail(seg) ||
      decodedSpanLooksLikeEmail(segmentWireStemForEmailCheck(seg))
    ) {
      return true;
    }
    if (SEGMENT_EMAIL_INLINE_RE.test(seg)) {
      return true;
    }
    if (SEGMENT_PLUS_PHONE_RE.test(seg)) {
      return true;
    }
    if (segmentIsDigitHeavyPhoneOrId(seg)) {
      return true;
    }
    if (SEGMENT_UUID_INLINE_RE.test(seg)) {
      return true;
    }
    if (segmentHasSensitiveLongRun(seg)) {
      return true;
    }
    var splitPieces = seg.split(/[~:/]+/);
    for (var si = 0; si < splitPieces.length; si++) {
      if (splitPieces[si] && SEGMENT_TOKEN_FRAGMENT_RE.test(splitPieces[si])) {
        if (stemIsOrdinaryHyphenatedAlphaWords(splitPieces[si])) {
          continue;
        }
        if (
          /^[A-Za-z]+$/.test(splitPieces[si]) &&
          splitPieces[si].length <= ORDINARY_ALPHA_WORD_MAX_RUN &&
          !segmentHasSensitiveLongRun(splitPieces[si])
        ) {
          continue;
        }
        return true;
      }
    }
    return false;
  }

  var MAX_PERCENT_DECODE_ROUNDS = 5;
  var HEX_PAIR_RE = /^[0-9A-Fa-f]{2}$/;

  /**
   * Email classification only — ASCII + decoded/plain non-ASCII local, domain and TLD.
   * Latin-1 letters below U+00C0 used in obfuscation: ª (U+00AA), º (U+00BA), µ (U+00B5).
   * (ES5 Unicode regex; supported in all browsers Analee targets.)
   */
  var EMAIL_CLASSIFICATION_LETTER =
    "A-Za-z\\u00AA\\u00BA\\u00B5\\u00C0-\\uFFFF";
  var EMAIL_CLASSIFICATION_RE = new RegExp(
    "[" +
      "A-Za-z0-9._+\\-" +
      "\\u00AA\\u00BA\\u00B5\\u00C0-\\uFFFF" +
      "]+@" +
      "[" +
      "A-Za-z0-9.\\-" +
      "\\u00AA\\u00BA\\u00B5\\u00C0-\\uFFFF" +
      "]+\\." +
      "[" +
      EMAIL_CLASSIFICATION_LETTER +
      "]{2,}",
  );

  function utf8LeadByteLength(b0) {
    if (b0 < 0x80) {
      return 1;
    }
    if ((b0 & 0xe0) === 0xc0) {
      return 2;
    }
    if ((b0 & 0xf0) === 0xe0) {
      return 3;
    }
    if ((b0 & 0xf8) === 0xf0) {
      return 4;
    }
    return 0;
  }

  function utf8ContinuationByte(b) {
    return (b & 0xc0) === 0x80;
  }

  function utf8BytesToJsString(bytes) {
    var hex = "";
    var ui;
    for (ui = 0; ui < bytes.length; ui++) {
      var hx = bytes[ui].toString(16);
      hex += "%" + (hx.length === 1 ? "0" + hx : hx);
    }
    return decodeURIComponent(hex);
  }

  function utf8BytesStructurallyValid(bytes) {
    var n = bytes.length;
    if (n === 1) {
      return bytes[0] < 0x80;
    }
    if (n === 2) {
      return (bytes[0] & 0xe0) === 0xc0 && bytes[1] >= 0x80 && bytes[1] <= 0xbf;
    }
    if (n === 3) {
      return (
        (bytes[0] & 0xf0) === 0xe0 &&
        bytes[1] >= 0x80 &&
        bytes[1] <= 0xbf &&
        bytes[2] >= 0x80 &&
        bytes[2] <= 0xbf
      );
    }
    if (n === 4) {
      return (
        (bytes[0] & 0xf8) === 0xf0 &&
        bytes[1] >= 0x80 &&
        bytes[1] <= 0xbf &&
        bytes[2] >= 0x80 &&
        bytes[2] <= 0xbf &&
        bytes[3] >= 0x80 &&
        bytes[3] <= 0xbf
      );
    }
    return false;
  }

  function isHexDigitChar(ch) {
    var c = ch.charCodeAt(0);
    return (
      (c >= 48 && c <= 57) ||
      (c >= 65 && c <= 70) ||
      (c >= 97 && c <= 102)
    );
  }

  function tryReadPercentByte(str, pos) {
    if (pos + 2 >= str.length || str.charCodeAt(pos) !== 37) {
      return null;
    }
    var pair = str.charAt(pos + 1) + str.charAt(pos + 2);
    if (!HEX_PAIR_RE.test(pair)) {
      return null;
    }
    return { byte: parseInt(pair, 16), next: pos + 3 };
  }

  /**
   * One tolerant decode round — O(n): at most one UTF-8 sequence's bytes per % run,
   * no rescanning triplet chains. Malformed %, %2, %ZZ, invalid lead bytes stay literal.
   */
  function decodePercentTolerantOneRound(str) {
    var out = "";
    var i = 0;
    while (i < str.length) {
      if (str.charCodeAt(i) !== 37) {
        out += str.charAt(i);
        i += 1;
        continue;
      }
      if (i + 2 >= str.length) {
        out += str.substring(i);
        break;
      }
      var h1 = str.charAt(i + 1);
      var h2 = str.charAt(i + 2);
      if (!HEX_PAIR_RE.test(h1 + h2)) {
        out += str.charAt(i);
        i += 1;
        continue;
      }
      var b0 = parseInt(h1 + h2, 16);
      var need = utf8LeadByteLength(b0);
      if (need === 0) {
        out += str.charAt(i);
        i += 1;
        continue;
      }
      if (need === 1) {
        out += String.fromCharCode(b0);
        i += 3;
        continue;
      }
      var bytes = [b0];
      var j = i + 3;
      while (bytes.length < need) {
        var cont = tryReadPercentByte(str, j);
        if (!cont || !utf8ContinuationByte(cont.byte)) {
          break;
        }
        bytes.push(cont.byte);
        j = cont.next;
      }
      if (bytes.length === need && utf8BytesStructurallyValid(bytes)) {
        try {
          out += utf8BytesToJsString(bytes);
          i = j;
          continue;
        } catch (_utfErr) {
          /* fall through — leave literal % */
        }
      }
      out += str.charAt(i);
      i += 1;
    }
    return out;
  }

  /**
   * Classification-only: drop malformed percent sequences so they cannot mask an email.
   * Original wire text is unchanged when the span is not redacted as an email.
   */
  function normalizePercentObstaclesForEmailClassification(str) {
    if (!str || typeof str !== "string") {
      return str;
    }
    var out = "";
    var i = 0;
    while (i < str.length) {
      if (str.charCodeAt(i) !== 37) {
        out += str.charAt(i);
        i += 1;
        continue;
      }
      if (i + 1 >= str.length) {
        i += 1;
        continue;
      }
      var h1 = str.charAt(i + 1);
      if (i + 2 >= str.length) {
        if (isHexDigitChar(h1)) {
          i += 2;
        } else {
          i += 1;
        }
        continue;
      }
      var h2 = str.charAt(i + 2);
      if (!HEX_PAIR_RE.test(h1 + h2)) {
        if (isHexDigitChar(h1)) {
          i += 2;
        } else {
          i += 1;
        }
        continue;
      }
      var b0 = parseInt(h1 + h2, 16);
      var need = utf8LeadByteLength(b0);
      if (need === 0 || b0 === 0xff) {
        i += 3;
        continue;
      }
      if (need === 1) {
        out += String.fromCharCode(b0);
        i += 3;
        continue;
      }
      var bytes = [b0];
      var j = i + 3;
      while (bytes.length < need) {
        var cont = tryReadPercentByte(str, j);
        if (!cont || !utf8ContinuationByte(cont.byte)) {
          break;
        }
        bytes.push(cont.byte);
        j = cont.next;
      }
      if (bytes.length === need && utf8BytesStructurallyValid(bytes)) {
        try {
          out += utf8BytesToJsString(bytes);
          i = j;
          continue;
        } catch (_e2) {
          i += 3;
          continue;
        }
      }
      i += 3;
    }
    return out;
  }

  /** Repeated decode for segment sensitivity checks only — path `+` is not mapped to space. */
  function decodeSegmentForClassification(seg) {
    if (!seg || typeof seg !== "string") {
      return seg;
    }
    var current = seg;
    for (var round = 0; round < MAX_PERCENT_DECODE_ROUNDS; round++) {
      var next = decodePercentTolerantOneRound(current);
      if (next === current) {
        break;
      }
      current = next;
    }
    return current;
  }

  function safePercentDecode(seg) {
    return decodeSegmentForClassification(seg);
  }

  function segmentIsDottedToken(seg) {
    if (!seg) {
      return false;
    }
    if (seg.indexOf(".") === -1 || !/^[A-Za-z0-9_.+\-=]+$/.test(seg)) {
      return false;
    }
    var parts = seg.split(".");
    if (parts.length < 2) {
      return false;
    }
    for (var pi = 0; pi < parts.length; pi++) {
      if (!parts[pi]) {
        return false;
      }
    }
    return true;
  }

  function inlineTwoPartTokenReplacer(m) {
    if (isOrdinarySourceBasename(m)) {
      return m;
    }
    return "[token_redacted]";
  }

  function isEmailCandidateCodeUnit(code) {
    if (
      (code >= 48 && code <= 57) ||
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122)
    ) {
      return true;
    }
    if (
      code === 46 ||
      code === 64 ||
      code === 95 ||
      code === 37 ||
      code === 43 ||
      code === 45
    ) {
      return true;
    }
    if (code === 0xaa || code === 0xba || code === 0xb5) {
      return true;
    }
    if (code >= 0xc0 && code <= 0xffff) {
      return true;
    }
    return false;
  }

  function emailCandidateSpanMightEncodeAt(span) {
    if (span.indexOf("@") !== -1) {
      return true;
    }
    return /%(?:[0-9A-Fa-f]{2})+/.test(span);
  }

  /** O(rounds × len) — any decode depth up to MAX_PERCENT_DECODE_ROUNDS, not an enumerated list. */
  function spanMightContainEmailAt(span) {
    if (!span) {
      return false;
    }
    if (span.indexOf("@") !== -1) {
      return true;
    }
    if (!emailCandidateSpanMightEncodeAt(span)) {
      return false;
    }
    var cur = span;
    for (var round = 0; round < MAX_PERCENT_DECODE_ROUNDS; round++) {
      if (cur.indexOf("@") !== -1) {
        return true;
      }
      var next = decodePercentTolerantOneRound(cur);
      if (next === cur) {
        break;
      }
      cur = next;
    }
    return cur.indexOf("@") !== -1;
  }

  var MAX_PLAIN_EMAIL_WIRE_WINDOW = 320;
  var MAX_EMAIL_CONNECTED_SPAN = 384;
  var MAX_DOTTED_WIRE_WINDOW = 320;
  var MAX_PHONE_WIRE_SPAN = 28;

  function isPlainEmailWireChar(code) {
    return (
      (code >= 48 && code <= 57) ||
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122) ||
      code === 46 ||
      code === 64 ||
      code === 95 ||
      code === 37 ||
      code === 43 ||
      code === 45
    );
  }

  /** Run EMAIL_RE only on bounded windows around each @ — never across a long message. */
  function redactPlainAsciiEmailsBounded(text) {
    if (!text || typeof text !== "string" || text.indexOf("@") === -1) {
      return text;
    }
    var out = "";
    var i = 0;
    var len = text.length;
    while (i < len) {
      var at = text.indexOf("@", i);
      if (at === -1) {
        out += text.substring(i);
        break;
      }
      var left = at;
      var minLeft = at > MAX_PLAIN_EMAIL_WIRE_WINDOW ? at - MAX_PLAIN_EMAIL_WIRE_WINDOW : 0;
      while (left > minLeft && isPlainEmailWireChar(text.charCodeAt(left - 1))) {
        left -= 1;
      }
      var right = at + 1;
      var maxRight =
        right + MAX_PLAIN_EMAIL_WIRE_WINDOW > len ? len : right + MAX_PLAIN_EMAIL_WIRE_WINDOW;
      while (right < maxRight && isPlainEmailWireChar(text.charCodeAt(right))) {
        right += 1;
      }
      out += text.substring(i, left);
      var chunk = text.substring(left, right);
      EMAIL_RE.lastIndex = 0;
      out += chunk.replace(EMAIL_RE, "[email_redacted]");
      i = right;
    }
    return out;
  }

  function expandEmailCandidateWindow(text, center) {
    var left = center;
    var minLeft =
      center > MAX_PLAIN_EMAIL_WIRE_WINDOW ? center - MAX_PLAIN_EMAIL_WIRE_WINDOW : 0;
    while (left > minLeft && isEmailCandidateCodeUnit(text.charCodeAt(left - 1))) {
      left -= 1;
    }
    var right = center + 1;
    var maxRight =
      right + MAX_PLAIN_EMAIL_WIRE_WINDOW > text.length
        ? text.length
        : right + MAX_PLAIN_EMAIL_WIRE_WINDOW;
    while (right < maxRight && isEmailCandidateCodeUnit(text.charCodeAt(right))) {
      right += 1;
    }
    return { left: left, right: right };
  }

  function redactOversizeEmailCandidateSpan(span) {
    var out = "";
    var k = 0;
    var slen = span.length;
    while (k < slen) {
      var code = span.charCodeAt(k);
      if (code !== 64 && code !== 37) {
        out += span.charAt(k);
        k += 1;
        continue;
      }
      var win = expandEmailCandidateWindow(span, k);
      var piece = span.substring(win.left, win.right);
      if (spanMightContainEmailAt(piece) && decodedSpanLooksLikeEmail(piece)) {
        out += "[email_redacted]";
      } else {
        out += piece;
      }
      k = win.right;
    }
    return out;
  }

  function decodedSpanLooksLikeEmail(candidate) {
    if (!candidate) {
      return false;
    }
    var decoded = decodeSegmentForClassification(candidate);
    if (!decoded || typeof decoded !== "string") {
      return false;
    }
    var normalized = normalizePercentObstaclesForEmailClassification(decoded);
    if (!normalized || normalized.indexOf("@") === -1) {
      return false;
    }
    EMAIL_CLASSIFICATION_RE.lastIndex = 0;
    return EMAIL_CLASSIFICATION_RE.test(normalized);
  }

  /** O(n) connected-span scan; whole-message scrub stays linear via bounded @ windows + regex guards. */
  function redactBoundedEncodedEmails(text) {
    if (!text || typeof text !== "string") {
      return text;
    }
    var out = "";
    var i = 0;
    var len = text.length;
    while (i < len) {
      if (!isEmailCandidateCodeUnit(text.charCodeAt(i))) {
        out += text.charAt(i);
        i += 1;
        continue;
      }
      var j = i + 1;
      while (j < len && isEmailCandidateCodeUnit(text.charCodeAt(j))) {
        j += 1;
      }
      var span = text.substring(i, j);
      if (span.length > MAX_EMAIL_CONNECTED_SPAN) {
        out += redactOversizeEmailCandidateSpan(span);
      } else if (spanMightContainEmailAt(span) && decodedSpanLooksLikeEmail(span)) {
        out += "[email_redacted]";
      } else {
        out += span;
      }
      i = j;
    }
    return out;
  }

  function tokenishBoundedEmailPass(text) {
    return redactBoundedEncodedEmails(text);
  }

  /** Unicode-aware — same separators as JS \\s for phone clustering (cure20). */
  function isPhoneWireWhitespace(code) {
    if (
      code === 9 ||
      code === 10 ||
      code === 11 ||
      code === 12 ||
      code === 13 ||
      code === 32
    ) {
      return true;
    }
    if (code === 0xa0) {
      return true;
    }
    if (code === 0x1680) {
      return true;
    }
    if (code >= 0x2000 && code <= 0x200a) {
      return true;
    }
    if (code === 0x2028 || code === 0x2029) {
      return true;
    }
    if (code === 0x202f) {
      return true;
    }
    if (code === 0x205f) {
      return true;
    }
    if (code === 0x3000) {
      return true;
    }
    if (code === 0xfeff) {
      return true;
    }
    return false;
  }

  function isPhoneWireChar(code) {
    return (
      (code >= 48 && code <= 57) ||
      code === 43 ||
      code === 40 ||
      code === 41 ||
      isPhoneWireWhitespace(code) ||
      code === 45
    );
  }

  function isIsoDateCore(core) {
    if (!core || core.length !== 10) {
      return false;
    }
    return (
      core.charCodeAt(4) === 45 &&
      core.charCodeAt(7) === 45 &&
      /^\d{4}-\d{2}-\d{2}$/.test(core)
    );
  }

  function coreContainsEmbeddedIsoDate(core) {
    if (!core || core.length < 10) {
      return false;
    }
    for (var di = 0; di <= core.length - 10; di += 1) {
      if (isIsoDateCore(core.substring(di, di + 10))) {
        return true;
      }
    }
    return false;
  }

  function isoDateStartInSpan(span, from, before) {
    var limit = before < span.length ? before : span.length;
    for (var ip = from; ip + 10 <= limit; ip += 1) {
      if (isIsoDateCore(span.substring(ip, ip + 10))) {
        return ip;
      }
    }
    return -1;
  }

  function normalizePhoneWireCompact(core) {
    var out = "";
    for (var ni = 0; ni < core.length; ni += 1) {
      var ncode = core.charCodeAt(ni);
      if (
        isPhoneWireWhitespace(ncode) ||
        ncode === 45 ||
        ncode === 40 ||
        ncode === 41
      ) {
        continue;
      }
      out += core.charAt(ni);
    }
    return out;
  }

  function collapsePhoneWireWhitespace(core) {
    var out = "";
    var pending = false;
    for (var wi = 0; wi < core.length; wi += 1) {
      var wcode = core.charCodeAt(wi);
      if (isPhoneWireWhitespace(wcode)) {
        pending = true;
        continue;
      }
      if (pending) {
        out += " ";
        pending = false;
      }
      out += core.charAt(wi);
    }
    while (out.length > 0 && out.charCodeAt(out.length - 1) === 32) {
      out = out.substring(0, out.length - 1);
    }
    while (out.length > 0 && out.charCodeAt(0) === 32) {
      out = out.substring(1);
    }
    return out;
  }

  function splitOnPhoneWireWhitespace(core) {
    var parts = [];
    var cur = "";
    for (var si = 0; si < core.length; si += 1) {
      if (isPhoneWireWhitespace(core.charCodeAt(si))) {
        if (cur) {
          parts.push(cur);
          cur = "";
        }
        continue;
      }
      cur += core.charAt(si);
    }
    if (cur) {
      parts.push(cur);
    }
    return parts;
  }

  function spanAllDigitRunEnd(span, from) {
    var k = from;
    while (k < span.length) {
      var dc = span.charCodeAt(k);
      if (dc >= 48 && dc <= 57) {
        k += 1;
        continue;
      }
      break;
    }
    return k;
  }

  function phoneWireCoreIsSpacedSingleDigits(core) {
    return /^(\d\s+)+\d$/.test(core) && !/^0\d{2}\s\d{3}\s\d{4}$/.test(core);
  }

  /** One phone or SA ID — whole number, not a shortest-prefix match. */
  function phoneWireCoreIsComplete(core) {
    if (!core || isIsoDateCore(core)) {
      return false;
    }
    if (phoneWireCoreIsSpacedSingleDigits(core)) {
      return false;
    }
    if (/^0\s+\d/.test(core)) {
      return false;
    }
    var compact = normalizePhoneWireCompact(core);
    var spacedCore = collapsePhoneWireWhitespace(core);
    if (/^0\d{9}$/.test(core) || /^0\d{2}\s\d{3}\s\d{4}$/.test(spacedCore)) {
      return true;
    }
    if (/^\d{13}$/.test(core)) {
      return true;
    }
    if (core.charAt(0) === "+" || compact.charAt(0) === "+") {
      return /^\+27\d{9}$/.test(compact);
    }
    if (/^[0-9]+$/.test(core)) {
      var digitLen = core.length;
      if (
        digitLen >= PHONE_DIGIT_MIN &&
        digitLen <= PHONE_DIGIT_MAX
      ) {
        return true;
      }
      if (/^0\d{9}$/.test(core) || /^\d{13}$/.test(core)) {
        return true;
      }
      if (digitLen >= 7 && digitLen <= 9) {
        PHONE_RE.lastIndex = 0;
        var numOnlyPhone = PHONE_RE.exec(core);
        if (numOnlyPhone && numOnlyPhone[0] === core) {
          return true;
        }
      }
      return false;
    }
    PHONE_RE.lastIndex = 0;
    var m = PHONE_RE.exec(core);
    if (m && m[0] === core) {
      return true;
    }
    return false;
  }

  /** Whole redactable unit — complete phone/ID or digit-heavy spaced-single-digit run (cure17 matrix). */
  function phoneWireCoreIsRedactable(core) {
    if (!core || isIsoDateCore(core)) {
      return false;
    }
    if (coreContainsEmbeddedIsoDate(core)) {
      return false;
    }
    if (phoneWireCoreIsComplete(core)) {
      return true;
    }
    if (phoneWireCoreIsSpacedSingleDigits(core) && segmentIsDigitHeavyPhoneOrId(core)) {
      return true;
    }
    return false;
  }

  function phoneWireClusterHasDigit(span) {
    for (var ci = 0; ci < span.length; ci += 1) {
      var cc = span.charCodeAt(ci);
      if (cc >= 48 && cc <= 57) {
        return true;
      }
    }
    return false;
  }

  function spanLooksLikeInlinePhone(span) {
    if (!span || span.length > MAX_PHONE_WIRE_SPAN) {
      return false;
    }
    PHONE_RE.lastIndex = 0;
    if (PHONE_RE.test(span)) {
      return true;
    }
    return segmentIsDigitHeavyPhoneOrId(span);
  }

  function trimPhoneWireCore(span) {
    var lead = 0;
    while (lead < span.length && isPhoneWireWhitespace(span.charCodeAt(lead))) {
      lead += 1;
    }
    var trail = span.length;
    while (trail > lead && isPhoneWireWhitespace(span.charCodeAt(trail - 1))) {
      trail -= 1;
    }
    return { lead: lead, trail: trail, core: span.substring(lead, trail) };
  }

  function redactSpaceSeparatedCompactPhoneTokens(span) {
    var trimmed = trimPhoneWireCore(span);
    if (!trimmed.core) {
      return null;
    }
    var parts = splitOnPhoneWireWhitespace(trimmed.core);
    if (parts.length < 2) {
      return null;
    }
    var markers = [];
    for (var pi = 0; pi < parts.length; pi += 1) {
      if (!parts[pi]) {
        return null;
      }
      if (!/^0\d{9}$/.test(parts[pi]) && !/^\d{13}$/.test(parts[pi])) {
        return null;
      }
      markers.push("[phone_redacted]");
    }
    return (
      span.substring(0, trimmed.lead) +
      markers.join(" ") +
      span.substring(trimmed.trail)
    );
  }

  function redactSpaceSeparatedPlus27Phones(span) {
    var trimmed = trimPhoneWireCore(span);
    var collapsedCore = collapsePhoneWireWhitespace(trimmed.core);
    if (!collapsedCore || collapsedCore.indexOf("+27") === -1) {
      return null;
    }
    var re = /\+27 \d{2} \d{3} \d{4}/g;
    var hits = collapsedCore.match(re);
    if (!hits || hits.length < 2) {
      return null;
    }
    if (hits.join(" ") !== collapsedCore) {
      return null;
    }
    var markers = [];
    for (var hi = 0; hi < hits.length; hi += 1) {
      markers.push("[phone_redacted]");
    }
    return (
      span.substring(0, trimmed.lead) +
      markers.join(" ") +
      span.substring(trimmed.trail)
    );
  }

  /** O(cluster × MAX_PHONE_WIRE_SPAN) — every whole phone/ID inside a long digit/separator run. */
  function redactPhoneWireCluster(span) {
    if (!span) {
      return span;
    }
    if (span.length > MAX_PHONE_WIRE_SPAN) {
      var allDigitRun = true;
      for (var ad = 0; ad < span.length; ad += 1) {
        var adc = span.charCodeAt(ad);
        if (adc < 48 || adc > 57) {
          allDigitRun = false;
          break;
        }
      }
      if (allDigitRun) {
        return span;
      }
    }
    if (!phoneWireClusterHasDigit(span)) {
      return span;
    }
    var compactTokens = redactSpaceSeparatedCompactPhoneTokens(span);
    if (compactTokens) {
      return compactTokens;
    }
    var plus27Tokens = redactSpaceSeparatedPlus27Phones(span);
    if (plus27Tokens) {
      return plus27Tokens;
    }
    var trimmed = trimPhoneWireCore(span);
    if (
      trimmed.core &&
      span.length <= MAX_PHONE_WIRE_SPAN &&
      phoneWireCoreIsRedactable(trimmed.core)
    ) {
      return (
        span.substring(0, trimmed.lead) +
        "[phone_redacted]" +
        span.substring(trimmed.trail)
      );
    }
    var out = "";
    var pos = 0;
    var slen = span.length;
    var isoStarts = [];
    for (var ii = 0; ii + 10 <= slen; ii += 1) {
      if (isIsoDateCore(span.substring(ii, ii + 10))) {
        isoStarts.push(ii);
      }
    }
    var isoIdx = 0;
    while (pos < slen) {
      if (pos + 10 <= slen && isIsoDateCore(span.substring(pos, pos + 10))) {
        out += span.substring(pos, pos + 10);
        pos += 10;
        continue;
      }
      var code = span.charCodeAt(pos);
      if (!isPhoneWireChar(code)) {
        out += span.charAt(pos);
        pos += 1;
        continue;
      }
      var startsNumber = (code >= 48 && code <= 57) || code === 43;
      if (!startsNumber) {
        out += span.charAt(pos);
        pos += 1;
        continue;
      }
      var bestEnd = -1;
      var maxEnd = pos + MAX_PHONE_WIRE_SPAN;
      if (maxEnd > slen) {
        maxEnd = slen;
      }
      while (isoIdx < isoStarts.length && isoStarts[isoIdx] < pos) {
        isoIdx += 1;
      }
      var nextIso = isoIdx < isoStarts.length ? isoStarts[isoIdx] : -1;
      if (nextIso !== -1 && nextIso > pos && nextIso < maxEnd) {
        maxEnd = nextIso;
      }
      for (var end = pos + 1; end <= maxEnd; end += 1) {
        var piece = trimPhoneWireCore(span.substring(pos, end));
        if (
          piece.core &&
          phoneWireCoreIsRedactable(piece.core) &&
          piece.trail === end - pos
        ) {
          if (phoneWireCoreIsSpacedSingleDigits(piece.core) && end < slen) {
            var nextDigitCode = span.charCodeAt(end);
            if (nextDigitCode >= 48 && nextDigitCode <= 57) {
              continue;
            }
          }
          bestEnd = end;
        }
      }
      if (bestEnd !== -1) {
        var digitRunEnd = spanAllDigitRunEnd(span, pos);
        if (digitRunEnd > bestEnd) {
          var digitOnlyCore = span.substring(pos, digitRunEnd);
          if (
            /^[0-9]+$/.test(digitOnlyCore) &&
            phoneWireCoreIsRedactable(digitOnlyCore)
          ) {
            bestEnd = digitRunEnd;
          }
        }
        var matchedSlice = trimPhoneWireCore(span.substring(pos, bestEnd));
        out +=
          span.substring(pos, pos + matchedSlice.lead) +
          "[phone_redacted]" +
          span.substring(pos + matchedSlice.trail, bestEnd);
        pos = bestEnd;
        while (pos < slen && isPhoneWireWhitespace(span.charCodeAt(pos))) {
          var wsEnd = pos;
          while (wsEnd < slen && isPhoneWireWhitespace(span.charCodeAt(wsEnd))) {
            wsEnd += 1;
          }
          var nextCode = wsEnd < slen ? span.charCodeAt(wsEnd) : 0;
          if (
            (nextCode >= 48 && nextCode <= 57) ||
            nextCode === 43
          ) {
            out += " ";
            pos = wsEnd;
            break;
          }
          out += span.substring(pos, wsEnd);
          pos = wsEnd;
        }
        continue;
      }
      out += span.charAt(pos);
      pos += 1;
    }
    return out;
  }

  /** Linear digit/separator clusters — spaced SA phones never need 10 consecutive digits. */
  function redactInlinePhonesBounded(text) {
    if (!text || typeof text !== "string") {
      return text;
    }
    var out = "";
    var i = 0;
    var len = text.length;
    while (i < len) {
      if (!isPhoneWireChar(text.charCodeAt(i))) {
        out += text.charAt(i);
        i += 1;
        continue;
      }
      var j = i + 1;
      while (j < len && isPhoneWireChar(text.charCodeAt(j))) {
        j += 1;
      }
      out += redactPhoneWireCluster(text.substring(i, j));
      i = j;
    }
    return out;
  }

  function isDottedTokenWireChar(code) {
    return (
      (code >= 48 && code <= 57) ||
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122) ||
      code === 46 ||
      code === 95 ||
      code === 45
    );
  }

  function redactChunkDottedTokens(chunk) {
    var out = chunk;
    DOTTED_SIGNED_TOKEN_RE.lastIndex = 0;
    out = out.replace(DOTTED_SIGNED_TOKEN_RE, "[token_redacted]");
    DOTTED_TWO_PART_TOKEN_INLINE_RE.lastIndex = 0;
    out = out.replace(DOTTED_TWO_PART_TOKEN_INLINE_RE, inlineTwoPartTokenReplacer);
    return out;
  }

  /** Dotted regexes only on bounded windows around each `.`, never the whole message. */
  function redactDottedTokensBounded(text) {
    if (!text || typeof text !== "string" || text.indexOf(".") === -1) {
      return text;
    }
    var out = "";
    var i = 0;
    var len = text.length;
    while (i < len) {
      var dot = text.indexOf(".", i);
      if (dot === -1) {
        out += text.substring(i);
        break;
      }
      var left = dot;
      var minLeft =
        dot > MAX_DOTTED_WIRE_WINDOW ? dot - MAX_DOTTED_WIRE_WINDOW : 0;
      while (left > minLeft && isDottedTokenWireChar(text.charCodeAt(left - 1))) {
        left -= 1;
      }
      var right = dot + 1;
      var maxRight =
        right + MAX_DOTTED_WIRE_WINDOW > len ? len : right + MAX_DOTTED_WIRE_WINDOW;
      while (right < maxRight && isDottedTokenWireChar(text.charCodeAt(right))) {
        right += 1;
      }
      out += text.substring(i, left);
      out += redactChunkDottedTokens(text.substring(left, right));
      i = right;
    }
    return out;
  }

  function redactTokenishAfterBounded(text) {
    var out = redactPlainAsciiEmailsBounded(text);
    if (/https?:\/\//i.test(out)) {
      URL_INLINE_RE.lastIndex = 0;
      out = out.replace(URL_INLINE_RE, "[url_redacted]");
    }
    if (
      /[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}/i.test(
        out,
      )
    ) {
      UUID_RE.lastIndex = 0;
      out = out.replace(UUID_RE, "[id_redacted]");
    }
    out = redactInlinePhonesBounded(out);
    out = redactDottedTokensBounded(out);
    TOKENISH_RE.lastIndex = 0;
    out = out.replace(TOKENISH_RE, "[token_redacted]");
    SHORT_URLSAFE_SECRET_RE.lastIndex = 0;
    out = out.replace(SHORT_URLSAFE_SECRET_RE, function (m) {
      if (/[A-Za-z]/.test(m) && /\d/.test(m)) {
        return "[token_redacted]";
      }
      return m;
    });
    return out;
  }

  function redactTokenish(text) {
    if (!text || typeof text !== "string") {
      return text;
    }
    return redactTokenishAfterBounded(tokenishBoundedEmailPass(text));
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
    if (isOrdinarySourceBasename(seg)) {
      return false;
    }
    return segmentLooksSensitiveStrict(seg);
  }

  function segmentLooksSensitiveStrict(seg) {
    if (!seg || seg === "[token]" || seg === "[segment_redacted]") {
      return false;
    }
    if (segmentContainsSensitiveContent(seg)) {
      return true;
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
    if (segmentIsDottedToken(seg)) {
      return true;
    }
    if (
      seg.length >= 24 &&
      seg.length <= 31 &&
      /^[A-Za-z0-9_=+\-]+$/.test(seg) &&
      (/\d/.test(seg) ||
        /_/.test(seg) ||
        /[=+]/.test(seg) ||
        segmentHasSensitiveLongRun(seg))
    ) {
      return true;
    }
    if (
      seg.length >= SENSITIVE_LONG_RUN_MIN &&
      /^[A-Za-z0-9_=+\-]+$/.test(seg) &&
      /\d/.test(seg) &&
      (/_/.test(seg) || /[=+]/.test(seg) || segmentHasSensitiveLongRun(seg))
    ) {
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
      if (parts[i]) {
        var decodedPathSeg = decodeSegmentForClassification(parts[i]);
        if (segmentLooksSensitive(decodedPathSeg) || segmentLooksSensitive(parts[i])) {
          parts[i] = "[segment_redacted]";
        }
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
        prefix = scrubOriginHost(u.origin);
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
      var decodedStackSeg = decodeSegmentForClassification(parts[i]);
      if (
        isOrdinarySourceBasename(decodedStackSeg) ||
        isOrdinarySourceBasename(parts[i])
      ) {
        continue;
      }
      if (
        segmentIsDottedToken(decodedStackSeg) ||
        segmentLooksSensitiveStrict(decodedStackSeg) ||
        segmentIsDottedToken(parts[i]) ||
        segmentLooksSensitiveStrict(parts[i])
      ) {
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
      return scrubOriginHost(u.origin) + path;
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

  function buildAllowedMessage(message) {
    if (typeof message === "string") {
      return scrubMessageRedactsEmail(message);
    }
    if (!message || typeof message !== "object") {
      return undefined;
    }
    var out = {};
    if (typeof message.formatted === "string") {
      out.formatted = scrubMessageRedactsEmail(message.formatted);
    }
    if (typeof message.message === "string") {
      out.message = scrubMessageRedactsEmail(message.message);
    }
    if (Array.isArray(message.params)) {
      var params = [];
      for (var pi = 0; pi < message.params.length; pi++) {
        if (typeof message.params[pi] === "string") {
          params.push(scrubMessageRedactsEmail(message.params[pi]));
        }
      }
      if (params.length) {
        out.params = params;
      }
    }
    return Object.keys(out).length ? out : undefined;
  }

  function scrubStringField(val) {
    if (val == null) {
      return val;
    }
    return scrubMessageRedactsEmail(String(val));
  }

  var CONTEXT_FIELD_ALLOW = {
    browser: { name: true, version: true },
    os: { name: true, version: true },
    device: { family: true, model: true, arch: true },
  };

  function pickAllowedContexts(contexts) {
    if (!contexts || typeof contexts !== "object") {
      return undefined;
    }
    var allowCtx = { browser: true, os: true, device: true };
    var out = {};
    Object.keys(contexts).forEach(function (key) {
      if (!allowCtx[key] || !contexts[key] || typeof contexts[key] !== "object") {
        return;
      }
      var fieldAllow = CONTEXT_FIELD_ALLOW[key];
      if (!fieldAllow) {
        return;
      }
      var row = {};
      Object.keys(contexts[key]).forEach(function (field) {
        if (!fieldAllow[field]) {
          return;
        }
        var v = contexts[key][field];
        if (typeof v === "string") {
          row[field] = scrubStringField(v);
        }
      });
      if (Object.keys(row).length) {
        out[key] = row;
      }
    });
    return Object.keys(out).length ? out : undefined;
  }

  var EVENT_ID_RE = /^[0-9a-f]{32}$/i;
  var ALLOWED_LEVELS = {
    fatal: true,
    error: true,
    warning: true,
    info: true,
    debug: true,
    log: true,
  };
  var ALLOWED_HTTP_METHODS = {
    GET: true,
    HEAD: true,
    POST: true,
    PUT: true,
    DELETE: true,
    CONNECT: true,
    OPTIONS: true,
    TRACE: true,
    PATCH: true,
  };
  var ALLOWED_ENVIRONMENTS = {
    development: true,
    staging: true,
    production: true,
  };
  var MAX_LINE_COL = 100000000;

  function isValidEventId(value) {
    return typeof value === "string" && EVENT_ID_RE.test(value);
  }

  function isValidTimestamp(value) {
    return (
      typeof value === "number" &&
      isFinite(value) &&
      value >= MIN_EVENT_TIMESTAMP &&
      value <= MAX_EVENT_TIMESTAMP
    );
  }

  function isValidPlatform(value) {
    return value === "javascript";
  }

  function isValidLevel(value) {
    return typeof value === "string" && !!ALLOWED_LEVELS[value];
  }

  function isValidHttpMethod(value) {
    return typeof value === "string" && !!ALLOWED_HTTP_METHODS[value];
  }

  function isValidLineCol(value) {
    return (
      typeof value === "number" &&
      isFinite(value) &&
      value >= 0 &&
      value <= MAX_LINE_COL &&
      value === Math.floor(value)
    );
  }

  function isValidBoolean(value) {
    return typeof value === "boolean";
  }

  function isValidScrubbedEnvironment(value) {
    return typeof value === "string" && !!ALLOWED_ENVIRONMENTS[value];
  }

  function pickAllowedRequest(request) {
    if (!request || typeof request !== "object") {
      return undefined;
    }
    var out = {};
    if (isValidHttpMethod(request.method)) {
      out.method = request.method;
    }
    if (request.url) {
      out.url = originAndPathOnly(String(request.url));
    }
    return Object.keys(out).length ? out : undefined;
  }

  function pickAllowedFrame(frame) {
    if (!frame || typeof frame !== "object") {
      return undefined;
    }
    var out = {};
    if (frame.filename != null) {
      out.filename = scrubStackFramePath(String(frame.filename));
    }
    if (frame.abs_path != null) {
      out.abs_path = scrubStackFramePath(String(frame.abs_path));
    }
    if (frame.function != null) {
      out.function = scrubStringField(frame.function);
    }
    if (frame.module != null) {
      out.module = scrubStringField(frame.module);
    }
    if (frame.lineno != null && isValidLineCol(frame.lineno)) {
      out.lineno = frame.lineno;
    }
    if (frame.colno != null && isValidLineCol(frame.colno)) {
      out.colno = frame.colno;
    }
    if (frame.in_app != null && isValidBoolean(frame.in_app)) {
      out.in_app = frame.in_app;
    }
    return Object.keys(out).length ? out : undefined;
  }

  function pickAllowedExceptionValues(values) {
    if (!Array.isArray(values)) {
      return undefined;
    }
    var out = [];
    values.forEach(function (val) {
      if (!val || typeof val !== "object") {
        return;
      }
      var row = {};
      if (val.type != null) {
        row.type = scrubStringField(val.type);
      }
      if (val.value != null) {
        row.value = scrubStringField(val.value);
      }
      if (val.mechanism && typeof val.mechanism === "object") {
        var mech = {};
        if (val.mechanism.type != null) {
          mech.type = scrubStringField(val.mechanism.type);
        }
        if (
          val.mechanism.handled !== undefined &&
          isValidBoolean(val.mechanism.handled)
        ) {
          mech.handled = val.mechanism.handled;
        }
        if (Object.keys(mech).length) {
          row.mechanism = mech;
        }
      }
      if (val.stacktrace && Array.isArray(val.stacktrace.frames)) {
        var frames = [];
        val.stacktrace.frames.forEach(function (frame) {
          var picked = pickAllowedFrame(frame);
          if (picked) {
            frames.push(picked);
          }
        });
        if (frames.length) {
          row.stacktrace = { frames: frames };
        }
      }
      if (Object.keys(row).length) {
        out.push(row);
      }
    });
    return out.length ? out : undefined;
  }

  function scrubEvent(event) {
    if (!event || typeof event !== "object") {
      return event;
    }
    var out = {};
    if (event.event_id != null && isValidEventId(event.event_id)) {
      out.event_id = event.event_id;
    }
    if (event.timestamp != null && isValidTimestamp(event.timestamp)) {
      out.timestamp = event.timestamp;
    }
    if (event.platform != null && isValidPlatform(event.platform)) {
      out.platform = event.platform;
    }
    if (event.level != null && isValidLevel(event.level)) {
      out.level = event.level;
    }
    if (event.logger != null) {
      out.logger = scrubStringField(event.logger);
    }
    if (event.release != null) {
      out.release = scrubStringField(event.release);
    }
    if (event.environment != null && isValidScrubbedEnvironment(event.environment)) {
      out.environment = event.environment;
    }
    if (event.transaction != null) {
      out.transaction = originAndPathOnly(String(event.transaction));
    }
    if (typeof event.culprit === "string") {
      out.culprit = scrubStringField(scrubPathSegments(event.culprit));
    }
    if (event.message !== undefined) {
      var allowedMsg = buildAllowedMessage(
        typeof event.message === "object" && event.message
          ? JSON.parse(JSON.stringify(event.message))
          : event.message,
      );
      if (allowedMsg !== undefined) {
        out.message = allowedMsg;
      }
    }
    var req = pickAllowedRequest(event.request);
    if (req) {
      out.request = req;
    }
    var ctx = pickAllowedContexts(event.contexts);
    if (ctx) {
      out.contexts = ctx;
    }
    if (event.exception && typeof event.exception === "object") {
      var vals = pickAllowedExceptionValues(event.exception.values);
      if (vals) {
        out.exception = { values: vals };
      }
    }
    return out;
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