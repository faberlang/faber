// Unified zero-dependency JS host runtime for `faber-emit-wasm`.
// Shared by `browser.mjs` and `host.mjs` so browser and Node hosts never drift.

const UTF8_DECODER = new TextDecoder("utf-8", { ignoreBOM: true });
const BYTE_DECODER = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
const UTF8_ENCODER = new TextEncoder();
const SURROGATE_RE = /[\uD800-\uDFFF]/;
const REGEX_META_RE = /[\\.+*?()|[\]{}^$#&\-~]/g;
const CHAR_DIGIT_RE = /^\p{Nd}$/u;
const CHAR_LETTER_RE = /^\p{Alphabetic}$/u;
const CHAR_SPACE_RE = /^\p{White_Space}$/u;
const CHAR_UPPER_RE = /^\p{Uppercase}$/u;
const CHAR_LOWER_RE = /^\p{Lowercase}$/u;
const CHAR_CONTROL_RE = /^\p{Cc}$/u;

function textFindScalar(str, needle, offset) {
  if (offset < 0n) return -1n;
  const off = Number(offset);
  if (!Number.isSafeInteger(off)) return -1n;
  if (!SURROGATE_RE.test(str) && !SURROGATE_RE.test(needle)) {
    if (off > str.length) return -1n;
    const idx = str.indexOf(needle, off);
    return idx < 0 ? -1n : BigInt(idx);
  }
  let u16 = 0;
  let seen = 0;
  while (seen < off && u16 < str.length) {
    const cp = str.codePointAt(u16);
    u16 += cp > 0xffff ? 2 : 1;
    seen += 1;
  }
  if (seen < off) return -1n;
  const hit = str.indexOf(needle, u16);
  if (hit < 0) return -1n;
  let pos = off;
  let i = u16;
  while (i < hit) {
    const cp = str.codePointAt(i);
    i += cp > 0xffff ? 2 : 1;
    pos += 1;
  }
  return BigInt(pos);
}

function textCharAtScalar(str, index) {
  if (index < 0n) return null;
  const target = Number(index);
  if (!Number.isSafeInteger(target)) return null;
  if (!SURROGATE_RE.test(str)) {
    return target < str.length ? str[target] : null;
  }
  let u16 = 0;
  let seen = 0;
  while (u16 < str.length) {
    const cp = str.codePointAt(u16);
    const step = cp > 0xffff ? 2 : 1;
    if (seen === target) return str.slice(u16, u16 + step);
    u16 += step;
    seen += 1;
  }
  return null;
}

function textCharClass(str, kind) {
  switch (kind) {
    case 0: return CHAR_DIGIT_RE.test(str) ? 1 : 0;
    case 1: return CHAR_LETTER_RE.test(str) ? 1 : 0;
    case 2: return CHAR_SPACE_RE.test(str) ? 1 : 0;
    case 3: return CHAR_UPPER_RE.test(str) ? 1 : 0;
    case 4: return CHAR_LOWER_RE.test(str) ? 1 : 0;
    case 5: return CHAR_CONTROL_RE.test(str) ? 1 : 0;
    case 6: return str.length === 1 && str.charCodeAt(0) <= 0x7f ? 1 : 0;
    default: return 0;
  }
}

const JS_SYNTAX_CHARS = new Set(["^", "$", "\\", ".", "*", "+", "?", "(", ")", "[", "]", "{", "}", "|", "/"]);
const RE2_CLASS_KEEP_ESCAPES = new Set(["\\", "-", "]", "^", "[", "d", "D", "s", "S", "w", "W", "p", "P", "n", "r", "t", "f", "v", "x"]);
const RE2_VALID_OUTSIDE_ESCAPES = new Set(["d", "D", "s", "S", "w", "W", "p", "P", "n", "r", "t", "f", "v", "x", "a", "b", "B", "A", "z"]);
const RE2_WORD_CHAR = "[\\p{Alphabetic}\\p{Mark}\\p{Decimal_Number}\\p{Connector_Punctuation}\\u200C\\u200D]";
const RE2_WORD_BOUNDARY = `(?:(?<=${RE2_WORD_CHAR})(?!${RE2_WORD_CHAR})|(?<!${RE2_WORD_CHAR})(?=${RE2_WORD_CHAR}))`;
const RE2_NOT_WORD_BOUNDARY = `(?:(?<=${RE2_WORD_CHAR})(?=${RE2_WORD_CHAR})|(?<!${RE2_WORD_CHAR})(?!${RE2_WORD_CHAR}))`;
const RE2_MAX_REPEAT = 1000;

function countCodePoints(str, fromU16, toU16) {
  let n = 0;
  for (let i = fromU16; i < toU16;) {
    const cp = str.codePointAt(i);
    i += cp > 0xffff ? 2 : 1;
    n += 1;
  }
  return n;
}

function isRe2Whitespace(ch) {
  return ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || ch === "\f" || ch === "\v" || /\p{White_Space}/u.test(ch);
}

function re2Reject(id, detail) {
  return { ok: false, error: `${id}: ${detail}` };
}

function re2ParseFlagSet(str, start) {
  let i = start;
  let neg = false;
  let add = "";
  let rem = "";
  while (i < str.length && str[i] !== ")" && str[i] !== ":") {
    const ch = str[i];
    if (ch === "-") {
      if (neg) return { err: re2Reject("syntax", "duplicate '-' in flag group") };
      neg = true;
      i += 1;
      continue;
    }
    if (ch === "i" || ch === "m" || ch === "s" || ch === "x") {
      if (neg) {
        if (!rem.includes(ch)) rem += ch;
      } else {
        if (!add.includes(ch)) add += ch;
      }
      i += 1;
      continue;
    }
    if (ch === "R") return { err: re2Reject("recursion", "recursion is not supported") };
    if (ch === "U" || ch === "u" || /^[A-Za-z]$/.test(ch)) {
      return { err: re2Reject("unsupported_flag", `flag ${ch} is not supported`) };
    }
    return { err: re2Reject("syntax", `unexpected character '${ch}' in flag group`) };
  }
  if (i >= str.length) return { err: re2Reject("syntax", "unclosed flag group") };
  return { add, rem, term: str[i], end: i };
}

function re2FilterJsFlags(flags) {
  let out = "";
  for (const ch of flags) {
    if (ch === "i" || ch === "m" || ch === "s") out += ch;
  }
  return out;
}

function re2ValidateRepeat(pattern, openIdx) {
  let i = openIdx + 1;
  let mStr = "";
  while (i < pattern.length && /[0-9]/.test(pattern[i])) {
    mStr += pattern[i];
    i += 1;
  }
  if (mStr.length === 0) return { isRepeat: false };
  const m = Number(mStr);
  let n = m;
  let hasComma = false;
  if (pattern[i] === ",") {
    hasComma = true;
    i += 1;
    let nStr = "";
    while (i < pattern.length && /[0-9]/.test(pattern[i])) {
      nStr += pattern[i];
      i += 1;
    }
    if (nStr.length > 0) n = Number(nStr);
  }
  if (pattern[i] !== "}") return { isRepeat: false };
  if (m > RE2_MAX_REPEAT || (hasComma && n > RE2_MAX_REPEAT)) {
    return { isRepeat: true, err: re2Reject("syntax", `repetition count exceeds ${RE2_MAX_REPEAT}`) };
  }
  if (hasComma && n < m) {
    return { isRepeat: true, err: re2Reject("syntax", "invalid repetition range") };
  }
  return { isRepeat: true, end: i };
}

function re2Compile(pattern) {
  let out = "";
  let i = 0;
  let inClass = false;
  let classFirst = false;
  let lastWasQuant = false;
  let afterQuantBase = false;
  let groupCount = 0;
  const groupNames = [];
  const stack = [{ xMode: false, sMode: false, extraCloses: 0 }];
  const top = () => stack[stack.length - 1];

  const skipXTrivia = () => {
    while (i < pattern.length) {
      const ch = pattern[i];
      if (isRe2Whitespace(ch)) {
        i += 1;
        continue;
      }
      if (ch === "#") {
        while (i < pattern.length && pattern[i] !== "\n") i += 1;
        continue;
      }
      break;
    }
  };

  while (i < pattern.length) {
    if (top().xMode) {
      const ch0 = pattern[i];
      if (isRe2Whitespace(ch0) || ch0 === "#") {
        skipXTrivia();
        continue;
      }
    }

    const ch = pattern[i];

    if (inClass) {
      if (ch === "\\") {
        if (i + 1 >= pattern.length) return re2Reject("syntax", "dangling backslash");
        const next = pattern[i + 1];
        if (next === "u" || next === "U") return re2Reject("syntax", "\\u and \\U escapes are not supported");
        if (next === "x" && pattern[i + 2] === "{") {
          const close = pattern.indexOf("}", i + 3);
          if (close < 0) return re2Reject("syntax", "unclosed hex escape");
          out += `\\u{${pattern.slice(i + 3, close)}}`;
          i = close + 1;
          classFirst = false;
          continue;
        }
        if (next === "a") {
          out += "\\x07";
          i += 2;
          classFirst = false;
          continue;
        }
        if (next === "b") {
          out += "\\x08";
          i += 2;
          classFirst = false;
          continue;
        }
        if (next === "z" || next === "A") {
          return re2Reject("syntax", `invalid escape \\${next} in character class`);
        }
        if (next === "0" || (next >= "1" && next <= "9")) {
          return re2Reject("syntax", `invalid escape \\${next} in character class`);
        }
        if (/^[A-Za-z]$/.test(next) && !RE2_CLASS_KEEP_ESCAPES.has(next)) {
          return re2Reject("syntax", `unrecognized escape \\${next}`);
        }
        if (RE2_CLASS_KEEP_ESCAPES.has(next)) {
          out += `\\${next}`;
        } else {
          out += next;
        }
        i += 2;
        classFirst = false;
        continue;
      }
      if (ch === "[" && !classFirst) {
        if (pattern[i + 1] === ":") {
          const close = pattern.indexOf(":]", i + 2);
          if (close < 0) return re2Reject("syntax", "unclosed POSIX class");
          const rawName = pattern.slice(i + 2, close);
          const neg = rawName.startsWith("^");
          const name = neg ? rawName.slice(1) : rawName;
          const posixMap = {
            alnum: "A-Za-z0-9",
            alpha: "A-Za-z",
            ascii: "\\x00-\\x7F",
            blank: " \\t",
            cntrl: "\\x00-\\x1F\\x7F",
            digit: "0-9",
            graph: "!-~",
            lower: "a-z",
            print: " -~",
            punct: "!-/:-@\\[-`{-~",
            space: "\\t\\n\\v\\f\\r ",
            upper: "A-Z",
            word: "0-9A-Za-z_",
            xdigit: "0-9A-Fa-f",
          };
          const expanded = posixMap[name];
          if (!expanded || neg) return re2Reject("syntax", `unsupported POSIX class [:${rawName}:]`);
          out += expanded;
          i = close + 2;
          classFirst = false;
          continue;
        }
        return re2Reject("syntax", "nested character class");
      }
      if ((ch === "&" && pattern[i + 1] === "&") || (ch === "-" && pattern[i + 1] === "-") || (ch === "~" && pattern[i + 1] === "~")) {
        return re2Reject("syntax", "character class set operation");
      }
      if (ch === "]" && !classFirst) {
        out += "]";
        inClass = false;
        i += 1;
        lastWasQuant = false;
        afterQuantBase = true;
        continue;
      }
      if (ch === "^" && classFirst) {
        out += "^";
        i += 1;
        continue;
      }
      if (ch === ".") {
      out += top().sMode ? "[\\s\\S]" : "[^\\n]";
      i += 1;
      lastWasQuant = false;
      afterQuantBase = true;
      continue;
    }

    out += ch;
      classFirst = false;
      i += 1;
      continue;
    }

    if (ch === "\\") {
      if (i + 1 >= pattern.length) return re2Reject("syntax", "dangling backslash");
      const next = pattern[i + 1];
      if (next === "0" || (next >= "1" && next <= "9")) {
        return re2Reject("backreference", "backreferences are not supported");
      }
      if (next === "k") {
        return re2Reject("backreference", "named backreferences are not supported");
      }
      if (next === "u" || next === "U") {
        return re2Reject("syntax", "\\u and \\U escapes are not supported");
      }
      if (next === "A") {
        out += "(?-m:^)";
        i += 2;
        lastWasQuant = false;
        afterQuantBase = false;
        continue;
      }
      if (next === "z") {
        out += "(?-m:$)";
        i += 2;
        lastWasQuant = false;
        afterQuantBase = false;
        continue;
      }
      if (next === "a") {
        out += "\\x07";
        i += 2;
        lastWasQuant = false;
        afterQuantBase = true;
        continue;
      }
      if (next === "x" && pattern[i + 2] === "{") {
        const close = pattern.indexOf("}", i + 3);
        if (close < 0) return re2Reject("syntax", "unclosed hex escape");
        out += `\\u{${pattern.slice(i + 3, close)}}`;
        i = close + 1;
        lastWasQuant = false;
        afterQuantBase = true;
        continue;
      }
      if (next === "b") {
        if (pattern[i + 2] === "{") return re2Reject("syntax", "word boundary variant is not supported");
        out += RE2_WORD_BOUNDARY;
        i += 2;
        lastWasQuant = false;
        afterQuantBase = false;
        continue;
      }
      if (next === "B") {
        out += RE2_NOT_WORD_BOUNDARY;
        i += 2;
        lastWasQuant = false;
        afterQuantBase = false;
        continue;
      }
      if (/^[A-Za-z]$/.test(next) && !RE2_VALID_OUTSIDE_ESCAPES.has(next)) {
        return re2Reject("syntax", `unrecognized escape \\${next}`);
      }
      if (JS_SYNTAX_CHARS.has(next) || "dDsSwWpPnrtfvxbB".includes(next)) {
        out += `\\${next}`;
      } else {
        out += next;
      }
      i += 2;
      lastWasQuant = false;
      afterQuantBase = true;
      continue;
    }

    if (ch === "[") {
      inClass = true;
      classFirst = true;
      out += "[";
      i += 1;
      continue;
    }

    if (ch === "(") {
      lastWasQuant = false;
      afterQuantBase = false;
      if (pattern[i + 1] === "?") {
        const c2 = pattern[i + 2];
        if (c2 === "=" || c2 === "!") return re2Reject("lookahead", "lookahead is not supported");
        if (c2 === "<" && (pattern[i + 3] === "=" || pattern[i + 3] === "!")) {
          return re2Reject("lookbehind", "lookbehind is not supported");
        }
        if (c2 === ">") return re2Reject("atomic_group", "atomic groups are not supported");
        if (c2 === "(") return re2Reject("conditional", "conditionals are not supported");
        if (c2 === "0" || (c2 >= "1" && c2 <= "9") || c2 === "&" || c2 === "+") {
          return re2Reject("recursion", "recursion is not supported");
        }
        if (c2 === ":") {
          out += "(?:";
          stack.push({ xMode: top().xMode, sMode: top().sMode, extraCloses: 0 });
          i += 3;
          continue;
        }
        if (c2 === "P") {
          const c3 = pattern[i + 3];
          if (c3 === "=") return re2Reject("backreference", "named backreferences are not supported");
          if (c3 === ">") return re2Reject("recursion", "recursion is not supported");
          if (c3 === "<") {
            const close = pattern.indexOf(">", i + 4);
            if (close < 0) return re2Reject("syntax", "unclosed named capture group");
            const name = pattern.slice(i + 4, close);
            if (!name) return re2Reject("syntax", "empty capture group name");
            groupCount += 1;
            groupNames.push([name, groupCount]);
            out += `(?<${name}>`;
            stack.push({ xMode: top().xMode, sMode: top().sMode, extraCloses: 0 });
            i = close + 1;
            continue;
          }
          return re2Reject("syntax", "invalid (?P...) construct");
        }
        if (c2 === "<") {
          const close = pattern.indexOf(">", i + 3);
          if (close < 0) return re2Reject("syntax", "unclosed named capture group");
          const name = pattern.slice(i + 3, close);
          if (!name) return re2Reject("syntax", "empty capture group name");
          groupCount += 1;
          groupNames.push([name, groupCount]);
          out += `(?<${name}>`;
          stack.push({ xMode: top().xMode, sMode: top().sMode, extraCloses: 0 });
          i = close + 1;
          continue;
        }
        const parsed = re2ParseFlagSet(pattern, i + 2);
        if (parsed.err) return parsed.err;
        const jsAdd = re2FilterJsFlags(parsed.add);
        const jsRem = re2FilterJsFlags(parsed.rem).replace(new RegExp(`[${jsAdd || "^"}]`, "g"), "");
        const modSpec = jsAdd + (jsRem ? `-${jsRem}` : "");
        const nextX = parsed.add.includes("x") ? true : parsed.rem.includes("x") ? false : top().xMode;
        const nextS = parsed.add.includes("s") ? true : parsed.rem.includes("s") ? false : top().sMode;
        if (parsed.term === ":") {
          out += modSpec ? `(?${modSpec}:` : "(?:";
          stack.push({ xMode: nextX, sMode: nextS, extraCloses: 0 });
          i = parsed.end + 1;
          continue;
        }
        top().xMode = nextX;
        top().sMode = nextS;
        if (modSpec) {
          out += `(?${modSpec}:`;
          top().extraCloses += 1;
        }
        i = parsed.end + 1;
        continue;
      }
      groupCount += 1;
      out += "(";
      stack.push({ xMode: top().xMode, sMode: top().sMode, extraCloses: 0 });
      i += 1;
      continue;
    }

    if (ch === ")") {
      if (stack.length <= 1) return re2Reject("syntax", "unmatched ')'");
      const frame = stack.pop();
      out += ")".repeat(frame.extraCloses + 1);
      i += 1;
      lastWasQuant = false;
      afterQuantBase = true;
      continue;
    }

    if (ch === "*" || ch === "+" || ch === "?") {
      if (lastWasQuant) {
        if (ch === "+") return re2Reject("possessive", "possessive quantifiers are not supported");
        if (ch !== "?") return re2Reject("syntax", "repetition of a repetition");
        if (ch === ".") {
      out += top().sMode ? "[\\s\\S]" : "[^\\n]";
      i += 1;
      lastWasQuant = false;
      afterQuantBase = true;
      continue;
    }

    out += ch;
        i += 1;
        lastWasQuant = false;
        afterQuantBase = false;
        continue;
      }
      if (!afterQuantBase) return re2Reject("syntax", "missing repetition target");
      if (ch === ".") {
      out += top().sMode ? "[\\s\\S]" : "[^\\n]";
      i += 1;
      lastWasQuant = false;
      afterQuantBase = true;
      continue;
    }

    out += ch;
      i += 1;
      lastWasQuant = true;
      afterQuantBase = false;
      continue;
    }

    if (ch === "{") {
      const rep = re2ValidateRepeat(pattern, i);
      if (rep.err) return rep.err;
      if (rep.isRepeat) {
        if (lastWasQuant) return re2Reject("syntax", "repetition of a repetition");
        if (!afterQuantBase) return re2Reject("syntax", "missing repetition target");
        out += pattern.slice(i, rep.end + 1);
        i = rep.end + 1;
        lastWasQuant = true;
        afterQuantBase = false;
        continue;
      }
      out += "\\{";
      i += 1;
      lastWasQuant = false;
      afterQuantBase = true;
      continue;
    }

    if (ch === "}") {
      out += "\\}";
      i += 1;
      lastWasQuant = false;
      afterQuantBase = true;
      continue;
    }

    if (ch === ".") {
      out += top().sMode ? "[\\s\\S]" : "[^\\n]";
      i += 1;
      lastWasQuant = false;
      afterQuantBase = true;
      continue;
    }

    out += ch;
    i += 1;
    lastWasQuant = false;
    afterQuantBase = ch !== "^" && ch !== "$" && ch !== "|";
  }

  if (inClass) return re2Reject("syntax", "unclosed character class");
  if (stack.length > 1) return re2Reject("syntax", "unclosed group");
  if (stack[0].extraCloses > 0) out += ")".repeat(stack[0].extraCloses);

  try {
    const re = new RegExp(out, "u");
    return { ok: true, pattern, re, groupNames };
  } catch (err) {
    return re2Reject("syntax", err?.message ?? String(err));
  }
}

function iterRegexMatches(prog, str) {
  const g = new RegExp(prog.re.source, prog.re.flags + "g");
  const results = [];
  let lastEnd = -1;
  let m;
  while ((m = g.exec(str)) !== null) {
    const start = m.index;
    const end = start + m[0].length;
    if (m[0].length === 0) {
      if (start === lastEnd) {
        if (start >= str.length) break;
        const cp = str.codePointAt(start);
        g.lastIndex = start + (cp > 0xffff ? 2 : 1);
        continue;
      }
      results.push({ m, start, end });
      lastEnd = end;
      if (start >= str.length) break;
      const cp = str.codePointAt(start);
      g.lastIndex = start + (cp > 0xffff ? 2 : 1);
    } else {
      results.push({ m, start, end });
      lastEnd = end;
    }
  }
  return results;
}

function buildMatchRecord(prog, m, startCp) {
  const text = m[0];
  const groups = new Array(m.length);
  for (let k = 0; k < m.length; k += 1) {
    groups[k] = m[k] === undefined ? null : m[k];
  }
  return {
    kind: "match",
    text,
    start: startCp,
    end: startCp + countCodePoints(text, 0, text.length),
    groups,
    names: prog.groupNames,
  };
}

function matchEqual(a, b) {
  if (a.text !== b.text || a.start !== b.start || a.end !== b.end) return false;
  if (a.groups.length !== b.groups.length || a.names.length !== b.names.length) return false;
  for (let i = 0; i < a.groups.length; i += 1) {
    if (a.groups[i] !== b.groups[i]) return false;
  }
  for (let i = 0; i < a.names.length; i += 1) {
    if (a.names[i][0] !== b.names[i][0] || a.names[i][1] !== b.names[i][1]) return false;
  }
  return true;
}

function formatDisplayElem(kind, bits, texts, handles, displayTokens, quoteStrings) {
  switch (kind) {
    case 0: return BigInt(bits).toString();
    case 1: {
      if (typeof bits === "number") return formatFloat(bits);
      const buf = new ArrayBuffer(8);
      new DataView(buf).setBigInt64(0, BigInt(bits), true);
      return formatFloat(new DataView(buf).getFloat64(0, true));
    }
    case 2: return Number(bits) !== 0 ? displayTokens.true : displayTokens.false;
    case 3: {
      const s = texts.read(Number(bits));
      return quoteStrings ? JSON.stringify(s) : s;
    }
    case 4: return handles.get(Number(bits)).pattern;
    case 5: return handles.get(Number(bits)).text;
    default: return "";
  }
}

function createTextStore(getMemory, decodedMemCache = new Map()) {
  const strings = [""]; // handle 0 = ""
  const byValue = new Map([["", 0]]);
  const memHandles = new Map();

  function intern(str) {
    const s = typeof str === "string" ? str : String(str);
    const existing = byValue.get(s);
    if (existing !== undefined) return existing;
    const id = strings.length;
    strings.push(s);
    byValue.set(s, id);
    return id;
  }

  function read(handle) {
    if (handle >= 0 && handle < strings.length) return strings[handle];
    return "";
  }

  function readMem(ptr, len) {
    const p = ptr >>> 0;
    const l = len >>> 0;
    if (l === 0) return "";
    const key = p * 4294967296 + l;
    let s = decodedMemCache.get(key);
    if (s !== undefined) return s;
    const mem = getMemory();
    if (!mem) throw new Error("wasm module does not export linear memory");
    const bytes = new Uint8Array(mem.buffer, p, l);
    s = UTF8_DECODER.decode(bytes);
    decodedMemCache.set(key, s);
    return s;
  }

  function internMem(ptr, len) {
    const p = ptr >>> 0;
    const l = len >>> 0;
    if (l === 0) return 0;
    const key = p * 4294967296 + l;
    const cached = memHandles.get(key);
    if (cached !== undefined) return cached;
    const id = intern(readMem(p, l));
    memHandles.set(key, id);
    return id;
  }

  return { intern, internMem, read, readMem };
}

function createHandleTable() {
  const items = [null]; // 0 reserved for none/null
  function alloc(val) {
    const id = items.length;
    items.push(val);
    return id;
  }
  function get(id) {
    if (id <= 0 || id >= items.length) {
      throw new Error(`invalid faber host handle: ${id}`);
    }
    return items[id];
  }
  function tryGet(id) {
    if (id <= 0 || id >= items.length) return null;
    return items[id];
  }
  return { alloc, get, tryGet };
}

function formatFloat(v) {
  if (Number.isNaN(v)) return "NaN";
  if (v === Infinity) return "inf";
  if (v === -Infinity) return "-inf";
  if (Object.is(v, -0)) return "-0.0";
  if (Number.isInteger(v)) return v.toFixed(1);
  return String(v);
}

function cmpFloatTotal(a, b) {
  const aNaN = Number.isNaN(a);
  const bNaN = Number.isNaN(b);
  if (aNaN && bNaN) return 0;
  if (aNaN) return 1;
  if (bNaN) return -1;
  if (a < b) return -1;
  if (a > b) return 1;
  if (a === 0 && b === 0) {
    const az = Object.is(a, -0) ? -1 : 1;
    const bz = Object.is(b, -0) ? -1 : 1;
    return az - bz;
  }
  return 0;
}

function formatTemplate(template, args) {
  let out = "";
  let argIdx = 0;
  for (let i = 0; i < template.length; i++) {
    if (template[i] === "§" && argIdx < args.length) {
      out += String(args[argIdx++]);
    } else {
      out += template[i];
    }
  }
  return out;
}

function parseLayoutSpec(text) {
  const chars = Array.from(text);
  let fill = " ";
  let align = null;
  let plus = false;
  let zero = false;
  let width = null;
  let precision = null;
  let kind = null;
  let at = 0;
  const isAlign = (c) => c === "<" || c === ">" || c === "^";
  if (chars.length >= 2 && isAlign(chars[1])) {
    fill = chars[0];
    align = chars[1];
    at = 2;
  } else if (chars.length >= 1 && isAlign(chars[0])) {
    align = chars[0];
    at = 1;
  }
  if (chars[at] === "+") {
    plus = true;
    at += 1;
  }
  if (chars[at] === "0") {
    zero = true;
    at += 1;
  }
  let start = at;
  while (at < chars.length && chars[at] >= "0" && chars[at] <= "9") at += 1;
  if (at > start) width = Number(chars.slice(start, at).join(""));
  if (chars[at] === ".") {
    at += 1;
    start = at;
    while (at < chars.length && chars[at] >= "0" && chars[at] <= "9") at += 1;
    precision = Number(chars.slice(start, at).join(""));
  }
  if (at < chars.length && "dXxboe".includes(chars[at])) {
    kind = chars[at];
  }
  return { fill, align, plus, zero, width, precision, kind };
}

function formatSpecSign(neg, plus) {
  return neg ? "-" : plus ? "+" : "";
}

function formatSpecFinish(sign, body, spec, defaultAlign, zeroOk) {
  const len = Array.from(sign).length + Array.from(body).length;
  const width = spec.width ?? 0;
  if (len >= width) return sign + body;
  const pad = width - len;
  if (spec.zero && zeroOk) return sign + "0".repeat(pad) + body;
  const eff = spec.align ?? defaultAlign;
  if (eff === "<") return sign + body + spec.fill.repeat(pad);
  if (eff === ">") return spec.fill.repeat(pad) + sign + body;
  const left = Math.floor(pad / 2);
  return spec.fill.repeat(left) + sign + body + spec.fill.repeat(pad - left);
}

function formatSpecScientific(mag, precision) {
  if (precision !== null) {
    return mag.toExponential(precision).replace("e+", "e");
  }
  const raw = mag.toExponential().replace("e+", "e");
  const eIdx = raw.indexOf("e");
  const coeff = raw.slice(0, eIdx).replace(/\.?0+$/, "");
  return (coeff || "0") + raw.slice(eIdx);
}

function formatFloatFixedHalfEven(mag, precision) {
  if (mag === 0) return precision > 0 ? "0." + "0".repeat(precision) : "0";
  const buf = new ArrayBuffer(8);
  const view = new DataView(buf);
  view.setFloat64(0, mag, false);
  const bits = view.getBigUint64(0, false);
  const expBits = Number((bits >> 52n) & 0x7ffn);
  const fracBits = bits & ((1n << 52n) - 1n);
  let mant;
  let exp2;
  if (expBits === 0) {
    mant = fracBits;
    exp2 = -1074;
  } else {
    mant = (1n << 52n) | fracBits;
    exp2 = expBits - 1075;
  }
  const scale = 10n ** BigInt(precision);
  let scaled;
  if (exp2 >= 0) {
    scaled = mant * scale * (1n << BigInt(exp2));
  } else {
    const num = mant * scale;
    const shift = BigInt(-exp2);
    const den = 1n << shift;
    const q = num / den;
    const r = num % den;
    const half = den >> 1n;
    scaled = r > half || (r === half && (q & 1n) === 1n) ? q + 1n : q;
  }
  const digits = scaled.toString(10).padStart(precision + 1, "0");
  if (precision === 0) return digits;
  return digits.slice(0, digits.length - precision) + "." + digits.slice(digits.length - precision);
}

function formatSpecBigInt(value, specText) {
  const spec = parseLayoutSpec(specText);
  const neg = value < 0n;
  const mag = neg ? -value : value;
  let body;
  switch (spec.kind) {
    case "d": body = mag.toString(10); break;
    case "X": body = mag.toString(16).toUpperCase(); break;
    case "x": body = mag.toString(16); break;
    case "b": body = mag.toString(2); break;
    case "o": body = mag.toString(8); break;
    case "e": {
      const f = Number(mag);
      if (Number.isFinite(f)) {
        body = formatSpecScientific(f, spec.precision);
      } else {
        const digits = mag.toString(10);
        const exp = digits.length - 1;
        let coeff;
        if (spec.precision !== null) {
          const p = spec.precision;
          const take = Math.min(p + 1, digits.length);
          let shown = digits.slice(0, take) + "0".repeat(p + 1 - take);
          if (p > 0) shown = shown.slice(0, 1) + "." + shown.slice(1);
          coeff = shown;
        } else {
          const trimmed = digits.replace(/0+$/, "") || "0";
          coeff = trimmed.length > 1 ? trimmed.slice(0, 1) + "." + trimmed.slice(1) : trimmed;
        }
        body = coeff + "e" + exp;
      }
      break;
    }
    default: {
      const digits = mag.toString(10);
      body = spec.precision !== null && spec.precision > 0 ? digits + "." + "0".repeat(spec.precision) : digits;
    }
  }
  return formatSpecFinish(formatSpecSign(neg, spec.plus), body, spec, ">", true);
}

function formatSpecFloat(value, specText) {
  const spec = parseLayoutSpec(specText);
  if (Number.isNaN(value)) return formatSpecFinish("", "NaN", spec, ">", false);
  const neg = Object.is(value, -0) || value < 0;
  const sign = formatSpecSign(neg, spec.plus);
  const mag = Math.abs(value);
  if (!Number.isFinite(mag)) return formatSpecFinish(sign, "∞", spec, ">", false);
  let body;
  if (spec.kind === "e") {
    body = formatSpecScientific(mag, spec.precision);
  } else if (spec.precision !== null) {
    body = formatFloatFixedHalfEven(mag, spec.precision);
  } else {
    body = formatFloat(mag);
  }
  return formatSpecFinish(sign, body, spec, ">", true);
}

function formatSpecText(str, specText) {
  const spec = parseLayoutSpec(specText);
  const body = spec.precision !== null ? Array.from(str).slice(0, spec.precision).join("") : str;
  return formatSpecFinish("", body, spec, "<", false);
}

function f64BitsToNumber(bits) {
  const buf = new ArrayBuffer(8);
  const view = new DataView(buf);
  view.setBigInt64(0, BigInt(bits), true);
  return view.getFloat64(0, true);
}

function exactIntEqualsFloat(intVal, f) {
  if (!Number.isFinite(f)) return false;
  if (f === 0) return intVal === 0n;
  if (!Number.isInteger(f)) return false;
  const buf = new ArrayBuffer(8);
  const view = new DataView(buf);
  view.setFloat64(0, Math.abs(f), false);
  const bits = view.getBigUint64(0, false);
  const expBits = Number((bits >> 52n) & 0x7ffn);
  const fracBits = bits & ((1n << 52n) - 1n);
  const mant = (1n << 52n) | fracBits;
  const exp2 = expBits - 1075;
  let fInt;
  if (exp2 >= 0) {
    fInt = mant << BigInt(exp2);
  } else {
    const shift = BigInt(-exp2);
    if ((mant & ((1n << shift) - 1n)) !== 0n) return false;
    fInt = mant >> shift;
  }
  if (f < 0) fInt = -fInt;
  return intVal === fInt;
}

function f64Ldexp(x, expBig) {
  if (!Number.isFinite(x) || x === 0) return x;
  if (expBig > 4096n) return x > 0 ? Infinity : -Infinity;
  if (expBig < -4096n) return Object.is(x, -0) || x < 0 ? -0 : 0;
  let k = Number(expBig);
  let y = x;
  while (k > 512) { y *= 2 ** 512; k -= 512; }
  while (k < -512) { y *= 2 ** -512; k += 512; }
  return y * (2 ** k);
}

export function buildFaberHost({ onDiagnostic = () => {}, seams = null, external = null, routes = null } = {}) {
  let instanceRef = null;
  let routeTable = null;
  let activeOnDiagnostic = onDiagnostic;
  let activeAnswer = null;
  const getMemory = () => instanceRef?.exports?.memory ?? null;
  const decodedMemCache = new Map();
  let texts = createTextStore(getMemory, decodedMemCache);
  let handles = createHandleTable();
  let displayTokens = { true: "true", false: "false", none: "none", tuple: "tuple" };
  let errActive = 0;
  let errPayload = 0n;
  let catchDepth = 0;

  function raiseHostError(msg) {
    if (catchDepth > 0) {
      errActive = 1;
      errPayload = BigInt(texts.intern(msg));
      return true;
    }
    return false;
  }

  function elemEq(kindCode, av, bv) {
    if (kindCode === 5) return unpackWide(av) === unpackWide(bv);
    if (kindCode === 3) {
      if (av === bv) return true;
      const ah = handles.tryGet(Number(av));
      const bh = handles.tryGet(Number(bv));
      if (ah && bh) return aggregateEq(Number(av), Number(bv)) === 1;
      return false;
    }
    return av === bv;
  }

  function aggregateEq(aH, bH) {
    if (aH === bH) return 1;
    const a = handles.tryGet(aH);
    const b = handles.tryGet(bH);
    if (!a && b?.kind === "option") return b.present ? 0 : 1;
    if (!b && a?.kind === "option") return a.present ? 0 : 1;
    if (a?.kind === "option" && b?.kind === "option") {
      if (!a.present && !b.present) return 1;
      if (a.present !== b.present) return 0;
      return elemEq(a.elemKind, a.value, b.value) ? 1 : 0;
    }
    if (a?.kind === "inf" && b?.kind === "inf") return a.value === b.value ? 1 : 0;
    if (a?.kind === "range" && b?.kind === "range") {
      return a.start === b.start && a.end === b.end && a.step === b.step && a.inclusive === b.inclusive ? 1 : 0;
    }
    if (a?.kind === "regex" && b?.kind === "regex") return a.pattern === b.pattern ? 1 : 0;
    if (a?.kind === "match" && b?.kind === "match") return matchEqual(a, b) ? 1 : 0;
    if (a?.kind === "array" && b?.kind === "array") {
      if (a.items.length !== b.items.length) return 0;
      for (let i = 0; i < a.items.length; i += 1) {
        if (!elemEq(a.elemKind, a.items[i], b.items[i])) return 0;
      }
      return 1;
    }
    if (a?.kind === "map" && b?.kind === "map") {
      if (a.entries.size !== b.entries.size) return 0;
      for (const [k, v] of a.entries.entries()) {
        if (!b.entries.has(k)) return 0;
        if (!elemEq(a.valKind, v, b.entries.get(k))) return 0;
      }
      return 1;
    }
    if (a?.kind === "set" && b?.kind === "set") {
      if (a.items.size !== b.items.size) return 0;
      for (const item of a.items) {
        if (!b.items.has(item)) return 0;
      }
      return 1;
    }
    if (!a || !b || a.kind !== "struct" || b.kind !== "struct") return 0;
    if (a.genusId !== b.genusId || a.fields.length !== b.fields.length) return 0;
    for (let i = 0; i < a.fields.length; i += 1) {
      const fk = a.fieldKinds ? a.fieldKinds[i] : "h";
      if (fk === "w") {
        if (unpackWide(a.fields[i]) !== unpackWide(b.fields[i])) return 0;
      } else if (fk === "h") {
        if (a.fields[i] !== b.fields[i]) {
          const af = handles.tryGet(Number(a.fields[i]));
          const bf = handles.tryGet(Number(b.fields[i]));
          if (!af || !bf || aggregateEq(Number(a.fields[i]), Number(b.fields[i])) !== 1) return 0;
        }
      } else if (a.fields[i] !== b.fields[i]) {
        return 0;
      }
    }
    return 1;
  }

  function answer(route, payload = "") {
    const fn = instanceRef?.exports?.__faber_answer;
    if (typeof fn !== "function") {
      throw new Error(`wasm module exports no __faber_answer handler for route: ${route}`);
    }
    const rH = texts.intern(String(route));
    const pH = texts.intern(String(payload));
    const resH = fn(rH, pH);
    return resH < 0 ? undefined : texts.read(resH);
  }

  function decodeRouteOpener(kind, bits) {
    switch (kind) {
      case 0:
        return undefined;
      case 1:
        return Number(bits);
      case 2: {
        const buf = new ArrayBuffer(8);
        new DataView(buf).setBigInt64(0, BigInt(bits), true);
        return new DataView(buf).getFloat64(0, true);
      }
      case 3:
        return Number(bits) !== 0;
      case 4:
        return texts.read(Number(bits));
      case 5: {
        const arr = handles.get(Number(bits));
        return arr.items.map((x) => texts.read(Number(x)));
      }
      case 6: {
        const arr = handles.get(Number(bits));
        return arr.items.map((x) => Number(x));
      }
      case 7:
      case 8:
        return handles.get(Number(bits));
      case 9: {
        const arr = handles.get(Number(bits));
        return arr.items.map((x) => Number(x));
      }
      default:
        return undefined;
    }
  }

  function dispatchHostRoute(routeH, openerKind, openerBits) {
    const route = texts.read(routeH);
    const opener = decodeRouteOpener(openerKind, openerBits);
    if (route === "runtime:echo") return opener;
    const handler = routeTable && Object.prototype.hasOwnProperty.call(routeTable, route)
      ? routeTable[route]
      : null;
    if (typeof handler !== "function") {
      throw new Error(`host route not implemented: ${route}`);
    }
    return handler(opener, activeAnswer ?? answer);
  }

  function emitLine(line) {
    activeOnDiagnostic(String(line));
  }

  // Keep common widened intermediates inline. Odd i64 values are handles,
  // even ones carry a signed 63-bit integer. No Number conversion of payloads.
  function packWide(value, width) {
    const v = BigInt.asIntN(width, value);
    if (BigInt.asIntN(63, v) === v) return v << 1n;
    return (BigInt(handles.alloc({ kind: "wide", value: v })) << 1n) | 1n;
  }

  function unpackWide(bits) {
    return bits & 1n ? handles.get(Number(bits >> 1n)).value : bits >> 1n;
  }

  const rtV1 = {
    // --- Diagnostics, printing, assertions, traps ---
    __faber_rt_v1_set_display_tokens(tTrue, tFalse, tNone, tTuple) {
      displayTokens.true = texts.read(tTrue);
      displayTokens.false = texts.read(tFalse);
      displayTokens.none = texts.read(tNone);
      displayTokens.tuple = texts.read(tTuple);
    },
    __faber_rt_v1_diagnostic_nota_i1(v) {
      emitLine(v ? displayTokens.true : displayTokens.false);
    },
    __faber_rt_v1_diagnostic_nota_i64(v) {
      emitLine(v.toString());
    },
    __faber_rt_v1_diagnostic_nota_f64(v) {
      emitLine(formatFloat(v));
    },
    __faber_rt_v1_diagnostic_nota_ptr(h) {
      emitLine(texts.read(h));
    },
    __faber_rt_v1_print_i64(v) {
      emitLine(v.toString());
    },
    __faber_rt_v1_print_f64(v) {
      emitLine(formatFloat(v));
    },
    __faber_rt_v1_print_bool(v) {
      emitLine(v ? displayTokens.true : displayTokens.false);
    },
    __faber_rt_v1_print_text(h) {
      emitLine(texts.read(h));
    },
    __faber_rt_v1_assert(cond) {
      if (!cond) throw new Error("faber assertion failed");
    },
    __faber_rt_v1_assert_message(cond, msgH) {
      if (!cond) throw new Error(`faber assertion failed: ${texts.read(msgH)}`);
    },
    __faber_rt_v1_trap(msgH, kind) {
      throw new Error(`faber trap(${kind}): ${texts.read(msgH)}`);
    },
    __faber_rt_v1_err_enter() {
      catchDepth += 1;
    },
    __faber_rt_v1_err_leave() {
      if (catchDepth > 0) catchDepth -= 1;
    },
    __faber_rt_v1_err_throw(payload) {
      if (catchDepth > 0) {
        errActive = 1;
        errPayload = BigInt(payload);
        return;
      }
      throw new Error(`uncaught faber error: ${payload}`);
    },
    __faber_rt_v1_err_is_set() {
      return errActive;
    },
    __faber_rt_v1_err_take() {
      const p = errPayload;
      errActive = 0;
      errPayload = 0n;
      return p;
    },
    __faber_rt_v1_aggregate_eq(aH, bH) {
      return aggregateEq(aH, bH);
    },
    __faber_rt_v1_closure_new(tableIdx, envHandle) {
      return handles.alloc({ kind: "closure", tableIdx, env: envHandle });
    },
    __faber_rt_v1_closure_fn(h) {
      return handles.get(h).tableIdx;
    },
    __faber_rt_v1_closure_env(h) {
      return handles.get(h).env;
    },

    // --- Text literal & full string operations (GAP-HOST-1) ---
    __faber_rt_v1_text_from_mem(ptr, len) {
      return texts.internMem(ptr, len);
    },
    __faber_rt_v1_text_from_i64(v) {
      return texts.intern(v.toString());
    },
    __faber_rt_v1_text_from_f64(v) {
      return texts.intern(formatFloat(v));
    },
    __faber_rt_v1_text_from_bool(v) {
      return texts.intern(v ? displayTokens.true : displayTokens.false);
    },
    __faber_rt_v1_text_concat(a, b) {
      return texts.intern(texts.read(a) + texts.read(b));
    },
    __faber_rt_v1_text_eq(a, b) {
      return texts.read(a) === texts.read(b) ? 1 : 0;
    },
    __faber_rt_v1_text_cmp(a, b) {
      const sa = texts.read(a);
      const sb = texts.read(b);
      return sa < sb ? -1 : sa > sb ? 1 : 0;
    },
    __faber_rt_v1_word_text(v, width) {
      if (width === 8) return texts.intern("0x" + v.toString(16).padStart(2, "0"));
      return texts.intern(BigInt.asUintN(64, v).toString());
    },
    __faber_rt_v1_checked_unsigned(v, width) {
      if (BigInt.asUintN(width, v) === v) return v;
      if (raiseHostError("integer out of range")) return 0n;
      throw new RangeError("integer out of range");
    },
    __faber_rt_v1_text_bytes(h) {
      const items = Array.from(UTF8_ENCODER.encode(texts.read(h)), BigInt);
      return handles.alloc({ kind: "array", elemKind: 1, items });
    },
    __faber_rt_v1_bytes_text(h) {
      const bytes = Uint8Array.from(handles.get(h).items, Number);
      try {
        return texts.intern(BYTE_DECODER.decode(bytes));
      } catch (error) {
        if (raiseHostError("invalid UTF-8")) return 0;
        throw error;
      }
    },
    __faber_rt_v1_array_lookup(h, idx) {
      const { items, elemKind } = handles.get(h);
      const present = idx >= 0n && idx < items.length;
      return handles.alloc({ kind: "option", elemKind, present, value: present ? items[Number(idx)] : 0n });
    },
    __faber_rt_v1_array_extend(h, other) {
      const dst = handles.get(h).items;
      const src = handles.get(other).items;
      const n = src.length;
      for (let i = 0; i < n; ++i) dst.push(src[i]);
    },
    __faber_rt_v1_text_length(h) {
      const s = texts.read(h);
      return BigInt(SURROGATE_RE.test(s) ? [...s].length : s.length);
    },
    __faber_rt_v1_text_is_empty(h) {
      return texts.read(h).length === 0 ? 1 : 0;
    },
    __faber_rt_v1_text_uppercase(h) {
      return texts.intern(texts.read(h).toUpperCase());
    },
    __faber_rt_v1_text_lowercase(h) {
      return texts.intern(texts.read(h).toLowerCase());
    },
    __faber_rt_v1_text_trim(h) {
      return texts.intern(texts.read(h).trim());
    },
    __faber_rt_v1_text_contains(h, needle) {
      return texts.read(h).includes(texts.read(needle)) ? 1 : 0;
    },
    __faber_rt_v1_text_starts_with(h, prefix) {
      return texts.read(h).startsWith(texts.read(prefix)) ? 1 : 0;
    },
    __faber_rt_v1_text_ends_with(h, suffix) {
      return texts.read(h).endsWith(texts.read(suffix)) ? 1 : 0;
    },
    __faber_rt_v1_text_replace(h, fromH, toH) {
      return texts.intern(texts.read(h).split(texts.read(fromH)).join(texts.read(toH)));
    },
    __faber_rt_v1_text_slice(h, start, end) {
      const str = texts.read(h);
      const s = Number(start);
      const e = Number(end);
      if (!SURROGATE_RE.test(str)) {
        if (s < 0 || e < s || e > str.length) {
          if (raiseHostError("string slice out of bounds")) return 0;
          throw new Error(`string slice out of bounds: ${s}..${e} (len ${str.length})`);
        }
        return texts.intern(str.slice(s, e));
      }
      const chars = [...str];
      if (s < 0 || e < s || e > chars.length) {
        if (raiseHostError("string slice out of bounds")) return 0;
        throw new Error(`string slice out of bounds: ${s}..${e} (len ${chars.length})`);
      }
      return texts.intern(chars.slice(s, e).join(""));
    },
    __faber_rt_v1_text_split(h, sepH) {
      const parts = texts.read(h).split(texts.read(sepH)).map((p) => BigInt(texts.intern(p)));
      return handles.alloc({ kind: "array", elemKind: 4, items: parts });
    },
    __faber_rt_v1_text_find(h, needleH, offset) {
      const pos = textFindScalar(texts.read(h), texts.read(needleH), offset);
      return handles.alloc({ kind: "option", elemKind: 1, present: pos >= 0n, value: pos >= 0n ? pos : 0n });
    },
    __faber_rt_v1_text_get(h, idx) {
      const ch = textCharAtScalar(texts.read(h), idx);
      return handles.alloc({ kind: "option", elemKind: 4, present: ch !== null, value: ch !== null ? BigInt(texts.intern(ch)) : 0n });
    },
    __faber_rt_v1_text_at(h, idx) {
      const ch = textCharAtScalar(texts.read(h), idx);
      if (ch !== null) return texts.intern(ch);
      if (raiseHostError("string index out of bounds")) return 0;
      throw new Error(`string index out of bounds: ${idx}`);
    },
    __faber_rt_v1_text_escape(h) {
      return texts.intern(texts.read(h).replace(REGEX_META_RE, "\\$&"));
    },
    __faber_rt_v1_text_chars(h) {
      const str = texts.read(h);
      const items = [];
      for (const ch of str) items.push(BigInt(texts.intern(ch)));
      return handles.alloc({ kind: "array", elemKind: 4, items });
    },
    __faber_rt_v1_text_char_class(h, kind) {
      return textCharClass(texts.read(h), kind);
    },
    __faber_rt_v1_text_parse_integer(h) {
      const s = texts.read(h).trim();
      if (!/^[+-]?\d+$/.test(s)) {
        if (raiseHostError(`invalid integer: ${s}`)) return 0n;
        throw new Error(`invalid integer: ${s}`);
      }
      return BigInt(s);
    },
    __faber_rt_v1_text_parse_float(h) {
      const s = texts.read(h);
      if (/^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)$/i.test(s)) {
        const lower = s.toLowerCase();
        if (lower === "inf" || lower === "+inf" || lower === "infinity" || lower === "+infinity") return Infinity;
        if (lower === "-inf" || lower === "-infinity") return -Infinity;
        if (lower === "nan" || lower === "+nan" || lower === "-nan") return NaN;
        return Number(s);
      }
      if (raiseHostError(`invalid float: ${s}`)) return 0.0;
      throw new Error(`invalid float: ${s}`);
    },

    // --- Formatting ---
    __faber_rt_v1_format_i64(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString()]));
    },
    __faber_rt_v1_format_i64_i64(tpl, a, b) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString(), b.toString()]));
    },
    __faber_rt_v1_format_f64(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [formatFloat(a)]));
    },
    __faber_rt_v1_format_text(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [texts.read(a)]));
    },
    __faber_rt_v1_format_1_ptr_to_ptr(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [texts.read(a)]));
    },
    __faber_rt_v1_format_text_text(tpl, a, b) {
      return texts.intern(formatTemplate(texts.read(tpl), [texts.read(a), texts.read(b)]));
    },
    __faber_rt_v1_format_text_text_text(tpl, a, b, c) {
      return texts.intern(formatTemplate(texts.read(tpl), [texts.read(a), texts.read(b), texts.read(c)]));
    },

    // --- Options ---
    __faber_rt_v1_option_none(elemKind) {
      return handles.alloc({ kind: "option", elemKind, present: false, value: 0n });
    },
    __faber_rt_v1_option_some(val, elemKind) {
      return handles.alloc({ kind: "option", elemKind, present: true, value: val });
    },
    __faber_rt_v1_option_some_f64(val, elemKind) {
      return handles.alloc({ kind: "option", elemKind, present: true, value: val });
    },
    __faber_rt_v1_option_is_present(h) {
      return h !== 0 && handles.get(h).present ? 1 : 0;
    },
    __faber_rt_v1_option_get(h) {
      const opt = handles.get(h);
      if (!opt.present) throw new Error("faber unwrap of none option");
      return opt.value;
    },
    __faber_rt_v1_option_get_f64(h) {
      const opt = handles.get(h);
      if (!opt.present) throw new Error("faber unwrap of none option");
      return Number(opt.value);
    },
    __faber_rt_v1_option_get_or(h, fallback) {
      const opt = handles.get(h);
      return opt.present ? opt.value : fallback;
    },
    __faber_rt_v1_option_get_or_f64(h, fallback) {
      const opt = handles.get(h);
      return opt.present ? Number(opt.value) : fallback;
    },

    // --- Lists / Arrays (GAP-HOST-1 complete suite) ---
    __faber_rt_v1_array_new(elemKind) {
      return handles.alloc({ kind: "array", elemKind, items: [] });
    },
    __faber_rt_v1_array_push(h, val) {
      const arr = handles.get(h);
      arr.items.push(val);
      return h;
    },
    __faber_rt_v1_array_push_f64(h, val) {
      const arr = handles.get(h);
      arr.items.push(val);
      return h;
    },
    __faber_rt_v1_array_length(h) {
      return BigInt(handles.get(h).items.length);
    },
    __faber_rt_v1_array_is_empty(h) {
      return handles.get(h).items.length === 0 ? 1 : 0;
    },
    __faber_rt_v1_array_get(h, idx) {
      const arr = handles.get(h);
      const i = Number(idx);
      if (i < 0 || i >= arr.items.length) throw new Error(`array index out of bounds: ${i}`);
      return arr.items[i];
    },
    __faber_rt_v1_array_get_f64(h, idx) {
      const arr = handles.get(h);
      const i = Number(idx);
      if (i < 0 || i >= arr.items.length) throw new Error(`array index out of bounds: ${i}`);
      return arr.items[i];
    },
    __faber_rt_v1_array_set(h, idx, val) {
      const arr = handles.get(h);
      const i = Number(idx);
      if (i < 0 || i >= arr.items.length) throw new Error(`array index out of bounds: ${i}`);
      arr.items[i] = val;
    },
    __faber_rt_v1_array_set_f64(h, idx, val) {
      const arr = handles.get(h);
      const i = Number(idx);
      if (i < 0 || i >= arr.items.length) throw new Error(`array index out of bounds: ${i}`);
      arr.items[i] = val;
    },
    __faber_rt_v1_array_contains(h, val) {
      return handles.get(h).items.includes(val) ? 1 : 0;
    },
    __faber_rt_v1_array_contains_f64(h, val) {
      return handles.get(h).items.some((x) => x === val) ? 1 : 0;
    },
    __faber_rt_v1_array_reverse(h) {
      const arr = handles.get(h);
      arr.items.reverse();
      return h;
    },
    __faber_rt_v1_array_sort(h) {
      const arr = handles.get(h);
      arr.items.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      return h;
    },
    __faber_rt_v1_array_sort_by_keys(arrH, keysH, desc, keyKind, inPlace) {
      const arr = handles.get(arrH);
      const keys = handles.get(keysH);
      if (keys.items.length !== arr.items.length) {
        throw new Error(`array_sort_by_keys length mismatch: ${arr.items.length} vs ${keys.items.length}`);
      }
      const n = arr.items.length;
      const isDesc = desc !== 0;
      const order = new Array(n);
      for (let i = 0; i < n; i++) order[i] = i;
      const kitems = keys.items;
      const f64View = keyKind === 1 ? new DataView(new ArrayBuffer(8)) : null;
      const f64Key = (x) => {
        f64View.setFloat64(0, x, true);
        const bits = f64View.getBigInt64(0, true);
        return bits < 0n ? (bits ^ 0x7fffffffffffffffn) : bits;
      };
      const cmpCodePoints = (a, b) => {
        if (a === b) return 0;
        let ia = 0;
        let ib = 0;
        while (ia < a.length && ib < b.length) {
          const ca = a.codePointAt(ia);
          const cb = b.codePointAt(ib);
          if (ca !== cb) return ca < cb ? -1 : 1;
          ia += ca > 0xffff ? 2 : 1;
          ib += cb > 0xffff ? 2 : 1;
        }
        return a.length - b.length;
      };
      const cmpKey = (i, j) => {
        const a = kitems[i];
        const b = kitems[j];
        let c = 0;
        if (keyKind === 1) {
          const ka = f64Key(a);
          const kb = f64Key(b);
          c = ka < kb ? -1 : ka > kb ? 1 : 0;
        } else if (keyKind === 2) {
          c = cmpCodePoints(texts.read(Number(a)), texts.read(Number(b)));
        } else if (keyKind === 3) {
          const wa = unpackWide(a);
          const wb = unpackWide(b);
          c = wa < wb ? -1 : wa > wb ? 1 : 0;
        } else {
          c = a < b ? -1 : a > b ? 1 : 0;
        }
        if (c !== 0) return isDesc ? -c : c;
        return i - j;
      };
      order.sort(cmpKey);
      const sorted = new Array(n);
      for (let i = 0; i < n; i++) sorted[i] = arr.items[order[i]];
      if (inPlace !== 0) {
        arr.items = sorted;
        return arrH;
      }
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: sorted });
    },
    __faber_rt_v1_array_sum_i64(h) {
      return handles.get(h).items.reduce((a, b) => a + b, 0n);
    },
    __faber_rt_v1_array_sum_f64(h) {
      let s = 0.0;
      for (const x of handles.get(h).items) s += Number(x);
      return s;
    },
    __faber_rt_v1_array_join(h, sepH) {
      const arr = handles.get(h);
      const sep = texts.read(sepH);
      return texts.intern(arr.items.map((x) => texts.read(Number(x))).join(sep));
    },
    __faber_rt_v1_array_added(h, val) {
      const arr = handles.get(h);
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [...arr.items, val] });
    },
    __faber_rt_v1_array_added_f64(h, val) {
      const arr = handles.get(h);
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [...arr.items, val] });
    },
    __faber_rt_v1_array_at(h, idx) {
      const arr = handles.get(h);
      if (idx < 0n || idx >= BigInt(arr.items.length)) {
        if (raiseHostError("array index out of bounds")) return 0n;
        throw new Error(`array index out of bounds: ${idx}`);
      }
      return arr.items[Number(idx)];
    },
    __faber_rt_v1_array_at_f64(h, idx) {
      const arr = handles.get(h);
      if (idx < 0n || idx >= BigInt(arr.items.length)) {
        if (raiseHostError("array index out of bounds")) return 0.0;
        throw new Error(`array index out of bounds: ${idx}`);
      }
      return Number(arr.items[Number(idx)]);
    },
    __faber_rt_v1_array_insert(h, idx, val) {
      const arr = handles.get(h);
      if (idx < 0n || idx > BigInt(arr.items.length)) {
        if (raiseHostError("array index out of bounds")) return;
        throw new Error(`array insert out of bounds: ${idx}`);
      }
      arr.items.splice(Number(idx), 0, val);
    },
    __faber_rt_v1_array_insert_f64(h, idx, val) {
      const arr = handles.get(h);
      if (idx < 0n || idx > BigInt(arr.items.length)) {
        if (raiseHostError("array index out of bounds")) return;
        throw new Error(`array insert out of bounds: ${idx}`);
      }
      arr.items.splice(Number(idx), 0, val);
    },
    __faber_rt_v1_array_swap(h, i, j) {
      const arr = handles.get(h);
      const len = BigInt(arr.items.length);
      if (i < 0n || i >= len || j < 0n || j >= len) {
        if (raiseHostError("array index out of bounds")) return;
        throw new Error(`array swap out of bounds: ${i}, ${j}`);
      }
      const ni = Number(i);
      const nj = Number(j);
      const tmp = arr.items[ni];
      arr.items[ni] = arr.items[nj];
      arr.items[nj] = tmp;
    },
    __faber_rt_v1_array_remove_first(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) {
        return handles.alloc({ kind: "option", elemKind: arr.elemKind, present: false, value: 0n });
      }
      return handles.alloc({ kind: "option", elemKind: arr.elemKind, present: true, value: arr.items.shift() });
    },
    __faber_rt_v1_array_remove_last(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) {
        return handles.alloc({ kind: "option", elemKind: arr.elemKind, present: false, value: 0n });
      }
      return handles.alloc({ kind: "option", elemKind: arr.elemKind, present: true, value: arr.items.pop() });
    },
    __faber_rt_v1_array_drop(h, n) {
      const arr = handles.get(h);
      if (n < 0n || n > BigInt(arr.items.length)) {
        if (raiseHostError("list drop out of bounds")) {
          return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [] });
        }
        throw new Error(`list drop out of bounds: ${n} (len ${arr.items.length})`);
      }
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: arr.items.slice(Number(n)) });
    },
    __faber_rt_v1_array_take(h, n) {
      const arr = handles.get(h);
      if (n < 0n || n > BigInt(arr.items.length)) {
        if (raiseHostError("list take out of bounds")) {
          return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [] });
        }
        throw new Error(`list take out of bounds: ${n} (len ${arr.items.length})`);
      }
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: arr.items.slice(0, Number(n)) });
    },
    __faber_rt_v1_array_take_last(h, n) {
      const arr = handles.get(h);
      if (n < 0n || n > BigInt(arr.items.length)) {
        if (raiseHostError("list take_last out of bounds")) {
          return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [] });
        }
        throw new Error(`list take_last out of bounds: ${n} (len ${arr.items.length})`);
      }
      return handles.alloc({
        kind: "array",
        elemKind: arr.elemKind,
        items: arr.items.slice(arr.items.length - Number(n)),
      });
    },
    __faber_rt_v1_array_arg_extremum(h, isMax) {
      const arr = handles.get(h);
      if (arr.items.length === 0) {
        return handles.alloc({ kind: "option", elemKind: 1, present: false, value: 0n });
      }
      let bestIdx = 0;
      let bestVal = arr.items[0];
      for (let i = 1; i < arr.items.length; i += 1) {
        if (arr.elemKind === 2) {
          const v = Number(arr.items[i]);
          const bv = Number(bestVal);
          if (Number.isNaN(v)) continue;
          if (Number.isNaN(bv) || (isMax ? v > bv : v < bv)) {
            bestIdx = i;
            bestVal = v;
          }
        } else if (arr.elemKind === 4) {
          const v = texts.read(Number(arr.items[i]));
          const bv = texts.read(Number(bestVal));
          if (isMax ? v > bv : v < bv) {
            bestIdx = i;
            bestVal = arr.items[i];
          }
        } else {
          const v = arr.items[i];
          if (isMax ? v > bestVal : v < bestVal) {
            bestIdx = i;
            bestVal = v;
          }
        }
      }
      return handles.alloc({ kind: "option", elemKind: 1, present: true, value: BigInt(bestIdx) });
    },
    __faber_rt_v1_array_bisect(h, target, upper) {
      const arr = handles.get(h);
      let lo = 0;
      let hi = arr.items.length;
      const t = arr.elemKind === 4 ? texts.read(Number(target)) : target;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        const m = arr.elemKind === 4 ? texts.read(Number(arr.items[mid])) : arr.items[mid];
        const c = m < t ? -1 : m > t ? 1 : 0;
        if (upper ? c <= 0 : c < 0) lo = mid + 1;
        else hi = mid;
      }
      return BigInt(lo);
    },
    __faber_rt_v1_array_bisect_f64(h, target, upper) {
      const arr = handles.get(h);
      let lo = 0;
      let hi = arr.items.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        const c = cmpFloatTotal(Number(arr.items[mid]), target);
        if (upper ? c <= 0 : c < 0) lo = mid + 1;
        else hi = mid;
      }
      return BigInt(lo);
    },
    __faber_rt_v1_array_argsort(h, desc) {
      const arr = handles.get(h);
      const indices = Array.from({ length: arr.items.length }, (_, i) => i);
      indices.sort((ia, ib) => {
        let c = 0;
        if (arr.elemKind === 2) {
          c = cmpFloatTotal(Number(arr.items[ia]), Number(arr.items[ib]));
        } else if (arr.elemKind === 4) {
          const sa = texts.read(Number(arr.items[ia]));
          const sb = texts.read(Number(arr.items[ib]));
          c = sa < sb ? -1 : sa > sb ? 1 : 0;
        } else {
          const a = arr.items[ia];
          const b = arr.items[ib];
          c = a < b ? -1 : a > b ? 1 : 0;
        }
        return desc ? -c : c;
      });
      return handles.alloc({ kind: "array", elemKind: 1, items: indices.map(BigInt) });
    },
    __faber_rt_v1_array_maximum_i64(h, val) {
      const arr = handles.get(h);
      return handles.alloc({
        kind: "array",
        elemKind: arr.elemKind,
        items: arr.items.map((x) => (x >= val ? x : val)),
      });
    },
    __faber_rt_v1_array_minimum_i64(h, val) {
      const arr = handles.get(h);
      return handles.alloc({
        kind: "array",
        elemKind: arr.elemKind,
        items: arr.items.map((x) => (x <= val ? x : val)),
      });
    },
    __faber_rt_v1_array_maximum_f64(h, val) {
      const arr = handles.get(h);
      return handles.alloc({
        kind: "array",
        elemKind: arr.elemKind,
        items: arr.items.map((raw) => {
          const x = Number(raw);
          return Number.isNaN(x) || Number.isNaN(val) ? NaN : x >= val ? x : val;
        }),
      });
    },
    __faber_rt_v1_array_minimum_f64(h, val) {
      const arr = handles.get(h);
      return handles.alloc({
        kind: "array",
        elemKind: arr.elemKind,
        items: arr.items.map((raw) => {
          const x = Number(raw);
          return Number.isNaN(x) || Number.isNaN(val) ? NaN : x <= val ? x : val;
        }),
      });
    },
    __faber_rt_v1_array_first(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) throw new Error("array_first on empty list");
      return arr.items[0];
    },
    __faber_rt_v1_array_first_f64(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) throw new Error("array_first on empty list");
      return arr.items[0];
    },
    __faber_rt_v1_array_last(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) throw new Error("array_last on empty list");
      return arr.items[arr.items.length - 1];
    },
    __faber_rt_v1_array_last_f64(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) throw new Error("array_last on empty list");
      return arr.items[arr.items.length - 1];
    },
    __faber_rt_v1_array_slice(h, start, end) {
      const arr = handles.get(h);
      const s = Number(start);
      const e = Number(end);
      if (s < 0 || e < s || e > arr.items.length) {
        if (raiseHostError("list slice out of bounds")) return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [] });
        throw new Error(`list slice out of bounds: ${s}..${e} (len ${arr.items.length})`);
      }
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: arr.items.slice(s, e) });
    },

    // --- Maps & Sets (GAP-HOST-1) ---
    __faber_rt_v1_map_new(keyKind, valKind) {
      return handles.alloc({ kind: "map", keyKind, valKind, entries: new Map() });
    },
    __faber_rt_v1_map_set(h, k, v) {
      handles.get(h).entries.set(k, v);
      return h;
    },
    // ABI spelling; same as map_set (emit/host keep both).
    __faber_rt_v1_map_put(h, k, v) {
      handles.get(h).entries.set(k, v);
      return h;
    },
    __faber_rt_v1_map_put_f64(h, k, v) {
      handles.get(h).entries.set(k, v);
      return h;
    },
    __faber_rt_v1_map_get(h, k) {
      const m = handles.get(h).entries;
      if (!m.has(k)) {
        if (raiseHostError("map key not found")) return 0n;
        throw new Error("map key not found");
      }
      return m.get(k);
    },
    __faber_rt_v1_map_get_f64(h, k) {
      const m = handles.get(h).entries;
      if (!m.has(k)) {
        if (raiseHostError("map key not found")) return 0.0;
        throw new Error("map key not found");
      }
      return Number(m.get(k));
    },
    __faber_rt_v1_map_keys(h) {
      const m = handles.get(h);
      return handles.alloc({ kind: "array", elemKind: m.keyKind, items: Array.from(m.entries.keys()) });
    },
    __faber_rt_v1_map_values(h) {
      const m = handles.get(h);
      return handles.alloc({ kind: "array", elemKind: m.valKind, items: Array.from(m.entries.values()) });
    },
    __faber_rt_v1_map_contains(h, k) {
      return handles.get(h).entries.has(k) ? 1 : 0;
    },
    __faber_rt_v1_map_length(h) {
      return BigInt(handles.get(h).entries.size);
    },
    __faber_rt_v1_map_is_empty(h) {
      return handles.get(h).entries.size === 0 ? 1 : 0;
    },
    __faber_rt_v1_map_delete(h, k) {
      return handles.get(h).entries.delete(k) ? 1 : 0;
    },
    __faber_rt_v1_set_new(elemKind) {
      return handles.alloc({ kind: "set", elemKind, items: new Set() });
    },
    __faber_rt_v1_set_from_array(arrH) {
      const arr = handles.get(arrH);
      return handles.alloc({ kind: "set", elemKind: arr.elemKind, items: new Set(arr.items) });
    },
    __faber_rt_v1_set_add(h, val) {
      handles.get(h).items.add(val);
      return h;
    },
    __faber_rt_v1_set_contains(h, val) {
      return handles.get(h).items.has(val) ? 1 : 0;
    },
    __faber_rt_v1_set_delete(h, val) {
      return handles.get(h).items.delete(val) ? 1 : 0;
    },
    __faber_rt_v1_set_length(h) {
      return BigInt(handles.get(h).items.size);
    },
    __faber_rt_v1_set_is_empty(h) {
      return handles.get(h).items.size === 0 ? 1 : 0;
    },
    __faber_rt_v1_array_from_set(h) {
      const s = handles.get(h);
      return handles.alloc({ kind: "array", elemKind: s.elemKind, items: Array.from(s.items) });
    },
    __faber_rt_v1_set_union(aH, bH) {
      const a = handles.get(aH);
      const b = handles.get(bH);
      const items = new Set(a.items);
      for (const x of b.items) items.add(x);
      return handles.alloc({ kind: "set", elemKind: a.elemKind, items });
    },
    __faber_rt_v1_set_intersection(aH, bH) {
      const a = handles.get(aH);
      const b = handles.get(bH);
      const items = new Set();
      for (const x of a.items) if (b.items.has(x)) items.add(x);
      return handles.alloc({ kind: "set", elemKind: a.elemKind, items });
    },
    __faber_rt_v1_set_difference(aH, bH) {
      const a = handles.get(aH);
      const b = handles.get(bH);
      const items = new Set();
      for (const x of a.items) if (!b.items.has(x)) items.add(x);
      return handles.alloc({ kind: "set", elemKind: a.elemKind, items });
    },
    __faber_rt_v1_set_symmetric_difference(aH, bH) {
      const a = handles.get(aH);
      const b = handles.get(bH);
      const items = new Set();
      for (const x of a.items) if (!b.items.has(x)) items.add(x);
      for (const x of b.items) if (!a.items.has(x)) items.add(x);
      return handles.alloc({ kind: "set", elemKind: a.elemKind, items });
    },
    __faber_rt_v1_set_is_subset(aH, bH) {
      const a = handles.get(aH).items;
      const b = handles.get(bH).items;
      for (const x of a) if (!b.has(x)) return 0;
      return 1;
    },
    __faber_rt_v1_set_is_superset(aH, bH) {
      const a = handles.get(aH).items;
      const b = handles.get(bH).items;
      for (const x of b) if (!a.has(x)) return 0;
      return 1;
    },
    __faber_rt_v1_interval_new(start, end, step, inclusive, hasStep) {
      const s = BigInt(start);
      const e = BigInt(end);
      let stride = 1n;
      if (hasStep) {
        stride = BigInt(step);
        if (stride <= 0n) {
          if (raiseHostError("range step must be positive")) return 0;
          throw new Error("range step must be positive");
        }
      } else if (s > e) {
        if (raiseHostError("interval bounds must be monotonic (start ≼ end)")) return 0;
        throw new Error("interval bounds must be monotonic (start ≼ end)");
      }
      return handles.alloc({ kind: "range", start: s, end: e, step: stride, inclusive: inclusive !== 0 });
    },
    __faber_rt_v1_interval_contains(h, val) {
      const r = handles.get(h);
      const v = BigInt(val);
      const inBounds = r.start <= r.end
        ? v >= r.start && (r.inclusive ? v <= r.end : v < r.end)
        : v <= r.start && (r.inclusive ? v >= r.end : v > r.end);
      if (!inBounds) return 0;
      return (v - r.start) % r.step === 0n ? 1 : 0;
    },
    __faber_rt_v1_interval_start(h) {
      return handles.get(h).start;
    },
    __faber_rt_v1_interval_end(h) {
      return handles.get(h).end;
    },
    __faber_rt_v1_interval_step(h) {
      return handles.get(h).step;
    },
    __faber_rt_v1_interval_inclusive(h) {
      return handles.get(h).inclusive ? 1 : 0;
    },
    __faber_rt_v1_f64_slice_write(arrH, offset) {
      const mem = getMemory();
      if (!mem) throw new Error("wasm module does not export linear memory");
      const arr = handles.get(arrH);
      const view = new Float64Array(mem.buffer, offset >>> 0, arr.items.length);
      for (let i = 0; i < arr.items.length; i++) view[i] = Number(arr.items[i]);
      return arr.items.length;
    },

    // --- Arbitrary-precision integers (inf) ---
    __faber_rt_v1_wide_parse(h, width) {
      return packWide(BigInt(texts.read(h)), width);
    },
    __faber_rt_v1_wide_int(v) {
      return packWide(v, 64);
    },
    __faber_rt_v1_wide_text(bits) {
      return texts.intern(unpackWide(bits).toString());
    },
    __faber_rt_v1_wide_narrow(bits, width) {
      const v = unpackWide(bits);
      if (BigInt.asIntN(width, v) !== v) {
        if (raiseHostError("integer out of range")) return 0n;
        throw new RangeError("integer out of range");
      }
      return width > 64 ? bits : v;
    },
    __faber_rt_v1_wide_op(lhs, rhs, op, width) {
      const a = unpackWide(lhs);
      const b = unpackWide(rhs);
      // Same operation numbers as the corresponding Wasm i64 instructions.
      switch (op) {
        case 0x50: return a < b ? -1n : a > b ? 1n : 0n;
        case 0x51: {
          const diff = a >= b ? a - b : b - a;
          const absA = a < 0n ? -a : a;
          const absB = b < 0n ? -b : b;
          const larger = absA >= absB ? absA : absB;
          return diff * 1000000000n <= larger ? 1n : 0n;
        }
        case 0x7c: return packWide(a + b, width);
        case 0x7d: return packWide(a - b, width);
        case 0x7e: return packWide(a * b, width);
        case 0x7f:
        case 0x81: {
          const r = a % b;
          const adjust = r !== 0n && (r < 0n) !== (b < 0n);
          const q = a / b - (adjust ? 1n : 0n);
          return packWide(op === 0x7f ? q : a - q * b, width);
        }
        case 0x83: return packWide(a & b, width);
        case 0x84: return packWide(a | b, width);
        case 0x85: return packWide(a ^ b, width);
        case 0x86: return packWide(b >= width ? 0n : a << b, width);
        case 0x87: return packWide(a >> b, width);
        default: throw new Error("unknown wide integer operation");
      }
    },
    __faber_rt_v1_inf_int(v) {
      return handles.alloc({ kind: "inf", value: BigInt(v) });
    },
    __faber_rt_v1_inf_u64(v) {
      return handles.alloc({ kind: "inf", value: BigInt.asUintN(64, v) });
    },
    __faber_rt_v1_inf_from_wide(bits) {
      return handles.alloc({ kind: "inf", value: unpackWide(bits) });
    },
    __faber_rt_v1_inf_from_text(h) {
      const s = texts.read(h);
      if (!/^[+-]?\d+$/.test(s)) {
        if (raiseHostError(`invalid integer: ${s}`)) return 0;
        throw new RangeError(`invalid integer: ${s}`);
      }
      return handles.alloc({ kind: "inf", value: BigInt(s) });
    },
    __faber_rt_v1_inf_from_f64(v, mode) {
      if (!Number.isFinite(v)) {
        if (raiseHostError("float out of range")) return 0;
        throw new RangeError("float out of range");
      }
      let rounded;
      switch (mode) {
        case 0: rounded = Math.trunc(v); break;
        case 1: rounded = Math.floor(v); break;
        case 2: rounded = Math.ceil(v); break;
        case 3: {
          const fl = Math.floor(v);
          const diff = v - fl;
          if (diff < 0.5) rounded = fl;
          else if (diff > 0.5) rounded = fl + 1;
          else rounded = fl % 2 === 0 ? fl : fl + 1;
          break;
        }
        default: rounded = Math.trunc(v); break;
      }
      return handles.alloc({ kind: "inf", value: BigInt(rounded) });
    },
    __faber_rt_v1_inf_to_f64(h) {
      return Number(handles.get(h).value);
    },
    __faber_rt_v1_inf_to_int(h, width, isUnsigned) {
      const v = handles.get(h).value;
      const ok = isUnsigned ? BigInt.asUintN(width, v) === v : BigInt.asIntN(width, v) === v;
      if (!ok) {
        if (raiseHostError("integer out of range")) return 0n;
        throw new RangeError("integer out of range");
      }
      return BigInt.asIntN(64, v);
    },
    __faber_rt_v1_inf_to_wide(h, width) {
      const v = handles.get(h).value;
      if (BigInt.asIntN(width, v) !== v) {
        if (raiseHostError("integer out of range")) return 0n;
        throw new RangeError("integer out of range");
      }
      return packWide(v, width);
    },
    __faber_rt_v1_inf_neg(h) {
      return handles.alloc({ kind: "inf", value: -handles.get(h).value });
    },
    __faber_rt_v1_inf_bitnot(h) {
      return handles.alloc({ kind: "inf", value: ~handles.get(h).value });
    },
    __faber_rt_v1_inf_binop(a, b, op) {
      const va = handles.get(a).value;
      const vb = handles.get(b).value;
      let res;
      switch (op) {
        case 0: res = va + vb; break;
        case 1: res = va - vb; break;
        case 2: res = va * vb; break;
        case 3:
        case 4: {
          if (vb === 0n) {
            if (raiseHostError("integer division failed")) return 0;
            throw new RangeError("integer division failed");
          }
          const r0 = va % vb;
          const adjust = r0 !== 0n && (r0 < 0n) !== (vb < 0n);
          const q = va / vb - (adjust ? 1n : 0n);
          res = op === 3 ? q : va - q * vb;
          break;
        }
        case 5: res = va & vb; break;
        case 6: res = va | vb; break;
        case 7: res = va ^ vb; break;
        case 8:
        case 9:
          if (vb < 0n) {
            if (raiseHostError("negative shift count")) return 0;
            throw new RangeError("negative shift count");
          }
          res = op === 8 ? va << vb : va >> vb;
          break;
        default: throw new Error(`unknown inf binary operation: ${op}`);
      }
      return handles.alloc({ kind: "inf", value: res });
    },
    __faber_rt_v1_inf_compare(a, b) {
      const va = handles.get(a).value;
      const vb = handles.get(b).value;
      return va < vb ? -1 : va > vb ? 1 : 0;
    },
    __faber_rt_v1_inf_text(h) {
      return texts.intern(handles.get(h).value.toString());
    },

    // --- Call / Answer host routes ---
    __faber_rt_v1_route_call_void(routeH, openerKind, openerBits) {
      dispatchHostRoute(routeH, openerKind, openerBits);
    },
    __faber_rt_v1_route_call_i64(routeH, openerKind, openerBits) {
      const res = dispatchHostRoute(routeH, openerKind, openerBits);
      return BigInt(Math.trunc(Number(res ?? 0)));
    },
    __faber_rt_v1_route_call_f64(routeH, openerKind, openerBits) {
      const res = dispatchHostRoute(routeH, openerKind, openerBits);
      return Number(res ?? 0);
    },
    __faber_rt_v1_route_call_bool(routeH, openerKind, openerBits) {
      return dispatchHostRoute(routeH, openerKind, openerBits) ? 1 : 0;
    },
    __faber_rt_v1_route_call_text(routeH, openerKind, openerBits) {
      const res = dispatchHostRoute(routeH, openerKind, openerBits);
      return texts.intern(res == null ? "" : String(res));
    },
    __faber_rt_v1_route_call_list_i64(routeH, openerKind, openerBits) {
      const res = dispatchHostRoute(routeH, openerKind, openerBits);
      const items =
        Array.isArray(res) || ArrayBuffer.isView(res)
          ? Array.from(res, (x) => BigInt(Math.trunc(Number(x))))
          : [];
      return handles.alloc({ kind: "array", elemKind: 1, items });
    },
    __faber_rt_v1_route_call_list_f64(routeH, openerKind, openerBits) {
      const res = dispatchHostRoute(routeH, openerKind, openerBits);
      const items = Array.isArray(res) || ArrayBuffer.isView(res) ? Array.from(res, Number) : [];
      return handles.alloc({ kind: "array", elemKind: 2, items });
    },
    __faber_rt_v1_route_call_list_text(routeH, openerKind, openerBits) {
      const res = dispatchHostRoute(routeH, openerKind, openerBits);
      const items = Array.isArray(res) ? res.map((x) => BigInt(texts.intern(String(x)))) : [];
      return handles.alloc({ kind: "array", elemKind: 4, items });
    },
    __faber_rt_v1_f64_math_u1(x, op) {
      switch (op) {
        case 0: return Math.sin(x);
        case 1: return Math.cos(x);
        case 2: return Math.tan(x);
        case 3: return Math.asin(x);
        case 4: return Math.acos(x);
        case 5: return Math.atan(x);
        case 6: return Math.exp(x);
        case 7: return Math.pow(2, x);
        case 8: return Math.log(x);
        case 9: return Math.log2(x);
        case 10: return Math.log10(x);
        case 11: return Math.cbrt(x);
        case 12: return Math.sinh(x);
        case 13: return Math.cosh(x);
        case 14: return Math.tanh(x);
        case 15: return Math.asinh(x);
        case 16: return Math.acosh(x);
        case 17: return Math.atanh(x);
        case 18: return Math.expm1(x);
        case 19: return Math.log1p(x);
        default: throw new Error(`unknown f64 unary math op: ${op}`);
      }
    },
    __faber_rt_v1_f64_math_b2(a, b, op) {
      switch (op) {
        case 0: return Math.atan2(a, b);
        case 1: return Math.pow(a, b);
        case 2: return Math.hypot(a, b);
        default: throw new Error(`unknown f64 binary math op: ${op}`);
      }
    },

    // --- Regex & Match ---
    __faber_rt_v1_regex_compile(patH) {
      const res = re2Compile(texts.read(patH));
      if (res.ok) return handles.alloc({ kind: "regex", pattern: res.pattern, re: res.re, groupNames: res.groupNames });
      if (raiseHostError(res.error)) return 0;
      throw new Error(res.error);
    },
    __faber_rt_v1_regex_literal(patH) {
      const res = re2Compile(texts.read(patH));
      if (res.ok) return handles.alloc({ kind: "regex", pattern: res.pattern, re: res.re, groupNames: res.groupNames });
      throw new Error(`invalid regex literal: ${res.error}`);
    },
    __faber_rt_v1_regex_text(reH) {
      return texts.intern(handles.get(reH).pattern);
    },
    __faber_rt_v1_regex_matches(reH, textH) {
      return handles.get(reH).re.test(texts.read(textH)) ? 1 : 0;
    },
    __faber_rt_v1_regex_find(reH, textH) {
      const prog = handles.get(reH);
      const str = texts.read(textH);
      const m = prog.re.exec(str);
      if (!m) return handles.alloc({ kind: "option", elemKind: 3, present: false, value: 0n });
      const rec = buildMatchRecord(prog, m, countCodePoints(str, 0, m.index));
      return handles.alloc({ kind: "option", elemKind: 3, present: true, value: BigInt(handles.alloc(rec)) });
    },
    __faber_rt_v1_regex_find_all(reH, textH) {
      const prog = handles.get(reH);
      const str = texts.read(textH);
      const hits = iterRegexMatches(prog, str);
      const items = [];
      let countedU16 = 0;
      let countedCp = 0;
      for (let i = 0; i < hits.length; i += 1) {
        const hit = hits[i];
        const startCp = countedCp + countCodePoints(str, countedU16, hit.start);
        const rec = buildMatchRecord(prog, hit.m, startCp);
        countedCp = rec.end;
        countedU16 = hit.end;
        items.push(BigInt(handles.alloc(rec)));
      }
      return handles.alloc({ kind: "array", elemKind: 3, items });
    },
    __faber_rt_v1_regex_split(reH, textH) {
      const prog = handles.get(reH);
      const str = texts.read(textH);
      const hits = iterRegexMatches(prog, str);
      const items = [];
      let pos = 0;
      for (let i = 0; i < hits.length; i += 1) {
        items.push(BigInt(texts.intern(str.slice(pos, hits[i].start))));
        pos = hits[i].end;
      }
      items.push(BigInt(texts.intern(str.slice(pos))));
      return handles.alloc({ kind: "array", elemKind: 4, items });
    },
    __faber_rt_v1_regex_replace(reH, textH, replH) {
      const prog = handles.get(reH);
      const str = texts.read(textH);
      const repl = texts.read(replH);
      const hits = iterRegexMatches(prog, str);
      let out = "";
      let pos = 0;
      for (let i = 0; i < hits.length; i += 1) {
        out += str.slice(pos, hits[i].start) + repl;
        pos = hits[i].end;
      }
      out += str.slice(pos);
      return texts.intern(out);
    },
    __faber_rt_v1_regex_replace_each(reH, textH, replsH) {
      const prog = handles.get(reH);
      const str = texts.read(textH);
      const replItems = handles.get(replsH).items;
      const hits = iterRegexMatches(prog, str);
      if (hits.length !== replItems.length) {
        throw new Error("replace_each replacement count mismatch");
      }
      let out = "";
      let pos = 0;
      for (let i = 0; i < hits.length; i += 1) {
        out += str.slice(pos, hits[i].start) + texts.read(Number(replItems[i]));
        pos = hits[i].end;
      }
      out += str.slice(pos);
      return texts.intern(out);
    },
    __faber_rt_v1_match_text(mH) {
      return texts.intern(handles.get(mH).text);
    },
    __faber_rt_v1_match_start(mH) {
      return BigInt(handles.get(mH).start);
    },
    __faber_rt_v1_match_end(mH) {
      return BigInt(handles.get(mH).end);
    },
    __faber_rt_v1_match_group(mH, idx) {
      const rec = handles.get(mH);
      const i = Number(idx);
      const val = i >= 0 && i < rec.groups.length ? rec.groups[i] : null;
      return handles.alloc({
        kind: "option",
        elemKind: 4,
        present: val !== null,
        value: val !== null ? BigInt(texts.intern(val)) : 0n,
      });
    },
    __faber_rt_v1_match_named(mH, nameH) {
      const rec = handles.get(mH);
      const target = texts.read(nameH);
      let idx = -1;
      for (let i = 0; i < rec.names.length; i += 1) {
        if (rec.names[i][0] === target) {
          idx = rec.names[i][1];
          break;
        }
      }
      const val = idx >= 0 && idx < rec.groups.length ? rec.groups[idx] : null;
      return handles.alloc({
        kind: "option",
        elemKind: 4,
        present: val !== null,
        value: val !== null ? BigInt(texts.intern(val)) : 0n,
      });
    },
    __faber_rt_v1_option_text(optH, elemDisplayKind) {
      if (optH === 0) return texts.intern(displayTokens.none);
      const opt = handles.get(optH);
      if (!opt.present) return texts.intern(displayTokens.none);
      return texts.intern(formatDisplayElem(elemDisplayKind, opt.value, texts, handles, displayTokens, false));
    },
    __faber_rt_v1_array_text(arrH, elemDisplayKind) {
      const arr = handles.get(arrH);
      const parts = arr.items.map((x) => formatDisplayElem(elemDisplayKind, x, texts, handles, displayTokens, true));
      return texts.intern("[" + parts.join(", ") + "]");
    },
    // --- Format specs, exact/fuzzy equality, type-checks, scalar math ---
    __faber_rt_v1_format_spec_i64(val, specH, isUnsigned) {
      const v = isUnsigned ? BigInt.asUintN(64, BigInt(val)) : BigInt(val);
      return texts.intern(formatSpecBigInt(v, texts.read(specH)));
    },
    __faber_rt_v1_format_spec_f64(val, specH) {
      return texts.intern(formatSpecFloat(val, texts.read(specH)));
    },
    __faber_rt_v1_format_spec_text(valH, specH) {
      return texts.intern(formatSpecText(texts.read(valH), texts.read(specH)));
    },
    __faber_rt_v1_format_spec_inf(h, specH) {
      return texts.intern(formatSpecBigInt(handles.get(h).value, texts.read(specH)));
    },
    __faber_rt_v1_format_spec_wide(bits, specH) {
      return texts.intern(formatSpecBigInt(unpackWide(bits), texts.read(specH)));
    },
    __faber_rt_v1_fuzzy_eq_i64(a, b, aUnsigned, bUnsigned) {
      const va = aUnsigned ? BigInt.asUintN(64, BigInt(a)) : BigInt(a);
      const vb = bUnsigned ? BigInt.asUintN(64, BigInt(b)) : BigInt(b);
      const diff = va >= vb ? va - vb : vb - va;
      const absA = va < 0n ? -va : va;
      const absB = vb < 0n ? -vb : vb;
      const larger = absA >= absB ? absA : absB;
      return diff * 1000000000n <= larger ? 1 : 0;
    },
    __faber_rt_v1_exact_eq_num(aBits, bBits, mode) {
      const lk = mode & 3;
      const rk = (mode >> 2) & 3;
      if (lk === 2 && rk === 2) {
        return f64BitsToNumber(aBits) === f64BitsToNumber(bBits) ? 1 : 0;
      }
      if (lk === 2) {
        const iv = rk === 1 ? BigInt.asUintN(64, BigInt(bBits)) : BigInt(bBits);
        return exactIntEqualsFloat(iv, f64BitsToNumber(aBits)) ? 1 : 0;
      }
      if (rk === 2) {
        const iv = lk === 1 ? BigInt.asUintN(64, BigInt(aBits)) : BigInt(aBits);
        return exactIntEqualsFloat(iv, f64BitsToNumber(bBits)) ? 1 : 0;
      }
      const la = lk === 1 ? BigInt.asUintN(64, BigInt(aBits)) : BigInt(aBits);
      const rb = rk === 1 ? BigInt.asUintN(64, BigInt(bBits)) : BigInt(bBits);
      return la === rb ? 1 : 0;
    },
    __faber_rt_v1_inf_fuzzy_eq(aH, bH) {
      const va = handles.get(aH).value;
      const vb = handles.get(bH).value;
      const diff = va >= vb ? va - vb : vb - va;
      const absA = va < 0n ? -va : va;
      const absB = vb < 0n ? -vb : vb;
      const larger = absA >= absB ? absA : absB;
      return diff * 1000000000n <= larger ? 1 : 0;
    },
    __faber_rt_v1_f64_ldexp(x, exp) {
      return f64Ldexp(x, BigInt(exp));
    },
    __faber_rt_v1_i64_pow(base, exp, isUnsigned) {
      const e = BigInt(exp);
      if (e < 0n) {
        if (raiseHostError("negative integer exponent")) return 0n;
        throw new RangeError("negative integer exponent");
      }
      const b = isUnsigned ? BigInt.asUintN(64, BigInt(base)) : BigInt(base);
      const max = isUnsigned ? (1n << 64n) - 1n : (1n << 63n) - 1n;
      const min = isUnsigned ? 0n : -(1n << 63n);
      if (e === 0n) return 1n;
      if (b === 0n) return 0n;
      if (b === 1n) return 1n;
      if (b === -1n) return (e & 1n) === 0n ? 1n : -1n;
      let result = 1n;
      let cur = b;
      let p = e;
      while (p > 0n) {
        if ((p & 1n) === 1n) {
          result *= cur;
          if (result > max || result < min) {
            if (raiseHostError("integer power overflow")) return 0n;
            throw new RangeError("integer power overflow");
          }
        }
        p >>= 1n;
        if (p > 0n) {
          cur *= cur;
          if (cur > max || cur < min) {
            if (raiseHostError("integer power overflow")) return 0n;
            throw new RangeError("integer power overflow");
          }
        }
      }
      return isUnsigned ? BigInt.asIntN(64, result) : result;
    },
  };

  // --- Aggregate (struct/class) host functions ---
  function resolveAggregateImport(name) {
    if (name === "genus_id") {
      return (h) => handles.get(h).genusId;
    }
    if (name.startsWith("struct_")) {
      const parts = name.split("_");
      const fieldKinds = parts.length >= 4 ? parts[3] : null;
      return (genusId, ...fields) => handles.alloc({ kind: "struct", genusId, fields, fieldKinds });
    }
    if (name.startsWith("field_i32_to_")) {
      return (h, slot) => handles.get(h).fields[slot];
    }
    if (name.startsWith("set_field_i32_")) {
      return (h, slot, val) => {
        handles.get(h).fields[slot] = val;
      };
    }
    return null;
  }

  // --- Closed browser seams (GAP-HOST-2): tela|web × dom|canvas2d|audio ---
  // Providers may be nested (`seams.tela.dom.scope`) or flat (`seams.dom.scope`).
  const ALLOWED_SEAMS = new Set([
    "dom.scope",
    "dom.text_set",
    "canvas2d.context",
    "canvas2d.fill_rect",
    "audio.context",
    "audio.play",
    "audio.on_ended",
  ]);

  function resolveSeamImport(modName, fieldName) {
    if (modName !== "tela" && modName !== "web" && modName !== "pagina") {
      return null;
    }
    if (!ALLOWED_SEAMS.has(fieldName)) {
      return null;
    }
    const [family, fnName] = fieldName.split(".");
    const provider = seams?.[modName]?.[family]?.[fnName] ?? seams?.[family]?.[fnName];
    if (typeof provider !== "function") {
      throw new Error(`host seam provider missing: ${modName}::${fieldName}`);
    }

    if (fieldName === "dom.scope") {
      return (selH) => handles.alloc({ kind: "seam", value: provider(texts.read(selH)) });
    }
    if (fieldName === "dom.text_set") {
      return (nodeH, txtH) => provider(handles.get(nodeH).value, texts.read(txtH));
    }
    if (fieldName === "canvas2d.context") {
      return (canvasH) => handles.alloc({ kind: "seam", value: provider(handles.get(canvasH).value) });
    }
    if (fieldName === "canvas2d.fill_rect") {
      return (ctxH, x, y, w, h) => provider(handles.get(ctxH).value, Number(x), Number(y), Number(w), Number(h));
    }
    if (fieldName === "audio.context") {
      return () => handles.alloc({ kind: "seam", value: provider() });
    }
    if (fieldName === "audio.play") {
      return (ctxH, ptr, count) => {
        const mem = getMemory();
        if (!mem) throw new Error("wasm module does not export linear memory");
        const slice = new Float64Array(mem.buffer, ptr >>> 0, Number(count) >>> 0);
        return provider(handles.get(ctxH).value, slice);
      };
    }
    if (fieldName === "audio.on_ended") {
      return (ctxH, callableId) => {
        const table = instanceRef?.exports?.faber_callables;
        const cb = table
          ? () => {
              const fn = table.get(Number(callableId) - 1);
              if (typeof fn === "function") fn();
            }
          : () => {};
        return provider(handles.get(ctxH).value, cb);
      };
    }
    throw new Error(`host seam provider missing: ${modName}::${fieldName}`);
  }

  function resolveExternalImport(fieldName) {
    // Explicit policy: bind only an own `options.external[name]` function
    // (sibling-alias surface for the JS host); otherwise refuse by identity.
    // Own-property check: inherited Object.prototype members (toString, …)
    // must not satisfy the alias-only policy.
    const alias =
      external && Object.prototype.hasOwnProperty.call(external, fieldName)
        ? external[fieldName]
        : undefined;
    if (typeof alias === "function") {
      return alias;
    }
    throw new Error(`host faber_external refused: ${fieldName}`);
  }

  function buildImportsForModule(mod) {
    const imports = {};
    for (const desc of WebAssembly.Module.imports(mod)) {
      if (desc.kind !== "function") {
        throw new Error(`host does not support non-function import: ${desc.module}::${desc.name}`);
      }
      let fn = null;
      if (desc.module === "faber_rt_v1") {
        fn = rtV1[desc.name] ?? null;
      } else if (desc.module === "faber_aggregate") {
        fn = resolveAggregateImport(desc.name);
      } else if (desc.module === "tela" || desc.module === "web" || desc.module === "pagina") {
        fn = resolveSeamImport(desc.module, desc.name);
      } else if (desc.module === "faber_external") {
        fn = resolveExternalImport(desc.name);
      }
      if (!fn) {
        throw new Error(`host does not implement: ${desc.module}::${desc.name}`);
      }
      if (!imports[desc.module]) imports[desc.module] = {};
      imports[desc.module][desc.name] = fn;
    }
    return imports;
  }

  function createSession({ routes: sessionRoutes = null, onDiagnostic: sessionDiag = null } = {}) {
    const sTexts = createTextStore(getMemory, decodedMemCache);
    const sHandles = createHandleTable();
    const sDisplayTokens = { true: "true", false: "false", none: "none", tuple: "tuple" };
    let sErrActive = 0;
    let sErrPayload = 0n;
    let sCatchDepth = 0;
    let sRouteTable = null;

    function withSession(fn) {
      const prevTexts = texts;
      const prevHandles = handles;
      const prevRouteTable = routeTable;
      const prevDiag = activeOnDiagnostic;
      const prevAnswer = activeAnswer;
      const prevDisplayTokens = displayTokens;
      const prevErrActive = errActive;
      const prevErrPayload = errPayload;
      const prevCatchDepth = catchDepth;

      texts = sTexts;
      handles = sHandles;
      routeTable = sRouteTable;
      activeOnDiagnostic = sessionDiag ?? onDiagnostic;
      activeAnswer = sessionAnswer;
      displayTokens = sDisplayTokens;
      errActive = sErrActive;
      errPayload = sErrPayload;
      catchDepth = sCatchDepth;
      try {
        return fn();
      } finally {
        sErrActive = errActive;
        sErrPayload = errPayload;
        sCatchDepth = catchDepth;
        texts = prevTexts;
        handles = prevHandles;
        routeTable = prevRouteTable;
        activeOnDiagnostic = prevDiag;
        activeAnswer = prevAnswer;
        displayTokens = prevDisplayTokens;
        errActive = prevErrActive;
        errPayload = prevErrPayload;
        catchDepth = prevCatchDepth;
      }
    }

    function sessionAnswer(route, payload = "") {
      return withSession(() => answer(route, payload));
    }

    sRouteTable = typeof sessionRoutes === "function" ? sessionRoutes(sessionAnswer) : sessionRoutes;

    return {
      answer: sessionAnswer,
      withSession,
      texts: sTexts,
      handles: sHandles,
      exports: instanceRef?.exports,
    };
  }

  function instantiate(input) {
    if (input instanceof WebAssembly.Instance) {
      throw new TypeError("instantiateFaber does not accept an existing WebAssembly.Instance");
    }
    const mod = input instanceof WebAssembly.Module ? input : new WebAssembly.Module(input);
    routeTable = typeof routes === "function" ? routes(answer) : routes;
    const importObject = buildImportsForModule(mod);
    const instance = new WebAssembly.Instance(mod, importObject);
    instanceRef = instance;
    return { module: mod, instance, exports: instance.exports, answer, texts, handles, createSession };
  }

  async function instantiateAsync(input) {
    if (input instanceof WebAssembly.Instance) {
      throw new TypeError("instantiateFaberAsync does not accept an existing WebAssembly.Instance");
    }
    let mod;
    if (input instanceof WebAssembly.Module) {
      mod = input;
    } else if (typeof Response !== "undefined" && input instanceof Response) {
      const bytes = await input.arrayBuffer();
      mod = await WebAssembly.compile(bytes);
    } else {
      const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
      mod = await WebAssembly.compile(bytes);
    }
    routeTable = typeof routes === "function" ? routes(answer) : routes;
    const importObject = buildImportsForModule(mod);
    const instance = await WebAssembly.instantiate(mod, importObject);
    instanceRef = instance;
    return { module: mod, instance, exports: instance.exports, answer, texts, handles, createSession };
  }

  return { instantiate, instantiateAsync, answer, texts, handles, createSession };
}

export function instantiateFaber(input, options = {}) {
  return buildFaberHost(options).instantiate(input);
}

export function instantiateFaberAsync(input, options = {}) {
  return buildFaberHost(options).instantiateAsync(input);
}
