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
      if (ch === "[") {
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
        if (!classFirst) return re2Reject("syntax", "nested character class");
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
        const rawJsRem = re2FilterJsFlags(parsed.rem);
        const jsRem = jsAdd.length > 0 ? rawJsRem.replace(new RegExp(`[${jsAdd}]`, "g"), "") : rawJsRem;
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
        out += ch;
        i += 1;
        lastWasQuant = false;
        afterQuantBase = false;
        continue;
      }
      if (!afterQuantBase) return re2Reject("syntax", "missing repetition target");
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

const f32FmtBuf = new ArrayBuffer(4);
const f32FmtDv = new DataView(f32FmtBuf);

function formatF32(v) {
  const f = Math.fround(v);
  if (Number.isNaN(f)) return "NaN";
  if (f === Infinity) return "inf";
  if (f === -Infinity) return "-inf";
  if (Object.is(f, -0)) return "-0.0";
  if (Number.isInteger(f)) return f.toFixed(1);
  f32FmtDv.setFloat32(0, f, true);
  const bits = f32FmtDv.getUint32(0, true);
  for (let p = 1; p <= 9; p += 1) {
    const s = f.toPrecision(p);
    f32FmtDv.setFloat32(0, Number(s), true);
    if (f32FmtDv.getUint32(0, true) === bits) return String(Number(s));
  }
  return String(f);
}

function f64Decompose(x) {
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, x, true);
  const bits = dv.getBigUint64(0, true);
  const sign = (bits >> 63n) ? -1n : 1n;
  const exp = Number((bits >> 52n) & 0x7ffn);
  const frac = bits & ((1n << 52n) - 1n);
  if (exp === 0) return { m: sign * frac, e: -1074 };
  return { m: sign * ((1n << 52n) | frac), e: exp - 1075 };
}

function fmaF64(a, b, c) {
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) return a * b + c;
  if (a === 0 || b === 0) return c === 0 ? (Object.is(a * b, -0) && Object.is(c, -0) ? -0 : 0) : c;
  const da = f64Decompose(a);
  const db = f64Decompose(b);
  let pm = da.m * db.m;
  let pe = da.e + db.e;
  if (c === 0) {
    return pm === 0n ? (Object.is(a * b, -0) && Object.is(c, -0) ? -0 : 0) : Number(pm) * Math.pow(2, pe);
  }
  const dc = f64Decompose(c);
  const minE = Math.min(pe, dc.e);
  const sumM = (pm << BigInt(pe - minE)) + (dc.m << BigInt(dc.e - minE));
  if (sumM === 0n) return 0;
  const neg = sumM < 0n;
  let mag = neg ? -sumM : sumM;
  const blen = mag.toString(2).length;
  let e = minE;
  const targetExp = blen + e - 1;
  const shift = targetExp < -1022 ? (-1074 - e) : (blen - 53);
  if (shift > 0) {
    const sh = BigInt(shift);
    const half = 1n << (sh - 1n);
    const rem = mag & ((1n << sh) - 1n);
    mag >>= sh;
    if (rem > half || (rem === half && (mag & 1n) === 1n)) mag += 1n;
    e += shift;
  } else if (shift < 0) {
    mag <<= BigInt(-shift);
    e += shift;
  }
  const res = Number(mag) * Math.pow(2, e);
  return neg ? -res : res;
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

// --- Exact decimal (d64) helpers: value = num * 10^(-scale), min scale 8 on stored d64 ---
const D64_STORED_SCALE = 8;
const D64_I64_MIN = -(1n << 63n);
const D64_I64_MAX = (1n << 63n) - 1n;

function d64Pow10(n) {
  return n <= 0 ? 1n : 10n ** BigInt(n);
}

function d64Canonical(num, scale) {
  if (num === 0n) return { kind: "d64", num: 0n, scale: D64_STORED_SCALE };
  let n = num;
  let s = scale;
  while (s > D64_STORED_SCALE && n % 10n === 0n) {
    n /= 10n;
    s -= 1;
  }
  return { kind: "d64", num: n, scale: s };
}

// mode: 0 = trunc, 1 = floor, 2 = ceil, 3 = half_even
function d64RoundDiv(num, den, mode) {
  if (den <= 0n) throw new Error("decimal scale error");
  const q = num / den;
  const r = num % den;
  if (r === 0n) return q;
  const neg = num < 0n;
  const absR = neg ? -r : r;
  if (mode === 1) return neg ? q - 1n : q;
  if (mode === 2) return neg ? q : q + 1n;
  if (mode === 3) {
    const twice = absR * 2n;
    if (twice > den || (twice === den && (q & 1n) !== 0n)) return neg ? q - 1n : q + 1n;
    return q;
  }
  return q;
}

function d64RoundSignedDiv(num, den, mode) {
  if (den < 0n) return d64RoundDiv(-num, -den, mode);
  return d64RoundDiv(num, den, mode);
}

function d64ParseText(raw) {
  const s = String(raw).trim();
  const m = s.match(/^([+-]?)(\d+)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/);
  if (!m) return null;
  const neg = m[1] === "-";
  const intPart = m[2];
  const fracPart = m[3] ?? "";
  const expPart = m[4] ? Number(m[4]) : 0;
  let digits = intPart + fracPart;
  let scale = fracPart.length - expPart;
  let num = BigInt(digits);
  if (neg && num !== 0n) num = -num;
  if (scale < 0) {
    num *= d64Pow10(-scale);
    scale = 0;
  }
  return d64Canonical(num, scale);
}

function d64Align(a, b) {
  const scale = a.scale >= b.scale ? a.scale : b.scale;
  const x = a.num === 0n || a.scale === scale ? a.num : a.num * d64Pow10(scale - a.scale);
  const y = b.num === 0n || b.scale === scale ? b.num : b.num * d64Pow10(scale - b.scale);
  return [x, y, scale];
}

function d64QuantizeScale(d, targetScale, mode) {
  if (d.scale === targetScale) return d.num;
  if (d.scale < targetScale) return d.num * d64Pow10(targetScale - d.scale);
  const shift = d.scale - targetScale;
  if (d.num === 0n) return 0n;
  return d64RoundDiv(d.num, d64Pow10(shift), mode);
}

function d64Store(d, mode) {
  const m = mode === 0 || mode === 1 || mode === 2 || mode === 3 ? mode : 3;
  const q = d64QuantizeScale(d, D64_STORED_SCALE, m);
  if (q < D64_I64_MIN || q > D64_I64_MAX) return null;
  return { kind: "d64", num: q, scale: D64_STORED_SCALE };
}

function d64FormatPlain(d) {
  const neg = d.num < 0n;
  const mag = (neg ? -d.num : d.num).toString(10);
  if (d.num === 0n) return "0";
  const digits = d.scale;
  if (digits === 0) return (neg ? "-" : "") + mag;
  const padded = mag.length <= digits ? "0".repeat(digits + 1 - mag.length) + mag : mag;
  const intPart = padded.slice(0, padded.length - digits);
  const fracPart = padded.slice(padded.length - digits).replace(/0+$/, "");
  const sign = neg ? "-" : "";
  return fracPart.length === 0 ? sign + intPart : sign + intPart + "." + fracPart;
}

function d64FormatScientific(d, precision) {
  if (d.num === 0n) {
    if (precision !== null && precision > 0) return "0." + "0".repeat(precision) + "e0";
    return "0e0";
  }
  const absNum = d.num < 0n ? -d.num : d.num;
  let digits = absNum.toString(10);
  let exp = digits.length - 1 - d.scale;
  if (precision === null) {
    const trimmed = digits.replace(/0+$/, "");
    const coeff = trimmed.length > 1 ? trimmed[0] + "." + trimmed.slice(1) : trimmed;
    return coeff + "e" + exp;
  }
  const keep = precision + 1;
  let coeffDigits;
  if (digits.length <= keep) {
    coeffDigits = digits + "0".repeat(keep - digits.length);
  } else {
    const drop = digits.length - keep;
    let rounded = d64RoundDiv(absNum, d64Pow10(drop), 3);
    coeffDigits = rounded.toString(10);
    if (coeffDigits.length > keep) {
      exp += 1;
      coeffDigits = coeffDigits.slice(0, keep);
    }
  }
  const coeff = precision > 0 ? coeffDigits[0] + "." + coeffDigits.slice(1) : coeffDigits;
  return coeff + "e" + exp;
}

function d64FormatSpec(d, specText) {
  const spec = parseLayoutSpec(specText);
  const neg = d.num < 0n;
  const sign = formatSpecSign(neg, spec.plus);
  let body;
  if (spec.kind === "e") {
    body = d64FormatScientific(d, spec.precision);
  } else if (spec.precision !== null) {
    const p = spec.precision;
    const absD = { num: neg ? -d.num : d.num, scale: d.scale };
    const scaled = d64QuantizeScale(absD, p, 3);
    const digits = scaled.toString(10).padStart(p + 1, "0");
    body = p === 0 ? digits : digits.slice(0, digits.length - p) + "." + digits.slice(digits.length - p);
  } else {
    const absD = { num: neg ? -d.num : d.num, scale: d.scale };
    body = d64FormatPlain(absD);
  }
  return formatSpecFinish(sign, body, spec, ">", true);
}

function d64IsqrtRounded(n) {
  if (n <= 0n) return 0n;
  let x = 1n << BigInt((n.toString(2).length + 1) >> 1);
  while (true) {
    const y = (x + n / x) >> 1n;
    if (y >= x) break;
    x = y;
  }
  const rem = n - x * x;
  return rem > x ? x + 1n : x;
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

const I64_MIN_BI = -9223372036854775808n;
const I64_MAX_BI = 9223372036854775807n;
const INSTANT_NANOS_PER_SECOND = 1000000000n;
const INSTANT_NANOS_PER_MILLI = 1000000n;
const INSTANT_NANOS_PER_MICRO = 1000n;
const INSTANT_NANOS_PER_DAY = 86400000000000n;

function fitsI64BigInt(v) {
  return v >= I64_MIN_BI && v <= I64_MAX_BI;
}

function floorDivBig(a, b) {
  const q = a / b;
  const r = a % b;
  return r !== 0n && (r < 0n) !== (b < 0n) ? q - 1n : q;
}

function floorModBig(a, b) {
  const r = a % b;
  return r !== 0n && (r < 0n) !== (b < 0n) ? r + b : r;
}

function instantModulus(prec) {
  switch (prec) {
    case 1: return INSTANT_NANOS_PER_MILLI;
    case 2: return INSTANT_NANOS_PER_MICRO;
    case 3: return 1n;
    default: return INSTANT_NANOS_PER_SECOND;
  }
}

function instantTruncate(nanos, prec) {
  const m = instantModulus(prec);
  return m === 1n ? nanos : floorDivBig(nanos, m) * m;
}

function isLeapYear(y) {
  return (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
}

function daysInMonth(y, m) {
  switch (m) {
    case 1: case 3: case 5: case 7: case 8: case 10: case 12: return 31;
    case 4: case 6: case 9: case 11: return 30;
    case 2: return isLeapYear(y) ? 29 : 28;
    default: return 0;
  }
}

function daysFromCivil(y, m, d) {
  const yAdj = y - (m <= 2 ? 1 : 0);
  const era = Math.floor(yAdj / 400);
  const yoe = yAdj - era * 400;
  const mAdj = m + (m > 2 ? -3 : 9);
  const doy = Math.floor((153 * mAdj + 2) / 5) + d - 1;
  const doe = yoe * 365 + Math.floor(yoe / 4) - Math.floor(yoe / 100) + doy;
  return BigInt(era * 146097 + doe - 719468);
}

function civilFromDays(zBig) {
  const z = zBig + 719468n;
  const era = floorDivBig(z, 146097n);
  const doe = z - era * 146097n;
  const yoe = (doe - doe / 1460n + doe / 36524n - doe / 146096n) / 365n;
  const y = yoe + era * 400n;
  const doy = doe - (365n * yoe + yoe / 4n - yoe / 100n);
  const mp = (5n * doy + 2n) / 153n;
  const d = doy - (153n * mp + 2n) / 5n + 1n;
  const m = mp < 10n ? mp + 3n : mp - 9n;
  const year = Number(y + (m <= 2n ? 1n : 0n));
  return [year, Number(m), Number(d)];
}

function parseRfc3339Instant(input, prec) {
  if (typeof input !== "string") return null;
  const m = /^(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?([Zz]|[+-]\d{2}(?::?\d{2})?)$/.exec(input);
  if (!m) return null;
  const year = Number(m[1]);
  const month = Number(m[2]);
  const day = Number(m[3]);
  const hour = Number(m[4]);
  const minute = Number(m[5]);
  const second = Number(m[6]);
  if (month < 1 || month > 12) return null;
  const dim = daysInMonth(year, month);
  if (day < 1 || day > dim) return null;
  if (hour > 23 || minute > 59 || second > 59) return null;
  let fracNanos = 0n;
  if (m[7]) {
    const digits = m[7].slice(0, 9).padEnd(9, "0");
    fracNanos = BigInt(digits);
  }
  let offsetMin = 0;
  const tz = m[8];
  if (tz !== "Z" && tz !== "z") {
    const sign = tz[0] === "-" ? -1 : 1;
    const body = tz.slice(1).replace(":", "");
    const oh = Number(body.slice(0, 2));
    const om = body.length === 4 ? Number(body.slice(2, 4)) : 0;
    if (oh > 23 || om > 59) return null;
    offsetMin = sign * (oh * 60 + om);
  }
  const dayNanos = daysFromCivil(year, month, day) * INSTANT_NANOS_PER_DAY;
  const sod = BigInt(hour * 3600 + minute * 60 + second);
  const localNanos = dayNanos + sod * INSTANT_NANOS_PER_SECOND + fracNanos;
  const totalNanos = localNanos - BigInt(offsetMin) * 60n * INSTANT_NANOS_PER_SECOND;
  if (!fitsI64BigInt(totalNanos)) return null;
  return { kind: "instant", nanos: instantTruncate(totalNanos, prec), precision: prec };
}

function formatRfc3339Instant(nanos, prec) {
  const truncated = instantTruncate(nanos, prec);
  const dayIdx = floorDivBig(truncated, INSTANT_NANOS_PER_DAY);
  const nanosOfDay = floorModBig(truncated, INSTANT_NANOS_PER_DAY);
  const [year, month, day] = civilFromDays(dayIdx);
  const secsOfDay = Number(nanosOfDay / INSTANT_NANOS_PER_SECOND);
  const nanosRem = Number(nanosOfDay % INSTANT_NANOS_PER_SECOND);
  const hour = Math.floor(secsOfDay / 3600);
  const minute = Math.floor((secsOfDay % 3600) / 60);
  const second = secsOfDay % 60;
  const pad = (n, w) => String(n).padStart(w, "0");
  let out = `${pad(year, 4)}-${pad(month, 2)}-${pad(day, 2)}T${pad(hour, 2)}:${pad(minute, 2)}:${pad(second, 2)}`;
  const fracDigits = prec === 1 ? 3 : prec === 2 ? 6 : prec === 3 ? 9 : 0;
  if (fracDigits > 0) {
    const scale = 10 ** (9 - fracDigits);
    out += "." + pad(Math.floor(nanosRem / scale), fracDigits);
  }
  return out + "Z";
}

function utf8Cmp(a, b) {
  if (a === b) return 0;
  const ba = UTF8_ENCODER.encode(a);
  const bb = UTF8_ENCODER.encode(b);
  const n = Math.min(ba.length, bb.length);
  for (let i = 0; i < n; i += 1) {
    if (ba[i] !== bb[i]) return ba[i] < bb[i] ? -1 : 1;
  }
  return ba.length < bb.length ? -1 : 1;
}

const VAL_NULL = { tag: "null", v: null };

function valFromBigInt(bi) {
  return fitsI64BigInt(bi) ? { tag: "int", v: bi } : { tag: "inf", v: bi };
}

function valEqual(a, b) {
  if (a === b) return true;
  if (!a || !b || a.tag !== b.tag) return false;
  switch (a.tag) {
    case "null": return true;
    case "bool":
    case "int":
    case "inf":
    case "string":
      return a.v === b.v;
    case "float":
      return a.v === b.v;
    case "instant":
      return a.v === b.v && a.precision === b.precision;
    case "array":
      if (a.v.length !== b.v.length) return false;
      for (let i = 0; i < a.v.length; i += 1) {
        if (!valEqual(a.v[i], b.v[i])) return false;
      }
      return true;
    case "map":
      if (a.v.size !== b.v.size) return false;
      for (const [k, av] of a.v.entries()) {
        if (!b.v.has(k) || !valEqual(av, b.v.get(k))) return false;
      }
      return true;
    default:
      return false;
  }
}

function jsonValidateValue(v) {
  switch (v.tag) {
    case "null":
    case "bool":
    case "int":
    case "inf":
    case "string":
      return true;
    case "float":
      return Number.isFinite(v.v);
    case "instant":
      return true;
    case "array":
      for (const item of v.v) {
        if (!jsonValidateValue(item)) return false;
      }
      return true;
    case "map":
      for (const item of v.v.values()) {
        if (!jsonValidateValue(item)) return false;
      }
      return true;
    default:
      return false;
  }
}

function cloneForJson(v) {
  switch (v.tag) {
    case "instant":
      return { tag: "string", v: formatRfc3339Instant(v.v, v.precision ?? 0) };
    case "array":
      return { tag: "array", v: v.v.map(cloneForJson) };
    case "map": {
      const m = new Map();
      for (const [k, item] of v.v.entries()) m.set(k, cloneForJson(item));
      return { tag: "map", v: m };
    }
    default:
      return v;
  }
}

function jsonEscapeString(s) {
  let out = '"';
  for (let i = 0; i < s.length; i += 1) {
    const ch = s.charCodeAt(i);
    if (ch === 34) out += '\\"';
    else if (ch === 92) out += "\\\\";
    else if (ch === 10) out += "\\n";
    else if (ch === 13) out += "\\r";
    else if (ch === 9) out += "\\t";
    else if (ch === 8) out += "\\b";
    else if (ch === 12) out += "\\f";
    else if (ch < 32) out += "\\u" + ch.toString(16).padStart(4, "0");
    else out += s[i];
  }
  return out + '"';
}

function valToCompactString(v, displayTokens) {
  switch (v.tag) {
    case "null": return displayTokens.none;
    case "bool": return v.v ? displayTokens.true : displayTokens.false;
    case "int":
    case "inf":
      return v.v.toString();
    case "float":
      return formatFloat(v.v);
    case "string":
      return v.v;
    case "instant":
      return formatRfc3339Instant(v.v, v.precision ?? 0);
    case "array":
      return "[" + v.v.map((x) => valToCompactString(x, displayTokens)).join(", ") + "]";
    case "map": {
      const keys = v.genusId !== undefined ? Array.from(v.v.keys()) : Array.from(v.v.keys()).sort(utf8Cmp);
      return "{" + keys.map((k) => {
        const item = v.v.get(k);
        return jsonEscapeString(k) + ": " + valToCompactString(item, displayTokens);
      }).join(", ") + "}";
    }
    default:
      return "";
  }
}

// Keep in sync with `crates/radix-runtime-contract/src/{fault_codes,trap}.rs`.
const ABORT_FAULT_EXIT_CODES = {
  ERR001: 66,
  ERR002: 77,
  ERR003: 74,
  ERR004: 74,
  ERR005: 70,
  ERR006: 73,
  ERR007: 75,
  ERR008: 69,
  ERR009: 74,
  ERR010: 73,
  ERR011: 74,
  ERR012: 74,
  ERR013: 70,
  ERR014: 69,
  ERR015: 75,
};

function abortExitClass(reason) {
  const m = /^(\S+)\s/.exec(String(reason));
  if (m && Object.prototype.hasOwnProperty.call(ABORT_FAULT_EXIT_CODES, m[1])) {
    return ABORT_FAULT_EXIT_CODES[m[1]];
  }
  return 70;
}

function splitMapDesc(rest) {
  let depth = 0;
  for (let i = 0; i < rest.length - 1; i += 1) {
    const ch = rest[i];
    if (ch === "[") depth += 1;
    else if (ch === "]") depth -= 1;
    else if (depth === 0 && ch === "=" && rest[i + 1] === ">") {
      return [rest.slice(0, i), rest.slice(i + 2)];
    }
  }
  return ["str", rest];
}

function unescapeSchemaField(s) {
  let out = "";
  for (let i = 0; i < s.length; i += 1) {
    if (s[i] === "\\" && i + 1 < s.length) {
      const next = s[i + 1];
      if (next === "n") out += "\n";
      else if (next === "r") out += "\r";
      else if (next === "t") out += "\t";
      else out += next;
      i += 1;
    } else {
      out += s[i];
    }
  }
  return out;
}

function parseSchemaSpec(spec) {
  if (!spec) return [];
  const fields = [];
  for (const line of spec.split("\n")) {
    if (!line) continue;
    const parts = line.split("\t");
    if (parts.length < 4) continue;
    fields.push({
      name: unescapeSchemaField(parts[0]),
      wire: unescapeSchemaField(parts[1]),
      opt: parts[2] === "1",
      desc: parts[3],
      defSpec: parts.length >= 5 ? parts[4] : "",
    });
  }
  return fields;
}

function f64ToI64Bits(x) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, x, true);
  return new DataView(buf).getBigInt64(0, true);
}

function i64BitsToF64(bits) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setBigInt64(0, BigInt(bits), true);
  return new DataView(buf).getFloat64(0, true);
}

function parseBitsDescWidth(desc) {
  if (typeof desc !== "string" || desc.length < 2 || desc[0] !== "b") return 0;
  const rest = desc.slice(1);
  if (!/^\d+$/.test(rest)) return 0;
  const w = Number(rest);
  return w >= 1 && w <= 64 ? w : 0;
}

function intRangeOfDesc(desc) {
  switch (desc) {
    case "i8": return [-128n, 127n];
    case "i16": return [-32768n, 32767n];
    case "i32": return [-2147483648n, 2147483647n];
    case "i64": return [I64_MIN_BI, I64_MAX_BI];
    case "u8": return [0n, 255n];
    case "u16": return [0n, 65535n];
    case "u32": return [0n, 4294967295n];
    case "u64": return [0n, 18446744073709551615n];
    default: {
      const bw = parseBitsDescWidth(desc);
      return bw > 0 ? [0n, (1n << BigInt(bw)) - 1n] : null;
    }
  }
}

function descHostKindCode(desc) {
  if (desc === "f64" || desc === "f32") return 2;
  if (desc === "bool" || desc === "str") return 4;
  if (
    desc === "inf" || desc === "d64" || desc === "ins" || desc.startsWith("ins:") ||
    desc === "json" || desc === "val" ||
    desc.startsWith("opt:") || desc.startsWith("arr:") ||
    desc.startsWith("map:") || desc.startsWith("set:") || desc.startsWith("rec:")
  ) {
    return 3;
  }
  return 1;
}

function descStructFieldKind(field) {
  if (field.opt) return "h";
  const desc = field.desc;
  if (desc === "f64" || desc === "f32") return "f";
  if (desc === "bool" || desc === "str") return "s";
  if (intRangeOfDesc(desc)) return "i";
  return "h";
}

function createMemoryStdin(input) {
  const bytes =
    input instanceof Uint8Array
      ? input
      : input instanceof ArrayBuffer
        ? new Uint8Array(input)
        : UTF8_ENCODER.encode(String(input));
  let pos = 0;

  return {
    readLine() {
      if (pos >= bytes.length) return null;
      let end = pos;
      while (end < bytes.length && bytes[end] !== 0x0a) end += 1;
      let sliceEnd = end;
      if (sliceEnd > pos && bytes[sliceEnd - 1] === 0x0d) sliceEnd -= 1;
      const line = BYTE_DECODER.decode(bytes.subarray(pos, sliceEnd));
      pos = end < bytes.length ? end + 1 : bytes.length;
      return line;
    },
    readAll() {
      if (pos >= bytes.length) return null;
      const text = BYTE_DECODER.decode(bytes.subarray(pos));
      pos = bytes.length;
      return text;
    },
    readBytes(maxLen) {
      if (pos >= bytes.length) return null;
      const take = Math.min(maxLen, bytes.length - pos);
      const out = bytes.slice(pos, pos + take);
      pos += take;
      return out;
    },
    isTty() {
      return false;
    },
    ttySize() {
      return [0, 0];
    },
    ttyRaw() {},
    ttyKey() {
      return null;
    },
  };
}

export function buildFaberHost({
  onDiagnostic = () => {},
  onStdout = null,
  onStderr = null,
  io = null,
  stdin = null,
  seams = null,
  external = null,
  routes = null,
  argv = [],
} = {}) {
  const cliArgv = Array.isArray(argv) ? argv.map(String) : [];
  let exitCode = 0;
  let cliValues = new Map();
  let instanceRef = null;
  let routeTable = null;
  let activeOnDiagnostic = onDiagnostic;
  let activeOnStdout = onStdout;
  let activeOnStderr = onStderr;
  let activeAnswer = null;
  const memStdin = stdin != null ? createMemoryStdin(stdin) : null;
  const activeIo = io ?? memStdin;
  let stdoutPartial = "";
  let stderrPartial = "";
  const getMemory = () => instanceRef?.exports?.memory ?? null;
  const decodedMemCache = new Map();
  let texts = createTextStore(getMemory, decodedMemCache);
  let handles = createHandleTable();
  let displayTokens = { true: "true", false: "false", none: "none", tuple: "tuple" };
  let errActive = 0;
  let errPayload = 0n;
  let catchDepth = 0;
  const structSchemas = new Map();

  function getValueObj(h) {
    let cur = Number(h);
    for (let depth = 0; depth < 8; depth += 1) {
      if (cur === 0) return VAL_NULL;
      const obj = handles.tryGet(cur);
      if (!obj) return VAL_NULL;
      if (obj.kind === "value" || obj.kind === "json") return obj.v;
      if (obj.kind === "vector" || obj.kind === "matrix") {
      const out = { kind: obj.kind, rows: obj.rows, cols: obj.cols, elem: obj.elem, items: obj.items.slice() };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      return newH;
    }
    if (obj.kind === "option") {
        if (!obj.present) return VAL_NULL;
        cur = Number(obj.value);
        continue;
      }
      return VAL_NULL;
    }
    return VAL_NULL;
  }

  function valConvErrorMessage(desc) {
    if (desc === "f64" || desc === "f32") return "[ERR016] value to float conversion failed";
    if (desc === "inf" || intRangeOfDesc(desc)) return "[ERR016] value to integer conversion failed";
    if (desc === "bool") return "[ERR016] value to bool conversion failed";
    if (desc === "str") return "[ERR016] value to text conversion failed";
    if (desc === "ascii") return "[ERR016] value to ascii conversion failed";
    if (desc === "ins" || desc.startsWith("ins:")) return "[ERR016] value to instant conversion failed";
    if (desc === "d64") return "[ERR016] value to decimal conversion failed";
    if (desc.startsWith("arr:")) return "[ERR016] value to list conversion failed";
    if (desc.startsWith("map:")) return "[ERR016] value to map conversion failed";
    if (desc.startsWith("set:")) return "[ERR016] value to set conversion failed";
    return "[ERR016] value to record conversion failed";
  }

  function failValueConv(msg = "value to record conversion failed") {
    if (raiseHostError(msg)) return false;
    throw new Error(msg);
  }

  function valFromDescRaw(raw, desc) {
    if (desc === "none") return VAL_NULL;
    if (desc === "val") return getValueObj(Number(raw));
    if (desc === "json") return getValueObj(Number(raw));
    if (desc === "bool") return { tag: "bool", v: Number(raw) !== 0 };
    if (desc === "str") return { tag: "string", v: texts.read(Number(raw)) };
    if (desc === "f64" || desc === "f32") return { tag: "float", v: i64BitsToF64(raw) };
    if (desc === "inf") return valFromBigInt(handles.get(Number(raw)).value);
    if (desc === "d64") return { tag: "string", v: d64FormatPlain(handles.get(Number(raw))) };
    if (desc === "ins" || desc.startsWith("ins:")) {
      const ins = handles.get(Number(raw));
      return { tag: "instant", v: ins.nanos, precision: ins.precision };
    }
    if (intRangeOfDesc(desc)) {
      const bi = BigInt(raw);
      return { tag: "int", v: desc === "u64" ? BigInt.asUintN(64, bi) : bi };
    }
    if (desc.startsWith("opt:")) {
      const h = Number(raw);
      if (h === 0) return VAL_NULL;
      const opt = handles.get(h);
      const inner = desc.slice(4);
      if (opt.kind !== "option") return valFromDescRaw(raw, inner);
      if (!opt.present) return VAL_NULL;
      const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(opt.value)) : opt.value;
      return valFromDescRaw(valBits, inner);
    }
    if (desc.startsWith("arr:")) {
      const inner = desc.slice(4);
      const arr = handles.get(Number(raw));
      return {
        tag: "array",
        v: arr.items.map((item) => {
          const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(item)) : item;
          return valFromDescRaw(valBits, inner);
        }),
      };
    }
    if (desc.startsWith("set:")) {
      const inner = desc.slice(4);
      const s = handles.get(Number(raw));
      return {
        tag: "array",
        v: Array.from(s.items).map((item) => {
          const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(item)) : item;
          return valFromDescRaw(valBits, inner);
        }),
      };
    }
    if (desc.startsWith("map:")) {
      const [kdesc, inner] = splitMapDesc(desc.slice(4));
      const mp = handles.get(Number(raw));
      const out = new Map();
      for (const [k, item] of mp.entries.entries()) {
        const keyStr = kdesc === "str" ? texts.read(Number(k)) : formatDisplayDesc(k, kdesc, false);
        const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(item)) : item;
        out.set(keyStr, valFromDescRaw(valBits, inner));
      }
      return { tag: "map", v: out };
    }
    if (desc.startsWith("rec:")) {
      const gid = Number(desc.slice(4));
      const st = handles.get(Number(raw));
      const schema = structSchemas.get(gid);
      if (!schema) throw new Error(`missing struct schema for genus ${gid}`);
      const out = new Map();
      for (let i = 0; i < schema.fields.length; i += 1) {
        const f = schema.fields[i];
        const fraw = st.fields[i];
        if (f.opt) {
          const oh = Number(fraw);
          if (oh === 0) {
            out.set(f.wire, VAL_NULL);
          } else {
            const opt = handles.get(oh);
            if (!opt.present) {
              out.set(f.wire, VAL_NULL);
            } else {
              const innerBits = (f.desc === "f64" || f.desc === "f32") ? f64ToI64Bits(Number(opt.value)) : opt.value;
              out.set(f.wire, valFromDescRaw(innerBits, f.desc));
            }
          }
        } else {
          const innerBits = (f.desc === "f64" || f.desc === "f32") ? f64ToI64Bits(Number(fraw)) : fraw;
          out.set(f.wire, valFromDescRaw(innerBits, f.desc));
        }
      }
      const isAnon = !schema.name || schema.name.startsWith("__record_");
      return isAnon ? { tag: "map", v: out } : { tag: "map", v: out, genusId: gid };
    }
    return VAL_NULL;
  }

  function defaultValueForDesc(desc, defSpec = "") {
    if (defSpec) {
      if (defSpec.startsWith("s:") && desc === "str") {
        return { ok: true, raw: BigInt(texts.intern(unescapeSchemaField(defSpec.slice(2)))) };
      }
      if (defSpec.startsWith("b:") && desc === "bool") {
        return { ok: true, raw: defSpec === "b:1" ? 1n : 0n };
      }
      if (defSpec.startsWith("i:")) {
        const bi = BigInt(defSpec.slice(2));
        if (desc === "inf") return { ok: true, raw: BigInt(handles.alloc({ kind: "inf", value: bi })) };
        if (desc === "d64") {
          const stored = d64Store(d64Canonical(bi, 0), 3);
          return stored ? { ok: true, raw: BigInt(handles.alloc(stored)) } : { ok: false, raw: 0n };
        }
        const range = intRangeOfDesc(desc);
        if (range && bi >= range[0] && bi <= range[1]) {
          return { ok: true, raw: desc === "u64" ? BigInt.asIntN(64, bi) : bi };
        }
      }
      if ((defSpec.startsWith("d:") || defSpec.startsWith("s:")) && desc === "d64") {
        const d = d64ParseText(unescapeSchemaField(defSpec.slice(2)));
        const stored = d ? d64Store(d, 3) : null;
        return stored ? { ok: true, raw: BigInt(handles.alloc(stored)) } : { ok: false, raw: 0n };
      }
      if (defSpec.startsWith("f:") && desc === "d64") {
        const fv = i64BitsToF64(BigInt(defSpec.slice(2)));
        const d = Number.isFinite(fv) ? d64ParseText(Object.is(fv, -0) ? "0" : String(fv)) : null;
        const stored = d ? d64Store(d, 3) : null;
        return stored ? { ok: true, raw: BigInt(handles.alloc(stored)) } : { ok: false, raw: 0n };
      }
      if (defSpec.startsWith("f:") && (desc === "f64" || desc === "f32")) {
        return { ok: true, raw: BigInt.asIntN(64, BigInt(defSpec.slice(2))) };
      }
      if (defSpec === "n:" && desc.startsWith("opt:")) {
        const inner = desc.slice(4);
        return { ok: true, raw: BigInt(handles.alloc({ kind: "option", elemKind: descHostKindCode(inner), present: false, value: 0n })) };
      }
    }
    if (desc === "bool") return { ok: true, raw: 0n };
    if (desc === "str") return { ok: true, raw: BigInt(texts.intern("")) };
    if (desc === "f64" || desc === "f32") return { ok: true, raw: f64ToI64Bits(0.0) };
    if (intRangeOfDesc(desc)) return { ok: true, raw: 0n };
    if (desc === "inf") return { ok: true, raw: BigInt(handles.alloc({ kind: "inf", value: 0n })) };
    if (desc === "d64") return { ok: true, raw: BigInt(handles.alloc({ kind: "d64", num: 0n, scale: D64_STORED_SCALE })) };
    if (desc.startsWith("opt:")) {
      const inner = desc.slice(4);
      return { ok: true, raw: BigInt(handles.alloc({ kind: "option", elemKind: descHostKindCode(inner), present: false, value: 0n })) };
    }
    if (desc.startsWith("arr:")) {
      const inner = desc.slice(4);
      return { ok: true, raw: BigInt(handles.alloc({ kind: "array", elemKind: descHostKindCode(inner), items: [] })) };
    }
    if (desc.startsWith("map:")) {
      const [kdesc, inner] = splitMapDesc(desc.slice(4));
      return { ok: true, raw: BigInt(handles.alloc({ kind: "map", keyKind: descHostKindCode(kdesc), valKind: descHostKindCode(inner), ordered: false, entries: new Map() })) };
    }
    if (desc.startsWith("set:")) {
      const inner = desc.slice(4);
      return { ok: true, raw: BigInt(handles.alloc({ kind: "set", elemKind: descHostKindCode(inner), items: new Set() })) };
    }
    return { ok: false, raw: 0n };
  }

  function convertValToDesc(v, desc, strict) {
    if (desc === "none") {
      if (v.tag === "null") return { ok: true, raw: 0n };
      return { ok: false, raw: 0n };
    }
    if (desc === "val") {
      return { ok: true, raw: BigInt(handles.alloc({ kind: "value", v })) };
    }
    if (desc === "json") {
      if (!jsonValidateValue(v)) return { ok: false, raw: 0n };
      return { ok: true, raw: BigInt(handles.alloc({ kind: "json", v: cloneForJson(v) })) };
    }
    if (desc === "bool") {
      if (v.tag !== "bool") return { ok: false, raw: 0n };
      return { ok: true, raw: v.v ? 1n : 0n };
    }
    if (desc === "str") {
      if (v.tag === "string") return { ok: true, raw: BigInt(texts.intern(v.v)) };
      if (v.tag === "instant") return { ok: true, raw: BigInt(texts.intern(formatRfc3339Instant(v.v, v.precision ?? 0))) };
      return { ok: false, raw: 0n };
    }
    if (desc === "ascii") {
      if (v.tag !== "string") return { ok: false, raw: 0n };
      for (let i = 0; i < v.v.length; i += 1) {
        if (v.v.charCodeAt(i) > 0x7f) return { ok: false, raw: 0n };
      }
      return { ok: true, raw: BigInt(texts.intern(v.v)) };
    }
    if (desc === "ins" || desc.startsWith("ins:")) {
      const prec = desc.startsWith("ins:") ? Number(desc.slice(4)) : 0;
      if (v.tag === "instant") {
        const inst = { kind: "instant", nanos: instantTruncate(v.v, prec), precision: prec };
        return { ok: true, raw: BigInt(handles.alloc(inst)) };
      }
      if (v.tag === "string") {
        const inst = parseRfc3339Instant(v.v, prec);
        if (!inst) return { ok: false, raw: 0n };
        return { ok: true, raw: BigInt(handles.alloc(inst)) };
      }
      return { ok: false, raw: 0n };
    }
    if (desc === "f64" || desc === "f32") {
      if (v.tag === "float") return { ok: true, raw: f64ToI64Bits(v.v) };
      if (v.tag === "int" || v.tag === "inf") return { ok: true, raw: f64ToI64Bits(Number(v.v)) };
      return { ok: false, raw: 0n };
    }
    if (desc === "inf") {
      if (v.tag === "int" || v.tag === "inf") {
        return { ok: true, raw: BigInt(handles.alloc({ kind: "inf", value: v.v })) };
      }
      return { ok: false, raw: 0n };
    }
    if (desc === "d64") {
      let d = null;
      if (v.tag === "int" || v.tag === "inf") {
        d = d64Canonical(v.v, 0);
      } else if (v.tag === "float") {
        if (Number.isFinite(v.v)) d = d64ParseText(Object.is(v.v, -0) ? "0" : String(v.v));
      } else if (v.tag === "string") {
        d = d64ParseText(v.v);
      }
      const stored = d ? d64Store(d, 3) : null;
      return stored ? { ok: true, raw: BigInt(handles.alloc(stored)) } : { ok: false, raw: 0n };
    }
    const range = intRangeOfDesc(desc);
    if (range) {
      if (v.tag !== "int") return { ok: false, raw: 0n };
      const bi = v.v;
      if (bi < range[0] || bi > range[1]) return { ok: false, raw: 0n };
      return { ok: true, raw: desc === "u64" ? BigInt.asIntN(64, bi) : bi };
    }
    if (desc.startsWith("opt:")) {
      const inner = desc.slice(4);
      const ek = descHostKindCode(inner);
      if (v.tag === "null") {
        return { ok: true, raw: BigInt(handles.alloc({ kind: "option", elemKind: ek, present: false, value: 0n })) };
      }
      const res = convertValToDesc(v, inner, strict);
      if (!res.ok) return { ok: false, raw: 0n };
      const ov = (inner === "f64" || inner === "f32") ? i64BitsToF64(res.raw) : res.raw;
      return { ok: true, raw: BigInt(handles.alloc({ kind: "option", elemKind: ek, present: true, value: ov })) };
    }
    if (desc.startsWith("arr:")) {
      if (v.tag !== "array") return { ok: false, raw: 0n };
      const inner = desc.slice(4);
      const ek = descHostKindCode(inner);
      const items = [];
      for (const item of v.v) {
        const res = convertValToDesc(item, inner, strict);
        if (!res.ok) return { ok: false, raw: 0n };
        items.push((inner === "f64" || inner === "f32") ? i64BitsToF64(res.raw) : res.raw);
      }
      return { ok: true, raw: BigInt(handles.alloc({ kind: "array", elemKind: ek, items })) };
    }
    if (desc.startsWith("set:")) {
      if (v.tag !== "array") return { ok: false, raw: 0n };
      const inner = desc.slice(4);
      const ek = descHostKindCode(inner);
      const items = new Set();
      for (const item of v.v) {
        const res = convertValToDesc(item, inner, strict);
        if (!res.ok) return { ok: false, raw: 0n };
        const sv = (inner === "f64" || inner === "f32") ? i64BitsToF64(res.raw) : res.raw;
        items.add(sv);
      }
      return { ok: true, raw: BigInt(handles.alloc({ kind: "set", elemKind: ek, items })) };
    }
    if (desc.startsWith("map:")) {
      if (v.tag !== "map") return { ok: false, raw: 0n };
      const [kdesc, inner] = splitMapDesc(desc.slice(4));
      const kk = descHostKindCode(kdesc);
      const vk = descHostKindCode(inner);
      const entries = new Map();
      for (const [k, item] of v.v.entries()) {
        const res = convertValToDesc(item, inner, strict);
        if (!res.ok) return { ok: false, raw: 0n };
        const mv = (inner === "f64" || inner === "f32") ? i64BitsToF64(res.raw) : res.raw;
        entries.set(BigInt(texts.intern(k)), mv);
      }
      return { ok: true, raw: BigInt(handles.alloc({ kind: "map", keyKind: kk, valKind: vk, entries })) };
    }
    if (desc.startsWith("rec:")) {
      if (v.tag !== "map") return { ok: false, raw: 0n };
      const gid = Number(desc.slice(4));
      const schema = structSchemas.get(gid);
      if (!schema) return { ok: false, raw: 0n };
      const isAnon = !schema.name || schema.name.startsWith("__record_");
      if (v.genusId !== undefined && !isAnon && v.genusId !== gid) {
        return { ok: false, raw: 0n };
      }
      const fields = [];
      let fieldKinds = "";
      for (let i = 0; i < schema.fields.length; i += 1) {
        const f = schema.fields[i];
        fieldKinds += descStructFieldKind(f);
        const has = v.v.has(f.wire);
        const fval = has ? v.v.get(f.wire) : null;
        if (f.opt) {
          const ek = descHostKindCode(f.desc);
          if (!has || fval.tag === "null") {
            fields.push(handles.alloc({ kind: "option", elemKind: ek, present: false, value: 0n }));
          } else {
            const res = convertValToDesc(fval, f.desc, strict);
            if (!res.ok) return { ok: false, raw: 0n };
            const ov = (f.desc === "f64" || f.desc === "f32") ? i64BitsToF64(res.raw) : res.raw;
            fields.push(handles.alloc({ kind: "option", elemKind: ek, present: true, value: ov }));
          }
        } else if (f.desc.startsWith("opt:")) {
          if (!has || fval.tag === "null") {
            const inner = f.desc.slice(4);
            fields.push(handles.alloc({ kind: "option", elemKind: descHostKindCode(inner), present: false, value: 0n }));
          } else {
            const res = convertValToDesc(fval, f.desc, strict);
            if (!res.ok) return { ok: false, raw: 0n };
            fields.push(Number(res.raw));
          }
        } else if (!has) {
          if (strict) return { ok: false, raw: 0n };
          const def = defaultValueForDesc(f.desc, f.defSpec);
          if (!def.ok) return { ok: false, raw: 0n };
          if (f.desc === "f64" || f.desc === "f32") fields.push(i64BitsToF64(def.raw));
          else if (intRangeOfDesc(f.desc)) fields.push(def.raw);
          else fields.push(Number(def.raw));
        } else {
          const res = convertValToDesc(fval, f.desc, strict);
          if (!res.ok) return { ok: false, raw: 0n };
          if (f.desc === "f64" || f.desc === "f32") fields.push(i64BitsToF64(res.raw));
          else if (intRangeOfDesc(f.desc)) fields.push(res.raw);
          else fields.push(Number(res.raw));
        }
      }
      return { ok: true, raw: BigInt(handles.alloc({ kind: "struct", genusId: gid, fields, fieldKinds })) };
    }
    return { ok: false, raw: 0n };
  }

  function vecSpec(elem) {
    switch (elem) {
      case "f16": case "bf16": return { cls: "float", bits: 32, unsigned: false };
      case "f32": return { cls: "float", bits: 32, unsigned: false };
      case "f64": case "float": return { cls: "float", bits: 64, unsigned: false };
      case "bool": return { cls: "bool", bits: 1, unsigned: true };
      case "i8": return { cls: "int", bits: 8, unsigned: false };
      case "i16": return { cls: "int", bits: 16, unsigned: false };
      case "i32": return { cls: "int", bits: 32, unsigned: false };
      case "i64": case "int": return { cls: "int", bits: 64, unsigned: false };
      case "u8": return { cls: "int", bits: 8, unsigned: true };
      case "u16": return { cls: "int", bits: 16, unsigned: true };
      case "u32": return { cls: "int", bits: 32, unsigned: true };
      case "u64": return { cls: "int", bits: 64, unsigned: true };
      default: return { cls: "int", bits: 64, unsigned: false };
    }
  }

  function vecCheckInt(v, spec, elem) {
    const b = BigInt(v);
    if (spec.bits < 64) {
      const ok = spec.unsigned ? BigInt.asUintN(spec.bits, b) === b : BigInt.asIntN(spec.bits, b) === b;
      if (!ok) {
        const msg = `${b} does not fit in \`${elem}\``;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg} (collection element)`, 70);
      }
    } else if (spec.unsigned) {
      if (b < 0n || b > 18446744073709551615n) {
        const msg = `${b} does not fit in \`${elem}\``;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg} (collection element)`, 70);
      }
    } else {
      if (BigInt.asIntN(64, b) !== b) {
        const msg = `${b} does not fit in \`${elem}\``;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg} (collection element)`, 70);
      }
    }
    return b;
  }

  function vecCastVal(raw, spec, elem) {
    if (spec.cls === "float") {
      const n = Number(raw);
      return spec.bits === 32 ? Math.fround(n) : n;
    }
    if (spec.cls === "bool") return typeof raw === "boolean" ? raw : BigInt(raw) !== 0n;
    const b = typeof raw === "boolean" ? (raw ? 1n : 0n) : (typeof raw === "number" ? BigInt(Math.trunc(raw)) : BigInt(raw));
    const norm = spec.unsigned && spec.bits === 64 && b < 0n ? BigInt.asUintN(64, b) : b;
    return vecCheckInt(norm, spec, elem);
  }

  function vecIndex(v, r, c) {
    if (v.kind === "vector") {
      if (c < 0 || c >= v.cols) {
        const msg = `vector index ${c} outside 0‥${v.cols}`;
        if (raiseHostError(msg)) return -1;
        throw faberError(msg, `error[ERR019]: ${msg}`, 70);
      }
      return c;
    }
    if (r < 0 || r >= v.rows || c < 0 || c >= v.cols) {
      const msg = `matrix index [${r}, ${c}] outside [${v.rows}, ${v.cols}]`;
      if (raiseHostError(msg)) return -1;
      throw faberError(msg, `error[ERR019]: ${msg}`, 70);
    }
    return r * v.cols + c;
  }

  function vecSwizzleIdx(ch) {
    switch (ch) {
      case "x": case "r": return 0;
      case "y": case "g": return 1;
      case "z": case "b": return 2;
      case "w": case "a": return 3;
      default: return -1;
    }
  }

  function vecFloorDiv(x, y) {
    if (y === 0n) {
      if (raiseHostError("integer division failed")) return 0n;
      throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
    }
    const q = x / y;
    const r = x % y;
    return r !== 0n && (r < 0n) !== (y < 0n) ? q - 1n : q;
  }

  function vecFloorRem(x, y) {
    if (y === 0n) {
      if (raiseHostError("integer division failed")) return 0n;
      throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
    }
    const r = x % y;
    return r !== 0n && (r < 0n) !== (y < 0n) ? r + y : r;
  }

  function vecLaneBinop(op, x, y, outSpec, inSpec, elem) {
    if (op === "and") return Boolean(x) && Boolean(y);
    if (op === "or") return Boolean(x) || Boolean(y);
    if (op === "lt" || op === "lt-eq" || op === "le" || op === "gt" || op === "gt-eq" || op === "ge" || op === "lane-eq" || op === "lane-ne") {
      const a = inSpec.cls === "float" ? Number(x) : inSpec.cls === "bool" ? (x ? 1n : 0n) : BigInt(x);
      const b = inSpec.cls === "float" ? Number(y) : inSpec.cls === "bool" ? (y ? 1n : 0n) : BigInt(y);
      if (op === "lt") return a < b;
      if (op === "lt-eq" || op === "le") return a <= b;
      if (op === "gt") return a > b;
      if (op === "gt-eq" || op === "ge") return a >= b;
      if (op === "lane-eq") return a === b;
      return a !== b;
    }
    if (op === "true-div") {
      const r = Number(x) / Number(y);
      return outSpec.bits === 32 ? Math.fround(r) : r;
    }
    if (outSpec.cls === "float") {
      const a = Number(x), b = Number(y);
      let r = 0;
      if (op === "add" || op === "addita") r = a + b;
      else if (op === "sub" || op === "subtracta") r = a - b;
      else if (op === "mul" || op === "multiplicata" || op === "hadamard") r = a * b;
      else if (op === "div" || op === "divisa" || op === "floor-div" || op === "hadamard-div") r = a / b;
      else if (op === "mod" || op === "rem") {
        const rest = a % b;
        r = rest !== 0 && (rest < 0) !== (b < 0) ? rest + b : rest;
      } else if (op === "maximus" || op === "max") r = a >= b ? a : b;
      else if (op === "minimus" || op === "min") r = a <= b ? a : b;
      return outSpec.bits === 32 ? Math.fround(r) : r;
    }
    const a = BigInt(x), b = BigInt(y);
    if (op === "add" || op === "addita") return vecCheckInt(a + b, outSpec, elem);
    if (op === "sub" || op === "subtracta") return vecCheckInt(a - b, outSpec, elem);
    if (op === "mul" || op === "multiplicata" || op === "hadamard") return vecCheckInt(a * b, outSpec, elem);
    if (op === "div" || op === "divisa" || op === "floor-div" || op === "hadamard-div") return vecCheckInt(vecFloorDiv(a, b), outSpec, elem);
    if (op === "mod" || op === "rem") return vecCheckInt(vecFloorRem(a, b), outSpec, elem);
    if (op === "maximus" || op === "max") return a >= b ? a : b;
    if (op === "minimus" || op === "min") return a <= b ? a : b;
    return a;
  }

  function vecLaneUnary(op, x, spec, elem) {
    if (op === "not") return !Boolean(x);
    if (spec.cls === "float") {
      const a = Number(x);
      let r = a;
      switch (op) {
        case "neg": r = -a; break;
        case "abs": r = Math.abs(a); break;
        case "sqrt": case "radix": r = Math.sqrt(a); break;
        case "rsqrt": r = 1 / Math.sqrt(a); break;
        case "exp": r = Math.exp(a); break;
        case "exp2": r = Math.pow(2, a); break;
        case "expm1": r = Math.expm1(a); break;
        case "ln": case "log": r = Math.log(a); break;
        case "log2": r = Math.log2(a); break;
        case "log10": r = Math.log10(a); break;
        case "log1p": r = Math.log1p(a); break;
        case "sin": r = Math.sin(a); break;
        case "cos": r = Math.cos(a); break;
        case "tan": r = Math.tan(a); break;
        case "asin": r = Math.asin(a); break;
        case "acos": r = Math.acos(a); break;
        case "atan": r = Math.atan(a); break;
        case "sinh": r = Math.sinh(a); break;
        case "cosh": r = Math.cosh(a); break;
        case "tanh": r = Math.tanh(a); break;
        case "asinh": r = Math.asinh(a); break;
        case "acosh": r = Math.acosh(a); break;
        case "atanh": r = Math.atanh(a); break;
        case "floor": r = Math.floor(a); break;
        case "ceiling": case "ceil": r = Math.ceil(a); break;
        case "round": r = Math.round(a); break;
        case "trunc": case "truncate": r = Math.trunc(a); break;
        case "cbrt": r = Math.cbrt(a); break;
        case "sign": case "signum": r = Math.sign(a); break;
        default: break;
      }
      return spec.bits === 32 ? Math.fround(r) : r;
    }
    const a = BigInt(x);
    if (op === "neg") return vecCheckInt(-a, spec, elem);
    if (op === "abs") return vecCheckInt(a < 0n ? -a : a, spec, elem);
    if (op === "sign" || op === "signum") return a < 0n ? -1n : a > 0n ? 1n : 0n;
    return a;
  }

  function vecMatmul(a, b, outElem) {
    if (!a || !b) {
      const msg = "matmul requires vector or matrix operands";
      if (raiseHostError(msg)) return 0n;
      throw faberError(msg, `error[ERR019]: ${msg}`, 70);
    }
    const elem = outElem || a.elem;
    const spec = vecSpec(elem);
    const isF = spec.cls === "float";
    const f32 = isF && spec.bits === 32;
    if (a.kind === "matrix" && b.kind === "matrix") {
      if (a.cols !== b.rows) {
        const msg = `matrix dimension mismatch for matmul: [${a.rows}, ${a.cols}] * [${b.rows}, ${b.cols}]`;
        if (raiseHostError(msg)) return 0n;
        throw faberError(msg, `error[ERR019]: ${msg}`, 70);
      }
      const M = a.rows, K = a.cols, N = b.cols;
      const items = new Array(M * N);
      for (let r = 0; r < M; r += 1) {
        for (let c = 0; c < N; c += 1) {
          if (isF) {
            let acc = 0;
            for (let k = 0; k < K; k += 1) acc += Number(a.items[r * K + k]) * Number(b.items[k * N + c]);
            items[r * N + c] = f32 ? Math.fround(acc) : acc;
          } else {
            let acc = 0n;
            for (let k = 0; k < K; k += 1) acc += BigInt(a.items[r * K + k]) * BigInt(b.items[k * N + c]);
            items[r * N + c] = vecCheckInt(acc, spec, elem);
          }
        }
      }
      return BigInt(handles.alloc({ kind: "matrix", rows: M, cols: N, elem, items }));
    }
    if (a.kind === "matrix" && b.kind === "vector") {
      if (a.cols !== b.cols) {
        const msg = `matrix-vector dimension mismatch for matmul: [${a.rows}, ${a.cols}] * [${b.cols}]`;
        if (raiseHostError(msg)) return 0n;
        throw faberError(msg, `error[ERR019]: ${msg}`, 70);
      }
      const M = a.rows, K = a.cols;
      const items = new Array(M);
      for (let r = 0; r < M; r += 1) {
        if (isF) {
          let acc = 0;
          for (let k = 0; k < K; k += 1) acc += Number(a.items[r * K + k]) * Number(b.items[k]);
          items[r] = f32 ? Math.fround(acc) : acc;
        } else {
          let acc = 0n;
          for (let k = 0; k < K; k += 1) acc += BigInt(a.items[r * K + k]) * BigInt(b.items[k]);
          items[r] = vecCheckInt(acc, spec, elem);
        }
      }
      return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: M, elem, items }));
    }
    if (a.kind === "vector" && b.kind === "matrix") {
      if (a.cols !== b.rows) {
        const msg = `vector-matrix dimension mismatch for matmul: [${a.cols}] * [${b.rows}, ${b.cols}]`;
        if (raiseHostError(msg)) return 0n;
        throw faberError(msg, `error[ERR019]: ${msg}`, 70);
      }
      const K = a.cols, N = b.cols;
    const items = new Array(N);
    for (let c = 0; c < N; c += 1) {
      if (isF) {
        let acc = 0;
        for (let k = 0; k < K; k += 1) acc += Number(a.items[k]) * Number(b.items[k * N + c]);
        items[c] = f32 ? Math.fround(acc) : acc;
      } else {
        let acc = 0n;
        for (let k = 0; k < K; k += 1) acc += BigInt(a.items[k]) * BigInt(b.items[k * N + c]);
        items[c] = vecCheckInt(acc, spec, elem);
      }
    }
      return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: N, elem, items }));
    }
    const msg = `invalid operands for matmul: ${a.kind} * ${b.kind}`;
    if (raiseHostError(msg)) return 0n;
    throw faberError(msg, `error[ERR019]: ${msg}`, 70);
  }

  function vecDet(m) {
    const n = m.rows;
    const a = m.items.map(Number);
    if (n === 1) return a[0];
    if (n === 2) return a[0] * a[3] - a[1] * a[2];
    const mat = [];
    for (let r = 0; r < n; r += 1) mat.push(a.slice(r * n, (r + 1) * n));
    let det = 1;
    for (let i = 0; i < n; i += 1) {
      let piv = i;
      for (let r = i + 1; r < n; r += 1) if (Math.abs(mat[r][i]) > Math.abs(mat[piv][i])) piv = r;
      if (Math.abs(mat[piv][i]) === 0) return 0;
      if (piv !== i) { [mat[i], mat[piv]] = [mat[piv], mat[i]]; det = -det; }
      det *= mat[i][i];
      for (let r = i + 1; r < n; r += 1) {
        const f = mat[r][i] / mat[i][i];
        for (let c = i; c < n; c += 1) mat[r][c] -= f * mat[i][c];
      }
    }
    return det;
  }

  function vecInverseOption(m) {
    const n = m.rows;
    const aug = [];
    for (let r = 0; r < n; r += 1) {
      const row = new Array(2 * n).fill(0);
      for (let c = 0; c < n; c += 1) row[c] = Number(m.items[r * n + c]);
      row[n + r] = 1;
      aug.push(row);
    }
    for (let i = 0; i < n; i += 1) {
      let piv = i;
      for (let r = i + 1; r < n; r += 1) if (Math.abs(aug[r][i]) > Math.abs(aug[piv][i])) piv = r;
      if (Math.abs(aug[piv][i]) < 1e-12) {
        return handles.alloc({ kind: "option", elemKind: 3, present: false, value: 0n });
      }
      if (piv !== i) [aug[i], aug[piv]] = [aug[piv], aug[i]];
      const diag = aug[i][i];
      for (let c = 0; c < 2 * n; c += 1) aug[i][c] /= diag;
      for (let r = 0; r < n; r += 1) {
        if (r === i) continue;
        const f = aug[r][i];
        for (let c = 0; c < 2 * n; c += 1) aug[r][c] -= f * aug[i][c];
      }
    }
    const spec = vecSpec(m.elem);
    const items = new Array(n * n);
    for (let r = 0; r < n; r += 1) {
      for (let c = 0; c < n; c += 1) {
        items[r * n + c] = spec.bits === 32 ? Math.fround(aug[r][n + c]) : aug[r][n + c];
      }
    }
    const invH = handles.alloc({ kind: "matrix", rows: n, cols: n, elem: m.elem, items });
    return handles.alloc({ kind: "option", elemKind: 3, present: true, value: BigInt(invH) });
  }

  function formatDisplayDesc(raw, desc, quoteStrings) {
    if (desc === "d64") return d64FormatPlain(handles.get(Number(raw)));
    if (desc === "none") {
      if (raw !== 0n && raw !== 0) {
        const h = handles.tryGet(Number(raw));
        if (h?.kind === "d64") return d64FormatPlain(h);
      }
      return displayTokens.none;
    }
    if (desc === "bool") return Number(raw) !== 0 ? displayTokens.true : displayTokens.false;
    if (desc === "str") {
      const s = texts.read(Number(raw));
      return quoteStrings ? jsonEscapeString(s) : s;
    }
    if (desc === "f64" || desc === "f32") return formatFloat(i64BitsToF64(raw));
    if (desc === "inf") return handles.get(Number(raw)).value.toString();
    if (desc === "ins" || desc.startsWith("ins:")) {
      const ins = handles.get(Number(raw));
      return formatRfc3339Instant(ins.nanos, ins.precision);
    }
    if (desc === "val" || desc === "json") {
      const v = getValueObj(Number(raw));
      if (quoteStrings && desc === "json" && v.tag === "string") return jsonEscapeString(v.v);
      return valToCompactString(v, displayTokens);
    }
    if (intRangeOfDesc(desc)) {
      const bi = BigInt(raw);
      const bw = parseBitsDescWidth(desc);
      if (bw > 0) {
        const digits = Math.max(1, Math.ceil(bw / 4));
        return "0x" + BigInt.asUintN(bw, bi).toString(16).padStart(digits, "0");
      }
      return (desc === "u64" ? BigInt.asUintN(64, bi) : bi).toString();
    }
    if (desc.startsWith("opt:")) {
      const h = Number(raw);
      if (h === 0) return displayTokens.none;
      const opt = handles.get(h);
      const inner = desc.slice(4);
      if (opt.kind !== "option") {
        return formatDisplayDesc(raw, inner, quoteStrings);
      }
      if (!opt.present) return displayTokens.none;
      const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(opt.value)) : opt.value;
      return formatDisplayDesc(valBits, inner, quoteStrings);
    }
    if (desc.startsWith("arr:")) {
      const inner = desc.slice(4);
      const arr = handles.get(Number(raw));
      return "[" + arr.items.map((item) => {
        const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(item)) : item;
        return formatDisplayDesc(valBits, inner, true);
      }).join(", ") + "]";
    }
    if (desc.startsWith("set:")) {
      const inner = desc.slice(4);
      const s = handles.get(Number(raw));
      return "[" + Array.from(s.items).map((item) => {
        const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(item)) : item;
        return formatDisplayDesc(valBits, inner, true);
      }).join(", ") + "]";
    }
    if (desc.startsWith("map:")) {
      const [kdesc, inner] = splitMapDesc(desc.slice(4));
      const mp = handles.get(Number(raw));
      const pairs = Array.from(mp.entries.entries()).map(([k, item]) => {
        const kBits = (kdesc === "f64" || kdesc === "f32") ? f64ToI64Bits(Number(k)) : k;
        const displayKey = formatDisplayDesc(kBits, kdesc, true);
        const sortKey = kdesc === "str" ? texts.read(Number(k)) : displayKey;
        const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(item)) : item;
        return [sortKey, displayKey, formatDisplayDesc(valBits, inner, true)];
      });
      if (!mp.ordered) pairs.sort((a, b) => utf8Cmp(a[0], b[0]));
      return "{" + pairs.map(([, dk, vs]) => `${dk}: ${vs}`).join(", ") + "}";
    }
    if (desc.startsWith("rec:")) {
      const gid = Number(desc.slice(4));
      const st = handles.get(Number(raw));
      const schema = structSchemas.get(gid);
      if (!schema) return `Record#${gid}`;
      const isAnon = !schema.name || schema.name.startsWith("__record_");
      if (schema.fields.length === 0) return isAnon ? "{}" : `${schema.name} {}`;
      const parts = [];
      for (let i = 0; i < schema.fields.length; i += 1) {
        const f = schema.fields[i];
        const fdesc = f.opt ? `opt:${f.desc}` : f.desc;
        const fraw = st.fields[i];
        const bits = (fdesc === "f64" || fdesc === "f32") ? f64ToI64Bits(Number(fraw)) : fraw;
        parts.push(`${f.name} = ${formatDisplayDesc(bits, fdesc, true)}`);
      }
      return isAnon ? `{ ${parts.join(", ")} }` : `${schema.name} { ${parts.join(", ")} }`;
    }
    if (desc === "enum") {
      const st = handles.get(Number(raw));
      const schema = structSchemas.get(st.genusId);
      if (!schema) return `Enum#${st.genusId}`;
      const displayName = schema.name.replace("::", ".");
      if (schema.fields.length === 0) return displayName;
      const parts = [];
      for (let i = 0; i < schema.fields.length; i += 1) {
        const f = schema.fields[i];
        const fdesc = f.opt ? `opt:${f.desc}` : f.desc;
        const fraw = st.fields[i];
        const bits = (fdesc === "f64" || fdesc === "f32") ? f64ToI64Bits(Number(fraw)) : fraw;
        parts.push(`${f.name} = ${formatDisplayDesc(bits, fdesc, true)}`);
      }
      return `${displayName} { ${parts.join(", ")} }`;
    }
    if (desc.startsWith("tup[") && desc.endsWith("]")) {
      const tup = handles.get(Number(raw));
      const parts = [];
      const inner = desc.slice(4, -1);
      let depth = 0;
      let start = 0;
      const elems = [];
      for (let i = 0; i < inner.length; i += 1) {
        const ch = inner[i];
        if (ch === "[") depth += 1;
        else if (ch === "]") depth -= 1;
        else if (ch === "," && depth === 0) {
          elems.push(inner.slice(start, i));
          start = i + 1;
        }
      }
      if (inner.length > start) elems.push(inner.slice(start));
      for (let i = 0; i < elems.length; i += 1) {
        parts.push(formatDisplayDesc(tup.items[i], elems[i], true));
      }
      return `${displayTokens.tuple} [${parts.join(", ")}]`;
    }
    if (desc === "cplx") {
      const c = handles.get(Number(raw));
      const negIm = c.im < 0 || Object.is(c.im, -0);
      const imAbs = negIm ? -c.im : c.im;
      return `${formatFloat(c.re)} ${negIm ? "-" : "+"} ${formatFloat(imAbs)}i`;
    }
    if (desc.startsWith("que:") || desc.startsWith("stk:") || desc.startsWith("hep:")) {
      const inner = desc.slice(4);
      const col = handles.get(Number(raw));
      return "[" + col.items.map((item) => {
        const valBits = (inner === "f64" || inner === "f32") ? f64ToI64Bits(Number(item)) : item;
        return formatDisplayDesc(valBits, inner, true);
      }).join(", ") + "]";
    }
    if (desc === "rng") {
      const r = handles.get(Number(raw));
      return `${r.start}${r.inclusive ? "…" : "‥"}${r.end}`;
    }
    return "";
  }

  function withFaberError(err, faberStderr, faberExitCode = 70) {
    err.faberStderr = faberStderr;
    err.faberExitCode = faberExitCode;
    return err;
  }

  function faberError(message, faberStderr, faberExitCode = 70) {
    return withFaberError(new Error(message), faberStderr, faberExitCode);
  }

  function faberRangeError(message, faberStderr, faberExitCode = 70) {
    return withFaberError(new RangeError(message), faberStderr, faberExitCode);
  }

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
    if (a?.kind === "d64" && b?.kind === "d64") {
      const [x, y] = d64Align(a, b);
      return x === y ? 1 : 0;
    }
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
      if (a.ordered || b.ordered) {
        const ae = Array.from(a.entries.entries());
        const be = Array.from(b.entries.entries());
        for (let i = 0; i < ae.length; i += 1) {
          if (!elemEq(a.keyKind, ae[i][0], be[i][0])) return 0;
          if (!elemEq(a.valKind, ae[i][1], be[i][1])) return 0;
        }
        return 1;
      }
      for (const [k, v] of a.entries.entries()) {
        if (!b.entries.has(k)) return 0;
        if (!elemEq(a.valKind, v, b.entries.get(k))) return 0;
      }
      return 1;
    }
    if (a?.kind === "set" && b?.kind === "set") {
      if (a.elemKind === 3 || a.elemKind === 5) {
        const hasVal = (set, target) => {
          if (set.items.has(target)) return true;
          for (const candidate of set.items) {
            if (elemEq(a.elemKind, target, candidate)) return true;
          }
          return false;
        };
        for (const item of a.items) if (!hasVal(b, item)) return 0;
        for (const item of b.items) if (!hasVal(a, item)) return 0;
        return 1;
      }
      if (a.items.size !== b.items.size) return 0;
      for (const item of a.items) {
        if (!b.items.has(item)) return 0;
      }
      return 1;
    }
    if (a?.kind === "instant" && b?.kind === "instant") return a.nanos === b.nanos && a.precision === b.precision ? 1 : 0;
    if (a?.kind === "value" && b?.kind === "value") return valEqual(a.v, b.v) ? 1 : 0;
    if (a?.kind === "json" && b?.kind === "json") return valEqual(a.v, b.v) ? 1 : 0;
    if (a?.kind === "complex" && b?.kind === "complex") {
      return a.re === b.re && a.im === b.im ? 1 : 0;
    }
    if ((a?.kind === "vector" || a?.kind === "matrix") && a.kind === b?.kind) {
      if (a.rows !== b.rows || a.cols !== b.cols || a.items.length !== b.items.length) return 0;
      for (let i = 0; i < a.items.length; i += 1) {
        if (a.items[i] !== b.items[i]) return 0;
      }
      return 1;
    }
    if (a?.kind === "tuple" && b?.kind === "tuple") {
      if (a.items.length !== b.items.length) return 0;
      for (let i = 0; i < a.items.length; i += 1) {
        const ak = a.kinds[i];
        if (ak === 2) {
          if (i64BitsToF64(a.items[i]) !== i64BitsToF64(b.items[i])) return 0;
        } else if (!elemEq(ak, a.items[i], b.items[i])) {
          return 0;
        }
      }
      return 1;
    }
    if ((a?.kind === "queue" && b?.kind === "queue") || (a?.kind === "stack" && b?.kind === "stack")) {
      if (a.items.length !== b.items.length) return 0;
      for (let i = 0; i < a.items.length; i += 1) {
        if (!elemEq(a.elemKind, a.items[i], b.items[i])) return 0;
      }
      return 1;
    }
    if (a?.kind === "heap" && b?.kind === "heap") {
      if (a.desc !== b.desc || a.cmpKind !== b.cmpKind || a.items.length !== b.items.length) return 0;
      const cmp = (x, y) => {
        if (a.cmpKind === 1) return cmpFloatTotal(Number(x), Number(y));
        if (a.cmpKind === 2) return utf8Cmp(texts.read(Number(x)), texts.read(Number(y)));
        return x < y ? -1 : x > y ? 1 : 0;
      };
      const sa = a.items.slice().sort(cmp);
      const sb = b.items.slice().sort(cmp);
      for (let i = 0; i < sa.length; i += 1) {
        if (!elemEq(a.elemKind, sa[i], sb[i])) return 0;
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

  function cloneElem(raw, seen) {
    if (typeof raw === "number") {
      if (!Number.isInteger(raw) || raw <= 0) return raw;
      return cloneHandle(raw, seen);
    }
    if (typeof raw === "bigint") {
      if (raw <= 0n) return raw;
      const id = Number(raw);
      if (!Number.isSafeInteger(id)) return raw;
      const next = cloneHandle(id, seen);
      return next === id ? raw : BigInt(next);
    }
    return raw;
  }

  function cloneHandle(h, seen = new Map()) {
    if (!Number.isInteger(h) || h <= 0) return h;
    if (seen.has(h)) return seen.get(h);
    const obj = handles.tryGet(h);
    if (!obj) return h;
    if (obj.kind === "array") {
      const out = { kind: "array", elemKind: obj.elemKind, items: [] };
      if (typeof obj.cap === "number" && obj.cap >= 0) out.cap = obj.cap;
      const newH = handles.alloc(out);
      seen.set(h, newH);
      out.items = obj.elemKind === 3 ? obj.items.map((x) => cloneElem(x, seen)) : obj.items.slice();
      return newH;
    }
    if (obj.kind === "queue" || obj.kind === "stack") {
      const out = { kind: obj.kind, elemKind: obj.elemKind, cap: obj.cap, items: [] };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      out.items = obj.elemKind === 3 ? obj.items.map((x) => cloneElem(x, seen)) : obj.items.slice();
      return newH;
    }
    if (obj.kind === "heap") {
      const out = { kind: "heap", elemKind: obj.elemKind, cmpKind: obj.cmpKind, cap: obj.cap, desc: obj.desc, items: [] };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      out.items = obj.elemKind === 3 ? obj.items.map((x) => cloneElem(x, seen)) : obj.items.slice();
      return newH;
    }
    if (obj.kind === "map") {
      const entries = new Map();
      const out = { kind: "map", keyKind: obj.keyKind, valKind: obj.valKind, ordered: Boolean(obj.ordered), entries };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      for (const [k, v] of obj.entries) {
        const nv = obj.valKind === 3 ? cloneElem(v, seen) : v;
        entries.set(k, nv);
      }
      return newH;
    }
    if (obj.kind === "set") {
      const items = new Set();
      const out = { kind: "set", elemKind: obj.elemKind, items };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      for (const item of obj.items) {
        items.add(obj.elemKind === 3 ? cloneElem(item, seen) : item);
      }
      return newH;
    }
    if (obj.kind === "struct") {
      const out = { kind: "struct", genusId: obj.genusId, fields: obj.fields.slice(), fieldKinds: obj.fieldKinds };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      if (obj.fieldKinds) {
        for (let i = 0; i < out.fields.length; i += 1) {
          if (obj.fieldKinds[i] === "h") {
            out.fields[i] = cloneElem(out.fields[i], seen);
          }
        }
      }
      return newH;
    }
    if (obj.kind === "tuple") {
      const out = { kind: "tuple", items: obj.items.slice(), kinds: obj.kinds.slice() };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      for (let i = 0; i < out.items.length; i += 1) {
        if (out.kinds[i] === 3) {
          out.items[i] = cloneElem(out.items[i], seen);
        }
      }
      return newH;
    }
    if (obj.kind === "vector" || obj.kind === "matrix") {
      const out = { kind: obj.kind, rows: obj.rows, cols: obj.cols, elem: obj.elem, items: obj.items.slice() };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      return newH;
    }
    if (obj.kind === "option") {
      if (!obj.present || obj.elemKind !== 3) return h;
      const cloned = cloneElem(obj.value, seen);
      if (cloned === obj.value) return h;
      const out = { kind: "option", elemKind: obj.elemKind, present: true, value: cloned };
      const newH = handles.alloc(out);
      seen.set(h, newH);
      return newH;
    }
    return h;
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

  function marshalScalarOrHandleToJs(desc, rawVal) {
    if (!desc || desc.k === "void" || desc.k === "none") return desc?.k === "none" ? null : undefined;
    switch (desc.k) {
      case "int": {
        const b = BigInt(rawVal);
        return b >= BigInt(Number.MIN_SAFE_INTEGER) && b <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(b) : b;
      }
      case "word": {
        const b = BigInt.asUintN(desc.w, BigInt(rawVal));
        return b >= BigInt(Number.MIN_SAFE_INTEGER) && b <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(b) : b;
      }
      case "float":
        return typeof rawVal === "bigint" ? f64BitsToNumber(rawVal) : Number(rawVal);
      case "bool":
        return Number(rawVal) !== 0;
      case "str":
        return texts.read(Number(rawVal));
      case "inf":
        return handles.get(Number(rawVal)).value;
      case "wide":
        return unpackWide(BigInt(rawVal));
      case "list": {
        const arr = handles.get(Number(rawVal));
        return arr.items.map((x) => marshalScalarOrHandleToJs(desc.ek, x));
      }
      case "map": {
        const m = handles.get(Number(rawVal));
        const out = new Map();
        for (const [k, v] of m.entries.entries()) {
          out.set(marshalScalarOrHandleToJs(desc.kk, k), marshalScalarOrHandleToJs(desc.vk, v));
        }
        return out;
      }
      case "set": {
        const s = handles.get(Number(rawVal));
        const out = new Set();
        for (const item of s.items) {
          out.add(marshalScalarOrHandleToJs(desc.ek, item));
        }
        return out;
      }
      case "opt": {
        const h = Number(rawVal);
        if (h === 0) return null;
        const opt = handles.get(h);
        if (!opt.present) return null;
        return marshalScalarOrHandleToJs(desc.ek, opt.value);
      }
      case "struct": {
        const s = handles.get(Number(rawVal));
        const out = {};
        for (let i = 0; i < desc.f.length; i += 1) {
          const [fname, fdesc] = desc.f[i];
          out[fname] = marshalScalarOrHandleToJs(fdesc, s.fields[i]);
        }
        return out;
      }
      default:
        return handles.tryGet(Number(rawVal)) ?? rawVal;
    }
  }

  function marshalJsToContainerVal(desc, jsVal) {
    if (!desc || desc.k === "void" || desc.k === "none") return 0n;
    switch (desc.k) {
      case "int":
        return BigInt.asIntN(64, typeof jsVal === "bigint" ? jsVal : BigInt(Math.trunc(Number(jsVal ?? 0))));
      case "word": {
        const v = typeof jsVal === "bigint" ? jsVal : BigInt(Math.trunc(Number(jsVal ?? 0)));
        return BigInt.asUintN(desc.w, v);
      }
      case "float":
        return Number(jsVal ?? 0);
      case "bool":
        return jsVal ? 1n : 0n;
      case "str":
        return BigInt(texts.intern(jsVal == null ? "" : String(jsVal)));
      case "inf": {
        const v = typeof jsVal === "bigint" ? jsVal : BigInt(jsVal ?? 0);
        return BigInt(handles.alloc({ kind: "inf", value: v }));
      }
      case "wide": {
        const v = typeof jsVal === "bigint" ? jsVal : BigInt(jsVal ?? 0);
        return packWide(v, desc.w || 128);
      }
      case "list": {
        const items =
          Array.isArray(jsVal) || ArrayBuffer.isView(jsVal)
            ? Array.from(jsVal, (x) => marshalJsToContainerVal(desc.ek, x))
            : [];
        return BigInt(handles.alloc({ kind: "array", elemKind: desc.hc, items }));
      }
      case "map": {
        const entries = new Map();
        if (jsVal instanceof Map) {
          for (const [k, v] of jsVal.entries()) {
            entries.set(marshalJsToContainerVal(desc.kk, k), marshalJsToContainerVal(desc.vk, v));
          }
        } else if (jsVal && typeof jsVal === "object") {
          for (const [k, v] of Object.entries(jsVal)) {
            const rawKey = desc.kk.k === "int" || desc.kk.k === "word" ? BigInt(k) : desc.kk.k === "bool" ? k === "true" : desc.kk.k === "float" ? Number(k) : k;
            entries.set(marshalJsToContainerVal(desc.kk, rawKey), marshalJsToContainerVal(desc.vk, v));
          }
        }
        return BigInt(handles.alloc({ kind: "map", keyKind: desc.khc, valKind: desc.vhc, entries }));
      }
      case "set": {
        const items = new Set();
        if (jsVal instanceof Set || Array.isArray(jsVal) || ArrayBuffer.isView(jsVal)) {
          for (const x of jsVal) {
            items.add(marshalJsToContainerVal(desc.ek, x));
          }
        }
        return BigInt(handles.alloc({ kind: "set", elemKind: desc.hc, items }));
      }
      case "opt": {
        if (jsVal == null) {
          return BigInt(handles.alloc({ kind: "option", elemKind: desc.hc, present: false, value: 0n }));
        }
        const inner = marshalJsToContainerVal(desc.ek, jsVal);
        return BigInt(handles.alloc({ kind: "option", elemKind: desc.hc, present: true, value: inner }));
      }
      case "struct": {
        const obj = jsVal && typeof jsVal === "object" ? jsVal : {};
        const fields = desc.f.map(([fname, fdesc]) => marshalJsToStructField(fdesc, obj[fname]));
        return BigInt(handles.alloc({ kind: "struct", genusId: desc.g, fields, fieldKinds: desc.fk || null }));
      }
      default:
        return 0n;
    }
  }

  function marshalJsToStructField(desc, jsVal) {
    if (!desc) return 0;
    if (desc.k === "int") return BigInt.asIntN(64, typeof jsVal === "bigint" ? jsVal : BigInt(Math.trunc(Number(jsVal ?? 0))));
    if (desc.k === "word") {
      const v = typeof jsVal === "bigint" ? jsVal : BigInt(Math.trunc(Number(jsVal ?? 0)));
      return BigInt.asIntN(64, BigInt.asUintN(desc.w, v));
    }
    if (desc.k === "float") return Number(jsVal ?? 0);
    if (desc.k === "wide") {
      const v = typeof jsVal === "bigint" ? jsVal : BigInt(jsVal ?? 0);
      return packWide(v, desc.w || 128);
    }
    return Number(marshalJsToContainerVal(desc, jsVal));
  }

  function marshalJsToI64Result(desc, jsVal) {
    if (!desc || desc.k === "void" || desc.k === "none") return 0n;
    if (desc.k === "float") {
      const buf = new ArrayBuffer(8);
      new DataView(buf).setFloat64(0, Number(jsVal ?? 0), true);
      return new DataView(buf).getBigInt64(0, true);
    }
    if (desc.k === "int" || desc.k === "word" || desc.k === "wide") {
      return marshalJsToContainerVal(desc, jsVal);
    }
    return BigInt(Number(marshalJsToContainerVal(desc, jsVal)));
  }

  function dispatchHostRouteValue(routeH, opener, routeNameOverride = null) {
    const route = routeNameOverride ?? texts.read(routeH);
    if (route === "runtime:echo") return opener;
    const handler = routeTable && Object.prototype.hasOwnProperty.call(routeTable, route)
      ? routeTable[route]
      : null;
    if (typeof handler !== "function") {
      throw new Error(`host route not implemented: ${route}`);
    }
    return handler(opener, activeAnswer ?? answer);
  }

  function writeRawStdout(text) {
    const s = String(text);
    if (activeIo && typeof activeIo.writeStdout === "function") {
      activeIo.writeStdout(s);
      return;
    }
    if (typeof activeOnStdout === "function") {
      activeOnStdout(s);
      return;
    }
    stdoutPartial += s;
    let idx = stdoutPartial.indexOf("\n");
    while (idx >= 0) {
      activeOnDiagnostic(stdoutPartial.slice(0, idx));
      stdoutPartial = stdoutPartial.slice(idx + 1);
      idx = stdoutPartial.indexOf("\n");
    }
  }

  function writeRawStderr(text) {
    const s = String(text);
    if (activeIo && typeof activeIo.writeStderr === "function") {
      activeIo.writeStderr(s);
      return;
    }
    if (typeof activeOnStderr === "function") {
      activeOnStderr(s);
      return;
    }
    stderrPartial += s;
    let idx = stderrPartial.indexOf("\n");
    while (idx >= 0) {
      stderrPartial = stderrPartial.slice(idx + 1);
      idx = stderrPartial.indexOf("\n");
    }
  }

  function emitLine(line) {
    const s = String(line);
    if ((activeIo && typeof activeIo.writeStdout === "function") || typeof activeOnStdout === "function") {
      writeRawStdout(`${s}\n`);
      return;
    }
    if (stdoutPartial.length > 0) {
      const combined = stdoutPartial + s;
      stdoutPartial = "";
      activeOnDiagnostic(combined);
      return;
    }
    activeOnDiagnostic(s);
  }

  // Keep common widened intermediates inline. Odd i64 values are handles,
  // even ones carry a signed 63-bit integer. Negative width encodes unsigned-bits(-width).
  function packWide(value, width) {
    const v = width < 0 ? BigInt.asUintN(-width, value) : BigInt.asIntN(width, value);
    if (BigInt.asIntN(63, v) === v) return v << 1n;
    return (BigInt(handles.alloc({ kind: "wide", value: v })) << 1n) | 1n;
  }

  function finishWide(value, width) {
    if (width === 0) {
      if (BigInt.asIntN(64, value) !== value) {
        const msg = `${value} does not fit in \`i64\``;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg} (integer overflow)`, 70);
      }
      return value;
    }
    return packWide(value, width);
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
      if (!cond) throw faberError("faber assertion failed", "abort: assertion failed", 70);
    },
    __faber_rt_v1_assert_message(cond, msgH) {
      if (!cond) {
        const msg = texts.read(msgH);
        throw faberError(`faber assertion failed: ${msg}`, `abort: ${msg}`, 70);
      }
    },
    __faber_rt_v1_trap(msgH, kind) {
      const msg = texts.read(msgH);
      let line;
      if (msg === "range step must be positive") {
        line = "error[ERR028]: range step must be positive";
      } else if (msg === "interval bounds must be monotonic (start ≼ end)") {
        line = "error[ERR030]: interval bounds must be monotonic (start ≼ end)";
      } else if (msg === "negative shift count") {
        line = "error[ERR035]: negative shift count";
      } else if (msg === "integer division failed") {
        line = "error[ERR032]: integer division failed";
      } else if (msg === "modular division failed") {
        line = "error[ERR034]: modular division failed";
      } else if (msg === "iteration sources must have equal length") {
        line = "error: iteration sources must have equal length";
      } else {
        line = `abort: ${msg}`;
      }
      throw faberError(`faber trap(${kind}): ${msg}`, line, line.startsWith("abort: ") ? abortExitClass(msg) : 70);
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
      throw faberError(`uncaught faber error: ${payload}`, `error: ${payload}`, 70);
    },
    __faber_rt_v1_err_throw_text(textH) {
      if (catchDepth > 0) {
        errActive = 1;
        errPayload = BigInt(textH);
        return;
      }
      const msg = texts.read(textH);
      throw faberError(`uncaught faber error: ${msg}`, `error: ${msg}`, 70);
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
      return utf8Cmp(texts.read(a), texts.read(b));
    },
    __faber_rt_v1_word_text(v, width) {
      if (width === 8) return texts.intern("0x" + BigInt.asUintN(8, v).toString(16).padStart(2, "0"));
      if (width < 0) {
        const bw = -width;
        const digits = Math.max(1, Math.ceil(bw / 4));
        return texts.intern("0x" + BigInt.asUintN(bw, v).toString(16).padStart(digits, "0"));
      }
      return texts.intern(BigInt.asUintN(64, v).toString());
    },
    __faber_rt_v1_checked_unsigned(v, width) {
      if (BigInt.asUintN(width, v) === v) return v;
      if (raiseHostError("integer out of range")) return 0n;
      throw faberRangeError("integer out of range", "error[ERR017]: integer conversion out of range", 65);
    },
    __faber_rt_v1_checked_unsigned_store(v, width) {
      if (BigInt.asUintN(width, v) === v) return v;
      const msg = `${v} does not fit in \`u${width}\``;
      if (raiseHostError(msg)) return 0n;
      throw faberRangeError(msg, `error: ${msg} (integer overflow)`, 70);
    },
    __faber_rt_v1_saturate_i64(v, srcUns, dstW, dstUns) {
      const bi = srcUns !== 0 ? BigInt.asUintN(64, v) : BigInt.asIntN(64, v);
      const minV = dstUns !== 0 ? 0n : -(1n << BigInt(dstW - 1));
      const maxV = dstUns !== 0 ? (1n << BigInt(dstW)) - 1n : (1n << BigInt(dstW - 1)) - 1n;
      const clamped = bi < minV ? minV : bi > maxV ? maxV : bi;
      return dstUns !== 0 ? BigInt.asIntN(64, BigInt.asUintN(dstW, clamped)) : clamped;
    },
    __faber_rt_v1_saturate_wide(bits, dstW, dstUns) {
      const bi = unpackWide(bits);
      const minV = dstUns !== 0 ? 0n : -(1n << BigInt(dstW - 1));
      const maxV = dstUns !== 0 ? (1n << BigInt(dstW)) - 1n : (1n << BigInt(dstW - 1)) - 1n;
      const clamped = bi < minV ? minV : bi > maxV ? maxV : bi;
      return dstUns !== 0 ? BigInt.asIntN(64, BigInt.asUintN(dstW, clamped)) : clamped;
    },
    __faber_rt_v1_saturate_inf(h, dstW, dstUns) {
      const bi = handles.get(h).value;
      const minV = dstUns !== 0 ? 0n : -(1n << BigInt(dstW - 1));
      const maxV = dstUns !== 0 ? (1n << BigInt(dstW)) - 1n : (1n << BigInt(dstW - 1)) - 1n;
      const clamped = bi < minV ? minV : bi > maxV ? maxV : bi;
      return dstUns !== 0 ? BigInt.asIntN(64, BigInt.asUintN(dstW, clamped)) : clamped;
    },
    __faber_rt_v1_wide_u64(v) {
      return packWide(BigInt.asUintN(64, v), 128);
    },
    __faber_rt_v1_bits_from_f16(v, isBf16) {
      const buf = new ArrayBuffer(4);
      const dv = new DataView(buf);
      dv.setFloat32(0, v, true);
      const u32 = dv.getUint32(0, true);
      if (isBf16 !== 0) {
        // Round-to-nearest-even from f32 to bf16.
        const roundingBias = 0x7fff + ((u32 >>> 16) & 1);
        const exp = (u32 >>> 23) & 0xff;
        const mant = u32 & 0x7fffff;
        if (exp === 0xff && mant !== 0) {
          return BigInt(((u32 >>> 16) | 0x0040) & 0xffff);
        }
        return BigInt(((u32 + roundingBias) >>> 16) & 0xffff);
      }
      // IEEE-754 binary32 -> binary16 (round-to-nearest-even).
      const sign = (u32 >>> 16) & 0x8000;
      const exp = ((u32 >>> 23) & 0xff) - 127 + 15;
      let mant = u32 & 0x7fffff;
      if (exp >= 31) {
        if (((u32 >>> 23) & 0xff) === 0xff && mant !== 0) return BigInt(sign | 0x7e00);
        return BigInt(sign | 0x7c00);
      }
      if (exp <= 0) {
        if (exp < -10) return BigInt(sign);
        mant = (mant | 0x800000) >>> (1 - exp);
        const roundBit = 0x1000;
        if ((mant & 0x1fff) > roundBit || ((mant & 0x1fff) === roundBit && (mant & 0x2000) !== 0)) {
          mant += 0x2000;
        }
        return BigInt(sign | (mant >>> 13));
      }
      let h = sign | (exp << 10) | (mant >>> 13);
      const rem = mant & 0x1fff;
      if (rem > 0x1000 || (rem === 0x1000 && (h & 1) !== 0)) {
        h += 1;
      }
      return BigInt(h & 0xffff);
    },
    __faber_rt_v1_f16_from_bits(bits, isBf16) {
      const h = Number(BigInt.asUintN(16, bits));
      const buf = new ArrayBuffer(4);
      const dv = new DataView(buf);
      if (isBf16 !== 0) {
        dv.setUint32(0, (h << 16) >>> 0, true);
        return dv.getFloat32(0, true);
      }
      const sign = (h & 0x8000) << 16;
      const exp = (h >>> 10) & 0x1f;
      const mant = h & 0x03ff;
      let u32;
      if (exp === 0) {
        if (mant === 0) {
          u32 = sign;
        } else {
          let e = -14;
          let m = mant;
          while ((m & 0x0400) === 0) {
            m <<= 1;
            e -= 1;
          }
          m &= 0x03ff;
          u32 = sign | ((e + 127) << 23) | (m << 13);
        }
      } else if (exp === 31) {
        u32 = sign | 0x7f800000 | (mant << 13);
      } else {
        u32 = sign | ((exp - 15 + 127) << 23) | (mant << 13);
      }
      dv.setUint32(0, u32 >>> 0, true);
      return dv.getFloat32(0, true);
    },
    __faber_rt_v1_array_set_cap(h, cap) {
      handles.get(h).cap = cap;
      return h;
    },
    __faber_rt_v1_bytes_to_bounded(arrH, cap) {
      const src = handles.get(arrH);
      if (cap >= 0 && src.items.length > cap) {
        if (raiseHostError("bounded collection push at capacity")) return 0;
        throw faberRangeError(
          "bounded collection push at capacity",
          "error[ERR016]: list<b8> to bounded list<b8> conversion failed",
          65
        );
      }
      return handles.alloc({ kind: "array", elemKind: 1, ...(cap >= 0 ? { cap } : {}), items: src.items.slice() });
    },
    __faber_rt_v1_scalar_to_bytes(val, width, isFloat, isBf16, isBe, cap) {
      const byteLen = width >>> 3;
      if (cap >= 0 && byteLen > cap) {
        if (raiseHostError("bounded collection push at capacity")) return 0;
        throw faberRangeError(
          "bounded collection push at capacity",
          "error[ERR027]: bounded collection push at capacity",
          70
        );
      }
      const buf = new ArrayBuffer(byteLen);
      const dv = new DataView(buf);
      const le = isBe === 0;
      if (isFloat !== 0) {
        const f = i64BitsToF64(val);
        if (width === 16) {
          dv.setUint16(0, Number(rtV1.__faber_rt_v1_bits_from_f16(f, isBf16)), le);
        } else if (width === 32) {
          dv.setFloat32(0, f, le);
        } else {
          dv.setFloat64(0, f, le);
        }
      } else if (width === 8) {
        dv.setUint8(0, Number(BigInt.asUintN(8, val)));
      } else if (width === 16) {
        dv.setUint16(0, Number(BigInt.asUintN(16, val)), le);
      } else if (width === 32) {
        dv.setUint32(0, Number(BigInt.asUintN(32, val)), le);
      } else {
        dv.setBigUint64(0, BigInt.asUintN(64, val), le);
      }
      const items = Array.from(new Uint8Array(buf), BigInt);
      return handles.alloc({ kind: "array", elemKind: 1, ...(cap >= 0 ? { cap } : {}), items });
    },
    __faber_rt_v1_bytes_to_scalar(arrH, width, isFloat, isBf16, isSigned, isBe) {
      const byteLen = width >>> 3;
      const src = handles.get(arrH);
      if (src.items.length !== byteLen) {
        if (raiseHostError("byte slice length mismatch")) return 0n;
        throw faberRangeError("byte slice length mismatch", "error[ERR016]: byte slice length mismatch", 65);
      }
      const buf = new ArrayBuffer(byteLen);
      const u8 = new Uint8Array(buf);
      for (let i = 0; i < byteLen; i += 1) u8[i] = Number(src.items[i]) & 0xff;
      const dv = new DataView(buf);
      const le = isBe === 0;
      if (isFloat !== 0) {
        const f = width === 16
          ? rtV1.__faber_rt_v1_f16_from_bits(BigInt(dv.getUint16(0, le)), isBf16)
          : width === 32 ? dv.getFloat32(0, le) : dv.getFloat64(0, le);
        return f64ToI64Bits(f);
      }
      if (width === 8) return BigInt(isSigned !== 0 ? dv.getInt8(0) : dv.getUint8(0));
      if (width === 16) return BigInt(isSigned !== 0 ? dv.getInt16(0, le) : dv.getUint16(0, le));
      if (width === 32) return BigInt(isSigned !== 0 ? dv.getInt32(0, le) : dv.getUint32(0, le));
      return BigInt.asIntN(64, dv.getBigUint64(0, le));
    },
    __faber_rt_v1_map_set_ordered(h) {
      handles.get(h).ordered = true;
      return h;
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
        throw withFaberError(error, "error[ERR016]: list<b8> to text conversion failed", 65);
      }
    },
    __faber_rt_v1_array_lookup(h, idx) {
      const { items, elemKind } = handles.get(h);
      const present = idx >= 0n && idx < items.length;
      return handles.alloc({ kind: "option", elemKind, present, value: present ? items[Number(idx)] : 0n });
    },
    __faber_rt_v1_array_extend(h, other) {
      const arr = handles.get(h);
      const dst = arr.items;
      const src = handles.get(other).items;
      const n = src.length;
      if (typeof arr.cap === "number" && arr.cap >= 0 && dst.length + n > arr.cap) {
        if (raiseHostError("bounded collection push at capacity")) return;
        throw faberRangeError(
          "bounded collection push at capacity",
          "error[ERR027]: bounded collection push at capacity",
          70
        );
      }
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
          const line = s < 0 || e < 0
            ? "error[ERR018]: expected non-negative integer index"
            : `error[ERR022]: text range ${s}‥${e} outside 0‥${str.length}`;
          throw faberError(`string slice out of bounds: ${s}..${e} (len ${str.length})`, line, 70);
        }
        return texts.intern(str.slice(s, e));
      }
      const chars = [...str];
      if (s < 0 || e < s || e > chars.length) {
        if (raiseHostError("string slice out of bounds")) return 0;
        const line = s < 0 || e < 0
          ? "error[ERR018]: expected non-negative integer index"
          : `error[ERR022]: text range ${s}‥${e} outside 0‥${chars.length}`;
        throw faberError(`string slice out of bounds: ${s}..${e} (len ${chars.length})`, line, 70);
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
      const line = idx < 0n
        ? "error[ERR018]: expected non-negative integer index"
        : "error[ERR021]: text index out of bounds";
      throw faberError(`string index out of bounds: ${idx}`, line, 70);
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
        if (raiseHostError("[ERR016] text to integer conversion failed")) return 0n;
        throw faberError(`invalid integer: ${s}`, "error[ERR016]: text to integer conversion failed", 65);
      }
      return BigInt(s);
    },
    __faber_rt_v1_text_parse_integer_radix(h, radix, width, isUnsigned) {
      const s = texts.read(h);
      let re;
      let prefix;
      if (radix === 16) {
        re = /^[+-]?[0-9a-fA-F]+$/;
        prefix = "0x";
      } else if (radix === 8) {
        re = /^[+-]?[0-7]+$/;
        prefix = "0o";
      } else if (radix === 2) {
        re = /^[+-]?[01]+$/;
        prefix = "0b";
      } else {
        if (raiseHostError("[ERR016] text to integer conversion failed")) return 0n;
        throw faberError(`invalid integer: ${s}`, "error[ERR016]: text to integer conversion failed", 65);
      }
      if (!re.test(s)) {
        if (raiseHostError("[ERR016] text to integer conversion failed")) return 0n;
        throw faberError(`invalid integer: ${s}`, "error[ERR016]: text to integer conversion failed", 65);
      }
      const neg = s.startsWith("-");
      const digits = neg || s.startsWith("+") ? s.slice(1) : s;
      const v = neg ? -BigInt(prefix + digits) : BigInt(prefix + digits);
      const effW = width > 0 ? width : 64;
      const minV = isUnsigned !== 0 ? 0n : -(1n << BigInt(effW - 1));
      const maxV = isUnsigned !== 0 ? (1n << BigInt(effW)) - 1n : (1n << BigInt(effW - 1)) - 1n;
      if (v < minV || v > maxV) {
        if (raiseHostError("integer out of range")) return 0n;
        throw faberRangeError("integer out of range", "error[ERR017]: text to integer conversion out of range", 65);
      }
      return isUnsigned !== 0 ? BigInt.asIntN(64, v) : v;
    },
    __faber_rt_v1_f64_to_int(v, mode, width, isUnsigned) {
      if (!Number.isFinite(v)) {
        if (raiseHostError("float out of range")) return 0n;
        throw faberRangeError("float out of range", "error[ERR017]: float to integer conversion out of range", 65);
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
      const bi = BigInt(rounded);
      const effW = width > 0 ? width : 64;
      const minV = isUnsigned !== 0 ? 0n : -(1n << BigInt(effW - 1));
      const maxV = isUnsigned !== 0 ? (1n << BigInt(effW)) - 1n : (1n << BigInt(effW - 1)) - 1n;
      if (bi < minV || bi > maxV) {
        if (raiseHostError("float out of range")) return 0n;
        throw faberRangeError("float out of range", "error[ERR017]: float to integer conversion out of range", 65);
      }
      return isUnsigned !== 0 ? BigInt.asIntN(64, bi) : bi;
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
      if (raiseHostError("[ERR016] text to float conversion failed")) return 0.0;
      throw faberError(`invalid float: ${s}`, "error[ERR016]: text to float conversion failed", 65);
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
      // WHY: Faber's `value` and `option` share a single absent/null state
      // (`radix-mir-values::Value::Nil`); on clif-jit, wrapping `value(null)`
      // into `value ∪ none` yields `none` (see `fixtures/json_and_instant.fab`).
      if (elemKind === 3) {
        const obj = handles.tryGet(Number(val));
        if (obj?.kind === "value" && obj.v.tag === "null") {
          return handles.alloc({ kind: "option", elemKind, present: false, value: 0n });
        }
      }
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
      if (!opt.present) throw faberError("faber unwrap of none option", "error: unwrap of none", 70);
      return opt.value;
    },
    __faber_rt_v1_option_get_f64(h) {
      const opt = handles.get(h);
      if (!opt.present) throw faberError("faber unwrap of none option", "error: unwrap of none", 70);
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
      if (typeof arr.cap === "number" && arr.cap >= 0 && arr.items.length >= arr.cap) {
        if (raiseHostError("bounded collection push at capacity")) return h;
        throw faberRangeError(
          "bounded collection push at capacity",
          "error[ERR027]: bounded collection push at capacity",
          70
        );
      }
      arr.items.push(val);
      return h;
    },
    __faber_rt_v1_array_push_f64(h, val) {
      const arr = handles.get(h);
      if (typeof arr.cap === "number" && arr.cap >= 0 && arr.items.length >= arr.cap) {
        if (raiseHostError("bounded collection push at capacity")) return h;
        throw faberRangeError(
          "bounded collection push at capacity",
          "error[ERR027]: bounded collection push at capacity",
          70
        );
      }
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
      if (i < 0 || i >= arr.items.length) {
        const line = i < 0
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array index out of bounds: ${i}`, line, 70);
      }
      return arr.kind === "stack" ? arr.items[arr.items.length - 1 - i] : arr.items[i];
    },
    __faber_rt_v1_array_get_f64(h, idx) {
      const arr = handles.get(h);
      const i = Number(idx);
      if (i < 0 || i >= arr.items.length) {
        const line = i < 0
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array index out of bounds: ${i}`, line, 70);
      }
      return arr.kind === "stack" ? arr.items[arr.items.length - 1 - i] : arr.items[i];
    },
    __faber_rt_v1_array_set(h, idx, val) {
      const arr = handles.get(h);
      const i = Number(idx);
      if (i < 0 || i >= arr.items.length) {
        const line = i < 0
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array index out of bounds: ${i}`, line, 70);
      }
      arr.items[i] = val;
    },
    __faber_rt_v1_array_set_f64(h, idx, val) {
      const arr = handles.get(h);
      const i = Number(idx);
      if (i < 0 || i >= arr.items.length) {
        const line = i < 0
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array index out of bounds: ${i}`, line, 70);
      }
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
        throw faberError(
          `array_sort_by_keys length mismatch: ${arr.items.length} vs ${keys.items.length}`,
          `error: array_sort_by_keys length mismatch: ${arr.items.length} vs ${keys.items.length}`,
          70
        );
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
    __faber_rt_v1_array_sum_checked(h, isUnsigned, sitePtr) {
      const items = handles.get(h).items;
      let sum = 0n;
      if (isUnsigned !== 0) {
        for (const x of items) sum += BigInt.asUintN(64, x);
        if (sum < 0n || sum > 18446744073709551615n) {
          const site = texts.read(sitePtr);
          const msg = `${sum} does not fit in \`u64\`${site || " (integer overflow)"}`;
          if (raiseHostError(msg)) return 0n;
          throw faberRangeError(msg, `error: ${msg}`, 70);
        }
        return BigInt.asIntN(64, sum);
      }
      for (const x of items) sum += x;
      if (sum < D64_I64_MIN || sum > D64_I64_MAX) {
        const site = texts.read(sitePtr);
        const msg = `${sum} does not fit in \`i64\`${site || " (integer overflow)"}`;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg}`, 70);
      }
      return sum;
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
        const line = idx < 0n
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array index out of bounds: ${idx}`, line, 70);
      }
      return arr.items[Number(idx)];
    },
    __faber_rt_v1_array_at_f64(h, idx) {
      const arr = handles.get(h);
      if (idx < 0n || idx >= BigInt(arr.items.length)) {
        if (raiseHostError("array index out of bounds")) return 0.0;
        const line = idx < 0n
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array index out of bounds: ${idx}`, line, 70);
      }
      return Number(arr.items[Number(idx)]);
    },
    __faber_rt_v1_array_insert(h, idx, val) {
      const arr = handles.get(h);
      if (idx < 0n || idx > BigInt(arr.items.length)) {
        if (raiseHostError("array index out of bounds")) return;
        const line = idx < 0n
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array insert out of bounds: ${idx}`, line, 70);
      }
      if (typeof arr.cap === "number" && arr.cap >= 0 && arr.items.length >= arr.cap) {
        if (raiseHostError("bounded collection push at capacity")) return;
        throw faberRangeError(
          "bounded collection push at capacity",
          "error[ERR027]: bounded collection push at capacity",
          70
        );
      }
      arr.items.splice(Number(idx), 0, val);
    },
    __faber_rt_v1_array_insert_f64(h, idx, val) {
      const arr = handles.get(h);
      if (idx < 0n || idx > BigInt(arr.items.length)) {
        if (raiseHostError("array index out of bounds")) return;
        const line = idx < 0n
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array insert out of bounds: ${idx}`, line, 70);
      }
      if (typeof arr.cap === "number" && arr.cap >= 0 && arr.items.length >= arr.cap) {
        if (raiseHostError("bounded collection push at capacity")) return;
        throw faberRangeError(
          "bounded collection push at capacity",
          "error[ERR027]: bounded collection push at capacity",
          70
        );
      }
      arr.items.splice(Number(idx), 0, val);
    },
    __faber_rt_v1_array_swap(h, i, j) {
      const arr = handles.get(h);
      const len = BigInt(arr.items.length);
      if (i < 0n || i >= len || j < 0n || j >= len) {
        if (raiseHostError("array index out of bounds")) return;
        const line = i < 0n || j < 0n
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array swap out of bounds: ${i}, ${j}`, line, 70);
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
        throw faberError(
          `list drop out of bounds: ${n} (len ${arr.items.length})`,
          `error: list drop out of bounds: ${n} (len ${arr.items.length})`,
          70
        );
      }
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: arr.items.slice(Number(n)) });
    },
    __faber_rt_v1_array_take(h, n) {
      const arr = handles.get(h);
      if (n < 0n || n > BigInt(arr.items.length)) {
        if (raiseHostError("list take out of bounds")) {
          return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [] });
        }
        throw faberError(
          `list take out of bounds: ${n} (len ${arr.items.length})`,
          `error: list take out of bounds: ${n} (len ${arr.items.length})`,
          70
        );
      }
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: arr.items.slice(0, Number(n)) });
    },
    __faber_rt_v1_array_take_last(h, n) {
      const arr = handles.get(h);
      if (n < 0n || n > BigInt(arr.items.length)) {
        if (raiseHostError("list take_last out of bounds")) {
          return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [] });
        }
        throw faberError(
          `list take_last out of bounds: ${n} (len ${arr.items.length})`,
          `error: list take_last out of bounds: ${n} (len ${arr.items.length})`,
          70
        );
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
          const c = utf8Cmp(texts.read(Number(arr.items[i])), texts.read(Number(bestVal)));
          if (isMax ? c > 0 : c < 0) {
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
        let c;
        if (arr.elemKind === 4) {
          c = utf8Cmp(texts.read(Number(arr.items[mid])), t);
        } else {
          const m = arr.items[mid];
          c = m < t ? -1 : m > t ? 1 : 0;
        }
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
          c = utf8Cmp(texts.read(Number(arr.items[ia])), texts.read(Number(arr.items[ib])));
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
      if (arr.items.length === 0) throw faberError("array_first on empty list", "error: array_first on empty list", 70);
      return arr.items[0];
    },
    __faber_rt_v1_array_first_f64(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) throw faberError("array_first on empty list", "error: array_first on empty list", 70);
      return arr.items[0];
    },
    __faber_rt_v1_array_last(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) throw faberError("array_last on empty list", "error: array_last on empty list", 70);
      return arr.items[arr.items.length - 1];
    },
    __faber_rt_v1_array_last_f64(h) {
      const arr = handles.get(h);
      if (arr.items.length === 0) throw faberError("array_last on empty list", "error: array_last on empty list", 70);
      return arr.items[arr.items.length - 1];
    },
    __faber_rt_v1_collection_copy(h) {
      if (h === 0) return 0;
      handles.get(h);
      return cloneHandle(h);
    },
    __faber_rt_v1_array_slice(h, start, end) {
      const arr = handles.get(h);
      if (arr.kind !== "array") {
        return cloneHandle(h);
      }
      const s = Number(start);
      const e = Number(end);
      if (s < 0 || e < s || e > arr.items.length) {
        if (raiseHostError("list slice out of bounds")) return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [] });
        const line = s < 0 || e < 0
          ? "error[ERR018]: expected non-negative integer index"
          : `error[ERR020]: list range ${s}‥${e} outside 0‥${arr.items.length}`;
        throw faberError(`list slice out of bounds: ${s}..${e} (len ${arr.items.length})`, line, 70);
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
        throw faberError("map key not found", "error[ERR025]: map missing key", 70);
      }
      return m.get(k);
    },
    __faber_rt_v1_map_get_f64(h, k) {
      const m = handles.get(h).entries;
      if (!m.has(k)) {
        if (raiseHostError("map key not found")) return 0.0;
        throw faberError("map key not found", "error[ERR025]: map missing key", 70);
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
          throw faberError("range step must be positive", "error[ERR028]: range step must be positive", 70);
        }
      } else if (s > e) {
        if (raiseHostError("interval bounds must be monotonic (start ≼ end)")) return 0;
        throw faberError(
          "interval bounds must be monotonic (start ≼ end)",
          "error[ERR030]: interval bounds must be monotonic (start ≼ end)",
          70
        );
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
      const isUnsigned = width < 0;
      const w = isUnsigned ? -width : width;
      const ok = isUnsigned ? BigInt.asUintN(w, v) === v : BigInt.asIntN(w, v) === v;
      if (!ok) {
        if (raiseHostError("integer out of range")) return 0n;
        throw faberRangeError("integer out of range", "error[ERR017]: integer conversion out of range", 65);
      }
      return w > 64 ? bits : BigInt.asIntN(64, v);
    },
    __faber_rt_v1_wide_narrow_store(bits, width, flags) {
      const v = unpackWide(bits);
      const effW = width > 0 ? width : 64;
      const isUnsigned = (flags & 1) !== 0;
      const policy = flags >> 1; // 0 = checked, 1 = saturating, 2 = wrapping
      if (policy === 1) {
        const minV = isUnsigned ? 0n : -(1n << BigInt(effW - 1));
        const maxV = isUnsigned ? (1n << BigInt(effW)) - 1n : (1n << BigInt(effW - 1)) - 1n;
        const clamped = v < minV ? minV : v > maxV ? maxV : v;
        return width > 64 ? packWide(clamped, isUnsigned ? -effW : effW) : BigInt.asIntN(64, clamped);
      }
      if (policy === 2) {
        const wrapped = isUnsigned ? BigInt.asUintN(effW, v) : BigInt.asIntN(effW, v);
        return width > 64 ? packWide(wrapped, isUnsigned ? -effW : effW) : BigInt.asIntN(64, wrapped);
      }
      const ok = isUnsigned
        ? BigInt.asUintN(effW, v) === v
        : BigInt.asIntN(effW, v) === v;
      if (!ok) {
        const tyName = isUnsigned ? `u${effW}` : `i${effW}`;
        const msg = `${v} does not fit in \`${tyName}\``;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg} (integer overflow)`, 70);
      }
      return width > 64 ? bits : (isUnsigned ? BigInt.asIntN(64, v) : v);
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
        case 0x7c: return finishWide(a + b, width);
        case 0x7d: return finishWide(a - b, width);
        case 0x7e: return finishWide(a * b, width);
        case 0x7f:
        case 0x81:
        case 0x181: {
          if (b === 0n) {
            const msg = op === 0x81 ? "modular division failed" : "integer division failed";
            const code = op === 0x81 ? "ERR034" : "ERR032";
            if (raiseHostError(msg)) return 0n;
            throw faberRangeError(msg, `error[${code}]: ${msg}`, 70);
          }
          const r = a % b;
          const adjust = r !== 0n && (r < 0n) !== (b < 0n);
          const q = a / b - (adjust ? 1n : 0n);
          return finishWide(op === 0x7f ? q : a - q * b, width);
        }
        case 0x83: return finishWide(a & b, width);
        case 0x84: return finishWide(a | b, width);
        case 0x85: return finishWide(a ^ b, width);
        case 0x86: {
          if (b < 0n) {
            if (raiseHostError("negative shift count")) return 0n;
            throw faberRangeError("negative shift count", "error[ERR035]: negative shift count", 70);
          }
          if (width === 0) {
            if (a === 0n) return 0n;
            return finishWide(a << (b >= 64n ? 64n : b), 0);
          }
          const w = width < 0 ? -width : width;
          return packWide(b >= BigInt(w) ? 0n : a << b, width);
        }
        case 0x87: {
          if (b < 0n) {
            if (raiseHostError("negative shift count")) return 0n;
            throw faberRangeError("negative shift count", "error[ERR035]: negative shift count", 70);
          }
          if (width === 0) {
            if (b > 4096n) return a < 0n ? -1n : 0n;
            return finishWide(a >> b, 0);
          }
          const w = width < 0 ? -width : width;
          if (b >= BigInt(w)) return packWide(a < 0n ? -1n : 0n, width);
          return packWide(a >> b, width);
        }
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
        if (raiseHostError("[ERR016] text to integer conversion failed")) return 0;
        throw faberRangeError(`invalid integer: ${s}`, "error[ERR016]: text to integer conversion failed", 65);
      }
      return handles.alloc({ kind: "inf", value: BigInt(s) });
    },
    __faber_rt_v1_inf_from_f64(v, mode) {
      if (!Number.isFinite(v)) {
        if (raiseHostError("float out of range")) return 0;
        throw faberRangeError("float out of range", "error[ERR017]: float to integer conversion out of range", 65);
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
    __faber_rt_v1_inf_to_int(h, width, flags) {
      const v = handles.get(h).value;
      const isUnsigned = (flags & 1) !== 0;
      const policy = flags >> 1; // 0 = checked, 1 = saturating, 2 = wrapping
      const effW = width > 0 ? width : 64;
      if (policy === 1) {
        const minV = isUnsigned ? 0n : -(1n << BigInt(effW - 1));
        const maxV = isUnsigned ? (1n << BigInt(effW)) - 1n : (1n << BigInt(effW - 1)) - 1n;
        const clamped = v < minV ? minV : v > maxV ? maxV : v;
        return BigInt.asIntN(64, clamped);
      }
      if (policy === 2) {
        const wrapped = isUnsigned ? BigInt.asUintN(effW, v) : BigInt.asIntN(effW, v);
        return BigInt.asIntN(64, wrapped);
      }
      const ok = isUnsigned ? BigInt.asUintN(effW, v) === v : BigInt.asIntN(effW, v) === v;
      if (!ok) {
        if (policy === 3) {
          const wname = `${isUnsigned ? "u" : "i"}${effW}`;
          const msg = `${v} does not fit in \`${wname}\` (integer overflow)`;
          if (raiseHostError(msg)) return 0n;
          throw faberRangeError(msg, `error: ${msg}`, 70);
        }
        if (raiseHostError("integer out of range")) return 0n;
        throw faberRangeError("integer out of range", "error[ERR017]: integer conversion out of range", 65);
      }
      return BigInt.asIntN(64, v);
    },
    __faber_rt_v1_inf_to_wide(h, width) {
      const v = handles.get(h).value;
      const isUnsigned = width < 0;
      const w = isUnsigned ? -width : width;
      const ok = isUnsigned ? BigInt.asUintN(w, v) === v : BigInt.asIntN(w, v) === v;
      if (!ok) {
        if (raiseHostError("integer out of range")) return 0n;
        throw faberRangeError("integer out of range", "error[ERR017]: integer conversion out of range", 65);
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
            throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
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
            throw faberRangeError("negative shift count", "error[ERR035]: negative shift count", 70);
          }
          if (op === 8) {
            if (va === 0n) {
              res = 0n;
            } else if (vb >= 1073741824n) {
              if (raiseHostError("inf size exhausted in shift")) return 0;
              throw faberRangeError("inf size exhausted in shift", "error: inf size exhausted in shift", 70);
            } else {
              try {
                res = va << vb;
              } catch (err) {
                if (raiseHostError("inf size exhausted in shift")) return 0;
                throw withFaberError(err, "error: inf size exhausted in shift", 70);
              }
            }
          } else if (va === 0n || va === -1n) {
            res = va;
          } else if (vb >= 1073741824n) {
            res = va < 0n ? -1n : 0n;
          } else {
            res = va >> vb;
          }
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

    // --- Exact decimals (d64) ---
    __faber_rt_v1_d64_from_str(ptr) {
      const s = texts.read(ptr);
      const d = d64ParseText(s);
      if (!d) {
        if (raiseHostError(`invalid decimal: ${s}`)) return 0;
        throw faberRangeError(`invalid decimal: ${s}`, "error[ERR016]: text to decimal conversion failed", 65);
      }
      return handles.alloc(d);
    },
    __faber_rt_v1_d64_from_i64(v, isUnsigned) {
      const bi = isUnsigned !== 0 ? BigInt.asUintN(64, v) : BigInt(v);
      return handles.alloc(d64Canonical(bi, 0));
    },
    __faber_rt_v1_d64_from_f64(v) {
      if (!Number.isFinite(v)) {
        if (raiseHostError("[ERR016] text to integer conversion failed")) return 0;
        throw faberRangeError("text to integer conversion failed", "error[ERR016]: text to integer conversion failed", 65);
      }
      const d = d64ParseText(Object.is(v, -0) ? "0" : String(v));
      if (!d) {
        if (raiseHostError("[ERR016] text to integer conversion failed")) return 0;
        throw faberRangeError("text to integer conversion failed", "error[ERR016]: text to integer conversion failed", 65);
      }
      const stored = d64Store(d, 3);
      if (!stored) {
        if (raiseHostError("[ERR017] text to integer conversion out of range")) return 0;
        throw faberRangeError("text to integer conversion out of range", "error[ERR017]: text to integer conversion out of range", 65);
      }
      return handles.alloc(stored);
    },
    __faber_rt_v1_d64_from_inf(h) {
      const bi = handles.get(h).value;
      return handles.alloc(d64Canonical(bi, 0));
    },
    __faber_rt_v1_d64_to_i64(h, mode, width, flags) {
      const d = handles.get(h);
      const rounded = d64QuantizeScale(d, 0, mode);
      const isUnsigned = (flags & 1) !== 0;
      const policy = flags >> 1; // 0 = checked, 1 = saturating, 2 = wrapping
      const effW = width > 0 ? width : 64;
      const minV = isUnsigned ? 0n : -(1n << BigInt(effW - 1));
      const maxV = isUnsigned ? (1n << BigInt(effW)) - 1n : (1n << BigInt(effW - 1)) - 1n;
      let res = rounded;
      if (policy === 1) {
        if (res < minV) res = minV;
        else if (res > maxV) res = maxV;
      } else if (policy === 2) {
        res = isUnsigned ? BigInt.asUintN(effW, res) : BigInt.asIntN(effW, res);
      } else if (res < minV || res > maxV) {
        const msg = "[ERR017] decimal to integer conversion out of range";
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, "error[ERR017]: decimal to integer conversion out of range", 65);
      }
      return BigInt.asIntN(64, res);
    },
    __faber_rt_v1_d64_to_f64(h) {
      return Number(d64FormatPlain(handles.get(h)));
    },
    __faber_rt_v1_d64_to_inf(h, mode) {
      const d = handles.get(h);
      return handles.alloc({ kind: "inf", value: d64QuantizeScale(d, 0, mode) });
    },
    __faber_rt_v1_d64_to_string(h) {
      return texts.intern(d64FormatPlain(handles.get(h)));
    },
    __faber_rt_v1_d64_format_spec(h, specPtr) {
      return texts.intern(d64FormatSpec(handles.get(h), texts.read(specPtr)));
    },
    __faber_rt_v1_d64_store(h, mode) {
      const d = handles.get(h);
      const stored = d64Store(d, mode);
      if (!stored) {
        if (raiseHostError("numerus overflow")) return 0;
        throw faberRangeError("numerus overflow", "error: numerus overflow", 70);
      }
      return handles.alloc(stored);
    },
    __faber_rt_v1_d64_store_site(h, mode, sitePtr) {
      const d = handles.get(h);
      const stored = d64Store(d, mode);
      if (!stored) {
        const site = texts.read(sitePtr);
        if (site === "__conv__") {
          const msg = "[ERR017] text to integer conversion out of range";
          if (raiseHostError(msg)) return 0;
          throw faberRangeError(msg, "error[ERR017]: text to integer conversion out of range", 65);
        }
        const msg = `${d64FormatPlain(d)} does not fit in \`d64\`${site}`;
        if (raiseHostError(msg)) return 0;
        throw faberRangeError(msg, `error: ${msg}`, 70);
      }
      return handles.alloc(stored);
    },
    __faber_rt_v1_ranged_store(val, srcKind, policy, loPtr, hiPtr, sitePtr) {
      let v;
      if (srcKind === 1) v = BigInt.asUintN(64, val);
      else if (srcKind === 2) v = unpackWide(val);
      else if (srcKind === 3) v = handles.get(Number(val)).value;
      else if (srcKind === 4) v = d64QuantizeScale(handles.get(Number(val)), 0, 3);
      else v = BigInt(val);
      const loRaw = texts.read(loPtr);
      const colonIdx = loRaw.indexOf(":");
      const carrier = colonIdx >= 0 ? loRaw.slice(0, colonIdx) : "";
      const lo = BigInt(colonIdx >= 0 ? loRaw.slice(colonIdx + 1) : loRaw);
      const hi = BigInt(texts.read(hiPtr));
      let res = v;
      if (policy === 1) {
        if (res < lo) res = lo;
        else if (res > hi) res = hi;
      } else if (policy === 2) {
        const span = hi - lo + 1n;
        res = lo + (((res - lo) % span) + span) % span;
      } else if (res < lo || res > hi) {
        const site = texts.read(sitePtr);
        const target = carrier ? `\`trapping<${carrier}, ${lo}‥${hi + 1n}>\`` : `range ${lo}…${hi}`;
        const msg = `${v} does not fit in ${target}${site}`;
        if (raiseHostError(msg)) return 0n;
        throw faberRangeError(msg, `error: ${msg}`, 70);
      }
      return BigInt.asIntN(64, res);
    },
    __faber_rt_v1_d64_binop(op, aH, bH) {
      const a = handles.get(aH);
      const b = handles.get(bH);
      let num;
      let scale;
      switch (op) {
        case 0: {
          const [x, y, s] = d64Align(a, b);
          num = x + y;
          scale = s;
          break;
        }
        case 1: {
          const [x, y, s] = d64Align(a, b);
          num = x - y;
          scale = s;
          break;
        }
        case 2:
          num = a.num * b.num;
          scale = a.scale + b.scale;
          break;
        case 3: {
          if (b.num === 0n) {
            if (raiseHostError("integer division failed")) return 0;
            throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
          }
          scale = Math.max(D64_STORED_SCALE, a.scale, b.scale);
          const shift = scale + b.scale - a.scale;
          const numerator = a.num === 0n ? 0n : a.num * d64Pow10(shift);
          num = d64RoundSignedDiv(numerator, b.num, 3);
          break;
        }
        case 4: {
          if (b.num === 0n) {
            if (raiseHostError("integer division failed")) return 0;
            throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
          }
          const [x, y, s] = d64Align(a, b);
          const r = x % y;
          num = r !== 0n && (r < 0n) !== (y < 0n) ? r + y : r;
          scale = s;
          break;
        }
        case 5: {
          if (b.num === 0n) {
            if (raiseHostError("integer division failed")) return 0;
            throw faberRangeError("integer division failed", "error[ERR032]: integer division failed", 70);
          }
          const [x, y] = d64Align(a, b);
          num = d64RoundSignedDiv(x, y, 1);
          scale = 0;
          break;
        }
        default:
          throw new Error(`unknown d64 binary op: ${op}`);
      }
      return handles.alloc(d64Canonical(num, scale));
    },
    __faber_rt_v1_d64_cmp(op, aH, bH) {
      const a = handles.get(aH);
      const b = handles.get(bH);
      const [x, y] = d64Align(a, b);
      switch (op) {
        case 0: return x === y ? 1 : 0;
        case 1: return x !== y ? 1 : 0;
        case 2: return x < y ? 1 : 0;
        case 3: return x <= y ? 1 : 0;
        case 4: return x > y ? 1 : 0;
        case 5: return x >= y ? 1 : 0;
        case 6:
        case 7: {
          const diff = x >= y ? x - y : y - x;
          const absX = x < 0n ? -x : x;
          const absY = y < 0n ? -y : y;
          const larger = absX >= absY ? absX : absY;
          const eq = diff * 1000000000n <= larger;
          return (op === 6 ? eq : !eq) ? 1 : 0;
        }
        default:
          throw new Error(`unknown d64 cmp op: ${op}`);
      }
    },
    __faber_rt_v1_d64_unary(op, aH) {
      const a = handles.get(aH);
      switch (op) {
        case 0: return handles.alloc(d64Canonical(-a.num, a.scale));
        case 1: return handles.alloc(d64Canonical(a.num < 0n ? -a.num : a.num, a.scale));
        case 2: return handles.alloc(d64Canonical(a.num < 0n ? -1n : a.num > 0n ? 1n : 0n, 0));
        case 3: return handles.alloc(d64Canonical(d64QuantizeScale(a, 0, 1), 0));
        case 4: return handles.alloc(d64Canonical(d64QuantizeScale(a, 0, 2), 0));
        case 5: return handles.alloc(d64Canonical(d64QuantizeScale(a, 0, 3), 0));
        case 6: return handles.alloc(d64Canonical(d64QuantizeScale(a, 0, 0), 0));
        case 7: {
          if (a.num < 0n) {
            if (raiseHostError("sqrt of negative decimal")) return 0;
            throw faberRangeError("sqrt of negative decimal", "error: sqrt of negative decimal", 70);
          }
          if (a.num === 0n) return handles.alloc(d64Canonical(0n, a.scale));
          const rootScale = Math.max(D64_STORED_SCALE, a.scale);
          const shift = 2 * rootScale - a.scale;
          const root = d64IsqrtRounded(a.num * d64Pow10(shift));
          return handles.alloc(d64Canonical(root, rootScale));
        }
        default:
          throw new Error(`unknown d64 unary op: ${op}`);
      }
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
    __faber_rt_v1_route_call_typed(routeH, openerDescH, openerBits, resultDescH) {
      const openerDesc = JSON.parse(texts.read(openerDescH));
      const resultDesc = JSON.parse(texts.read(resultDescH));
      const opener = marshalScalarOrHandleToJs(openerDesc, openerBits);
      const res = dispatchHostRouteValue(routeH, opener);
      return marshalJsToI64Result(resultDesc, res);
    },
    // --- Sync norma:console I/O ---
    __faber_rt_v1_console_read_line() {
      const line = activeIo && typeof activeIo.readLine === "function" ? activeIo.readLine() : null;
      return handles.alloc({
        kind: "option",
        elemKind: 4,
        present: line !== null && line !== undefined,
        value: line !== null && line !== undefined ? BigInt(texts.intern(String(line))) : 0n,
      });
    },
    __faber_rt_v1_console_read_all() {
      const text = activeIo && typeof activeIo.readAll === "function" ? activeIo.readAll() : null;
      return handles.alloc({
        kind: "option",
        elemKind: 4,
        present: text !== null && text !== undefined,
        value: text !== null && text !== undefined ? BigInt(texts.intern(String(text))) : 0n,
      });
    },
    __faber_rt_v1_console_read_bytes(byteLen) {
      const n = BigInt(byteLen);
      if (n < 0n || n > 1048576n) {
        if (raiseHostError("invalid byte_length")) {
          return handles.alloc({ kind: "option", elemKind: 3, present: false, value: 0n });
        }
        throw new RangeError(`invalid console.read_bytes length: ${n}`);
      }
      if (n === 0n) {
        const emptyArr = handles.alloc({ kind: "array", elemKind: 1, items: [] });
        return handles.alloc({ kind: "option", elemKind: 3, present: true, value: BigInt(emptyArr) });
      }
      const chunk = activeIo && typeof activeIo.readBytes === "function" ? activeIo.readBytes(Number(n)) : null;
      if (chunk === null || chunk === undefined) {
        return handles.alloc({ kind: "option", elemKind: 3, present: false, value: 0n });
      }
      const items = Array.from(chunk, (b) => BigInt(b & 0xff));
      const arrH = handles.alloc({ kind: "array", elemKind: 1, items });
      return handles.alloc({ kind: "option", elemKind: 3, present: true, value: BigInt(arrH) });
    },
    __faber_rt_v1_console_write_bytes(arrH) {
      const arr = handles.get(arrH);
      const bytes = Uint8Array.from(arr.items, (x) => Number(x) & 0xff);
      if (activeIo && typeof activeIo.writeBytes === "function") {
        activeIo.writeBytes(bytes);
        return;
      }
      writeRawStdout(UTF8_DECODER.decode(bytes));
    },
    __faber_rt_v1_console_write_partial(textH) {
      writeRawStdout(texts.read(textH));
    },
    __faber_rt_v1_console_write_stderr(textH) {
      writeRawStderr(texts.read(textH));
    },
    __faber_rt_v1_console_is_tty(fd) {
      if (activeIo && typeof activeIo.isTty === "function") {
        return activeIo.isTty(Number(fd)) ? 1 : 0;
      }
      return 0;
    },
    __faber_rt_v1_console_tty_size() {
      const sz = activeIo && typeof activeIo.ttySize === "function" ? activeIo.ttySize() : [0, 0];
      const cols = BigInt(Math.trunc(Number(sz?.[0] ?? 0)));
      const rows = BigInt(Math.trunc(Number(sz?.[1] ?? 0)));
      return handles.alloc({ kind: "array", elemKind: 1, items: [cols, rows] });
    },
    __faber_rt_v1_console_tty_raw(on) {
      if (activeIo && typeof activeIo.ttyRaw === "function") {
        activeIo.ttyRaw(Number(on) !== 0);
      }
    },
    __faber_rt_v1_console_tty_key() {
      const key = activeIo && typeof activeIo.ttyKey === "function" ? activeIo.ttyKey() : null;
      return handles.alloc({
        kind: "option",
        elemKind: 4,
        present: key !== null && key !== undefined,
        value: key !== null && key !== undefined ? BigInt(texts.intern(String(key))) : 0n,
      });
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
        throw faberError(
          "replace_each replacement count mismatch",
          "error: replace_each replacement count mismatch",
          70
        );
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
        throw faberRangeError(
          "negative integer exponent",
          "error[ERR037]: integer power failed: negative exponent",
          70
        );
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
            throw faberRangeError("integer power overflow", "error[ERR033]: integer overflow", 70);
          }
        }
        p >>= 1n;
        if (p > 0n) {
          cur *= cur;
          if (cur > max || cur < min) {
            if (raiseHostError("integer power overflow")) return 0n;
            throw faberRangeError("integer power overflow", "error[ERR033]: integer overflow", 70);
          }
        }
      }
      return isUnsigned ? BigInt.asIntN(64, result) : result;
    },
    __faber_rt_v1_val_null() {
      return handles.alloc({ kind: "value", v: VAL_NULL });
    },
    __faber_rt_v1_val_bool(b) {
      return handles.alloc({ kind: "value", v: { tag: "bool", v: b !== 0 } });
    },
    __faber_rt_v1_val_i64(n) {
      return handles.alloc({ kind: "value", v: { tag: "int", v: BigInt(n) } });
    },
    __faber_rt_v1_val_f64(x) {
      return handles.alloc({ kind: "value", v: { tag: "float", v: Number(x) } });
    },
    __faber_rt_v1_val_text(h) {
      return handles.alloc({ kind: "value", v: { tag: "string", v: texts.read(h) } });
    },
    __faber_rt_v1_val_array_new() {
      return handles.alloc({ kind: "value", v: { tag: "array", v: [] } });
    },
    __faber_rt_v1_val_array_push(arrH, itemH) {
      handles.get(arrH).v.v.push(getValueObj(itemH));
    },
    __faber_rt_v1_val_map_new() {
      return handles.alloc({ kind: "value", v: { tag: "map", v: new Map() } });
    },
    __faber_rt_v1_val_map_put(mapH, keyH, itemH) {
      handles.get(mapH).v.v.set(texts.read(keyH), getValueObj(itemH));
    },
    __faber_rt_v1_val_to_json(valH) {
      const v = getValueObj(valH);
      if (!jsonValidateValue(v)) {
        failValueConv("value to json conversion failed");
        return 0;
      }
      return handles.alloc({ kind: "json", v: cloneForJson(v) });
    },
    __faber_rt_v1_json_to_val(jsonH) {
      return handles.alloc({ kind: "value", v: getValueObj(jsonH) });
    },
    __faber_rt_v1_val_is(valH, descH) {
      const v = getValueObj(valH);
      const match = (desc) => {
        if (desc.includes("|")) return desc.split("|").some(match);
        if (desc.startsWith("rec:")) {
          return v.tag === "map" && v.genusId === Number(desc.slice(4));
        }
        switch (desc) {
          case "none": return v.tag === "null";
          case "bool": return v.tag === "bool";
          case "int": return v.tag === "int";
          case "inf": return v.tag === "int" || v.tag === "inf";
          case "float": return v.tag === "float";
          case "string": return v.tag === "string";
          case "instant": return v.tag === "instant";
          case "array": return v.tag === "array";
          case "map": return v.tag === "map";
          case "json": return jsonValidateValue(v);
          case "value": return true;
          default: return false;
        }
      };
      return match(texts.read(descH)) ? 1 : 0;
    },
    __faber_rt_v1_val_from_desc(raw, descH) {
      return handles.alloc({ kind: "value", v: valFromDescRaw(raw, texts.read(descH)) });
    },
    __faber_rt_v1_val_to_desc(valH, descH, strict) {
      const desc = texts.read(descH);
      const obj = handles.tryGet(Number(valH));
      let v;
      if (obj && obj.kind === "array" && desc.startsWith("arr:")) {
        const inner = desc.slice(4);
        const compatible =
          (obj.elemKind === 1 && Boolean(intRangeOfDesc(inner))) ||
          (obj.elemKind === 2 && (inner === "f64" || inner === "f32")) ||
          (obj.elemKind === 3 && inner === "inf");
        v = compatible ? valFromDescRaw(valH, desc) : getValueObj(valH);
      } else {
        v = getValueObj(valH);
      }
      const res = convertValToDesc(v, desc, strict !== 0);
      if (!res.ok) {
        failValueConv(valConvErrorMessage(desc));
        return 0n;
      }
      return res.raw;
    },
    __faber_rt_v1_instant_from_text(textH, prec) {
      const inst = parseRfc3339Instant(texts.read(textH), prec);
      if (!inst) {
        failValueConv("invalid RFC3339 instant");
        return 0;
      }
      return handles.alloc(inst);
    },
    __faber_rt_v1_instant_text(instH) {
      const inst = handles.get(instH);
      return texts.intern(formatRfc3339Instant(inst.nanos, inst.precision));
    },
    __faber_rt_v1_schema_register(genusId, nameH, specH) {
      structSchemas.set(genusId, {
        name: texts.read(nameH),
        fields: parseSchemaSpec(texts.read(specH)),
      });
    },
    __faber_rt_v1_display_desc(raw, descH) {
      return texts.intern(formatDisplayDesc(raw, texts.read(descH), false));
    },

    // --- Process exit code & CLI parsing ---
    __faber_rt_v1_set_exit_code(code, isWide) {
      const v = isWide !== 0 ? unpackWide(code) : BigInt(code);
      if (v < 0n || v > 255n) {
        throw faberError(
          `main exit code outside 0..255: ${v}`,
          `error: main exit code outside 0..255: ${v}`,
          70,
        );
      }
      exitCode = Number(v);
    },
    __faber_rt_v1_cli_argv() {
      const items = cliArgv.map((s) => BigInt(texts.intern(s)));
      return handles.alloc({ kind: "array", elemKind: 4, items });
    },
    __faber_rt_v1_cli_parse(specPtr) {
      const spec = JSON.parse(texts.read(specPtr));
      const commands = Array.isArray(spec.commands) ? spec.commands : [];
      const mounted = commands.some((c) => Array.isArray(c.path) && c.path.length > 1);
      const rootName = spec.name || "program";
      const version = spec.version ?? null;
      const summary = spec.summary ?? null;
      const sharedOpts = Array.isArray(spec.sharedOptions) ? spec.sharedOptions : [];
      const sharedOps = Array.isArray(spec.sharedOperands) ? spec.sharedOperands : [];
      const rootOpts = Array.isArray(spec.rootOptions) ? spec.rootOptions : [];
      const rootOps = Array.isArray(spec.rootOperands) ? spec.rootOperands : [];
      const values = new Map();

      const emitStdoutLine = (line) => {
        const text = `${line}\n`;
        if (activeOnStdout) activeOnStdout(text);
        else if (activeIo && typeof activeIo.writeStdout === "function") activeIo.writeStdout(text);
        else activeOnDiagnostic(line);
      };

      const usageLine = (cmdLabel, flags, ops, isRoot) => {
        let line = `Usage: ${cmdLabel}`;
        if (flags.length > 0 || (mounted && isRoot)) line += " [OPTIONS]";
        if (isRoot && commands.length > 0) line += " <COMMAND>";
        for (const op of ops) {
          if (op.rest) line += ` [${op.binding}...]`;
          else if (op.default) line += ` [${op.binding}]`;
          else line += ` <${op.binding}>`;
        }
        return line;
      };

      const failUsage = (message, cmdLabel, flags, ops, isRoot) => {
        const code = mounted ? 64 : 2;
        const stderr = `error: ${message}\n${usageLine(cmdLabel, flags, ops, isRoot)}`;
        throw faberError(message, stderr, code);
      };

      const flagSpellings = (flag) => {
        const out = [];
        if (flag.short) out.push(`-${flag.short}`);
        if (flag.long) out.push(`--${flag.long}`);
        return out;
      };

      const printHelp = (cmdLabel, text, flags, ops, isRoot) => {
        emitStdoutLine(usageLine(cmdLabel, flags, ops, isRoot));
        if (text) emitStdoutLine(`\n${text}`);
        if (flags.length > 0) {
          emitStdoutLine(isRoot && commands.length > 0 ? "\nGlobal Options:" : "\nOptions:");
          for (const flag of flags) {
            const label = flagSpellings(flag).join(", ") + (flag.flag ? "" : " <VALUE>");
            emitStdoutLine(`  ${label.padEnd(24)}${flag.desc || ""}`);
          }
        }
        if (ops.length > 0) {
          emitStdoutLine("\nOperands:");
          for (const op of ops) {
            emitStdoutLine(`  ${String(op.binding).padEnd(24)}${op.desc || ""}`);
          }
        }
        if (isRoot && commands.length > 0) {
          emitStdoutLine("\nCommands:");
          for (const cmd of commands) {
            const aliases = Array.isArray(cmd.aliases) && cmd.aliases.length > 0
              ? ` (alias: ${cmd.aliases.join(", ")})`
              : "";
            emitStdoutLine(`  ${cmd.path.join(" ").padEnd(24)}${cmd.desc || ""}${aliases}`);
          }
        }
        emitStdoutLine("\n  -h, --help              Print help");
        if (isRoot && version) emitStdoutLine("      --version           Print version");
      };

      const parseIntArg = (raw, label, binding, reject) => {
        const trimmed = String(raw);
        if (!/^[+-]?\d+$/.test(trimmed)) {
          reject(`invalid numerus value '${trimmed}' for ${label} '${binding}'`);
        }
        try {
          const bi = BigInt(trimmed);
          const min = -(1n << 63n);
          const max = (1n << 63n) - 1n;
          if (bi < min || bi > max) {
            reject(`invalid numerus value '${trimmed}' for ${label} '${binding}'`);
          }
          return bi;
        } catch {
          reject(`invalid numerus value '${trimmed}' for ${label} '${binding}'`);
        }
      };

      const storeDefault = (entry, isOption) => {
        const key = entry.binding;
        if (values.has(key)) return;
        const kind = entry.kind;
        const isRest = Boolean(entry.rest) || kind === "int-list" || kind === "text-list" || kind === "bytes-list";
        if (isRest) {
          const listKind = kind === "int-list" ? "int" : kind === "bytes-list" ? "bytes" : kind === "text-list" ? "text" : kind;
          values.set(key, { kind: "list", listKind, items: [] });
          return;
        }
        if (entry.default) {
          const d = entry.default;
          if (d.t === "bool") values.set(key, { kind: "bool", v: d.v ? 1 : 0 });
          else if (d.t === "int") values.set(key, { kind: "int", v: BigInt(d.v) });
          else if (d.t === "text") values.set(key, { kind: "text", v: String(d.v) });
          else values.set(key, { kind: "null" });
          return;
        }
        if (isOption && (entry.flag || kind === "bool")) {
          values.set(key, { kind: "bool", v: 0 });
          return;
        }
        values.set(key, { kind: "null" });
      };

      const storeValue = (entry, raw, label, reject) => {
        const kind = entry.kind;
        if (kind === "bool" || entry.flag) {
          values.set(entry.binding, { kind: "bool", v: 1 });
        } else if (kind === "int") {
          values.set(entry.binding, { kind: "int", v: parseIntArg(raw, label, entry.binding, reject) });
        } else if (kind === "bytes") {
          values.set(entry.binding, { kind: "bytes", v: String(raw) });
        } else {
          values.set(entry.binding, { kind: "text", v: String(raw) });
        }
      };

      const parseLevel = (raw, cmdLabel, text, flags, ops, isRoot) => {
        const reject = (message) => failUsage(message, cmdLabel, flags, ops, isRoot);
        const keyMap = new Map();
        for (const flag of flags) {
          storeDefault(flag, true);
          for (const sp of flagSpellings(flag)) keyMap.set(sp, flag);
        }
        for (const op of ops) storeDefault(op, false);

        const acceptsNegInt = ops.some((op) => op.kind === "int" || op.kind === "int-list");
        const positional = [];

        for (let i = 0; i < raw.length; i += 1) {
          const item = raw[i];
          if (item === "--help" || item === "-h") {
            printHelp(cmdLabel, text, flags, ops, isRoot);
            throw faberError("help", "", 0);
          }
          if (item === "--version" && isRoot && version) {
            emitStdoutLine(version);
            throw faberError("version", "", 0);
          }
          if (item === "--") {
            if (isRoot && commands.length > 0) {
              return raw.slice(i + 1);
            }
            for (let j = i + 1; j < raw.length; j += 1) positional.push(raw[j]);
            break;
          }
          if (item.startsWith("-") && item.length > 1) {
            const eq = item.indexOf("=");
            const key = eq >= 0 ? item.slice(0, eq) : item;
            const flag = keyMap.get(key);
            if (!flag) {
              if (acceptsNegInt && /^-\d+$/.test(item) && !(isRoot && commands.length > 0)) {
                positional.push(item);
                continue;
              }
              reject(`unknown option '${item}'`);
            }
            if (flag.flag || flag.kind === "bool") {
              values.set(flag.binding, { kind: "bool", v: 1 });
            } else {
              let val;
              if (eq >= 0) {
                val = item.slice(eq + 1);
              } else if (i + 1 < raw.length) {
                i += 1;
                val = raw[i];
              } else {
                reject(`missing value for ${key}`);
              }
              storeValue(flag, val, "option", reject);
            }
          } else if (isRoot && commands.length > 0) {
            return raw.slice(i);
          } else {
            positional.push(item);
          }
        }

        let posIdx = 0;
        for (const op of ops) {
          const isRest = Boolean(op.rest) || op.kind === "int-list" || op.kind === "text-list" || op.kind === "bytes-list";
          if (isRest) {
            const listKind = op.kind === "int-list" ? "int" : op.kind === "bytes-list" ? "bytes" : op.kind === "text-list" ? "text" : op.kind;
            const items = [];
            while (posIdx < positional.length) {
              const rawVal = positional[posIdx];
              posIdx += 1;
              if (listKind === "int") items.push(parseIntArg(rawVal, "operand", op.binding, reject));
              else items.push(rawVal);
            }
            values.set(op.binding, { kind: "list", listKind, items });
            continue;
          }
          if (posIdx >= positional.length) {
            if (op.default) {
              storeDefault(op, false);
              continue;
            }
            reject(`missing operand '${op.binding}'`);
          }
          storeValue(op, positional[posIdx], "operand", reject);
          posIdx += 1;
        }
        if (posIdx < positional.length) {
          reject(`unexpected operand '${positional[posIdx]}'`);
        }
        return [];
      };

      cliValues = values;
      const tail = parseLevel(cliArgv, rootName, summary, sharedOpts.concat(rootOpts), rootOps, true);
      if (commands.length === 0) return -1;

      if (tail.length > 0) {
        const candidates = [];
        for (let ci = 0; ci < commands.length; ci += 1) {
          const cmd = commands[ci];
          candidates.push({ pattern: cmd.path, ci });
          for (const alias of cmd.aliases || []) {
            const parts = String(alias).split("/").filter(Boolean);
            if (parts.length > 0) candidates.push({ pattern: parts, ci });
          }
        }
        candidates.sort((a, b) => b.pattern.length - a.pattern.length);
        for (const cand of candidates) {
          const pat = cand.pattern;
          if (tail.length < pat.length) continue;
          let match = true;
          for (let k = 0; k < pat.length; k += 1) {
            if (tail[k] !== pat[k]) {
              match = false;
              break;
            }
          }
          if (!match) continue;
          const cmd = commands[cand.ci];
          const cmdLabel = `${rootName} ${cmd.path.join(" ")}`;
          const cmdFlags = sharedOpts.concat(Array.isArray(cmd.options) ? cmd.options : []);
          const cmdOps = sharedOps.concat(Array.isArray(cmd.operands) ? cmd.operands : []);
          parseLevel(tail.slice(pat.length), cmdLabel, cmd.desc || null, cmdFlags, cmdOps, false);
          return cand.ci;
        }
        if (mounted) {
          const depth = Math.max(...commands.map((c) => c.path.length));
          failUsage(`unknown command '${tail.slice(0, depth).join(" ")}'`, rootName, sharedOpts, [], true);
        }
        const msg = `unknown command '${tail[0]}'`;
        throw faberError(msg, `error: ${msg}`, 2);
      }

      if (mounted) {
        failUsage("unknown command ''", rootName, sharedOpts, [], true);
      }
      printHelp(rootName, summary, sharedOpts, [], true);
      throw faberError("missing command", "", 2);
    },
    __faber_rt_v1_cli_has(keyPtr) {
      const entry = cliValues.get(texts.read(keyPtr));
      return entry && entry.kind !== "null" ? 1 : 0;
    },
    __faber_rt_v1_cli_get_i64(keyPtr) {
      const entry = cliValues.get(texts.read(keyPtr));
      if (!entry || entry.kind === "null") return 0n;
      if (entry.kind === "int") return entry.v;
      if (entry.kind === "bool") return BigInt(entry.v);
      return 0n;
    },
    __faber_rt_v1_cli_get_ptr(keyPtr) {
      const entry = cliValues.get(texts.read(keyPtr));
      if (!entry || entry.kind === "null") return 0;
      if (entry.kind === "bool") return entry.v;
      if (entry.kind === "text") return texts.intern(entry.v);
      if (entry.kind === "bytes") {
        const items = Array.from(UTF8_ENCODER.encode(entry.v), BigInt);
        return handles.alloc({ kind: "array", elemKind: 1, items });
      }
      if (entry.kind === "list") {
        if (entry.listKind === "int") {
          return handles.alloc({ kind: "array", elemKind: 1, items: entry.items.slice() });
        }
        if (entry.listKind === "bytes") {
          const rows = entry.items.map((s) =>
            BigInt(handles.alloc({ kind: "array", elemKind: 1, items: Array.from(UTF8_ENCODER.encode(s), BigInt) }))
          );
          return handles.alloc({ kind: "array", elemKind: 3, items: rows });
        }
        const strs = entry.items.map((s) => BigInt(texts.intern(s)));
        return handles.alloc({ kind: "array", elemKind: 4, items: strs });
      }
      return 0;
    },

    // --- Tuples (iuncta) ---
    __faber_rt_v1_tuple_new(len) {
      return handles.alloc({
        kind: "tuple",
        items: new Array(len).fill(0n),
        kinds: new Array(len).fill(1),
      });
    },
    __faber_rt_v1_tuple_set(h, idx, val, kind) {
      const tup = handles.get(h);
      tup.items[idx] = val;
      tup.kinds[idx] = kind;
    },
    __faber_rt_v1_tuple_get(h, idx) {
      const tup = handles.get(h);
      if (idx < 0 || idx >= tup.items.length) {
        throw faberError(`tuple index out of bounds: ${idx}`, `error: tuple index out of bounds: ${idx}`, 70);
      }
      return tup.items[idx];
    },

    // --- Complex (cf32 / cf64) ---
    __faber_rt_v1_complex_new(re, im, isF32) {
      const f = isF32 !== 0 ? Math.fround : (x) => x;
      return handles.alloc({ kind: "complex", re: f(re), im: f(im), isF32: isF32 !== 0 });
    },
    __faber_rt_v1_complex_part(h, which) {
      const c = handles.get(h);
      return which === 0 ? c.re : c.im;
    },
    __faber_rt_v1_complex_abs(h) {
      const c = handles.get(h);
      const r = Math.hypot(c.re, c.im);
      return c.isF32 ? Math.fround(r) : r;
    },
    __faber_rt_v1_complex_op(op, aH, bH) {
      const a = handles.get(aH);
      const isF32 = a.isF32;
      const f = isF32 ? Math.fround : (x) => x;
      let re = 0;
      let im = 0;
      if (op <= 3) {
        const b = handles.get(bH);
        if (op === 0) {
          re = a.re + b.re;
          im = a.im + b.im;
        } else if (op === 1) {
          re = a.re - b.re;
          im = a.im - b.im;
        } else if (op === 2) {
          re = a.re * b.re - a.im * b.im;
          im = a.re * b.im + a.im * b.re;
        } else {
          const d = b.re * b.re + b.im * b.im;
          re = (a.re * b.re + a.im * b.im) / d;
          im = (a.im * b.re - a.re * b.im) / d;
        }
      } else if (op === 4) {
        re = -a.re;
        im = -a.im;
      } else if (op === 5) {
        re = a.re;
        im = -a.im;
      } else if (op === 6) {
        const e = Math.exp(a.re);
        re = e * Math.cos(a.im);
        im = e * Math.sin(a.im);
      } else if (op === 7) {
        re = Math.log(Math.hypot(a.re, a.im));
        im = Math.atan2(a.im, a.re);
      } else if (op === 8) {
        const r = Math.hypot(a.re, a.im);
        re = Math.sqrt(Math.max(0, (r + a.re) / 2));
        const mag = Math.sqrt(Math.max(0, (r - a.re) / 2));
        im = a.im < 0 || Object.is(a.im, -0) ? -mag : mag;
      } else if (op === 9) {
        re = Math.sin(a.re) * Math.cosh(a.im);
        im = Math.cos(a.re) * Math.sinh(a.im);
      } else if (op === 10) {
        re = Math.cos(a.re) * Math.cosh(a.im);
        im = -Math.sin(a.re) * Math.sinh(a.im);
      }
      return handles.alloc({ kind: "complex", re: f(re), im: f(im), isF32 });
    },

    // --- Queue & Stack ---
    __faber_rt_v1_qstack_new(isStack, elemKind, cap) {
      return handles.alloc({
        kind: isStack !== 0 ? "stack" : "queue",
        elemKind,
        cap,
        items: [],
      });
    },
    __faber_rt_v1_qstack_from_list(listH, isStack) {
      const arr = handles.get(listH);
      return handles.alloc({
        kind: isStack !== 0 ? "stack" : "queue",
        elemKind: arr.elemKind,
        cap: -1,
        items: arr.items.slice(),
      });
    },
    __faber_rt_v1_qstack_to_list(h) {
      const col = handles.get(h);
      return handles.alloc({
        kind: "array",
        elemKind: col.elemKind,
        items: col.items.slice(),
      });
    },
    __faber_rt_v1_qstack_push(h, raw) {
      const col = handles.get(h);
      if (col.cap >= 0 && col.items.length >= col.cap) {
        if (raiseHostError("bounded collection push at capacity")) return;
        throw faberError("bounded collection push at capacity", "error[ERR027]: bounded collection push at capacity", 70);
      }
      col.items.push(col.elemKind === 2 ? i64BitsToF64(raw) : raw);
    },
    __faber_rt_v1_qstack_pop(h) {
      const col = handles.get(h);
      if (col.items.length === 0) {
        return handles.alloc({ kind: "option", elemKind: col.elemKind, present: false, value: 0n });
      }
      const item = col.kind === "stack" ? col.items.pop() : col.items.shift();
      return handles.alloc({ kind: "option", elemKind: col.elemKind, present: true, value: item });
    },
    __faber_rt_v1_qstack_arith(op, aRaw, bRaw, aIsCol, bIsCol, elemIsFloat) {
      const aCol = aIsCol !== 0 ? handles.get(Number(aRaw)) : null;
      const bCol = bIsCol !== 0 ? handles.get(Number(bRaw)) : null;
      if (aCol && bCol && aCol.items.length !== bCol.items.length) {
        if (raiseHostError("list add length mismatch")) return 0;
        throw faberError("list add length mismatch", "error: list add length mismatch", 70);
      }
      const refCol = aCol ?? bCol;
      const len = refCol.items.length;
      const outKind = refCol.kind;
      const outCap = aCol && bCol
        ? (aCol.cap >= 0 && bCol.cap >= 0 ? Math.min(aCol.cap, bCol.cap) : (aCol.cap >= 0 ? aCol.cap : bCol.cap))
        : refCol.cap;
      const isF = elemIsFloat !== 0 || op === 6;
      const outItems = new Array(len);
      for (let i = 0; i < len; i += 1) {
        const av = aCol ? aCol.items[i] : (elemIsFloat !== 0 ? i64BitsToF64(aRaw) : aRaw);
        const bv = bCol ? bCol.items[i] : (elemIsFloat !== 0 ? i64BitsToF64(bRaw) : bRaw);
        if (isF) {
          const x = Number(av);
          const y = Number(bv);
          if (op === 0) outItems[i] = x + y;
          else if (op === 1) outItems[i] = x - y;
          else if (op === 2 || op === 5) outItems[i] = x * y;
          else if (op === 3 || op === 6) outItems[i] = x / y;
          else if (op === 4) {
            const rest = x % y;
            if (rest === 0) outItems[i] = y < 0 || Object.is(y, -0) ? -0 : 0;
            else if ((rest < 0) !== (y < 0)) outItems[i] = rest + y;
            else outItems[i] = rest;
          } else outItems[i] = x + y;
        } else {
          const x = BigInt(av);
          const y = BigInt(bv);
          if (op === 0) outItems[i] = BigInt.asIntN(64, x + y);
          else if (op === 1) outItems[i] = BigInt.asIntN(64, x - y);
          else if (op === 2 || op === 5) outItems[i] = BigInt.asIntN(64, x * y);
          else if (op === 3) {
            if (y === 0n) {
              if (raiseHostError("integer division by zero")) return 0;
              throw faberError("integer division by zero", "error[ERR032]: integer division failed", 70);
            }
            const q = x / y;
            const r = x % y;
            outItems[i] = BigInt.asIntN(64, r !== 0n && ((x < 0n) !== (y < 0n)) ? q - 1n : q);
          } else if (op === 4) {
            if (y === 0n) {
              if (raiseHostError("integer modulo by zero")) return 0;
              throw faberError("integer modulo by zero", "error[ERR034]: modular division failed", 70);
            }
            const r = x % y;
            outItems[i] = BigInt.asIntN(64, r !== 0n && ((x < 0n) !== (y < 0n)) ? r + y : r);
          } else outItems[i] = BigInt.asIntN(64, x + y);
        }
      }
      return handles.alloc({
        kind: outKind,
        elemKind: isF ? 2 : 1,
        cap: outCap,
        items: outItems,
      });
    },

    // --- Fixed-size vectors & matrices ---
    __faber_rt_v1_vec_from_list(listH, elemH, rows, cols) {
      const elem = texts.read(elemH);
      const isMat = rows > 0;
      const count = isMat ? rows * cols : cols;
      const items = new Array(count);
      const spec = vecSpec(elem);
      if (listH === 0) {
        const z = spec.cls === "float" ? 0 : spec.cls === "bool" ? false : 0n;
        items.fill(z);
        return handles.alloc({ kind: isMat ? "matrix" : "vector", rows: isMat ? rows : 0, cols, elem, items });
      }
      const arr = handles.get(listH);
      if (!isMat) {
        if (arr.items.length !== cols) {
          const msg = `expected vector length ${cols}, got ${arr.items.length}`;
          if (raiseHostError(msg)) return 0;
          throw faberError(msg, `error: ${msg}`, 70);
        }
        for (let i = 0; i < cols; i += 1) items[i] = vecCastVal(arr.items[i], spec, elem);
      } else {
        if (arr.items.length !== rows) {
          const msg = `expected matrix rows ${rows}, got ${arr.items.length}`;
          if (raiseHostError(msg)) return 0;
          throw faberError(msg, `error: ${msg}`, 70);
        }
        for (let r = 0; r < rows; r += 1) {
          const rowArr = handles.get(Number(arr.items[r]));
          if (rowArr.items.length !== cols) {
            const msg = `expected matrix cols ${cols}, got ${rowArr.items.length}`;
            if (raiseHostError(msg)) return 0;
            throw faberError(msg, `error: ${msg}`, 70);
          }
          for (let c = 0; c < cols; c += 1) items[r * cols + c] = vecCastVal(rowArr.items[c], spec, elem);
        }
      }
      return handles.alloc({ kind: isMat ? "matrix" : "vector", rows: isMat ? rows : 0, cols, elem, items });
    },
    __faber_rt_v1_vec_to_list(h) {
      const v = handles.get(h);
      const spec = vecSpec(v.elem);
      const ek = spec.cls === "float" ? 2 : spec.cls === "bool" ? 4 : 1;
      const pack = (x) => spec.cls === "float" ? Number(x) : spec.cls === "bool" ? (x ? 1n : 0n) : BigInt(x);
      if (v.kind === "vector") {
        return handles.alloc({ kind: "array", elemKind: ek, items: v.items.map(pack) });
      }
      const rows = [];
      for (let r = 0; r < v.rows; r += 1) {
        const rowItems = [];
        for (let c = 0; c < v.cols; c += 1) rowItems.push(pack(v.items[r * v.cols + c]));
        rows.push(BigInt(handles.alloc({ kind: "array", elemKind: ek, items: rowItems })));
      }
      return handles.alloc({ kind: "array", elemKind: 3, items: rows });
    },
    __faber_rt_v1_vec_get_f64(h, r, c) {
      const v = handles.get(h);
      const idx = vecIndex(v, Number(r), Number(c));
      if (idx < 0) return 0;
      return Number(v.items[idx]);
    },
    __faber_rt_v1_vec_get_i64(h, r, c) {
      const v = handles.get(h);
      const idx = vecIndex(v, Number(r), Number(c));
      if (idx < 0) return 0n;
      const val = v.items[idx];
      if (typeof val === "boolean") return val ? 1n : 0n;
      return BigInt.asIntN(64, BigInt(val));
    },
    __faber_rt_v1_vec_set_f64(h, r, c, val) {
      const v = handles.get(h);
      const idx = vecIndex(v, Number(r), Number(c));
      if (idx < 0) return;
      v.items[idx] = v.elem === "f32" ? Math.fround(val) : val;
    },
    __faber_rt_v1_vec_set_i64(h, r, c, val) {
      const v = handles.get(h);
      const idx = vecIndex(v, Number(r), Number(c));
      if (idx < 0) return;
      const spec = vecSpec(v.elem);
      v.items[idx] = vecCastVal(val, spec, v.elem);
    },
    __faber_rt_v1_vec_binop(opH, aRaw, aKind, bRaw, bKind, outElemH) {
      const op = texts.read(opH);
      const outElem = outElemH ? texts.read(outElemH) : "";
      const aVec = aKind === 0 ? handles.get(Number(aRaw)) : null;
      const bVec = bKind === 0 ? handles.get(Number(bRaw)) : null;
      const unpackScalar = (raw, kind) => {
        if (kind === 2) return i64BitsToF64(raw);
        if (kind === 3) return Number(raw) !== 0;
        if (kind === 4) return BigInt.asUintN(64, BigInt(raw));
        return BigInt(raw);
      };
      if (op === "eq" || op === "not-eq" || op === "ne" || op === "strict-eq" || op === "strict-not-eq" || op === "approx-eq" || op === "approx-not-eq") {
        const eq = aVec && bVec && aggregateEq(Number(aRaw), Number(bRaw)) === 1;
        const neg = op === "not-eq" || op === "ne" || op === "strict-not-eq" || op === "approx-not-eq";
        return (neg ? !eq : eq) ? 1n : 0n;
      }
      if (op === "dot") {
        if (aVec && bVec && aVec.kind === "vector" && bVec.kind === "vector") {
          const spec = vecSpec(outElem || aVec.elem);
          if (spec.cls === "float") {
            let acc = 0;
            for (let i = 0; i < aVec.cols; i += 1) acc += Number(aVec.items[i]) * Number(bVec.items[i]);
            return f64ToI64Bits(spec.bits === 32 ? Math.fround(acc) : acc);
          }
          let acc = 0n;
          for (let i = 0; i < aVec.cols; i += 1) acc += BigInt(aVec.items[i]) * BigInt(bVec.items[i]);
          return BigInt.asIntN(64, vecCheckInt(acc, spec, aVec.elem));
        }
        return vecMatmul(aVec, bVec, outElem);
      }
      if (op === "matmul" || op === "applica") return vecMatmul(aVec, bVec, outElem);
      if (op === "cross") {
        const elem = outElem || aVec.elem;
        const spec = vecSpec(elem);
        const ax = aVec.items, bx = bVec.items;
        const items = spec.cls === "float"
          ? [ax[1] * bx[2] - ax[2] * bx[1], ax[2] * bx[0] - ax[0] * bx[2], ax[0] * bx[1] - ax[1] * bx[0]].map((x) => spec.bits === 32 ? Math.fround(x) : x)
          : [ax[1] * bx[2] - ax[2] * bx[1], ax[2] * bx[0] - ax[0] * bx[2], ax[0] * bx[1] - ax[1] * bx[0]].map((x) => vecCheckInt(x, spec, elem));
        return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: 3, elem, items }));
      }
      if (op === "tensor-product") {
        const elem = outElem || aVec.elem;
        const spec = vecSpec(elem);
        const R = aVec.cols, C = bVec.cols;
        const items = new Array(R * C);
        for (let r = 0; r < R; r += 1) {
          for (let c = 0; c < C; c += 1) {
            items[r * C + c] = spec.cls === "float"
              ? (spec.bits === 32 ? Math.fround(Number(aVec.items[r]) * Number(bVec.items[c])) : Number(aVec.items[r]) * Number(bVec.items[c]))
              : vecCheckInt(BigInt(aVec.items[r]) * BigInt(bVec.items[c]), spec, elem);
          }
        }
        return BigInt(handles.alloc({ kind: "matrix", rows: R, cols: C, elem, items }));
      }
      const ref = aVec || bVec;
      const isCmp = op === "lt" || op === "lt-eq" || op === "le" || op === "gt" || op === "gt-eq" || op === "ge" || op === "lane-eq" || op === "lane-ne";
      const isLogic = op === "and" || op === "or";
      const isTrueDiv = op === "true-div";
      const elem = isCmp || isLogic ? "bool" : isTrueDiv ? (outElem || "f64") : (outElem || ref.elem);
      const spec = vecSpec(elem);
      const inSpec = vecSpec(ref.elem);
      const aScalar = aVec ? null : unpackScalar(aRaw, aKind);
      const bScalar = bVec ? null : unpackScalar(bRaw, bKind);
      const n = ref.items.length;
      const items = new Array(n);
      for (let i = 0; i < n; i += 1) {
        const x = aVec ? aVec.items[i] : aScalar;
        const y = bVec ? bVec.items[i] : bScalar;
        items[i] = vecLaneBinop(op, x, y, spec, inSpec, elem);
      }
      return BigInt(handles.alloc({ kind: ref.kind, rows: ref.rows, cols: ref.cols, elem, items }));
    },
    __faber_rt_v1_vec_unary(opH, aH, arg1Raw, arg2Raw, argKinds) {
      const op = texts.read(opH);
      const a = handles.get(aH);
      const k1 = argKinds & 0xf;
      const k2 = (argKinds >> 4) & 0xf;
      const unpack = (raw, k) => {
        if (k === 0) return handles.get(Number(raw));
        if (k === 2) return i64BitsToF64(raw);
        if (k === 3) return Number(raw) !== 0;
        if (k === 4) return BigInt.asUintN(64, BigInt(raw));
        return BigInt(raw);
      };
      if (op.startsWith("swizzle:")) {
        const pat = op.slice(8);
        const lanes = [];
        for (let i = 0; i < pat.length; i += 1) {
          const idx = vecSwizzleIdx(pat[i]);
          if (idx < 0 || idx >= a.cols) {
            const msg = `invalid swizzle lane '${pat[i]}'`;
            if (raiseHostError(msg)) return 0n;
            throw faberError(msg, `error[ERR019]: ${msg}`, 70);
          }
          lanes.push(a.items[idx]);
        }
        if (lanes.length === 1) {
          const v = lanes[0];
          const spec = vecSpec(a.elem);
          if (spec.cls === "float") return f64ToI64Bits(Number(v));
          if (spec.cls === "bool") return v ? 1n : 0n;
          return BigInt.asIntN(64, BigInt(v));
        }
        return BigInt(handles.alloc({ kind: "vector", rows: 0, cols: lanes.length, elem: a.elem, items: lanes }));
      }
      if (op === "rows") return BigInt(a.rows);
      if (op === "cols") return BigInt(a.cols);
      if (op === "len" || op === "length" || op === "longitudo") return BigInt(a.items.length);
      if (op === "sum" || op === "summa" || op === "mean" || op === "norm") {
        const spec = vecSpec(a.elem);
        if (spec.cls === "float") {
          let acc = 0;
          for (const x of a.items) acc += op === "norm" ? Number(x) * Number(x) : Number(x);
          if (op === "mean") acc /= a.items.length;
          if (op === "norm") acc = Math.sqrt(acc);
          return f64ToI64Bits(spec.bits === 32 ? Math.fround(acc) : acc);
        }
        let acc = 0n;
        for (const x of a.items) acc += BigInt(x);
        return BigInt.asIntN(64, acc);
      }
      if (op === "transpose") {
        const R = a.rows, C = a.cols;
        const items = new Array(R * C);
        for (let r = 0; r < R; r += 1) for (let c = 0; c < C; c += 1) items[c * R + r] = a.items[r * C + c];
        return BigInt(handles.alloc({ kind: "matrix", rows: C, cols: R, elem: a.elem, items }));
      }
      if (op === "inversa") return BigInt(vecInverseOption(a));
      if (op === "determinans") return f64ToI64Bits(vecDet(a));
      if (op === "normalize") {
        let s = 0;
        for (const x of a.items) s += Number(x) * Number(x);
        const len = Math.sqrt(s);
        const spec = vecSpec(a.elem);
        const items = a.items.map((x) => spec.bits === 32 ? Math.fround(Number(x) / len) : Number(x) / len);
        return BigInt(handles.alloc({ kind: a.kind, rows: a.rows, cols: a.cols, elem: a.elem, items }));
      }
      const spec = vecSpec(a.elem);
      const b = k1 !== 15 ? unpack(arg1Raw, k1) : null;
      const c = k2 !== 15 ? unpack(arg2Raw, k2) : null;
      const items = new Array(a.items.length);
      for (let i = 0; i < a.items.length; i += 1) {
        const x = a.items[i];
        if (op === "fma") {
          const y = k1 === 0 ? b.items[i] : b;
          const z = k2 === 0 ? c.items[i] : c;
          const res = fmaF64(Number(x), Number(y), Number(z));
          items[i] = spec.bits === 32 ? Math.fround(res) : res;
        } else if (op === "lerp") {
          const y = k1 === 0 ? b.items[i] : b;
          const t = k2 === 0 ? c.items[i] : c;
          const res = Number(x) + (Number(y) - Number(x)) * Number(t);
          items[i] = spec.bits === 32 ? Math.fround(res) : res;
        } else if (op === "clamp") {
          const lo = k1 === 0 ? b.items[i] : b;
          const hi = k2 === 0 ? c.items[i] : c;
          items[i] = spec.cls === "float"
            ? (spec.bits === 32 ? Math.fround(Math.min(Math.max(Number(x), Number(lo)), Number(hi))) : Math.min(Math.max(Number(x), Number(lo)), Number(hi)))
            : (x < lo ? lo : x > hi ? hi : x);
        } else {
          items[i] = vecLaneUnary(op, x, spec, a.elem);
        }
      }
      return BigInt(handles.alloc({ kind: a.kind, rows: a.rows, cols: a.cols, elem: a.elem, items }));
    },
    __faber_rt_v1_vec_select(maskH, aRaw, aKind, bRaw, bKind) {
      const m = handles.get(maskH);
      const aVec = aKind === 0 ? handles.get(Number(aRaw)) : null;
      const bVec = bKind === 0 ? handles.get(Number(bRaw)) : null;
      const ref = aVec || bVec;
      const elem = ref ? ref.elem : (aKind === 2 || bKind === 2 ? "f64" : aKind === 3 || bKind === 3 ? "bool" : "i64");
      const spec = vecSpec(elem);
      const unpack = (raw, k) => {
        if (k === 2) return i64BitsToF64(raw);
        if (k === 3) return Number(raw) !== 0;
        if (k === 4) return BigInt.asUintN(64, BigInt(raw));
        return BigInt(raw);
      };
      const aSc = aVec ? null : vecCastVal(unpack(aRaw, aKind), spec, elem);
      const bSc = bVec ? null : vecCastVal(unpack(bRaw, bKind), spec, elem);
      const items = new Array(m.items.length);
      for (let i = 0; i < m.items.length; i += 1) {
        items[i] = m.items[i] ? (aVec ? aVec.items[i] : aSc) : (bVec ? bVec.items[i] : bSc);
      }
      return handles.alloc({ kind: m.kind, rows: m.rows, cols: m.cols, elem, items });
    },
    __faber_rt_v1_vec_cast(h, targetElemH) {
      const v = handles.get(h);
      const elem = texts.read(targetElemH);
      const spec = vecSpec(elem);
      const items = v.items.map((x) => vecCastVal(x, spec, elem));
      return handles.alloc({ kind: v.kind, rows: v.rows, cols: v.cols, elem, items });
    },
    __faber_rt_v1_vec_text(h) {
      const v = handles.get(h);
      const fmt = (x) => {
        if (v.elem === "bool") return x ? displayTokens.true : displayTokens.false;
        if (v.elem === "f32") return formatF32(Number(x));
        if (v.elem === "f64" || v.elem === "float" || v.elem === "f16" || v.elem === "bf16") return formatFloat(Number(x));
        return BigInt(x).toString();
      };
      if (v.kind === "vector") return texts.intern("[" + v.items.map(fmt).join(", ") + "]");
      const rowStrs = [];
      for (let r = 0; r < v.rows; r += 1) {
        const cols = [];
        for (let c = 0; c < v.cols; c += 1) cols.push(fmt(v.items[r * v.cols + c]));
        rowStrs.push("[" + cols.join(", ") + "]");
      }
      return texts.intern("[" + rowStrs.join(", ") + "]");
    },

    // --- Heap (priority queue) ---
    __faber_rt_v1_heap_new(elemKind, cap, descAndCmp) {
      const desc = (descAndCmp & 1) !== 0;
      const cmpKind = descAndCmp >> 1;
      return handles.alloc({
        kind: "heap",
        elemKind,
        cmpKind,
        cap,
        desc,
        items: [],
      });
    },
    __faber_rt_v1_heap_push(h, raw) {
      const hp = handles.get(h);
      if (hp.cap >= 0 && hp.items.length >= hp.cap) {
        if (raiseHostError("bounded collection push at capacity")) return;
        throw faberError("bounded collection push at capacity", "error[ERR027]: bounded collection push at capacity", 70);
      }
      const val = hp.elemKind === 2 ? i64BitsToF64(raw) : raw;
      const items = hp.items;
      const better = (a, b) => {
        let c = 0;
        if (hp.cmpKind === 1) c = cmpFloatTotal(Number(a), Number(b));
        else if (hp.cmpKind === 2) c = utf8Cmp(texts.read(Number(a)), texts.read(Number(b)));
        else c = a < b ? -1 : a > b ? 1 : 0;
        return hp.desc ? c > 0 : c < 0;
      };
      items.push(val);
      let idx = items.length - 1;
      while (idx > 0) {
        const parent = (idx - 1) >> 1;
        if (better(items[idx], items[parent])) {
          const tmp = items[idx];
          items[idx] = items[parent];
          items[parent] = tmp;
          idx = parent;
        } else break;
      }
    },
    __faber_rt_v1_heap_peek(h) {
      const hp = handles.get(h);
      if (hp.items.length === 0) {
        return handles.alloc({ kind: "option", elemKind: hp.elemKind, present: false, value: 0n });
      }
      return handles.alloc({ kind: "option", elemKind: hp.elemKind, present: true, value: hp.items[0] });
    },
    __faber_rt_v1_heap_pop(h) {
      const hp = handles.get(h);
      const items = hp.items;
      if (items.length === 0) {
        return handles.alloc({ kind: "option", elemKind: hp.elemKind, present: false, value: 0n });
      }
      const top = items[0];
      const last = items.pop();
      if (items.length > 0) {
        items[0] = last;
        const better = (a, b) => {
          let c = 0;
          if (hp.cmpKind === 1) c = cmpFloatTotal(Number(a), Number(b));
          else if (hp.cmpKind === 2) c = utf8Cmp(texts.read(Number(a)), texts.read(Number(b)));
          else c = a < b ? -1 : a > b ? 1 : 0;
          return hp.desc ? c > 0 : c < 0;
        };
        let idx = 0;
        const n = items.length;
        while (true) {
          const left = idx * 2 + 1;
          const right = left + 1;
          let best = idx;
          if (left < n && better(items[left], items[best])) best = left;
          if (right < n && better(items[right], items[best])) best = right;
          if (best === idx) break;
          const tmp = items[idx];
          items[idx] = items[best];
          items[best] = tmp;
          idx = best;
        }
      }
      return handles.alloc({ kind: "option", elemKind: hp.elemKind, present: true, value: top });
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
    return { module: mod, instance, exports: instance.exports, answer, texts, handles, createSession, getExitCode: () => exitCode };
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
    return { module: mod, instance, exports: instance.exports, answer, texts, handles, createSession, getExitCode: () => exitCode };
  }

  return { instantiate, instantiateAsync, answer, texts, handles, createSession, getExitCode: () => exitCode };
}

export function instantiateFaber(input, options = {}) {
  return buildFaberHost(options).instantiate(input);
}

export function instantiateFaberAsync(input, options = {}) {
  return buildFaberHost(options).instantiateAsync(input);
}
