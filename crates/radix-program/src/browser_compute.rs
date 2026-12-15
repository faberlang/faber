//! Browser-product compute loader assets, generated only for configured wasm products.
//!
//! The caller supplies the basenames actually copied into its staging directory. The
//! resulting modules live beside those binaries in `generated/wasm`.
//!
//! Scheduling and host ABI laws (preserved from the browser wasm host contract):
//! - Compile wasm asynchronously on the page (`WebAssembly.compile`) and pass the compiled
//!   `WebAssembly.Module` into the worklet via structured cloning (`processorOptions`, never
//!   a transfer list).
//! - Instantiate synchronously on the worklet scope via `instantiateFaber` in the
//!   `AudioWorkletProcessor` constructor; never `fetch`, compile, or instantiate inside
//!   `process()`.
//! - Each worklet instance owns isolated host state and invokes its configured wasm export
//!   each quantum, failing closed on missing module, missing export, missing linear memory,
//!   or runtime/ABI errors rather than emitting undiagnosed silence.

/// Real browser host ABI, embedded so installed builders do not need a source checkout.
pub const BROWSER_HOST: &str = r##"// Embedded browser host runtime (unified from faber-emit/wasm/runtime/core.mjs).
// Unified zero-dependency JS host runtime for `faber-emit-wasm`.
// Shared by `browser.mjs` and `host.mjs` so browser and Node hosts never drift.

const UTF8_DECODER = new TextDecoder("utf-8");

// UTF-8 byte order agrees with Unicode scalar order for valid text.
function compareText(a, b) {
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {
    const x = a.codePointAt(i), y = b.codePointAt(j);
    if (x !== y) return x < y ? -1 : 1;
    i += x > 0xffff ? 2 : 1;
    j += y > 0xffff ? 2 : 1;
  }
  return i < a.length ? 1 : j < b.length ? -1 : 0;
}

function createTextStore(getMemory) {
  const strings = [""]; // handle 0 = ""
  const byValue = new Map([["", 0]]);

  function intern(str) {
    const s = String(str);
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
    const mem = getMemory();
    if (!mem) throw new Error("wasm module does not export linear memory");
    const byteOffset = ptr >>> 0;
    const byteLength = len >>> 0;
    if (byteOffset + byteLength > mem.buffer.byteLength) {
      throw new Error(
        `text_from_mem out of bounds: offset ${byteOffset} + ${byteLength} bytes exceeds memory size ${mem.buffer.byteLength}`
      );
    }
    const bytes = new Uint8Array(mem.buffer, byteOffset, byteLength);
    return UTF8_DECODER.decode(bytes);
  }

  return { intern, read, readMem };
}

function createHandleTable() {
  const items = [null]; // 0 reserved for none/null
  function alloc(val) {
    const id = items.length;
    items.push(val);
    return id;
  }
  function get(id, expectedKind) {
    if (!Number.isInteger(id) || id <= 0 || id >= items.length) {
      throw new Error(`invalid faber host handle: ${id} (allocated: ${items.length - 1})`);
    }
    const entry = items[id];
    if (expectedKind && entry.kind !== expectedKind) {
      throw new Error(`faber host handle ${id} has kind '${entry.kind}', expected '${expectedKind}'`);
    }
    return entry;
  }
  return { alloc, get };
}

function formatFloat(v) {
  if (Number.isFinite(v) && Number.isInteger(v)) return v.toFixed(1);
  return String(v);
}

function formatFloat32(v) {
  const t = Math.fround(v);
  if (!Number.isFinite(t)) return String(t);
  // Shortest round-trip digits, then positional form (signed zero, integral .0).
  let e = t.toExponential();
  for (let p = 0; p < 9; p++) {
    e = t.toExponential(p);
    if (Math.fround(Number(e)) === t) break;
  }
  const m = /^(-?)(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(e);
  const sign = Object.is(t, -0) ? "-" : m[1];
  const digits = m[2] + (m[3] ?? "");
  const n = Number(m[4]);
  let body;
  if (n < 0) body = "0." + "0".repeat(-n - 1) + digits;
  else if (digits.length <= n + 1) body = digits + "0".repeat(n + 1 - digits.length) + ".0";
  else body = digits.slice(0, n + 1) + "." + digits.slice(n + 1);
  return sign + body;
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

export function buildFaberHost({ onDiagnostic = () => {}, seams = null, external = null } = {}) {
  let instanceRef = null;
  const getMemory = () => instanceRef?.exports?.memory ?? null;
  const texts = createTextStore(getMemory);
  const handles = createHandleTable();
  const displayTokens = { true: "true", false: "false", none: "none", tuple: "tuple" };

  function emitLine(line) {
    onDiagnostic(String(line));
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
    __faber_rt_v1_write_nota_text(h) {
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

    // --- Text literal & full string operations (GAP-HOST-1) ---
    __faber_rt_v1_text_from_mem(ptr, len) {
      return texts.intern(texts.readMem(ptr, len));
    },
    __faber_rt_v1_text_from_i64(v) {
      return texts.intern(v.toString());
    },
    __faber_rt_v1_text_i64(v) {
      return texts.intern(v.toString());
    },
    __faber_rt_v1_text_from_f64(v) {
      return texts.intern(formatFloat(v));
    },
    __faber_rt_v1_text_f64(v) {
      return texts.intern(formatFloat(v));
    },
    __faber_rt_v1_text_from_bool(v) {
      return texts.intern(v ? displayTokens.true : displayTokens.false);
    },
    __faber_rt_v1_text_i1(v) {
      return texts.intern(v ? displayTokens.true : displayTokens.false);
    },
    __faber_rt_v1_text_concat(a, b) {
      return texts.intern(texts.read(a) + texts.read(b));
    },
    __faber_rt_v1_text_eq(a, b) {
      return texts.read(a) === texts.read(b) ? 1 : 0;
    },
    __faber_rt_v1_text_ne(a, b) {
      return texts.read(a) !== texts.read(b) ? 1 : 0;
    },
    __faber_rt_v1_text_cmp(a, b) {
      return compareText(texts.read(a), texts.read(b));
    },
    __faber_rt_v1_text_length(h) {
      return BigInt([...texts.read(h)].length);
    },
    __faber_rt_v1_text_is_empty(h) {
      return [...texts.read(h)].length === 0 ? 1 : 0;
    },
    __faber_rt_v1_text_truthy(h) {
      return texts.read(h).length > 0 ? 1 : 0;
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
      const chars = [...texts.read(h)];
      return texts.intern(chars.slice(Number(start), Number(end)).join(""));
    },
    __faber_rt_v1_text_split(h, sepH) {
      const parts = texts.read(h).split(texts.read(sepH)).map((p) => BigInt(texts.intern(p)));
      return handles.alloc({ kind: "array", elemKind: 3, items: parts });
    },
    __faber_rt_v1_text_join_list(arrH, sepH) {
      const arr = handles.get(arrH, "array");
      const sep = texts.read(sepH);
      return texts.intern(arr.items.map((item) => texts.read(Number(item))).join(sep));
    },
    __faber_rt_v1_text_parse_integer(h) {
      const s = texts.read(h).trim();
      return BigInt(s);
    },
    __faber_rt_v1_text_parse_float(h) {
      const raw = texts.read(h);
      const s = raw.trim();
      if (s.length === 0) throw new Error(`invalid float text: ${JSON.stringify(raw)}`);
      const n = Number(s);
      if (Number.isNaN(n)) throw new Error(`invalid float text: ${JSON.stringify(raw)}`);
      return n;
    },

    // --- Formatting ---
    __faber_rt_v1_format_i64(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString()]));
    },
    __faber_rt_v1_format_i1(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [a ? displayTokens.true : displayTokens.false]));
    },
    __faber_rt_v1_format_i64_i64(tpl, a, b) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString(), b.toString()]));
    },
    __faber_rt_v1_format_i64_i64_i64(tpl, a, b, c) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString(), b.toString(), c.toString()]));
    },
    __faber_rt_v1_format_i64_i64_i64_i64(tpl, a, b, c, d) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString(), b.toString(), c.toString(), d.toString()]));
    },
    __faber_rt_v1_format_f64(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [formatFloat(a)]));
    },
    __faber_rt_v1_format_f32(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [formatFloat32(a)]));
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
    __faber_rt_v1_format_text_i64(tpl, a, b) {
      return texts.intern(formatTemplate(texts.read(tpl), [texts.read(a), b.toString()]));
    },
    __faber_rt_v1_format_i64_text(tpl, a, b) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString(), texts.read(b)]));
    },
    __faber_rt_v1_format_text_text_text(tpl, a, b, c) {
      return texts.intern(formatTemplate(texts.read(tpl), [texts.read(a), texts.read(b), texts.read(c)]));
    },
    __faber_rt_v1_format_text_i64_i1(tpl, a, b, c) {
      return texts.intern(formatTemplate(texts.read(tpl), [
        texts.read(a),
        b.toString(),
        c ? displayTokens.true : displayTokens.false,
      ]));
    },

    // --- Options ---
    __faber_rt_v1_option_none(elemKind) {
      return handles.alloc({ kind: "option", elemKind, present: false, value: 0n });
    },
    __faber_rt_v1_option_some(val, elemKind) {
      return handles.alloc({ kind: "option", elemKind, present: true, value: val });
    },
    __faber_rt_v1_option_is_present(h) {
      return handles.get(h, "option").present ? 1 : 0;
    },
    __faber_rt_v1_option_get(h) {
      const opt = handles.get(h, "option");
      if (!opt.present) throw new Error("faber unwrap of none option");
      return opt.value;
    },
    __faber_rt_v1_option_get_or(h, fallback) {
      const opt = handles.get(h, "option");
      return opt.present ? opt.value : fallback;
    },

    // --- Lists / Arrays (GAP-HOST-1 complete suite) ---
    __faber_rt_v1_array_new(elemKind) {
      return handles.alloc({ kind: "array", elemKind, items: [] });
    },
    __faber_rt_v1_array_push(h, val) {
      const arr = handles.get(h, "array");
      arr.items.push(val);
      return h;
    },
    __faber_rt_v1_array_push_f64(h, val) {
      const arr = handles.get(h, "array");
      arr.items.push(val);
      return h;
    },
    __faber_rt_v1_array_length(h) {
      return BigInt(handles.get(h, "array").items.length);
    },
    __faber_rt_v1_array_is_empty(h) {
      return handles.get(h, "array").items.length === 0 ? 1 : 0;
    },
    __faber_rt_v1_array_get(h, idx) {
      const arr = handles.get(h, "array");
      const i = Number(idx);
      if (!Number.isInteger(i) || i < 0 || i >= arr.items.length) {
        throw new Error(`array index out of bounds: ${idx} (length ${arr.items.length})`);
      }
      return arr.items[i];
    },
    __faber_rt_v1_array_get_f64(h, idx) {
      const arr = handles.get(h, "array");
      const i = Number(idx);
      if (!Number.isInteger(i) || i < 0 || i >= arr.items.length) {
        throw new Error(`array index out of bounds: ${idx} (length ${arr.items.length})`);
      }
      return arr.items[i];
    },
    __faber_rt_v1_array_set(h, idx, val) {
      const arr = handles.get(h, "array");
      const i = Number(idx);
      if (!Number.isInteger(i) || i < 0 || i >= arr.items.length) {
        throw new Error(`array index out of bounds: ${idx} (length ${arr.items.length})`);
      }
      arr.items[i] = val;
    },
    __faber_rt_v1_array_set_f64(h, idx, val) {
      const arr = handles.get(h, "array");
      const i = Number(idx);
      if (!Number.isInteger(i) || i < 0 || i >= arr.items.length) {
        throw new Error(`array index out of bounds: ${idx} (length ${arr.items.length})`);
      }
      arr.items[i] = val;
    },
    __faber_rt_v1_array_clone(h) {
      const arr = handles.get(h, "array");
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: [...arr.items] });
    },
    __faber_rt_v1_array_contains(h, val) {
      return handles.get(h, "array").items.includes(val) ? 1 : 0;
    },
    __faber_rt_v1_array_contains_f64(h, val) {
      return handles.get(h, "array").items.includes(val) ? 1 : 0;
    },
    __faber_rt_v1_array_reverse(h) {
      const arr = handles.get(h, "array");
      arr.items.reverse();
      return h;
    },
    __faber_rt_v1_array_sort(h) {
      const arr = handles.get(h, "array");
      arr.items.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      return h;
    },
    __faber_rt_v1_array_sort_text(h) {
      const arr = handles.get(h, "array");
      arr.items.sort((a, b) => compareText(texts.read(Number(a)), texts.read(Number(b))));
      return h;
    },
    __faber_rt_v1_array_sum_i64(h) {
      return handles.get(h, "array").items.reduce((a, b) => a + b, 0n);
    },
    __faber_rt_v1_array_sum_f64(h) {
      return handles.get(h, "array").items.reduce((a, b) => a + b, 0.0);
    },
    __faber_rt_v1_array_first(h) {
      const arr = handles.get(h, "array");
      if (arr.items.length === 0) throw new Error("array_first on empty list");
      return arr.items[0];
    },
    __faber_rt_v1_array_first_f64(h) {
      const arr = handles.get(h, "array");
      if (arr.items.length === 0) throw new Error("array_first on empty list");
      return arr.items[0];
    },
    __faber_rt_v1_array_last(h) {
      const arr = handles.get(h, "array");
      if (arr.items.length === 0) throw new Error("array_last on empty list");
      return arr.items[arr.items.length - 1];
    },
    __faber_rt_v1_array_last_f64(h) {
      const arr = handles.get(h, "array");
      if (arr.items.length === 0) throw new Error("array_last on empty list");
      return arr.items[arr.items.length - 1];
    },
    __faber_rt_v1_array_slice(h, start, end) {
      const arr = handles.get(h, "array");
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, items: arr.items.slice(Number(start), Number(end)) });
    },

    // --- Maps & Sets (GAP-HOST-1) ---
    __faber_rt_v1_map_new(keyKind, valKind) {
      return handles.alloc({ kind: "map", keyKind, valKind, entries: new Map() });
    },
    __faber_rt_v1_map_set(h, k, v) {
      handles.get(h, "map").entries.set(k, v);
      return h;
    },
    // ABI spelling; same as map_set (emit/host keep both).
    __faber_rt_v1_map_put(h, k, v) {
      handles.get(h, "map").entries.set(k, v);
      return h;
    },
    __faber_rt_v1_map_get(h, k) {
      const m = handles.get(h, "map").entries;
      if (!m.has(k)) throw new Error("map key not found");
      return m.get(k);
    },
    __faber_rt_v1_map_contains(h, k) {
      return handles.get(h, "map").entries.has(k) ? 1 : 0;
    },
    __faber_rt_v1_map_length(h) {
      return BigInt(handles.get(h, "map").entries.size);
    },
    __faber_rt_v1_map_is_empty(h) {
      return handles.get(h, "map").entries.size === 0 ? 1 : 0;
    },
    __faber_rt_v1_map_delete(h, k) {
      return handles.get(h, "map").entries.delete(k) ? 1 : 0;
    },
    __faber_rt_v1_set_new(elemKind) {
      return handles.alloc({ kind: "set", elemKind, items: new Set() });
    },
    __faber_rt_v1_set_from_array(arrH) {
      const arr = handles.get(arrH, "array");
      return handles.alloc({ kind: "set", elemKind: arr.elemKind, items: new Set(arr.items) });
    },
    __faber_rt_v1_set_add(h, val) {
      handles.get(h, "set").items.add(val);
      return h;
    },
    __faber_rt_v1_set_contains(h, val) {
      return handles.get(h, "set").items.has(val) ? 1 : 0;
    },
    __faber_rt_v1_set_length(h) {
      return BigInt(handles.get(h, "set").items.size);
    },
    __faber_rt_v1_set_is_empty(h) {
      return handles.get(h, "set").items.size === 0 ? 1 : 0;
    },
    __faber_rt_v1_set_is_subset(aH, bH) {
      const a = handles.get(aH, "set").items;
      const b = handles.get(bH, "set").items;
      for (const x of a) if (!b.has(x)) return 0;
      return 1;
    },
    __faber_rt_v1_set_is_superset(aH, bH) {
      const a = handles.get(aH, "set").items;
      const b = handles.get(bH, "set").items;
      for (const x of b) if (!a.has(x)) return 0;
      return 1;
    },
    __faber_rt_v1_f64_slice_write(arrH, offset) {
      const mem = getMemory();
      if (!mem) throw new Error("f64_slice_write failed: wasm module does not export linear memory");
      const arr = handles.get(arrH, "array");
      const byteOffset = offset >>> 0;
      if ((byteOffset & 7) !== 0) {
        throw new Error(`f64_slice_write misaligned offset: ${byteOffset} (must be 8-byte aligned)`);
      }
      const byteLength = arr.items.length * 8;
      if (byteOffset + byteLength > mem.buffer.byteLength) {
        throw new Error(
          `f64_slice_write out of bounds: offset ${byteOffset} + ${byteLength} bytes exceeds memory size ${mem.buffer.byteLength}`
        );
      }
      const view = new Float64Array(mem.buffer, byteOffset, arr.items.length);
      for (let i = 0; i < arr.items.length; i++) view[i] = Number(arr.items[i]);
      return arr.items.length;
    },

    // --- Transcendental scalar math (radix-abi v1 f64 carrier) ---
    __faber_rt_v1_scalar_math_abs(x) { return Math.abs(x); },
    __faber_rt_v1_scalar_math_sqrt(x) { return Math.sqrt(x); },
    __faber_rt_v1_scalar_math_rsqrt(x) { return 1.0 / Math.sqrt(x); },
    __faber_rt_v1_scalar_math_cbrt(x) { return Math.cbrt(x); },
    __faber_rt_v1_scalar_math_exp(x) { return Math.exp(x); },
    __faber_rt_v1_scalar_math_ln(x) { return Math.log(x); },
    __faber_rt_v1_scalar_math_log10(x) { return Math.log10(x); },
    __faber_rt_v1_scalar_math_sin(x) { return Math.sin(x); },
    __faber_rt_v1_scalar_math_cos(x) { return Math.cos(x); },
    __faber_rt_v1_scalar_math_tan(x) { return Math.tan(x); },
    __faber_rt_v1_scalar_math_asin(x) { return Math.asin(x); },
    __faber_rt_v1_scalar_math_acos(x) { return Math.acos(x); },
    __faber_rt_v1_scalar_math_atan(x) { return Math.atan(x); },
    __faber_rt_v1_scalar_math_sinh(x) { return Math.sinh(x); },
    __faber_rt_v1_scalar_math_cosh(x) { return Math.cosh(x); },
    __faber_rt_v1_scalar_math_tanh(x) { return Math.tanh(x); },
    __faber_rt_v1_scalar_math_asinh(x) { return Math.asinh(x); },
    __faber_rt_v1_scalar_math_acosh(x) { return Math.acosh(x); },
    __faber_rt_v1_scalar_math_atanh(x) { return Math.atanh(x); },
    __faber_rt_v1_scalar_math_exp2(x) { return Math.pow(2.0, x); },
    __faber_rt_v1_scalar_math_expm1(x) { return Math.expm1(x); },
    __faber_rt_v1_scalar_math_log1p(x) { return Math.log1p(x); },
    __faber_rt_v1_scalar_math_log2(x) { return Math.log2(x); },
    __faber_rt_v1_scalar_atan2(y, x) { return Math.atan2(y, x); },
    __faber_rt_v1_scalar_hypot(x, y) { return Math.hypot(x, y); },

    // --- Arbitrary-precision integers (inf) ---
    __faber_rt_v1_inf_int(v) {
      return handles.alloc({ kind: "inf", value: BigInt(v) });
    },
    __faber_rt_v1_inf_neg(h) {
      return handles.alloc({ kind: "inf", value: -handles.get(h, "inf").value });
    },
    __faber_rt_v1_inf_compare(a, b) {
      const va = handles.get(a, "inf").value;
      const vb = handles.get(b, "inf").value;
      return va < vb ? -1 : va > vb ? 1 : 0;
    },
    __faber_rt_v1_inf_text(h) {
      return texts.intern(handles.get(h, "inf").value.toString());
    },
  };

  // --- Aggregate (struct/class) host functions ---
  function resolveAggregateImport(name) {
    if (name === "genus_id") {
      return (h) => handles.get(h, "struct").genusId;
    }
    if (name.startsWith("struct_")) {
      return (genusId, ...fields) => handles.alloc({ kind: "struct", genusId, fields });
    }
    if (name.startsWith("field_i32_to_")) {
      return (h, slot) => handles.get(h, "struct").fields[slot];
    }
    if (name.startsWith("set_field_i32_")) {
      return (h, slot, val) => {
        handles.get(h, "struct").fields[slot] = val;
      };
    }
    return null;
  }

  // --- Closed browser seams (GAP-HOST-2): pagina|tela|web × dom|canvas2d|audio ---
  // Providers may be nested (`seams.pagina.dom.scope` / `seams.tela.dom.scope`) or flat (`seams.dom.scope`).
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
    if (modName !== "pagina" && modName !== "tela" && modName !== "web") {
      return { fn: null, reason: `unsupported import module: ${modName}::${fieldName}` };
    }
    if (!ALLOWED_SEAMS.has(fieldName)) {
      return {
        fn: null,
        reason: `disallowed browser seam ${modName}::${fieldName} (allowed: ${[...ALLOWED_SEAMS].join(", ")})`,
      };
    }
    const [family, fnName] = fieldName.split(".");
    const provider = seams?.[modName]?.[family]?.[fnName] ?? seams?.[family]?.[fnName];
    if (typeof provider !== "function") {
      return {
        fn: null,
        reason: `missing seam provider for ${modName}::${fieldName} (supply options.seams.${family}.${fnName})`,
      };
    }

    if (fieldName === "dom.scope") {
      return { fn: (selH) => handles.alloc({ kind: "seam", value: provider(texts.read(selH)) }) };
    }
    if (fieldName === "dom.text_set") {
      return { fn: (nodeH, txtH) => provider(handles.get(nodeH, "seam").value, texts.read(txtH)) };
    }
    if (fieldName === "canvas2d.context") {
      return { fn: (canvasH) => handles.alloc({ kind: "seam", value: provider(handles.get(canvasH, "seam").value) }) };
    }
    if (fieldName === "canvas2d.fill_rect") {
      return { fn: (ctxH, x, y, w, h) => provider(handles.get(ctxH, "seam").value, Number(x), Number(y), Number(w), Number(h)) };
    }
    if (fieldName === "audio.context") {
      return { fn: () => handles.alloc({ kind: "seam", value: provider() }) };
    }
    if (fieldName === "audio.play") {
      return {
        fn: (ctxH, ptr, count) => {
          const mem = getMemory();
          if (!mem) throw new Error("audio.play failed: wasm module does not export linear memory");
          const byteOffset = Number(ptr) >>> 0;
          const elemCount = Number(count) >>> 0;
          if ((byteOffset & 7) !== 0) {
            throw new Error(`audio.play misaligned offset: ${byteOffset} (must be 8-byte aligned)`);
          }
          const byteLength = elemCount * 8;
          if (byteOffset + byteLength > mem.buffer.byteLength) {
            throw new Error(
              `audio.play out of bounds: offset ${byteOffset} + ${byteLength} bytes exceeds memory size ${mem.buffer.byteLength}`
            );
          }
          const slice = new Float64Array(mem.buffer, byteOffset, elemCount);
          return provider(handles.get(ctxH, "seam").value, slice);
        },
      };
    }
    if (fieldName === "audio.on_ended") {
      return {
        fn: (ctxH, callableId) => {
          const table = instanceRef?.exports?.faber_callables;
          const id = Number(callableId);
          const refuse = () => { throw new Error(`${modName}::audio.on_ended invalid callable target ${id}`); };
          if (!(table instanceof WebAssembly.Table) || !Number.isInteger(id) || id < 1 || id > table.length) refuse();
          const fn = table.get(id - 1);
          if (typeof fn !== "function") refuse();
          return provider(handles.get(ctxH, "seam").value, () => fn());
        },
      };
    }
    return { fn: null, reason: `host does not implement seam: ${modName}::${fieldName}` };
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
    return typeof alias === "function" ? alias : null;
  }

  function buildImportsForModule(mod) {
    const imports = Object.create(null);
    const problems = [];
    for (const desc of WebAssembly.Module.imports(mod)) {
      if (desc.kind !== "function") {
        problems.push(`unsupported non-function import (${desc.kind}): ${desc.module}::${desc.name}`);
        continue;
      }
      let fn = null;
      let reason = null;
      if (desc.module === "faber_rt_v1") {
        const candidate = Object.prototype.hasOwnProperty.call(rtV1, desc.name)
          ? rtV1[desc.name]
          : undefined;
        fn = typeof candidate === "function" ? candidate : null;
        if (!fn) reason = `host does not implement runtime row: faber_rt_v1::${desc.name}`;
      } else if (desc.module === "faber_aggregate") {
        fn = resolveAggregateImport(desc.name);
        if (!fn) reason = `host does not implement aggregate row: faber_aggregate::${desc.name}`;
      } else if (desc.module === "pagina" || desc.module === "tela" || desc.module === "web") {
        const resolved = resolveSeamImport(desc.module, desc.name);
        fn = resolved.fn;
        reason = resolved.reason ?? null;
      } else if (desc.module === "faber_external") {
        fn = resolveExternalImport(desc.name);
        if (!fn) reason = `host faber_external refused: ${desc.name}`;
      } else {
        reason = `unsupported import module: ${desc.module}::${desc.name}`;
      }
      if (!fn) {
        problems.push(reason ?? `host does not implement: ${desc.module}::${desc.name}`);
        continue;
      }
      if (!imports[desc.module]) imports[desc.module] = Object.create(null);
      imports[desc.module][desc.name] = fn;
    }
    if (problems.length > 0) {
      throw new Error(
        `instantiateFaber import resolution failed (${problems.length} unresolved): ${problems.join("; ")}`
      );
    }
    return imports;
  }

  function instantiate(input) {
    if (input instanceof WebAssembly.Instance) {
      throw new TypeError("instantiateFaber does not accept an existing WebAssembly.Instance");
    }
    if (input === null || input === undefined) {
      throw new TypeError("instantiateFaber expects a WebAssembly.Module or BufferSource");
    }
    let mod;
    if (input instanceof WebAssembly.Module) {
      mod = input;
    } else {
      try {
        mod = new WebAssembly.Module(input);
      } catch (err) {
        throw new Error(`instantiateFaber wasm compilation failed: ${err?.message ?? String(err)}`, {
          cause: err,
        });
      }
    }
    const importObject = buildImportsForModule(mod);
    let instance;
    try {
      instance = new WebAssembly.Instance(mod, importObject);
    } catch (err) {
      throw new Error(`instantiateFaber wasm instantiation failed: ${err?.message ?? String(err)}`, {
        cause: err,
      });
    }
    instanceRef = instance;
    return { module: mod, instance, exports: instance.exports };
  }

  return { instantiate, texts, handles };
}

export function instantiateFaber(input, options = {}) {
  return buildFaberHost(options).instantiate(input);
}
"##;

/// Generated assets for an opted-in product. The entry export is appended after TS compilation.
pub struct BrowserComputeAssets {
    /// Page-side loader module.
    pub page: String,
    /// Audio worklet module.
    pub worklet: &'static str,
    /// Browser host ABI module.
    pub host: &'static str,
    /// Export added to the generated page entry.
    pub entry_export: &'static str,
}

impl BrowserComputeAssets {
    /// Files to publish beside the copied wasm modules.
    pub fn files(&self) -> [(&'static str, &str); 3] {
        [
            ("browser.mjs", self.host),
            ("compute.mjs", &self.page),
            ("worklet.mjs", self.worklet),
        ]
    }
}

/// Render only when wasm is configured, using the representable copied module basenames.
pub fn render_browser_compute(names: Option<&[String]>) -> Option<BrowserComputeAssets> {
    let names = names?;
    let names = serde_json::json!(names).to_string();
    let page = format!(
        r#"import {{ instantiateFaber }} from './browser.mjs';
const modules = new Set({names});
async function compileCompute(name) {{
  if (!modules.has(name)) throw new Error(`Unknown wasm module: ${{name}}`);
  let response;
  try {{
    response = await fetch(new URL(encodeURIComponent(name), import.meta.url));
  }} catch (err) {{
    throw new Error(`Wasm fetch failed for '${{name}}': ${{err?.message ?? String(err)}}`, {{
      cause: err,
    }});
  }}
  if (!response.ok) throw new Error(`Wasm fetch failed for '${{name}}': ${{response.status}}`);
  let bytes;
  try {{
    bytes = await response.arrayBuffer();
  }} catch (err) {{
    throw new Error(`Wasm fetch body read failed for '${{name}}': ${{err?.message ?? String(err)}}`, {{
      cause: err,
    }});
  }}
  try {{
    return await WebAssembly.compile(bytes);
  }} catch (err) {{
    throw new Error(`Wasm compilation failed for '${{name}}': ${{err?.message ?? String(err)}}`, {{
      cause: err,
    }});
  }}
}}
export async function loadCompute(name, options = {{}}) {{
  return instantiateFaber(await compileCompute(name), options);
}}
export async function createComputeWorklet(context, name, onDiagnostic = () => {{}}, options = null) {{
  const module = await compileCompute(name);
  await context.audioWorklet.addModule(new URL('./worklet.mjs', import.meta.url));
  const onError = typeof options?.onError === 'function' ? options.onError : null;
  const processorConfig = options && typeof options === 'object'
    ? Object.fromEntries(Object.entries(options).filter(([key]) => key !== 'onError'))
    : null;
  const workletOptions = processorConfig && Object.keys(processorConfig).length > 0
    ? {{ processorOptions: {{ ...processorConfig, module }} }}
    : {{ processorOptions: {{ module }} }};
  const node = new AudioWorkletNode(context, 'faber-compute', workletOptions);
  return new Promise((resolve, reject) => {{
    let settled = false;
    let terminalReported = false;
    let deferredProcessor = null;
    const publish = (error) => {{
      if (!settled) {{
        settled = true;
        reject(error);
      }} else if (onError) {{
        onError(error);
      }}
    }};
    // One terminal fault: the worklet posts the cause and rethrows, and the
    // page also receives processorerror. Report the port cause when it arrives;
    // otherwise the processor event stands alone. Defer the processor event by
    // a macrotask (not a microtask): a MessagePort message and processorerror
    // are separate tasks, so a queued port task must run first.
    const fail = (error) => {{
      if (terminalReported) return;
      terminalReported = true;
      deferredProcessor = null;
      publish(error);
    }};
    node.addEventListener('processorerror', (event) => {{
      if (terminalReported) return;
      const detail = event?.message ? `: ${{event.message}}` : '';
      deferredProcessor = new Error(`Wasm worklet processor failed${{detail}}`);
      setTimeout(() => {{
        if (deferredProcessor && !terminalReported) fail(deferredProcessor);
      }}, 0);
    }}, {{ once: true }});
    node.port.onmessage = (event) => {{
      const message = event.data;
      if (message.type === 'diagnostic') {{
        try {{
          if (typeof onDiagnostic === 'function') onDiagnostic(message.diagnostic);
        }} catch (error) {{
          // Before ready, reject startup. After ready, route to onError once.
          // With no onError, rethrow so the page reports the original exception.
          if (!settled) fail(error);
          else if (onError) onError(error);
          else throw error;
        }}
      }}
      else if (message.type === 'ready') {{
        if (!settled) {{
          settled = true;
          resolve(node);
        }}
      }}
      else if (message.type === 'error') {{
        deferredProcessor = null;
        fail(new Error(message.message));
      }}
    }};
  }});
}}
"#
    );
    Some(BrowserComputeAssets {
        page,
        worklet: WORKLET,
        host: BROWSER_HOST,
        entry_export: "\nexport { loadCompute, createComputeWorklet } from '../generated/wasm/compute.mjs';\n",
    })
}

const WORKLET: &str = r#"// AudioWorklet compute processor: instantiates a page-compiled WebAssembly.Module once in
// the constructor and invokes its exported entry each render quantum (never fetch/compile/
// instantiate inside process). Missing module, export, or memory fails closed.
import { instantiateFaber } from './browser.mjs';
class FaberCompute extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.compute = null;
    this.entry = null;
    this.entryName = 'process';
    this.sampleFormat = 'f32';
    this.outputOffset = 0;
    this.usesAudioSeam = false;
    this.currentOutput = null;
    this.seamWritten = false;
    this.cachedBuffer = null;
    this.cachedSamples = 0;
    this.cachedView = null;
    this.frameOffset = 0;
    this.failed = false;
    try {
      const opts = options?.processorOptions;
      if (!opts || !opts.module) {
        throw new Error('Wasm worklet requires processorOptions.module');
      }
      if (opts.module instanceof WebAssembly.Instance) {
        throw new TypeError('instantiateFaber does not accept an existing WebAssembly.Instance');
      }
      if (!(opts.module instanceof WebAssembly.Module)) {
        throw new TypeError(
          'Wasm worklet requires a page-compiled WebAssembly.Module; raw wasm bytes are not compiled on the audio thread'
        );
      }
      if (opts.entry !== undefined) {
        if (typeof opts.entry !== 'string' || opts.entry.length === 0) {
          throw new Error('Wasm worklet entry option must be a non-empty string');
        }
        this.entryName = opts.entry;
      }
      if (opts.sampleFormat !== undefined) {
        if (opts.sampleFormat !== 'f32' && opts.sampleFormat !== 'f64') {
          throw new Error(`Unsupported wasm worklet sampleFormat: ${opts.sampleFormat}`);
        }
        this.sampleFormat = opts.sampleFormat;
      }
      const audioSeam = {
        context: () => this,
        play: (_ctx, slice) => {
          const out = this.currentOutput;
          if (!out || out.length === 0 || !slice || slice.length === 0) return;
          const channelCount = out.length;
          const frameCount = out[0].length;
          const totalSamples = frameCount * channelCount;
          for (let ch = 0; ch < channelCount; ch++) {
            const channel = out[ch];
            const base = slice.length >= totalSamples ? ch * frameCount : 0;
            const avail = Math.min(frameCount, Math.max(0, slice.length - base));
            for (let i = 0; i < avail; i++) channel[i] = slice[base + i];
            for (let i = avail; i < frameCount; i++) channel[i] = 0;
          }
          this.seamWritten = true;
        },
      };
      this.compute = instantiateFaber(options.processorOptions.module, {
        onDiagnostic: (diagnostic) => this.port.postMessage({ type: 'diagnostic', diagnostic }),
        seams: { audio: audioSeam },
      });
      const entry = this.compute.exports?.[this.entryName];
      if (typeof entry !== 'function') {
        throw new Error(`Wasm module missing required export: ${this.entryName}`);
      }
      this.entry = entry;
      if (!(this.compute.exports?.memory instanceof WebAssembly.Memory)) {
        throw new Error('Wasm module missing required export: memory');
      }
      this.usesAudioSeam = WebAssembly.Module.imports(this.compute.module).some(
        (imp) => (imp.module === 'pagina' || imp.module === 'tela' || imp.module === 'web') && imp.name === 'audio.play'
      );
      const alignment = this.usesAudioSeam || this.sampleFormat === 'f64' ? 8 : 4;
      let resolvedOffset = 0;
      if (opts.outputOffset !== undefined) {
        resolvedOffset = opts.outputOffset;
      } else if (this.compute.exports.output_ptr instanceof WebAssembly.Global) {
        resolvedOffset = Number(this.compute.exports.output_ptr.value);
      } else if (typeof this.compute.exports.output_ptr === 'function') {
        resolvedOffset = Number(this.compute.exports.output_ptr());
      }
      // wasm32 entry params are i32: values past the unsigned address range wrap
      // (2**32 becomes 0) and would pass a later in-bounds check at the wrong address.
      if (
        !Number.isInteger(resolvedOffset) ||
        resolvedOffset < 0 ||
        resolvedOffset > 0xffffffff ||
        resolvedOffset % alignment !== 0
      ) {
        throw new Error(`Invalid wasm worklet outputOffset: ${resolvedOffset}`);
      }
      this.outputOffset = resolvedOffset;
      this.port.postMessage({ type: 'ready' });
    } catch (error) {
      this.failed = true;
      this.compute = null;
      this.entry = null;
      this.port.postMessage({ type: 'error', message: String(error) });
    }
  }
  decodeStatus(result) {
    if (result === undefined) return true;
    if (typeof result === 'bigint') {
      if (result < 0n) {
        throw new Error(`Wasm export '${this.entryName}' failed with status ${result}`);
      }
      return result !== 0n;
    }
    if (typeof result === 'number') {
      if (!Number.isFinite(result) || result < 0) {
        throw new Error(`Wasm export '${this.entryName}' failed with status ${result}`);
      }
      return result !== 0;
    }
    const kind = result === null ? 'null' : Array.isArray(result) ? 'array' : typeof result;
    throw new Error(
      `Wasm export '${this.entryName}' returned invalid status ABI (${kind}); expected void, number, or bigint`
    );
  }
  process(_inputs, outputs) {
    if (this.failed || typeof this.entry !== 'function') {
      const message = 'Wasm worklet processor is not initialized';
      if (!this.failed) {
        this.failed = true;
        this.port.postMessage({ type: 'error', message });
      }
      throw new Error(message);
    }
    const output = outputs?.[0];
    const channelCount = output ? output.length : 0;
    const frameCount = channelCount > 0 ? output[0].length : 0;
    if (channelCount === 0 || frameCount === 0) return true;
    try {
      let result;
      if (this.usesAudioSeam) {
        this.currentOutput = output;
        this.seamWritten = false;
        try {
          result = this.entry(this.outputOffset, frameCount, channelCount, this.frameOffset);
        } finally {
          this.currentOutput = null;
        }
        const keepAlive = this.decodeStatus(result);
        if (!this.seamWritten) {
          throw new Error(`Wasm export '${this.entryName}' produced no audio samples via audio.play`);
        }
        for (let b = 1; b < outputs.length; b++) {
          for (const channel of outputs[b]) channel.fill(0);
        }
        this.frameOffset += frameCount;
        return keepAlive;
      }
      result = this.entry(this.outputOffset, frameCount, channelCount, this.frameOffset);
      const keepAlive = this.decodeStatus(result);
      const memory = this.compute.exports.memory;
      const bytesPerSample = this.sampleFormat === 'f64' ? 8 : 4;
      const totalSamples = frameCount * channelCount;
      const byteLength = totalSamples * bytesPerSample;
      if (this.outputOffset + byteLength > memory.buffer.byteLength) {
        throw new Error(
          `Wasm output buffer out of bounds: offset ${this.outputOffset} + ${byteLength} exceeds memory size ${memory.buffer.byteLength}`
        );
      }
      if (this.cachedBuffer !== memory.buffer || this.cachedSamples !== totalSamples) {
        this.cachedBuffer = memory.buffer;
        this.cachedSamples = totalSamples;
        this.cachedView = this.sampleFormat === 'f64'
          ? new Float64Array(memory.buffer, this.outputOffset, totalSamples)
          : new Float32Array(memory.buffer, this.outputOffset, totalSamples);
      }
      const view = this.cachedView;
      for (let ch = 0; ch < channelCount; ch++) {
        const channel = output[ch];
        const base = ch * frameCount;
        for (let i = 0; i < frameCount; i++) channel[i] = view[base + i];
      }
      for (let b = 1; b < outputs.length; b++) {
        for (const channel of outputs[b]) channel.fill(0);
      }
      this.frameOffset += frameCount;
      return keepAlive;
    } catch (error) {
      this.failed = true;
      for (let ch = 0; ch < channelCount; ch++) output[ch].fill(0);
      this.port.postMessage({ type: 'error', message: String(error) });
      throw error;
    }
  }
}
registerProcessor('faber-compute', FaberCompute);
"#;

#[cfg(test)]
#[path = "browser_compute_test.rs"]
mod tests;

#[cfg(test)]
#[path = "browser_compute_vox_proof_test.rs"]
mod vox_proof_tests;
