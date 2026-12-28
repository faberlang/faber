//! Bundles the canonical `emitters/wasm/runtime/{vector,tensor,core}.mjs` sources
//! into a single self-contained ES module (`$OUT_DIR/browser_host.mjs`) for
//! `browser_compute::BROWSER_HOST` and `wasm_glue`.
//!
//! WHY: Keeps the embedded browser/AudioWorklet host in lockstep with the live
//! pure-Faber `wasm` emitter runtime without maintaining a second hand-copied
//! `rtV1` table or checking a >256 KiB bundle into git.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const VECTOR_IMPORT_IN_TENSOR: &str = "import { formatF32, fmaF64 } from \"./vector.mjs\";\n";
const VECTOR_IMPORT_IN_CORE: &str =
    "import { formatF32, fmaF64, createVectorRuntime } from \"./vector.mjs\";\n";
const TENSOR_IMPORT_IN_CORE: &str = "import { createTensorRuntime } from \"./tensor.mjs\";\n";

fn replace_once(
    source: &str,
    target: &str,
    replacement: &str,
    label: &str,
) -> Result<String, String> {
    let mut matches = source.match_indices(target);
    let Some((idx, _)) = matches.next() else {
        return Err(format!(
            "radix-program/build.rs: anchor not found for {label}"
        ));
    };
    if matches.next().is_some() {
        return Err(format!(
            "radix-program/build.rs: anchor matched more than once for {label}"
        ));
    }
    let mut out = String::with_capacity(source.len() - target.len() + replacement.len());
    out.push_str(&source[..idx]);
    out.push_str(replacement);
    out.push_str(&source[idx + target.len()..]);
    Ok(out)
}

fn read_runtime(runtime_dir: &Path, name: &str) -> Result<String, String> {
    let path = runtime_dir.join(name);
    println!("cargo:rerun-if-changed={}", path.display());
    let source = fs::read_to_string(&path)
        .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    // EDGE: Windows checkouts or source archives can carry CRLF line endings while
    // the multiline anchors below use LF.
    Ok(source.replace("\r\n", "\n"))
}

const READ_MEM_OLD: &str = r#"  function readMem(ptr, len) {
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
  }"#;

const READ_MEM_NEW: &str = r#"  function readMem(ptr, len) {
    const p = ptr >>> 0;
    const l = len >>> 0;
    if (l === 0) return "";
    const key = p * 4294967296 + l;
    let s = decodedMemCache.get(key);
    if (s !== undefined) return s;
    const mem = getMemory();
    if (!mem) throw new Error("wasm module does not export linear memory");
    if (p + l > mem.buffer.byteLength) {
      throw new Error(
        `text_from_mem out of bounds: offset ${p} + ${l} bytes exceeds memory size ${mem.buffer.byteLength}`
      );
    }
    const bytes = new Uint8Array(mem.buffer, p, l);
    s = UTF8_DECODER.decode(bytes);
    decodedMemCache.set(key, s);
    return s;
  }"#;

const HANDLE_GET_OLD: &str = r#"  function get(id) {
    if (id <= 0 || id >= items.length) {
      throw new Error(`invalid faber host handle: ${id}`);
    }
    return items[id];
  }"#;

const HANDLE_GET_NEW: &str = r#"  function get(id, expectedKind) {
    if (!Number.isInteger(id) || id <= 0 || id >= items.length) {
      throw new Error(`invalid faber host handle: ${id} (allocated: ${items.length - 1})`);
    }
    const entry = items[id];
    if (expectedKind && entry.kind !== expectedKind) {
      throw new Error(`faber host handle ${id} has kind '${entry.kind}', expected '${expectedKind}'`);
    }
    return entry;
  }"#;

const PARSE_FLOAT_OLD: &str = r#"    __faber_rt_v1_text_parse_float(h) {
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
    },"#;

const PARSE_FLOAT_NEW: &str = r#"    __faber_rt_v1_text_parse_float(h) {
      const raw = texts.read(h);
      const s = raw.trim();
      if (/^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)$/i.test(s)) {
        const lower = s.toLowerCase();
        if (lower === "inf" || lower === "+inf" || lower === "infinity" || lower === "+infinity") return Infinity;
        if (lower === "-inf" || lower === "-infinity") return -Infinity;
        if (lower === "nan" || lower === "+nan" || lower === "-nan") return NaN;
        return Number(s);
      }
      if (raiseHostError("[ERR016] text to float conversion failed")) return 0.0;
      throw faberError(`invalid float text: ${JSON.stringify(raw)}`, "error[ERR016]: text to float conversion failed", 65);
    },"#;

const ARRAY_GET_F64_OLD: &str = r#"    __faber_rt_v1_array_get_f64(h, idx) {
      const arr = handles.get(h);
      const i = Number(idx);
      if (i < 0 || i >= arr.items.length) {
        const line = i < 0
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array index out of bounds: ${i}`, line, 70);
      }
      return arr.kind === "stack" ? arr.items[arr.items.length - 1 - i] : arr.items[i];
    },"#;

const ARRAY_GET_F64_NEW: &str = r#"    __faber_rt_v1_array_get_f64(h, idx) {
      const arr = handles.get(h);
      if (!["array", "stack", "queue"].includes(arr.kind)) {
        throw new Error(`faber host handle ${h} has kind '${arr.kind}', expected 'array'`);
      }
      const i = Number(idx);
      if (!Number.isInteger(i) || i < 0 || i >= arr.items.length) {
        const line = i < 0
          ? "error[ERR018]: expected non-negative integer index"
          : "error[ERR019]: array index out of bounds";
        throw faberError(`array index out of bounds: ${idx} (length ${arr.items.length})`, line, 70);
      }
      return arr.kind === "stack" ? arr.items[arr.items.length - 1 - i] : arr.items[i];
    },"#;

const F64_SLICE_WRITE_OLD: &str = r#"    __faber_rt_v1_f64_slice_write(arrH, offset) {
      const mem = getMemory();
      if (!mem) throw new Error("wasm module does not export linear memory");
      const arr = handles.get(arrH);
      const view = new Float64Array(mem.buffer, offset >>> 0, arr.items.length);
      for (let i = 0; i < arr.items.length; i++) view[i] = Number(arr.items[i]);
      return arr.items.length;
    },"#;

// No emitter imports f64_slice_write; wasm_glue.rs allowlists handwritten modules only
// (see browser_compute_test.rs and browser_compute_vox_proof_test.rs).
const F64_SLICE_WRITE_NEW: &str = r#"    __faber_rt_v1_f64_slice_write(arrH, offset) {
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
    },"#;

const BROWSER_HELPERS: &str = r#"function formatBrowserFloat32(v) {
  const t = Math.fround(v);
  if (!Number.isFinite(t)) return String(t);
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

"#;

// Legacy GAP-HOST-1 aliases kept for pre-core.mjs browser/AudioWorklet wasm modules.
// array_clone and array_sort_text are declared in radix-abi/src/lib.rs but have
// no import builder in radix-lir-lower/src/layout.rs or emitter call sites.
const LEGACY_RT_V1_ROWS: &str = r#"    // --- Legacy GAP-HOST-1 browser-host compatibility aliases ---
    __faber_rt_v1_write_nota_text(h) {
      emitLine(texts.read(h));
    },
    __faber_rt_v1_text_i64(v) {
      return texts.intern(v.toString());
    },
    __faber_rt_v1_text_f64(v) {
      return texts.intern(formatFloat(v));
    },
    __faber_rt_v1_text_i1(v) {
      return texts.intern(v ? displayTokens.true : displayTokens.false);
    },
    __faber_rt_v1_text_ne(a, b) {
      return texts.read(a) !== texts.read(b) ? 1 : 0;
    },
    __faber_rt_v1_text_truthy(h) {
      return texts.read(h).length > 0 ? 1 : 0;
    },
    __faber_rt_v1_text_join_list(arrH, sepH) {
      const arr = handles.get(arrH);
      const sep = texts.read(sepH);
      return texts.intern(arr.items.map((item) => texts.read(Number(item))).join(sep));
    },
    __faber_rt_v1_format_i1(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [a ? displayTokens.true : displayTokens.false]));
    },
    __faber_rt_v1_format_f32(tpl, a) {
      return texts.intern(formatTemplate(texts.read(tpl), [formatBrowserFloat32(a)]));
    },
    __faber_rt_v1_format_i64_i64_i64(tpl, a, b, c) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString(), b.toString(), c.toString()]));
    },
    __faber_rt_v1_format_i64_i64_i64_i64(tpl, a, b, c, d) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString(), b.toString(), c.toString(), d.toString()]));
    },
    __faber_rt_v1_format_text_i64(tpl, a, b) {
      return texts.intern(formatTemplate(texts.read(tpl), [texts.read(a), b.toString()]));
    },
    __faber_rt_v1_format_i64_text(tpl, a, b) {
      return texts.intern(formatTemplate(texts.read(tpl), [a.toString(), texts.read(b)]));
    },
    __faber_rt_v1_format_text_i64_i1(tpl, a, b, c) {
      return texts.intern(formatTemplate(texts.read(tpl), [
        texts.read(a),
        b.toString(),
        c ? displayTokens.true : displayTokens.false,
      ]));
    },
    __faber_rt_v1_array_clone(h) {
      const arr = handles.get(h, "array");
      return handles.alloc({ kind: "array", elemKind: arr.elemKind, cap: arr.cap, items: [...arr.items] });
    },
    __faber_rt_v1_array_sort_text(h) {
      const arr = handles.get(h, "array");
      arr.items.sort((a, b) => utf8Cmp(texts.read(Number(a)), texts.read(Number(b))));
      return h;
    },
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
  };

  // --- Aggregate"#;

const SEAM_AND_IMPORT_OLD: &str = r#"  function resolveSeamImport(modName, fieldName) {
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
  }"#;

const SEAM_AND_IMPORT_NEW: &str = r#"  function resolveSeamImport(modName, fieldName) {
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
  }"#;

const INSTANTIATE_TAIL_OLD: &str = r#"  function instantiate(input) {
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
}"#;

const INSTANTIATE_TAIL_NEW: &str = r#"  function instantiate(input) {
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
    routeTable = typeof routes === "function" ? routes(answer) : routes;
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
    return { module: mod, instance, exports: instance.exports, answer, texts, handles, createSession, getExitCode: () => exitCode };
  }

  return { instantiate, answer, texts, handles, createSession, getExitCode: () => exitCode };
}

export function instantiateFaber(input, options = {}) {
  return buildFaberHost(options).instantiate(input);
}"#;

pub(crate) fn bundle_browser_host_from_dir(runtime_dir: &Path) -> Result<String, String> {
    let vector = read_runtime(runtime_dir, "vector.mjs")?;
    let tensor = read_runtime(runtime_dir, "tensor.mjs")?;
    let core = read_runtime(runtime_dir, "core.mjs")?;

    let vector = replace_once(
        &vector,
        "export function formatF32(",
        "function formatF32(",
        "vector.formatF32",
    )?;
    let vector = replace_once(
        &vector,
        "export function fmaF64(",
        "function fmaF64(",
        "vector.fmaF64",
    )?;
    let vector = replace_once(
        &vector,
        "export function createVectorRuntime(",
        "function createVectorRuntime(",
        "vector.createVectorRuntime",
    )?;

    let tensor = replace_once(&tensor, VECTOR_IMPORT_IN_TENSOR, "", "tensor.vector_import")?;
    let tensor = replace_once(
        &tensor,
        "export function createTensorRuntime(",
        "function createTensorRuntime(",
        "tensor.createTensorRuntime",
    )?;

    let core = replace_once(&core, VECTOR_IMPORT_IN_CORE, "", "core.vector_import")?;
    let core = replace_once(&core, TENSOR_IMPORT_IN_CORE, "", "core.tensor_import")?;
    let core = replace_once(&core, READ_MEM_OLD, READ_MEM_NEW, "core.readMem")?;
    let core = replace_once(&core, HANDLE_GET_OLD, HANDLE_GET_NEW, "core.handles.get")?;
    let core = replace_once(
        &core,
        PARSE_FLOAT_OLD,
        PARSE_FLOAT_NEW,
        "core.text_parse_float",
    )?;
    let core = replace_once(
        &core,
        ARRAY_GET_F64_OLD,
        ARRAY_GET_F64_NEW,
        "core.array_get_f64",
    )?;
    let core = replace_once(
        &core,
        F64_SLICE_WRITE_OLD,
        F64_SLICE_WRITE_NEW,
        "core.f64_slice_write",
    )?;
    let core = replace_once(
        &core,
        "  };\n\n  // --- Aggregate",
        LEGACY_RT_V1_ROWS,
        "core.rtV1.legacy_rows",
    )?;
    let core = replace_once(
        &core,
        SEAM_AND_IMPORT_OLD,
        SEAM_AND_IMPORT_NEW,
        "core.seam_and_import",
    )?;
    let core = replace_once(
        &core,
        INSTANTIATE_TAIL_OLD,
        INSTANTIATE_TAIL_NEW,
        "core.instantiate_tail",
    )?;

    let mut bundled = String::with_capacity(vector.len() + tensor.len() + core.len() + 2048);
    bundled.push_str(
        "// Generated by crates/radix-program/build.rs from emitters/wasm/runtime/{vector,tensor,core}.mjs.\n",
    );
    bundled.push_str(
        "// Synchronous browser/AudioWorklet host bundle; do not edit generated output.\n\n",
    );
    bundled.push_str(BROWSER_HELPERS);
    bundled.push_str(&vector);
    bundled.push_str("\n\n");
    bundled.push_str(&tensor);
    bundled.push_str("\n\n");
    bundled.push_str(&core);
    bundled.push('\n');
    Ok(bundled)
}

fn main() -> Result<(), String> {
    let manifest_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR")
            .map_err(|err| format!("missing CARGO_MANIFEST_DIR: {err}"))?,
    );
    let runtime_dir = manifest_dir
        .join("..")
        .join("..")
        .join("emitters")
        .join("wasm")
        .join("runtime");

    let bundled = bundle_browser_host_from_dir(&runtime_dir)?;
    let out_dir =
        PathBuf::from(env::var("OUT_DIR").map_err(|err| format!("missing OUT_DIR: {err}"))?);
    let out_path = out_dir.join("browser_host.mjs");
    fs::write(&out_path, bundled)
        .map_err(|err| format!("failed to write {}: {err}", out_path.display()))?;
    Ok(())
}
