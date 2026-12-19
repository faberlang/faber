// Test-only Wasm host import counter, static call-site scanner, and session handle tracker.
// Wraps `runtime/core.mjs` without modifying production runtime code or the host ABI.
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { instantiateFaber } from "../runtime/core.mjs";

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
const UTF8_DECODER = new TextDecoder("utf-8", { fatal: true });

class BinaryReader {
  constructor(bytes, start = 0, end = bytes.length) {
    this.bytes = bytes;
    this.pos = start;
    this.end = end;
  }

  readU8() {
    if (this.pos >= this.end) {
      throw new Error(`unexpected EOF in wasm binary at offset ${this.pos}`);
    }
    return this.bytes[this.pos++];
  }

  skip(n) {
    if (this.pos + n > this.end) {
      throw new Error(`unexpected EOF skipping ${n} bytes at offset ${this.pos}`);
    }
    this.pos += n;
  }

  readUleb() {
    let result = 0;
    let shift = 0;
    while (true) {
      const b = this.readU8();
      result += (b & 0x7f) * 2 ** shift;
      if ((b & 0x80) === 0) return result;
      shift += 7;
      if (shift > 53) {
        throw new Error(`ULEB128 overflow at offset ${this.pos}`);
      }
    }
  }

  skipLeb() {
    while (true) {
      const b = this.readU8();
      if ((b & 0x80) === 0) return;
    }
  }

  readString() {
    const len = this.readUleb();
    if (this.pos + len > this.end) {
      throw new Error(`unexpected EOF reading wasm string at offset ${this.pos}`);
    }
    const s = UTF8_DECODER.decode(this.bytes.subarray(this.pos, this.pos + len));
    this.pos += len;
    return s;
  }

  skipLimits() {
    const flags = this.readU8();
    this.skipLeb();
    if ((flags & 0x01) !== 0) {
      this.skipLeb();
    }
  }
}

function skipBlockType(reader) {
  const b = reader.bytes[reader.pos];
  if (
    b === 0x40 ||
    b === 0x7f ||
    b === 0x7e ||
    b === 0x7d ||
    b === 0x7c ||
    b === 0x7b ||
    b === 0x70 ||
    b === 0x6f
  ) {
    reader.pos += 1;
    return;
  }
  reader.skipLeb();
}

function skipMiscOpcode(reader) {
  const sub = reader.readUleb();
  if (sub <= 7) return; // saturating truncations
  if (sub === 8 || sub === 10 || sub === 12 || sub === 14) {
    reader.readUleb();
    reader.readUleb();
    return;
  }
  if (sub === 9 || sub === 11 || sub === 13 || sub === 15 || sub === 16 || sub === 17) {
    reader.readUleb();
    return;
  }
  throw new Error(`unsupported wasm 0xfc sub-opcode: ${sub}`);
}

/**
 * Parse a WebAssembly binary and count static `call` sites targeting imported functions.
 * Decodes instruction immediates so immediate bytes equal to 0x10 are never miscounted.
 */
export function parseWasmStaticImports(input) {
  const bytes =
    input instanceof Uint8Array
      ? input
      : input instanceof ArrayBuffer
        ? new Uint8Array(input)
        : ArrayBuffer.isView(input)
          ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
          : null;
  if (!bytes) {
    throw new TypeError("parseWasmStaticImports expects Uint8Array, ArrayBuffer, or TypedArray view");
  }
  if (bytes.length < 8 || !WASM_MAGIC.every((b, i) => bytes[i] === b)) {
    throw new Error("invalid wasm header");
  }

  const reader = new BinaryReader(bytes, 8, bytes.length);
  const importedFuncs = [];
  let localFuncCount = 0;

  while (reader.pos < reader.end) {
    const secId = reader.readU8();
    const secSize = reader.readUleb();
    const secEnd = reader.pos + secSize;
    if (secEnd > reader.end) {
      throw new Error(`wasm section ${secId} extends past EOF`);
    }

    if (secId === 2) {
      const count = reader.readUleb();
      for (let i = 0; i < count; i += 1) {
        const mod = reader.readString();
        const name = reader.readString();
        const kind = reader.readU8();
        if (kind === 0x00) {
          reader.readUleb(); // typeidx
          importedFuncs.push({
            index: importedFuncs.length,
            module: mod,
            name,
            qualified: `${mod}::${name}`,
            staticCalls: 0,
          });
        } else if (kind === 0x01) {
          reader.readU8(); // reftype
          reader.skipLimits();
        } else if (kind === 0x02) {
          reader.skipLimits();
        } else if (kind === 0x03) {
          reader.readU8(); // valtype
          reader.readU8(); // mut
        } else {
          throw new Error(`unknown wasm import kind: ${kind}`);
        }
      }
    } else if (secId === 3) {
      localFuncCount = reader.readUleb();
      reader.pos = secEnd;
    } else if (secId === 10) {
      const bodyCount = reader.readUleb();
      for (let b = 0; b < bodyCount; b += 1) {
        const bodySize = reader.readUleb();
        const bodyEnd = reader.pos + bodySize;
        const br = new BinaryReader(bytes, reader.pos, bodyEnd);

        const localGroups = br.readUleb();
        for (let g = 0; g < localGroups; g += 1) {
          br.readUleb(); // count
          br.readU8(); // valtype
        }

        let depth = 0;
        while (br.pos < bodyEnd) {
          const op = br.readU8();
          if (op === 0x00 || op === 0x01 || op === 0x05 || op === 0x0f || op === 0x1a || op === 0x1b || op === 0xd1) {
            // no immediates
          } else if (op === 0x02 || op === 0x03 || op === 0x04) {
            skipBlockType(br);
            depth += 1;
          } else if (op === 0x0b) {
            if (depth === 0) break;
            depth -= 1;
          } else if (op === 0x0c || op === 0x0d || op === 0x20 || op === 0x21 || op === 0x22 || op === 0x23 || op === 0x24 || op === 0x25 || op === 0x26 || op === 0x3f || op === 0x40 || op === 0xd0 || op === 0xd2) {
            br.readUleb();
          } else if (op === 0x0e) {
            const targetCount = br.readUleb();
            for (let t = 0; t <= targetCount; t += 1) br.readUleb();
          } else if (op === 0x10) {
            const funcIdx = br.readUleb();
            if (funcIdx < importedFuncs.length) {
              importedFuncs[funcIdx].staticCalls += 1;
            }
          } else if (op === 0x11) {
            br.readUleb(); // typeidx
            br.readUleb(); // tableidx
          } else if (op === 0x1c) {
            const n = br.readUleb();
            br.skip(n);
          } else if (op >= 0x28 && op <= 0x3e) {
            br.readUleb(); // align
            br.readUleb(); // offset
          } else if (op === 0x41 || op === 0x42) {
            br.skipLeb();
          } else if (op === 0x43) {
            br.skip(4);
          } else if (op === 0x44) {
            br.skip(8);
          } else if (op >= 0x45 && op <= 0xc4) {
            // numeric/conversion ops: no immediates
          } else if (op === 0xfc) {
            skipMiscOpcode(br);
          } else {
            throw new Error(`unsupported wasm opcode 0x${op.toString(16)} in code body ${b}`);
          }
        }
        reader.pos = bodyEnd;
      }
    }

    reader.pos = secEnd;
  }

  const byImport = {};
  const byQualified = {};
  let totalStaticCallSites = 0;
  for (const imp of importedFuncs) {
    byQualified[imp.qualified] = imp.staticCalls;
    byImport[imp.name] = (byImport[imp.name] ?? 0) + imp.staticCalls;
    totalStaticCallSites += imp.staticCalls;
  }

  return {
    wasmBytes: bytes.byteLength,
    importedFuncCount: importedFuncs.length,
    localFuncCount,
    totalStaticCallSites,
    byImport,
    byQualified,
    imports: importedFuncs,
  };
}

export function classifyImport(name) {
  if (name === "__faber_rt_v1_text_from_mem") return "textLiteralSetup";
  if (name === "__faber_rt_v1_set_display_tokens") return "displayInit";
  if (name.startsWith("struct_") || name === "genus_id") return "structCreation";
  if (name.startsWith("field_i32_to_")) return "fieldReads";
  if (name.startsWith("set_field_i32_")) return "fieldWrites";
  if (name.startsWith("__faber_rt_v1_route_call_")) return "routeDispatch";
  if (name.startsWith("__faber_rt_v1_array_")) return "arrayOps";
  if (
    name.startsWith("__faber_rt_v1_f64_math_") ||
    name.startsWith("__faber_rt_v1_wide_") ||
    name.startsWith("__faber_rt_v1_inf_") ||
    name === "__faber_rt_v1_checked_unsigned"
  ) {
    return "numericHelpers";
  }
  if (
    name.startsWith("__faber_rt_v1_print_") ||
    name.startsWith("__faber_rt_v1_diagnostic_nota_") ||
    name.startsWith("__faber_rt_v1_assert") ||
    name.startsWith("__faber_rt_v1_format_") ||
    name === "__faber_rt_v1_trap"
  ) {
    return "outputAndAssert";
  }
  if (
    name.startsWith("__faber_rt_v1_text_") ||
    name === "__faber_rt_v1_bytes_text" ||
    name === "__faber_rt_v1_word_text"
  ) {
    return "textOps";
  }
  return "other";
}

function summarizeCategories(countsByImport) {
  const categories = {
    textLiteralSetup: 0,
    displayInit: 0,
    structCreation: 0,
    fieldReads: 0,
    fieldWrites: 0,
    routeDispatch: 0,
    arrayOps: 0,
    numericHelpers: 0,
    outputAndAssert: 0,
    textOps: 0,
    other: 0,
  };
  for (const [name, count] of Object.entries(countsByImport)) {
    categories[classifyImport(name)] += count;
  }
  return categories;
}

function sortObject(obj) {
  return Object.fromEntries(Object.entries(obj).sort(([a], [b]) => a.localeCompare(b)));
}

function createScopeTracker(label) {
  const byQualified = new Map();
  const byImport = new Map();
  const handlesByKind = new Map();
  let totalDynamicCalls = 0;
  let handleAllocated = 0;
  let maxHandleId = 0;
  let textInternCalls = 0;
  let textInternMemCalls = 0;
  let maxTextId = 0;

  return {
    label,
    recordCall(qualified, name) {
      totalDynamicCalls += 1;
      byQualified.set(qualified, (byQualified.get(qualified) ?? 0) + 1);
      byImport.set(name, (byImport.get(name) ?? 0) + 1);
    },
    recordHandleAlloc(val, id) {
      handleAllocated += 1;
      if (typeof id === "number" && id > maxHandleId) maxHandleId = id;
      const kind = val && typeof val.kind === "string" ? val.kind : "unknown";
      handlesByKind.set(kind, (handlesByKind.get(kind) ?? 0) + 1);
    },
    recordTextIntern(id) {
      textInternCalls += 1;
      if (typeof id === "number" && id > maxTextId) maxTextId = id;
    },
    recordTextInternMem(id) {
      textInternMemCalls += 1;
      if (typeof id === "number" && id > maxTextId) maxTextId = id;
    },
    reset() {
      byQualified.clear();
      byImport.clear();
      totalDynamicCalls = 0;
    },
    snapshot() {
      const dynamicByImport = sortObject(Object.fromEntries(byImport.entries()));
      const dynamicByQualified = sortObject(Object.fromEntries(byQualified.entries()));
      return {
        label,
        totalDynamicCalls,
        dynamicByImport,
        dynamicByQualified,
        categories: summarizeCategories(dynamicByImport),
        handles: {
          retained: maxHandleId,
          allocated: handleAllocated,
          byKind: sortObject(Object.fromEntries(handlesByKind.entries())),
        },
        texts: {
          retained: maxTextId,
          internCalls: textInternCalls,
          internMemCalls: textInternMemCalls,
        },
      };
    },
  };
}

function instrumentHandleStore(handles, scope) {
  const origAlloc = handles.alloc;
  handles.alloc = function allocTracked(val) {
    const id = origAlloc.call(this, val);
    scope.recordHandleAlloc(val, id);
    return id;
  };
}

function instrumentTextStore(texts, scope) {
  const origIntern = texts.intern;
  const origInternMem = texts.internMem;
  texts.intern = function internTracked(str) {
    const id = origIntern.call(this, str);
    scope.recordTextIntern(id);
    return id;
  };
  texts.internMem = function internMemTracked(ptr, len) {
    const id = origInternMem.call(this, ptr, len);
    scope.recordTextInternMem(id);
    return id;
  };
}

/**
 * Build a combined static-vs-dynamic report for one scope (or merged metrics).
 */
export function buildCounterReport(label, staticImports, scopeSnapshot) {
  const staticByImport = staticImports ? staticImports.byImport : {};
  const dynamicByImport = scopeSnapshot.dynamicByImport;
  const names = [...new Set([...Object.keys(staticByImport), ...Object.keys(dynamicByImport)])].sort();
  const rows = names.map((name) => ({
    name,
    category: classifyImport(name),
    staticSites: staticByImport[name] ?? 0,
    dynamicCalls: dynamicByImport[name] ?? 0,
  }));
  return {
    label,
    wasmBytes: staticImports?.wasmBytes ?? null,
    importedFuncCount: staticImports?.importedFuncCount ?? null,
    localFuncCount: staticImports?.localFuncCount ?? null,
    totalStaticCallSites: staticImports?.totalStaticCallSites ?? null,
    totalDynamicCalls: scopeSnapshot.totalDynamicCalls,
    staticCategories: staticImports ? summarizeCategories(staticByImport) : null,
    dynamicCategories: scopeSnapshot.categories,
    imports: rows,
    handles: scopeSnapshot.handles,
    texts: scopeSnapshot.texts,
  };
}

export function formatCounterReport(report, { includeUnused = false } = {}) {
  const lines = [];
  const headerParts = [`[${report.label}]`];
  if (report.wasmBytes !== null) headerParts.push(`wasm=${report.wasmBytes}B`);
  if (report.totalStaticCallSites !== null) headerParts.push(`staticCalls=${report.totalStaticCallSites}`);
  headerParts.push(`dynamicCalls=${report.totalDynamicCalls}`);
  headerParts.push(`handlesRetained=${report.handles.retained}`);
  headerParts.push(`textsRetained=${report.texts.retained}`);
  lines.push(headerParts.join(" "));

  if (Object.keys(report.handles.byKind).length > 0) {
    lines.push(
      `  handles: ${Object.entries(report.handles.byKind)
        .map(([k, v]) => `${k}=${v}`)
        .join(", ")} (allocated=${report.handles.allocated}, retained=${report.handles.retained})`,
    );
  }
  lines.push(
    `  texts: retained=${report.texts.retained} internCalls=${report.texts.internCalls} internMemCalls=${report.texts.internMemCalls}`,
  );
  lines.push(
    `  categories (dynamic): ${Object.entries(report.dynamicCategories)
      .filter(([, v]) => v > 0)
      .map(([k, v]) => `${k}=${v}`)
      .join(", ") || "none"}`,
  );
  const rows = includeUnused
    ? report.imports
    : report.imports.filter((row) => row.staticSites > 0 || row.dynamicCalls > 0);
  lines.push("  import                               static  dynamic  category");
  for (const row of rows) {
    lines.push(
      `  ${row.name.padEnd(36)} ${String(row.staticSites).padStart(6)} ${String(row.dynamicCalls).padStart(8)}  ${row.category}`,
    );
  }
  const hidden = report.imports.length - rows.length;
  if (hidden > 0) {
    lines.push(`  (${hidden} unused imports omitted)`);
  }
  return lines.join("\n");
}

/**
 * Instantiate a Faber Wasm module via the production `instantiateFaber` host while
 * counting every executed import per session and tracking live handle/text allocations.
 * Does NOT modify `runtime/core.mjs` or change the Wasm host ABI.
 */
export function instantiateWithCounters(input, options = {}) {
  const isModule = input instanceof WebAssembly.Module;
  const staticImports = options.staticImports ?? (isModule ? null : parseWasmStaticImports(input));

  const rootScope = createScopeTracker(options.label ?? "root");
  const scopeStack = [];
  const activeScope = () => (scopeStack.length > 0 ? scopeStack[scopeStack.length - 1] : rootScope);

  function withScope(scope, fn) {
    scopeStack.push(scope);
    try {
      return fn();
    } finally {
      scopeStack.pop();
    }
  }

  const origRoutes = options.routes ?? null;
  const wrappedOptions = {
    ...options,
    routes:
      typeof origRoutes === "function"
        ? (rawAnswer) =>
            origRoutes((route, payload = "") => withScope(rootScope, () => rawAnswer(route, payload)))
        : origRoutes,
  };
  delete wrappedOptions.label;
  delete wrappedOptions.staticImports;

  const RealInstance = globalThis.WebAssembly.Instance;
  function InstrumentedInstance(mod, importObject) {
    const wrapped = {};
    if (importObject && typeof importObject === "object") {
      for (const [modName, fields] of Object.entries(importObject)) {
        const modOut = {};
        if (fields && typeof fields === "object") {
          for (const [fieldName, val] of Object.entries(fields)) {
            if (typeof val === "function") {
              const qualified = `${modName}::${fieldName}`;
              modOut[fieldName] = function countedImport(...args) {
                activeScope().recordCall(qualified, fieldName);
                return val.apply(this, args);
              };
            } else {
              modOut[fieldName] = val;
            }
          }
        }
        wrapped[modName] = modOut;
      }
    }
    return new RealInstance(mod, wrapped);
  }
  Object.setPrototypeOf(InstrumentedInstance, RealInstance);
  InstrumentedInstance.prototype = RealInstance.prototype;

  let inst;
  globalThis.WebAssembly.Instance = InstrumentedInstance;
  try {
    inst = instantiateFaber(input, wrappedOptions);
  } finally {
    globalThis.WebAssembly.Instance = RealInstance;
  }

  instrumentHandleStore(inst.handles, rootScope);
  instrumentTextStore(inst.texts, rootScope);

  const origAnswer = inst.answer;
  const wrappedAnswer = (route, payload = "") => withScope(rootScope, () => origAnswer(route, payload));

  const origCreateSession = inst.createSession;
  const wrappedCreateSession = ({ routes: sessionRoutes = null, onDiagnostic: sessionDiag = null, label = "session" } = {}) => {
    const sessionScope = createScopeTracker(label);
    const wrappedSessionRoutes =
      typeof sessionRoutes === "function"
        ? (rawAnswer) =>
            sessionRoutes((route, payload = "") =>
              withScope(sessionScope, () => rawAnswer(route, payload)),
            )
        : sessionRoutes;

    const session = origCreateSession({
      routes: wrappedSessionRoutes,
      onDiagnostic: sessionDiag,
    });
    instrumentHandleStore(session.handles, sessionScope);
    instrumentTextStore(session.texts, sessionScope);

    const origSessionAnswer = session.answer;
    const origWithSession = session.withSession;
    return {
      ...session,
      answer: (route, payload = "") => withScope(sessionScope, () => origSessionAnswer(route, payload)),
      withSession: (fn) => withScope(sessionScope, () => origWithSession(fn)),
      metrics: () => sessionScope.snapshot(),
      report: (reportLabel = label) => buildCounterReport(reportLabel, staticImports, sessionScope.snapshot()),
      resetCounts: () => sessionScope.reset(),
    };
  };

  return {
    ...inst,
    staticImports,
    answer: wrappedAnswer,
    createSession: wrappedCreateSession,
    withScope: (fn) => withScope(rootScope, fn),
    metrics: () => rootScope.snapshot(),
    report: (reportLabel = rootScope.label) =>
      buildCounterReport(reportLabel, staticImports, rootScope.snapshot()),
    resetCounts: () => rootScope.reset(),
  };
}

/**
 * Compile inline Faber source to `.wasm` bytes using FABER + FABER_EMIT_WASM_BIN.
 */
export function compileFaberToWasm(source, { faber, plugin, prefix = "faber-wasm-probe-" } = {}) {
  const faberBin = faber ?? process.env.FABER ?? "faber";
  const pluginBin = plugin ?? process.env.FABER_EMIT_WASM_BIN ?? process.env.WASM_PLUGIN ?? "faber-emit-wasm";
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  try {
    const fabPath = path.join(tmpDir, "prog.fab");
    fs.writeFileSync(fabPath, source, "utf8");
    const maxBuffer = 64 * 1024 * 1024;
    const hir = spawnSync(faberBin, ["emit", "--target", "hir", fabPath], { encoding: null, maxBuffer });
    if (hir.status !== 0) {
      const msg = [hir.stderr.toString("utf8"), hir.stdout.toString("utf8")].filter(Boolean).join("\n");
      throw new Error(`faber emit --target hir failed (status=${hir.status}, signal=${hir.signal}):\n${msg}`);
    }
    const em = spawnSync(pluginBin, ["emit", "-"], { input: hir.stdout, encoding: null, maxBuffer });
    if (em.status !== 0) {
      const msg = [em.stderr.toString("utf8"), em.stdout.toString("utf8")].filter(Boolean).join("\n");
      throw new Error(`faber-emit-wasm emit failed (status=${em.status}, signal=${em.signal}):\n${msg}`);
    }
    return em.stdout;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}
