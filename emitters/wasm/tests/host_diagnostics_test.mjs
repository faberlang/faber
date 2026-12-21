// Regression tests for host.mjs CLI diagnostics, sysexits codes, start-section
// traps, CompileError/LinkError passthrough, and err_throw payload disambiguation.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { instantiateFaber } from "../runtime/host.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const HOST_MJS = path.resolve(HERE, "../runtime/host.mjs");

// --- Minimal WebAssembly binary builder ---
const I32 = 0x7f;
const I64 = 0x7e;

function uleb(n) {
  const out = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb64(val) {
  const out = [];
  let v = BigInt(val);
  while (true) {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if ((v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
  return out;
}

function encStr(s) {
  const bytes = Buffer.from(s, "utf8");
  return [...uleb(bytes.length), ...bytes];
}

function section(id, body) {
  return [id, ...uleb(body.length), ...body];
}

function funcType(params, results) {
  return [0x60, ...uleb(params.length), ...params, ...uleb(results.length), ...results];
}

function buildWasm({
  types = [],
  imports = [],
  funcs = [],
  memory = null,
  start = null,
  exports = [],
  data = [],
  code = [],
}) {
  const out = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
  if (types.length) {
    out.push(...section(1, [...uleb(types.length), ...types.flat()]));
  }
  if (imports.length) {
    out.push(...section(2, [...uleb(imports.length), ...imports.flat()]));
  }
  if (funcs.length) {
    out.push(...section(3, [...uleb(funcs.length), ...funcs]));
  }
  if (memory) {
    out.push(...section(5, memory));
  }
  if (exports.length) {
    out.push(...section(7, [...uleb(exports.length), ...exports.flat()]));
  }
  if (start !== null) {
    out.push(...section(8, uleb(start)));
  }
  if (code.length) {
    out.push(...section(10, [...uleb(code.length), ...code.flat()]));
  }
  if (data.length) {
    out.push(...section(11, [...uleb(data.length), ...data.flat()]));
  }
  return new Uint8Array(out);
}

function fnBody(instrs, locals = []) {
  const body = [...uleb(locals.length), ...locals.flat(), ...instrs, 0x0b];
  return [...uleb(body.length), ...body];
}

function fnImport(mod, name, typeIdx) {
  return [...encStr(mod), ...encStr(name), 0x00, ...uleb(typeIdx)];
}

function fnExport(name, funcIdx) {
  return [...encStr(name), 0x00, ...uleb(funcIdx)];
}

function memExport(name, memIdx = 0) {
  return [...encStr(name), 0x02, ...uleb(memIdx)];
}

function dataSeg(offset, text) {
  const bytes = Buffer.from(text, "utf8");
  return [0x00, 0x41, ...sleb64(offset), 0x0b, ...uleb(bytes.length), ...bytes];
}

function runHostCli(tmpDir, name, wasmBytes) {
  const wasmPath = path.join(tmpDir, `${name}.wasm`);
  fs.writeFileSync(wasmPath, wasmBytes);
  return spawnSync(process.execPath, [HOST_MJS, wasmPath], { encoding: "utf8" });
}

function makeMainWithText(impName, impType, strText, makeCallInstrs, { isStart = false } = {}) {
  const bytes = Buffer.from(strText, "utf8");
  const imports = [
    fnImport("faber_rt_v1", "__faber_rt_v1_text_from_mem", 0),
    fnImport("faber_rt_v1", impName, 1),
  ];
  const types = [
    funcType([I32, I32], [I32]),
    impType,
    funcType([], []),
  ];
  const instrs = [
    0x41, ...sleb64(0), 0x41, ...sleb64(bytes.length), 0x10, 0, // text_from_mem(0, len)
    ...makeCallInstrs(),
  ];
  return buildWasm({
    types,
    imports,
    funcs: [2],
    memory: [1, 0x00, 1],
    exports: [memExport("memory"), ...(isStart ? [] : [fnExport("main", 2)])],
    start: isStart ? 2 : null,
    code: [fnBody(instrs)],
    data: [dataSeg(0, strText)],
  });
}

function makeMainInstrs(instrs, { imports = [], extraTypes = [], isStart = false, data = [] } = {}) {
  const types = [...extraTypes, funcType([], [])];
  const mainTypeIdx = extraTypes.length;
  const mainFuncIdx = imports.length;
  return buildWasm({
    types,
    imports,
    funcs: [mainTypeIdx],
    memory: [1, 0x00, 1],
    exports: [memExport("memory"), ...(isStart ? [] : [fnExport("main", mainFuncIdx)])],
    start: isStart ? mainFuncIdx : null,
    code: [fnBody(instrs)],
    data,
  });
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-host-diag-"));
try {
  // 1. Assert / assert_message / trap / panic diagnostics (exit 70).
  {
    const r = runHostCli(
      tmpDir,
      "assert_plain",
      makeMainInstrs([0x41, 0, 0x10, 0], {
        extraTypes: [funcType([I32], [])],
        imports: [fnImport("faber_rt_v1", "__faber_rt_v1_assert", 0)],
      }),
    );
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "abort: assertion failed\n");
  }
  {
    const msg = "custom failure";
    const w = buildWasm({
      types: [funcType([I32, I32], [I32]), funcType([I32, I32], []), funcType([], [])],
      imports: [
        fnImport("faber_rt_v1", "__faber_rt_v1_text_from_mem", 0),
        fnImport("faber_rt_v1", "__faber_rt_v1_assert_message", 1),
      ],
      funcs: [2],
      memory: [1, 0x00, 1],
      exports: [memExport("memory"), fnExport("main", 2)],
      code: [fnBody([0x41, 0, 0x41, 0, 0x41, msg.length, 0x10, 0, 0x10, 1])],
      data: [dataSeg(0, msg)],
    });
    const r = runHostCli(tmpDir, "assert_msg_exact", w);
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "abort: custom failure\n");
  }
  for (const [name, msg, expected] of [
    ["trap_abort", "boom", "abort: boom\n"],
    ["trap_range_step", "range step must be positive", "error[ERR028]: range step must be positive\n"],
    ["trap_interval", "interval bounds must be monotonic (start ≼ end)", "error[ERR030]: interval bounds must be monotonic (start ≼ end)\n"],
    ["trap_iter_len", "iteration sources must have equal length", "error: iteration sources must have equal length\n"],
  ]) {
    const r = runHostCli(
      tmpDir,
      name,
      makeMainWithText("__faber_rt_v1_trap", funcType([I32, I32], []), msg, () => [0x41, 0, 0x10, 1]),
    );
    assert.equal(r.status, 70, name);
    assert.equal(r.stderr, expected, name);
  }

  // 2. Conversion error (exit 65) and runtime math/bounds errors (exit 70).
  {
    const w = makeMainInstrs(
      [0x42, ...sleb64(-1n), 0x41, 8, 0x10, 0, 0x1a],
      {
        extraTypes: [funcType([I64, I32], [I64])],
        imports: [fnImport("faber_rt_v1", "__faber_rt_v1_checked_unsigned", 0)],
      },
    );
    const r = runHostCli(tmpDir, "conv_u8", w);
    assert.equal(r.status, 65);
    assert.equal(r.stderr, "error[ERR017]: integer conversion out of range\n");
  }
  {
    const w = makeMainInstrs(
      [0x42, 2, 0x42, ...sleb64(-3n), 0x41, 0, 0x10, 0, 0x1a],
      {
        extraTypes: [funcType([I64, I64, I32], [I64])],
        imports: [fnImport("faber_rt_v1", "__faber_rt_v1_i64_pow", 0)],
      },
    );
    const r = runHostCli(tmpDir, "neg_pow", w);
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "error[ERR037]: integer power failed: negative exponent\n");
  }
  {
    // array_get negative index (ERR018) and OOB index (ERR019)
    const mkArrGet = (idx) =>
      makeMainInstrs(
        [0x41, 1, 0x10, 0, 0x42, ...sleb64(idx), 0x10, 1, 0x1a],
        {
          extraTypes: [funcType([I32], [I32]), funcType([I32, I64], [I64])],
          imports: [
            fnImport("faber_rt_v1", "__faber_rt_v1_array_new", 0),
            fnImport("faber_rt_v1", "__faber_rt_v1_array_get", 1),
          ],
        },
      );
    const rNeg = runHostCli(tmpDir, "arr_neg", mkArrGet(-1n));
    assert.equal(rNeg.status, 70);
    assert.equal(rNeg.stderr, "error[ERR018]: expected non-negative integer index\n");
    const rOob = runHostCli(tmpDir, "arr_oob", mkArrGet(5n));
    assert.equal(rOob.status, 70);
    assert.equal(rOob.stderr, "error[ERR019]: array index out of bounds\n");
  }
  {
    // map_get missing key (ERR025)
    const w = makeMainInstrs(
      [0x41, 1, 0x41, 1, 0x10, 0, 0x42, 7, 0x10, 1, 0x1a],
      {
        extraTypes: [funcType([I32, I32], [I32]), funcType([I32, I64], [I64])],
        imports: [
          fnImport("faber_rt_v1", "__faber_rt_v1_map_new", 0),
          fnImport("faber_rt_v1", "__faber_rt_v1_map_get", 1),
        ],
      },
    );
    const r = runHostCli(tmpDir, "map_missing", w);
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "error[ERR025]: map missing key\n");
  }
  {
    // option_get on none
    const w = makeMainInstrs(
      [0x41, 1, 0x10, 0, 0x10, 1, 0x1a],
      {
        extraTypes: [funcType([I32], [I32]), funcType([I32], [I64])],
        imports: [
          fnImport("faber_rt_v1", "__faber_rt_v1_option_none", 0),
          fnImport("faber_rt_v1", "__faber_rt_v1_option_get", 1),
        ],
      },
    );
    const r = runHostCli(tmpDir, "opt_none", w);
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "error: unwrap of none\n");
  }
  {
    // bounded push at capacity (ERR027) and bytes_to_bounded overflow (ERR016, exit 65)
    const wPush = makeMainInstrs(
      [
        0x41, 1, 0x10, 0, // arr = array_new(1)
        0x41, 0, 0x10, 1, // array_set_cap(arr, 0)
        0x42, 9, 0x10, 2, // array_push(arr, 9)
        0x1a,
      ],
      {
        extraTypes: [
          funcType([I32], [I32]),
          funcType([I32, I32], [I32]),
          funcType([I32, I64], [I32]),
        ],
        imports: [
          fnImport("faber_rt_v1", "__faber_rt_v1_array_new", 0),
          fnImport("faber_rt_v1", "__faber_rt_v1_array_set_cap", 1),
          fnImport("faber_rt_v1", "__faber_rt_v1_array_push", 2),
        ],
      },
    );
    const rPush = runHostCli(tmpDir, "bounded_push", wPush);
    assert.equal(rPush.status, 70);
    assert.equal(rPush.stderr, "error[ERR027]: bounded collection push at capacity\n");

    const wBytes = makeMainInstrs(
      [
        0x41, 1, 0x10, 0,
        0x42, 1, 0x10, 1,
        0x41, 0, 0x10, 2,
        0x1a,
      ],
      {
        extraTypes: [
          funcType([I32], [I32]),
          funcType([I32, I64], [I32]),
          funcType([I32, I32], [I32]),
        ],
        imports: [
          fnImport("faber_rt_v1", "__faber_rt_v1_array_new", 0),
          fnImport("faber_rt_v1", "__faber_rt_v1_array_push", 1),
          fnImport("faber_rt_v1", "__faber_rt_v1_bytes_to_bounded", 2),
        ],
      },
    );
    const rBytes = runHostCli(tmpDir, "bytes_bounded", wBytes);
    assert.equal(rBytes.status, 65);
    assert.equal(rBytes.stderr, "error[ERR016]: list<b8> to bounded list<b8> conversion failed\n");
  }

  // 3. WebAssembly.RuntimeError cases (div/rem zero, overflow, unreachable).
  for (const [name, instrs, expected] of [
    ["wasm_div_zero", [0x42, 1, 0x42, 0, 0x7f, 0x1a], "error[ERR032]: integer division failed\n"],
    ["wasm_rem_zero", [0x42, 1, 0x42, 0, 0x81, 0x1a], "error[ERR032]: integer division failed\n"],
    ["wasm_int_overflow", [0x42, ...sleb64(-9223372036854775808n), 0x42, ...sleb64(-1n), 0x7f, 0x1a], "error[ERR033]: integer overflow\n"],
    ["wasm_unreachable", [0x00], "error: unreachable\n"],
  ]) {
    const r = runHostCli(tmpDir, name, makeMainInstrs(instrs));
    assert.equal(r.status, 70, name);
    assert.equal(r.stderr, expected, name);
  }

  // 4. Instantiation start-function traps must produce clean diagnostics & exit 70.
  {
    const r = runHostCli(
      tmpDir,
      "start_assert",
      makeMainInstrs([0x41, 0, 0x10, 0], {
        extraTypes: [funcType([I32], [])],
        imports: [fnImport("faber_rt_v1", "__faber_rt_v1_assert", 0)],
        isStart: true,
      }),
    );
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "abort: assertion failed\n");
  }
  {
    // Dynamic write into imported live memory during start section (works for raw bytes,
    // precompiled WebAssembly.Module, and caller-supplied options.memory).
    const msgBytes = Buffer.from("start boom", "utf8");
    const storeInstrs = [];
    for (let i = 0; i < msgBytes.length; i += 1) {
      storeInstrs.push(0x41, ...sleb64(i), 0x41, ...sleb64(msgBytes[i]), 0x3a, 0x00, 0x00); // i32.store8
    }
    const wStart = buildWasm({
      types: [
        funcType([I32, I32], [I32]), // text_from_mem
        funcType([I32, I32], []),    // trap
        funcType([], []),            // start
      ],
      imports: [
        [...encStr("faber_rt_v1"), ...encStr("memory"), 0x02, 0x00, 0x01],
        fnImport("faber_rt_v1", "__faber_rt_v1_text_from_mem", 0),
        fnImport("faber_rt_v1", "__faber_rt_v1_trap", 1),
      ],
      funcs: [2],
      start: 2,
      code: [
        fnBody([
          ...storeInstrs,
          0x41, 0, 0x41, msgBytes.length, 0x10, 0, // text_from_mem(0, len)
          0x41, 0, 0x10, 1,                        // trap(handle, 0)
        ]),
      ],
    });
    const r = runHostCli(tmpDir, "start_trap_live_mem", wStart);
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "abort: start boom\n");

    const precompiled = new WebAssembly.Module(wStart);
    const sharedMem = new WebAssembly.Memory({ initial: 2 });
    assert.throws(
      () => instantiateFaber(precompiled, { memory: sharedMem }),
      (err) =>
        err instanceof Error &&
        err.faberStderr === "abort: start boom" &&
        err.faberExitCode === 70,
    );
    assert.equal(
      Buffer.from(sharedMem.buffer, 0, msgBytes.length).toString("utf8"),
      "start boom",
    );

    // Imported memory limits must match declared initial/maximum (both smaller max and larger min).
    const wSmallMax = buildWasm({
      types: [funcType([I32, I32], [I32]), funcType([I32, I32], []), funcType([], [])],
      imports: [
        [...encStr("faber_rt_v1"), ...encStr("memory"), 0x02, 0x01, 0x01, 0x02], // min=1, max=2 (< 16)
        fnImport("faber_rt_v1", "__faber_rt_v1_text_from_mem", 0),
        fnImport("faber_rt_v1", "__faber_rt_v1_trap", 1),
      ],
      funcs: [2],
      start: 2,
      code: [fnBody([...storeInstrs, 0x41, 0, 0x41, msgBytes.length, 0x10, 0, 0x41, 0, 0x10, 1])],
    });
    const rSmallMax = runHostCli(tmpDir, "start_trap_small_max_mem", wSmallMax);
    assert.equal(rSmallMax.status, 70);
    assert.equal(rSmallMax.stderr, "abort: start boom\n");

    const wLargeMin = buildWasm({
      types: [funcType([I32, I32], [I32]), funcType([I32, I32], []), funcType([], [])],
      imports: [
        [...encStr("faber_rt_v1"), ...encStr("memory"), 0x02, 0x00, 0x14], // min=20 (> 16)
        fnImport("faber_rt_v1", "__faber_rt_v1_text_from_mem", 0),
        fnImport("faber_rt_v1", "__faber_rt_v1_trap", 1),
      ],
      funcs: [2],
      start: 2,
      code: [fnBody([...storeInstrs, 0x41, 0, 0x41, msgBytes.length, 0x10, 0, 0x41, 0, 0x10, 1])],
    });
    const rLargeMin = runHostCli(tmpDir, "start_trap_large_min_mem", wLargeMin);
    assert.equal(rLargeMin.status, 70);
    assert.equal(rLargeMin.stderr, "abort: start boom\n");
  }
  {
    const r = runHostCli(tmpDir, "start_unreachable", makeMainInstrs([0x00], { isStart: true }));
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "error: unreachable\n");
  }
  {
    const r = runHostCli(
      tmpDir,
      "start_div_zero",
      makeMainInstrs([0x41, 1, 0x41, 0, 0x6d, 0x1a], { isStart: true }),
    );
    assert.equal(r.status, 70);
    assert.equal(r.stderr, "error[ERR032]: integer division failed\n");
  }

  // 5. CompileError, LinkError, and missing-import errors must NOT be swallowed as exit 70.
  {
    const r = runHostCli(tmpDir, "compile_error", new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0xff, 0xff]));
    assert.equal(r.status, 1);
    assert.match(r.stderr, /CompileError/);
  }
  {
    const w = makeMainInstrs([], {
      extraTypes: [funcType([], [])],
      imports: [fnImport("faber_rt_v1", "__faber_rt_v1_no_such_import", 0)],
    });
    const r = runHostCli(tmpDir, "missing_import", w);
    assert.equal(r.status, 1);
    assert.match(r.stderr, /host does not implement:/);
  }
  {
    // Active data segment overflowing 1-page memory throws RuntimeError during instantiation -> exit 70.
    const w = buildWasm({
      types: [funcType([], [])],
      funcs: [0],
      memory: [1, 0x00, 1],
      exports: [memExport("memory"), fnExport("main", 0)],
      code: [fnBody([])],
      data: [dataSeg(65536, "overflow")],
    });
    const r = runHostCli(tmpDir, "data_oob", w);
    assert.equal(r.status, 70);
    assert.match(r.stderr, /error: .*data segment .* out of bounds/);
  }
  {
    // Genuine WebAssembly.LinkError through host.mjs CLI (browser.mjs path) must exit 1 with full diagnostics.
    const fakeWasm = path.join(tmpDir, "link_stub.wasm");
    fs.writeFileSync(fakeWasm, new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]));
    const fakeBrowser = path.join(tmpDir, "browser.mjs");
    fs.writeFileSync(
      fakeBrowser,
      `export const WASM_MODULE_URL = new URL("./link_stub.wasm", import.meta.url);\n` +
        `export function browserSeams() { return {}; }\n` +
        `export function instantiateFaber() { throw new WebAssembly.LinkError("synthetic link mismatch"); }\n`,
      "utf8",
    );
    const r = spawnSync(process.execPath, [HOST_MJS, fakeBrowser], { encoding: "utf8" });
    assert.equal(r.status, 1);
    assert.match(r.stderr, /LinkError: synthetic link mismatch/);
  }

  // 6. err_throw vs err_throw_text preserve true payload type without handle-base collisions.
  {
    // Intern "unrelated" (handle 1), then throw integers 1, 0, and 1073741825 via err_throw.
    for (const [tag, val] of [["1", 1n], ["0", 0n], ["1073741825", 1073741825n]]) {
      const wNum = makeMainWithText(
        "__faber_rt_v1_err_throw",
        funcType([I64], []),
        "unrelated",
        () => [0x1a, 0x42, ...sleb64(val), 0x10, 1],
      );
      const rNum = runHostCli(tmpDir, `err_throw_int_${tag}`, wNum);
      assert.equal(rNum.status, 70, tag);
      assert.equal(rNum.stderr, `error: ${tag}\n`, tag);
    }

    // Throw an actual text value via err_throw_text -> must report "error: negative input".
    const wText = makeMainWithText(
      "__faber_rt_v1_err_throw_text",
      funcType([I32], []),
      "negative input",
      () => [0x10, 1],
    );
    const rText = runHostCli(tmpDir, "err_throw_text", wText);
    assert.equal(rText.status, 70);
    assert.equal(rText.stderr, "error: negative input\n");

    // Verify clean 1-based text handles are preserved.
    const checkInst = instantiateFaber(
      makeMainInstrs([]),
    );
    assert.equal(checkInst.texts.intern("first"), 1);
    assert.equal(checkInst.texts.intern("second"), 2);
  }

  // 7. Library callers via instantiateFaber preserve Error/RangeError, message, and metadata.
  {
    const w = makeMainWithText("__faber_rt_v1_trap", funcType([I32, I32], []), "boom", () => [0x41, 0, 0x10, 1]);
    const { exports } = instantiateFaber(w);
    assert.throws(
      () => exports.main(),
      (err) =>
        err instanceof Error &&
        err.message === "faber trap(0): boom" &&
        err.faberStderr === "abort: boom" &&
        err.faberExitCode === 70,
    );
    const wConv = makeMainInstrs(
      [0x42, ...sleb64(-1n), 0x41, 8, 0x10, 0, 0x1a],
      {
        extraTypes: [funcType([I64, I32], [I64])],
        imports: [fnImport("faber_rt_v1", "__faber_rt_v1_checked_unsigned", 0)],
      },
    );
    const conv = instantiateFaber(wConv);
    assert.throws(
      () => conv.exports.main(),
      (err) =>
        err instanceof RangeError &&
        err.message === "integer out of range" &&
        err.faberStderr === "error[ERR017]: integer conversion out of range" &&
        err.faberExitCode === 65,
    );
  }

  console.log("[PASS] host diagnostics: traps, exit codes, start-section traps, CompileError/LinkError, err_throw disambiguation, library metadata");
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
