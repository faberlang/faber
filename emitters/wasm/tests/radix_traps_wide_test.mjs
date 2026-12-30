#!/usr/bin/env node
// Standalone regression tests for radix integer parsing, float-to-int rounding
// modes & recoverability, store-trap vs explicit conversion exit codes,
// negative shift ERR035 trap formatting, and wide-int `width = 0` arithmetic.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateFaber } from "../runtime/host.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(__dirname, "..");
const HOST_MJS = path.join(WASM_DIR, "runtime", "host.mjs");

const I32 = 0x7f;
const I64 = 0x7e;
const F64 = 0x7c;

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

function sleb64(value) {
  const out = [];
  let v = BigInt(value);
  while (true) {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    const done = (v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0);
    if (!done) b |= 0x80;
    out.push(b);
    if (done) return out;
  }
}

function f64Bytes(value) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, value, true);
  return [...new Uint8Array(buf)];
}

function name(s) {
  const bytes = Buffer.from(s, "utf8");
  return [...uleb(bytes.length), ...bytes];
}

function section(id, body) {
  return [id, ...uleb(body.length), ...body];
}

function vec(items) {
  return [...uleb(items.length), ...items.flat()];
}

function funcType(params, results) {
  return [0x60, ...vec(params), ...vec(results)];
}

function fnImport(mod, field, typeIdx) {
  return [...name(mod), ...name(field), 0x00, ...uleb(typeIdx)];
}

function buildWasm({ types, imports, bodies, exports, data = [] }) {
  const parts = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
  parts.push(...section(1, vec(types)));
  if (imports.length > 0) parts.push(...section(2, vec(imports)));
  parts.push(...section(3, vec(bodies.map((b) => uleb(b.typeIdx)))));
  parts.push(...section(5, vec([[0x00, 0x01]])));
  const expEntries = [
    [...name("memory"), 0x02, 0x00],
    ...exports.map(([n, idx]) => [...name(n), 0x00, ...uleb(idx)]),
  ];
  parts.push(...section(7, vec(expEntries)));
  const codeEntries = bodies.map((b) => {
    const locals = vec((b.locals ?? []).map((t) => [0x01, t]));
    const payload = [...locals, ...b.code, 0x0b];
    return [...uleb(payload.length), ...payload];
  });
  parts.push(...section(10, vec(codeEntries)));
  if (data.length > 0) {
    const segs = data.map(({ offset, bytes }) => [
      0x00,
      0x41,
      ...uleb(offset),
      0x0b,
      ...uleb(bytes.length),
      ...bytes,
    ]);
    parts.push(...section(11, vec(segs)));
  }
  return Uint8Array.from(parts);
}

function runHostCli(tmpDir, label, wasmBytes) {
  const wasmPath = path.join(tmpDir, `${label}.wasm`);
  fs.writeFileSync(wasmPath, wasmBytes);
  return spawnSync(process.execPath, [HOST_MJS, wasmPath], {
    encoding: "utf8",
  });
}

function makeHost() {
  const specs = [
    ["__faber_rt_v1_text_from_mem", [I32, I32], [I32]],
    ["__faber_rt_v1_text_parse_integer_radix", [I32, I32, I32, I32], [I64]],
    ["__faber_rt_v1_f64_to_int", [F64, I32, I32, I32], [I64]],
    ["__faber_rt_v1_wide_int", [I64], [I64]],
    ["__faber_rt_v1_wide_u64", [I64], [I64]],
    ["__faber_rt_v1_wide_op", [I64, I64, I32, I32], [I64]],
    ["__faber_rt_v1_wide_narrow", [I64, I32], [I64]],
    ["__faber_rt_v1_wide_narrow_store", [I64, I32, I32], [I64]],
    ["__faber_rt_v1_checked_unsigned", [I64, I32], [I64]],
    ["__faber_rt_v1_checked_unsigned_store", [I64, I32], [I64]],
    ["__faber_rt_v1_err_enter", [], []],
    ["__faber_rt_v1_err_leave", [], []],
    ["__faber_rt_v1_err_is_set", [], [I32]],
    ["__faber_rt_v1_err_take", [], [I64]],
  ];
  const wasm = buildWasm({
    types: specs.map(([, p, r]) => funcType(p, r)),
    imports: specs.map(([n], i) => fnImport("faber_rt_v1", n, i)),
    bodies: [],
    exports: specs.map(([n], i) => [n, i]),
  });
  const { exports } = instantiateFaber(wasm);
  const mem = exports.memory;
  let offset = 1024;
  const intern = (s) => {
    const bytes = Buffer.from(s, "utf8");
    new Uint8Array(mem.buffer).set(bytes, offset);
    const h = exports.__faber_rt_v1_text_from_mem(offset, bytes.length);
    offset += bytes.length;
    return h;
  };
  return { rt: exports, intern };
}

function makeTrapModule(importName, params, pushArgs, dataBytes = []) {
  return buildWasm({
    types: [funcType([], []), funcType(params, [I64])],
    imports: [fnImport("faber_rt_v1", importName, 1)],
    bodies: [{ typeIdx: 0, code: [...pushArgs, 0x10, 0, 0x1a] }],
    exports: [["main", 1]],
    data: dataBytes.length > 0 ? [{ offset: 1024, bytes: dataBytes }] : [],
  });
}

function main() {
  const { rt, intern } = makeHost();
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-radix-traps-wide-"));

  try {
    // 1. Radix integer parsing.
    assert.equal(rt.__faber_rt_v1_text_parse_integer_radix(intern("ff"), 16, 32, 0), 255n);
    assert.equal(rt.__faber_rt_v1_text_parse_integer_radix(intern("FF"), 16, 32, 0), 255n);
    assert.equal(rt.__faber_rt_v1_text_parse_integer_radix(intern("-ff"), 16, 32, 0), -255n);
    assert.equal(rt.__faber_rt_v1_text_parse_integer_radix(intern("1010"), 2, 32, 0), 10n);
    assert.equal(rt.__faber_rt_v1_text_parse_integer_radix(intern("755"), 8, 32, 0), 493n);
    assert.equal(rt.__faber_rt_v1_text_parse_integer_radix(intern("ffffffff"), 16, 32, 1), 4294967295n);

    for (const [s, radix] of [
      ["0xff", 16],
      [" ff ", 16],
      ["zz", 16],
      ["0b1010", 2],
      ["102", 2],
      ["0o755", 8],
      ["789", 8],
    ]) {
      assert.throws(
        () => rt.__faber_rt_v1_text_parse_integer_radix(intern(s), radix, 32, 0),
        (err) => err.faberExitCode === 65 && err.faberStderr === "error[ERR016]: text to integer conversion failed",
        `expected ERR016 for ${JSON.stringify(s)} radix ${radix}`,
      );
    }

    assert.throws(
      () => rt.__faber_rt_v1_text_parse_integer_radix(intern("1ff"), 16, 8, 1),
      (err) => err.faberExitCode === 65 && err.faberStderr === "error[ERR017]: text to integer conversion out of range",
    );

    rt.__faber_rt_v1_err_enter();
    assert.equal(rt.__faber_rt_v1_text_parse_integer_radix(intern("1ff"), 16, 8, 1), 0n);
    assert.equal(rt.__faber_rt_v1_err_is_set(), 1);
    rt.__faber_rt_v1_err_take();
    rt.__faber_rt_v1_err_leave();

    // 2. Float-to-int rounding modes and recoverable range/NaN errors.
    assert.equal(rt.__faber_rt_v1_f64_to_int(2.5, 0, 64, 0), 2n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(2.5, 1, 64, 0), 2n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(2.5, 2, 64, 0), 3n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(2.5, 3, 64, 0), 2n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(-2.5, 0, 64, 0), -2n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(-2.5, 1, 64, 0), -3n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(-2.5, 2, 64, 0), -2n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(-2.5, 3, 64, 0), -2n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(1.5, 3, 64, 0), 2n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(-1.5, 3, 64, 0), -2n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(0.5, 3, 64, 0), 0n);
    assert.equal(rt.__faber_rt_v1_f64_to_int(-0.5, 3, 64, 0), 0n);

    for (const [v, mode, w, uns] of [
      [NaN, 0, 32, 0],
      [Infinity, 1, 32, 0],
      [-Infinity, 2, 32, 0],
      [1e300, 0, 64, 0],
      [3000000000.0, 3, 32, 0],
      [-3000000000.5, 1, 32, 0],
      [-1.0, 0, 8, 1],
    ]) {
      assert.throws(
        () => rt.__faber_rt_v1_f64_to_int(v, mode, w, uns),
        (err) => err.faberExitCode === 65 && err.faberStderr === "error[ERR017]: float to integer conversion out of range",
      );
      rt.__faber_rt_v1_err_enter();
      assert.equal(rt.__faber_rt_v1_f64_to_int(v, mode, w, uns), 0n);
      assert.equal(rt.__faber_rt_v1_err_is_set(), 1);
      rt.__faber_rt_v1_err_take();
      rt.__faber_rt_v1_err_leave();
    }

    // 3. Store-trap exit 70 vs explicit conversion exit 65.
    const w300 = rt.__faber_rt_v1_wide_int(300n);
    assert.throws(
      () => rt.__faber_rt_v1_wide_narrow_store(w300, 8, 1),
      (err) => err.faberExitCode === 70 && err.faberStderr === "error: 300 does not fit in `u8` (integer overflow)",
    );

    const wMax = rt.__faber_rt_v1_wide_int(9223372036854775807n);
    const wOne = rt.__faber_rt_v1_wide_int(1n);
    const wOverflow = rt.__faber_rt_v1_wide_op(wMax, wOne, 0x7c, 128);
    assert.throws(
      () => rt.__faber_rt_v1_wide_narrow_store(wOverflow, 64, 0),
      (err) =>
        err.faberExitCode === 70 &&
        err.faberStderr === "error: 9223372036854775808 does not fit in `i64` (integer overflow)",
    );
    assert.throws(
      () => rt.__faber_rt_v1_checked_unsigned_store(300n, 8),
      (err) => err.faberExitCode === 70 && err.faberStderr === "error: 300 does not fit in `u8` (integer overflow)",
    );
    assert.throws(
      () => rt.__faber_rt_v1_checked_unsigned_store(-1n, 8),
      (err) => err.faberExitCode === 70 && err.faberStderr === "error: -1 does not fit in `u8` (integer overflow)",
    );
    // Explicit conversions remain exit 65 / ERR017.
    assert.throws(
      () => rt.__faber_rt_v1_checked_unsigned(300n, 8),
      (err) => err.faberExitCode === 65 && err.faberStderr === "error[ERR017]: integer conversion out of range",
    );
    assert.throws(
      () => rt.__faber_rt_v1_wide_narrow(wOverflow, 64),
      (err) => err.faberExitCode === 65 && err.faberStderr === "error[ERR017]: integer conversion out of range",
    );

    {
      const r = runHostCli(
        tmpDir,
        "store_trap_u8",
        makeTrapModule("__faber_rt_v1_checked_unsigned_store", [I64, I32], [0x42, ...sleb64(300n), 0x41, 8]),
      );
      assert.equal(r.status, 70);
      assert.equal(r.stderr, "error: 300 does not fit in `u8` (integer overflow)\n");
    }

    // 4. Negative shift ERR035 trap formatting.
    const negMsg = Buffer.from("negative shift count", "utf8");
    {
      const w = buildWasm({
        types: [funcType([], []), funcType([I32, I32], [I32]), funcType([I32, I32], [])],
        imports: [
          fnImport("faber_rt_v1", "__faber_rt_v1_text_from_mem", 1),
          fnImport("faber_rt_v1", "__faber_rt_v1_trap", 2),
        ],
        bodies: [{
          typeIdx: 0,
          code: [0x41, ...uleb(1024), 0x41, ...uleb(negMsg.length), 0x10, 0, 0x41, 0, 0x10, 1],
        }],
        exports: [["main", 2]],
        data: [{ offset: 1024, bytes: [...negMsg] }],
      });
      const r = runHostCli(tmpDir, "trap_neg_shift", w);
      assert.equal(r.status, 70);
      assert.equal(r.stderr, "error[ERR035]: negative shift count\n");
    }
    for (const op of [0x86, 0x87]) {
      assert.throws(
        () => rt.__faber_rt_v1_wide_op(wOne, rt.__faber_rt_v1_wide_int(-1n), op, 128),
        (err) => err.faberExitCode === 70 && err.faberStderr === "error[ERR035]: negative shift count",
      );
    }

    // 5. Wide-int arithmetic with width=0 returns exact unpacked i64.
    const wideResidue = (x, y, d) => {
      const p = rt.__faber_rt_v1_wide_op(rt.__faber_rt_v1_wide_int(x), rt.__faber_rt_v1_wide_int(y), 0x7e, 128);
      return rt.__faber_rt_v1_wide_op(p, rt.__faber_rt_v1_wide_int(d), 0x81, 0);
    };
    assert.equal(wideResidue(-5n, 7n, 41n), 6n);
    assert.equal(wideResidue(5n, 7n, -41n), -6n);
    assert.equal(wideResidue(-5n, 7n, -41n), -35n);
    assert.equal(wideResidue(9223372036854775807n, 9223372036854775807n, 4611686018427387904n), 1n);
    assert.equal(wideResidue(-9223372036854775808n, 9223372036854775807n, -41n), -15n);
    assert.equal(wideResidue(9223372036854775807n, 9223372036854775807n, -9223372036854775808n), -9223372036854775807n);

    assert.throws(
      () => rt.__faber_rt_v1_wide_op(wMax, wOne, 0x7c, 0),
      (err) => err.faberExitCode === 70 && err.faberStderr === "error: 9223372036854775808 does not fit in `i64` (integer overflow)",
    );
    assert.equal(rt.__faber_rt_v1_wide_op(rt.__faber_rt_v1_wide_int(0n), rt.__faber_rt_v1_wide_int(100n), 0x86, 0), 0n);
    assert.throws(
      () => rt.__faber_rt_v1_wide_op(wOne, rt.__faber_rt_v1_wide_int(64n), 0x86, 0),
      (err) => err.faberExitCode === 70,
    );
    assert.equal(rt.__faber_rt_v1_wide_op(rt.__faber_rt_v1_wide_int(-1n), rt.__faber_rt_v1_wide_int(5000n), 0x87, 0), -1n);
    assert.equal(rt.__faber_rt_v1_wide_op(wOne, rt.__faber_rt_v1_wide_int(5000n), 0x87, 0), 0n);
    assert.equal(rt.__faber_rt_v1_wide_op(rt.__faber_rt_v1_wide_int(256n), rt.__faber_rt_v1_wide_int(4n), 0x87, 0), 16n);

    // 5b. Wide-int arithmetic with width=0 and unsigned-result flag (0x200)
    // accepts [0, 2^64 - 1] returned as Wasm i64 bit patterns, and rejects < 0 or >= 2^64.
    const wideUnsigned = (lhs, rhs, op) => rt.__faber_rt_v1_wide_op(lhs, rhs, op | 0x200, 0);
    const wU64 = (v) => rt.__faber_rt_v1_wide_u64(v);
    const wU64Max = wU64(18446744073709551615n);
    const wU64A = rt.__faber_rt_v1_wide_op(wU64(18446744073709551612n), wOne, 0x7c, -128);
    const wBigModBits = wideUnsigned(wU64A, wU64Max, 0x181);
    assert.equal(wBigModBits, -3n);
    assert.equal(BigInt.asUintN(64, wBigModBits), 18446744073709551613n);
    assert.equal(BigInt.asUintN(64, wideUnsigned(wU64A, wU64Max, 0x81)), 18446744073709551613n);
    assert.equal(BigInt.asUintN(64, wideUnsigned(wMax, wOne, 0x7c)), 9223372036854775808n);
    assert.equal(BigInt.asUintN(64, wideUnsigned(wOne, rt.__faber_rt_v1_wide_int(63n), 0x86)), 9223372036854775808n);
    assert.equal(BigInt.asUintN(64, wideUnsigned(wU64Max, rt.__faber_rt_v1_wide_int(0n), 0x87)), 18446744073709551615n);
    assert.equal(
      BigInt.asUintN(
        64,
        wideUnsigned(rt.__faber_rt_v1_wide_op(wU64Max, rt.__faber_rt_v1_wide_int(3n), 0x7c, -128), wOne, 0x87),
      ),
      9223372036854775809n,
    );
    assert.throws(
      () => wideUnsigned(wU64Max, wOne, 0x7c),
      (err) =>
        err.faberExitCode === 70 &&
        err.faberStderr === "error: 18446744073709551616 does not fit in `u64` (integer overflow)",
    );
    assert.throws(
      () => wideUnsigned(rt.__faber_rt_v1_wide_int(0n), wOne, 0x7d),
      (err) =>
        err.faberExitCode === 70 &&
        err.faberStderr === "error: -1 does not fit in `u64` (integer overflow)",
    );
    assert.throws(
      () => wideUnsigned(wOne, rt.__faber_rt_v1_wide_int(64n), 0x86),
      (err) =>
        err.faberExitCode === 70 &&
        err.faberStderr === "error: 18446744073709551616 does not fit in `u64` (integer overflow)",
    );
    assert.throws(
      () => wideUnsigned(rt.__faber_rt_v1_wide_int(-1n), rt.__faber_rt_v1_wide_int(5000n), 0x87),
      (err) =>
        err.faberExitCode === 70 &&
        err.faberStderr === "error: -1 does not fit in `u64` (integer overflow)",
    );
    assert.throws(
      () => wideUnsigned(wOne, rt.__faber_rt_v1_wide_int(0n), 0x181),
      (err) => err.faberExitCode === 70 && err.faberStderr === "error[ERR032]: integer division failed",
    );
    assert.throws(
      () => wideUnsigned(wOne, rt.__faber_rt_v1_wide_int(0n), 0x81),
      (err) => err.faberExitCode === 70 && err.faberStderr === "error[ERR034]: modular division failed",
    );

    // Also verify end-to-end host CLI execution of f64_to_int NaN trap.
    {
      const r = runHostCli(
        tmpDir,
        "f64_to_int_nan",
        makeTrapModule("__faber_rt_v1_f64_to_int", [F64, I32, I32, I32], [0x44, ...f64Bytes(NaN), 0x41, 0, 0x41, 64, 0x41, 0]),
      );
      assert.equal(r.status, 65);
      assert.equal(r.stderr, "error[ERR017]: float to integer conversion out of range\n");
    }

    // 6. Contract assertions against emitter sources.
    const builder = fs.readFileSync(path.join(WASM_DIR, "src", "module_builder.fab"), "utf8");
    for (const sym of [
      "__faber_rt_v1_text_parse_integer_radix",
      "__faber_rt_v1_f64_to_int",
      "__faber_rt_v1_wide_narrow_store",
      "__faber_rt_v1_checked_unsigned_store",
    ]) {
      assert.ok(builder.includes(`"${sym}"`), `missing import ${sym} in module_builder.fab`);
    }

    console.log("[PASS] radix parsing, rounding modes, store traps, negative shifts, and wide_op width=0 tests passed");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main();
