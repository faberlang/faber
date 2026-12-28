// Standalone tests for Wave 9 PR 1 in `faber-emit-wasm`:
//   1. Direct `core.mjs` unit tests: `wide_op` `0x181` (ERR032) vs `0x81`
//      (ERR034), `vec_from_list`/`vec_to_list`, `vec_get`/`vec_set`,
//      `vec_binop` (dot, cross, matmul, outer, hadamard, hadamard-div, true-div,
//      comparisons, logic), `vec_unary` (swizzle, transpose, inversa, fma, lerp,
//      unary math), `vec_select`, `vec_cast`, `vec_text` (`f32` shortest
//      round-trip formatting), `collection_copy`, `aggregate_eq`, bounds &
//      overflow traps.
//   2. End-to-end corpus checks for all 8 Wave 8 remainder-by-zero regressions,
//      modular division/remainder cases, vector/matrix exemplars, and
//      register-lane cases.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import { instantiateFaber } from "../runtime/core.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../../..");
const HOST_MJS = path.join(__dirname, "../runtime/host.mjs");
const EMITTER_BIN =
  process.env.FABER_EMIT_WASM_BIN ||
  path.join(__dirname, "../target/faber/clif/faber-emit-wasm");
const FABER_BIN =
  process.env.FABER || path.join(REPO_ROOT, "target/release/faber-full");

function encUleb(n) {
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

function encStr(s) {
  const bytes = Buffer.from(s, "utf8");
  return [...encUleb(bytes.length), ...bytes];
}

function sec(id, body) {
  return [id, ...encUleb(body.length), ...body];
}

function f64ToBits(x) {
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, x, true);
  return dv.getBigInt64(0, true);
}

function bitsToF64(bits) {
  const dv = new DataView(new ArrayBuffer(8));
  dv.setBigInt64(0, BigInt(bits), true);
  return dv.getFloat64(0, true);
}

function makeDirectHarness() {
  const I32 = 0x7f;
  const I64 = 0x7e;
  const F64 = 0x7c;
  const types = [
    [[I64], [I64]], // 0: wide_int
    [[I64, I64, I32, I32], [I64]], // 1: wide_op
    [[I32], [I32]], // 2: array_new / vec_to_list / vec_text / collection_copy
    [[I32, I64], []], // 3: array_push
    [[I32, F64], []], // 4: array_push_f64
    [[I32, I32, I32, I32], [I32]], // 5: vec_from_list
    [[I32, I64, I64], [F64]], // 6: vec_get_f64
    [[I32, I64, I64], [I64]], // 7: vec_get_i64
    [[I32, I64, I64, F64], []], // 8: vec_set_f64
    [[I32, I64, I64, I64], []], // 9: vec_set_i64
    [[I32, I64, I32, I64, I32, I32], [I64]], // 10: vec_binop
    [[I32, I32, I64, I64, I32], [I64]], // 11: vec_unary
    [[I32, I64, I32, I64, I32], [I32]], // 12: vec_select
    [[I32, I32], [I32]], // 13: vec_cast / aggregate_eq
    [[I32], [I32]], // 14: option_is_present (reuse 2)
  ];
  const imports = [
    ["wide_int", "__faber_rt_v1_wide_int", 0],
    ["wide_op", "__faber_rt_v1_wide_op", 1],
    ["array_new", "__faber_rt_v1_array_new", 2],
    ["array_push", "__faber_rt_v1_array_push", 3],
    ["array_push_f64", "__faber_rt_v1_array_push_f64", 4],
    ["vec_from_list", "__faber_rt_v1_vec_from_list", 5],
    ["vec_to_list", "__faber_rt_v1_vec_to_list", 2],
    ["vec_get_f64", "__faber_rt_v1_vec_get_f64", 6],
    ["vec_get_i64", "__faber_rt_v1_vec_get_i64", 7],
    ["vec_set_f64", "__faber_rt_v1_vec_set_f64", 8],
    ["vec_set_i64", "__faber_rt_v1_vec_set_i64", 9],
    ["vec_binop", "__faber_rt_v1_vec_binop", 10],
    ["vec_unary", "__faber_rt_v1_vec_unary", 11],
    ["vec_select", "__faber_rt_v1_vec_select", 12],
    ["vec_cast", "__faber_rt_v1_vec_cast", 13],
    ["vec_text", "__faber_rt_v1_vec_text", 2],
    ["collection_copy", "__faber_rt_v1_collection_copy", 2],
    ["aggregate_eq", "__faber_rt_v1_aggregate_eq", 13],
    ["option_is_present", "__faber_rt_v1_option_is_present", 14],
  ];
  const typeBody = [
    ...encUleb(types.length),
    ...types.flatMap(([ps, rs]) => [0x60, ...encUleb(ps.length), ...ps, ...encUleb(rs.length), ...rs]),
  ];
  const importBody = [
    ...encUleb(imports.length),
    ...imports.flatMap(([, field, tidx]) => [...encStr("faber_rt_v1"), ...encStr(field), 0x00, ...encUleb(tidx)]),
  ];
  const exportBody = [
    ...encUleb(imports.length),
    ...imports.flatMap(([name], idx) => [...encStr(name), 0x00, ...encUleb(idx)]),
  ];
  const wasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...sec(1, typeBody), ...sec(2, importBody), ...sec(7, exportBody)]);
  return instantiateFaber(wasm);
}

function testDirectRuntime() {
  const host = makeDirectHarness();
  const ex = host.exports;
  const intern = (s) => host.texts.intern(s);
  const readText = (h) => host.texts.read(h);

  // 1. wide_op 0x181 reports ERR032; 0x81 reports ERR034.
  const w9 = ex.wide_int(9n);
  const w0 = ex.wide_int(0n);
  assert.throws(
    () => ex.wide_op(w9, w0, 0x181, 0),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("error[ERR032]: integer division failed")
  );
  assert.throws(
    () => ex.wide_op(w9, w0, 0x81, 0),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("error[ERR034]: modular division failed")
  );

  // 2. vector value semantics, copy-on-assign, swizzle, dot, cross, f32 shortest display.
  const aList = ex.array_new(2);
  for (const x of [1.0, 2.0, 3.0, 4.0]) ex.array_push_f64(aList, x);
  const v = ex.vec_from_list(aList, intern("f32"), 0, 4);
  const vCopy = ex.collection_copy(v);
  ex.vec_set_f64(vCopy, -1n, 0n, 9.0);
  assert.equal(ex.vec_get_f64(v, -1n, 0n), 1.0);
  assert.equal(ex.vec_get_f64(vCopy, -1n, 0n), 9.0);
  assert.equal(ex.aggregate_eq(v, vCopy), 0);
  assert.equal(readText(ex.vec_text(v)), "[1.0, 2.0, 3.0, 4.0]");

  const perm = Number(ex.vec_unary(intern("swizzle:wzyx"), v, 0n, 0n, 0xff));
  assert.equal(readText(ex.vec_text(perm)), "[4.0, 3.0, 2.0, 1.0]");
  assert.equal(bitsToF64(ex.vec_binop(intern("dot"), BigInt(perm), 0, BigInt(v), 0, intern("f32"))), 20.0);

  const pList = ex.array_new(2);
  ex.array_push_f64(pList, 4.0);
  ex.array_push_f64(pList, 9.0);
  const pv = ex.vec_from_list(pList, intern("f32"), 0, 2);
  const sinV = Number(ex.vec_unary(intern("sin"), pv, 0n, 0n, 0xff));
  assert.equal(readText(ex.vec_text(sinV)), "[-0.7568025, 0.4121185]");

  // 3. Matrix copy, matmul, transpose, singular inverse -> option::none.
  const r0 = ex.array_new(2);
  ex.array_push_f64(r0, 1.0);
  ex.array_push_f64(r0, 2.0);
  const r1 = ex.array_new(2);
  ex.array_push_f64(r1, 2.0);
  ex.array_push_f64(r1, 4.0);
  const rows = ex.array_new(3);
  ex.array_push(rows, BigInt(r0));
  ex.array_push(rows, BigInt(r1));
  const sing = ex.vec_from_list(rows, intern("f32"), 2, 2);
  const singCopy = ex.collection_copy(sing);
  ex.vec_set_f64(singCopy, 0n, 0n, 9.0);
  assert.equal(ex.vec_get_f64(sing, 0n, 0n), 1.0);
  assert.equal(ex.vec_get_f64(singCopy, 0n, 0n), 9.0);
  const invOpt = Number(ex.vec_unary(intern("inversa"), sing, 0n, 0n, 0xff));
  assert.equal(ex.option_is_present(invOpt), 0);

  const trans = Number(ex.vec_unary(intern("transpose"), sing, 0n, 0n, 0xff));
  assert.equal(readText(ex.vec_text(trans)), "[[1.0, 2.0], [2.0, 4.0]]");

  // 4. Bounds and overflow traps.
  assert.throws(
    () => ex.vec_get_f64(v, -1n, 9n),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("ERR019")
  );
  const i8List = ex.array_new(1);
  ex.array_push(i8List, 200n);
  assert.throws(
    () => ex.vec_from_list(i8List, intern("u8"), 0, 2),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("expected vector length 2")
  );
  const u8List = ex.array_new(1);
  ex.array_push(u8List, 200n);
  ex.array_push(u8List, 1n);
  const u8v = ex.vec_from_list(u8List, intern("u8"), 0, 2);
  assert.throws(
    () => ex.vec_binop(intern("hadamard"), BigInt(u8v), 0, BigInt(u8v), 0, intern("u8")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("does not fit in `u8` (collection element)")
  );

  // Mismatched matmul dimensions trap with ERR019 instead of producing NaN.
  const row3 = ex.array_new(2);
  ex.array_push_f64(row3, 1.0);
  ex.array_push_f64(row3, 2.0);
  ex.array_push_f64(row3, 3.0);
  const rows1x3 = ex.array_new(3);
  ex.array_push(rows1x3, BigInt(row3));
  const m1x3 = ex.vec_from_list(rows1x3, intern("f32"), 1, 3);
  assert.throws(
    () => ex.vec_binop(intern("matmul"), BigInt(m1x3), 0, BigInt(sing), 0, intern("f32")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("ERR019") && err.faberStderr.includes("dimension mismatch")
  );
  assert.throws(
    () => ex.vec_binop(intern("applica"), BigInt(sing), 0, BigInt(v), 0, intern("f32")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("ERR019") && err.faberStderr.includes("dimension mismatch")
  );
  assert.throws(
    () => ex.vec_binop(intern("matmul"), BigInt(v), 0, BigInt(sing), 0, intern("f32")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("ERR019") && err.faberStderr.includes("dimension mismatch")
  );

  // 5. Exact f32 FMA & select.
  const one32 = Math.fround(1.0);
  const eps32 = Math.fround(Math.pow(2, -23));
  const flA = ex.array_new(2);
  ex.array_push_f64(flA, Math.fround(one32 + eps32));
  const flB = ex.array_new(2);
  ex.array_push_f64(flB, Math.fround(one32 - eps32));
  const flC = ex.array_new(2);
  ex.array_push_f64(flC, -one32);
  const va = ex.vec_from_list(flA, intern("f32"), 0, 1);
  const vb = ex.vec_from_list(flB, intern("f32"), 0, 1);
  const vc = ex.vec_from_list(flC, intern("f32"), 0, 1);
  const vf = Number(ex.vec_unary(intern("fma"), va, BigInt(vb), BigInt(vc), 0));
  assert.equal(ex.vec_get_f64(vf, -1n, 0n), Math.fround(-Math.pow(2, -46)));

  const mList = ex.array_new(4);
  ex.array_push(mList, 1n);
  ex.array_push(mList, 0n);
  const mask = ex.vec_from_list(mList, intern("bool"), 0, 2);
  const sel = ex.vec_select(mask, 7n, 1, 8n, 1);
  assert.equal(readText(ex.vec_text(sel)), "[7, 8]");

  // 6. vec_cast & vec_to_list round-trip.
  const asF64 = ex.vec_cast(v, intern("f64"));
  assert.equal(readText(ex.vec_text(asF64)), "[1.0, 2.0, 3.0, 4.0]");
  const backList = ex.vec_to_list(v);
  assert.equal(ex.vec_get_f64(ex.vec_from_list(backList, intern("f32"), 0, 4), -1n, 3n), 4.0);

  // 7. Signed integer floor division & remainder.
  const negL = ex.array_new(1);
  ex.array_push(negL, -5n);
  ex.array_push(negL, 6n);
  const iv = ex.vec_from_list(negL, intern("i32"), 0, 2);
  const qv = Number(ex.vec_binop(intern("div"), BigInt(iv), 0, 2n, 1, intern("i32")));
  const rv = Number(ex.vec_binop(intern("rem"), BigInt(iv), 0, 4n, 1, intern("i32")));
  assert.equal(readText(ex.vec_text(qv)), "[-3, 3]");
  assert.equal(readText(ex.vec_text(rv)), "[3, 2]");

  console.log("[PASS] vector_and_matrix direct runtime tests");
}

function runCorpusCase(relPath, { stdout = null, exit = 0, exitNonzero = false, stderrContains = [] } = {}) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-v9-"));
  const fakeHome = path.join(tmpDir, "home");
  const outDir = path.join(tmpDir, "out");
  fs.mkdirSync(fakeHome, { recursive: true });
  fs.mkdirSync(outDir, { recursive: true });
  try {
    const src = path.join(REPO_ROOT, relPath);
    const env = {
      ...process.env,
      HOME: fakeHome,
      PATH: `${path.dirname(EMITTER_BIN)}:${process.env.PATH || ""}`,
    };
    const b = spawnSync(FABER_BIN, ["build", "-t", "wasm", "-o", outDir, src], { env, encoding: "utf8" });
    assert.equal(b.status, 0, `build failed for ${relPath}: ${b.stderr}\n${b.stdout}`);
    const wasmFile = fs.readdirSync(outDir).find((f) => f.endsWith(".wasm"));
    assert.ok(wasmFile, `no .wasm emitted for ${relPath}`);
    const r = spawnSync("node", [HOST_MJS, path.join(outDir, wasmFile)], { env, encoding: "utf8" });
    if (exitNonzero) {
      assert.notEqual(r.status, 0, `expected nonzero exit for ${relPath}`);
    } else {
      assert.equal(r.status, exit, `unexpected exit for ${relPath}: got ${r.status}, stderr=${r.stderr}`);
    }
    if (stdout !== null) {
      assert.equal(r.stdout, stdout, `stdout mismatch for ${relPath}`);
    }
    for (const needle of stderrContains) {
      assert.ok(r.stderr.includes(needle), `stderr missing ${JSON.stringify(needle)} for ${relPath}: ${r.stderr}`);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function testCorpusCases() {
  // All 8 Wave 8 remainder-by-zero regressions (ERR032)
  for (const rel of [
    "corpus/behavior/emit-gap-exec/wide-product-zero-divisor/main.fab",
    "corpus/behavior/exact-wide/wide-pair-remainder-by-zero/main.fab",
    "corpus/behavior/inferred-wide-product-mod-zero/main.fab",
    "corpus/behavior/inferred-wide-rem-zero/main.fab",
    "corpus/behavior/numerus-faults/runner-reports-numerus-remainder-failure/main.fab",
    "corpus/behavior/saturating-word/a-zero-divisor-in-a-saturating-chain-is-the-integer-division-failure-2/main.fab",
    "corpus/behavior/saturating-word/saturating-remainder-by-zero-is-an-integer-division-failure/main.fab",
    "corpus/behavior/wide-remainder-zero/main.fab",
  ]) {
    runCorpusCase(rel, { exitNonzero: true, stderrContains: ["integer division failed"] });
  }

  // Modular division / remainder cases stay ERR034
  runCorpusCase("corpus/behavior/contract-traps/modulus-divide-by-zero-at-raise-site-coded/main.fab", {
    exit: 70,
    stderrContains: ["ERR034", "modular division failed"],
  });
  runCorpusCase("corpus/behavior/wide-remainder-word-zero/main.fab", {
    exitNonzero: true,
    stderrContains: ["modular division failed"],
  });
  runCorpusCase("corpus/behavior/word-alias-division/alias-of-a-wrapping-word-divides-modularly/main.fab", {
    stdout: "2\n2\n",
    exitNonzero: true,
    stderrContains: ["modular division failed"],
  });

  // Exemplar vector & matrix cases
  runCorpusCase("corpus/reference/exemplum/vector/lanes-main.fab", { stdout: "10.0\n[2.0, 4.0, 6.0, 8.0]\n4.0\n" });
  runCorpusCase("corpus/reference/exemplum/vector/swizzle-main.fab", { stdout: "[4.0, 3.0, 2.0, 1.0]\n20.0\n[1.0, 2.0, 3.0, 4.0]\n" });
  runCorpusCase("corpus/reference/exemplum/vector/copy-on-assign.fab", { stdout: "1.0\n9.0\n" });
  runCorpusCase("corpus/reference/exemplum/matrix/copy-on-assign.fab", { stdout: "1.0\n9.0\n" });

  // Representative register-lane cases
  runCorpusCase("corpus/behavior/register-lane/fma-matrix-receiver/main.fab", { stdout: "[[2.5, 5.0], [14.0, 20.25]]\n" });
  runCorpusCase("corpus/behavior/register-lane/lifts-fma-over-vector-and-matrix/main.fab", { stdout: "[9.5, 4.0, 1.0]\ntrue\ntrue\n[[2.5, 5.0], [14.0, 20.25]]\n" });
  runCorpusCase("corpus/behavior/register-lane/lifts-lerp-over-vector-and-matrix/main.fab", { stdout: "[1.0, 15.5, 2.0]\n[0.0, 10.0, -2.0]\n[2.0, 21.0, 6.0]\n[[1.0, 15.0], [6.0, 2.0]]\n" });
  runCorpusCase("corpus/behavior/register-lane/lerp-evaluates-receivers-once/main.fab", { stdout: "11\n[[1.0, 15.0], [6.0, 2.0]]\n22\n[1.0, 15.5, 2.0]\n" });
  runCorpusCase("corpus/behavior/register-lane/lifts-rsqrt-over-vector-and-matrix/main.fab", { stdout: "[1.0, 0.5, 0.25]\n[1.0, 0.5, 0.25]\n[[1.0, 0.5], [0.25, 0.125]]\n[[1.0, 0.5], [0.25, 0.125]]\n" });
  runCorpusCase("corpus/behavior/register-lane/matrix-matmul-into-optional-return/main.fab", {
    stdout:
      "false\n[[19.0, 22.0], [43.0, 50.0]]\n[[19.0, 22.0], [43.0, 50.0]]\n[[4.0, 5.0], [10.0, 11.0]]\n[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]\n[8.0, 18.0]\n[11.0, 16.0]\n[[8.0, 10.0], [12.0, 15.0]]\n[[19.0, 22.0], [43.0, 50.0]]\n22.0\n",
  });
  runCorpusCase("corpus/behavior/register-lane/scalar-select-lanes/main.fab", { stdout: "[8, 7, 8, 7]\n[1, 7, 3, 7]\n[8, 2, 8, 4]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-runs-glyph-vector-dot-product/main.fab", { stdout: "32.0\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-runs-glyph-vector-cross-product/main.fab", { stdout: "[-3.0, 6.0, -3.0]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-runs-glyph-vector-hadamard-product/main.fab", { stdout: "[4.0, 10.0, 18.0]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-runs-glyph-vector-outer-product/main.fab", { stdout: "[[4.0, 5.0], [8.0, 10.0], [12.0, 15.0]]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-runs-glyph-matrix-matmul-product/main.fab", { stdout: "[[19.0, 22.0], [43.0, 50.0]]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-runs-matrix-applica-known-product/main.fab", { stdout: "[3.0, 7.0]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-runs-matrix-matmul-identity-product/main.fab", { stdout: "[1.0, 3.0]\n[2.0, 4.0]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-runs-matrix4-transform-chain-matches-cpu/main.fab", { stdout: "[7.0, 4.0, -1.0, 1.0]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-evaluates-both-sides-of-register-logic-and-select/main.fab", {
    stdout: "rhs-or\n[verum, verum]\nrhs-and\n[falsum, falsum]\nthen\nelse\n[9, 5]\nrhs-matrix\n[[verum, falsum]]\n",
  });
  runCorpusCase("corpus/behavior/register-lane/runner-lifts-unary-math-over-vector-lanes/main.fab", { stdout: "[1.5, 2.5, 3.5]\n[2.0, 3.0]\n[54.59815, 8103.084]\n[-0.7568025, 0.4121185]\n[5, 6, 7]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-lifts-unary-math-over-matrix-cells/main.fab", { stdout: "[[1.5, 2.5], [3.5, 4.5]]\n[[2.0, 3.0], [4.0, 5.0]]\n[[-0.7568025, 0.4121185], [-0.2879033, -0.13235176]]\n[[5, 6], [7, 8]]\n" });
  runCorpusCase("corpus/behavior/register-lane/runner-traps-a-register-lane-matrix-hadamard/main.fab", { exitNonzero: true, stderrContains: ["does not fit in `u8` (collection element)"] });
  runCorpusCase("corpus/behavior/register-lane/runner-traps-a-register-lane-vector-hadamard/main.fab", { exitNonzero: true, stderrContains: ["does not fit in `u8` (collection element)"] });
  runCorpusCase("corpus/behavior/register-lane/runner-traps-a-register-lane-matrix-negation/main.fab", { exitNonzero: true, stderrContains: ["does not fit in `i8` (collection element)"] });
  runCorpusCase("corpus/behavior/register-lane/runner-traps-a-vector-lane-negation/main.fab", { exitNonzero: true, stderrContains: ["does not fit in `i8` (collection element)"] });

  console.log("[PASS] vector_and_matrix corpus tests");
}

testDirectRuntime();
testCorpusCases();
