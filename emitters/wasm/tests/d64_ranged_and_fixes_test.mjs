// Standalone tests for Wave 7 PR 1 in `faber-emit-wasm`:
//   1. Direct `core.mjs` unit tests: `d64_store_site`, `d64_binop` (`div` & `floor-div`),
//      `d64_from_f64` NaN, `d64_to_i64` ERR017, `ranged_store` (trapping/saturating/wrapping),
//      `array_sum_checked`, and `val_is` (`rec:<gid>` + union descriptors).
//   2. End-to-end corpus execution for `list<d64>`, unstored `d64` exactness & faults,
//      `inf` beside `d64`/`f64`, `ranged-int` policies & `u64` collections, `range-step`
//      per-iteration mutable binder copies, `modular-word` negation/overflow, `text-slice`
//      nullable & inverted bounds, `failable-call` route unwind, `Genus` `val_is`,
//      `lista` cap-checked sum, and `complex` scalar arithmetic.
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

function makeDirectHarness() {
  const I32 = 0x7f;
  const I64 = 0x7e;
  const F64 = 0x7c;
  const types = [
    [[I32], [I32]], // 0: (i32) -> i32
    [[I32, I32, I32], [I32]], // 1: (i32, i32, i32) -> i32
    [[F64], [I32]], // 2: (f64) -> i32
    [[I32, I32, I32, I32], [I64]], // 3: (i32, i32, i32, i32) -> i64
    [[I64, I32, I32, I32, I32, I32], [I64]], // 4: ranged_store
    [[I32, I32, I32], [I64]], // 5: array_sum_checked
    [[I32, I32], [I32]], // 6: val_is
    [[I32, I64], []], // 7: array_push
    [[I64, I32], [I32]], // 8: d64_from_i64
    [[I32], [I32]], // 9: array_new
  ];
  const imports = [
    ["faber_rt_v1", "__faber_rt_v1_d64_from_str", 0],
    ["faber_rt_v1", "__faber_rt_v1_d64_from_i64", 8],
    ["faber_rt_v1", "__faber_rt_v1_d64_from_f64", 2],
    ["faber_rt_v1", "__faber_rt_v1_d64_to_i64", 3],
    ["faber_rt_v1", "__faber_rt_v1_d64_to_string", 0],
    ["faber_rt_v1", "__faber_rt_v1_d64_store_site", 1],
    ["faber_rt_v1", "__faber_rt_v1_d64_binop", 1],
    ["faber_rt_v1", "__faber_rt_v1_ranged_store", 4],
    ["faber_rt_v1", "__faber_rt_v1_array_new", 9],
    ["faber_rt_v1", "__faber_rt_v1_array_push", 7],
    ["faber_rt_v1", "__faber_rt_v1_array_sum_checked", 5],
    ["faber_rt_v1", "__faber_rt_v1_val_is", 6],
    ["faber_rt_v1", "__faber_rt_v1_schema_register", 1], // adjusted below
    ["faber_rt_v1", "__faber_rt_v1_val_from_desc", 3], // adjusted below
  ];
  // Use exact signatures for schema_register (i32, i32, i32) -> () and val_from_desc (i64, i32) -> i32.
  types.push([[I32, I32, I32], []]); // 10
  types.push([[I64, I32], [I32]]); // 11
  types.push([[I32, I64], [I32]]); // 12: array_push returns i32
  imports[7] = ["faber_rt_v1", "__faber_rt_v1_ranged_store", 4];
  imports[9] = ["faber_rt_v1", "__faber_rt_v1_array_push", 12];
  imports[12] = ["faber_rt_v1", "__faber_rt_v1_schema_register", 10];
  imports[13] = ["faber_rt_v1", "__faber_rt_v1_val_from_desc", 11];
  const structNewTypeIdx = types.length;
  types.push([[I32, I64], [I32]]); // struct_1_7_i(genusId, x) -> i32
  const errTypeIdx = types.length;
  types.push([[], [I32]]);
  const errClearTypeIdx = types.length;
  types.push([[], []]);
  const errTextTypeIdx = types.length;
  types.push([[], [I64]]);
  const errEnterTypeIdx = types.length;
  types.push([[], []]);
  const valToDescTypeIdx = types.length;
  types.push([[I32, I32, I32], [I64]]);
  const fieldGetI32TypeIdx = types.length;
  types.push([[I32, I32], [I32]]);
  const structD64TypeIdx = types.length;
  types.push([[I32, I32], [I32]]); // struct_1_9_h(genusId, d64Handle) -> i32
  imports.push(["faber_aggregate", "struct_1_7_i", structNewTypeIdx]);
  imports.push(["faber_aggregate", "struct_1_9_h", structD64TypeIdx]);
  imports.push(["faber_aggregate", "field_i32_to_i32", fieldGetI32TypeIdx]);
  imports.push(["faber_rt_v1", "__faber_rt_v1_val_to_desc", valToDescTypeIdx]);
  imports.push(["faber_rt_v1", "__faber_rt_v1_err_enter", errEnterTypeIdx]);
  imports.push(["faber_rt_v1", "__faber_rt_v1_err_leave", errClearTypeIdx]);
  imports.push(["faber_rt_v1", "__faber_rt_v1_err_is_set", errTypeIdx]);
  imports.push(["faber_rt_v1", "__faber_rt_v1_err_take", errTextTypeIdx]);
  imports.push(["faber_rt_v1", "__faber_rt_v1_val_to_json", 0]);
  imports.push(["faber_rt_v1", "__faber_rt_v1_json_to_val", 0]);
  imports.push(["faber_rt_v1", "__faber_rt_v1_display_desc", 11]);

  const typeBody = [
    ...encUleb(types.length),
    ...types.flatMap(([ps, rs]) => [
      0x60,
      ...encUleb(ps.length),
      ...ps,
      ...encUleb(rs.length),
      ...rs,
    ]),
  ];
  const importBody = [
    ...encUleb(imports.length),
    ...imports.flatMap(([mod, name, tidx]) => [
      ...encStr(mod),
      ...encStr(name),
      0x00,
      ...encUleb(tidx),
    ]),
  ];
  const exportNames = [
    "d64_from_str",
    "d64_from_i64",
    "d64_from_f64",
    "d64_to_i64",
    "d64_to_string",
    "d64_store_site",
    "d64_binop",
    "ranged_store",
    "array_new",
    "array_push",
    "array_sum_checked",
    "val_is",
    "schema_register",
    "val_from_desc",
    "struct_new",
    "struct_d64",
    "field_get_i32",
    "val_to_desc",
    "err_enter",
    "err_leave",
    "err_is_set",
    "err_take",
    "val_to_json",
    "json_to_val",
    "display_desc",
  ];
  const exportBody = [
    ...encUleb(exportNames.length + 1),
    ...encStr("memory"),
    0x02,
    0x00,
    ...exportNames.flatMap((n, i) => [...encStr(n), 0x00, ...encUleb(i)]),
  ];
  const memBody = [0x01, 0x00, 0x01];
  const wasm = Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(1, typeBody),
    ...sec(2, importBody),
    ...sec(5, memBody),
    ...sec(7, exportBody),
  ]);
  return instantiateFaber(wasm, {});
}

async function runDirectUnitTests() {
  const inst = await makeDirectHarness();
  const ex = inst.exports;
  const intern = (s) => inst.texts.intern(s);
  const readText = (h) => inst.texts.read(h);

  // d64 division maintains scale >= 8 even for scale-1 literal inputs.
  const one = ex.d64_from_str(intern("1.0"));
  const three = ex.d64_from_str(intern("3.0"));
  assert.equal(readText(ex.d64_to_string(ex.d64_binop(3, one, three))), "0.33333333");

  // d64 floor-div (op 5) floors toward -Infinity and traps with integer division failed.
  const sevenHalf = ex.d64_from_str(intern("7.5"));
  const negSevenHalf = ex.d64_from_str(intern("-7.5"));
  const two = ex.d64_from_str(intern("2.0"));
  const zero = ex.d64_from_str(intern("0.0"));
  assert.equal(readText(ex.d64_to_string(ex.d64_binop(5, sevenHalf, two))), "3");
  assert.equal(readText(ex.d64_to_string(ex.d64_binop(5, negSevenHalf, two))), "-4");
  assert.throws(() => ex.d64_binop(3, one, zero), /integer division failed/);
  assert.throws(() => ex.d64_binop(5, one, zero), /integer division failed/);

  // d64_store_site: store trap (exit 70, exact unrounded value + site) vs conversion trap (exit 65, ERR017).
  const huge = ex.d64_from_str(intern("92233720368.54775808"));
  assert.throws(
    () => ex.d64_store_site(huge, 3, intern(" (declaration of `x`)")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("92233720368.54775808 does not fit in `d64` (declaration of `x`)")
  );
  assert.throws(
    () => ex.d64_store_site(huge, 3, intern("__conv__")),
    (err) => err.faberExitCode === 65 && err.faberStderr.includes("text to integer conversion out of range")
  );

  // d64_from_f64 NaN -> exit 65 ERR016.
  assert.throws(
    () => ex.d64_from_f64(Number.NaN),
    (err) => err.faberExitCode === 65 && err.faberStderr.includes("text to integer conversion failed")
  );

  // d64_to_i64 caught error yields "[ERR017] decimal to integer conversion out of range".
  const bigD = ex.d64_from_str(intern("300.7"));
  ex.err_enter();
  ex.d64_to_i64(bigD, 3, 8, 1);
  assert.equal(ex.err_is_set(), 1);
  assert.equal(readText(Number(ex.err_take())), "[ERR017] decimal to integer conversion out of range");
  ex.err_leave();

  // ranged_store: trapping (0), saturating (1), wrapping (2), u64 full range.
  const lo = intern("1");
  const hi = intern("6");
  assert.equal(ex.ranged_store(4n, 0, 0, lo, hi, intern("")), 4n);
  assert.throws(
    () => ex.ranged_store(7n, 0, 0, lo, hi, intern(" (declaration of `b`)")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("7 does not fit in range 1…6 (declaration of `b`)")
  );
  assert.equal(ex.ranged_store(20n, 0, 1, intern("0"), intern("7"), intern("")), 7n);
  assert.equal(ex.ranged_store(-5n, 0, 1, intern("0"), intern("7"), intern("")), 0n);
  assert.equal(ex.ranged_store(11n, 0, 2, intern("0"), intern("7"), intern("")), 3n);
  assert.equal(ex.ranged_store(11n, 0, 2, intern("1"), intern("6"), intern("")), 5n);
  assert.equal(
    BigInt.asUintN(64, ex.ranged_store(-1n, 1, 0, intern("1"), intern("18446744073709551615"), intern(""))),
    18446744073709551615n
  );

  // array_sum_checked: signed i64 & unsigned u64 overflow traps.
  const sArr = ex.array_new(1);
  ex.array_push(sArr, 9223372036854775807n);
  ex.array_push(sArr, 9223372036854775807n);
  assert.throws(
    () => ex.array_sum_checked(sArr, 0, intern(" (declaration of `s`)")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("18446744073709551614 does not fit in `i64` (declaration of `s`)")
  );
  const uArr = ex.array_new(1);
  ex.array_push(uArr, -1n);
  ex.array_push(uArr, 1n);
  assert.throws(
    () => ex.array_sum_checked(uArr, 1, intern("")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("integer overflow")
  );

  // val_is: rec:<gid> and union descriptors.
  ex.schema_register(7, intern("Punctum"), intern("x\tx\t0\ti64"));
  const p = ex.struct_new(7, 3n);
  const boxed = ex.val_from_desc(BigInt(p), intern("rec:7"));
  assert.equal(ex.val_is(boxed, intern("rec:7")), 1);
  assert.equal(ex.val_is(boxed, intern("rec:8")), 0);
  assert.equal(ex.val_is(boxed, intern("int")), 0);
  assert.equal(ex.val_is(boxed, intern("int|rec:7")), 1);

  // d64 descriptor helpers: val_from_desc / val_to_desc & rec: schema with d64 field.
  const priceD = ex.d64_from_str(intern("12.345"));
  const boxedD = ex.val_from_desc(BigInt(priceD), intern("d64"));
  const roundTrippedD = Number(ex.val_to_desc(boxedD, intern("d64"), 1));
  assert.equal(readText(ex.d64_to_string(roundTrippedD)), "12.345");
  const fromIntD = Number(ex.val_to_desc(ex.val_from_desc(42n, intern("i64")), intern("d64"), 1));
  assert.equal(readText(ex.d64_to_string(fromIntD)), "42");
  const fromFloatD = Number(ex.val_to_desc(ex.val_from_desc(BigInt(new BigInt64Array(new Float64Array([1.25]).buffer)[0]), intern("f64")), intern("d64"), 1));
  assert.equal(readText(ex.d64_to_string(fromFloatD)), "1.25");
  assert.throws(() => ex.val_to_desc(ex.val_from_desc(BigInt(intern("not-a-decimal")), intern("str")), intern("d64"), 1));
  assert.throws(() => ex.val_to_desc(ex.val_from_desc(BigInt(intern("92233720368.54775808")), intern("str")), intern("d64"), 1));

  ex.schema_register(9, intern("Price"), intern("amount\tamount\t0\td64"));
  const priceObj = ex.struct_d64(9, priceD);
  const boxedPrice = ex.val_from_desc(BigInt(priceObj), intern("rec:9"));
  const unboxedPrice = Number(ex.val_to_desc(boxedPrice, intern("rec:9"), 1));
  assert.equal(readText(ex.d64_to_string(ex.field_get_i32(unboxedPrice, 0))), "12.345");
  // Missing d64 field falls back to defaultValueForDesc("d64") === 0, or explicit d: defSpec.
  ex.schema_register(10, intern("__record_10"), intern(""));
  const emptyBox = ex.val_from_desc(BigInt(ex.struct_d64(10, priceD)), intern("rec:10"));
  const defaultedPrice = Number(ex.val_to_desc(emptyBox, intern("rec:9"), 0));
  assert.equal(readText(ex.d64_to_string(ex.field_get_i32(defaultedPrice, 0))), "0");
  ex.schema_register(11, intern("PriceDef"), intern("amount\tamount\t0\td64\td:9.75"));
  const defaultedDef = Number(ex.val_to_desc(emptyBox, intern("rec:11"), 0));
  assert.equal(readText(ex.d64_to_string(ex.field_get_i32(defaultedDef, 0))), "9.75");
  assert.equal(inst.handles.get(unboxedPrice).fieldKinds, "h");
  assert.equal(readText(ex.display_desc(BigInt(unboxedPrice), intern("rec:9"))), "Price { amount = 12.345 }");

  // Convert an anonymous JSON-compatible record into an optional d64 field,
  // then round-trip it through the runtime's JSON/value bridge.
  ex.schema_register(12, intern("__record_12"), intern("amount\tamount\t0\td64"));
  ex.schema_register(13, intern("OptionalPrice"), intern("amount\tamount\t1\td64"));
  const source = ex.val_from_desc(BigInt(ex.struct_d64(12, priceD)), intern("rec:12"));
  const jsonValue = ex.json_to_val(ex.val_to_json(source));
  const optionalPrice = Number(ex.val_to_desc(jsonValue, intern("rec:13"), 1));
  const optional = inst.handles.get(ex.field_get_i32(optionalPrice, 0));
  assert.equal(inst.handles.get(optionalPrice).fieldKinds, "h");
  assert.equal(optional.elemKind, 3);
  assert.equal(optional.present, true);
  assert.equal(readText(ex.d64_to_string(Number(optional.value))), "12.345");
  const optionalBox = ex.val_from_desc(BigInt(optionalPrice), intern("rec:13"));
  const optionalAgain = Number(ex.val_to_desc(ex.json_to_val(ex.val_to_json(optionalBox)), intern("rec:13"), 1));
  const again = inst.handles.get(ex.field_get_i32(optionalAgain, 0));
  assert.equal(again.elemKind, 3);
  assert.equal(readText(ex.d64_to_string(Number(again.value))), "12.345");
  const absentPrice = Number(ex.val_to_desc(emptyBox, intern("rec:13"), 0));
  const absent = inst.handles.get(ex.field_get_i32(absentPrice, 0));
  assert.equal(absent.elemKind, 3);
  assert.equal(absent.present, false);

  console.log("[PASS] d64_ranged_and_fixes direct runtime tests");
}

function runCorpusCase(relPath, expectedStdout, expectedRc = 0, stderrSubstr = null) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-w7-"));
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
    const b = spawnSync(FABER_BIN, ["build", "-t", "wasm", "-o", outDir, src], {
      env,
      encoding: "utf8",
    });
    assert.equal(b.status, 0, `build failed for ${relPath}: ${b.stderr}\n${b.stdout}`);
    const wasmFile = fs.readdirSync(outDir).find((f) => f.endsWith(".wasm"));
    assert.ok(wasmFile, `no .wasm emitted for ${relPath}`);
    const r = spawnSync("node", [HOST_MJS, path.join(outDir, wasmFile)], { encoding: "utf8" });
    assert.equal(r.status, expectedRc, `rc mismatch for ${relPath}: got ${r.status}, stderr=${r.stderr}`);
    assert.equal(r.stdout, expectedStdout, `stdout mismatch for ${relPath}`);
    if (stderrSubstr) {
      assert.ok(r.stderr.includes(stderrSubstr), `expected stderr ${stderrSubstr} in ${r.stderr}`);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function runInlineCase(sourceText, expectedStdout) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-w7-inline-"));
  const fakeHome = path.join(tmpDir, "home");
  const outDir = path.join(tmpDir, "out");
  const srcPath = path.join(tmpDir, "main.fab");
  fs.mkdirSync(fakeHome, { recursive: true });
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(srcPath, sourceText, "utf8");
  try {
    const env = {
      ...process.env,
      HOME: fakeHome,
      PATH: `${path.dirname(EMITTER_BIN)}:${process.env.PATH || ""}`,
    };
    const b = spawnSync(FABER_BIN, ["build", "-t", "wasm", "-o", outDir, srcPath], {
      env,
      encoding: "utf8",
    });
    assert.equal(b.status, 0, `inline build failed: ${b.stderr}\n${b.stdout}`);
    const wasmFile = fs.readdirSync(outDir).find((f) => f.endsWith(".wasm"));
    assert.ok(wasmFile, "no .wasm emitted for inline case");
    const r = spawnSync("node", [HOST_MJS, path.join(outDir, wasmFile)], { encoding: "utf8" });
    assert.equal(r.status, 0, `inline run failed: ${r.stderr}`);
    assert.equal(r.stdout, expectedStdout, "inline stdout mismatch");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

await runDirectUnitTests();

if (fs.existsSync(EMITTER_BIN) && fs.existsSync(FABER_BIN)) {
  runCorpusCase("corpus/reference/keyword/lista/d64-display.fab", "[0.1, 1.25, -2]\n");
  runCorpusCase(
    "corpus/behavior/decimal-projection-compare/a-list-element-compares-exactly/main.fab",
    "true\ntrue\ntrue\ntrue\ntrue\ntrue\nfalse\ntrue\nfalse\nfalse\nfalse\n"
  );
  runCorpusCase(
    "corpus/behavior/inf/an-inf-beside-a-decimal-is-not-joined-at-d64/main.fab",
    "verum\nverum\nverum\n"
  );
  runCorpusCase(
    "corpus/behavior/decimal-operands/abs-before-store/main.fab",
    "0\n0\n0\n1\n0.00000002\n0.00000002\n0\n0\n1\n"
  );
  runCorpusCase(
    "corpus/behavior/decimal-operands/abs-tail-keeps-branches-exact/main.fab",
    "150\n0.0000015\n"
  );
  runCorpusCase(
    "corpus/behavior/decimal-operands/conditional-operand-keeps-its-branches-exact/main.fab",
    "0.0000015\n150\n"
  );
  runCorpusCase(
    "corpus/reference/operator-group/d64-arithmetic/arithmetic.fab",
    "4.2\n0.1\n4.3\n4.1\n0.42\n42\n0.00000002\n0.00000002\n-1.5\n4.2 and -1.5\n5.2\n8.4\n8.4\n4.3\ntrue\n5\n0.0000025\n0.0000025\n0.0000025\n0.00000005\n0.00000001\n1\n"
  );
  runCorpusCase(
    "corpus/behavior/decimal-faults/a-d64-product-past-the-128-bit-carrier-stays-exact-until-the-store/main.fab",
    "784637716909355664282371541676032\n72370055771603455542477142166828193535819776\n",
    70,
    "72370055771603455542477142166828193535819776 does not fit in `d64` (declaration of `over`)"
  );
  runCorpusCase(
    "corpus/behavior/decimal-faults/a-store-past-the-d64-carrier-range-traps/main.fab",
    "0.00000001\n",
    70,
    "92233720368.54775808 does not fit in `d64` (declaration of `x`)"
  );
  runCorpusCase(
    "corpus/behavior/decimal-faults/a-nan-float-to-d64-conversion-fails/main.fab",
    "",
    65,
    "text to integer conversion failed"
  );
  runCorpusCase(
    "corpus/behavior/decimal-faults/an-integer-past-the-d64-carrier-traps-on-conversion/main.fab",
    "92233720368\n",
    65,
    "text to integer conversion out of range"
  );
  runCorpusCase(
    "corpus/behavior/decimal-faults/d64-division-by-zero-reports-numerus-division-failed/main.fab",
    "1\n",
    70,
    "integer division failed"
  );
  runCorpusCase(
    "corpus/reference/operator-group/d64-range-trap/range-trap.fab",
    "92233720368.54775807\n92233720368.54775807\n92233720368.54775807\n92233720368.54775806\n",
    70,
    "does not fit in `d64` (declaration of `over`)"
  );
  runCorpusCase(
    "corpus/reference/conversio/d64/conversio_uncaught.fab",
    "before\n",
    65,
    "text to integer conversion out of range"
  );
  runCorpusCase(
    "corpus/behavior/conversio-error-sites/decimal-narrowing-caught/main.fab",
    "[ERR017] decimal to integer conversion out of range\n7\n42\n"
  );
  runCorpusCase(
    "corpus/reference/operator-group/range/ranged-static-size.fab",
    "3\n4\n3\n5\n7\n6\n"
  );
  runCorpusCase(
    "corpus/behavior/deleted-weak-exec/identical-ranges-pass-values-through-a-different-range-checks/main.fab",
    "1\n6\n6\n",
    70,
    "does not fit in `trapping<i32, 1‥7>` (declaration of `b`)"
  );
  runCorpusCase(
    "corpus/behavior/modular-word/ranged-u64-collection/main.fab",
    "[18446744073709551615]\n18446744073709551615\n18446744073709551615\ntuple [18446744073709551615, -1]\n[18446744073709551615, 18446744073709551615]\n"
  );
  runCorpusCase(
    "corpus/behavior/modular-word/ranged-u64-product-overflow/main.fab",
    "",
    70,
    "integer overflow"
  );
  runCorpusCase(
    "corpus/behavior/modular-word/ranged-u64-store-above/main.fab",
    "",
    70,
    "does not fit"
  );
  runCorpusCase(
    "corpus/behavior/modular-word/ranged-u64-store-outside/main.fab",
    "",
    70,
    "does not fit"
  );
  runCorpusCase(
    "corpus/behavior/inf/ranged-store-accepts-upper-bound-inf/main.fab",
    "10\n"
  );
  runCorpusCase(
    "corpus/behavior/range-step/varia-range-binder-copy-survives-a-step-and-perge/main.fab",
    "101\n104\n107\n110\n"
  );
  runCorpusCase(
    "corpus/behavior/range-step/varia-range-binder-is-a-per-iteration-copy/main.fab",
    "0\n1\n2\n3\n4\n5\n"
  );
  runCorpusCase(
    "corpus/behavior/range-step/varia-range-product-binders-are-per-iteration-copies/main.fab",
    "0\n0\n5\n1\n1\n0\n6\n1\n"
  );
  runCorpusCase(
    "corpus/behavior/modular-word/wrapping-signed-product-cap/main.fab",
    "-9223372036854775808\n",
    70,
    "integer overflow"
  );
  runCorpusCase(
    "corpus/behavior/modular-word/mir-modular-word-negation-wraps/main.fab",
    "4294967295\n"
  );
  runCorpusCase(
    "corpus/behavior/text-slice/text-slice-into-nullable-result/main.fab",
    "some:el\nnone\nsome:hello\nnone\n"
  );
  runCorpusCase(
    "corpus/behavior/text-slice/text-slice-inverted-bounds-dies/main.fab",
    "",
    70,
    "text range 3‥1 outside 0‥5"
  );
  runCorpusCase(
    "corpus/behavior/text-slice/text-slice-inclusive-inverted-bounds-dies/main.fab",
    "",
    70,
    "text range 4‥2 outside 0‥5"
  );
  runCorpusCase(
    "corpus/behavior/text-range-trap/exclusive-negative-end-dies/main.fab",
    "",
    70,
    "expected non-negative integer index"
  );
  runCorpusCase(
    "corpus/behavior/failable-call/call-handler-throw-catch-prints-caught/main.fab",
    "caught bad 4\n"
  );
  runCorpusCase(
    "corpus/behavior/valor-conversio/a-boxed-genus-prints-in-declaration-order-and-round-trips/main.fab",
    '{"x": 3, "y": 4}\nPunctum { x = 3, y = 4 }\n3\ntrue\nfalse\nfalse\nOther { id = 99 }\n'
  );
  runCorpusCase(
    "corpus/behavior/lista/a-list-sum-at-the-cap-is-a-checked-store/main.fab",
    "",
    70,
    "does not fit in `i64` (declaration of `s`)"
  );
  runCorpusCase(
    "corpus/behavior/lista/runner-sums-modular-word-u64-lista-exact-total-traps/main.fab",
    "",
    70,
    "integer overflow"
  );
  runCorpusCase(
    "corpus/behavior/complex/scalar-norm/main.fab",
    "5.0\ntrue\n5.0\ntrue\ntrue\n2.5\ntrue\n0.0\ntrue\n5.0\ntrue\n5.0\n"
  );
  runCorpusCase(
    "corpus/behavior/range-reverse/main.fab",
    "i7\ni6\ni5\ni4\ni3\ni2\ni1\ns10\ns6\ns2\np3:1\np3:0\np2:1\np2:0\np1:1\np1:0\nl2:0\nl1:1\nl0:2\nr28\nw3\nw-1\nw-5\n"
  );
  runCorpusCase(
    "corpus/behavior/wide-signed-promotion/trap-store/main.fab",
    "",
    70,
    "integer overflow"
  );
  runCorpusCase(
    "corpus/behavior/wide-shift/lost-bits/main.fab",
    "",
    70,
    "integer overflow"
  );
  runInlineCase(
    [
      "+++ toml",
      'locale = "en"',
      "+++ faber",
      'import from "norma:console"',
      "main {",
      "    mut map<string, d64> m ← {}",
      '    m["a"] ← 1.25',
      '    m["b"] ← 2.5',
      '    console.out ⇇ "§\\n"(m["a"] + m["b"])',
      "}",
      "",
    ].join("\n"),
    "3.75\n"
  );
  runInlineCase(
    [
      "+++ toml",
      'locale = "en"',
      "+++ faber",
      'import from "norma:console"',
      "fn show(d64 ∪ none value) → void {",
      "    match value {",
      '        case d64 let d { console.out ⇇ "§\\n"(d) }',
      '        case none { console.out ⇇ "none\\n" }',
      "    }",
      "}",
      "main {",
      "    let d64 x ← 1.25",
      "    show(x)",
      "    show(null)",
      "}",
      "",
    ].join("\n"),
    "1.25\nnone\n"
  );
  console.log("[PASS] d64_ranged_and_fixes end-to-end corpus tests");
} else {
  console.log("[SKIP] end-to-end corpus tests (faber or faber-emit-wasm not built)");
}
