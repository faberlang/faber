// Standalone tests for Wave 8 PR 1 in `faber-emit-wasm`:
//   1. Direct `core.mjs` unit tests: `d64` `sqrt` at stored/wide scales,
//      `d64 -> ranged-int` (trapping/saturating/wrapping), carrier-qualified
//      `ranged_store` diagnostics, `inf_to_int` trapping store policy, `wide_op`
//      ERR034 remainder-by-zero, canonical `[ERR016]` `val_to_desc` messages,
//      `ascii` validation, empty struct `Vacuus {}` display, bare `value`
//      display inside typed collections, and `val_is` union descriptors.
//   2. End-to-end corpus checks for all fixed Wave 7 regressions, ranged-int
//      cases, collection display, valor conversions, conversio error sites,
//      contract traps, and true division by zero.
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
  const types = [
    [[I32], [I32]], // 0: (i32) -> i32
    [[I32, I32], [I32]], // 1: (i32, i32) -> i32
    [[I64, I32, I32, I32, I32, I32], [I64]], // 2: ranged_store
    [[I32, I32, I32], [I64]], // 3: inf_to_int
    [[I64, I64, I32, I32], [I64]], // 4: wide_op
    [[I64], [I64]], // 5: wide_int
    [[I64, I32], [I32]], // 6: val_from_desc / display_desc
    [[I32, I32, I32], [I64]], // 7: val_to_desc
    [[I32, I32, I32], []], // 8: schema_register
    [[I32], [I32]], // 9: struct_empty (reuse 0)
    [[I32], []], // 10: array_new -> reuse 0; array_push -> (i32, i64) -> ()
    [[I32, I64], [I32]], // 11: array_push
    [[I32, I64, I64], []], // 12: map_put
  ];
  const imports = [
    ["__faber_rt_v1_d64_from_str", 0],
    ["__faber_rt_v1_d64_to_string", 0],
    ["__faber_rt_v1_d64_unary", 1],
    ["__faber_rt_v1_d64_store_site", 1],
    ["__faber_rt_v1_ranged_store", 2],
    ["__faber_rt_v1_inf_from_text", 0],
    ["__faber_rt_v1_inf_to_int", 3],
    ["__faber_rt_v1_wide_int", 5],
    ["__faber_rt_v1_wide_op", 4],
    ["__faber_rt_v1_val_from_desc", 6],
    ["__faber_rt_v1_val_to_desc", 7],
    ["__faber_rt_v1_val_is", 1],
    ["__faber_rt_v1_display_desc", 6],
    ["__faber_rt_v1_schema_register", 8],
    ["__faber_rt_v1_struct_0", 0, "faber_aggregate", "struct_0_42"],
    ["__faber_rt_v1_array_new", 0],
    ["__faber_rt_v1_array_push", 11],
    ["__faber_rt_v1_map_new", 1],
    ["__faber_rt_v1_map_put", 12],
  ];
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
    ...imports.flatMap(([name, ti, modName = "faber_rt_v1", fieldName = name]) => [
      ...encStr(modName),
      ...encStr(fieldName),
      0x00,
      ...encUleb(ti),
    ]),
  ];
  const exportBody = [
    ...encUleb(imports.length),
    ...imports.flatMap(([name], idx) => [
      ...encStr(name.replace("__faber_rt_v1_", "")),
      0x00,
      ...encUleb(idx),
    ]),
  ];
  const bytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(1, typeBody),
    ...sec(2, importBody),
    ...sec(7, exportBody),
  ]);
  const { exports: ex, texts } = instantiateFaber(bytes, {});
  const intern = (s) => texts.intern(s);
  const readText = (h) => texts.read(h);
  return { ex, intern, readText };
}

function testDirectRuntime() {
  const { ex, intern, readText } = makeDirectHarness();

  // 1. d64 sqrt keeps at least stored scale 8 and preserves exact high scales.
  const two = ex.d64_from_str(intern("2"));
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(7, two))), "1.41421356");
  const four = ex.d64_from_str(intern("4"));
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(7, four))), "2");
  const tiny = ex.d64_from_str(intern("0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000002048"));
  const wideRoot = ex.d64_unary(7, tiny);
  assert.ok(readText(ex.d64_to_string(wideRoot)).startsWith("0.00000000000000000000000000000000000000000045254833"));
  assert.equal(readText(ex.d64_to_string(ex.d64_store_site(wideRoot, 3, intern("")))), "0");

  // 2. d64 -> ranged-int conversions (trapping, saturating, wrapping, half-even rounding).
  const d25 = ex.d64_from_str(intern("2.5"));
  assert.equal(ex.ranged_store(BigInt(d25), 4, 0, intern("i32:-2"), intern("2"), intern(" (declaration of `x`)")), 2n);
  const d35 = ex.d64_from_str(intern("3.5"));
  assert.equal(ex.ranged_store(BigInt(d35), 4, 1, intern("i32:-2"), intern("2"), intern("")), 2n);
  assert.equal(ex.ranged_store(BigInt(d35), 4, 2, intern("i32:-2"), intern("2"), intern("")), -1n);
  assert.throws(
    () => ex.ranged_store(BigInt(d35), 4, 0, intern("i32:-2"), intern("2"), intern(" (declaration of `x`)")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("4 does not fit in `trapping<i32, -2‥3>` (declaration of `x`)")
  );
  // Plain lo (no carrier prefix) remains backwards compatible.
  assert.throws(
    () => ex.ranged_store(9n, 0, 0, intern("1"), intern("5"), intern("")),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("9 does not fit in range 1…5")
  );

  // 3. inf_to_int trapping store policy (policy === 3 => flags 6/7).
  const neg1 = ex.inf_from_text(intern("-1"));
  assert.throws(
    () => ex.inf_to_int(neg1, 64, 7),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("-1 does not fit in `u64` (integer overflow)")
  );

  // 4. wide_op remainder-by-zero reports ERR034; division-by-zero reports ERR032.
  const w9 = ex.wide_int(9n);
  const w0 = ex.wide_int(0n);
  assert.throws(
    () => ex.wide_op(w9, w0, 0x81, 0),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("error[ERR034]: modular division failed")
  );
  assert.throws(
    () => ex.wide_op(w9, w0, 0x7f, 0),
    (err) => err.faberExitCode === 70 && err.faberStderr.includes("error[ERR032]: integer division failed")
  );

  // 5. Canonical [ERR016] messages + ascii validation in val_to_desc.
  const vBad = ex.val_from_desc(BigInt(intern("bad")), intern("str"));
  const vAccent = ex.val_from_desc(BigInt(intern("é")), intern("str"));
  const vAscii = ex.val_from_desc(BigInt(intern("abc")), intern("str"));
  assert.equal(readText(Number(ex.val_to_desc(vAscii, intern("ascii"), 0))), "abc");
  for (const [val, desc, expected] of [
    [vAccent, "ascii", "[ERR016] value to ascii conversion failed"],
    [vBad, "f64", "[ERR016] value to float conversion failed"],
    [vBad, "inf", "[ERR016] value to integer conversion failed"],
    [vBad, "bool", "[ERR016] value to bool conversion failed"],
    [vBad, "ins:0", "[ERR016] value to instant conversion failed"],
    [vBad, "arr:i64", "[ERR016] value to list conversion failed"],
    [vBad, "map:str=>i64", "[ERR016] value to map conversion failed"],
    [vBad, "rec:99", "[ERR016] value to record conversion failed"],
  ]) {
    assert.throws(
      () => ex.val_to_desc(val, intern(desc), 0),
      (err) => err.message.includes(expected)
    );
  }

  // 6. Empty struct displays as `Vacuus {}`; bare strings inside `arr:val`/`map:str:val`.
  ex.schema_register(42, intern("Vacuus"), intern(""));
  const vObj = ex.struct_0(42);
  assert.equal(readText(ex.display_desc(BigInt(vObj), intern("rec:42"))), "Vacuus {}");

  const va = ex.array_new(4);
  ex.array_push(va, BigInt(ex.val_from_desc(BigInt(intern("a")), intern("str"))));
  ex.array_push(va, BigInt(ex.val_from_desc(1n, intern("i64"))));
  assert.equal(readText(ex.display_desc(BigInt(va), intern("arr:val"))), "[a, 1]");

  const vm = ex.map_new(4, 4);
  ex.map_put(vm, BigInt(intern("k")), BigInt(ex.val_from_desc(BigInt(intern("v")), intern("str"))));
  assert.equal(readText(ex.display_desc(BigInt(vm), intern("map:str=>val"))), '{"k": v}');

  // 7. val_is handles union descriptors.
  assert.equal(ex.val_is(ex.val_from_desc(5n, intern("i64")), intern("string|int")), 1);
  assert.equal(ex.val_is(ex.val_from_desc(BigInt(intern("hi")), intern("str")), intern("string|int")), 1);
  assert.equal(ex.val_is(ex.val_from_desc(1n, intern("bool")), intern("string|int")), 0);

  console.log("[PASS] wave8_core_and_fixes direct runtime tests");
}

function runCorpusCase(relPath, { stdout = null, exit = 0, exitNonzero = false, stderrContains = [] } = {}) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-w8-"));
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
    const r = spawnSync("node", [HOST_MJS, path.join(outDir, wasmFile)], {
      env,
      encoding: "utf8",
    });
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
  // Wave 7 regressions: 7 optional/list-* + 2 sqrt-rounds-half-even + 1 value-list wide cells
  runCorpusCase("corpus/behavior/optional/list-checked-append-retarget/main.fab", { stdout: "2\n2\n2\n2\n" });
  runCorpusCase("corpus/behavior/optional/list-checked-append-selection/main.fab", { stdout: "3\n4\n2\n4\n2\n4\n4\n" });
  runCorpusCase("corpus/behavior/optional/list-coalesced-large-alias-graph/main.fab", { stdout: "1\n2\n1\n1\n3\n1\n2\n2\n4\n4\n3\n" });
  runCorpusCase("corpus/behavior/optional/list-coalesced-selector-peer/main.fab", { stdout: "1\n2\n2\n2\n2\n3\n3\n4\n4\n" });
  runCorpusCase("corpus/behavior/optional/list-coalesced-selector-siblings/main.fab", { stdout: "1\n2\n1\n1\n2\n2\n2\n3\n2\n" });
  runCorpusCase("corpus/behavior/optional/list-conditional-selection/main.fab", { stdout: "2\n1\n3\n2\n4\n1\n7\n7\ntrue\n2\n6\n6\n" });
  runCorpusCase("corpus/behavior/optional/list-multiarg-call-result-alias/main.fab", { stdout: "1\n2\n2\n3\n90\n2\n3\n" });
  runCorpusCase("corpus/behavior/d64-wide-carriers/sqrt-rounds-half-even/main.fab", {
    stdout: "0\n2\n1.41421356\n1.41421356\n20000\n1.41421356\n0.00000003\ntrue\n0.0000000000000000000000000000000000000000004525483399593904156165403917471033851422950001\n0\ntrue\n",
  });
  runCorpusCase("corpus/behavior/d64-wide-carriers/sqrt-rounds-half-even-la/main.fab", {
    stdout: "2\n1.41421356\n1.41421356\n1.41421356\n",
  });
  runCorpusCase("corpus/behavior/exact-integer/value-list-conversion-preserves-wide-cells/main.fab", {
    stdout: "9007199254740993\n7\n-9007199254740993\n1\n",
  });

  // Ranged-int polish (7/8 passing)
  runCorpusCase("corpus/reference/operator-group/saturating-w-lo-dot-dot-hi/ranged-saturating.fab", {
    stdout: "7\n3\n10\n7\n7\n0\n-5\n7\n4\n7\n9\n255\n",
  });
  runCorpusCase("corpus/reference/operator-group/wrapping-w-lo-dot-dot-hi/ranged-wrapping.fab", {
    stdout: "2\n1\n6\n8\n1\n1\n0\n17\n3\n0\n",
  });
  runCorpusCase("corpus/reference/operator-group/trapping-w-lo-dot-dot-hi/ranged-trapping-trap.fab", {
    stdout: "2\n3\n",
    exit: 70,
    stderrContains: ["does not fit in `trapping<i32, -2‥3>`"],
  });
  runCorpusCase("corpus/behavior/deleted-weak-exec/ranged-stores-apply-the-slot-policy-at-the-store/main.fab", {
    stdout: "3\n1\n6\n1\n6\n1\n4\n6\n",
    exitNonzero: true,
    stderrContains: ["7 does not fit in `trapping<i32, 1‥7>` (argument"],
  });
  runCorpusCase("corpus/behavior/inf/ranged-store-reports-large-inf/main.fab", {
    exitNonzero: true,
    stderrContains: ["18446744073709551616 does not fit in `trapping<i32, 1‥11>` (declaration of `x`)"],
  });
  runCorpusCase("corpus/behavior/inf/ranged-store-reports-out-of-range-inf/main.fab", {
    exitNonzero: true,
    stderrContains: ["11 does not fit in `trapping<i32, 1‥11>` (declaration of `x`)"],
  });
  runCorpusCase("corpus/behavior/store-policy/inf-ranged-u64-full-negative/main.fab", {
    exit: 70,
    stderrContains: ["does not fit"],
  });

  // Collection display & valor conversions
  runCorpusCase("corpus/behavior/collection-display/value-data-prints-bare/main.fab", {
    stdout: '[a, 1]\n[a, 1]\n{"k": v}\n{"k": v}\nsolo\n{"items": [x, true], "name": n}\nvalue [a, 1]\n',
  });
  runCorpusCase("corpus/behavior/collection-display/value-converted-argument-list/main.fab", {
    stdout: "[x, 3, 10]\n",
  });
  runCorpusCase("corpus/behavior/valor-conversio/a-boxed-lista-prints-and-round-trips/main.fab", {
    stdout: '[1, 2]\n[1, 2]\n[a, b]\n["a", "b"]\n[1.0, 2.0]\n[3, 4]\n[[1], [2, 3]]\n[[1], [2, 3]]\n',
  });
  runCorpusCase("corpus/behavior/valor-conversio/list-literal-in-valor-slot-is-a-boxed-list/main.fab", {
    stdout: "true\n2\n1\na\n",
  });
  runCorpusCase("corpus/behavior/valor-conversio/valor-tags-test-the-boxed-carrier/main.fab", {
    stdout: "true\nfalse\nfalse\nfalse\ntrue\ntrue\nfalse\n7.0\ntrue\ntrue\nfalse\ntrue\n",
  });
  runCorpusCase("corpus/behavior/valor-conversio/an-extraction-without-recovery-raises/main.fab", {
    exitNonzero: true,
    stderrContains: ["value to list conversion failed"],
  });

  // Conversio error sites, contract traps & true division
  runCorpusCase("corpus/behavior/conversio-error-sites/scalar-errors-caught/main.fab", {
    stdout: "[ERR016] text to float conversion failed\n0.0\n[ERR016] value to float conversion failed\n1.0\n",
  });
  runCorpusCase("corpus/behavior/conversio-error-sites/inf-errors-caught/main.fab", {
    stdout: "[ERR016] text to integer conversion failed\n7\n[ERR016] value to integer conversion failed\n8\n12\n13\n",
  });
  runCorpusCase("corpus/behavior/conversio-error-sites/value-ascii-invalid/main.fab", {
    exitNonzero: true,
    stderrContains: ["value to ascii conversion failed"],
  });
  runCorpusCase("corpus/behavior/conversio-error-sites/value-ascii-recovery/main.fab", {
    stdout: "recover\nfallback\nabc\nfallback\n\nfallback\nabc\n",
  });
  runCorpusCase("corpus/behavior/conversio-error-sites/value-ascii-wrong-kind/main.fab", {
    exitNonzero: true,
    stderrContains: ["value to ascii conversion failed"],
  });
  runCorpusCase("corpus/behavior/contract-traps/modulus-divide-by-zero-at-raise-site-coded/main.fab", {
    exit: 70,
    stderrContains: ["ERR034", "modular division failed"],
  });
  runCorpusCase("corpus/behavior/contract-traps/shift-count-too-large-at-raise-site-coded/main.fab", {
    exit: 70,
    stderrContains: ["does not fit in `i64`", "integer overflow"],
  });
  runCorpusCase("corpus/behavior/true-division/true-division-by-zero-fails-on-narrow-operands/main.fab", {
    stdout: "a\n",
    exitNonzero: true,
    stderrContains: ["integer division failed"],
  });
  runCorpusCase("corpus/behavior/true-division/word-division-by-zero-fails/main.fab", {
    stdout: "a\n",
    exitNonzero: true,
    stderrContains: ["modular division failed"],
  });

  console.log("[PASS] wave8_core_and_fixes corpus tests");
}

testDirectRuntime();
testCorpusCases();
