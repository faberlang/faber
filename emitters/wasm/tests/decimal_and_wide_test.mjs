// Standalone tests for Wave 6 PR 1 in `faber-emit-wasm`:
//   1. Exact `d64` decimal runtime semantics (`core.mjs` direct harness)
//   2. Unsigned `(unsigned-bits N)` wide-width packing, narrowing, and arithmetic
//   3. End-to-end corpus execution: `d64` `¶` formatting, conversions, approx-eq,
//      wide unsigned/saturating/wrapping arithmetic, and `float`/`complex` `ⅈ`
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { instantiateFaber } from "../runtime/core.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const EMITTER_DIR = path.resolve(HERE, "..");
const REPO_ROOT = path.resolve(EMITTER_DIR, "..", "..");
const HOST_MJS = path.join(EMITTER_DIR, "runtime", "host.mjs");
const EMITTER_BIN = path.join(EMITTER_DIR, "target", "faber", "clif", "faber-emit-wasm");
const FABER_BIN =
  process.env.FABER_BIN ||
  process.env.FABER ||
  path.join(REPO_ROOT, "target", "release", "faber");

function encodeUleb128(n) {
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

function encodeStr(s) {
  const bytes = Array.from(Buffer.from(s, "utf8"));
  return [...encodeUleb128(bytes.length), ...bytes];
}

function section(id, body) {
  return [id, ...encodeUleb128(body.length), ...body];
}

// Hand-assembled wasm module re-exporting d64 + wide runtime helpers.
function buildHarnessWasm() {
  const I32 = 0x7f;
  const I64 = 0x7e;
  const F64 = 0x7c;
  const types = [
    [[I32, I32], [I32]], // 0: (i32, i32) -> i32
    [[I32], [I32]], // 1: (i32) -> i32
    [[I64, I32], [I32]], // 2: (i64, i32) -> i32
    [[F64], [I32]], // 3: (f64) -> i32
    [[I32, I32, I32, I32], [I64]], // 4: (i32, i32, i32, i32) -> i64
    [[I32], [F64]], // 5: (i32) -> f64
    [[I32, I32, I32], [I32]], // 6: (i32, i32, i32) -> i32
    [[I64, I32], [I64]], // 7: (i64, i32) -> i64
    [[I64, I64, I32, I32], [I64]], // 8: (i64, i64, i32, i32) -> i64
    [[I64, I32, I32], [I64]], // 9: (i64, i32, i32) -> i64
    [[I64], [I32]], // 10: (i64) -> i32
  ];
  const imports = [
    ["faber_rt_v1", "__faber_rt_v1_text_from_mem", 0],
    ["faber_rt_v1", "__faber_rt_v1_d64_from_str", 1],
    ["faber_rt_v1", "__faber_rt_v1_d64_from_i64", 2],
    ["faber_rt_v1", "__faber_rt_v1_d64_from_f64", 3],
    ["faber_rt_v1", "__faber_rt_v1_d64_to_i64", 4],
    ["faber_rt_v1", "__faber_rt_v1_d64_to_f64", 5],
    ["faber_rt_v1", "__faber_rt_v1_d64_to_string", 1],
    ["faber_rt_v1", "__faber_rt_v1_d64_format_spec", 0],
    ["faber_rt_v1", "__faber_rt_v1_d64_store", 0],
    ["faber_rt_v1", "__faber_rt_v1_d64_binop", 6],
    ["faber_rt_v1", "__faber_rt_v1_d64_cmp", 6],
    ["faber_rt_v1", "__faber_rt_v1_d64_unary", 0],
    ["faber_rt_v1", "__faber_rt_v1_print_text", 1],
    ["faber_rt_v1", "__faber_rt_v1_wide_parse", 0],
    ["faber_rt_v1", "__faber_rt_v1_wide_narrow", 7],
    ["faber_rt_v1", "__faber_rt_v1_wide_narrow_store", 9],
    ["faber_rt_v1", "__faber_rt_v1_wide_op", 8],
    ["faber_rt_v1", "__faber_rt_v1_wide_text", 10],
    ["faber_rt_v1", "__faber_rt_v1_wide_u64", 7],
  ];
  // Re-adjust wide_parse signature: (i32, i32) -> i64
  types.push([[I32, I32], [I64]]); // 11
  imports[13][2] = 11;
  // print_text: (i32) -> ()
  types.push([[I32], []]); // 12
  imports[12][2] = 12;
  // wide_u64: (i64) -> i64
  types.push([[I64], [I64]]); // 13
  imports[18][2] = 13;

  const typeBody = [
    ...encodeUleb128(types.length),
    ...types.flatMap(([ps, rs]) => [
      0x60,
      ...encodeUleb128(ps.length),
      ...ps,
      ...encodeUleb128(rs.length),
      ...rs,
    ]),
  ];
  const importBody = [
    ...encodeUleb128(imports.length),
    ...imports.flatMap(([m, n, t]) => [...encodeStr(m), ...encodeStr(n), 0x00, ...encodeUleb128(t)]),
  ];
  const memBody = [1, 0x00, 1]; // 1 page
  const exportNames = [
    "text_from_mem",
    "d64_from_str",
    "d64_from_i64",
    "d64_from_f64",
    "d64_to_i64",
    "d64_to_f64",
    "d64_to_string",
    "d64_format_spec",
    "d64_store",
    "d64_binop",
    "d64_cmp",
    "d64_unary",
    "print_text",
    "wide_parse",
    "wide_narrow",
    "wide_narrow_store",
    "wide_op",
    "wide_text",
    "wide_u64",
  ];
  const exportBody = [
    ...encodeUleb128(exportNames.length + 1),
    ...encodeStr("memory"), 0x02, 0x00,
    ...exportNames.flatMap((n, i) => [...encodeStr(n), 0x00, ...encodeUleb128(i)]),
  ];
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, typeBody),
    ...section(2, importBody),
    ...section(5, memBody),
    ...section(7, exportBody),
  ]);
}

async function runDirectUnitTests() {
  const lines = [];
  const { instance } = await instantiateFaber(buildHarnessWasm(), {
    onDiagnostic: (s) => lines.push(s),
    onStdout: (s) => lines.push(s),
    onStderr: () => {},
  });
  const ex = instance.exports;
  const mem = new Uint8Array(ex.memory.buffer);
  let offset = 0;
  function intern(str) {
    const bytes = Buffer.from(str, "utf8");
    const ptr = offset;
    mem.set(bytes, ptr);
    offset += bytes.length;
    return ex.text_from_mem(ptr, bytes.length);
  }
  function readText(h) {
    lines.length = 0;
    ex.print_text(h);
    return lines.join("").replace(/\n$/, "");
  }
  function fmt(d, spec) {
    return readText(ex.d64_format_spec(d, intern(spec)));
  }

  // Exact arithmetic and formatting
  const p = ex.d64_from_str(intern("12.5"));
  const t = ex.d64_from_str(intern("0.25"));
  const u = ex.d64_from_str(intern("0.35"));
  const a = ex.d64_from_str(intern("1.5"));
  const b = ex.d64_from_str(intern("2.25"));
  const prod = ex.d64_binop(2, a, b); // 3.375 exact before store
  assert.equal(readText(ex.d64_to_string(p)), "12.5");
  assert.equal(fmt(p, ".2"), "12.50");
  assert.equal(fmt(t, ".1"), "0.2");
  assert.equal(fmt(u, ".1"), "0.4");
  assert.equal(fmt(prod, ".2"), "3.38");
  assert.equal(fmt(p, ">8"), "    12.5");

  // Exact scientific `e`
  assert.equal(fmt(ex.d64_from_str(intern("1234.5")), "e"), "1.2345e3");
  assert.equal(fmt(ex.d64_from_str(intern("1234.5")), ".3e"), "1.234e3");
  assert.equal(fmt(ex.d64_from_str(intern("0.0")), "e"), "0e0");
  assert.equal(fmt(ex.d64_from_str(intern("-12.5")), "e"), "-1.25e1");
  assert.equal(fmt(ex.d64_from_str(intern("0.00000001")), "e"), "1e-8");

  // Division and floor modulo (stored d64 operands have scale 8)
  const one = ex.d64_store(ex.d64_from_str(intern("1.0")), 3);
  const three = ex.d64_store(ex.d64_from_str(intern("3.0")), 3);
  const third = ex.d64_binop(3, one, three);
  assert.equal(readText(ex.d64_to_string(third)), "0.33333333");
  assert.equal(ex.d64_to_f64(third), 0.33333333);
  const negRem = ex.d64_binop(4, ex.d64_store(ex.d64_from_str(intern("-1.0")), 3), three);
  assert.equal(readText(ex.d64_to_string(negRem)), "2");
  assert.throws(() => ex.d64_binop(3, one, ex.d64_from_i64(0n, 0)), /division failed/);

  // Half-even tie rounding + saturating / wrapping integer conversions
  assert.equal(ex.d64_to_i64(a, 3, 64, 0), 2n);
  assert.equal(ex.d64_to_i64(ex.d64_from_str(intern("-7.5")), 3, 64, 0), -8n);
  assert.equal(ex.d64_to_i64(ex.d64_from_str(intern("300.7")), 3, 8, 3), 255n); // sat<u8>
  assert.equal(ex.d64_to_i64(ex.d64_from_str(intern("-2.5")), 3, 8, 5), 254n); // wrap<u8>
  assert.equal(ex.d64_to_i64(ex.d64_from_str(intern("-2.5")), 3, 8, 3), 0n); // sat<u8>

  // from_f64 half-even rounding
  assert.equal(readText(ex.d64_to_string(ex.d64_from_f64(0.30000000000000004))), "0.3");
  assert.equal(readText(ex.d64_to_string(ex.d64_from_f64(0.000000015))), "0.00000002");

  // Store overflow trap
  const huge = ex.d64_from_str(intern("99999999999999.0"));
  assert.throws(() => ex.d64_store(huge, 3), /overflow/);

  // Comparisons (exact + fuzzy ~=)
  assert.equal(ex.d64_cmp(0, ex.d64_from_str(intern("4.2")), ex.d64_from_str(intern("4.2000"))), 1);
  assert.equal(ex.d64_cmp(6, ex.d64_from_str(intern("1.0")), ex.d64_from_str(intern("1.0000000005"))), 1);
  assert.equal(ex.d64_cmp(6, ex.d64_from_str(intern("1.0")), ex.d64_from_str(intern("1.0001"))), 0);

  // Unary ops: neg, abs, sign, floor, ceil, round, trunc, sqrt
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(0, p))), "-12.5");
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(1, ex.d64_from_str(intern("-12.5"))))), "12.5");
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(2, ex.d64_from_str(intern("-12.5"))))), "-1");
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(3, ex.d64_from_str(intern("-1.2"))))), "-2");
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(4, ex.d64_from_str(intern("1.2"))))), "2");
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(5, ex.d64_from_str(intern("2.5"))))), "2");
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(6, ex.d64_from_str(intern("-1.9"))))), "-1");
  assert.equal(readText(ex.d64_to_string(ex.d64_unary(7, ex.d64_store(ex.d64_from_str(intern("2.0")), 3)))), "1.41421356");
  assert.throws(() => ex.d64_unary(7, ex.d64_from_str(intern("-1.0"))), /sqrt/);

  // Unsigned wide-width packing & arithmetic (negative width = unsigned)
  const u128MaxStr = "340282366920938463463374607431768211455";
  const u128Max = ex.wide_parse(intern(u128MaxStr), -128);
  assert.equal(readText(ex.wide_text(u128Max)), u128MaxStr);
  assert.equal(readText(ex.wide_text(ex.wide_narrow(u128Max, -128))), u128MaxStr);
  assert.throws(() => ex.wide_narrow(u128Max, 128), /out of range/);

  const u64Max = ex.wide_u64(-1n);
  assert.equal(readText(ex.wide_text(u64Max)), "18446744073709551615");
  const wrapped = ex.wide_narrow_store(
    ex.wide_op(u64Max, ex.wide_u64(5n), 0x7c, -128),
    64,
    1 | 4 // unsigned + wrapping
  );
  assert.equal(BigInt.asUintN(64, wrapped), 4n);
  const sat = ex.wide_narrow_store(
    ex.wide_op(u64Max, ex.wide_u64(5n), 0x7c, -128),
    64,
    1 | 2 // unsigned + saturating
  );
  assert.equal(BigInt.asUintN(64, sat), 18446744073709551615n);

  console.log("[PASS] decimal_and_wide direct runtime tests");
}

function runCorpusCase(relPath, expectedStdout, expectedRc = 0, stderrSubstr = null) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-dw-"));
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
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-dw-inline-"));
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
  runCorpusCase(
    "corpus/reference/operator/pilcrow/decimal.fab",
    "12.50\n0.2\n0.4\n3.38\n    12.5\n1.2345e3\n1.234e3\n0e0\n-1.25e1\n1e-8\n"
  );
  runCorpusCase(
    "corpus/behavior/decimal-conversio/d64-arrows-round-half-even-at-the-boundaries/main.fab",
    "2\n-8\n3\n3\n0.3\n0.00000002\n7.0\n0.33333333\n-7.5\n2.25\n1.5\n255\n254\n0\n"
  );
  runCorpusCase(
    "corpus/behavior/decimal-constant-join/approx-equality-takes-the-decimal-constant/main.fab",
    "verum\nverum\nfalsum\n"
  );
  runCorpusCase(
    "corpus/behavior/store-policy/exact-add-overflow-before-subtraction/main.fab",
    "18446744073709551614\n18446744073709551615\n"
  );
  runCorpusCase(
    "corpus/reference/operator-group/modulus-u64/wrapping-product-wide-neighbor.fab",
    "36893488147419103230\n2\n"
  );
  runCorpusCase(
    "corpus/behavior/param-int/wide-widths/main.fab",
    "18446744073709551616\n-170141183460469231731687303715884105728\n340282366920938463463374607431768211455\n-42\n-7\n9\n"
  );
  runCorpusCase(
    "corpus/behavior/saturating-word/a-saturating-u64-chain-past-two-to-the-64-is-exact-until-the-store/main.fab",
    "18446744073709551611\n"
  );
  runCorpusCase(
    "corpus/behavior/store-policy/checked-u64-return-overflow/main.fab",
    "18446744073709551615\n",
    70,
    "integer overflow"
  );
  runCorpusCase(
    "corpus/behavior/exact-integer/bitnot-of-u64-max-stored-into-int-overflows/main.fab",
    "a\n",
    70,
    "does not fit in `i64`"
  );
  runCorpusCase(
    "corpus/behavior/complex/imaginary/main.fab",
    "0.0 + 2.0i\n0.0 + 3.0i\n0.0 + 4.5i\n0.0 + 3.0i\n0.0 + 6.0i\n0.0 + 2.0i\n1.0 + 2.0i\n-4.0 + 3.0i\n2.5 + 1.5i\ntrue\ntrue\ntrue\nonce\n-2.0 + 1.0i\n"
  );
  runInlineCase(
    [
      "+++ toml",
      'locale = "en"',
      "+++ faber",
      'import from "norma:console"',
      "main {",
      "    let d64 pos ← 1.5",
      "    let d64 neg ← -1.5",
      "    let d64 tie ← 2.5",
      "    mut signed n ← 0",
      "    n ↤ pos via floor",
      '    console.out ⇇ "§\\n"(n)',
      "    n ↤ pos via ceil",
      '    console.out ⇇ "§\\n"(n)',
      "    n ↤ pos via half_even",
      '    console.out ⇇ "§\\n"(n)',
      "    n ↤ neg via floor",
      '    console.out ⇇ "§\\n"(n)',
      "    n ↤ neg via ceil",
      '    console.out ⇇ "§\\n"(n)',
      "    n ↤ neg via half_even",
      '    console.out ⇇ "§\\n"(n)',
      "    n ↤ tie via half_even",
      '    console.out ⇇ "§\\n"(n)',
      "}",
      "",
    ].join("\n"),
    "1\n2\n2\n-2\n-1\n-2\n2\n"
  );
  console.log("[PASS] decimal_and_wide end-to-end corpus tests");
} else {
  console.log("[SKIP] end-to-end corpus tests (faber or faber-emit-wasm not built)");
}
