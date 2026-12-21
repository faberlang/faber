#!/usr/bin/env node
// Standalone end-to-end tests for Wave 10 PR 1 in `faber-emit-wasm`:
//   - Structural splits: `runtime/vector.mjs` + `src/emit_control.fab`
//     keep `core.mjs` < 225,000 B and `emit.fab` < 235,000 B while
//     `browser.mjs` remains importable as ESM.
//   - Vector/matrix polish: flat list<->matrix conversions, integer true-div
//     by zero traps (ERR032), copy-on-store into lists, range & slot slicing,
//     endian byte-list roundtrip & mismatch traps, complex vector ops & traps,
//     empty dense typed zeros, optional vector return, norm/normalize (incl.
//     zero vector), exact 4x4 determinant, OOB traps, and `for-from` matrix walk.
//   - High-ROI hooks: modular word `power`, `word-bit` ops, `f32` round-once
//     formatting & true-division width, numbered/repeated/single-eval template
//     holes, complex braced `from` spread, `inf` set/map value equality & store
//     site traps, and ascribed set literals.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import * as browserRt from "../runtime/browser.mjs";
import { formatF32 } from "../runtime/vector.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WASM_DIR, "../..");
const HOST_MJS = path.join(WASM_DIR, "runtime", "host.mjs");
const CORE_MJS = path.join(WASM_DIR, "runtime", "core.mjs");
const VECTOR_MJS = path.join(WASM_DIR, "runtime", "vector.mjs");
const EMIT_FAB = path.join(WASM_DIR, "src", "emit.fab");
const EMIT_CONTROL_FAB = path.join(WASM_DIR, "src", "emit_control.fab");
const FABER = process.env.FABER_BIN || process.env.FABER || "faber";
const PLUGIN =
  process.env.FABER_EMIT_WASM ||
  process.env.FABER_EMIT_WASM_BIN ||
  path.join(WASM_DIR, "target", "faber", "clif", "faber-emit-wasm");

function buildEnv() {
  const pluginDir = path.dirname(PLUGIN);
  return {
    ...process.env,
    PATH: `${pluginDir}${path.delimiter}${process.env.PATH || ""}`,
  };
}

function runCorpusCase(relPath) {
  const fullPath = path.join(REPO_ROOT, relPath);
  const text = fs.readFileSync(fullPath, "utf8");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave10-"));
  try {
    const build = spawnSync(FABER, ["build", "-t", "wasm", "-o", dir, fullPath], {
      env: buildEnv(),
      encoding: "utf8",
      maxBuffer: 64 * 1024 * 1024,
    });
    assert.equal(build.status, 0, `${relPath} build failed:\n${build.stderr}\n${build.stdout}`);
    const wasmPath = build.stdout.trim().split(/\r?\n/).pop();
    const run = spawnSync(process.execPath, [HOST_MJS, wasmPath], {
      env: buildEnv(),
      encoding: "utf8",
      timeout: 10000,
    });
    return { text, ...run };
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function extractStdoutExpect(text) {
  const m = text.match(/^\+\+\+ text stdout\r?\n([\s\S]*?)(?:\r?\n\+\+\+ |(?![\s\S]))/m);
  return m ? m[1] : null;
}

function assertMatchesStdout(relPath) {
  const res = runCorpusCase(relPath);
  const expected = extractStdoutExpect(res.text);
  assert.notEqual(expected, null, `${relPath}: missing +++ text stdout section`);
  assert.equal(res.status, 0, `${relPath} exited ${res.status}:\n${res.stderr}\n${res.stdout}`);
  assert.equal(res.stdout.replace(/\r?\n$/, ""), expected.replace(/\r?\n$/, ""), relPath);
}

function assertTraps(relPath, pattern) {
  const res = runCorpusCase(relPath);
  assert.notEqual(res.status, 0, `${relPath} expected trap, got stdout=${res.stdout}`);
  assert.match(res.stderr, pattern, `${relPath} stderr mismatch: ${res.stderr}`);
}

function testSplitSizesAndBrowserImport() {
  const emitBytes = fs.statSync(EMIT_FAB).size;
  const coreBytes = fs.statSync(CORE_MJS).size;
  assert.ok(fs.existsSync(EMIT_CONTROL_FAB), "emit_control.fab must exist");
  assert.ok(fs.existsSync(VECTOR_MJS), "vector.mjs must exist");
  assert.ok(emitBytes < 235000, `emit.fab too large: ${emitBytes} B >= 235000 B`);
  assert.ok(coreBytes < 225000, `core.mjs too large: ${coreBytes} B >= 225000 B`);
  assert.equal(typeof browserRt.instantiateFaber, "function", "browser.mjs should remain importable ESM");
  assert.equal(formatF32(1e-30), "1e-30", "tiny positive f32 must not collapse to 0.");
  assert.equal(formatF32(-1e-30), "-1e-30", "tiny negative f32 must not collapse to -0.");
  assert.equal(formatF32(1e-10), "0.0000000001", "1e-10 f32 should keep fixed-decimal formatting");
}

const STDOUT_CASES = [
  "corpus/reference/operator-group/conversion/lista-matrix.fab",
  "corpus/reference/operator-group/conversion/matrix-lista.fab",
  "corpus/behavior/register-values/a-matrix-stored-into-list-elements-is-copied/main.fab",
  "corpus/behavior/register-values/a-vector-stored-into-list-rows-and-variables-is-copied/main.fab",
  "corpus/behavior/vector-bracket-range/a-range-slice-keeps-the-vector-family/main.fab",
  "corpus/behavior/vector-bracket-range/a-stepped-range-slice-keeps-every-second-lane/main.fab",
  "corpus/behavior/tensor-bracket-range/matrix-bracket-slot-range-runs/main.fab",
  "corpus/behavior/register-conversio/vector-endian-observable-roundtrip/main.fab",
  "corpus/behavior/complex/vector-dot-method/main.fab",
  "corpus/behavior/complex/vector-method-mul-div/main.fab",
  "corpus/behavior/empty-dense/empty-vector-and-matrix-run-as-their-typed-zeros/main.fab",
  "corpus/behavior/optional-vector-literal/vector-literal-returned-into-an-optional-slot-widens-as-the-vector/main.fab",
  "corpus/behavior/vector-matrix/vector-norma-and-normalizata-match-hand-computation/main.fab",
  "corpus/behavior/matrix-determinant/values/main.fab",
  "corpus/behavior/matrix-coordinate-walk/rectangular-break/main.fab",
  "corpus/behavior/modular-word/potentia-wraps-at-every-word-width/main.fab",
  "corpus/behavior/word-bit/all-ops-en/main.fab",
  "corpus/behavior/word-bit/all-ops-la/main.fab",
  "corpus/behavior/true-division/true-division-width-follows-the-operands/main.fab",
  "corpus/reference/method/fractus-math/fractus-atan2.fab",
  "corpus/reference/method/fractus-math/fractus-hypot.fab",
  "corpus/reference/method/fractus-math/fractus-math.fab",
  "corpus/reference/existing-home/scriptum/template-float-holes.fab",
  "corpus/reference/existing-home/scriptum/template-mixed-holes.fab",
  "corpus/reference/existing-home/scriptum/template-repeated-hole.fab",
  "corpus/behavior/c-hazards/template-arguments-evaluate-once-in-order/main.fab",
  "corpus/behavior/complex/braced-construction/main.fab",
  "corpus/behavior/inf/an-inf-set-adds-and-membership-runs/main.fab",
  "corpus/behavior/inf/a-bounded-variable-is-an-inf-map-key/main.fab",
  "corpus/behavior/ascribed-literal/set-literal-keeps-its-values/main.fab",
];

const TRAP_CASES = [
  [
    "corpus/behavior/numerus-faults/runner-traps-an-integer-zero-divisor-true-division-matrix-by-zero/main.fab",
    /ERR032|integer division failed/,
  ],
  [
    "corpus/behavior/numerus-faults/runner-traps-an-integer-zero-divisor-true-division-scalar-by-vector/main.fab",
    /ERR032|integer division failed/,
  ],
  [
    "corpus/behavior/numerus-faults/runner-traps-an-integer-zero-divisor-true-division-vector-by-zero/main.fab",
    /ERR032|integer division failed/,
  ],
  [
    "corpus/behavior/register-conversio/byte-vector-partial-lane/main.fab",
    /endian width mismatch/,
  ],
  [
    "corpus/behavior/register-conversio/byte-vector-short-live-payload/main.fab",
    /endian width mismatch/,
  ],
  [
    "corpus/behavior/complex/reject-vector-norm-clif/main.fab",
    /E0002.*unary operation Sqrt on Complex/,
  ],
  [
    "corpus/behavior/complex/reject-vector-normalize-clif/main.fab",
    /E0002.*unary operation Sqrt on Complex/,
  ],
  [
    "corpus/behavior/conversio-error-sites/list-matrix-long/main.fab",
    /list to matrix conversion failed/,
  ],
  [
    "corpus/behavior/conversio-error-sites/list-matrix-short/main.fab",
    /list to matrix conversion failed/,
  ],
  [
    "corpus/behavior/matrix-bracket-access/computed-out-of-range-bracket-read-traps/main.fab",
    /tensor get invalid index/,
  ],
  [
    "corpus/behavior/tensor/vector-folded-named-lane-out-of-range-traps/main.fab",
    /array index out of bounds/,
  ],
  [
    "corpus/behavior/inf/an-inf-assignment-that-does-not-fit-traps-at-the-store/main.fab",
    /does not fit in/,
  ],
  [
    "corpus/behavior/inf/an-inf-declaration-store-that-does-not-fit-traps/main.fab",
    /does not fit in/,
  ],
];

let passed = 0;
testSplitSizesAndBrowserImport();
passed += 1;

for (const rel of STDOUT_CASES) {
  assertMatchesStdout(rel);
  passed += 1;
}
for (const [rel, pattern] of TRAP_CASES) {
  assertTraps(rel, pattern);
  passed += 1;
}

console.log(`PASS wave10_vector_polish_and_hooks_test: ${passed}/${1 + STDOUT_CASES.length + TRAP_CASES.length} checks`);
