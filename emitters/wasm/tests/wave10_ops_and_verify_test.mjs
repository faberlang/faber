#!/usr/bin/env node
// Standalone end-to-end tests for Wave 10 PR 3:
//   1. `inf` methods: `power` (including 10^999 and negative-exp ERR037 trap), `abs`, `sign`, `min`, `max`.
//   2. `wide` (`i128` / `u128`) methods: `power` (including negative-exp ERR037 trap),
//      `abs`, `sign`, `min`, `max`, `sinistrata`, `dextrata`, `divisa`, `modulata`.
//   3. `int` methods: `power`, `sinistrata`, `dextrata`, `divisa`, `modulata`, `sign`.
//   4. Struct `const` fields are excluded from construction-literal display (`StructMeta`).
//   5. Uncalled generic functions are skipped; reachable applied generic types still refuse
//      with `wasm_unsupported_generic_not_yet`.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(__dirname, "..");
const HOST_MJS = path.join(WASM_DIR, "runtime", "host.mjs");
const FABER = process.env.FABER_BIN || process.env.FABER || "faber";
const PLUGIN =
  process.env.FABER_EMIT_WASM ||
  process.env.FABER_EMIT_WASM_BIN ||
  path.join(WASM_DIR, "target", "faber", "clif", "faber-emit-wasm");

function compileFaberWasm(source) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave10-"));
  const fabPath = path.join(dir, "main.fab");
  const wasmPath = path.join(dir, "main.wasm");
  fs.writeFileSync(fabPath, source, "utf8");

  const hir = spawnSync(FABER, ["emit", "--target", "hir", fabPath], {
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  assert.equal(hir.status, 0, `faber emit hir failed:\n${hir.stderr.toString()}`);

  const emit = spawnSync(PLUGIN, ["emit", "-"], {
    input: hir.stdout,
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  return { dir, wasmPath, emit };
}

function runFaberWasm(source) {
  const { dir, wasmPath, emit } = compileFaberWasm(source);
  try {
    assert.equal(emit.status, 0, `faber-emit-wasm emit failed:\n${emit.stderr.toString()}`);
    fs.writeFileSync(wasmPath, emit.stdout);
    return spawnSync(process.execPath, [HOST_MJS, wasmPath], {
      encoding: "utf8",
      timeout: 5000,
    });
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function testInfMethods() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let inf ten ← 10
    let inf built ← ten.power(999)
    let inf big ← 1${"0".repeat(999)}
    let inf neg ← -3
    let inf z ← 0
    console.out ⇇ "§\\n"(built ≡ big)
    console.out ⇇ "§\\n"(z.power(0))
    console.out ⇇ "§\\n"(z.power(5))
    console.out ⇇ "§\\n"(neg.power(3))
    console.out ⇇ "§\\n"(neg.power(4))
    console.out ⇇ "§ § §\\n"(neg.abs(), neg.sign(), ten.sign())
    console.out ⇇ "§ §\\n"(neg ⊓ ten, neg ⊔ ten)
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    ["true", "1", "0", "-27", "81", "3 -1 1", "-3 10"].join("\n") + "\n",
  );
}

function testInfNegativePowerTrap() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let inf b ← 3
    mut signed e ← -1
    console.out ⇇ "§\\n"(b.power(e))
}
`);
  assert.notEqual(res.status, 0, `expected trap, got stdout=${res.stdout}`);
  assert.match(res.stderr, /integer power failed: negative exponent/);
}

function testWideMethods() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let i128 two ← 2
    let i128 p ← two.power(100)
    let i128 neg ← -5
    console.out ⇇ "§\\n"(p)
    console.out ⇇ "§\\n"(neg.power(3))
    console.out ⇇ "§ § §\\n"(neg.abs(), neg.sign(), two.sign())
    console.out ⇇ "§ §\\n"(neg ⊓ two, neg ⊔ two)
    let u128 u2 ← 2
    console.out ⇇ "§\\n"(u2.power(126))
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    [
      "1267650600228229401496703205376",
      "-125",
      "5 -1 1",
      "-5 2",
      "85070591730234615865843651857942052864",
    ].join("\n") + "\n",
  );
}

function testInfShiftDivModMethods() {
  const res = runFaberWasm(`+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

incipit {
    sit inf a ← 17
    console.out ⇇ "§ § § §\\n"(a.sinistrata(2), a.dextrata(1), a.divisa(5), a.modulata(5))
    sit inf big ← 100000000000000000000000000000000
    console.out ⇇ "§ § § §\\n"(big.sinistrata(2), big.dextrata(2), big.divisa(3), big.modulata(3))
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    [
      "68 8 3 2",
      "400000000000000000000000000000000 25000000000000000000000000000000 33333333333333333333333333333333 1",
    ].join("\n") + "\n",
  );
}

function testWideShiftDivModMethods() {
  const res = runFaberWasm(`+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

incipit {
    sit i128 a ← 17
    console.out ⇇ "§ § § §\\n"(a.sinistrata(2), a.dextrata(1), a.divisa(5), a.modulata(5))
    sit i128 two ← 2
    sit i128 s70 ← two.sinistrata(69)
    console.out ⇇ "§ §\\n"(s70, s70.dextrata(2))
    sit u128 u ← 17
    console.out ⇇ "§ § § §\\n"(u.sinistrata(2), u.dextrata(1), u.divisa(5), u.modulata(5))
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    [
      "68 8 3 2",
      "1180591620717411303424 295147905179352825856",
      "68 8 3 2",
    ].join("\n") + "\n",
  );
}

function testWideNegativePowerTrap() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let i128 b ← 3
    mut i128 e ← -2
    console.out ⇇ "§\\n"(b.power(e))
}
`);
  assert.notEqual(res.status, 0, `expected trap, got stdout=${res.stdout}`);
  assert.match(res.stderr, /integer power failed: negative exponent/);
}

function testIntMethods() {
  const res = runFaberWasm(`+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

incipit {
    console.out ⇇ "§ § §\\n"((-7).sign(), 0.sign(), 7.sign())
    console.out ⇇ "§\\n"(3.power(4))
    sit i64 a ← 17
    console.out ⇇ "§ § § §\\n"(a.sinistrata(2), a.dextrata(1), a.divisa(5), a.modulata(5))
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(res.stdout, "-1 0 1\n81\n68 8 3 2\n");
}

function testStructConstFieldExcludedFromDisplay() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Rec {
    mut signed x
    mut string label
    const signed LIMIT = 4
}

main {
    let Rec r ← Rec { x ← 7, label ← "ok" }
    console.out ⇇ "§\\n"(r)
    console.out ⇇ "§\\n"(Rec.LIMIT)
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(res.stdout, 'Rec { x = 7, label = "ok" }\n4\n');
}

function testUncalledAppliedTypeNotRefused() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Box<T> {
    let T val
}

fn dead_generic<T>(T x) → T {
    let Box<T> b ← Box { val ← x }
    return b.val
}

main {
    console.out ⇇ "§\\n"(42)
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(res.stdout, "42\n");
}

function testReachableAppliedTypeStillRefused() {
  const { dir, emit } = compileFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Box<T> {
    let T val
}

main {
    let Box<signed> b ← Box { val ← 1 }
    console.out ⇇ "§\\n"(b.val)
}
`);
  try {
    assert.equal(emit.status, 2, `expected exit 2, got ${emit.status}`);
    const refusal = JSON.parse(emit.stderr.toString().trim().split("\n").pop());
    assert.equal(refusal.issue, "wasm_unsupported_generic_not_yet");
    assert.equal(refusal.category, "not_yet");
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

testInfMethods();
testInfShiftDivModMethods();
testInfNegativePowerTrap();
testWideMethods();
testWideShiftDivModMethods();
testWideNegativePowerTrap();
testIntMethods();
testStructConstFieldExcludedFromDisplay();
testUncalledAppliedTypeNotRefused();
testReachableAppliedTypeStillRefused();
console.log("[PASS] wave10 ops & verify tests passed");
