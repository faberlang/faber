#!/usr/bin/env node
// Standalone end-to-end tests for Wave 9 PR 2:
//   1. Bounded ascii shrink conversion traps with `ascii to bounded ascii conversion failed`.
//   2. Floating-point remainder (`%`) on `f32` / `f64` (positive and negative operands).
//   3. `int` -> `bool` conversion (zero, positive, negative).
//   4. `list<u8>` endian conversion to scalars and arbitrary-width two's-complement `inf`.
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

function runFaberWasm(source) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave9-"));
  try {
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

function testAsciiShrinkConversionTrap() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let ascii raw ← 'abc'
    let ascii[2] a ← raw ↦ ascii[2]
    console.out ⇇ "§\\n"(a ↦ string)
}
`);
  assert.notEqual(res.status, 0, `expected trap, got stdout=${res.stdout}`);
  assert.match(res.stderr, /ascii to bounded ascii conversion failed/);
}

function testTextToBoundedTextStillReportsTextMessage() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string raw ← "abc"
    let string[2] s ← raw ↦ string[2]
    console.out ⇇ "§\\n"(s ↦ string)
}
`);
  assert.notEqual(res.status, 0, `expected trap, got stdout=${res.stdout}`);
  assert.match(res.stderr, /text to bounded text conversion failed/);
}

function testFloatRemainder() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let f32 a ← 5.5 % 2.0
    let f64 b ← 7.25 % 2.0
    let f64 c ← -5.5 % 2.0
    console.out ⇇ "§\\n"(a)
    console.out ⇇ "§\\n"(b)
    console.out ⇇ "§\\n"(c)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "1.5\n1.25\n0.5\n");
}

function testIntToBoolConversion() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\\n"(0 ↦ bool)
    console.out ⇇ "§\\n"(42 ↦ bool)
    console.out ⇇ "§\\n"(-7 ↦ bool)
    let bool parsed ← ("123" ↦ signed ⊥ 0) ↦ bool
    console.out ⇇ "§\\n"(parsed)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "false\ntrue\ntrue\ntrue\n");
}

function testU8ListEndianToScalars() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<u8> b2 ← [0x34, 0x12]
    console.out ⇇ "§\\n"(b2 ↦ u16 via le)
    console.out ⇇ "§\\n"(b2 ↦ u16 via be)
    console.out ⇇ "§\\n"(b2 ↦ i16 via le)
    let list<u8> f4 ← [0x00, 0x00, 0x80, 0x3f]
    console.out ⇇ "§\\n"(f4 ↦ f32 via le)
    let list<u8> s ← [0x01]
    console.out ⇇ "§\\n"(s ↦ u16 via le ⊥ 7)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "4660\n13330\n4660\n1.0\n7\n");
}

function testU8ListEndianToInf() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<u8> empty ← []
    let list<u8> b ← [0x01, 0x00]
    let list<u8> negative ← [0xff, 0x7f]
    let list<u8> wide_pos ← [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01]
    let list<u8> wide_neg ← [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]
    console.out ⇇ "§\\n"(empty ↦ inf via le)
    console.out ⇇ "§\\n"(b ↦ inf via le)
    console.out ⇇ "§\\n"(b ↦ inf via be)
    console.out ⇇ "§\\n"(negative ↦ inf via le)
    console.out ⇇ "§\\n"(negative ↦ inf via be)
    console.out ⇇ "§\\n"(wide_pos ↦ inf via le)
    console.out ⇇ "§\\n"(wide_neg ↦ inf via be)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "0\n1\n256\n32767\n-129\n18446744073709551616\n-1\n");
}

const tests = [
  ["ascii_shrink_conversion_trap", testAsciiShrinkConversionTrap],
  ["text_to_bounded_text_trap", testTextToBoundedTextStillReportsTextMessage],
  ["float_remainder", testFloatRemainder],
  ["int_to_bool_conversion", testIntToBoolConversion],
  ["u8_list_endian_to_scalars", testU8ListEndianToScalars],
  ["u8_list_endian_to_inf", testU8ListEndianToInf],
];

for (const [name, fn] of tests) {
  fn();
  console.log(`PASS ${name}`);
}
console.log(`PASS all ${tests.length} wave9_ops_and_collections tests`);
