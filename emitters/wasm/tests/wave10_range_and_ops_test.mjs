#!/usr/bin/env node
// Standalone end-to-end tests for Wave 10 PR 2:
//   1. f16 / bf16 numeric value rounding (midpoint to even, overflow, subnormal underflow).
//   2. `via code` text <-> integer codepoint conversions (ASCII, 2/3/4-byte UTF-8, invalid/surrogate fallback).
//   3. Integer -> bounded text / bounded ascii exact-length enforcement.
//   4. Float max/min reduction replaces a leading NaN with the following numeric term.
//   5. Optional wide -> optional int narrowing conversion (in-range, none, i64::MAX, overflow trap).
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
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave10-"));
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

function testHalfFloatRounding() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let f32 f16_mid ← 1.00048828125
    let f16 h ← f16_mid ↦ f16
    let f32 h_back ← h ↦ f32

    let f32 bf16_mid ← 1.00390625
    let bf16 b ← bf16_mid ↦ bf16
    let f32 b_back ← b ↦ f32

    let f32 over ← 65536.0
    let f16 h_over ← over ↦ f16
    let f32 h_over_back ← h_over ↦ f32

    let f32 sub_mid ← 0.0000000298023223876953125
    let f16 h_under ← sub_mid ↦ f16
    let f32 h_under_back ← h_under ↦ f32

    let f16 h_assign ↤ 1.00048828125
    let bf16 b_assign ↤ 1.00390625

    console.out ⇇ "§\\n"(h_back)
    console.out ⇇ "§\\n"(b_back)
    console.out ⇇ "§\\n"(h_over_back)
    console.out ⇇ "§\\n"(h_under_back)
    console.out ⇇ "§\\n"(h_assign ↦ f32)
    console.out ⇇ "§\\n"(b_assign ↦ f32)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "1.0\n1.0\ninf\n0.0\n1.0\n1.0\n");
}

function testViaCodeConversions() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let ascii[1] letter ← 'A'
    console.out ⇇ "§\\n"(letter ↦ u32 via code)
    console.out ⇇ "§\\n"(65 ↦ ascii[1] via code ⊥ '?')
    console.out ⇇ "§\\n"(55296 ↦ ascii[1] via code ⊥ '?')
    console.out ⇇ "§\\n"(1114112 ↦ ascii[1] via code ⊥ '?')

    let string[1] u2 ← "é" ↦ string[1] ⊥ "?"
    let string[1] u3 ← "€" ↦ string[1] ⊥ "?"
    let string[1] u4 ← "😀" ↦ string[1] ⊥ "?"
    console.out ⇇ "§\\n"(u2 ↦ u32 via code)
    console.out ⇇ "§\\n"(u3 ↦ u32 via code)
    console.out ⇇ "§\\n"(u4 ↦ u32 via code)

    console.out ⇇ "§\\n"(233 ↦ string[1] via code ⊥ "?")
    console.out ⇇ "§\\n"(8364 ↦ string[1] via code ⊥ "?")
    console.out ⇇ "§\\n"(128512 ↦ string[1] via code ⊥ "?")
    console.out ⇇ "§\\n"(55296 ↦ string[1] via code ⊥ "?")
    console.out ⇇ "§\\n"(1114112 ↦ string[1] via code ⊥ "?")
    console.out ⇇ "§\\n"((-1) ↦ string[1] via code ⊥ "?")
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    "65\nA\n?\n?\n233\n8364\n128512\né\n€\n😀\n?\n?\n?\n",
  );
}

function testIntToBoundedTextAndAsciiLength() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\\n"(7 ↦ ascii[1] ⊥ '?')
    console.out ⇇ "§\\n"(42 ↦ ascii[1] ⊥ '?')
    console.out ⇇ "§\\n"(7 ↦ string[1] ⊥ "?")
    console.out ⇇ "§\\n"(42 ↦ string[1] ⊥ "?")
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "7\n?\n7\n?\n");
}

function testFloatReductionNaNReplacement() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\\n"(reduce via max from 0 ‥ 2 let k {
        return when k ≡ 0 then NaN else 1.0
    })
    console.out ⇇ "§\\n"(reduce via min from 0 ‥ 2 let k {
        return when k ≡ 0 then NaN else 1.0
    })
    console.out ⇇ "§\\n"(reduce via max from 0 ‥ 2 let k {
        return when k ≡ 0 then 2.0 else NaN
    })
    console.out ⇇ "§\\n"(reduce via max from 0 ‥ 2 let k {
        return NaN
    })
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "1.0\n1.0\n2.0\nNaN\n");
}

function testOptionalWideToOptionalInt() {
  const ok = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn least(signed n) → signed ∪ none {
    return reduce via min from n ‥ 3 let k {
        return 10 - k
    }
}

fn least_wide(signed start, signed value) → signed ∪ none {
    return reduce via min from start ‥ 2 let k {
        return value + k
    }
}

main {
    let signed maximum ← 9223372036854775807
    console.out ⇇ "§\\n"(least(0))
    console.out ⇇ "§\\n"(least(3))
    console.out ⇇ "§\\n"(least_wide(0, maximum))
}
`);
  assert.equal(ok.status, 0, `stderr=${ok.stderr}`);
  assert.equal(ok.stdout, "8\nnone\n9223372036854775807\n");

  const trap = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn greatest(signed start, signed value) → signed ∪ none {
    return reduce via max from start ‥ 2 let k {
        return value + k
    }
}

main {
    let signed maximum ← 9223372036854775807
    console.out ⇇ "§\\n"(greatest(0, maximum))
}
`);
  assert.equal(trap.status, 70, `expected exit 70, got ${trap.status}: ${trap.stderr}`);
  assert.match(trap.stderr, /integer overflow/);
}

testHalfFloatRounding();
testViaCodeConversions();
testIntToBoundedTextAndAsciiLength();
testFloatReductionNaNReplacement();
testOptionalWideToOptionalInt();
console.log("wave10_range_and_ops_test: ok (5 tests)");
