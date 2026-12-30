#!/usr/bin/env node
// Standalone end-to-end tests for Wave 8 PR 2:
//   1. `f64` -> `f32` explicit/store rounding conversions.
//   2. `int` -> `f32` and `int` -> `f32 ∪ none` without binary64 midpoint double rounding.
//   3. `float` -> `wrapping<...>` and `float` -> `saturating<...>` (including >= 2^63 / 2^64).
//   4. Signed `wrapping<i8>` record-field conversion sign-extension.
//   5. Locale-exact `string` -> `bool` conversion (en + la, recovery, and rejection).
//   6. `value` -> `ascii` conversion validation, wrong-kind trap, and recovery.
//   7. `list<complex<f16|f32>>` <-> `list<b8>` packed LE/BE round-trips.
//   8. `list<cf32>.invert()` (non-mutating) and `list<cf32>.contains()` (value equality).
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
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave8-"));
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

function testF64ToF32StoreRounding() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn narrow(f64 source) → f32 {
    return source
}

main {
    let f64 y ← 16777217.0
    let f32 x ← y
    console.out ⇇ "§\\n"(x)
    console.out ⇇ "§\\n"(narrow(y))
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "16777216.0\n16777216.0\n");
}

function testIntToOptionalF32NoDoubleRounding() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn convert(signed value) → f32 ∪ none {
    return value ↦ f32
}

main {
    let signed midpoint ← 4611686293305294849
    let f32 ∪ none held ← convert(midpoint)
    let f32 fallback ← 0.0
    let f32 rounded ← held coalesce fallback
    console.out ⇇ "§\\n"(rounded ↦ f64 ≻ 4611686018427387904.0)
    let signed negative ← -9223372036854775808
    let f32 ∪ none lowest ← negative ↦ f32
    let f32 result ← lowest coalesce fallback
    console.out ⇇ "§\\n"(result ↦ f64 ≺ -1.0)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "true\ntrue\n");
}

function testFloatToWrappingAndSaturatingWords() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let f64 x0 ← 18446744073709551616.0
    let wrapping<u8> a0 ← x0 ↦ wrapping<u8> via trunc
    let wrapping<i64> b0 ← x0 ↦ wrapping<i64> via trunc
    let saturating<u8> c0 ← x0 ↦ saturating<u8> via trunc
    console.out ⇇ "§ § §\\n"(a0, b0, c0)

    let f64 x1 ← 9223372036854777856.0
    let wrapping<i64> b1 ← x1 ↦ wrapping<i64> via trunc
    console.out ⇇ "§\\n"(b1)

    let f64 x2 ← -300.0
    let wrapping<u8> a2 ← x2 ↦ wrapping<u8> via trunc
    let wrapping<i64> b2 ← x2 ↦ wrapping<i64> via trunc
    let saturating<u8> c2 ← x2 ↦ saturating<u8> via trunc
    console.out ⇇ "§ § §\\n"(a2, b2, c2)

    let f64 x3 ← 300.0
    let wrapping<u8> a3 ← x3 ↦ wrapping<u8> via trunc
    let saturating<u8> c3 ← x3 ↦ saturating<u8> via trunc
    console.out ⇇ "§ §\\n"(a3, c3)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    ["0 0 255", "-9223372036854773760", "212 -300 0", "44 255", ""].join("\n"),
  );
}

function testSignedModularRecordField() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let i16 source ← -130
    let record<clamped: saturating<i8>, wrapped: wrapping<i8>, runtime: wrapping<u8>> gauge ← { clamped ← -120 - 10, wrapped ← -120 - 10, runtime ← source }
    console.out ⇇ "§ § §\\n"(gauge.clamped, gauge.wrapped, gauge.runtime)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "-128 126 126\n");
}

function testStringToBoolLocaleExact() {
  const ok = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\\n"("true" ↦ bool)
    console.out ⇇ "§\\n"("false" ↦ bool)
    console.out ⇇ "§\\n"("salve" ↦ bool ⊥ false)
    console.out ⇇ "§\\n"("verum" ↦ bool ⊥ false)
}
`);
  assert.equal(ok.status, 0, `stderr=${ok.stderr}`);
  assert.equal(ok.stdout, "true\nfalse\nfalse\nfalse\n");

  const okLa = runFaberWasm(`+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

incipit {
    console.out ⇇ "§\\n"("verum" ↦ bivalens)
    console.out ⇇ "§\\n"("falsum" ↦ bivalens)
    console.out ⇇ "§\\n"("true" ↦ bivalens ⊥ falsum)
}
`);
  assert.equal(okLa.status, 0, `stderr=${okLa.stderr}`);
  assert.equal(okLa.stdout, "verum\nfalsum\nfalsum\n");

  const bad = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out ⇇ "§\\n"("salve" ↦ bool)
}
`);
  assert.notEqual(bad.status, 0, "expected invalid string->bool to fail");
  assert.match(bad.stderr, /text to bool conversion failed/);
}

function testValueToAsciiValidationAndRecovery() {
  const rec = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let value invalid ← "é" ↦ value
    let value valid ← "abc" ↦ value
    let value wrong ← 42 ↦ value
    let value empty ← "" ↦ value
    console.out ⇇ "§\\n"(invalid ↦ ascii ⊥ 'fallback')
    console.out ⇇ "§\\n"(valid ↦ ascii ⊥ 'fallback')
    console.out ⇇ "§\\n"(wrong ↦ ascii ⊥ 'fallback')
    console.out ⇇ "§\\n"(empty ↦ ascii ⊥ 'fallback')
}
`);
  assert.equal(rec.status, 0, `stderr=${rec.stderr}`);
  assert.equal(rec.stdout, "fallback\nabc\nfallback\n\n");

  const badUtf8 = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let value input ← "é" ↦ value
    let ascii result ← input ↦ ascii
    console.out ⇇ "§\\n"(result)
}
`);
  assert.notEqual(badUtf8.status, 0, "expected non-ASCII value to fail");
  assert.match(badUtf8.stderr, /value to ascii conversion failed/);

  const badKind = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let value input ← 42 ↦ value
    let ascii result ← input ↦ ascii
    console.out ⇇ "§\\n"(result)
}
`);
  assert.notEqual(badKind.status, 0, "expected non-string value to fail");
  assert.match(badKind.stderr, /value to ascii conversion failed/);
}

function testComplexListPackedRoundtripAndOps() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    mut list<cf32> xs ← [cf32 { re ← 1.0, im ← 2.0 }, cf32 { re ← -3.0, im ← 4.0 }]
    let list<b8> raw ← xs ↦ list<b8> via le
    let list<cf32> decoded ← raw ↦ list<cf32> via le ⊥ []
    console.out ⇇ "§\\n"(decoded ≡ xs)
    console.out ⇇ "§\\n"(decoded.contains(cf32 { re ← -3.0, im ← 4.0 }))
    console.out ⇇ "§\\n"(decoded.contains(cf32 { re ← 9.0, im ← 9.0 }))

    let list<cf32> inv ← xs.invert()
    console.out ⇇ "§\\n"(inv)
    xs.reverse()
    console.out ⇇ "§\\n"(xs ≡ inv)

    let list<b8> half_bytes ← [0x3c, 0, 0xc0, 0]
    let list<complex<f16>> half ← half_bytes ↦ list<complex<f16>> via be ⊥ []
    console.out ⇇ "§\\n"(half[0])
    let list<b8> half_le ← half ↦ list<b8> via le
    let list<b8> half_expected ← [0, 0x3c, 0, 0xc0]
    console.out ⇇ "§\\n"(half_le ≡ half_expected)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    [
      "true",
      "true",
      "false",
      "[-3.0 + 4.0i, 1.0 + 2.0i]",
      "true",
      "1.0 - 2.0i",
      "true",
      "",
    ].join("\n"),
  );
}

function testStructListContainsValueEquality() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Item {
    let signed number
}

main {
    let list<Item> items ← [Item { number ← 1 }, Item { number ← 2 }]
    console.out ⇇ "§\\n"(items.contains(Item { number ← 2 }))
    console.out ⇇ "§\\n"(items.contains(Item { number ← 3 }))
    let list<Item> empty ← []
    console.out ⇇ "§\\n"(empty.contains(Item { number ← 1 }))
    let list<tuple<signed, string>> pairs ← [tuple<signed, string> [1, "one"], tuple<signed, string> [2, "two"]]
    console.out ⇇ "§\\n"(pairs.contains(tuple<signed, string> [2, "two"]))
    console.out ⇇ "§\\n"(pairs.contains(tuple<signed, string> [2, "other"]))
    let list<string> words ← ["one", "two"]
    console.out ⇇ "§\\n"(words.contains("two"))
    console.out ⇇ "§\\n"(words.contains("other"))
    let list<bool> flags ← [true]
    console.out ⇇ "§\\n"(flags.contains(true))
    console.out ⇇ "§\\n"(flags.contains(false))
    let list<float> floats ← [1.5, 2.5]
    console.out ⇇ "§\\n"(floats.contains(2.5))
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(res.stdout, "true\nfalse\nfalse\ntrue\nfalse\ntrue\nfalse\ntrue\nfalse\ntrue\n");
}

function testListContainsNoHandleIdCollision() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Item {
    let signed number
}

main {
    # Allocate none options (handles 1, 2) and equal structs (handles 3, 4)
    # before checking bool/string contains so dense text/bool ids collide
    # with handle-table ids.
    let signed ∪ none opt_a ← null
    let signed ∪ none opt_b ← null
    let Item eq_a ← Item { number ← 7 }
    let Item eq_b ← Item { number ← 7 }
    let list<bool> false_only ← [false]
    let bool false_has_true ← false_only.contains(true)
    let bool false_has_false ← false_only.contains(false)
    let list<bool> true_only ← [true]
    let bool true_has_false ← true_only.contains(false)
    let bool true_has_true ← true_only.contains(true)
    let list<string> first_word ← ["alpha"]
    let bool first_has_beta ← first_word.contains("beta")
    let bool first_has_alpha ← first_word.contains("alpha")
    let list<string> later_word ← ["gamma"]
    let bool later_has_delta ← later_word.contains("delta")
    let bool later_has_gamma ← later_word.contains("gamma")
    console.out ⇇ "§\\n"(false_has_true)
    console.out ⇇ "§\\n"(false_has_false)
    console.out ⇇ "§\\n"(true_has_false)
    console.out ⇇ "§\\n"(true_has_true)
    console.out ⇇ "§\\n"(first_has_beta)
    console.out ⇇ "§\\n"(first_has_alpha)
    console.out ⇇ "§\\n"(later_has_delta)
    console.out ⇇ "§\\n"(later_has_gamma)
    console.out ⇇ "§\\n"(opt_a ≡ opt_b and eq_a ≡ eq_b)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    "false\ntrue\nfalse\ntrue\nfalse\ntrue\nfalse\ntrue\ntrue\n",
  );
}

testF64ToF32StoreRounding();
testIntToOptionalF32NoDoubleRounding();
testFloatToWrappingAndSaturatingWords();
testSignedModularRecordField();
testStringToBoolLocaleExact();
testValueToAsciiValidationAndRecovery();
testComplexListPackedRoundtripAndOps();
testStructListContainsValueEquality();
testListContainsNoHandleIdCollision();
console.log("ALL wave8_loops_math_test.mjs CHECKS PASSED!");
