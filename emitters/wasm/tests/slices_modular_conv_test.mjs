#!/usr/bin/env node
// Standalone end-to-end tests for Wave 6 PR 2 fixes:
//   1. Inclusive/exclusive list and text range slices: negative end bounds
//      trap with ERR018 before adding `inclusive`, and dynamic strides near
//      i64::MAX terminate without overflowing `idx + step`.
//   2. `step != 1` list/text range slices reject inverted / out-of-bounds
//      windows cleanly via the host slice helpers (including inside `do`/`catch`).
//   3. `string[N]` and `ascii[N]` exact-length conversion checks (including
//      Unicode scalar length, overflow traps, and `⊥` recovery fallbacks).
//   4. Stepped range loops terminate cleanly when the loop body mutates the
//      binder past `end` (ascending) or `lower` (descending) instead of
//      underflowing unsigned subtraction and looping forever.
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
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-slices-"));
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

function testNegativeInclusiveListWindowEndTraps() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<signed> xs ← [1, 2]
    let i32 end ← -1
    console.out ⇇ "§\\n"(xs[0 … end step 1])
}
`);
  assert.equal(res.status, 70, `expected exit 70, got ${res.status}: stdout=${res.stdout} stderr=${res.stderr}`);
  assert.match(res.stderr, /ERR018.*expected non-negative integer index/);
}

function testNegativeInclusiveTextWindowEndTraps() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string s ← "abc"
    let i32 end ← -1
    console.out ⇇ "§\\n"(s[0 … end step 1])
}
`);
  assert.equal(res.status, 70, `expected exit 70, got ${res.status}: stdout=${res.stdout} stderr=${res.stderr}`);
  assert.match(res.stderr, /ERR018.*expected non-negative integer index/);
}

function testNegativeInclusiveWindowWithStrideTraps() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<signed> xs ← [1, 2, 3, 4]
    let i32 end ← -1
    console.out ⇇ "§\\n"(xs[0 … end step 2])
}
`);
  assert.equal(res.status, 70, `expected exit 70, got ${res.status}: stdout=${res.stdout} stderr=${res.stderr}`);
  assert.match(res.stderr, /ERR018.*expected non-negative integer index/);
}

function testMaxDynamicStrideDoesNotOverflow() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string s ← "abc"
    let list<signed> xs ← [10, 20, 30]
    let signed n ← 9223372036854775807
    console.out ⇇ "§\\n"(s[0 ‥ 1 step n])
    console.out ⇇ "§\\n"(s[1 ‥ 3 step n])
    console.out ⇇ "§\\n"(s[1 … 2 step n])
    console.out ⇇ "§\\n"(xs[0 ‥ 1 step n])
    console.out ⇇ "§\\n"(xs[1 ‥ 3 step n])
    console.out ⇇ "§\\n"(xs[1 … 2 step n])
}
`);
  assert.equal(res.status, 0, `unexpected failure: stderr=${res.stderr}`);
  assert.equal(res.stdout, "a\nb\nb\n[10]\n[20]\n[20]\n");
}

function testStridedOutOfBoundsCaught() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string s ← "abcdef"
    let list<signed> xs ← [1, 2, 3, 4]
    console.out ⇇ "§\\n"(s[0 ‥ 5 step 2])
    console.out ⇇ "§\\n"(xs[0 ‥ 4 step 2])

    do {
        console.out ⇇ "§\\n"(s[0 ‥ 9 step 2])
    }
    catch err {
        console.out ⇇ "§\\n"("text-caught")
    }

    do {
        console.out ⇇ "§\\n"(xs[0 ‥ 9 step 2])
    }
    catch err {
        console.out ⇇ "§\\n"("list-caught")
    }

    do {
        console.out ⇇ "§\\n"(s[3 ‥ 1 step 2])
    }
    catch err {
        console.out ⇇ "§\\n"("text-inv-caught")
    }

    do {
        console.out ⇇ "§\\n"(xs[3 ‥ 1 step 2])
    }
    catch err {
        console.out ⇇ "§\\n"("list-inv-caught")
    }
}
`);
  assert.equal(res.status, 0, `unexpected failure: stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    "ace\n[1, 3]\ntext-caught\nlist-caught\ntext-inv-caught\nlist-inv-caught\n",
  );
}

function testBoundedTextExactLengthAndRecovery() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string uni ← "héllo"
    let string[5] ok_uni ← uni ↦ string[5]
    let string long_s ← "abcdef"
    let string short_s ← "hi"
    let string[4] rec_long ← long_s ↦ string[4] ⊥ ("fall" ↦ string[4])
    let string[6] rec_short ← short_s ↦ string[6] ⊥ "------"
    let string[6] ok_exact ← ("abcdef" ↦ string) ↦ string[6] ⊥ "------"
    let ascii a_short ← 'hi'
    let ascii[6] a_rec ← a_short ↦ ascii[6] ⊥ '------'
    let ascii a_ok_src ← 'abcdef'
    let ascii[6] a_ok ← a_ok_src ↦ ascii[6] ⊥ '------'
    console.out ⇇ "§ §\\n"(ok_uni.length(), ok_uni ↦ string)
    console.out ⇇ "§\\n"(rec_long ↦ string)
    console.out ⇇ "§ § § §\\n"(rec_short, ok_exact, a_rec, a_ok)
}
`);
  assert.equal(res.status, 0, `unexpected failure: stderr=${res.stderr}`);
  assert.equal(res.stdout, "5 héllo\nfall\n------ abcdef ------ abcdef\n");
}

function testBoundedTextOverflowTraps() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string raw ← "abcdef"
    let string[4] a ← raw ↦ string[4]
    console.out ⇇ "§\\n"(a ↦ string)
}
`);
  assert.notEqual(res.status, 0, `expected non-zero exit, got stdout=${res.stdout}`);
  assert.match(res.stderr, /text to bounded text conversion failed/);
}

function testSteppedRangeBinderOvershootTerminates() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    mut signed asc_count ← 0
    for range 1 ‥ 11 step 3 let mut i {
        i ← i + 100
        asc_count ← asc_count + 1
    }

    mut signed desc_count ← 0
    for reverse 1 … 11 step 3 let mut j {
        j ← j - 100
        desc_count ← desc_count + 1
    }

    console.out ⇇ "§ §\\n"(asc_count, desc_count)
}
`);
  assert.equal(res.status, 0, `unexpected failure (or infinite loop): stderr=${res.stderr}`);
  // Per-iteration `let mut` binders are copies: 1..11 step 3 (1,4,7,10) and
  // reverse 1..=11 step 3 (11,8,5,2) each execute 4 iterations and terminate.
  assert.equal(res.stdout, "4 4\n");
}

testNegativeInclusiveListWindowEndTraps();
testNegativeInclusiveTextWindowEndTraps();
testNegativeInclusiveWindowWithStrideTraps();
testMaxDynamicStrideDoesNotOverflow();
testStridedOutOfBoundsCaught();
testBoundedTextExactLengthAndRecovery();
testBoundedTextOverflowTraps();
testSteppedRangeBinderOvershootTerminates();
console.log("ALL slices_modular_conv_test.mjs CHECKS PASSED!");
