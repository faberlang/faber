#!/usr/bin/env node
// Standalone end-to-end tests for Wave 7 PR 2:
//   1. `range-reverse` with `int` stride (inclusive, exclusive, stepped, nested,
//      lockstep, reduce) without regressing stepped-range termination.
//   2. Strided range slices with non-multiple ends matching the `clif-jit`
//      contract: in-range non-multiple ends stop cleanly at the last in-range
//      index, while `limit > length` still traps.
//   3. `d64` exact decimal handles (`VAL_I32`) inside lists, maps, options,
//      tuples, `for from` loops, and lockstep loops.
//   4. Unsigned store traps include the negative-value hint
//      (`a negative value cannot be stored in an unsigned slot`).
//   5. `wide-signed-promotion/trap-wide-store` traps cleanly.
//   6. Modular-word `wrapping<u32>` negation wraps (`-1` → `4294967295`).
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
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave7-"));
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

function testReverseRangeWithIntStride() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn walk_neg_int(signed a, signed b, signed stride) → void {
    for reverse a … b step stride let i {
        console.out ⇇ "w§\\n"(i)
    }
}

main {
    for reverse 1 … 4 let i {
        console.out ⇇ "i§\\n"(i)
    }

    for reverse 0 … 10 step 4 let i {
        console.out ⇇ "s§\\n"(i)
    }

    for reverse 7 … 1 let i {
        console.out ⇇ "unexpected\\n"
    }

    for reverse 1 ‥ 4, reverse 0 ‥ 2 let i, j {
        console.out ⇇ "p§:§\\n"(i, j)
    }

    for reverse 0 ‥ 3 with exclusive 3 let i with j {
        console.out ⇇ "l§:§\\n"(i, j)
    }

    let signed total ← reduce via sum reverse 1 … 7
    console.out ⇇ "r§\\n"(total)

    walk_neg_int(-5, 3, 4)
}
`);
  assert.equal(res.status, 0, `stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    [
      "i4",
      "i3",
      "i2",
      "i1",
      "s10",
      "s6",
      "s2",
      "p3:1",
      "p3:0",
      "p2:1",
      "p2:0",
      "p1:1",
      "p1:0",
      "l2:0",
      "l1:1",
      "l0:2",
      "r28",
      "w3",
      "w-1",
      "w-5",
      "",
    ].join("\n"),
  );
}

function testStridedSliceNonMultipleEnd() {
  const ok = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string s ← "abcd"
    console.out ⇇ "§\\n"(s[0 ‥ 4 step 3])
    console.out ⇇ "§\\n"(s[0 ‥ 3 step 2])
    let list<signed> xs ← [10, 20, 30, 40]
    console.out ⇇ "§\\n"(xs[0 ‥ 4 step 3])
    console.out ⇇ "§\\n"(xs[0 ‥ 3 step 2])
}
`);
  assert.equal(ok.status, 0, `stderr=${ok.stderr}`);
  assert.equal(ok.stdout, "ad\nac\n[10, 40]\n[10, 30]\n");

  const pastText = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let string s ← "abcd"
    console.out ⇇ "§\\n"(s[0 ‥ 5 step 2])
}
`);
  assert.notEqual(pastText.status, 0, "expected past-end text slice to trap");
  assert.match(pastText.stderr, /ERR022|range/);

  const pastList = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let list<signed> xs ← [10, 20, 30, 40]
    console.out ⇇ "§\\n"(xs[0 ‥ 5 step 2])
}
`);
  assert.notEqual(pastList.status, 0, "expected past-end list slice to trap");
  assert.match(pastList.stderr, /ERR020|range/);
}

function testD64InCollectionsLoopsAndTuples() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    mut list<d64> prices ← [1.50, 2.25]
    prices.append(3.75)
    prices[1] ← 2.50
    console.out ⇇ "len=§\\n"(prices.length())
    console.out ⇇ "idx=§\\n"(prices[1])
    console.out ⇇ "first=§\\n"(prices.first())
    console.out ⇇ "last=§\\n"(prices.last())
    console.out ⇇ "list=§\\n"(prices)

    for from prices let p {
        console.out ⇇ "for=§\\n"(p)
    }

    let list<d64> fixed ← [1.50, 2.50, 3.75]
    let list<signed> tags ← [10, 20, 30]
    for from fixed with tags let p with t {
        console.out ⇇ "lk=§:§\\n"(t, p)
    }

    let tuple<d64, string> item ← [4.25, "usd"]
    console.out ⇇ "tup=§:§\\n"(item[0], item[1])

    mut map<string, d64> book ← empty
    book["a"] ← 1.25
    book["b"] ← 9.50
    console.out ⇇ "map=§\\n"(book["b"])

    let d64 ∪ none maybe ← book.get("a")
    if maybe ≢ null {
        console.out ⇇ "opt=§\\n"(maybe)
    }
}
`);
  assert.equal(res.status, 0, `stdout=${res.stdout} stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    [
      "len=3",
      "idx=2.5",
      "first=1.5",
      "last=3.75",
      "list=[1.5, 2.5, 3.75]",
      "for=1.5",
      "for=2.5",
      "for=3.75",
      "lk=10:1.5",
      "lk=20:2.5",
      "lk=30:3.75",
      "tup=4.25:usd",
      "map=9.5",
      "opt=1.25",
      "",
    ].join("\n"),
  );
}

function testNegativeUnsignedStoreHint() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn shrink(signed n) → signed {
    return n - 10
}

main {
    mut u8 level ← 5
    console.out ⇇ "§\\n"(level)
    level ← shrink(level)
    console.out ⇇ "§\\n"(level)
}
`);
  assert.equal(res.status, 70, `expected exit 70, got ${res.status}: stdout=${res.stdout} stderr=${res.stderr}`);
  assert.equal(res.stdout, "5\n");
  assert.match(res.stderr, /a negative value cannot be stored/);
}

function testWideToWideUnsignedTrap() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn store(i128 x) {
    let u128 value ← x
    console.out ⇇ "§\\n"(value)
}

main {
    store(-1)
}
`);
  assert.notEqual(res.status, 0, `expected nonzero exit, got ${res.status}: stdout=${res.stdout}`);
  assert.match(res.stderr, /error/);
}

function testModularWordNegationWraps() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let wrapping<u32> one ← 1
    let wrapping<u32> negated ← -one
    console.out ⇇ "§\\n"(negated)
}
`);
  assert.equal(res.status, 0, `stdout=${res.stdout} stderr=${res.stderr}`);
  assert.equal(res.stdout, "4294967295\n");
}

testReverseRangeWithIntStride();
testStridedSliceNonMultipleEnd();
testD64InCollectionsLoopsAndTuples();
testNegativeUnsignedStoreHint();
testWideToWideUnsignedTrap();
testModularWordNegationWraps();
console.log("ALL wave7_collections_loops_test.mjs CHECKS PASSED!");
