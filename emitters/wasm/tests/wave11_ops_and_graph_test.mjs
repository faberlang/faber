#!/usr/bin/env node
// Standalone end-to-end tests for Wave 11 PR 3:
//   1. Signed `divisa`/`modulata` (`divided`/`modulo`) floor semantics, including
//      negative operands, INT64_MIN % 3 === 1, INT64_MIN % -1 === 0, INT64_MIN / -1 trap,
//      and divide-by-zero trap.
//   2. `u128` high-bit (`2^127`) `dextrata`, `divisa`, `modulata`, `power`, `sign`,
//      and `i128` `sinistrata`, `dextrata`, `divisa`, `modulata`, `power`, `sign`.
//   3. JSON object literal key escape decoding (`\"`, `\n`, `\\`).
//   4. Static `const` class member read (`Rec.LIMIT`), display exclusion, and
//      frontend rejection of instance-side read (`r.LIMIT` -> E0541).
//   5. Frontend rejection of non-existent `.potentia()` / `.signum()` spellings (E0547).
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

function emitHir(source) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave11-"));
  const fabPath = path.join(dir, "main.fab");
  fs.writeFileSync(fabPath, source, "utf8");
  const hir = spawnSync(FABER, ["emit", "--target", "hir", fabPath], {
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  return { dir, fabPath, hir };
}

function runFaberWasm(source) {
  const { dir, hir } = emitHir(source);
  try {
    assert.equal(hir.status, 0, `faber emit hir failed:\n${hir.stderr.toString()}`);
    const emit = spawnSync(PLUGIN, ["emit", "-"], {
      input: hir.stdout,
      encoding: "buffer",
      maxBuffer: 64 * 1024 * 1024,
    });
    assert.equal(emit.status, 0, `faber-emit-wasm emit failed:\n${emit.stderr.toString()}`);
    const wasmPath = path.join(dir, "main.wasm");
    fs.writeFileSync(wasmPath, emit.stdout);
    return spawnSync(process.execPath, [HOST_MJS, wasmPath], {
      encoding: "utf8",
      timeout: 5000,
    });
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function testSignedFloorDivModLatin() {
  const res = runFaberWasm(`+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

incipit {
    sit i64 a ← -7
    sit i64 b ← 3
    sit i64 c ← 7
    sit i64 d ← -3
    sit i64 zero ← 0
    sit i64 min ← -9223372036854775807 - 1
    console.out ⇇ "§ §\\n"(a.divisa(b) ⊥ -99, a.modulata(b) ⊥ -99)
    console.out ⇇ "§ §\\n"(c.divisa(d) ⊥ -99, c.modulata(d) ⊥ -99)
    console.out ⇇ "§ §\\n"(a.divisa(d) ⊥ -99, a.modulata(d) ⊥ -99)
    console.out ⇇ "§ § §\\n"(min.modulata(3) ⊥ -99, min.modulata(-1) ⊥ -99, min.divisa(-1) ⊥ 88)
    console.out ⇇ "§ §\\n"(a.divisa(zero) ⊥ 77, a.modulata(zero) ⊥ 66)
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(res.stdout, ["-3 2", "-3 -2", "2 -1", "1 0 88", "77 66"].join("\n") + "\n");
}

function testSignedFloorDivModEnglish() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let signed minimum ← -9223372036854775807 - 1
    let signed minus_one ← -1
    let signed zero ← 0
    console.out ⇇ "§\\n"(minimum.modulo(minus_one) ⊥ 77)
    console.out ⇇ "§\\n"(minimum.modulo(zero) ⊥ 77)
    console.out ⇇ "§\\n"(minimum.divided(minus_one) ⊥ 88)
    console.out ⇇ "§\\n"(minimum.modulo(3) ⊥ 77)
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(res.stdout, ["0", "77", "88", "1"].join("\n") + "\n");
}

function testU128HighBitAndWideMethods() {
  const res = runFaberWasm(`+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

incipit {
    sit u128 hi ← 170141183460469231731687303715884105728
    console.out ⇇ "§\\n"(hi.dextrata(1))
    console.out ⇇ "§\\n"(hi.divisa(2))
    console.out ⇇ "§\\n"(hi.modulata(3))
    console.out ⇇ "§\\n"(hi.sign())
    sit u128 z ← 0
    console.out ⇇ "§\\n"(z.sign())
    sit u128 two ← 2
    console.out ⇇ "§\\n"(two.power(126))
    sit i128 neg ← -5
    console.out ⇇ "§ § § §\\n"(neg.sinistrata(1), neg.dextrata(1), neg.divisa(2), neg.modulata(3))
    console.out ⇇ "§ §\\n"(neg.power(3), neg.sign())
    sit inf big ← 10
    console.out ⇇ "§ §\\n"(big.power(4), big.sign())
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    [
      "85070591730234615865843651857942052864",
      "85070591730234615865843651857942052864",
      "2",
      "1",
      "0",
      "85070591730234615865843651857942052864",
      "-10 -3 -3 1",
      "-125 -1",
      "10000 1",
    ].join("\n") + "\n",
  );
}

function testJsonLiteralEscapedKeys() {
  const res = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "norma:json"
import from "norma:value"

main {
    let json doc ← { "a\\nb": 2, "e\\\\f": 3, "say \\"hi\\"": 1 }
    let value v ← doc ↦ value
    let map<string, value> m ↤ v
    for from m.keys() let k {
        console.out ⇇ "KEY=[§] LEN=§\\n"(k, k.length())
    }
    console.out ⇇ "STR=§\\n"(json.stringify(doc))
}
`);
  assert.equal(res.status, 0, `expected exit 0, got stderr=${res.stderr}`);
  assert.equal(
    res.stdout,
    'KEY=[a\nb] LEN=3\nKEY=[e\\f] LEN=3\nKEY=[say "hi"] LEN=8\nSTR={"a\\nb":2,"e\\\\f":3,"say \\"hi\\"":1}\n',
  );
}

function testStaticConstFieldAndFrontendChecks() {
  const okRes = runFaberWasm(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Rec {
    mut signed x
    const signed LIMIT = 4
}

main {
    let Rec r ← Rec { x ← 7 }
    console.out ⇇ "§ §\\n"(r, Rec.LIMIT)
}
`);
  assert.equal(okRes.status, 0, `expected exit 0, got stderr=${okRes.stderr}`);
  assert.equal(okRes.stdout, "Rec { x = 7 } 4\n");

  const instConst = emitHir(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Rec {
    mut signed x
    const signed LIMIT = 4
}

main {
    let Rec r ← Rec { x ← 7 }
    console.out ⇇ "§\\n"(r.LIMIT)
}
`);
  try {
    assert.notEqual(instConst.hir.status, 0);
    assert.match(instConst.hir.stderr.toString(), /E0541/);
  } finally {
    fs.rmSync(instConst.dir, { recursive: true, force: true });
  }

  const badAliases = emitHir(`+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

incipit {
    sit u128 two ← 2
    console.out ⇇ "§ §\\n"(two.potentia(5), two.signum())
}
`);
  try {
    assert.notEqual(badAliases.hir.status, 0);
    assert.match(badAliases.hir.stderr.toString(), /E0547/);
  } finally {
    fs.rmSync(badAliases.dir, { recursive: true, force: true });
  }
}

testSignedFloorDivModLatin();
testSignedFloorDivModEnglish();
testU128HighBitAndWideMethods();
testJsonLiteralEscapedKeys();
testStaticConstFieldAndFrontendChecks();
console.log("[PASS] wave11 ops & graph tests passed");
