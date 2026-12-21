#!/usr/bin/env node
// Standalone unit + end-to-end tests for Wave 11 PR 2 in `faber-emit-wasm`:
//   - `runtime/vector.mjs` complex-lane guards (PR #1294 review suggestion):
//     `vecGetI64`, `vecToList` (flat & nested), `vecUnary` (sum/mean/single-lane
//     swizzle), `vecLaneUnary` (neg/conj), `vecSelect` (complex scalar kind 5),
//     `vecFromList` (zero-init), `encodeLaneBytes`/`decodeLaneBytes` (cf32/cf64),
//     and `vecLaneBinop` (`lane-eq`/`lane-ne`).
//   - Decimal `text -> int` exact parsing & bounds via `inf_from_text` +
//     `inf_to_int` (`u64-parse`, `text-numeric-parse`).
//   - Parity guards for `complex/reject-vector-norm{,alize}-clif` and exact
//     arithmetic store rule (`store-rule-midexpr`).
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import { createVectorRuntime } from "../runtime/vector.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WASM_DIR, "../..");
const HOST_MJS = path.join(WASM_DIR, "runtime", "host.mjs");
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

function makeMockVectorRuntime() {
  let nextHandle = 1;
  const hmap = new Map();
  const handles = {
    alloc(obj) {
      const id = nextHandle++;
      hmap.set(id, obj);
      return id;
    },
    get(id) {
      if (!hmap.has(id)) throw new Error(`missing handle ${id}`);
      return hmap.get(id);
    },
    tryGet(id) {
      return hmap.has(id) ? hmap.get(id) : null;
    },
  };
  let nextText = 1;
  const tmap = new Map();
  const texts = {
    intern(s) {
      const id = nextText++;
      tmap.set(id, s);
      return id;
    },
    read(id) {
      return tmap.get(id);
    },
  };
  const dv = new DataView(new ArrayBuffer(8));
  const f64ToI64Bits = (v) => {
    dv.setFloat64(0, v, true);
    return dv.getBigInt64(0, true);
  };
  const i64BitsToF64 = (b) => {
    dv.setBigInt64(0, BigInt(b), true);
    return dv.getFloat64(0, true);
  };
  const vec = createVectorRuntime({
    handles,
    texts,
    displayTokens: { true: "true", false: "false" },
    formatFloat: (n) => String(n),
    f64ToI64Bits,
    i64BitsToF64,
    aggregateEq: () => 0,
    raiseHostError: () => false,
    faberError: (msg, line, code) => Object.assign(new Error(line || msg), { exitCode: code }),
    faberRangeError: (msg, line, code) => Object.assign(new Error(line || msg), { exitCode: code }),
  });
  return { vec, handles, texts };
}

function expectedStdout(text) {
  const m = text.match(/\+\+\+ text stdout\n([\s\S]*?)(?:\n\+\+\+|$)/);
  return m ? `${m[1].replace(/\n+$/, "")}\n` : null;
}

function runCorpusCase(relPath) {
  const fullPath = path.join(REPO_ROOT, relPath);
  const text = fs.readFileSync(fullPath, "utf8");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave11-"));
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

let passed = 0;

// 1. Complex-lane unit tests on `runtime/vector.mjs`.
{
  const { vec, handles, texts } = makeMockVectorRuntime();

  // Zero-init complex vector (`listH === 0`).
  const zH = vec.vecFromList(0, texts.intern("cf64"), 0, 2);
  const zObj = handles.get(zH);
  assert.deepEqual(zObj.items, [{ re: 0, im: 0 }, { re: 0, im: 0 }]);

  // `vecGetI64` returns allocated complex handle rather than passing `{re, im}` into BigInt().
  const c0 = handles.alloc({ kind: "complex", re: 1.5, im: -2.0, isF32: false });
  const c1 = handles.alloc({ kind: "complex", re: 3.5, im: 4.0, isF32: false });
  const listH = handles.alloc({ kind: "array", elemKind: 3, items: [BigInt(c0), BigInt(c1)] });
  const vH = vec.vecFromList(listH, texts.intern("cf64"), 0, 2);

  const g0 = handles.get(Number(vec.vecGetI64(vH, 0n, 0n)));
  assert.deepEqual(g0, { kind: "complex", re: 1.5, im: -2.0, isF32: false });

  // `vecToList` returns array of complex handles with `elemKind === 3`.
  const flat = handles.get(vec.vecToList(vH));
  assert.equal(flat.elemKind, 3);
  assert.equal(flat.items.length, 2);
  assert.deepEqual(handles.get(Number(flat.items[1])), { kind: "complex", re: 3.5, im: 4.0, isF32: false });

  // Nested matrix `to-list-nested`.
  const mListH = handles.alloc({ kind: "array", elemKind: 3, items: [BigInt(c0), BigInt(c1)] });
  const mH = vec.vecFromList(mListH, texts.intern("cf64"), 1, 2);
  const nested = handles.get(Number(vec.vecUnary(texts.intern("to-list-nested"), mH, 0n, 0n, 0xff)));
  assert.equal(nested.elemKind, 3);
  const row0 = handles.get(Number(nested.items[0]));
  assert.equal(row0.elemKind, 3);
  assert.deepEqual(handles.get(Number(row0.items[0])), { kind: "complex", re: 1.5, im: -2.0, isF32: false });

  // Single-lane swizzle returns complex handle.
  const sw = handles.get(Number(vec.vecUnary(texts.intern("swizzle:y"), vH, 0n, 0n, 0xff)));
  assert.deepEqual(sw, { kind: "complex", re: 3.5, im: 4.0, isF32: false });

  // `sum` and `mean` on complex vector return complex handles.
  const sumC = handles.get(Number(vec.vecUnary(texts.intern("sum"), vH, 0n, 0n, 0xff)));
  assert.deepEqual(sumC, { kind: "complex", re: 5.0, im: 2.0, isF32: false });
  const meanC = handles.get(Number(vec.vecUnary(texts.intern("mean"), vH, 0n, 0n, 0xff)));
  assert.deepEqual(meanC, { kind: "complex", re: 2.5, im: 1.0, isF32: false });

  // `neg` and `conj` unary ops on complex vector.
  const negV = handles.get(Number(vec.vecUnary(texts.intern("neg"), vH, 0n, 0n, 0xff)));
  assert.deepEqual(negV.items, [{ re: -1.5, im: 2.0 }, { re: -3.5, im: -4.0 }]);
  const conjV = handles.get(Number(vec.vecUnary(texts.intern("conj"), vH, 0n, 0n, 0xff)));
  assert.deepEqual(conjV.items, [{ re: 1.5, im: 2.0 }, { re: 3.5, im: -4.0 }]);

  // `lane-eq` / `lane-ne` on complex vectors.
  const eqV = handles.get(Number(vec.vecBinop(texts.intern("lane-eq"), BigInt(vH), 0, BigInt(zH), 0, 0)));
  assert.deepEqual(eqV.items, [false, false]);
  const neV = handles.get(Number(vec.vecBinop(texts.intern("lane-ne"), BigInt(vH), 0, BigInt(vH), 0, 0)));
  assert.deepEqual(neV.items, [false, false]);

  // `vecSelect` with complex scalar handle (`kind === 5`).
  const maskH = handles.alloc({ kind: "vector", rows: 0, cols: 2, elem: "bool", items: [true, false] });
  const altC = handles.alloc({ kind: "complex", re: 9.0, im: -1.0, isF32: false });
  const selV = handles.get(vec.vecSelect(maskH, BigInt(vH), 0, BigInt(altC), 5));
  assert.deepEqual(selV.items, [{ re: 1.5, im: -2.0 }, { re: 9.0, im: -1.0 }]);

  // `cf32` endian bytes roundtrip (`to-bytes-le` / `from-list` with `:le`).
  const cf32a = handles.alloc({ kind: "complex", re: 2.5, im: -0.5, isF32: true });
  const cf32List = handles.alloc({ kind: "array", elemKind: 3, items: [BigInt(cf32a)] });
  const cf32V = vec.vecFromList(cf32List, texts.intern("cf32"), 0, 1);
  const bytesH = Number(vec.vecUnary(texts.intern("to-bytes-le"), cf32V, 0n, 0n, 0xff));
  assert.equal(handles.get(bytesH).items.length, 8);
  const rtH = vec.vecFromList(bytesH, texts.intern("cf32:le"), 0, 1);
  assert.deepEqual(handles.get(rtH).items, [{ re: 2.5, im: -0.5 }]);

  // `cf64` endian bytes roundtrip (both LE and BE, requires 16-byte `endianBuf`).
  const cf64BytesLe = Number(vec.vecUnary(texts.intern("to-bytes-le"), vH, 0n, 0n, 0xff));
  assert.equal(handles.get(cf64BytesLe).items.length, 32);
  const cf64RtLe = vec.vecFromList(cf64BytesLe, texts.intern("cf64:le"), 0, 2);
  assert.deepEqual(handles.get(cf64RtLe).items, [{ re: 1.5, im: -2.0 }, { re: 3.5, im: 4.0 }]);

  const cf64BytesBe = Number(vec.vecUnary(texts.intern("to-bytes-be"), vH, 0n, 0n, 0xff));
  assert.equal(handles.get(cf64BytesBe).items.length, 32);
  const cf64RtBe = vec.vecFromList(cf64BytesBe, texts.intern("cf64:be"), 0, 2);
  assert.deepEqual(handles.get(cf64RtBe).items, [{ re: 1.5, im: -2.0 }, { re: 3.5, im: 4.0 }]);

  // `vecBinop` preserves caller-specified `outElem` (exact scalar range rule).
  const u8List = handles.alloc({ kind: "array", elemKind: 1, items: [200n, 10n] });
  const u8V = vec.vecFromList(u8List, texts.intern("u8"), 0, 2);
  const u16V = handles.get(Number(vec.vecBinop(texts.intern("add"), BigInt(u8V), 0, 100n, 1, texts.intern("u16"))));
  assert.equal(u16V.elem, "u16");
  assert.deepEqual(u16V.items, [300n, 110n]);

  passed += 1;
}

// 2. End-to-end exact stdout corpus cases fixed in Wave 11 PR 2.
const PASS_CASES = [
  "corpus/reference/conversio/u64-parse/u64-parse.fab",
  "corpus/reference/conversio/conversion/text-numeric-parse.fab",
  "corpus/behavior/register-lane/runner-keeps-in-range-register-lanes-exact-in-every-form/main.fab",
];
for (const rel of PASS_CASES) {
  const { text, status, stdout, stderr } = runCorpusCase(rel);
  assert.equal(status, 0, `${rel} exited ${status}:\n${stderr}`);
  const exp = expectedStdout(text);
  assert.equal(stdout, exp, `${rel} stdout mismatch`);
  passed += 1;
}

// 3. Parity guards: complex vector norm/normalize keep clif-jit's E0002 error.
const TRAP_CASES = [
  ["corpus/behavior/complex/reject-vector-norm-clif/main.fab", /E0002.*unary operation Sqrt on Complex/],
  ["corpus/behavior/complex/reject-vector-normalize-clif/main.fab", /E0002.*unary operation Sqrt on Complex/],
];
for (const [rel, re] of TRAP_CASES) {
  const { status, stderr } = runCorpusCase(rel);
  assert.notEqual(status, 0, `${rel} unexpectedly succeeded`);
  assert.match(stderr, re, `${rel} stderr mismatch:\n${stderr}`);
  passed += 1;
}

console.log(`wave11_lists_and_burndown_test: ${passed} checks passed`);
