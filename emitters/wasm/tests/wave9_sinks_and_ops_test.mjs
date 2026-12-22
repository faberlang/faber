#!/usr/bin/env node
// Standalone tests for Wave 9 PR 3 in `faber-emit-wasm`:
//   1. Negative rotate counts trap cleanly for narrow (`bits[13]`) and 64-bit
//      (`bits[64]`, `u64`) words in both `rotl` and `rotr`, while non-negative
//      and wrapped counts continue to match exact bit rotations.
//   2. `modular-word` remainder-by-zero traps with `ERR034`.
//   3. Non-console `sink-into` targets and in-place exact/modular integer
//      methods (`sinistra`, `divida`, `modula`) fail closed with `not_yet`
//      refusals rather than silently miscompiling (pending Wave 10 `emit.fab` hooks).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WASM_DIR, "../..");
const HOST_MJS = path.join(WASM_DIR, "runtime", "host.mjs");
const FABER = process.env.FABER_BIN || process.env.FABER || "faber";
const PLUGIN =
  process.env.FABER_EMIT_WASM_BIN ||
  process.env.FABER_EMIT_WASM ||
  path.join(WASM_DIR, "target", "faber", "clif", "faber-emit-wasm");

function emitWasm(source) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave9-pr3-"));
  try {
    const fabPath = path.join(dir, "main.fab");
    fs.writeFileSync(fabPath, source, "utf8");
    const hir = spawnSync(FABER, ["emit", "--target", "hir", fabPath], {
      encoding: "buffer",
      maxBuffer: 64 * 1024 * 1024,
    });
    assert.equal(hir.status, 0, `faber emit hir failed:\n${hir.stderr.toString()}`);
    const em = spawnSync(PLUGIN, ["emit", "-"], {
      input: hir.stdout,
      encoding: "buffer",
      maxBuffer: 64 * 1024 * 1024,
    });
    return { em, dir };
  } catch (err) {
    fs.rmSync(dir, { recursive: true, force: true });
    throw err;
  }
}

function runSource(source) {
  const { em, dir } = emitWasm(source);
  try {
    assert.equal(em.status, 0, `faber-emit-wasm emit failed:\n${em.stderr.toString()}`);
    const wasmPath = path.join(dir, "main.wasm");
    fs.writeFileSync(wasmPath, em.stdout);
    return spawnSync(process.execPath, [HOST_MJS, wasmPath], {
      encoding: "utf8",
      timeout: 5000,
    });
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function runCorpusEmit(relPath) {
  const abs = path.join(REPO_ROOT, relPath);
  const hir = spawnSync(FABER, ["emit", "--target", "hir", abs], {
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
  assert.equal(hir.status, 0, `hir failed for ${relPath}:\n${hir.stderr.toString()}`);
  return spawnSync(PLUGIN, ["emit", "-"], {
    input: hir.stdout,
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
  });
}

function testWordRotateNegativeCountTraps() {
  const cases = [
    [
      "bits13_rotl_neg",
      `let bits[13] b ← (1 ↦ unsigned[13]) ↦ bits[13]
    let signed neg ← -1
    console.out ⇇ "§\\n"(b.rotl(neg) ↦ unsigned[13])`,
    ],
    [
      "bits13_rotr_neg",
      `let bits[13] b ← (1 ↦ unsigned[13]) ↦ bits[13]
    let signed neg ← -3
    console.out ⇇ "§\\n"(b.rotr(neg) ↦ unsigned[13])`,
    ],
    [
      "bits64_rotl_neg",
      `let bits[64] b ← (1 ↦ u64) ↦ bits[64]
    let signed neg ← -1
    console.out ⇇ "§\\n"(b.rotl(neg) ↦ u64)`,
    ],
    [
      "bits64_rotr_neg",
      `let bits[64] b ← (1 ↦ u64) ↦ bits[64]
    let signed neg ← -5
    console.out ⇇ "§\\n"(b.rotr(neg) ↦ u64)`,
    ],
  ];

  for (const [label, body] of cases) {
    const res = runSource(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    ${body}
}
`);
    assert.notEqual(res.status, 0, `${label} should trap on negative rotate count`);
  }

  // Non-negative and wrapped rotate counts must remain exact.
  const ok = runSource(`+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let bits[13] b13 ← (1 ↦ unsigned[13]) ↦ bits[13]
    let bits[64] b64 ← (1 ↦ u64) ↦ bits[64]
    console.out ⇇ "§ § § §\\n"(
        b13.rotl(0) ↦ unsigned[13],
        b13.rotl(17) ↦ unsigned[13],
        b13.rotr(14) ↦ unsigned[13],
        b64.rotr(1) ↦ u64
    )
}
`);
  assert.equal(ok.status, 0, `stderr=${ok.stderr}`);
  assert.equal(ok.stdout, "1 16 4096 9223372036854775808\n");
}

function testModularRemainderByZero() {
  const em = runCorpusEmit(
    "corpus/behavior/modular-word/mir-modular-word-runner-rejects-remainder-by-zero/main.fab",
  );
  assert.equal(em.status, 0, `emit failed:\n${em.stderr.toString()}`);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave9-modrem-"));
  try {
    const wasmPath = path.join(dir, "main.wasm");
    fs.writeFileSync(wasmPath, em.stdout);
    const res = spawnSync(process.execPath, [HOST_MJS, wasmPath], {
      encoding: "utf8",
      timeout: 5000,
    });
    assert.equal(res.status, 70, `expected exit 70, got ${res.status}`);
    assert.ok(
      res.stderr.includes("modular division failed"),
      `unexpected stderr: ${res.stderr}`,
    );
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function testFailClosedRefusals() {
  const refused = [
    [
      "corpus/behavior/sink-into/direct-byte-sink-encodes-into-a-nonempty-list/main.fab",
      "wasm_unsupported_sink_not_yet",
    ],
    [
      "corpus/behavior/sink-into/sink-into-a-list-appends-and-keeps-duplicates/main.fab",
      "wasm_unsupported_sink_not_yet",
    ],
    [
      "corpus/behavior/sink-into/sink-into-a-set-is-a-no-op-when-present/main.fab",
      "wasm_unsupported_sink_not_yet",
    ],
    [
      "corpus/behavior/exact-integer/an-in-place-twin-traps-at-the-place-store-3/main.fab",
      "wasm_unsupported_method_not_yet",
    ],
    [
      "corpus/behavior/modular-word/div-and-mod-methods-wrap-min-by-neg-one/main.fab",
      "wasm_unsupported_method_not_yet",
    ],
  ];

  for (const [relPath, expectedIssue] of refused) {
    const em = runCorpusEmit(relPath);
    assert.equal(em.status, 2, `expected refusal exit 2 for ${relPath}, got ${em.status}`);
    const lastLine = em.stderr.toString().trim().split("\n").pop();
    const refusal = JSON.parse(lastLine);
    assert.equal(refusal.kind, "refusal", relPath);
    assert.equal(refusal.category, "not_yet", relPath);
    assert.equal(refusal.issue, expectedIssue, `${relPath}: ${JSON.stringify(refusal)}`);
  }
}

testWordRotateNegativeCountTraps();
testModularRemainderByZero();
testFailClosedRefusals();
console.log("[PASS] wave9_sinks_and_ops tests (negative rotate traps, modular rem zero, fail-closed refusals)");
