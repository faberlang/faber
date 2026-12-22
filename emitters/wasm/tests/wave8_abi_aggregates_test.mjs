#!/usr/bin/env node
// Standalone end-to-end tests for Wave 8 PR 3:
//   1. `emit_state.host_kind_code("d64") === 3` used directly by `emit_aggregates`
//      for `option<d64>` and optional `d64` struct fields.
//   2. `emit_json.val_test_desc` union and option expansion (`string|int`, `int|none`)
//      matching `corpus/behavior/valor-conversio/valor-tags-test-the-boxed-carrier`.
//   3. `emit_operators` bit-width masking & non-power-of-two `rotl`/`rotr` (`rem_u`)
//      for `bits[13]` and `bits[8]`.
//   4. Nested genus schema registration and round-trip through `value`.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(__dirname, "..");
const HOST_MJS = path.join(WASM_DIR, "runtime", "host.mjs");
const BROWSER_MJS = path.join(WASM_DIR, "runtime", "browser.mjs");
const FABER = process.env.FABER_BIN || process.env.FABER || "faber";
const PLUGIN =
  process.env.FABER_EMIT_WASM ||
  process.env.FABER_EMIT_WASM_BIN ||
  path.join(WASM_DIR, "target", "faber", "clif", "faber-emit-wasm");

function runOnHost(hostMjs, wasmPath) {
  const hostUrl = `file://${hostMjs}`;
  const script = `
import fs from "node:fs";
import { instantiateFaber } from ${JSON.stringify(hostUrl)};
const bytes = fs.readFileSync(${JSON.stringify(wasmPath)});
const lines = [];
const { exports } = instantiateFaber(bytes, { onDiagnostic: (l) => lines.push(l) });
(exports.incipit ?? exports.main)();
process.stdout.write(lines.join("\\n") + (lines.length ? "\\n" : ""));
`;
  const r = spawnSync(process.execPath, ["--input-type=module", "-e", script], {
    encoding: "utf8",
    timeout: 5000,
  });
  assert.equal(r.status, 0, `node failed (${path.basename(hostMjs)}):\n${r.stderr}\n${r.stdout}`);
  return r.stdout;
}

function compileAndRunBothHosts(label, source, expectedStdout) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-wave8-pr3-"));
  try {
    const fabPath = path.join(dir, `${label}.fab`);
    const wasmPath = path.join(dir, `${label}.wasm`);
    fs.writeFileSync(fabPath, source, "utf8");

    const hir = spawnSync(FABER, ["emit", "--target", "hir", fabPath], {
      encoding: "buffer",
      maxBuffer: 64 * 1024 * 1024,
    });
    assert.equal(hir.status, 0, `${label}: faber emit hir failed:\n${hir.stderr.toString()}`);

    const emit = spawnSync(PLUGIN, ["emit", "-"], {
      input: hir.stdout,
      encoding: "buffer",
      maxBuffer: 64 * 1024 * 1024,
    });
    assert.equal(emit.status, 0, `${label}: faber-emit-wasm emit failed:\n${emit.stderr.toString()}`);
    fs.writeFileSync(wasmPath, emit.stdout);

    const outHost = runOnHost(HOST_MJS, wasmPath);
    const outBrowser = runOnHost(BROWSER_MJS, wasmPath);
    assert.equal(outHost, expectedStdout, `${label} (host.mjs) mismatch`);
    assert.equal(outBrowser, expectedStdout, `${label} (browser.mjs) mismatch`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function testD64OptionalFieldAndOptionHandle() {
  compileAndRunBothHosts(
    "d64_optional_field",
    `+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Price {
    mut d64 amount optional
    let string label
}

main {
    let Price p1 ← Price { label = "unset" }
    let d64 v ← 12.50
    let Price p2 ← Price { amount = v, label = "set" }
    let d64 ∪ none opt ← v
    console.out ⇇ "§\\n"(p1.amount ⊨ none)
    console.out ⇇ "§\\n"(p2.amount ⊨ none)
    console.out ⇇ "§\\n"(opt ⊨ none)
    let d64 back ← p2.amount coalesce 0.0
    console.out ⇇ "§\\n"(back)
    console.out ⇇ "§\\n"(opt coalesce 0.0)
}
`,
    "true\nfalse\nfalse\n12.5\n12.5\n",
  );
}

function testValorUnionTagTests() {
  compileAndRunBothHosts(
    "valor_union_tags",
    `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let value text ← "x"
    console.out ⇇ "§\\n"(text ⊨ string)
    console.out ⇇ "§\\n"(text ⊨ signed)
    console.out ⇇ "§\\n"(text ⊨ float)
    console.out ⇇ "§\\n"(text ⊨ list<signed>)
    let value flag ← true
    console.out ⇇ "§\\n"(flag)
    console.out ⇇ "§\\n"(flag ⊨ bool)
    console.out ⇇ "§\\n"(flag ⊭ bool)
    let float ratio ← 7.0
    let value fv ← ratio ↦ value
    console.out ⇇ "§\\n"(fv)
    console.out ⇇ "§\\n"(fv ⊨ float)
    let value n ← 5
    console.out ⇇ "§\\n"(n ⊨ signed)
    console.out ⇇ "§\\n"(n ⊨ float)
    console.out ⇇ "§\\n"(n ⊨ string ∪ signed)
    console.out ⇇ "§\\n"(text ⊨ string ∪ signed)
    console.out ⇇ "§\\n"(flag ⊨ string ∪ signed)
    console.out ⇇ "§\\n"(flag ⊭ string ∪ signed)
    console.out ⇇ "§\\n"(n ⊨ signed ∪ none)
}
`,
    "true\nfalse\nfalse\nfalse\ntrue\ntrue\nfalse\n7.0\ntrue\ntrue\nfalse\ntrue\ntrue\nfalse\ntrue\ntrue\n",
  );
}

function testNonPowerOfTwoWordRotate() {
  compileAndRunBothHosts(
    "bits13_rotate",
    `+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    let bits[13] one_b13 ← (1 ↦ unsigned[13]) ↦ bits[13]
    let bits[13] r_left ← one_b13.rotl(17)
    let bits[13] r_right ← one_b13.rotr(14)
    let bits[13] r_rev ← one_b13.reverse()
    let bits[1] one_b1 ← (1 ↦ unsigned[1]) ↦ bits[1]
    let bits[1] r_one ← one_b1.rotl(37)
    console.out ⇇ "§\\n"(r_left ↦ unsigned[13])
    console.out ⇇ "§\\n"(r_right ↦ unsigned[13])
    console.out ⇇ "§\\n"(r_rev ↦ unsigned[13])
    console.out ⇇ "§\\n"(r_one ↦ unsigned[1])
}
`,
    "16\n4096\n4096\n1\n",
  );
}

function testGenusSchemaRoundTrip() {
  compileAndRunBothHosts(
    "genus_schema_roundtrip",
    `+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Point {
    mut signed x
    mut signed y
}

class Other {
    mut signed id
}

main {
    let Point p ← Point { x = 3, y = 4 }
    let value pv ← p ↦ value
    console.out ⇇ "§\\n"(pv)
    console.out ⇇ "§\\n"(pv ⊨ Point)
    console.out ⇇ "§\\n"(pv ⊨ Other)
    let Point back ← pv ↦ Point
    console.out ⇇ "§\\n"(back.x)
    console.out ⇇ "§\\n"(back.y)
}
`,
    '{"x": 3, "y": 4}\ntrue\nfalse\n3\n4\n',
  );
}

testD64OptionalFieldAndOptionHandle();
testValorUnionTagTests();
testNonPowerOfTwoWordRotate();
testGenusSchemaRoundTrip();
console.log("[PASS] wave8 ABI/aggregates/json/operators tests (4 cases × 2 hosts)");
