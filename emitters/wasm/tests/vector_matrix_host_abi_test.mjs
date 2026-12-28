// Compile each element type separately so either incorrect descriptor is detected.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { instantiateFaber } from "../runtime/core.mjs";

const faber = process.env.FABER || "faber";
const plugin = process.env.FABER_EMIT_WASM_BIN || "faber-emit-wasm";
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "faber-shaped-abi-"));
try {
  for (const [kind, type, value] of [
    ["vector", "vector<f32, [2]>", "[1.0, 2.0]"],
    ["matrix", "matrix<f32, [1, 2]>", "[[1.0, 2.0]]"],
  ]) {
    const file = path.join(tmp, `${kind}.fab`);
    fs.writeFileSync(file, `+++ toml
locale = "en"

+++ faber
@ public
fn send() → void {
    let ${type} v ← ${value} ↦ ${type}
    let list<${type}> values ← [v]
    return call 'runtime:observe' (values) ↦ void
}
`);
    const hir = spawnSync(faber, ["emit", "--target", "hir", file]);
    assert.equal(hir.status, 0, `HIR: ${hir.error || hir.stderr}`);
    const wasm = spawnSync(plugin, ["emit", "-"], { input: hir.stdout });
    assert.equal(wasm.status, 0, `wasm: ${wasm.error || wasm.stderr}`);
    assert.ok(wasm.stdout.includes(Buffer.from('{"k":"list","hc":3,"ek":{"k":"any"}}')), `${kind} list must describe i32 handles`);
    let seen = false;
    const inst = instantiateFaber(wasm.stdout, { routes: {
      "runtime:observe": (values) => {
        seen = true;
        assert.equal(values.length, 1);
        assert.equal(values[0].kind, kind);
        assert.deepEqual(Array.from(values[0].items), [1, 2]);
      },
    } });
    inst.exports.send();
    assert.ok(seen, `${kind} crossed the host ABI`);
  }
  console.log("[PASS] vector/matrix host ABI");
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
