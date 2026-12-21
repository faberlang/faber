import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "../../..");
const faberBin = process.env.FABER_BIN || process.env.FABER || "faber";
const emitterBin = process.env.FABER_EMIT_WASM_BIN || process.env.FABER_EMIT_WASM || "";
const hostMjs = path.resolve(here, "../runtime/host.mjs");

function buildAndRun(fabPath, tmpDir, label) {
  const stem = path.basename(fabPath, ".fab");
  const outDir = path.join(tmpDir, label.replace(/[^a-zA-Z0-9_-]/g, "_"));
  fs.mkdirSync(outDir, { recursive: true });
  const env = { ...process.env };
  if (emitterBin) {
    env.PATH = `${path.dirname(emitterBin)}:${env.PATH || ""}`;
  }
  const b = spawnSync(faberBin, ["build", "-t", "wasm", "-o", outDir, fabPath], {
    env,
    encoding: "utf8",
    timeout: 60000,
  });
  assert.equal(b.status, 0, `${label}: build failed:\n${b.stderr}\n${b.stdout}`);
  const wasmPath = path.join(outDir, `${stem}.wasm`);
  const actualWasm = fs.existsSync(wasmPath)
    ? wasmPath
    : path.join(outDir, fs.readdirSync(outDir).find((f) => f.endsWith(".wasm")));
  const r = spawnSync("node", [hostMjs, actualWasm], {
    env,
    encoding: "utf8",
    timeout: 30000,
  });
  return r;
}

function parseFixture(relPath) {
  const full = path.join(repoRoot, relPath);
  const txt = fs.readFileSync(full, "utf8");
  const outMatch = txt.match(/^\+\+\+ text stdout\n([\s\S]*?)(?=^\+\+\+ |\Z)/m);
  const expectedOut = outMatch ? outMatch[1].replace(/\n+$/, "\n") : null;
  const tomlMatch = txt.match(/^\+\+\+ toml\n([\s\S]*?)(?=^\+\+\+ |\Z)/m);
  const toml = tomlMatch ? tomlMatch[1] : "";
  const expectExitMatch = toml.match(/^exit\s*=\s*(\d+)/m);
  const expectExit = expectExitMatch ? Number(expectExitMatch[1]) : null;
  const expectNonzero = /exit_nonzero\s*=\s*true/.test(toml);
  const expectStderrMatch = toml.match(/^stderr_contains\s*=\s*"([^"]*)"/m);
  const expectStderr = expectStderrMatch ? expectStderrMatch[1] : null;
  return { full, expectedOut, expectExit, expectNonzero, expectStderr };
}

function checkCase(tmpDir, relPath) {
  const f = parseFixture(relPath);
  const r = buildAndRun(f.full, tmpDir, relPath);
  if (f.expectExit !== null) {
    assert.equal(r.status, f.expectExit, `${relPath}: expected exit ${f.expectExit}, got ${r.status}\nstderr=${r.stderr}`);
    if (f.expectStderr) {
      assert.ok(r.stderr.includes(f.expectStderr), `${relPath}: stderr missing ${JSON.stringify(f.expectStderr)}\nstderr=${r.stderr}`);
    }
    return;
  }
  if (f.expectNonzero) {
    assert.notEqual(r.status, 0, `${relPath}: expected nonzero exit\nstdout=${r.stdout}`);
    if (f.expectStderr) {
      assert.ok(r.stderr.includes(f.expectStderr), `${relPath}: stderr missing ${JSON.stringify(f.expectStderr)}\nstderr=${r.stderr}`);
    }
    return;
  }
  assert.equal(r.status, 0, `${relPath}: runtime failed (${r.status})\nstderr=${r.stderr}`);
  if (f.expectedOut !== null) {
    assert.equal(r.stdout.replace(/\n+$/, "\n"), f.expectedOut, `${relPath}: stdout mismatch`);
  }
}

const cases = [
  // Wave 10 regressions & quick handoffs
  "corpus/reference/conformance/word-boundary/word-boundary.fab",
  "corpus/reference/keyword/genus/print.fab",
  "corpus/behavior/inf/a-runaway-power-ends-in-inf-size-exhausted/main.fab",
  "corpus/behavior/exit-status/a-failed-text-to-bool-conversion-exits-sixty-five/main.fab",
  // CPU N-D tensor reference suite
  "corpus/reference/method/tensor/activations.fab",
  "corpus/reference/method/tensor/arithmetic-elementwise.fab",
  "corpus/reference/method/tensor/arithmetic-matmul.fab",
  "corpus/reference/method/tensor/arithmetic-reduction.fab",
  "corpus/reference/method/tensor/axis-builtins.fab",
  "corpus/reference/method/tensor/axis-builtins-la.fab",
  "corpus/reference/method/tensor/axis-builtins-rank-n.fab",
  "corpus/reference/method/tensor/axis-int-mean.fab",
  "corpus/reference/method/tensor/elementary-elementwise.fab",
  "corpus/reference/method/tensor/fill-bound-source-immutable.fab",
  "corpus/reference/method/tensor/formata.fab",
  "corpus/reference/method/tensor/hypot-elementwise.fab",
  "corpus/reference/method/tensor/math-functions.fab",
  "corpus/reference/method/tensor/normalization-and-rope.fab",
  "corpus/reference/method/tensor/store-exact-intermediate.fab",
  "corpus/reference/method/tensor/swiglu-fork-join-observed.fab",
  "corpus/reference/method/tensor/swiglu-fork-join-unobserved.fab",
  // CPU N-D tensor behavior suite
  "corpus/behavior/tensor/a-mut-tensor-parameter-rebind-reaches-the-caller/main.fab",
  "corpus/behavior/tensor/tensor-permute-kernel-runner/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-arithmetic-elementwise-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-arithmetic-matmul-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-arithmetic-reduction-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-decl-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-indexed-access/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-math-functions-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-runtime-abi-success-path/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-shape-fixture/main.fab",
  "corpus/behavior/tensor/runner-runs-tensor-textus-fixture/main.fab",
  "corpus/behavior/tensor/runner-rejects-shaped-lista-tensor-count-mismatch/main.fab",
  "corpus/behavior/tensor/runner-reports-tensor-negative-index/main.fab",
  "corpus/behavior/tensor/runner-reports-tensor-ponde-out-of-bounds/main.fab",
  "corpus/behavior/tensor/runner-traps-on-computed-out-of-range-tensor-bracket-read/main.fab",
  "corpus/behavior/tensor/tensor-store-overflow-text-lower/main.fab",
  "corpus/behavior/tensor/tensor-store-overflow-text-upper/main.fab",
  "corpus/behavior/tensor/widened-sum-store-traps/main.fab",
];

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-tensor-"));
try {
  for (const rel of cases) {
    checkCase(tmpDir, rel);
  }
  console.log(`[PASS] tensor_support_test.mjs: ${cases.length}/${cases.length} passed`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
