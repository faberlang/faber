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
  const outMatch = txt.match(/^\+\+\+ text stdout\n([\s\S]*?)(?=^\+\+\+ |(?![\s\S]))/m);
  const expectedOut = outMatch ? outMatch[1].replace(/\n+$/, "\n") : null;
  const tomlMatch = txt.match(/^\+\+\+ toml\n([\s\S]*?)(?=^\+\+\+ |(?![\s\S]))/m);
  const toml = tomlMatch ? tomlMatch[1] : "";
  const expectExitMatch = toml.match(/^exit\s*=\s*(\d+)/m);
  const expectExit = expectExitMatch ? Number(expectExitMatch[1]) : null;
  const expectNonzero = /exit_nonzero\s*=\s*true/.test(toml);
  const expectStderrMatch = toml.match(/^stderr_contains\s*=\s*"([^"]*)"/m);
  const expectStderr = expectStderrMatch ? expectStderrMatch[1] : null;
  return { full, expectedOut, expectExit, expectNonzero, expectStderr };
}

export function checkCase(tmpDir, relPath) {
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

