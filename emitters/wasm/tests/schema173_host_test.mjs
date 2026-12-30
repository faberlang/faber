#!/usr/bin/env node
// Bounded JS host execution test for schema-173 WASM emission (#4180).
//
// Exercises the selected WASM compiler/provider on:
//   1. A shaped single-file input (vector<f32, [3]> dot product + untargeted jumps)
//   2. A two-module package (src/helper.fab + src/main.fab)
//   3. The #1320 u128 wide-value handle control (2^127 high-bit methods + handle decode)
//   4. Mismatched-header negative controls (legacy schema 169 and wrong shape hash)
//
// Provider selection (never silently falls back on a missing/incompatible provider):
//   - FABER_EMIT_WASM_BIN / FABER_EMIT_WASM / WASM_PLUGIN (or FABER_WASM_PROVIDER=plugin):
//       External plugin executable (`<plugin> capabilities`, `<plugin> emit <path>`).
//   - FABER_WASM_PROVIDER=in-process:
//       In-process `wasm` target of FABER (`<faber> emit --target wasm <path>`).
//   - FABER_WASM_PROVIDER=source:
//       In-tree `emitters/wasm/src/main.fab` run via `<faber> run --library-home <dir>`.
//   - FABER_WASM_PROVIDER=auto (default):
//       Explicit plugin env var -> plugin; else if `wasm` is in `faber targets --json`'s
//       `in_process_emitters` -> in-process; otherwise exits non-zero as unavailable.
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { instantiateFaber } from "../runtime/core.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WASM_DIR = path.resolve(HERE, "..");
const REPO_ROOT = path.resolve(WASM_DIR, "../..");
const MAIN_FAB = path.join(WASM_DIR, "src", "main.fab");
const FABER = process.env.FABER_BIN || process.env.FABER || "faber";
const EXPLICIT_PLUGIN =
  process.env.FABER_EMIT_WASM_BIN ||
  process.env.FABER_EMIT_WASM ||
  process.env.WASM_PLUGIN ||
  "";
const REQUESTED_PROVIDER = (process.env.FABER_WASM_PROVIDER || "auto").trim().toLowerCase();
const LIBRARY_HOME = process.env.FABER_LIBRARY_HOME || path.join(REPO_ROOT, "native");

const WASM_MAGIC = Buffer.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
const EXPECTED_U128_HI = 170141183460469231731687303715884105728n; // 2^127
const EXPECTED_U128_HALF = 85070591730234615865843651857942052864n; // 2^126

const SHAPED_SINGLE_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

@ public
fn add(signed a, signed b) → signed {
    return a + b
}

@ public
fn sum_with_jumps(signed limit) → signed {
    mut signed total ← 0
    mut signed i ← 0

    for ∞ while i ≺ limit {
        i ← i + 1

        if i ≡ 2 then continue

        if i ≡ 5 then break

        total ← total + i
    }

    return total
}

@ public
fn dot3(f32 ax, f32 ay, f32 az, f32 bx, f32 by, f32 bz) → float {
    let vector<f32, [3]> a ← [ax, ay, az] ↦ vector<f32, [3]>
    let vector<f32, [3]> b ← [bx, by, bz] ↦ vector<f32, [3]>
    return a.dot(b) ↦ float
}

main {
    console.write_line("§"(add(20, 22)))
    console.write_line("§"(sum_with_jumps(8)))
    console.write_line("§"(sum_with_jumps(3)))
    console.write_line("§"(dot3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)))
}
`;

const PKG_TOML = `[package]
name = "schema173_pkg"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
`;

const PKG_HELPER_SOURCE = `+++ toml
locale = "en"

+++ faber
@ public
const signed OFFSET = 10

@ public
fn double_plus(signed x) → signed {
    return x * 2 + OFFSET
}
`;

const PKG_MAIN_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "./helper" let mh

@ public
fn answer(signed x) → signed {
    return mh.double_plus(x) + mh.OFFSET
}

main {
    console.write_line("§"(answer(11)))
}
`;

// #1320 u128 wide-value handle control (2^127 high-bit arithmetic and methods).
const U128_CONTROL_SOURCE = `+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

@ publica
functio wide_hi() → u128 {
    sit u128 hi ← 170141183460469231731687303715884105728
    redde hi
}

@ publica
functio wide_shifted() → u128 {
    sit u128 hi ← 170141183460469231731687303715884105728
    redde hi.dextrata(1) ⊥ 0
}

@ publica
functio wide_mod3() → u128 {
    sit u128 hi ← 170141183460469231731687303715884105728
    redde hi.modulata(3) ⊥ 0
}

@ publica
functio wide_pow126() → u128 {
    sit u128 two ← 2
    redde two.power(126) ⊥ 0
}

incipit {
    sit u128 hi ← wide_hi()
    sit u128 z ← 0
    console.out ⇇ "§\\n"(hi.dextrata(1) ⊥ 0)
    console.out ⇇ "§\\n"(hi.divisa(2) ⊥ 0)
    console.out ⇇ "§\\n"(hi.modulata(3) ⊥ 0)
    console.out ⇇ "§\\n"(hi.sign())
    console.out ⇇ "§\\n"(z.sign())
    console.out ⇇ "§\\n"(wide_pow126())
}
`;

function failUnavailable(reason, identity = {}) {
  const payload = {
    status: "unavailable",
    target: "wasm",
    reason,
    identity,
  };
  process.stderr.write(`${JSON.stringify(payload)}\n`);
  process.exit(2);
}

function runCommandAsync(cmd, args, options = {}) {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      stdio: ["ignore", "pipe", "pipe"],
      env: options.env || process.env,
      cwd: options.cwd,
    });
    const outChunks = [];
    const errChunks = [];
    let settled = false;
    const finish = (result) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      resolve(result);
    };
    const timer =
      options.timeout && options.timeout > 0
        ? setTimeout(() => {
            child.kill("SIGKILL");
            finish({
              status: null,
              signal: "SIGKILL",
              error: new Error(`command timed out after ${options.timeout}ms: ${cmd} ${args.join(" ")}`),
              stdout: Buffer.concat(outChunks),
              stderr: Buffer.concat(errChunks),
            });
          }, options.timeout)
        : null;
    child.stdout.on("data", (chunk) => outChunks.push(chunk));
    child.stderr.on("data", (chunk) => errChunks.push(chunk));
    child.on("error", (error) => {
      finish({
        status: null,
        signal: null,
        error,
        stdout: Buffer.concat(outChunks),
        stderr: Buffer.concat(errChunks),
      });
    });
    child.on("close", (status, signal) => {
      finish({
        status,
        signal,
        error: null,
        stdout: Buffer.concat(outChunks),
        stderr: Buffer.concat(errChunks),
      });
    });
  });
}

async function runWithConcurrency(items, limit, fn) {
  const results = new Array(items.length);
  let nextIdx = 0;
  const workerCount = Math.max(1, Math.min(limit, items.length));
  const workers = Array.from({ length: workerCount }, async () => {
    while (nextIdx < items.length) {
      const idx = nextIdx++;
      results[idx] = await fn(items[idx], idx);
    }
  });
  await Promise.all(workers);
  return results;
}

function getGitRevision() {
  const r = spawnSync("git", ["rev-parse", "--short", "HEAD"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  return r.status === 0 ? r.stdout.trim() : "unknown";
}

function probeHostCompiler() {
  const ver = spawnSync(FABER, ["--version"], { encoding: "utf8", timeout: 15000 });
  if (ver.error || ver.status !== 0) {
    failUnavailable(
      `host compiler unavailable: ${FABER} --version failed (${ver.error?.message || ver.stderr.trim() || `exit ${ver.status}`})`,
      { faber_bin: FABER },
    );
  }
  const targets = spawnSync(FABER, ["targets", "--json"], { encoding: "utf8", timeout: 15000 });
  if (targets.error || targets.status !== 0) {
    failUnavailable(
      `host compiler targets probe failed: ${targets.error?.message || targets.stderr.trim() || `exit ${targets.status}`}`,
      { faber_bin: FABER, faber_version: ver.stdout.trim() },
    );
  }
  let parsed;
  try {
    parsed = JSON.parse(targets.stdout);
  } catch (err) {
    failUnavailable(`failed to parse \`faber targets --json\`: ${err.message}`, {
      faber_bin: FABER,
      faber_version: ver.stdout.trim(),
    });
  }
  const hostHirSchema = parsed?.schema_versions?.hir;
  if (typeof hostHirSchema !== "number") {
    failUnavailable("`faber targets --json` missing numeric schema_versions.hir", {
      faber_bin: FABER,
      faber_version: ver.stdout.trim(),
    });
  }
  const inProcessEmitters = Array.isArray(parsed?.in_process_emitters) ? parsed.in_process_emitters : [];
  return {
    faber_bin: FABER,
    faber_version: (parsed.faber_version || ver.stdout.trim()).trim(),
    host_hir_schema: hostHirSchema,
    in_process_wasm: inProcessEmitters.includes("wasm"),
    repo_rev: getGitRevision(),
  };
}

function resolveProvider(hostIdentity) {
  let mode = REQUESTED_PROVIDER;
  if (mode === "auto") {
    if (EXPLICIT_PLUGIN) mode = "plugin";
    else if (hostIdentity.in_process_wasm) mode = "in-process";
    else failUnavailable("no wasm provider available (no explicit plugin env var and no in-process `wasm` emitter)", hostIdentity);
  }
  if (!["plugin", "in-process", "source"].includes(mode)) {
    failUnavailable(`unknown FABER_WASM_PROVIDER: ${JSON.stringify(mode)}`, hostIdentity);
  }
  if (mode === "plugin") {
    if (!EXPLICIT_PLUGIN) {
      failUnavailable("FABER_WASM_PROVIDER=plugin requires FABER_EMIT_WASM_BIN (or FABER_EMIT_WASM / WASM_PLUGIN)", hostIdentity);
    }
    if (EXPLICIT_PLUGIN.includes(path.sep) && !fs.existsSync(EXPLICIT_PLUGIN)) {
      failUnavailable(`plugin binary not found: ${EXPLICIT_PLUGIN}`, hostIdentity);
    }
    return { mode, cmd: EXPLICIT_PLUGIN, baseArgs: [] };
  }
  if (mode === "in-process") {
    if (!hostIdentity.in_process_wasm) {
      failUnavailable("in-process `wasm` emitter is not registered in selected host compiler", hostIdentity);
    }
    return { mode, cmd: FABER, baseArgs: [] };
  }
  if (!fs.existsSync(MAIN_FAB)) {
    failUnavailable(`source wasm emitter not found: ${MAIN_FAB}`, hostIdentity);
  }
  if (!fs.existsSync(LIBRARY_HOME)) {
    failUnavailable(`library home not found: ${LIBRARY_HOME}`, hostIdentity);
  }
  return {
    mode,
    cmd: FABER,
    baseArgs: ["run", "--library-home", LIBRARY_HOME, MAIN_FAB, "--"],
  };
}

function parseRefusalJson(stderrText) {
  const lines = stderrText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith("engine:"));
  for (let i = lines.length - 1; i >= 0; i--) {
    if (lines[i].startsWith("{")) {
      return JSON.parse(lines[i]);
    }
  }
  throw new Error(`expected structured JSON refusal on stderr, got:\n${stderrText}`);
}

function parseHeaderLine(hirText) {
  const m = hirText.match(/\(header\s+(\d+)\s+(\d+)\)/);
  assert.ok(m, "host-emitted HIR missing (header <schema> <shape>)");
  return { raw: m[0], schema: Number(m[1]), shape: m[2] };
}

function instantiateAndCapture(wasmBytes, label) {
  assert.ok(
    wasmBytes.length >= WASM_MAGIC.length && wasmBytes.subarray(0, 8).equals(WASM_MAGIC),
    `${label}: invalid WASM magic header`,
  );
  let stdout = "";
  let stderr = "";
  const inst = instantiateFaber(wasmBytes, {
    onStdout: (chunk) => {
      stdout += String(chunk);
    },
    onStderr: (chunk) => {
      stderr += String(chunk);
    },
    onDiagnostic: (chunk) => {
      stderr += `${String(chunk)}\n`;
    },
  });
  const exportsList = WebAssembly.Module.exports(inst.module).map((e) => `${e.kind}:${e.name}`);
  return {
    inst,
    exportsList,
    readStdout: () => stdout,
    readStderr: () => stderr,
  };
}

function decodeWideHandle(inst, bits, label) {
  assert.equal(typeof bits, "bigint", `${label}: expected bigint wide representation`);
  if ((bits & 1n) === 0n) {
    return { boxed: false, value: bits >> 1n };
  }
  const slot = Number(bits >> 1n);
  const entry = inst.handles.get(slot);
  const repr = () => JSON.stringify(entry, (_, v) => (typeof v === "bigint" ? `${v}n` : v));
  assert.ok(
    entry && (entry.kind === "wide" || entry.kind === "inf"),
    `${label}: handle slot ${slot} is not a wide handle: ${repr()}`,
  );
  assert.equal(typeof entry.value, "bigint", `${label}: wide handle value must be bigint`);
  return { boxed: true, kind: entry.kind, slot, value: entry.value };
}

function assertProviderEmitResult(res, label, identity) {
  const stderrText = res.stderr.toString("utf8");
  if (res.error) {
    failUnavailable(`${label}: failed to execute provider: ${res.error.message}`, identity);
  }
  if (res.status !== 0) {
    if (/E1933|plugin expects hir schema version|emitter unavailable|no in-process emitter/i.test(stderrText)) {
      const m = stderrText.match(/plugin_schema=(\d+)/);
      const nextIdentity = m ? { ...identity, provider_hir_schema: Number(m[1]) } : identity;
      failUnavailable(`${label}: provider incompatible or unavailable: ${stderrText.trim()}`, nextIdentity);
    }
    throw new Error(`${label}: provider emit failed (exit ${res.status}):\n${stderrText}`);
  }
  return res.stdout;
}

async function main() {
  const hostIdentity = probeHostCompiler();
  const provider = resolveProvider(hostIdentity);
  const identity = {
    ...hostIdentity,
    provider_mode: provider.mode,
    provider_cmd: provider.cmd,
  };

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-schema173-host-"));
  try {
    // Write source fixtures for all three positive cases.
    const shapedPath = path.join(tmpDir, "shaped.fab");
    fs.writeFileSync(shapedPath, SHAPED_SINGLE_SOURCE, "utf8");

    const pkgDir = path.join(tmpDir, "pkg");
    const pkgSrcDir = path.join(pkgDir, "src");
    fs.mkdirSync(pkgSrcDir, { recursive: true });
    fs.writeFileSync(path.join(pkgDir, "faber.toml"), PKG_TOML, "utf8");
    const helperPath = path.join(pkgSrcDir, "helper.fab");
    const pkgMainPath = path.join(pkgSrcDir, "main.fab");
    fs.writeFileSync(helperPath, PKG_HELPER_SOURCE, "utf8");
    fs.writeFileSync(pkgMainPath, PKG_MAIN_SOURCE, "utf8");

    const u128Path = path.join(tmpDir, "u128_control.fab");
    fs.writeFileSync(u128Path, U128_CONTROL_SOURCE, "utf8");

    // Emit host HIR for all fixtures in parallel (captures schema & shape hash,
    // prepares transport docs for plugin/source modes, and feeds header negatives).
    const hirFiles = [shapedPath, helperPath, pkgMainPath, u128Path];
    const hirResults = await runWithConcurrency(hirFiles, 4, (file) =>
      runCommandAsync(FABER, ["emit", "--target", "hir", file], { timeout: 30000 }),
    );
    const [shapedHirRes, helperHirRes, pkgMainHirRes, u128HirRes] = hirResults;
    for (const [label, r] of [
      ["shaped.hir", shapedHirRes],
      ["helper.hir", helperHirRes],
      ["pkg/main.hir", pkgMainHirRes],
      ["u128.hir", u128HirRes],
    ]) {
      assert.equal(r.status, 0, `${label}: faber emit --target hir failed:\n${r.stderr.toString("utf8")}`);
    }

    const shapedHirText = shapedHirRes.stdout.toString("utf8");
    const header = parseHeaderLine(shapedHirText);
    assert.equal(
      header.schema,
      hostIdentity.host_hir_schema,
      `emitted HIR schema ${header.schema} does not match \`faber targets --json\` (${hostIdentity.host_hir_schema})`,
    );
    identity.hir_schema = header.schema;
    identity.hir_shape = header.shape;

    // Prepare HIR inputs and mismatched-header negative controls.
    const shapedHirPath = path.join(tmpDir, "shaped.hir");
    fs.writeFileSync(shapedHirPath, shapedHirRes.stdout);
    const u128HirPath = path.join(tmpDir, "u128_control.hir");
    fs.writeFileSync(u128HirPath, u128HirRes.stdout);

    const transportDir = path.join(tmpDir, "pkg_transport");
    fs.mkdirSync(transportDir, { recursive: true });
    fs.writeFileSync(path.join(transportDir, "helper.hir"), helperHirRes.stdout);
    fs.writeFileSync(path.join(transportDir, "main.hir"), pkgMainHirRes.stdout);
    fs.writeFileSync(
      path.join(transportDir, "package.json"),
      JSON.stringify(
        {
          version: 1,
          manifest: PKG_TOML,
          entry: "src/main.fab",
          modules: [
            {
              source: "src/helper.fab",
              segments: ["helper"],
              document: "helper.hir",
              imports: [],
              providers: [],
            },
            {
              source: "src/main.fab",
              segments: ["main"],
              document: "main.hir",
              imports: [{ binding: "mh", source: "src/helper.fab" }],
              providers: [],
            },
          ],
          device: null,
        },
        null,
        2,
      ),
      "utf8",
    );

    const badSchema169Path = path.join(tmpDir, "bad_schema_169.hir");
    fs.writeFileSync(
      badSchema169Path,
      shapedHirText.replace(header.raw, `(header 169 ${header.shape})`),
      "utf8",
    );
    const wrongShape = (BigInt(header.shape) - 1n).toString();
    const badShapePath = path.join(tmpDir, "bad_shape.hir");
    fs.writeFileSync(
      badShapePath,
      shapedHirText.replace(header.raw, `(header ${header.schema} ${wrongShape})`),
      "utf8",
    );

    // Build provider invocation list.
    const hirProvider =
      provider.mode === "in-process"
        ? fs.existsSync(MAIN_FAB) && fs.existsSync(LIBRARY_HOME)
          ? {
              mode: "source",
              cmd: FABER,
              baseArgs: ["run", "--library-home", LIBRARY_HOME, MAIN_FAB, "--"],
            }
          : null
        : provider;

    if (!hirProvider) {
      failUnavailable("no HIR-accepting provider available for mismatched-header negative controls", identity);
    }

    const jobs = [];
    let shapedResPre = null;
    if (provider.mode === "in-process") {
      // Probe in-process shaped emission first so an incompatible schema-169
      // provider fails fast without launching source-mode negative checks.
      shapedResPre = await runCommandAsync(FABER, ["emit", "--target", "wasm", shapedPath], { timeout: 120000 });
      assertProviderEmitResult(shapedResPre, "shaped", identity);
      jobs.push(
        { key: "package", kind: "emit", cmd: FABER, args: ["emit", "--target", "wasm", pkgDir] },
        { key: "u128", kind: "emit", cmd: FABER, args: ["emit", "--target", "wasm", u128Path] },
      );
    } else {
      jobs.push(
        { key: "caps", kind: "caps", cmd: provider.cmd, args: [...provider.baseArgs, "capabilities"] },
        { key: "shaped", kind: "emit", cmd: provider.cmd, args: [...provider.baseArgs, "emit", shapedHirPath] },
        { key: "package", kind: "emit", cmd: provider.cmd, args: [...provider.baseArgs, "emit", transportDir] },
        { key: "u128", kind: "emit", cmd: provider.cmd, args: [...provider.baseArgs, "emit", u128HirPath] },
      );
    }
    jobs.push(
      { key: "neg169", kind: "neg", cmd: hirProvider.cmd, args: [...hirProvider.baseArgs, "emit", badSchema169Path] },
      { key: "negShape", kind: "neg", cmd: hirProvider.cmd, args: [...hirProvider.baseArgs, "emit", badShapePath] },
    );

    const concurrency = provider.mode === "source" || provider.mode === "in-process" ? 2 : 4;
    const jobResults = await runWithConcurrency(jobs, concurrency, async (job) => ({
      ...job,
      res: await runCommandAsync(job.cmd, job.args, { timeout: 120000 }),
    }));
    const byKey = new Map(jobResults.map((entry) => [entry.key, entry.res]));
    if (shapedResPre) {
      byKey.set("shaped", shapedResPre);
    }

    // Verify provider capabilities when using plugin/source provider.
    if (byKey.has("caps")) {
      const capsRes = byKey.get("caps");
      if (capsRes.error || capsRes.status !== 0) {
        failUnavailable(
          `capabilities handshake failed: ${capsRes.error?.message || capsRes.stderr.toString("utf8").trim() || `exit ${capsRes.status}`}`,
          identity,
        );
      }
      const caps = JSON.parse(capsRes.stdout.toString("utf8"));
      assert.equal(caps.target, "wasm", "capabilities target must be wasm");
      if (caps?.schema_versions?.hir !== hostIdentity.host_hir_schema) {
        failUnavailable(
          `provider HIR schema ${caps?.schema_versions?.hir} does not match host schema ${hostIdentity.host_hir_schema}`,
          { ...identity, provider_hir_schema: caps?.schema_versions?.hir ?? null },
        );
      }
      identity.provider_hir_schema = caps.schema_versions.hir;
      identity.supports_package = Boolean(caps.supports_package);
    } else {
      identity.provider_hir_schema = hostIdentity.host_hir_schema;
    }

    // 1. Shaped single-file execution
    const shapedWasm = assertProviderEmitResult(byKey.get("shaped"), "shaped", identity);
    const shaped = instantiateAndCapture(shapedWasm, "shaped");
    for (const exp of ["memory:memory", "function:add", "function:sum_with_jumps", "function:dot3", "function:main", "function:incipit"]) {
      assert.ok(shaped.exportsList.includes(exp), `shaped missing export ${exp}; got ${shaped.exportsList.join(", ")}`);
    }
    assert.equal(shaped.inst.exports.add(20n, 22n), 42n);
    assert.equal(shaped.inst.exports.sum_with_jumps(8n), 8n);
    assert.equal(shaped.inst.exports.sum_with_jumps(3n), 4n);
    assert.equal(shaped.inst.exports.dot3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 32.0);
    shaped.inst.exports.main();
    assert.equal(shaped.inst.getExitCode(), 0, `shaped exit code != 0; stderr=${shaped.readStderr()}`);
    assert.equal(shaped.readStdout(), "42\n8\n4\n32.0\n");

    // 2. Two-module package execution
    const pkgWasm = assertProviderEmitResult(byKey.get("package"), "package", identity);
    const pkg = instantiateAndCapture(pkgWasm, "package");
    for (const exp of ["memory:memory", "function:answer", "function:main", "function:incipit"]) {
      assert.ok(pkg.exportsList.includes(exp), `package missing export ${exp}; got ${pkg.exportsList.join(", ")}`);
    }
    assert.equal(pkg.inst.exports.answer(11n), 42n);
    assert.equal(pkg.inst.exports.answer(5n), 30n);
    pkg.inst.exports.main();
    assert.equal(pkg.inst.getExitCode(), 0, `package exit code != 0; stderr=${pkg.readStderr()}`);
    assert.equal(pkg.readStdout(), "42\n");

    // 3. #1320 u128 wide-value handle control
    const u128Wasm = assertProviderEmitResult(byKey.get("u128"), "u128", identity);
    const u128 = instantiateAndCapture(u128Wasm, "u128");
    for (const exp of [
      "memory:memory",
      "function:wide_hi",
      "function:wide_shifted",
      "function:wide_mod3",
      "function:wide_pow126",
      "function:main",
      "function:incipit",
    ]) {
      assert.ok(u128.exportsList.includes(exp), `u128 missing export ${exp}; got ${u128.exportsList.join(", ")}`);
    }
    const hiDecoded = decodeWideHandle(u128.inst, u128.inst.exports.wide_hi(), "wide_hi");
    const shiftedDecoded = decodeWideHandle(u128.inst, u128.inst.exports.wide_shifted(), "wide_shifted");
    const mod3Decoded = decodeWideHandle(u128.inst, u128.inst.exports.wide_mod3(), "wide_mod3");
    const pow126Decoded = decodeWideHandle(u128.inst, u128.inst.exports.wide_pow126(), "wide_pow126");
    assert.equal(hiDecoded.boxed, true, "2^127 u128 must use boxed wide handle");
    assert.equal(hiDecoded.value, EXPECTED_U128_HI);
    assert.equal(shiftedDecoded.boxed, true, "2^126 u128 must use boxed wide handle");
    assert.equal(shiftedDecoded.value, EXPECTED_U128_HALF);
    assert.equal(mod3Decoded.boxed, false, "small u128 remainder 2 must be inline tagged int");
    assert.equal(mod3Decoded.value, 2n);
    assert.equal(pow126Decoded.boxed, true, "2^126 power result must use boxed wide handle");
    assert.equal(pow126Decoded.value, EXPECTED_U128_HALF);
    u128.inst.exports.main();
    assert.equal(u128.inst.getExitCode(), 0, `u128 exit code != 0; stderr=${u128.readStderr()}`);
    assert.equal(
      u128.readStdout(),
      [
        EXPECTED_U128_HALF.toString(),
        EXPECTED_U128_HALF.toString(),
        "2",
        "1",
        "0",
        EXPECTED_U128_HALF.toString(),
      ].join("\n") + "\n",
    );

    // 4. Mismatched-header negative controls (legacy schema 169 + wrong shape hash)
    const refusals = {};
    for (const [key, expectedSubstr] of [
      ["neg169", "169"],
      ["negShape", "shape"],
    ]) {
      const r = byKey.get(key);
      assert.equal(r.error, null, `${key}: failed to execute provider: ${r.error?.message}`);
      assert.equal(r.status, 65, `${key}: expected exit 65, got ${r.status}\nstderr=${r.stderr.toString("utf8")}`);
      assert.equal(r.stdout.length, 0, `${key}: mismatched header must not emit wasm bytes`);
      const refusal = parseRefusalJson(r.stderr.toString("utf8"));
      assert.equal(refusal.kind, "refusal", `${key}: wrong refusal kind`);
      assert.equal(refusal.category, "unsupported", `${key}: wrong refusal category`);
      assert.equal(refusal.issue, "wasm_schema_error", `${key}: wrong refusal issue`);
      assert.equal(refusal.target, "wasm", `${key}: wrong refusal target`);
      assert.equal(refusal.shape, "hir", `${key}: wrong refusal shape`);
      assert.ok(
        String(refusal.message || "").toLowerCase().includes(expectedSubstr),
        `${key}: refusal message missing ${JSON.stringify(expectedSubstr)}: ${refusal.message}`,
      );
      refusals[key] = refusal;
    }

    const summary = {
      status: "pass",
      identity,
      shaped: {
        bytes: shapedWasm.length,
        exports: shaped.exportsList,
        answers: { add: 42, sum_with_jumps_8: 8, sum_with_jumps_3: 4, dot3: 32 },
      },
      package: {
        bytes: pkgWasm.length,
        exports: pkg.exportsList,
        answers: { answer_11: 42, answer_5: 30 },
      },
      u128_control: {
        bytes: u128Wasm.length,
        exports: u128.exportsList,
        wide_hi: { boxed: hiDecoded.boxed, value: hiDecoded.value.toString() },
        wide_shifted: { boxed: shiftedDecoded.boxed, value: shiftedDecoded.value.toString() },
        wide_mod3: { boxed: mod3Decoded.boxed, value: mod3Decoded.value.toString() },
        wide_pow126: { boxed: pow126Decoded.boxed, value: pow126Decoded.value.toString() },
      },
      refusals,
    };
    console.log(JSON.stringify(summary, null, 2));
    console.log("[PASS] schema173_host_test.mjs: shaped single-file, two-module package, u128 handle control, and header-mismatch refusals passed");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(`[FAIL] schema173_host_test.mjs: ${err?.stack || err}`);
  process.exit(1);
});
