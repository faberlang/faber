#!/usr/bin/env node
// Repeatable local memory probe for 1,024-element temporary integer lists (#242 / #246).
// Separates deterministic live-session retained handles from post-release heap delta.
// Run locally with `node --expose-gc emitters/wasm/tests/memory_probe.mjs` for GC'd heap release.
// Makes NO GC-dependent assertions so it is safe to smoke-test in CI.
import assert from "node:assert/strict";
import process from "node:process";
import { pathToFileURL } from "node:url";
import {
  compileFaberToWasm,
  formatCounterReport,
  instantiateWithCounters,
} from "./host_counters.mjs";

export const MEMORY_PROBE_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

@ public
fn run_batches(signed batches, signed list_len) → signed {
    mut signed checksum ← 0
    for exclusive batches let b {
        mut list<signed> xs ← []
        for exclusive list_len let i {
            let signed s ← i + b
            xs.append(s % 97)
        }
        let signed n ← xs.length()
        for exclusive n let i {
            checksum ← checksum + xs[i]
        }
    }
    return checksum
}

@ public
fn run_batches_with_alias(signed batches, signed list_len) → signed {
    mut signed checksum ← 0
    mut list<signed> alias ← []
    for exclusive batches let b {
        mut list<signed> xs ← []
        for exclusive list_len let i {
            let signed s ← i + b
            xs.append(s % 97)
        }
        let signed n ← xs.length()
        for exclusive n let i {
            checksum ← checksum + xs[i]
        }
        if b ≡ 0 {
            alias ← xs
        }
    }
    if batches ≻ 0 and list_len ≻ 0 {
        return checksum + alias[0] - alias[0]
    }
    return checksum
}

main {
    console.write_line(«sum=§»(run_batches(1, 1024)))
}
`;

export function expectedBatchChecksum(batches, listLen) {
  let sum = 0n;
  for (let b = 0; b < batches; b += 1) {
    for (let i = 0; i < listLen; i += 1) {
      sum += BigInt((i + b) % 97);
    }
  }
  return sum;
}

function forceGc() {
  if (typeof globalThis.gc !== "function") return false;
  globalThis.gc();
  globalThis.gc();
  return true;
}

function measureSessionMode(inst, { mode, batches, listLen, expected }) {
  const gcAvailable = forceGc();
  const heapBefore = process.memoryUsage().heapUsed;

  let checksum;
  let report;
  let heapLive;

  // Inner function ensures no outer reference keeps the dropped session alive during GC.
  (() => {
    const sess = inst.createSession({ label: `memory_probe:${mode}` });
    const entry = mode === "with-alias" ? "run_batches_with_alias" : "run_batches";
    checksum = sess.withSession(() => sess.exports[entry](BigInt(batches), BigInt(listLen)));
    assert.equal(checksum, expected, `checksum mismatch for ${mode} (${batches}x${listLen})`);
    report = sess.report(`memory_probe:${mode}(${batches}x${listLen})`);
    heapLive = process.memoryUsage().heapUsed;
    // Keep `sess` live until heapLive is sampled.
    assert.ok(sess.handles !== null);
  })();

  let heapAfterRelease = null;
  let postReleaseDeltaBytes = null;
  let releasedBytes = null;
  if (gcAvailable) {
    forceGc();
    heapAfterRelease = process.memoryUsage().heapUsed;
    postReleaseDeltaBytes = heapAfterRelease - heapBefore;
    releasedBytes = heapLive - heapAfterRelease;
  }

  // Deterministic, GC-independent assertions on live session handles & import counts.
  assert.equal(report.handles.byKind.array, batches + (mode === "with-alias" ? 1 : 0));
  assert.equal(report.handles.retained, report.handles.allocated);
  assert.ok(report.dynamicCategories.arrayOps > 0, "expected array ops recorded");

  return {
    mode,
    batches,
    listLen,
    checksum: checksum.toString(),
    gcAvailable,
    liveSession: {
      handlesRetained: report.handles.retained,
      handlesAllocated: report.handles.allocated,
      handlesByKind: report.handles.byKind,
      textsRetained: report.texts.retained,
      totalDynamicCalls: report.totalDynamicCalls,
      arrayOps: report.dynamicCategories.arrayOps,
      numericHelpers: report.dynamicCategories.numericHelpers,
      textLiteralSetup: report.dynamicCategories.textLiteralSetup,
      displayInit: report.dynamicCategories.displayInit,
      heapUsedBytes: heapLive,
      liveHeapDeltaBytes: heapLive - heapBefore,
    },
    postRelease: {
      heapUsedBeforeBytes: heapBefore,
      heapUsedAfterBytes: heapAfterRelease,
      postReleaseDeltaBytes,
      releasedBytes,
    },
    report,
  };
}

export function runMemoryProbe({ batches = 16, listLen = 1024, mode = "both" } = {}) {
  const modes = mode === "both" ? ["no-alias", "with-alias"] : [mode];
  for (const m of modes) {
    if (m !== "no-alias" && m !== "with-alias") {
      throw new Error(`unknown mode: ${m} (expected no-alias, with-alias, or both)`);
    }
  }
  const wasmBytes = compileFaberToWasm(MEMORY_PROBE_SOURCE);
  const inst = instantiateWithCounters(wasmBytes, { label: "memory_probe:root", routes: {} });
  const expected = expectedBatchChecksum(batches, listLen);
  const results = modes.map((m) => measureSessionMode(inst, { mode: m, batches, listLen, expected }));
  // Check both modes produce identical checksum when both run.
  if (results.length === 2) {
    assert.equal(results[0].checksum, results[1].checksum);
  }
  return {
    wasmBytes: wasmBytes.byteLength,
    batches,
    listLen,
    expectedChecksum: expected.toString(),
    gcAvailable: results[0]?.gcAvailable ?? false,
    results,
  };
}

function formatMiB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function parseArgs(argv) {
  const opts = { batches: 16, listLen: 1024, mode: "both", json: false, verbose: false };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--batches") opts.batches = Number.parseInt(argv[++i], 10);
    else if (a === "--list-len") opts.listLen = Number.parseInt(argv[++i], 10);
    else if (a === "--mode") opts.mode = argv[++i];
    else if (a === "--json") opts.json = true;
    else if (a === "--verbose") opts.verbose = true;
    else if (a === "--help" || a === "-h") {
      process.stdout.write(
        "usage: node [--expose-gc] memory_probe.mjs [--batches N] [--list-len N] [--mode no-alias|with-alias|both] [--verbose] [--json]\n",
      );
      process.exit(0);
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  return opts;
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  const opts = parseArgs(process.argv.slice(2));
  const data = runMemoryProbe(opts);
  if (opts.json) {
    process.stdout.write(`${JSON.stringify(data, null, 2)}\n`);
  } else {
    process.stdout.write(
      `memory_probe: wasm=${data.wasmBytes}B batches=${data.batches} listLen=${data.listLen} checksum=${data.expectedChecksum} gcAvailable=${data.gcAvailable}\n`,
    );
    for (const r of data.results) {
      const live = r.liveSession;
      const post = r.postRelease;
      process.stdout.write(
        `\n[${r.mode}] checksum=${r.checksum}\n` +
          `  live session (GC-independent): handlesRetained=${live.handlesRetained} ` +
          `array=${live.handlesByKind.array ?? 0} textsRetained=${live.textsRetained} ` +
          `dynamicCalls=${live.totalDynamicCalls} (arrayOps=${live.arrayOps}, numericHelpers=${live.numericHelpers}, textLiteralSetup=${live.textLiteralSetup})\n` +
          `  live heap: before=${formatMiB(post.heapUsedBeforeBytes)} live=${formatMiB(live.heapUsedBytes)} liveDelta=${formatMiB(live.liveHeapDeltaBytes)}\n` +
          (r.gcAvailable
            ? `  post-release (after GC): after=${formatMiB(post.heapUsedAfterBytes)} deltaVsBefore=${formatMiB(post.postReleaseDeltaBytes)} released=${formatMiB(post.releasedBytes)}\n`
            : `  post-release: skipped (run with node --expose-gc to measure heap release)\n`),
      );
      if (opts.verbose) {
        process.stdout.write(`${formatCounterReport(r.report)}\n`);
      }
    }
    process.stdout.write(
      `\n[PASS] memory probe: ${data.results.length} mode(s), ${data.batches}x${data.listLen} elements, checksum=${data.expectedChecksum}, gcAvailable=${data.gcAvailable}\n`,
    );
  }
}
