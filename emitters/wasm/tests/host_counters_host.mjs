#!/usr/bin/env node
// Deterministic host-import counter verification and baseline probe suite (#242).
// Exercises:
//   1. Nested pure-function chain (baseline for #243)
//   2. Local `@ answer` dispatch
//   3. Mock external route returning through `@ answer` (nested sync + resumed async callbacks)
//      with a single compiled instance reused across two isolated sessions
//   4. Temporary two-integer record loop (elided under #245) + escaping negative record loop (host-backed #242)
import assert from "node:assert/strict";
import process from "node:process";
import { pathToFileURL } from "node:url";
import { instantiateFaber } from "../runtime/core.mjs";
import {
  compileFaberToWasm,
  formatCounterReport,
  instantiateWithCounters,
} from "./host_counters.mjs";

export const NESTED_CHAIN_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn step_a(signed x) → signed {
    return x + 1
}

fn step_b(signed x) → signed {
    return step_a(x * 2)
}

fn step_c(signed x) → signed {
    return step_b(x + 3)
}

@ public
fn chain(signed x) → signed {
    return step_c(x)
}

main {
    console.write_line(«§»(chain(10)))
}
`;

export const NESTED_CHAIN_DEEP_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

fn step_a(signed x) → signed {
    return x + 1
}

fn step_b(signed x) → signed {
    return step_a(x * 2)
}

fn step_c(signed x) → signed {
    return step_b(x + 3)
}

fn step_d(signed x) → signed {
    return step_c(x + 1)
}

fn step_e(signed x) → signed {
    return step_d(x * 2)
}

fn step_f(signed x) → signed {
    return step_e(x + 2)
}

@ public
fn chain(signed x) → signed {
    mut signed acc ← 0
    for exclusive 5 let i {
        acc ← acc + step_a(i)
    }
    return step_f(x) + acc
}

main {
    console.write_line(«§»(chain(10)))
}
`;

export const ROUTE_CALLBACK_SOURCE = `+++ toml
locale = "en"

[routes]
calc = "@demo/calc"
job = "@demo/job"

+++ faber
import from "norma:console"

fn host_emit(string tag, string value) → void {
    return call 'runtime:emit' ([tag, value]) ↦ void
}

fn host_sync_fetch(string payload, string done_route) → void {
    return call 'runtime:sync_fetch' ([payload, done_route]) ↦ void
}

fn host_async_fetch(string payload, string done_route) → void {
    return call 'runtime:async_fetch' ([payload, done_route]) ↦ void
}

@ answer 'calc:triple'
fn on_triple(signed x) → signed {
    return x * 3
}

@ answer 'job:start'
fn on_job_start(string id) → void {
    host_sync_fetch(«sync:§»(id), "job:nested")
    host_async_fetch(«async:§»(id), "job:resumed")
}

@ answer 'job:nested'
fn on_job_nested(string body) → void {
    host_emit("nested", body)
    do {
        console.write_line(«nested=§»(body))
    } catch err {
        let _ ? ← err
        host_emit("err", "io")
    }
}

@ answer 'job:resumed'
fn on_job_resumed(string body) → void {
    host_emit("resumed", body)
    do {
        console.write_line(«resumed=§»(body))
    } catch err {
        let _ ? ← err
        host_emit("err", "io")
    }
}

@ public
fn run_local_answer(signed x) → signed {
    return call 'calc:triple' (x) ↦ signed
}

main {
    let signed v ← run_local_answer(7)
    console.write_line(«local=§»(v))
}
`;

export const RECORD_LOOP_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Pair {
    let signed x
    let signed y
}

@ public
fn sum_pairs(signed n) → signed {
    mut signed acc ← 0
    for exclusive n let i {
        let Pair p ← Pair { x ← i, y ← i + 1 }
        acc ← acc + p.x + p.y
    }
    return acc
}

main {
    console.write_line(«sum=§»(sum_pairs(50)))
}
`;

export const ESCAPING_RECORD_LOOP_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Pair {
    let signed x
    let signed y
}

fn read_pair(Pair p) → signed {
    return p.x + p.y
}

@ public
fn sum_escaping_pairs(signed n) → signed {
    mut signed acc ← 0
    for exclusive n let i {
        let Pair p ← Pair { x ← i, y ← i + 1 }
        acc ← acc + read_pair(p)
    }
    return acc
}

main {
    console.write_line(«sum=§»(sum_escaping_pairs(20)))
}
`;

function expectedPairSum(n) {
  // sum_{i=0}^{n-1} (i + (i + 1)) = n * n
  return BigInt(n) * BigInt(n);
}

function makeRouteHandlers(log, pending, tag) {
  return (answer) => ({
    "runtime:emit": ([kind, value]) => {
      log.push(`${tag}:${kind}:${value}`);
    },
    "runtime:sync_fetch": ([payload, doneRoute]) => {
      log.push(`${tag}:sync_fetch:${payload}->${doneRoute}`);
      // Nested synchronous callback back into Wasm `@ answer` while outer call is live.
      answer(doneRoute, `ok(${payload})`);
    },
    "runtime:async_fetch": ([payload, doneRoute]) => {
      log.push(`${tag}:async_fetch:${payload}->${doneRoute}`);
      // Deferred async callback resumed after outer `@ answer` returns.
      pending.push(
        Promise.resolve().then(() => {
          answer(doneRoute, `done(${payload})`);
        }),
      );
    },
  });
}

async function runRouteWorkload(wasmBytes, instantiateFn, label) {
  const diagRoot = [];
  const logRoot = [];
  const pendingRoot = [];
  const inst = instantiateFn(wasmBytes, {
    label,
    onDiagnostic: (l) => diagRoot.push(l),
    routes: makeRouteHandlers(logRoot, pendingRoot, "root"),
  });

  // 1. Local @ answer path via main() and direct exported call.
  inst.exports.main();
  const tripled = inst.answer("calc:triple", "14");
  assert.equal(tripled, "42");

  // 2. External route returning through nested sync + resumed async @ answer callbacks on root host.
  inst.answer("job:start", "root-1");
  await Promise.all(pendingRoot);

  // 3. Reuse the exact same compiled instance across TWO isolated sessions (interleaved).
  const diagA = [];
  const logA = [];
  const pendingA = [];
  const diagB = [];
  const logB = [];
  const pendingB = [];

  const sessA = inst.createSession({
    label: `${label}:session-a`,
    onDiagnostic: (l) => diagA.push(l),
    routes: makeRouteHandlers(logA, pendingA, "A"),
  });
  const sessB = inst.createSession({
    label: `${label}:session-b`,
    onDiagnostic: (l) => diagB.push(l),
    routes: makeRouteHandlers(logB, pendingB, "B"),
  });

  assert.notEqual(sessA.texts, sessB.texts);
  assert.notEqual(sessA.handles, sessB.handles);
  assert.equal(sessA.exports, sessB.exports);

  const localA = sessA.answer("calc:triple", "5");
  const localB = sessB.answer("calc:triple", "9");
  sessA.answer("job:start", "a-1");
  sessB.answer("job:start", "b-1");
  await Promise.all([...pendingA, ...pendingB]);

  return {
    inst,
    sessA,
    sessB,
    observed: {
      tripled,
      localA,
      localB,
      diagRoot,
      logRoot,
      diagA,
      logA,
      diagB,
      logB,
    },
  };
}

export async function runHostCounterSuite({ pairIterations = 50 } = {}) {
  const reports = [];

  // --- 1. Nested pure-function chain ---
  const chainWasm = compileFaberToWasm(NESTED_CHAIN_SOURCE);
  const chainBaseDiag = [];
  const chainBase = instantiateFaber(chainWasm, { onDiagnostic: (l) => chainBaseDiag.push(l) });
  chainBase.exports.main();
  assert.deepEqual(chainBaseDiag, ["27"]);

  const chainDiag = [];
  const chainInst = instantiateWithCounters(chainWasm, {
    label: "nested_chain",
    onDiagnostic: (l) => chainDiag.push(l),
  });
  chainInst.exports.main();
  assert.deepEqual(chainDiag, chainBaseDiag);
  assert.equal(chainInst.exports.chain(10n), 27n);

  const chainReport = chainInst.report("nested_chain");
  assert.ok(chainReport.totalStaticCallSites > 0, "expected static imported call sites");
  assert.ok(chainReport.totalDynamicCalls > 0, "expected dynamic imported calls");
  assert.ok(chainReport.dynamicCategories.displayInit >= 1, "expected display init call in baseline");
  assert.ok(
    chainReport.dynamicCategories.textLiteralSetup >= 1,
    "expected text literal setup call in baseline",
  );
  // Check exact import names and display-token setup elimination (#243).
  const chainNames = new Set(chainReport.imports.map((r) => r.name));
  assert.ok(chainNames.has("__faber_rt_v1_set_display_tokens"));
  assert.ok(chainNames.has("__faber_rt_v1_text_from_mem"));
  const chainSetDisplay = chainReport.imports.find((r) => r.name === "__faber_rt_v1_set_display_tokens");
  const chainTextFromMem = chainReport.imports.find((r) => r.name === "__faber_rt_v1_text_from_mem");
  // Exactly 1 display setup for main() + 1 for direct export chain(10n); 0 for internal calls.
  assert.equal(chainSetDisplay.dynamicCalls, 2);
  // 4 text_from_mem per display setup (2 * 4 = 8) + 1 for the "§" format literal.
  assert.equal(chainTextFromMem.dynamicCalls, 9);
  reports.push(chainReport);

  // Deeper nested chain + repeated internal calls in a loop must add ZERO display setup calls (#243).
  const deepWasm = compileFaberToWasm(NESTED_CHAIN_DEEP_SOURCE);
  const deepDiag = [];
  const deepInst = instantiateWithCounters(deepWasm, {
    label: "nested_chain_deep",
    onDiagnostic: (l) => deepDiag.push(l),
  });
  deepInst.exports.main();
  const expectedDeep = (((((10n + 2n) * 2n) + 1n) + 3n) * 2n) + 1n + 15n;
  assert.deepEqual(deepDiag, [expectedDeep.toString()]);
  assert.equal(deepInst.exports.chain(10n), expectedDeep);
  const deepReport = deepInst.report("nested_chain_deep");
  const deepSetDisplay = deepReport.imports.find((r) => r.name === "__faber_rt_v1_set_display_tokens");
  const deepTextFromMem = deepReport.imports.find((r) => r.name === "__faber_rt_v1_text_from_mem");
  assert.equal(deepSetDisplay.dynamicCalls, chainSetDisplay.dynamicCalls);
  assert.equal(deepTextFromMem.dynamicCalls, chainTextFromMem.dynamicCalls);

  // --- 2. Local `@ answer` isolated measurement ---
  const routeWasm = compileFaberToWasm(ROUTE_CALLBACK_SOURCE);
  const localBaseDiag = [];
  const localBase = instantiateFaber(routeWasm, {
    onDiagnostic: (l) => localBaseDiag.push(l),
    routes: {},
  });
  localBase.exports.main();
  assert.deepEqual(localBaseDiag, ["local=21"]);

  const localDiag = [];
  const localInst = instantiateWithCounters(routeWasm, {
    label: "local_answer",
    onDiagnostic: (l) => localDiag.push(l),
    routes: {},
  });
  localInst.exports.main();
  assert.deepEqual(localDiag, localBaseDiag);
  assert.equal(localInst.answer("calc:triple", "10"), "30");
  const localReport = localInst.report("local_answer");
  assert.equal(localReport.dynamicCategories.routeDispatch, 0, "in-module local answer should not hit route dispatch");
  assert.ok(localReport.dynamicCategories.textLiteralSetup >= 1);
  reports.push(localReport);

  // --- 3. External route -> nested sync + resumed async `@ answer` + two isolated sessions ---
  const routeBase = await runRouteWorkload(routeWasm, instantiateFaber, "route_base");
  const routeCounted = await runRouteWorkload(routeWasm, instantiateWithCounters, "route_callback");
  assert.deepEqual(routeCounted.observed, routeBase.observed);

  assert.equal(routeCounted.observed.localA, "15");
  assert.equal(routeCounted.observed.localB, "27");
  assert.deepEqual(routeCounted.observed.diagRoot, [
    "local=21",
    "nested=ok(sync:root-1)",
    "resumed=done(async:root-1)",
  ]);
  assert.deepEqual(routeCounted.observed.diagA, [
    "nested=ok(sync:a-1)",
    "resumed=done(async:a-1)",
  ]);
  assert.deepEqual(routeCounted.observed.diagB, [
    "nested=ok(sync:b-1)",
    "resumed=done(async:b-1)",
  ]);
  assert.deepEqual(routeCounted.observed.logA, [
    "A:sync_fetch:sync:a-1->job:nested",
    "A:nested:ok(sync:a-1)",
    "A:async_fetch:async:a-1->job:resumed",
    "A:resumed:done(async:a-1)",
  ]);
  assert.deepEqual(routeCounted.observed.logB, [
    "B:sync_fetch:sync:b-1->job:nested",
    "B:nested:ok(sync:b-1)",
    "B:async_fetch:async:b-1->job:resumed",
    "B:resumed:done(async:b-1)",
  ]);

  const routeRootReport = routeCounted.inst.report("route_callback:root");
  const routeSessAReport = routeCounted.sessA.report("route_callback:session-a");
  const routeSessBReport = routeCounted.sessB.report("route_callback:session-b");

  assert.ok(routeRootReport.dynamicCategories.routeDispatch >= 4, "expected route dispatch calls on root");
  assert.ok(routeSessAReport.dynamicCategories.routeDispatch >= 4, "expected route dispatch calls on session A");
  assert.ok(routeSessBReport.dynamicCategories.routeDispatch >= 4, "expected route dispatch calls on session B");
  // Both isolated sessions run identical workloads, so their dynamic counts and retained handles match.
  assert.equal(routeSessAReport.totalDynamicCalls, routeSessBReport.totalDynamicCalls);
  assert.equal(routeSessAReport.handles.retained, routeSessBReport.handles.retained);
  assert.equal(routeSessAReport.texts.retained, routeSessBReport.texts.retained);
  // Same compiled instance backs both sessions.
  assert.equal(routeSessAReport.wasmBytes, routeSessBReport.wasmBytes);
  assert.equal(routeSessAReport.totalStaticCallSites, routeSessBReport.totalStaticCallSites);
  assert.ok(
    routeRootReport.imports.some((r) => r.name.startsWith("__faber_rt_v1_route_call_")),
    "expected route_call_* import reported by name",
  );
  // Fresh session check: session A's handle table starts fresh, isolated from root.
  assert.ok(routeSessAReport.texts.retained > 0);
  reports.push(routeRootReport, routeSessAReport, routeSessBReport);

  // --- 4. Temporary two-integer record loop (admitted & elided #245) ---
  const recWasm = compileFaberToWasm(RECORD_LOOP_SOURCE);
  const recBaseDiag = [];
  const recBase = instantiateFaber(recWasm, { onDiagnostic: (l) => recBaseDiag.push(l) });
  recBase.exports.main();
  assert.deepEqual(recBaseDiag, [`sum=${expectedPairSum(50)}`]);

  const recDiag = [];
  const recInst = instantiateWithCounters(recWasm, {
    label: "record_loop",
    onDiagnostic: (l) => recDiag.push(l),
  });
  recInst.exports.main();
  assert.deepEqual(recDiag, recBaseDiag);
  assert.equal(recInst.exports.sum_pairs(BigInt(pairIterations)), expectedPairSum(pairIterations));
  assert.equal(recInst.exports.sum_pairs(500n), expectedPairSum(500));

  const recReport = recInst.report(`record_loop(50+${pairIterations}+500)`);
  assert.equal(recReport.dynamicCategories.structCreation, 0);
  assert.equal(recReport.dynamicCategories.fieldReads, 0);
  assert.equal(recReport.handles.byKind.struct ?? 0, 0);
  assert.equal(recReport.handles.retained, 0);
  // Verify static call sites for struct construction and field reads are zero.
  const recStructRow = recReport.imports.find((r) => r.name.startsWith("struct_") && (r.staticSites > 0 || r.dynamicCalls > 0));
  const recFieldReadRow = recReport.imports.find((r) => r.name.startsWith("field_i32_to_") && (r.staticSites > 0 || r.dynamicCalls > 0));
  assert.equal(recStructRow, undefined, "expected zero struct_* calls/sites in admitted record_loop");
  assert.equal(recFieldReadRow, undefined, "expected zero field_i32_to_* calls/sites in admitted record_loop");
  reports.push(recReport);

  // --- 5. Non-admitted (escaping) record loop keeps host-backed struct counters (#242) ---
  const escWasm = compileFaberToWasm(ESCAPING_RECORD_LOOP_SOURCE);
  const escDiag = [];
  const escInst = instantiateWithCounters(escWasm, {
    label: "escaping_record_loop",
    onDiagnostic: (l) => escDiag.push(l),
  });
  escInst.exports.main();
  assert.deepEqual(escDiag, [`sum=${expectedPairSum(20)}`]);
  assert.equal(escInst.exports.sum_escaping_pairs(BigInt(pairIterations)), expectedPairSum(pairIterations));

  const escReport = escInst.report(`escaping_record_loop(20+${pairIterations})`);
  const expectedStructs = 20 + pairIterations;
  assert.equal(escReport.dynamicCategories.structCreation, expectedStructs);
  assert.equal(escReport.dynamicCategories.fieldReads, expectedStructs * 2);
  assert.equal(escReport.handles.byKind.struct, expectedStructs);
  assert.equal(escReport.handles.retained, expectedStructs);
  const escStructRow = escReport.imports.find((r) => r.name.startsWith("struct_") && r.dynamicCalls > 0);
  const escFieldReadRow = escReport.imports.find((r) => r.name.startsWith("field_i32_to_") && r.dynamicCalls > 0);
  assert.ok(escStructRow, "expected struct_* import reported by name for escaping pair");
  assert.ok(escFieldReadRow, "expected field_i32_to_* import reported by name for escaping pair");
  assert.equal(escStructRow.staticSites, 1);
  assert.equal(escStructRow.dynamicCalls, expectedStructs);
  assert.equal(escFieldReadRow.staticSites, 2);
  assert.equal(escFieldReadRow.dynamicCalls, expectedStructs * 2);
  reports.push(escReport);

  return { reports };
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  const args = new Set(process.argv.slice(2));
  const asJson = args.has("--json");
  const { reports } = await runHostCounterSuite();
  if (asJson) {
    process.stdout.write(`${JSON.stringify({ reports }, null, 2)}\n`);
  } else {
    for (const r of reports) {
      process.stdout.write(`${formatCounterReport(r)}\n\n`);
    }
    process.stdout.write(
      `[PASS] host counters: ${reports.length} reports (nested chain, local answer, nested+resumed route callbacks, 2 isolated sessions on shared instance, elided record loop, escaping record loop; static vs dynamic separated; parity verified)\n`,
    );
  }
}
