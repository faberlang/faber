#!/usr/bin/env node
// Runtime verification suite for #245: proven temporary immutable integer pairs
// kept in two typed Wasm `i64` locals without struct/field host imports.
//
// Verifies:
//   1. Admitted helpers (`sum_pairs` and reversed-order pair helper): 0 struct_*
//      and 0 field_i32_to_* dynamic imports & static sites, flat 0 retained struct
//      handles across n = 10, 100, 1000, exact `faber run` parity on host.mjs &
//      browser.mjs.
//   2. Source evaluation order with reversed initializers:
//      `Pair { y ← track(1), x ← track(2) }` runs `track(1)` BEFORE `track(2)`
//      and reads `p.x` as `track(2)`'s result and `p.y` as `track(1)`'s result.
//   3. Fallible initializer expressions (confirmed admitted via analyze-pairs):
//      first fails -> second not evaluated, error propagates;
//      second fails -> first evaluated, error propagates;
//      both succeed -> exact scalar result with 0 struct/field host calls.
//   4. Unchanged behavior for negative cases (alias, mut binding, mut field,
//      aggregate return, call argument, do/catch recovery): exact `faber run`
//      parity and still backed by host struct handles.
//   5. Record crossing a host boundary (`call 'runtime:inspect_pair' (p) ↦ int`)
//      alongside an elided pair in the same module, verified across root and
//      two isolated sessions.
//   6. Non-flaky timing report helper (prints elapsed ms; no wall-clock assert).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import process from "node:process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { instantiateFaber as instantiateBrowser } from "../runtime/browser.mjs";
import { instantiateFaber } from "../runtime/core.mjs";
import { instantiateFaber as instantiateHost } from "../runtime/host.mjs";
import {
  compileFaberToWasm,
  instantiateWithCounters,
} from "./host_counters.mjs";

const FABER = process.env.FABER || "faber";
const PLUGIN = process.env.FABER_EMIT_WASM_BIN || process.env.WASM_PLUGIN || "faber-emit-wasm";

function runFaber(source) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-pair-run-"));
  try {
    const fabPath = path.join(tmpDir, "prog.fab");
    fs.writeFileSync(fabPath, source, "utf8");
    const r = spawnSync(FABER, ["run", fabPath], { encoding: "utf8" });
    if (r.status !== 0) {
      throw new Error(`faber run failed (status=${r.status}):\n${r.stderr}\n${r.stdout}`);
    }
    return r.stdout;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function analyzePairs(source) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-pair-an-"));
  try {
    const fabPath = path.join(tmpDir, "prog.fab");
    fs.writeFileSync(fabPath, source, "utf8");
    const maxBuffer = 64 * 1024 * 1024;
    const hir = spawnSync(FABER, ["emit", "--target", "hir", fabPath], { encoding: null, maxBuffer });
    if (hir.status !== 0) {
      throw new Error(`faber emit --target hir failed:\n${hir.stderr.toString("utf8")}`);
    }
    const an = spawnSync(PLUGIN, ["analyze-pairs", "-"], { input: hir.stdout, encoding: "utf8", maxBuffer });
    if (an.status !== 0) {
      throw new Error(`faber-emit-wasm analyze-pairs failed:\n${an.stderr}`);
    }
    return JSON.parse(an.stdout);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function runWithHost(instantiateFn, wasmBytes, routes = undefined) {
  const lines = [];
  const opts = { onDiagnostic: (l) => lines.push(l) };
  if (routes !== undefined) opts.routes = routes;
  const inst = instantiateFn(wasmBytes, opts);
  (inst.exports.incipit ?? inst.exports.main)();
  return lines.length ? `${lines.join("\n")}\n` : "";
}

function assertZeroStructImports(report, label) {
  assert.equal(report.dynamicCategories.structCreation, 0, `${label}: expected 0 dynamic structCreation`);
  assert.equal(report.dynamicCategories.fieldReads, 0, `${label}: expected 0 dynamic fieldReads`);
  assert.equal(report.handles.byKind.struct ?? 0, 0, `${label}: expected 0 struct handles`);
  const structRow = report.imports.find((r) => r.name.startsWith("struct_") && (r.staticSites > 0 || r.dynamicCalls > 0));
  const fieldRow = report.imports.find((r) => r.name.startsWith("field_i32_to_") && (r.staticSites > 0 || r.dynamicCalls > 0));
  assert.equal(structRow, undefined, `${label}: unexpected struct_* import site/call: ${JSON.stringify(structRow)}`);
  assert.equal(fieldRow, undefined, `${label}: unexpected field_i32_to_* import site/call: ${JSON.stringify(fieldRow)}`);
}

// ---------------------------------------------------------------------------
// 1. Admitted helpers: sum_pairs + reversed-order pair helper
// ---------------------------------------------------------------------------
const ADMITTED_SOURCE = `+++ toml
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

@ public
fn sum_reversed_pairs(signed n) → signed {
    mut signed acc ← 0
    for exclusive n let i {
        let Pair p ← Pair { y ← i * 3 + 2, x ← i * 2 + 1 }
        acc ← acc + p.x * 10 - p.y
    }
    return acc
}

main {
    console.write_line(«sum=§»(sum_pairs(50)))
    console.write_line(«rev=§»(sum_reversed_pairs(50)))
}
`;

function expectedSumPairs(n) {
  return BigInt(n) * BigInt(n);
}

function expectedSumReversed(n) {
  let acc = 0n;
  for (let i = 0n; i < BigInt(n); i += 1n) {
    const x = i * 2n + 1n;
    const y = i * 3n + 2n;
    acc += x * 10n - y;
  }
  return acc;
}

function testAdmittedHelpers() {
  const analysis = analyzePairs(ADMITTED_SOURCE);
  const fnSum = analysis.functions.find((f) => f.name === "sum_pairs");
  const fnRev = analysis.functions.find((f) => f.name === "sum_reversed_pairs");
  assert.ok(fnSum.admitted.some((e) => e.binding_name === "p"));
  assert.ok(fnRev.admitted.some((e) => e.binding_name === "p"));

  const expectedOut = runFaber(ADMITTED_SOURCE);
  const wasm = compileFaberToWasm(ADMITTED_SOURCE);

  assert.equal(runWithHost(instantiateHost, wasm), expectedOut);
  assert.equal(runWithHost(instantiateBrowser, wasm), expectedOut);

  // Verify flat 0 retained struct handles and 0 struct/field imports across repetitions.
  for (const n of [10, 100, 1000]) {
    const inst = instantiateWithCounters(wasm, { label: `admitted(${n})`, onDiagnostic: () => {} });
    assert.equal(inst.exports.sum_pairs(BigInt(n)), expectedSumPairs(n));
    assert.equal(inst.exports.sum_reversed_pairs(BigInt(n)), expectedSumReversed(n));
    const rep = inst.report(`admitted(${n})`);
    assertZeroStructImports(rep, `admitted(${n})`);
    assert.equal(rep.handles.retained, 0, `expected flat 0 retained handles at n=${n}`);
  }

  // Non-flaky timing report (informational only; no threshold assertion).
  const timingSamples = [];
  for (let i = 0; i < 5; i += 1) {
    const inst = instantiateFaber(wasm, { onDiagnostic: () => {} });
    const t0 = performance.now();
    assert.equal(inst.exports.sum_pairs(1000n), expectedSumPairs(1000));
    timingSamples.push(performance.now() - t0);
  }
  timingSamples.sort((a, b) => a - b);
  console.log(
    `[PASS] admitted helpers (sum_pairs, sum_reversed_pairs): ${wasm.byteLength}B, ` +
      `0 struct/field imports, flat 0 handles across n=10/100/1000, ` +
      `median(sum_pairs(1000))=${timingSamples[2].toFixed(3)}ms`,
  );
}

// ---------------------------------------------------------------------------
// 2. Source evaluation order with reversed initializers
// ---------------------------------------------------------------------------
const EVAL_ORDER_SOURCE = `+++ toml
locale = "en"

[routes]
rt = "@demo/rt"

+++ faber
import from "norma:console"

class Pair {
    let signed x
    let signed y
}

fn track(signed tag) → signed {
    return call 'runtime:track' (tag) ↦ signed
}

@ public
fn run_reversed() → signed {
    let Pair p ← Pair { y ← track(1), x ← track(2) }
    return p.x * 100 + p.y
}

main {
    console.write_line(«§»(run_reversed()))
}
`;

function testReversedEvalOrder() {
  const analysis = analyzePairs(EVAL_ORDER_SOURCE);
  const fnRev = analysis.functions.find((f) => f.name === "run_reversed");
  assert.ok(fnRev.admitted.some((e) => e.binding_name === "p" && e.init_slot_0 === 1 && e.init_slot_1 === 0));

  const wasm = compileFaberToWasm(EVAL_ORDER_SOURCE);
  const order = [];
  const diag = [];
  const inst = instantiateWithCounters(wasm, {
    label: "eval_order",
    onDiagnostic: (l) => diag.push(l),
    routes: {
      "runtime:track": (tag) => {
        order.push(tag);
        return tag * 10 + 3;
      },
    },
  });
  const res = inst.exports.run_reversed();
  // y received track(1) = 13 FIRST, x received track(2) = 23 SECOND -> 23 * 100 + 13 = 2313
  assert.deepEqual(order, [1, 2], `expected source eval order [1, 2] (y before x), got ${JSON.stringify(order)}`);
  assert.equal(res, 2313n);

  order.length = 0;
  inst.exports.main();
  assert.deepEqual(order, [1, 2]);
  assert.deepEqual(diag, ["2313"]);

  const rep = inst.report("eval_order");
  assertZeroStructImports(rep, "eval_order");
  assert.equal(rep.handles.retained, 0);
  console.log("[PASS] reversed evaluation order (y evaluated before x; p.x=23, p.y=13; 0 struct/field imports)");
}

// ---------------------------------------------------------------------------
// 3. Fallible initializer expressions (error propagation & short-circuit)
// ---------------------------------------------------------------------------
const FALLIBLE_PARITY_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Pair {
    let signed x
    let signed y
}

fn checked_val(signed tag, signed fail_on) → signed ⇥ string {
    if tag ≡ fail_on {
        throw «boom-§»(tag)
    }
    return tag * 10
}

fn pair_fallible(signed fail_on) → signed ⇥ string {
    let Pair p ← Pair { y ← checked_val(1, fail_on), x ← checked_val(2, fail_on) }
    return p.x * 100 + p.y
}

fn run_case(signed fail_on) → string {
    do {
        return «ok:§»(pair_fallible(fail_on))
    } catch err {
        return «err:§»(err)
    }
}

main {
    console.write_line(run_case(0))
    console.write_line(run_case(1))
    console.write_line(run_case(2))
}
`;

const FALLIBLE_ORDER_SOURCE = `+++ toml
locale = "en"

[routes]
rt = "@demo/rt"

+++ faber
import from "norma:console"

class Pair {
    let signed x
    let signed y
}

fn track(signed tag) → signed {
    return call 'runtime:track' (tag) ↦ signed
}

fn checked_track(signed tag, signed fail_on) → signed ⇥ string {
    let signed v ← track(tag)
    if tag ≡ fail_on {
        throw «boom-§»(tag)
    }
    return v
}

fn pair_fallible(signed fail_on) → signed ⇥ string {
    let Pair p ← Pair { y ← checked_track(1, fail_on), x ← checked_track(2, fail_on) }
    return p.x * 100 + p.y
}

@ public
fn run_case(signed fail_on) → string {
    do {
        return «ok:§»(pair_fallible(fail_on))
    } catch err {
        return «err:§»(err)
    }
}

main {
    console.write_line(run_case(0))
    console.write_line(run_case(1))
    console.write_line(run_case(2))
}
`;

function testFallibleInitializers() {
  // Confirm analyze-pairs admits `p` in `pair_fallible` in both snippets.
  for (const [label, src] of [
    ["parity", FALLIBLE_PARITY_SOURCE],
    ["order", FALLIBLE_ORDER_SOURCE],
  ]) {
    const an = analyzePairs(src);
    const fn = an.functions.find((f) => f.name === "pair_fallible");
    assert.ok(
      fn.admitted.some((e) => e.binding_name === "p" && e.init_slot_0 === 1 && e.init_slot_1 === 0),
      `expected pair_fallible.p admitted (${label}), got ${JSON.stringify(fn)}`,
    );
  }

  // Exact parity against `faber run` on host.mjs and browser.mjs.
  const expected = runFaber(FALLIBLE_PARITY_SOURCE);
  assert.equal(expected, "ok:2010\nerr:boom-1\nerr:boom-2\n");
  const parityWasm = compileFaberToWasm(FALLIBLE_PARITY_SOURCE);
  assert.equal(runWithHost(instantiateHost, parityWasm), expected);
  assert.equal(runWithHost(instantiateBrowser, parityWasm), expected);
  const parityInst = instantiateWithCounters(parityWasm, { label: "fallible_parity", onDiagnostic: () => {} });
  parityInst.exports.main();
  assertZeroStructImports(parityInst.report("fallible_parity"), "fallible_parity");

  // Observable short-circuit verification: when init_expr_0 fails, init_expr_1 MUST NOT execute.
  const orderWasm = compileFaberToWasm(FALLIBLE_ORDER_SOURCE);
  const calls = [];
  const diag = [];
  const orderInst = instantiateWithCounters(orderWasm, {
    label: "fallible_order",
    onDiagnostic: (l) => diag.push(l),
    routes: {
      "runtime:track": (tag) => {
        calls.push(tag);
        return tag * 10;
      },
    },
  });
  orderInst.exports.main();
  assert.deepEqual(diag, ["ok:2010", "err:boom-1", "err:boom-2"]);
  // Case 0: [1, 2], Case 1: [1] (second NOT called!), Case 2: [1, 2]
  assert.deepEqual(calls, [1, 2, 1, 1, 2], `unexpected initializer call trace: ${JSON.stringify(calls)}`);
  assertZeroStructImports(orderInst.report("fallible_order"), "fallible_order");
  console.log("[PASS] fallible initializers (admitted, ok/fail-first/fail-second match faber run, short-circuit proven, 0 struct/field imports)");
}

// ---------------------------------------------------------------------------
// 4. Negative cases remain host-backed and match `faber run` parity
// ---------------------------------------------------------------------------
const NEGATIVE_CASES_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

class Pair {
    let signed x
    let signed y
}

class MutPair {
    mut signed x
    let signed y
}

fn fail_add(signed x) → signed ⇥ string {
    if x ≺ 0 {
        throw "neg"
    }
    return x + 1
}

fn alias_case(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    let Pair q ← p
    return q.x * 10 + q.y
}

fn mut_bind_case(signed a, signed b) → signed {
    mut Pair p ← Pair { x ← a, y ← b }
    p ← Pair { x ← b, y ← a }
    return p.x * 10 + p.y
}

fn mut_field_case(signed a, signed b) → signed {
    mut MutPair mp ← MutPair { x ← a, y ← b }
    mp.x ← mp.x + 5
    return mp.x * 10 + mp.y
}

fn ret_pair(signed a, signed b) → Pair {
    let Pair p ← Pair { x ← a, y ← b }
    return p
}

fn take_pair(Pair p) → signed {
    return p.x * 10 + p.y
}

fn call_arg_case(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    return take_pair(p)
}

fn recovery_case(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    mut signed out ← 0
    do {
        out ← fail_add(p.x)
    } catch err {
        let _ ? ← err
        out ← -1
    }
    return out + p.y
}

fn for_filter_call_case(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    mut signed acc ← 0
    for range 0 ‥ 3 let i if take_pair(p) ≻ 0 {
        acc ← acc + i
    }
    return acc
}

main {
    console.write_line(«alias=§»(alias_case(2, 7)))
    console.write_line(«mut_bind=§»(mut_bind_case(2, 7)))
    console.write_line(«mut_field=§»(mut_field_case(2, 7)))
    let Pair r ← ret_pair(3, 4)
    console.write_line(«ret=§:§»(r.x, r.y))
    console.write_line(«call=§»(call_arg_case(5, 6)))
    console.write_line(«rec_ok=§»(recovery_case(4, 9)))
    console.write_line(«rec_err=§»(recovery_case(-1, 9)))
    console.write_line(«filt_pos=§»(for_filter_call_case(1, 2)))
    console.write_line(«filt_neg=§»(for_filter_call_case(-5, 0)))
}
`;

function testNegativeCases() {
  const analysis = analyzePairs(NEGATIVE_CASES_SOURCE);
  for (const fn of analysis.functions) {
    assert.equal(fn.admitted.length, 0, `expected zero admitted pairs in negative case ${fn.name}, got ${JSON.stringify(fn.admitted)}`);
  }

  const expected = runFaber(NEGATIVE_CASES_SOURCE);
  const wasm = compileFaberToWasm(NEGATIVE_CASES_SOURCE);
  assert.equal(runWithHost(instantiateHost, wasm), expected);
  assert.equal(runWithHost(instantiateBrowser, wasm), expected);

  const inst = instantiateWithCounters(wasm, { label: "negative_cases", onDiagnostic: () => {} });
  inst.exports.main();
  const rep = inst.report("negative_cases");
  assert.ok(rep.dynamicCategories.structCreation > 0, "expected host-backed structCreation for negative cases");
  assert.ok(rep.dynamicCategories.fieldReads > 0, "expected host-backed fieldReads for negative cases");
  assert.ok((rep.handles.byKind.struct ?? 0) > 0, "expected struct handles for negative cases");
  console.log(
    `[PASS] negative cases (alias, mut bind, mut field, return, call arg, do/catch): ` +
      `exact parity on host.mjs & browser.mjs, structCreation=${rep.dynamicCategories.structCreation}, ` +
      `fieldReads=${rep.dynamicCategories.fieldReads}, structHandles=${rep.handles.byKind.struct}`,
  );
}

// ---------------------------------------------------------------------------
// 5. Record crossing a host boundary alongside an elided pair in same module
// ---------------------------------------------------------------------------
const HOST_BOUNDARY_SOURCE = `+++ toml
locale = "en"

[routes]
svc = "@demo/svc"

+++ faber
import from "norma:console"

class Pair {
    let signed x
    let signed y
}

fn identity_pair(Pair p) → Pair {
    return p
}

@ public
fn elided_local_sum(signed n) → signed {
    mut signed acc ← 0
    for exclusive n let i {
        let Pair p ← Pair { x ← i, y ← i + 1 }
        acc ← acc + p.x + p.y
    }
    return acc
}

@ public
fn elided_pair_fields_to_host(signed a, signed b) → signed {
    let Pair p ← Pair { y ← b, x ← a }
    let signed host_score ← call 'runtime:inspect_pair' ([p.x, p.y]) ↦ signed
    return host_score + p.x + p.y
}

@ public
fn host_backed_pair_to_host(signed a, signed b) → signed {
    let Pair p ← Pair { x ← a, y ← b }
    let Pair q ← identity_pair(p)
    let signed host_score ← call 'runtime:inspect_pair' ([q.x, q.y]) ↦ signed
    return host_score + q.x + q.y
}

@ answer 'svc:compute'
fn on_compute(signed n) → signed {
    return elided_local_sum(n) + elided_pair_fields_to_host(n, n + 2) + host_backed_pair_to_host(n + 1, n + 3)
}

main {
    console.write_line(«elided=§»(elided_local_sum(10)))
    console.write_line(«fields=§»(elided_pair_fields_to_host(3, 5)))
    console.write_line(«backed=§»(host_backed_pair_to_host(4, 6)))
}
`;

function testHostBoundaryRecord() {
  const analysis = analyzePairs(HOST_BOUNDARY_SOURCE);
  const fnElided = analysis.functions.find((f) => f.name === "elided_local_sum");
  const fnFields = analysis.functions.find((f) => f.name === "elided_pair_fields_to_host");
  const fnBacked = analysis.functions.find((f) => f.name === "host_backed_pair_to_host");
  assert.ok(fnElided.admitted.some((e) => e.binding_name === "p"));
  assert.ok(fnFields.admitted.some((e) => e.binding_name === "p" && e.init_slot_0 === 1 && e.init_slot_1 === 0));
  assert.equal(fnBacked.admitted.length, 0, "pair crossing identity_pair call must NOT be elided");

  const wasm = compileFaberToWasm(HOST_BOUNDARY_SOURCE);
  const seen = [];
  const makeRoutes = (tag) => ({
    "runtime:inspect_pair": (pairVals) => {
      assert.ok(Array.isArray(pairVals) && pairVals.length === 2, "expected [x, y] crossing host boundary");
      const [x, y] = pairVals;
      seen.push(`${tag}:${x},${y}`);
      return x * 100 + y;
    },
  });

  const inst = instantiateWithCounters(wasm, {
    label: "host_boundary:root",
    onDiagnostic: () => {},
    routes: makeRoutes("root"),
  });

  // Step 1: calling elided_local_sum alone must allocate ZERO struct handles!
  assert.equal(inst.exports.elided_local_sum(25n), expectedSumPairs(25));
  const repElidedOnly = inst.report("host_boundary:elided_only");
  assert.equal(repElidedOnly.dynamicCategories.structCreation, 0);
  assert.equal(repElidedOnly.dynamicCategories.fieldReads, 0);
  assert.equal(repElidedOnly.handles.byKind.struct ?? 0, 0);

  // Step 2: elided pair whose fields cross the host route still allocates ZERO struct handles!
  // 3 * 100 + 5 + 3 + 5 = 313
  assert.equal(inst.exports.elided_pair_fields_to_host(3n, 5n), 313n);
  assert.deepEqual(seen, ["root:3,5"]);
  const repFields = inst.report("host_boundary:fields_only");
  assert.equal(repFields.dynamicCategories.structCreation, 0);
  assert.equal(repFields.dynamicCategories.fieldReads, 0);
  assert.equal(repFields.handles.byKind.struct ?? 0, 0);

  // Step 3: host-backed pair allocates 1 struct handle and reads fields through host imports.
  // 4 * 100 + 6 + 4 + 6 = 416
  assert.equal(inst.exports.host_backed_pair_to_host(4n, 6n), 416n);
  assert.deepEqual(seen, ["root:3,5", "root:4,6"]);
  const repAfterBacked = inst.report("host_boundary:after_backed");
  assert.equal(repAfterBacked.dynamicCategories.structCreation, 1);
  assert.equal(repAfterBacked.dynamicCategories.fieldReads, 4);
  assert.equal(repAfterBacked.handles.byKind.struct, 1);

  // Step 4: two isolated sessions on the same compiled instance both invoke @ answer 'svc:compute'.
  const sessA = inst.createSession({ label: "host_boundary:A", onDiagnostic: () => {}, routes: makeRoutes("A") });
  const sessB = inst.createSession({ label: "host_boundary:B", onDiagnostic: () => {}, routes: makeRoutes("B") });
  // n=4: elided_local_sum(4)=16, fields(4,6)=406+10=416, backed(5,7)=507+12=519 -> 951
  assert.equal(sessA.answer("svc:compute", "4"), "951");
  // n=6: elided_local_sum(6)=36, fields(6,8)=608+14=622, backed(7,9)=709+16=725 -> 1383
  assert.equal(sessB.answer("svc:compute", "6"), "1383");
  assert.deepEqual(seen, ["root:3,5", "root:4,6", "A:4,6", "A:5,7", "B:6,8", "B:7,9"]);
  assert.equal(sessA.report("A").handles.byKind.struct, 1);
  assert.equal(sessB.report("B").handles.byKind.struct, 1);

  // Also verify host.mjs & browser.mjs execute main() identically with host route installed.
  const outHost = runWithHost(instantiateHost, wasm, makeRoutes("host"));
  const outBrowser = runWithHost(instantiateBrowser, wasm, makeRoutes("browser"));
  assert.equal(outHost, "elided=100\nfields=313\nbacked=416\n");
  assert.equal(outBrowser, outHost);
  console.log("[PASS] host-boundary record + elided pair in same module (root + 2 isolated sessions + host.mjs & browser.mjs)");
}

export function runPairElisionRuntimeSuite() {
  testAdmittedHelpers();
  testReversedEvalOrder();
  testFallibleInitializers();
  testNegativeCases();
  testHostBoundaryRecord();
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  runPairElisionRuntimeSuite();
  process.stdout.write("[PASS] pair elision runtime suite (#245): all checks passed\n");
}
