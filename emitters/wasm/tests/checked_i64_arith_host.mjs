#!/usr/bin/env node
// Runtime parity, overflow, eval-order, session-isolation, and host-counter tests
// for overflow-checked pure-Wasm i64 add/sub narrowing (#260).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";
import { instantiateFaber as instantiateHost } from "../runtime/host.mjs";
import { instantiateFaber as instantiateBrowser } from "../runtime/browser.mjs";
import { compileFaberToWasm, instantiateWithCounters } from "./host_counters.mjs";
import { runMemoryProbe } from "./memory_probe.mjs";

const FABER = process.env.FABER ?? "faber";
const I64_MAX = 9223372036854775807n;
const I64_MIN = -9223372036854775808n;

const PARITY_SOURCE = `+++ toml
locale = "en"

+++ faber
import from "norma:console"

@ public
fn add2(signed a, signed b) → signed {
    return a + b
}

@ public
fn sub2(signed a, signed b) → signed {
    return a - b
}

@ public
fn add_sub_3(signed a, signed b, signed c) → signed {
    return (a + b) - c
}

@ public
fn sub_add_3(signed a, signed b, signed c) → signed {
    return (a - b) + c
}

@ public
fn caught_add(signed a, signed b) → signed {
    mut signed res ← -111
    do {
        let signed s ← (a + b) ↦ signed
        res ← s
    } catch err {
        res ← -777
    }
    return res
}

@ public
fn caught_sub(signed a, signed b) → signed {
    mut signed res ← -111
    do {
        let signed d ← (a - b) ↦ signed
        res ← d
    } catch err {
        res ← -888
    }
    return res
}

@ public
fn default_add(signed a, signed b, signed fb) → signed {
    return (a + b) ↦ signed ⊥ fb
}

@ public
fn default_sub(signed a, signed b, signed fb) → signed {
    return (a - b) ↦ signed ⊥ fb
}

@ public
fn tight_loop(signed n) → signed {
    mut signed acc ← 0
    for exclusive n let i {
        let signed s ← acc + i
        acc ← s - 1
    }
    return acc
}

@ public
fn eval_order_check(mut list<signed> log, signed max_v, signed min_v) → signed {
    let signed a ← track(mut log, 1, 10) + track(mut log, 2, 20)
    let signed b ← track(mut log, 3, 50) - track(mut log, 4, 8)
    mut signed c ← 0
    do {
        let signed ov ← (track(mut log, 10, max_v) + track(mut log, 20, 1)) ↦ signed
        c ← ov
    } catch err {
        c ← -10
    }
    mut signed d ← 0
    do {
        let signed ov ← (track(mut log, 30, min_v) - track(mut log, 40, 1)) ↦ signed
        d ← ov
    } catch err {
        d ← -20
    }
    let signed e ← (track(mut log, 50, max_v) + track(mut log, 60, 1)) ↦ signed ⊥ -999
    let signed f ← (track(mut log, 70, min_v) - track(mut log, 80, 1)) ↦ signed ⊥ -555
    return a + b + c + d + e + f
}

fn track(mut list<signed> log, signed tag, signed value) → signed {
    log.append(tag)
    return value
}

@ public
fn nested_inner_overflow(signed a, signed b) → signed {
    return caught_add(a, b)
}

@ public
fn nested_outer(signed x, signed max_v) → signed {
    let signed left ← x + 10
    let signed mid ← nested_inner_overflow(max_v, 1)
    let signed right ← left - 3
    return right + mid
}

main {
    let signed max_v ← 9223372036854775807
    let signed min_v ← -9223372036854775808
    # Normal + boundary values
    console.write_line(«add=§,§,§,§,§,§»(
        add2(10, 20),
        add2(-15, 7),
        add2(max_v, 0),
        add2(min_v, 0),
        add2(max_v, -1),
        add2(min_v, 1)
    ))
    console.write_line(«add2=§,§,§»(
        add2(0, max_v),
        add2(0, min_v),
        add2(min_v, max_v)
    ))
    console.write_line(«sub=§,§,§,§,§,§»(
        sub2(50, 8),
        sub2(max_v, 0),
        sub2(min_v, 0),
        sub2(min_v, -1),
        sub2(0, max_v),
        sub2(-1, max_v)
    ))
    console.write_line(«sub2=§,§,§»(
        sub2(min_v, min_v),
        sub2(max_v, max_v),
        sub2(max_v, 1)
    ))
    # Multi-term widened arithmetic MUST NOT falsely trap
    console.write_line(«multi=§,§,§,§,§»(
        add_sub_3(max_v, 1, 1),
        sub_add_3(min_v, 1, 1),
        add_sub_3(max_v, max_v, max_v),
        add_sub_3(min_v, min_v, min_v),
        sub_add_3(0, min_v, -1)
    ))
    # Caught overflow via do/catch
    console.write_line(«catch_add=§,§,§,§,§»(
        caught_add(max_v, 1),
        caught_add(min_v, -1),
        caught_add(max_v, max_v),
        caught_add(min_v, min_v),
        caught_add(10, 32)
    ))
    console.write_line(«catch_sub=§,§,§,§,§,§»(
        caught_sub(min_v, 1),
        caught_sub(max_v, -1),
        caught_sub(0, min_v),
        caught_sub(min_v, max_v),
        caught_sub(max_v, min_v),
        caught_sub(50, 8)
    ))
    # Overflow fallback via ⊥
    console.write_line(«def=§,§,§,§»(
        default_add(max_v, 1, 91),
        default_add(10, 20, 91),
        default_sub(min_v, 1, 92),
        default_sub(50, 8, 92)
    ))
    # Tight loop
    console.write_line(«loop=§»(tight_loop(100)))
    # Side-effecting operand evaluation order & single-eval on overflow
    mut list<signed> log ← []
    let signed ev ← eval_order_check(mut log, max_v, min_v)
    console.write_line(«eval=§ len=§»(ev, log.length()))
    for from log let t {
        console.write_line(«tag=§»(t))
    }
    # Nested call with inner caught overflow
    console.write_line(«nested=§»(nested_outer(5, max_v)))
}
`;

function runFaberRef(source) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-checked-i64-"));
  try {
    const fabPath = path.join(tmpDir, "case.fab");
    fs.writeFileSync(fabPath, source, "utf8");
    return spawnSync(FABER, ["run", fabPath], { encoding: "utf8" });
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function runWasmMain(instantiate, wasmBytes) {
  const lines = [];
  const { exports } = instantiate(wasmBytes, { onDiagnostic: (l) => lines.push(l) });
  (exports.incipit ?? exports.main)();
  return lines.join("\n") + (lines.length ? "\n" : "");
}

function wideHelperDynamicCalls(report) {
  let total = 0;
  const byName = {};
  for (const row of report.imports) {
    if (row.name.startsWith("__faber_rt_v1_wide_")) {
      byName[row.name] = row.dynamicCalls;
      total += row.dynamicCalls;
    }
  }
  return { total, byName };
}

function testParityAndEvalOrder(wasmBytes) {
  const ref = runFaberRef(PARITY_SOURCE);
  assert.equal(ref.status, 0, `faber run failed:\n${ref.stderr}\n${ref.stdout}`);
  const expected = ref.stdout;

  const outHost = runWasmMain(instantiateHost, wasmBytes);
  const outBrowser = runWasmMain(instantiateBrowser, wasmBytes);
  assert.equal(outHost, expected, `host.mjs mismatch:\nGOT:\n${outHost}\nEXP:\n${expected}`);
  assert.equal(outBrowser, expected, `browser.mjs mismatch:\nGOT:\n${outBrowser}\nEXP:\n${expected}`);

  // Confirm exact expected tags (single evaluation in source order, even on overflow).
  const tags = expected
    .trim()
    .split("\n")
    .filter((l) => l.startsWith("tag="))
    .map((l) => l.slice(4));
  assert.deepEqual(tags, ["1", "2", "3", "4", "10", "20", "30", "40", "50", "60", "70", "80"]);
}

function testUncaughtOverflow(wasmBytes) {
  const cases = [
    ["add2", I64_MAX, 1n],
    ["add2", I64_MIN, -1n],
    ["add2", I64_MAX, I64_MAX],
    ["add2", I64_MIN, I64_MIN],
    ["sub2", I64_MIN, 1n],
    ["sub2", I64_MAX, -1n],
    ["sub2", 0n, I64_MIN],
    ["sub2", I64_MIN, I64_MAX],
    ["sub2", I64_MAX, I64_MIN],
  ];
  for (const [label, instantiate] of [
    ["host.mjs", instantiateHost],
    ["browser.mjs", instantiateBrowser],
  ]) {
    const { exports } = instantiate(wasmBytes, { onDiagnostic: () => {} });
    for (const [fn, a, b] of cases) {
      assert.throws(
        () => exports[fn](a, b),
        (err) => err instanceof RangeError && /integer out of range/.test(err.message),
        `${label}: expected RangeError for ${fn}(${a}, ${b})`,
      );
    }
  }
}

function testHostCountersAndNoWideCalls(wasmBytes) {
  const inst = instantiateWithCounters(wasmBytes, { label: "checked_i64:tight_loop", routes: {} });
  const sess = inst.createSession({ label: "checked_i64:tight_loop" });
  const got = sess.withSession(() => sess.exports.tight_loop(1000n));
  // Each step: acc = (acc + i) - 1, so final = sum(0..999) - 1000 = 499500 - 1000 = 498500
  assert.equal(got, 498500n);
  const report = sess.report("checked_i64:tight_loop");
  const wide = wideHelperDynamicCalls(report);
  assert.equal(wide.total, 0, `expected 0 wide_* calls in tight_loop, got ${JSON.stringify(wide)}`);
  assert.equal(report.dynamicCategories.numericHelpers ?? 0, 0);

  // Confirm implicit `let int` store also executes 0 wide_* calls on non-overflow and triggers cold path on overflow.
  const sessAdd = inst.createSession({ label: "checked_i64:implicit_add" });
  assert.equal(sessAdd.withSession(() => sessAdd.exports.add2(10n, 32n)), 42n);
  assert.equal(wideHelperDynamicCalls(sessAdd.report("checked_i64:implicit_add")).total, 0);

  // Confirm cold path DOES hit wide_* only when overflowing.
  const sessOv = inst.createSession({ label: "checked_i64:caught_overflow" });
  const ovRes = sessOv.withSession(() => sessOv.exports.caught_add(I64_MAX, 1n));
  assert.equal(ovRes, -777n);
  const ovReport = sessOv.report("checked_i64:caught_overflow");
  const ovWide = wideHelperDynamicCalls(ovReport);
  assert.equal(ovWide.byName.__faber_rt_v1_wide_int, 2);
  assert.equal(ovWide.byName.__faber_rt_v1_wide_op, 1);
  assert.equal(ovWide.byName.__faber_rt_v1_wide_narrow, 1);

  // Verify memory_probe #246: no-alias executes 0 numericHelpers; with-alias only the 3-term return expression.
  const probe = runMemoryProbe({ batches: 4, listLen: 1024, mode: "both" });
  const noAlias = probe.results.find((r) => r.mode === "no-alias");
  const withAlias = probe.results.find((r) => r.mode === "with-alias");
  assert.equal(noAlias.liveSession.numericHelpers, 0, "expected 0 numericHelpers in memory_probe no-alias");
  assert.equal(withAlias.liveSession.numericHelpers, 6, "expected only 6 numericHelpers (3-term return) in with-alias");
}

function testSessionIsolation(wasmBytes) {
  const inst = instantiateWithCounters(wasmBytes, { label: "checked_i64:sessions", routes: {} });
  const sessA = inst.createSession({ label: "session-a" });
  const sessB = inst.createSession({ label: "session-b" });

  // Interleave caught overflow, uncaught overflow, and normal calls across sessions.
  assert.equal(sessA.withSession(() => sessA.exports.caught_add(I64_MAX, 1n)), -777n);
  assert.equal(sessB.withSession(() => sessB.exports.add2(I64_MAX, 0n)), I64_MAX);
  assert.throws(
    () => sessA.withSession(() => sessA.exports.sub2(I64_MIN, 1n)),
    (err) => err instanceof RangeError && /integer out of range/.test(err.message),
  );
  assert.equal(sessB.withSession(() => sessB.exports.sub2(-1n, I64_MAX)), I64_MIN);
  assert.equal(sessA.withSession(() => sessA.exports.nested_outer(5n, I64_MAX)), -765n);
  assert.equal(sessB.withSession(() => sessB.exports.add_sub_3(I64_MAX, 1n, 1n)), I64_MAX);

  const reportB = sessB.report("session-b");
  // Session B ran add2, sub2 (both fused, 0 wide_*), plus 3-term add_sub_3 (6 wide_* calls).
  assert.equal(wideHelperDynamicCalls(reportB).total, 6);
}

export function runCheckedI64ArithSuite() {
  const wasmBytes = compileFaberToWasm(PARITY_SOURCE);
  testParityAndEvalOrder(wasmBytes);
  testUncaughtOverflow(wasmBytes);
  testHostCountersAndNoWideCalls(wasmBytes);
  testSessionIsolation(wasmBytes);
  return { wasmBytes: wasmBytes.byteLength };
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  const res = runCheckedI64ArithSuite();
  process.stdout.write(
    `[PASS] checked i64 add/sub (#260): wasm=${res.wasmBytes}B (parity on faber run/host.mjs/browser.mjs, boundaries, multi-term non-trap, caught+uncaught overflow, ⊥ defaults, single-eval source order, 0 wide_* hot-path calls, memory_probe no-alias=0, isolated sessions)\n`,
  );
}
