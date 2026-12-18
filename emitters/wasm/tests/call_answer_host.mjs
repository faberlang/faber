#!/usr/bin/env node
// Verification for `call 'route'` and `@ answer 'route'` lowering in `faber-emit-wasm`.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { instantiateFaber, instantiateFaberAsync } from "../runtime/core.mjs";

const FABER = process.env.FABER || "faber";
const PLUGIN = process.env.FABER_EMIT_WASM_BIN || process.env.WASM_PLUGIN || "faber-emit-wasm";

function compileFaberToWasm(source) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-wasm-route-"));
  const fabPath = path.join(tmpDir, "prog.fab");
  fs.writeFileSync(fabPath, source, "utf8");
  const hir = spawnSync(FABER, ["emit", "--target", "hir", fabPath], { encoding: null });
  if (hir.status !== 0) {
    throw new Error(`faber emit --target hir failed:\n${hir.stderr.toString("utf8")}`);
  }
  const em = spawnSync(PLUGIN, ["emit", "-"], { input: hir.stdout, encoding: null });
  if (em.status !== 0) {
    throw new Error(`faber-emit-wasm emit failed:\n${em.stderr.toString("utf8")}`);
  }
  return em.stdout;
}

const programSource = `+++ toml
locale = "en"

[routes]
salutatio = "@demo/salutatio"
math = "@demo/math"
check = "@demo/check"
counter = "@demo/counter"
verify = "@demo/verify"

+++ faber
fn host_set_text(string id, string value) → void {
    return call 'runtime:dom_text_set' ([id, value]) ↦ void
}

fn host_get_int(string key) → int {
    return call 'runtime:state_get_int' (key) ↦ int
}

fn host_set_int(string key, int val) → void {
    return call 'runtime:state_set_int' ([key, «§»(val)]) ↦ void
}

fn host_http_send(string url, string method, string body, string done_route) → void {
    return call 'runtime:http_send' ([url, method, body, done_route]) ↦ void
}

@ answer 'salutatio:saluta'
fn on_saluta(string name) → string {
    return «salve §»(name)
}

@ answer 'math:double'
fn on_double(int x) → int {
    return x * 2
}

@ answer 'check:ok'
fn on_check(string s) → bool {
    return s ≡ "yes"
}

@ answer 'counter:inc'
fn on_inc(int delta) → void {
    let int next ← host_get_int("count") + delta
    host_set_int("count", next)
    host_set_text("#count", «§»(next))
}

@ answer 'counter:reset'
fn on_reset() → void {
    host_set_int("count", 0)
    host_set_text("#count", "0")
}

@ answer 'verify:start'
fn on_verify_start(string run_id) → void {
    host_http_send(«/api/runs/§/verify»(run_id), "POST", "sig", "verify:done")
}

@ answer 'verify:done'
fn on_verify_done(string body) → void {
    host_set_text("#status", body)
}

@ public
fn run_all() → string {
    # 1. Direct in-module @ answer call (zero host round-trip)
    let string direct ← call 'salutatio:saluta' ("munde") ↦ string
    # 2. Built-in runtime:echo
    let string echoed ← call 'runtime:echo' ("ping") ↦ string
    # 3. Typed host calls (float, bool, list<string>, list<int>)
    let float f ← call 'runtime:half' (9.0) ↦ float
    let bool b ← call 'runtime:negate' (false) ↦ bool
    let list<string> strs ← call 'runtime:tags' (["a", "b"]) ↦ list<string>
    let list<int> nums ← call 'runtime:bump' ([10, 20]) ↦ list<int>
    mut string bstr ← "false"

    if b {
        bstr ← "true"
    }

    let string p1 ← «§|§»(direct, echoed)
    let string p2 ← «§|§»(«§»(f), bstr)
    let string p3 ← «§|§»(strs.length(), nums[0] + nums[1])
    return «§|§|§»(p1, p2, p3)
}

@ public
fn call_missing() → void {
    return call 'runtime:nope' ("x") ↦ void
}

main {
    host_set_int("count", 0)
    host_set_text("#count", "0")
}
`;

const wasmBytes = compileFaberToWasm(programSource);

// 1. Synchronous instantiateFaber test
const dom = new Map();
const state = new Map();
const pending = [];

const routes = (answer) => ({
  "runtime:dom_text_set": ([id, value]) => {
    dom.set(id, value);
  },
  "runtime:state_get_int": (key) => state.get(key) ?? 0,
  "runtime:state_set_int": ([key, val]) => {
    state.set(key, Number.parseInt(val, 10) || 0);
  },
  "runtime:half": (n) => n / 2,
  "runtime:negate": (b) => !b,
  "runtime:tags": (arr) => [...arr, "c"],
  "runtime:bump": (arr) => arr.map((x) => x + 1),
  "runtime:http_send": ([url, method, body, doneRoute]) => {
    pending.push(
      Promise.resolve().then(() => {
        answer(doneRoute, `${method} ${url} (${body}) => verified`);
      }),
    );
  },
});

const inst = instantiateFaber(wasmBytes, { routes });
inst.exports.main();
assert.equal(dom.get("#count"), "0");

// Direct in-module call + typed host routes
const summary = inst.texts.read(inst.exports.run_all());
assert.equal(summary, "salve munde|ping|4.5|true|3|32");

// Host -> Wasm @ answer dispatch
assert.equal(inst.answer("salutatio:saluta", "roma"), "salve roma");
assert.equal(inst.answer("math:double", "21"), "42");
assert.equal(inst.answer("check:ok", "yes"), "true");
assert.equal(inst.answer("check:ok", "no"), "false");
assert.equal(inst.answer("missing:route", "x"), undefined);

// Stateful DOM interaction via @ answer -> call 'runtime:*'
assert.equal(inst.answer("counter:inc", "2"), "");
assert.equal(dom.get("#count"), "2");
assert.equal(inst.answer("counter:inc", "3"), "");
assert.equal(dom.get("#count"), "5");
assert.equal(inst.answer("counter:reset"), "");
assert.equal(dom.get("#count"), "0");

// Non-blocking async fetch via call 'runtime:http_send' -> Promise -> answer('verify:done')
inst.answer("verify:start", "run-42");
assert.equal(dom.get("#status"), undefined);
await Promise.all(pending);
assert.equal(dom.get("#status"), "POST /api/runs/run-42/verify (sig) => verified");

// Fail-closed unregistered route
assert.throws(() => inst.exports.call_missing(), /host route not implemented: runtime:nope/);

// 2. Async instantiateFaberAsync test (main-thread browser path for >4KB modules)
const domAsync = new Map();
const asyncInst = await instantiateFaberAsync(wasmBytes, {
  routes: {
    "runtime:dom_text_set": ([id, value]) => domAsync.set(id, value),
    "runtime:state_get_int": () => 0,
    "runtime:state_set_int": () => {},
  },
});
asyncInst.exports.main();
assert.equal(domAsync.get("#count"), "0");
assert.equal(asyncInst.answer("salutatio:saluta", "async"), "salve async");

// 3. Warm instance reuse via createSession(): interleaved routes, diagnostics, deferred async callbacks, and host preservation
const domA = new Map();
const stateA = new Map();
const pendingA = [];
const diagA = [];
const domB = new Map();
const stateB = new Map();
const pendingB = [];
const diagB = [];

const makeSessionRoutes = (d, s, p) => (ans) => ({
  "runtime:dom_text_set": ([id, value]) => d.set(id, value),
  "runtime:state_get_int": (key) => s.get(key) ?? 0,
  "runtime:state_set_int": ([key, val]) => s.set(key, Number.parseInt(val, 10) || 0),
  "runtime:http_send": ([url, method, body, doneRoute]) => {
    p.push(Promise.resolve().then(() => ans(doneRoute, `${method} ${url} (${body}) => verified`)));
  },
});

const sessA = inst.createSession({ routes: makeSessionRoutes(domA, stateA, pendingA), onDiagnostic: (l) => diagA.push(l) });
const sessB = inst.createSession({ routes: makeSessionRoutes(domB, stateB, pendingB), onDiagnostic: (l) => diagB.push(l) });

assert.equal(sessA.answer("counter:inc", "2"), "");
assert.equal(sessB.answer("counter:inc", "5"), "");
assert.equal(sessA.answer("counter:inc", "3"), "");
assert.equal(stateA.get("count"), 5);
assert.equal(stateB.get("count"), 5);
assert.equal(domA.get("#count"), "5");
assert.equal(domB.get("#count"), "5");
assert.equal(state.get("count"), 0, "base host state unaffected by sessions");

sessA.answer("verify:start", "run-a");
sessB.answer("verify:start", "run-b");
await Promise.all([...pendingA, ...pendingB]);
assert.equal(domA.get("#status"), "POST /api/runs/run-a/verify (sig) => verified");
assert.equal(domB.get("#status"), "POST /api/runs/run-b/verify (sig) => verified");
assert.equal(dom.get("#status"), "POST /api/runs/run-42/verify (sig) => verified", "base host DOM unaffected");
assert.equal(inst.answer("salutatio:saluta", "host"), "salve host", "base host.answer still works afterwards");
assert.notEqual(sessA.texts, sessB.texts);
assert.notEqual(sessA.handles, sessB.handles);
assert.equal(diagA.length, 0);
assert.equal(diagB.length, 0);

// 4. Bodiless `answer ... external` host contracts + `list<float>` route openers/results
const externalContractSource = `+++ toml
locale = "en"

[routes]
windows = "@faberlang/windows"

+++ faber
answer 'windows:os/env' (string key) external → string
answer 'windows:game/submit_frame' (list<float> cmds) external → void
answer 'windows:game/read_input' () external → list<float>

@ public
fn step_game(float x, float y) → string {
    let string tag ← call 'windows:os/env' ("GAME_TAG") ⊥ "none"
    let list<float> inp ← call 'windows:game/read_input' ⊥ []
    let float nx ← x + inp[0]
    let float ny ← y + inp[1]
    let float dist ← nx.hypot(ny)
    call 'windows:game/submit_frame' ([nx, ny, dist]) ⊥ pass
    return «§:§»(tag, dist)
}
`;

const extWasm = compileFaberToWasm(externalContractSource);
let submittedFrame = null;
let inputPayload = new Float32Array([3, 4]);
const extInst = instantiateFaber(extWasm, {
  routes: {
    "@faberlang/windows:os/env": (key) => (key === "GAME_TAG" ? "arena" : ""),
    "@faberlang/windows:game/read_input": () => inputPayload,
    "@faberlang/windows:game/submit_frame": (cmds) => {
      submittedFrame = cmds;
    },
  },
});
const extRes = extInst.texts.read(extInst.exports.step_game(0.0, 0.0));
assert.equal(extRes, "arena:5.0");
assert.deepEqual(submittedFrame, [3, 4, 5]);

// Also verify Float64Array and plain JS Array payloads for list<float> routes
inputPayload = new Float64Array([6, 8]);
assert.equal(extInst.texts.read(extInst.exports.step_game(0.0, 0.0)), "arena:10.0");
assert.deepEqual(submittedFrame, [6, 8, 10]);

inputPayload = [5.0, 12.0];
assert.equal(extInst.texts.read(extInst.exports.step_game(0.0, 0.0)), "arena:13.0");
assert.deepEqual(submittedFrame, [5, 12, 13]);

console.log("[PASS] call/answer routes: in-module direct, host typed openers/results, external contracts, list<float> routes, async callback, fail-closed, instantiateFaberAsync, createSession");
