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

// A typed host-route result must describe decimal elements as i32 handles.
const decimalRouteWasm = compileFaberToWasm(`+++ toml
locale = "en"

+++ faber
@ public
fn decimal_route() → list<d64> {
    return call 'runtime:decimal_list' ("prices") ↦ list<d64>
}
`);
assert.ok(decimalRouteWasm.includes(Buffer.from('{"k":"list","hc":3,"ek":{"k":"any"}}')), "list<d64> route descriptor must use handle kind 3");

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

fn host_get_int(string key) → signed {
    return call 'runtime:state_get_int' (key) ↦ signed
}

fn host_set_int(string key, signed val) → void {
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
fn on_double(signed x) → signed {
    return x * 2
}

@ answer 'check:ok'
fn on_check(string s) → bool {
    return s ≡ "yes"
}

@ answer 'counter:inc'
fn on_inc(signed delta) → void {
    let signed next ← host_get_int("count") + delta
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
    let list<signed> nums ← call 'runtime:bump' ([10, 20]) ↦ list<signed>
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

// Omitted session routes inherit the enclosing host routes.
const inherited = inst.createSession({ onDiagnostic: () => {} });
inherited.answer("counter:inc", "2");
assert.equal(state.get("count"), 2);
inst.answer("counter:inc", "-2");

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

// 5. Typed host route results & general value-typed openers: map, set, struct, option, inf, wide, list<struct>, list<bool>
const richRouteSource = `+++ toml
locale = "en"

[routes]
demo = "@faberlang/rich"

+++ faber
class Inner {
    let string label
    let signed code
}

class Pair {
    let string name
    let signed count
    let list<signed> nums
    let Inner inner
}

answer 'demo:get_map' (string k) external → map<string, signed>
answer 'demo:get_int_map' (string k) external → map<signed, string>
answer 'demo:get_set' (string k) external → set<string>
answer 'demo:get_pair' (string k) external → Pair
answer 'demo:get_opt_int' (bool present) external → signed ∪ none
answer 'demo:get_opt_str' (bool present) external → string ∪ none
answer 'demo:get_inf' (string k) external → inf
answer 'demo:get_wide' (string k) external → i128
answer 'demo:get_bools' () external → list<bool>
answer 'demo:get_pairs' () external → list<Pair>
answer 'demo:echo_int' (signed x) external → signed
answer 'demo:echo_map' (map<string, signed> m) external → signed
answer 'demo:echo_set' (set<string> s) external → signed
answer 'demo:echo_pair' (Pair p) external → string
answer 'demo:echo_opt' (signed ∪ none o) external → signed
answer 'demo:echo_inf' (inf x) external → inf
answer 'demo:echo_wide' (i128 x) external → i128
answer 'demo:echo_pairs' (list<Pair> ps) external → signed

@ public
fn run_rich() → string {
    let map<string, signed> empty_m ← {}
    let map<signed, string> empty_im ← empty
    let set<string> empty_s ← []
    let Pair empty_p ← Pair { name ← "", count ← 0, nums ← [], inner ← Inner { label ← "", code ← 0 } }
    let list<bool> empty_b ← []
    let list<Pair> empty_ps ← []

    let map<string, signed> m ← call 'demo:get_map' ("m1") ⊥ empty_m
    let map<signed, string> im ← call 'demo:get_int_map' ("im1") ⊥ empty_im
    let set<string> s ← call 'demo:get_set' ("s1") ⊥ empty_s
    let Pair p ← call 'demo:get_pair' ("p1") ⊥ empty_p
    let signed ∪ none oi_some ← call 'demo:get_opt_int' (true) ⊥ null
    let signed ∪ none oi_none ← call 'demo:get_opt_int' (false) ⊥ null
    let string ∪ none os_some ← call 'demo:get_opt_str' (true) ⊥ null
    let string ∪ none os_none ← call 'demo:get_opt_str' (false) ⊥ null
    let inf big ← call 'demo:get_inf' ("b") ⊥ 0
    let i128 wide ← call 'demo:get_wide' ("w") ⊥ 0
    let list<bool> bs ← call 'demo:get_bools' ⊥ empty_b
    let list<Pair> ps ← call 'demo:get_pairs' ⊥ empty_ps

    let signed op_sum ← call 'demo:echo_int' (10 + 32) ⊥ 0
    let signed m_sum ← call 'demo:echo_map' (m) ⊥ 0
    let signed s_len ← call 'demo:echo_set' (s) ⊥ 0
    let string p_echo ← call 'demo:echo_pair' (Pair { name ← "hi", count ← 7, nums ← [1, 2], inner ← Inner { label ← "z", code ← 9 } }) ⊥ ""
    let signed o_some ← call 'demo:echo_opt' (oi_some) ⊥ -1
    let signed o_none ← call 'demo:echo_opt' (oi_none) ⊥ -1
    let inf big2 ← call 'demo:echo_inf' (big) ⊥ 0
    let i128 wide2 ← call 'demo:echo_wide' (wide) ⊥ 0
    let signed ps_cnt ← call 'demo:echo_pairs' (ps) ⊥ 0

    let string r1 ← «§:§:§:§»(m["a"] + m["b"], im[7], s.length(), s.has("beta"))
    let string r2 ← «§:§:§:§»(p.name, p.count, p.nums[1], p.inner.label)
    let string r3 ← «§:§:§:§»(oi_some coalesce -1, oi_none coalesce -1, os_some coalesce "NONE", os_none coalesce "NONE")
    let string r4 ← «§:§:§:§»(big2, wide2, bs.length(), bs[0])
    let string r5 ← «§:§:§:§:§:§»(op_sum, m_sum, s_len, p_echo, o_some + o_none, ps_cnt)
    return «§|§|§|§|§»(r1, r2, r3, r4, r5)
}
`;

const richWasm = compileFaberToWasm(richRouteSource);
const observed = {};
const bigNum = 123456789012345678901234567890n;
const wideNum = 1000000000000000000000n;

let usePlainObjects = false;
const richRoutes = {
  "@faberlang/rich:get_map": (k) => {
    assert.equal(k, "m1");
    return usePlainObjects ? { a: 10, b: 20 } : new Map([["a", 10], ["b", 20]]);
  },
  "@faberlang/rich:get_int_map": (k) => {
    assert.equal(k, "im1");
    return new Map([[7, "seven"]]);
  },
  "@faberlang/rich:get_set": (k) => {
    assert.equal(k, "s1");
    return usePlainObjects ? ["alpha", "beta"] : new Set(["alpha", "beta"]);
  },
  "@faberlang/rich:get_pair": (k) => {
    assert.equal(k, "p1");
    return { name: "ok", count: 3, nums: [4, 9], inner: { label: "sub", code: 5 } };
  },
  "@faberlang/rich:get_opt_int": (present) => (present ? 42 : null),
  "@faberlang/rich:get_opt_str": (present) => (present ? "yes" : null),
  "@faberlang/rich:get_inf": () => bigNum,
  "@faberlang/rich:get_wide": () => wideNum,
  "@faberlang/rich:get_bools": () => [true, false, true],
  "@faberlang/rich:get_pairs": () => [
    { name: "p1", count: 1, nums: [1], inner: { label: "a", code: 1 } },
    { name: "p2", count: 2, nums: [2, 3], inner: { label: "b", code: 2 } },
  ],
  "@faberlang/rich:echo_int": (x) => {
    observed.echoInt = x;
    return x;
  },
  "@faberlang/rich:echo_map": (m) => {
    assert.ok(m instanceof Map);
    observed.map = m;
    let total = 0;
    for (const v of m.values()) total += v;
    return total;
  },
  "@faberlang/rich:echo_set": (s) => {
    assert.ok(s instanceof Set);
    observed.set = s;
    return s.size;
  },
  "@faberlang/rich:echo_pair": (p) => {
    observed.pair = p;
    return `${p.name}/${p.count}/${p.inner.label}/${p.nums.length}`;
  },
  "@faberlang/rich:echo_opt": (o) => (o === null ? 0 : o),
  "@faberlang/rich:echo_inf": (x) => {
    assert.equal(typeof x, "bigint");
    return x + 1n;
  },
  "@faberlang/rich:echo_wide": (x) => {
    assert.equal(typeof x, "bigint");
    return x + 2n;
  },
  "@faberlang/rich:echo_pairs": (ps) => {
    assert.ok(Array.isArray(ps));
    assert.equal(ps.length, 2);
    assert.equal(ps[1].inner.label, "b");
    return ps[0].count + ps[1].count;
  },
};

const expectedRich = "30:seven:2:true|ok:3:9:sub|42:-1:yes:NONE|123456789012345678901234567891:1000000000000000000002:3:true|42:30:2:hi/7/z/2:42:3";
const richInst = instantiateFaber(richWasm, { routes: richRoutes });
assert.equal(richInst.texts.read(richInst.exports.run_rich()), expectedRich);
assert.equal(observed.echoInt, 42);
assert.deepEqual(observed.pair, { name: "hi", count: 7, nums: [1, 2], inner: { label: "z", code: 9 } });

// Also verify plain JS object/array conversion for map & set results + async instantiation
usePlainObjects = true;
const richAsync = await instantiateFaberAsync(richWasm, { routes: richRoutes });
assert.equal(richAsync.texts.read(richAsync.exports.run_rich()), expectedRich);

// And via createSession()
const richSess = richInst.createSession({ routes: richRoutes });
assert.equal(richSess.withSession(() => richSess.texts.read(richSess.exports.run_rich())), expectedRich);

console.log("[PASS] typed host routes: map, set, nested struct, option, inf, i128, list<bool>, list<struct>, general openers, async & session");
