#!/usr/bin/env node
// Display-token verification suite (#243).
// Verifies:
//   1. Default English tokens (true/false/none/tuple) across entry, nested internal calls,
//      direct exports, isolated sessions, and nested sync + resumed async @ answer callbacks.
//   2. Non-default Latin tokens (verum/falsum/nihil/iuncta) across the same matrix,
//      including bool-returning @ answer handlers and exact tokens passed to set_display_tokens.
//   3. Mixed-locale package transport (English unit 0 calling Latin unit 1 and returning)
//      switches and restores active display tokens without leaking across units.
//   4. No session-scoped string handles cached across sessions sharing one compiled instance.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";
import { instantiateFaber } from "../runtime/core.mjs";
import { compileFaberToWasm } from "./host_counters.mjs";

const FABER = process.env.FABER ?? "faber";
const PLUGIN = process.env.FABER_EMIT_WASM_BIN ?? process.env.WASM_PLUGIN ?? "faber-emit-wasm";

const EN_SOURCE = `+++ toml
locale = "en"

[routes]
job = "@demo/job"

+++ faber
import from "norma:console"

fn host_sync(string payload, string done_route) → void {
    return call 'runtime:sync' ([payload, done_route]) ↦ void
}

fn host_async(string payload, string done_route) → void {
    return call 'runtime:async' ([payload, done_route]) ↦ void
}

fn emit_line(string msg) → void {
    do {
        console.write_line(msg)
    } catch err {
        let _ ? ← err
    }
}

fn inner_bool(bool b) → void {
    emit_line(«inner=§»(b))
}

fn outer_bool(bool b) → void {
    inner_bool(b)
    emit_line(«outer=§»(¬b))
}

@ public
fn exported_bool(bool b) → void {
    outer_bool(b)
}

@ answer 'job:is_even'
fn on_is_even(signed x) → bool {
    return (x % 2) ≡ 0
}

@ answer 'job:start'
fn on_start(string id) → void {
    outer_bool(true)
    host_sync(id, "job:nested")
    host_async(id, "job:resumed")
}

@ answer 'job:nested'
fn on_nested(string body) → void {
    inner_bool(false)
    emit_line(«nested=§»(body))
}

@ answer 'job:resumed'
fn on_resumed(string body) → void {
    inner_bool(true)
    emit_line(«resumed=§»(body))
}

main {
    outer_bool(true)
}
`;

const LA_SOURCE = `+++ toml
locale = "la"

[routes]
job = "@demo/job"

+++ faber
importa ex "norma:console"

functio host_sync(textus payload, textus done_route) → vacuum {
    redde ad 'runtime:sync' ([payload, done_route]) ↦ vacuum
}

functio host_async(textus payload, textus done_route) → vacuum {
    redde ad 'runtime:async' ([payload, done_route]) ↦ vacuum
}

functio inner_bool(bivalens b) → vacuum {
    console.out ⇇ "inner=§\\n"(b)
}

functio outer_bool(bivalens b) → vacuum {
    inner_bool(b)
    console.out ⇇ "outer=§\\n"(¬b)
}

@ publica
functio exported_bool(bivalens b) → vacuum {
    outer_bool(b)
}

@ ad 'job:is_even'
functio on_is_even(signatus x) → bivalens {
    redde (x % 2) ≡ 0
}

@ ad 'job:start'
functio on_start(textus id) → vacuum {
    outer_bool(verum)
    host_sync(id, "job:nested")
    host_async(id, "job:resumed")
}

@ ad 'job:nested'
functio on_nested(textus body) → vacuum {
    inner_bool(falsum)
    console.out ⇇ "nested=§\\n"(body)
}

@ ad 'job:resumed'
functio on_resumed(textus body) → vacuum {
    inner_bool(verum)
    console.out ⇇ "resumed=§\\n"(body)
}

incipit {
    outer_bool(verum)
}
`;

// Wraps WebAssembly.Instance so we record every __faber_rt_v1_set_display_tokens call
// with its decoded 4-tuple of strings without modifying runtime/core.mjs or the host ABI.
function instantiateWithDisplaySpy(wasmBytes, options = {}) {
  const tokenCalls = [];
  let activeTexts = null;
  const origInstantiate = WebAssembly.Instance;
  WebAssembly.Instance = class SpyInstance extends origInstantiate {
    constructor(module, importObject) {
      const wrapped = {};
      for (const [modName, fields] of Object.entries(importObject ?? {})) {
        wrapped[modName] = {};
        for (const [name, fn] of Object.entries(fields)) {
          if (modName === "faber_rt_v1" && name === "__faber_rt_v1_set_display_tokens") {
            wrapped[modName][name] = (tTrue, tFalse, tNone, tTuple) => {
              if (activeTexts) {
                tokenCalls.push([
                  activeTexts.read(tTrue),
                  activeTexts.read(tFalse),
                  activeTexts.read(tNone),
                  activeTexts.read(tTuple),
                ]);
              }
              return fn(tTrue, tFalse, tNone, tTuple);
            };
          } else {
            wrapped[modName][name] = fn;
          }
        }
      }
      super(module, wrapped);
    }
  };
  let inst;
  try {
    inst = instantiateFaber(wasmBytes, options);
    activeTexts = inst.texts;
  } finally {
    WebAssembly.Instance = origInstantiate;
  }

  const origCreateSession = inst.createSession;
  return {
    ...inst,
    tokenCalls,
    setTextsRef(t) {
      activeTexts = t;
    },
    withTexts(t, fn) {
      const prev = activeTexts;
      activeTexts = t;
      try {
        return fn();
      } finally {
        activeTexts = prev;
      }
    },
    createSession(sessOpts) {
      const sess = origCreateSession(sessOpts);
      const origAnswer = sess.answer;
      const origWithSession = sess.withSession;
      return {
        ...sess,
        answer(route, payload = "") {
          const prev = activeTexts;
          activeTexts = sess.texts;
          try {
            return origAnswer(route, payload);
          } finally {
            activeTexts = prev;
          }
        },
        withSession(fn) {
          const prev = activeTexts;
          activeTexts = sess.texts;
          try {
            return origWithSession(fn);
          } finally {
            activeTexts = prev;
          }
        },
      };
    },
  };
}

function makeRoutes(pending, tag, wrapAsync = (fn) => fn()) {
  return (answer) => ({
    "runtime:sync": ([payload, doneRoute]) => {
      answer(doneRoute, `sync(${tag}:${payload})`);
    },
    "runtime:async": ([payload, doneRoute]) => {
      pending.push(Promise.resolve().then(() => wrapAsync(() => answer(doneRoute, `async(${tag}:${payload})`))));
    },
  });
}

async function testSingleLocale(name, source, expectedTokens) {
  const [tTrue, tFalse] = expectedTokens;
  const wasmBytes = compileFaberToWasm(source);

  const diagRoot = [];
  const pendingRoot = [];
  const inst = instantiateWithDisplaySpy(wasmBytes, {
    onDiagnostic: (l) => diagRoot.push(l),
    routes: makeRoutes(pendingRoot, "root"),
  });

  // 1. Direct entry (main/incipit) calling nested internal bool helpers: EXACTLY 1 setup call.
  inst.exports.main();
  assert.deepEqual(diagRoot, [`inner=${tTrue}`, `outer=${tFalse}`]);
  assert.equal(inst.tokenCalls.length, 1, `${name}: expected 1 display setup for main() + nested internal helpers`);
  assert.deepEqual(inst.tokenCalls[0], expectedTokens);

  // 2. Direct exported function call: EXACTLY 1 setup call even across nested helpers.
  diagRoot.length = 0;
  inst.tokenCalls.length = 0;
  inst.exports.exported_bool(0);
  assert.deepEqual(diagRoot, [`inner=${tFalse}`, `outer=${tTrue}`]);
  assert.equal(inst.tokenCalls.length, 1, `${name}: expected 1 display setup for direct export`);
  assert.deepEqual(inst.tokenCalls[0], expectedTokens);

  // 3. Verify direct @ answer returning bool works for both true and false.
  assert.equal(inst.answer("job:is_even", "4"), tTrue);
  assert.equal(inst.answer("job:is_even", "5"), tFalse);

  // 4. Nested sync + resumed async @ answer callbacks on root host.
  diagRoot.length = 0;
  inst.tokenCalls.length = 0;
  inst.answer("job:start", "r1");
  await Promise.all(pendingRoot);
  assert.deepEqual(diagRoot, [
    `inner=${tTrue}`,
    `outer=${tFalse}`,
    `inner=${tFalse}`,
    "nested=sync(root:r1)",
    `inner=${tTrue}`,
    "resumed=async(root:r1)",
  ]);
  // 1 setup per @ answer entry (start, nested, resumed); 0 for inner_bool/outer_bool/host_sync/host_async.
  assert.equal(inst.tokenCalls.length, 3, `${name}: expected 3 display setups for 3 @ answer entries`);
  for (const call of inst.tokenCalls) {
    assert.deepEqual(call, expectedTokens);
  }

  // 5. Two isolated sessions sharing the same compiled instance (interleaved).
  const diagA = [];
  const pendingA = [];
  const diagB = [];
  const pendingB = [];
  let sessATexts = null;
  let sessBTexts = null;
  const sessA = inst.createSession({
    onDiagnostic: (l) => diagA.push(l),
    routes: makeRoutes(pendingA, "A", (fn) => inst.withTexts(sessATexts, fn)),
  });
  sessATexts = sessA.texts;
  const sessB = inst.createSession({
    onDiagnostic: (l) => diagB.push(l),
    routes: makeRoutes(pendingB, "B", (fn) => inst.withTexts(sessBTexts, fn)),
  });
  sessBTexts = sessB.texts;
  assert.notEqual(sessA.texts, sessB.texts);
  assert.notEqual(sessA.handles, sessB.handles);
  assert.equal(sessA.exports, sessB.exports);

  inst.tokenCalls.length = 0;
  assert.equal(sessA.answer("job:is_even", "2"), tTrue);
  assert.equal(sessB.answer("job:is_even", "3"), tFalse);
  sessA.answer("job:start", "a1");
  sessB.answer("job:start", "b1");
  await Promise.all([...pendingA, ...pendingB]);

  assert.deepEqual(diagA, [
    `inner=${tTrue}`,
    `outer=${tFalse}`,
    `inner=${tFalse}`,
    "nested=sync(A:a1)",
    `inner=${tTrue}`,
    "resumed=async(A:a1)",
  ]);
  assert.deepEqual(diagB, [
    `inner=${tTrue}`,
    `outer=${tFalse}`,
    `inner=${tFalse}`,
    "nested=sync(B:b1)",
    `inner=${tTrue}`,
    "resumed=async(B:b1)",
  ]);
  // 4 @ answer calls per session (is_even + start + nested + resumed) = 8 total.
  assert.equal(inst.tokenCalls.length, 8);
  for (const call of inst.tokenCalls) {
    assert.deepEqual(call, expectedTokens);
  }

  // 6. Verify display tokens reset even when host display tokens were polluted beforehand
  //    on the same host instance (no reliance on ambient default remaining untouched).
  let rawSetDisplay = null;
  const origInst = WebAssembly.Instance;
  WebAssembly.Instance = class PolluteSpy extends origInst {
    constructor(module, importObject) {
      rawSetDisplay = importObject?.faber_rt_v1?.__faber_rt_v1_set_display_tokens ?? null;
      super(module, importObject);
    }
  };
  const pollutedDiag = [];
  let polluted;
  try {
    polluted = instantiateWithDisplaySpy(wasmBytes, { onDiagnostic: (l) => pollutedDiag.push(l) });
  } finally {
    WebAssembly.Instance = origInst;
  }
  assert.ok(typeof rawSetDisplay === "function");
  const bogusTrue = polluted.texts.intern("WRONG_TRUE");
  const bogusFalse = polluted.texts.intern("WRONG_FALSE");
  const bogusNone = polluted.texts.intern("WRONG_NONE");
  const bogusTuple = polluted.texts.intern("WRONG_TUPLE");
  rawSetDisplay(bogusTrue, bogusFalse, bogusNone, bogusTuple);
  polluted.tokenCalls.length = 0;
  polluted.exports.exported_bool(1);
  assert.deepEqual(pollutedDiag, [`inner=${tTrue}`, `outer=${tFalse}`]);
  assert.deepEqual(polluted.tokenCalls, [expectedTokens]);

  // Same check for direct @ answer entry after polluting host display tokens.
  rawSetDisplay(bogusTrue, bogusFalse, bogusNone, bogusTuple);
  polluted.tokenCalls.length = 0;
  assert.equal(polluted.answer("job:is_even", "8"), tTrue);
  assert.deepEqual(polluted.tokenCalls, [expectedTokens]);

  // Same check for main() after polluting host display tokens.
  pollutedDiag.length = 0;
  rawSetDisplay(bogusTrue, bogusFalse, bogusNone, bogusTuple);
  polluted.tokenCalls.length = 0;
  polluted.exports.main();
  assert.deepEqual(pollutedDiag, [`inner=${tTrue}`, `outer=${tFalse}`]);
  assert.deepEqual(polluted.tokenCalls, [expectedTokens]);
}

function testMixedLocalePackage() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-mixed-display-"));
  try {
    const appDir = path.join(tmpDir, "app");
    const srcDir = path.join(appDir, "src");
    fs.mkdirSync(srcDir, { recursive: true });

    const laPath = path.join(srcDir, "la_helper.fab");
    const mainPath = path.join(srcDir, "main.fab");
    fs.writeFileSync(
      laPath,
      `+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

@ publica
functio print_latin() → vacuum {
    console.out ⇇ "la:§\\n"(verum)
    console.out ⇇ "la:§\\n"(falsum)
}
`,
      "utf8",
    );
    fs.writeFileSync(
      mainPath,
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "./la_helper" let la

main {
    console.write_line(«en1:§»(true))
    la.print_latin()
    console.write_line(«en2:§»(false))
}
`,
      "utf8",
    );

    const transport = path.join(tmpDir, "transport");
    fs.mkdirSync(transport);
    const maxBuffer = 64 * 1024 * 1024;
    const h0 = spawnSync(FABER, ["emit", "--target", "hir", mainPath], { encoding: null, maxBuffer });
    const h1 = spawnSync(FABER, ["emit", "--target", "hir", laPath], { encoding: null, maxBuffer });
    assert.equal(h0.status, 0, h0.stderr.toString("utf8"));
    assert.equal(h1.status, 0, h1.stderr.toString("utf8"));
    fs.writeFileSync(path.join(transport, "module-0.fab"), h0.stdout);
    fs.writeFileSync(path.join(transport, "module-1.fab"), h1.stdout);
    fs.writeFileSync(
      path.join(transport, "package.json"),
      JSON.stringify({
        version: 1,
        manifest: "",
        entry: "src/main.fab",
        modules: [
          {
            source: "src/main.fab",
            segments: [],
            document: "module-0.fab",
            imports: [{ binding: "la", source: "src/la_helper.fab" }],
            providers: [],
          },
          {
            source: "src/la_helper.fab",
            segments: ["la_helper"],
            document: "module-1.fab",
            imports: [],
            providers: [],
          },
        ],
        device: null,
      }),
      "utf8",
    );

    const em = spawnSync(PLUGIN, ["emit", transport], { encoding: null, maxBuffer });
    assert.equal(em.status, 0, em.stderr.toString("utf8"));

    const diag = [];
    const inst = instantiateWithDisplaySpy(em.stdout, { onDiagnostic: (l) => diag.push(l) });
    inst.exports.main();
    assert.deepEqual(diag, ["en1:true", "la:verum", "la:falsum", "en2:false"]);
    assert.deepEqual(inst.tokenCalls, [
      ["true", "false", "none", "tuple"],
      ["verum", "falsum", "nihil", "iuncta"],
      ["true", "false", "none", "tuple"],
    ]);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function testMixedLocaleIndirectCallbacks() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-mixed-indirect-"));
  try {
    const appDir = path.join(tmpDir, "app");
    const srcDir = path.join(appDir, "src");
    fs.mkdirSync(srcDir, { recursive: true });

    const laPath = path.join(srcDir, "la_cb.fab");
    const mainPath = path.join(srcDir, "main.fab");
    fs.writeFileSync(
      laPath,
      `+++ toml
locale = "la"

+++ faber
@ publica
functio fmt_trampoline(bivalens b) → textus {
    redde "tr:§"(b)
}

@ publica
functio make_trampoline() → (bivalens) → textus {
    redde fmt_trampoline
}

@ publica
functio make_closure() → (bivalens) → textus {
    redde functio (bivalens b) → textus ∴ "cl:§"(b)
}

@ publica
functio make_pred() → (signatus) → bivalens {
    redde functio (signatus x) → bivalens {
        redde "§"(verum) ≡ "verum" et x ≻ 1
    }
}

@ publica
functio make_reducer() → (textus, signatus) → textus {
    redde functio (textus acc, signatus x) → textus ∴ "§,§"(acc, x ≡ 2)
}

@ publica
functio make_sort_key() → (bivalens) → textus {
    redde functio (bivalens b) → textus ∴ "§"(b)
}

@ publica
functio make_failing() → (bivalens) → textus ⇥ textus {
    redde functio (bivalens b) → textus ⇥ textus {
        iace "boom:§"(b)
    }
}
`,
      "utf8",
    );
    fs.writeFileSync(
      mainPath,
      `+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "./la_cb" let la

main {
    let (bool) → string tramp ← la.make_trampoline()
    console.write_line(«tramp=§|en=§»(tramp(true), false))

    let (bool) → string cl ← la.make_closure()
    console.write_line(«cl=§|en=§»(cl(false), true))

    let list<signed> nums ← [1, 2, 3]
    let list<bool> bs ← [true, false]
    let list<string> mapped ← bs.map(cl)
    let list<signed> filtered ← nums.filter(la.make_pred())
    let string reduced ← nums.reduce(la.make_reducer(), "init")
    mut list<bool> sorted_bs ← [true, false]
    sorted_bs.sort(la.make_sort_key())
    let regex re ← _ /x/
    let string replaced ← re.replace("axb", fn (_ m) ∴ «§:§:§»(m.text(), la.fmt_trampoline(true), false))
    console.write_line(«ho=§|§|§|§|§|en=§»(mapped.join(","), filtered.length(), reduced, sorted_bs[0], replaced, true))

    let (bool) → string ⇥ string fail_cb ← la.make_failing()
    mut string caught ← ""
    do {
        let _ ? ← fail_cb(true)
    } catch err {
        caught ← «§|en=§»(err, false)
    }
    console.write_line(«catch=§»(caught))
}
`,
      "utf8",
    );

    const transport = path.join(tmpDir, "transport");
    fs.mkdirSync(transport);
    const maxBuffer = 64 * 1024 * 1024;
    const h0 = spawnSync(FABER, ["emit", "--target", "hir", mainPath], { encoding: null, maxBuffer });
    const h1 = spawnSync(FABER, ["emit", "--target", "hir", laPath], { encoding: null, maxBuffer });
    assert.equal(h0.status, 0, h0.stderr.toString("utf8"));
    assert.equal(h1.status, 0, h1.stderr.toString("utf8"));
    fs.writeFileSync(path.join(transport, "module-0.fab"), h0.stdout);
    fs.writeFileSync(path.join(transport, "module-1.fab"), h1.stdout);
    fs.writeFileSync(
      path.join(transport, "package.json"),
      JSON.stringify({
        version: 1,
        manifest: "",
        entry: "src/main.fab",
        modules: [
          {
            source: "src/main.fab",
            segments: [],
            document: "module-0.fab",
            imports: [{ binding: "la", source: "src/la_cb.fab" }],
            providers: [],
          },
          {
            source: "src/la_cb.fab",
            segments: ["la_cb"],
            document: "module-1.fab",
            imports: [],
            providers: [],
          },
        ],
        device: null,
      }),
      "utf8",
    );

    const em = spawnSync(PLUGIN, ["emit", transport], { encoding: null, maxBuffer });
    assert.equal(em.status, 0, em.stderr.toString("utf8"));

    const diag = [];
    const inst = instantiateWithDisplaySpy(em.stdout, { onDiagnostic: (l) => diag.push(l) });
    inst.exports.main();
    assert.deepEqual(diag, [
      "tramp=tr:verum|en=false",
      "cl=cl:falsum|en=true",
      "ho=cl:verum,cl:falsum|2|init,falsum,verum,falsum|false|ax:tr:verum:falseb|en=true",
      "catch=boom:verum|en=false",
    ]);
    // Every Latin callback must switch to la tokens and restore en tokens immediately afterwards.
    assert.deepEqual(inst.tokenCalls[0], ["true", "false", "none", "tuple"]);
    assert.deepEqual(inst.tokenCalls[inst.tokenCalls.length - 1], ["true", "false", "none", "tuple"]);
    assert.ok(
      inst.tokenCalls.some((t) => t[0] === "verum"),
      "expected Latin display token switches during indirect callbacks",
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

export async function runDisplayTokenTests() {
  await testSingleLocale("en", EN_SOURCE, ["true", "false", "none", "tuple"]);
  await testSingleLocale("la", LA_SOURCE, ["verum", "falsum", "nihil", "iuncta"]);
  testMixedLocalePackage();
  testMixedLocaleIndirectCallbacks();
  process.stdout.write(
    "[PASS] display tokens (#243/#576): English + Latin (entry, export, isolated sessions, nested/resumed @ answer, bool return), mixed-locale package direct + indirect/closure/trampoline/HO/sort/regex/failable callbacks\n",
  );
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  await runDisplayTokenTests();
}
