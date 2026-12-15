// GAP-HOST-2: closed tela|web seam install + faber_external policy proofs.
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { instantiateFaber, buildFaberHost } from "../runtime/browser.mjs";
import { instantiateFaber as instHost } from "../runtime/host.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));

function uleb(n) {
  const out = [];
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n) b |= 0x80;
    out.push(b);
  } while (n);
  return out;
}
function str(s) {
  const b = [...Buffer.from(s, "utf8")];
  return [...uleb(b.length), ...b];
}
function sec(id, body) {
  return [id, ...uleb(body.length), ...body];
}

function makeImportWasm(modName, fieldName, params, results) {
  const typeSec = sec(1, [2, 0x60, params.length, ...params, results.length, ...results, 0x60, 0, 0]);
  const impSec = sec(2, [1, ...str(modName), ...str(fieldName), 0x00, 0]);
  const fnSec = sec(3, [1, 1]);
  const expSec = sec(7, [1, ...str("main"), 0x00, 1]);
  const body = [0, 0x0b];
  const codeSec = sec(10, [1, ...uleb(body.length), ...body]);
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0, ...typeSec, ...impSec, ...fnSec, ...expSec, ...codeSec]);
}

/** Module: memory + text_from_mem + dom.scope/text_set; main exercises string→handle→string. */
function makeDomContentWasm(modName) {
  // types: 0 = (i32,i32)->i32 text_from_mem; 1 = (i32)->i32 scope; 2 = (i32,i32)->[] text_set; 3 = ()->[] main
  const typeSec = sec(1, [
    4,
    0x60, 2, 0x7f, 0x7f, 1, 0x7f,
    0x60, 1, 0x7f, 1, 0x7f,
    0x60, 2, 0x7f, 0x7f, 0,
    0x60, 0, 0,
  ]);
  const impSec = sec(2, [
    3,
    ...str("faber_rt_v1"), ...str("__faber_rt_v1_text_from_mem"), 0x00, 0,
    ...str(modName), ...str("dom.scope"), 0x00, 1,
    ...str(modName), ...str("dom.text_set"), 0x00, 2,
  ]);
  const fnSec = sec(3, [1, 3]);
  const memSec = sec(5, [1, 0, 1]);
  const expSec = sec(7, [
    2,
    ...str("memory"), 0x02, 0,
    ...str("main"), 0x00, 3,
  ]);
  // data at offset 0: "app" (3 bytes) and "hi" (2 bytes) at offset 8
  const dataBytes = [...Buffer.from("app\0\0\0\0\0hi", "utf8")];
  const dataSec = sec(11, [1, 0, 0x41, 0, 0x0b, ...uleb(dataBytes.length), ...dataBytes]);
  // main: text_from_mem(0,3) → scope → local; text_from_mem(8,2) → text_set
  const code = [
    1, 1, 0x7f, // 1 local × i32
    0x41, 0, 0x41, 3, 0x10, 0, // text_from_mem
    0x10, 1, // scope
    0x21, 0, // local.set 0
    0x20, 0, // local.get 0
    0x41, 8, 0x41, 2, 0x10, 0, // text_from_mem "hi"
    0x10, 2, // text_set
    0x0b,
  ];
  const codeSec = sec(10, [1, ...uleb(code.length), ...code]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...typeSec, ...impSec, ...fnSec, ...memSec, ...expSec, ...codeSec, ...dataSec,
  ]);
}

function makeCanvasLifetimeWasmFull(modName) {
  // types: 0 scope (i32)->i32; 1 context (i32)->i32; 2 fill_rect; 3 main
  const typeSec = sec(1, [
    4,
    0x60, 1, 0x7f, 1, 0x7f,
    0x60, 1, 0x7f, 1, 0x7f,
    0x60, 5, 0x7f, 0x7c, 0x7c, 0x7c, 0x7c, 0,
    0x60, 0, 0,
  ]);
  const impSec = sec(2, [
    3,
    ...str(modName), ...str("dom.scope"), 0x00, 0,
    ...str(modName), ...str("canvas2d.context"), 0x00, 1,
    ...str(modName), ...str("canvas2d.fill_rect"), 0x00, 2,
  ]);
  const fnSec = sec(3, [1, 3]);
  const expSec = sec(7, [1, ...str("main"), 0x00, 3]);
  const f64 = (n) => {
    const buf = Buffer.alloc(8);
    buf.writeDoubleLE(n);
    return [...buf];
  };
  const code = [
    1, 1, 0x7f,
    0x41, 0, 0x10, 0, // scope("") → canvas-ish element handle
    0x10, 1, // context
    0x21, 0,
    0x20, 0,
    0x44, ...f64(1), 0x44, ...f64(2), 0x44, ...f64(3), 0x44, ...f64(4),
    0x10, 2, // fill_rect
    0x0b,
  ];
  const codeSec = sec(10, [1, ...uleb(code.length), ...code]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...typeSec, ...impSec, ...fnSec, ...expSec, ...codeSec,
  ]);
}

/** Module: audio context + play (Float64Array over memory) + on_ended callback. */
function makeAudioContentWasm(modName) {
  // 0: audio.context ()->i32; 1: play (i32,i32,i32); 2: on_ended (i32,i32); 3: main; 4: callback ()
  const typeSec = sec(1, [
    5,
    0x60, 0, 1, 0x7f,
    0x60, 3, 0x7f, 0x7f, 0x7f, 0,
    0x60, 2, 0x7f, 0x7f, 0,
    0x60, 0, 0,
    0x60, 0, 0,
  ]);
  const impSec = sec(2, [
    3,
    ...str(modName), ...str("audio.context"), 0x00, 0,
    ...str(modName), ...str("audio.play"), 0x00, 1,
    ...str(modName), ...str("audio.on_ended"), 0x00, 2,
  ]);
  const fnSec = sec(3, [2, 3, 4]); // main + callback
  const tableSec = sec(4, [1, 0x70, 0, 1]); // funcref table min 1
  const memSec = sec(5, [1, 0, 1]);
  const expSec = sec(7, [
    3,
    ...str("memory"), 0x02, 0,
    ...str("faber_callables"), 0x01, 0,
    ...str("main"), 0x00, 3,
  ]);
  const elemSec = sec(9, [1, 0, 0x41, 0, 0x0b, 1, 4]); // table[0] = callback func idx 4
  // 2 f64 samples at offset 0
  const samples = Buffer.alloc(16);
  samples.writeDoubleLE(0.5, 0);
  samples.writeDoubleLE(-0.25, 8);
  const dataSec = sec(11, [1, 0, 0x41, 0, 0x0b, ...uleb(samples.length), ...samples]);
  const mainCode = [
    1, 1, 0x7f,
    0x10, 0, // context
    0x21, 0,
    0x20, 0,
    0x41, 0, // ptr
    0x41, 2, // count
    0x10, 1, // play
    0x20, 0,
    0x41, 1, // callable id 1 → table index 0
    0x10, 2, // on_ended
    0x0b,
  ];
  const cbCode = [0, 0x0b]; // 0 local groups
  const codeSec = sec(10, [
    2,
    ...uleb(mainCode.length), ...mainCode,
    ...uleb(cbCode.length), ...cbCode,
  ]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...typeSec, ...impSec, ...fnSec, ...tableSec, ...memSec, ...expSec, ...elemSec, ...codeSec, ...dataSec,
  ]);
}

function makeProviders(log) {
  return {
    dom: {
      scope: (sel) => {
        log.push(`scope:${sel}`);
        return { tag: sel || "root" };
      },
      text_set: (node, txt) => {
        log.push(`text_set:${node.tag}=${txt}`);
      },
    },
    canvas2d: {
      context: (el) => {
        log.push(`ctx:${el.tag}`);
        return { canvas: el };
      },
      fill_rect: (ctx, x, y, w, h) => {
        log.push(`rect:${ctx.canvas.tag}:${x},${y},${w},${h}`);
      },
    },
    audio: {
      context: () => {
        log.push("audio_ctx");
        return { id: "ac" };
      },
      play: (ctx, slice) => {
        log.push(`play:${ctx.id}:${slice.length}:${slice[0]}`);
      },
      on_ended: (ctx, cb) => {
        log.push(`on_ended:${ctx.id}:${typeof cb}`);
        cb();
        log.push("callback_ran");
      },
    },
  };
}

// --- 1. Bind all 7 closed seams under tela and web when providers exist ---
{
  const log = [];
  const seams = makeProviders(log);
  for (const mod of ["tela", "web"]) {
    const specs = [
      ["dom.scope", [0x7f], [0x7f]],
      ["dom.text_set", [0x7f, 0x7f], []],
      ["canvas2d.context", [0x7f], [0x7f]],
      ["canvas2d.fill_rect", [0x7f, 0x7c, 0x7c, 0x7c, 0x7c], []],
      ["audio.context", [], [0x7f]],
      ["audio.play", [0x7f, 0x7f, 0x7f], []],
      ["audio.on_ended", [0x7f, 0x7f], []],
    ];
    for (const [field, params, results] of specs) {
      const bytes = makeImportWasm(mod, field, params, results);
      const res = instantiateFaber(bytes, { seams });
      assert.ok(res.instance instanceof WebAssembly.Instance);
    }
  }
}

// --- 2. dom string/handle content ---
{
  for (const mod of ["tela", "web"]) {
    const log = [];
    const seams = makeProviders(log);
    const { exports } = instantiateFaber(makeDomContentWasm(mod), { seams });
    exports.main();
    assert.equal(log[0], "scope:app");
    assert.equal(log[1], "text_set:app=hi");
  }
}

// --- 3. canvas2d handle lifetime ---
{
  for (const mod of ["tela", "web"]) {
    const log = [];
    const seams = makeProviders(log);
    const { exports } = instantiateFaber(makeCanvasLifetimeWasmFull(mod), { seams });
    exports.main();
    assert.equal(log[0], "scope:");
    assert.equal(log[1], "ctx:root");
    assert.equal(log[2], "rect:root:1,2,3,4");
  }
}

// --- 4. audio list/callback ---
{
  for (const mod of ["tela", "web"]) {
    const log = [];
    const seams = makeProviders(log);
    const { exports } = instantiateFaber(makeAudioContentWasm(mod), { seams });
    exports.main();
    assert.equal(log[0], "audio_ctx");
    assert.match(log[1], /^play:ac:2:0\.5$/);
    assert.equal(log[2], "on_ended:ac:function");
    assert.equal(log[3], "callback_ran");
  }
}

// --- 5. Unknown seam fails closed by identity (browser + host) ---
{
  const seams = makeProviders([]);
  const bad = makeImportWasm("tela", "dom.eval_js", [], []);
  assert.throws(() => instantiateFaber(bad, { seams }), /host does not implement: tela::dom\.eval_js/);
  assert.throws(() => instHost(bad), /host does not implement: tela::dom\.eval_js/);
}

// --- 6. Allowed seam with missing provider fails closed by identity ---
{
  const bytes = makeImportWasm("web", "dom.scope", [0x7f], [0x7f]);
  assert.throws(
    () => instantiateFaber(bytes, { seams: { dom: {} } }),
    /host seam provider missing: web::dom\.scope/,
  );
  assert.throws(
    () => instantiateFaber(bytes),
    /host seam provider missing: web::dom\.scope/,
  );
}

// --- 7. faber_external: refuse by identity, or bind via options.external alias ---
{
  const ext = makeImportWasm("faber_external", "sibling_hook", [0x7f], [0x7f]);
  assert.throws(
    () => instantiateFaber(ext),
    /host faber_external refused: sibling_hook/,
  );
  assert.throws(
    () => instHost(ext),
    /host faber_external refused: sibling_hook/,
  );
  let seen = 0;
  const { exports } = instantiateFaber(ext, {
    external: {
      sibling_hook: (x) => {
        seen = x;
        return x + 1;
      },
    },
  });
  // empty main doesn't call it — import only needs to bind
  assert.equal(typeof exports.main, "function");
  assert.equal(seen, 0);

  // Inherited Object.prototype members must not satisfy alias-only policy.
  const proto = makeImportWasm("faber_external", "toString", [], [0x7f]);
  assert.throws(
    () => instantiateFaber(proto, { external: {} }),
    /host faber_external refused: toString/,
  );
  assert.throws(
    () => instHost(proto, { external: {} }),
    /host faber_external refused: toString/,
  );
  const own = instantiateFaber(proto, {
    external: { toString: () => 42 },
  });
  assert.equal(typeof own.exports.main, "function");
}

// --- 8. Nested seams.tela.dom.scope alias form ---
{
  const log = [];
  const bytes = makeImportWasm("tela", "dom.scope", [0x7f], [0x7f]);
  instantiateFaber(bytes, {
    seams: {
      tela: {
        dom: {
          scope: (sel) => {
            log.push(`nested:${sel}`);
            return { tag: "n" };
          },
        },
      },
    },
  });
  assert.equal(log.length, 0); // bind-only
}

// --- 9. Reject existing Instance ---
{
  const emptyMod = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0]);
  const inst = new WebAssembly.Instance(new WebAssembly.Module(emptyMod));
  assert.throws(() => instantiateFaber(inst), TypeError);
  assert.throws(() => instHost(inst), TypeError);
}

console.log(
  "[PASS] browser seams: 7/7 bind, dom/canvas/audio content, missing-provider, faber_external policy, fail-closed",
);
void here;
void buildFaberHost;
