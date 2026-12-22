// Standalone tests for Wave 4 PR 2 fixes in `faber-emit-wasm` runtime:
//   1. Anonymous `record` nameless display (including empty & nested records)
//   2. `map<bool, V>`, `map<int ∪ none, V>`, and `set<bool>` display (en + la tokens)
//   3. `valor` / JSON / `Genus` round-trip, declaration order, defaults, empty collections,
//      wide integer cell preservation, and `option<value>` unwrapping
//   4. Optional-slot qualified enum and payload-variant printing
//   5. `mori` / abort `ERR###` fault code exit class mapping
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const EMITTER_DIR = path.resolve(HERE, "..");
const REPO_ROOT = path.resolve(EMITTER_DIR, "..", "..");
const HOST_MJS = path.join(EMITTER_DIR, "runtime", "host.mjs");
const EMITTER_BIN_EXPLICIT = process.env.FABER_EMIT_WASM;
const EMITTER_BIN =
  EMITTER_BIN_EXPLICIT ||
  path.join(EMITTER_DIR, "target", "faber", "clif", "faber-emit-wasm");
const FABER_BIN =
  process.env.FABER_BIN ||
  path.join(REPO_ROOT, "target", "release", "faber");

function hasWasmToolchain() {
  if (EMITTER_BIN_EXPLICIT && !fs.existsSync(EMITTER_BIN_EXPLICIT)) {
    throw new Error(`FABER_EMIT_WASM does not exist: ${EMITTER_BIN_EXPLICIT}`);
  }
  return fs.existsSync(EMITTER_BIN) && fs.existsSync(FABER_BIN);
}

// ---------------------------------------------------------------------------
// 1. Minimal hand-assembled wasm unit tests exercising `core.mjs` directly
// ---------------------------------------------------------------------------
import { instantiateFaber } from "../runtime/core.mjs";

function encodeUleb128(n) {
  const out = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function encodeStr(s) {
  const bytes = Array.from(Buffer.from(s, "utf8"));
  return [...encodeUleb128(bytes.length), ...bytes];
}

function section(id, body) {
  return [id, ...encodeUleb128(body.length), ...body];
}

function buildRuntimeHarnessWasm() {
  const I32 = 0x7f;
  const I64 = 0x7e;
  const types = [
    [[I32, I32, I32], []], // 0: (i32, i32, i32) -> ()
    [[I64, I32], [I32]], // 1: (i64, i32) -> i32
    [[I32, I32, I32], [I32]], // 2: (i32, i32, i32) -> i32
    [[I32, I32], []], // 3: (i32, i32) -> ()
    [[I32, I32, I32, I32], []], // 4: (i32, i32, i32, i32) -> ()
    [[I32, I32, I32], [I64]], // 5: (i32, i32, i32) -> i64
    [[I32], [I32]], // 6: (i32) -> i32
    [[I64, I32], [I64]], // 7: (i64, i32) -> i64
    [[I32, I32], [I32]], // 8: (i32, i32) -> i32
  ];

  const imports = [
    ["__faber_rt_v1_schema_register", 0],
    ["__faber_rt_v1_display_desc", 1],
    ["__faber_rt_v1_val_from_desc", 1],
    ["__faber_rt_v1_val_to_desc", 5],
    ["__faber_rt_v1_trap", 3],
    ["__faber_rt_v1_set_display_tokens", 4],
    ["__faber_rt_v1_option_none", 6],
    ["__faber_rt_v1_option_some", 1],
    ["__faber_rt_v1_val_to_json", 6],
    ["__faber_rt_v1_json_to_val", 6],
    ["__faber_rt_v1_map_new", 8],
    ["__faber_rt_v1_map_put", 0],
    ["__faber_rt_v1_set_new", 6],
    ["__faber_rt_v1_set_add", 3],
    ["__faber_rt_v1_array_new", 6],
    ["__faber_rt_v1_array_push", 3],
  ];

  const typeBody = [
    ...encodeUleb128(types.length),
    ...types.flatMap(([params, results]) => [
      0x60,
      ...encodeUleb128(params.length),
      ...params,
      ...encodeUleb128(results.length),
      ...results,
    ]),
  ];

  const importBody = [
    ...encodeUleb128(imports.length),
    ...imports.flatMap(([name, typeIdx]) => [
      ...encodeStr("faber_rt_v1"),
      ...encodeStr(name),
      0x00,
      ...encodeUleb128(typeIdx),
    ]),
  ];

  const exportList = [
    ["schema_register", 0],
    ["display_desc", 1],
    ["val_from_desc", 2],
    ["val_to_desc", 3],
    ["trap", 4],
    ["set_display_tokens", 5],
    ["option_none", 6],
    ["option_some", 7],
    ["val_to_json", 8],
    ["json_to_val", 9],
    ["map_new", 10],
    ["map_put", 11],
    ["set_new", 12],
    ["set_add", 13],
    ["array_new", 14],
    ["array_push", 15],
  ];

  const exportBody = [
    ...encodeUleb128(exportList.length),
    ...exportList.flatMap(([name, fnIdx]) => [
      ...encodeStr(name),
      0x00,
      ...encodeUleb128(fnIdx),
    ]),
  ];

  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...section(1, typeBody),
    ...section(2, importBody),
    ...section(7, exportBody),
  ]);
}

function testDirectRuntime() {
  const wasmBytes = buildRuntimeHarnessWasm();
  const inst = instantiateFaber(wasmBytes, {
    onDiagnostic: () => {},
    onStdout: () => {},
    onStderr: () => {},
  });
  const ex = inst.exports;
  const intern = (s) => inst.texts.intern(s);
  const read = (h) => inst.texts.read(h);
  const disp = (raw, desc) => read(ex.display_desc(BigInt(raw), intern(desc)));

  // 1. Anonymous record display (nameless) + empty anonymous record.
  ex.schema_register(10, intern("__record_10"), intern("g\tg\t0\tf64\nw\tw\t0\ti64"));
  ex.schema_register(11, intern("__record_11"), intern(""));
  const anonH = inst.handles.alloc({ kind: "struct", genusId: 10, fields: [1.0, 2n], fieldKinds: "fi" });
  const emptyAnonH = inst.handles.alloc({ kind: "struct", genusId: 11, fields: [], fieldKinds: "" });
  assert.equal(disp(anonH, "rec:10"), "{ g = 1.0, w = 2 }");
  assert.equal(disp(emptyAnonH, "rec:11"), "{}");

  // 2. map<bool, V>, map<int ∪ none, bool>, and set<bool> (en + la display tokens).
  const bm = ex.map_new(1, 1);
  ex.map_put(bm, 1, 1);
  assert.equal(disp(bm, "map:bool=>i64"), "{true: 1}");
  const bmFalse = ex.map_new(1, 4);
  ex.map_put(bmFalse, 0, intern("no"));
  assert.equal(disp(bmFalse, "map:bool=>str"), '{false: "no"}');

  const nm = ex.map_new(3, 1);
  ex.map_put(nm, ex.option_none(1), 0);
  assert.equal(disp(nm, "map:opt:i64=>bool"), "{none: false}");

  const bs = ex.set_new(1);
  ex.set_add(bs, 1);
  assert.equal(disp(bs, "set:bool"), "[true]");

  // Switch display tokens to Latin.
  ex.set_display_tokens(intern("verum"), intern("falsum"), intern("nihil"), intern("iuncta"));
  assert.equal(disp(bm, "map:bool=>i64"), "{verum: 1}");
  assert.equal(disp(bmFalse, "map:bool=>str"), '{falsum: "no"}');
  assert.equal(disp(bs, "set:bool"), "[verum]");
  assert.equal(disp(nm, "map:opt:i64=>bool"), "{nihil: falsum}");
  // Restore English tokens.
  ex.set_display_tokens(intern("true"), intern("false"), intern("none"), intern("tuple"));

  // 3. valor / Genus declaration order, defaults, empty collections, wide cells, option<value>.
  ex.schema_register(20, intern("Punctum"), intern("z\tz\t0\ti64\na\ta\t0\ti64"));
  ex.schema_register(21, intern("Other"), intern("id\tid\t0\ti64"));
  const pH = inst.handles.alloc({ kind: "struct", genusId: 20, fields: [3n, 4n], fieldKinds: "ii" });
  const boxedP = ex.val_from_desc(BigInt(pH), intern("rec:20"));
  assert.equal(disp(boxedP, "val"), '{"z": 3, "a": 4}');
  const backP = Number(ex.val_to_desc(boxedP, intern("rec:20"), 0));
  assert.equal(disp(backP, "rec:20"), "Punctum { z = 3, a = 4 }");
  // Mismatched genus must fail conversion.
  assert.throws(() => ex.val_to_desc(boxedP, intern("rec:21"), 0));

  // Default literal and empty collection defaults.
  ex.schema_register(
    22,
    intern("Cfg"),
    intern([
      "regio\tregio\t0\tstr\ts:Roma",
      "items\titems\t0\tarr:i64",
      "index\tindex\t0\tmap:i64",
      "keys\tkeys\t0\tset:i64",
    ].join("\n"))
  );
  const emptyDoc = inst.handles.alloc({ kind: "value", v: { tag: "map", v: new Map() } });
  const cfgH = Number(ex.val_to_desc(emptyDoc, intern("rec:22"), 0));
  const cfg = inst.handles.get(cfgH);
  assert.equal(read(cfg.fields[0]), "Roma");
  assert.equal(inst.handles.get(cfg.fields[1]).items.length, 0);
  assert.equal(inst.handles.get(cfg.fields[2]).entries.size, 0);
  assert.equal(inst.handles.get(cfg.fields[3]).items.size, 0);

  // Wide integer cell preservation from raw i64 array handle.
  const wideArr = inst.handles.alloc({
    kind: "array",
    elemKind: 1,
    items: [9007199254740993n, 7n, -9007199254740993n],
  });
  const wideOut = Number(ex.val_to_desc(wideArr, intern("arr:i64"), 0));
  assert.deepEqual(inst.handles.get(wideOut).items, [9007199254740993n, 7n, -9007199254740993n]);

  // option<value> unwraps transparently through val_to_json / val_to_desc.
  const val42 = ex.val_from_desc(42n, intern("i64"));
  const optVal42 = ex.option_some(BigInt(val42), 3);
  const json42 = ex.val_to_json(optVal42);
  assert.equal(disp(json42, "json"), "42");
  assert.equal(ex.val_to_desc(optVal42, intern("i64"), 0), 42n);

  // 4. Optional-slot enum and payload variant qualified printing (wrapped and unwrapped).
  ex.schema_register(30, intern("Color::Green"), intern(""));
  ex.schema_register(31, intern("Shape::Circ"), intern("r\tr\t0\tf64"));
  const greenH = inst.handles.alloc({ kind: "struct", genusId: 30, fields: [], fieldKinds: "" });
  const optGreenH = ex.option_some(BigInt(greenH), 3);
  const circH = inst.handles.alloc({ kind: "struct", genusId: 31, fields: [2.5], fieldKinds: "f" });
  assert.equal(disp(optGreenH, "opt:enum"), "Color.Green");
  assert.equal(disp(circH, "opt:enum"), "Shape.Circ { r = 2.5 }");
  assert.equal(disp(ex.option_none(3), "opt:enum"), "none");

  // 5. mori / abort ERR### exit code mapping.
  const expectExit = (reason, expectedCode) => {
    assert.throws(
      () => ex.trap(intern(reason), 0),
      (err) => err && err.faberExitCode === expectedCode && err.faberStderr === `abort: ${reason}`
    );
  };
  expectExit("ERR001 missing", 66);
  expectExit("ERR002 denied", 77);
  expectExit("ERR003 not a dir", 74);
  expectExit("ERR006 exists", 73);
  expectExit("ERR007 timed out", 75);
  expectExit("ERR008 refused", 69);
  expectExit("ERR005 bad arg", 70);
  expectExit("plain abort ERR001", 70);
  expectExit("ERR001", 70);
}

// ---------------------------------------------------------------------------
// 2. End-to-end compile + run checks through `host.mjs` (when built)
// ---------------------------------------------------------------------------
function testEndToEnd() {
  if (!hasWasmToolchain()) return;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "faber-display-valor-"));
  const env = {
    ...process.env,
    HOME: path.join(tmpDir, "home"),
    PATH: `${path.dirname(EMITTER_BIN)}:${process.env.PATH || ""}`,
  };
  fs.mkdirSync(env.HOME, { recursive: true });

  const runCase = (name, source, expectedStdout = "", expectedExit = 0, expectedStderr = "") => {
    const dir = path.join(tmpDir, name);
    const outDir = path.join(dir, "out");
    fs.mkdirSync(outDir, { recursive: true });
    const srcPath = path.join(dir, "main.fab");
    fs.writeFileSync(srcPath, source, "utf8");
    execFileSync(FABER_BIN, ["build", "-t", "wasm", "-o", outDir, srcPath], { env, stdio: "pipe" });
    const wasmFile = fs.readdirSync(outDir).find((f) => f.endsWith(".wasm"));
    assert.ok(wasmFile, `${name}: missing wasm output`);
    const run = spawnSync(process.execPath, [HOST_MJS, path.join(outDir, wasmFile)], {
      env,
      encoding: "utf8",
    });
    assert.equal(run.status, expectedExit, `${name}: exit ${run.status} != ${expectedExit} (stderr=${run.stderr})`);
    if (expectedStdout !== "") {
      assert.equal(run.stdout.trimEnd(), expectedStdout, `${name}: stdout mismatch`);
    }
    if (expectedStderr !== "") {
      assert.ok(run.stderr.includes(expectedStderr), `${name}: stderr ${JSON.stringify(run.stderr)} missing ${JSON.stringify(expectedStderr)}`);
    }
  };

  try {
    runCase(
      "anon-record",
      `import from "norma:console"\nmain {\n    let _ p ← { g ← 1.0, w ← 2 }\n    console.out ⇇ "§\\n"(p)\n}\n`,
      "{ g = 1.0, w = 2 }"
    );
    runCase(
      "bool-map-la",
      `+++ toml\nlocale = "la"\n\n+++ faber\nimporta ex "norma:console"\nincipit {\n    varia tabula<bivalens, signatus> m ← vacua\n    m.pone(verum, 1)\n    console.out ⇇ "§\\n"(m)\n    varia copia<bivalens> s ← vacua\n    s.adde(falsum)\n    console.out ⇇ "§\\n"(s)\n}\n`,
      "{verum: 1}\n[falsum]"
    );
    runCase(
      "opt-enum",
      `import from "norma:console"\nunion Shape { Dot, Circ { f64 r } }\nmain {\n    let Shape ∪ none s ← variant Circ { r = 2.5 } ∷ Shape\n    console.out ⇇ "§\\n"(s)\n}\n`,
      "Shape.Circ { r = 2.5 }"
    );
    runCase(
      "mori-err001",
      `import from "norma:console"\nmain {\n    console.out ⇇ "§\\n"("before")\n    panic "ERR001 missing"\n}\n`,
      "before",
      66,
      "abort: ERR001 missing"
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

testDirectRuntime();
testEndToEnd();
console.log("display_valor_test ok");
