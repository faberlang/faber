use super::*;
use std::fs;
use std::process::Command;

#[test]
fn browser_compute_names_and_contexts() {
    assert!(render_browser_compute(None).is_none());
    let assets =
        render_browser_compute(Some(&["one.wasm".into(), "two space.wasm".into()])).unwrap();
    let files = assets.files();
    assert_eq!(
        files.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
        ["browser.mjs", "compute.mjs", "worklet.mjs"]
    );
    assert_eq!(files[0].1, BROWSER_HOST);
    assert!(files[1].1.contains("from './browser.mjs'"));
    let page = &assets.page;
    let worklet = assets.worklet;
    assert!(
        assets
            .entry_export
            .contains("../generated/wasm/compute.mjs")
    );
    assert!(page.contains(r#"["one.wasm","two space.wasm"]"#));
    assert!(page.contains("if (!modules.has(name)) throw"));
    assert!(page.contains("encodeURIComponent(name)"));
    assert!(page.contains("if (!response.ok) throw"));
    assert!(page.contains("instantiateFaber(await compileCompute(name), options)"));
    assert!(page.contains("const module = await compileCompute(name)"));
    assert!(
        page.contains("context.audioWorklet.addModule(new URL('./worklet.mjs', import.meta.url))")
    );
    assert!(page.contains("processorOptions: { module }"));
    assert!(page.contains("message.type === 'ready'") && page.contains("resolve(node)"));
    assert!(
        page.contains("message.type === 'error'")
            && page.contains("fail(new Error(message.message))")
    );
    assert!(
        page.contains("message.type === 'diagnostic'")
            && page.contains("onDiagnostic(message.diagnostic)")
    );
    assert!(page.contains("'processorerror'"));
    assert!(worklet.contains("import { instantiateFaber } from './browser.mjs'"));
    assert!(worklet.contains("instantiateFaber(options.processorOptions.module"));
    assert!(worklet.contains("type: 'ready'"));
    assert!(worklet.contains("type: 'error', message: String(error)"));
    assert!(worklet.contains("type: 'diagnostic', diagnostic"));
    assert!(worklet.contains("Wasm module missing required export:"));
    assert!(worklet.contains("Wasm worklet requires processorOptions.module"));
    assert!(worklet.contains("this.entry("));
    assert_eq!(
        BROWSER_HOST
            .matches("export function instantiateFaber")
            .count(),
        1
    );
    assert!(!BROWSER_HOST.contains("export async function instantiateFaber"));
    assert!(!BROWSER_HOST.contains("createFaberHost"));
    assert!(!BROWSER_HOST.contains("bindInstance"));
    // Keep BROWSER_HOST in lockstep with faber-emit/wasm/runtime/core.mjs GAP-HOST-1 rows
    // and GAP-HOST-2 seam/external identities.
    for name in [
        "__faber_rt_v1_text_cmp",
        "__faber_rt_v1_array_push_f64",
        "__faber_rt_v1_array_get_f64",
        "__faber_rt_v1_array_set_f64",
        "__faber_rt_v1_array_first_f64",
        "__faber_rt_v1_array_last_f64",
        "__faber_rt_v1_text_slice",
        "__faber_rt_v1_text_split",
        "__faber_rt_v1_text_is_empty",
        "__faber_rt_v1_array_slice",
        "__faber_rt_v1_map_put",
        "__faber_rt_v1_map_is_empty",
        "__faber_rt_v1_map_delete",
        "__faber_rt_v1_set_add",
        "__faber_rt_v1_set_contains",
        "__faber_rt_v1_set_length",
        "__faber_rt_v1_set_is_empty",
        "__faber_rt_v1_array_sum_f64",
        "__faber_rt_v1_array_clone",
        "__faber_rt_v1_array_contains_f64",
        "__faber_rt_v1_f64_slice_write",
        "__faber_rt_v1_scalar_math_abs",
        "__faber_rt_v1_scalar_math_sqrt",
        "__faber_rt_v1_scalar_math_rsqrt",
        "__faber_rt_v1_scalar_math_cbrt",
        "__faber_rt_v1_scalar_math_exp",
        "__faber_rt_v1_scalar_math_ln",
        "__faber_rt_v1_scalar_math_log10",
        "__faber_rt_v1_scalar_math_sin",
        "__faber_rt_v1_scalar_math_cos",
        "__faber_rt_v1_scalar_math_tan",
        "__faber_rt_v1_scalar_math_asin",
        "__faber_rt_v1_scalar_math_acos",
        "__faber_rt_v1_scalar_math_atan",
        "__faber_rt_v1_scalar_math_sinh",
        "__faber_rt_v1_scalar_math_cosh",
        "__faber_rt_v1_scalar_math_tanh",
        "__faber_rt_v1_scalar_math_asinh",
        "__faber_rt_v1_scalar_math_acosh",
        "__faber_rt_v1_scalar_math_atanh",
        "__faber_rt_v1_scalar_math_exp2",
        "__faber_rt_v1_scalar_math_expm1",
        "__faber_rt_v1_scalar_math_log1p",
        "__faber_rt_v1_scalar_math_log2",
        "__faber_rt_v1_scalar_atan2",
        "__faber_rt_v1_scalar_hypot",
        "__faber_rt_v1_write_nota_text",
        "__faber_rt_v1_text_i64",
        "__faber_rt_v1_text_f64",
        "__faber_rt_v1_text_i1",
        "__faber_rt_v1_text_ne",
        "__faber_rt_v1_text_truthy",
        "__faber_rt_v1_text_join_list",
        "__faber_rt_v1_text_parse_float",
        "__faber_rt_v1_array_sort_text",
        "__faber_rt_v1_format_i1",
        "__faber_rt_v1_format_f32",
        "__faber_rt_v1_format_i64_i64_i64",
        "__faber_rt_v1_format_i64_i64_i64_i64",
        "__faber_rt_v1_format_text_i64",
        "__faber_rt_v1_format_i64_text",
        "__faber_rt_v1_format_text_i64_i1",
        // GAP-HOST-2: the closed browser seam allow-list, its refusals, and the
        // alias-only faber_external policy must survive an embedded-copy sync.
        "ALLOWED_SEAMS",
        "disallowed browser seam ",
        "\"dom.scope\",",
        "\"dom.text_set\",",
        "\"canvas2d.context\",",
        "\"canvas2d.fill_rect\",",
        "\"audio.context\",",
        "\"audio.play\",",
        "\"audio.on_ended\",",
        "missing seam provider for ",
        "external = null",
        "function resolveExternalImport",
        "desc.module === \"faber_external\"",
        "host faber_external refused: ",
    ] {
        assert!(
            BROWSER_HOST.contains(name),
            "BROWSER_HOST missing host row {name}"
        );
    }
}

#[test]
fn browser_compute_escapes_names_and_keeps_instantiation_off_process() {
    let assets = render_browser_compute(Some(&["quote\"#?.wasm".into()])).unwrap();
    assert!(assets.page.contains(r##"["quote\"#?.wasm"]"##));
    assert!(assets.page.contains("Unknown wasm module"));
    assert!(assets.page.contains("new AudioWorkletNode"));
    let process = assets.worklet.split("  process(").nth(1).unwrap();
    assert!(!process.contains("instantiateFaber"));
    assert!(!process.contains("WebAssembly.compile"));
    assert!(!process.contains("fetch("));
}

fn run_node_worklet_test(module_names: &[&str], test_body: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let names: Vec<String> = module_names.iter().map(|s| (*s).to_owned()).collect();
    let assets = render_browser_compute(Some(&names)).expect("browser compute assets");
    for (name, content) in assets.files() {
        fs::write(dir.path().join(name), content).expect("write asset");
    }

    let harness = format!(
        r#"import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {{ fileURLToPath }} from 'node:url';

// --- Minimal WebAssembly binary builder (self-contained, no external wat2wasm) ---
const uleb = (n) => {{
  const out = [];
  do {{
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  }} while (n !== 0);
  return out;
}};
const sleb = (n) => {{
  const out = [];
  let more = true;
  while (more) {{
    let b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }}
  return out;
}};
const str = (s) => {{
  const bytes = Array.from(new TextEncoder().encode(s));
  return [...uleb(bytes.length), ...bytes];
}};
const vec = (items) => [...uleb(items.length), ...items.flat()];
const sec = (id, payload) => [id, ...uleb(payload.length), ...payload];
const f32Bytes = (v) => Array.from(new Uint8Array(new Float32Array([v]).buffer));
const f64Bytes = (v) => Array.from(new Uint8Array(new Float64Array([v]).buffer));
const funcType = (params, results) => [0x60, ...vec(params), ...vec(results)];
const funcBody = (locals, body) => {{
  const bytes = [...vec(locals), ...body, 0x0b];
  return [...uleb(bytes.length), ...bytes];
}};
const wasmModule = (sections) => new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...sections.flat()]);

const I32 = 0x7f;
const I64 = 0x7e;
const F64 = 0x7c;

// --- Instrumented Web Audio + WebAssembly harness ---
const counters = {{ fetch: 0, compile: 0, instantiate: 0, module: 0 }};
const wasmFiles = new Map();

const origCompile = WebAssembly.compile.bind(WebAssembly);
WebAssembly.compile = async (bytes) => {{
  counters.compile += 1;
  return origCompile(bytes);
}};
const OrigModule = WebAssembly.Module;
WebAssembly.Module = new Proxy(OrigModule, {{
  construct(target, args, newTarget) {{
    counters.module += 1;
    return Reflect.construct(target, args, newTarget);
  }},
}});
const OrigInstance = WebAssembly.Instance;
WebAssembly.Instance = new Proxy(OrigInstance, {{
  construct(target, args, newTarget) {{
    counters.instantiate += 1;
    return Reflect.construct(target, args, newTarget);
  }},
}});

globalThis.fetch = async (url) => {{
  counters.fetch += 1;
  const key = decodeURIComponent(new URL(url).pathname.split('/').pop());
  const bytes = wasmFiles.get(key);
  if (!bytes) return {{ ok: false, status: 404, async arrayBuffer() {{ return new ArrayBuffer(0); }} }};
  return {{
    ok: true,
    status: 200,
    async arrayBuffer() {{ return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength); }},
  }};
}};

const processors = new Map();
const createdNodes = [];
globalThis.AudioWorkletProcessor = class AudioWorkletProcessor {{
  constructor() {{
    this._deliver = null;
    this._queued = [];
    this.port = {{
      postMessage: (data) => {{
        if (this._deliver) this._deliver({{ data }});
        else this._queued.push({{ data }});
      }},
    }};
  }}
}};
globalThis.registerProcessor = (name, cls) => {{
  processors.set(name, cls);
}};
globalThis.AudioWorkletNode = class AudioWorkletNode {{
  constructor(_context, name, options) {{
    this._errorListeners = [];
    this._onmessage = null;
    this._pending = [];
    const Cls = processors.get(name);
    if (!Cls) throw new Error(`Unknown processor: ${{name}}`);
    this.processor = new Cls(options);
    const deliver = (event) => {{
      if (this._holdErrors && event?.data?.type === 'error') {{
        this._heldErrors.push(event);
        return;
      }}
      if (this._onmessage) this._onmessage(event);
      else this._pending.push(event);
    }};
    this._deliverMessage = deliver;
    this._holdErrors = false;
    this._heldErrors = [];
    this._takeHeld = () => {{
      this._holdErrors = false;
      return this._heldErrors.splice(0);
    }};
    this.processor._deliver = deliver;
    for (const queued of this.processor._queued) deliver(queued);
    this.processor._queued = [];
    createdNodes.push(this);
    this.port = {{
      set onmessage(fn) {{
        this._node._onmessage = fn;
        if (fn) {{
          queueMicrotask(() => {{
            while (this._node._pending.length > 0) fn(this._node._pending.shift());
          }});
        }}
      }},
      get onmessage() {{ return this._node._onmessage; }},
      _node: this,
    }};
  }}
  addEventListener(type, fn, opts) {{
    if (type === 'processorerror') this._errorListeners.push({{ fn, once: Boolean(opts?.once) }});
  }}
  _fireProcessorError(event) {{
    const listeners = this._errorListeners.slice();
    this._errorListeners = listeners.filter((l) => !l.once);
    for (const l of listeners) l.fn(event);
  }}
}};

const context = {{
  audioWorklet: {{
    addModule: async (url) => {{
      await import(url.href);
    }},
  }},
}};

const flushMicrotasks = async () => {{
  await Promise.resolve();
  await Promise.resolve();
  // The standalone processorerror is deferred by a macrotask so an already-queued
  // MessagePort task (a separate task) runs first; await a timer tick for it.
  await new Promise((resolve) => setTimeout(resolve, 0));
}};
const runQuantum = (node, channelCount = 2, frameCount = 128, order = 'port-first') => {{
  const output = Array.from({{ length: channelCount }}, () => new Float32Array(frameCount));
  if (order === 'processor-first') node._holdErrors = true;
  try {{
    const keepAlive = node.processor.process([], [output]);
    node._holdErrors = false;
    return {{ keepAlive, output }};
  }} catch (error) {{
    const held = node._takeHeld();
    // The port error was posted before the throw, so its task is queued ahead
    // of any timer the processorerror handler schedules: deliver it as a
    // macrotask, not synchronously (which would mask a microtask deferral).
    if (held.length) setTimeout(() => {{ for (const event of held) node._deliverMessage(event); }}, 0);
    node._fireProcessorError();
    throw error;
  }}
}};

const checksum = (output) => {{
  let sum = 0;
  for (const ch of output) for (let i = 0; i < ch.length; i++) sum += ch[i];
  return sum;
}};

const {{ createComputeWorklet }} = await import('./compute.mjs');
const baseDir = fileURLToPath(new URL('.', import.meta.url));
assert.ok(await fs.stat(baseDir));

{test_body}
"#
    );

    let harness_path = dir.path().join("harness.mjs");
    fs::write(&harness_path, harness).expect("write harness");

    let output = Command::new("node")
        .arg(&harness_path)
        .output()
        .expect("spawn node for worklet test");
    assert!(
        output.status.success(),
        "node worklet harness failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn worklet_process_invokes_wasm_f32_linear_memory_and_preserves_scheduling_laws() {
    run_node_worklet_test(
        &["synth.wasm"],
        r#"
// synth.wasm: exports memory (1 page) and process(outPtr, frames, channels, frameOffset) -> i32.
// Writes val = f32(ch + 1) * 0.25 + f32(frameOffset + i) * 0.001 to planar f32 output buffer.
const synthWasm = wasmModule([
  sec(1, vec([funcType([I32, I32, I32, I32], [I32])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([
    [...str('memory'), 0x02, ...uleb(0)],
    [...str('process'), 0x00, ...uleb(0)],
  ])),
  sec(10, vec([
    // locals: 4=ch (i32), 5=i (i32)
    funcBody([[2, I32]], [
      0x41, 0x00, 0x21, 0x04, // ch = 0
      0x02, 0x40, // block $outer_exit
        0x03, 0x40, // loop $outer
          0x20, 0x04, 0x20, 0x02, 0x4e, // ch >= channels
          0x0d, 0x01, // br_if $outer_exit
          0x41, 0x00, 0x21, 0x05, // i = 0
          0x02, 0x40, // block $inner_exit
            0x03, 0x40, // loop $inner
              0x20, 0x05, 0x20, 0x01, 0x4e, // i >= frames
              0x0d, 0x01, // br_if $inner_exit
              // addr = outPtr + ((ch * frames + i) * 4)
              0x20, 0x00,
              0x20, 0x04, 0x20, 0x01, 0x6c,
              0x20, 0x05, 0x6a,
              0x41, 0x04, 0x6c,
              0x6a,
              // val = f32(ch + 1) * 0.25 + f32(frameOffset + i) * 0.001
              0x20, 0x04, 0x41, 0x01, 0x6a, 0xb2,
              0x43, ...f32Bytes(0.25), 0x94,
              0x20, 0x03, 0x20, 0x05, 0x6a, 0xb2,
              0x43, ...f32Bytes(0.001), 0x94,
              0x92,
              0x38, 0x02, 0x00, // f32.store
              0x20, 0x05, 0x41, 0x01, 0x6a, 0x21, 0x05, // i++
              0x0c, 0x00, // br $inner
            0x0b,
          0x0b,
          0x20, 0x04, 0x41, 0x01, 0x6a, 0x21, 0x04, // ch++
          0x0c, 0x00, // br $outer
        0x0b,
      0x0b,
      0x41, 0x01, // return 1 (keep alive)
    ]),
  ])),
]);
wasmFiles.set('synth.wasm', synthWasm);

const node = await createComputeWorklet(context, 'synth.wasm');
assert.equal(counters.fetch, 1, 'page fetches wasm exactly once');
assert.equal(counters.compile, 1, 'page compiles wasm exactly once');
assert.equal(counters.instantiate, 1, 'worklet instantiates wasm once in constructor');

const q1 = runQuantum(node, 2, 128);
assert.equal(q1.keepAlive, true);
assert.ok(Math.abs(q1.output[0][0] - 0.25) < 1e-6);
assert.ok(Math.abs(q1.output[1][0] - 0.5) < 1e-6);
assert.ok(Math.abs(q1.output[0][10] - (0.25 + 10 * 0.001)) < 1e-5);
const sum1 = checksum(q1.output);
assert.ok(sum1 > 100, `expected non-silent checksum on quantum 1, got ${sum1}`);

const q2 = runQuantum(node, 2, 128);
assert.equal(q2.keepAlive, true);
// frameOffset advanced to 128 on quantum 2
assert.ok(Math.abs(q2.output[0][0] - (0.25 + 128 * 0.001)) < 1e-5);
const sum2 = checksum(q2.output);
assert.ok(sum2 > sum1, `expected advancing frameOffset checksum (${sum2} > ${sum1})`);

// Scheduling law: zero fetch/compile/instantiate during real-time process() calls.
assert.equal(counters.fetch, 1, 'no fetch inside process()');
assert.equal(counters.compile, 1, 'no WebAssembly.compile inside process()');
assert.equal(counters.instantiate, 1, 'no instantiateFaber inside process()');
"#,
    );
}

#[test]
fn worklet_process_invokes_wasm_f64_host_array_and_audio_play_seam() {
    run_node_worklet_test(
        &["faber_f64.wasm", "audio_seam.wasm"],
        r#"
// 1) faber_f64.wasm: uses GAP-HOST-1 array_new / array_push_f64 / f64_slice_write / print_i64
//    and exports output_ptr global (= 64) + memory + process.
const faberF64 = wasmModule([
  sec(1, vec([
    funcType([I32], [I32]),            // 0: array_new(elemKind) -> arrH
    funcType([I32, F64], [I32]),       // 1: array_push_f64(arrH, val) -> arrH
    funcType([I32, I32], [I32]),       // 2: f64_slice_write(arrH, offset) -> count
    funcType([I64], []),               // 3: print_i64(v)
    funcType([I32, I32, I32], [I32]),  // 4: process(outPtr, frames, channels) -> i32
  ])),
  sec(2, vec([
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_array_new'), 0x00, ...uleb(0)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_array_push_f64'), 0x00, ...uleb(1)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_f64_slice_write'), 0x00, ...uleb(2)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_print_i64'), 0x00, ...uleb(3)],
  ])),
  sec(3, vec([uleb(4)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(6, vec([
    // immutable i32 global output_ptr = 64
    [I32, 0x00, 0x41, ...sleb(64), 0x0b],
  ])),
  sec(7, vec([
    [...str('memory'), 0x02, ...uleb(0)],
    [...str('output_ptr'), 0x03, ...uleb(0)],
    [...str('process'), 0x00, ...uleb(4)],
  ])),
  sec(10, vec([
    // locals: 3=arrH, 4=i, 5=total
    funcBody([[3, I32]], [
      // emit diagnostic with outPtr (64) to verify output_ptr global was honored
      0x20, 0x00, 0xac, 0x10, 0x03, // i64.extend_i32_s(outPtr); call print_i64
      0x20, 0x01, 0x20, 0x02, 0x6c, 0x21, 0x05, // total = frames * channels
      0x41, 0x02, 0x10, 0x00, 0x21, 0x03, // arrH = array_new(2)
      0x41, 0x00, 0x21, 0x04, // i = 0
      0x02, 0x40,
        0x03, 0x40,
          0x20, 0x04, 0x20, 0x05, 0x4e,
          0x0d, 0x01,
          0x20, 0x03, 0x44, ...f64Bytes(0.5), 0x10, 0x01, 0x21, 0x03,
          0x20, 0x04, 0x41, 0x01, 0x6a, 0x21, 0x04,
          0x0c, 0x00,
        0x0b,
      0x0b,
      0x20, 0x03, 0x20, 0x00, 0x10, 0x02, 0x1a, // f64_slice_write(arrH, outPtr); drop
      0x41, 0x01, // return 1
    ]),
  ])),
]);
wasmFiles.set('faber_f64.wasm', faberF64);

const diagnostics = [];
const f64Node = await createComputeWorklet(
  context,
  'faber_f64.wasm',
  (d) => diagnostics.push(d),
  { sampleFormat: 'f64' },
);
const f64Res = runQuantum(f64Node, 1, 128);
assert.equal(f64Res.keepAlive, true);
assert.equal(f64Res.output[0][0], 0.5);
assert.equal(f64Res.output[0][127], 0.5);
assert.equal(checksum(f64Res.output), 64.0);
assert.deepEqual(diagnostics, ['64'], 'output_ptr global (64) passed to process and diagnostic forwarded');

// 2) audio_seam.wasm: imports tela::audio.context + tela::audio.play + f64 host array rows.
const audioSeamWasm = wasmModule([
  sec(1, vec([
    funcType([], [I32]),               // 0: audio.context() -> ctxH
    funcType([I32, I32, I32], []),     // 1: audio.play(ctxH, ptr, count)
    funcType([I32], [I32]),            // 2: array_new
    funcType([I32, F64], [I32]),       // 3: array_push_f64
    funcType([I32, I32], [I32]),       // 4: f64_slice_write
    funcType([I32, I32], []),          // 5: process(outPtr, frames)
  ])),
  sec(2, vec([
    [...str('tela'), ...str('audio.context'), 0x00, ...uleb(0)],
    [...str('tela'), ...str('audio.play'), 0x00, ...uleb(1)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_array_new'), 0x00, ...uleb(2)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_array_push_f64'), 0x00, ...uleb(3)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_f64_slice_write'), 0x00, ...uleb(4)],
  ])),
  sec(3, vec([uleb(5)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([
    [...str('memory'), 0x02, ...uleb(0)],
    [...str('process'), 0x00, ...uleb(5)],
  ])),
  sec(10, vec([
    // locals: 2=ctxH, 3=arrH, 4=i, 5=count
    funcBody([[4, I32]], [
      0x10, 0x00, 0x21, 0x02, // ctxH = audio.context()
      0x41, 0x02, 0x10, 0x02, 0x21, 0x03, // arrH = array_new(2)
      0x41, 0x00, 0x21, 0x04, // i = 0
      0x02, 0x40,
        0x03, 0x40,
          0x20, 0x04, 0x20, 0x01, 0x4e,
          0x0d, 0x01,
          0x20, 0x03, 0x44, ...f64Bytes(0.75), 0x10, 0x03, 0x21, 0x03,
          0x20, 0x04, 0x41, 0x01, 0x6a, 0x21, 0x04,
          0x0c, 0x00,
        0x0b,
      0x0b,
      0x20, 0x03, 0x20, 0x00, 0x10, 0x04, 0x21, 0x05, // count = f64_slice_write(arrH, outPtr)
      0x20, 0x02, 0x20, 0x00, 0x20, 0x05, 0x10, 0x01, // audio.play(ctxH, outPtr, count)
    ]),
  ])),
]);
wasmFiles.set('audio_seam.wasm', audioSeamWasm);

const seamNode = await createComputeWorklet(context, 'audio_seam.wasm');
const seamRes = runQuantum(seamNode, 2, 128);
assert.equal(seamRes.keepAlive, true);
assert.equal(seamRes.output[0][0], 0.75);
assert.equal(seamRes.output[1][127], 0.75);
assert.equal(checksum(seamRes.output), 0.75 * 128 * 2);

// Completion events are not implemented by the worklet, even with a valid callback table.
await context.audioWorklet.addModule(new URL('./worklet.mjs', import.meta.url));
const FaberCompute = processors.get('faber-compute');
const { instantiateFaber } = await import('./browser.mjs');
for (const namespace of ['pagina', 'tela', 'web']) {
  const bytes = wasmModule([
    sec(1, vec([funcType([I32, I32], []), funcType([], []), funcType([], [I32])])),
    sec(2, vec([
      [...str(namespace), ...str('audio.on_ended'), 0x00, ...uleb(0)],
      [...str(namespace), ...str('audio.context'), 0x00, ...uleb(2)],
    ])),
    sec(3, vec([uleb(1), uleb(1)])),
    sec(4, vec([[0x70, 0x00, ...uleb(1)]])),
    sec(5, vec([[0x00, ...uleb(1)]])),
    sec(7, vec([
      [...str('memory'), 0x02, ...uleb(0)],
      [...str('process'), 0x00, ...uleb(2)],
      [...str('faber_callables'), 0x01, ...uleb(0)],
    ])),
    sec(9, vec([[0x00, 0x41, 0x00, 0x0b, ...vec([uleb(3)])]])),
    sec(10, vec([
      funcBody([], [0x10, 0x01, 0x41, 0x01, 0x10, 0x00]),
      funcBody([], []),
    ])),
  ]);
  let registered = false;
  const pageContext = {};
  const page = instantiateFaber(bytes, { seams: { audio: {
    context: () => pageContext,
    on_ended: (ctx, callback) => {
      assert.equal(ctx, pageContext);
      assert.equal(typeof callback, 'function');
      callback();
      registered = true;
    },
  } } });
  page.exports.process();
  assert.equal(registered, true, 'page-supplied completion provider remains usable');
  const proc = new FaberCompute({ processorOptions: { module: new WebAssembly.Module(bytes) } });
  assert.equal(proc._queued.length, 1);
  assert.equal(proc._queued[0].data.type, 'error');
  assert.ok(proc._queued[0].data.message.includes(`missing seam provider for ${namespace}::audio.on_ended`));
  assert.throws(() => proc.process([], [[new Float32Array(128)]]), /not initialized/);
}
"#,
    );
}

#[test]
fn worklet_fails_closed_on_missing_module_export_memory_or_runtime_error() {
    run_node_worklet_test(
        &[
            "missing_export.wasm",
            "missing_memory.wasm",
            "negative_status.wasm",
            "trapping.wasm",
            "silent_seam.wasm",
            "tiny_memory.wasm",
            "stop_clean.wasm",
            "custom_entry.wasm",
            "multi_value_linear.wasm",
            "multi_value_seam.wasm",
            "null_ref_status.wasm",
            "bigint_status.wasm",
            "wide_ptr.wasm",
        ],
        r#"
// Helper to load worklet.mjs directly so we can test direct constructor edge cases too.
await context.audioWorklet.addModule(new URL('./worklet.mjs', import.meta.url));
const FaberCompute = processors.get('faber-compute');

// 1) Missing processorOptions.module -> posts error and process() fails closed (throws, not silence).
{
  const proc = new FaberCompute({ processorOptions: {} });
  assert.equal(proc._queued.length, 1);
  assert.equal(proc._queued[0].data.type, 'error');
  assert.match(proc._queued[0].data.message, /processorOptions\.module/);
  assert.throws(
    () => proc.process([], [[new Float32Array(128)]]),
    /Wasm worklet processor is not initialized/,
  );
}

// 2) Existing WebAssembly.Instance rejected (not a WebAssembly.Module).
{
  const trivial = wasmModule([
    sec(1, vec([funcType([], [])])),
    sec(3, vec([uleb(0)])),
    sec(5, vec([[0x00, ...uleb(1)]])),
    sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(0)]])),
    sec(10, vec([funcBody([], [])])),
  ]);
  const inst = new WebAssembly.Instance(new WebAssembly.Module(trivial));
  const proc = new FaberCompute({ processorOptions: { module: inst } });
  assert.equal(proc._queued.length, 1);
  assert.equal(proc._queued[0].data.type, 'error');
  assert.match(proc._queued[0].data.message, /WebAssembly\.Instance/);
  assert.throws(() => proc.process([], [[new Float32Array(128)]]));
}

// 2b) Raw fixture bytes and their ArrayBuffer are rejected before synchronous compilation.
{
  const trivial = wasmModule([
    sec(1, vec([funcType([], [])])),
    sec(3, vec([uleb(0)])),
    sec(5, vec([[0x00, ...uleb(1)]])),
    sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(0)]])),
    sec(10, vec([funcBody([], [])])),
  ]);
  const bytes = trivial.slice();
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  for (const raw of [bytes, buffer]) {
    const modulesBefore = counters.module;
    const proc = new FaberCompute({ processorOptions: { module: raw } });
    assert.equal(proc._queued.length, 1);
    assert.equal(proc._queued[0].data.type, 'error');
    assert.match(proc._queued[0].data.message, /page-compiled WebAssembly\.Module/);
    assert.equal(proc._queued.some((event) => event.data.type === 'ready'), false);
    assert.equal(counters.module, modulesBefore);
    assert.throws(
      () => proc.process([], [[new Float32Array(128)]]),
      /Wasm worklet processor is not initialized/,
    );
  }
  const compiled = await WebAssembly.compile(bytes);
  const modulesBefore = counters.module;
  const proc = new FaberCompute({ processorOptions: { module: compiled } });
  assert.equal(proc._queued.some((event) => event.data.type === 'ready'), true);
  assert.equal(proc._queued.some((event) => event.data.type === 'error'), false);
  assert.equal(counters.module, modulesBefore);
  assert.equal(proc.process([], [[new Float32Array(128)]]), true);
}

// 3) Missing required 'process' export -> createComputeWorklet rejects with clear error.
wasmFiles.set('missing_export.wasm', wasmModule([
  sec(1, vec([funcType([], [])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('other'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [])])),
]));
await assert.rejects(
  () => createComputeWorklet(context, 'missing_export.wasm'),
  /Wasm module missing required export: process/,
);
{
  const callbacks = [];
  await assert.rejects(
    () => createComputeWorklet(context, 'missing_export.wasm', () => {}, {
      onError: (err) => callbacks.push(err.message),
    }),
    /Wasm module missing required export: process/,
  );
  createdNodes.at(-1)._fireProcessorError();
  await flushMicrotasks();
  assert.deepEqual(callbacks, []);
}

// 4) Missing custom 'entry' export -> rejects naming the missing export.
await assert.rejects(
  () => createComputeWorklet(context, 'missing_export.wasm', () => {}, { entry: 'render' }),
  /Wasm module missing required export: render/,
);

// 5) Missing linear 'memory' export -> rejects with clear error.
wasmFiles.set('missing_memory.wasm', wasmModule([
  sec(1, vec([funcType([], [])])),
  sec(3, vec([uleb(0)])),
  sec(7, vec([[...str('process'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [])])),
]));
await assert.rejects(
  () => createComputeWorklet(context, 'missing_memory.wasm'),
  /Wasm module missing required export: memory/,
);

// 6) Negative status from process() -> posts error to onError and throws.
wasmFiles.set('negative_status.wasm', wasmModule([
  sec(1, vec([funcType([], [I32])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [0x41, ...sleb(-1)])])),
]));
{
  const runtimeErrors = [];
  const diagnostics = [];
  const node = await createComputeWorklet(context, 'negative_status.wasm', (line) => diagnostics.push(line), {
    onError: (err) => runtimeErrors.push(err.message),
  });
  assert.throws(() => runQuantum(node, 1, 128), /failed with status -1/);
  await flushMicrotasks();
  assert.equal(runtimeErrors.length, 1);
  assert.match(runtimeErrors[0], /failed with status -1/);
  assert.doesNotMatch(runtimeErrors[0], /Wasm worklet processor failed/);
  node.processor.port.postMessage({ type: 'diagnostic', diagnostic: 'after-fault' });
  assert.deepEqual(diagnostics, ['after-fault']);
  // Subsequent call stays failed closed and does not notify again.
  assert.throws(() => runQuantum(node, 1, 128), /not initialized/);
  await flushMicrotasks();
  assert.equal(runtimeErrors.length, 1);

  const reversed = [];
  const reversedNode = await createComputeWorklet(context, 'negative_status.wasm', () => {}, {
    onError: (err) => reversed.push(err.message),
  });
  assert.throws(() => runQuantum(reversedNode, 1, 128, 'processor-first'), /failed with status -1/);
  await flushMicrotasks();
  assert.equal(reversed.length, 1);
  assert.match(reversed[0], /failed with status -1/);
  assert.doesNotMatch(reversed[0], /Wasm worklet processor failed/);
}

// 7) Runtime wasm trap (unreachable) -> posts error and stays failed closed.
wasmFiles.set('trapping.wasm', wasmModule([
  sec(1, vec([funcType([], [])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [0x00])])), // unreachable
]));
{
  const runtimeErrors = [];
  const node = await createComputeWorklet(context, 'trapping.wasm', () => {}, {
    onError: (err) => runtimeErrors.push(err.message),
  });
  assert.throws(() => runQuantum(node, 1, 128), /unreachable/);
  await flushMicrotasks();
  assert.equal(runtimeErrors.length, 1);
  assert.match(runtimeErrors[0], /unreachable/);
  assert.doesNotMatch(runtimeErrors[0], /Wasm worklet processor failed/);
  assert.throws(() => runQuantum(node, 1, 128), /not initialized/);
  await flushMicrotasks();
  assert.equal(runtimeErrors.length, 1);

  const reversed = [];
  const reversedNode = await createComputeWorklet(context, 'trapping.wasm', () => {}, {
    onError: (err) => reversed.push(err.message),
  });
  assert.throws(() => runQuantum(reversedNode, 1, 128, 'processor-first'), /unreachable/);
  await flushMicrotasks();
  assert.equal(reversed.length, 1);
  assert.match(reversed[0], /unreachable/);
  assert.doesNotMatch(reversed[0], /Wasm worklet processor failed/);
}

// 8) Audio seam module whose process() never calls audio.play -> fails closed (not silent zeros).
wasmFiles.set('silent_seam.wasm', wasmModule([
  sec(1, vec([funcType([I32, I32, I32], []), funcType([], [])])),
  sec(2, vec([[...str('tela'), ...str('audio.play'), 0x00, ...uleb(0)]])),
  sec(3, vec([uleb(1)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(1)]])),
  sec(10, vec([funcBody([], [])])),
]));
{
  const node = await createComputeWorklet(context, 'silent_seam.wasm');
  assert.throws(() => runQuantum(node, 1, 128), /produced no audio samples via audio\.play/);
}

// 9) Out-of-bounds output buffer (0-page memory) -> fails closed with clear bounds error.
wasmFiles.set('tiny_memory.wasm', wasmModule([
  sec(1, vec([funcType([], [I32])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(0)]])), // 0 pages
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [0x41, 0x01])])),
]));
{
  const node = await createComputeWorklet(context, 'tiny_memory.wasm');
  assert.throws(() => runQuantum(node, 1, 128), /Wasm output buffer out of bounds/);
}

// 10) Returning 0 stops processor cleanly after copying final buffer.
wasmFiles.set('stop_clean.wasm', wasmModule([
  sec(1, vec([funcType([I32], [I32])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [0x20, 0x00, 0x43, ...f32Bytes(0.25), 0x38, 0x02, 0x00, 0x41, 0x00])])),
]));
{
  const node = await createComputeWorklet(context, 'stop_clean.wasm');
  const res = runQuantum(node, 1, 128);
  assert.equal(res.keepAlive, false);
  assert.equal(res.output[0][0], 0.25);
}

// Standalone processorerror (no paired port error) stays observable.
{
  const runtimeErrors = [];
  const node = await createComputeWorklet(context, 'stop_clean.wasm', () => {}, {
    onError: (err) => runtimeErrors.push(err.message),
  });
  node._fireProcessorError();
  await flushMicrotasks();
  assert.deepEqual(runtimeErrors, ['Wasm worklet processor failed']);
  const detailed = [];
  const detailedNode = await createComputeWorklet(context, 'stop_clean.wasm', () => {}, {
    onError: (err) => detailed.push(err.message),
  });
  detailedNode._fireProcessorError({ message: 'render quantum crashed' });
  await flushMicrotasks();
  assert.deepEqual(detailed, ['Wasm worklet processor failed: render quantum crashed']);
}

// 11) Custom export name via { entry: 'render' } succeeds and writes non-silent output.
wasmFiles.set('custom_entry.wasm', wasmModule([
  sec(1, vec([funcType([I32], [I32])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('render'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [0x20, 0x00, 0x43, ...f32Bytes(0.5), 0x38, 0x02, 0x00, 0x41, 0x01])])),
]));
{
  const node = await createComputeWorklet(context, 'custom_entry.wasm', () => {}, { entry: 'render' });
  const res = runQuantum(node, 1, 128);
  assert.equal(res.keepAlive, true);
  assert.equal(res.output[0][0], 0.5);
}

// 12) Invalid entry, sampleFormat, or unaligned outputOffset fail closed before ready.
await assert.rejects(
  () => createComputeWorklet(context, 'custom_entry.wasm', () => {}, { entry: '' }),
  /entry option must be a non-empty string/,
);
await assert.rejects(
  () => createComputeWorklet(context, 'custom_entry.wasm', () => {}, { entry: 'render', sampleFormat: 'i16' }),
  /Unsupported wasm worklet sampleFormat: i16/,
);
await assert.rejects(
  () => createComputeWorklet(context, 'custom_entry.wasm', () => {}, { entry: 'render', outputOffset: 3 }),
  /Invalid wasm worklet outputOffset: 3/,
);

// 13) Multi-value linear return (result i32 i32) -> reports entry-specific ABI error, throws, stays failed.
wasmFiles.set('multi_value_linear.wasm', wasmModule([
  sec(1, vec([funcType([], [I32, I32])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([
    [...str('memory'), 0x02, ...uleb(0)],
    [...str('process'), 0x00, ...uleb(0)],
    [...str('render'), 0x00, ...uleb(0)],
  ])),
  sec(10, vec([funcBody([], [0x41, ...sleb(-1), 0x41, ...sleb(1)])])),
]));
{
  const runtimeErrors = [];
  const node = await createComputeWorklet(context, 'multi_value_linear.wasm', () => {}, {
    onError: (err) => runtimeErrors.push(err.message),
  });
  assert.throws(
    () => runQuantum(node, 1, 128),
    /Wasm export 'process' returned invalid status ABI \(array\)/,
  );
  assert.ok(
    runtimeErrors.some((m) => m.includes("Wasm export 'process' returned invalid status ABI (array)")),
  );
  assert.throws(() => runQuantum(node, 1, 128), /not initialized/);
}
{
  const runtimeErrors = [];
  const node = await createComputeWorklet(context, 'multi_value_linear.wasm', () => {}, {
    entry: 'render',
    onError: (err) => runtimeErrors.push(err.message),
  });
  assert.throws(
    () => runQuantum(node, 1, 128),
    /Wasm export 'render' returned invalid status ABI \(array\)/,
  );
  assert.ok(
    runtimeErrors.some((m) => m.includes("Wasm export 'render' returned invalid status ABI (array)")),
  );
  assert.throws(() => runQuantum(node, 1, 128), /not initialized/);
}

// 14) Audio seam module that plays samples then returns multi-value (result i32 i32) ->
//     reports entry-specific ABI error, throws, clears output, and stays failed.
wasmFiles.set('multi_value_seam.wasm', wasmModule([
  sec(1, vec([
    funcType([], [I32]),               // 0: audio.context() -> ctxH
    funcType([I32, I32, I32], []),     // 1: audio.play(ctxH, ptr, count)
    funcType([I32, I32], [I32, I32]),  // 2: process(outPtr, frames) -> (i32, i32)
  ])),
  sec(2, vec([
    [...str('tela'), ...str('audio.context'), 0x00, ...uleb(0)],
    [...str('tela'), ...str('audio.play'), 0x00, ...uleb(1)],
  ])),
  sec(3, vec([uleb(2)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([
    [...str('memory'), 0x02, ...uleb(0)],
    [...str('process'), 0x00, ...uleb(2)],
  ])),
  sec(10, vec([
    funcBody([], [
      0x20, 0x00, 0x44, ...f64Bytes(0.5), 0x39, 0x03, 0x00, // f64.store outPtr, 0.5
      0x10, 0x00, 0x20, 0x00, 0x20, 0x01, 0x10, 0x01,       // audio.play(audio.context(), outPtr, frames)
      0x41, ...sleb(-1), 0x41, ...sleb(1),                  // return (-1, 1)
    ]),
  ])),
]));
{
  const runtimeErrors = [];
  const node = await createComputeWorklet(context, 'multi_value_seam.wasm', () => {}, {
    onError: (err) => runtimeErrors.push(err.message),
  });
  const directOutput = [new Float32Array(128)];
  assert.throws(
    () => node.processor.process([], [directOutput]),
    /Wasm export 'process' returned invalid status ABI \(array\)/,
  );
  assert.equal(node.processor.seamWritten, true, 'seam fixture must play samples before failing status ABI');
  assert.equal(checksum(directOutput), 0, 'failed seam quantum must not leave samples in output');
  assert.ok(
    runtimeErrors.some((m) => m.includes("Wasm export 'process' returned invalid status ABI (array)")),
  );
  assert.throws(() => runQuantum(node, 1, 128), /not initialized/);
}

// 15) Reference return (result externref -> null) -> reports entry-specific ABI error, throws, stays failed.
const EXTERNREF = 0x6f;
wasmFiles.set('null_ref_status.wasm', wasmModule([
  sec(1, vec([funcType([], [EXTERNREF])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [0xd0, EXTERNREF])])),
]));
{
  const runtimeErrors = [];
  const node = await createComputeWorklet(context, 'null_ref_status.wasm', () => {}, {
    onError: (err) => runtimeErrors.push(err.message),
  });
  assert.throws(
    () => runQuantum(node, 1, 128),
    /Wasm export 'process' returned invalid status ABI \(null\)/,
  );
  assert.ok(
    runtimeErrors.some((m) => m.includes("Wasm export 'process' returned invalid status ABI (null)")),
  );
  assert.throws(() => runQuantum(node, 1, 128), /not initialized/);
}

// 16) BigInt (i64) status preserves keep-alive, zero termination, and negative failure.
wasmFiles.set('bigint_status.wasm', wasmModule([
  sec(1, vec([funcType([I32], [I64])])),
  sec(3, vec([uleb(0), uleb(0), uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([
    [...str('memory'), 0x02, ...uleb(0)],
    [...str('ok_i64'), 0x00, ...uleb(0)],
    [...str('stop_i64'), 0x00, ...uleb(1)],
    [...str('neg_i64'), 0x00, ...uleb(2)],
  ])),
  sec(10, vec([
    funcBody([], [0x20, 0x00, 0x43, ...f32Bytes(0.75), 0x38, 0x02, 0x00, 0x42, 0x01]),
    funcBody([], [0x20, 0x00, 0x43, ...f32Bytes(0.25), 0x38, 0x02, 0x00, 0x42, 0x00]),
    funcBody([], [0x42, ...sleb(-1)]),
  ])),
]));
{
  const okNode = await createComputeWorklet(context, 'bigint_status.wasm', () => {}, { entry: 'ok_i64' });
  const okRes = runQuantum(okNode, 1, 128);
  assert.equal(okRes.keepAlive, true);
  assert.equal(okRes.output[0][0], 0.75);

  const stopNode = await createComputeWorklet(context, 'bigint_status.wasm', () => {}, { entry: 'stop_i64' });
  const stopRes = runQuantum(stopNode, 1, 128);
  assert.equal(stopRes.keepAlive, false);
  assert.equal(stopRes.output[0][0], 0.25);

  const runtimeErrors = [];
  const negNode = await createComputeWorklet(context, 'bigint_status.wasm', () => {}, {
    entry: 'neg_i64',
    onError: (err) => runtimeErrors.push(err.message),
  });
  assert.throws(() => runQuantum(negNode, 1, 128), /Wasm export 'neg_i64' failed with status -1/);
  assert.ok(runtimeErrors.some((m) => m.includes("Wasm export 'neg_i64' failed with status -1")));
  assert.throws(() => runQuantum(negNode, 1, 128), /not initialized/);
}
// 13) Offsets outside the unsigned wasm32 range wrap at the i32 call boundary.
// Reject seam and linear output before ready, and an oversized exported pointer.
const wrapped = [2 ** 32, 2 ** 32 + 8];
for (const outputOffset of wrapped) {
  await assert.rejects(
    () => createComputeWorklet(context, 'silent_seam.wasm', () => {}, { outputOffset }),
    new RegExp(`Invalid wasm worklet outputOffset: ${outputOffset}`),
  );
  await assert.rejects(
    () => createComputeWorklet(context, 'custom_entry.wasm', () => {}, { entry: 'render', outputOffset }),
    new RegExp(`Invalid wasm worklet outputOffset: ${outputOffset}`),
  );
}
// i64 global output_ptr = 2**32 (SLEB 0x80 0x80 0x80 0x80 0x10). process is unreachable
// so a call before refusal would surface as a trap, not the offset error.
wasmFiles.set('wide_ptr.wasm', wasmModule([
  sec(1, vec([funcType([], [])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(6, vec([[0x7e, 0x00, 0x42, 0x80, 0x80, 0x80, 0x80, 0x10, 0x0b]])),
  sec(7, vec([
    [...str('memory'), 0x02, ...uleb(0)],
    [...str('output_ptr'), 0x03, ...uleb(0)],
    [...str('process'), 0x00, ...uleb(0)],
  ])),
  sec(10, vec([funcBody([], [0x00])])),
]));
await assert.rejects(
  () => createComputeWorklet(context, 'wide_ptr.wasm'),
  /Invalid wasm worklet outputOffset: 4294967296/,
);
"#,
    );
}

#[test]
fn browser_host_runs_teaching_print_list_string_format_program() {
    run_node_worklet_test(
        &["teaching_print_list_string.wasm"],
        r#"
const F32 = 0x7d;
const { loadCompute } = await import('./compute.mjs');

// Pack UTF-8 string literals into linear memory at offset 0.
const literals = [
  'gamma,alpha,beta',          // 0
  ',',                         // 1
  ' | ',                       // 2
  'items (§): §',              // 3
  '§ [count=§, sorted=§]',     // 4
  'dims=§x§x§',                // 5
  'quad=§,§,§,§',              // 6
  'flag=§',                    // 7
  'ratio=§',                   // 8
  '  3.5  ',                   // 9
  'not-a-float',               // 10
  'label=§ count=§',           // 11
];
let cursor = 0;
const litMeta = [];
const dataBytes = [];
for (const text of literals) {
  const encoded = Array.from(new TextEncoder().encode(text));
  litMeta.push({ ptr: cursor, len: encoded.length });
  dataBytes.push(...encoded);
  cursor += encoded.length;
}
const pushLit = (idx) => [
  0x41, ...sleb(litMeta[idx].ptr),
  0x41, ...sleb(litMeta[idx].len),
  0x10, 0x00, // call text_from_mem
];

const teachingWasm = wasmModule([
  sec(1, vec([
    funcType([I32, I32], [I32]),                 // 0: text_from_mem(ptr, len) -> h
    funcType([I32, I32], [I32]),                 // 1: text_split(h, sep) -> arrH
    funcType([I32], [I32]),                      // 2: array_sort_text(arrH) -> arrH
    funcType([I32, I32], [I32]),                 // 3: text_join_list(arrH, sep) -> h
    funcType([I32], [I64]),                      // 4: array_length(arrH) -> i64
    funcType([I32, I32], [I32]),                 // 5: text_ne(a, b) -> i32
    funcType([I32], [I32]),                      // 6: text_truthy(h) -> i32
    funcType([I32, I64, I32], [I32]),            // 7: format_i64_text(tpl, i64, text) -> h
    funcType([I32, I32, I64, I32], [I32]),       // 8: format_text_i64_i1(tpl, text, i64, i1) -> h
    funcType([I32, I64, I64, I64], [I32]),       // 9: format_i64_i64_i64(tpl, a, b, c) -> h
    funcType([I32, I64, I64, I64, I64], [I32]),  // 10: format_i64_i64_i64_i64(tpl, a, b, c, d) -> h
    funcType([I32, I32], [I32]),                 // 11: format_i1(tpl, i1) -> h
    funcType([I32, F32], [I32]),                 // 12: format_f32(tpl, f32) -> h
    funcType([I32, I32, I64], [I32]),            // 13: format_text_i64(tpl, text, i64) -> h
    funcType([I32], [F64]),                      // 14: text_parse_float(h) -> f64
    funcType([I32], []),                         // 15: write_nota_text(h)
    funcType([F64], []),                         // 16: print_f64(v)
    funcType([], []),                            // 17: main()
    funcType([], [F64]),                         // 18: bad_parse() -> f64
  ])),
  sec(2, vec([
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_text_from_mem'), 0x00, ...uleb(0)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_text_split'), 0x00, ...uleb(1)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_array_sort_text'), 0x00, ...uleb(2)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_text_join_list'), 0x00, ...uleb(3)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_array_length'), 0x00, ...uleb(4)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_text_ne'), 0x00, ...uleb(5)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_text_truthy'), 0x00, ...uleb(6)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_format_i64_text'), 0x00, ...uleb(7)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_format_text_i64_i1'), 0x00, ...uleb(8)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_format_i64_i64_i64'), 0x00, ...uleb(9)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_format_i64_i64_i64_i64'), 0x00, ...uleb(10)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_format_i1'), 0x00, ...uleb(11)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_format_f32'), 0x00, ...uleb(12)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_format_text_i64'), 0x00, ...uleb(13)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_text_parse_float'), 0x00, ...uleb(14)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_write_nota_text'), 0x00, ...uleb(15)],
    [...str('faber_rt_v1'), ...str('__faber_rt_v1_print_f64'), 0x00, ...uleb(16)],
  ])),
  sec(3, vec([uleb(17), uleb(18)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([
    [...str('memory'), 0x02, ...uleb(0)],
    [...str('main'), 0x00, ...uleb(17)],
    [...str('bad_parse'), 0x00, ...uleb(18)],
  ])),
  sec(10, vec([
    // main: locals 0=rawH, 1=arrH, 2=joinedH, 3=changed(i32), 4=count(i64)
    funcBody([[4, I32], [1, I64]], [
      // rawH = "gamma,alpha,beta"
      ...pushLit(0), 0x21, 0x00,
      // arrH = array_sort_text(text_split(rawH, ","))
      0x20, 0x00, ...pushLit(1), 0x10, 0x01, 0x10, 0x02, 0x21, 0x01,
      // count = array_length(arrH)
      0x20, 0x01, 0x10, 0x04, 0x21, 0x04,
      // joinedH = text_join_list(arrH, " | ")
      0x20, 0x01, ...pushLit(2), 0x10, 0x03, 0x21, 0x02,
      // changed = text_ne(rawH, joinedH) & text_truthy(joinedH)
      0x20, 0x00, 0x20, 0x02, 0x10, 0x05, 0x20, 0x02, 0x10, 0x06, 0x71, 0x21, 0x03,
      // write_nota_text(format_i64_text("items (§): §", count, joinedH))
      ...pushLit(3), 0x20, 0x04, 0x20, 0x02, 0x10, 0x07, 0x10, 0x0f,
      // write_nota_text(format_text_i64_i1("§ [count=§, sorted=§]", joinedH, count, changed))
      ...pushLit(4), 0x20, 0x02, 0x20, 0x04, 0x20, 0x03, 0x10, 0x08, 0x10, 0x0f,
      // write_nota_text(format_text_i64("label=§ count=§", joinedH, count))
      ...pushLit(11), 0x20, 0x02, 0x20, 0x04, 0x10, 0x0d, 0x10, 0x0f,
      // write_nota_text(format_i64_i64_i64("dims=§x§x§", 2, 3, 4))
      ...pushLit(5), 0x42, ...sleb(2), 0x42, ...sleb(3), 0x42, ...sleb(4), 0x10, 0x09, 0x10, 0x0f,
      // write_nota_text(format_i64_i64_i64_i64("quad=§,§,§,§", 1, 2, 3, 4))
      ...pushLit(6), 0x42, ...sleb(1), 0x42, ...sleb(2), 0x42, ...sleb(3), 0x42, ...sleb(4), 0x10, 0x0a, 0x10, 0x0f,
      // write_nota_text(format_i1("flag=§", changed))
      ...pushLit(7), 0x20, 0x03, 0x10, 0x0b, 0x10, 0x0f,
      // write_nota_text(format_f32("ratio=§", f32.const …))
      ...pushLit(8), 0x43, ...f32Bytes(0.1), 0x10, 0x0c, 0x10, 0x0f,
      ...pushLit(8), 0x43, ...f32Bytes(-0), 0x10, 0x0c, 0x10, 0x0f,
      ...pushLit(8), 0x43, ...f32Bytes(1e-7), 0x10, 0x0c, 0x10, 0x0f,
      ...pushLit(8), 0x43, ...f32Bytes(1e11), 0x10, 0x0c, 0x10, 0x0f,
      // print_f64(text_parse_float("  3.5  "))
      ...pushLit(9), 0x10, 0x0e, 0x10, 0x10,
    ]),
    // bad_parse: text_parse_float("not-a-float") -> throws
    funcBody([], [
      ...pushLit(10), 0x10, 0x0e,
    ]),
  ])),
  sec(11, vec([[0x00, 0x41, ...sleb(0), 0x0b, ...uleb(dataBytes.length), ...dataBytes]])),
]);
wasmFiles.set('teaching_print_list_string.wasm', teachingWasm);

const lines = [];
const loaded = await loadCompute('teaching_print_list_string.wasm', {
  onDiagnostic: (line) => lines.push(line),
});
loaded.exports.main();
assert.deepEqual(lines, [
  'items (3): alpha | beta | gamma',
  'alpha | beta | gamma [count=3, sorted=true]',
  'label=alpha | beta | gamma count=3',
  'dims=2x3x4',
  'quad=1,2,3,4',
  'flag=true',
  'ratio=0.1',
  'ratio=-0.0',
  'ratio=0.0000001',
  'ratio=100000000000.0',
  '3.5',
]);
assert.throws(() => loaded.exports.bad_parse(), /invalid float text/);
"#,
    );
}

#[test]
fn worklet_diagnostic_callback_exception_surfaces_after_ready() {
    run_node_worklet_test(
        &["diag_ready.wasm"],
        r#"
wasmFiles.set('diag_ready.wasm', wasmModule([
  sec(1, vec([funcType([], [])])),
  sec(3, vec([uleb(0)])),
  sec(5, vec([[0x00, ...uleb(1)]])),
  sec(7, vec([[...str('memory'), 0x02, ...uleb(0)], [...str('process'), 0x00, ...uleb(0)]])),
  sec(10, vec([funcBody([], [])])),
]));

const deliver = (node, diagnostic) => {
  node.port.onmessage({ data: { type: 'diagnostic', diagnostic } });
};

// After ready, no onError: the original exception escapes the port handler.
{
  const seen = [];
  const boom = new Error('sink failed');
  const node = await createComputeWorklet(context, 'diag_ready.wasm', (d) => {
    seen.push(d);
    throw boom;
  });
  assert.throws(() => deliver(node, '64'), (err) => err === boom);
  assert.deepEqual(seen, ['64']);
  assert.throws(() => deliver(node, 'later'), (err) => err === boom);
  assert.deepEqual(seen, ['64', 'later'], 'later diagnostic still reaches the callback');
}

// After ready, onError receives that same exception exactly once per delivery.
{
  const seen = [];
  const errors = [];
  const boom = new Error('sink failed');
  const node = await createComputeWorklet(context, 'diag_ready.wasm', (d) => {
    seen.push(d);
    throw boom;
  }, {
    onError: (err) => errors.push(err),
  });
  deliver(node, '64');
  assert.equal(errors.length, 1);
  assert.equal(errors[0], boom);
  deliver(node, 'later');
  assert.deepEqual(seen, ['64', 'later']);
  assert.equal(errors.length, 2);
  assert.equal(errors[1], boom);
}
"#,
    );
}

#[test]
fn browser_host_wasm_text_scalar_order() {
    run_node_worklet_test(
        &["scalar_order.wasm"],
        r#"
const { buildFaberHost } = await import('./browser.mjs');
// Re-export the runtime imports through wasm so all calls cross the wasm ABI.
const imports = [
  ['__faber_rt_v1_text_cmp', 0],
  ['__faber_rt_v1_array_new', 1],
  ['__faber_rt_v1_array_push', 2],
  ['__faber_rt_v1_array_sort_text', 1],
  ['__faber_rt_v1_array_get', 3],
  ['__faber_rt_v1_array_sort', 1],
];
const wasm = wasmModule([
  sec(1, vec([
    funcType([I32, I32], [I32]),
    funcType([I32], [I32]),
    funcType([I32, I64], [I32]),
    funcType([I32, I64], [I64]),
  ])),
  sec(2, vec(imports.map(([name, type]) => [...str('faber_rt_v1'), ...str(name), 0x00, ...uleb(type)]))),
  sec(7, vec(imports.map(([name], i) => [...str(name), 0x00, ...uleb(i)]))),
]);
const host = buildFaberHost();
const e = host.instantiate(wasm).exports;
const cmp = e.__faber_rt_v1_text_cmp;
const x = host.texts.intern('\u{10000}');
const y = host.texts.intern('\u{e000}');
const prefix = host.texts.intern('\u{10000}a');
assert.equal(cmp(x, y), 1);
assert.equal(cmp(y, x), -1);
assert.equal(cmp(x, x), 0);
assert.equal(cmp(x, prefix), -1);
assert.equal(cmp(prefix, x), 1);
const h = e.__faber_rt_v1_array_new(3);
e.__faber_rt_v1_array_push(h, BigInt(x));
e.__faber_rt_v1_array_push(h, BigInt(y));
assert.equal(e.__faber_rt_v1_array_sort_text(h), h);
assert.equal(host.texts.read(Number(e.__faber_rt_v1_array_get(h, 0n))), '\u{e000}');
assert.equal(host.texts.read(Number(e.__faber_rt_v1_array_get(h, 1n))), '\u{10000}');
const numbers = e.__faber_rt_v1_array_new(0);
e.__faber_rt_v1_array_push(numbers, 10n);
e.__faber_rt_v1_array_push(numbers, 2n);
assert.equal(e.__faber_rt_v1_array_sort(numbers), numbers);
assert.equal(e.__faber_rt_v1_array_get(numbers, 0n), 2n);
assert.equal(e.__faber_rt_v1_array_get(numbers, 1n), 10n);
"#,
    );
}

#[test]
fn browser_host_audio_on_ended_validates_and_dispatches() {
    run_node_worklet_test(
        &["audio.wasm"],
        r#"
const { instantiateFaber } = await import('./browser.mjs');
const audioWasm = (module, tableExport = 'faber_callables', populated = true) => wasmModule([
  sec(1, vec([
    funcType([], [I32]), funcType([I32, I32], []),
    funcType([I32], []), funcType([], []),
  ])),
  sec(2, vec([
    [...str(module), ...str('audio.context'), 0x00, ...uleb(0)],
    [...str(module), ...str('audio.on_ended'), 0x00, ...uleb(1)],
  ])),
  sec(3, vec([uleb(2), uleb(3)])),
  sec(4, vec([[0x70, 0x00, ...uleb(2)]])),
  sec(6, vec([[I32, 0x01, 0x41, 0x00, 0x0b]])),
  sec(7, vec([
    [...str('main'), 0x00, ...uleb(2)],
    [...str('count'), 0x03, ...uleb(0)],
    [...str(tableExport), 0x01, ...uleb(0)],
  ])),
  ...(populated ? [sec(9, vec([[0x00, 0x41, 0x00, 0x0b, ...vec([uleb(3)])]]))] : []),
  sec(10, vec([
    funcBody([], [0x10, 0x00, 0x20, 0x00, 0x10, 0x01]),
    funcBody([], [0x23, 0x00, 0x41, 0x01, 0x6a, 0x24, 0x00]),
  ])),
]);

for (const module of ['pagina', 'tela', 'web']) {
  let registrations = 0;
  let callback;
  const seams = { audio: {
    context: () => 42,
    on_ended: (ctx, cb) => { assert.equal(ctx, 42); registrations++; callback = cb; },
  } };
  const instantiate = (name, populated = true) =>
    instantiateFaber(audioWasm(module, name, populated), { seams }).exports;
  for (const [name, populated, id] of [
    ['hidden', true, 1], ['faber_callables', true, 0],
    ['faber_callables', true, -1], ['faber_callables', true, 3],
    ['faber_callables', true, 2], ['faber_callables', false, 1],
  ]) {
    const exports = instantiate(name, populated);
    assert.throws(() => exports.main(id), (error) =>
      error.message === `${module}::audio.on_ended invalid callable target ${id}`);
    assert.equal(registrations, 0);
  }
  const exports = instantiate('faber_callables');
  exports.main(1);
  assert.equal(registrations, 1);
  assert.equal(exports.count.value, 0);
  callback();
  assert.equal(exports.count.value, 1);
  assert.throws(() => instantiateFaber(audioWasm(module), { seams: { audio: { context: () => 42 } } }),
    (error) => error.message.includes(`missing seam provider for ${module}::audio.on_ended`));
}
"#,
    );
}

#[allow(dead_code)]
#[path = "../build.rs"]
mod build_script;

#[test]
fn browser_host_bundler_normalizes_crlf_runtime_sources() {
    let runtime_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../emitters/wasm/runtime");
    let temp = tempfile::tempdir().unwrap();
    for name in ["vector.mjs", "tensor.mjs", "core.mjs"] {
        let lf = fs::read_to_string(runtime_dir.join(name))
            .unwrap()
            .replace("\r\n", "\n");
        let crlf = lf.replace('\n', "\r\n");
        assert!(
            crlf.contains("\r\n"),
            "{name} should have CRLF fixture bytes"
        );
        fs::write(temp.path().join(name), crlf).unwrap();
    }

    let bundled = build_script::bundle_browser_host_from_dir(temp.path()).unwrap();
    assert!(!bundled.contains('\r'));
    assert_eq!(bundled, BROWSER_HOST);
}
