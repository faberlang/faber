//! Browser-product compute loader assets, generated only for configured wasm products.
//!
//! The caller supplies the basenames actually copied into its staging directory. The
//! resulting modules live beside those binaries in `generated/wasm`.
//!
//! Scheduling and host ABI laws (preserved from the browser wasm host contract):
//! - Compile wasm asynchronously on the page (`WebAssembly.compile`) and pass the compiled
//!   `WebAssembly.Module` into the worklet via structured cloning (`processorOptions`, never
//!   a transfer list).
//! - Instantiate synchronously on the worklet scope via `instantiateFaber` in the
//!   `AudioWorkletProcessor` constructor; never `fetch`, compile, or instantiate inside
//!   `process()`.
//! - Each worklet instance owns isolated host state and invokes its configured wasm export
//!   each quantum, failing closed on missing module, missing export, missing linear memory,
//!   or runtime/ABI errors rather than emitting undiagnosed silence.

/// Real browser host ABI, bundled at build time from `emitters/wasm/runtime/{vector,tensor,core}.mjs`
/// so installed builders stay in lockstep with the canonical `wasm` emitter runtime without a source checkout.
pub const BROWSER_HOST: &str = include_str!(concat!(env!("OUT_DIR"), "/browser_host.mjs"));

/// Generated assets for an opted-in product. The entry export is appended after TS compilation.
pub struct BrowserComputeAssets {
    /// Page-side loader module.
    pub page: String,
    /// Audio worklet module.
    pub worklet: &'static str,
    /// Browser host ABI module.
    pub host: &'static str,
    /// Export added to the generated page entry.
    pub entry_export: &'static str,
}

impl BrowserComputeAssets {
    /// Files to publish beside the copied wasm modules.
    pub fn files(&self) -> [(&'static str, &str); 3] {
        [
            ("browser.mjs", self.host),
            ("compute.mjs", &self.page),
            ("worklet.mjs", self.worklet),
        ]
    }
}

/// Render only when wasm is configured, using the representable copied module basenames.
pub fn render_browser_compute(names: Option<&[String]>) -> Option<BrowserComputeAssets> {
    let names = names?;
    let names = serde_json::json!(names).to_string();
    let page = format!(
        r#"import {{ instantiateFaber }} from './browser.mjs';
const modules = new Set({names});
async function compileCompute(name) {{
  if (!modules.has(name)) throw new Error(`Unknown wasm module: ${{name}}`);
  let response;
  try {{
    response = await fetch(new URL(encodeURIComponent(name), import.meta.url));
  }} catch (err) {{
    throw new Error(`Wasm fetch failed for '${{name}}': ${{err?.message ?? String(err)}}`, {{
      cause: err,
    }});
  }}
  if (!response.ok) throw new Error(`Wasm fetch failed for '${{name}}': ${{response.status}}`);
  let bytes;
  try {{
    bytes = await response.arrayBuffer();
  }} catch (err) {{
    throw new Error(`Wasm fetch body read failed for '${{name}}': ${{err?.message ?? String(err)}}`, {{
      cause: err,
    }});
  }}
  try {{
    return await WebAssembly.compile(bytes);
  }} catch (err) {{
    throw new Error(`Wasm compilation failed for '${{name}}': ${{err?.message ?? String(err)}}`, {{
      cause: err,
    }});
  }}
}}
export async function loadCompute(name, options = {{}}) {{
  return instantiateFaber(await compileCompute(name), options);
}}
export async function createComputeWorklet(context, name, onDiagnostic = () => {{}}, options = null) {{
  const module = await compileCompute(name);
  await context.audioWorklet.addModule(new URL('./worklet.mjs', import.meta.url));
  const onError = typeof options?.onError === 'function' ? options.onError : null;
  const processorConfig = options && typeof options === 'object'
    ? Object.fromEntries(Object.entries(options).filter(([key]) => key !== 'onError'))
    : null;
  const workletOptions = processorConfig && Object.keys(processorConfig).length > 0
    ? {{ processorOptions: {{ ...processorConfig, module }} }}
    : {{ processorOptions: {{ module }} }};
  const node = new AudioWorkletNode(context, 'faber-compute', workletOptions);
  return new Promise((resolve, reject) => {{
    let settled = false;
    let terminalReported = false;
    let deferredProcessor = null;
    const publish = (error) => {{
      if (!settled) {{
        settled = true;
        reject(error);
      }} else if (onError) {{
        onError(error);
      }}
    }};
    // One terminal fault: the worklet posts the cause and rethrows, and the
    // page also receives processorerror. Report the port cause when it arrives;
    // otherwise the processor event stands alone. Defer the processor event by
    // a macrotask (not a microtask): a MessagePort message and processorerror
    // are separate tasks, so a queued port task must run first.
    const fail = (error) => {{
      if (terminalReported) return;
      terminalReported = true;
      deferredProcessor = null;
      publish(error);
    }};
    node.addEventListener('processorerror', (event) => {{
      if (terminalReported) return;
      const detail = event?.message ? `: ${{event.message}}` : '';
      deferredProcessor = new Error(`Wasm worklet processor failed${{detail}}`);
      setTimeout(() => {{
        if (deferredProcessor && !terminalReported) fail(deferredProcessor);
      }}, 0);
    }}, {{ once: true }});
    node.port.onmessage = (event) => {{
      const message = event.data;
      if (message.type === 'diagnostic') {{
        try {{
          if (typeof onDiagnostic === 'function') onDiagnostic(message.diagnostic);
        }} catch (error) {{
          // Before ready, reject startup. After ready, route to onError once.
          // With no onError, rethrow so the page reports the original exception.
          if (!settled) fail(error);
          else if (onError) onError(error);
          else throw error;
        }}
      }}
      else if (message.type === 'ready') {{
        if (!settled) {{
          settled = true;
          resolve(node);
        }}
      }}
      else if (message.type === 'error') {{
        deferredProcessor = null;
        fail(new Error(message.message));
      }}
    }};
  }});
}}
"#
    );
    Some(BrowserComputeAssets {
        page,
        worklet: WORKLET,
        host: BROWSER_HOST,
        entry_export: "\nexport { loadCompute, createComputeWorklet } from '../generated/wasm/compute.mjs';\n",
    })
}

const WORKLET: &str = r#"// AudioWorklet compute processor: instantiates a page-compiled WebAssembly.Module once in
// the constructor and invokes its exported entry each render quantum (never fetch/compile/
// instantiate inside process). Missing module, export, or memory fails closed.
import { instantiateFaber } from './browser.mjs';
class FaberCompute extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.compute = null;
    this.entry = null;
    this.entryName = 'process';
    this.sampleFormat = 'f32';
    this.outputOffset = 0;
    this.usesAudioSeam = false;
    this.currentOutput = null;
    this.seamWritten = false;
    this.cachedBuffer = null;
    this.cachedSamples = 0;
    this.cachedView = null;
    this.frameOffset = 0;
    this.failed = false;
    try {
      const opts = options?.processorOptions;
      if (!opts || !opts.module) {
        throw new Error('Wasm worklet requires processorOptions.module');
      }
      if (opts.module instanceof WebAssembly.Instance) {
        throw new TypeError('instantiateFaber does not accept an existing WebAssembly.Instance');
      }
      if (!(opts.module instanceof WebAssembly.Module)) {
        throw new TypeError(
          'Wasm worklet requires a page-compiled WebAssembly.Module; raw wasm bytes are not compiled on the audio thread'
        );
      }
      if (opts.entry !== undefined) {
        if (typeof opts.entry !== 'string' || opts.entry.length === 0) {
          throw new Error('Wasm worklet entry option must be a non-empty string');
        }
        this.entryName = opts.entry;
      }
      if (opts.sampleFormat !== undefined) {
        if (opts.sampleFormat !== 'f32' && opts.sampleFormat !== 'f64') {
          throw new Error(`Unsupported wasm worklet sampleFormat: ${opts.sampleFormat}`);
        }
        this.sampleFormat = opts.sampleFormat;
      }
      const audioSeam = {
        context: () => this,
        play: (_ctx, slice) => {
          const out = this.currentOutput;
          if (!out || out.length === 0 || !slice || slice.length === 0) return;
          const channelCount = out.length;
          const frameCount = out[0].length;
          const totalSamples = frameCount * channelCount;
          for (let ch = 0; ch < channelCount; ch++) {
            const channel = out[ch];
            const base = slice.length >= totalSamples ? ch * frameCount : 0;
            const avail = Math.min(frameCount, Math.max(0, slice.length - base));
            for (let i = 0; i < avail; i++) channel[i] = slice[base + i];
            for (let i = avail; i < frameCount; i++) channel[i] = 0;
          }
          this.seamWritten = true;
        },
      };
      this.compute = instantiateFaber(options.processorOptions.module, {
        onDiagnostic: (diagnostic) => this.port.postMessage({ type: 'diagnostic', diagnostic }),
        seams: { audio: audioSeam },
      });
      const entry = this.compute.exports?.[this.entryName];
      if (typeof entry !== 'function') {
        throw new Error(`Wasm module missing required export: ${this.entryName}`);
      }
      this.entry = entry;
      if (!(this.compute.exports?.memory instanceof WebAssembly.Memory)) {
        throw new Error('Wasm module missing required export: memory');
      }
      this.usesAudioSeam = WebAssembly.Module.imports(this.compute.module).some(
        (imp) => (imp.module === 'pagina' || imp.module === 'tela' || imp.module === 'web') && imp.name === 'audio.play'
      );
      const alignment = this.usesAudioSeam || this.sampleFormat === 'f64' ? 8 : 4;
      let resolvedOffset = 0;
      if (opts.outputOffset !== undefined) {
        resolvedOffset = opts.outputOffset;
      } else if (this.compute.exports.output_ptr instanceof WebAssembly.Global) {
        resolvedOffset = Number(this.compute.exports.output_ptr.value);
      } else if (typeof this.compute.exports.output_ptr === 'function') {
        resolvedOffset = Number(this.compute.exports.output_ptr());
      }
      // wasm32 entry params are i32: values past the unsigned address range wrap
      // (2**32 becomes 0) and would pass a later in-bounds check at the wrong address.
      if (
        !Number.isInteger(resolvedOffset) ||
        resolvedOffset < 0 ||
        resolvedOffset > 0xffffffff ||
        resolvedOffset % alignment !== 0
      ) {
        throw new Error(`Invalid wasm worklet outputOffset: ${resolvedOffset}`);
      }
      this.outputOffset = resolvedOffset;
      this.port.postMessage({ type: 'ready' });
    } catch (error) {
      this.failed = true;
      this.compute = null;
      this.entry = null;
      this.port.postMessage({ type: 'error', message: String(error) });
    }
  }
  decodeStatus(result) {
    if (result === undefined) return true;
    if (typeof result === 'bigint') {
      if (result < 0n) {
        throw new Error(`Wasm export '${this.entryName}' failed with status ${result}`);
      }
      return result !== 0n;
    }
    if (typeof result === 'number') {
      if (!Number.isFinite(result) || result < 0) {
        throw new Error(`Wasm export '${this.entryName}' failed with status ${result}`);
      }
      return result !== 0;
    }
    const kind = result === null ? 'null' : Array.isArray(result) ? 'array' : typeof result;
    throw new Error(
      `Wasm export '${this.entryName}' returned invalid status ABI (${kind}); expected void, number, or bigint`
    );
  }
  process(_inputs, outputs) {
    if (this.failed || typeof this.entry !== 'function') {
      const message = 'Wasm worklet processor is not initialized';
      if (!this.failed) {
        this.failed = true;
        this.port.postMessage({ type: 'error', message });
      }
      throw new Error(message);
    }
    const output = outputs?.[0];
    const channelCount = output ? output.length : 0;
    const frameCount = channelCount > 0 ? output[0].length : 0;
    if (channelCount === 0 || frameCount === 0) return true;
    try {
      let result;
      if (this.usesAudioSeam) {
        this.currentOutput = output;
        this.seamWritten = false;
        try {
          result = this.entry(this.outputOffset, frameCount, channelCount, this.frameOffset);
        } finally {
          this.currentOutput = null;
        }
        const keepAlive = this.decodeStatus(result);
        if (!this.seamWritten) {
          throw new Error(`Wasm export '${this.entryName}' produced no audio samples via audio.play`);
        }
        for (let b = 1; b < outputs.length; b++) {
          for (const channel of outputs[b]) channel.fill(0);
        }
        this.frameOffset += frameCount;
        return keepAlive;
      }
      result = this.entry(this.outputOffset, frameCount, channelCount, this.frameOffset);
      const keepAlive = this.decodeStatus(result);
      const memory = this.compute.exports.memory;
      const bytesPerSample = this.sampleFormat === 'f64' ? 8 : 4;
      const totalSamples = frameCount * channelCount;
      const byteLength = totalSamples * bytesPerSample;
      if (this.outputOffset + byteLength > memory.buffer.byteLength) {
        throw new Error(
          `Wasm output buffer out of bounds: offset ${this.outputOffset} + ${byteLength} exceeds memory size ${memory.buffer.byteLength}`
        );
      }
      if (this.cachedBuffer !== memory.buffer || this.cachedSamples !== totalSamples) {
        this.cachedBuffer = memory.buffer;
        this.cachedSamples = totalSamples;
        this.cachedView = this.sampleFormat === 'f64'
          ? new Float64Array(memory.buffer, this.outputOffset, totalSamples)
          : new Float32Array(memory.buffer, this.outputOffset, totalSamples);
      }
      const view = this.cachedView;
      for (let ch = 0; ch < channelCount; ch++) {
        const channel = output[ch];
        const base = ch * frameCount;
        for (let i = 0; i < frameCount; i++) channel[i] = view[base + i];
      }
      for (let b = 1; b < outputs.length; b++) {
        for (const channel of outputs[b]) channel.fill(0);
      }
      this.frameOffset += frameCount;
      return keepAlive;
    } catch (error) {
      this.failed = true;
      for (let ch = 0; ch < channelCount; ch++) output[ch].fill(0);
      this.port.postMessage({ type: 'error', message: String(error) });
      throw error;
    }
  }
}
registerProcessor('faber-compute', FaberCompute);
"#;

#[cfg(test)]
#[path = "browser_compute_test.rs"]
mod tests;

#[cfg(test)]
#[path = "browser_compute_vox_proof_test.rs"]
mod vox_proof_tests;
