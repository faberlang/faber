# `faber-emit-wasm`

Pure-Faber emitter targeting WebAssembly 1.0 (`.wasm` binary) with a unified zero-dependency JavaScript host (`runtime/core.mjs`, `runtime/browser.mjs`, `runtime/host.mjs`).

Release builds and the default `faber-all` bundle enable `emit-wasm`. To build
the default bundle locally after building Stage 1, run these commands from
the repository root.

```sh
./scripta/generate-fab-emitters --faber target/debug/faber-stage1 isa wasm
cargo build --locked -p faber-bundle --bin faber-all
```

The generated WASM emitter runs in-process. Without generated source, the
development stub reports that Stage 1 generation is required.

## Capabilities

- **Target**: `wasm`
- **Output extension**: `.wasm` (direct binary encoding — no external `wat2wasm` required)
- **Input tier**: `["hir"]` (schema `169`, `supports_package: true`, `supports_build: true`, `package_omit_local_providers: true`, `package_compact_hir: true`)
- **Host ABI**:
  - `faber_rt_v1`: diagnostics, printing, assertions, traps, full text/string suite, formatting, options, lists/arrays, maps, sets, arbitrary-precision `inf` integers
  - `faber_aggregate`: `genus_id`, `struct_<n>`, `field_i32_to_<carrier>`, `set_field_i32_<carrier>`
  - `tela` / `web` browser seams (closed set): `dom.scope`, `dom.text_set`, `canvas2d.context`, `canvas2d.fill_rect`, `audio.context`, `audio.play`, `audio.on_ended`
  - `faber_external`: bind only via `options.external` aliases; otherwise refuse by identity

## Build a standalone plugin

Use a matching compiler from the repository root. Keep the plugin and its JS
host together. To try it without changing the installed toolchain, set HOME
only for the test process and add the output directory to PATH.

```sh
faber build -t clif -o target/wasm-plugin emitters/wasm
target/wasm-plugin/faber-emit-wasm capabilities
FABER_EMIT_WASM_BIN="$PWD/target/wasm-plugin/faber-emit-wasm" python3 emitters/wasm/tests/verify.py
```

The manual `package-wasm.yml` workflow stages archives, checksums and
identity receipts for both supported compiler hosts. Stable promotion is a
separate coordinated release operation.

## Running

```bash
faber emit --target wasm program.fab -o program.wasm
faber build --target wasm .
```

Execute the emitted `.wasm` module in Node or a browser via `instantiateFaber`:

```js
import { instantiateFaber } from "./runtime/browser.mjs"; // or ./runtime/host.mjs

const { exports } = instantiateFaber(wasmBytes, {
  onDiagnostic: (line) => console.log(line),

  // Closed tela|web seams — flat or nested under the module name.
  seams: {
    // Flat (shared by tela and web):
    dom: {
      scope: (selector) => document.querySelector(selector),
      text_set: (node, text) => { node.textContent = text; },
    },
    canvas2d: {
      context: (canvas) => canvas.getContext("2d"),
      fill_rect: (ctx, x, y, w, h) => ctx.fillRect(x, y, w, h),
    },
    audio: {
      context: () => new AudioContext(),
      play: (ctx, samples /* Float64Array */) => { /* enqueue */ },
      on_ended: (ctx, cb) => { /* register cb */ },
    },
    // Or nested: seams: { tela: { dom: { scope, text_set }, ... } }
  },

  // Optional sibling-alias surface for faber_external::* imports.
  external: {
    // sibling_hook: (arg) => { ... },
  },
});

(exports.incipit ?? exports.main)();
```

### Seam / external fail-closed identities

| Condition | Error |
| --- | --- |
| Unknown `tela`/`web` field (not in closed set) | `host does not implement: <mod>::<field>` |
| Closed seam field with no provider function | `host seam provider missing: <mod>::<field>` |
| `faber_external::<name>` without `options.external[name]` | `host faber_external refused: <name>` |
| Existing `WebAssembly.Instance` passed in | `TypeError` |

Providers receive decoded host values (JS strings, seam objects, `Float64Array` views over exported `memory`, and callbacks via exported `faber_callables` when present).

## Native encoding and crypto

The emitter compiles the Faber implementations of hex, Base64, URL encoding,
SHA-256/384/512, HMAC and Ed25519 verification. Each concrete digest policy
selects its own function body during reachability analysis. The JavaScript
runtime supplies generic UTF-8, list and integer operations, including BigInt
for widened intermediates. No Web Crypto or Node crypto provider is required.

Use the matching `runtime/core.mjs` with newly emitted modules. The parity
fixtures cover UTF-8 and arbitrary bytes, RFC 4231 long-key HMAC, RFC 8032
verification with altered input, and integer widths through 512 bits.

## Verification

```bash
python3 emitters/wasm/tests/verify.py          # fixtures + contract + seams_host.mjs
node emitters/wasm/tests/seams_host.mjs        # GAP-HOST-2 seam proofs alone
```

### Session callbacks

`session.withSession(fn)` is synchronous: do not return a promise or schedule
work that uses session state after the callback returns. Async functions are
rejected before invocation. Use `session.answer` from asynchronous callbacks
to enter the session separately. Sessions without their own routes inherit
the enclosing host's routes.
