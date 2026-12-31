# Persistent FCH1 TypeScript Check Worker

Standalone pure-ESM Node worker speaking the canonical 28-byte `FCH1` binary wire
protocol (`docs/design/channel-wire-v1.md`) and corpus mesh protocol
(`crates/faber/src/commands/corpus/mesh/protocol.rs`).

## Architecture

- **`fch1.mjs`** — 28-byte little-endian `FCH1` framing, 8-tag `Value` codec
  (`Nil`, `Bool`, `Int`, `Str`, `Bytes`, `List`, `Map`, `Float`), incremental
  `FrameDecoder`, compact binary `Lsa`/`Dbd` codecs (with endpoint trailers),
  and transports for Unix sockets, TCP, TLS 1.3 / mTLS, and RFC 6455 WebSockets
  (`ws://` / `wss://` with 512 KiB binary chunking and custom upgrade headers).
- **`checker.mjs`** — Loads `emitters-rs/ts/runtime/` once into an in-memory
  virtual filesystem mapped to `@faber/runtime` and `@faber/runtime/*`.
  - When `typescript` is resolvable (via `NODE_PATH`, local `node_modules`,
    `--typescript-path`, or global npm beside `process.execPath`), runs a
    persistent `ts.createLanguageService` backed by cached `lib.*.d.ts` and
    runtime ASTs (`toolchain_id: "typescript-<version>"`).
  - Otherwise falls back cleanly to Node's built-in
    `node:module.stripTypeScriptTypes` syntax validator
    (`toolchain_id: "node-strip-ts"`).
- **`worker.mjs`** — CLI entry point that handshakes (`Hello` + `Lsa`),
  registers `corpus:w/<worker_id>` on `corpus:coord/register`, serves
  `TargetJobRequest`s (`target: "ts"`, `tier: "check"`), responds to `Ping`,
  and drains gracefully via `corpus:coord/drain` on `SIGINT`/`SIGTERM`.
- **`worker.test.mjs`** — `node:test` verification suite covering wire codec
  parity, LSA/DBD golden bytes, single-file and multi-file virtual ESM checks,
  `stripTypeScriptTypes` fallback, and a full loopback Unix-socket mock
  coordinator E2E test.

## Usage

```bash
node tools/corpus-workers/ts/worker.mjs \
  --connect unix:///tmp/corpus-mesh.sock \
  --worker-id ts-1 \
  --node-id 1 \
  --coord-node-id 65000 \
  --slots 4
```

### Options

| Flag | Default | Description |
| --- | --- | --- |
| `--connect <endpoint>` | *(required)* | `unix://`, `tcp://`, `tls://`, `ws://`, or `wss://` coordinator endpoint |
| `--worker-id <id>` | `ts-<pid>` | Unique worker identifier (`corpus:w/<id>`) |
| `--node-id <u16>` | `1` | Worker mesh node ID (`< coord-node-id` for non-WS links) |
| `--coord-node-id <u16>` | `65000` | Coordinator mesh node ID |
| `--slots <n>` | `1` | Max concurrent queued/active jobs |
| `--max-inflight-bytes <n>` | `67108864` | In-flight payload byte limit |
| `--runtime-dir <path>` | `emitters-rs/ts/runtime` | Path to `@faber/runtime` TypeScript sources |
| `--typescript-path <path>` | auto | Explicit path to the `typescript` package |
| `--no-typescript` | `false` | Force `node-strip-ts` fallback mode |
| `--tls-cert`, `--tls-key`, `--tls-ca`, `--tls-server-name`, `--tls-insecure` | unset | TLS 1.3 / mTLS settings for `tls://` and `wss://` |
| `--ws-header "Key: Value"` | none | Repeatable HTTP/1.1 Upgrade header for `ws://` / `wss://` |
| `--link-timeout-ms <n>` | `5000` | Timeout waiting for initial registration |

## Tests

```bash
node --test tools/corpus-workers/ts/worker.test.mjs
```
