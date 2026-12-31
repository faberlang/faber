# Corpus Firecracker Worker Deployment

Minimal Fly.io Firecracker microVM templates for running `faber-corpus-worker`
— a thin standalone `FCH1` target-check worker with zero `radix` or Cranelift
dependencies.

## Why outbound-only?

`faber-leaf`'s mesh dialer connects outbound whenever:

- `node_id < coord_node_id` (default coordinator ID is `65000`) for `unix://`,
  `tcp://`, and `tls://`, or
- **any** `node_id != coord_node_id` for `ws://` and `wss://`.

Firecracker worker microVMs therefore need **zero public ports** and zero
inbound firewall rules.

## Supported `TARGET_LANG` values

`rust`, `go`, `c`, `ts`, `python`, `fortran`, `haskell`, `odin`, `pascal`,
`cobol`, `llvm`, `wgsl`.

For `c`, `go`, `ts`, and `python`, the corresponding native check workers from
`tools/corpus-workers/` are also copied into `/opt/corpus-workers/` inside the
image so you can run either `faber-corpus-worker` or the language-native
checker.

> Note: `odin` and `wgsl` (`naga`/`tint`) are not packaged in Debian bookworm;
> add your preferred release binary into `/usr/local/bin` in a derived stage.

## Build locally

```sh
docker build \
  -f deploy/corpus-firecracker/Dockerfile \
  --build-arg TARGET_LANG=rust \
  -t faber-corpus-worker-rust .

# Verify detected toolchains without connecting:
docker run --rm faber-corpus-worker-rust --probe-only
```

## Deploy one microVM per language on Fly.io

1. Copy `fly.toml.example` to `fly.<lang>.toml` and update `app`,
   `TARGET_LANG`, `--targets`, `--connect`, `--node-id`, and `--worker-id`.
   Assign a distinct `--node-id` and `--worker-id` per replica so each replica
   advertises a unique `corpus:w/<worker-id>` route (bypassing single-winner
   anycast).
2. Store credentials in Fly secrets (never commit keys or tokens):

   ```sh
   fly secrets set \
     TLS_CA_PEM="$(cat ca.pem)" \
     TLS_CERT_PEM="$(cat worker.pem)" \
     TLS_KEY_PEM="$(cat worker.key)" \
     COORD_TOKEN="<bearer-token>"
   ```

3. Deploy and scale:

   ```sh
   fly deploy -c fly.rust.toml --build-arg TARGET_LANG=rust
   fly scale count 2 -c fly.rust.toml
   ```

   When running multiple replicas of the same language, use a wrapper command
   or distinct process group args so each replica gets a unique `--node-id` and
   `--worker-id` (for example, derived from the Fly machine ID).

## CLI quick reference

| Flag | Purpose |
| --- | --- |
| `--connect <endpoint>` | Coordinator URI (`unix://`, `tcp://`, `tls://`, `ws://`, `wss://`) |
| `--listen <endpoint>` | Local bind address (default `tcp://127.0.0.1:0`) |
| `--targets <csv>` | Filter advertised targets (default: all installed) |
| `--slots <n>` | Concurrent check slots (default: CPU count) |
| `--node-id <u16>` | Unique mesh node ID (`< coord-node-id` for non-WS links) |
| `--coord-node-id <u16>` | Coordinator mesh node ID (default `65000`) |
| `--worker-id <id>` | Unique route suffix (`corpus:w/<id>`) |
| `--tls-ca` / `--tls-cert` / `--tls-key` | PEM path or raw PEM text for TLS 1.3 / mTLS |
| `--tls-server-name` | TLS SNI override |
| `--tls-pinned-peer` | Repeatable SHA-256 hex digest of expected peer leaf cert |
| `--ws-header K=V` | Repeatable HTTP Upgrade header for `ws://` / `wss://` |
| `--max-reconnect-attempts` | Retry budget on transient drops (default `5`) |
| `--reconnect-base-ms` / `--reconnect-max-ms` | Exponential backoff bounds (default `100`..`5000`) |
| `--probe-only` | Print detected JSON capabilities and exit |
