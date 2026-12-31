# Persistent `FCH1` C & Go Check Worker

Standalone native Go worker speaking the canonical 28-byte `FCH1` binary framing
(`docs/design/channel-wire-v1.md`, `crates/faber-channel-wire/src/protocol.rs`)
and the corpus mesh protocol schema (`crates/faber/src/commands/corpus/mesh/protocol.rs`)
directly over `unix://`, `tcp://`, `tls://` (TLS 1.3 + optional mTLS), and
`ws://` / `wss://` (RFC 6455 binary frames, chunked at 512 KiB).

- **C checking (`c_check*.go`):**
  - Default build (`go build` / `go test ./...`): uses `clang -fsyntax-only`
    with optional cached `faber.h.pch`, requiring zero CGO/libclang flags.
  - Native `libclang` build (`-tags libclang`): uses a pooled `CXIndex` per slot
    with `CXUnsavedFile` and cached `faber.h.pch` for sub-millisecond checking
    of both single-file (`main.c`) and multi-TU (`package_files_v1` `.c`/`.h`)
    packages.
- **Go checking (`go_check.go`):**
  - Uses `go/types` with a thread-safe cached `go list -compiler=gc -deps -export`
    importer for `std` and `faber/rt` (`emitters-rs/go/runtime/`).
  - Parses all `.go` files in a package into one `types.Checker` pass, with
    sub-package ordering for multi-directory requests.

## Build & Test

Default (portable, no `libclang` CGO flags required):

```sh
gofmt -w .
go test -v ./...
go build -o corpus-c-go-worker .
```

Native `libclang` + PCH build:

```sh
export CGO_CFLAGS="-I$(llvm-config --includedir)"
export CGO_LDFLAGS="-L$(llvm-config --libdir) -Wl,-rpath,$(llvm-config --libdir) -lclang"
go test -tags libclang -v ./...
go build -tags libclang -o corpus-c-go-worker .
```

## CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--connect` | *(required)* | Coordinator endpoint (`unix://`, `tcp://`, `tls://`, `ws://`, `wss://`) |
| `--worker-id` | `c-go-<pid>` | Unique worker ID (advertises `corpus:w/<worker-id>`) |
| `--node-id` | `1` | Mesh node ID (`< coord-node-id` for non-WS links) |
| `--coord-node-id` | `65000` | Coordinator mesh node ID |
| `--slots` | `runtime.NumCPU()` | Concurrent check slots |
| `--max-inflight-bytes` | `67108864` | In-flight payload byte budget |
| `--c-include-dir` | `""` | Path to `emitters-rs/c/runtime/c` |
| `--c-pch` | `""` | Prebuilt `faber.h.pch` (auto-built when omitted and `--c-include-dir` is set) |
| `--c-sysroot` | auto | SDK/sysroot path |
| `--c-resource-dir` | auto | Clang resource directory |
| `--go-runtime-dir` | `""` | Path to `emitters-rs/go/runtime` (`module faber/rt`) |
| `--go-version` | host Go lang version | `go/types` language version |
| `--go-arch` | `runtime.GOARCH` | Target `GOARCH` for `go/types` sizing and exports |
| `--enable-c` / `--enable-go` | `true` | Enable/disable either check target |
| `--tls-ca`, `--tls-cert`, `--tls-key`, `--tls-server-name` | `""` | TLS 1.3 / mTLS options |
| `--ws-header` | *(repeatable)* | Custom WebSocket Upgrade header (`Key: Value`) |
| `--max-reconnect-attempts` | `5` | Reconnect budget on link drop |

## Wire Contract

- `Hello`: `{"kind":"mesh","lsa_endpoints":1,"node_id":<u16>}`
- `Lsa`: advertises `corpus:w/<worker_id>` with neighbor `[peer_node_id]`
- `Dbd`: exchanges link-state summaries and answers missing local LSAs
- `Ping`/`Pong`: echoes `seq` and payload
- `Open` (`FLAG_END_STREAM`) on `corpus:coord/register` with `RegisterRequest` → `Item` (`RegisterAck`)
- Incoming `Open` on `corpus:w/<worker_id>` with `TargetJobRequest` → `Item` (`FLAG_END_STREAM`, `TargetJobResponse`) or `Error`
- Graceful shutdown sends `DrainNotice` on `corpus:coord/drain` when advertised
