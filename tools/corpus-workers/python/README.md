# Persistent FCH1 Python Check Worker

Standalone, stdlib-only `python3` target worker for `faber corpus --mesh`
(check tier). Connects over `unix://`, `tcp://`, `tls://` (TLS 1.3 / mTLS),
`ws://`, or `wss://` using the canonical 28-byte `FCH1` wire protocol.

> Note: Coordinator-side spawn wiring (`--python-worker PATH`) lands separately
> in #4539 so parallel worker PRs stay conflict-free.

## Files

- `fch1.py` — 28-byte little-endian `FCH1` framing, 8-tag `Value` codec,
  compact `LSA`/`DBD` routing codecs, and Unix/TCP/TLS 1.3/WebSocket transports
  (outbound WS writes chunked at 512 KiB).
- `checker.py` — In-process `ast.parse()` + `compile(..., dont_inherit=True)`
  syntax/bytecode verification, multi-file `package_files_v1` import-graph
  validation (including `_faber_error.py`, relative imports, and sibling module
  exports) without executing untrusted module top-level code, and optional
  `pyright`/`mypy` static typecheck delegation.
- `worker.py` — Persistent worker CLI that performs the mesh `Hello` / `DBD` /
  `LSA` handshake, registers `corpus:w/<worker_id>` on `corpus:coord/register`,
  serves concurrent `TargetJobRequest`s, responds to `Ping` with `Pong`, and
  sends `DrainNotice` on `corpus:coord/drain` on shutdown.
- `test_worker.py` — Golden wire-parity vectors, checker unit tests, loopback
  WebSocket framing test, and loopback Unix-socket mock-coordinator E2E test.

## Usage

```bash
python3 tools/corpus-workers/python/worker.py \
  --connect unix:///tmp/faber-coord.sock \
  --worker-id py-01 \
  --node-id 10 \
  --coord-node-id 65000 \
  --slots 4
```

Optional static typechecking (only invoked when explicitly enabled and present):

```bash
python3 tools/corpus-workers/python/worker.py \
  --connect wss://mesh.example:443/fch1 \
  --ws-header "Authorization: Bearer $TOKEN" \
  --worker-id py-remote \
  --node-id 11 \
  --typecheck auto
```

## Verify

```bash
python3 -B -m unittest discover -s tools/corpus-workers/python -v
```
