# Private mesh machine naming

`faber:mesh` resolves short ASCII host labels (`primary` and up to 16 `aliases`)
to reachable, verified mesh node IDs without invoking external DNS, multicast
DNS (`caelum:mdns_*` / `dns_sd.h`), `getaddrinfo`, or LAN discovery. Naming is
disabled by default on every node and carries no service, port, or transport
semantics.

## Architecture and trust model

Each origin's name record or withdrawal tombstone is sealed locally and carried
as an optional `NM\x01` trailer (`MAX_LSA_NAMES_RECORD = 4096` bytes) inside
standard OSPF-lite `ExtendedLsaData` frames after any `EP\x01` endpoint trailer.

The wire envelope (`crates/faber-leaf-net/src/mesh/names/auth.rs`) uses two layers:

- **Outer AAD header (38 bytes):** `"FNM\x01" || origin: u16 || epoch: u64 || session_salt: [u8; 16] || nonce_seq: u64`
  (little-endian). Authenticated as AEAD Additional Authenticated Data.
- **Encrypted signed inner body:** `ChaCha20-Poly1305` (with 16-byte tag) over
  `"FNMS\x01" || scope_len: u16 || scope_id || epoch || origin || incarnation || seq || expires_at || kind [1=Record | 2=Withdrawal]`
  concatenated with a 64-byte Ed25519 signature over that inner body.

Per-writer AEAD keys are derived via `HKDF-SHA256` from the shared 32-byte
`directory_key` and a CSPRNG-generated 16-byte `session_salt`, domain-separated
with `"faber-mesh-names-aead-v1" || scope_len || scope_id || epoch || origin`.
Each seal increments a monotonic `u64` `nonce_seq` starting at `1`
(`nonce = [0; 4] || nonce_seq.to_le_bytes()`).

Verification enforces:

1. Exact match between outer `origin`/`epoch`, inner `scope_id`/`epoch`/`origin`/`incarnation`/`seq`,
   and the enclosing LSA metadata.
2. Signature verification against the origin's pinned 32-byte Ed25519 public key.
3. Monotonic `(incarnation, seq)` ordering in `NameIndex` so replays cannot
   downgrade records or resurrect authenticated withdrawals.
4. Bounded validity: records seal a 120s TTL (`NAME_RECORD_TTL_MS = 120_000`)
   and arm a 60s renewal timer (`NAME_RENEW_INTERVAL_MS = 60_000`), cached once
   per `(origin, incarnation, seq)`.
5. Lookup-time gating (`resolve.rs`): `resolve_name` checks that naming is
   configured, the origin holds a valid pin, `now < expires_at`, the stored
   incarnation matches the node's `lsdb[origin].incarnation`, and `origin` is
   reachable along a symmetric BFS path (`is_origin_reachable`). Active records
   remain in `NameIndex` across temporary partitions and resume resolving when
   symmetric reachability recovers before expiry.

Labels are validated by `normalize_label` (`1..=63` ASCII bytes after stripping
at most one trailing `.`, alphanumeric start/end, `[a-z0-9-]`, lowercase folded).
Aliases are capped at 16 raw entries prior to deduplication, sorted, and
deduplicated with `primary` excluded. Claims from multiple reachable origins for
the same label fail closed with `AlreadyExists` (`ResolveError::Ambiguous`,
sorted ascending by `node_id`) while non-colliding labels on those same origins
continue resolving.

## Setup and provisioning

Host code or Faber programs provision disposable per-node Ed25519 signing seeds
and a nonzero 32-byte `directory_key` at runtime (for example via `faber:random`
+ `crypto.ed25519_public_key` in Faber, or `ring` CSPRNG in Rust). Never commit
static key material (`./scripta/check-no-key-material`).

```fab
let mesh.NameConfig cfg ← mesh.NameConfig {
    scope ← "corp-mesh",
    epoch ← 1,
    signing_key ← seed,
    directory_key ← dir_key,
    pins ← pins,
}
node.configure_names(cfg)
node.set_names("compute-c", ["gpu-east", "render"])
let mesh.MachineIdentity ident ← node.resolve_name("render")
let bool withdrew ← node.clear_names()
node.configure_names(null)
```

- Calling `set_names`, `clear_names`, or `resolve_name` while unconfigured fails
  with `fault.Permission` (`ResolveError::Denied`).
- Passing `null` to `configure_names` disables naming, drops trust/pins, clears
  active/withdrawn state and `NameIndex`, and cancels renewal timers.
- `configure_names` validates `scope` (`1..=128` UTF-8 bytes), nonzero 32-byte
  `directory_key`, 32-byte `signing_key`, matching `pins[local_origin]`, and
  unique public keys per origin before mutating any state (`InvalidArgument`).

## Epoch rotation and recovery

- **Origin revocation vs. read revocation:** `NameTrust::revoke_origin` removes
  an origin's Ed25519 pin immediately so future claims fail locally with zero
  network traffic. Revoking *read access* from a former member requires rotating
  `directory_key`, incrementing `epoch`, and distributing the new `NameConfig` to
  remaining members. Reconfiguring `epoch` clears the prior epoch's `NameIndex`
  and re-seals any active or withdrawn local publication under the new epoch.
- **Node restart and incarnation bumps:** Restarting a node generates a fresh
  `my_incarnation`. Peers receiving a higher-incarnation LSA immediately evict
  older-incarnation name records for that origin until a claim sealed under the
  new incarnation arrives.
- **Conflict recovery:** When two reachable origins claim the same label,
  `resolve_name` reports `AlreadyExists` (`Ambiguous`). Either claimant calling
  `clear_names()` (tombstone) or `set_names(...)` without the colliding label
  restores unique resolution to the surviving owner.

## Legacy and mixed-capability paths

`Hello` negotiation gates extended LSA/DBD framing strictly per connection:

- Advertising `lsa_endpoints = 1` is a prerequisite for `lsa_names = 1`
  (`effective_names = lsa_endpoints && lsa_names`).
- Peers are projected across three tiers (`project_extended_lsa`,
  `project_extended_dbd`): legacy (`!lsa_endpoints`, base LSA + 3-tuple DBD),
  endpoint-only (`lsa_endpoints && !lsa_names`, `EP\x01` + 4-tuple DBD), and
  name-aware (`lsa_endpoints && lsa_names`, `EP\x01` + `NM\x01` + 5-tuple DBD
  with `has_endpoints`/`has_names`). Unsolicited trailers or extended DBD
  bitmaps are dropped, and equal-version enrichment (`EP\x01` and `NM\x01`
  arriving in either order) merges deterministically (`merge_extended_lsa`).
- Unconfigured transit nodes and `faber_channel_wire::relay::Relay` never
  decrypt `NM\x01` records: they retain and flood opaque `names_record` bytes in
  LSDB and resync them via DBD. `Relay::checkpoint` writes `FREL\x02` (`MAGIC_V2`)
  snapshots preserving `ExtendedLsaData` (including `names_record`) and per-link
  `endpoints`/`names` flags, while `Relay::restore` remains backward-compatible
  with `FREL\x01` (`MAGIC_V1`, restoring `names = false` and `names_record = None`).

## Named RPCs and streams

`call_named` and `open_named_stream` combine single-turn private resolution with
standard mesh conversation delivery:

```fab
node.call_named(1, "builder", "@mesh/work:echo", "ping" ↦ value)
let signed sid ← node.open_named_stream("builder", "@mesh/work:stream", "init" ↦ value)
node.send_frame(sid, "chunk" ↦ value)
node.finish_send(sid)
```

Resolution happens **once**, inside the node reactor turn that handles
`CallNamed` or `OpenNamed`:

1. **Where name resolution ends:** `resolve_name` checks trust, expiry,
   incarnation match, and symmetric BFS reachability to yield
   `(node_id, incarnation)`.
   - For remote targets, the sender validates the operation and wraps
     `(operation, payload)` into a version-1 `@faber/mesh-named-open` envelope
     inside a single `FCH1` `FrameKind::Open` addressed to the synthetic internal
     route `@faber/mesh-node-<id>:i<incarnation>` (validated without allocating
     any `stream_id` if resolution or route lookup fails).
   - For local loopback (`node_id == self.my_id`), the reactor verifies matching
     incarnation and local route registration before allocating any `stream_id`
     or enqueuing a `request` event; it never forwards elsewhere.
2. **Where ordinary mesh transport takes over:** Once the `Open` frame enters
   transit (or the local stream is bound), naming plays no further role.
   Intermediate hops and `Relay` instances zero-copy splice frames using
   `@faber/mesh-node-<id>:i<incarnation>` without decoding payloads, credit /
   `WindowUpdate` flow control and half-close (`finish_send`) operate
   unchanged, existing streams remain attached to the selected `(cid, conv_id)`
   (or loopback `in_id`) even if the peer is later renamed or reassigned, and
   loss of that peer terminates the stream with `"error"` (`peer_disconnected`)
   rather than replaying it to another provider. New calls and new
   `open_named_stream` invocations resolve afresh.

## Verification and evidence

Verified locally on base revision `db449ccf2` using deterministic loopback, Unix
socket, and in-process `Relay` tests with no external LAN or DNS/mDNS required:

```sh
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare check --library-home native --deny W0046 native/norma/src/mesh.fab corpus/norma/mesh/mesh-machine-names/src/main.fab
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare test --library-home native native/norma/src/mesh.fab
./scripta/check-norma-suite
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare corpus corpus/norma/mesh/mesh-machine-names -t clif-jit
cargo test --locked -p faber-leaf-net endpoint_compat_tests
cargo test --locked -p faber-channel-wire relay
```

- `corpus/norma/mesh/mesh-machine-names/src/main.fab` proves end-to-end
  primary + two aliases across mixed `ws://127.0.0.1:...` and `unix://...`
  links, alternate `tcp://127.0.0.1:...` failover with identity/incarnation
  continuity, unreachable origin withdrawal (`NotFound`), late-join DBD/LSA sync,
  two isolated meshes sharing a relay with identical labels, rename, conflict
  (`AlreadyExists`) + `clear_names()` recovery, node restart incarnation bump,
  and `configure_names(null)` teardown.
- `crates/faber-leaf-net/src/mesh/mesh_endpoint_compat_test.rs` proves native
  `NodeState` <-> portable `faber_channel_wire::relay::Relay` frame exchange
  across `Relay::checkpoint` / `Relay::restore`, late-join DBD sync after
  restore, isolated-mesh separation, unreachable origin cleanup on `Relay::close`,
  zero plaintext primary/alias substrings in captured `FCH1` wire frames and
  `FREL\x02` checkpoint bytes, and zero `tcp::mdns` system provider loads or
  active handles across both the `Relay` boundary and live `tcp://127.0.0.1:0`
  loopback nodes.
- Note: suite-wide `corpus corpus/norma -t clif-jit --filter mesh-machine-names`
  currently fails during discovery on an unrelated manifest
  (`corpus/norma/kir/tagged-number-range`); direct package verification above
  exercises `mesh-machine-names` cleanly.
