# Host-driven mesh relay

`faber-channel-wire::relay::Relay` routes mesh traffic without owning sockets,
timers, threads, or a runtime. The host accepts connections and assigns each a
`ConnectionId` containing a slot and a generation. Increment the generation
when reusing a slot; do not deliver callbacks from an old connection to its
replacement. Supply a unique node ID and an incarnation that increases whenever
the relay starts as a new node.

For every accepted connection call `connect(id, None)`; for an outbound link
call `connect(id, Some(peer_id))`. Deliver incoming bytes with `input`; reads may
end anywhere, including in a header or payload. On transport shutdown call
`close`. Drain `take_actions` after each operation and deliver actions in
order. A `Send` is a complete wire frame, but the transport may require multiple
writes. Buffer unwritten bytes, and flush earlier sends before carrying out a
subsequent `Close`. The host owns connection admission, authentication,
encryption, transport backpressure, memory limits, and scheduling.

The relay can be evicted between callbacks: drain the actions, serialize with
`checkpoint`, drop the instance, then call `Relay::restore` with those bytes
before the next callback. A checkpoint with undrained actions is rejected.
Checkpoint data contains partial input frames and routing and conversation
state; it does not contain sockets or the host's outbound queues. Keep the
snapshot, socket identities and pending output consistent at the host boundary.
Snapshots are not a delivery acknowledgement. If a send is interrupted after
an unknown number of bytes reached the peer, replaying the action can duplicate
bytes and discarding it can lose bytes. Close the affected connection and
notify the relay rather than assuming exactly-once delivery. Atomic persistence
and a durable output protocol are the responsibility of hosts that need crash
recovery.

The executable `crates/faber-channel-wire/examples/relay_host.rs` illustrates
loopback TCP with nonblocking sockets, host-owned output queues and a restored
relay for each callback. It deliberately has no authentication or TLS and is
for local testing, not exposure to untrusted networks. It retains snapshots and
queues only in memory, so process failure loses both. It listens on
`127.0.0.1:7000`; clients use `tcp://127.0.0.1:7000` and mesh node ID
`65535`. Native TCP peers with lower node IDs can initiate these links.

```sh
cargo run --locked -p faber-channel-wire --example relay_host
cargo test --locked -p faber-leaf --test relay_eviction
cargo build --locked -p faber-channel-wire --lib --target wasm32-unknown-unknown
```

A portable target build checks the public engine compilation; it
does not establish that a particular runtime supplies TCP networking. The
example uses only standard-library TCP and is suitable for native non-Unix
hosts where those APIs are available.
