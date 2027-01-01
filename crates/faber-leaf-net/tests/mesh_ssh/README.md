# Loopback OpenSSH Mesh Fixture (`mesh_ssh`)

Reusable integration fixture and end-to-end verification suite for
`faber-mesh-stdio`, `SshDialProfile`, and live `faber_leaf_net::mesh::serve`
peers (`mesh:add_link_ssh` / `mesh:accept_link_ssh`) over a real encrypted
OpenSSH channel on `127.0.0.1` without touching any user or system SSH state.

## Prerequisites

- Unix host with `/usr/bin/ssh`, `ssh-keygen`, and `sshd` (`/usr/sbin/sshd` or
  `/usr/bin/sshd`, or on `PATH`).
- Built `faber-mesh-stdio` binary (`cargo test` builds it automatically via
  `CARGO_BIN_EXE_faber-mesh-stdio`).

If any prerequisite binary is absent when running the opt-in `--ignored` suite,
the fixture fails with an actionable error naming the missing binary.

## Commands

Compile integration tests and helper binary without running:

```bash
cargo test --locked -p faber-leaf-net --test mesh_ssh --no-run
```

Run fast non-ignored sanity checks (zero `sshd` or external tools required):

```bash
cargo test --locked -p faber-leaf-net --test mesh_ssh
```

Run the live OpenSSH loopback integration suite (with sanitized boundary receipts):

```bash
cargo test --locked -p faber-leaf-net --test mesh_ssh -- --ignored --test-threads=1 --nocapture
```

## Test Coverage

### Non-ignored Unit Sanity Tests

- `fixture_config_and_profile_launch_plan_sanity`: verifies generated
  `sshd_config` (`ListenAddress 127.0.0.1`, `LogLevel DEBUG1`, `UsePAM no`,
  `PasswordAuthentication no`, `Subsystem faber-mesh /usr/bin/false`),
  `authorized_keys` forced-command entries, and `SshDialProfile` launch plans.
- `missing_prerequisites_report_actionable_errors`: verifies missing `ssh`,
  `ssh-keygen`, or `sshd` binaries produce actionable diagnostics.
- `sshd_security_evidence_parser_extracts_sanitized_fields_only`: verifies
  `parse_ssh_security_evidence` extracts only KEX algorithm names,
  bidirectional cipher names, and `Accepted publickey` counts without retaining
  raw log lines, usernames, or key fingerprints.
- `wire_marker_scanner_and_fch1_header_parser_handle_split_chunks`: verifies
  boundary-crossing plaintext marker scanning and streaming `O(1)`-memory
  `FCH1` 28-byte header parsing across arbitrary chunk splits.

### Opt-in Live OpenSSH Loopback Tests (`#[ignore]`)

- `openssh_subsystem_bidirectional_binary_roundtrip`: raw binary roundtrip
  (including `0x00..=0xFF`, NULs, `\r~.`, and 96 KiB chunks) over OpenSSH +
  `faber-mesh-stdio`.
- `openssh_rejects_unauthorized_key_and_unknown_host`: verifies unenrolled keys
  and mismatched `known_hosts` fail before touching the target Unix socket.
- `openssh_binds_each_key_to_its_own_socket_only`: verifies
  `restrict,command=...` pins each key strictly to its enrolled socket and
  ignores client command/socket override attempts.
- `openssh_cleans_up_children_on_timeout_and_error`: verifies `ssh` and `sshd`
  children are killed and reaped (`ESRCH`) and fixture directories removed on
  timeout/drop.
- `mesh_ssh_two_node_encrypted_hop_low_to_high_id` (`A = 1, B = 2`) and
  `mesh_ssh_two_node_encrypted_hop_high_to_low_id` (`A = 65535, B = 0`):
  connects two live `faber_leaf_net::mesh::serve` nodes whose primary listeners
  are private `0700`-dir Unix sockets (zero IP Mesh listeners on either node)
  across a single encrypted OpenSSH connection routed through `TcpSshTap`
  (`127.0.0.1:<proxy_port>` -> `sshd`) and `UnixFch1Tap` (`tap_sock` ->
  `b_ing.sock`). Exercises both `conv_id` parity orderings across all 7 phases:
  1. `Hello` + `Dbd` + initial `Lsa` route convergence (`hops == 1`).
  2. Dynamic `mesh:add_route` / `mesh:remove_route` announcement and withdrawal.
  3. `mesh:set_endpoints` / `mesh:endpoints` announcement and withdrawal.
  4. Bidirectional RPCs (`A -> B` and `B -> A`) on the same single SSH session.
  5. Bidirectional streaming with client `mesh:send` + `mesh:finish_send`
     half-close and server `mesh:push_item` delivering `2.25 MiB` (`36 x 64 KiB`,
     strictly exceeding the `1 MiB` `INITIAL_STREAM_WINDOW`) while client
     draining triggers `WindowUpdate` credit grants across the encrypted hop.
  6. Stream cancellation via `mesh:close` -> server `inbound_cancel`.
  7. Clean `mesh:drop_link`, `mesh:stop_node`, tap boundary assertions, and
     `sshd` PID reaping.
- `mesh_ssh_mixed_link_relay_a_ssh_b_non_ssh_c`: wires
  `A (1) --(SSH)--> B (2) <--(non-SSH Unix)--> C (3)` with zero IP Mesh
  listeners, verifies 2-hop convergence (`hops == 2, next_hop == 2`),
  bidirectional 2-hop RPCs (`A -> C` and `C -> A`), a 2-hop stream (`A -> C`),
  transit forwarding stats on `B` (`transit_forwarded > 0`, `local_served == 0`,
  `active_splices == 0`), route withdrawal on both `A` and `C` when `A–B`
  drops, and uninterrupted direct `B <-> C` RPC service afterward.
- Negative fail-closed security controls (`security.rs`, with independent
  `A <-> D` control link):
  - `mesh_ssh_unknown_host_key_fails_closed`: verifies mismatched `known_hosts`
    fails closed before touching ingress, preserves SSH pin, and keeps `A <-> D`
    healthy.
  - `mesh_ssh_changed_host_key_reconnect_fails_closed`: verifies retargeting
    `TcpSshTap` from Fixture 1 to Fixture 2 fails reconnect closed without
    reaching Fixture 2 ingress, withdraws routes, and keeps `A <-> D` healthy.
  - `mesh_ssh_denied_client_key_fails_closed`: verifies unenrolled client key
    fails closed (`accepted_publickey_count == 0`, `unix_conns == 0`, pin
    preserved).
  - `mesh_ssh_missing_subsystem_fails_closed`: verifies `restrict` key without
    `command=...` + absent `Subsystem faber-mesh` fails closed after pubkey auth
    without touching ingress.
  - `mesh_ssh_wrong_peer_hello_fails_closed`: verifies both dialer-expected
    (`77 != 2`) and ingress-expected (`99 != 1`) peer ID mismatches fail closed
    with zero routes and `link_count == 0`.
  - `mesh_ssh_protected_peer_blocks_ordinary_inbound_and_plain_retry`:
    verifies ordinary inbound claiming a live or pinned/disconnected SSH peer ID
    cannot displace it, and an SSH-pinned dialer never performs hidden plain
    retries.
- Lifecycle recovery controls (`recovery.rs`, with independent `A <-> D`
  control link):
  - `mesh_ssh_kill_during_stream_recovers_without_replay`: `SIGKILL`s the
    fixture-owned `/usr/bin/ssh` child mid-stream, verifies single
    `peer_disconnected` event, uninterrupted `A <-> D` RPCs, automatic SSH
    reconnect, zero aborted-stream replay, and healthy post-recovery RPC/stream.
  - `mesh_ssh_drop_during_setup_reaps_ssh_child`: calls `drop_link` while
    `/usr/bin/ssh` is stalled in handshake against `StalledTcpListener`, verifies
    idempotent drop, healthy `A <-> D`, and `ESRCH` child reaping.
  - `mesh_ssh_stop_under_load_tears_down_cleanly`: calls `stop_node` under
    active stream + RPC load, verifies single `shutdown` event, `active_splices
    == 0` on peer, and full `ssh` + `sshd` reaping (`ESRCH`) and directory
    cleanup.

## Observed Sanitized Verification Receipts (Loopback)

Captured from running `cargo test --locked -p faber-leaf-net --test mesh_ssh -- --ignored --test-threads=1 --nocapture`:

- **Two-node hop (`A=1, B=2`):**
  - Connections: `tcp_conns = 1`, `unix_conns = 1`, `pubkey_auth = 1`
  - Negotiated SSH security (`sshd` `DEBUG1`): KEX `mlkem768x25519-sha256`,
    `client->server` cipher `chacha20-poly1305@openssh.com`,
    `server->client` cipher `chacha20-poly1305@openssh.com`
  - TCP wire banners & leak scan: `SSH-2.0-` observed at byte 0 in both
    directions; `0` occurrences of `FCH1` magic or application sentinel markers
    on TCP wire
  - Boundary byte agreement:
    - `A -> B`: `6,418` encrypted TCP bytes >= `1,006` local `FCH1` bytes
    - `B -> A`: `2,368,442` encrypted TCP bytes >= `2,361,544` local `FCH1` bytes
  - Local `FCH1` frame counts:
    - `A -> B`: `hello=1, dbd=1, lsa=2, open=3, send=1, done=1, window_update=8, cancel=1` (`parse_errors=0`, `trailing_partial_bytes=0`)
    - `B -> A`: `hello=1, dbd=1, lsa=6, open=1, item=37, done=1` (`parse_errors=0`, `trailing_partial_bytes=0`)
- **Two-node hop (`A=65535, B=0`):**
  - Connections: `tcp_conns = 1`, `unix_conns = 1`, `pubkey_auth = 1`
  - Negotiated SSH security (`sshd` `DEBUG1`): KEX `mlkem768x25519-sha256`,
    bidirectional cipher `chacha20-poly1305@openssh.com`, `0` leaked markers
  - Boundary byte agreement:
    - `A -> B`: `6,418` encrypted TCP bytes >= `1,006` local `FCH1` bytes
    - `B -> A`: `2,368,514` encrypted TCP bytes >= `2,361,544` local `FCH1` bytes
  - Local `FCH1` frame counts:
    - `A -> B`: `hello=1, dbd=1, lsa=2, open=3, send=1, done=1, window_update=8, cancel=1`
    - `B -> A`: `hello=1, dbd=1, lsa=6, open=1, item=37, done=1`
- **Mixed-link relay (`A --(SSH)--> B <--(non-SSH Unix)--> C`):**
  - Connections: `tcp_conns = 1`, `unix_conns = 1`, `pubkey_auth = 1`,
    `transit_forwarded = 12` (`local_served = 0`, `active_splices = 0`)
  - Negotiated SSH security (`sshd` `DEBUG1`): KEX `mlkem768x25519-sha256`,
    bidirectional cipher `chacha20-poly1305@openssh.com`, `0` leaked markers
  - Boundary byte agreement:
    - `A -> B`: `4,682` encrypted TCP bytes >= `577` local `FCH1` bytes
    - `B -> A`: `4,662` encrypted TCP bytes >= `705` local `FCH1` bytes

## Scope Distinction: Loopback vs. Two-Host Verification

- **What this suite verifies (loopback `127.0.0.1`):** Full real OpenSSH
  protocol negotiation, bidirectional AEAD encryption, `known_hosts` host-key
  pinning, forced-command `authorized_keys` socket isolation, single-connection
  FCH1 mesh multiplexing (`Hello`, `Dbd`, `Lsa`, RPCs, >2 MiB streaming with
  `WindowUpdate`, cancellation), and mixed-link multi-hop transit relaying
  between independent local `mesh:*` node instances over an isolated loopback
  `sshd` instance.
- **What requires a separate physical two-host run:** Cross-host WAN/LAN latency,
  NAT/firewall traversal, independent OS user/UID boundaries across distinct
  machines, and host-key provisioning across non-loopback network interfaces.

## Security & Isolation Invariants

- **Ephemeral private keys only:** All `ed25519` host and client keys are
  generated at runtime via `ssh-keygen` inside a fixture-owned `0700` temporary
  directory (`fmsh-<pid>-<seq>`) and removed on `Drop`. No static private key
  material is committed.
- **Short Unix socket paths:** Sockets are created directly inside the `0700`
  fixture directory so paths stay well below macOS 104-byte `sun_path` limits.
- **Loopback-only `sshd`:** Binds `ListenAddress 127.0.0.1` on an ephemeral
  loopback TCP port with `LogLevel DEBUG1`, `UsePAM no`,
  `PubkeyAuthentication yes`, `PasswordAuthentication no`,
  `KbdInteractiveAuthentication no`, `PermitRootLogin no`,
  `AllowUsers <effective_login>`, forwarding disabled, and
  `Subsystem faber-mesh /usr/bin/false` as a fail-closed default.
- **`StrictModes no` rationale:** Temporary directories under `/tmp` or
  `/private/tmp` traverse a sticky-bit (`1777`) ancestor directory that OpenSSH
  `StrictModes yes` rejects at preauth. The fixture directory enforces `0700`,
  key files enforce `0600`, and `faber-mesh-stdio` independently enforces `0700`
  parent directory ownership/mode and same-UID `getpeereid` checks.
- **Per-key forced commands:** Enrolled keys use
  `restrict,command="<faber-mesh-stdio> --socket <peer_socket>"` so each key
  connects strictly to its bound Unix socket and ignores any client-supplied
  command or subsystem arguments.
- **Zero ambient mutation:** Never reads or modifies `~/.ssh`, `/etc/ssh`, or
  any running SSH agent; all `ssh` and `sshd` child processes are wrapped in
  RAII `ChildGuard` handles that kill and reap processes on drop.
