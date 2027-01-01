# Faber Mesh over OpenSSH (`faber:mesh` SSH Transport) — Operator Setup & Design Guide

`faber:mesh` supports peer links tunnelled over noninteractive OpenSSH (`ssh(1)` / `sshd(8)`) using `SshConfig`, `node.add_link_ssh(peer_id, endpoint, config)`, `node.accept_link_ssh(peer_id, socket_path)`, and the `faber-mesh-stdio` server helper.

This guide documents the trust boundaries, host/client provisioning steps, lifecycle and backoff behavior, failure diagnosis, reproducible `tools/mesh-ssh/main.fab` examples, and observed loopback verification receipts.

---

## 1. Architecture & Hop Diagram

### Direct Encrypted Adjacency (`A --SSH--> B`)

```text
+--------+      FCH1       +--------------+   [encrypted SSH over TCP]   +--------------------+
| Node A | --------------> | /usr/bin/ssh | ===========================> | sshd (Listen/Auth) |
| (dial) | <-------------- | -s faber-mesh| <=========================== | restrict,command=  |
+--------+  stdin/stdout   +--------------+   KEX + AEAD (Pubkey only)   +--------------------+
                                                                                   |
                                                                                   v
                                                                       +----------------------+
                                                                       |   faber-mesh-stdio   |
                                                                       | --socket <ing_sock>  |
                                                                       +----------------------+
                                                                                   |
                                                                          0700 dir + 0600 sock
                                                                          (getpeereid same UID)
                                                                                   v
                                                                       +----------------------+
                                                                       | Node B (accept_link) |
                                                                       |  FCH1 mesh reactor   |
                                                                       +----------------------+
```

- **Node A (`add_link_ssh`)** supervises an isolated `/usr/bin/ssh` child process per pinned remote peer, reading and writing framed `FCH1` packets over piped `stdin`/`stdout` (`-s -- <host> faber-mesh`).
- **`sshd` on Node B's host** authenticates the client key via `authorized_keys` with `restrict,command="... --socket ..."` and launches `faber-mesh-stdio` directly, bypassing shell login and ignoring any client-supplied command.
- **`faber-mesh-stdio`** validates that `stdin`/`stdout` are not TTYs, verifies the `0700` parent directory and Unix socket ownership/permissions without following symlinks, verifies the socket peer UID (`getpeereid`), and splices bytes transparently to Node B's `accept_link_ssh` ingress socket.

### Mixed-Hop Relay Topology (`A --SSH--> B <--non-SSH--> C`)

```text
+--------+                     +--------+                     +--------+
| Node A | ====[ OpenSSH ]===> | Node B | <---[ mTLS/Unix ]-> | Node C |
| (id=1) |   (SSH adjacency)   | (id=2) |   (non-SSH link)    | (id=3) |
+--------+                     +--------+                     +--------+
```

Node B splices `FCH1` conversations in transit across heterogeneous links (`add_link_ssh` / `accept_link_ssh` on the `A–B` hop and `add_link` / `add_link_tls` on the `B–C` hop) without decrypting or terminating application payloads at the relay hop.

---

## 2. Scope & Threat Model (Selected Adjacency)

- **Adjacency-only protection:** SSH protects **only** the specific `A–B` link configured with `add_link_ssh` / `accept_link_ssh`. Alternate paths or downstream hops (such as `B–C` in a mixed-hop mesh) do not inherit SSH encryption or SSH peer authentication; each non-SSH hop must enforce its own transport security (for example, TLS 1.3 mTLS, or another dedicated SSH adjacency).
- **Local acceptance vs. completed session:** `node.add_link_ssh(...)` and `node.accept_link_ssh(...)` validate arguments, preflight local state/socket directories, and install the peer SSH policy. Returning `true` (or `false` on an identical repeat configuration) confirms **local policy acceptance only** — it does **not** mean SSH authentication, `known_hosts` verification, or the FCH1 `Hello` handshake has already succeeded.
- **Local authorization boundary:** Private keys (`identity_file`), pinned host keys (`known_hosts_file`), `authorized_keys`, and ingress socket paths never leave the local host and are never transmitted over FCH1 frames. Error values returned across `faber:mesh` redact caller-supplied paths, logins, and endpoints.
- **Unix-only transport:** `faber-mesh-stdio`, `/usr/bin/ssh` child supervision, and Unix domain socket ingress require a Unix host (`getpeereid` / `SCM_CREDENTIALS` UID verification).

---

## 3. Building `faber-mesh-stdio` from Source

Build the release helper binary from the repository root with locked dependencies:

```sh
cargo build --locked --release -p faber-leaf-net --bin faber-mesh-stdio
```

Deploy the resulting binary (`target/release/faber-mesh-stdio`) to a root-owned path outside any writable service directory so the mesh service user can execute it but cannot overwrite it, for example:

```sh
install -o root -g wheel -m 0755 target/release/faber-mesh-stdio /usr/local/libexec/faber-mesh-stdio
```

Use a clean absolute path with no whitespace, shell metacharacters, or `..` segments; `faber-mesh-stdio` accepts only exact `--socket <absolute-path>` arguments.

---

## 4. Server Configuration (`sshd_config` & Per-Key `authorized_keys`)

Run `sshd` against a dedicated unprivileged service account (for example, `mesh-peer`) with password, interactive, root, and forwarding capabilities disabled, and a fail-closed default `Subsystem`:

```sshconfig
# /etc/ssh/sshd_config.d/faber-mesh.conf (or dedicated sshd_config)
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitEmptyPasswords no
PermitRootLogin no
AllowUsers mesh-peer
AllowAgentForwarding no
AllowTcpForwarding no
X11Forwarding no
PermitTTY no
PermitUserEnvironment no
Subsystem faber-mesh /usr/bin/false
```

- `Subsystem faber-mesh /usr/bin/false` ensures that any key lacking a per-key forced `command="..."` fails closed instead of invoking a shell or forwarding channel.
- In `mesh-peer`'s `authorized_keys` file, enroll **one dedicated `ed25519` key per remote peer**, each pinned via `restrict,command="..."` to that peer's own dedicated ingress socket:

```text
restrict,command="/usr/local/libexec/faber-mesh-stdio --socket /srv/faber-mesh/ingress/peer-1.sock" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExamplePeerOnePublicKeyMaterialOnly
restrict,command="/usr/local/libexec/faber-mesh-stdio --socket /srv/faber-mesh/ingress/peer-3.sock" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExamplePeerThreePublicKeyMaterialOnly
```

Because `sshd` enforces `restrict,command=...` before spawning the child, a compromised remote peer possessing key 1 cannot pass `--socket /srv/faber-mesh/ingress/peer-3.sock` or any arbitrary remote command.

---

## 5. Private Socket Ownership & Permissions

Node B's SSH ingress socket and its parent directory enforce strict local access controls:

- **Parent directory (`0700`):** Create `/srv/faber-mesh/ingress` owned by the `mesh-peer` UID with exact mode `0700` (`chmod 0700`). `accept_link_ssh` preflight checks that the parent directory exists, is a real directory (not a symlink), is owned by the effective UID, and has mode `0700`.
- **Ingress socket (`0600`):** `accept_link_ssh` creates the Unix socket inside that `0700` directory with `0600` permissions.
- **`faber-mesh-stdio` runtime checks:** Before connecting, `faber-mesh-stdio` refuses interactive TTY `stdin`/`stdout`, runs `symlink_metadata` on both parent directory and socket (rejecting symlinks, non-directories, non-sockets, wrong UID, or non-`0700` parent permissions), connects, and checks `getpeereid` / peer UID == effective UID.
- **Unix `sun_path` length budget:** Keep socket paths short (`< 104` bytes on macOS, `< 108` bytes on Linux), e.g., `/srv/faber-mesh/ingress/p1.sock`.

---

## 6. Verified Host Provisioning & Client Isolation

Provision host keys out-of-band into a dedicated `known_hosts` file readable only (`0600`) by the dialer service account:

```sh
ssh-keygen -l -f /etc/ssh/ssh_host_ed25519_key.pub
# Verify fingerprint out-of-band, then record exact "[host]:port ssh-ed25519 ..." line:
# peer-b.example ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExampleServerHostKeyMaterialOnly
```

When Node A runs `add_link_ssh`, `SshDialProfile` clears the subprocess environment (`PATH=/usr/bin:/bin`, `LC_ALL=C`) and invokes `/usr/bin/ssh` with strict ambient-config isolation:

- `-F /dev/null` (ignores `~/.ssh/config` and `/etc/ssh/ssh_config`)
- `-o GlobalKnownHostsFile=/dev/null`
- `-o UserKnownHostsFile=<known_hosts_file>`
- `-o StrictHostKeyChecking=yes`
- `-o UpdateHostKeys=no`
- `-o IdentitiesOnly=yes`
- `-o IdentityAgent=none`
- `-o BatchMode=yes`
- `-o PreferredAuthentications=publickey` (password, keyboard-interactive, GSSAPI, and hostbased auth disabled)
- `-o ClearAllForwardings=yes`, `ForwardAgent=no`, `ForwardX11=no`, `ProxyCommand=none`, `ProxyJump=none`, `ControlMaster=no`, `RequestTTY=no`, `RemoteCommand=none`, `PermitLocalCommand=no`, `EscapeChar=none`, `ExitOnForwardFailure=yes`
- `-T -e none -x -a -k -o ConnectTimeout=<1..=60> -i <identity_file> -l <user> -p <port> -s -- <host> faber-mesh`

Zero `~/.ssh` files, host SSH agents, or environment variables (`SSH_AUTH_SOCK`, etc.) are read or modified.

---

## 7. Lifecycle, Reconnect Backoff & Explicit Drop

- **SSH peer pinning (`SshPolicyTable`):** Configuring `add_link_ssh` or `accept_link_ssh` for `peer_id` pins that peer ID with a monotonically increasing `generation` and `attempt_id`.
  - The pin survives transient disconnects and failed reconnect attempts.
  - Ordinary `add_link` calls for an SSH-pinned `peer_id` fail closed.
  - Ordinary inbound `Hello` connections claiming an SSH-pinned `peer_id` are dropped even when `accept_peers = true`.
  - Switching a peer between `Dial` and `Ingress`, or changing its target/socket, requires an explicit `drop_link(peer_id)` first (`RoleConflict` otherwise).
- **Bounded exponential backoff & jitter:**
  - Base retry delay: `250 ms` (`SSH_RETRY_BASE_MS`)
  - Maximum retry delay cap: `30 s` (`SSH_RETRY_MAX_MS`)
  - Deterministic jitter: `±20%` (`SSH_RETRY_JITTER_PCT`)
  - Stable-live reset: `30 s` of continuous live connection (`SSH_STABLE_LIVE_SECS`) resets failure backoff back to `250 ms`.
- **Finite handshake deadlines:**
  - Outbound dial handshake deadline: `ConnectTimeout + 5 s` grace (`SSH_HANDSHAKE_GRACE_SECS`, default `10 s + 5 s = 15 s`).
  - Inbound ingress pending-handshake deadline: `10 s` (`SSH_INGRESS_HANDSHAKE_TIMEOUT_SECS`).
- **Explicit drop (`drop_link(peer_id)`):** Clears the peer's SSH policy pin, cancels and reaps any active `/usr/bin/ssh` child, closes any active or pending connection/ingress listener for that peer, and withdraws learned routes.

---

## 8. Failure Diagnosis Table

| Failure Mode | Observable Symptom / Signal | Underlying Security / Lifecycle Mechanism | Operator Remediation |
| --- | --- | --- | --- |
| **Unknown or changed host key** | Link never reaches `Live`; routes stay absent or are withdrawn on reconnect; ingress receives `0` connections; control links unaffected | `StrictHostKeyChecking=yes` + `UpdateHostKeys=no` + pinned `UserKnownHostsFile` causes `/usr/bin/ssh` to fail closed before auth | Verify target host key fingerprint out-of-band and update the dedicated `known_hosts` file |
| **Denied client key** | Link stays down; `sshd` logs `0` `Accepted publickey` events; ingress socket receives `0` connections; SSH pin stays intact | `PubkeyAuthentication yes` + `IdentitiesOnly=yes` + `BatchMode=yes` fails closed without password fallback or plain retry | Enroll the peer's `ssh-ed25519` public key with `restrict,command="..."` in `authorized_keys` |
| **Missing `faber-mesh` subsystem** | `sshd` accepts pubkey auth, then immediately closes channel; ingress receives `0` connections; SSH pin stays intact | `Subsystem faber-mesh /usr/bin/false` (or omitted subsystem) refuses `-s -- <host> faber-mesh` when forced `command=` is missing | Restore `restrict,command="/usr/local/libexec/faber-mesh-stdio --socket ..."` on that key's `authorized_keys` line |
| **Wrong peer `Hello` (`node_id` mismatch)** | TCP & Unix ingress accept connection, then immediately close; `0` routes learned; `link_count` stays `0` | Dialer verifies remote `Hello.node_id == expected peer_id`; ingress verifies `Hello.node_id == pinned peer_id` | Match `--peer-id` on both `add_link_ssh` and `accept_link_ssh` to the actual remote `node_id` and correct `authorized_keys` socket |
| **Unsafe socket or directory permissions** | `accept_link_ssh` fails preflight (`Permission` / `InvalidArgument`), or `faber-mesh-stdio` closes stream immediately | Parent directory must be non-symlink, owned by service UID, mode `0700`; socket must be non-symlink, owned by service UID, and `getpeereid` must match | `chown mesh-peer` and `chmod 0700` on ingress directory; remove symlinks; ensure `sshd` runs `faber-mesh-stdio` as the same UID as Node B |
| **Protected-ID / transport conflict** | `add_link` returns error or rogue inbound `Hello` is dropped silently; live SSH link and RPCs continue uninterrupted | `SshPolicyTable` protects SSH-pinned peer IDs against ordinary `add_link`, ordinary inbound `Hello`, and conflicting SSH role changes | Call `drop_link(peer_id)` explicitly before reconfiguring transport or switching roles |
| **SSH child killed during active stream** | Caller receives **one** `error` (`peer_disconnected`) for the active stream; control links stay healthy; SSH reconnects via backoff; **zero** stream replay | Stream cancellation is terminal at the application layer; `SshLifecycleTable` schedules bounded backoff reconnect while `SshPolicyTable` preserves pin | Inspect host network or `sshd` logs; caller decides whether to start a fresh stream/RPC after recovery |
| **Drop during stalled setup (`drop_link`)** | First `drop_link(peer_id)` returns `true` immediately; second returns `false`; stalled `/usr/bin/ssh` child is terminated (`SIGKILL` after grace) and reaped (`ESRCH`) | `SshSupervisor` cancels attempt by `attempt_id` and reaps child; `SshPolicyTable` bumps/removes generation so late events are ignored | Normal operator cancellation; re-configure via `add_link_ssh` when target endpoint recovers |
| **Absent `/usr/bin/ssh` binary** | `add_link_ssh` accepts policy, supervisor emits `SpawnFailed`, `active_attempt_id` clears, pin preserved, zero plain fallback | `SshLaunchPlan` requires fixed `/usr/bin/ssh` (`OPENSSH_BIN`) with zero `PATH` lookup | Install OpenSSH client at `/usr/bin/ssh` and verify executable permissions |

---

## 9. Reproducible Examples & Cleanup

All commands below use synthetic placeholders (`mesh-peer`, `peer-b.example`, `/srv/faber-mesh/...`) and run `tools/mesh-ssh/main.fab` via `fsh --library-home native`.

### Example A: Private-Only Two-Node Deployment (`A --SSH--> B`, Zero IP Mesh Listeners)

Prepare private `0700` directories on both hosts (once):

```sh
# On Host B (ingress):
install -d -m 0700 /srv/faber-mesh/node-b /srv/faber-mesh/ingress

# On Host A (dialer):
install -d -m 0700 /srv/faber-mesh/node-a
# Place client key (0600) at /srv/faber-mesh/node-a/id_ed25519
# Place pinned known_hosts (0600) at /srv/faber-mesh/node-a/known_hosts
```

Start Node B (`node_id = 2`) accepting SSH ingress from peer `1` on `/srv/faber-mesh/ingress/p1.sock`:

```sh
fsh --library-home native tools/mesh-ssh/main.fab \
  --role ingress \
  --node-id 2 \
  --peer-id 1 \
  --bind /srv/faber-mesh/node-b/primary.sock \
  --socket /srv/faber-mesh/ingress/p1.sock \
  --route @ssh/b:echo \
  --hold-ms 30000
```

Start Node A (`node_id = 1`) dialing Node B over SSH:

```sh
fsh --library-home native tools/mesh-ssh/main.fab \
  --role dial \
  --node-id 1 \
  --peer-id 2 \
  --bind /srv/faber-mesh/node-a/primary.sock \
  --endpoint ssh://peer-b.example:22 \
  --user mesh-peer \
  --identity-file /srv/faber-mesh/node-a/id_ed25519 \
  --known-hosts-file /srv/faber-mesh/node-a/known_hosts \
  --connect-timeout-secs 10 \
  --route @ssh/a:ping \
  --hold-ms 25000
```

### Example B: Mixed-Hop Deployment (`A --SSH--> B <--non-SSH--> C`)

Start Node B (`node_id = 2`) bridging SSH peer `1` with non-SSH peer `3` (for example, private Unix socket or `tls://peer-c.example:9443`):

```sh
fsh --library-home native tools/mesh-ssh/main.fab \
  --role ingress \
  --node-id 2 \
  --peer-id 1 \
  --bind /srv/faber-mesh/node-b/primary.sock \
  --socket /srv/faber-mesh/ingress/p1.sock \
  --mixed-peer-id 3 \
  --mixed-endpoint /srv/faber-mesh/node-c/primary.sock \
  --hold-ms 30000
```

Dialer Node A (`node_id = 1`) connects to Node B over SSH as in Example A and automatically learns routes advertised by Node C at `hops = 2`.

### Cleanup & Key Revocation Procedure

1. Allow `tools/mesh-ssh/main.fab` to finish its `--hold-ms` window (or call `node.drop_link(peer_id)` followed by `node.stop()` in application code) so `/usr/bin/ssh` children and ingress sockets are retired cleanly.
2. Remove leftover socket files from `/srv/faber-mesh/node-*` and `/srv/faber-mesh/ingress/*.sock`.
3. On Host B, remove the peer's `restrict,command="..."` entry from `mesh-peer`'s `authorized_keys`.
4. Shred/delete ephemeral client private keys (`id_ed25519`) and dedicated `known_hosts` entries if retiring the deployment.

---

## 10. Verification Receipts & Untested Platform Limits

### Observed Loopback Verification Receipts

Verified on `macOS (OpenSSH_10.5p1)` with `faber-bare` and `cargo test --locked`:

- `cargo test --locked -p faber-leaf-net --test mesh_ssh`: **4 passed, 0 failed, 16 ignored** (`0.00s`).
- `cargo test --locked -p faber-leaf-net --test mesh_ssh -- --ignored --test-threads=1 --nocapture`: **16 passed, 0 failed** (`9.08s`):
  - Two-node encrypted hops (`A=1, B=2` and `A=65535, B=0`): `tcp_conns=1`, `unix_conns=1`, `pubkey_auth=1`, KEX `["mlkem768x25519-sha256"]`, bidirectional cipher `["chacha20-poly1305@openssh.com"]`, `markers_leaked=0` across `2.25 MiB` streaming + `WindowUpdate` + cancellation.
  - Mixed-link relay (`A --SSH--> B <--Unix--> C`): `tcp_conns=1`, `unix_conns=1`, `pubkey_auth=1`, `transit_forwarded=12`, `markers_leaked=0`.
  - Negative fail-closed controls: unknown host key, changed host key on reconnect, denied client key, missing `faber-mesh` subsystem, wrong peer `Hello` in both directions, and protected-ID defense against ordinary inbound `Hello` and plain retry — all verified with independent control-link (`A <-> D`) RPCs.
  - Lifecycle recovery controls: `SIGKILL` of live `/usr/bin/ssh` child mid-stream (`1` terminal `peer_disconnected` error, `0` duplicates, automatic backoff reconnect, `0` stream replay), `drop_link` during stalled setup (reaped `ESRCH`), and `stop_node` under load (`1` `shutdown` event, `active_splices=0`, all children and `sshd` reaped `ESRCH`, fixture dir removed).
- `cargo test --locked -p faber-leaf-net --lib mesh::ssh`: verifies unit-level `SshDialProfile`, `SshPolicyTable`, `SshIngressTable`, `SshLifecycleTable`, `SshSupervisor`, and `mesh:*` dispatch contracts.
- `cargo test --locked -p faber-leaf-net --lib mesh::healing_tests`: verifies baseline mesh link-healing invariants.
- `./target/debug/faber-bare check --library-home native --deny W0046 tools/mesh-ssh/main.fab` and `--help`: **0 warnings**, exit `0`.

### Untested Platform Limits (Explicit Scope Boundary)

The automated integration suite runs over loopback (`127.0.0.1`) under a single effective OS UID on macOS (`OpenSSH_10.5p1`). The following deployment aspects remain **unverified** by automated tests in this environment:

- Physical two-host WAN/LAN operation across distinct machines, NATs, firewalls, and real network RTT/jitter.
- Production Linux `sshd` / `systemd` deployment with distinct service accounts (`root` `sshd` privilege separation dropping to dedicated unprivileged `mesh-peer` UID).
- Non-Unix platforms (compile-time/unit refusal only; SSH transport and `faber-mesh-stdio` are Unix-only).
