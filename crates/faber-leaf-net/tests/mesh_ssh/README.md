# Loopback OpenSSH Mesh Fixture (`mesh_ssh`)

Reusable integration fixture for testing `faber-mesh-stdio` and `SshDialProfile`
over a real encrypted OpenSSH channel on `127.0.0.1` without touching any
user or system SSH state.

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

Run the live OpenSSH loopback integration suite:

```bash
cargo test --locked -p faber-leaf-net --test mesh_ssh -- --ignored --test-threads=1
```

## Security & Isolation Invariants

- **Ephemeral private keys only:** All `ed25519` host and client keys are
  generated at runtime via `ssh-keygen` inside a fixture-owned `0700` temporary
  directory (`fmsh-<pid>-<seq>`) and removed on `Drop`. No static private key
  material is committed.
- **Short Unix socket paths:** Sockets are created directly inside the `0700`
  fixture directory so paths stay well below macOS 104-byte `sun_path` limits.
- **Loopback-only `sshd`:** Binds `ListenAddress 127.0.0.1` on an ephemeral
  loopback TCP port with `UsePAM no`, `PubkeyAuthentication yes`,
  `PasswordAuthentication no`, `KbdInteractiveAuthentication no`,
  `PermitRootLogin no`, `AllowUsers <effective_login>`, forwarding disabled, and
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
