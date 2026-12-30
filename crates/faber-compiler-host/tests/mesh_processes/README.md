# Independent Mesh runtime control

Run the focused local control from the repository root after building its test
dependencies:

```sh
FABER_MESH_RECEIPT=/tmp/faber-mesh-receipt.json \
  FABER_MESH_BUILD_ID="$(git rev-parse HEAD)" \
  cargo test --locked -p faber-compiler-host --test mesh_processes \
  independent_processes_exchange_and_restart -- --exact --nocapture
```

The receipt records topology, runtime incarnations, correlated exchange counts,
readiness failures, restart, cleanup, elapsed time and build identity. Test keys
are fresh and confined to private temporary directories and the control pipes.
The retired-key probe sends a benign synthetic reply through Mesh: its request
correlation is synthetic, so the test establishes revocation and no effect on a
pending replacement request, not replay of the interrupted transport ID.

## Two machines (opt in)

This procedure has **not** been run on two machines. Both machines need compatible
executables built from the same revision, network reachability for the relay and
worker bind addresses, and preconfigured noninteractive SSH with host-key
verification. The controller runs on machine A; the original peer, replacement,
and retired-key probe run as owned SSH worker processes on machine B. Fixture
keys and commands go over the SSH control stream; no private key is printed.

1. Build the `mesh_processes` integration-test executable on both machines with
   `cargo test --locked -p faber-compiler-host --test mesh_processes --no-run`.
   Identify each executable's absolute path in `target/debug/deps`; ensure they
   came from the same revision and compatible platform. The remote path must
   contain only letters, digits, `/`, `.`, `_`, or `-`.
2. On machine A, set the variables below, replacing the examples with numeric IP
   addresses reachable from the opposite machine. The bind addresses must use
   port `0`; the controller chooses the relay port and advertises it to workers.
   Supply the absolute executable path on machine B, not a directory.

```sh
FABER_MESH_SSH_HOST='user@machine-b' \
FABER_MESH_SSH_TEST_EXE='/absolute/path/to/mesh_processes-TESTHASH' \
FABER_MESH_RELAY_BIND='tcp://192.0.2.10:0' \
FABER_MESH_RELAY_ADVERTISE_HOST='192.0.2.10' \
FABER_MESH_REMOTE_BIND='tcp://192.0.2.20:0' \
FABER_MESH_RECEIPT='/tmp/faber-mesh-two-machine.json' \
FABER_MESH_BUILD_ID="$(git rev-parse HEAD)" \
  /absolute/path/to/local/mesh_processes-TESTHASH \
  --exact independent_processes_exchange_and_restart --nocapture
```

The controller waits for the intentionally failed worker to exit before
starting its replacement. Closing the SSH input stream causes the worker to
exit; EOF or an operation timeout fails the control. The receipt records SSH
use but does not itself prove that the SSH target is a distinct physical machine;
record that fact and both build revisions alongside it. No remote run was made
for the checked-in receipt. `FABER_MESH_LOCAL_BRIDGE=1` exercises the same pipe
bridge with local worker processes and is not a two-machine test.

The checked-in `receipt.json` records the local process control after #3826
merged. `receipt-bridge.json` records the same control with local pipe-bridged
workers and an explicit EOF shutdown check. Neither is a two-machine run.
