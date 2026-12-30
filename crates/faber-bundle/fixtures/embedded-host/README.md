# Independent embedded host smoke

This package is a separate Cargo workspace. All three Faber dependencies use
paths into the same checkout, so the host and the bundle share one registry.
The host dispatches only after its `compiler` prefix, passes an explicit
`faber` argv[0], configures that prefix for child processes, and declines the
`update` command before dispatch. Its policy is an example, not a sandbox: the
CLI owns process exits and streams, and other commands can have side effects.

Run this recipe after the bundle registration, CLI argument/filter, and child
reentry changes have landed together. Both executables must be built from the
same revision and with the same features. Start at the repository root; choose
absolute paths for `repo`, `thin`, `stock`, `host`, and `result`:

```sh
repo=$(pwd -P)
thin="$repo/target/debug/faber-thin"
stock="$repo/target/debug/faber-full"
host="$repo/target/embedded-host/debug/faber-embedded-host-example"
result="${TMPDIR:-/tmp}/faber-embedded-parity-$$"
```

First prepare the Stage-1 thin compiler and generated artifacts for this exact
checkout. Follow the Stage-1 instructions in `skills/faberlang/SKILL.md` and
`scripta/generate-fab-emitters`; the thin compiler's Norma fingerprint must
match the current tree. The generated Norma, agent, and all six generated
emitters must be available. An explicit thin path is required here so the build cannot
silently select a different installed executable:

```sh
"$thin" --print-norma-fingerprint "$repo"
FABER_THIN_BIN="$thin" cargo build --locked -p faber-bundle --bin faber-full
CARGO_TARGET_DIR="$repo/target/embedded-host" FABER_THIN_BIN="$thin" \
  cargo build --manifest-path "$repo/crates/faber-bundle/fixtures/embedded-host/Cargo.toml"
```

The first consumer build resolves its own Cargo lockfile; preserve that lockfile
for subsequent `--locked` builds when reproducing a particular run. Generated
provider and stale-Norma checks are fail-closed; do not bypass them. A
pregenerated `FABER_GENERATED_EMITTERS_DIR` is supported only with a complete,
matching cache and the documented `FABER_THIN_BIN=''` cache-only mode.

Run the comparator against the two binaries. It creates `result` and retains
all output, including the generated Rust, for inspection:

```sh
"$repo/crates/faber-bundle/fixtures/embedded-host/compare.sh" \
  "$stock" "$host" "$repo" "$result"
less "$result/emit.stock.out"
```

The script compares status and output for target reports, help, valid and
rejected checks, Rust emission, redirected stdin and shell arguments. It checks
the complete 15-emitter inventory and that both target reports identify the Rust
plugin as in-process. For the nested
corpus helper, it checks successful case results and a host trace with at least
two entries; timing fields are intentionally not compared. Finally it checks
that stock exposes `update` help while the host refuses `update` with status
77, without executing an update. Inspect the emitted Rust itself as well as
the comparison result. The script does not build binaries or run a corpus
sweep; it executes one existing corpus case.

Registration, cache callbacks, Metal opt-in, CLI reentry, and some runtime
configuration are process-wide and one-shot. Set `FABER_METAL_SCHEDULE=1`
before the first registration if needed, and run different configurations in
separate processes. The fixture does not reset global state or claim that
arbitrary repeated CLI dispatch in one process is safe. Run both hosts with the
same environment and plugin search paths; provider precedence remains owned by
the registry implementation.
