# Rust bootstrap verification

Run from the Faber repository root. These are opt-in checks; use a scratch
folder outside tracked source, a matching Rust toolchain and runtime, and inspect
command failures and retained diagnostics. They do not establish an ISA cutover
or general backend parity.

## Build and library emission

A fresh checkout first needs the generated radix-target source. Select an
installed Stage0 that matches this checkout and can emit its Faber sources;
stop if emission fails. Then build the Stage1 Rust emitter and leaf runtime from
the same checkout and Cargo profile. Adjust these local paths for another profile.

```sh
STAGE0="/absolute/path/to/installed/faber"
mkdir -p target/generated-native
"$STAGE0" emit --target rust --library native/radix-target > target/generated-native/radix-target.rs
cargo build --locked -p faber-bundle --bin faber-thin --no-default-features --features emit-rust
cargo build --locked -p faber-rt-rust --no-default-features --features leaf
STAGE1="$PWD/target/debug/faber-thin"
RUNTIME="$PWD/target/debug/libfaber.rlib"
DEPS="$PWD/target/debug/deps"
WORK="$PWD/target/bootstrap-proof"
mkdir -p "$WORK"
```

`verify-library.fab` requires absolute paths and creates a unique directory
under the supplied scratch parent. It retains the unchanged Rust source,
stdout, stderr, statuses and diagnostic counts; a refusal or compiler failure
is a failure of the check. The ordinary mode embeds the generated Norma modules
in each emitter's Rust output:

```sh
env -u FABER_STAGE1_EXTERNAL_NORMA fsh tools/backend-bench/bootstrap/verify-library.fab \
  "$STAGE1" "$PWD/emitters/isa" "$PWD/native" "$RUNTIME" "$WORK" generated_isa
env -u FABER_STAGE1_EXTERNAL_NORMA fsh tools/backend-bench/bootstrap/verify-library.fab \
  "$STAGE1" "$PWD/emitters/blood" "$PWD/native" "$RUNTIME" "$WORK" generated_blood
```

For the shared-Norma route, generate Norma in ordinary mode, build the actual
repository `faber-gen-norma` crate from that generated source, then enable
Stage1's external-Norma route and supply both libraries to `rustc`:

```sh
mkdir -p "$WORK/generated"
./scripta/generate-fab-emitters --faber "$STAGE1" --out "$WORK/generated" norma
FABER_GENERATED_EMITTERS_DIR="$WORK/generated" cargo build --locked -p faber-gen-norma
FABER_STAGE1_EXTERNAL_NORMA=1 "$STAGE1" emit -t rust --library --library-home "$PWD/native" --no-ir-cache -o "$WORK/isa-shared.rs" emitters/isa
rustc --edition 2024 --crate-type lib --crate-name generated_isa_shared \
  --extern "faber=$RUNTIME" --extern "faber_gen_norma=$PWD/target/debug/libfaber_gen_norma.rlib" \
  -L "dependency=$DEPS" "$WORK/isa-shared.rs" -o "$WORK/libgenerated_isa_shared.rlib"
```

Repeat the shared emitter step for `emitters/blood` as needed. External-Norma
mode is a Stage1 emission choice; `--library-home` separately chooses the
provider source root, with embedded Norma as the fallback when absent there.
Library compilation alone does not exercise an emitter's CLI or generated code.

## Executable ISA comparison

Emit the original CLI without `--library`, compile the unmodified Rust, and
compare it with a freshly built CLIF plugin from the same source. `faber` on
`PATH` must provide the host CLIF runtime.

```sh
env -u FABER_STAGE1_EXTERNAL_NORMA "$STAGE1" emit -t rust --library-home "$PWD/native" --no-ir-cache -o "$WORK/isa.rs" emitters/isa
rustc -C opt-level=1 --edition 2024 --crate-name isa_generated \
  --extern "faber=$RUNTIME" -L "dependency=$DEPS" "$WORK/isa.rs" -o "$WORK/isa-rust"
mkdir -p "$WORK/isa-clif"
faber build -t clif --library-home "$PWD/native" --no-ir-cache --out-dir "$WORK/isa-clif" emitters/isa
fsh tools/backend-bench/bootstrap/compare-isa.fab \
  "$WORK/isa-rust" "$WORK/isa-clif/faber-emit-isa" "$PWD/emitters/isa/tests/fixtures" "$WORK"
ISA="$WORK/isa-rust" fsh emitters/isa/tests/verify.fab
```

The comparator checks raw object bytes for 14 LIR fixtures, both supported
architectures and `none`/`basic` optimization. It retains paired artifacts
and diagnostics in a unique directory; optional trailing fixture names select a
subset. The ISA verifier checks capability, refusal, object and entry contracts;
some disassembly checks require `llvm-objdump` and symbol checks use `llvm-nm`
or `nm`. Object parity does not execute the objects; see
`emitters/isa/tests/NATIVE.md` for the separate native suite.

## Blood protocol and provider boundary

The generated Blood CLI can be checked through the actual Faber protocol runner.
The plugin must be named `faber-emit-blood`, and `FABER` and `PLUGIN` must be
absolute paths. `trash` must be on `PATH` for the runner's scratch cleanup.

```sh
env -u FABER_STAGE1_EXTERNAL_NORMA "$STAGE1" emit -t rust --library-home "$PWD/native" --no-ir-cache -o "$WORK/blood.rs" emitters/blood
rustc -C opt-level=1 --edition 2024 --crate-name blood_generated \
  --extern "faber=$RUNTIME" -L "dependency=$DEPS" "$WORK/blood.rs" -o "$WORK/faber-emit-blood"
FABER="$STAGE1" PLUGIN="$WORK/faber-emit-blood" fsh emitters/blood/tests/protocol.fab
```

This checks discovery, capabilities, refusals and protocol behavior; running
Blood output requires the additional toolchain and checks in
`emitters/blood/tests/README.md`.

For collection carriers, `map-carrier-package` includes sibling-module and
external-provider fixtures. Its `rust_emitter` tests compile and run matching
plain and shared provider carriers as well as uniquely resolved carried
providers where shared-carrier agreement propagates across the boundary
(`external_check`, `external_shared`, and `external_plain_mismatch`). Unresolved
or unprovable provider boundaries remain refused with
`rust_external_collection_carrier_unsupported_not_yet`. Configure the five
`FABER_MAP_TEST_*` paths in `src/map-emitter-regression.fab` and select
`--only-in rust_emitter` to run those integration tests. Other focused Faber
fixtures in this directory cover map membership and fields, character carriers,
argument flow, and byte order.

The indexed-list alias fixture checks equal and different runtime indices,
index evaluation, iteration, bounds trapping, and the unsupported mutation
refusal through both CLIF and emitted Rust. Its Rust integration test requires
the same Stage1 and leaf runtime paths:

```sh
FABER_INDEX_TEST_COMPILER="$STAGE1" \
FABER_INDEX_TEST_RUNTIME="$RUNTIME" FABER_INDEX_TEST_DEPS="$DEPS" \
FABER_INDEX_TEST_SOURCE="$PWD/tools/backend-bench/bootstrap" \
FABER_INDEX_TEST_TARGET="$WORK" \
  faber test tools/backend-bench/bootstrap/indexed-list-alias.fab --only-in rust_emitter
```

```sh
FABER_MAP_TEST_COMPILER="$STAGE1" \
FABER_MAP_TEST_PACKAGE="$PWD/tools/backend-bench/bootstrap/map-carrier-package" \
FABER_MAP_TEST_RUNTIME="$RUNTIME" FABER_MAP_TEST_DEPS="$DEPS" \
FABER_MAP_TEST_TARGET="$WORK" \
  faber test tools/backend-bench/bootstrap/map-carrier-package --only-in rust_emitter
```
