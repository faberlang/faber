# ISA provider comparison

The `../workloads/{sum,mod,squares}.fab` sources define the scalar sum, signed
modular recurrence, and squared remainders. The sources have small co-located
tests; their main workloads use seed 17 and 20 million iterations. The following
command freezes the canonical LIR for a provider comparison:

```sh
mkdir -p target/isa-comparison
for name in sum mod squares; do
    faber emit --target lir --internal-lir-canonical --no-ir-cache \
        "tools/backend-bench/workloads/$name.fab" \
        -o "target/isa-comparison/$name.lir"
done
shasum -a 256 target/isa-comparison/{sum,mod,squares}.lir
```

At source revision `143f698fd2b5d07e65c3a28fbdbf1af34e079fec`, using Faber
1.42.0, the frozen hashes were:

| Input | SHA-256 |
| --- | --- |
| sum.lir | `1829668d2ea3b5012daeb88466e0043a64148f5c23f8ab791ccb5d26232d1b29` |
| mod.lir | `04ff66e8b37f27660c90aef4ca511bdc6925a1f2b0fba3eaee6971d17123af02` |
| squares.lir | `477467ee28f06fe9c90226841de3eb9e405010aedc7d8c9e113f5d9b71fc977d` |

The pure-Faber emitter from that revision was built with Faber 1.42.0 using
`faber build --target clif --out-dir target .` from `emitters/isa`; the
resulting binary had SHA-256
`6a9e1427ffe9dfab473a447885d6745aad0c03aea4dce43347e81e374f10335f`.
It advertises schema-1 LIR and object-only output. For an AArch64 macOS
comparison, pass the identical document bytes to each provider with basic
optimization; for the pure-Faber provider:

```sh
faber-emit-isa emit --arch aarch64-apple-darwin --opt basic < target/isa-comparison/mod.lir > target/isa-comparison/mod.o
otool -tvV target/isa-comparison/mod.o > target/isa-comparison/mod.disasm
```

The installed 1.42 bundled Rust provider was in process and advertised its own
build verb. It is not a separately verified source-built executable. Emission
success and disassembly do not establish execution correctness or oracle parity;
those comparisons remain necessary. Provider binary hashes are provenance, not
portable reproducible-build guarantees.

The current bundled `emit-isa` provider is generated from `emitters/isa`;
see [`emitters-gen/isa`](../../../emitters-gen/isa/README.md) for its setup.
The observations below describe the pinned historical comparison.

`hello.fab` isolates the normal native build/run path. On the investigated
bundled 1.42 route, CLIF prints `hello` and exits 0; ISA build exits 66 with
unresolved `__faber_rt_v1_*` imports and ISA run exits 69 because host-managed
run is not supported for that provider. The provider advertises a distinct
build verb, so dispatch invokes its linker instead of the host's object-only
linker. The latter stages the matching runtime archive and calls the runtime
entry adapter with the program entry.

On AArch64 macOS, the source CLI built at the pinned revision with
`cargo build --locked -p faber --bin faber-bare --features lir` selected the fresh
object-only provider from `PATH`. Both `faber build --target isa` and
`faber run --target isa` succeeded for `hello.fab`; the resulting executable
also printed `hello` and exited 0. The object was 17,856 bytes and the executable
5,620,632 bytes in this build. These results do not establish Linux parity.
