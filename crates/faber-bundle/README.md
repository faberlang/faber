# Faber bundles

Consumers using the default `all-emitters` feature can call
`faber_bundle::register()` before querying targets or running the CLI. It
installs the same in-process emitters and C and Go runtime-cache hooks as
`faber-full`. Initialization is once per process; set any Metal schedule
opt-in before the first call. Generated emitters and the matching Norma must
be available, as for the full binary.

The Metal schedule is opt-in. Set `FABER_METAL_SCHEDULE=1` when running a
bundle built with `emit-metal` to register the guarded producer and fused
schedule providers. The runtime selects them only when their proof and launch
preflight succeed; other launches use the checked path. Leave the variable
unset to use the ordinary path for comparison.

The full bundle includes `emit-metal`. A smaller binary can be built with:

```sh
cargo build --locked -p faber-bundle --bin faber-thin --no-default-features --features emit-rust,emit-metal
FABER_METAL_SCHEDULE=1 target/debug/faber-thin <command>
```

This thin binary includes the Rust and Metal emitters. The ordinary Stage-1
configuration, with `emit-rust` alone, retains its Rust-only target set.
