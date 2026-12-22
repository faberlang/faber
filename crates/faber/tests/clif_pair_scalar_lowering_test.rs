//! End-to-end integration tests for #239 (CLIF scalar replacement of proven local integer pairs).
//!
//! Verifies:
//! - flat 0-allocation / 0-byte execution for `sum_pair_record` across JIT and native AOT object
//! - absence of `__faber_clif_v1_record_*` imports in the native AOT object for `sum_pair_record`
//! - escaping, mutable, identity, control-flow, reversed-field-order, and snapshot controls
//! - narrow integer fields (`i8`, `u16`, `i32`, `u32`, `signed`)

#![cfg(feature = "mir-clif")]

use radix::module::codegen::Target;
use radix::module::driver::Config;

const RECORD_SYMBOLS: &[&str] = &[
    "__faber_clif_v1_record_new",
    "__faber_clif_v1_record_new_wide",
    "__faber_clif_v1_record_set",
    "__faber_clif_v1_record_set_wide",
    "__faber_clif_v1_record_get",
];

struct RunResult {
    value: i64,
    #[cfg(feature = "clif-test-counters")]
    stats: faber_rt_clif::ArenaAllocStats,
}

fn run_jit_int(label: &str, source: &str) -> RunResult {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write source");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    let mut value = 0_i64;
    #[cfg(feature = "clif-test-counters")]
    let mut stats = faber_rt_clif::ArenaAllocStats::default();
    faber_cli::package::with_interpreted_lowered_package_mir(&config, &entry_path, |lowered| {
        let program = lowered.validated.program();
        let names = radix_mir::MirNames::new(
            program,
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        );
        let function = program
            .functions
            .iter()
            .find(|f| names.function(f) == "probe")
            .expect("probe function");
        let image = radix_mir_clif::emit_jit_value(
            &lowered.validated,
            &lowered.interner,
            &faber_rt_clif::runtime_symbols(),
            function.id,
        )
        .expect("CLIF JIT emit");
        let entry = image.value_entry();
        // SAFETY: `image` remains live for the duration of the arena callback.
        unsafe {
            faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                let mut cell = [0_i64; 2];
                #[cfg(feature = "clif-test-counters")]
                let before = (*arena.cast::<faber_rt_clif::Arena>()).alloc_stats();
                let status = entry(arena, cell.as_mut_ptr());
                #[cfg(feature = "clif-test-counters")]
                {
                    let after = (*arena.cast::<faber_rt_clif::Arena>()).alloc_stats();
                    stats = after.delta_since(before);
                }
                assert_eq!(status, 0, "{label} exited {status}");
                assert_eq!(
                    cell[0],
                    radix_mir_clif::abi::TAG_INT,
                    "{label} non-signed tag"
                );
                value = cell[1];
            });
        }
    })
    .unwrap_or_else(|errors| panic!("{label} failed MIR validation: {errors:?}"));
    RunResult {
        value,
        #[cfg(feature = "clif-test-counters")]
        stats,
    }
}

fn emit_object_bytes(label: &str, source: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write source");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    let mut bytes = Vec::new();
    faber_cli::package::with_interpreted_lowered_package_mir(&config, &entry_path, |lowered| {
        let obj = radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
            .unwrap_or_else(|err| panic!("{label} emit_object failed: {err:?}"));
        bytes = obj.bytes;
    })
    .unwrap_or_else(|errors| panic!("{label} failed MIR validation: {errors:?}"));
    bytes
}

#[test]
fn clif_pair_scalar_lowering_sum_pair_record_zero_allocs_and_clean_object() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class Pair {
    let signed a
    let signed b
}

fn sum_pair_record(signed a, signed b) → signed {
    let Pair p ← Pair { a ← a, b ← b }
    return p.a + p.b
}

fn probe() → signed {
    mut signed total ← 0
    for exclusive 256 let i {
        total ← total + sum_pair_record(i, i + 1)
    }
    return total
}
"#;
    let run = run_jit_int("sum_pair_record", source);
    assert_eq!(run.value, 256 * 256);
    #[cfg(feature = "clif-test-counters")]
    {
        assert_eq!(run.stats.allocations, 0);
        assert_eq!(run.stats.requested_bytes, 0);
    }

    let object_source = r#"+++ toml
locale = "en"

+++ faber
class Pair {
    let signed a
    let signed b
}

fn sum_pair_record(signed a, signed b) → signed {
    let Pair p ← Pair { a ← a, b ← b }
    return p.a + p.b
}

main {
    mut signed total ← 0
    for exclusive 256 let i {
        total ← total + sum_pair_record(i, i + 1)
    }
    if total ≢ 65536 {
        panic("mismatch")
    }
}
"#;
    let object_bytes = emit_object_bytes("sum_pair_record_aot", object_source);
    assert!(!object_bytes.is_empty());
    let text = String::from_utf8_lossy(&object_bytes);
    for sym in RECORD_SYMBOLS {
        assert!(
            !text.contains(sym),
            "native AOT object must not reference `{sym}` for proven local integer pair"
        );
    }
}

#[test]
fn clif_pair_scalar_lowering_reversed_fields_and_snapshot_semantics() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class Pair {
    let signed a
    let signed b
}

fn reversed_snapshot(signed a, signed b) → signed {
    mut signed x ← a
    let Pair p ← Pair { b ← b, a ← x }
    x ← 999
    return p.a * 10 + p.b
}

fn probe() → signed {
    return reversed_snapshot(3, 7)
}
"#;
    let run = run_jit_int("reversed_snapshot", source);
    assert_eq!(run.value, 37);
    #[cfg(feature = "clif-test-counters")]
    {
        assert_eq!(run.stats.allocations, 0);
        assert_eq!(run.stats.requested_bytes, 0);
    }
}

#[test]
fn clif_pair_scalar_lowering_narrow_and_mixed_int_fields() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class NarrowPair {
    let i8 a
    let u16 b
}

class WideishPair {
    let i32 a
    let u32 b
}

fn sum_narrow(i8 a, u16 b) → signed {
    let NarrowPair p ← NarrowPair { a ← a, b ← b }
    return p.a + p.b
}

fn sum_mid(i32 a, u32 b) → signed {
    let WideishPair p ← WideishPair { a ← a, b ← b }
    return p.a + p.b
}

fn probe() → signed {
    return sum_narrow(-5, 300) + sum_mid(1000, 2000)
}
"#;
    let run = run_jit_int("narrow_mixed", source);
    assert_eq!(run.value, 3295);
    #[cfg(feature = "clif-test-counters")]
    {
        assert_eq!(run.stats.allocations, 0);
        assert_eq!(run.stats.requested_bytes, 0);
    }
}

#[test]
fn clif_pair_scalar_lowering_controls_preserve_semantics_and_allocate() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class Pair {
    mut signed a
    let signed b
}

fn mutate_pair(signed a, signed b) → signed {
    mut Pair p ← Pair { a ← a, b ← b }
    p.a ← p.a + 10
    return p.a + p.b
}

fn branch_pair(signed a, signed b, bool take_a) → signed {
    let Pair p ← Pair { a ← a, b ← b }
    if take_a {
        return p.a
    }
    return p.b
}

fn eq_and_display(signed a, signed b) → signed {
    let Pair p ← Pair { a ← a, b ← b }
    let Pair q ← Pair { a ← a, b ← b }
    if p ≢ q {
        return -1
    }
    if "§"(p) ≢ "Pair { a = 2, b = 3 }" {
        return -2
    }
    return 1
}

fn probe() → signed {
    return mutate_pair(1, 2) + branch_pair(4, 9, true) + branch_pair(4, 9, false) + eq_and_display(2, 3)
}
"#;
    let run = run_jit_int("controls", source);
    assert_eq!(run.value, 13 + 4 + 9 + 1);
    #[cfg(feature = "clif-test-counters")]
    {
        assert!(
            run.stats.allocations > 0,
            "escaping/mutable/identity/branching controls must allocate"
        );
    }

    let object_bytes = emit_object_bytes(
        "controls_aot",
        r#"+++ toml
locale = "en"

+++ faber
class Pair {
    mut signed a
    let signed b
}

fn mutate_pair(signed a, signed b) → signed {
    mut Pair p ← Pair { a ← a, b ← b }
    p.a ← p.a + 10
    return p.a + p.b
}

main {
    if mutate_pair(1, 2) ≢ 13 {
        panic("bad")
    }
}
"#,
    );
    let text = String::from_utf8_lossy(&object_bytes);
    assert!(
        text.contains("__faber_clif_v1_record_new"),
        "mutable control AOT object must still emit record allocation"
    );
}
