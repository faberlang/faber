//! CLIF JIT end-to-end tests for issue #237 (Epic #225):
//! displaced integer-list backing-buffer recycling, alias mutation across reused
//! buffers, overlap/self-append/self-extend, multi-size-class growth, bounds
//! traps, and excluded non-integer / wide / borrowed paths.
//!
//! Run with exact arena counters:
//!   cargo test --locked -p faber --features clif-test-counters --test integration clif_list_buffer_recycle -- --nocapture --test-threads=1
//!
//! Run semantic correctness only:
//!   cargo test --locked -p faber --test integration clif_list_buffer_recycle

#![cfg(feature = "mir-clif")]

use radix::module::codegen::Target;
use radix::module::driver::Config;

struct ProbeOutcome {
    value: i64,
    status: i32,
    #[cfg(feature = "clif-test-counters")]
    stats: faber_rt_clif::ArenaAllocStats,
}

fn run_clif_int_probe(label: &str, source: &str) -> ProbeOutcome {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write probe source");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);

    let mut value = 0_i64;
    let mut status = 0_i32;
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
        // SAFETY: `image` stays live for the duration of the arena execution.
        unsafe {
            faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                let mut cell = [0_i64; 2];
                #[cfg(feature = "clif-test-counters")]
                let before = (*arena.cast::<faber_rt_clif::Arena>()).alloc_stats();
                status = entry(arena, cell.as_mut_ptr());
                #[cfg(feature = "clif-test-counters")]
                {
                    let after = (*arena.cast::<faber_rt_clif::Arena>()).alloc_stats();
                    stats = after.delta_since(before);
                }
                if status == 0 {
                    assert_eq!(
                        cell[0],
                        radix_mir_clif::abi::TAG_INT,
                        "{label}: expected TAG_INT"
                    );
                    value = cell[1];
                }
            });
        }
    })
    .unwrap_or_else(|errors| panic!("{label}: failed MIR validation: {errors:?}"));

    ProbeOutcome {
        value,
        status,
        #[cfg(feature = "clif-test-counters")]
        stats,
    }
}

#[test]
fn clif_list_recycle_multi_class_growth_and_alias_coherence() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn build_and_check(signed seed, signed count) → signed {
    mut list<signed> xs ← []
    mut list<signed> alias ← xs
    for exclusive count let j {
        xs.append(seed + j * 3)
        if j ≡ 12 {
            alias[0] ← seed - 99
        }
        if j ≡ 256 {
            xs[5] ← seed + 777
        }
    }
    if alias[0] ≢ seed - 99 {
        return -1
    }
    if alias[5] ≢ seed + 777 {
        return -2
    }
    return xs[0] + xs[5] + alias[count - 1]
}

fn probe() → signed {
    mut signed total ← 0
    for exclusive 8 let round {
        total ← total + build_and_check(round * 10, 2048)
    }
    return total
}
"#;
    let outcome = run_clif_int_probe("multi_class_growth_alias", source);
    assert_eq!(outcome.status, 0);
    let expected: i64 = (0..8_i64)
        .map(|r| {
            let s = r * 10;
            (s - 99) + (s + 777) + (s + 2047 * 3)
        })
        .sum();
    assert_eq!(outcome.value, expected);

    #[cfg(feature = "clif-test-counters")]
    {
        let s = outcome.stats;
        // 0 -> 4 -> 8 -> ... -> 2048: 9 displaced buffers (4..1024 = 2044 * 16 = 32,704 B).
        let displaced_per_list = 2044 * 16;
        let final_per_list = 2048 * 16;
        assert_eq!(s.buf_superseded_bytes, 0);
        assert_eq!(s.list_buf_recycled_count, 8 * 9);
        assert_eq!(s.list_buf_recycled_bytes, 8 * displaced_per_list);
        assert_eq!(s.list_buf_reused_count, 7 * 9);
        assert_eq!(s.list_buf_reused_bytes, 7 * displaced_per_list);
        assert_eq!(s.list_buf_idle_bytes(), displaced_per_list);
        // Final 2,048-cell buffers remain retained separately.
        assert_eq!(s.list_buf_live_count, 8);
        assert_eq!(s.list_buf_live_bytes, 8 * final_per_list);
    }
}

#[test]
fn clif_list_recycle_self_append_and_self_extend() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → signed {
    mut list<signed> xs ← []
    for exclusive 5 let i {
        xs.append(i + 1)
    }
    xs.append(xs[0] + xs[4])
    xs.extend(xs)
    xs.extend(xs)
    xs.extend(xs)
    if xs.length() ≢ 48 {
        return -1
    }
    mut signed sum ← 0
    for exclusive 48 let i {
        sum ← sum + xs[i]
    }
    return sum
}
"#;
    let outcome = run_clif_int_probe("self_append_self_extend", source);
    assert_eq!(outcome.status, 0);
    // [1, 2, 3, 4, 5, 6] sums to 21; 3 self-extends produce 8 copies = 168.
    assert_eq!(outcome.value, 168);

    #[cfg(feature = "clif-test-counters")]
    {
        let s = outcome.stats;
        assert_eq!(s.buf_superseded_bytes, 0);
        assert!(s.list_buf_recycled_count >= 4);
        assert_eq!(s.list_buf_live_count, 1);
    }
}

#[test]
fn clif_list_recycle_excludes_float_byte_borrowed_and_wide_lists() {
    let float_source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → signed {
    mut list<f64> xs ← []
    for exclusive 64 let i {
        xs.append((i ↦ f64) * 1.0)
    }
    return xs.length()
}
"#;
    let float_out = run_clif_int_probe("excluded_float_list", float_source);
    assert_eq!(float_out.status, 0);
    assert_eq!(float_out.value, 64);

    let byte_source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → signed {
    mut list<b8> bs ← []
    for exclusive 64 let i {
        let u8 u ← (i % 256) ↦ u8
        bs.append(u ↦ b8)
    }
    let string s ← "abcdefghijklmnopqrstuvwxyz012345"
    let ref list<b8> view ← s.bytes()
    return bs.length() + view.length()
}
"#;
    let byte_out = run_clif_int_probe("excluded_byte_and_borrowed", byte_source);
    assert_eq!(byte_out.status, 0);
    assert_eq!(byte_out.value, 96);

    let wide_source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → signed {
    mut list<i128> ws ← []
    for exclusive 32 let i {
        ws.append(i ↦ i128)
    }
    return ws.length()
}
"#;
    let wide_out = run_clif_int_probe("excluded_wide_list", wide_source);
    assert_eq!(wide_out.status, 0);
    assert_eq!(wide_out.value, 32);

    #[cfg(feature = "clif-test-counters")]
    {
        for (label, out) in [
            ("float", &float_out),
            ("byte+borrowed", &byte_out),
            ("wide", &wide_out),
        ] {
            assert_eq!(
                out.stats.list_buf_recycled_count, 0,
                "{label}: excluded list must not recycle into integer pool"
            );
            assert_eq!(
                out.stats.list_buf_reused_count, 0,
                "{label}: excluded list must not reuse from integer pool"
            );
            assert_eq!(
                out.stats.list_buf_live_count, 0,
                "{label}: excluded list must not enter integer pool provenance"
            );
            assert!(
                out.stats.buf_superseded_bytes > 0,
                "{label}: excluded list growth should remain on generic ArenaBuf path"
            );
        }
    }
}

#[test]
fn clif_list_recycle_preserves_bounds_failure_trap() {
    const CHILD: &str = "FABER_TEST_LIST_RECYCLE_OOB";
    if std::env::var_os(CHILD).is_some() {
        let source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → signed {
    mut list<signed> xs ← []
    for exclusive 20 let i {
        xs.append(i)
    }
    return xs[20]
}
"#;
        let _outcome = run_clif_int_probe("oob_trap", source);
        panic!("out-of-bounds read returned instead of trapping");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args([
            "--exact",
            "clif_list_buffer_recycle_test::clif_list_recycle_preserves_bounds_failure_trap",
        ])
        .env(CHILD, "1")
        .output()
        .expect("spawn oob child");
    assert_eq!(output.status.code(), Some(70));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("out of bounds"),
        "expected out-of-bounds trap message, got: {stderr}"
    );
}
