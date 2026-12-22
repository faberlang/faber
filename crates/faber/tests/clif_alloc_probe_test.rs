//! CLIF allocation probes for issue #234 (Epic #225):
//! temporary two-integer records and 1,024-integer list growth with scalar and
//! escaping-alias controls.
//!
//! Run with exact arena counters:
//!   cargo test --locked -p faber --features clif-test-counters --test integration clif_alloc_probe -- --nocapture --test-threads=1
//!
//! Run semantic correctness only (zero runtime counter instrumentation):
//!   cargo test --locked -p faber --test integration clif_alloc_probe
//!
//! No timing thresholds are asserted; elapsed times are printed for observation
//! with JIT startup/codegen separated from runtime execution.

#![cfg(feature = "mir-clif")]

use std::time::{Duration, Instant};

use radix::module::codegen::Target;
use radix::module::driver::Config;

const PAIR_ITERATIONS: &[i64] = &[1, 16, 256, 1024, 4096];
const LIST_ITERATIONS: &[i64] = &[1, 4, 16, 64];
const LIST_LEN: i64 = 1024;

struct ProbeResult {
    label: &'static str,
    iterations: i64,
    value: i64,
    lower_time: Duration,
    jit_time: Duration,
    run_time: Duration,
    #[cfg(feature = "clif-test-counters")]
    stats: faber_rt_clif::ArenaAllocStats,
}

fn pair_scalar_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
fn sum_pair_scalar(signed a, signed b) → signed {{
    return a + b
}}

fn probe() → signed {{
    mut signed total ← 0
    for exclusive {n} let i {{
        total ← total + sum_pair_scalar(i, i + 1)
    }}
    return total
}}
"#
    )
}

fn pair_record_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
class Pair {{
    let signed a
    let signed b
}}

fn sum_pair_record(signed a, signed b) → signed {{
    let Pair p ← Pair {{ a ← a, b ← b }}
    return p.a + p.b
}}

fn probe() → signed {{
    mut signed total ← 0
    for exclusive {n} let i {{
        total ← total + sum_pair_record(i, i + 1)
    }}
    return total
}}
"#
    )
}

fn pair_escape_slot_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
class Pair {{
    let signed a
    let signed b
}}

class PairSlot {{
    mut Pair current
}}

fn store_pair_and_sum(signed a, signed b, mut PairSlot slot) → signed {{
    let Pair p ← Pair {{ a ← a, b ← b }}
    slot.current ← p
    return p.a + p.b
}}

fn probe() → signed {{
    let Pair seed ← Pair {{ a ← -1, b ← -1 }}
    mut PairSlot slot ← PairSlot {{ current ← seed }}
    mut signed total ← 0
    for exclusive {n} let i {{
        total ← total + store_pair_and_sum(i, i + 1, mut slot)
    }}
    let signed expected_last ← ({n} - 1) + {n}
    if slot.current.a + slot.current.b ≢ expected_last {{
        return -1
    }}
    return total
}}
"#
    )
}

fn pair_escape_return_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
class Pair {{
    let signed a
    let signed b
}}

fn make_pair(signed a, signed b) → Pair {{
    let Pair p ← Pair {{ a ← a, b ← b }}
    return p
}}

fn probe() → signed {{
    mut Pair last ← Pair {{ a ← -1, b ← -1 }}
    mut signed total ← 0
    for exclusive {n} let i {{
        let Pair p ← make_pair(i, i + 1)
        total ← total + p.a + p.b
        last ← p
    }}
    let signed expected_last ← ({n} - 1) + {n}
    if last.a + last.b ≢ expected_last {{
        return -1
    }}
    return total
}}
"#
    )
}

fn pair_escape_list_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
class Pair {{
    let signed a
    let signed b
}}

fn make_pair(signed a, signed b) → Pair {{
    let Pair p ← Pair {{ a ← a, b ← b }}
    return p
}}

fn sum_pair_escape(signed a, signed b, mut list<Pair> kept) → signed {{
    let Pair p ← make_pair(a, b)
    kept.append(p)
    return p.a + p.b
}}

fn probe() → signed {{
    mut list<Pair> kept ← []
    mut signed total ← 0
    for exclusive {n} let i {{
        total ← total + sum_pair_escape(i, i + 1, mut kept)
    }}
    mut signed observed ← 0
    for from kept let p {{
        observed ← observed + p.a + p.b
    }}
    if observed ≢ total {{
        return -1
    }}
    return total
}}
"#
    )
}

fn list_scalar_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
fn first_plus_last_scalar(signed seed) → signed {{
    mut signed first ← 0
    mut signed last ← 0
    for exclusive {LIST_LEN} let j {{
        let signed v ← seed + j
        if j ≡ 0 {{
            first ← v
        }}
        last ← v
    }}
    return first + last
}}

fn probe() → signed {{
    mut signed total ← 0
    for exclusive {n} let i {{
        total ← total + first_plus_last_scalar(i)
    }}
    return total
}}
"#
    )
}

fn list_append_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
fn first_plus_last_list(signed seed) → signed {{
    mut list<signed> xs ← []
    for exclusive {LIST_LEN} let j {{
        xs.append(seed + j)
    }}
    return xs[0] + xs[1023]
}}

fn probe() → signed {{
    mut signed total ← 0
    for exclusive {n} let i {{
        total ← total + first_plus_last_list(i)
    }}
    return total
}}
"#
    )
}

fn list_escape_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
fn build_list_1024(signed seed) → list<signed> {{
    mut list<signed> xs ← []
    for exclusive {LIST_LEN} let j {{
        xs.append(seed + j)
    }}
    return xs
}}

fn probe() → signed {{
    mut signed total ← 0
    mut list<signed> last_alias ← []
    for exclusive {n} let i {{
        let list<signed> xs ← build_list_1024(i)
        total ← total + xs[0] + xs[1023]
        last_alias ← xs
    }}
    if last_alias.length() ≢ {LIST_LEN} {{
        return -1
    }}
    let signed expected_last ← ({n} - 1) + ({n} - 1 + 1023)
    if last_alias[0] + last_alias[1023] ≢ expected_last {{
        return -2
    }}
    return total
}}
"#
    )
}

fn run_probe(label: &'static str, iterations: i64, source: &str) -> ProbeResult {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write probe source");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);

    let lower_start = Instant::now();
    let mut lowered_time = Duration::ZERO;
    let mut jit_time = Duration::ZERO;
    let mut run_time = Duration::ZERO;
    let mut value = 0_i64;
    #[cfg(feature = "clif-test-counters")]
    let mut stats = faber_rt_clif::ArenaAllocStats::default();

    faber_cli::package::with_interpreted_lowered_package_mir(&config, &entry_path, |lowered| {
        lowered_time = lower_start.elapsed();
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

        // Measure JIT compilation separately from runtime execution.
        let jit_start = Instant::now();
        let image = radix_mir_clif::emit_jit_value(
            &lowered.validated,
            &lowered.interner,
            &faber_rt_clif::runtime_symbols(),
            function.id,
        )
        .expect("CLIF JIT emit");
        jit_time = jit_start.elapsed();

        let entry = image.value_entry();
        // SAFETY: `image` remains live for the duration of the arena callback.
        unsafe {
            faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                let mut cell = [0_i64; 2];
                #[cfg(feature = "clif-test-counters")]
                let before = (*arena.cast::<faber_rt_clif::Arena>()).alloc_stats();
                let run_start = Instant::now();
                let status = entry(arena, cell.as_mut_ptr());
                run_time = run_start.elapsed();
                #[cfg(feature = "clif-test-counters")]
                {
                    let after = (*arena.cast::<faber_rt_clif::Arena>()).alloc_stats();
                    stats = after.delta_since(before);
                }
                assert_eq!(status, 0, "{label} n={iterations} exited {status}");
                assert_eq!(
                    cell[0],
                    radix_mir_clif::abi::TAG_INT,
                    "{label} n={iterations} returned non-signed tag"
                );
                value = cell[1];
            });
        }
    })
    .unwrap_or_else(|errors| panic!("{label} n={iterations} failed MIR validation: {errors:?}"));

    ProbeResult {
        label,
        iterations,
        value,
        lower_time: lowered_time,
        jit_time,
        run_time,
        #[cfg(feature = "clif-test-counters")]
        stats,
    }
}

#[cfg(feature = "clif-test-counters")]
fn check_stats_invariants(result: &ProbeResult) {
    let s = result.stats;
    assert!(
        s.committed_bytes >= s.requested_bytes,
        "{} n={}: committed ({}) < requested ({})",
        result.label,
        result.iterations,
        s.committed_bytes,
        s.requested_bytes
    );
    assert_eq!(
        s.buf_live_bytes(),
        s.buf_allocated_bytes() - s.buf_superseded_bytes,
        "{} n={}: live buffer byte invariant violated",
        result.label,
        result.iterations
    );
    assert_eq!(
        s.non_buf_requested_bytes() + s.buf_allocated_bytes(),
        s.requested_bytes,
        "{} n={}: requested byte partition violated",
        result.label,
        result.iterations
    );
    assert!(
        s.list_buf_live_bytes <= s.buf_live_bytes(),
        "{} n={}: pool live ({}) > buf live ({})",
        result.label,
        result.iterations,
        s.list_buf_live_bytes,
        s.buf_live_bytes()
    );
}

fn print_header() {
    #[cfg(feature = "clif-test-counters")]
    println!(
        "{:<22} {:>6} {:>10} {:>10} {:>10} {:>9} {:>10} {:>10} {:>7} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "case",
        "iters",
        "lower_ms",
        "jit_ms",
        "run_us",
        "allocs",
        "req_bytes",
        "comm_bytes",
        "chunks",
        "buf_init",
        "buf_super",
        "buf_grow",
        "buf_live",
        "non_buf",
        "recycled",
        "reused",
        "pool_live",
        "pool_idle",
        "req/iter"
    );
    #[cfg(not(feature = "clif-test-counters"))]
    {
        println!("note: enable --features clif-test-counters to record arena allocation counters");
        println!(
            "{:<22} {:>6} {:>10} {:>10} {:>10} {:>12}",
            "case", "iters", "lower_ms", "jit_ms", "run_us", "sum"
        );
    }
}

fn print_row(result: &ProbeResult) {
    let lower_ms = result.lower_time.as_secs_f64() * 1000.0;
    let jit_ms = result.jit_time.as_secs_f64() * 1000.0;
    let run_us = result.run_time.as_secs_f64() * 1_000_000.0;
    #[cfg(feature = "clif-test-counters")]
    {
        let s = result.stats;
        let req_per_iter = s.requested_bytes as f64 / result.iterations as f64;
        println!(
            "{:<22} {:>6} {:>10.2} {:>10.2} {:>10.1} {:>9} {:>10} {:>10} {:>7} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10.1}",
            result.label,
            result.iterations,
            lower_ms,
            jit_ms,
            run_us,
            s.allocations,
            s.requested_bytes,
            s.committed_bytes,
            s.chunk_count,
            s.buf_initial_bytes,
            s.buf_superseded_bytes,
            s.buf_growth_bytes,
            s.buf_live_bytes(),
            s.non_buf_requested_bytes(),
            s.list_buf_recycled_bytes,
            s.list_buf_reused_bytes,
            s.list_buf_live_bytes,
            s.list_buf_idle_bytes(),
            req_per_iter,
        );
    }
    #[cfg(not(feature = "clif-test-counters"))]
    println!(
        "{:<22} {:>6} {:>10.2} {:>10.2} {:>10.1} {:>12}",
        result.label, result.iterations, lower_ms, jit_ms, run_us, result.value
    );
}

#[test]
fn clif_alloc_probe_temporary_pairs() {
    println!("\n=== CLIF Allocation Probe: Temporary Pairs ===");
    print_header();

    for &n in PAIR_ITERATIONS {
        // sum_{i=0}^{n-1} (i + (i + 1)) = n * n
        let expected = n * n;
        let scalar = run_probe("pair_scalar", n, &pair_scalar_source(n));
        let record = run_probe("pair_record", n, &pair_record_source(n));
        let escape_slot = run_probe("pair_escape_slot", n, &pair_escape_slot_source(n));
        let escape_ret = run_probe("pair_escape_return", n, &pair_escape_return_source(n));
        let escape_list = run_probe("pair_escape_list", n, &pair_escape_list_source(n));

        for result in [&scalar, &record, &escape_slot, &escape_ret, &escape_list] {
            assert_eq!(
                result.value, expected,
                "{} n={n}: expected {expected}, got {}",
                result.label, result.value
            );
            print_row(result);
            #[cfg(feature = "clif-test-counters")]
            check_stats_invariants(result);
        }

        #[cfg(feature = "clif-test-counters")]
        {
            assert_eq!(scalar.stats.allocations, 0, "pair_scalar must not allocate");
            assert_eq!(scalar.stats.requested_bytes, 0);
            assert_eq!(
                record.stats.allocations, 0,
                "pair_record must not allocate after #239 scalar replacement"
            );
            assert_eq!(record.stats.requested_bytes, 0);
            assert!(
                escape_slot.stats.allocations > 0,
                "pair_escape_slot must allocate escaping Pair storage"
            );
            assert!(
                escape_ret.stats.allocations > 0,
                "pair_escape_return must allocate escaping Pair storage"
            );
            assert!(
                escape_list.stats.allocations > 0,
                "pair_escape_list must allocate retained Pair storage"
            );
        }
    }
}

#[test]
fn clif_alloc_probe_list_growth_1024() {
    println!("\n=== CLIF Allocation Probe: 1,024-Integer List Growth ===");
    print_header();

    for &n in LIST_ITERATIONS {
        // sum_{i=0}^{n-1} (i + (i + 1023)) = n * (n + 1022)
        let expected = n * (n + (LIST_LEN - 1) - 1);
        let scalar = run_probe("list_scalar", n, &list_scalar_source(n));
        let list = run_probe("list_append_1024", n, &list_append_source(n));
        let escape = run_probe("list_escape_1024", n, &list_escape_source(n));

        for result in [&scalar, &list, &escape] {
            assert_eq!(
                result.value, expected,
                "{} n={n}: expected {expected}, got {}",
                result.label, result.value
            );
            print_row(result);
            #[cfg(feature = "clif-test-counters")]
            check_stats_invariants(result);
        }

        #[cfg(feature = "clif-test-counters")]
        {
            assert_eq!(scalar.stats.allocations, 0, "list_scalar must not allocate");
            assert_eq!(scalar.stats.requested_bytes, 0);
            assert!(
                escape.stats.allocations > 0,
                "list_escape_1024 must allocate escaping list storage"
            );
            // Displaced growth buffers (4..512 = 16,320 B/list) are recycled on every
            // iteration and reused after warm-up; final 1,024-cell buffers stay retained.
            let iters = n as usize;
            let displaced_per_list = 1020 * 16;
            let final_per_list = 1024 * 16;
            for probe in [&list, &escape] {
                assert_eq!(
                    probe.stats.buf_superseded_bytes, 0,
                    "{} n={n}: eligible list growth must not abandon displaced buffers",
                    probe.label
                );
                assert_eq!(
                    probe.stats.list_buf_recycled_count,
                    iters * 8,
                    "{} n={n}: expected 8 displaced buffers recycled per list",
                    probe.label
                );
                assert_eq!(
                    probe.stats.list_buf_recycled_bytes,
                    iters * displaced_per_list
                );
                assert_eq!(probe.stats.list_buf_reused_count, (iters - 1) * 8);
                assert_eq!(
                    probe.stats.list_buf_reused_bytes,
                    (iters - 1) * displaced_per_list
                );
                assert_eq!(probe.stats.list_buf_idle_bytes(), displaced_per_list);
                assert_eq!(probe.stats.list_buf_live_count, iters);
                assert_eq!(probe.stats.list_buf_live_bytes, iters * final_per_list);
                assert_eq!(
                    probe.stats.buf_live_bytes() - probe.stats.list_buf_idle_bytes(),
                    probe.stats.list_buf_live_bytes
                );
            }
        }
    }
}
