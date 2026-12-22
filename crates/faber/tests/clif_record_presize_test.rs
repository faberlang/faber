//! CLIF record pre-sizing probes and semantic regressions for issue #235 (Epic #225).
//!
//! Verifies that known constructor arity pre-reserves `fields` and `display_order`
//! without growth reallocations for ordinary non-wide records while preserving:
//! - empty (0-field) records and variants
//! - omitted optional fields
//! - variant tags and matching
//! - field display order (named and anonymous)
//! - structural equality
//! - in-place field mutation
//! - existing wide-field storage handling
//!
//! Run with exact arena counters:
//!   cargo test --locked -p faber --features clif-test-counters --test integration clif_record_presize -- --nocapture --test-threads=1
//!
//! Run semantic correctness only (zero runtime counter instrumentation):
//!   cargo test --locked -p faber --test integration clif_record_presize

#![cfg(feature = "mir-clif")]

use radix::module::codegen::Target;
use radix::module::driver::Config;

const RECORD_ITERATIONS: &[i64] = &[1, 16, 256, 1024];

struct ProbeRun {
    value: i64,
    #[cfg(feature = "clif-test-counters")]
    stats: faber_rt_clif::ArenaAllocStats,
}

fn run_int_probe(label: &str, source: &str) -> ProbeRun {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write probe source");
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
                    "{label} returned non-signed tag"
                );
                value = cell[1];
            });
        }
    })
    .unwrap_or_else(|errors| panic!("{label} failed MIR validation: {errors:?}"));

    ProbeRun {
        value,
        #[cfg(feature = "clif-test-counters")]
        stats,
    }
}

fn run_text_probe(label: &str, source: &str) -> (String, ProbeRun) {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write probe source");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);

    let mut text = String::new();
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
                    radix_mir_clif::abi::TAG_TEXT,
                    "{label} returned non-text tag"
                );
                let ptr = cell[1] as *const u8;
                text = faber_rt_clif::text_string(ptr);
            });
        }
    })
    .unwrap_or_else(|errors| panic!("{label} failed MIR validation: {errors:?}"));

    (
        text,
        ProbeRun {
            value: 0,
            #[cfg(feature = "clif-test-counters")]
            stats,
        },
    )
}

fn oct_record_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
class Oct {{
    let signed f0
    let signed f1
    let signed f2
    let signed f3
    let signed f4
    let signed f5
    let signed f6
    let signed f7
}}

fn sum_oct(signed x) → signed {{
    let Oct o ← Oct {{
        f0 ← x,
        f1 ← x + 1,
        f2 ← x + 2,
        f3 ← x + 3,
        f4 ← x + 4,
        f5 ← x + 5,
        f6 ← x + 6,
        f7 ← x + 7
    }}
    return o.f0 + o.f1 + o.f2 + o.f3 + o.f4 + o.f5 + o.f6 + o.f7
}}

fn probe() → signed {{
    mut signed total ← 0
    for exclusive {n} let i {{
        total ← total + sum_oct(i)
    }}
    return total
}}
"#
    )
}

fn oct_escape_list_source(n: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
class Oct {{
    let signed f0
    let signed f1
    let signed f2
    let signed f3
    let signed f4
    let signed f5
    let signed f6
    let signed f7
}}

fn make_oct(signed x) → Oct {{
    let Oct o ← Oct {{
        f0 ← x,
        f1 ← x + 1,
        f2 ← x + 2,
        f3 ← x + 3,
        f4 ← x + 4,
        f5 ← x + 5,
        f6 ← x + 6,
        f7 ← x + 7
    }}
    return o
}}

fn probe() → signed {{
    mut list<Oct> kept ← []
    mut signed total ← 0
    for exclusive {n} let i {{
        let Oct o ← make_oct(i)
        kept.append(o)
        total ← total + o.f0 + o.f1 + o.f2 + o.f3 + o.f4 + o.f5 + o.f6 + o.f7
    }}
    mut signed observed ← 0
    for from kept let o {{
        observed ← observed + o.f0 + o.f1 + o.f2 + o.f3 + o.f4 + o.f5 + o.f6 + o.f7
    }}
    if observed ≢ total {{
        return -1
    }}
    return total
}}
"#
    )
}

#[cfg(feature = "clif-test-counters")]
fn print_stats(label: &str, iterations: i64, stats: faber_rt_clif::ArenaAllocStats) {
    println!(
        "{:<22} {:>6} {:>9} {:>10} {:>10} {:>7} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10.1}",
        label,
        iterations,
        stats.allocations,
        stats.requested_bytes,
        stats.committed_bytes,
        stats.chunk_count,
        stats.buf_initial_bytes,
        stats.buf_superseded_bytes,
        stats.buf_growth_bytes,
        stats.buf_live_bytes(),
        stats.non_buf_requested_bytes(),
        stats.requested_bytes as f64 / iterations as f64,
    );
}

#[test]
fn clif_record_presize_eight_fields_and_escape() {
    #[cfg(feature = "clif-test-counters")]
    {
        println!("\n=== CLIF Record Pre-size Probe: 8-Field Record ===");
        println!(
            "{:<22} {:>6} {:>9} {:>10} {:>10} {:>7} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "case",
            "iters",
            "allocs",
            "req_bytes",
            "comm_bytes",
            "chunks",
            "buf_init",
            "buf_super",
            "buf_grow",
            "buf_live",
            "non_buf",
            "req/iter"
        );
    }

    for &n in RECORD_ITERATIONS {
        // sum_{i=0}^{n-1} (8*i + 28) = 4*n*(n-1) + 28*n = 4*n*n + 24*n
        let expected = 4 * n * n + 24 * n;
        let temp = run_int_probe("oct_record", &oct_record_source(n));
        let escape = run_int_probe("oct_escape_list", &oct_escape_list_source(n));
        assert_eq!(temp.value, expected, "oct_record n={n}");
        assert_eq!(escape.value, expected, "oct_escape_list n={n}");

        #[cfg(feature = "clif-test-counters")]
        {
            print_stats("oct_record", n, temp.stats);
            print_stats("oct_escape_list", n, escape.stats);
            assert_eq!(temp.stats.buf_reallocations, 0, "oct_record n={n}");
            assert_eq!(temp.stats.buf_superseded_bytes, 0, "oct_record n={n}");
            assert_eq!(temp.stats.buf_growth_bytes, 0, "oct_record n={n}");
            assert_eq!(
                temp.stats.allocations,
                (3 * n) as usize,
                "oct_record n={n}: expected Record + fields + display_order"
            );
            assert_eq!(
                temp.stats.requested_bytes,
                (344 * n) as usize,
                "oct_record n={n}: expected 88 + 8*24 + 8*8 = 344 bytes/record"
            );
            assert!(escape.stats.requested_bytes >= temp.stats.requested_bytes);
        }
    }
}

#[test]
fn clif_record_presize_empty_record() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class Empty {}

fn make_empty() → Empty {
    return Empty {}
}

fn probe() → signed {
    let Empty a ← make_empty()
    let Empty b ← make_empty()
    if a ≡ b {
        return 1
    }
    return 0
}
"#;
    let run = run_int_probe("empty_record_eq", source);
    assert_eq!(run.value, 1);
    #[cfg(feature = "clif-test-counters")]
    {
        print_stats("empty_record_x2", 2, run.stats);
        assert_eq!(
            run.stats.allocations, 2,
            "two empty records allocate only headers"
        );
        assert_eq!(run.stats.requested_bytes, 176, "2 * 88 bytes");
        assert_eq!(run.stats.buf_allocated_bytes(), 0);
        assert_eq!(run.stats.buf_superseded_bytes, 0);
        assert_eq!(run.stats.buf_growth_bytes, 0);
    }

    let single = r#"+++ toml
locale = "en"

+++ faber
class Empty {}

fn probe() → signed {
    let Empty e ← Empty {}
    if e ≡ e {
        return 1
    }
    return 0
}
"#;
    let one = run_int_probe("empty_record_single", single);
    assert_eq!(one.value, 1);
    #[cfg(feature = "clif-test-counters")]
    {
        print_stats("empty_record_x1", 1, one.stats);
        assert_eq!(one.stats.allocations, 1);
        assert_eq!(one.stats.requested_bytes, 88);
        assert_eq!(one.stats.buf_allocated_bytes(), 0);
        assert_eq!(one.stats.buf_superseded_bytes, 0);
    }
}

#[test]
fn clif_record_presize_omitted_optionals_and_equality() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class Config {
    let signed port
    let string host optional
    let signed timeout optional
    let bool tls
}

fn make_default(signed port) → Config {
    return Config { port ← port, tls ← false }
}

fn probe() → signed {
    let Config a ← make_default(8080)
    let Config b ← Config { port ← 8080, tls ← false }
    let Config c ← Config { port ← 8080, host ← "localhost", tls ← false }
    if a ≢ b {
        return -1
    }
    if a ≡ c {
        return -2
    }
    if a.host ⊭ none {
        return -3
    }
    if a.timeout ⊭ none {
        return -4
    }
    if c.host ⊨ none {
        return -5
    }
    if "§"(a) ≢ "Config { port = 8080, host = none, timeout = none, tls = false }" {
        return -6
    }
    return a.port
}
"#;
    let run = run_int_probe("omitted_optionals", source);
    assert_eq!(run.value, 8080);
    #[cfg(feature = "clif-test-counters")]
    {
        assert_eq!(run.stats.buf_reallocations, 0);
        assert_eq!(run.stats.buf_superseded_bytes, 0);
        assert_eq!(run.stats.buf_growth_bytes, 0);
    }
}

#[test]
fn clif_record_presize_variant_tags_and_display() {
    let source = r#"+++ toml
locale = "en"

+++ faber
union Shape {
    Dot,
    Rect {
        signed w
        signed h
    }
}

fn probe() → string {
    let Shape d1 ← variant Dot
    let Shape d2 ← variant Dot
    let Shape r1 ← variant Rect { w ← 3, h ← 4 }
    let Shape r2 ← variant Rect { w ← 3, h ← 4 }
    let Shape r3 ← variant Rect { w ← 3, h ← 5 }
    if d1 ≢ d2 {
        return "dot-neq"
    }
    if r1 ≢ r2 {
        return "rect-neq"
    }
    if r1 ≡ r3 {
        return "rect-eq-wrong"
    }
    if d1 ≡ r1 {
        return "variant-tag-wrong"
    }
    mut signed area ← 0
    match r1 {
        case Dot {
            area ← -1
        }
        case Rect let w, h {
            area ← w * h
        }
    }
    return "§|§|§"(d1, r1, area)
}
"#;
    let (rendered, _run) = run_text_probe("variant_tags_display", source);
    assert_eq!(rendered, "Shape.Dot|Shape.Rect { w = 3, h = 4 }|12");
    #[cfg(feature = "clif-test-counters")]
    {
        assert_eq!(_run.stats.buf_reallocations, 0);
        assert_eq!(_run.stats.buf_superseded_bytes, 0);
        assert_eq!(_run.stats.buf_growth_bytes, 0);
    }
}

#[test]
fn clif_record_presize_display_order_and_mutation() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class Box6 {
    mut signed a
    let signed b
    let signed c
    mut signed d
    let signed e
    let signed f
}

fn probe() → string {
    mut Box6 x ← Box6 { f ← 6, d ← 4, b ← 2, e ← 5, c ← 3, a ← 1 }
    let string before ← "§"(x)
    x.a ← 10
    x.d ← 40
    let string after ← "§"(x)
    let Box6 y ← Box6 { a ← 10, b ← 2, c ← 3, d ← 40, e ← 5, f ← 6 }
    if x ≢ y {
        return "eq-failed"
    }
    return "§|§"(before, after)
}
"#;
    let (rendered, _run) = run_text_probe("display_order_mutation", source);
    assert_eq!(
        rendered,
        "Box6 { a = 1, b = 2, c = 3, d = 4, e = 5, f = 6 }|Box6 { a = 10, b = 2, c = 3, d = 40, e = 5, f = 6 }"
    );
    #[cfg(feature = "clif-test-counters")]
    {
        assert_eq!(_run.stats.buf_reallocations, 0);
        assert_eq!(_run.stats.buf_superseded_bytes, 0);
        assert_eq!(_run.stats.buf_growth_bytes, 0);
    }
}

#[test]
fn clif_record_presize_anonymous_out_of_order_display() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → string {
    let record<z: signed, a: signed, m: signed, b: signed, y: signed, c: int> r ← record<z: signed, a: signed, m: signed, b: signed, y: signed, c: int> { z ← 6, a ← 1, m ← 4, b ← 2, y ← 5, c ← 3 }
    return "§"(r)
}
"#;
    let (rendered, _run) = run_text_probe("anonymous_display_order", source);
    assert_eq!(rendered, "{ z = 6, a = 1, m = 4, b = 2, y = 5, c = 3 }");
    #[cfg(feature = "clif-test-counters")]
    {
        assert_eq!(_run.stats.buf_reallocations, 0);
        assert_eq!(_run.stats.buf_superseded_bytes, 0);
        assert_eq!(_run.stats.buf_growth_bytes, 0);
    }
}

#[test]
fn clif_record_presize_wide_fields_intact() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class WideBox {
    let signed tag
    mut i128 big
    let signed note
}

fn probe() → string {
    mut WideBox w ← WideBox { tag ← 7, big ← 170141183460469231731687303715884105727, note ← 9 }
    let WideBox copy ← WideBox { tag ← 7, big ← 170141183460469231731687303715884105727, note ← 9 }
    if w ≢ copy {
        return "wide-eq-failed"
    }
    w.big ← -42
    if w ≡ copy {
        return "wide-neq-failed"
    }
    return "§|§"(copy, w)
}
"#;
    let (rendered, _run) = run_text_probe("wide_fields", source);
    assert_eq!(
        rendered,
        "WideBox { tag = 7, big = 170141183460469231731687303715884105727, note = 9 }|WideBox { tag = 7, big = -42, note = 9 }"
    );
    #[cfg(feature = "clif-test-counters")]
    {
        assert_eq!(_run.stats.buf_reallocations, 0);
        assert_eq!(_run.stats.buf_superseded_bytes, 0);
        assert_eq!(_run.stats.buf_growth_bytes, 0);
    }
}
