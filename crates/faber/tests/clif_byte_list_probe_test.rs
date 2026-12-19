//! CLIF byte-list storage and checksum probe for Issues #240 and #241 (Epic #225).
//!
//! Run with exact arena counters:
//!   cargo test --locked -p faber --features clif-test-counters --test integration clif_byte_list_probe -- --nocapture --test-threads=1
//!
//! Run semantic correctness only (zero runtime counter instrumentation):
//!   cargo test --locked -p faber --test integration clif_byte_list_probe
//!
//! Measures the admitted local `list<b8>` packed fast path (24-byte `PackedByteList`
//! header plus geometrically grown 1-byte `ArenaBuf<u8>` slots) against:
//!   - a scalar control computing the same checksum with zero allocations,
//!   - an existing borrowed byte view (`s.bytes()` -> `ref list<b8>` backed by
//!     `ByteListCarrier::TEXT`, zero per-element tagged cells), and
//!   - an escaping control returning the built `list<b8>` to its caller on the
//!     ordinary 48-byte `List` header + 16-byte tagged cell carrier.
//!
//! No timing thresholds are asserted.

#![cfg(feature = "mir-clif")]

use std::time::{Duration, Instant};

use radix::module::codegen::Target;
use radix::module::driver::Config;

const BYTE_LENGTHS: &[i64] = &[0, 256, 1024, 1500];
const LIST_LEN: i64 = 1024;
const REPEAT_ITERATIONS: &[i64] = &[1, 16, 64];

struct ProbeResult {
    label: &'static str,
    length: i64,
    iterations: i64,
    value: i64,
    lower_time: Duration,
    jit_time: Duration,
    run_time: Duration,
    #[cfg(feature = "clif-test-counters")]
    stats: faber_rt_clif::ArenaAllocStats,
}

fn expected_byte_checksum(len: i64) -> i64 {
    (0..len).map(|j| j % 256).sum()
}

/// Final element capacity for `ArenaBuf::push` growth (`0 -> 4 -> 8 -> 16 -> ...`).
#[cfg(feature = "clif-test-counters")]
fn expected_list_capacity(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let mut cap = 4_usize;
    while cap < len {
        cap *= 2;
    }
    cap
}

fn byte_scalar_source(len: i64, iterations: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
fn byte_checksum_scalar(int n) → int {{
    mut int sum ← 0
    for exclusive n let j {{
        let u8 u ← (j % 256) ↦ u8
        let b8 b ← u ↦ b8
        sum ← sum + (b ↦ u8)
    }}
    return sum
}}

fn probe() → int {{
    mut int total ← 0
    for exclusive {iterations} let _i {{
        total ← total + byte_checksum_scalar({len})
    }}
    return total
}}
"#
    )
}

fn byte_list_source(len: i64, iterations: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
fn byte_checksum_list(int n) → int {{
    mut list<b8> buf ← []
    for exclusive n let j {{
        let u8 u ← (j % 256) ↦ u8
        let b8 b ← u ↦ b8
        buf.append(b)
    }}
    mut int sum ← 0
    for exclusive buf.length() let i {{
        sum ← sum + (buf[i] ↦ u8)
    }}
    return sum
}}

fn probe() → int {{
    mut int total ← 0
    for exclusive {iterations} let _i {{
        total ← total + byte_checksum_list({len})
    }}
    return total
}}
"#
    )
}

fn byte_escape_source(len: i64, iterations: i64) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
fn build_byte_list(int n) → list<b8> {{
    mut list<b8> buf ← []
    for exclusive n let j {{
        let u8 u ← (j % 256) ↦ u8
        let b8 b ← u ↦ b8
        buf.append(b)
    }}
    return buf
}}

fn probe() → int {{
    mut int total ← 0
    mut list<b8> last ← []
    for exclusive {iterations} let _i {{
        let list<b8> buf ← build_byte_list({len})
        mut int sum ← 0
        for exclusive buf.length() let i {{
            sum ← sum + (buf[i] ↦ u8)
        }}
        total ← total + sum
        last ← buf
    }}
    if last.length() ≢ {len} {{
        return -1
    }}
    if {len} ≻ 0 {{
        let u8 first ← last[0] ↦ u8
        let u8 tail ← last[{len} - 1] ↦ u8
        if first ≢ 0 or tail ≢ (({len} - 1) % 256) {{
            return -2
        }}
    }}
    return total
}}
"#
    )
}

fn byte_borrowed_text_source(iterations: i64) -> String {
    // 64 ASCII bytes repeating 'A'..'P' (4 cycles = 64 bytes); checksum is exact.
    let text = "ABCDEFGHIJKLMNOP".repeat(4);
    format!(
        r#"+++ toml
locale = "en"

+++ faber
fn checksum_borrowed(ref list<b8> view) → int {{
    mut int sum ← 0
    for exclusive view.length() let i {{
        sum ← sum + (view[i] ↦ u8)
    }}
    return sum
}}

fn probe() → int {{
    let string payload ← "{text}"
    mut int total ← 0
    for exclusive {iterations} let _i {{
        ref list<b8> view ← payload.bytes()
        total ← total + checksum_borrowed(view)
    }}
    return total
}}
"#
    )
}

fn run_probe(label: &'static str, length: i64, iterations: i64, source: &str) -> ProbeResult {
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
                assert_eq!(
                    status, 0,
                    "{label} len={length} n={iterations} exited {status}"
                );
                assert_eq!(
                    cell[0],
                    radix_mir_clif::abi::TAG_INT,
                    "{label} len={length} n={iterations} returned non-int tag"
                );
                value = cell[1];
            });
        }
    })
    .unwrap_or_else(|errors| {
        panic!("{label} len={length} n={iterations} failed MIR validation: {errors:?}")
    });

    ProbeResult {
        label,
        length,
        iterations,
        value,
        lower_time: lowered_time,
        jit_time,
        run_time,
        #[cfg(feature = "clif-test-counters")]
        stats,
    }
}

fn print_header() {
    #[cfg(feature = "clif-test-counters")]
    println!(
        "{:<22} {:>6} {:>6} {:>8} {:>8} {:>9} {:>7} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "case",
        "len",
        "iters",
        "lower_ms",
        "jit_ms",
        "run_us",
        "allocs",
        "cap_end",
        "req_bytes",
        "buf_live",
        "buf_super",
        "non_buf",
        "live_B/el"
    );
    #[cfg(not(feature = "clif-test-counters"))]
    {
        println!("note: enable --features clif-test-counters to record arena allocation counters");
        println!(
            "{:<22} {:>6} {:>6} {:>8} {:>8} {:>9} {:>12}",
            "case", "len", "iters", "lower_ms", "jit_ms", "run_us", "checksum"
        );
    }
}

fn print_row(result: &ProbeResult, cap_end: usize) {
    let lower_ms = result.lower_time.as_secs_f64() * 1000.0;
    let jit_ms = result.jit_time.as_secs_f64() * 1000.0;
    let run_us = result.run_time.as_secs_f64() * 1_000_000.0;
    #[cfg(feature = "clif-test-counters")]
    {
        let s = result.stats;
        let denom = (result.length as f64) * (result.iterations as f64);
        let live_per_el = if denom > 0.0 {
            s.buf_live_bytes() as f64 / denom
        } else {
            0.0
        };
        println!(
            "{:<22} {:>6} {:>6} {:>8.2} {:>8.2} {:>9.1} {:>7} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10.2}",
            result.label,
            result.length,
            result.iterations,
            lower_ms,
            jit_ms,
            run_us,
            s.allocations,
            cap_end,
            s.requested_bytes,
            s.buf_live_bytes(),
            s.buf_superseded_bytes,
            s.non_buf_requested_bytes(),
            live_per_el,
        );
    }
    #[cfg(not(feature = "clif-test-counters"))]
    {
        let _ = cap_end;
        println!(
            "{:<22} {:>6} {:>6} {:>8.2} {:>8.2} {:>9.1} {:>12}",
            result.label, result.length, result.iterations, lower_ms, jit_ms, run_us, result.value
        );
    }
}

#[test]
fn clif_byte_list_probe_checksum_by_length() {
    println!("\n=== CLIF Byte-List Packed (#241): Checksum by Length (iters=1) ===");
    print_header();

    for &len in BYTE_LENGTHS {
        let expected = expected_byte_checksum(len);
        let scalar = run_probe("byte_scalar", len, 1, &byte_scalar_source(len, 1));
        let list = run_probe("byte_list_tagged", len, 1, &byte_list_source(len, 1));
        let escape = run_probe("byte_list_escape", len, 1, &byte_escape_source(len, 1));

        for (result, cap) in [
            (&scalar, 0),
            (
                &list,
                #[cfg(feature = "clif-test-counters")]
                expected_list_capacity(len as usize),
                #[cfg(not(feature = "clif-test-counters"))]
                0,
            ),
            (
                &escape,
                #[cfg(feature = "clif-test-counters")]
                expected_list_capacity(len as usize),
                #[cfg(not(feature = "clif-test-counters"))]
                0,
            ),
        ] {
            assert_eq!(
                result.value, expected,
                "{} len={len}: expected checksum {expected}, got {}",
                result.label, result.value
            );
            print_row(result, cap);
        }

        #[cfg(feature = "clif-test-counters")]
        {
            assert_eq!(scalar.stats.allocations, 0, "byte_scalar must not allocate");
            let cap = expected_list_capacity(len as usize);
            // #241 packed fast path: 1 byte per capacity slot + 24-byte PackedByteList header.
            assert_eq!(
                list.stats.buf_live_bytes(),
                cap,
                "admitted local list<b8> len={len} must hold 1 byte/capacity slot after #241"
            );
            assert_eq!(
                list.stats.non_buf_requested_bytes(),
                24,
                "packed byte-list header must be 24 bytes"
            );
            // Escaping control stays on ordinary 16-byte tagged cell carrier.
            assert_eq!(
                escape.stats.buf_live_bytes(),
                cap * 16,
                "escaping list<b8> len={len} must remain on 16 bytes/capacity slot"
            );
            assert_eq!(
                escape.stats.non_buf_requested_bytes(),
                96,
                "escaping control allocates two 48-byte ordinary List headers"
            );
            if len == 0 {
                assert_eq!(list.stats.allocations, 1);
                assert_eq!(list.stats.buf_superseded_bytes, 0);
            }
        }
    }
}

#[test]
fn clif_byte_list_probe_repeated_and_borrowed_view() {
    println!(
        "\n=== CLIF Byte-List Packed (#241): Repeated 1,024-Byte Checksum & Borrowed View ==="
    );
    print_header();

    let expected_1024 = expected_byte_checksum(LIST_LEN);
    let borrowed_payload = "ABCDEFGHIJKLMNOP".repeat(4);
    let borrowed_expected_one: i64 = borrowed_payload.bytes().map(i64::from).sum();

    for &n in REPEAT_ITERATIONS {
        let scalar = run_probe("byte_scalar", LIST_LEN, n, &byte_scalar_source(LIST_LEN, n));
        let list = run_probe(
            "byte_list_tagged",
            LIST_LEN,
            n,
            &byte_list_source(LIST_LEN, n),
        );
        let escape = run_probe(
            "byte_list_escape",
            LIST_LEN,
            n,
            &byte_escape_source(LIST_LEN, n),
        );
        let borrowed = run_probe(
            "byte_borrowed_text",
            borrowed_payload.len() as i64,
            n,
            &byte_borrowed_text_source(n),
        );

        assert_eq!(scalar.value, expected_1024 * n);
        assert_eq!(list.value, expected_1024 * n);
        assert_eq!(escape.value, expected_1024 * n);
        assert_eq!(borrowed.value, borrowed_expected_one * n);

        #[cfg(feature = "clif-test-counters")]
        let cap_1024 = expected_list_capacity(LIST_LEN as usize);
        #[cfg(not(feature = "clif-test-counters"))]
        let cap_1024 = 0;

        print_row(&scalar, 0);
        print_row(&list, cap_1024);
        print_row(&escape, cap_1024);
        print_row(&borrowed, 0);

        #[cfg(feature = "clif-test-counters")]
        {
            assert_eq!(scalar.stats.allocations, 0);
            // Borrowed `s.bytes()` views (`ByteListCarrier::TEXT`) allocate zero
            // tagged list cells and zero ArenaBuf growth buffers.
            assert_eq!(
                borrowed.stats.allocations, 0,
                "s.bytes() view must not allocate"
            );
            assert_eq!(borrowed.stats.requested_bytes, 0);
            assert_eq!(borrowed.stats.buf_live_bytes(), 0);
            assert_eq!(list.stats.buf_live_bytes(), (n as usize) * cap_1024);
            assert_eq!(list.stats.non_buf_requested_bytes(), (n as usize) * 24);
            assert_eq!(escape.stats.buf_live_bytes(), (n as usize) * cap_1024 * 16);
            assert_eq!(
                escape.stats.non_buf_requested_bytes(),
                (n as usize) * 48 + 48
            );
        }
    }
}
