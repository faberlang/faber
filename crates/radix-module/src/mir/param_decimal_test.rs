//! End-to-end MIR interpreter execution and target-gate checks for parameterized
//! `decimal[W, S]` / `decimal[S]`, bare `decimal`, `<decimal D>`, and `Type::SymbolicDecimal` (#5613).

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

fn run_en(source: &str) -> Vec<String> {
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let mut host = BufferHost::default();
    match run_source(&session, "param_decimal.fab", source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(err) => panic!("expected MIR run to succeed, got: {err:?}"),
    }
}

fn run_la(source: &str) -> Vec<String> {
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale(),
    );
    let mut host = BufferHost::default();
    match run_source(&session, "param_decimal_la.fab", source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(err) => panic!("expected Latin MIR run to succeed, got: {err:?}"),
    }
}

#[test]
fn currency_widths_rounding_and_format_run_on_mir_interpreter() {
    let lines = run_en(
        r#"
main {
    let decimal[2] subtotal ← 19.99
    let decimal[2] tax_rate ← 0.08
    let decimal[2] tax ← subtotal * tax_rate
    let decimal[2] total ← subtotal + tax
    print tax
    print total
    print total ¶ ".2"

    let decimal[2] half_a ← 0.10
    let decimal[2] tie_even ← half_a * 0.25
    let decimal[2] tie_odd ← half_a * 0.35
    print tie_even
    print tie_odd

    let decimal[32, 2] small ← 1234.56
    let decimal[32, 2] small_sum ← small + 0.44
    print small_sum

    let decimal[8, 2] min_d8 ← -1.28
    let decimal[8, 2] max_d8 ← 1.27
    print min_d8
    print max_d8
}
"#,
    );
    assert_eq!(lines, vec!["1.6", "21.59", "21.59", "0.02", "0.04", "1235", "-1.28", "1.27"]);
}

#[test]
fn narrow_decimal_store_overflow_traps_on_mir_interpreter() {
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let mut host = BufferHost::default();
    let result = run_source(
        &session,
        "overflow.fab",
        r#"
main {
    let decimal[8, 2] a ← 1.00
    let decimal[8, 2] b ← 0.50
    let decimal[8, 2] overflow ← a + b
    print overflow
}
"#,
        &mut host,
    );
    assert!(
        matches!(result, Err(RunSourceError::Stepper(_))),
        "expected runner store trap on decimal[8, 2] overflow, got: {result:?}"
    );
}

#[test]
fn decimal_exact_width_bitcast_roundtrips_on_mir_interpreter() {
    let lines = run_en(
        r#"
main {
    let d64 d ← 1.5
    let b64 d_bits ← d ↦ b64
    let d64 d_back ← d_bits ↦ d64
    print d_bits ↦ i64
    print d_back

    let decimal[32, 2] m ← -1.25
    let b32 m_bits ← m ↦ b32
    let decimal[32, 2] m_back ← m_bits ↦ decimal[32, 2]
    print m_bits ↦ i32
    print m_back

    let decimal[8, 2] s ← -1.28
    let b8 s_bits ← s ↦ b8
    let decimal[8, 2] s_back ← s_bits ↦ decimal[8, 2]
    print s_bits ↦ u8
    print s_back
}
"#,
    );
    assert_eq!(lines, vec!["150000000", "1.5", "-125", "-1.25", "128", "-1.28"]);
}

#[test]
fn bare_decimal_generic_decimal_and_symbolic_size_run_on_mir_interpreter() {
    let lines = run_en(
        r#"
fn add_default(decimal a, decimal b) → decimal {
    return a + b
}

fn sum_pair<decimal D>(D a, D b) → D {
    return a + b
}

fn default_zero<decimal D = d64>() → D {
    return 0.0
}

fn rescale<size W, size S>(d64 x) → decimal[W, S] {
    return x ↦ decimal[W, S]
}

main {
    let decimal x ← 4.2
    let d64 y ← 0.1
    print add_default(x, y)

    let decimal[2] a ← sum_pair<decimal[2]>(10.05, 0.95)
    let decimal[32, 2] p ← 1.50
    let decimal[32, 2] q ← 2.25
    let decimal[32, 2] b ← sum_pair(p, q)
    let d64 c ← default_zero() + 3.5
    let decimal[2] d ← rescale<size 64, size 2>(1.599)
    print a
    print b
    print c
    print d
}
"#,
    );
    assert_eq!(lines, vec!["4.3", "11", "3.75", "3.5", "1.6"]);
}

#[test]
fn latin_decimalis_surface_runs_on_mir_interpreter() {
    let lines = run_la(
        r#"
functio duplex<decimalis D>(D x) → D {
    redde x + x
}

incipit {
    sit decimalis[2] pretium ← 12.50
    sit decimalis[32, 2] taxa ← 0.75
    sit decimalis communis ← 3.25
    scribe duplex(pretium)
    scribe duplex(taxa)
    scribe communis
}
"#,
    );
    assert_eq!(lines, vec!["25", "1.5", "3.25"]);
}
