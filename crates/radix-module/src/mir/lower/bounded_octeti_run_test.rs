//! Runner coverage for bounded `list<b8, size N>` carriers: the store-time capacity
//! check, `⊥` recovery, and the bridge back to unbounded `list<b8>`.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

fn run(body: &str) -> Result<Vec<String>, RunSourceError> {
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let source = format!("+++\nlocale = \"en\"\n+++\nmain {{\n{body}\n}}\n");
    let mut host = BufferHost::default();
    run_source(&session, "bounded.fab", &source, &mut host).map(|()| host.stdout_lines)
}

#[test]
fn bounded_octeti_store_over_the_bound_traps_with_the_rust_text() {
    let error = run("let list<b8> raw ← |61 62 63|\nlet list<b8, size 2> a ← raw ↦ list<b8, size 2>\nprint a.length()")
        .expect_err("overflow must fail");
    assert!(
        format!("{error:?}").contains("list<b8> to bounded list<b8> conversion failed"),
        "got: {error:?}"
    );
}

/// `W ↦ list<b8, size N> via Le|Be` writes the scalar's own bytes; `list<b8> ↦ W via
/// Le|Be` reads them back. The width equals the capacity, so this is a pure
/// bit round trip.
fn scalar_round_trip_body(ty: &str, width: usize, value: &str, hint: &str) -> String {
    format!(
        "let {ty} n ← {value}\nlet list<b8, size {width}> o ← n ↦ list<b8, size {width}> via {hint}\nlet list<b8> raw ← o ↦ list<b8>\nlet {ty} back ← raw ↦ {ty} via {hint}\nprint back"
    )
}

#[test]
fn scalar_to_bounded_octeti_u16_le_round_trips() {
    let lines = run(&scalar_round_trip_body("u16", 2, "258", "Le")).expect("runs");
    assert_eq!(lines, ["258"]);
}

#[test]
fn scalar_to_bounded_octeti_u16_be_round_trips() {
    let lines = run(&scalar_round_trip_body("u16", 2, "258", "Be")).expect("runs");
    assert_eq!(lines, ["258"]);
}

#[test]
fn scalar_to_bounded_octeti_all_widths_round_trip_le_and_be() {
    for (ty, width, value) in [
        ("i16", 2, "-2"),
        ("u16", 2, "65535"),
        ("i32", 4, "-123456"),
        ("u32", 4, "4000000000"),
        ("i64", 8, "-9000000000000000000"),
        ("u64", 8, "18000000000000000000"),
        ("f32", 4, "1.5"),
        ("f64", 8, "-0.25"),
    ] {
        for hint in ["Le", "Be"] {
            let lines = run(&scalar_round_trip_body(ty, width, value, hint))
                .unwrap_or_else(|error| panic!("{ty} via {hint} must run: {error:?}"));
            assert_eq!(lines, [value], "{ty} via {hint}");
        }
    }
}

/// `list<b8, size N> ↦ W via Le|Be` reads directly from the bounded carrier; no
/// widening to unbounded `list<b8>` first. The capacity equals the scalar width,
/// so this is a pure bit round trip.
fn direct_round_trip_body(ty: &str, width: usize, value: &str, hint: &str) -> String {
    format!(
        "let {ty} n ← {value}\nlet list<b8, size {width}> o ← n ↦ list<b8, size {width}> via {hint}\nlet {ty} back ← o ↦ {ty} via {hint}\nprint back"
    )
}

#[test]
fn bounded_octeti_endian_read_u16_le_round_trips() {
    let lines = run(&direct_round_trip_body("u16", 2, "258", "Le")).expect("runs");
    assert_eq!(lines, ["258"]);
}

#[test]
fn bounded_octeti_endian_read_u16_be_round_trips() {
    let lines = run(&direct_round_trip_body("u16", 2, "258", "Be")).expect("runs");
    assert_eq!(lines, ["258"]);
}

#[test]
fn bounded_octeti_endian_read_all_widths_round_trip_le_and_be() {
    for (ty, width, value) in [
        ("i16", 2, "-2"),
        ("u16", 2, "65535"),
        ("i32", 4, "-123456"),
        ("u32", 4, "4000000000"),
        ("i64", 8, "-9000000000000000000"),
        ("u64", 8, "18000000000000000000"),
        ("f32", 4, "1.5"),
        ("f64", 8, "-0.25"),
    ] {
        for hint in ["Le", "Be"] {
            let lines = run(&direct_round_trip_body(ty, width, value, hint))
                .unwrap_or_else(|error| panic!("{ty} via {hint} must run: {error:?}"));
            assert_eq!(lines, [value], "{ty} via {hint}");
        }
    }
}

/// `octeti<N>[lo‥hi]` is an `octeti` window (semantic access.rs), so the
/// window feeds the same `↦ T via Le|Be` conversion as an unbounded carrier.
fn window_round_trip_body(ty: &str, width: usize, value: &str, hint: &str) -> String {
    format!(
        "let {ty} n ← {value}\nlet list<b8, size {width}> o ← n ↦ list<b8, size {width}> via {hint}\nlet {ty} back ← o[0‥{width}] ↦ {ty} via {hint}\nprint back"
    )
}

#[test]
fn bounded_octeti_window_reads_back_through_le() {
    let lines = run(&window_round_trip_body("u16", 2, "258", "Le")).expect("runs");
    assert_eq!(lines, ["258"]);
}

#[test]
fn bounded_octeti_window_all_widths_round_trip() {
    for (ty, width, value) in [
        ("i16", 2, "-2"),
        ("u16", 2, "65535"),
        ("i32", 4, "-123456"),
        ("u32", 4, "4000000000"),
        ("i64", 8, "-9000000000000000000"),
        ("u64", 8, "18000000000000000000"),
        ("f32", 4, "1.5"),
        ("f64", 8, "-0.25"),
    ] {
        for hint in ["Le", "Be"] {
            let lines = run(&window_round_trip_body(ty, width, value, hint))
                .unwrap_or_else(|error| panic!("{ty} via {hint} must run: {error:?}"));
            assert_eq!(lines, [value], "{ty} via {hint}");
        }
    }
}

