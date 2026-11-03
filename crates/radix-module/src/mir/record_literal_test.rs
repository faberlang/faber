//! MIR lowering of the labelled record literal (`record<a: T, ...> { a = v, ... }`).
//!
//! The literal lowers to one `Record` aggregate with named operands in written
//! order, so the runner reads fields, prints, passes and returns it like any
//! other aggregate.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, dump_analyzed_unit, run_source};
use crate::program::analyze_prepared_program_name;

fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn run(source: &str) -> Vec<String> {
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let mut host = BufferHost::default();
    run_source(&session, "record-literal.fab", &english(source), &mut host)
        .unwrap_or_else(|error| panic!("the record program must run: {error:?}"));
    host.stdout_lines
}

#[test]
fn labelled_record_literal_reads_its_fields_on_the_runner() {
    let out = run(r"
main {
    let record<loss: f32, steps: int> r ← record<loss: f32, steps: int> { loss = 3.0, steps = 4 }
    print r.steps
    print r.loss
}
");
    assert_eq!(out, ["4", "3.0"]);
}

#[test]
fn labelled_record_literal_lowers_to_one_record_aggregate() {
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = analyze_prepared_program_name(
        &session,
        "record-literal-dump.fab",
        &english(
            "main {\n    let record<loss: f32, steps: int> r ← record<loss: f32, steps: int> { loss = 3.0, steps = 4 }\n    print r.steps\n}\n",
        ),
    )
    .expect("analyzes");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert_eq!(dump.matches("construct record").count(), 1, "{dump}");
}

#[test]
fn record_passes_to_and_returns_from_functions() {
    let out = run(r"
fn bump(record<loss: f32, steps: int> r) → record<loss: f32, steps: int> {
    return record<loss: f32, steps: int> { loss = r.loss, steps = r.steps + 1 }
}
fn steps_of(record<loss: f32, steps: int> r) → int {
    return r.steps
}
main {
    let record<loss: f32, steps: int> r ← record<loss: f32, steps: int> { loss = 1.5, steps = 4 }
    let record<loss: f32, steps: int> s ← bump(r)
    print steps_of(s)
    print s.loss
}
");
    assert_eq!(out, ["5", "1.5"]);
}

#[test]
fn nested_record_literal_runs() {
    let out = run(r"
main {
    let record<id: int, inner: record<a: int, b: int>> r ← record<id: int, inner: record<a: int, b: int>> { id = 1, inner = record<a: int, b: int> { a = 2, b = 3 } }
    print r.id
    print r.inner.b
}
");
    assert_eq!(out, ["1", "3"]);
}

#[test]
fn record_with_a_list_field_runs() {
    let out = run(r"
main {
    let record<name: string, xs: list<int>> r ← record<name: string, xs: list<int>> { name = 'a', xs = [1, 2, 3] }
    print r.xs[2]
    print r.name
}
");
    assert_eq!(out, ["3", "a"]);
}

#[test]
fn sized_tuple_and_record_literal_elements_take_member_types() {
    let out = run(r"
main {
    let tuple<u8, i16> t ← tuple<u8, i16> [7, 9]
    print t
    let record<g: u8, w: i16> r ← record<g: u8, w: i16> { g = 7, w = 9 }
    print r.g
    print r.w
}
");
    assert_eq!(out, ["tuple [7, 9]", "7", "9"]);
}

#[test]
fn whole_record_prints_in_written_order() {
    let out = run(r"
main {
    let record<loss: f32, steps: int> r ← record<loss: f32, steps: int> { loss = 3.0, steps = 4 }
    print r
}
");
    assert_eq!(out, ["{ loss = 3.0, steps = 4 }"]);
}

#[test]
fn whole_record_prints_reversed_fields_in_written_order() {
    let out = run(r"
main {
    let record<loss: f32, steps: int> r ← record<loss: f32, steps: int> { steps = 4, loss = 3.0 }
    print r
}
");
    assert_eq!(out, ["{ steps = 4, loss = 3.0 }"]);
}

#[test]
fn empty_record_prints_empty_braces_when_executed() {
    let out = run(r"
main {
    let record<*> r ← record<*> {}
    print r
}
");
    assert_eq!(out, ["{}"]);
}

#[test]
fn nested_record_prints_as_nested_construction_literals() {
    let out = run(r"
main {
    let record<id: int, inner: record<a: int, b: int>> r ← record<id: int, inner: record<a: int, b: int>> { id = 1, inner = record<a: int, b: int> { a = 2, b = 3 } }
    print r
}
");
    assert_eq!(out, ["{ id = 1, inner = { a = 2, b = 3 } }"]);
}

#[test]
fn bare_record_literal_lowers_and_prints_namelessly() {
    let out = run(r"
main {
    let _ p ← { g = 1.0, w = 2 }
    print p.w
    print p
}
");
    assert_eq!(out, ["2", "{ g = 1.0, w = 2 }"]);
}

#[test]
fn record_star_literal_lowers() {
    let out = run(r#"
main {
    let record<*> q ← record<*> { a = 1, b = "s" }
    print q.b
    print q
}
"#);
    assert_eq!(out, ["s", "{ a = 1, b = \"s\" }"]);
}

#[test]
fn destructuring_rest_is_a_record() {
    let out = run(r"
main {
    let record<loss: f32, steps: int> metrics ← record<loss: f32, steps: int> { loss = 3.0, steps = 4 }
    let {loss, rest leftover} ← metrics
    print leftover.steps
    print leftover
}
");
    assert_eq!(out, ["4", "{ steps = 4 }"]);
}
