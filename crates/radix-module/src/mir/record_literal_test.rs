#![cfg(feature = "private-tests")]
//! MIR lowering of the labelled record literal (`record<a: T, ...> { a = v, ... }`).
//!
//! The literal lowers to one `Record` aggregate with named operands in written
//! order, so the runner reads fields, prints, passes and returns it like any
//! other aggregate.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::dump_analyzed_unit;
use crate::program::analyze_prepared_program_name;

fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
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
fn map_fields_source_once_and_rebuilt_record_mir() {
    let source = include_str!("../../../../corpus/behavior/map-fields/source-once/main.fab");
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = analyze_prepared_program_name(&session, "map-fields.fab", source).expect("analyzes");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    let transform = dump
        .split("function f1 ")
        .nth(1)
        .expect("transform function")
        .split("function f2 ")
        .next()
        .unwrap();
    assert_eq!(transform.matches(" = call def#").count(), 1, "{transform}");
    assert_eq!(transform.matches("| const signed 8").count(), 2, "{transform}");
    assert_eq!(transform.matches("construct record").count(), 1, "{transform}");
    assert!(transform.contains("_2, ") && transform.contains(": _4}"), "{transform}");
}

#[test]
fn map_fields_private_class_refuses_before_mir() {
    for case in ["private-class", "private-class-en"] {
        let path = format!(
            "{}/../../corpus/behavior/map-fields/{case}/main.fab",
            env!("CARGO_MANIFEST_DIR")
        );
        let source = std::fs::read_to_string(&path).expect("fixture");
        let session = Session::new(Config::default().with_target(Target::MirClif));
        let errors = crate::program::analyze_prepared_program_path(&session, std::path::Path::new(&path), &source)
            .err()
            .expect("private field is refused");
        let errors: Vec<_> = errors.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{case}: {errors:?}");
        assert_eq!(
            errors[0].diagnostic_id,
            Some(crate::diagnostics::DiagnosticId::MapClassFieldsUnreachable)
        );
    }
}
