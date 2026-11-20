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

