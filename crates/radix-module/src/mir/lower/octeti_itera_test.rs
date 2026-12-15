//! Byte-value iteration over `octeti` (`lista<b8>`): the binding is a `b8`, the
//! number comes from an explicit `↦ u8`.
//!
//! The run-side rows (in-order decode, the empty list, `perge`/`rumpe`)
//! live in corpus/behavior/octeti-itera/; what stays here is the
//! analysis/lowering/validation shape the corpus cannot express.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};

fn session() -> Session {
    Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    )
}

#[test]
fn byte_iteration_validates_binding_and_runtime_bound() {
    let source = r"functio byte_list(lista<b8> input) → lista<u8> {
    varia lista<u8> out ← vacua
    itera ex input sit byte {
        out.appende(byte ↦ u8)
    }
    redde out
}";
    let unit = crate::driver::analyze_source(&session(), "byte-list.fab", source, AnalyzeRequest::default())
        .expect("D10.4/D19.4 admit bytes iteration with a u8 binding");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("byte iteration must lower through the existing byte index row");
    crate::mir::validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the byte carrier and binding types must pass MIR validation");
}

#[test]
fn byte_reference_iteration_keeps_existing_fail_closed_admission() {
    let source = r"functio indices(lista<b8> input) → vacuum {
    itera de input sit index {
        nota index
    }
}";
    let unit = crate::driver::analyze_source(&session(), "byte-indices.fab", source, AnalyzeRequest::default())
        .expect("the checker admits index iteration over a list of bytes");
    // prior work: `octeti` is `lista<b8>`, an ordinary list, so `itera de`
    // is the ordinary list index iteration. MIR no longer declines it (the
    // retired opaque carrier only offered value iteration).
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("index iteration over lista<b8> lowers like every list");
    crate::mir::validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the index iteration of a byte list must pass MIR validation");
}
