//! Need: text methods on bounded cord receivers (`ascii<N>`,
//! `string<N>`) widen the receiver to `textus` at the lowering seam, the same
//! copy a `↦ textus` conversion performs. The checker already resolves these
//! intrinsics for cord receivers; MIR validation requires the unbounded text.
//!
//! ASCII-typed arguments of the text predicates, `split` and `replace` take the
//! same seam: bare `ascii` and `ascii<1>` widen implicitly to `textus` (the
//! checker's rule) and are retyped at lowering; `ascii<N>` with `N > 1` is
//! refused at check as `argument_type_mismatch`, never reaching MIR validation.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::mir::{BufferHost, RunSourceError, dump_analyzed_unit, run_source};

#[test]
fn bounded_ascii_predicate_arguments_lower_to_textus_mir() {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let unit = analyze_source(
        &session,
        "bounded-cord.fab",
        "incipit {\n    sit ascii<magnitudo 8> a ← 'abc'\n    sit ascii needle ← 'bc'\n    sit ascii<magnitudo 1> one ← 'a'\n    nota a.initium('a')\n    nota a.initium(one)\n    nota a.finis(needle)\n    nota a.finis(one)\n}\n",
        AnalyzeRequest::default(),
    )
    .expect("bounded ASCII predicate source checks");

    dump_analyzed_unit(unit.application_view()).expect("ASCII predicate operands lower and validate");
}

const ISSUE_BOUNDED_ASCII_REQUIRES_TEXT_CONVERSION: &str = "bounded_ascii_requires_explicit_text_conversion";

fn frontend_rejection(body: &str) -> Vec<crate::diagnostics::Diagnostic> {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let source = format!("incipit {{\n{body}\n}}\n");
    let mut host = BufferHost::default();
    let Err(RunSourceError::Frontend(diagnostics)) = run_source(&session, "bounded-cord.fab", &source, &mut host)
    else {
        panic!("{body}: must be refused at check");
    };
    diagnostics
}

#[test]
fn bounded_ascii_argument_over_one_is_refused_at_check() {
    for call in ["initium(p)", "finis(p)", "muta(p, p)", "divide(p)"] {
        let diagnostics = frontend_rejection(&format!(
            "sit ascii<magnitudo 16> a ← ' Hello '\nsit ascii<magnitudo 4> p ← 'll'\nnota a.{call}"
        ));
        assert!(
            diagnostics.iter().any(|diagnostic| {
                diagnostic.code == Some("SEM010")
                    && diagnostic.issue() == Some(ISSUE_BOUNDED_ASCII_REQUIRES_TEXT_CONVERSION)
            }),
            "{call}: {diagnostics:?}"
        );
    }
}
