//! `empty` at a dense tensor, vector, or matrix slot is the typed zero
//! (operator ruling 2026-10-08): the runner builds the shaped zero value and
//! MIR lowering sees the same program for both spellings.
//!
//! The run-side rows live in corpus/behavior/empty-dense/; what stays here is
//! the MIR-shape half the corpus cannot express.

use super::*;
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

fn program(declaration: &str, probes: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\nmain {{\n    {declaration}\n{probes}\n}}\n")
}

/// MIR text of the entry function with source positions and type-table
/// numbering removed (the typed zero interns extra types of its own), so two
/// spellings of one program compare by structure.
fn entry_mir(source: &str) -> String {
    let unit = analyze_source(&session(), "empty-dense.fab", source, AnalyzeRequest::default()).expect("analyzes");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("lowers");
    let entry = lowered
        .validated
        .program()
        .functions
        .last()
        .expect("entry function");
    let text = format!("{:?}", (&entry.params, &entry.locals, &entry.temps, &entry.blocks));
    strip_type_ids(&strip_spans(&text))
}

fn strip_type_ids(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find("TypeId(") {
        let digits = at + "TypeId(".len();
        out.push_str(&rest[..digits]);
        let tail = &rest[digits..];
        let close = tail.find(')').expect("type id closes");
        rest = &tail[close..];
    }
    out.push_str(rest);
    out
}

fn strip_spans(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find("Span {") {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let close = tail.find('}').expect("span closes");
        rest = &tail[close + 1..];
    }
    out.push_str(rest);
    out
}

#[test]
fn empty_and_typed_zero_lower_to_the_same_mir() {
    for (annotation, zero) in [
        ("tf32[2, 3]", "tf32[2, 3] {}"),
        ("tensor<f32, [2, 3]>", "tensor<f32, [2, 3]> {}"),
        ("vf32[4]", "vf32[4] {}"),
        ("mf32[2, 2]", "mf32[2, 2] {}"),
    ] {
        let empty = entry_mir(&program(&format!("let {annotation} x ← empty"), "    print x"));
        let typed = entry_mir(&program(&format!("let {annotation} x ← {zero}"), "    print x"));
        assert_eq!(empty, typed, "{annotation}");
    }
}
