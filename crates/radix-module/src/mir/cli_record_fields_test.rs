//! Caller-supplied CLI record input survives lowering.
//!
//! `lower_analyzed_unit` rebuilds `cli_record_fields_by_type` from the analyzed
//! CLI descriptor, replacing any supplied value: that map is descriptor-derived
//! by contract, not caller-owned. The caller-owned input is
//! `cli_parsed_record_fields_by_type`, which takes precedence over the
//! descriptor defaults when adapter mode is off. This pins both halves: the
//! descriptor default reaches the record when nothing is parsed, and parsed
//! fields win for the same record type, so rebuilding the descriptor map
//! cannot discard caller-supplied CLI values.

use std::sync::Arc;

use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session};
use crate::mir::{
    LoweredMirUnit, MirAggregateFields, MirAggregateKind, MirConstant, MirLoweringOptions, MirOperand,
    MirRuntimeRecordField, MirRuntimeRecordValue, MirStatementKind, lower_analyzed_unit,
};
use crate::semantic::TypeId;
use handroll::FxHashMap;

const SOURCE: &str = r#"
@ cli "salve"
@ optio limit longum "limit" typus signatus vel 20
incipit argumenta args {
    nota args.limit
}
"#;

/// Type of the entry's runtime-provided `argumenta` record local.
fn entry_args_record_type(analysis: &AnalyzedModule) -> TypeId {
    let args_name = analysis
        .hir
        .entry_args_name
        .expect("cli entry declares an argumenta binding");
    let entry = analysis.hir.entry.as_ref().expect("cli entry block");
    entry
        .statements
        .iter()
        .find_map(|statement| {
            let crate::hir::HirStatementKind::Local(local) = &statement.kind else {
                return None;
            };
            (local.name == args_name && local.runtime_provided)
                .then_some(local.ty)
                .flatten()
        })
        .expect("the argumenta local carries the record type")
}

/// Value of the `limit` field in every lowered record construction.
fn record_limit_values(lowered: &LoweredMirUnit<'_>, limit: crate::lexer::Symbol) -> Vec<i64> {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| {
            function
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
        })
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Construct { aggregate, .. } if matches!(aggregate.kind, MirAggregateKind::Record) => {
                match &aggregate.fields {
                    MirAggregateFields::Named(fields) => {
                        fields
                            .iter()
                            .find(|field| field.name == limit)
                            .and_then(|field| match &field.value {
                                MirOperand::Constant(MirConstant::Int(value)) => Some(*value),
                                _ => None,
                            })
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .collect()
}

/// The `limit` field of the lowered record construction carries the descriptor
/// default `20` when nothing is parsed, and the parsed constant `99` when the
/// caller supplies parsed fields for the same record type.
#[test]
fn parsed_cli_record_fields_take_precedence_over_descriptor_defaults() {
    let session = Session::new(Config::default().with_latin_locale());
    let analysis =
        crate::driver::analyze_source(&session, "cli.fab", SOURCE, AnalyzeRequest::default()).expect("analyze source");
    assert!(analysis.cli_program.is_some(), "the fixture must analyze as a CLI program");
    let record_ty = entry_args_record_type(&analysis);
    let mut interner = analysis.interner.clone();
    let limit = interner.intern("limit");

    let descriptor_only = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("descriptor fields lower");
    assert_eq!(
        record_limit_values(&descriptor_only, limit),
        vec![20],
        "the descriptor default must reach the record construction when no fields are parsed"
    );

    let mut parsed = FxHashMap::default();
    parsed.insert(
        record_ty,
        vec![MirRuntimeRecordField {
            name: limit,
            value: MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Int(99))),
        }],
    );
    let options =
        MirLoweringOptions { cli_parsed_record_fields_by_type: Arc::new(parsed), ..MirLoweringOptions::default() };
    let parsed_fields =
        lower_analyzed_unit(analysis.application_view(), options).expect("parsed CLI fields must lower");
    assert_eq!(
        record_limit_values(&parsed_fields, limit),
        vec![99],
        "the caller-supplied parsed field must win over the descriptor default for the same record type"
    );
}
