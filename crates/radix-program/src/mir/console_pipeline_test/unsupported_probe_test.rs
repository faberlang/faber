use super::*;
#[test]
fn map_fields_source_once_corpus_lowers() {
    let case = include_str!("../../../../../corpus/behavior/map-fields/source-once/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        source,
        "en",
        false,
        true,
        |mir, interner| {
            let functions = &mir.program().functions;
            let source_fn = functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "source"))
                .unwrap();
            let transform = functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "transform"))
                .unwrap();
            let calls = transform
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .filter(|s| match &s.kind {
                    MirStatementKind::Call {
                        callee: MirCallee::Definition { source, .. },
                        ..
                    } => Some(*source) == source_fn.source,
                    MirStatementKind::Call {
                        callee: MirCallee::Function(id),
                        ..
                    } => *id == source_fn.id,
                    _ => false,
                })
                .count();
            assert_eq!(calls, 1, "the mapped source is evaluated once");
        },
    );
}

#[test]
fn map_fields_lockstep_conversion_and_name_lower_through_pipeline() {
    let case = include_str!("../../../../../corpus/behavior/map-fields/lockstep-name/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        source,
        "en",
        false,
        true,
        |mir, interner| {
            let f = mir
                .program()
                .functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "names"))
                .unwrap();
            let statements: Vec<_> = f.blocks.iter().flat_map(|b| &b.statements).collect();
            assert!(statements.iter().any(|s| matches!(&s.kind, MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Record)));
            for label in ["a", "b"] {
                assert!(statements.iter().any(|s| matches!(&s.kind, MirStatementKind::Assign { value: radix_mir::MirValue { kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(radix_mir::MirConstant::String(name))), .. }, .. } if interner.resolve(*name) == label)), "missing {label}");
            }
        },
    );
}

#[test]
fn map_fields_new_corpus_cases_lower_through_pipeline() {
    for case in [
        include_str!("../../../../../corpus/behavior/map/conversion/main.fab"),
        include_str!("../../../../../corpus/behavior/map-fields/default-pass-through/main.fab"),
        include_str!("../../../../../corpus/behavior/map-fields/carried-squared-norm/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
            source,
            "en",
            false,
            true,
            |_, _| {},
        );
    }
}

#[test]
fn map_fields_class_corpus_constructs_class_and_conversion_record() {
    for (case, locale) in [
        (
            include_str!("../../../../../corpus/behavior/map-fields/class-en/main.fab"),
            "en",
        ),
        (
            include_str!("../../../../../corpus/behavior/map-fields/class-la/main.fab"),
            "la",
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
            source,
            locale,
            false,
            true,
            |mir, interner| {
                for (name, is_record) in [
                    (if locale == "en" { "copy" } else { "copia" }, false),
                    (
                        if locale == "en" {
                            "convert"
                        } else {
                            "converte"
                        },
                        true,
                    ),
                ] {
                    let function = mir
                        .program()
                        .functions
                        .iter()
                        .find(|f| f.name.is_some_and(|n| interner.resolve(n) == name))
                        .unwrap();
                    assert!(function.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::Construct { aggregate, .. } if matches!(aggregate.kind, MirAggregateKind::Record) == is_record)), "{name}");
                }
            },
        );
    }
}

#[test]
fn recursive_generic_map_corpus_lowers() {
    let case = include_str!("../../../../../corpus/behavior/map-fields/recursive-sgd/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        source,
        "en",
        true,
        true,
        |_, _| {},
    );
}
