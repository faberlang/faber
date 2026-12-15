use super::*;
pub(super) fn corpus_body(case: &str) -> &str {
    case.split_once("+++ faber\n")
        .map(|(_, body)| body.split("\n+++ ").next().unwrap_or(body))
        .expect("behavior case has a Faber source section")
}
#[test]
fn returned_failable_carrier_runs_after_its_producer_returns() {
    let source = include_str!(
        "../../../../../corpus/behavior/typecheck/stored-failable-async-future-call-runtime/main.fab"
    );
    let output = run_case_clif_jit(corpus_body(source), "la");
    assert_eq!(
        output,
        [
            "arg",
            "before-await",
            "body",
            "ok:42",
            "arg",
            "body",
            "err:bad"
        ]
    );
}

#[test]
fn nested_failable_carrier_runs_at_callee_await() {
    let source = include_str!(
        "../../../../../corpus/behavior/async-await/nested-failable-promise-until-carrier/main.fab"
    );
    let output = run_case_clif_jit(corpus_body(source), "la");
    assert_eq!(
        output,
        [
            "arg", "consume", "body", "ok:42", "arg", "consume", "body", "err:bad"
        ]
    );
}
fn run_lowered_entry(source: &str) -> Vec<String> {
    run_case_clif_jit(source, "la")
}
fn faber_section(case: &str) -> &str {
    let body = case
        .split_once("+++ faber\n")
        .map(|(_, body)| body)
        .expect("behavior case has a Faber source section");
    body.split_once("\n+++ ").map_or(body, |(body, _)| body)
}

#[test]
fn fault_carrier_message_lowers_and_runs_on_the_interpreter() {
    let source = include_str!(
        "../../../../../corpus/behavior/fault-nuntius/nuntius-on-fault-carriers/main.fab"
    );
    assert_eq!(
        run_lowered_entry(faber_section(source)),
        [
            "list window out of bounds",
            "text window out of bounds",
            "text to integer conversion failed",
            "expected non-negative integer index",
            "plain text",
            "expected non-negative integer index",
        ]
    );
}

#[test]
fn fault_message_mixed_with_ordinary_fields() {
    let source = r#"
genus Epistula {
    varia textus nuntius
}

discretio Responsum {
    @ commune
    textus nuntius
    Prima,
    Altera
}

functio structa(IndexFault ∪ Epistula res) → textus {
    redde res.nuntius
}

functio enumera(IndexFault ∪ Responsum res) → textus {
    redde res.nuntius
}

incipit {
    varia IndexFault culpa ← finge IndexFault.NegativeIndex
    varia Responsum prima ← finge Responsum.Prima { nuntius = "enum message" }
    varia Responsum altera ← finge Responsum.Altera { nuntius = "other message" }
    nota structa(culpa)
    nota structa(Epistula { nuntius = "struct message" })
    nota enumera(culpa)
    nota enumera(prima)
    nota enumera(altera)
}

"#;
    inspect_package(source, "la", |lowered| {
        // Both mixed-union helpers lower `res.nuntius` to a validated Field("nuntius") projection
        // returning `textus`.
        let nuntius = lowered
            .interner
            .lookup("nuntius")
            .expect("nuntius interned");
        let has_nuntius_proj = |place: &MirPlace| {
            place
                .projections
                .iter()
                .any(|proj| matches!(proj, MirProjection::Field(sym) if *sym == nuntius))
        };
        let field_projection_count = lowered
            .validated
            .program()
            .functions
            .iter()
            .filter(|function| {
                function.blocks.iter().any(|block| {
                    block.statements.iter().any(|stmt| {
                        matches!(
                            &stmt.kind,
                            MirStatementKind::Assign {
                                value: MirValue {
                                    kind: MirValueKind::Operand(MirOperand::Place(place)),
                                    ..
                                },
                                ..
                            } if has_nuntius_proj(place)
                        )
                    }) || matches!(
                        &block.terminator.kind,
                        MirTerminatorKind::Return(Some(MirOperand::Place(place))) if has_nuntius_proj(place)
                    )
                })
            })
            .count();
        assert_eq!(
            field_projection_count, 2,
            "structa and enumera must both lower .nuntius field projections"
        );
    });

    // Verify direct runtime behavior on CLIF JIT for all three carrier families
    // (CLIF currently declines direct Field projection on mixed Fault ∪ Struct/Enum unions).
    let direct_source = r#"
genus Epistula {
    varia textus nuntius
}

discretio Responsum {
    @ commune
    textus nuntius
    Prima,
    Altera
}

incipit {
    varia IndexFault culpa ← finge IndexFault.NegativeIndex
    varia Epistula epistula ← Epistula { nuntius = "struct message" }
    varia Responsum prima ← finge Responsum.Prima { nuntius = "enum message" }
    varia Responsum altera ← finge Responsum.Altera { nuntius = "other message" }
    nota culpa.nuntius
    nota epistula.nuntius
    nota culpa.nuntius
    nota prima.nuntius
    nota altera.nuntius
}
"#;
    assert_eq!(
        run_lowered_entry(direct_source),
        [
            "expected non-negative integer index",
            "struct message",
            "expected non-negative integer index",
            "enum message",
            "other message",
        ]
    );
}
