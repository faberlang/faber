use super::*;

/// One generated parse site, two runtime statuses and a success. Destructuring
/// the caught variant checks the actual alternate-exit ABI, not just metadata.
#[cfg(feature = "private-tests")]
#[test]
fn conversion_handler_delivers_status_variants_on_jit() {
    let source = r#"
import from "norma:console"

fn parse_byte(string input) → u8 {
    do {
        return input ↦ u8
    }
    catch err {
        match err {
            case ConversionFault.Failed let from, to {
                console.out ⇇ "Failed § §\n"(from, to)
            }
            case ConversionFault.OutOfRange let from, to {
                console.out ⇇ "OutOfRange § §\n"(from, to)
            }
            default { console.out ⇇ "unexpected\n" }
        }
        return 0
    }
}

main {
    console.out ⇇ "§\n"(parse_byte("private"))
    console.out ⇇ "§\n"(parse_byte("300"))
    console.out ⇇ "§\n"(parse_byte("42"))
}
"#;
    inspect_package(source, "en", |lowered| {
        let lines = run_case_clif_jit(source, "en");
        assert_eq!(
            lines,
            [
                "Failed textus numerus",
                "0",
                "OutOfRange textus numerus",
                "0",
                "42"
            ]
        );
    });
}

/// Exercise the checked-in recovery case through semantic analysis, MIR and the JIT.
#[cfg(feature = "private-tests")]
#[test]
fn instant_narrow_recovery_case_runs_on_jit() {
    let case = include_str!(
        "../../../../../corpus/behavior/instans-precision/epoch-narrow-int-recovery/main.fab"
    );
    let source = super::return_shape_test::corpus_body(case);
    inspect_package(source, "en", |lowered| {
        let lines = run_case_clif_jit(source, "en");
        assert_eq!(
            lines,
            [
                "42",
                "42",
                "127",
                "127",
                "instant to integer conversion out of range",
                "-1"
            ]
        );
    });
}

/// The declared union must not become the helper ABI. The same catch sees a
/// direct conversion, a propagated member and the explicit legacy text route.
#[cfg(feature = "private-tests")]
#[test]
fn conversion_handler_widens_only_on_error_edges_on_jit() {
    let source = r#"
import from "norma:console"

fn propagate(string input) → u8 ⇥ ConversionFault ∪ string {
    return input ↦ u8
}

fn legacy(string input) → u8 ⇥ string {
    return input ↦ u8
}

fn report(string input, signed route_id) → u8 {
    do {
        if route_id ≡ 1 { return legacy(input) }
        if route_id ≡ 2 { return propagate(input) }
        return input ↦ u8
    }
    catch err {
        match err {
            case string let message { console.out ⇇ "legacy: §\n"(message) }
            case ConversionFault let fault {
                match fault {
                    case ConversionFault.Failed let from, to { console.out ⇇ "failed § §\n"(from, to) }
                    case ConversionFault.OutOfRange let from, to { console.out ⇇ "range § §\n"(from, to) }
                    default { console.out ⇇ "unexpected\n" }
                }
            }
        }
        return 0
    }
}

main {
    console.out ⇇ "§\n"(report("bad", 0))
    console.out ⇇ "§\n"(report("bad", 1))
    console.out ⇇ "§\n"(report("300", 2))
    console.out ⇇ "§\n"(report("42", 2))
}
"#;
    inspect_package(source, "en", |lowered| {
        let metadata = lowered.validated.validation();
        let functions = &lowered.validated.program().functions;
        let propagate = functions
            .iter()
            .find(|f| {
                f.name
                    .is_some_and(|name| lowered.interner.resolve(name) == "propagate")
            })
            .unwrap();
        let member = propagate
            .blocks
            .iter()
            .find_map(|block| {
                let MirTerminatorKind::TryCall { error_place, .. } = &block.terminator.kind else {
                    return None;
                };
                let MirPlaceBase::Temp(temp) = error_place.base else {
                    return None;
                };
                propagate.temp_ty(temp)
            })
            .expect("conversion must call a member-typed helper");
        assert!(matches!(
            metadata.types.get(member.semantic_id()),
            Type::Enum(def) if metadata.conversion_faults.contains(def)
        ));
        let lines = run_case_clif_jit(source, "en");
        assert_eq!(
            lines,
            [
                "failed textus numerus",
                "0",
                "legacy: text to integer conversion failed",
                "0",
                "range textus numerus",
                "0",
                "42",
            ]
        );
    });
}

/// The analyzed inf-to-decimal row uses text-typed helper exits, including in mixed catches.
#[cfg(feature = "private-tests")]
#[test]
fn inf_decimal_conversion_uses_text_error_channel() {
    let source = include_str!(
        "../../../../../corpus/behavior/inf/decimal-conversion-mixed-error-channel/main.fab"
    );
    inspect_package(
        super::return_shape_test::corpus_body(source),
        "en",
        |lowered| {
            let metadata = lowered.validated.validation();
            let program = lowered.validated.program();
            let mixed = program
                .functions
                .iter()
                .find(|f| {
                    f.name
                        .is_some_and(|n| lowered.interner.resolve(n) == "convert")
                })
                .unwrap();
            let conversion_error = mixed.blocks.iter().find_map(|block| {
                let MirTerminatorKind::TryCall { callee: MirCallee::Function(id), error_place, .. } = &block.terminator.kind else { return None; };
                let helper = program.functions.iter().find(|f| f.id == *id)?;
                let converts_inf = helper.blocks.iter().flat_map(|b| &b.statements).any(|statement| {
                    matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                        if matches!(&call.intrinsic, MirIntrinsic::Convert(c)
                            if matches!(metadata.types.get(c.source_ty.semantic_id()), Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf))))
                });
                if !converts_inf { return None; }
                let MirPlaceBase::Temp(temp) = error_place.base else { return None; };
                mixed.temp_ty(temp)
            }).expect("conversion helper must have a recoverable edge");
            assert!(
                matches!(
                    metadata.types.get(conversion_error.semantic_id()),
                    Type::Primitive(Primitive::String)
                ),
                "mixed catch must route a text error: {conversion_error:?}"
            );
        },
    );
}

/// Exercise both catch paths, recovery and success through the analyzed CPU JIT pipeline.
#[cfg(feature = "private-tests")]
#[test]
fn inf_decimal_error_channel_on_jit() {
    let source = include_str!(
        "../../../../../corpus/behavior/inf/decimal-conversion-error-channel/main.fab"
    );
    inspect_package(
        super::return_shape_test::corpus_body(source),
        "en",
        |lowered| {
            let lines = run_case_clif_jit(super::return_shape_test::corpus_body(source), "en");
            assert_eq!(
                lines,
                [
                    "text to integer conversion out of range",
                    "text to integer conversion out of range",
                    "1.5",
                    "7.0", // The test host formats integral decimals with a fractional digit.
                ]
            );
        },
    );
}
