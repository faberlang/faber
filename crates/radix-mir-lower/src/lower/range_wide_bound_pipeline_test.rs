#![cfg(feature = "private-tests")]
//! Wide range endpoints through the real compile pipeline: exact host arithmetic widens a
//! computed walk bound past the `int` carrier, so MIR must carry a checked narrowing store
//! and the CLIF backend must emit the walk instead of declining the wide value.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

/// Lower one Faber source through parse, semantic analysis, MIR lowering and validation,
/// hand the validated unit to `inspect`, then require CLIF object emission to accept it.
fn with_lowered_source<R>(source: &str, inspect: impl FnOnce(&ValidatedMir<'_>, &radix_lexer::Interner) -> R) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("wide range bound MIR failed: {errors:?}"));
    let inspected = inspect(&lowered.validated, &lowered.interner);
    let object = radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
        .unwrap_or_else(|error| panic!("CLIF emission declined: {error:?}"));
    assert!(!object.bytes.is_empty());
    inspected
}

/// Every runtime conversion of a wide signed integer into the narrow `int` carrier, as the
/// `(checked store, flavor)` pair MIR records for the endpoint store.
fn wide_int_narrowing_conversions(validated: &ValidatedMir<'_>) -> Vec<(bool, bool)> {
    let types = validated.validation().types.as_table();
    let mut found = Vec::new();
    for function in &validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                    continue;
                };
                let source = types.get(conversion.source_ty.semantic_id());
                let target = types.get(conversion.target_ty.semantic_id());
                if matches!(source, Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int())
                    && matches!(target, Type::Primitive(Primitive::Int))
                {
                    found.push((conversion.store.is_some(), conversion.recovery.is_some()));
                }
            }
        }
    }
    found
}

/// Strip `norma:console` imports and redirect `console.out ⇇` to a local sink so
/// corpus fixtures lower without a console stand-in while keeping all argument
/// expressions lowered and validated.
fn without_console(source: &str) -> String {
    let mut normalized = String::from("fn __sink(string msg) {}\n");
    for line in source.lines() {
        if line.contains("import from \"norma:console\"") {
            continue;
        }
        if let Some((indent, rest)) = line.split_once("console.out ⇇ ") {
            normalized.push_str(indent);
            normalized.push_str("__sink(");
            normalized.push_str(rest);
            normalized.push_str(")\n");
        } else {
            normalized.push_str(line);
            normalized.push('\n');
        }
    }
    normalized
}

/// `for exclusive limit - 1 { }` computes its bound as `signed[128]` exact arithmetic, so the
/// walk's `int` counter carrier receives a checked narrowing conversion rather than an i128
/// value. CLIF emission (the clif-jit backend) has to accept the walk; `text.split_n` carries
/// this shape and previously refused with `representation mismatch WideInt(SignedBits(128)) to
/// Int`.
#[test]
fn wide_range_bound_narrows_into_the_walk_carrier() {
    let source = r#"
fn walk(signed limit) → signed {
    mut signed out ← 0

    for exclusive limit - 1 {
        out ← out + 1
    }

    return out
}

main {
    let signed out ← walk(3)
}
"#;
    let conversions = with_lowered_source(source, |validated, _| wide_int_narrowing_conversions(validated));
    assert!(
        conversions
            .iter()
            .any(|(store, recovery)| !store && !recovery),
        "the walk bound must narrow through a checked conversion before the counter store: {conversions:?}"
    );
}

/// The checked narrowing is a trapping store, not a truncation: a bound whose exact value does
/// not fit the `int` carrier reaches CLIF as the same widening-and-narrowing walk and is emitted.
#[test]
fn wide_range_bound_beyond_the_carrier_still_emits_a_checked_walk() {
    let source = r#"
fn walk(signed limit) → signed {
    mut signed seen ← 0

    for exclusive limit + 1 {
        seen ← seen + 1
    }

    return seen
}

main {
    let signed out ← walk(9223372036854775807)
}
"#;
    let conversions = with_lowered_source(source, |validated, _| wide_int_narrowing_conversions(validated));
    assert!(
        conversions
            .iter()
            .any(|(store, recovery)| !store && !recovery),
        "an out-of-carrier bound must narrow through the checked conversion: {conversions:?}"
    );
}

/// A constant out-of-carrier endpoint must still be evaluated; a fitting
/// constant can stay on the indexed path.
#[test]
fn static_lockstep_checks_out_of_carrier_endpoint_before_walking() {
    for (case, literal, rhs_literal, must_evaluate) in [
        (
            include_str!("../../../../corpus/behavior/lockstep/range-static-wide-endpoint-traps/main.fab"),
            i64::MAX,
            1,
            true,
        ),
        (
            include_str!("../../../../corpus/behavior/lockstep/range-static-wide-explicit-endpoint/main.fab"),
            i64::MAX,
            1,
            true,
        ),
        (
            include_str!("../../../../corpus/behavior/lockstep/range-static-wide-endpoint-fits/main.fab"),
            i64::MAX - 1,
            1,
            false,
        ),
        (
            include_str!("../../../../corpus/behavior/lockstep/range-static-literal-endpoint-fits/main.fab"),
            i64::MAX,
            1,
            false,
        ),
    ] {
        let source = without_console(
            case.split_once("+++ faber\n")
                .unwrap()
                .1
                .split("\n+++ ")
                .next()
                .unwrap(),
        );
        with_lowered_source(&source, |validated, _| {
            let evaluated = validated
                .program()
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
                .any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                            rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                        }, .. }, .. } if *lhs == literal && *rhs == rhs_literal
                    )
                });
            assert_eq!(evaluated, must_evaluate, "endpoint expression evaluation");
        });
    }
}

/// A written stride takes the same checked narrowing: exact arithmetic widens the step past the
/// counter carrier before the walk settles its sign and stride.
#[test]
fn wide_range_stride_narrows_into_the_walk_carrier() {
    let source = r#"
fn walk(signed step) → signed {
    mut signed seen ← 0

    for ∞ step step {
        seen ← seen + 1

        if seen ≻ 2 then break
    }

    return seen
}

main {
    let signed out ← walk(3)
}
"#;
    let conversions = with_lowered_source(source, |validated, _| wide_int_narrowing_conversions(validated));
    assert!(
        !conversions.is_empty(),
        "a wide stride must narrow into the walk carrier: {conversions:?}"
    );
}

#[test]
fn wide_call_exit_emits_status_return() {
    let case = include_str!(
        "../../../../corpus/behavior/cli-args/an-exit-expression-calling-a-function-sets-the-status/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_source(source, |validated, _| {
        let entry = validated
            .program()
            .functions
            .iter()
            .find(|f| f.source.is_none() && f.name.is_none())
            .unwrap();
        assert_eq!(
            entry.return_ty.semantic_id(),
            validated
                .validation()
                .types
                .as_table()
                .primitive(Primitive::Int)
        );
        assert!(entry.blocks.iter().any(|block| matches!(
            block.terminator.kind,
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(256))))
        )));
        assert!(!wide_int_narrowing_conversions(validated).is_empty());
    });
}

#[test]
fn sized_exit_values_are_lowered() {
    for source in [
        "fn code() → u64 { return 255 }\nmain exit code() {}",
        "fn code() → i32 { return -1 }\nmain exit code() {}",
    ] {
        with_lowered_source(source, |validated, _| {
            let entry = validated
                .program()
                .functions
                .iter()
                .find(|f| f.source.is_none() && f.name.is_none())
                .unwrap();
            assert_eq!(
                entry.return_ty.semantic_id(),
                validated
                    .validation()
                    .types
                    .as_table()
                    .primitive(Primitive::Int)
            );
        });
    }
}

#[test]
fn norma_json_unicode_arithmetic_emits_clif() {
    let source = include_str!("../../../../native/norma/src/json/solve.fab");
    let start = source.find("fn append_scalar(").unwrap();
    let end = source.find("fn parse_number(").unwrap();
    let source = format!(
        "{}\nmain {{\n    mut list<u8> octets ← []\n    do {{\n        append_scalar(mut octets, 65)\n    }} catch err {{}}\n}}",
        &source[start..end]
    );
    with_lowered_source(&source, |_, _| ());
}

#[test]
fn wide_remainder_emits_clif() {
    for case in [
        include_str!("../../../../corpus/behavior/wide-remainder-result/main.fab"),
        include_str!("../../../../corpus/behavior/wide-remainder-zero/main.fab"),
        include_str!("../../../../corpus/behavior/wide-remainder-word-zero/main.fab"),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let source = without_console(
            source
                .split_once("\n+++ ")
                .map_or(source, |(source, _)| source),
        );
        with_lowered_source(&source, |_, _| ());
    }
}

/// A dynamic lockstep head evaluates its endpoints instead of taking them from constants, so its
/// start and end take the same checked narrowing as an ordinary walk. The first source runs
/// `limit - 1 ‥ limit + 1`, exercising both wide endpoint stores before CLIF emission.
#[test]
fn wide_dynamic_lockstep_bounds_narrow_into_the_walk_carrier() {
    let source = r#"
fn walk(signed limit) → signed {
    mut signed out ← 0

    for range limit - 1 ‥ limit + 1 with exclusive 10 let i with j {
        out ← out + i + j
    }

    return out
}

main {
    let signed out ← walk(10)
}
"#;
    let conversions = with_lowered_source(source, |validated, _| wide_int_narrowing_conversions(validated));
    let checked = conversions
        .iter()
        .filter(|(store, recovery)| !store && !recovery)
        .count();
    assert!(
        checked >= 2,
        "both dynamic lockstep endpoints must narrow through a checked conversion: {conversions:?}"
    );
}

/// A dynamic lockstep endpoint whose exact value does not fit the `int` carrier still reaches
/// CLIF as a checked widening-and-narrowing walk, so the trap happens at the endpoint store.
#[test]
fn wide_dynamic_lockstep_bound_beyond_the_carrier_still_emits_a_checked_walk() {
    let source = r#"
fn walk(signed limit) → signed {
    mut signed seen ← 0

    for exclusive limit + 1 with inclusive limit + 1 let i with j {
        seen ← seen + 1
    }

    return seen
}

main {
    let signed out ← walk(9223372036854775807)
}
"#;
    let conversions = with_lowered_source(source, |validated, _| wide_int_narrowing_conversions(validated));
    assert!(
        conversions
            .iter()
            .any(|(store, recovery)| !store && !recovery),
        "an out-of-carrier dynamic lockstep bound must narrow through the checked conversion: {conversions:?}"
    );
}

/// The counters one function's walks use: a local the walk advances with a plain
/// `counter + stride` sum, or one its admission branch tests against the bound. The
/// loop use identifies the counter, so a bound or step local of the same width does
/// not stand in for it.
fn walk_counters(function: &MirFunction) -> Vec<MirLocalId> {
    let mut counters = Vec::new();
    for block in &function.blocks {
        let advanced = block.statements.iter().find_map(|statement| {
            let MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Local(counter), projections },
                value: MirValue { kind: MirValueKind::Operand(MirOperand::Temp(sum)), .. },
                ..
            } = &statement.kind
            else {
                return None;
            };
            if !projections.is_empty() {
                return None;
            }
            block
                .statements
                .iter()
                .any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::Assign {
                            place: MirPlace { base: MirPlaceBase::Temp(reduced), projections: reduced_projections },
                            value: MirValue {
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace {
                                        base: MirPlaceBase::Local(lhs),
                                        projections: lhs_projections,
                                    }),
                                    ..
                                },
                                ..
                            },
                        } if reduced_projections.is_empty()
                            && reduced == sum
                            && lhs_projections.is_empty()
                            && lhs == counter
                    )
                })
                .then_some(*counter)
        });
        // An admission test compares the counter with the bound or brink. The
        // early-exit walk in `first` never advances, so its counter is only read here.
        let admission = match &block.terminator.kind {
            MirTerminatorKind::Branch { condition: MirOperand::Temp(condition), .. } => {
                block.statements.iter().find_map(|statement| {
                    let MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Temp(compared), .. },
                        value:
                            MirValue {
                                kind:
                                    MirValueKind::Binary {
                                        op: MirBinOp::Lt | MirBinOp::LtEq | MirBinOp::Gt | MirBinOp::GtEq,
                                        lhs:
                                            MirOperand::Place(MirPlace {
                                                base: MirPlaceBase::Local(counter),
                                                projections: lhs_projections,
                                            }),
                                        rhs:
                                            MirOperand::Place(MirPlace {
                                                base: MirPlaceBase::Local(_),
                                                projections: rhs_projections,
                                            }),
                                        ..
                                    },
                                ..
                            },
                    } = &statement.kind
                    else {
                        return None;
                    };
                    (compared == condition && lhs_projections.is_empty() && rhs_projections.is_empty())
                        .then_some(*counter)
                })
            }
            _ => None,
        };
        for counter in advanced.into_iter().chain(admission) {
            if !counters.contains(&counter) {
                counters.push(counter);
            }
        }
    }
    counters
}

/// The unsigned-wide implied-range case walks `u64` bounds (`for exclusive n`,
/// `for inclusive n`). Its counter, bound and step stay in the bound's width, so
/// MIR lowering, validation and CLIF emission all accept the walk instead of
/// declining the wide bound as a representation mismatch. Corpus case:
/// `corpus/behavior/implied-range/unsigned-wide`.
#[test]
fn unsigned_implied_walk_bounds_lower_and_emit_through_clif() {
    let case = include_str!("../../../../corpus/behavior/implied-range/unsigned-wide/main.fab");
    let source = case.split_once("+++ faber\n").unwrap().1;
    let source = without_console(
        source
            .split_once("\n+++ ")
            .map_or(source, |(source, _)| source),
    );
    // `with_lowered_source` requires validation and CLIF object emission to accept the body.
    let walks = with_lowered_source(&source, |validated, interner| {
        let capability = radix_mir_clif::capability::classify_with_interner(
            validated.program(),
            validated.validation().types.as_table(),
            interner,
        );
        assert!(
            matches!(capability, radix_types::vocabulary::Lowerability::Capable),
            "CLIF capability: {capability:?}"
        );
        let types = validated.validation().types.as_table();
        let carrier = |ty: MirType| {
            types
                .get(types.peel_access_marker(ty.semantic_id()).1)
                .clone()
        };
        // `collect` and `first` keep the bound's full width on the counter their loop
        // advances; `fill` never reads its counter, so it narrows to the `int` carrier.
        ["collect", "first", "fill"]
            .iter()
            .map(|&name| {
                let function = validated
                    .program()
                    .functions
                    .iter()
                    .find(|function| {
                        function.source.is_some() && function.name.is_some_and(|n| interner.resolve(n) == name)
                    })
                    .unwrap_or_else(|| panic!("the corpus case declares `{name}`"));
                let counters = walk_counters(function);
                let [counter] = counters[..] else {
                    panic!("`{name}` advances exactly one walk counter, got {counters:?}");
                };
                let local = function
                    .locals
                    .iter()
                    .find(|local| local.id == counter)
                    .expect("the walk counter is a function local");
                (name, counter, carrier(local.ty))
            })
            .collect::<Vec<_>>()
    });
    // The exact carrier each walk counter must live in: `collect` and `first` in the
    // bound's full `u64` width, `fill` narrowed to the bare `int` carrier.
    let expected_carrier = |name: &str| match name {
        "fill" => Type::Primitive(Primitive::Int),
        _ => Type::SizedNumeric(Primitive::Int, NumericWidth::U64),
    };
    for (name, counter, carrier) in walks {
        assert_eq!(
            carrier,
            expected_carrier(name),
            "`{name}` walk counter {counter:?} is not in its expected integer carrier"
        );
    }
}

#[test]
fn optional_value_conversions_emit_clif() {
    let source = r#"
main {
    let map<string, value> root ← {"text": "hello", "number": 7, "flag": true, "items": [{"inner": "yes"}]}
    let string text ← root.get("text") ↦ string
    let signed number ← root.get("number") ↦ signed
    let inf big ← root.get("number") ↦ inf
    let bool flag ← root.get("flag") ↦ bool
    let list<value> items ↤ root.get("items")
    let map<string, value> inner ↤ items.get(0)
    let string nested ← inner.get("inner") ↦ string
    let value ∪ none explicit ← root.get("items")
    let list<value> explicit_items ↤ explicit
    let value ∪ none explicit_text ← root.get("text")
    let string explicit_result ← explicit_text ↦ string
    let string fallback ← root.get("missing") ↦ string ⊥ "absent"
    let signed bad_kind ← root.get("text") ↦ signed ⊥ 99
}
"#;
    with_lowered_source(source, |validated, _| {
        let types = validated.validation().types.as_table();
        let mut targets = Vec::new();
        for function in &validated.program().functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                        && let MirIntrinsic::Convert(conversion) = &call.intrinsic
                        && types
                            .nullable_inner(conversion.source_ty.semantic_id())
                            .is_some_and(|inner| matches!(types.get(inner), Type::Primitive(Primitive::Value)))
                    {
                        targets.push(types.get(conversion.target_ty.semantic_id()).clone());
                    }
                }
            }
        }
        for primitive in [Primitive::String, Primitive::Int, Primitive::Bool] {
            assert!(targets.contains(&Type::Primitive(primitive)), "missing scalar: {targets:?}");
        }
        assert!(
            targets
                .iter()
                .any(|target| matches!(target, Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf))),
            "missing inf: {targets:?}"
        );
        assert!(
            targets
                .iter()
                .any(|target| matches!(target, Type::Array(_))),
            "missing list: {targets:?}"
        );
        assert!(
            targets.iter().any(|target| matches!(target, Type::Map(..))),
            "missing map: {targets:?}"
        );
    });
}

#[test]
fn captured_wide_stride_is_checked_before_narrowing() {
    let case = include_str!("../../../../corpus/behavior/lockstep/captured-wide-negative-step/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_source(source, |validated, interner| {
        let guarded =
            validated.program().functions.iter().any(|function| {
                function.blocks.iter().any(|block| {
                    let MirTerminatorKind::Branch { then_block, else_block, .. } = block.terminator.kind else {
                        return false;
                    };
                    let find = |id| function.blocks.iter().find(|block| block.id == id);
                    let Some(trap) = find(else_block) else { return false };
                    let Some(positive) = find(then_block) else { return false };
                    let is_trap = trap.statements.iter().any(|statement| matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::Panic)
                            && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(message))]
                                if interner.resolve(*message) == radix_runtime_contract::trap::text::RANGE_STEP)
                ));
                    let MirTerminatorKind::Goto(convert) = positive.terminator.kind else {
                        return false;
                    };
                    let converts = find(convert).is_some_and(|block| {
                        block.statements.iter().any(|statement| matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                ))
                    });
                    is_trap && converts
                })
            });
        assert!(guarded, "wide captured step must branch to RangeStep before conversion");
    });
}

#[test]
fn countdown_compares_wide_stride_before_narrowing() {
    let source = r#"
fn walk(signed n, signed[128] stride) → signed {
    mut signed total ← 0
    for reverse 0 … n step stride let i { total ← total + i }
    return total
}
main { let signed result ← walk(3, 9223372036854775808) }
"#;
    with_lowered_source(source, |validated, _| {
        let conversions = wide_int_narrowing_conversions(validated);
        assert!(
            !conversions.is_empty(),
            "the admitted stride must narrow only on the advance path"
        );
        let guarded = validated.program().functions.iter().any(|function| {
            function.blocks.iter().any(|block| {
                let MirTerminatorKind::Branch { else_block, .. } = block.terminator.kind else {
                    return false;
                };
                function
                    .blocks
                    .iter()
                    .find(|b| b.id == else_block)
                    .is_some_and(|advance| {
                        advance.statements.iter().any(|statement| matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                    ))
                    })
            })
        });
        assert!(guarded, "narrowing must be guarded by the remaining-distance comparison");
    });
}

/// Assert that an ascending walk retains its wide stride through `advance`,
/// compares `remaining = end - index` in the wide carrier with `expected_op`
/// (`Gt` for `…`, `GtEq` for `‥`), exits on the `then` branch without
/// narrowing, and narrows `index + stride` only inside the `else` branch.
fn assert_ascending_wide_advance_guarded(validated: &ValidatedMir<'_>, expected_op: MirBinOp, label: &str) {
    let types = validated.validation().types.as_table();
    let is_wide_int = |ty: MirType| {
        matches!(
            types.get(types.peel_access_marker(ty.semantic_id()).1),
            Type::SizedNumeric(Primitive::Int, w) if w.is_wide_int()
        )
    };
    let has_wide_local = validated
        .program()
        .functions
        .iter()
        .any(|function| function.locals.iter().any(|local| is_wide_int(local.ty)));
    assert!(has_wide_local, "ascending wide stride ({label}) must retain a wide local");

    let has_entry_clamp = validated.program().functions.iter().any(|function| {
        function.blocks.iter().any(|block| {
            let MirTerminatorKind::Branch { condition: MirOperand::Temp(cond), then_block, .. } = block.terminator.kind
            else {
                return false;
            };
            let is_clamp_cond = block.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                        value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::And, .. }, .. },
                    } if projections.is_empty() && temp == &cond
                )
            }) && block.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::Assign {
                        value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Lt, .. }, .. },
                        ..
                    }
                )
            });
            is_clamp_cond
                && function
                    .blocks
                    .iter()
                    .find(|b| b.id == then_block)
                    .is_some_and(|clamp| {
                        clamp.statements.iter().any(|s| {
                            matches!(
                                &s.kind,
                                MirStatementKind::Assign {
                                    value: MirValue {
                                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::MAX))),
                                        ..
                                    },
                                    ..
                                }
                            )
                        })
                    })
        })
    });
    assert!(
        !has_entry_clamp,
        "ascending wide stride ({label}) must not clamp the step to i64::MAX"
    );

    let guarded = validated.program().functions.iter().any(|function| {
        function.blocks.iter().any(|block| {
            let MirTerminatorKind::Branch { condition: MirOperand::Temp(cond), then_block, else_block } =
                block.terminator.kind
            else {
                return false;
            };
            let wide_remaining = block.statements.iter().find_map(|s| match &s.kind {
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                    value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Sub, .. }, ty, .. },
                } if projections.is_empty() && is_wide_int(*ty) => Some(*temp),
                _ => None,
            });
            let Some(remaining_temp) = wide_remaining else {
                return false;
            };
            let compares_step_to_remaining = block.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                        value: MirValue {
                            kind: MirValueKind::Binary {
                                op,
                                rhs: MirOperand::Temp(rhs),
                                ..
                            },
                            ..
                        },
                    } if projections.is_empty() && temp == &cond && *op == expected_op && *rhs == remaining_temp
                )
            });
            if !compares_step_to_remaining {
                return false;
            }
            let find = |id| function.blocks.iter().find(|b| b.id == id);
            let exit_skips_narrow = find(then_block).is_some_and(|exit| {
                !exit.statements.iter().any(|s| {
                    matches!(
                        &s.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                    )
                })
            });
            let advance_adds_wide_and_narrows = find(else_block).is_some_and(|advance| {
                let adds_wide = advance.statements.iter().any(|s| {
                    matches!(
                        &s.kind,
                        MirStatementKind::Assign {
                            value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, .. }, ty, .. },
                            ..
                        } if is_wide_int(*ty)
                    )
                });
                let narrows = advance.statements.iter().any(|s| {
                    matches!(
                        &s.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                    )
                });
                adds_wide && narrows
            });
            exit_skips_narrow && advance_adds_wide_and_narrows
        })
    });
    assert!(
        guarded,
        "ascending wide stride ({label}) must guard advance with wide remaining-distance {expected_op:?} before narrowing"
    );
}

#[test]
fn ascending_compares_wide_stride_before_narrowing() {
    for (range_op, expected_op) in [("…", MirBinOp::Gt), ("‥", MirBinOp::GtEq)] {
        let source = format!(
            r#"
fn walk(signed n, signed[128] stride) → signed {{
    mut signed total ← 0
    for range 0 {range_op} n step stride let i {{ total ← total + i }}
    return total
}}
main {{ let signed result ← walk(3, 9223372036854775808) }}
"#
        );
        with_lowered_source(&source, |validated, _| {
            assert_ascending_wide_advance_guarded(validated, expected_op, range_op);
        });
    }
}

#[test]
fn ascending_wide_stride_at_carrier_max_distance() {
    for (label, source) in [
        (
            "dynamic inclusive distance == carrier_max",
            r#"
fn walk(signed end, signed[128] stride) → signed {
    mut signed visits ← 0
    for range 0 … end step stride let i {
        visits ← visits + 1
    }
    return visits
}
main {
    let signed visits ← walk(9223372036854775807, 9223372036854775808)
}
"#,
        ),
        (
            "literal inclusive distance == carrier_max",
            r#"
fn walk(signed[128] stride) → signed {
    mut signed visits ← 0
    for range 0 … 9223372036854775807 step stride let i {
        visits ← visits + 1
    }
    return visits
}
main {
    let signed visits ← walk(9223372036854775808)
}
"#,
        ),
    ] {
        with_lowered_source(source, |validated, _| {
            assert_ascending_wide_advance_guarded(validated, MirBinOp::Gt, label);
        });
    }
}

#[test]
fn ascending_wide_stride_beyond_carrier_max_distance() {
    for (range_op, expected_op) in [("…", MirBinOp::Gt), ("‥", MirBinOp::GtEq)] {
        let source = format!(
            r#"
fn walk(signed start, signed end, signed[128] stride) → signed {{
    mut signed visits ← 0
    for range start {range_op} end step stride let i {{
        visits ← visits + 1
    }}
    return visits
}}
main {{
    let signed start ← -9223372036854775807 - 1
    let signed visits ← walk(start, 9223372036854775807, 18446744073709551616)
}}
"#
        );
        with_lowered_source(&source, |validated, _| {
            let label = format!("{range_op} distance > carrier_max");
            assert_ascending_wide_advance_guarded(validated, expected_op, &label);
        });
    }
}

#[test]
fn ascending_unsigned_wide_stride_beyond_carrier_max_distance() {
    for (range_op, expected_op) in [("…", MirBinOp::Gt), ("‥", MirBinOp::GtEq)] {
        let source = format!(
            r#"
fn walk(signed start, signed end, u128 stride) → signed {{
    mut signed visits ← 0
    for range start {range_op} end step stride let i {{
        visits ← visits + 1
    }}
    return visits
}}
main {{
    let signed start ← -9223372036854775807 - 1
    let signed visits ← walk(start, 9223372036854775807, 18446744073709551616)
}}
"#
        );
        with_lowered_source(&source, |validated, _| {
            let types = validated.validation().types.as_table();
            let is_wide_unsigned = |ty: MirType| {
                matches!(
                    types.get(types.peel_access_marker(ty.semantic_id()).1),
                    Type::SizedNumeric(Primitive::Int, w) if w.is_unsigned_int() && w.is_wide_int()
                )
            };
            let guarded = validated.program().functions.iter().any(|function| {
                function.blocks.iter().any(|block| {
                    let MirTerminatorKind::Branch { condition: MirOperand::Temp(cond), then_block, else_block } =
                        block.terminator.kind
                    else {
                        return false;
                    };
                    let wide_remaining = block.statements.iter().find_map(|s| match &s.kind {
                        MirStatementKind::Assign {
                            place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                            value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Sub, .. }, ty, .. },
                        } if projections.is_empty() && is_wide_unsigned(*ty) => Some(*temp),
                        _ => None,
                    });
                    let Some(remaining_temp) = wide_remaining else {
                        return false;
                    };
                    let compares = block.statements.iter().any(|s| {
                        matches!(
                            &s.kind,
                            MirStatementKind::Assign {
                                place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                                value: MirValue {
                                    kind: MirValueKind::Binary { op, rhs: MirOperand::Temp(rhs), .. },
                                    ..
                                },
                            } if projections.is_empty() && temp == &cond && *op == expected_op && *rhs == remaining_temp
                        )
                    });
                    let find = |id| function.blocks.iter().find(|b| b.id == id);
                    let exit_skips_narrow = find(then_block).is_some_and(|exit| {
                        !exit.statements.iter().any(|s| {
                            matches!(
                                &s.kind,
                                MirStatementKind::RuntimeCall { call, .. }
                                    if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                            )
                        })
                    });
                    let advances_biased = find(else_block).is_some_and(|advance| {
                        let adds_wide_unsigned = advance.statements.iter().any(|s| {
                            matches!(
                                &s.kind,
                                MirStatementKind::Assign {
                                    value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, .. }, ty, .. },
                                    ..
                                } if is_wide_unsigned(*ty)
                            )
                        });
                        let splits_sign = matches!(
                            advance.terminator.kind,
                            MirTerminatorKind::Branch { then_block: pos_bb, else_block: neg_bb, .. }
                                if find(pos_bb).is_some_and(|b| b.statements.iter().any(|s| matches!(
                                    &s.kind,
                                    MirStatementKind::RuntimeCall { call, .. }
                                        if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                                ))) && find(neg_bb).is_some_and(|b| b.statements.iter().any(|s| matches!(
                                    &s.kind,
                                    MirStatementKind::RuntimeCall { call, .. }
                                        if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                                )))
                        );
                        adds_wide_unsigned && splits_sign
                    });
                    compares && exit_skips_narrow && advances_biased
                })
            });
            assert!(
                guarded,
                "unsigned wide stride ({range_op}) must guard biased advance with {expected_op:?} before unbiasing"
            );
        });
    }
}
