//! End-to-end host (CLIF JIT) tests, prefix budget/overflow checks, and target-refusal
//! checks for bounded dependent sums (`∑ t ∈ B { F(t) }`) (`#4426`).

use super::super::space::tests::{find_mir_function, lower_source_to_mir, try_lower_source_to_mir};
use radix_diagnostics::DiagnosticId;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirConstant, MirOperand, MirPlace,
    MirStatement, MirStatementKind, MirType, MirValueKind,
};
use radix_semantic::PassConfig;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_target::Target;
use radix_types::{DEPENDENT_SUM_PREFIX_BUDGET, DependentSumError, DependentSumPrefixTable, Type};

fn analyze_with_target(source: &str, target: Target) -> (radix_semantic::SemanticResult, radix_lexer::Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(target);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    (analysis, parsed.interner)
}

#[test]
fn dependent_sum_234_iterates_and_roundtrips_all_nine_members_on_clif() {
    let lowered = lower_source_to_mir(
        r#"
space Team {
    axis unsigned id ∈ exclusive 3
}

space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1 and slot ≽ 3
}

space AllAssignments = ∑ t ∈ Team { Roster(t) }

fn demo() {
    assert AllAssignments.length() ≡ 9

    mut list<unsigned> bases ← []
    mut list<unsigned> slots ← []
    mut list<signed> ords ← []
    mut signed idx ← 0

    for from AllAssignments let p {
        let point<Team> b ← p.base
        bases.append(b.id)
        slots.append(p.member.slot)
        ords.append(AllAssignments.ordinal(p))
        assert p.ordinal() ≡ idx

        let point<AllAssignments> q ← AllAssignments[idx]
        assert q.base.id ≡ b.id
        assert q.member.slot ≡ p.member.slot
        assert AllAssignments.ordinal(q) ≡ idx
        assert q.ordinal() ≡ idx

        idx ← idx + 1
    }

    assert idx ≡ 9
    assert bases.length() ≡ 9
    assert slots.length() ≡ 9
    assert ords.length() ≡ 9
    assert bases[0] ≡ 0 and bases[1] ≡ 0
    assert bases[2] ≡ 1 and bases[3] ≡ 1 and bases[4] ≡ 1
    assert bases[5] ≡ 2 and bases[6] ≡ 2 and bases[7] ≡ 2 and bases[8] ≡ 2
    assert slots[0] ≡ 0 and slots[1] ≡ 1
    assert slots[2] ≡ 0 and slots[3] ≡ 1 and slots[4] ≡ 2
    assert slots[5] ≡ 0 and slots[6] ≡ 1 and slots[7] ≡ 2 and slots[8] ≡ 3
    assert ords[0] ≡ 0 and ords[1] ≡ 1 and ords[2] ≡ 2 and ords[3] ≡ 3 and ords[4] ≡ 4
    assert ords[5] ≡ 5 and ords[6] ≡ 6 and ords[7] ≡ 7 and ords[8] ≡ 8

    # Repeated slot value 0 under distinct base tags remains three distinct members.
    let point<AllAssignments> r0 ← AllAssignments[0]
    let point<AllAssignments> r2 ← AllAssignments[2]
    let point<AllAssignments> r5 ← AllAssignments[5]
    assert r0.base.id ≡ 0 and r0.member.slot ≡ 0
    assert r2.base.id ≡ 1 and r2.member.slot ≡ 0
    assert r5.base.id ≡ 2 and r5.member.slot ≡ 0
    assert AllAssignments.ordinal(r0) ≡ 0
    assert AllAssignments.ordinal(r2) ≡ 2
    assert AllAssignments.ordinal(r5) ≡ 5
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}

#[test]
fn dependent_sum_internal_empty_fiber_204_filtered_domain_and_constant_fibers_execute_clif() {
    let lowered = lower_source_to_mir(
        r#"
space Team {
    axis unsigned id ∈ exclusive 3
}

space Empty {
    axis unsigned id ∈ exclusive 0
}

space Roster204(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1
}

space Sum204 = ∑ t ∈ Team { Roster204(t) }

space EmptyRoster(point<Empty> t) {
    axis unsigned slot ∈ exclusive 4
}

space EmptySum = ∑ t ∈ Empty { EmptyRoster(t) }

space HoleSlot {
    axis unsigned code ∈ [10, 20, 30]
    without code ≡ 20
}

space ConstSum = ∑ t ∈ Team { HoleSlot }

space ConstFamily(point<Team> t) {
    axis unsigned slot ∈ exclusive 2
}

space ConstFamSum = ∑ t ∈ Team { ConstFamily(t) }

space FilteredBase {
    axis unsigned id ∈ exclusive 4
    without id ≡ 1
}

space FilteredFiber(point<FilteredBase> t) {
    axis unsigned slot ∈ [10, 20, 30]
    without slot ≡ 20
    without t.id ≡ 2 and slot ≡ 30
}

space FilteredSum = ∑ t ∈ FilteredBase { FilteredFiber(t) }

fn demo() {
    # [2, 0, 4] internal empty fiber skips Team 1 cleanly.
    assert Sum204.length() ≡ 6
    mut list<unsigned> b204 ← []
    mut list<unsigned> s204 ← []
    mut signed i ← 0
    for from Sum204 let p {
        b204.append(p.base.id)
        s204.append(p.member.slot)
        assert Sum204.ordinal(p) ≡ i
        assert p.ordinal() ≡ i
        let point<Sum204> q ← Sum204[i]
        assert q.base.id ≡ p.base.id
        assert q.member.slot ≡ p.member.slot
        i ← i + 1
    }
    assert b204.length() ≡ 6 and s204.length() ≡ 6
    assert b204[0] ≡ 0 and b204[1] ≡ 0 and b204[2] ≡ 2 and b204[3] ≡ 2 and b204[4] ≡ 2 and b204[5] ≡ 2
    assert s204[0] ≡ 0 and s204[1] ≡ 1 and s204[2] ≡ 0 and s204[3] ≡ 1 and s204[4] ≡ 2 and s204[5] ≡ 3
    let point<Sum204> s2 ← Sum204[2]
    assert s2.base.id ≡ 2 and s2.member.slot ≡ 0

    # Empty base yields 0 members.
    assert EmptySum.length() ≡ 0
    mut signed empty_count ← 0
    for from EmptySum let p {
        empty_count ← empty_count + 1
    }
    assert empty_count ≡ 0

    # Constant space fiber with hole (3 * 2 = 6).
    assert ConstSum.length() ≡ 6
    mut list<unsigned> c_bases ← []
    mut list<unsigned> c_codes ← []
    mut signed ci ← 0
    for from ConstSum let p {
        c_bases.append(p.base.id)
        c_codes.append(p.member.code)
        assert ConstSum.ordinal(p) ≡ ci
        assert p.ordinal() ≡ ci
        ci ← ci + 1
    }
    assert c_bases.length() ≡ 6 and c_codes.length() ≡ 6
    assert c_bases[0] ≡ 0 and c_bases[1] ≡ 0 and c_bases[2] ≡ 1 and c_bases[3] ≡ 1 and c_bases[4] ≡ 2 and c_bases[5] ≡ 2
    assert c_codes[0] ≡ 10 and c_codes[1] ≡ 30 and c_codes[2] ≡ 10 and c_codes[3] ≡ 30 and c_codes[4] ≡ 10 and c_codes[5] ≡ 30

    # Constant family fiber (3 * 2 = 6).
    assert ConstFamSum.length() ≡ 6
    assert ConstFamSum[5].base.id ≡ 2
    assert ConstFamSum[5].member.slot ≡ 1
    assert ConstFamSum.ordinal(ConstFamSum[5]) ≡ 5

    # Filtered base {0, 2, 3} with filtered hole-y fiber:
    # 0 -> {10, 30}, 2 -> {10}, 3 -> {10, 30} => 5 members.
    assert FilteredSum.length() ≡ 5
    mut list<unsigned> fb ← []
    mut list<unsigned> fs ← []
    mut signed fi ← 0
    for from FilteredSum let p {
        fb.append(p.base.id)
        fs.append(p.member.slot)
        assert FilteredSum.ordinal(p) ≡ fi
        assert p.ordinal() ≡ fi
        let point<FilteredSum> q ← FilteredSum[fi]
        assert q.base.id ≡ p.base.id
        assert q.member.slot ≡ p.member.slot
        fi ← fi + 1
    }
    assert fb.length() ≡ 5 and fs.length() ≡ 5
    assert fb[0] ≡ 0 and fb[1] ≡ 0 and fb[2] ≡ 2 and fb[3] ≡ 3 and fb[4] ≡ 3
    assert fs[0] ≡ 10 and fs[1] ≡ 30 and fs[2] ≡ 10 and fs[3] ≡ 10 and fs[4] ≡ 30
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}

#[test]
fn dependent_sum_loop_supports_break_and_continue_on_clif() {
    let lowered = lower_source_to_mir(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1 and slot ≽ 3
}
space All = ∑ t ∈ Team { Roster(t) }

fn demo() {
    mut list<signed> kept ← []
    for from All let p {
        if p.base.id ≡ 1 and p.member.slot ≡ 1 {
            continue
        }
        if p.base.id ≡ 2 and p.member.slot ≡ 1 {
            break
        }
        kept.append(p.ordinal())
    }
    assert kept.length() ≡ 5
    assert kept[0] ≡ 0 and kept[1] ≡ 1 and kept[2] ≡ 2 and kept[3] ≡ 4 and kept[4] ≡ 5
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}

#[test]
fn dependent_sum_past_end_and_negative_lookup_trap_on_clif() {
    let source = r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster204(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1
}
space Empty { axis unsigned id ∈ exclusive 0 }
space EmptyRoster(point<Empty> t) { axis unsigned slot ∈ exclusive 4 }
space Sum204 = ∑ t ∈ Team { Roster204(t) }
space EmptySum = ∑ t ∈ Empty { EmptyRoster(t) }

fn past_end() → unsigned {
    let point<Sum204> p ← Sum204[6]
    return p.member.slot
}
fn negative() → unsigned {
    let point<Sum204> p ← Sum204[-1]
    return p.member.slot
}
fn empty_lookup() → unsigned {
    let point<EmptySum> p ← EmptySum[0]
    return p.member.slot
}
"#;
    let lowered = lower_source_to_mir(source);
    for fn_name in ["past_end", "negative", "empty_lookup"] {
        let f = find_mir_function(&lowered, fn_name);
        let err = crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, f.id)
            .expect_err(&format!("{fn_name} should trap"));
        assert!(!err.is_empty(), "{fn_name} returned empty abort message");
    }
}

#[test]
fn dependent_sum_invalid_base_member_pairing_traps_on_clif() {
    // Compile `Sum204.ordinal(p)` once, then build synthetic MIR callers forging:
    //   1) (Team[0], slot=2) — excluded from Team 0's fiber {0, 1}
    //   2) (Team[1], slot=0) — empty fiber Team 1
    //   3) (Team[9], slot=0) — out-of-range base tag
    let source = r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster204(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1
}
space Sum204 = ∑ t ∈ Team { Roster204(t) }

fn probe() → signed {
    let point<Sum204> p ← Sum204[0]
    return Sum204.ordinal(p)
}

fn check_ord(point<Sum204> p) → signed {
    return Sum204.ordinal(p)
}
"#;
    let lowered = lower_source_to_mir(source);

    let forge_and_run = |base_val: u64, slot_val: u64| -> Result<Vec<String>, String> {
        let mut program = lowered.validated.program().clone();
        let types = lowered.validated.validation().types.as_table();
        let check_ord_id = program
            .functions
            .iter()
            .find(|f| {
                f.name
                    .is_some_and(|n| lowered.interner.resolve(n) == "check_ord")
            })
            .expect("check_ord")
            .id;
        let target_fn = program
            .functions
            .iter_mut()
            .find(|f| {
                f.name
                    .is_some_and(|n| lowered.interner.resolve(n) == "probe")
            })
            .expect("probe function");
        let (local_id, sum_ty, sum_ref) = target_fn
            .locals
            .iter()
            .find_map(|l| match types.get(l.ty.semantic_id()) {
                Type::Point(sr) if types.is_dependent_sum_ref(sr) => Some((l.id, l.ty, sr.clone())),
                _ => None,
            })
            .expect("sum point local");
        let [base_ty_id, member_ty_id] = types
            .dependent_sum_point_fields(&sum_ref)
            .expect("sum point fields");

        let int_ty = MirType::semantic(types.primitive(radix_types::Primitive::Int));
        let base_coord_ty = match types.get(base_ty_id) {
            Type::Point(sr) => MirType::semantic(types.space_ref_axes(sr).expect("base axes")[0].1),
            _ => panic!("expected point base type"),
        };
        let member_coord_ty = match types.get(member_ty_id) {
            Type::Point(sr) => MirType::semantic(types.space_ref_axes(sr).expect("member axes")[0].1),
            _ => panic!("expected point member type"),
        };
        let b_coord_temp = radix_mir::MirTempId(8998);
        let m_coord_temp = radix_mir::MirTempId(8999);
        let b_temp = radix_mir::MirTempId(9000);
        let m_temp = radix_mir::MirTempId(9001);
        let s_temp = radix_mir::MirTempId(9002);
        let res_temp = radix_mir::MirTempId(9004);
        let span = target_fn.span;
        target_fn.temps = vec![
            radix_mir::MirTemp { id: b_coord_temp, ty: base_coord_ty, span },
            radix_mir::MirTemp { id: m_coord_temp, ty: member_coord_ty, span },
            radix_mir::MirTemp { id: b_temp, ty: MirType::semantic(base_ty_id), span },
            radix_mir::MirTemp { id: m_temp, ty: MirType::semantic(member_ty_id), span },
            radix_mir::MirTemp { id: s_temp, ty: sum_ty, span },
            radix_mir::MirTemp { id: res_temp, ty: int_ty, span },
        ];
        target_fn.blocks = vec![radix_mir::MirBlock {
            id: radix_mir::MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(b_coord_temp),
                        value: radix_mir::MirValue {
                            id: radix_mir::MirValueId(8996),
                            ty: base_coord_ty,
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(base_val))),
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(m_coord_temp),
                        value: radix_mir::MirValue {
                            id: radix_mir::MirValueId(8997),
                            ty: member_coord_ty,
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(slot_val))),
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(b_temp),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Point,
                            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(MirOperand::Temp(
                                b_coord_temp,
                            ))]),
                            ty: MirType::semantic(base_ty_id),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(m_temp),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Point,
                            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(MirOperand::Temp(
                                m_coord_temp,
                            ))]),
                            ty: MirType::semantic(member_ty_id),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(s_temp),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Point,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Temp(b_temp)),
                                MirAggregateItem::Operand(MirOperand::Temp(m_temp)),
                            ]),
                            ty: sum_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(local_id),
                        value: radix_mir::MirValue {
                            id: radix_mir::MirValueId(9003),
                            ty: sum_ty,
                            kind: MirValueKind::Operand(MirOperand::Temp(s_temp)),
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(res_temp)),
                        callee: radix_mir::MirCallee::Function(check_ord_id),
                        args: vec![MirOperand::Place(MirPlace::local(local_id))],
                    },
                    span,
                },
            ],
            terminator: radix_mir::MirTerminator {
                kind: radix_mir::MirTerminatorKind::Return(Some(MirOperand::Temp(res_temp))),
                span,
            },
            span,
        }];
        let probe_id = target_fn.id;
        let validated = radix_mir::ValidatedMir::new(program, lowered.validated.validation().clone())
            .expect("forged MIR validates cleanly");
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&validated, &lowered.interner, probe_id)
    };

    // `probe` returns the computed ordinal as the process exit status; invalid pairs trap (exit != ordinal, non-zero abort).
    let r00 = forge_and_run(0, 0);
    assert!(r00.is_ok(), "valid pair (0, 0) must return ordinal 0, got: {r00:?}");
    let r23 = forge_and_run(2, 3);
    assert_eq!(
        r23,
        Err("non-zero exit status: 5".to_owned()),
        "valid pair (2, 3) must return ordinal 5"
    );
    for (b, s, desc) in [
        (0, 2, "excluded slot (0, 2)"),
        (1, 0, "empty fiber (1, 0)"),
        (9, 0, "out-of-range base tag (9, 0)"),
    ] {
        let res = forge_and_run(b, s);
        let msg = res.expect_err(&format!("{desc} must trap"));
        assert!(
            !msg.starts_with("non-zero exit status:"),
            "{desc} must panic/trap rather than returning an ordinal, got: {msg}"
        );
    }
}

#[test]
fn dependent_sum_latin_locale_executes_clif() {
    let source = r#"
spatium Team { axis insignatus id ∈ ante 3 }
spatium Roster(punctum<Team> t) {
    axis insignatus slot ∈ ante 4
    sine t.id ≡ 0 et slot ≽ 2
    sine t.id ≡ 1 et slot ≽ 3
}
spatium AllAssignments = ∑ t ∈ Team { Roster(t) }
functio demo() {
    adfirma AllAssignments.longitudo() ≡ 9
    varia signatus idx ← 0
    itera ex AllAssignments sit p {
        adfirma AllAssignments.ordinalis(p) ≡ idx
        adfirma p.ordinalis() ≡ idx
        idx ← idx + 1
    }
    adfirma idx ≡ 9
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("la locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic failed: {:?}", analysis.diagnostics);
    let analysis_box = Box::leak(Box::new(analysis));
    let interner_box = Box::leak(Box::new(parsed.interner));
    let libraries = Box::leak(Box::new(radix_hir::LibraryRegistry::default()));
    let function_facts = Box::leak(Box::new(radix_semantic::FunctionFactTable::default()));
    let resolved_uses = Box::leak(Box::new(radix_semantic::ResolvedUseIndex::default()));
    let qualified_identities = Box::leak(Box::new(radix_semantic::QualifiedIdentityTable::default()));
    let provenance = Box::leak(Box::new(radix_semantic::capability::FunctionProvenanceTable::default()));
    let display_tokens = Box::leak(Box::new(radix_runtime_contract::display_tokens::DisplayTokens::latin()));
    let hir = analysis_box.hir.as_ref().expect("hir");
    let view = radix_semantic_facts::analyzed_application::AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis_box.types,
        shape_obligations: &analysis_box.shape_obligations,
        kernel_requirements: &analysis_box.kernel_requirements,
        kernel_eligibility: &analysis_box.kernel_eligibility,
        tensor_edge_policies: &analysis_box.tensor_edge_policies,
        resolver: &analysis_box.resolver,
        annotation_contracts: &analysis_box.annotation_contracts,
        libraries,
        function_facts,
        resolved_uses,
        qualified_identities,
        package_import_identities: None,
        provenance,
        radix_lanes: &analysis_box.radix_lanes,
        gpu_builtins: &analysis_box.gpu_builtins,
        cli_program: None,
        display_tokens,
        interner: interner_box,
    };
    let lowered =
        crate::lower::lower_analyzed_unit(view, crate::lower::MirLoweringOptions::default()).expect("MIR lowering");
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}

#[test]
fn dependent_sum_prefix_table_enforces_budget_overflow_and_invalid_pairing() {
    let p234 = DependentSumPrefixTable::from_fiber_counts_i64(&[2, 3, 4], DEPENDENT_SUM_PREFIX_BUDGET)
        .expect("234 prefix table");
    assert_eq!(p234.offsets(), &[0, 2, 5, 9]);
    assert_eq!(p234.total(), 9);
    for i in 0..9u128 {
        let (b, l) = p234.lookup(i).expect("lookup");
        assert_eq!(p234.inverse(b, l).expect("inverse"), i);
    }
    assert_eq!(p234.lookup(9), Err(DependentSumError::OutOfRange { ordinal: 9, total: 9 }));

    let p204 = DependentSumPrefixTable::from_fiber_counts_i64(&[2, 0, 4], DEPENDENT_SUM_PREFIX_BUDGET)
        .expect("204 prefix table");
    assert_eq!(p204.offsets(), &[0, 2, 2, 6]);
    assert_eq!(p204.total(), 6);
    assert_eq!(p204.lookup(2), Ok((2, 0)));
    assert_eq!(
        p204.inverse(1, 0),
        Err(DependentSumError::InvalidBaseMemberPairing { base_ordinal: 1, local_ordinal: 0, fiber_len: Some(0) })
    );
    assert_eq!(
        p204.inverse(0, 2),
        Err(DependentSumError::InvalidBaseMemberPairing { base_ordinal: 0, local_ordinal: 2, fiber_len: Some(2) })
    );

    // Prefix overflow in u128 and i64 host bounds.
    assert_eq!(
        DependentSumPrefixTable::from_fiber_counts(&[u128::MAX, 1], DEPENDENT_SUM_PREFIX_BUDGET),
        Err(DependentSumError::PrefixOverflow)
    );
    assert_eq!(
        DependentSumPrefixTable::from_fiber_counts_i64(&[i64::MAX as u128, 1], DEPENDENT_SUM_PREFIX_BUDGET),
        Err(DependentSumError::PrefixOverflow)
    );

    // Explicit prefix-storage budget enforcement.
    let too_many = vec![1u128; DEPENDENT_SUM_PREFIX_BUDGET + 1];
    assert_eq!(
        DependentSumPrefixTable::from_fiber_counts(&too_many, DEPENDENT_SUM_PREFIX_BUDGET),
        Err(DependentSumError::PrefixBudgetExceeded {
            fibers: DEPENDENT_SUM_PREFIX_BUDGET + 1,
            budget: DEPENDENT_SUM_PREFIX_BUDGET,
        })
    );
}

#[test]
fn dependent_sum_refuses_non_host_targets_products_and_rectangular_queries() {
    let sum_src = r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
}
space All = ∑ t ∈ Team { Roster(t) }
fn demo() {
    let point<All> p ← All[0]
    assert All.ordinal(p) ≡ 0
}
"#;
    for target in [Target::HirC, Target::HirRust, Target::HirGo] {
        let (analysis, _) = analyze_with_target(sum_src, target);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceBinderLiveUnsupported)),
            "expected E2061 for target {target:?}, got: {:?}",
            analysis.diagnostics
        );
    }

    // Non-host targets refuse live dependent products too.
    let prod_src = r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space Sched = ∏ t ∈ Team { Roster(t) }
fn bad() { let point<Sched> p ← Sched[0] }
"#;
    for target in [Target::HirC, Target::HirRust, Target::HirGo] {
        let (analysis, _) = analyze_with_target(prod_src, target);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceBinderLiveUnsupported)),
            "expected E2061 for product on target {target:?}, got: {:?}",
            analysis.diagnostics
        );
    }

    // Rectangular queries on dependent sums remain refused on host.
    for rect_src in [
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space All = ∑ t ∈ Team { Roster(t) }
fn bad() { let unsigned c ← All.capacity() }
"#,
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space All = ∑ t ∈ Team { Roster(t) }
fn bad() { let list<unsigned> s ← All.shape() }
"#,
    ] {
        let (analysis, _) = analyze_with_target(rect_src, Target::MirClif);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceBinderLiveUnsupported)),
            "expected E2061 for:\n{rect_src}\ngot: {:?}",
            analysis.diagnostics
        );
    }

    // Over-budget base domain fails closed at MIR lowering.
    let over_budget_src = r#"
space HugeBase { axis unsigned id ∈ exclusive 4097 }
space Slot { axis unsigned s ∈ exclusive 1 }
space HugeSum = ∑ t ∈ HugeBase { Slot }
fn bad() { let point<HugeSum> p ← HugeSum[0] }
"#;
    let mir_err = try_lower_source_to_mir(over_budget_src, crate::lower::MirLoweringOptions::default())
        .err()
        .expect("expected MIR refusal for over-budget prefix");
    assert!(
        mir_err
            .iter()
            .any(|e| e.message.contains("dependent sum prefix budget exceeded")),
        "expected prefix budget refusal, got: {mir_err:?}"
    );
}
