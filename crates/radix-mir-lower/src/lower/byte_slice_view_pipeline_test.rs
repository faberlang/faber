#![cfg(feature = "private-tests")]
//! Checked byte-view conversions through the real compile pipeline: a corpus
//! `+++ faber` body must reach validated MIR with the view's reference type as
//! the conversion source, so the CLIF planner can pick the zero-copy helpers.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

/// The `+++ faber` section of a behavior case.
pub(super) fn case_body(source: &str) -> &str {
    source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section")
}

/// Conversion source types of a lowered program that are byte views, as the
/// `(reference type, static window)` pairs the CLIF planner reads.
fn lowered_view_sources(program: &MirProgram, types: &TypeTable) -> Vec<(TypeId, Option<u64>)> {
    let mut found = Vec::new();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                    continue;
                };
                let source = types.get(conversion.source_ty.semantic_id());
                let Type::Ref(radix_types::SemanticMutability::Immutable, inner) = source else {
                    continue;
                };
                let window = match types.get(*inner) {
                    Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity } => Some(capacity),
                    _ => None,
                };
                let literal = window.and_then(|capacity| match types.get_index(*capacity) {
                    radix_types::IndexExpr::Literal(size) => u64::try_from(*size).ok(),
                    _ => None,
                });
                found.push((conversion.source_ty.semantic_id(), literal));
            }
        }
    }
    found
}

/// Static windows of every read-only byte view a lowered function carries as a
/// local or temporary type.
fn lowered_view_windows(program: &MirProgram, types: &TypeTable) -> Vec<Option<u64>> {
    let mut found = Vec::new();
    for function in &program.functions {
        let ty_ids = function
            .locals
            .iter()
            .map(|local| local.ty.semantic_id())
            .chain(function.temps.iter().map(|temp| temp.ty.semantic_id()));
        for ty in ty_ids {
            let Type::Ref(radix_types::SemanticMutability::Immutable, inner) = types.get(ty) else {
                continue;
            };
            let capacity = match types.get(*inner) {
                Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity } => *capacity,
                _ => continue,
            };
            found.push(match types.get_index(capacity) {
                radix_types::IndexExpr::Literal(size) => u64::try_from(*size).ok(),
                _ => None,
            });
        }
    }
    found
}

/// Parse, analyze, lower and validate one case body, then hand the validated MIR
/// and the type table to `inspect`. Requires an analysis success and no lowering
/// errors, and requires the CLIF capability walk to find no gap.
pub(super) fn with_lowered_case<R>(
    source: &str,
    locale: &str,
    emit: bool,
    inspect: impl FnOnce(&MirProgram, &TypeTable) -> R,
) -> R {
    with_lowered_case_inner(source, locale, emit, false, inspect)
}

fn with_lowered_case_inner<R>(
    source: &str,
    locale: &str,
    emit: bool,
    run: bool,
    inspect: impl FnOnce(&MirProgram, &TypeTable) -> R,
) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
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
        .unwrap_or_else(|errors| panic!("byte-view conversion MIR failed: {errors:?}"));
    if emit {
        let object = radix_mir_clif::emit_object(&lowered.validated, &lowered.interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    }
    if run {
        use radix_mir_clif::abi;
        let overrides: &[(&str, *const u8)] = &[
            (abi::CALL_ENTER.name, test_boundary as *const u8),
            (abi::CALL_LEAVE.name, test_boundary as *const u8),
            (abi::SET_DISPLAY_TOKENS.name, test_tokens as *const u8),
            (abi::device::FRAME_LEAVE.name, test_frame_leave as *const u8),
            (abi::device::DEVICE_FINISH.name, test_boundary as *const u8),
            (abi::device::DEVICE_FLUSH.name, test_boundary as *const u8),
            (abi::LIST_NEW.name, test_list_new as *const u8),
            (abi::LIST_PUSH.name, test_list_push as *const u8),
            (abi::PRINT_I64.name, capture_i64 as *const u8),
            (abi::device::FRAME_ENTER.name, test_frame as *const u8),
            (abi::device::BYTE_LIST_TENSOR.name, test_byte_tensor as *const u8),
            (abi::device::TENSOR_GET.name, test_tensor_get as *const u8),
        ];
        let mut symbols: Vec<(&str, *const u8)> = abi::RUNTIME_SYMBOLS
            .iter()
            .filter(|symbol| !overrides.iter().any(|(name, _)| *name == symbol.name))
            .map(|symbol| (symbol.name, test_unused as *const u8))
            .collect();
        symbols.extend_from_slice(overrides);
        let jit =
            radix_mir_clif::emit_jit_with_device(&lowered.validated, &lowered.interner, &symbols, &Default::default())
                .expect("CLIF JIT emission");
        OUTPUT.with(|out| out.borrow_mut().clear());
        let status = unsafe { (jit.incipit())(std::ptr::null()) };
        assert_eq!(status, 0);
        OUTPUT.with(|out| assert_eq!(&*out.borrow(), &[67305985, 16909060]));
    }
    let (program, context) = lowered.validated.into_parts();
    inspect(&program, context.types.as_table())
}

/// The endian scalar accept lowers to validated MIR whose conversion source is
/// the unpeeled view reference with a literal window, and the CLIF capability
/// walk finds no gap for it.
#[test]
fn byte_slice_view_scalar_conversion_lowers_through_the_pipeline() {
    let case = include_str!("../../../../corpus/behavior/byte-slice-view/byte-slice-view-endian-scalar/main.fab");
    let (sources, capability) = with_lowered_case(case_body(case), "en", false, |program, types| {
        let sources = lowered_view_sources(program, types);
        let capability =
            radix_mir_clif::capability::classify_with_interner(program, types, &radix_lexer::Interner::new());
        (sources, capability)
    });
    assert!(
        sources.iter().any(|(_, window)| window.is_some()),
        "the case must lower a byte-view conversion with a static window: {sources:?}"
    );
    assert!(
        matches!(capability, radix_types::vocabulary::Lowerability::Capable),
        "CLIF capability: {capability:?}"
    );
}

/// The endian tensor accept lowers to validated MIR whose conversion source is
/// the unpeeled view reference. Its capability verdict needs a device route the
/// fixture cannot build, so tensor emission is proven by the CLIF lowering test.
#[test]
fn byte_slice_view_tensor_conversion_lowers_through_the_pipeline() {
    let case = include_str!("../../../../corpus/behavior/byte-slice-view/byte-slice-view-endian-tensor/main.fab");
    let sources = with_lowered_case(case_body(case), "en", false, lowered_view_sources);
    assert!(
        sources
            .iter()
            .filter(|(_, window)| window.is_some())
            .count()
            >= 2,
        "the tensor case must lower both endian byte-view conversions with a static window: {sources:?}"
    );
}

/// The forwarded-size accept binds its size call argument, lowers the generic
/// view to a monomorphized instance whose window is the literal size, and the
/// CLIF capability walk finds no gap for it.
#[test]
fn byte_slice_view_forwarded_size_conversion_lowers_through_the_pipeline() {
    let case = include_str!("../../../../corpus/behavior/byte-slice-view/byte-slice-view-forwarded-size/main.fab");
    let (windows, capability) = with_lowered_case(case_body(case), "en", true, |program, types| {
        let windows = lowered_view_windows(program, types);
        let capability =
            radix_mir_clif::capability::classify_with_interner(program, types, &radix_lexer::Interner::new());
        (windows, capability)
    });
    assert!(
        windows.contains(&Some(2)),
        "the forwarded size must instantiate to a literal window: {windows:?}"
    );
    assert!(
        matches!(capability, radix_types::vocabulary::Lowerability::Capable),
        "CLIF capability: {capability:?}"
    );
}

#[test]
fn byte_slice_view_multiple_forwarded_sizes_emit_through_the_pipeline() {
    let case = include_str!("../../../../corpus/behavior/byte-slice-view/byte-slice-view-forwarded-sizes/main.fab");
    let windows = with_lowered_case(case_body(case), "en", true, lowered_view_windows);
    assert!(windows.contains(&Some(1)) && windows.contains(&Some(2)), "{windows:?}");
}

#[test]
fn ordinary_byte_reference_conversion_lowers_through_the_pipeline() {
    let case =
        include_str!("../../../../corpus/behavior/byte-slice-view/byte-slice-view-ordinary-ref-conversion/main.fab");
    let (sources, endian, capability) = with_lowered_case(case_body(case), "en", true, |program, types| {
        let sources = lowered_view_sources(program, types);
        let endian = program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                            if conversion.params.len() == 1)
                )
            })
            .count();
        let capability =
            radix_mir_clif::capability::classify_with_interner(program, types, &radix_lexer::Interner::new());
        (sources, endian, capability)
    });
    assert_eq!(endian, 2, "the case converts twice through `via le`: ref and view");
    assert_eq!(sources.len(), 1, "only the checked slice carries a byte-view source");
    assert_eq!(sources[0].1, Some(4));
    assert!(
        matches!(capability, radix_types::vocabulary::Lowerability::Capable),
        "CLIF capability: {capability:?}"
    );
}

#[test]
fn real_complex_arithmetic_corpus_lowers_to_complex_calls() {
    let case = include_str!("../../../../corpus/behavior/complex/real-complex-arithmetic/main.fab");
    with_lowered_case(case_body(case), "en", false, |program, _| {
        let mut constructs = 0;
        let mut calls = 0;
        for function in &program.functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    match &statement.kind {
                        MirStatementKind::Construct { aggregate, .. }
                            if aggregate.kind == MirAggregateKind::Complex =>
                        {
                            constructs += 1
                        }
                        MirStatementKind::RuntimeCall { call, .. }
                            if matches!(call.intrinsic, MirIntrinsic::Complex(_)) =>
                        {
                            calls += 1
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(calls, 38);
        assert_eq!(constructs, 41);
    });
}

#[test]
fn text_find_cases_lower_to_three_operand_calls() {
    for (case, locale) in [
        (include_str!("../../../../corpus/behavior/text-find/english/main.fab"), "en"),
        (include_str!("../../../../corpus/behavior/text-find/latin/main.fab"), "la"),
    ] {
        with_lowered_case(case_body(case), locale, true, |program, types| {
            let calls: Vec<_> = program
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
                .filter_map(|s| match &s.kind {
                    MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::Find) =>
                    {
                        Some(call)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(calls.len(), 10, "{locale}");
            assert!(calls.iter().all(|call| call.args.len() == 3));
            assert!(
                calls
                    .iter()
                    .any(|call| matches!(call.args[2], MirOperand::Constant(MirConstant::Int(0))))
            );
            let capability =
                radix_mir_clif::capability::classify_with_interner(program, types, &radix_lexer::Interner::new());
            assert!(
                matches!(capability, radix_types::vocabulary::Lowerability::Capable),
                "{capability:?}"
            );
        });
    }
}

#[test]
fn list_bisect_cases_validate_and_emit_clif() {
    for case in [
        include_str!("../../../../corpus/behavior/list-bisect-default-en/main.fab"),
        include_str!("../../../../corpus/behavior/list-bisect-position-en/main.fab"),
        include_str!("../../../../corpus/behavior/list-bisect-float-order-en/main.fab"),
    ] {
        with_lowered_case(case_body(case), "en", true, |_, _| ());
    }
}

#[test]
fn window_host_array_coordinate_read_lowers_through_analysis() {
    let source = r#"
fn read(tensor<i32, [2, 3]> data, list<signed> coords) → i32 {
    return data[coords]
}
main {}
"#;
    with_lowered_case(source, "en", false, |program, _| {
        assert!(program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| {
            matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorGet)))
        }), "named coordinate list must lower to TensorGet");
    });
}

#[test]
fn window_host_range_and_slot_reads_lower_through_analysis() {
    let case = include_str!("../../../../corpus/behavior/read-region-hazards/slice-of-the-root/main.fab");
    with_lowered_case(case_body(case), "en", false, |program, _| {
        let mut slice = false;
        let mut get = false;
        for function in &program.functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind {
                        slice |= matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd));
                        get |= matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorGet));
                    }
                }
            }
        }
        assert!(slice, "range slot must lower to TensorSliceNd");
        assert!(get, "coordinate slot list must lower to TensorGet");
    });
}

#[test]
fn window_kernel_composed_range_and_slot_reads_lower_through_analysis() {
    let case =
        include_str!("../../../../corpus/behavior/kernel-launch/bracket-range-slice-reads-in-a-lane-body/main.fab");
    let kernel = case_body(case)
        .split_once("\nmain {")
        .expect("kernel case has main")
        .0;
    let source = format!("{kernel}\nmain {{}}\n");
    with_lowered_case(&source, "en", false, |program, _| {
        let dump = format!("{program:?}");
        assert!(
            dump.contains("ProvenIndex"),
            "composed kernel reads need proven index projections: {dump}"
        );
    });
}

#[test]
fn window_host_bare_range_lowers_through_analysis() {
    let case = include_str!("../../../../corpus/behavior/tensor-bracket/tensor-bracket-range-rank1-accepts-1/main.fab");
    let source = case.split_once("+++ faber\n").expect("Faber section").1;
    with_lowered_case(source, "la", false, |program, _| {
        assert!(program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| {
            matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd)))
        }), "bare range must lower to TensorSliceNd");
    });
}

#[test]
fn text_window_ranges_reach_clif_with_unit_stride() {
    for case in [
        include_str!("../../../../corpus/behavior/text-slice/text-slice-inverted-bounds-dies/main.fab"),
        include_str!("../../../../corpus/behavior/text-slice/text-slice-inclusive-inverted-bounds-dies/main.fab"),
        include_str!("../../../../corpus/behavior/text-slice/text-slice-empty-at-end-prints-empty-line/main.fab"),
        include_str!("../../../../corpus/behavior/text-range-trap/inclusive-max-end-dies/main.fab"),
        include_str!("../../../../corpus/behavior/text-range-trap/inclusive-negative-i32-end-dies/main.fab"),
    ] {
        with_lowered_case(case_body(case), "en", true, |program, _| {
            let windows = program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements)
                .filter(|statement| matches!(&statement.kind,
                    MirStatementKind::Construct { aggregate: MirAggregate {
                        kind: MirAggregateKind::Interval { .. },
                        fields: MirAggregateFields::Ordered(items), ..
                    }, .. } if matches!(items.as_slice(), [_, _, MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1)))])))
                .count();
            assert_eq!(windows, 1, "text bracket must defer bounds validation to the receiver");
        });
    }
}

#[test]
fn standalone_interval_keeps_monotonic_bounds_guard() {
    let case =
        include_str!("../../../../corpus/behavior/interval-edges/reversed-bounds-are-refused-at-run-time/main.fab");
    with_lowered_case(case_body(case), "en", true, |program, _| {
        let intervals = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter(|statement| {
                matches!(&statement.kind,
                MirStatementKind::Construct { aggregate: MirAggregate {
                    kind: MirAggregateKind::Interval { .. },
                    fields: MirAggregateFields::Ordered(items), ..
                }, .. } if items.len() == 2)
            })
            .count();
        assert_eq!(intervals, 1, "standalone interval retains the unstepped guard");
    });
}

#[test]
fn list_join_corpus_lowers_with_ascii_separator() {
    let case = include_str!("../../../../corpus/behavior/conglutina/join-typical-pieces/main.fab");
    with_lowered_case(case_body(case), "en", true, |program, _| {
        let count = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter(|s| {
                matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::Join))
            })
            .count();
        assert_eq!(count, 5);
    });
}

#[test]
fn optional_range_extremum_store_emits_clif() {
    for (case, expected) in [
        (
            include_str!("../../../../corpus/behavior/optional-range-extremum-store/main.fab"),
            2,
        ),
        (
            include_str!("../../../../corpus/behavior/optional-range-extremum-store-overflow/main.fab"),
            1,
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case(source, "en", true, |program, types| {
            let stores = program.functions.iter().flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
                .filter(|stmt| matches!(&stmt.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                            if conversion.store.is_some()
                                && matches!(types.get(conversion.source_ty.semantic_id()), Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::SignedBits(128)))
                                && matches!(types.get(conversion.target_ty.semantic_id()), Type::Primitive(Primitive::Int)))))
                .count();
            assert_eq!(stores, expected, "each selected payload must have one checked store");
        });
    }
}

#[test]
fn conditional_bounded_ref_place_sources_lower_without_duplicate() {
    let source = "main {\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> view ← true ✓ a ✗ b\n    print view[0]\n}\n";
    with_lowered_case(source, "en", false, |program, _| {
        let function = program
            .functions
            .iter()
            .find(|f| {
                f.blocks
                    .iter()
                    .any(|b| matches!(b.terminator.kind, MirTerminatorKind::Branch { .. }))
            })
            .expect("conditional branch survives lowering");
        let calls: Vec<_> = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|stmt| {
                if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
                    Some(&call.intrinsic)
                } else {
                    None
                }
            })
            .collect();
        assert!(
            !calls
                .iter()
                .any(|call| matches!(call, MirIntrinsic::Duplicate)),
            "conditional ref must not duplicate: {calls:?}"
        );
        let (then_id, else_id) = function
            .blocks
            .iter()
            .find_map(|block| match block.terminator.kind {
                MirTerminatorKind::Branch { then_block, else_block, .. } => Some((then_block, else_block)),
                _ => None,
            })
            .unwrap();
        let source_dest = |id| {
            let block = function.blocks.iter().find(|block| block.id == id).unwrap();
            block
                .statements
                .iter()
                .find_map(|stmt| match &stmt.kind {
                    MirStatementKind::Assign { place, value } => match &value.kind {
                        radix_mir::MirValueKind::Operand(radix_mir::MirOperand::Place(source)) => {
                            Some((place.base.clone(), source.base.clone()))
                        }
                        _ => None,
                    },
                    _ => None,
                })
                .expect("branch assigns a source place to the view")
        };
        let (then_dest, then_source) = source_dest(then_id);
        let (else_dest, else_source) = source_dest(else_id);
        assert_eq!(then_dest, else_dest, "both alternatives must bind the same view");
        assert_ne!(then_source, else_source, "both source places must be retained");
    });
}

#[test]
fn scoped_bounded_ref_repoint_lowers_from_the_inner_place() {
    let source = "main {
    let list<signed, size 4> a ← [1]
    ref list<signed, size 4> view ← a
    if true {
        let list<signed, size 4> inner ← [2]
        view ← inner
        print view[0]
    }
}
";
    with_lowered_case(source, "en", true, |program, _| {
        let repoint_at = source.find("view ← inner").unwrap();
        let inner_at = source.find("inner\n        print").unwrap();
        let statements = || {
            program
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
        };
        assert!(
            statements().any(|stmt| {
                (repoint_at..=inner_at).contains(&(stmt.span.start as usize))
                    && matches!(&stmt.kind, MirStatementKind::Assign { place, value }
                    if matches!(&value.kind, radix_mir::MirValueKind::Operand(MirOperand::Place(inner))
                        if place.base != inner.base))
            }),
            "the re-point must use the inner place directly"
        );
        assert!(!statements().any(|stmt| matches!(&stmt.kind,
            MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Duplicate)));
    });
}

#[test]
fn annotated_range_endpoint_arithmetic_lowers_through_pipeline() {
    let case = include_str!("../../../../corpus/reference/type/intervallum/range-inclusion.fab");
    with_lowered_case(case_body(case), "en", true, |_, _| {});
    for case in [
        include_str!("../../../../corpus/behavior/store-policy/range-endpoint-underflow/main.fab"),
        include_str!("../../../../corpus/behavior/store-policy/range-endpoint-overflow/main.fab"),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        with_lowered_case(source, "en", true, |_, _| {});
    }
}

#[test]
fn optional_f32_return_tag_lowers_through_pipeline() {
    let case = include_str!("../../../../corpus/behavior/store-policy/optional-f32-return-tag/main.fab");
    with_lowered_case(case_body(case), "en", true, |_, _| {});
}

#[test]
fn optional_f32_range_payload_pipeline() {
    let case = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/optional-f32-payload.fab");
    let source = case_body(case);
    let literal_start = source.find("return 16777217.0").unwrap() + "return ".len();
    with_lowered_case(source, "en", true, |program, types| {
        assert!(program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|stmt| {
            matches!(&stmt.kind, MirStatementKind::Assign { value, .. }
                if value.span.start as usize == literal_start
                    && matches!(value.kind, MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(_))))
                    && matches!(types.get(value.ty.semantic_id()), Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)))
        }), "optional return literal must first be materialized as f32");
    });
}

#[test]
fn optional_copy_argument_snapshot_precedes_later_effect() {
    let case =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/optional-copy-argument-snapshot.fab");
    // This single-module fixture has no Norma provider. Evaluate the same
    // arguments in order and leave stdout verification to the corpus runner.
    let source = case_body(case)
        .replace("import from \"norma:console\"\n", "")
        .replace("console.out ⇇ ", "let string ? ← ");
    let copy_at = source.find("copy original").unwrap();
    let bump_at = source.find("bump(mut original)").unwrap();
    with_lowered_case(&source, "en", true, |program, _| {
        let ordered = program.functions.iter().flat_map(|f| &f.blocks).any(|block| {
            let snapshot = block.statements.iter().position(|stmt| {
                matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Duplicate)
                    && stmt.span.start as usize == copy_at
            });
            let bump = block.statements.iter().position(|stmt| {
                matches!(&stmt.kind, MirStatementKind::Call { .. }) && stmt.span.start as usize == bump_at
            });
            matches!((snapshot, bump), (Some(a), Some(b)) if a < b)
        });
        assert!(ordered, "copy must be evaluated before the later mutating call");
        let view_at = source.find("view(original, bump").unwrap();
        assert!(
            program
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
                .any(|stmt| {
                    stmt.span.start as usize == view_at
                        && matches!(&stmt.kind, MirStatementKind::Call { args, .. }
                    if matches!(args.first(), Some(MirOperand::Place(_))))
                }),
            "an unmarked argument must retain its ordinary alias"
        );
        let guarded_copy = source.find("missing?read(copy original)").unwrap() + "missing?read(".len();
        assert!(program.functions.iter().any(|f| {
            f.blocks.iter().any(|block| {
                let contains_copy = block.statements.iter().any(|stmt| {
                    stmt.span.start as usize == guarded_copy
                        && matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Duplicate)
                });
                contains_copy && f.blocks.iter().any(|predecessor| {
                    matches!(predecessor.terminator.kind, MirTerminatorKind::Branch { then_block, else_block, .. }
                        if then_block == block.id || else_block == block.id)
                })
            })
        }), "an absent optional receiver must skip copying its argument");
    });
}

#[test]
fn receiver_derived_bounded_ref_call_lowers_without_duplicate() {
    let case = include_str!("../../../../corpus/behavior/ref-bounded-view-receiver-en/main.fab");
    with_lowered_case(case_body(case), "en", true, |program, _| {
        let calls: Vec<_> = program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|stmt| match &stmt.kind {
                MirStatementKind::RuntimeCall { call, .. } => Some(&call.intrinsic),
                _ => None,
            })
            .collect();
        assert!(
            !calls
                .iter()
                .any(|call| matches!(call, MirIntrinsic::Duplicate)),
            "receiver-derived views must not duplicate the bounded buffer: {calls:?}"
        );
        assert!(
            program
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Branch { .. })),
            "the receiver/parameter alternatives must both be lowered"
        );
    });
}

#[test]
fn interface_bounded_ref_call_lowers_without_duplicate() {
    let case = include_str!("../../../../corpus/behavior/ref-bounded-view-interface-en/main.fab");
    with_lowered_case(case_body(case), "en", true, |program, _| {
        assert!(program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).all(|stmt| {
            !matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Duplicate))
        }));
    });
}

#[test]
fn conditional_bounded_ref_calls_lower_without_duplicate() {
    let case = include_str!("../../../../corpus/behavior/ref-bounded-view-conditional-calls-en/main.fab");
    with_lowered_case(case_body(case), "en", true, |program, _| {
        assert!(program.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).all(|stmt| {
            !matches!(&stmt.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Duplicate))
        }));
    });
}

#[test]
fn bounded_byte_ref_binding_and_call_forward_the_same_handle() {
    for (case, locale) in [
        (
            include_str!("../../../../corpus/behavior/ref-bounded-view-bytes-en/main.fab"),
            "en",
        ),
        (
            include_str!("../../../../corpus/behavior/ref-bounded-view-bytes-la/main.fab"),
            "la",
        ),
    ] {
        assert_bounded_ref_forwards_handle(case_body(case), locale, |ty| matches!(ty, Type::BoundedBytes { .. }));
    }
}

#[test]
fn element_generic_bounded_byte_ref_forwards_the_same_handle() {
    let case = include_str!("../../../../corpus/behavior/ref-bounded-view-bytes-en/main.fab");
    let source = case_body(case)
        .replace(
            "fn lend(ref list<b8, [4]> bytes) → ref list<b8, [4]>",
            "fn lend<T>(ref list<T, [4]> bytes) → ref list<T, [4]>",
        )
        .replace("lend(view)", "lend<b8>(view)");
    assert_bounded_ref_forwards_handle(&source, "en", |ty| matches!(ty, Type::BoundedBytes { .. }));
}

#[test]
fn nonbyte_bounded_ref_binding_and_call_forward_the_same_handle() {
    for (ty, init) in [
        ("list<signed, size 1 ‥ 4>", "[1, 2]"),
        ("string[8]", "\"hello\""),
        ("ascii[8]", "'hello'"),
        ("queue<signed, size 4>", "empty"),
        ("stack<signed, size 4>", "empty"),
    ] {
        let source = format!(
            "fn lend(ref {ty} a) → ref {ty} {{ return a }}\nmain {{\n let {ty} a ← {init}\n ref {ty} b ← a\n ref {ty} c ← lend(b)\n print c.length()\n}}"
        );
        assert_bounded_ref_forwards_handle(&source, "en", |ty| {
            matches!(
                ty,
                Type::RangedArray { max: Some(_), .. }
                    | Type::BoundedString { .. }
                    | Type::BoundedAscii { .. }
                    | Type::BoundedQueue { .. }
                    | Type::BoundedStack { .. }
            )
        });
    }
}

#[test]
fn contextual_closure_bounded_ref_call_forwards_the_same_handle() {
    for (ty, init) in [
        ("list<signed, [4]>", "[1, 2]"),
        ("list<signed, size 1 ‥ 4>", "[1, 2]"),
        ("list<b8, [4]>", "|01| ↦ list<b8, [4]>"),
        ("string[8]", "\"hello\""),
        ("ascii[8]", "'hello'"),
        ("queue<signed, [4]>", "empty"),
        ("stack<signed, [4]>", "empty"),
    ] {
        for body in ["∴ input".to_owned(), format!("→ ref {ty} {{ return input }}")] {
            let source = format!(
                "main {{\n let (ref {ty}) → ref {ty} lend ← fn (ref {ty} input) {body}\n let {ty} source ← {init}\n ref {ty} borrowed ← source\n ref {ty} forwarded ← lend(borrowed)\n print forwarded.length()\n}}"
            );
            assert_bounded_ref_forwards_handle(&source, "en", |ty| {
                matches!(
                    ty,
                    Type::BoundedArray { .. }
                        | Type::RangedArray { max: Some(_), .. }
                        | Type::BoundedBytes { .. }
                        | Type::BoundedString { .. }
                        | Type::BoundedAscii { .. }
                        | Type::BoundedQueue { .. }
                        | Type::BoundedStack { .. }
                )
            });
        }
    }
}

fn assert_bounded_ref_forwards_handle(source: &str, locale: &str, matches_carrier: impl Fn(&Type) -> bool) {
    with_lowered_case(source, locale, true, |program, types| {
        use radix_mir::{MirOperand, MirPlace, MirValueKind};
        let lend = program
            .functions
            .iter()
            .find(|function| matches_carrier(types.get(types.peel_access_marker(function.return_ty.semantic_id()).1)))
            .expect("bounded buffer identity function");
        let [param] = lend.params.as_slice() else {
            panic!("expected one borrowed parameter")
        };
        assert!(
            lend.blocks.iter().any(|block| {
                matches!(&block.terminator.kind, MirTerminatorKind::Return(Some(MirOperand::Place(place)))
                    if *place == MirPlace::local(param.local))
            }),
            "{locale}: the return must forward the parameter"
        );
        let statements: Vec<_> = program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .map(|stmt| &stmt.kind)
            .collect();
        assert!(!statements.iter().any(|stmt| matches!(stmt, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Duplicate)));
        let (view, result) = statements
            .iter()
            .find_map(|stmt| match stmt {
                MirStatementKind::Call { destination: Some(result), args, .. } => match args.as_slice() {
                    [MirOperand::Place(view)] => Some((view, result)),
                    _ => None,
                },
                _ => None,
            })
            .expect("the call forwards the view place");
        assert!(
            statements.iter().any(|stmt| matches!(stmt,
                MirStatementKind::Assign { place, value } if place == view
                    && matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if source != view)
            )),
            "{locale}: bind the view from its source"
        );
        assert!(
            statements.iter().any(|stmt| matches!(stmt,
                MirStatementKind::Assign { value, .. } if matches!(&value.kind,
                    MirValueKind::Operand(MirOperand::Temp(temp)) if *result == MirPlace::temp(*temp))
            )),
            "{locale}: bind the returned handle without copying"
        );
    });
}

#[test]
fn byte_list_carrier_tensor_conversion_lowers_through_the_pipeline() {
    let case = include_str!("../../../../corpus/behavior/byte-list-ref/list-borrow-tensor-decode/main.fab");
    with_lowered_case_inner(case_body(case), "en", false, true, |_, _| ());
}

thread_local! {
    static OUTPUT: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) };
}

unsafe extern "C" fn capture_i64(_: *const std::ffi::c_void, _: i32, value: i64) {
    OUTPUT.with(|out| out.borrow_mut().push(value));
}

unsafe extern "C" fn test_unused() {
    std::process::abort()
}
unsafe extern "C" fn test_boundary(_: *const std::ffi::c_void) {}
unsafe extern "C" fn test_frame_leave(_: *const std::ffi::c_void, _: *mut i64) {}
unsafe extern "C" fn test_tokens(
    _: *const std::ffi::c_void,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}

thread_local! {
    static TEST_LISTS: std::cell::RefCell<Vec<Box<Vec<i64>>>> = const { std::cell::RefCell::new(Vec::new()) };
    static TEST_FRAMES: std::cell::RefCell<Vec<Vec<i64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

unsafe extern "C" fn test_list_new(_: *const std::ffi::c_void) -> *mut Vec<i64> {
    TEST_LISTS.with(|lists| {
        let mut list = Box::new(Vec::new());
        let ptr = &mut *list as *mut Vec<i64>;
        lists.borrow_mut().push(list);
        ptr
    })
}

unsafe extern "C" fn test_list_push(_: *const std::ffi::c_void, list: *mut Vec<i64>, _: i32, value: i64) {
    unsafe { &mut *list }.push(value);
}

unsafe extern "C" fn test_frame(_: *const std::ffi::c_void, size: i64) -> *mut i64 {
    TEST_FRAMES.with(|frames| {
        let mut frame = vec![0_i64; (size as usize).max(1)];
        let ptr = frame.as_mut_ptr();
        frames.borrow_mut().push(frame);
        ptr
    })
}

unsafe extern "C" fn test_byte_tensor(
    _: *const std::ffi::c_void,
    kind: i64,
    handle: *const Vec<i64>,
    shape: *const Vec<i64>,
    element: i64,
    flags: i32,
) -> i64 {
    assert_eq!(kind, 0);
    assert_eq!(element, 5);
    assert_eq!(unsafe { &*shape }, &[1]);
    let bytes = unsafe { &*handle };
    assert_eq!(bytes, &[1, 2, 3, 4]);
    if flags == 0 { 67305985 } else { 16909060 }
}

unsafe extern "C" fn test_tensor_get(_: *const std::ffi::c_void, tensor: i64, index: *const Vec<i64>) -> i64 {
    assert_eq!(unsafe { &*index }, &[0]);
    tensor
}
