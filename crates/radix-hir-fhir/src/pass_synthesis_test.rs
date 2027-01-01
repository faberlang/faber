//! Positive and adversarial tests for bounded synthesized private helper functions in [`crate::pass_result`].

use radix_hir::{
    HirAnnotation, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirItem, HirItemKind, HirLiteral, HirParam, HirParamMode, HirStatement, HirStatementKind,
    HirTypeParam, HirTypeParamConstraint, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::{CallablePosture, GenericParamKind};
use radix_types::{
    COMPANION_DEF_ID_FLAG, DefId, HIR_SYNTHETIC_DEF_ID_BASE, IntPolicy, NumericWidth, Primitive,
    Type, TypeId, TypeTableSnapshot, USER_DEF_ID_BASE,
};

use crate::artifact::{
    CaptureFactWire, CaptureModeWire, EligibilityReasonWire, EligibilityStatusWire,
    FileExportSnapshot, FileInterfaceSnapshot, FunctionEligibilityWire, FunctionFactWire,
    FunctionProvenanceWire, HirArtifact, InterfaceLibraryIdentityWire, LocalConstantFactWire,
    ReturnedBorrowWire,
};
use crate::callable_discipline::{CallableDisciplineKeyWire, CallableDisciplineWire};
use crate::pass_result::{
    AdmittedPassDelta, PassResultErrorKind, PassStageContext, validate_pass_result_artifact,
    validate_pass_result_sexp,
};
use crate::test_support::text_stub_artifact;
use crate::{decode_sexp, encode_sexp, loaded};

fn push_type(snapshot: &TypeTableSnapshot, ty: Type) -> (TypeTableSnapshot, TypeId) {
    let mut types = snapshot.types().to_vec();
    let id = TypeId(u32::try_from(types.len()).expect("type table fits u32"));
    types.push(ty);
    let updated = TypeTableSnapshot::from_parts(
        types,
        snapshot.indices().to_vec(),
        snapshot.unspecified_shape(),
        snapshot.next_index_var(),
        snapshot.authored_bits(),
        snapshot.authored_page_width(),
    )
    .with_assoc_size_value_indices(snapshot.assoc_size_value_indices().to_vec())
    .with_forwarded_builtin_policy_words(snapshot.forwarded_builtin_policy_words().to_vec());
    (updated, id)
}

fn base_artifact(ret_type: Type) -> (HirArtifact, TypeId) {
    let mut artifact = text_stub_artifact();
    artifact.source_identity = crate::SourceIdentity {
        content_hash: "1111111111111111111111111111111111111111111111111111111111111111".to_owned(),
        relative_path: "src/synth_host.fab".to_owned(),
    };
    let (types, ret_ty) = push_type(&artifact.types, ret_type);
    artifact.types = types;
    artifact.hir.items[0].span = Span::new(10, 60);
    let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind else {
        panic!("expected function item");
    };
    func.ret_ty = Some(ret_ty);
    func.body = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(10),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(ret_ty),
                span: Span::new(30, 35),
            })),
            span: Span::new(22, 36),
        }],
        None,
        Span::new(18, 58),
    ));
    artifact.function_facts.entries.push((
        artifact.hir.items[0].def_id,
        FunctionFactWire {
            has_direct_failure: false,
            may_fail: false,
            is_async: false,
            is_generator: false,
            requires_await: false,
            call_edges: Vec::new(),
            captures: Vec::new(),
            param_modes: Vec::new(),
            err_ty: None,
        },
    ));
    (artifact, ret_ty)
}

struct HelperSpec<'a> {
    name: &'a str,
    def_id: DefId,
    item_id: HirId,
    stmt_id: HirId,
    expr_id: HirId,
    ret_ty: TypeId,
    expr_kind: HirExpressionKind,
    expr_ty: Option<TypeId>,
    span: Span,
}

fn append_synthesized_helper(artifact: &mut HirArtifact, spec: HelperSpec<'_>) -> Symbol {
    let name_sym = Symbol(u32::try_from(artifact.interner.len()).expect("interner fits u32"));
    artifact.interner.push(spec.name.to_owned());
    artifact.hir.items.push(HirItem {
        id: spec.item_id,
        def_id: spec.def_id,
        annotations: Vec::new(),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: name_sym,
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(spec.ret_ty),
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: spec.stmt_id,
                    kind: HirStatementKind::Return(Some(HirExpression {
                        id: spec.expr_id,
                        kind: spec.expr_kind,
                        ty: spec.expr_ty,
                        span: spec.span,
                    })),
                    span: spec.span,
                }],
                None,
                spec.span,
            )),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: spec.span,
    });
    artifact.kernel_eligibility.functions.push((
        spec.def_id,
        FunctionEligibilityWire {
            status: EligibilityStatusWire::Unproven,
            reasons: vec![EligibilityReasonWire::MissingAnalysis],
            dependencies: Vec::new(),
        },
    ));
    name_sym
}

fn minimal_fact() -> FunctionFactWire {
    FunctionFactWire {
        has_direct_failure: false,
        may_fail: false,
        is_async: false,
        is_generator: false,
        requires_await: false,
        call_edges: Vec::new(),
        captures: Vec::new(),
        param_modes: Vec::new(),
        err_ty: None,
    }
}

fn stage_ctx() -> PassStageContext {
    PassStageContext::for_stage(1, "const-helper-synth", "in-process:synth")
}

#[test]
fn pass_synthesis_admits_single_and_multiple_helpers_across_wire_and_in_memory() {
    let (mut previous, i32_ty) =
        base_artifact(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let (types, i8_ty) = push_type(
        &previous.types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8),
    );
    let (types, inf_ty) = push_type(
        &types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf),
    );
    let (types, ranged_ty) = push_type(
        &types,
        Type::RangedInt {
            policy: IntPolicy::Trapping,
            width: NumericWidth::I8,
            lo: -10,
            hi: 10,
        },
    );
    previous.types = types;
    previous.callable_discipline.push(CallableDisciplineWire {
        key: CallableDisciplineKeyWire::Function(previous.hir.items[0].def_id),
        authored_pure: false,
        authored_static: false,
        settled_pure: false,
        settled_static: false,
    });
    let previous_snapshot = previous.clone();

    let mut proposed = previous.clone();
    let h1_def = DefId(HIR_SYNTHETIC_DEF_ID_BASE + 10);
    let h1_sym = append_synthesized_helper(
        &mut proposed,
        HelperSpec {
            name: "__synth_const_42",
            def_id: h1_def,
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(42)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    proposed
        .function_facts
        .entries
        .push((h1_def, minimal_fact()));
    proposed.callable_discipline.push(CallableDisciplineWire {
        key: CallableDisciplineKeyWire::Function(h1_def),
        authored_pure: false,
        authored_static: false,
        settled_pure: false,
        settled_static: false,
    });

    let h2_def = DefId(USER_DEF_ID_BASE + 50);
    let h2_sym = append_synthesized_helper(
        &mut proposed,
        HelperSpec {
            name: "__synth_neg_i8",
            def_id: h2_def,
            item_id: HirId(210),
            stmt_id: HirId(211),
            expr_id: HirId(212),
            ret_ty: i8_ty,
            expr_kind: HirExpressionKind::Unary(
                HirUnOp::Neg,
                Box::new(HirExpression {
                    id: HirId(213),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(128)),
                    ty: None,
                    span: Span::new(22, 36),
                }),
            ),
            expr_ty: Some(i8_ty),
            span: Span::new(18, 58),
        },
    );
    // Deliberately omit h2 from function_facts and callable_discipline to confirm optionality.

    let h3_def = DefId(HIR_SYNTHETIC_DEF_ID_BASE + 11);
    let h3_sym = append_synthesized_helper(
        &mut proposed,
        HelperSpec {
            name: "__synth_inf_big",
            def_id: h3_def,
            item_id: HirId(220),
            stmt_id: HirId(221),
            expr_id: HirId(222),
            ret_ty: inf_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::BigInt(
                "999999999999999999999999".into(),
            )),
            expr_ty: Some(inf_ty),
            span: Span::new(10, 10),
        },
    );

    let h4_def = DefId(HIR_SYNTHETIC_DEF_ID_BASE + 12);
    let h4_sym = append_synthesized_helper(
        &mut proposed,
        HelperSpec {
            name: "__synth_ranged",
            def_id: h4_def,
            item_id: HirId(230),
            stmt_id: HirId(231),
            expr_id: HirId(232),
            ret_ty: ranged_ty,
            expr_kind: HirExpressionKind::Unary(
                HirUnOp::Neg,
                Box::new(HirExpression {
                    id: HirId(233),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(10)),
                    ty: Some(ranged_ty),
                    span: Span::new(22, 36),
                }),
            ),
            expr_ty: Some(ranged_ty),
            span: Span::new(18, 58),
        },
    );

    let sexp = encode_sexp(&proposed).expect("encode proposed");
    let framed = format!("+++ toml\npass = \"synth\"\n+++ sexp hir\n{sexp}\n");

    let via_sexp = validate_pass_result_sexp(&previous, &framed, None, Some(&stage_ctx()))
        .expect("wire validation succeeds");
    let via_art = validate_pass_result_artifact(&previous, proposed, None, Some(&stage_ctx()))
        .expect("in-memory validation succeeds");

    assert_eq!(via_sexp.artifact, via_art.artifact);
    assert_eq!(via_sexp.delta, via_art.delta);
    assert_eq!(
        via_sexp.artifact.source_identity.relative_path,
        "src/synth_host.fab"
    );
    assert_ne!(
        via_sexp.artifact.source_identity.content_hash,
        previous.source_identity.content_hash
    );

    let AdmittedPassDelta::SynthesizedPrivateHelpers(helpers) = &via_sexp.delta else {
        panic!(
            "expected SynthesizedPrivateHelpers, got {:?}",
            via_sexp.delta
        );
    };
    assert_eq!(helpers.len(), 4);
    assert_eq!(helpers[0].def_id, h1_def);
    assert_eq!(helpers[0].name_symbol, h1_sym);
    assert_eq!(helpers[0].name, "__synth_const_42");
    assert_eq!(helpers[0].return_value, "42");
    assert_eq!(helpers[1].def_id, h2_def);
    assert_eq!(helpers[1].name_symbol, h2_sym);
    assert_eq!(helpers[1].return_value, "-128");
    assert_eq!(helpers[2].def_id, h3_def);
    assert_eq!(helpers[2].name_symbol, h3_sym);
    assert_eq!(helpers[2].return_value, "999999999999999999999999");
    assert_eq!(helpers[3].def_id, h4_def);
    assert_eq!(helpers[3].name_symbol, h4_sym);
    assert_eq!(helpers[3].return_value, "-10");

    // Inspect reconstructed LoadedUnit.
    assert_eq!(
        via_sexp.loaded.artifact.source_identity,
        via_sexp.artifact.source_identity
    );
    assert_eq!(via_sexp.loaded.artifact.hir.items.len(), 5);
    assert_eq!(via_sexp.loaded.interner.resolve(h1_sym), "__synth_const_42");
    assert!(
        via_sexp
            .loaded
            .artifact
            .hir
            .items_are_private_or_inspect(&via_sexp)
    );

    // Re-round-trip through encode_sexp + decode_sexp + loaded::reconstruct.
    let reencoded = encode_sexp(&via_sexp.artifact).expect("re-encode");
    let redecoded = decode_sexp(&reencoded).expect("re-decode");
    assert_eq!(redecoded, via_sexp.artifact);
    let reloaded = loaded::reconstruct(redecoded).expect("reconstruct");
    assert_eq!(reloaded.artifact.hir.items.len(), 5);
    assert_eq!(
        reloaded.artifact.source_identity,
        via_sexp.artifact.source_identity
    );
    assert_eq!(previous, previous_snapshot);
}

trait InspectHelperExt {
    fn items_are_private_or_inspect(&self, validated: &crate::ValidatedPassResult) -> bool;
}

impl InspectHelperExt for radix_hir::HirModule {
    fn items_are_private_or_inspect(&self, validated: &crate::ValidatedPassResult) -> bool {
        let synth_item = &self.items[1];
        assert!(synth_item.annotations.is_empty());
        assert_eq!(synth_item.span, Span::new(10, 60));
        let HirItemKind::Function(func) = &synth_item.kind else {
            return false;
        };
        assert_eq!(
            validated.loaded.interner.resolve(func.name),
            "__synth_const_42"
        );
        assert!(func.params.is_empty() && func.type_params.is_empty());
        assert_eq!(func.posture, CallablePosture::SyncFinite);
        assert!(!func.is_async && !func.is_kernel);
        let body = func.body.as_ref().expect("body");
        assert_eq!(body.statements.len(), 1);
        assert!(matches!(
            &body.statements[0].kind,
            HirStatementKind::Return(Some(expr))
                if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(42)))
        ));
        true
    }
}

#[test]
fn pass_synthesis_admits_combined_literal_edit_and_synthesized_helper() {
    let (previous, i32_ty) = base_artifact(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let mut proposed = previous.clone();
    if let HirItemKind::Function(func) = &mut proposed.hir.items[0].kind
        && let Some(body) = &mut func.body
        && let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind
    {
        expr.kind = HirExpressionKind::Literal(HirLiteral::Int(99));
    }
    let h_def = DefId(HIR_SYNTHETIC_DEF_ID_BASE + 1);
    append_synthesized_helper(
        &mut proposed,
        HelperSpec {
            name: "__combined_helper",
            def_id: h_def,
            item_id: HirId(300),
            stmt_id: HirId(301),
            expr_id: HirId(302),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );

    let sexp = encode_sexp(&proposed).expect("encode");
    let via_sexp = validate_pass_result_sexp(&previous, &sexp, None, Some(&stage_ctx()))
        .expect("combined delta validates");
    let AdmittedPassDelta::Combined {
        literal_edits,
        synthesized_helpers,
    } = &via_sexp.delta
    else {
        panic!("expected Combined delta, got {:?}", via_sexp.delta);
    };
    assert_eq!(literal_edits.len(), 1);
    assert_eq!(literal_edits[0].previous_value, "1");
    assert_eq!(literal_edits[0].new_value, "99");
    assert_eq!(synthesized_helpers.len(), 1);
    assert_eq!(synthesized_helpers[0].name, "__combined_helper");
    assert_eq!(synthesized_helpers[0].return_value, "7");
}

#[test]
fn pass_synthesis_rejects_id_collisions_and_dangling_refs() {
    let (previous, i32_ty) = base_artifact(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let previous_before = previous.clone();
    let stage = stage_ctx();

    // 1. Reused DefId (colliding with existing item).
    let mut reused_def = previous.clone();
    let existing_def = previous.hir.items[0].def_id;
    append_synthesized_helper(
        &mut reused_def,
        HelperSpec {
            name: "__reused_def",
            def_id: existing_def,
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_artifact(&previous, reused_def, None, Some(&stage))
        .expect_err("reused DefId must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);

    // 2. Out-of-band sentinel / builtin / companion DefId.
    for bad_def in [
        DefId(0),
        DefId(1),
        DefId(COMPANION_DEF_ID_FLAG + 1),
        DefId::INVALID,
    ] {
        let mut bad = previous.clone();
        append_synthesized_helper(
            &mut bad,
            HelperSpec {
                name: "__bad_def_band",
                def_id: bad_def,
                item_id: HirId(200),
                stmt_id: HirId(201),
                expr_id: HirId(202),
                ret_ty: i32_ty,
                expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                expr_ty: Some(i32_ty),
                span: Span::new(10, 60),
            },
        );
        let err = validate_pass_result_artifact(&previous, bad, None, Some(&stage))
            .expect_err("invalid DefId band must fail");
        assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);
    }

    // 3. Reused HirId (colliding with existing expr HirId(11), and duplicate between stmt & expr).
    let mut reused_hir = previous.clone();
    append_synthesized_helper(
        &mut reused_hir,
        HelperSpec {
            name: "__reused_hir",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 1),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(11),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&reused_hir).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("reused HirId must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);
    assert_eq!(err.delta_kind, "reused_hir_id");

    let mut dup_internal_hir = previous.clone();
    append_synthesized_helper(
        &mut dup_internal_hir,
        HelperSpec {
            name: "__dup_hir",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 2),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(201),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_artifact(&previous, dup_internal_hir, None, Some(&stage))
        .expect_err("duplicate internal HirId must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);
    assert_eq!(err.delta_kind, "reused_hir_id");

    // 4. Dangling SymbolId.
    let mut bad_sym = previous.clone();
    append_synthesized_helper(
        &mut bad_sym,
        HelperSpec {
            name: "__unused_name",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 3),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    if let HirItemKind::Function(func) = &mut bad_sym.hir.items[1].kind {
        func.name = Symbol(9999);
    }
    let err = validate_pass_result_artifact(&previous, bad_sym, None, Some(&stage))
        .expect_err("dangling SymbolId must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);
    assert_eq!(err.delta_kind, "dangling_index");

    // 5. Dangling TypeId.
    let mut bad_ty = previous.clone();
    append_synthesized_helper(
        &mut bad_ty,
        HelperSpec {
            name: "__bad_type",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 4),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: TypeId(9999),
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(TypeId(9999)),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&bad_ty).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("dangling TypeId must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);

    assert_eq!(previous, previous_before);
}

#[test]
fn pass_synthesis_rejects_name_collisions_exports_and_visibility_violations() {
    let (previous, i32_ty) = base_artifact(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let stage = stage_ctx();

    // 1. Duplicate function name colliding with existing declaration `"main"`.
    let mut dup_name = previous.clone();
    append_synthesized_helper(
        &mut dup_name,
        HelperSpec {
            name: "main",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 1),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    let err_art = validate_pass_result_artifact(&previous, dup_name, None, Some(&stage))
        .expect_err("duplicate interner name in artifact must fail");
    assert_eq!(err_art.kind, PassResultErrorKind::ArtifactIntegrity);

    let mut valid_for_tamper = previous.clone();
    append_synthesized_helper(
        &mut valid_for_tamper,
        HelperSpec {
            name: "__tamper_target_name",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 1),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    let valid_sexp = encode_sexp(&valid_for_tamper).expect("encode");
    let dup_sexp = valid_sexp.replacen("\"__tamper_target_name\"", "\"main\"", 1);
    let err_sexp = validate_pass_result_sexp(&previous, &dup_sexp, None, Some(&stage))
        .expect_err("duplicate interner name in sexp must fail");
    assert_eq!(err_sexp.kind, PassResultErrorKind::ArtifactIntegrity);

    let mut reuse_existing_sym = previous.clone();
    append_synthesized_helper(
        &mut reuse_existing_sym,
        HelperSpec {
            name: "__temp_unused",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 1),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    reuse_existing_sym.interner.pop();
    if let HirItemKind::Function(func) = &mut reuse_existing_sym.hir.items[1].kind {
        func.name = Symbol(0); // "main"
    }
    let err = validate_pass_result_artifact(&previous, reuse_existing_sym, None, Some(&stage))
        .expect_err("reused existing declaration name must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);
    assert_eq!(err.delta_kind, "duplicate_function_name");

    // 2. Public / exported synthesized helper (`@ publica` annotation).
    let mut pub_helper = previous.clone();
    let pub_ann_sym = Symbol(u32::try_from(pub_helper.interner.len()).expect("u32"));
    pub_helper.interner.push("publica".to_owned());
    let helper_def = DefId(HIR_SYNTHETIC_DEF_ID_BASE + 2);
    append_synthesized_helper(
        &mut pub_helper,
        HelperSpec {
            name: "__public_helper",
            def_id: helper_def,
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    pub_helper.hir.items[1]
        .annotations
        .push(HirAnnotation::with_fields(
            pub_ann_sym,
            Vec::new(),
            Span::new(10, 60),
        ));
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&pub_helper).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("public annotation on synthesized helper must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "synthesized_helper_annotations");

    // 3. Forged resolver namespace_exports or file_interfaces.
    let mut forged_export = previous.clone();
    let h_sym = append_synthesized_helper(
        &mut forged_export,
        HelperSpec {
            name: "__exported_helper",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 3),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    forged_export
        .resolver
        .namespace_exports
        .push((Symbol(0), vec![h_sym]));
    let err = validate_pass_result_artifact(&previous, forged_export, None, Some(&stage))
        .expect_err("forged namespace_exports must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_resolver");

    let mut forged_iface = previous.clone();
    let iface_sym = append_synthesized_helper(
        &mut forged_iface,
        HelperSpec {
            name: "__iface_helper",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 4),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    forged_iface.resolver.file_interfaces.push((
        Symbol(1),
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![(
                iface_sym,
                FileExportSnapshot::Function(radix_types::FuncSig {
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret: i32_ty,
                    err: None,
                    is_async: false,
                    is_generator: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                }),
            )],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "forged".to_owned(),
                package: None,
                module_path: vec!["mod".to_owned()],
            }),
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));
    let err = validate_pass_result_artifact(&previous, forged_iface, None, Some(&stage))
        .expect_err("forged file_interfaces must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_resolver");
}

#[test]
fn pass_synthesis_rejects_bad_return_types_and_out_of_range_literals() {
    let (mut previous, i32_ty) =
        base_artifact(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let (types, u32_ty) = push_type(
        &previous.types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::U32),
    );
    let (types, i8_ty) = push_type(&types, Type::SizedNumeric(Primitive::Int, NumericWidth::I8));
    let (types, bool_ty) = push_type(&types, Type::Primitive(Primitive::Bool));
    previous.types = types;
    let stage = stage_ctx();

    // 1. Unsigned return type (`u32`).
    let mut unsigned_helper = previous.clone();
    append_synthesized_helper(
        &mut unsigned_helper,
        HelperSpec {
            name: "__unsigned_helper",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 1),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: u32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(u32_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&unsigned_helper).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("unsigned return type must fail");
    assert_eq!(err.kind, PassResultErrorKind::IncompatibleReturnType);
    assert_eq!(err.delta_kind, "wrong_return_type");

    // 2. Non-integer return type (`bool`).
    let mut bool_helper = previous.clone();
    append_synthesized_helper(
        &mut bool_helper,
        HelperSpec {
            name: "__bool_helper",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 2),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: bool_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(bool_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_artifact(&previous, bool_helper, None, Some(&stage))
        .expect_err("bool return type must fail");
    assert_eq!(err.kind, PassResultErrorKind::IncompatibleReturnType);

    // 3. Literal expression type != function return type (`i8` literal in `i32` fn).
    let mut mismatched_expr_ty = previous.clone();
    append_synthesized_helper(
        &mut mismatched_expr_ty,
        HelperSpec {
            name: "__mismatched_ty",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 3),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i8_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_artifact(&previous, mismatched_expr_ty, None, Some(&stage))
        .expect_err("mismatched literal expr type must fail");
    assert_eq!(err.kind, PassResultErrorKind::IncompatibleReturnType);
    assert_eq!(err.delta_kind, "mismatched_return_expr_type");

    // 4. Out-of-range integer literal (`128` for `i8`, `-129` for `i8`).
    let mut overflow = previous.clone();
    append_synthesized_helper(
        &mut overflow,
        HelperSpec {
            name: "__i8_overflow",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 4),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i8_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(128)),
            expr_ty: Some(i8_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&overflow).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("i8 overflow must fail");
    assert_eq!(err.kind, PassResultErrorKind::IntegerLiteralOutOfRange);
    assert_eq!(err.delta_kind, "out_of_range_integer_literal");

    let mut underflow = previous.clone();
    append_synthesized_helper(
        &mut underflow,
        HelperSpec {
            name: "__i8_underflow",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 5),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i8_ty,
            expr_kind: HirExpressionKind::Unary(
                HirUnOp::Neg,
                Box::new(HirExpression {
                    id: HirId(203),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(129)),
                    ty: None,
                    span: Span::new(10, 60),
                }),
            ),
            expr_ty: Some(i8_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_artifact(&previous, underflow, None, Some(&stage))
        .expect_err("i8 underflow must fail");
    assert_eq!(err.kind, PassResultErrorKind::IntegerLiteralOutOfRange);
}

#[test]
fn pass_synthesis_rejects_bad_signatures_bodies_and_spans() {
    let (previous, i32_ty) = base_artifact(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let stage = stage_ctx();

    // 1. Parameterized helper.
    let mut with_param = previous.clone();
    append_synthesized_helper(
        &mut with_param,
        HelperSpec {
            name: "__with_param",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 1),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    if let HirItemKind::Function(func) = &mut with_param.hir.items[1].kind {
        func.params.push(HirParam {
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 90),
            name: Symbol(1),
            ty: i32_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::new(10, 60),
        });
    }
    let err = validate_pass_result_artifact(&previous, with_param, None, Some(&stage))
        .expect_err("parameterized helper must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "synthesized_helper_params");

    // 2. Async helper.
    let mut async_helper = previous.clone();
    append_synthesized_helper(
        &mut async_helper,
        HelperSpec {
            name: "__async_helper",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 2),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    if let HirItemKind::Function(func) = &mut async_helper.hir.items[1].kind {
        func.is_async = true;
    }
    let err = validate_pass_result_artifact(&previous, async_helper, None, Some(&stage))
        .expect_err("async helper must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "synthesized_helper_qualifiers");

    // 3. Generic helper.
    let mut generic_helper = previous.clone();
    append_synthesized_helper(
        &mut generic_helper,
        HelperSpec {
            name: "__generic_helper",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 3),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    if let HirItemKind::Function(func) = &mut generic_helper.hir.items[1].kind {
        func.type_params.push(HirTypeParam {
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 91),
            name: Symbol(1),
            kind: GenericParamKind::Type,
            span: Span::new(10, 60),
            constraint: HirTypeParamConstraint::Any,
            default: None,
            domain: None,
        });
    }
    let err = validate_pass_result_artifact(&previous, generic_helper, None, Some(&stage))
        .expect_err("generic helper must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "synthesized_helper_generic");

    // 4. Multi-statement / non-literal body.
    let mut multi_stmt = previous.clone();
    append_synthesized_helper(
        &mut multi_stmt,
        HelperSpec {
            name: "__multi_stmt",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 4),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    if let HirItemKind::Function(func) = &mut multi_stmt.hir.items[1].kind {
        func.body.as_mut().expect("body").statements.insert(
            0,
            HirStatement {
                id: HirId(205),
                kind: HirStatementKind::Pass,
                span: Span::new(10, 60),
            },
        );
    }
    let err = validate_pass_result_artifact(&previous, multi_stmt, None, Some(&stage))
        .expect_err("multi-statement body must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "synthesized_helper_body");

    let mut bin_body = previous.clone();
    append_synthesized_helper(
        &mut bin_body,
        HelperSpec {
            name: "__bin_body",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 5),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Binary(
                HirBinOp::Add,
                Box::new(HirExpression {
                    id: HirId(203),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                    ty: Some(i32_ty),
                    span: Span::new(10, 60),
                }),
                Box::new(HirExpression {
                    id: HirId(204),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                    ty: Some(i32_ty),
                    span: Span::new(10, 60),
                }),
            ),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&bin_body).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("non-literal binary body must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "synthesized_helper_body");

    // 5. Bogus / fabricated span not derived from existing declaration span (`10..60`).
    let mut bogus_span = previous.clone();
    append_synthesized_helper(
        &mut bogus_span,
        HelperSpec {
            name: "__bogus_span",
            def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 6),
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            expr_ty: Some(i32_ty),
            span: Span::new(500, 600),
        },
    );
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&bogus_span).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("fabricated span must fail");
    assert_eq!(err.kind, PassResultErrorKind::SpanViolation);
    assert_eq!(err.delta_kind, "fabricated_span");
}

#[test]
fn pass_synthesis_rejects_authority_metadata_fabricated_proofs_and_mutated_existing_items() {
    let (previous, i32_ty) = base_artifact(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let stage = stage_ctx();

    // 1. Authority-bearing qualifiers (`is_kernel`, `is_pure`, `err_ty`).
    let mut_cases: [(fn(&mut HirFunction, TypeId), &'static str); 3] = [
        (
            |func, _| func.is_kernel = true,
            "synthesized_helper_qualifiers",
        ),
        (
            |func, _| func.is_pure = true,
            "synthesized_helper_qualifiers",
        ),
        (
            |func, ty| func.err_ty = Some(ty),
            "synthesized_helper_failable",
        ),
    ];
    for (mutate_fn, expected_delta) in mut_cases {
        let mut auth = previous.clone();
        append_synthesized_helper(
            &mut auth,
            HelperSpec {
                name: "__auth_helper",
                def_id: DefId(HIR_SYNTHETIC_DEF_ID_BASE + 1),
                item_id: HirId(200),
                stmt_id: HirId(201),
                expr_id: HirId(202),
                ret_ty: i32_ty,
                expr_kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                expr_ty: Some(i32_ty),
                span: Span::new(10, 60),
            },
        );
        if let HirItemKind::Function(func) = &mut auth.hir.items[1].kind {
            mutate_fn(func, i32_ty);
        }
        let err = validate_pass_result_artifact(&previous, auth, None, Some(&stage))
            .expect_err("authority qualifier must fail");
        assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
        assert_eq!(err.delta_kind, expected_delta);
    }

    // 2. Fabricated proof rows across side tables.
    let helper_def = DefId(HIR_SYNTHETIC_DEF_ID_BASE + 10);
    let make_valid = || {
        let mut a = previous.clone();
        append_synthesized_helper(
            &mut a,
            HelperSpec {
                name: "__synth_proof_test",
                def_id: helper_def,
                item_id: HirId(200),
                stmt_id: HirId(201),
                expr_id: HirId(202),
                ret_ty: i32_ty,
                expr_kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
                expr_ty: Some(i32_ty),
                span: Span::new(10, 60),
            },
        );
        a
    };

    // 2a. conversion_policy_verdicts (bogus verdict on synthesized literal fails integrity)
    let mut bad_cpv = make_valid();
    bad_cpv.conversion_policy_verdicts.push((HirId(202), 1));
    let err = validate_pass_result_artifact(&previous, bad_cpv, None, Some(&stage))
        .expect_err("fabricated conversion_policy_verdicts must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);

    // 2b. shape_obligations
    let mut bad_shape = make_valid();
    bad_shape.shape_obligations.proven_indexes.push(HirId(202));
    let err = validate_pass_result_artifact(&previous, bad_shape, None, Some(&stage))
        .expect_err("fabricated shape_obligations must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_shape_obligations");

    // 2c. kernel_eligibility set to Proven instead of Unproven/MissingAnalysis
    let mut bad_elig = make_valid();
    bad_elig
        .kernel_eligibility
        .functions
        .last_mut()
        .expect("row")
        .1 = FunctionEligibilityWire {
        status: EligibilityStatusWire::Proven,
        reasons: Vec::new(),
        dependencies: Vec::new(),
    };
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&bad_elig).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("fabricated Proven kernel_eligibility must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_kernel_eligibility");

    // 2d. capability_provenance
    let mut bad_prov = make_valid();
    bad_prov
        .capability_provenance
        .functions
        .push(FunctionProvenanceWire {
            function: helper_def,
            returned_borrow: ReturnedBorrowWire::None,
            required_regions: Vec::new(),
            last_uses: Vec::new(),
        });
    let err = validate_pass_result_artifact(&previous, bad_prov, None, Some(&stage))
        .expect_err("fabricated capability_provenance must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_provenance");

    // 2e. local_constant_facts (bogus local fails integrity; valid local row added by pass fails RetainedFactMutation)
    let mut bad_lcf = make_valid();
    bad_lcf.local_constant_facts.push(LocalConstantFactWire {
        owner: helper_def,
        local: previous.hir.items[0].def_id,
        dependencies: Vec::new(),
        deferred: false,
    });
    let err = validate_pass_result_artifact(&previous, bad_lcf, None, Some(&stage))
        .expect_err("fabricated local_constant_facts must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);

    // 2f. Forged function_facts for existing function or non-minimal function_facts for new helper.
    let mut forged_existing_ff = make_valid();
    forged_existing_ff.function_facts.entries[0].1.may_fail = true;
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&forged_existing_ff).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("forged existing function_facts must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_function_facts");

    let mut non_minimal_new_ff = make_valid();
    non_minimal_new_ff.function_facts.entries.push((
        helper_def,
        FunctionFactWire {
            has_direct_failure: false,
            may_fail: false,
            is_async: false,
            is_generator: false,
            requires_await: false,
            call_edges: vec![previous.hir.items[0].def_id],
            captures: vec![CaptureFactWire {
                def_id: previous.hir.items[0].def_id,
                mode: CaptureModeWire::Read,
            }],
            param_modes: Vec::new(),
            err_ty: None,
        },
    ));
    let err = validate_pass_result_artifact(&previous, non_minimal_new_ff, None, Some(&stage))
        .expect_err("non-minimal function_facts on synthesized helper must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_function_facts");

    // 2g. Fabricated callable_discipline (`settled_pure = true`).
    let mut bad_cd = make_valid();
    bad_cd.callable_discipline.push(CallableDisciplineWire {
        key: CallableDisciplineKeyWire::Function(helper_def),
        authored_pure: false,
        authored_static: false,
        settled_pure: true,
        settled_static: false,
    });
    let err = validate_pass_result_artifact(&previous, bad_cd, None, Some(&stage))
        .expect_err("fabricated callable_discipline settled_pure must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_callable_discipline");

    // 3. Mutated pre-existing interner entry & unused appended interner string.
    let mut mutated_interner = make_valid();
    mutated_interner.interner[1] = "tampered".to_owned();
    let err = validate_pass_result_artifact(&previous, mutated_interner, None, Some(&stage))
        .expect_err("mutated pre-existing interner entry must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_interner");

    let mut unused_interner = make_valid();
    unused_interner.interner.push("__unused_extra".to_owned());
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&unused_interner).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("unused appended interner entry must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_interner");

    // 4. Mutated pre-existing function (changed signature / added statement).
    let mut mutated_existing_fn = make_valid();
    if let HirItemKind::Function(func) = &mut mutated_existing_fn.hir.items[0].kind {
        func.is_pure = true;
    }
    let err = validate_pass_result_artifact(&previous, mutated_existing_fn, None, Some(&stage))
        .expect_err("mutated pre-existing function must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "changed_function_signature");
}

#[test]
fn pass_synthesis_handles_unsorted_function_facts_and_validate_boundary_checks() {
    // 1. Synthesized DefId smaller than existing DefId in function_facts survives sexp sorting.
    let (mut previous, i32_ty) =
        base_artifact(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let old_def = previous.hir.items[0].def_id;
    let high_def = DefId(HIR_SYNTHETIC_DEF_ID_BASE + 50);
    previous.hir.items[0].def_id = high_def;
    previous.kernel_eligibility.functions[0].0 = high_def;
    previous.function_facts.entries[0].0 = high_def;

    let mut proposed = previous.clone();
    let low_synth_def = DefId(USER_DEF_ID_BASE + 2);
    assert!(low_synth_def != old_def && low_synth_def.0 < high_def.0);
    append_synthesized_helper(
        &mut proposed,
        HelperSpec {
            name: "__low_def_helper",
            def_id: low_synth_def,
            item_id: HirId(200),
            stmt_id: HirId(201),
            expr_id: HirId(202),
            ret_ty: i32_ty,
            expr_kind: HirExpressionKind::Literal(HirLiteral::Int(12)),
            expr_ty: Some(i32_ty),
            span: Span::new(10, 60),
        },
    );
    proposed
        .function_facts
        .entries
        .push((low_synth_def, minimal_fact()));

    let sexp = encode_sexp(&proposed).expect("encode");
    let validated = validate_pass_result_sexp(&previous, &sexp, None, Some(&stage_ctx()))
        .expect("sorted function_facts entry validates cleanly");
    assert!(matches!(
        validated.delta,
        AdmittedPassDelta::SynthesizedPrivateHelpers(_)
    ));

    // 2. Validate boundary catches duplicate function_facts DefId, duplicate top-level item IDs,
    //    and dangling symbols in namespace_exports / ambiguous_imported_nominal_types / IntText.
    let mut dup_ff = previous.clone();
    dup_ff
        .function_facts
        .entries
        .push((high_def, minimal_fact()));
    let err =
        crate::validate_hir_artifact(&dup_ff).expect_err("duplicate function_facts must fail");
    assert!(matches!(
        err,
        crate::HirArtifactError::MalformedSnapshot {
            kind: "function facts",
            ..
        }
    ));

    let mut dup_item_def = previous.clone();
    let mut extra = dup_item_def.hir.items[0].clone();
    extra.id = HirId(300);
    dup_item_def.hir.items.push(extra);
    let err =
        crate::validate_hir_artifact(&dup_item_def).expect_err("duplicate item DefId must fail");
    assert!(matches!(
        err,
        crate::HirArtifactError::MalformedSnapshot { kind: "hir", .. }
    ));

    let mut dangling_ns_member = previous.clone();
    dangling_ns_member
        .resolver
        .namespace_exports
        .push((Symbol(0), vec![Symbol(999)]));
    let err = crate::validate_hir_artifact(&dangling_ns_member)
        .expect_err("dangling namespace export member must fail");
    assert!(matches!(
        err,
        crate::HirArtifactError::DanglingIndex { kind: "Symbol", .. }
    ));

    let mut dangling_ambig = previous.clone();
    dangling_ambig
        .resolver
        .ambiguous_imported_nominal_types
        .push((crate::NominalKind::Struct, Symbol(999)));
    let err = crate::validate_hir_artifact(&dangling_ambig)
        .expect_err("dangling ambiguous nominal symbol must fail");
    assert!(matches!(
        err,
        crate::HirArtifactError::DanglingIndex { kind: "Symbol", .. }
    ));

    let mut dangling_int_text = previous.clone();
    if let HirItemKind::Function(func) = &mut dangling_int_text.hir.items[0].kind
        && let Some(body) = &mut func.body
        && let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind
    {
        expr.kind = HirExpressionKind::Literal(HirLiteral::IntText {
            value: 1,
            text: Symbol(999),
        });
    }
    let err = crate::validate_hir_artifact(&dangling_int_text)
        .expect_err("dangling IntText symbol must fail");
    assert!(matches!(
        err,
        crate::HirArtifactError::DanglingIndex { kind: "Symbol", .. }
    ));
}
