use super::concrete_word_policy;
use radix_hir::WordPolicySlot::{RopeLayout, SoftmaxMask};

#[test]
fn concrete_policy_carriers_match_methods_and_slots() {
    assert_eq!(
        concrete_word_policy(RopeLayout, "interleaved"),
        Some(("rope", "faber::TensorRopeLayout::Interleaved"))
    );
    assert_eq!(
        concrete_word_policy(RopeLayout, "half"),
        Some(("rope_half", "faber::TensorRopeLayout::Half"))
    );
    assert_eq!(
        concrete_word_policy(SoftmaxMask, "full"),
        Some(("softmax", "faber::TensorSoftmaxMask::Full"))
    );
    assert_eq!(
        concrete_word_policy(SoftmaxMask, "causal"),
        Some(("softmax_causal", "faber::TensorSoftmaxMask::Causal"))
    );
    assert_eq!(concrete_word_policy(RopeLayout, "causal"), None);
    assert_eq!(concrete_word_policy(SoftmaxMask, "half"), None);
    assert_eq!(concrete_word_policy(RopeLayout, "unknown"), None);
}

#[test]
fn policy_pick_requires_matching_carrier_slot() {
    use super::{PolicyPick, pick_word_policy};
    use radix_lexer::Symbol;
    use radix_types::{GenericPolicyArg, GenericWitness};

    let layout = Symbol(1);
    let other = Symbol(2);
    let facts = [(0, layout, RopeLayout)];
    let forwarded = GenericWitness::Policy(GenericPolicyArg::Param(layout));
    let resolve = |_| "half";
    assert_eq!(
        pick_word_policy(forwarded, RopeLayout, &facts, resolve),
        Some(PolicyPick::Forwarded(layout))
    );
    assert_eq!(
        pick_word_policy(forwarded, SoftmaxMask, &facts, resolve),
        None
    );
    assert_eq!(pick_word_policy(forwarded, RopeLayout, &[], resolve), None);
    assert_eq!(
        pick_word_policy(
            GenericWitness::Policy(GenericPolicyArg::Param(other)),
            RopeLayout,
            &facts,
            resolve
        ),
        None
    );
    let concrete = GenericWitness::Policy(GenericPolicyArg::Policy(layout));
    assert_eq!(
        pick_word_policy(concrete, RopeLayout, &[], resolve),
        Some(PolicyPick::Concrete("rope_half"))
    );
    assert_eq!(pick_word_policy(concrete, SoftmaxMask, &[], resolve), None);
}

fn emit_limes_case(
    policy_arg_spelling: &str,
    resolved: Option<radix_hir::ResolvedTensorEdgePolicy>,
    include_custom_provider: bool,
) -> Result<String, super::CodegenError> {
    use crate::expr::ExprEmitPolicy;
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{
        HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind, HirModule, HirStruct,
        ResolvedTensorEdgePolicy, TensorEdgePolicyProviderImpl, TensorEdgePolicyTable,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let opt_f32_ty = types.intern(Type::Option(f32_ty));
    let dim_2 = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim_2, dim_2]));
    let shifted_ty = types.intern(Type::Tensor(opt_f32_ty, shape));
    let result_ty = types.intern(Type::Tensor(f32_ty, shape));
    let policy_sym = interner.intern(policy_arg_spelling);
    let policy_arg_ty = types.intern(Type::Param(policy_sym));
    let policy_def = super::DefId(42);
    let remap_def = super::DefId(43);
    let custom_policy_ty = types.intern(Type::Struct(policy_def));
    let formal_p = interner.intern("P");
    let formal_p_ty = types.intern(Type::Param(formal_p));
    let method_sym = interner.intern("limes");

    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: policy_def,
            annotations: Vec::new(),
            kind: HirItemKind::Struct(HirStruct {
                name: interner.intern("ZeroGhost"),
                type_params: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let call_id = HirId(10);
    let mut table = TensorEdgePolicyTable::default();
    if let Some(policy) = resolved {
        let policy = match policy {
            ResolvedTensorEdgePolicy::Deferred { .. } => ResolvedTensorEdgePolicy::Deferred {
                policy_type: formal_p_ty,
            },
            ResolvedTensorEdgePolicy::Custom { .. } => ResolvedTensorEdgePolicy::Custom {
                policy_def,
                remap: remap_def,
                transform: None,
            },
            builtin => builtin,
        };
        table.calls.insert(call_id, policy);
    }
    if include_custom_provider {
        table.provider_impls.push(TensorEdgePolicyProviderImpl {
            policy_type: custom_policy_ty,
            element_type: f32_ty,
            rank: 2,
            policy: ResolvedTensorEdgePolicy::Custom {
                policy_def,
                remap: remap_def,
                transform: None,
            },
        });
    }

    let mut codegen = super::RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_tensor_edge_policy_table(Some(&table));
    let receiver = HirExpression {
        id: HirId(9),
        kind: HirExpressionKind::Path(super::DefId(7)),
        ty: Some(shifted_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    let mut emitter = super::ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    let emitted = super::super::intrinsics::try_generate_intrinsic_method_call(
        &mut emitter,
        call_id,
        &receiver,
        method_sym,
        &[policy_arg_ty],
        &[],
        false,
        Some(result_ty),
    )?;
    assert!(emitted, "limes intrinsic must dispatch");
    Ok(writer.finish())
}

#[test]
fn tensor_limes_strips_via_marker_for_builtin_policies() {
    use radix_hir::ResolvedTensorEdgePolicy;
    use radix_types::BuiltinTensorEdgePolicy;

    for (spelling, policy, expected_variant) in [
        ("via wrap", BuiltinTensorEdgePolicy::Wrap, "Wrap"),
        ("via \0wrap", BuiltinTensorEdgePolicy::Wrap, "Wrap"),
        ("via clamp", BuiltinTensorEdgePolicy::Clamp, "Clamp"),
        ("via reflect", BuiltinTensorEdgePolicy::Reflect, "Reflect"),
        ("via involuta", BuiltinTensorEdgePolicy::Wrap, "Wrap"),
    ] {
        let code = emit_limes_case(
            spelling,
            Some(ResolvedTensorEdgePolicy::Builtin(policy)),
            false,
        )
        .expect("builtin policy should emit");
        assert!(!code.contains("via "), "unexpected via marker in: {code}");
        assert!(
            code.contains(&format!(
                ".limes(faber::TensorEdgePolicy::<f32>::{expected_variant})"
            )),
            "unexpected emitted code: {code}"
        );
    }
}

#[test]
fn tensor_limes_strips_via_marker_for_custom_and_deferred_policies() {
    use radix_hir::ResolvedTensorEdgePolicy;

    let custom = emit_limes_case(
        "via ZeroGhost",
        Some(ResolvedTensorEdgePolicy::Custom {
            policy_def: super::DefId(42),
            remap: super::DefId(43),
            transform: None,
        }),
        true,
    )
    .expect("custom policy should emit");
    assert!(
        !custom.contains("via "),
        "unexpected via marker in: {custom}"
    );
    assert!(
        custom.contains(
            ".limes(<ZeroGhost as faber::TensorEdgePolicyProvider<f32, 2>>::edge_policy())"
        ),
        "unexpected custom code: {custom}"
    );

    let deferred = emit_limes_case(
        "via P",
        Some(ResolvedTensorEdgePolicy::Deferred {
            policy_type: super::TypeId(0),
        }),
        false,
    )
    .expect("deferred policy should emit");
    assert!(
        !deferred.contains("via "),
        "unexpected via marker in: {deferred}"
    );
    assert!(
        deferred.contains(".limes(<P as faber::TensorEdgePolicyProvider<f32, 2>>::edge_policy())"),
        "unexpected deferred code: {deferred}"
    );
}

#[test]
fn tensor_limes_fallback_without_call_entry_never_emits_via_marker() {
    let latin = emit_limes_case("via involuta", None, false).expect("latin builtin should emit");
    assert!(latin.contains(".limes(faber::TensorEdgePolicy::<f32>::Wrap)"));
    assert!(!latin.contains("via "));

    let custom = emit_limes_case("via ZeroGhost", None, true).expect("custom fallback should emit");
    assert!(
        custom.contains(
            ".limes(<ZeroGhost as faber::TensorEdgePolicyProvider<f32, 2>>::edge_policy())"
        )
    );
    assert!(!custom.contains("via "));

    let err = emit_limes_case("via wrap", None, false)
        .expect_err("unresolved non-latin via marker must be refused");
    assert!(!err.message.is_empty());
}
