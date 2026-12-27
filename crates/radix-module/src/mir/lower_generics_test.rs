use super::*;

#[test]
// ===========================================================================
// Section K: Generic monomorphization & explicit type args
// ===========================================================================

fn generic_call_with_explicit_type_args_lowers_and_validates() {
    let source = r#"
functio identitas<T>(T x) → T {
    redde x
}

incipit {
    nota identitas<textus>("creata")
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("generic call-site MIR validates");
}

#[test]
fn generic_tensor_edge_resolves_builtin_and_custom_policies_in_mir_instances() {
    let source = include_str!(
        "../../../../corpus/reference/type/tensor-edge-policy-generic-forwarding/edge-policy-forwarding.fab"
    );
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("generic tensor edge policy calls lower to concrete MIR dispatches");

    // Inspect the actual instantiated fixture: this lowering currently erases the generic
    // policy argument, leaving concrete intrinsic dispatches rather than policy-typed slots.
    let types = lowered.validated.validation().types.as_table();
    let policy_slots = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| {
            function
                .locals
                .iter()
                .map(|slot| slot.ty)
                .chain(function.temps.iter().map(|slot| slot.ty))
                .chain(function.params.iter().map(|slot| slot.ty))
        })
        .filter(|ty| matches!(types.get(ty.semantic_id()), radix_types::Type::TensorEdgePolicy(_)))
        .count();
    assert_eq!(policy_slots, 0, "inspect instantiated MIR policy slots");

    let limes = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::TensorEdgePolicy(policy) => Some(policy),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(limes.len(), 2, "both generic call sites must have an instantiated limes call");
    assert!(
        limes
            .iter()
            .any(|policy| matches!(policy, MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp))),
        "the builtin policy must resolve to its tagged MIR dispatch"
    );
    let custom = limes
        .iter()
        .find_map(|policy| match policy {
            MirEdgePolicy::Custom { policy_def, remap, transform } => Some((*policy_def, *remap, *transform)),
            MirEdgePolicy::Builtin(_) => None,
        })
        .expect("the custom policy must resolve to callback MIDs");
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .any(|function| function.id == custom.1),
        "the custom remap MID must resolve in the final program"
    );
    let Some(transform) = custom.2 else {
        panic!("the fixture's custom policy has a value transform");
    };
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .any(|function| function.id == transform),
        "the custom transform MID must resolve in the final program"
    );
}

#[test]
fn generic_enum_payload_binding_lowers_with_concrete_type() {
    let source = r#"
discretio Resultatus<T> {
    Ok { T valor },
    Err { textus nuntius }
}

functio describe(Resultatus<signatus> r) → textus {
    discerne r {
        casu Ok sit valor { redde "ok: §"(valor) }
        casu Err sit nuntius { redde "err: §"(nuntius) }
    }
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("generic enum payload MIR lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("generic enum payload MIR validates");
}

/// A generic `rope_norm<magnitudo d>(pos)` template lowers its compile-time dimension to
/// the existing symbolic shape-size MIR constant, so the non-AIR MIR
/// monomorphizer can bind it later. The path must never resolve to a runtime
/// local.
#[test]
fn generic_rope_dim_lowers_to_symbolic_shape_size_operand() {
    let source = r"
functio rope_q<T, magnitudo D, magnitudo d, magnitudo P>(tensor<T, [D, d]> input, tensor<T, [P, d, 3]> rota, varia tensor<T, [D, d]> output) → vacuum {
    output ⇇ input.rope<magnitudo d>(0, rota)
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("generic rope template must lower, not reject the size-param path");

    assert_eq!(lowered.generic_templates.len(), 1, "rope_q stays one generic template");
    let template = &lowered.generic_templates[0];
    let rope_calls = template
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call),
            _ => None,
        })
        .filter(|call| matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorRope)))
        .collect::<Vec<_>>();
    assert_eq!(rope_calls.len(), 1, "one tensor-rope call in the template");
    let call = rope_calls[0];
    assert!(
        matches!(call.args.get(1), Some(MirOperand::Constant(MirConstant::Int(0)))),
        "rope position stays a literal: {:?}",
        call.args
    );
    let Some(MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None })) = call.args.get(2) else {
        panic!("rope dim must carry the symbolic size operand: {:?}", call.args);
    };
    match unit.types.get_index(*shape) {
        IndexExpr::Param(symbol) => assert_eq!(
            unit.interner.resolve(*symbol),
            "d",
            "the operand must reference the size parameter's own interned node"
        ),
        other => panic!("shape node must be the d parameter, got {other:?}"),
    }
}

#[test]
// Sparse tensor operations (interleaved with generic monomorphization above).
fn sparse_count_nonzero_lowers_to_distinct_runtime_operation() {
    let dump = dump_source(
        r"incipit {
    sit tf32[2, 2] dense ← [[1.0, 0.0], [0.0, 2.0]] ↦ tf32[2, 2]
    sit sf32[2, 2] sparse ← dense ↦ sf32[2, 2]
    nota sparse.count_nonzero()
}",
    );
    assert!(dump.contains("runtime collection sparse_nonzero_count("), "{dump}");
}

#[test]
fn sparse_representation_empty_access_and_densify_lower_distinctly() {
    let dump = dump_source(
        r"incipit {
    varia sf32[2, 3] sparse ← vacua
    sparse.ponde([0, 1], 4.0)
    sit _ value ← sparse.accipe([0, 1])
    sit tf32[2, 3] dense ← sparse.densata()
    nota value, dense.longitudo()
}",
    );
    assert!(dump.contains("construct sparse_tensor:"), "{dump}");
    assert!(dump.contains("runtime collection sparse_set("), "{dump}");
    assert!(dump.contains("runtime collection sparse_get("), "{dump}");
    assert!(dump.contains("runtime collection sparse_densify("), "{dump}");
    assert!(!dump.contains("construct tensor:"), "{dump}");
}

#[test]
fn sparse_shape_lowers_to_tensor_shape_and_validates() {
    let source = r"incipit {
    sit sf32[2, 3] sparse ← vacua
    sit _ shape ← sparse.shape()
    nota shape
}";
    let dump = dump_source(source);
    assert!(dump.contains("runtime collection tensor_shape("), "{dump}");

    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("sparsa shape MIR lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation()).expect("sparsa shape MIR validates");
}

#[test]
fn stage3_mir_closeout_preserves_interval_and_channel_operations() {
    let interval = dump_source(
        r"incipit {
    sit intervallum<signatus> left ← 0‥6
    sit intervallum<signatus> right ← 4…10
    sit _ overlap ← left.inter(right)
    sit _ values ← left ↦ lista<signatus>
    nota overlap, values
}",
    );
    assert!(interval.contains("construct interval_exclusive:"), "{interval}");
    assert!(interval.contains("runtime collection interval_intersect("), "{interval}");
    assert!(interval.contains("runtime collection interval_materialize("), "{interval}");

    let sermo = dump_source(
        r#"incipit {
    sit sermo stream ← ad 'runtime:echo' ("salve")
    itera ex stream.tuus<textus>().cursor() sit frame {
        adfirma frame.data ≡ "salve"
    }
}"#,
    );
    assert!(sermo.contains("runtime sermo_view_tuus("), "{sermo}");
    assert!(sermo.contains("runtime sermo_cursor("), "{sermo}");
    assert!(sermo.contains("runtime sermo_receive("), "{sermo}");
}

#[test]
fn mir_generic_call_with_composite_explicit_type_args_lowers_and_validates() {
    let source = r#"
functio identitas_lista<T>(lista<T> xs) → lista<T> {
    redde xs
}

incipit {
    sit lista<textus> xs ← ["creata"]
    sit lista<textus> ys ← identitas_lista<textus>(xs)
    nota ys
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("composite generic call-site MIR validates");
}

#[test]
fn mir_generic_call_with_nullable_return_lowers_and_validates() {
    let source = r#"
functio fortasse<T>(T x) → T ∪ nihil {
    redde x
}

incipit {
    sit textus ∪ nihil value ← fortasse<textus>("creata")
    nota value
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("nullable generic return MIR validates");
}

#[test]
fn collection_length_keeps_integer_call_result_when_context_is_nullable() {
    let source = r"
functio count(lista<fractus> values) → signatus ∪ nihil {
    redde values.longitudo()
}
";
    let unit = analyze(source);
    let numerus = unit.types.primitive(Primitive::Int);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("nullable collection length lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("nullable collection length validates");

    let function = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source.is_some())
        .expect("count function is lowered");
    let length_return_ty = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::Length)).then_some(call.return_ty)
        });
    assert_eq!(length_return_ty, Some(MirType::semantic(numerus)));

    let return_value = function.blocks.iter().find_map(|block| {
        let MirTerminatorKind::Return(Some(value)) = &block.terminator.kind else {
            return None;
        };
        Some(value)
    });
    let Some(MirOperand::Temp(temp)) = return_value else {
        panic!("nullable return wraps the collection length in an option temp");
    };
    let returned_ty = function
        .temps
        .iter()
        .find(|candidate| candidate.id == *temp)
        .map(|candidate| candidate.ty);
    assert_eq!(returned_ty, Some(function.return_ty));
}

#[test]
fn narrowed_nullable_collection_projection_emits_valid_mir() {
    let source = r"
functio first(lista<signatus> ∪ nihil values) → signatus {
    si values ⊭ nihil {
        redde values[0]
    }
    redde 0
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("narrowed collection lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("narrowed collection projection validates");
}

#[test]
fn mir_generic_explicit_type_arg_for_nil_lowers_and_validates() {
    let source = r"
functio consume<T>(T ∪ nihil x) → vacuum {}

incipit {
    consume<textus>(nulla)
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("explicit nil generic call validates");
}

#[test]
fn mir_generic_call_with_projected_struct_field_lowers_and_validates() {
    let source = r#"
genus Capsa {
    varia textus nomen
}

functio identitas<T>(T x) → T {
    redde x
}

incipit {
    sit Capsa capsa ← Capsa { nomen = "creata" }
    sit textus nomen ← identitas(capsa.nomen)
    nota nomen
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("projected struct field generic call validates");
}

#[test]
fn mir_generic_scratch_fields_substitute_type_and_size_arguments() {
    let source = r"
class Scratch<T, size D, size Q> {
    let T label
    mut tensor<f32, [D]> hidden
    mut tensor<f32, [Q]> partial
}

@ public
kernel fill<size N>(mut tensor<f32, [N]> output) → void {
    for from output at [i] thread lane let old {
        output[[i]] ← 1.0
    }
}

fn fill_scratch<size D, size Q>(mut Scratch<signed, D, Q> scratch) → void {
    fill(mut scratch.hidden)
    fill(mut scratch.partial)
}

fn identity<T>(T value) → T {
    return value
}

main {
    mut tensor<f32, [4]> hidden ← tf32[4] {}
    mut tensor<f32, [2]> partial ← tf32[2] {}
    mut Scratch<signed, 4, 2> scratch ← Scratch<signed, 4, 2> {
        label = 7, hidden = hidden, partial = partial
    }
    fill_scratch(mut scratch)
    print identity(scratch.label)
}
";
    let session = Session::new(Config::default());
    let unit = crate::driver::analyze_source(&session, "scratch.fab", source, AnalyzeRequest::default())
        .expect("generic scratch checks");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("applied fields supply concrete call witnesses");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("mixed type/size field substitutions validate");
    assert_eq!(
        lowered.monomorphizations.len(),
        4,
        "one host helper, two fill extents, one identity"
    );
}

#[test]
fn mir_generic_call_with_indexed_list_element_lowers_and_validates() {
    let source = r#"
functio identitas<T>(T x) → T {
    redde x
}

incipit {
    sit lista<textus> verba ← ["creata"]
    sit textus verbum ← identitas(verba![0])
    nota verbum
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("indexed list element generic call validates");
}

#[test]
fn mir_generic_monomorphization_deduplicates_and_rewrites_direct_calls() {
    let source = r#"
functio identitas<T>(T x) → T {
    redde x
}

incipit {
    sit _ a ← identitas<textus>("creata")
    sit _ b ← identitas<textus>("iterum")
    sit _ c ← identitas<signatus>(7)
    nota a
    nota b
    nota c
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 2);
    let textus_instance = lowered.monomorphizations[0].function;
    let numerus_instance = lowered.monomorphizations[1].function;
    assert_ne!(textus_instance, numerus_instance);

    let direct_calls = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { callee: MirCallee::Function(id), .. } => Some(*id),
            MirStatementKind::Call { callee: MirCallee::Definition { .. }, .. } => {
                panic!("generic definition callee leaked after monomorphization")
            }
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(
        direct_calls
            .iter()
            .filter(|id| **id == textus_instance)
            .count(),
        2
    );
    assert_eq!(
        direct_calls
            .iter()
            .filter(|id| **id == numerus_instance)
            .count(),
        1
    );
    let types = lowered.validated.validation().types.as_table();
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .all(|function| {
                function
                    .params
                    .iter()
                    .all(|param| !type_contains_param(types, param.ty.semantic_id()))
                    && function
                        .locals
                        .iter()
                        .all(|local| !type_contains_param(types, local.ty.semantic_id()))
                    && function
                        .temps
                        .iter()
                        .all(|temp| !type_contains_param(types, temp.ty.semantic_id()))
                    && !type_contains_param(types, function.return_ty.semantic_id())
            })
    );
}

// ──────────────────────────────────────────────────────────────────────
// 4A — magnitudo shape params monomorphize at concrete call sites.
// ──────────────────────────────────────────────────────────────────────

#[test]
fn monomorphized_device_instance_carries_copied_template_metadata() {
    let unit = analyze(
        r"
@ nucleum
@ publica
functio duplum<T>(T x) → T {
    redde x
}

incipit {
    sit signatus v ← duplum<signatus>(7)
    nota v
}
",
    );
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 1);
    let instance_id = lowered.monomorphizations[0].function;
    let instance = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == instance_id)
        .expect("monomorphized instance in program");
    let template = lowered
        .generic_templates
        .iter()
        .find(|template| template.source == instance.source)
        .expect("generic template survives lowering");

    let template_row = lowered
        .device_function_metadata
        .get(&template.id)
        .expect("template device metadata row still present (copy, not move)");
    let instance_row = lowered
        .device_function_metadata
        .get(&instance_id)
        .expect("instance carries the copied device metadata row");

    assert_eq!(
        instance_row.identity.parent, instance_id,
        "instance row parent is the instance id"
    );
    assert_eq!(instance_row.role, template_row.role);
    assert_eq!(instance_row.visibility, template_row.visibility);
    assert_eq!(instance_row.origin, template_row.origin);
    assert_eq!(template_row.identity.parent, template.id, "template row keeps its own parent");
}

/// Every tensor dimension of `ty` (through the type table) is a literal.
fn assert_tensor_dims_literal(types: &TypeTable, ty: MirType) {
    match types.get(ty.semantic_id()) {
        Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Sparse(_, shape) => {
            let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
                panic!("shape is not a rank-n tuple: {shape:?}");
            };
            for dim in dims {
                assert!(
                    matches!(types.get_index(*dim), IndexExpr::Literal(_)),
                    "dimension {dim:?} is not literal after monomorphization"
                );
            }
        }
        _ => {}
    }
}

#[test]
fn mir_generic_shape_params_monomorphize_to_literal_dims() {
    let source = r"
functio add_tensors<magnitudo B, magnitudo D>(tensor<f32, [B, D]> a, tensor<f32, [B, D]> b) → tensor<f32, [B, D]> {
    redde a + b
}

incipit {
    sit tensor<f32, [2, 8]> x ← vacua
    sit tensor<f32, [2, 8]> y ← vacua
    sit tensor<f32, [2, 8]> z ← add_tensors(x, y)
    nota z
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 1);
    let instance_id = lowered.monomorphizations[0].function;

    // The call site rewrites to the concrete instance.
    let direct_calls = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { callee: MirCallee::Function(id), .. } => Some(*id),
            MirStatementKind::Call { callee: MirCallee::Definition { .. }, .. } => {
                panic!("generic definition callee leaked after monomorphization")
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(direct_calls, vec![instance_id]);

    // Instance signature carries concrete shapes: no params remain, and every
    // tensor shape is literal dims.
    let instance = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == instance_id)
        .expect("monomorphized instance exists");
    let types = lowered.validated.validation().types.as_table();
    assert!(
        instance
            .params
            .iter()
            .all(|param| !type_contains_param(types, param.ty.semantic_id()))
    );
    assert!(!type_contains_param(types, instance.return_ty.semantic_id()));
    for param in &instance.params {
        assert_tensor_dims_literal(types, param.ty);
    }
    assert_tensor_dims_literal(types, instance.return_ty);
    // R6 / Q3: the literal instance's sizes were proven at the typed call
    // site, so it carries no runtime shape check at entry or return.
    let shape_checks = instance
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_))
            )
        })
        .count();
    assert_eq!(shape_checks, 0, "a literal instance has no runtime shape check");
}

#[test]
fn mir_generic_shape_params_bind_explicit_natural_type_args() {
    // Size-only generic: explicit NATURAL typeArguments bind magnitudo params.
    // K is declared but absent from argument/return shapes, so D1 witnesses
    // cannot supply it — the call-site list is the only source.
    let source = r"
functio take<magnitudo M, magnitudo K, magnitudo N>(tensor<f32, [M, N]> x) → tensor<f32, [M, N]> {
    redde x
}

incipit {
    sit tensor<f32, [2, 2]> a ← vacua
    sit tensor<f32, [2, 2]> b ← take<magnitudo 2, magnitudo 2, magnitudo 2>(a)
    nota b.longitudo()
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("explicit NATURAL size args must lower");
    assert_eq!(lowered.monomorphizations.len(), 1);
    let shape_args = lowered.monomorphizations[0].key.shape_args.clone();
    assert_eq!(shape_args.len(), 3);
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("explicit NATURAL size-arg monomorphization validates");
    let types = lowered.validated.validation().types.as_table();
    for shape in shape_args {
        assert!(
            matches!(types.get_index(shape), IndexExpr::Literal(_)),
            "explicit NATURAL size arg must bind a literal shape, got {shape:?}"
        );
    }
}

#[test]
fn mir_generic_shape_params_distinct_shapes_produce_distinct_instances() {
    let source = r"
functio add_tensors<magnitudo B, magnitudo D>(tensor<f32, [B, D]> a, tensor<f32, [B, D]> b) → tensor<f32, [B, D]> {
    redde a + b
}

incipit {
    sit tensor<f32, [2, 8]> x ← vacua
    sit tensor<f32, [2, 8]> y ← vacua
    sit tensor<f32, [4, 4]> p ← vacua
    sit tensor<f32, [4, 4]> q ← vacua
    sit tensor<f32, [2, 8]> z ← add_tensors(x, y)
    sit tensor<f32, [4, 4]> r ← add_tensors(p, q)
    nota z
    nota r
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 2);
    let first = lowered.monomorphizations[0].function;
    let second = lowered.monomorphizations[1].function;
    assert_ne!(first, second, "distinct shapes must produce distinct instances");

    // Same shape again deduplicates to the existing instance (2 instances for
    // 3 call sites across two shapes is exercised by the key's shape args).
    let param_ty = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == first)
        .map(|function| function.params[0].ty)
        .expect("instance param");
    assert_tensor_dims_literal(&unit.types, param_ty);
}

#[test]
fn mir_generic_shape_params_same_shape_deduplicates_instances() {
    let source = r"
functio add_tensors<magnitudo B, magnitudo D>(tensor<f32, [B, D]> a, tensor<f32, [B, D]> b) → tensor<f32, [B, D]> {
    redde a + b
}

incipit {
    sit tensor<f32, [2, 8]> x ← vacua
    sit tensor<f32, [2, 8]> y ← vacua
    sit tensor<f32, [2, 8]> p ← vacua
    sit tensor<f32, [2, 8]> q ← vacua
    sit tensor<f32, [2, 8]> z ← add_tensors(x, y)
    sit tensor<f32, [2, 8]> r ← add_tensors(p, q)
    nota z
    nota r
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    assert_eq!(
        lowered.monomorphizations.len(),
        1,
        "two same-shape call sites share one monomorphized instance"
    );
}

#[test]
fn runtime_shape_origins_share_generic_instance_but_keep_call_witnesses() {
    let source = r#"+++
locale = "en"
+++
fn runtime_extent(signed value) → signed {
    return value
}

fn require_extent<size N>(ref tf32[N] value) → signed {
    return 7
}

main {
    let size short ← runtime_extent(2)
    let size long ← runtime_extent(3)
    let list<f32> short_flat ← [1.0, 2.0]
    let list<f32> long_flat ← [3.0, 4.0, 5.0]
    let tf32[short] short_value ← short_flat ↦ tf32[short]
    let tf32[long] long_value ← long_flat ↦ tf32[long]
    print require_extent(short_value)
    print require_extent(long_value)
}
"#;
    let unit = analyze(source);
    let (monomorphizations, program) = {
        let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
            .expect("runtime generic shape origins lower");
        (lowered.monomorphizations.clone(), lowered.validated.program().clone())
    };

    assert_eq!(
        monomorphizations.len(),
        1,
        "runtime values must not split the generic instance key"
    );
    let instance = monomorphizations[0].function;
    let [shape_key] = monomorphizations[0].key.shape_args.as_slice() else {
        panic!("expected one stable runtime shape key");
    };
    assert!(
        matches!(
            unit.types.get_index(*shape_key),
            IndexExpr::Runtime(radix_types::RuntimeExtentId::FunctionParameterAxis { parameter: 0, axis: 0 })
        ),
        "specialization key must use the stable formal tensor axis, got {:?}",
        unit.types.get_index(*shape_key)
    );

    let mut calls_to_instance = Vec::new();
    let mut shape_checks = Vec::new();
    for (function_index, function) in program.functions.iter().enumerate() {
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            match &statement.kind {
                MirStatementKind::Call { callee: MirCallee::Function(target), .. } if *target == instance => {
                    calls_to_instance.push(statement);
                }
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_)) =>
                {
                    shape_checks.push((function_index, call));
                }
                _ => {}
            }
        }
    }
    assert_eq!(
        calls_to_instance.len(),
        2,
        "both runtime origins should call the shared instance"
    );
    // The conversion boundary now emits its own shape checks: each origin
    // keeps three TensorShapeChecks where the from_flat costume folded
    // everything into the call — the callee size-parameter binding, the
    // conversion's extent relations, and the call boundary. Checks group by
    // kind (even index = the short origin, odd = the long origin); the
    // origin identity lives in the checked tensor carriers.
    assert_eq!(
        shape_checks.len(),
        6,
        "each origin keeps its size binding, conversion relations, and boundary check"
    );
    let checks: Vec<_> = shape_checks
        .iter()
        .map(|(_, call)| match &call.intrinsic {
            MirIntrinsic::TensorShapeCheck(check) => check,
            _ => unreachable!(),
        })
        .collect();
    for (short, long) in [(checks[0], checks[1]), (checks[2], checks[3]), (checks[4], checks[5])] {
        assert_eq!(
            short.relations.len(),
            long.relations.len(),
            "both origins check the same extent law"
        );
        for relation in short.relations.iter().chain(long.relations.iter()) {
            // The stable scalar witness guards the physical tensor extent.
            assert!(
                matches!(relation.left, crate::mir::MirShapeExpr::TensorAxis { argument: 0, axis: 0 })
                    && matches!(relation.right, crate::mir::MirShapeExpr::ScalarArgument { .. })
            );
        }
        assert_eq!(
            short.size_bindings.len(),
            long.size_bindings.len(),
            "both origins carry the same binding shape"
        );
        for binding in short.size_bindings.iter().chain(long.size_bindings.iter()) {
            assert_eq!(binding.parameter, 0);
            assert!(matches!(binding.witness, crate::mir::MirShapeExpr::ScalarArgument { .. }));
        }
    }
    assert_ne!(
        shape_checks[0].1.args[0], shape_checks[1].1.args[0],
        "per-call shape guards must read each call's actual tensor carrier"
    );
    assert_ne!(
        shape_checks[2].1.args[1], shape_checks[3].1.args[1],
        "each origin retains its own immutable scalar witness"
    );
    assert_ne!(
        shape_checks[4].1.args[0], shape_checks[5].1.args[0],
        "each origin guards its own destination local at the call boundary"
    );
}

#[test]
fn runtime_return_shape_relations_are_scoped_to_their_result_expression() {
    let mut types = TypeTable::new();
    let formal_axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    let first_result_axis =
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis { expression: 41, axis: 0 }));
    let second_result_axis =
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis { expression: 42, axis: 0 }));
    let first_relation = ShapeRelation {
        left: first_result_axis,
        right: formal_axis,
        span: Span::default(),
        boundary: ShapeRelationBoundary::FunctionReturn,
    };
    let second_relation = ShapeRelation { left: second_result_axis, ..first_relation };

    assert!(super::runtime::shape_relation_applies_to_return(&types, &first_relation, 41,));
    assert!(!super::runtime::shape_relation_applies_to_return(&types, &first_relation, 42,));
    assert!(super::runtime::shape_relation_applies_to_return(&types, &second_relation, 42,));
}

fn assert_literal_shape_arg(types: &TypeTable, shape: crate::semantic::IndexId) {
    match types.get_index(shape) {
        IndexExpr::Literal(_) => {}
        IndexExpr::Tuple(dims) => {
            for dim in dims {
                assert_literal_shape_arg(types, *dim);
            }
        }
        other => panic!("nested monomorphization key kept symbolic shape {other:?}"),
    }
}

#[test]
fn mir_nested_shape_generic_monomorphization_direct_calls_use_concrete_child_keys() {
    let source = r"
functio inner<magnitudo N>(tensor<f32, [N]> x) → tensor<f32, [N]> {
    redde x
}

functio outer<magnitudo N>(tensor<f32, [N]> x) → tensor<f32, [N]> {
    redde inner(x)
}

incipit {
    sit tensor<f32, [4]> a ← vacua
    sit tensor<f32, [4]> b ← vacua
    sit tensor<f32, [8]> c ← vacua
    sit tensor<f32, [4]> first ← outer(a)
    sit tensor<f32, [4]> duplicate ← outer(b)
    sit tensor<f32, [8]> distinct ← outer(c)
    nota first
    nota duplicate
    nota distinct
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("nested generic lowering succeeds");

    assert_eq!(
        lowered.monomorphizations.len(),
        4,
        "outer and inner each form one deduplicated instance per concrete shape"
    );
    let mut instances_per_source = std::collections::HashMap::new();
    for monomorphization in &lowered.monomorphizations {
        assert_eq!(monomorphization.key.shape_args.len(), 1);
        assert_literal_shape_arg(
            lowered.validated.validation().types.as_table(),
            monomorphization.key.shape_args[0],
        );
        *instances_per_source
            .entry(monomorphization.key.source)
            .or_insert(0usize) += 1;
    }
    assert_eq!(instances_per_source.len(), 2);
    assert!(instances_per_source.values().all(|count| *count == 2));
}

#[test]
fn mir_nested_shape_generic_monomorphization_try_calls_use_concrete_child_keys() {
    let source = r"
functio inner<magnitudo N>(tensor<f32, [N]> x) → tensor<f32, [N]> ⇥ textus {
    redde x
}

functio outer<magnitudo N>(tensor<f32, [N]> x) → tensor<f32, [N]> ⇥ textus {
    redde inner(x)
}

incipit {
    sit tensor<f32, [4]> x ← vacua
    fac {
        sit tensor<f32, [4]> y ← outer(x)
        nota y
    } cape err {
        nota err
    }
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("nested failable generic lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 2);
    for monomorphization in &lowered.monomorphizations {
        assert_eq!(monomorphization.key.shape_args.len(), 1);
        assert_literal_shape_arg(
            lowered.validated.validation().types.as_table(),
            monomorphization.key.shape_args[0],
        );
    }
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .all(|function| {
                function.blocks.iter().all(|block| {
                    !matches!(
                        block.terminator.kind,
                        MirTerminatorKind::TryCall { callee: MirCallee::Definition { .. }, .. }
                    )
                })
            })
    );
}

#[test]
fn mir_nested_shape_generic_monomorphization_still_rejects_truly_unbound_child() {
    let source = r"
functio inner<magnitudo N>() → signatus {
    redde 1
}

functio outer<magnitudo N>(tensor<f32, [N]> x) → signatus {
    redde inner()
}

incipit {
    sit tensor<f32, [4]> x ← vacua
    sit signatus value ← outer(x)
    nota value
}
";
    // GPD-2: `inner<magnitudo N>` declares a size param its own signature
    // shapes never mention. The declared sort is authoritative (no
    // shape-occurrence derivation), so the unbound child fails closed at
    // analysis with SEM014 instead of surfacing an unresolved param at MIR
    // lowering.
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let Err(errors) = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) else {
        panic!("unbound child shape must fail closed")
    };
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::CannotInferSizeParam)
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "param" && arg.value == "N")
        }),
        "expected CannotInferSizeParam for N, got {errors:?}"
    );
}

// ──────────────────────────────────────────────────────────────────────
// Shader stage identity (MirKernelShaderStage) assigned during HIR→MIR
// lowering. Kernel metadata selects Compute; graphics stages are supplied by
// stage bindings. MirDeviceRole stays compute-only (Kernel/Device).
// ──────────────────────────────────────────────────────────────────────
