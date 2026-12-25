//! Outlining and caching of host floating-point `power` calls versus inline kernel lowering.

use super::*;
use radix_hir::HirId;
use radix_mir::validate::{MirInterner, MirValidationContext, validate_program};

fn float_literal(value: f64, ty: TypeId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(ty),
        span: Span::default(),
    }
}

fn lower_power_call(
    builder: &mut FunctionBuilder<'_>,
    ty: TypeId,
    base: f64,
    exponent: f64,
    next_id: u32,
) -> MirOperand {
    let receiver = float_literal(base, ty, HirId(next_id));
    let arg = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: float_literal(exponent, ty, HirId(next_id + 1)),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(next_id + 2),
        kind: HirExpressionKind::MethodCall(Box::new(receiver.clone()), Symbol(0), Vec::new(), vec![arg.clone()], None),
        ty: Some(ty),
        span: Span::default(),
    };
    builder
        .lower_fractus_potentia(&receiver, &[arg], &expr)
        .expect("float power lowers")
}

fn caller_function(
    builder: FunctionBuilder<'_>,
    return_ty: MirType,
    result: MirOperand,
) -> (MirFunction, Vec<MirFunction>) {
    let mut builder = builder;
    let synthetics = std::mem::take(&mut builder.synthetics.functions);
    let errors = std::mem::take(&mut builder.errors);
    assert!(errors.is_empty(), "{errors:?}");
    builder.terminate_current(MirTerminatorKind::Return(Some(result)), Span::default());
    let blocks = builder.finish_blocks();
    let caller = MirFunction {
        id: builder.signature.parent_function_id,
        source: None,
        name: None,
        params: builder.storage.params,
        locals: builder.storage.locals,
        temps: builder.temps,
        blocks,
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    (caller, synthetics)
}

fn count_neg_inf_comparisons(function: &MirFunction) -> usize {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    value: MirValue {
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Eq,
                            rhs: MirOperand::Constant(MirConstant::Float(value)),
                            ..
                        },
                        ..
                    },
                    ..
                } if *value == f64::NEG_INFINITY
            )
        })
        .count()
}

fn count_helper_calls(function: &MirFunction) -> Vec<MirFunctionId> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { callee: MirCallee::Function(id), .. } => Some(*id),
            _ => None,
        })
        .collect()
}

fn validate(types: &TypeTable, functions: Vec<MirFunction>) {
    let interner = Interner::new();
    let mut context = MirValidationContext::new(types);
    context.interner = MirInterner::Borrowed(&interner);
    let program = MirProgram { functions };
    validate_program(&program, &context).expect("generated MIR validates");
}

#[test]
fn host_repeated_float_power_calls_share_one_cached_helper() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let _first = lower_power_call(&mut builder, f32_ty, 0.375, 2.5, 1);
    let _second = lower_power_call(&mut builder, f32_ty, 1.5, 2.5, 4);
    let last = lower_power_call(&mut builder, f32_ty, 4.875, 2.5, 7);

    let (caller, synthetics) = caller_function(builder, MirType::semantic(f32_ty), last);
    assert_eq!(synthetics.len(), 1, "all f32 power calls must share one helper");
    assert_eq!(caller.blocks.len(), 1, "host caller must stay free of inline power CFG");

    let helper = &synthetics[0];
    assert!(helper.error_ty.is_none());
    assert!(helper.source.is_none());
    assert!(helper.name.is_none());
    assert_eq!(helper.params.len(), 2);
    assert_eq!(helper.params[0].ty, MirType::semantic(f32_ty));
    assert_eq!(helper.params[1].ty, MirType::semantic(f32_ty));
    assert_eq!(helper.return_ty, MirType::semantic(f32_ty));
    assert_eq!(
        count_neg_inf_comparisons(helper),
        2,
        "expected one y == -inf and one x == -inf comparison"
    );

    let calls = count_helper_calls(&caller);
    assert_eq!(calls, vec![helper.id, helper.id, helper.id]);

    validate(&types, std::iter::once(caller).chain(synthetics).collect());
}

#[test]
fn host_mixed_f32_and_f64_power_calls_emit_distinct_helpers() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let f64_ty = types.primitive(Primitive::Float);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let _a = lower_power_call(&mut builder, f32_ty, 2.0, 2.5, 1);
    let _b = lower_power_call(&mut builder, f64_ty, 2.0, 2.5, 4);
    let _c = lower_power_call(&mut builder, f32_ty, 3.0, 0.5, 7);
    let last = lower_power_call(&mut builder, f64_ty, 3.0, 0.5, 10);

    let (caller, synthetics) = caller_function(builder, MirType::semantic(f64_ty), last);
    assert_eq!(synthetics.len(), 2, "expected one helper for f32 and one for f64");
    assert_eq!(caller.blocks.len(), 1);
    assert_eq!(synthetics[0].return_ty, MirType::semantic(f32_ty));
    assert_eq!(synthetics[1].return_ty, MirType::semantic(f64_ty));

    let f32_id = synthetics[0].id;
    let f64_id = synthetics[1].id;
    assert_ne!(f32_id, f64_id);
    assert_eq!(count_helper_calls(&caller), vec![f32_id, f64_id, f32_id, f64_id]);

    let has_convert = |function: &MirFunction| {
        function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| {
                matches!(
                    &stmt.kind,
                    MirStatementKind::RuntimeCall {
                        call: MirRuntimeCall { intrinsic: MirIntrinsic::Convert(_), .. },
                        ..
                    }
                )
            })
    };
    assert!(has_convert(&synthetics[0]), "host f32 helper widens transcendental path");
    assert!(!has_convert(&synthetics[1]), "f64 helper does not emit width conversions");

    validate(&types, std::iter::once(caller).chain(synthetics).collect());
}

#[test]
fn kernel_float_power_stays_inline() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let mut builder = FunctionBuilder::for_function(
        &types,
        None,
        FunctionBuilderContext::empty(),
        MirFunctionId(0),
        Some(MirDeviceRole::Kernel),
        None,
    );
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let result = lower_power_call(&mut builder, f32_ty, 2.0, 2.5, 1);
    let (caller, synthetics) = caller_function(builder, MirType::semantic(f32_ty), result);

    assert!(synthetics.is_empty(), "kernel power must remain inline");
    assert!(count_helper_calls(&caller).is_empty(), "kernel must not call a power helper");
    assert!(caller.blocks.len() > 1, "kernel power expands its CFG inline");
    assert_eq!(
        count_neg_inf_comparisons(&caller),
        2,
        "expected one y == -inf and one x == -inf comparison"
    );

    validate(&types, vec![caller]);
}
