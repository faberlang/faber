//! Access-marked (`ref`/`mut`/`copy`/`own`) call-argument coercion pins (issue #2966).
//!
//! When a temporary value such as a struct literal or constant is passed to an access-marked
//! parameter, MIR lowering must supply an addressable `MirOperand::Place` so validation against
//! unaligned imported signatures (`Ref(Immutable, T)`) agrees with local aligned signatures.

use super::*;
use radix_hir::{HirCallArg, HirId, HirLiteral};
use radix_types::{AccessMarker, FuncSig, ParamType, SemanticParamMode};

#[test]
fn temp_argument_for_ref_definition_param_becomes_temp_place() {
    let mut types = TypeTable::new();
    let struct_def = DefId(10);
    let method_def = DefId(11);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let int_ty = types.primitive(Primitive::Int);
    let mut access_params = FxHashMap::default();
    access_params.insert(method_def, vec![None, Some(struct_ty), None]);

    let mut builder = FunctionBuilder::new(&types);
    builder
        .context
        .frozen_mut()
        .callables
        .function_access_params = access_params;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let receiver_temp = builder.push_temp(MirType::semantic(struct_ty), Span::default());
    let arg_temp = builder.push_temp(MirType::semantic(struct_ty), Span::default());
    let mut lowered_args = vec![
        MirOperand::Temp(receiver_temp),
        MirOperand::Temp(arg_temp),
        MirOperand::Constant(MirConstant::Int(-1)),
    ];
    let hir_args = [
        HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Struct(struct_def, Vec::new()),
                ty: Some(struct_ty),
                span: Span::default(),
            },
            span: Span::default(),
        },
        HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(int_ty),
                span: Span::default(),
            },
            span: Span::default(),
        },
    ];

    builder.coerce_call_args_for_definition(method_def, None, None, &hir_args, &mut lowered_args, 1, Span::default());

    assert_eq!(lowered_args[0], MirOperand::Temp(receiver_temp));
    assert_eq!(lowered_args[1], MirOperand::Place(MirPlace::temp(arg_temp)));
    assert_eq!(lowered_args[2], MirOperand::Constant(MirConstant::Int(-1)));
}

#[test]
fn constant_argument_for_ref_callable_param_materializes_typed_temp_place() {
    let mut types = TypeTable::new();
    let string_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let ref_string = types.access_marker(AccessMarker::Ref, string_ty);
    let callable_ty = types.intern(Type::Func(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType { ty: ref_string, mode: SemanticParamMode::Ref, optional: false, sponte: false }],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_capturing: false,
    }));

    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let mut lowered_args = vec![MirOperand::Constant(MirConstant::String(Symbol(7)))];
    let hir_args = [HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Literal(HirLiteral::String(Symbol(7))),
            ty: Some(string_ty),
            span: Span::default(),
        },
        span: Span::default(),
    }];

    builder.coerce_call_args_for_callable_ty(Some(callable_ty), &hir_args, &mut lowered_args, Span::default());

    let MirOperand::Place(place) = &lowered_args[0] else {
        panic!("expected materialized temp place, got {:?}", lowered_args[0]);
    };
    let MirPlaceBase::Temp(temp_id) = place.base else {
        panic!("expected temp-backed place, got {:?}", place.base);
    };
    assert!(place.projections.is_empty());
    assert_eq!(builder.temps[temp_id.0 as usize].ty, MirType::semantic(string_ty));
}

#[test]
fn omitted_optional_bare_nil_stays_constant_nil_for_ref_param() {
    let mut types = TypeTable::new();
    let struct_def = DefId(12);
    let fn_def = DefId(13);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let option_ty = types.option(struct_ty);
    let mut access_params = FxHashMap::default();
    access_params.insert(fn_def, vec![Some(option_ty)]);

    let mut builder = FunctionBuilder::new(&types);
    builder
        .context
        .frozen_mut()
        .callables
        .function_access_params = access_params;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let mut lowered_args = vec![MirOperand::Constant(MirConstant::Nil)];
    builder.coerce_call_args_for_definition(fn_def, None, None, &[], &mut lowered_args, 0, Span::default());

    assert_eq!(lowered_args[0], MirOperand::Constant(MirConstant::Nil));
}
