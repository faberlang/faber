//! Omitted `sponte` argument lowering pins.
//!
//! A bare `optional` parameter (no `vel` default) omitted at the call site is
//! `nihil`, but the argument still has to validate as the parameter's declared
//! slot. A callee the package linker resolves by MIR function id carries no
//! optional flags — the validator reads that signature from the MIR parameter
//! list alone — so a bare `nil` operand is a call-argument type mismatch. The
//! placeholder therefore lands in a slot of the declared parameter type.

use super::*;

const BARE_OPTIONAL: DefId = DefId(23);

struct Fixture {
    types: TypeTable,
    interner: Interner,
    numerus: TypeId,
}

impl Fixture {
    fn new() -> Self {
        let types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let interner = Interner::new();
        Self { types, interner, numerus }
    }

    fn builder(&self) -> FunctionBuilder<'_> {
        let mut function_params = FxHashMap::default();
        function_params.insert(
            BARE_OPTIONAL,
            vec![context::CallableParamMeta {
                name: Some(Symbol(1)),
                ty: Some(self.numerus),
                mode: HirParamMode::Owned,
                optional: true,
                default: None,
            }],
        );
        let mut builder = FunctionBuilder::new(&self.types);
        builder.context.interner = Some(&self.interner);
        builder.context.body_tables_mut().function_params = function_params;
        builder
    }
}

#[test]
fn omitted_optional_argument_keeps_the_parameter_type() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();

    let lowered = builder
        .lower_direct_call_args(BARE_OPTIONAL, &[], Span::default())
        .expect("an omitted bare-optional argument lowers");

    assert_eq!(lowered.len(), 1, "the omitted position still fills one operand");
    let MirOperand::Temp(temp) = lowered[0] else {
        panic!("the omitted argument is materialized in a typed slot, got {:?}", lowered[0]);
    };
    let slot = builder
        .temps
        .iter()
        .find(|candidate| candidate.id == temp)
        .unwrap_or_else(|| panic!("the omitted argument temp {temp:?} is declared"));
    assert_eq!(
        slot.ty.semantic_id(),
        fixture.numerus,
        "the omitted argument validates as the parameter's declared type",
    );
}

#[test]
fn omitted_generic_optional_tensor_argument_instantiates_to_call_site_shape() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let interner = Interner::new();
    let size_sym = Symbol(2);
    let param_n = types.intern_index(radix_types::IndexExpr::Param(size_sym));
    let param_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![param_n]));
    let formal_tensor = types.intern(Type::Tensor(f32_ty, param_shape));

    let lit_four = types.intern_index(radix_types::IndexExpr::Literal(4));
    let concrete_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![lit_four]));
    let concrete_tensor = types.intern(Type::Tensor(f32_ty, concrete_shape));

    let mut function_params = FxHashMap::default();
    function_params.insert(
        BARE_OPTIONAL,
        vec![
            context::CallableParamMeta {
                name: Some(Symbol(3)),
                ty: Some(formal_tensor),
                mode: HirParamMode::Owned,
                optional: false,
                default: None,
            },
            context::CallableParamMeta {
                name: Some(Symbol(4)),
                ty: Some(formal_tensor),
                mode: HirParamMode::Owned,
                optional: true,
                default: None,
            },
        ],
    );
    let mut builder = FunctionBuilder::new(&types);
    builder.context.interner = Some(&interner);
    builder.context.body_tables_mut().function_params = function_params;

    let arg_expr = HirExpression {
        id: radix_hir::HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        span: Span::default(),
        ty: Some(concrete_tensor),
    };
    let args = [HirCallArg { name: None, spread: false, marker: None, expr: arg_expr, span: Span::default() }];

    let lowered = builder
        .lower_direct_call_args(BARE_OPTIONAL, &args, Span::default())
        .expect("an omitted generic optional tensor argument lowers");

    assert_eq!(lowered.len(), 2);
    let MirOperand::Temp(temp) = lowered[1] else {
        panic!("expected materialized temp for omitted optional tensor, got {:?}", lowered[1]);
    };
    let slot = builder
        .temps
        .iter()
        .find(|candidate| candidate.id == temp)
        .unwrap_or_else(|| panic!("the omitted argument temp {temp:?} is declared"));
    assert_eq!(
        slot.ty.semantic_id(),
        concrete_tensor,
        "omitted optional tensor must instantiate to the caller's concrete tensor<f32, [4]>",
    );
}

#[test]
fn omitted_generic_nullable_optional_tensor_falls_back_to_nil_when_concrete_option_uninterned() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let interner = Interner::new();
    let size_sym = Symbol(2);
    let param_n = types.intern_index(radix_types::IndexExpr::Param(size_sym));
    let param_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![param_n]));
    let formal_tensor = types.intern(Type::Tensor(f32_ty, param_shape));
    let formal_option_tensor = types.intern(Type::Option(formal_tensor));

    let lit_four = types.intern_index(radix_types::IndexExpr::Literal(4));
    let concrete_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![lit_four]));
    let concrete_tensor = types.intern(Type::Tensor(f32_ty, concrete_shape));

    let mut function_params = FxHashMap::default();
    function_params.insert(
        BARE_OPTIONAL,
        vec![
            context::CallableParamMeta {
                name: Some(Symbol(3)),
                ty: Some(formal_tensor),
                mode: HirParamMode::Owned,
                optional: false,
                default: None,
            },
            context::CallableParamMeta {
                name: Some(Symbol(4)),
                ty: Some(formal_option_tensor),
                mode: HirParamMode::Owned,
                optional: true,
                default: None,
            },
        ],
    );
    let mut builder = FunctionBuilder::new(&types);
    builder.context.interner = Some(&interner);
    builder.context.body_tables_mut().function_params = function_params;

    let arg_expr = HirExpression {
        id: radix_hir::HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        span: Span::default(),
        ty: Some(concrete_tensor),
    };
    let args = [HirCallArg { name: None, spread: false, marker: None, expr: arg_expr, span: Span::default() }];

    let lowered = builder
        .lower_direct_call_args(BARE_OPTIONAL, &args, Span::default())
        .expect("omitted generic nullable optional tensor lowers");

    assert_eq!(lowered.len(), 2);
    assert_eq!(
        lowered[1],
        MirOperand::Constant(MirConstant::Nil),
        "when Option<tensor<f32, [4]>> is uninterned, nullable parameter falls back to bare nil instead of leaking callee-local N",
    );
}
