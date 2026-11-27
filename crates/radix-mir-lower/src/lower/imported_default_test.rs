//! Imported callable default-argument lowering pins.
//!
//! Package-linked callees have synthetic definition ids that are not present
//! in the caller unit's parameter map. These tests ensure the imported metadata
//! supplies omitted defaults and bare optional values while preserving explicit
//! call-site arguments.

use super::*;
use radix_hir::HirId;

const WITH_DEFAULT: DefId = DefId(21);
const BARE_OPTIONAL: DefId = DefId(22);

struct Fixture {
    types: TypeTable,
    interner: Interner,
    numerus: TypeId,
}

impl Fixture {
    fn new() -> Self {
        let types = TypeTable::new();
        let numerus = types.primitive(Primitive::Numerus);
        let interner = Interner::new();
        Self { types, interner, numerus }
    }

    fn literal(&self, value: u64, id: u32) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
            ty: Some(self.numerus),
            span: Span::default(),
        }
    }

    fn builder(&self) -> FunctionBuilder<'_> {
        let mut imported_function_params = FxHashMap::default();
        imported_function_params.insert(
            WITH_DEFAULT,
            vec![ImportedCallableParam { ty: None, optional: true, default: Some(self.literal(5, 1)) }],
        );
        imported_function_params.insert(
            BARE_OPTIONAL,
            vec![ImportedCallableParam { ty: None, optional: true, default: None }],
        );
        let mut builder = FunctionBuilder::new(&self.types);
        builder.context = FunctionBuilderContext {
            interner: Some(&self.interner),
            imported_function_params: Arc::new(imported_function_params),
            ..FunctionBuilderContext::empty()
        };
        builder
    }
}

#[test]
fn imported_default_fills_the_omitted_argument() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();

    let lowered = builder.lower_direct_call_args(WITH_DEFAULT, &[], Span::default());

    assert_eq!(
        lowered,
        Some(vec![MirOperand::Constant(MirConstant::Int(5))]),
        "the imported default expression fills the omitted position",
    );
}

#[test]
fn imported_default_nil_for_bare_optional() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();

    let lowered = builder.lower_direct_call_args(BARE_OPTIONAL, &[], Span::default());

    assert_eq!(
        lowered,
        Some(vec![MirOperand::Constant(MirConstant::Nil)]),
        "an imported optional parameter without a default lowers to nil",
    );
}

#[test]
fn imported_default_explicit_argument_wins() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();
    let span = Span::default();
    let args = [HirCallArg { name: None, spread: false, marker: None, expr: fixture.literal(1, 2), span }];

    let lowered = builder.lower_direct_call_args(WITH_DEFAULT, &args, span);

    assert_eq!(
        lowered,
        Some(vec![MirOperand::Constant(MirConstant::Int(1))]),
        "an explicit call argument takes precedence over the imported default",
    );
}

#[test]
fn imported_generic_optional_tensor_instantiates_omitted_placeholder() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Fractus, radix_types::NumericWidth::F32);
    let interner = Interner::new();
    let size_sym = Symbol(2);
    let param_n = types.intern_index(radix_types::IndexExpr::Param(size_sym));
    let param_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![param_n]));
    let formal_tensor = types.intern(Type::Tensor(f32_ty, param_shape));

    let lit_four = types.intern_index(radix_types::IndexExpr::Literal(4));
    let concrete_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![lit_four]));
    let concrete_tensor = types.intern(Type::Tensor(f32_ty, concrete_shape));

    let mut imported_function_params = FxHashMap::default();
    imported_function_params.insert(
        BARE_OPTIONAL,
        vec![
            ImportedCallableParam { ty: Some(formal_tensor), optional: false, default: None },
            ImportedCallableParam { ty: Some(formal_tensor), optional: true, default: None },
        ],
    );
    let mut builder = FunctionBuilder::new(&types);
    builder.context = FunctionBuilderContext {
        interner: Some(&interner),
        imported_function_params: Arc::new(imported_function_params),
        ..FunctionBuilderContext::empty()
    };

    let arg_expr = HirExpression {
        id: radix_hir::HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        span: Span::default(),
        ty: Some(concrete_tensor),
    };
    let args = [HirCallArg { name: None, spread: false, marker: None, expr: arg_expr, span: Span::default() }];

    let lowered = builder
        .lower_direct_call_args(BARE_OPTIONAL, &args, Span::default())
        .expect("an imported omitted generic optional tensor lowers");

    assert_eq!(lowered.len(), 2);
    let MirOperand::Temp(temp) = lowered[1] else {
        panic!(
            "expected materialized temp for imported omitted optional tensor, got {:?}",
            lowered[1]
        );
    };
    let slot = builder
        .temps
        .iter()
        .find(|candidate| candidate.id == temp)
        .unwrap_or_else(|| panic!("the omitted argument temp {temp:?} is declared"));
    assert_eq!(
        slot.ty.semantic_id(),
        concrete_tensor,
        "imported omitted optional tensor must instantiate to tensor<f32, [4]>",
    );
}
