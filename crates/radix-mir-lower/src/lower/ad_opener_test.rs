//! `ad` opener conversion source pins for fixed-width integer openers.
//!
//! A route opener typed by its handler's fixed-width parameter (an `i32` handler field)
//! lowers to an untyped `MirConstant::Int` whose MIR carrier is plain `number`. The opener
//! conversion must declare that carrier as its source, because the MIR validator checks the
//! operand against the declared source: a fixed-width declaration is the conversion source
//! type mismatch that once turned a prelaunch throw case into an internal compile error.
//! These tests lower fixed-width and unbounded openers through the real route lowering and
//! validate the produced programs end to end.

use super::*;
use radix_hir::HirId;
use radix_mir::validate::{MirInterner, MirValidationContext, validate_program};
use radix_mir::{MirBlock, MirTerminator, MirTerminatorKind};
use radix_types::{NumericWidth, TypeId};

struct Fixture {
    types: TypeTable,
    interner: Interner,
    numerus: TypeId,
    fixed: TypeId,
    valor: TypeId,
    handle: TypeId,
    route: Symbol,
}

impl Fixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let fixed = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let valor = types.primitive(Primitive::Value);
        let handle = types.primitive(Primitive::String);
        let mut interner = Interner::new();
        let route = interner.intern("numeri:verifica");
        Self { types, interner, numerus, fixed, valor, handle, route }
    }

    fn builder(&self) -> FunctionBuilder<'_> {
        let mut builder = FunctionBuilder::new(&self.types);
        builder.context = FunctionBuilderContext { interner: Some(&self.interner), ..FunctionBuilderContext::empty() };
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        builder
    }

    fn opener(&self, value: u64, ty: TypeId) -> HirExpression {
        HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
            ty: Some(ty),
            span: Span::default(),
        }
    }

    fn ad_expr(&self, opener: &HirExpression) -> HirExpression {
        HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Route { route: self.route, opener: Some(Box::new(opener.clone())) },
            ty: Some(self.handle),
            span: Span::default(),
        }
    }

    fn program(&self, builder: &FunctionBuilder<'_>, result: MirOperand) -> MirProgram {
        MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: Vec::new(),
                temps: builder.temps.clone(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: builder.blocks[0].statements.clone(),
                    terminator: MirTerminator { kind: MirTerminatorKind::Return(Some(result)), span: Span::default() },
                    span: Span::default(),
                }],
                return_ty: MirType::semantic(self.handle),
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span: Span::default(),
            }],
        }
    }

    fn validate(&self, program: &MirProgram) -> Result<(), Vec<radix_mir::validate::MirValidationError>> {
        let mut context = MirValidationContext::new(&self.types);
        context.interner = MirInterner::Borrowed(&self.interner);
        validate_program(program, &context)
    }
}

#[test]
fn fixed_width_opener_conversion_declares_the_constant_carrier_and_validates() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();
    let opener = fixture.opener(2, fixture.fixed);
    let expr = fixture.ad_expr(&opener);
    let handle = builder
        .lower_ad_expr(fixture.route, Some(&opener), &expr)
        .expect("the route with a fixed-width opener lowers");
    assert!(builder.errors.is_empty(), "route lowering has no errors: {:?}", builder.errors);

    let conversion = builder.blocks[0]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Convert(_)) => {
                Some(call)
            }
            _ => None,
        })
        .expect("the opener lowers through a conversion runtime call");
    let MirIntrinsic::Convert(conversion) = &conversion.intrinsic else {
        unreachable!("the statement was selected by its conversion intrinsic");
    };
    assert_eq!(
        conversion.source_ty,
        MirType::semantic(fixture.numerus),
        "the integer constant's plain-number carrier is the declared conversion source"
    );
    assert_eq!(
        conversion.target_ty,
        MirType::semantic(fixture.valor),
        "the opener conversion targets valor"
    );

    let set_opener = builder.blocks[0].statements.iter().any(|statement| {
        matches!(
            &statement.kind,
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::ChannelSetOpener)
                    && call.args.len() == 2
        )
    });
    assert!(set_opener, "the conversion result reaches the opener call");

    fixture
        .validate(&fixture.program(&builder, handle))
        .expect("a fixed-width integer opener validates after lowering");
}

#[test]
fn unbounded_opener_conversion_keeps_validating() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();
    let opener = fixture.opener(0, fixture.numerus);
    let expr = fixture.ad_expr(&opener);
    let handle = builder
        .lower_ad_expr(fixture.route, Some(&opener), &expr)
        .expect("the route with an unbounded opener lowers");
    assert!(builder.errors.is_empty(), "route lowering has no errors: {:?}", builder.errors);
    fixture
        .validate(&fixture.program(&builder, handle))
        .expect("an unbounded integer opener validates after lowering");
}

#[test]
fn fixed_width_source_declaration_is_the_rejected_shape() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();
    let operand = MirOperand::Constant(MirConstant::Int(2));
    let declared = builder.runtime_call_value(
        MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(fixture.fixed),
            target_ty: MirType::semantic(fixture.valor),
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        }),
        vec![operand],
        MirType::semantic(fixture.valor),
        Span::default(),
    );
    let errors = fixture
        .validate(&fixture.program(&builder, declared))
        .expect_err("the operand carrier must match the declared conversion source");
    assert!(
        errors
            .iter()
            .any(|error| { error.issue == "mir_validation_conversion_source_type_mismatch" }),
        "the validator exposes the stable conversion source issue, got {:?}",
        errors
            .iter()
            .map(|error| error.issue.as_str())
            .collect::<Vec<_>>()
    );
}
