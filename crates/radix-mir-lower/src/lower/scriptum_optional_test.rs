//! Optional-result template lowering pins for returns, local stores, and call arguments.
//!
//! `format_string` has a plain-string MIR contract even when analyzed HIR gives the template an
//! optional expected type. These tests preserve the old validator failure and validate each
//! optional destination path without relaxing that intrinsic contract.

use super::*;
use radix_hir::{HirCallArg, HirId};
use radix_mir::validate::{MirInterner, MirValidationContext, validate_program};
use radix_mir::{MirBlock, MirCallee, MirFunction, MirLocal, MirParam, MirProgram, MirStatementKind, MirTerminator};

struct Fixture {
    types: TypeTable,
    interner: Interner,
    textus: TypeId,
    numerus: TypeId,
    optional_textus: TypeId,
    template: Symbol,
}

impl Fixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let textus = types.primitive(Primitive::Textus);
        let numerus = types.primitive(Primitive::Numerus);
        let optional_textus = types.option(textus);
        let mut interner = Interner::new();
        let template = interner.intern("§");
        Self { types, interner, textus, numerus, optional_textus, template }
    }

    fn builder(&self) -> FunctionBuilder<'_> {
        let mut builder = FunctionBuilder::new(&self.types);
        builder.context = FunctionBuilderContext { interner: Some(&self.interner), ..FunctionBuilderContext::empty() };
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        builder
    }

    fn argument(&self) -> HirExpression {
        HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
            ty: Some(self.numerus),
            span: Span::default(),
        }
    }

    fn template_expr(&self) -> HirExpression {
        HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Scriptum(self.template, vec![self.argument()]),
            ty: Some(self.optional_textus),
            span: Span::default(),
        }
    }

    fn function(
        &self,
        id: u32,
        builder: &FunctionBuilder<'_>,
        locals: Vec<MirLocal>,
        extra_statements: Vec<radix_mir::MirStatement>,
        return_value: Option<MirOperand>,
        return_ty: TypeId,
    ) -> MirFunction {
        let mut statements = builder.blocks[0].statements.clone();
        statements.extend(extra_statements);
        MirFunction {
            id: MirFunctionId(id),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps: builder.temps.clone(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator { kind: MirTerminatorKind::Return(return_value), span: Span::default() },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(return_ty),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }
    }

    fn validate(&self, program: &MirProgram) -> Result<(), Vec<radix_mir::validate::MirValidationError>> {
        let mut context = MirValidationContext::new(&self.types);
        context.interner = MirInterner::Borrowed(&self.interner);
        validate_program(program, &context)
    }
}

#[test]
fn optional_template_return_formats_as_textus_before_wrapping_and_validates() {
    let fixture = Fixture::new();

    // This is the exact validator failure previously surfaced as
    // `error[PKG001:invalid_mir_format_string_runtime_call_does_not_return_textus]`.
    let mut old_builder = fixture.builder();
    let old_result = old_builder.runtime_call_value(
        MirIntrinsic::FormatString { template: fixture.template },
        vec![MirOperand::Constant(MirConstant::Int(5))],
        MirType::semantic(fixture.optional_textus),
        Span::default(),
    );
    let old_mir = MirProgram {
        functions: vec![fixture.function(
            0,
            &old_builder,
            Vec::new(),
            Vec::new(),
            Some(old_result),
            fixture.optional_textus,
        )],
    };
    let old_errors = fixture
        .validate(&old_mir)
        .expect_err("the former destination type is invalid");
    let old_issue_slugs = old_errors
        .iter()
        .map(|error| {
            let detail = error
                .issue
                .strip_prefix("mir_validation_")
                .unwrap_or(error.issue.as_str());
            mir_lower_issue("invalid_mir", detail)
        })
        .collect::<Vec<_>>();
    assert!(
        old_errors
            .iter()
            .any(|error| { error.issue == "mir_validation_format_string_runtime_call_does_not_return_textus" }),
        "the validator exposes the stable format-string result issue"
    );
    assert!(
        old_issue_slugs.contains(&"invalid_mir_format_string_runtime_call_does_not_return_textus".to_owned()),
        "the stable validator issue maps to the recorded MIR issue slug"
    );

    let mut builder = fixture.builder();
    let expr = fixture.template_expr();
    let result = builder
        .lower_scriptum(
            fixture.template,
            match &expr.kind {
                HirExpressionKind::Scriptum(_, args) => args,
                _ => unreachable!("fixture expression is a template"),
            },
            &expr,
        )
        .expect("the optional template lowers");
    assert!(
        builder.errors.is_empty(),
        "template lowering has no errors: {:?}",
        builder.errors
    );
    assert!(
        builder.blocks[0]
            .statements
            .iter()
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::FormatString { .. })
                        && call.return_ty == MirType::semantic(fixture.textus)
            )),
        "the format intrinsic keeps its plain-string result type"
    );
    let mir = MirProgram {
        functions: vec![fixture.function(0, &builder, Vec::new(), Vec::new(), Some(result), fixture.optional_textus)],
    };
    fixture
        .validate(&mir)
        .expect("plain-string format followed by Some validates");
}

#[test]
fn optional_template_local_destination_validates() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();
    let expr = fixture.template_expr();
    builder
        .lower_expr_to_destination(
            &expr,
            MirPlace::local(MirLocalId(0)),
            MirType::semantic(fixture.optional_textus),
        )
        .expect("the template initializes its optional local");
    assert!(
        builder.errors.is_empty(),
        "local initialization has no errors: {:?}",
        builder.errors
    );

    let local = MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: MirType::semantic(fixture.optional_textus),
        mutable: false,
        span: Span::default(),
    };
    let mir = MirProgram {
        functions: vec![fixture.function(
            0,
            &builder,
            vec![local],
            Vec::new(),
            None,
            fixture.types.primitive(Primitive::Vacuum),
        )],
    };
    fixture
        .validate(&mir)
        .expect("optional local initialization validates");
}

#[test]
fn optional_template_call_argument_validates_against_parameter() {
    let fixture = Fixture::new();
    let mut builder = fixture.builder();
    let arg =
        HirCallArg { name: None, spread: false, marker: None, expr: fixture.template_expr(), span: Span::default() };
    let lowered = builder
        .lower_hir_call_args(&[arg])
        .expect("template call argument lowers");
    assert_eq!(lowered.len(), 1);
    assert!(
        builder.errors.is_empty(),
        "argument lowering has no errors: {:?}",
        builder.errors
    );
    let call = radix_mir::MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: lowered,
        },
        span: Span::default(),
    };
    let caller = fixture.function(
        0,
        &builder,
        Vec::new(),
        vec![call],
        None,
        fixture.types.primitive(Primitive::Vacuum),
    );
    let optional_ty = MirType::semantic(fixture.optional_textus);
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: optional_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: optional_ty,
            mutable: false,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: Span::default() },
            span: Span::default(),
        }],
        return_ty: MirType::semantic(fixture.types.primitive(Primitive::Vacuum)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    fixture
        .validate(&MirProgram { functions: vec![caller, callee] })
        .expect("optional template argument validates against the optional parameter");
}
