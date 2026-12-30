#![cfg(feature = "private-tests")]
//! Literal arguments passed to bare `unsigned` parameters must materialize
//! with the `unsigned` carrier and pass MIR validation even when `u64` is absent
//! from the type table, without weakening call-argument validation.

use super::byte_slice_view_pipeline_test::with_lowered_case;
use super::*;
use radix_mir::{MirInterner, MirLocal, MirParam, MirParamMode, validate_program};
use radix_semantic::PassConfig;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_target::Target;

fn build_synthetic_unsigned_call_program(types: &mut TypeTable, arg: MirOperand, arg_ty: MirType) -> MirProgram {
    let unsigned_ty = MirType::semantic(types.primitive(Primitive::Unsigned));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let callee_id = MirFunctionId(1);
    let caller_id = MirFunctionId(0);
    let param = MirParam {
        local: MirLocalId(0),
        name: None,
        ty: unsigned_ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let arg_local = MirLocal { id: MirLocalId(0), name: None, ty: arg_ty, mutable: false, span: Span::default() };
    let callee = MirFunction {
        id: callee_id,
        source: None,
        name: None,
        params: vec![param],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: unsigned_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let caller = MirFunction {
        id: caller_id,
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![arg_local],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(callee_id),
                    args: vec![arg],
                },
                span: Span::default(),
            }],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: Span::default() },
            span: Span::default(),
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    MirProgram { functions: vec![caller, callee] }
}

fn validate_errors(program: &MirProgram, types: &TypeTable) -> Vec<String> {
    let interner = Interner::new();
    let mut context = MirValidationContext::new(types);
    context.interner = MirInterner::Borrowed(&interner);
    validate_program(program, &context)
        .expect_err("expected MIR validation failure")
        .into_iter()
        .map(|error| error.message)
        .collect()
}

#[test]
fn unsigned_literal_call_arguments_lower_and_validate() {
    let source = "\
class Counter {
    let unsigned v = 0

    fn add(unsigned n) → unsigned {
        return self.v + n
    }
}

fn take(unsigned n) → unsigned {
    return n
}

fn take_generic<T>(T x, unsigned n) → T {
    return x
}

fn take_opt(unsigned ∪ none n) → unsigned {
    return n ⁇ 0
}

fn exercise() → unsigned {
    let unsigned a ← take(1)
    let unsigned b ← take(0)
    let unsigned c ← take(18446744073709551615)
    let unsigned d ← take(a)
    let unsigned e ← take_generic(b, 1)
    let unsigned f ← take_generic(b, 0)
    let unsigned g ← take_opt(1)
    let Counter ctr ← Counter { v ← 10 }
    let unsigned h ← ctr.add(5)
    let unsigned i ← ctr.add(0)
    return c + d + e + f + g + h + i
}

main {
    let unsigned total ← exercise()
}
";
    with_lowered_case(source, "en", false, |program, types| {
        assert!(
            types
                .find_sized_numeric(Primitive::Int, NumericWidth::U64)
                .is_none(),
            "test must exercise bare `unsigned` without `u64` interned in the type table"
        );
        let unsigned_ty = MirType::semantic(types.primitive(Primitive::Unsigned));
        let mut materialized_uints = Vec::new();
        for function in &program.functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    let MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Temp(_), projections },
                        value:
                            MirValue { ty, kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(v))), .. },
                    } = &statement.kind
                    else {
                        continue;
                    };
                    if projections.is_empty() && *ty == unsigned_ty {
                        materialized_uints.push(*v);
                    }
                }
            }
        }
        for expected in [0, 1, 5, u64::MAX] {
            assert!(
                materialized_uints.contains(&expected),
                "expected unsigned-typed temp for literal {expected}, got {materialized_uints:?}"
            );
        }
    });

    // Call-argument validation must still reject a `signatus` place passed to `unsigned`.
    let mut types = TypeTable::new();
    let signed_ty = MirType::semantic(types.primitive(Primitive::Int));
    let mismatch_program =
        build_synthetic_unsigned_call_program(&mut types, MirOperand::Place(MirPlace::local(MirLocalId(0))), signed_ty);
    let errors = validate_errors(&mismatch_program, &types);
    assert!(
        errors
            .iter()
            .any(|error| error.contains("call argument type mismatch (arg 0: expected insignatus, got signatus)")),
        "expected call argument type mismatch for signed local passed to unsigned, got {errors:?}"
    );

    // Negative integer constants must remain rejected by `unsigned` call-argument validation.
    let mut types = TypeTable::new();
    let signed_ty = MirType::semantic(types.primitive(Primitive::Int));
    let neg_program =
        build_synthetic_unsigned_call_program(&mut types, MirOperand::Constant(MirConstant::Int(-1)), signed_ty);
    let errors = validate_errors(&neg_program, &types);
    assert!(
        errors
            .iter()
            .any(|error| error.contains("call argument type mismatch")),
        "expected call argument type mismatch for negative constant passed to unsigned, got {errors:?}"
    );

    // Semantic analysis must still reject negative literals passed to `unsigned` parameters.
    let neg_source = "\
fn take(unsigned n) → unsigned {
    return n
}

main {
    let unsigned x ← take(-1)
}
";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(neg_source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().expect("program"), &config, &mut parsed.interner);
    assert!(
        analysis
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id.is_some_and(|id| id.code() == "E1069")),
        "expected E1069 for negative literal passed to unsigned, got {:?}",
        analysis.diagnostics
    );
}
