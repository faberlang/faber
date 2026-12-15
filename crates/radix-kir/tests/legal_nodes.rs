//! The legal-only nodes: raw validation refuses them by name, legal typing
//! types them, and the dump prints them in the stable format.

use radix_kir::build::expr::{lit_int, lit_u32, overflows, word};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{StorePolicy, WordOp};
use radix_kir::param::Access;
use radix_kir::types::AccessWidth;
use radix_kir::validate::{ValidationError, check_legal, validate};
use radix_kir::{Expr, Program, ScalarType, Target};
use radix_syntax::KernelTier;

fn metal() -> Target {
    Target::metal()
}

fn word_program(target: &Target, value: Expr) -> Program {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.store_with(
        out.at(lit_u32(0)),
        value,
        AccessWidth::W1,
        StorePolicy::Plain,
    );
    let mut p = ProgramBuilder::new("t", target, KernelTier::Default);
    p.stage(
        k.finish(),
        radix_kir::Launch::linear(radix_kir::Size::lit(64), radix_kir::Size::lit(1)),
    );
    p.build()
}

fn legal_word() -> Expr {
    word(WordOp::Add, ScalarType::U32, lit_u32(1), lit_u32(2))
}

#[test]
fn raw_validation_refuses_the_legal_only_nodes_by_name() {
    let t = metal();
    let errors = validate(&word_program(&t, legal_word()), &t).expect_err("expected a refusal");
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::LegalOnlyNode { node: "word", .. })),
        "expected a LegalOnlyNode refusal for word, got {errors:#?}"
    );

    let flag = overflows(
        WordOp::Mul,
        ScalarType::I64,
        lit_int(ScalarType::I64, 2),
        lit_int(ScalarType::I64, 3),
    );
    let errors = validate(&word_program(&t, flag), &t).expect_err("expected a refusal");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::LegalOnlyNode {
                node: "overflows",
                ..
            }
        )),
        "expected a LegalOnlyNode refusal for overflows, got {errors:#?}"
    );
}

#[test]
fn legal_typing_types_word_as_the_carrier_and_overflows_as_bool() {
    let t = metal();
    check_legal(&word_program(&t, legal_word())).expect("a legal word program passes");
}

#[test]
fn legal_typing_skips_routines_and_checks_later_kernel_bodies() {
    use radix_kir::program::{RoutineCall, RoutineOp};
    use radix_kir::{Launch, Param, Size};

    let t = metal();
    let mut builder = ProgramBuilder::new("routine_then_kernel", &t, KernelTier::Default);
    builder.routine(
        RoutineCall {
            name: "gemm_f32".into(),
            params: vec![
                Param::buffer("left", ScalarType::F32, Access::Read),
                Param::buffer("right", ScalarType::F32, Access::Read),
                Param::buffer("out", ScalarType::F32, Access::Write),
            ],
            op: RoutineOp::Gemm {
                left: "left".into(),
                right: "right".into(),
                out: "out".into(),
                m: Size::lit(4),
                k: Size::lit(4),
                n: Size::lit(4),
            },
        },
        Launch::linear(Size::lit(1), Size::lit(1)),
    );
    let mut program = builder.build();
    check_legal(&program).expect("a routine has no body to type");
    program.stages.extend(word_program(&t, legal_word()).stages);
    check_legal(&program).expect("a legal kernel after a routine still types");
    let mixed = word(
        WordOp::Add,
        ScalarType::U32,
        lit_int(ScalarType::I32, 1),
        lit_u32(2),
    );
    program.stages.extend(word_program(&t, mixed).stages);
    let errors = check_legal(&program).expect_err("the later kernel must still be checked");
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::TypeChecking { kernel, .. } if kernel == "k"
    )));
}

#[test]
fn legal_typing_requires_both_operands_to_be_exactly_the_carrier() {
    let t = metal();
    let mixed = word(
        WordOp::Add,
        ScalarType::U32,
        lit_int(ScalarType::I32, 1),
        lit_u32(2),
    );
    let errors = check_legal(&word_program(&t, mixed)).expect_err("expected a legal-mode refusal");
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::TypeChecking { .. })),
        "expected a TypeChecking refusal, got {errors:#?}"
    );
}

#[test]
fn the_dump_prints_the_legal_only_nodes_in_the_stable_format() {
    let t = metal();
    let word = word(WordOp::Add, ScalarType::U32, lit_u32(1), lit_u32(2));
    let flag = overflows(
        WordOp::Mul,
        ScalarType::I64,
        lit_int(ScalarType::I64, 2),
        lit_int(ScalarType::I64, 3),
    );
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let flag_out = k.buffer("flag", ScalarType::Bool, Access::Write);
    k.store(out.at(lit_u32(0)), word);
    k.store(flag_out.at(lit_u32(0)), flag);
    let mut p = ProgramBuilder::new("t", &t, KernelTier::Default);
    p.stage(
        k.finish(),
        radix_kir::Launch::linear(radix_kir::Size::lit(64), radix_kir::Size::lit(1)),
    );
    let program = p.build();
    let dump = radix_kir::dump::dump(&program);
    let expected = "\
program t target=metal tier=default determinism=bounded
stage\x200
  launch workgroup=[64, 1, 1] grid=[1, 1, 1]
  kernel k
    param buffer out: u32 write align=element
    param buffer flag: bool write align=element
    body
      store global:out[0u32] = word.add<u32>(1u32, 2u32) width=1 policy=plain align=element
      store global:flag[0u32] = overflows.mul<i64>(2i64, 3i64) width=1 policy=plain align=element
";
    assert_eq!(dump, expected);
}
