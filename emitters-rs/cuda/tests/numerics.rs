//! The numeric policy: contraction follows determinism, `Fma` is explicit,
//! division and square root are correctly rounded at the default tier.

use crate::common::lint::lint;
use crate::common::pointwise::pointwise;
use crate::common::recipes::{self, nvptx};
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{add, div, fma, lit_u32, math1, mul};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::MathFn;
use radix_kir::printer::Printer;
use radix_kir::{Access, Determinism, Expr, KernelTier, Launch, Program, ScalarType, Size};

fn text(program: &Program) -> String {
    let printed = PtxPrinter::nvptx()
        .print(program, &nvptx())
        .expect("prints");
    let text = printed.artifact.text().expect("text").to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    text
}

/// The instruction lines of `text` whose mnemonic starts with `prefix`.
fn lines<'a>(text: &'a str, prefix: &str) -> Vec<&'a str> {
    text.lines()
        .map(str::trim)
        .filter(|l| l.starts_with(prefix))
        .collect()
}

fn multiply_add(x: Expr, z: Expr) -> Expr {
    add(mul(x.clone(), z), x)
}

#[test]
fn a_bounded_program_leaves_multiply_add_open_to_contraction() {
    let text = text(&pointwise(
        KernelTier::Default,
        Determinism::Bounded,
        multiply_add,
    ));
    // No rounding modifier: the rounding is still to nearest even, and
    // `ptxas` may fuse the pair.
    assert_eq!(lines(&text, "mul.f32").len(), 1, "{text}");
    assert_eq!(lines(&text, "add.f32").len(), 1, "{text}");
    assert!(lines(&text, "fma").is_empty(), "{text}");
    assert!(lines(&text, "mul.rn").is_empty() && lines(&text, "add.rn").is_empty());
}

#[test]
fn a_deterministic_program_prints_no_contraction() {
    let text = text(&pointwise(
        KernelTier::Default,
        Determinism::Deterministic,
        multiply_add,
    ));
    // An explicit rounding modifier is never contracted.
    assert_eq!(lines(&text, "mul.rn.f32").len(), 1, "{text}");
    assert_eq!(lines(&text, "add.rn.f32").len(), 1, "{text}");
    assert!(lines(&text, "fma").is_empty(), "{text}");
    assert!(lines(&text, "mul.f32").is_empty() && lines(&text, "add.f32").is_empty());
}

#[test]
fn an_explicit_fma_is_a_fused_operation_in_both() {
    for determinism in [Determinism::Bounded, Determinism::Deterministic] {
        let text = text(&pointwise(KernelTier::Default, determinism, |x, z| {
            fma(x.clone(), z, x)
        }));
        assert_eq!(
            lines(&text, "fma.rn.f32").len(),
            1,
            "{determinism:?}\n{text}"
        );
        assert!(lines(&text, "mul").is_empty() && lines(&text, "add").is_empty());
    }
}

#[test]
fn division_and_square_root_are_correctly_rounded_at_the_default_tier() {
    let text = text(&pointwise(
        KernelTier::Default,
        Determinism::Bounded,
        |x, z| div(math1(MathFn::Sqrt, x), z),
    ));
    assert_eq!(lines(&text, "sqrt.rn.f32").len(), 1, "{text}");
    assert_eq!(lines(&text, "div.rn.f32").len(), 1, "{text}");
    assert!(!text.contains("approx") && !text.contains("ftz"), "{text}");
}

#[test]
fn relaxed_uses_approximate_division_and_square_root_and_flushes_f32() {
    let text = text(&pointwise(
        KernelTier::Relaxed,
        Determinism::Bounded,
        |x, z| div(math1(MathFn::Sqrt, x), z),
    ));
    assert_eq!(lines(&text, "sqrt.approx.ftz.f32").len(), 1, "{text}");
    assert_eq!(lines(&text, "div.approx.ftz.f32").len(), 1, "{text}");
}

#[test]
fn exact_math_functions_print_as_instructions() {
    for (func, opcode) in [
        (MathFn::Abs, "abs.f32"),
        (MathFn::Floor, "cvt.rmi.f32.f32"),
        (MathFn::Ceil, "cvt.rpi.f32.f32"),
        (MathFn::Trunc, "cvt.rzi.f32.f32"),
    ] {
        let text = text(&pointwise(
            KernelTier::Default,
            Determinism::Bounded,
            |x, _| math1(func, x),
        ));
        assert_eq!(lines(&text, opcode).len(), 1, "{func:?}\n{text}");
    }
}

#[test]
fn deterministic_recipes_print_no_contractible_float_instruction() {
    let mut checked = 0;
    for case in recipes::all() {
        if case.program.determinism != Determinism::Deterministic {
            continue;
        }
        let text = text(&case.program);
        for prefix in [
            "add.f32", "sub.f32", "mul.f32", "add.ftz", "mul.ftz", "sub.ftz",
        ] {
            assert!(
                lines(&text, prefix).is_empty(),
                "{} / {}: {prefix}",
                case.recipe,
                case.label
            );
        }
        checked += 1;
    }
    assert!(checked > 20, "only {checked} deterministic programs");
}

#[test]
fn no_recipe_calls_libdevice() {
    for case in recipes::all() {
        let text = text(&case.program);
        assert!(
            !text.contains("__nv_") && !text.contains("libdevice"),
            "{}",
            case.label
        );
        assert!(
            !text.contains(".call") && !text.contains("call "),
            "{}",
            case.label
        );
    }
}

/// A fold's combine step follows determinism like any other contractible
/// instruction. The elements are squared, so the multiply feeding the
/// fold's combine is the pair `ptxas` may fuse into an `fma`: a bounded
/// `Sum` folds its partials with `add.f32` (which may be contracted), a
/// deterministic one with `add.rn.f32` (never contracted).
#[test]
fn a_fold_combine_follows_determinism() {
    let sum_fold = |determinism: Determinism| {
        let mut k = KernelBuilder::new("fold");
        let input = k.buffer("src", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let total = k.fold(
            FoldOp::Sum,
            ScalarType::F32,
            FoldScope::Subgroup,
            FoldOrder::defined(32),
            Size::lit(64),
            |i| mul(input.load(i.clone()), input.load(i)),
        );
        k.store(out.at(lit_u32(0)), total);
        let mut program = ProgramBuilder::new("fold", &nvptx(), KernelTier::Default);
        program.determinism(determinism);
        program.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        program.build()
    };
    let bounded = text(&sum_fold(Determinism::Bounded));
    assert!(lines(&bounded, "mul.f32").len() >= 1, "{bounded}");
    assert!(lines(&bounded, "add.f32").len() >= 1, "{bounded}");
    assert!(lines(&bounded, "mul.rn").is_empty(), "{bounded}");
    assert!(lines(&bounded, "add.rn").is_empty(), "{bounded}");
    let deterministic = text(&sum_fold(Determinism::Deterministic));
    assert!(
        lines(&deterministic, "mul.rn.f32").len() >= 1,
        "{deterministic}"
    );
    assert!(
        lines(&deterministic, "add.rn.f32").len() >= 1,
        "{deterministic}"
    );
    assert!(
        lines(&deterministic, "mul.f32").is_empty(),
        "{deterministic}"
    );
    assert!(
        lines(&deterministic, "add.f32").is_empty(),
        "{deterministic}"
    );
}

#[test]
fn relaxed_multiply_add_obeys_determinism_for_contraction() {
    for (determinism, mul_op, add_op) in [
        (Determinism::Bounded, "mul.ftz.f32", "add.ftz.f32"),
        (
            Determinism::Deterministic,
            "mul.rn.ftz.f32",
            "add.rn.ftz.f32",
        ),
    ] {
        let text = text(&pointwise(KernelTier::Relaxed, determinism, multiply_add));
        assert_eq!(lines(&text, mul_op).len(), 1, "{text}");
        assert_eq!(lines(&text, add_op).len(), 1, "{text}");
        assert!(lines(&text, "fma").is_empty(), "{text}");
    }
}
