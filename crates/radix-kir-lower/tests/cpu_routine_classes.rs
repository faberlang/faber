//! The CPU product class list with host routine rows registered leads with the
//! routine class and keeps its guarded fallback behind it, and every class
//! validates and prints for the Clif target. A selection change that admits a
//! routine class the tool phase cannot print — or that drops the fallback it
//! guards — fails here, before the nightly corpus run does.

use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target, validate};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_lower::product::{ProductSpec, RightLayout, build_classes};

const F32: ScalarType = ScalarType::F32;

fn provided() -> Target {
    let mut target = Target::cranelift();
    target.routines = radix_kir::target::accelerate_routines();
    target
}

fn spec(m: u64, k: u64, n: u64) -> ProductSpec {
    ProductSpec {
        name: "product".into(),
        left: ("a".into(), F32),
        right: ("w".into(), F32),
        output: ("y".into(), F32),
        m: Size::lit(m),
        k: Size::lit(k),
        n: Size::lit(n),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout: RightLayout::RowMajor,
        determinism: Determinism::Bounded,
        gemm_extents: Some((("a".into(), 0), ("a".into(), 1), ("w".into(), 1))),
        scaled: None,
        bias: None,
    }
}

fn spec_runtime() -> ProductSpec {
    ProductSpec {
        m: Size::extent("a", 0),
        k: Size::extent("a", 1),
        n: Size::extent("w", 1),
        ..spec(0, 0, 0)
    }
}

fn print_all(name: &str, classes: &[Program], target: &Target) {
    for program in classes {
        validate(program, target)
            .unwrap_or_else(|e| panic!("{name}: {} validate: {e:?}", program.name));
        ClifPrinter
            .print(program, target)
            .unwrap_or_else(|e| panic!("{name}: {} print: {e}", program.name));
    }
}

#[test]
fn routine_class_leads_and_the_fallback_stays_printable() {
    let target = provided();
    for (name, candidate) in [
        ("tiny-linear 4x3x2", spec(4, 3, 2)),
        ("rank-one aggregate 1x4x16", spec(1, 4, 16)),
        ("square 16x16x16", spec(16, 16, 16)),
        ("runtime extents", spec_runtime()),
    ] {
        let classes = build_classes(&candidate, &target, KernelTier::Default)
            .unwrap_or_else(|e| panic!("{name}: build: {e}"));
        assert_eq!(
            classes[0].name, "product.routine_gemm",
            "{name}: the routine class leads"
        );
        assert!(
            classes.len() >= 2,
            "{name}: the guarded fallback stays behind the routine class"
        );
        print_all(name, &classes, &target);
    }
}
