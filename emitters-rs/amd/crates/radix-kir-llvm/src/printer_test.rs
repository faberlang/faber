//! The LLVM KIR printer: its subset prints, everything else is refused by name.

use crate::printer::LlvmPrinter;
use radix_kir::build::expr::{lit_f32, lit_u32, subgroup_lane};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::printer::{BindingSource, PrintError, Printer, RefusalClass};
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};

fn copy_program(target: &Target) -> Program {
    let mut k = KernelBuilder::new("copy");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), lit_f32(1.0));
    let mut p = ProgramBuilder::new("t", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

#[test]
fn a_routine_stage_is_refused_on_both_llvm_targets() {
    use radix_kir::Param;
    use radix_kir::program::{RoutineCall, RoutineOp};
    use radix_kir::target::accelerate_routines;

    for (printer, mut target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        target.routines = accelerate_routines();
        let mut builder = ProgramBuilder::new("routine", &target, KernelTier::Default);
        builder.stage(
            copy_program(&target).stages[0].kernel().unwrap().clone(),
            Launch::linear(Size::lit(1), Size::lit(1)),
        );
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
        let program = builder.build();
        radix_kir::validate(&program, &target).expect("the table admits the routine");
        assert!(matches!(
            printer.print(&program, &target),
            Err(PrintError::RoutineStage { stage: 2, routine, printer: "llvm" })
                if routine == "gemm_f32"
        ));
    }
}

#[test]
fn a_signed_word_intermediate_outside_i64_is_refused_by_capability_name() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::capability::Feature;
    use radix_kir::ir::{ArithOp, Expr};

    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("wide_intermediate");
        let a = k.scalar("a", ScalarType::I64);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let sum = Expr::arith(ArithOp::Add, a, lit_int(ScalarType::I64, 1));
        let value = Expr::arith(ArithOp::Div, sum, lit_int(ScalarType::I64, 2));
        k.store(out.at(lit_u32(0)), value);
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        match printer.print(&p.build(), &target) {
            Err(PrintError::Refused { missing }) => assert!(
                missing
                    .missing
                    .iter()
                    .any(|requirement| requirement.feature == Feature::WideIntegerCarrier),
                "{}: {}",
                target.id,
                missing.render()
            ),
            other => panic!(
                "{}: expected wide-carrier refusal, got {other:?}",
                target.id
            ),
        }
    }
}

#[test]
fn a_program_in_the_subset_prints_on_both_llvm_targets() {
    for (printer, target, define) in [
        (
            LlvmPrinter::nvptx(),
            Target::nvptx_sm80(),
            "define void @kir_copy(",
        ),
        (
            LlvmPrinter::amdgcn_gfx942(),
            Target::amdgcn_gfx942(),
            "define amdgpu_kernel void @kir_copy(",
        ),
    ] {
        assert_eq!(printer.kind(), target.kind);
        let printed = printer.print(&copy_program(&target), &target).unwrap();
        let text = printed.artifact.text().unwrap();
        assert!(text.contains(define), "{text}");
        assert!(text.contains("store float 0x3FF0000000000000"), "{text}");
        assert_eq!(printed.stages[0].entry, "kir_copy");
    }
}

#[test]
fn a_fault_prints_and_binds_the_fault_record() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("copy");
    k.buffer("out", ScalarType::F32, Access::Write);
    k.fault(1, None);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("a fault in a flat launch prints");
    assert!(
        printed.stages[0]
            .bindings
            .iter()
            .any(|binding| binding.source == BindingSource::FaultRecord),
        "{:?}",
        printed.stages[0].bindings
    );
}

/// A FragStore carrying an epilogue must refuse rather than emit a plain store.
#[test]
fn a_fragment_store_epilogue_is_refused_by_name() {
    use radix_kir::{FragEpilogue, FragShape, FragmentSpec};
    let target = Target::nvptx_sm80();
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 16, n: 8, k: 8 },
    };
    let mut k = KernelBuilder::new("frag");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let acc = k.frag_fill(spec, lit_f32(0.0));
    let a = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), false);
    let b = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), false);
    k.tile_mma(spec, a, b, acc);
    k.frag_store_epilogue(acc, out.at(lit_u32(0)), lit_u32(8), FragEpilogue::Silu);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Relaxed);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
    let error = LlvmPrinter::nvptx()
        .print(&p.build(), &target)
        .expect_err("epilogue store must refuse");
    match error {
        PrintError::NotImplemented {
            feature, printer, ..
        } => {
            assert_eq!(printer, "llvm");
            assert!(feature.contains("fragment store epilogue"), "{feature}");
        }
        other => panic!("expected NotImplemented, got {other}"),
    }
}

#[test]
fn a_fault_in_a_launch_with_more_lanes_than_the_record_numbers_is_refused_by_name() {
    let mut target = Target::nvptx_sm80();
    target.max_grid[0] = u64::MAX;
    let mut k = KernelBuilder::new("copy");
    k.buffer("out", ScalarType::F32, Access::Write);
    k.fault(1, None);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(1024), Size::lit(1 << 53)),
    );
    let error = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap_err();
    let PrintError::NotImplemented { feature, .. } = error else {
        panic!("expected NotImplemented, got {error}");
    };
    assert!(feature.contains("fault record"), "{feature}");
}

#[test]
fn a_faulting_launch_with_four_billion_lanes_lowers_with_64_bit_cmpxchg() {
    let target = Target::nvptx_sm80();
    for grid_x in [(1 << 21) - 1, 1 << 21, 1 << 22] {
        let mut k = KernelBuilder::new("copy");
        k.buffer("out", ScalarType::F32, Access::Write);
        k.fault(1, None);
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(
            k.finish(),
            Launch::linear(Size::lit(1024), Size::lit(grid_x)),
        );
        let printed = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap();
        let ir = printed.artifact.text().unwrap();
        assert!(ir.contains("cmpxchg weak ptr addrspace(1)"), "{ir}");
    }
}

#[test]
fn a_construct_outside_the_subset_is_refused_by_name() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("copy");
    k.buffer("out", ScalarType::F32, Access::Write);
    k.bind(radix_kir::build::expr::bit_not(lit_u32(1)));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    assert_eq!(
        LlvmPrinter::nvptx().print(&p.build(), &target).unwrap_err(),
        PrintError::NotImplemented {
            feature: "bitnot (raw-bits types)".into(),
            printer: "llvm",
            issue: "llvm_not_yet".into(),
            class: RefusalClass::NotYet,
        }
    );
}

/// The LLVM printer's not-implemented refusal carries a not-yet diagnostic issue.
#[test]
fn not_implemented_refusals_carry_a_not_yet_issue() {
    let error = PrintError::not_implemented("a construct", "llvm");
    assert_eq!(error.issue(), Some("llvm_not_yet"));
    assert!(
        error
            .issue()
            .is_some_and(|issue| issue.ends_with("_not_yet"))
    );
}

#[test]
fn an_invalid_program_is_refused_as_invalid_first() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("bad");
    k.break_();
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    assert!(matches!(
        LlvmPrinter::nvptx().print(&p.build(), &target),
        Err(PrintError::Invalid(_))
    ));
}

#[test]
fn a_target_of_another_kind_is_not_implemented() {
    let metal = Target::metal();
    let error = LlvmPrinter::nvptx()
        .print(&copy_program(&metal), &metal)
        .unwrap_err();
    assert!(
        matches!(&error, PrintError::NotImplemented { feature, printer: "llvm", .. } if feature.contains("metal")),
        "{error:?}"
    );
    // The NVPTX printer is not the AMDGCN one.
    let amd = Target::amdgcn_gfx942();
    assert!(
        LlvmPrinter::nvptx()
            .print(&copy_program(&amd), &amd)
            .is_err()
    );
}

fn dot_program(target: &Target, align: radix_kir::AlignFact) -> Program {
    use radix_kir::build::expr::{dot, load_wide};
    let mut kernel = KernelBuilder::new("dot");
    let out = kernel.buffer("out", ScalarType::F32, Access::ReadWrite);
    let left = load_wide(out.at(lit_u32(0)), radix_kir::types::AccessWidth::W4, align);
    let right = load_wide(out.at(lit_u32(4)), radix_kir::types::AccessWidth::W4, align);
    let product = kernel.bind(dot(left, right, radix_kir::types::AccessWidth::W4));
    kernel.store(out.at(lit_u32(0)), product);
    let mut program = ProgramBuilder::new("t", target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    program.build()
}

/// `out[0] = lane 0 + lane 3` of a four-wide load bound once.
fn wide_let_program(target: &Target, scalar: ScalarType, align: radix_kir::AlignFact) -> Program {
    use radix_kir::build::expr::{add, convert, extract, load_wide};
    let mut k = KernelBuilder::new("wide");
    let input = k.buffer("in", scalar, Access::Read);
    let out = k.buffer("out", scalar, Access::Write);
    let wide = k.bind(load_wide(
        input.at(lit_u32(0)),
        radix_kir::types::AccessWidth::W4,
        align,
    ));
    k.store(
        out.at(lit_u32(0)),
        convert(add(extract(wide.clone(), 0), extract(wide, 3)), scalar),
    );
    let mut p = ProgramBuilder::new("t", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

#[test]
fn a_bound_wide_load_is_one_vector_load_when_alignment_is_proven_else_scalar_loads() {
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        for (scalar, llvm, align) in [
            (ScalarType::F32, "float", 16),
            (ScalarType::F64, "double", 32),
            (ScalarType::I32, "i32", 16),
            (ScalarType::I64, "i64", 32),
            (ScalarType::U64, "i64", 32),
            (ScalarType::I16, "i16", 8),
            (ScalarType::U16, "i16", 8),
            (ScalarType::I8, "i8", 4),
        ] {
            if scalar == ScalarType::F64 && target.id == Target::amdgcn_gfx942().id {
                continue;
            }
            let aligned = printer
                .print(
                    &wide_let_program(&target, scalar, radix_kir::AlignFact::Bytes(align)),
                    &target,
                )
                .unwrap();
            let text = aligned.artifact.text().unwrap();
            assert_eq!(
                text.matches(&format!("load <4 x {llvm}>")).count(),
                1,
                "{text}"
            );
            assert_eq!(
                text.matches(&format!("extractelement <4 x {llvm}>"))
                    .count(),
                4,
                "{text}"
            );
            let element = printer
                .print(
                    &wide_let_program(&target, scalar, radix_kir::AlignFact::Element),
                    &target,
                )
                .unwrap();
            let text = element.artifact.text().unwrap();
            assert!(!text.contains("<4 x"), "{text}");
            assert_eq!(text.matches(&format!("load {llvm},")).count(), 4, "{text}");
        }
    }
}

#[test]
fn a_wide_bf16_load_widens_each_lane() {
    use radix_kir::build::expr::load_wide;

    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("bf16_wide");
    let input = k.buffer("input", ScalarType::Bf16, Access::Read);
    let _output = k.buffer("output", ScalarType::F32, Access::Write);
    let wide = load_wide(
        input.at(lit_u32(0)),
        radix_kir::types::AccessWidth::W4,
        radix_kir::AlignFact::Element,
    );
    k.bind(wide);
    let mut builder = ProgramBuilder::new("t", &target, KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx()
        .print(&builder.build(), &target)
        .unwrap();
    let text = printed.artifact.text().unwrap();
    assert_eq!(text.matches("load bfloat,").count(), 4, "{text}");
    assert_eq!(text.matches("fpext bfloat").count(), 4, "{text}");
}

/// A wide store gathers the lanes into one vector stored at element
/// alignment; a wide store under a narrowing policy is refused by name.
#[test]
fn a_wide_store_is_one_vector_store_and_a_narrowing_policy_is_refused() {
    use radix_kir::build::expr::load_wide;
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        for (scalar, llvm) in [(ScalarType::F32, "float"), (ScalarType::I32, "i32")] {
            let mut k = KernelBuilder::new("wide");
            let input = k.buffer("in", scalar, Access::Read);
            let out = k.buffer("out", scalar, Access::Write);
            let wide = k.bind(load_wide(
                input.at(lit_u32(0)),
                radix_kir::types::AccessWidth::W4,
                radix_kir::AlignFact::Element,
            ));
            k.store_with(
                out.at(lit_u32(0)),
                wide,
                radix_kir::types::AccessWidth::W4,
                radix_kir::ir::StorePolicy::Plain,
            );
            let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
            p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
            let printed = printer.print(&p.build(), &target).unwrap();
            let text = printed.artifact.text().unwrap();
            assert_eq!(
                text.matches(&format!("store <4 x {llvm}> ")).count(),
                1,
                "{text}"
            );
            assert!(text.contains("align 4"), "{text}");
            assert!(text.contains("insertelement <4 x"), "{text}");
        }
    }
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wide");
    let out = k.buffer("out", ScalarType::I32, Access::ReadWrite);
    let wide = k.bind(load_wide(
        out.at(lit_u32(0)),
        radix_kir::types::AccessWidth::W4,
        radix_kir::AlignFact::Element,
    ));
    k.store_with(
        out.at(lit_u32(4)),
        wide,
        radix_kir::types::AccessWidth::W4,
        radix_kir::ir::StorePolicy::Wrapping,
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let error = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap_err();
    assert!(
        matches!(
            &error,
            PrintError::NotImplemented { feature, .. } if feature == "a wide store under the wrapping policy"
        ),
        "{error:?}"
    );
}

#[test]
fn a_wide_load_from_a_shared_array_keeps_the_shared_address_space_on_every_lane() {
    use radix_kir::build::expr::{extract, load_wide};
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("wide");
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let tile = k.shared("tile", ScalarType::F32, Size::lit(8));
        let wide = k.bind(load_wide(
            tile.at(lit_u32(0)),
            radix_kir::types::AccessWidth::W4,
            radix_kir::AlignFact::Element,
        ));
        k.store(out.at(lit_u32(0)), extract(wide, 3));
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = printer.print(&p.build(), &target).unwrap();
        let text = printed.artifact.text().unwrap();
        assert_eq!(
            text.matches("load float, ptr addrspace(3)").count(),
            4,
            "{text}"
        );
        assert!(!text.contains("load float, ptr addrspace(1)"), "{text}");
    }
}

/// `out[0] = n > 0 && in[0] > 0 ? 1 : (n > 0 ? in[0] : 0)`: a guarded load in
/// the right operand of `And`, in the right operand of `Or`, and in a `Select`
/// arm.
fn guarded_load_program(target: &Target, shape: &str) -> Program {
    use radix_kir::build::expr::{and, gt, or, select};
    let mut k = KernelBuilder::new("guarded");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let guard = gt(lit_u32(1), lit_u32(0));
    let loaded = input.load(lit_u32(0));
    let value = match shape {
        "and" => select(
            and(guard, gt(loaded, lit_f32(0.0))),
            lit_f32(1.0),
            lit_f32(0.0),
        ),
        "or" => select(
            or(guard, gt(loaded, lit_f32(0.0))),
            lit_f32(1.0),
            lit_f32(0.0),
        ),
        _ => select(guard, loaded, lit_f32(0.0)),
    };
    k.store(out.at(lit_u32(0)), value);
    let mut p = ProgramBuilder::new("t", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

#[test]
fn a_load_behind_a_guard_is_evaluated_only_where_the_guard_lets_it() {
    let target = Target::nvptx_sm80();
    for shape in ["and", "or", "select"] {
        let printed = LlvmPrinter::nvptx()
            .print(&guarded_load_program(&target, shape), &target)
            .unwrap();
        let text = printed.artifact.text().unwrap();
        let load = text
            .find("load float, ptr addrspace(1)")
            .unwrap_or_else(|| {
                panic!("{shape}: no load\n{text}");
            });
        // A branch on the guard comes before the load, and the load sits in a
        // block of its own, not in the entry block.
        let branch = text.find("br i1").unwrap_or(usize::MAX);
        assert!(
            branch < load,
            "{shape}: the load is not behind a branch\n{text}"
        );
        let block = text[..load].rfind(":\n").expect("a block label");
        assert!(
            text[block..load].contains('.') && !text[block..load].contains("entry"),
            "{shape}: the load is in the entry block\n{text}"
        );
    }
}

#[test]
fn a_vector_load_from_a_shared_array_reads_a_global_aligned_to_the_vector() {
    use radix_kir::build::expr::{extract, load_wide};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wide");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let tile = k.shared("tile", ScalarType::F32, Size::lit(8));
    let wide = k.bind(load_wide(
        tile.at(lit_u32(0)),
        radix_kir::types::AccessWidth::W4,
        radix_kir::AlignFact::Bytes(16),
    ));
    k.store(out.at(lit_u32(0)), extract(wide, 1));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap();
    assert!(
        text.contains("load <4 x float>, ptr addrspace(3)"),
        "{text}"
    );
    assert!(text.contains("[8 x float] poison, align 16"), "{text}");
}

#[test]
fn mul_hi_prints_for_signed_and_unsigned() {
    use radix_kir::build::expr;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("mulhi");
    let out_s = k.buffer("out_s", ScalarType::I64, Access::Write);
    let out_u = k.buffer("out_u", ScalarType::U64, Access::Write);
    k.store(
        out_s.at(lit_u32(0)),
        expr::mul_hi(
            expr::lit_int(ScalarType::I64, -3),
            expr::lit_int(ScalarType::I64, 7),
        ),
    );
    k.store(
        out_u.at(lit_u32(0)),
        expr::mul_hi(expr::lit_u64(u64::MAX), expr::lit_u64(3)),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap();
    assert!(text.contains("sext i64 "), "{text}");
    assert!(text.contains("zext i64 "), "{text}");
    assert!(text.contains("mul i128 "), "{text}");
    assert!(text.contains("lshr i128 "), "{text}");
    assert!(text.contains("trunc i128 "), "{text}");
}

/// A bool cell is a byte: a shared bool array is declared, addressed and
/// accessed as bytes, not as `i1` cells under `i8` loads and stores.
#[test]
fn a_shared_bool_array_is_laid_out_as_bytes() {
    use radix_kir::build::expr::lit_bool;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("flags");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let flags = k.shared("flags", ScalarType::Bool, Size::lit(8));
    k.store(flags.at(lit_u32(1)), lit_bool(true));
    k.store(
        out.at(lit_u32(0)),
        radix_kir::build::expr::select(flags.load(lit_u32(1)), lit_u32(1), lit_u32(0)),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap();
    assert!(text.contains("[8 x i8] poison"), "{text}");
    assert!(
        text.contains("getelementptr inbounds [8 x i8], ptr addrspace(3)"),
        "{text}"
    );
    assert!(!text.contains("x i1]"), "{text}");
}

/// A bool buffer element is a byte on both device targets: loaded as an `i8`
/// compared with zero, stored as an `i8` holding 0 or 1.
#[test]
fn a_bool_buffer_element_is_a_byte() {
    use radix_kir::build::expr::{not, thread_x};
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("flip");
        let flags = k.buffer("flags", ScalarType::Bool, Access::Read);
        let out = k.buffer("out", ScalarType::Bool, Access::Write);
        k.store(out.at(thread_x()), not(flags.load(thread_x())));
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        let printed = printer.print(&p.build(), &target).unwrap();
        let text = printed.artifact.text().unwrap();
        for needle in [
            "getelementptr inbounds i8, ptr addrspace(1)",
            "load i8, ptr addrspace(1)",
            "icmp ne i8",
            "store i8 ",
        ] {
            assert!(text.contains(needle), "no `{needle}`:\n{text}");
        }
        assert!(!text.contains("i1, ptr"), "{text}");
    }
}

/// A ring add, subtract and multiply run on the 64-bit word, where LLVM's
/// overflow wraps; a narrower operand widens first.
#[test]
fn a_ring_add_sub_and_mul_wrap_on_the_64_bit_word() {
    use radix_kir::build::expr::{convert, lit_int, thread_x};
    use radix_kir::ir::{ArithOp, Expr};
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("ring");
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let z = convert(thread_x(), ScalarType::I64);
        for (at, op) in [
            (0, ArithOp::WrapAdd),
            (1, ArithOp::WrapSub),
            (2, ArithOp::WrapMul),
        ] {
            k.store(
                out.at(lit_u32(at)),
                Expr::arith(op, z.clone(), lit_int(ScalarType::I64, 3)),
            );
        }
        // A 32-bit operand pair widens to the 64-bit word first.
        k.store(
            out.at(lit_u32(3)),
            Expr::arith(ArithOp::WrapMul, thread_x(), thread_x()),
        );
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = printer.print(&p.build(), &target).unwrap();
        let text = printed.artifact.text().unwrap();
        for needle in ["add i64 ", "sub i64 ", "mul i64 ", "zext i32 "] {
            assert!(text.contains(needle), "no `{needle}`:\n{text}");
        }
        assert!(!text.contains(" nsw ") && !text.contains(" nuw "), "{text}");
    }
}

/// A zero divisor and `i64::MIN / -1` are faults the lane lowering writes ahead
/// of the division; the printed quotient is `0` for both, as on Metal and PTX.
#[test]
fn a_signed_quotient_with_no_i64_result_is_zero() {
    use radix_kir::build::expr::{convert, div, lit_int};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("divide");
    let y = k.buffer("y", ScalarType::I64, Access::Write);
    let n = convert(k.extent("y", 0), ScalarType::I64);
    k.store(
        y.at(lit_u32(0)),
        div(lit_int(ScalarType::I64, i64::MIN.into()), n),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap();
    let zero_selects = text
        .lines()
        .filter(|line| line.contains("= select i1") && line.contains(", i64 0, "))
        .count();
    // One for `-x` leaving 64 bits, one for the zero divisor.
    assert_eq!(zero_selects, 2, "{text}");
}

/// A store into a bf16 cell takes an `f32`; an `f64` converts to `f32` first.
#[test]
fn an_f64_store_into_a_bf16_cell_is_refused_by_name() {
    use radix_kir::build::expr::{convert, lit_f64};
    let target = Target::nvptx_sm80();
    let program = |value| {
        let mut k = KernelBuilder::new("narrow");
        let out = k.buffer("out", ScalarType::Bf16, Access::Write);
        k.store(out.at(lit_u32(0)), value);
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        p.build()
    };
    let error = LlvmPrinter::nvptx()
        .print(&program(lit_f64(1.5)), &target)
        .unwrap_err();
    assert!(
        matches!(&error, PrintError::NotImplemented { feature, .. } if feature.contains("f32 first")),
        "{error:?}"
    );
    let two_steps = program(convert(lit_f64(1.5), ScalarType::F32));
    LlvmPrinter::nvptx()
        .print(&two_steps, &target)
        .expect("an f32 stores into a bf16 cell");
}

/// `div_ceil(a, b)` is `a / b` and one for a remainder: `a + b - 1` would wrap
/// for an extent within `b` of 2^32.
#[test]
fn a_ceiling_division_of_sizes_does_not_add_its_operands() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("ceil");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.extent("out", 0);
    let steps = Size::extent("out", 0).div_ceil(Size::lit(4));
    k.for_range(lit_u32(0), lit_u32(100), steps, |k, i| {
        k.store(out.at(i.clone()), i);
    });
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap();
    assert!(text.contains("urem i32"), "{text}");
}

#[test]
fn a_dot_is_one_vector_load_per_operand_when_alignment_is_proven_else_scalar_loads() {
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let aligned = printer
            .print(
                &dot_program(&target, radix_kir::AlignFact::Bytes(16)),
                &target,
            )
            .unwrap();
        let text = aligned.artifact.text().unwrap();
        assert_eq!(text.matches("load <4 x float>").count(), 2, "{text}");
        assert_eq!(
            text.matches("call float @llvm.fma.f32").count(),
            3,
            "{text}"
        );
        let element = printer
            .print(
                &dot_program(&target, radix_kir::AlignFact::Element),
                &target,
            )
            .unwrap();
        let text = element.artifact.text().unwrap();
        assert!(!text.contains("<4 x float>"), "{text}");
        assert_eq!(text.matches("load float,").count(), 8, "{text}");
    }
}

/// A `u64` beside a signed operand compares exactly: a negative signed operand
/// is below every `u64`, so the printed comparison tests the sign and compares
/// the two as unsigned 64-bit values, in either operand order.
#[test]
fn a_u64_compares_exactly_with_a_signed_operand() {
    use radix_kir::build::expr::{lit_int, lit_u64, lt};
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("cmp");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let big = lit_u64(u64::MAX);
    let negative = lit_int(ScalarType::I64, -1);
    k.if_then(lt(big.clone(), negative.clone()), |k| {
        k.store(out.at(lit_u32(0)), lit_u32(1));
    });
    k.if_then(lt(negative, big), |k| {
        k.store(out.at(lit_u32(1)), lit_u32(1));
    });
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::amdgcn_gfx942()
        .print(&p.build(), &target)
        .expect("a u64 beside an i64 prints");
    let text = printed.artifact.text().unwrap();
    // `u < s` holds only for a non-negative `s`; `s < u` holds for a negative one.
    assert!(text.contains("icmp ult i64 "), "{text}");
    assert!(text.contains("icmp slt i64 "), "{text}");
    assert!(text.contains("xor i1 "), "{text}");
    assert!(text.contains("and i1 "), "{text}");
    assert!(text.contains("or i1 "), "{text}");
}

/// `out[0] = op(a[0], b[0])` over `elem` cells into an `out_ty` cell under `policy`.
fn int32_program(
    target: &Target,
    elem: ScalarType,
    out_ty: ScalarType,
    policy: radix_kir::ir::StorePolicy,
    op: impl FnOnce(radix_kir::Expr, radix_kir::Expr) -> radix_kir::Expr,
) -> Program {
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", elem, Access::Read);
    let b = k.buffer("b", elem, Access::Read);
    let out = k.buffer("out", out_ty, Access::Write);
    k.store_with(
        out.at(lit_u32(0)),
        op(a.load(lit_u32(0)), b.load(lit_u32(0))),
        radix_kir::types::AccessWidth::W1,
        policy,
    );
    let mut p = ProgramBuilder::new("t", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

/// A sum, difference, product or negation of 32-bit integers is exact: it is
/// computed at 64 bits and the width of the cell applies at the store. A plain
/// store has no fault to write for a value that does not fit, so a program
/// that means 32 bits says so with a conversion, which runs the sum at 32 bits.
#[test]
fn thirty_two_bit_integer_arithmetic_is_exact_and_checked_at_the_store() {
    use radix_kir::build::expr::{add, mul, neg, sub};
    use radix_kir::ir::StorePolicy;
    let target = Target::nvptx_sm80();
    let printer = LlvmPrinter::nvptx();
    let print = |program: Program| {
        let got = printer.print(&program, &target).unwrap();
        got.artifact.text().unwrap().to_owned()
    };
    let sum = print(int32_program(
        &target,
        ScalarType::I32,
        ScalarType::I32,
        StorePolicy::Trapping,
        add,
    ));
    assert!(sum.contains("sext i32"), "{sum}");
    assert!(sum.contains("add i64"), "{sum}");
    assert!(
        sum.contains("icmp sgt i64"),
        "the store checks its range: {sum}"
    );
    let product = print(int32_program(
        &target,
        ScalarType::I32,
        ScalarType::I32,
        StorePolicy::Saturating,
        mul,
    ));
    assert!(product.contains("mul i64"), "{product}");
    assert!(
        product.contains("icmp sgt i64"),
        "the store clamps its product: {product}"
    );
    let difference = print(int32_program(
        &target,
        ScalarType::I32,
        ScalarType::I64,
        StorePolicy::Trapping,
        sub,
    ));
    assert!(difference.contains("sub i64"), "{difference}");
    let negated = print(int32_program(
        &target,
        ScalarType::I32,
        ScalarType::I64,
        StorePolicy::Trapping,
        |a, _| neg(a),
    ));
    assert!(negated.contains("sub i64 0,"), "{negated}");
    // A plain store has no fault to write for a sum that does not fit: the
    // narrowing is stated, and a conversion to 32 bits runs the sum at 32 bits.
    let plain = printer
        .print(
            &int32_program(
                &target,
                ScalarType::I32,
                ScalarType::I32,
                StorePolicy::Plain,
                add,
            ),
            &target,
        )
        .expect_err("an exact sum may not fit")
        .to_string();
    assert!(plain.contains("plain store"), "{plain}");
    let stated = print(int32_program(
        &target,
        ScalarType::I32,
        ScalarType::I32,
        StorePolicy::Plain,
        |a, b| radix_kir::build::expr::convert(add(a, b), ScalarType::I32),
    ));
    assert!(stated.contains("add i32"), "{stated}");
    assert!(!stated.contains("sext i32"), "{stated}");
}

/// A shift keeps its left operand's type whatever the count's type is.
#[test]
fn a_shift_does_not_unify_its_operand_with_its_count() {
    use radix_kir::build::expr::{convert, lit_int, lit_u64, shr, thread_x};
    use radix_kir::ir::{ArithOp, Expr};
    let target = Target::nvptx_sm80();
    let printer = LlvmPrinter::nvptx();
    let word = convert(thread_x(), ScalarType::U64);
    let signed_word = convert(thread_x(), ScalarType::I64);
    let count = lit_int(ScalarType::I32, 3);
    for (value, needles) in [
        // A u64 shifted by an i32 or an i64 count stays a u64.
        (
            shr(word.clone(), count.clone()),
            vec!["icmp uge i32 3, 64", "lshr i64"],
        ),
        (
            shr(word, convert(thread_x(), ScalarType::I64)),
            vec!["icmp uge i64", "lshr i64"],
        ),
        // An i64 shifted by a u64 count stays an i64 and keeps its sign.
        (
            shr(signed_word, lit_u64(1 << 63)),
            vec!["icmp ugt i64", "ashr i64"],
        ),
        // A 32-bit word stays 32 bits.
        (shr(thread_x(), count.clone()), vec!["lshr i32"]),
        // A wrapping left shift is the 64-bit ring: a 32-bit word widens first.
        (
            Expr::arith(ArithOp::WrapShl, thread_x(), count),
            vec!["zext i32", "shl i64"],
        ),
    ] {
        let mut k = KernelBuilder::new("shifts");
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        k.store(out.at(thread_x()), convert(value, ScalarType::I64));
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let got = printer
            .print(&p.build(), &target)
            .unwrap_or_else(|error| panic!("{error}"));
        let text = got.artifact.text().unwrap();
        for needle in needles {
            assert!(text.contains(needle), "{needle}\n{text}");
        }
    }
}

/// A fragment defined again under a branch keeps the registers of its first
/// definition, so a store or multiply after the branch reads what every path
/// wrote: an accumulator is filled into the same slots and an operand loaded
/// into the same slots (an operand defined once stays SSA values).
#[test]
fn a_fragment_defined_again_under_a_branch_keeps_its_registers() {
    use radix_kir::build::expr::{lt, thread_x};
    use radix_kir::{FragId, FragShape, FragmentSpec, Stmt};
    fn retarget(block: &mut [Stmt], from: u32, to: FragId) {
        for stmt in block {
            match stmt {
                Stmt::FragFill { frag, .. } | Stmt::FragLoad { frag, .. } if frag.0 == from => {
                    *frag = to;
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    retarget(then_block, from, to);
                    retarget(else_block, from, to);
                }
                _ => {}
            }
        }
    }
    // The accumulator's slots, the operand's slots (the first definition's
    // number), and the multiply's operand type, by target.
    for (printer, target, shape, acc_slots, operand_slots) in [
        (
            LlvmPrinter::nvptx(),
            Target::nvptx_sm80(),
            FragShape { m: 16, n: 8, k: 8 },
            ("alloca float", 4),
            ("alloca i32", 4),
        ),
        (
            LlvmPrinter::amdgcn_gfx942(),
            Target::amdgcn_gfx942(),
            FragShape { m: 16, n: 16, k: 4 },
            ("alloca <4 x float>", 1),
            ("alloca float", 1),
        ),
    ] {
        let spec = FragmentSpec {
            elem: ScalarType::F32,
            shape,
        };
        for redefine_accumulator in [true, false] {
            let mut k = KernelBuilder::new("frag");
            let input = k.buffer("in", ScalarType::F32, Access::Read);
            let out = k.buffer("out", ScalarType::F32, Access::Write);
            let acc = k.frag_fill(spec, lit_f32(0.0));
            let a = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), false);
            let b = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), false);
            k.tile_mma(spec, a, b, acc);
            k.if_then(lt(thread_x(), lit_u32(1)), |k| {
                if redefine_accumulator {
                    k.frag_fill(spec, lit_f32(1.0));
                } else {
                    k.frag_load(spec, input.at(lit_u32(1)), lit_u32(8), false);
                }
            });
            k.frag_store(acc, out.at(lit_u32(0)), lit_u32(8));
            let mut kernel = k.finish();
            retarget(
                &mut kernel.body,
                3,
                if redefine_accumulator { acc } else { a },
            );
            let mut p = ProgramBuilder::new("t", &target, KernelTier::Relaxed);
            p.stage(kernel, Launch::linear(Size::lit(32), Size::lit(32)));
            let printed = printer
                .print(&p.build(), &target)
                .unwrap_or_else(|error| panic!("{}: {error}", target.id));
            let text = printed.artifact.text().unwrap();
            // The accumulator is always memory, once, however often it is filled.
            assert_eq!(
                text.matches(acc_slots.0).count(),
                acc_slots.1,
                "{}: {text}",
                target.id
            );
            // An operand is memory only when it is defined again, and then once.
            assert_eq!(
                text.matches(operand_slots.0).count(),
                if redefine_accumulator {
                    0
                } else {
                    operand_slots.1
                },
                "{}: {text}",
                target.id
            );
        }
    }
}

/// A 32-bit index is stated, not assumed: a conversion to `u32` around the
/// index arithmetic computes it at 32 bits, where the same arithmetic without
/// one is exact at 64.
#[test]
fn an_index_stated_as_a_conversion_is_computed_at_32_bits() {
    use radix_kir::build::expr::{add, group_size_x, group_x, index, lit_int, mul, thread_x};
    use radix_kir::ir::StorePolicy;
    let target = Target::nvptx_sm80();
    let printer = LlvmPrinter::nvptx();
    let print_index = |stated: bool| {
        let mut k = KernelBuilder::new("k");
        let a = k.buffer("a", ScalarType::I32, Access::Read);
        let out = k.buffer("out", ScalarType::I32, Access::Write);
        let wrap = |value: radix_kir::Expr| if stated { index(value) } else { value };
        let i = k.bind(wrap(add(mul(group_x(), group_size_x()), thread_x())));
        let moved = wrap(add(i.clone(), lit_int(ScalarType::U32, 1)));
        k.store_with(
            out.at(i),
            a.load(moved),
            radix_kir::types::AccessWidth::W1,
            StorePolicy::Trapping,
        );
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let got = printer.print(&p.build(), &target).unwrap();
        got.artifact.text().unwrap().to_owned()
    };
    let stated = print_index(true);
    assert!(
        stated.contains("mul i32") && stated.contains("add i32"),
        "{stated}"
    );
    // The address is the only place the index widens: to a 64-bit offset.
    assert!(
        !stated.contains("add i64") && !stated.contains("mul i64"),
        "{stated}"
    );
    let exact = print_index(false);
    assert!(exact.contains("smul.with.overflow.i64"), "{exact}");
}

/// The arithmetic is exact wherever the value goes, not only to a store with a
/// policy: a sum that is bound and compared is computed at 64 bits too.
#[test]
fn a_sum_is_exact_when_it_is_bound_or_compared() {
    use radix_kir::build::expr::{add, lit_i32, lt, thread_x};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let sum = k.bind(add(a.load(thread_x()), a.load(lit_u32(1))));
    k.if_then(lt(sum.clone(), lit_i32(0)), |k| {
        k.store_with(
            out.at(thread_x()),
            sum,
            radix_kir::types::AccessWidth::W1,
            radix_kir::ir::StorePolicy::Trapping,
        );
    });
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap();
    assert!(text.contains("add i64"), "{text}");
    assert!(text.contains("icmp slt i64"), "{text}");
}

/// A record parameter is one pointer argument, whatever its field count; the
/// fields a kernel reads are loaded at their byte offsets in the prologue.
#[test]
fn a_record_parameter_is_one_pointer_argument_read_by_field_offset() {
    use radix_kir::build::expr::{add, field_of};
    use radix_kir::types::{Field, Record, Type};
    let fields = (0..40)
        .map(|index| Field {
            name: format!("f{index}"),
            offset: 4 * index,
            ty: Type::Scalar(ScalarType::F32),
        })
        .collect();
    let record = Record {
        name: "wide".to_owned(),
        size: 160,
        align: 4,
        fields,
    };
    assert!(record.is_consistent());
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("wide");
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        k.scalar("p", Type::Record(record.clone()));
        k.store(
            out.at(lit_u32(0)),
            add(field_of("p", "f3"), field_of("p", "f39")),
        );
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = printer.print(&p.build(), &target).expect("prints");
        let text = printed.artifact.text().unwrap();
        assert_eq!(printed.stages[0].bindings.len(), 2, "{text}");
        assert!(text.contains("getelementptr inbounds i8"), "{text}");
        assert!(text.contains("%s_p, i64 12"), "{text}");
        assert!(text.contains("%s_p, i64 156"), "{text}");
        assert_eq!(
            text.matches("%s_p,").count(),
            2,
            "only the fields read are loaded: {text}"
        );
    }
}

#[test]
fn subgroup_ops_print_on_nvptx_and_amdgcn() {
    use radix_kir::build::expr;
    use radix_kir::capability::Feature;
    use radix_kir::printer::PrintError;
    for (printer, target, lane_intrinsic, shuffle_intrinsic, width_str) in [
        (
            LlvmPrinter::nvptx(),
            Target::nvptx_sm80(),
            "llvm.nvvm.read.ptx.sreg.laneid",
            "llvm.nvvm.shfl.sync.idx.i32",
            "32",
        ),
        (
            LlvmPrinter::amdgcn_gfx942(),
            Target::amdgcn_gfx942(),
            "llvm.amdgcn.mbcnt.hi",
            "llvm.amdgcn.ds.bpermute",
            "64",
        ),
    ] {
        let mut k = KernelBuilder::new("sg");
        let out_u = k.buffer("out_u", ScalarType::U32, Access::Write);
        let out_f = k.buffer("out_f", ScalarType::F32, Access::Write);
        let out_i64 = k.buffer("out_i64", ScalarType::I64, Access::Write);
        let lane = k.bind(subgroup_lane());
        let width = k.bind(expr::subgroup_width());
        let bcast_f = k.bind(expr::subgroup_broadcast(lit_f32(1.5), lit_u32(0)));
        let shuf_f = k.bind(expr::subgroup_shuffle(bcast_f, lane.clone()));
        let shuf_i64 = k.bind(expr::subgroup_shuffle(
            expr::lit_int(ScalarType::I64, 42),
            lane.clone(),
        ));
        k.store(out_u.at(lit_u32(0)), lane.clone());
        k.store(out_u.at(lit_u32(1)), width);
        k.store(out_f.at(lit_u32(0)), shuf_f);
        k.store(out_i64.at(lit_u32(0)), shuf_i64);
        if target.supports(Feature::Float64) {
            let out_d = k.buffer("out_d", ScalarType::F64, Access::Write);
            let shuf_d = k.bind(expr::subgroup_shuffle(expr::lit_f64(2.5), lane));
            k.store(out_d.at(lit_u32(0)), shuf_d);
        }
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
        let printed = printer.print(&p.build(), &target).expect("prints");
        let ir = printed.artifact.text().unwrap();
        assert!(ir.contains(lane_intrinsic), "{ir}");
        assert!(ir.contains(shuffle_intrinsic), "{ir}");
        assert!(ir.contains(&format!("store i32 {width_str}")), "{ir}");
    }

    // AMDGCN omits Float64 and must fail closed on f64 subgroup shuffle.
    let amd = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("sg_f64");
    let out_d = k.buffer("out_d", ScalarType::F64, Access::Write);
    let lane = k.bind(subgroup_lane());
    let shuf_d = k.bind(expr::subgroup_shuffle(expr::lit_f64(2.5), lane));
    k.store(out_d.at(lit_u32(0)), shuf_d);
    let mut p = ProgramBuilder::new("t", &amd, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    match LlvmPrinter::amdgcn_gfx942().print(&p.build(), &amd) {
        Err(PrintError::Refused { missing }) => assert!(
            missing
                .missing
                .iter()
                .any(|req| req.feature == Feature::Float64),
            "{}",
            missing.render()
        ),
        other => panic!("expected amdgcn float64 refusal, got {other:?}"),
    }
}

#[test]
fn trapping_float_and_bf16_stores_check_finiteness_and_fault_on_nvptx_and_amdgcn() {
    use radix_kir::capability::Feature;
    use radix_kir::ir::StorePolicy;
    use radix_kir::printer::{BindingSource, PrintError};
    use radix_kir::types::AccessWidth;
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("trap_f");
        let in_f = k.buffer("in_f", ScalarType::F32, Access::Read);
        let out_float = k.buffer("out_f", ScalarType::F32, Access::Write);
        let out_bf = k.buffer("out_bf", ScalarType::Bf16, Access::Write);
        let f32_val = k.bind(in_f.load(lit_u32(0)));
        k.store_with(
            out_float.at(lit_u32(0)),
            f32_val.clone(),
            AccessWidth::W1,
            StorePolicy::Trapping,
        );
        if target.supports(Feature::Float64) {
            let in_d = k.buffer("in_d", ScalarType::F64, Access::Read);
            let out_double = k.buffer("out_d", ScalarType::F64, Access::Write);
            let f64_val = k.bind(in_d.load(lit_u32(0)));
            k.store_with(
                out_double.at(lit_u32(0)),
                f64_val.clone(),
                AccessWidth::W1,
                StorePolicy::Trapping,
            );
            k.store_with(
                out_double.at(lit_u32(1)),
                f32_val.clone(),
                AccessWidth::W1,
                StorePolicy::Trapping,
            );
            k.store_with(
                out_float.at(lit_u32(1)),
                f64_val,
                AccessWidth::W1,
                StorePolicy::Trapping,
            );
        }
        k.store_with(
            out_bf.at(lit_u32(0)),
            f32_val,
            AccessWidth::W1,
            StorePolicy::Trapping,
        );
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
        let printed = printer.print(&p.build(), &target).expect("prints");
        let ir = printed.artifact.text().unwrap();
        assert!(ir.contains("2139095040"), "{ir}");
        if target.supports(Feature::Float64) {
            assert!(ir.contains("9218868437227405312"), "{ir}");
        }
        assert!(ir.contains("32640"), "{ir}");
        assert!(
            printed.stages[0]
                .bindings
                .iter()
                .any(|b| matches!(b.source, BindingSource::FaultRecord)),
            "expected FaultRecord binding"
        );
    }

    // AMDGCN omits Float64 and must fail closed on f64 trapping stores.
    let amd = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("trap_f64");
    let in_d = k.buffer("in_d", ScalarType::F64, Access::Read);
    let out_double = k.buffer("out_d", ScalarType::F64, Access::Write);
    let f64_val = k.bind(in_d.load(lit_u32(0)));
    k.store_with(
        out_double.at(lit_u32(0)),
        f64_val,
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let mut p = ProgramBuilder::new("t", &amd, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    match LlvmPrinter::amdgcn_gfx942().print(&p.build(), &amd) {
        Err(PrintError::Refused { missing }) => assert!(
            missing
                .missing
                .iter()
                .any(|req| req.feature == Feature::Float64),
            "{}",
            missing.render()
        ),
        other => panic!("expected amdgcn float64 refusal, got {other:?}"),
    }
}

#[test]
fn f16_load_plain_store_and_trapping_store_print_llvm_ir() {
    use radix_kir::ir::StorePolicy;
    use radix_kir::types::AccessWidth;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("half_cells");
    let x = k.buffer("x", ScalarType::F16, Access::Read);
    let plain = k.buffer("plain", ScalarType::F16, Access::Write);
    let trap = k.buffer("trap", ScalarType::F16, Access::Write);
    let val = k.bind(x.load(lit_u32(0)));
    k.store_with(
        plain.at(lit_u32(0)),
        val.clone(),
        AccessWidth::W1,
        StorePolicy::Plain,
    );
    k.store_with(
        trap.at(lit_u32(0)),
        val,
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let mut p = ProgramBuilder::new("half_cells", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = LlvmPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints");
    let ir = printed.artifact.text().unwrap();
    assert!(ir.contains("load half"), "{ir}");
    assert!(ir.contains("fpext half"), "{ir}");
    assert!(ir.contains("fptrunc float"), "{ir}");
    assert!(ir.contains("to half"), "{ir}");
    assert!(ir.contains("31744"), "{ir}");
}

#[test]
fn float_from_bits_and_float_to_bits_print_llvm_ir() {
    use radix_kir::build::expr::{convert, float_from_bits, float_to_bits};
    use radix_kir::ir::FloatBits;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("half_bits");
    let bits = k.buffer("bits", ScalarType::U16, Access::Read);
    let out_h = k.buffer("out_h", ScalarType::U32, Access::Write);
    let out_b = k.buffer("out_b", ScalarType::U32, Access::Write);
    let w = k.bind(convert(bits.load(lit_u32(0)), ScalarType::U32));
    let h = k.bind(float_from_bits(w.clone(), FloatBits::Half));
    let bf = k.bind(float_from_bits(w, FloatBits::Brain));
    k.store(out_h.at(lit_u32(0)), float_to_bits(h, FloatBits::Half));
    k.store(out_b.at(lit_u32(0)), float_to_bits(bf, FloatBits::Brain));
    let mut p = ProgramBuilder::new("half_bits", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = LlvmPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints");
    let ir = printed.artifact.text().unwrap();
    for needle in [
        "bitcast i16",
        "to half",
        "fpext half",
        "fptrunc float",
        "bitcast half",
        "to bfloat",
        "bitcast bfloat",
        "to i16",
        "zext i16",
    ] {
        assert!(ir.contains(needle), "missing `{needle}`:\n{ir}");
    }
}

#[test]
fn signed_64_arithmetic_takes_the_fatal_arithmetic_fault_on_overflow() {
    use radix_kir::build::expr::{convert, lit_int, thread_x};
    use radix_kir::ir::{ArithOp, Expr, StorePolicy};
    use radix_kir::types::AccessWidth;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("checked");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let x = convert(thread_x(), ScalarType::I64);
    for (slot, op) in [(0, ArithOp::Add), (1, ArithOp::Sub), (2, ArithOp::Mul)] {
        k.store_with(
            out.at(lit_u32(slot)),
            Expr::arith(op, x.clone(), lit_int(ScalarType::I64, 1)),
            AccessWidth::W1,
            StorePolicy::Trapping,
        );
    }
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = LlvmPrinter::nvptx().print(&p.build(), &target).unwrap();
    let ir = printed.artifact.text().unwrap();
    for needle in [
        "llvm.sadd.with.overflow.i64",
        "llvm.ssub.with.overflow.i64",
        "llvm.smul.with.overflow.i64",
        "arith.fault.",
    ] {
        assert!(ir.contains(needle), "no `{needle}`:\n{ir}");
    }
    assert!(ir.contains("2147483650"), "{ir}");
}

/// A constants block is one pointer parameter: the window and each slab
/// origin load at their `radix_kir::Kernel::constant_offset` bytes, on both
/// LLVM targets.
#[test]
fn a_constants_block_loads_its_slots_at_their_offsets() {
    use radix_kir::build::expr::lit_u32;
    use radix_kir::ir::Expr;
    use radix_kir::param::{ConstantSlot, Param};

    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("constants");
        k.param(Param::Constants {
            name: "cfg".into(),
            slots: vec![
                ConstantSlot::Window("window".into()),
                ConstantSlot::SlabOrigin { buffer: "a".into() },
                ConstantSlot::SlabOrigin { buffer: "b".into() },
                ConstantSlot::SlabOrigin { buffer: "c".into() },
            ],
        });
        for name in ["a", "b", "c"] {
            k.buffer(name, ScalarType::U32, Access::Read);
        }
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let vectors = [
            Expr::RangeOf("window".into()),
            Expr::SlabOriginOf("a".into()),
            Expr::SlabOriginOf("b".into()),
            Expr::SlabOriginOf("c".into()),
        ];
        for (index, vector) in vectors.into_iter().enumerate() {
            k.store(
                out.at(lit_u32(u32::try_from(index).expect("small index"))),
                radix_kir::build::expr::convert(
                    Expr::Extract {
                        vector: Box::new(vector),
                        lane: 0,
                    },
                    radix_kir::ScalarType::U32,
                ),
            );
        }
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = printer
            .print(&p.build(), &target)
            .expect("a constants block prints");
        let ir = printed.artifact.text().unwrap();
        assert!(
            ir.contains("ptr addrspace(1) noundef %k_cfg"),
            "no block parameter:\n{ir}"
        );
        for (index, offset) in [0, 8, 24, 40].into_iter().enumerate() {
            let at = format!("%k_cfg.{index}");
            let value = format!("%k_cfg.{index}.v");
            let ty = if index == 0 { "<2 x i32>" } else { "<2 x i64>" };
            assert!(
                ir.contains(&format!(
                    "{at} = getelementptr inbounds i8, ptr addrspace(1) %k_cfg, i64 {offset}"
                )),
                "no block offset {offset}:\n{ir}"
            );
            assert!(
                ir.contains(&format!(
                    "{value} = load {ty}, ptr addrspace(1) {at}, align 8"
                )),
                "no block load at {offset}:\n{ir}"
            );
        }
        assert_eq!(ir.matches("extractelement <2 x i32>").count(), 1, "{ir}");
        assert_eq!(ir.matches("extractelement <2 x i64>").count(), 3, "{ir}");
    }
}

/// Without a `Param::Constants` first, the range, slab origin and number
/// scalars still fold into one block at the first folded parameter, and a
/// constants parameter later in the list only names that block.
#[test]
fn a_folded_range_slab_and_number_scalars_bind_one_constants_block() {
    use radix_kir::build::expr::lit_u32;
    use radix_kir::ir::Expr;
    use radix_kir::param::{ConstantSlot, Param};

    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("folded");
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let idx = k.buffer("idx", ScalarType::U32, Access::Write);
        let counts = k.buffer("counts", ScalarType::I32, Access::Write);
        k.buffer("a", ScalarType::U32, Access::Read);
        let window = k.range("window");
        let origin = k.slab_origin("a");
        let scale = k.scalar("scale", ScalarType::F32);
        let count = k.scalar("count", ScalarType::I32);
        k.param(Param::Constants {
            name: "cfg".into(),
            slots: vec![ConstantSlot::Window("late".into())],
        });
        k.store(
            idx.at(lit_u32(0)),
            Expr::Extract {
                vector: Box::new(window),
                lane: 0,
            },
        );
        k.store(
            idx.at(lit_u32(1)),
            radix_kir::build::expr::convert(
                Expr::Extract {
                    vector: Box::new(origin),
                    lane: 0,
                },
                ScalarType::U32,
            ),
        );
        k.store(out.at(lit_u32(0)), scale);
        k.store(counts.at(lit_u32(0)), count);
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = printer
            .print(&p.build(), &target)
            .expect("folded parameters print");
        let ir = printed.artifact.text().unwrap();
        let bindings = &printed.stages[0].bindings;
        assert_eq!(bindings.len(), 5, "{ir}");
        assert_eq!(bindings[4].slot, 4, "{:?}", bindings);
        let BindingSource::Constants(block) = &bindings[4].source else {
            panic!("no constants binding: {:?}", bindings[4].source);
        };
        assert_eq!(
            block
                .entries
                .iter()
                .map(|entry| entry.offset)
                .collect::<Vec<_>>(),
            vec![0, 8, 16, 32, 36],
            "{block:?}"
        );
        assert_eq!(block.size, 40, "{block:?}");
        assert!(ir.contains("ptr addrspace(1) noundef %k_cfg"), "{ir}");
        for (index, offset, ty, align) in [
            (0, 0, "<2 x i32>", 8),
            (1, 8, "<2 x i32>", 8),
            (2, 16, "<2 x i64>", 8),
            (3, 32, "float", 4),
            (4, 36, "i32", 4),
        ] {
            let at = format!("%k_cfg.{index}");
            let value = format!("%k_cfg.{index}.v");
            assert!(
                ir.contains(&format!(
                    "{at} = getelementptr inbounds i8, ptr addrspace(1) %k_cfg, i64 {offset}"
                )),
                "no block offset {offset}:\n{ir}"
            );
            assert!(
                ir.contains(&format!(
                    "{value} = load {ty}, ptr addrspace(1) {at}, align {align}"
                )),
                "no block load at {offset}:\n{ir}"
            );
        }
        for unfolded in ["%r_window", "%o_a", "%s_scale", "%s_count"] {
            assert!(!ir.contains(unfolded), "an unfolded `{unfolded}`:\n{ir}");
        }
    }
}

/// A kernel whose only folded parameters are extents prints one constants
/// block binding whose entries are those extents, loads each as `i32` at the
/// entry offset, and keeps no per-extent pointer parameter.
#[test]
fn an_extents_only_kernel_folds_into_one_constants_block_of_extents() {
    use radix_kir::ConstantValue;
    use radix_kir::build::expr::lit_u32;

    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("extents");
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        k.buffer("a", ScalarType::F32, Access::Read);
        k.buffer("w", ScalarType::F32, Access::Read);
        let m = k.extent("a", 0);
        let n = k.extent("w", 1);
        k.store(out.at(lit_u32(0)), m);
        k.store(out.at(lit_u32(1)), n);
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = printer
            .print(&p.build(), &target)
            .expect("an extents-only kernel prints");
        let ir = printed.artifact.text().unwrap();
        let bindings = &printed.stages[0].bindings;
        assert_eq!(bindings.len(), 4, "{ir}");
        let BindingSource::Constants(block) = &bindings[3].source else {
            panic!("no constants binding: {:?}", bindings[3].source);
        };
        assert_eq!(block.name, "stage", "{block:?}");
        assert_eq!(block.size, 8, "{block:?}");
        let values = block
            .entries
            .iter()
            .map(|entry| (entry.offset, entry.value.clone()))
            .collect::<Vec<_>>();
        assert_eq!(
            values,
            vec![
                (
                    0,
                    ConstantValue::Extent {
                        buffer: "a".into(),
                        axis: 0
                    }
                ),
                (
                    4,
                    ConstantValue::Extent {
                        buffer: "w".into(),
                        axis: 1
                    }
                ),
            ],
            "{block:?}"
        );
        assert!(ir.contains("ptr addrspace(1) noundef %k_stage"), "{ir}");
        for (index, offset) in [(0, 0), (1, 4)] {
            let at = format!("%k_stage.{index}");
            let value = format!("%k_stage.{index}.v");
            assert!(
                ir.contains(&format!(
                    "{at} = getelementptr inbounds i8, ptr addrspace(1) %k_stage, i64 {offset}"
                )),
                "no block offset {offset}:\n{ir}"
            );
            assert!(
                ir.contains(&format!(
                    "{value} = load i32, ptr addrspace(1) {at}, align 4"
                )),
                "no i32 block load at {offset}:\n{ir}"
            );
        }
        assert!(!ir.contains("%e_"), "a per-extent pointer:\n{ir}");
    }
}

#[test]
fn literal_safe_signed_product_needs_no_fault_record_but_neighbor_does() {
    use radix_kir::build::expr::{lit_int, mul, thread_x};
    for (factor, checked) in [(1, false), (2, true)] {
        let target = Target::nvptx_sm80();
        let mut k = KernelBuilder::new("literal_product");
        let x = k.buffer("x", ScalarType::I64, Access::Read);
        let y = k.buffer("y", ScalarType::I64, Access::Write);
        k.store(
            y.at(thread_x()),
            mul(x.load(thread_x()), lit_int(ScalarType::I64, factor)),
        );
        let mut p = ProgramBuilder::new("test", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = LlvmPrinter::nvptx()
            .print(&p.build(), &target)
            .expect("prints");
        let text = printed.artifact.text().unwrap();
        assert_eq!(
            text.contains("llvm.smul.with.overflow.i64"),
            checked,
            "{text}"
        );
    }
}

#[test]
fn a_workgroup_broadcast_publishes_lane_zero_through_shared_memory() {
    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("wb");
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let input = k.buffer("input", ScalarType::U32, Access::Read);
        let broadcast = k.bind(radix_kir::ir::Expr::WorkgroupBroadcast {
            value: Box::new(input.load(radix_kir::build::expr::thread_x())),
        });
        k.store(out.at(lit_u32(0)), broadcast);
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        let printed = printer.print(&p.build(), &target).expect("it prints");
        let text = printed.artifact.text().unwrap();
        assert!(text.contains("addrspace(3) global [1 x i32]"), "{text}");
        assert!(text.contains("icmp eq i32"), "{text}");
        assert!(text.to_lowercase().contains("barrier"), "{text}");
        assert!(text.contains("load i32, ptr addrspace(3)"), "{text}");
        assert!(
            text.find("wb.store").unwrap() < text.find("load i32, ptr addrspace(1)").unwrap(),
            "{text}"
        );
        assert!(text.contains("wbxy") && text.contains("wbxyz"), "{text}");
        assert!(
            text.to_lowercase().matches("call void @llvm.").count() >= 2,
            "{text}"
        );
    }
}

#[test]
fn narrow_integer_scalar_constants_print_llvm_ir() {
    use radix_kir::build::expr::{lit_int, lit_u32};

    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let mut k = KernelBuilder::new("narrow_consts");
        let out_i8 = k.buffer("out_i8", ScalarType::I8, Access::Write);
        let out_u8 = k.buffer("out_u8", ScalarType::U8, Access::Write);
        let out_i16 = k.buffer("out_i16", ScalarType::I16, Access::Write);
        let out_u16 = k.buffer("out_u16", ScalarType::U16, Access::Write);

        k.store(out_i8.at(lit_u32(0)), lit_int(ScalarType::I8, -128));
        k.store(out_i8.at(lit_u32(1)), lit_int(ScalarType::I8, -1));
        k.store(out_i8.at(lit_u32(2)), lit_int(ScalarType::I8, 0));
        k.store(out_i8.at(lit_u32(3)), lit_int(ScalarType::I8, 127));
        k.store(out_u8.at(lit_u32(0)), lit_int(ScalarType::U8, 0));
        k.store(out_u8.at(lit_u32(1)), lit_int(ScalarType::U8, 255));
        k.store(out_i16.at(lit_u32(0)), lit_int(ScalarType::I16, -32768));
        k.store(out_i16.at(lit_u32(1)), lit_int(ScalarType::I16, -1));
        k.store(out_i16.at(lit_u32(2)), lit_int(ScalarType::I16, 0));
        k.store(out_i16.at(lit_u32(3)), lit_int(ScalarType::I16, 32767));
        k.store(out_u16.at(lit_u32(0)), lit_int(ScalarType::U16, 0));
        k.store(out_u16.at(lit_u32(1)), lit_int(ScalarType::U16, 65535));

        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = printer
            .print(&p.build(), &target)
            .expect("narrow integer constants print");
        let ir = printed.artifact.text().unwrap();
        for (needle, expected) in [
            ("store i8 -128,", 1),
            ("store i8 -1,", 2),
            ("store i8 0,", 2),
            ("store i8 127,", 1),
            ("store i16 -32768,", 1),
            ("store i16 -1,", 2),
            ("store i16 0,", 2),
            ("store i16 32767,", 1),
        ] {
            assert_eq!(
                ir.matches(needle).count(),
                expected,
                "unexpected count for `{needle}`:\n{ir}"
            );
        }
    }
}

/// A valid `SplitLanes` stage mirroring `emit_window_guard` prints both words
/// of its replay window into the LLVM IR guard: `extractelement` 0 offsets the
/// lane and `extractelement` 1 feeds `icmp uge` guarding `ret void`.
#[test]
fn a_split_lanes_window_guard_emits_both_first_and_end_words() {
    use radix_kir::build::expr::{self, add, convert, group_size_x, group_x, mul, thread_x};
    use radix_kir::validate::validate;
    use radix_kir::{OwnedWrite, StageSpan, WriteTarget};

    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("windowed");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let window = k.range("window");
    let first = k.bind(convert(expr::extract(window.clone(), 0), ScalarType::U64));
    let end = k.bind(convert(expr::extract(window, 1), ScalarType::U64));
    let position = k.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            convert(group_size_x(), ScalarType::U64),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    let lane = k.bind(add(first, position));
    k.if_then(expr::ge(lane.clone(), end), |k| {
        k.return_();
    });
    k.store(out.at(lane.clone()), x.load(lane));

    let mut p = ProgramBuilder::new("windowed", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(8), Size::lit(4)));
    p.span(StageSpan::SplitLanes {
        range: "window".into(),
        lanes: Size::lit(32),
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer("out".into()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(4),
            total_bytes: Size::lit(128),
        }],
        reads: Vec::new(),
    });
    let program = p.build();
    assert_eq!(program.stages[0].lane_window(), Some("window"));
    validate(&program, &target).unwrap_or_else(|errors| panic!("{errors:#?}"));

    let printed = LlvmPrinter::amdgcn_gfx942()
        .print(&program, &target)
        .expect("windowed SplitLanes program prints");
    let ir = printed.artifact.text().expect("text");
    let lines: Vec<&str> = ir.lines().map(str::trim).collect();

    assert!(
        lines.iter().any(|line| {
            line.starts_with("%k_stage.0.v = load <2 x i32>, ptr addrspace(1) %k_stage.0, align 8")
        }),
        "no <2 x i32> window load:\n{ir}"
    );
    let extract_dest = |lane_index: u8| {
        let needle = format!("= extractelement <2 x i32> %k_stage.0.v, i32 {lane_index}");
        let line = lines
            .iter()
            .find(|line| line.ends_with(&needle))
            .unwrap_or_else(|| panic!("no extractelement for window word {lane_index}:\n{ir}"));
        line.split_whitespace().next().unwrap_or("").to_owned()
    };
    let first32 = extract_dest(0);
    let end32 = extract_dest(1);
    assert_ne!(first32, end32, "{ir}");

    let zext_dest = |src: &str| {
        let needle = format!("= zext i32 {src} to i64");
        let line = lines
            .iter()
            .find(|line| line.ends_with(&needle))
            .unwrap_or_else(|| panic!("no zext i32 {src} to i64:\n{ir}"));
        line.split_whitespace().next().unwrap_or("").to_owned()
    };
    let first64 = zext_dest(&first32);
    let end64 = zext_dest(&end32);

    let lane_line = lines
        .iter()
        .find(|line| {
            line.contains("= add i64 ")
                && (line.contains(&format!(" {first64},"))
                    || line.ends_with(&format!(", {first64}")))
        })
        .unwrap_or_else(|| panic!("window first `{first64}` does not offset lane:\n{ir}"));
    let lane_ssa = lane_line.split_whitespace().next().unwrap_or("");

    let cmp_line = lines
        .iter()
        .find(|line| line.ends_with(&format!("= icmp uge i64 {lane_ssa}, {end64}")))
        .unwrap_or_else(|| panic!("no icmp uge comparing `{lane_ssa}` against `{end64}`:\n{ir}"));
    let cond = cmp_line.split_whitespace().next().unwrap_or("");

    let br_line = lines
        .iter()
        .find(|line| line.starts_with(&format!("br i1 {cond}, label %")))
        .unwrap_or_else(|| panic!("no branch on guard condition `{cond}`:\n{ir}"));
    let then_label = br_line
        .split("label %")
        .nth(1)
        .and_then(|rest| rest.split(',').next())
        .unwrap_or("");
    let then_index = lines
        .iter()
        .position(|line| *line == format!("{then_label}:"))
        .unwrap_or_else(|| panic!("missing then label `{then_label}`:\n{ir}"));
    assert!(
        lines
            .get(then_index + 1)
            .is_some_and(|line| *line == "ret void"),
        "guard then-block does not immediately return:\n{ir}"
    );
}
