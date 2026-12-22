//! `llc`-gated compilation tests migrated from `crates/radix-kir-lower/tests/`.
//!
//! Each test is `#[ignore = "requires llc with the NVPTX and AMDGPU targets"]`
//! matching the original files so `cargo test` stays hermetic without `llc`
//! while `cargo test -- --ignored` exercises full LLVM backend lowering.

use crate::lane::{converts_program, numbers_program, trapping_program};
use crate::packed_ops::packed_ops_program;
use crate::recipes::{
    QUANT_LAYOUTS, attention_specs, constant_store_fault, gemv_specs, grid_float_spec,
    grid_int_arg_spec, grid_int_spec, guarded_store_fault, product_tile_spec, quantized_spec,
    row_stat_spec, scan_spec, two_stage_scratch, windowed_stage,
};
use crate::{llc_path, llvm_targets, print_llvm};
use radix_kir::build::expr::{
    add, convert, group_size_x, group_x, int_dot, lit_int, lit_u64, load_wide, mul, rem, sub,
    thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::SlotOrder;
use radix_kir::printer::Printer;
use radix_kir::scan::{ScanOp, ScanOrder, ScanTotal};
use radix_kir::types::AccessWidth;
use radix_kir::{
    Access, AlignFact, Determinism, Expr, FoldOp, KernelTier, Launch, ScalarType, Size, VarId,
    validate,
};
use radix_kir_lower::attention;
use radix_kir_lower::gemv::{self, CrossLaneFold};
use radix_kir_lower::grid_reduce::{self, GridCombine};
use radix_kir_lower::product;
use radix_kir_lower::quantized;
use radix_kir_lower::row_stats::{self, Epsilon, RowClass, RowKind, RowParam};
use radix_kir_lower::row_wide;
use radix_kir_lower::scan::{self, BLOCK, KEY_VAR_BASE, KeyAxis, ScanGroup};

fn compile_with_llc(dir: &std::path::Path, args: &[&str], ir: &str, label: &str) -> String {
    let source = dir.join("kernel.ll");
    let out_path = dir.join("kernel.s");
    std::fs::write(&source, ir).unwrap();
    let output = std::process::Command::new(llc_path())
        .args(args)
        .arg("-O3")
        .arg(&source)
        .arg("-o")
        .arg(&out_path)
        .output()
        .expect("llc runs");
    assert!(
        output.status.success(),
        "{label}: {}\n{ir}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::read_to_string(&out_path).unwrap()
}

#[test]
#[ignore = "requires llc with the NVPTX and AMDGPU targets"]
fn recipes_compile_with_llc_for_nvptx_and_amdgcn() {
    let dir = tempfile::tempdir().unwrap();
    for (printer, target, args) in llvm_targets() {
        for det in [Determinism::Bounded, Determinism::Deterministic] {
            for spec in attention_specs(det) {
                let p = attention::build(&spec, &target, KernelTier::Default).unwrap();
                let ir = print_llvm(&printer, &p, &target);
                compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "attention");
            }
        }
        for order in [CrossLaneFold::Defined, CrossLaneFold::Target] {
            for spec in gemv_specs(order) {
                let p = gemv::build(&spec, &target, KernelTier::Default).unwrap();
                let ir = print_llvm(&printer, &p, &target);
                compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "gemv");
            }
        }
        for op in [FoldOp::Sum, FoldOp::Product, FoldOp::Max, FoldOp::Min] {
            for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
                let det = if combine == GridCombine::TwoStage {
                    Determinism::Deterministic
                } else {
                    Determinism::Bounded
                };
                for spec in [
                    grid_float_spec(op, det, combine),
                    grid_int_spec(op, ScalarType::I32, ScalarType::I32, det, combine),
                    grid_int_spec(op, ScalarType::U64, ScalarType::U32, det, combine),
                ] {
                    let p = grid_reduce::build(&spec, &target, KernelTier::Default).unwrap();
                    let ir = print_llvm(&printer, &p, &target);
                    compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "grid_reduce");
                }
            }
        }
        for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
            let spec =
                grid_int_arg_spec(op, ScalarType::I32, ScalarType::U32, GridCombine::TwoStage);
            let p = grid_reduce::build(&spec, &target, KernelTier::Default).unwrap();
            let ir = print_llvm(&printer, &p, &target);
            compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "grid_arg");
        }
        for tier in [KernelTier::Default, KernelTier::Relaxed] {
            for p in product::build_classes(&product_tile_spec(), &target, tier).unwrap() {
                let ir = print_llvm(&printer, &p, &target);
                compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "product");
            }
        }
        for layout in QUANT_LAYOUTS {
            let p = quantized::build(
                &quantized_spec(layout, Determinism::Bounded),
                &target,
                KernelTier::Default,
            )
            .unwrap();
            let ir = print_llvm(&printer, &p, &target);
            compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "quantized");
        }
        for kind in ["softmax", "causal", "rms", "layer"] {
            let spec = row_stat_spec(kind, 5, 300, false, ScalarType::F32, Determinism::Bounded);
            let p =
                row_stats::build(&spec, &target, KernelTier::Default, RowClass::Standard).unwrap();
            let ir = print_llvm(&printer, &p, &target);
            compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "row_stats");

            let wp = row_wide::build(&spec, &target, KernelTier::Default).unwrap();
            let wir = print_llvm(&printer, &wp, &target);
            compile_with_llc(dir.path(), args, wir.artifact.text().unwrap(), "row_wide");
        }
        let blocked = ScanOrder::Blocked {
            block: Size::lit(BLOCK),
            carry_order: SlotOrder::Ascending,
        };
        for reverse in [false, true] {
            let spec = scan_spec(
                ScanOp::Sum,
                ScanTotal::Exclusive,
                (ScalarType::F32, ScalarType::F32, ScalarType::F32),
                reverse,
                blocked.clone(),
                Determinism::Bounded,
            );
            let p = scan::build(&spec, &target, KernelTier::Default).unwrap();
            let ir = print_llvm(&printer, &p, &target);
            compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "scan");
        }
        for p in [
            guarded_store_fault(&target),
            constant_store_fault(&target),
            two_stage_scratch(&target),
            windowed_stage(&target, 9),
            numbers_program(&target),
            trapping_program(&target),
            converts_program(&target),
        ] {
            let ir = print_llvm(&printer, &p, &target);
            compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), &p.name);
        }
    }
}

#[test]
#[ignore = "requires llc with the NVPTX and AMDGPU targets"]
fn restored_programs_compile_with_llc() {
    let dir = tempfile::tempdir().unwrap();
    for (printer, target, args) in llvm_targets() {
        let blocked = ScanOrder::Blocked {
            block: Size::lit(BLOCK),
            carry_order: SlotOrder::Ascending,
        };
        let mut grouped = scan_spec(
            ScanOp::Product,
            ScanTotal::Inclusive,
            (ScalarType::F32, ScalarType::F32, ScalarType::F32),
            true,
            blocked.clone(),
            Determinism::Deterministic,
        );
        grouped.source.2 = 2;
        let coords = vec![VarId(KEY_VAR_BASE), VarId(KEY_VAR_BASE + 1)];
        grouped.group = Some(ScanGroup {
            axes: vec![KeyAxis {
                min: -2,
                extent: 5,
                value: sub(
                    convert(rem(Expr::Var(coords[1]), lit_u64(5)), ScalarType::I64),
                    lit_int(ScalarType::I64, 2),
                ),
                coords,
                block: Vec::new(),
            }],
        });
        let p = scan::build(&grouped, &target, KernelTier::Default).unwrap();
        let ir = print_llvm(&printer, &p, &target);
        compile_with_llc(
            dir.path(),
            args,
            ir.artifact.text().unwrap(),
            "grouped scan",
        );

        for scalar in [
            ScalarType::F32,
            ScalarType::I32,
            ScalarType::U32,
            ScalarType::U8,
            ScalarType::F16,
            ScalarType::Bf16,
        ] {
            for row_width in [8, 11] {
                let mut k = KernelBuilder::new("walk");
                let src = k.buffer("src", scalar, Access::Read);
                let dst = k.buffer("dst", scalar, Access::Write);
                let row = k.bind(convert(
                    add(mul(group_x(), group_size_x()), thread_x()),
                    ScalarType::I64,
                ));
                let base = k.bind(mul(row.clone(), lit_int(ScalarType::I64, row_width)));
                let align = if row_width == 8 {
                    AlignFact::Bytes(4 * scalar.size_bytes())
                } else {
                    AlignFact::Element
                };
                let val = k.bind(load_wide(src.at(base), AccessWidth::W4, align));
                k.store(
                    dst.at(row),
                    Expr::Extract {
                        vector: Box::new(val),
                        lane: 0,
                    },
                );
                let mut p = ProgramBuilder::new("walk", &target, KernelTier::Default);
                p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
                let ir = print_llvm(&printer, &p.build(), &target);
                compile_with_llc(
                    dir.path(),
                    args,
                    ir.artifact.text().unwrap(),
                    &format!("walk {scalar:?} {row_width} {}", target.id),
                );
            }
        }
        for kind in ["softmax", "masked", "rms", "rms-dynamic", "layer"] {
            for class in [RowClass::Narrow, RowClass::Standard] {
                for (elem, affine, output) in [
                    (ScalarType::F64, ScalarType::F64, ScalarType::F64),
                    (ScalarType::Bf16, ScalarType::F32, ScalarType::Bf16),
                    (ScalarType::F32, ScalarType::F64, ScalarType::F32),
                ] {
                    // AMDGCN intentionally rejects any f64 operand.
                    if target.id.0 == "amdgcn-gfx942"
                        && (elem == ScalarType::F64
                            || (affine == ScalarType::F64
                                && matches!(kind, "rms" | "rms-dynamic" | "layer")))
                    {
                        continue;
                    }
                    let base_kind = match kind {
                        "masked" => "softmax",
                        "rms-dynamic" => "rms",
                        other => other,
                    };
                    let width = if kind == "masked" { 96 } else { 300 };
                    let mut spec =
                        row_stat_spec(base_kind, 5, width, false, elem, Determinism::Bounded);
                    if kind == "masked" {
                        spec.kind = RowKind::Softmax {
                            mask: Some(width * 2),
                        };
                        spec.params.push(RowParam::Mask("mask".into(), elem));
                    }
                    if kind == "rms-dynamic" {
                        spec.epsilon = Some(Epsilon::Dynamic);
                        spec.params.push(RowParam::Epsilon(
                            "eps".into(),
                            if elem == ScalarType::F64 {
                                elem
                            } else {
                                ScalarType::F32
                            },
                        ));
                    }
                    for param in &mut spec.params {
                        match param {
                            RowParam::Gamma(_, ty) | RowParam::Beta(_, ty) => *ty = affine,
                            RowParam::Output(_, ty) => *ty = output,
                            _ => {}
                        }
                    }
                    let p = row_stats::build(&spec, &target, KernelTier::Default, class).unwrap();
                    let ir = print_llvm(&printer, &p, &target);
                    compile_with_llc(
                        dir.path(),
                        args,
                        ir.artifact.text().unwrap(),
                        &format!(
                            "typed row_stats {kind} {class:?} {elem:?} {affine:?} {output:?} {}",
                            target.id
                        ),
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires llc with the NVPTX and AMDGPU targets"]
fn packed_ops_and_isolated_integer_dots_select_native_instructions_with_llc() {
    let dir = tempfile::tempdir().unwrap();
    for (printer, target, args) in llvm_targets() {
        let ir = print_llvm(&printer, &packed_ops_program(&target), &target);
        let assembly =
            compile_with_llc(dir.path(), args, ir.artifact.text().unwrap(), "packed_ops");
        if target.id.0 == "nvptx-sm80" {
            for form in ["s32.s32", "s32.u32", "u32.s32", "u32.u32"] {
                assert!(assembly.contains(&format!("dp4a.{form}")), "no dp4a.{form}");
            }
        } else {
            let signed_dots = assembly.matches("v_dot4c_i32_i8").count()
                + assembly.matches("v_dot4_i32_i8").count();
            assert!(
                signed_dots >= 5,
                "mixed dots must use signed hardware dots: {assembly}"
            );
            assert!(assembly.contains("v_dot4_u32_u8"));
        }

        for (a_signed, b_signed) in [(true, true), (true, false), (false, true), (false, false)] {
            let mut k = KernelBuilder::new("isolated_dot");
            let a = k.buffer("a", ScalarType::U32, Access::Read);
            let b = k.buffer("b", ScalarType::U32, Access::Read);
            let c = k.buffer("c", ScalarType::I32, Access::Read);
            let out = k.buffer("out", ScalarType::I32, Access::Write);
            let t = thread_x();
            k.store(
                out.at(t.clone()),
                int_dot(
                    a.load(t.clone()),
                    b.load(t.clone()),
                    c.load(t),
                    a_signed,
                    b_signed,
                ),
            );
            let mut p = ProgramBuilder::new("isolated_dot", &target, KernelTier::Default);
            p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
            let p = p.build();
            validate(&p, &target).unwrap();
            let printed = printer.print(&p, &target).unwrap();
            let assembly = compile_with_llc(
                dir.path(),
                args,
                printed.artifact.text().unwrap(),
                "isolated_dot",
            );
            if target.id.0 == "nvptx-sm80" {
                let sign = |s| if s { "s32" } else { "u32" };
                let instruction = format!("dp4a.{}.{}", sign(a_signed), sign(b_signed));
                assert!(assembly.contains(&instruction), "{instruction}: {assembly}");
            } else if !a_signed && !b_signed {
                assert!(assembly.contains("v_dot4_u32_u8"), "{assembly}");
            } else {
                let count = assembly.matches("v_dot4c_i32_i8").count()
                    + assembly.matches("v_dot4_i32_i8").count();
                let required = if a_signed == b_signed { 1 } else { 2 };
                assert!(count >= required, "{a_signed} {b_signed}: {assembly}");
            }
        }
    }
}
