//! The very-wide row class (design unit 7): the same bits as the standard
//! class, several workgroups per row, on every printer.
#![allow(
    clippy::cast_precision_loss,
    reason = "test arithmetic over small shapes"
)]
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use radix_kir::ir::{ArithOp, Expr, Stmt};
use radix_kir::{
    ClassPredicate, Determinism, KernelTier, ScalarType, Size, StageSpan, Target, validate,
};
use radix_kir_lower::row_stats::{
    Epsilon, RowClass, RowKind, RowParam, RowStatSpec, build, build_classes,
};
use radix_kir_lower::row_wide::{self, WIDE_MIN_WIDTH};
use radix_kir_oracle::{Buffer, Memory, run};

#[derive(Clone)]
struct Case {
    spec: RowStatSpec,
    rows: u64,
    width: u64,
    runtime: bool,
}

fn case(kind: &str, rows: u64, width: u64, runtime: bool, det: Determinism) -> Case {
    let mut params = vec![RowParam::Input("x".into(), ScalarType::F32)];
    let mut epsilon = None;
    let kind = match kind {
        "softmax" => RowKind::Softmax { mask: None },
        "masked" => {
            params.push(RowParam::Mask("mask".into(), ScalarType::F32));
            RowKind::Softmax {
                mask: Some(width * 2),
            }
        }
        "causal" => RowKind::CausalSoftmax {
            matrix_rows: Size::lit(rows.clamp(1, 5)),
        },
        "rms" => {
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::RmsNorm
        }
        "layer" => {
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            params.push(RowParam::Beta("beta".into(), ScalarType::F32));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::LayerNorm {
                gamma: true,
                beta: true,
            }
        }
        other => panic!("unknown kind {other}"),
    };
    params.push(RowParam::Output("y".into(), ScalarType::F32));
    let dim = |value, axis| {
        if runtime {
            Size::extent("x", axis)
        } else {
            Size::lit(value)
        }
    };
    if runtime {
        for axis in 0..2 {
            params.push(RowParam::Extent {
                buffer: "x".into(),
                axis,
            });
        }
    }
    Case {
        spec: RowStatSpec {
            name: "wide".into(),
            kind,
            params,
            rows: dim(rows, 0),
            width: dim(width, 1),
            epsilon,
            scale: None,
            determinism: det,
        },
        rows,
        width,
        runtime,
    }
}

fn data(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn memory(c: &Case) -> Memory {
    let n = usize::try_from(c.rows * c.width).unwrap();
    let w = usize::try_from(c.width).unwrap();
    let mut m = Memory::new()
        .with_buffer("x", Buffer::from_f32(&data(1, n, 4.0)))
        .with_buffer("y", Buffer::zeroed(ScalarType::F32, n));
    for param in &c.spec.params {
        match param {
            RowParam::Mask(name, _) => {
                m = m.with_buffer(name, Buffer::from_f32(&data(2, w * 2, 1.0)));
            }
            RowParam::Gamma(name, _) => m = m.with_buffer(name, Buffer::from_f32(&data(3, w, 2.0))),
            RowParam::Beta(name, _) => m = m.with_buffer(name, Buffer::from_f32(&data(4, w, 1.0))),
            _ => {}
        }
    }
    if c.runtime {
        m = m.with_extent("x", 0, c.rows).with_extent("x", 1, c.width);
    }
    m
}

fn cases(det: Determinism) -> Vec<Case> {
    let mut out = Vec::new();
    for kind in ["softmax", "masked", "causal", "rms", "layer"] {
        for (rows, width) in [(3, 1001), (2, 130), (1, 2050), (1, 5)] {
            out.push(case(kind, rows, width, false, det));
        }
    }
    out.push(case("softmax", 3, 777, true, det));
    out.push(case("layer", 2, 333, true, det));
    out
}

fn bits(m: &Memory) -> Vec<u8> {
    m.buffer("y").unwrap().bytes().to_vec()
}

/// A row's bits do not depend on the class: the wide class computes the
/// standard class's bytes.
#[test]
fn the_wide_class_computes_the_bits_of_the_standard_class() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        for c in cases(Determinism::Deterministic) {
            let wide = row_wide::build(&c.spec, &target, KernelTier::Default).unwrap();
            let standard =
                build(&c.spec, &target, KernelTier::Default, RowClass::Standard).unwrap();
            let mut a = memory(&c);
            run(&wide, &mut a)
                .unwrap_or_else(|e| panic!("{:?} on {}: {e}", c.spec.kind, target.id));
            let mut b = memory(&c);
            run(&standard, &mut b).unwrap();
            assert_eq!(
                bits(&a),
                bits(&b),
                "{:?} {}x{} on {}",
                c.spec.kind,
                c.rows,
                c.width,
                target.id
            );
        }
    }
}

#[test]
fn wide_softmax_write_stores_unselected_values() {
    fn collect_loops<'a>(block: &'a [Stmt], loops: &mut Vec<&'a Vec<Stmt>>) {
        for stmt in block {
            match stmt {
                Stmt::For { body, .. } => loops.push(body),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_loops(then_block, loops);
                    collect_loops(else_block, loops);
                }
                _ => {}
            }
        }
    }
    fn reciprocal_vars(block: &[Stmt], vars: &mut Vec<radix_kir::VarId>) {
        for stmt in block {
            match stmt {
                Stmt::Let {
                    var,
                    value: Expr::Arith(ArithOp::Div, numerator, _),
                } if matches!(numerator.as_ref(), Expr::Const(radix_kir::ir::Constant::Float { value, .. }) if *value == 1.0) => {
                    vars.push(*var)
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    reciprocal_vars(then_block, vars);
                    reciprocal_vars(else_block, vars);
                }
                _ => {}
            }
        }
    }
    for kind in ["causal", "softmax"] {
        let c = case(kind, 3, 131, false, Determinism::Bounded);
        let p = row_wide::build(&c.spec, &Target::metal(), KernelTier::Default).unwrap();
        let radix_kir::StageWork::Kernel(kernel) = &p.stages[2].work else {
            panic!("expected write kernel");
        };
        let mut loops = Vec::new();
        collect_loops(&kernel.body, &mut loops);
        assert_eq!(loops.len(), if kind == "causal" { 2 } else { 1 });
        let mut reciprocals = Vec::new();
        reciprocal_vars(&kernel.body, &mut reciprocals);
        assert_eq!(reciprocals.len(), 1);
        assert!(matches!(
            &loops[0][..],
            [Stmt::Store {
                value: Expr::Arith(ArithOp::Mul, _, rhs),
                ..
            }] if matches!(rhs.as_ref(), Expr::Var(var) if *var == reciprocals[0])
        ));
        if kind == "causal" {
            assert!(matches!(
                &loops[1][..],
                [Stmt::Store {
                    value: Expr::Const(_),
                    ..
                }]
            ));
        }
    }
}

#[test]
fn causal_wide_write_clamps_and_zero_fills_unaligned_widths() {
    let width = 131;
    for (rows, matrix_rows) in [(138, 138), (3, 1)] {
        let mut c = case("causal", rows, width, false, Determinism::Bounded);
        c.spec.kind = RowKind::CausalSoftmax {
            matrix_rows: Size::lit(matrix_rows),
        };
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let p = row_wide::build(&c.spec, &target, KernelTier::Default).unwrap();
            let mut m = memory(&c);
            run(&p, &mut m).unwrap();
            let y = m.buffer("y").unwrap().f32s();
            for row in 0..usize::try_from(rows).unwrap() {
                let q = row % usize::try_from(matrix_rows).unwrap();
                let values = &y[row * width as usize..(row + 1) * width as usize];
                assert!(
                    values[q.saturating_add(1).min(width as usize)..]
                        .iter()
                        .all(|&value| value == 0.0),
                    "row {row}, q={q} on {}",
                    target.id
                );
                assert!(
                    (values.iter().sum::<f32>() - 1.0).abs() < 1e-5,
                    "row {row} on {}",
                    target.id
                );
            }
        }
    }
}

/// A softmax mask of no elements is refused by name in the wide class too.
#[test]
fn a_softmax_mask_of_no_elements_is_refused_by_name() {
    let mut c = case("masked", 2, 4096, false, Determinism::Bounded);
    c.spec.kind = RowKind::Softmax { mask: Some(0) };
    let error = row_wide::build(&c.spec, &Target::metal(), KernelTier::Default).unwrap_err();
    assert!(error.to_string().contains("mask"), "{error}");
}

#[test]
fn the_class_list_is_narrow_wide_standard_on_gpu_targets() {
    let c = case("softmax", 2, 64, false, Determinism::Bounded);
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let classes = build_classes(&c.spec, &target, KernelTier::Default).unwrap();
        assert_eq!(classes.len(), 3, "{}", target.id);
        let wide = &classes[1];
        assert!(matches!(
            &wide.selection,
            Some(ClassPredicate::Compare { rhs, .. }) if *rhs == Size::lit(WIDE_MIN_WIDTH)
        ));
        assert_eq!(classes[2].selection, None);
        // Max, sum, write.
        assert_eq!(wide.stages.len(), 3);
        assert_eq!(wide.scratch.len(), 2);
        let slots = row_wide::slots_per_row(&target).unwrap();
        assert_eq!(slots, 128 / target.subgroup_width);
        for stage in &wide.stages {
            assert!(matches!(
                &stage.span,
                StageSpan::SplitWorkgroups { workgroups_per_unit, .. }
                    if *workgroups_per_unit == slots
            ));
        }
    }
    let cranelift = build_classes(&c.spec, &Target::cranelift(), KernelTier::Default).unwrap();
    // The CPU has its one class, and no wide class.
    assert_eq!(cranelift.len(), 1);
}

#[test]
fn every_wide_program_validates_and_prints_on_every_target() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        for det in [Determinism::Bounded, Determinism::Deterministic] {
            for c in cases(det) {
                let p = row_wide::build(&c.spec, &target, KernelTier::Default).unwrap();
                validate(&p, &target)
                    .unwrap_or_else(|e| panic!("{:?} on {}: {e:?}", c.spec.kind, target.id));
            }
        }
    }
}
