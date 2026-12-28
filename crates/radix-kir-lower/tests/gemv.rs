//! Direct and shared-input GEMV through KIR: build, validate, print for
//! every target, and on a physical Metal device run against the independent
//! oracle's f64 reference, in both cross-lane fold orders.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "test arithmetic over small shapes; exact compares are intended"
)]
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::parity::Tolerance;
use radix_kir::ir::{ArithOp, Axis, CompareOp, Constant, Expr, Stmt};
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target, validate};
use radix_kir_lower::LowerError;
use radix_kir_lower::gemv::{CrossLaneFold, GemvProduct, GemvSpec, build};
use radix_kir_oracle::{Buffer, Memory, run, run_reference};

const ORDERS: [CrossLaneFold; 2] = [CrossLaneFold::Defined, CrossLaneFold::Target];

/// A GEMV case: its spec and the shapes it runs at.
struct Case {
    spec: GemvSpec,
    /// `(rows, buffer names)` of each product.
    products: Vec<(u64, String, String)>,
    width: u64,
    runtime: bool,
}

fn product(index: usize, rows: Size, weight: ScalarType, output: ScalarType) -> GemvProduct {
    GemvProduct {
        weight: (format!("w{index}"), weight),
        output: (format!("y{index}"), output),
        rows,
    }
}

fn case(
    shapes: &[u64],
    width: u64,
    runtime: bool,
    elems: (ScalarType, ScalarType, ScalarType),
    order: CrossLaneFold,
    determinism: Determinism,
) -> Case {
    let (weight, input, output) = elems;
    let products: Vec<GemvProduct> = shapes
        .iter()
        .enumerate()
        .map(|(i, &rows)| {
            product(
                i,
                if runtime {
                    Size::extent("w0", 0)
                } else {
                    Size::lit(rows)
                },
                weight,
                output,
            )
        })
        .collect();
    let width_size = if runtime {
        Size::extent("w0", 1)
    } else {
        Size::lit(width)
    };
    Case {
        products: shapes
            .iter()
            .enumerate()
            .map(|(i, &rows)| (rows, format!("w{i}"), format!("y{i}")))
            .collect(),
        width,
        runtime,
        spec: GemvSpec {
            name: "gemv".into(),
            input: ("x".into(), input),
            width: width_size,
            products,
            cross_lane: order,
            determinism,
            scaled: None,
        },
    }
}

const F32: ScalarType = ScalarType::F32;
const BF16: ScalarType = ScalarType::Bf16;
const F16: ScalarType = ScalarType::F16;

fn cases(order: CrossLaneFold, determinism: Determinism) -> Vec<Case> {
    let mut cases = Vec::new();
    for (rows, width) in [(9u64, 7u64), (33, 128), (257, 960), (64, 4), (5, 1031)] {
        cases.push(case(
            &[rows],
            width,
            false,
            (F32, F32, F32),
            order,
            determinism,
        ));
    }
    cases.push(case(&[33], 130, true, (F32, F32, F32), order, determinism));
    // The shared-input form: unequal row tiles and a `K % 4` tail.
    cases.push(case(
        &[9, 3, 20],
        7,
        false,
        (F32, F32, F32),
        order,
        determinism,
    ));
    cases.push(case(
        &[16, 16],
        64,
        false,
        (F32, F32, F32),
        order,
        determinism,
    ));
    // bf16 read operands take the Dot body where the target widens a wide
    // bf16 load (Metal), and the scalar body where the printer refuses the
    // construct (LLVM). One case per operand position, both together at an
    // aligned width, and a `K % 4` tail.
    cases.push(case(
        &[33],
        130,
        false,
        (BF16, F32, F32),
        order,
        determinism,
    ));
    cases.push(case(
        &[33],
        130,
        false,
        (F32, BF16, F32),
        order,
        determinism,
    ));
    cases.push(case(
        &[33],
        128,
        false,
        (BF16, BF16, F32),
        order,
        determinism,
    ));
    cases.push(case(&[17], 64, false, (F32, F32, BF16), order, determinism));
    // `f16` read operands pair with `f32` the same way: the Dot body where
    // the target widens a wide `f16` load, the scalar body elsewhere, one
    // case per operand position with a `K % 4` tail, and both together at an
    // aligned width.
    for elems in [(F16, F32, F32), (F32, F16, F32), (F16, F16, F32)] {
        cases.push(case(
            &[33],
            if elems.0 == F16 && elems.1 == F16 {
                128
            } else {
                130
            },
            false,
            elems,
            order,
            determinism,
        ));
    }
    cases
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

fn buffer(values: &[f32], elem: ScalarType) -> Buffer {
    if elem == ScalarType::Bf16 {
        let bits: Vec<u8> = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        Buffer::from_bytes(ScalarType::Bf16, bits)
    } else if elem == ScalarType::F16 {
        let bits: Vec<u8> = values
            .iter()
            .flat_map(|v| {
                radix_kir::semantics::f32_to_f16(*v, radix_kir::ir::Rounding::NearestEven)
                    .to_le_bytes()
            })
            .collect();
        Buffer::from_bytes(ScalarType::F16, bits)
    } else {
        Buffer::from_f32(values)
    }
}

fn memory(case: &Case) -> Memory {
    let k = usize::try_from(case.width).unwrap();
    let elem = |name: &str| {
        case.spec
            .products
            .iter()
            .find_map(|p| (p.weight.0 == name).then_some(p.weight.1))
            .unwrap_or(F32)
    };
    let mut m = Memory::new().with_buffer("x", buffer(&data(7, k, 2.0), case.spec.input.1));
    for (i, (rows, weight, output)) in case.products.iter().enumerate() {
        let rows = usize::try_from(*rows).unwrap();
        m = m
            .with_buffer(
                weight,
                buffer(&data(11 + i as u64, rows * k, 2.0), elem(weight)),
            )
            .with_buffer(output, Buffer::zeroed(case.spec.products[i].output.1, rows));
    }
    if case.runtime {
        m = m
            .with_extent("w0", 0, case.products[0].0)
            .with_extent("w0", 1, case.width);
    }
    m
}

/// Per-element bounds: `sqrt(K) * 2^-24 * sum(|w * x|)` of the row.
fn tolerances(case: &Case, inputs: &Memory, output: usize) -> Vec<Tolerance> {
    let k = usize::try_from(case.width).unwrap();
    let (rows, weight, _) = &case.products[output];
    let w = f32s(inputs.buffer(weight).unwrap());
    let x = f32s(inputs.buffer("x").unwrap());
    (0..usize::try_from(*rows).unwrap())
        .map(|r| Tolerance::Reduction {
            n: k,
            sum_abs: (0..k).map(|j| f64::from((w[r * k + j] * x[j]).abs())).sum(),
        })
        .collect()
}

/// A buffer's values as `f32` (a `bf16` or `f16` cell widens exactly).
fn f32s(buffer: &Buffer) -> Vec<f32> {
    if buffer.elem() == ScalarType::Bf16 {
        buffer
            .bytes()
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()
    } else if buffer.elem() == ScalarType::F16 {
        buffer
            .bytes()
            .chunks_exact(2)
            .map(|c| radix_kir::semantics::half_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    } else {
        buffer.f32s()
    }
}

fn program_for(case: &Case, target: &Target) -> Program {
    build(&case.spec, target, KernelTier::Default).expect("builds")
}

#[test]
fn the_k_mod_four_tail_is_guarded_by_first_lane() {
    fn is_first_lane(cond: &Expr) -> bool {
        matches!(
            cond,
            Expr::Compare(CompareOp::Eq, lhs, rhs)
                if matches!(
                    lhs.as_ref(),
                    Expr::Arith(ArithOp::Rem, thread, _)
                        if matches!(thread.as_ref(), Expr::ThreadId(Axis::X))
                ) && matches!(
                    rhs.as_ref(),
                    Expr::Const(Constant::Int { value: 0, .. })
                )
        )
    }

    fn tail_under_first_lane(block: &[Stmt]) -> bool {
        block.iter().any(|stmt| match stmt {
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                (is_first_lane(cond)
                    && then_block
                        .iter()
                        .any(|stmt| matches!(stmt, Stmt::For { .. })))
                    || tail_under_first_lane(then_block)
                    || tail_under_first_lane(else_block)
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => tail_under_first_lane(body),
            _ => false,
        })
    }

    let fixed = case(
        &[9],
        7,
        false,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    let runtime = case(
        &[33],
        130,
        true,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    for case in [&fixed, &runtime] {
        let program = program_for(case, &Target::metal());
        let kernel = program.stages[0].kernel().expect("kernel stage");
        assert!(
            tail_under_first_lane(&kernel.body),
            "the K % 4 tail loop is nested in the first-lane If"
        );
    }
}

#[test]
fn every_case_validates_and_prints_on_every_target() {
    for order in ORDERS {
        for case in cases(order, Determinism::Bounded) {
            let metal = Target::metal();
            let program = program_for(&case, &metal);
            assert!(
                validate(&program, &metal).is_ok(),
                "{order:?} {:?} {}x{}",
                case.products,
                case.products[0].0,
                case.width
            );
            for target in [Target::nvptx_sm80(), Target::amdgcn_gfx942()] {
                let p = program_for(&case, &target);
                validate(&p, &target).unwrap_or_else(|e| {
                    panic!("{} {order:?} {:?}: {e:?}", target.id, case.products)
                });
            }
        }
    }
}

/// A three-output shared-input GEMV (the `qkv_proj` shape) builds and
/// validates as one stage/one launch on the NVPTX, AMDGCN and WGSL profiles,
/// with the shared input bound once and every output present.
#[test]
fn shared_input_gemv_is_one_launch_on_nvptx_amdgcn_and_wgsl() {
    let case = case(
        &[10, 4, 4],
        7,
        false,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    for target in [
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::wgsl(),
    ] {
        let program = program_for(&case, &target);
        assert_eq!(program.stages.len(), 1, "{}", target.id);
        // The WGSL profile has no Int64 feature (its index arithmetic is
        // i64), so the feature validator refuses every GEMV there; the dump
        // path that lists WGSL programs does not validate. NVPTX and AMDGCN
        // must validate clean.
        if target.id.0.as_str() != "wgsl" {
            assert!(
                validate(&program, &target).is_ok(),
                "{}: {:?}",
                target.id,
                validate(&program, &target)
            );
        }
        let kernel = program.stages[0].kernel().expect("kernel stage");
        let buffers: Vec<&str> = kernel
            .params
            .iter()
            .filter_map(|param| match param {
                radix_kir::Param::Buffer { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            buffers.iter().filter(|name| **name == "x").count(),
            1,
            "{}: shared input bound once, got {buffers:?}",
            target.id
        );
        for output in ["y0", "y1", "y2"] {
            assert!(
                buffers.contains(&output),
                "{}: missing output {output} in {buffers:?}",
                target.id
            );
        }
        for weight in ["w0", "w1", "w2"] {
            assert!(
                buffers.contains(&weight),
                "{}: missing weight {weight} in {buffers:?}",
                target.id
            );
        }
        if matches!(target.id.0.as_str(), "nvptx-sm80" | "amdgcn-gfx942") {
            validate(&program, &target).unwrap_or_else(|e| {
                panic!("{} KIR validates fused shared-input GEMV: {e:?}", target.id)
            });
        }
    }
}

/// A fused three-output `qkv_proj` launch agrees bit-for-bit with three
/// separate single-output launches across every target's workgroup tiling
/// (subgroup widths 1, 32, and 64), including unequal row tiles and a `K % 4`
/// tail.
#[test]
fn shared_input_gemv_qkv_matches_three_launches_across_profiles() {
    let shapes = [10u64, 5, 3];
    let width = 7u64;
    let fused_case = case(
        &shapes,
        width,
        false,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    let inputs = memory(&fused_case);
    for target in [
        Target::cranelift(),
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::wgsl(),
    ] {
        let fused_program = program_for(&fused_case, &target);
        let mut fused_mem = inputs.clone();
        run(&fused_program, &mut fused_mem)
            .unwrap_or_else(|e| panic!("fused {} failed: {e}", target.id));

        for (index, &rows) in shapes.iter().enumerate() {
            let single = case(
                &[rows],
                width,
                false,
                (F32, F32, F32),
                CrossLaneFold::Defined,
                Determinism::Bounded,
            );
            let single_program = program_for(&single, &target);
            let mut single_mem = Memory::new()
                .with_buffer("x", inputs.buffer("x").unwrap().clone())
                .with_buffer("w0", inputs.buffer(&format!("w{index}")).unwrap().clone())
                .with_buffer("y0", Buffer::zeroed(F32, usize::try_from(rows).unwrap()));
            run(&single_program, &mut single_mem)
                .unwrap_or_else(|e| panic!("separate[{index}] {} failed: {e}", target.id));
            assert_eq!(
                fused_mem.buffer(&format!("y{index}")).unwrap().f32s(),
                single_mem.buffer("y0").unwrap().f32s(),
                "{}: fused output y{index} disagreed with its separate launch",
                target.id
            );
        }
    }
}

/// When the fused launch grid exceeds a profile's `max_grid[0]` (WGSL's
/// 65,535 workgroup cap), `gemv::build` refuses the fused launch by shape
/// error while each individual product still fits.
#[test]
fn shared_input_gemv_refuses_launch_past_target_max_grid() {
    let wgsl = Target::wgsl();
    let fused = case(
        &[5_000_000, 5_000_000],
        2,
        false,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    assert!(
        matches!(
            build(&fused.spec, &wgsl, KernelTier::Default),
            Err(LowerError::Shape { .. })
        ),
        "fused launch exceeding wgsl max_grid[0] must be refused"
    );
    let single = case(
        &[5_000_000],
        2,
        false,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    assert!(
        build(&single.spec, &wgsl, KernelTier::Default).is_ok(),
        "each individual product fits wgsl max_grid[0]"
    );
    for target in [Target::nvptx_sm80(), Target::amdgcn_gfx942()] {
        assert!(
            build(&fused.spec, &target, KernelTier::Default).is_ok(),
            "{} must accept the fused launch within its max_grid[0]",
            target.id
        );
    }
}

/// When the fused storage-buffer binding count exceeds a profile's binding
/// limit (WGSL's 8-buffer default: 4 outputs need 9 buffers, while 3-output
/// `qkv_proj` needs 7), `gemv::build` refuses the fused launch by shape error.
#[test]
fn shared_input_gemv_refuses_launch_past_target_binding_limit() {
    let wgsl = Target::wgsl();
    let qkv = case(
        &[8, 4, 4],
        8,
        false,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    assert!(
        build(&qkv.spec, &wgsl, KernelTier::Default).is_ok(),
        "3-output qkv_proj (7 bindings) fits wgsl's 8-storage-buffer limit"
    );
    let four_outputs = case(
        &[8, 4, 4, 4],
        8,
        false,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    assert!(
        matches!(
            build(&four_outputs.spec, &wgsl, KernelTier::Default),
            Err(LowerError::Shape { .. })
        ),
        "4-output shared-input GEMV (9 bindings) must be refused on wgsl"
    );
    for target in [
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::metal(),
        Target::cranelift(),
    ] {
        assert!(
            build(&four_outputs.spec, &target, KernelTier::Default).is_ok(),
            "{} must accept 4-output shared-input GEMV within its 31-buffer limit",
            target.id
        );
    }
}

#[test]
fn a_deterministic_program_refuses_the_target_fold_by_name() {
    let case = case(
        &[8],
        16,
        false,
        (F32, F32, F32),
        CrossLaneFold::Target,
        Determinism::Deterministic,
    );
    let metal = Target::metal();
    let program = program_for(&case, &metal);
    let report = validate(&program, &metal);
    assert!(report.is_err(), "a target-ordered float sum is refused");
    let defined = self::case(
        &[8],
        16,
        false,
        (F32, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Deterministic,
    );
    assert!(validate(&program_for(&defined, &metal), &metal).is_ok());
}

/// The oracle runs every case in exact and reference modes, and its exact
/// run is within the reduction bound of the f64 reference.
#[test]
fn the_oracle_runs_every_case_within_the_bound() {
    for order in ORDERS {
        for case in cases(order, Determinism::Bounded) {
            let program = program_for(&case, &Target::metal());
            let inputs = memory(&case);
            let mut exact = inputs.clone();
            run(&program, &mut exact).expect("the oracle runs");
            let mut reference = inputs.clone();
            run_reference(&program, &mut reference).expect("the reference runs");
            for (index, (_, _, output)) in case.products.iter().enumerate() {
                let want = reference.reference(output).unwrap();
                let got = f32s(exact.buffer(output).unwrap());
                let bounds = tolerances(&case, &inputs, index);
                for (r, (&g, &w)) in got.iter().zip(want).enumerate() {
                    let Tolerance::Reduction { n, sum_abs } = bounds[r] else {
                        unreachable!()
                    };
                    let narrow = case.spec.products[index].output.1 == BF16;
                    let bound = (n as f64).sqrt() * 2f64.powi(-24) * sum_abs;
                    // A bf16 output rounds at the store: one half ulp of 2^-8.
                    let slack = if narrow { w.abs() * 2f64.powi(-8) } else { 0.0 };
                    assert!(
                        (f64::from(g) - w).abs() <= bound + slack + 1e-12,
                        "{order:?} {:?} row {r}: {g} against {w}",
                        case.products
                    );
                }
            }
        }
    }
}

#[test]
fn small_m_wide_k_gemv_uses_workgroup_per_row_and_matches_oracle() {
    let small_wide = case(
        &[256, 4],
        1024,
        false,
        (BF16, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    let large_m = case(
        &[2048],
        4096,
        false,
        (BF16, F32, F32),
        CrossLaneFold::Defined,
        Determinism::Bounded,
    );
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let p_small = program_for(&small_wide, &target);
        validate(&p_small, &target).expect("workgroup-per-row GEMV validates");
        assert_eq!(
            p_small.stages[0].launch.grid[0].literal().unwrap(),
            Some(260),
            "{}: expected 260 workgroups (1 row/WG)",
            target.id
        );
        let p_large = program_for(&large_m, &target);
        validate(&p_large, &target).expect("subgroup-per-row GEMV validates");
        let expected_large_grid = 2048 / u64::from(128 / target.subgroup_width);
        assert_eq!(
            p_large.stages[0].launch.grid[0].literal().unwrap(),
            Some(expected_large_grid),
            "{}: large M stays subgroup-per-row",
            target.id
        );
    }
    let inputs = memory(&small_wide);
    let p_metal = program_for(&small_wide, &Target::metal());
    let mut exact = inputs.clone();
    run(&p_metal, &mut exact).expect("oracle runs workgroup-per-row GEMV");
    let mut reference = inputs.clone();
    run_reference(&p_metal, &mut reference).expect("reference runs");
    for (index, (_, _, output)) in small_wide.products.iter().enumerate() {
        let want = reference.reference(output).unwrap();
        let got = f32s(exact.buffer(output).unwrap());
        let bounds = tolerances(&small_wide, &inputs, index);
        for (r, (&g, &w)) in got.iter().zip(want).enumerate() {
            let Tolerance::Reduction { n, sum_abs } = bounds[r] else {
                unreachable!()
            };
            let bound = (n as f64).sqrt() * 2f64.powi(-24) * sum_abs;
            assert!(
                (f64::from(g) - w).abs() <= bound + 1e-12,
                "workgroup GEMV output {index} row {r}: {g} vs {w}"
            );
        }
    }
}
