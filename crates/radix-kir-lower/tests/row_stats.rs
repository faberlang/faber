//! Row statistics through KIR (design unit 3): build, validate, and run
//! against the independent oracle.
#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::float_cmp,
    reason = "test arithmetic over small shapes; the closed form indexes rows by column, and exact compares are intended"
)]

use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target, validate};
use radix_kir_lower::row_stats::{Epsilon, RowClass, RowKind, RowParam, RowStatSpec, build};
use radix_kir_oracle::{Buffer, Memory, Value, run, run_reference};

/// A row-statistics case: the spec and the shape it runs at.
struct Case {
    spec: RowStatSpec,
    class: RowClass,
    rows: u64,
    width: u64,
    /// Runtime extents bound on the input (axis 0 rows, axis 1 width).
    runtime: bool,
    matrix_rows: u64,
    mask: Option<u64>,
}

fn dim(runtime: bool, value: u64, axis: u8) -> Size {
    if runtime {
        Size::extent("x", axis)
    } else {
        Size::lit(value)
    }
}

fn case(
    kind: &str,
    rows: u64,
    width: u64,
    runtime: bool,
    class: RowClass,
    determinism: Determinism,
) -> Case {
    let mut params = vec![RowParam::Input("x".into(), ScalarType::F32)];
    let mut epsilon = None;
    let mut mask = None;
    let mut scale = None;
    let mut matrix_rows = 1;
    let kind = match kind {
        "softmax" => RowKind::Softmax { mask: None },
        "masked" | "masked-scaled" => {
            let count = width * 2;
            mask = Some(count);
            params.push(RowParam::Mask("mask".into(), ScalarType::F32));
            if kind == "masked-scaled" {
                scale = Some(0.125);
            }
            RowKind::Softmax { mask: Some(count) }
        }
        "causal" => {
            matrix_rows = rows.clamp(1, 7);
            RowKind::CausalSoftmax {
                matrix_rows: if runtime {
                    Size::extent("x", 2)
                } else {
                    Size::lit(matrix_rows)
                },
            }
        }
        "rms" => {
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::RmsNorm
        }
        "rms-dynamic" => {
            params.push(RowParam::Epsilon("eps".into(), ScalarType::F32));
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            epsilon = Some(Epsilon::Dynamic);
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
        "layer-plain" => {
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::LayerNorm {
                gamma: false,
                beta: false,
            }
        }
        other => panic!("unknown kind {other}"),
    };
    params.push(RowParam::Output("y".into(), ScalarType::F32));
    if runtime {
        params.push(RowParam::Extent {
            buffer: "x".into(),
            axis: 0,
        });
        params.push(RowParam::Extent {
            buffer: "x".into(),
            axis: 1,
        });
        if matches!(kind, RowKind::CausalSoftmax { .. }) {
            params.push(RowParam::Extent {
                buffer: "x".into(),
                axis: 2,
            });
        }
    }
    Case {
        spec: RowStatSpec {
            name: "row_stats".into(),
            kind,
            params,
            rows: dim(runtime, rows, 0),
            width: dim(runtime, width, 1),
            epsilon,
            scale,
            determinism,
        },
        class,
        rows,
        width,
        runtime,
        matrix_rows,
        mask,
    }
}

/// Deterministic pseudo-random values in `[-scale, scale]`.
fn data(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(clippy::cast_precision_loss, reason = "test data")]
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn memory(case: &Case) -> Memory {
    let n = usize::try_from(case.rows * case.width).unwrap();
    let w = usize::try_from(case.width).unwrap();
    let mut m = Memory::new()
        .with_buffer("x", Buffer::from_f32(&data(1, n, 4.0)))
        .with_buffer("y", Buffer::zeroed(radix_kir::ScalarType::F32, n));
    if let Some(count) = case.mask {
        let mask: Vec<f32> = data(2, usize::try_from(count).unwrap(), 1.0)
            .into_iter()
            .map(|v| if v < -0.5 { f32::NEG_INFINITY } else { v })
            .collect();
        m = m.with_buffer("mask", Buffer::from_f32(&mask));
    }
    for param in &case.spec.params {
        match param {
            RowParam::Gamma(name, _) => {
                m = m.with_buffer(name, Buffer::from_f32(&data(3, w, 2.0)));
            }
            RowParam::Beta(name, _) => {
                m = m.with_buffer(name, Buffer::from_f32(&data(4, w, 1.0)));
            }
            RowParam::Epsilon(name, _) => m = m.with_scalar(name, Value::F32(1e-5)),
            _ => {}
        }
    }
    if case.runtime {
        m = m
            .with_extent("x", 0, case.rows)
            .with_extent("x", 1, case.width)
            .with_extent("x", 2, case.matrix_rows);
    }
    m
}

fn program(case: &Case) -> Program {
    program_for(case, &Target::metal())
}

fn program_for(case: &Case, target: &Target) -> Program {
    build(&case.spec, target, KernelTier::Default, case.class).expect("builds")
}

#[test]
fn every_case_validates_for_nvptx_and_amdgcn() {
    for case in cases(Determinism::Bounded)
        .into_iter()
        .chain(cases(Determinism::Deterministic))
    {
        for target in [Target::nvptx_sm80(), Target::amdgcn_gfx942()] {
            let p = program_for(&case, &target);
            validate(&p, &target)
                .unwrap_or_else(|e| panic!("{:?} on {}: {e:?}", case.spec.kind, target.id));
        }
    }
}

fn cases(determinism: Determinism) -> Vec<Case> {
    let mut out = Vec::new();
    for class in [RowClass::Narrow, RowClass::Standard] {
        for runtime in [false, true] {
            for kind in [
                "softmax",
                "causal",
                "rms",
                "rms-dynamic",
                "layer",
                "layer-plain",
            ] {
                for (rows, width) in [(5, 1000), (3, 4096), (9, 64), (2, 130)] {
                    out.push(case(kind, rows, width, runtime, class, determinism));
                }
            }
        }
        for (rows, width) in [(4, 256), (6, 96)] {
            out.push(case("masked", rows, width, false, class, determinism));
            out.push(case(
                "masked-scaled",
                rows,
                width,
                false,
                class,
                determinism,
            ));
        }
    }
    out
}

#[test]
fn every_case_validates_for_metal() {
    for case in cases(Determinism::Bounded)
        .into_iter()
        .chain(cases(Determinism::Deterministic))
    {
        let p = program(&case);
        validate(&p, &Target::metal()).unwrap_or_else(|e| panic!("{:?}: {e:?}", case.spec.kind));
    }
}

#[test]
fn the_oracle_runs_every_case_in_both_modes() {
    for case in cases(Determinism::Bounded) {
        let p = program(&case);
        let mut exact = memory(&case);
        run(&p, &mut exact).unwrap_or_else(|e| panic!("{:?}: {e}", case.spec.kind));
        let mut reference = memory(&case);
        run_reference(&p, &mut reference).unwrap();
    }
}

#[test]
#[allow(
    clippy::many_single_char_names,
    reason = "formula notation: x, y, m, s"
)]
fn causal_softmax_writes_zero_above_the_diagonal_and_rows_sum_to_one() {
    let case = case(
        "causal",
        6,
        64,
        false,
        RowClass::Standard,
        Determinism::Bounded,
    );
    let p = program(&case);
    let mut m = memory(&case);
    run(&p, &mut m).unwrap();
    let y = m.buffer("y").unwrap().f32s();
    for row in 0..6usize {
        let q = row % usize::try_from(case.matrix_rows).unwrap();
        let r = &y[row * 64..(row + 1) * 64];
        assert!(r[q + 1..].iter().all(|&v| v == 0.0), "row {row}");
        let sum: f32 = r.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {row} sums to {sum}");
    }
}

#[test]
fn causal_softmax_clamped_write_zero_fills_unaligned_widths() {
    let width = 131;
    for (rows, matrix_rows) in [(138, 138), (3, 1)] {
        let mut case = case(
            "causal",
            rows,
            width,
            false,
            RowClass::Standard,
            Determinism::Bounded,
        );
        case.matrix_rows = matrix_rows;
        case.spec.kind = RowKind::CausalSoftmax {
            matrix_rows: Size::lit(matrix_rows),
        };
        let p = program(&case);
        let mut m = memory(&case);
        run(&p, &mut m).unwrap();
        let y = m.buffer("y").unwrap().f32s();
        for row in 0..usize::try_from(rows).unwrap() {
            let q = row % usize::try_from(matrix_rows).unwrap();
            let values = &y[row * width as usize..(row + 1) * width as usize];
            assert!(
                values[q.saturating_add(1).min(width as usize)..]
                    .iter()
                    .all(|&value| value == 0.0),
                "row {row}, q={q}"
            );
            assert!((values.iter().sum::<f32>() - 1.0).abs() < 1e-5, "row {row}");
        }
    }
}

/// A literal zero matrix row count means no rows: the divisor of the causal
/// position is kept at one, so a literal zero is never a divisor.
#[test]
fn a_literal_zero_matrix_row_count_is_not_a_zero_divisor() {
    let mut c = case(
        "causal",
        3,
        8,
        false,
        RowClass::Standard,
        Determinism::Bounded,
    );
    c.spec.kind = RowKind::CausalSoftmax {
        matrix_rows: Size::lit(0),
    };
    let p = program(&c);
    let mut m = memory(&c);
    let execution = run(&p, &mut m).unwrap();
    assert_eq!(execution.fault, None);
}

/// A softmax mask of no elements has no cell to read (the lookup is `k` modulo
/// the count): it is refused by name, not built with a zero divisor.
#[test]
fn a_softmax_mask_of_no_elements_is_refused_by_name() {
    let mut c = case(
        "masked",
        2,
        8,
        false,
        RowClass::Standard,
        Determinism::Bounded,
    );
    c.spec.kind = RowKind::Softmax { mask: Some(0) };
    let error = build(&c.spec, &Target::metal(), KernelTier::Default, c.class).unwrap_err();
    assert!(error.to_string().contains("mask"), "{error}");
}

#[test]
fn a_mismatched_operand_list_is_refused_by_name() {
    let mut c = case(
        "rms",
        2,
        64,
        false,
        RowClass::Standard,
        Determinism::Bounded,
    );
    c.spec.params.retain(|p| !matches!(p, RowParam::Gamma(..)));
    let error = build(&c.spec, &Target::metal(), KernelTier::Default, c.class).unwrap_err();
    assert!(error.to_string().contains("gamma"), "{error}");
}

/// The row operation in closed form, in `f64`, written from the formulas
/// alone (not from KIR): the independent check of the builder.
#[allow(
    clippy::many_single_char_names,
    reason = "formula notation: x, y, m, s"
)]
fn closed_form(case: &Case, inputs: &Memory) -> Vec<f64> {
    let w = usize::try_from(case.width).unwrap();
    let rows = usize::try_from(case.rows).unwrap();
    let x: Vec<f64> = inputs
        .buffer("x")
        .unwrap()
        .f32s()
        .into_iter()
        .map(f64::from)
        .collect();
    let read = |name: &str| {
        inputs
            .buffer(name)
            .map(|b| b.f32s().into_iter().map(f64::from).collect::<Vec<f64>>())
    };
    let (gamma, beta, mask) = (read("gamma"), read("beta"), read("mask"));
    let eps = match case.spec.epsilon {
        Some(Epsilon::Literal(e)) => f64::from(e),
        Some(Epsilon::Dynamic) => f64::from(1e-5f32),
        None => 0.0,
    };
    let scale = case.spec.scale.map_or(1.0, f64::from);
    let mut y = vec![0.0; rows * w];
    for r in 0..rows {
        let at = |j: usize| {
            let k = r * w + j;
            x[k] * scale + mask.as_ref().map_or(0.0, |m| m[k % m.len()])
        };
        let row = &mut y[r * w..(r + 1) * w];
        match &case.spec.kind {
            RowKind::Softmax { .. } | RowKind::CausalSoftmax { .. } => {
                let open: usize = match case.spec.kind {
                    RowKind::CausalSoftmax { .. } => {
                        (r % usize::try_from(case.matrix_rows).unwrap()) + 1
                    }
                    _ => w,
                }
                .min(w);
                let m = (0..open).map(at).fold(f64::NEG_INFINITY, f64::max);
                let s: f64 = (0..open).map(|j| (at(j) - m).exp()).sum();
                for j in 0..open {
                    row[j] = (at(j) - m).exp() / s;
                }
            }
            RowKind::RmsNorm => {
                let mean = (0..w).map(|j| at(j) * at(j)).sum::<f64>() / w as f64;
                let scale = 1.0 / (mean + eps).sqrt();
                for j in 0..w {
                    row[j] = at(j) * scale * gamma.as_ref().unwrap()[j];
                }
            }
            RowKind::LayerNorm { .. } => {
                let mean = (0..w).map(at).sum::<f64>() / w as f64;
                let var = (0..w).map(|j| (at(j) - mean).powi(2)).sum::<f64>() / w as f64;
                let scale = 1.0 / (var + eps).sqrt();
                for j in 0..w {
                    let mut v = (at(j) - mean) * scale;
                    if let Some(g) = &gamma {
                        v *= g[j];
                    }
                    if let Some(b) = &beta {
                        v += b[j];
                    }
                    row[j] = v;
                }
            }
        }
    }
    y
}

/// The builder's formulas agree with the closed form: the f64 reference run
/// of each built program matches it to rounding noise, so a misplaced
/// epsilon, divisor or mask index cannot hide behind an oracle that runs the
/// same program as the device.
#[test]
fn every_built_program_computes_its_closed_form() {
    for case in cases(Determinism::Bounded) {
        let p = program(&case);
        let inputs = memory(&case);
        let mut reference = inputs.clone();
        run_reference(&p, &mut reference).unwrap();
        let got = reference.reference("y").unwrap();
        let want = closed_form(&case, &inputs);
        for (k, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let same =
                (g.is_nan() && w.is_nan()) || g == w || (g - w).abs() <= 1e-9 * w.abs().max(1.0);
            assert!(
                same,
                "{:?} {}x{} runtime={}: y[{k}] = {g}, closed form {w}",
                case.spec.kind, case.rows, case.width, case.runtime
            );
        }
    }
}

/// A one-group program that folds `x` with `op` and lane 0 stores the result:
/// the ordered combine law, printed, on its own.
fn extremum_program(op: radix_kir::FoldOp, lanes: u64, n: u64) -> Program {
    extremum_program_at(op, radix_kir::FoldScope::Workgroup, lanes, n)
}

/// The extremum program with a fold of `scope`: a subgroup fold under a
/// one-subgroup workgroup folds on the subgroup's shuffles alone.
fn extremum_program_at(
    op: radix_kir::FoldOp,
    scope: radix_kir::FoldScope,
    lanes: u64,
    n: u64,
) -> Program {
    use radix_kir::build::expr::{eq, lit_u32, thread_x};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access, FoldOrder, Launch, ScalarType};
    let mut k = KernelBuilder::new("extremum");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let result = k.fold(
        op,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        Size::lit(n),
        |i| x.load(i),
    );
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        k.store(out.at(lit_u32(0)), result);
    });
    let mut p = ProgramBuilder::new("extremum", &Target::metal(), KernelTier::Default);
    p.determinism(Determinism::Deterministic);
    p.stage(k.finish(), Launch::linear(Size::lit(lanes), Size::lit(1)));
    p.build()
}

/// Inputs that exercise every branch of the ordered law: NaNs with distinct
/// payloads (the first coordinate must win), an all-NaN input, signed zeros
/// tied at the extremum (the first coordinate's sign must win), and
/// infinities.
fn ordered_law_inputs(n: usize) -> Vec<(&'static str, Vec<f32>)> {
    let nan = |payload: u32| f32::from_bits(0x7fc0_0000 | payload);
    let mut mixed = data(9, n, 3.0);
    mixed[3] = nan(1);
    mixed[200] = nan(2);
    let all_nan: Vec<f32> = (0..n).map(|i| nan(u32::try_from(i).unwrap() + 1)).collect();
    let mut zeros = vec![-1.0f32; n];
    zeros[250] = -0.0;
    zeros[5] = 0.0;
    zeros[133] = -0.0;
    let mut zeros_min = vec![1.0f32; n];
    zeros_min[7] = -0.0;
    zeros_min[135] = 0.0;
    let mut infinite = data(10, n, 3.0);
    infinite[17] = f32::INFINITY;
    infinite[290] = f32::NEG_INFINITY;
    vec![
        ("mixed with NaN", mixed),
        ("all NaN", all_nan),
        ("signed zeros at the max", zeros),
        ("signed zeros at the min", zeros_min),
        ("infinities", infinite),
    ]
}

#[test]
fn the_oracle_follows_the_ordered_law_on_the_extremum_inputs() {
    // Signed zeros: +0 at index 5 beats -0 at 133 and 250 for the maximum.
    let n = 300;
    let inputs = ordered_law_inputs(n);
    let p = extremum_program(radix_kir::FoldOp::Max, 128, n as u64);
    let mut m = Memory::new()
        .with_buffer("x", Buffer::from_f32(&inputs[2].1))
        .with_buffer("out", Buffer::zeroed(radix_kir::ScalarType::F32, 1));
    run(&p, &mut m).unwrap();
    assert_eq!(
        m.buffer("out").unwrap().f32s()[0].to_bits(),
        0.0f32.to_bits()
    );
    // All NaN: the first coordinate's payload wins.
    let p = extremum_program(radix_kir::FoldOp::Max, 128, n as u64);
    let mut m = Memory::new()
        .with_buffer("x", Buffer::from_f32(&inputs[1].1))
        .with_buffer("out", Buffer::zeroed(radix_kir::ScalarType::F32, 1));
    run(&p, &mut m).unwrap();
    assert_eq!(m.buffer("out").unwrap().f32s()[0].to_bits(), 0x7fc0_0001);
}

/// No rows, or rows of no columns: every class validates and runs
/// without a fault, and writes nothing.
#[test]
fn zero_rows_and_zero_width_run_and_write_nothing() {
    for class in [RowClass::Narrow, RowClass::Standard] {
        for kind in ["softmax", "causal", "rms", "layer"] {
            for (rows, width) in [(0, 64), (3, 0), (0, 0)] {
                let c = case(kind, rows, width, true, class, Determinism::Bounded);
                let p = program(&c);
                validate(&p, &Target::metal()).unwrap_or_else(|e| panic!("{e:?}"));
                for target in [Target::nvptx_sm80(), Target::amdgcn_gfx942()] {
                    validate(&program_for(&c, &target), &target)
                        .unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
                }
                let mut m = memory(&c).with_buffer("y", Buffer::from_f32(&[7.0; 4]));
                run(&p, &mut m)
                    .unwrap_or_else(|e| panic!("{kind} {rows}x{width} {class:?}: {e:?}"));
                assert!(
                    m.buffer("y").unwrap().f32s().iter().all(|v| *v == 7.0),
                    "{kind} {rows}x{width} {class:?} wrote an element"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Element types: each operand keeps its own type; the compute type is the
// widest value type.
// ---------------------------------------------------------------------------

/// `case` with every input of `elem`, gamma and beta of `affine`, and the
/// output of `out`.
fn typed(mut case: Case, elem: ScalarType, affine: ScalarType, out: ScalarType) -> Case {
    for param in &mut case.spec.params {
        match param {
            RowParam::Input(_, ty) | RowParam::ResidualRhs(_, ty) | RowParam::Mask(_, ty) => {
                *ty = elem
            }
            RowParam::Gamma(_, ty) | RowParam::Beta(_, ty) => *ty = affine,
            RowParam::Output(_, ty) | RowParam::ResidualOutput(_, ty) => *ty = out,
            RowParam::Epsilon(_, ty) => {
                *ty = if elem == ScalarType::F64 {
                    elem
                } else {
                    ScalarType::F32
                }
            }
            RowParam::Extent { .. } => {}
        }
    }
    case
}

/// `values` stored as `elem`: `f64` exactly, `bf16` truncated to its top
/// 16 bits (any bf16 is a valid input), `f32` as is.
fn stored(values: &[f32], elem: ScalarType) -> Buffer {
    match elem {
        ScalarType::F64 => Buffer::from_bytes(
            elem,
            values
                .iter()
                .flat_map(|v| f64::from(*v).to_le_bytes())
                .collect(),
        ),
        ScalarType::Bf16 => Buffer::from_bytes(
            elem,
            values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
        ),
        _ => Buffer::from_f32(values),
    }
}

/// The values a buffer of `f32`, `f64` or `bf16` holds, as `f64`.
fn held(buffer: &Buffer) -> Vec<f64> {
    match buffer.elem() {
        ScalarType::F64 => buffer
            .bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect(),
        ScalarType::Bf16 => buffer
            .bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)))
            .collect(),
        _ => buffer.f32s().into_iter().map(f64::from).collect(),
    }
}

/// The typed inputs of `case` (whose f32 memory is `inputs`), and the f32
/// memory holding exactly the values those typed buffers hold, for the
/// closed form.
fn typed_memory(case: &Case, inputs: &Memory) -> (Memory, Memory) {
    let mut device = inputs.clone();
    let mut exact = inputs.clone();
    for param in &case.spec.params {
        let (name, ty) = match param {
            RowParam::Input(name, ty)
            | RowParam::ResidualRhs(name, ty)
            | RowParam::Mask(name, ty)
            | RowParam::Gamma(name, ty)
            | RowParam::Beta(name, ty)
            | RowParam::Output(name, ty)
            | RowParam::ResidualOutput(name, ty) => (name, *ty),
            RowParam::Epsilon(name, ty) => {
                if *ty == ScalarType::F64 {
                    device = device.with_scalar(name, Value::F64(f64::from(1e-5f32)));
                }
                continue;
            }
            RowParam::Extent { .. } => continue,
        };
        let values = inputs.buffer(name).unwrap().f32s();
        let typed = stored(&values, ty);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "bf16 and f32 values are exact in f32"
        )]
        let exact_values: Vec<f32> = held(&typed).into_iter().map(|v| v as f32).collect();
        device = device.with_buffer(name, typed);
        exact = exact.with_buffer(name, Buffer::from_f32(&exact_values));
    }
    (device, exact)
}

fn typed_cases() -> Vec<(Case, ScalarType)> {
    let mut out = Vec::new();
    for kind in ["softmax", "masked", "rms", "rms-dynamic", "layer"] {
        for class in [RowClass::Narrow, RowClass::Standard] {
            let width = if kind == "masked" { 96 } else { 300 };
            for (elem, affine, output) in [
                (ScalarType::F64, ScalarType::F64, ScalarType::F64),
                (ScalarType::Bf16, ScalarType::F32, ScalarType::Bf16),
                (ScalarType::F32, ScalarType::F64, ScalarType::F32),
            ] {
                let base = case(kind, 5, width, false, class, Determinism::Bounded);
                out.push((typed(base, elem, affine, output), output));
            }
        }
    }
    out
}

/// A typed program loads each operand at its own type, computes at the
/// widest, and narrows only at the store: its exact run matches the closed
/// form of the values its buffers hold, to the output type's rounding.
#[test]
fn typed_programs_compute_their_closed_form_and_round_only_at_the_store() {
    for (case, output) in typed_cases() {
        let p = program(&case);
        let (device, exact) = typed_memory(&case, &memory(&case));
        let mut run_memory = device.clone();
        run(&p, &mut run_memory).unwrap_or_else(|e| panic!("{:?}: {e:?}", case.spec.kind));
        let got = held(run_memory.buffer("y").unwrap());
        let want = closed_form(&case, &exact);
        let compute_f64 = case.spec.params.iter().any(|param| {
            matches!(
                param,
                RowParam::Input(_, ScalarType::F64) | RowParam::Gamma(_, ScalarType::F64)
            )
        });
        // The store's rounding, plus the compute type's fold rounding.
        let relative = match output {
            ScalarType::Bf16 => 2f64.powi(-8) + 1e-5,
            ScalarType::F32 if !compute_f64 => 1e-5,
            ScalarType::F32 => 2f64.powi(-24) * 2.0,
            _ => 1e-12,
        };
        for (k, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= relative * w.abs().max(1e-3),
                "{:?} {:?} -> {output}: y[{k}] = {g}, closed form {w}",
                case.spec.kind,
                case.class
            );
        }
    }
}

/// An `f64` program prints for NVPTX; Metal and AMDGCN omit `Float64`, so both
/// are refused by the capability check, by name.
#[test]
fn f64_row_programs_print_for_llvm_and_metal_refuses_them_by_name() {
    let case = typed(
        case(
            "layer",
            5,
            300,
            false,
            RowClass::Narrow,
            Determinism::Bounded,
        ),
        ScalarType::F64,
        ScalarType::F64,
        ScalarType::F64,
    );
    let nvptx = Target::nvptx_sm80();
    validate(&program_for(&case, &nvptx), &nvptx).unwrap();

    let amdgcn = Target::amdgcn_gfx942();
    let amd_errors = validate(&program_for(&case, &amdgcn), &amdgcn).unwrap_err();
    assert!(
        amd_errors.iter().any(|e| e.to_string().contains("float64")),
        "{amd_errors:?}"
    );

    let metal_errors = validate(&program(&case), &Target::metal()).unwrap_err();
    assert!(
        metal_errors
            .iter()
            .any(|e| e.to_string().contains("float64")),
        "{metal_errors:?}"
    );
}

/// A row operand that is not a float is refused by name.
/// An `f64` program keeps an `f64` epsilon: it is not rounded to `f32` and
/// widened back. An `f32` program rounds it once.
#[test]
fn an_f64_epsilon_stays_f64_in_an_f64_program() {
    let literal = |elem| {
        let mut c = typed(
            case("rms", 5, 300, false, RowClass::Narrow, Determinism::Bounded),
            elem,
            elem,
            elem,
        );
        c.spec.epsilon = Some(Epsilon::Literal(1e-12));
        format!("{:?}", program_for(&c, &Target::nvptx_sm80()))
    };
    let wide = literal(ScalarType::F64);
    assert!(wide.contains("value: 1e-12"), "{wide}");
    let narrow = literal(ScalarType::F32);
    assert!(
        narrow.contains(&format!("value: {:?}", f64::from(1e-12_f32))),
        "{narrow}"
    );
}

#[test]
fn a_non_float_row_operand_is_refused_by_name() {
    let case = typed(
        case(
            "softmax",
            5,
            300,
            false,
            RowClass::Standard,
            Determinism::Bounded,
        ),
        ScalarType::I32,
        ScalarType::F32,
        ScalarType::F32,
    );
    let error = build(
        &case.spec,
        &Target::metal(),
        KernelTier::Default,
        case.class,
    )
    .unwrap_err();
    assert!(error.to_string().contains("not a float"), "{error}");
}

/// Compile Faber source through frontend, device program construction, and pass to `f`.
fn with_dense_add_norm<R>(
    source: &str,
    f: impl FnOnce(
        &radix_kir_lower::device_program::DeviceProgram,
        &[radix_kir_lower::KernelEmission],
        &radix_mir::ValidatedMir,
        &radix_mir::device::MirDeviceFunctionMetadataMap,
    ) -> R,
) -> R {
    use radix_hir::LibraryRegistry;
    use radix_kir_lower::device_program::{
        DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    };
    use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
    use radix_semantic::capability::FunctionProvenanceTable;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
    use radix_target::Target as CodegenTarget;

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis.success(),
        "semantic errors: {:?}",
        analysis.diagnostics
    );
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (device_program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions {
            split_recipes: true,
            ..Default::default()
        },
        None,
    )
    .expect("device program");
    f(
        &device_program,
        &emissions,
        &lowered.validated,
        &lowered.device_function_metadata,
    )
}

#[test]
fn dense_add_norm_two_outputs_validate_and_match_oracle() {
    use radix_kir::capability;
    use radix_kir_lower::recipes::{buffer_name, row_operands};

    let cases: &[(&str, usize, usize, bool, f32)] = &[
        (
            r#"
@ public
kernel dense_add_norm<size T, size D>(tensor<f32, [T, D]> left, tensor<f32, [T, D]> right, tensor<f32, [D]> weight, f32 epsilon) → tuple<tensor<f32, [T, D]>, tensor<f32, [T, D]>> {
    let tensor<f32, [T, D]> residual ← left + right
    let tensor<f32, [T, D]> normalized ← residual.rms_norm(axis 1, epsilon, weight)
    return tuple<tensor<f32, [T, D]>, tensor<f32, [T, D]>> [residual, normalized]
}
main {
    let tf32[8, 256] a ← tf32[8, 256] {}
    let tf32[8, 256] b ← tf32[8, 256] {}
    let tf32[256] w ← tf32[256] {}
    let tuple<tensor<f32, [8, 256]>, tensor<f32, [8, 256]>> out ← dense_add_norm<size 8, size 256>(a, b, w, 0.00001)
}
"#,
            8,
            256,
            false,
            1e-5,
        ),
        (
            r#"
@ public
kernel dense_add_norm_swapped<size T, size D>(tensor<f32, [T, D]> left, tensor<f32, [T, D]> right, tensor<f32, [D]> weight) → tuple<tensor<f32, [T, D]>, tensor<f32, [T, D]>> {
    let tensor<f32, [T, D]> residual ← left + right
    let tensor<f32, [T, D]> normalized ← residual.rms_norm(axis 1, 0.00001, weight)
    return tuple<tensor<f32, [T, D]>, tensor<f32, [T, D]>> [normalized, residual]
}
main {
    let tf32[3, 32] a ← tf32[3, 32] {}
    let tf32[3, 32] b ← tf32[3, 32] {}
    let tf32[32] w ← tf32[32] {}
    let tuple<tensor<f32, [3, 32]>, tensor<f32, [3, 32]>> out ← dense_add_norm_swapped<size 3, size 32>(a, b, w)
}
"#,
            3,
            32,
            true,
            1e-5,
        ),
    ];

    for &(source, rows, width, literal_eps, eps) in cases {
        with_dense_add_norm(source, |device_program, emissions, validated, metadata| {
            assert_eq!(device_program.kernels.len(), 1);
            let unit = &device_program.kernels[0];
            let emission = &emissions[0];
            let operands = row_operands(emission, &unit.plan).expect("dense_add_norm operands");
            let rhs_binding = operands.residual_rhs.expect("residual rhs binding");
            let res_binding = operands.residual_output.expect("residual output binding");
            let gamma_binding = operands.gamma.expect("gamma binding");
            assert_ne!(res_binding, operands.output);

            let left = data(11, rows * width, 2.0);
            let right = data(29, rows * width, 2.0);
            let gamma = data(47, width, 1.5);
            let mut expected_residual = Vec::with_capacity(rows * width);
            let mut expected_norm = Vec::with_capacity(rows * width);
            for r in 0..rows {
                let start = r * width;
                let row_sum: Vec<f64> = (0..width)
                    .map(|c| f64::from(left[start + c]) + f64::from(right[start + c]))
                    .collect();
                let mean_sq = row_sum.iter().map(|v| v * v).sum::<f64>() / width as f64;
                let scale = 1.0 / (mean_sq + f64::from(eps)).sqrt();
                for (c, &x) in row_sum.iter().enumerate() {
                    expected_residual.push(x);
                    expected_norm.push(x * scale * f64::from(gamma[c]));
                }
            }

            for target in [Target::metal(), Target::nvptx_sm80(), Target::cranelift()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|e| panic!("{} refused: {e:?}", target.id));
                assert!(!programs.is_empty());
                for program in &programs {
                    validate(program, &target)
                        .unwrap_or_else(|e| panic!("{} validate failed: {e:?}", target.id));
                    let report = capability::report(program, &target);
                    assert!(
                        report.is_supported(),
                        "{} capability unsupported: {}",
                        target.id,
                        report.render()
                    );

                    // Run the KIR oracle and check both residual and normalized outputs.
                    let mut memory = Memory::new()
                        .with_buffer(&buffer_name(operands.input), Buffer::from_f32(&left))
                        .with_buffer(&buffer_name(rhs_binding), Buffer::from_f32(&right))
                        .with_buffer(&buffer_name(gamma_binding), Buffer::from_f32(&gamma))
                        .with_buffer(
                            &buffer_name(res_binding),
                            Buffer::zeroed(ScalarType::F32, rows * width),
                        )
                        .with_buffer(
                            &buffer_name(operands.output),
                            Buffer::zeroed(ScalarType::F32, rows * width),
                        );
                    if !literal_eps
                        && let Some(radix_kir_lower::recipes::RowEpsilon::Binding(eps_b)) =
                            operands.epsilon
                    {
                        memory = memory.with_scalar(&buffer_name(eps_b), Value::F32(eps));
                    }
                    let exec = run(program, &mut memory).expect("oracle run");
                    assert_eq!(exec.fault, None, "{} {}", target.id, program.name);
                    let got_res = memory.buffer(&buffer_name(res_binding)).unwrap().f32s();
                    let got_norm = memory.buffer(&buffer_name(operands.output)).unwrap().f32s();
                    for (i, (&g, &w)) in got_res.iter().zip(&expected_residual).enumerate() {
                        assert!(
                            (f64::from(g) - w).abs() <= 1e-6 * w.abs().max(1.0),
                            "{} {} residual[{i}]: got {g}, want {w}",
                            target.id,
                            program.name
                        );
                    }
                    for (i, (&g, &w)) in got_norm.iter().zip(&expected_norm).enumerate() {
                        assert!(
                            (f64::from(g) - w).abs() <= 1e-5 * w.abs().max(1e-3),
                            "{} {} norm[{i}]: got {g}, want {w}",
                            target.id,
                            program.name
                        );
                    }
                }
            }
        });
    }

    // Negative refusal: TensorAdd followed by rms_norm on `left` (not `residual`) stays refused.
    let unrelated_add = r#"
@ public
kernel unrelated_add_norm<size T, size D>(tensor<f32, [T, D]> left, tensor<f32, [T, D]> right, tensor<f32, [D]> weight, f32 epsilon) → tuple<tensor<f32, [T, D]>, tensor<f32, [T, D]>> {
    let tensor<f32, [T, D]> sum_x ← left + right
    let tensor<f32, [T, D]> normalized ← left.rms_norm(axis 1, epsilon, weight)
    return tuple<tensor<f32, [T, D]>, tensor<f32, [T, D]>> [sum_x, normalized]
}
main {
    let tf32[4, 32] a ← tf32[4, 32] {}
    let tf32[4, 32] b ← tf32[4, 32] {}
    let tf32[32] w ← tf32[32] {}
    let tuple<tensor<f32, [4, 32]>, tensor<f32, [4, 32]>> out ← unrelated_add_norm<size 4, size 32>(a, b, w, 0.00001)
}
"#;
    with_dense_add_norm(unrelated_add, |device_program, emissions, _, _| {
        assert_eq!(device_program.kernels.len(), 1);
        assert!(matches!(
            row_operands(&emissions[0], &device_program.kernels[0].plan),
            Err(radix_kir_lower::LowerError::NotYet {
                recipe: "a row operation inside a larger kernel body"
            })
        ));
    });

    // Negative refusals directly on `row_operands`:
    // (a) duplicate residual output binding without normalized output,
    // (b) a third output resource,
    // (c) mismatched residual rhs element count,
    // (d) non-RMSNorm plan carrying an extra output.
    let valid_ref = r#"
@ public
kernel dense_add_norm_ref<size T, size D>(tensor<f32, [T, D]> left, tensor<f32, [T, D]> right, tensor<f32, [D]> weight, f32 epsilon) → tuple<tensor<f32, [T, D]>, tensor<f32, [T, D]>> {
    let tensor<f32, [T, D]> residual ← left + right
    let tensor<f32, [T, D]> normalized ← residual.rms_norm(axis 1, epsilon, weight)
    return tuple<tensor<f32, [T, D]>, tensor<f32, [T, D]>> [residual, normalized]
}
main {
    let tf32[4, 32] a ← tf32[4, 32] {}
    let tf32[4, 32] b ← tf32[4, 32] {}
    let tf32[32] w ← tf32[32] {}
    let tuple<tensor<f32, [4, 32]>, tensor<f32, [4, 32]>> out ← dense_add_norm_ref<size 4, size 32>(a, b, w, 0.00001)
}
"#;
    with_dense_add_norm(valid_ref, |device_program, emissions, _, _| {
        let plan = &device_program.kernels[0].plan;
        let base = &emissions[0];
        let refused = |emission: &radix_kir_lower::KernelEmission,
                       plan: &radix_kir_lower::CollectionKernelPlan| {
            assert!(
                matches!(
                    row_operands(emission, plan),
                    Err(radix_kir_lower::LowerError::NotYet {
                        recipe: "a row operation inside a larger kernel body"
                    })
                ),
                "expected refusal, got {:?}",
                row_operands(emission, plan)
            );
        };

        let mut dup = base.clone();
        dup.signature.extra_outputs[0].source_local = dup.signature.output.source_local;
        refused(&dup, plan);

        let mut three = base.clone();
        let mut third = three.signature.extra_outputs[0].clone();
        third.binding += 10;
        three.signature.extra_outputs.push(third);
        refused(&three, plan);

        let mut bad_rhs = base.clone();
        bad_rhs.signature.extra_inputs[0].element_count += 1;
        refused(&bad_rhs, plan);

        let layer_plan = radix_kir_lower::CollectionKernelPlan::LayerNormalization(
            radix_kir_lower::kernel_plan::LayerNormalizationPlan {
                dims: radix_kir_lower::kernel_plan::RowOpDims::Literal { rows: 4, width: 32 },
                axis: 1,
                epsilon: radix_kir_lower::kernel_plan::PlanEpsilon::Dynamic,
            },
        );
        refused(base, &layer_plan);
    });
}
