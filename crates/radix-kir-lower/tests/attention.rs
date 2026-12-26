//! Attention through KIR: build, validate, print, and run against the
//! independent oracle, a closed form written from the formulas alone, and a
//! physical Metal device.
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "test arithmetic over small shapes; the closed form indexes by position"
)]
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::parity::Tolerance;
use radix_kir::ir::{ArithOp, Constant, Place};
use radix_kir::{
    Determinism, Expr, Feature, KernelTier, Program, ScalarType, SerialLaw, Size, Stmt, Target,
    validate,
};
use radix_kir_lower::attention::{
    AttentionOperand, AttentionScale, AttentionSpec, CursorScalar, CursorSource, build,
    build_classes,
};
use radix_kir_oracle::{Buffer, Memory, run, run_reference};

/// One attention case: the spec and the shapes it runs at.
#[derive(Clone)]
struct Case {
    spec: AttentionSpec,
    rows: u64,
    capacity: u64,
    /// Cursor words `(position, valid_len_after, query_rows)` of the prefix
    /// form.
    cursor: Option<[u32; 3]>,
    /// Whether rows and capacity are run-time extents.
    runtime: bool,
}

fn case(
    kv_heads: u64,
    q_per_kv: u64,
    head_dim: u64,
    rows: u64,
    capacity: u64,
    cursor: Option<[u32; 3]>,
    runtime: bool,
    determinism: Determinism,
) -> Case {
    let dim = |runtime: bool, value: u64, buffer: &str, axis: u8| {
        if runtime {
            Size::extent(buffer, axis)
        } else {
            Size::lit(value)
        }
    };
    Case {
        spec: AttentionSpec {
            name: "attention".into(),
            q: AttentionOperand::new("q", ScalarType::F32),
            k: AttentionOperand::new("k", ScalarType::F32),
            v: AttentionOperand::new("v", ScalarType::F32),
            cursor: cursor
                .map(|_| CursorSource::Buffer(AttentionOperand::new("cursor", ScalarType::U32))),
            out: AttentionOperand::new("out", ScalarType::F32),
            kv_heads,
            q_per_kv,
            head_dim,
            scale: AttentionScale::Literal(1.0 / (head_dim as f32).sqrt()),
            query_rows: dim(runtime, rows, "q", 2),
            capacity: dim(runtime, capacity, "k", 1),
            determinism,
        },
        rows,
        capacity,
        cursor,
        runtime,
    }
}

fn cases(determinism: Determinism) -> Vec<Case> {
    let mut out = Vec::new();
    for runtime in [false, true] {
        // The causal live form: rows read tokens [0, row].
        out.push(case(2, 3, 64, 9, 9, None, runtime, determinism));
        out.push(case(1, 1, 32, 5, 5, None, runtime, determinism));
        out.push(case(2, 2, 128, 4, 4, None, runtime, determinism));
        // A head that is not a multiple of the subgroup width.
        out.push(case(1, 2, 20, 6, 6, None, runtime, determinism));
        out.push(case(2, 1, 48, 3, 3, None, runtime, determinism));
        // The prefix form: a decode row over a cache, a prefill chunk, a
        // cursor that bounds the valid length, rows past the cursor's rows.
        out.push(case(
            5,
            3,
            64,
            1,
            76,
            Some([60, 61, 1]),
            runtime,
            determinism,
        ));
        out.push(case(2, 3, 64, 4, 16, Some([0, 4, 4]), runtime, determinism));
        out.push(case(2, 2, 64, 5, 12, Some([3, 6, 4]), runtime, determinism));
        out.push(case(
            1,
            3,
            20,
            4,
            10,
            Some([2, 100, 3]),
            runtime,
            determinism,
        ));
    }
    out
}

fn program(case: &Case, target: &Target) -> Program {
    build(&case.spec, target, KernelTier::Default).expect("builds")
}

/// Deterministic pseudo-random values in `[-scale, scale]`.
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

fn elems(case: &Case) -> (usize, usize, usize) {
    let s = &case.spec;
    let heads = s.kv_heads * s.q_per_kv;
    (
        usize::try_from(heads * case.rows * s.head_dim).unwrap(),
        usize::try_from(s.kv_heads * case.capacity * s.head_dim).unwrap(),
        usize::try_from(case.rows * heads * s.head_dim).unwrap(),
    )
}

fn memory(case: &Case) -> Memory {
    let (q, kv, out) = elems(case);
    let mut m = Memory::new()
        .with_buffer("q", Buffer::from_f32(&data(1, q, 3.0)))
        .with_buffer("k", Buffer::from_f32(&data(2, kv, 3.0)))
        .with_buffer("v", Buffer::from_f32(&data(3, kv, 2.0)))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, out));
    if let Some([position, valid, rows]) = case.cursor {
        m = m.with_buffer("cursor", Buffer::from_u32(&[position, valid, rows, 0]));
    }
    if case.runtime {
        m = m
            .with_extent("q", 2, case.rows)
            .with_extent("k", 1, case.capacity);
    }
    m
}

/// Attention in closed form, `f64`, from the formulas alone: a plain
/// two-pass softmax over the tokens each row may read.
fn closed_form(case: &Case, inputs: &Memory) -> Vec<f64> {
    let s = &case.spec;
    let (heads, hd) = (
        usize::try_from(s.kv_heads * s.q_per_kv).unwrap(),
        usize::try_from(s.head_dim).unwrap(),
    );
    let (rows, capacity) = (
        usize::try_from(case.rows).unwrap(),
        usize::try_from(case.capacity).unwrap(),
    );
    let q_per_kv = usize::try_from(s.q_per_kv).unwrap();
    let read = |name: &str| -> Vec<f64> {
        inputs
            .buffer(name)
            .unwrap()
            .f32s()
            .into_iter()
            .map(f64::from)
            .collect()
    };
    let (q, k, v) = (read("q"), read("k"), read("v"));
    let mut out = vec![0.0; rows * heads * hd];
    for row in 0..rows {
        let end = match case.cursor {
            None => row + 1,
            Some([position, valid, query_rows]) => {
                if row >= usize::try_from(case.rows).unwrap() || row >= query_rows as usize {
                    0
                } else {
                    (position as usize + row + 1)
                        .min(valid as usize)
                        .min(capacity)
                }
            }
        };
        for head in 0..heads {
            let group = head / q_per_kv;
            let q_row = &q[(head * rows + row) * hd..][..hd];
            let scores: Vec<f64> = (0..end)
                .map(|token| {
                    let k_row = &k[(group * capacity + token) * hd..][..hd];
                    q_row.iter().zip(k_row).map(|(a, b)| a * b).sum::<f64>()
                        * f64::from(match s.scale {
                            AttentionScale::Literal(value) => value,
                            AttentionScale::Scalar(_)
                            | AttentionScale::Neg(_)
                            | AttentionScale::Binary(..) => unreachable!(),
                        })
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..hd {
                let weighted: f64 = (0..end)
                    .map(|token| weights[token] * v[(group * capacity + token) * hd + d])
                    .sum();
                out[row * heads * hd + head * hd + d] =
                    if end == 0 { 0.0 } else { weighted / total };
            }
        }
    }
    out
}

/// Per-element tolerance: the reduction bound over the work of one output
/// (`tokens * hd` terms) against the magnitude it carries, with the score
/// error (`exp` amplifies it by the weight) folded into the magnitude.
fn tolerances(case: &Case, inputs: &Memory) -> Vec<Tolerance> {
    let want = closed_form(case, inputs);
    let hd = usize::try_from(case.spec.head_dim).unwrap();
    let v = inputs.buffer("v").unwrap().f32s();
    let max_v = v.iter().map(|x| f64::from(x.abs())).fold(0.0, f64::max);
    want.iter()
        .map(|value| Tolerance::Reduction {
            n: usize::try_from(case.capacity).unwrap() * hd,
            // The magnitudes the output was computed from; scores are within
            // a few units, so the exp amplification is a small constant.
            sum_abs: 4.0 * (value.abs() + max_v),
        })
        .collect()
}

#[test]
fn every_case_validates_for_every_target() {
    for case in cases(Determinism::Bounded)
        .into_iter()
        .chain(cases(Determinism::Deterministic))
    {
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let p = program(&case, &target);
            validate(&p, &target)
                .unwrap_or_else(|e| panic!("{} {:?}: {e:?}", target.id, case.cursor));
        }
    }
}

#[test]
fn the_token_loop_names_its_serial_law() {
    let p = program(&cases(Determinism::Bounded)[0], &Target::metal());
    let mut laws = Vec::new();
    fn scan(block: &[Stmt], laws: &mut Vec<SerialLaw>) {
        for stmt in block {
            match stmt {
                Stmt::For { law, body, .. } => {
                    laws.extend(*law);
                    scan(body, laws);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    scan(then_block, laws);
                    scan(else_block, laws);
                }
                Stmt::Loop { body } => scan(body, laws),
                _ => {}
            }
        }
    }
    scan(&p.stages[0].kernel().expect("kernel stage").body, &mut laws);
    assert_eq!(laws, [SerialLaw::StreamingSoftmax]);
    assert!(
        radix_kir::dump::dump(&p).contains("law streaming-softmax"),
        "the dump names the law"
    );
}

#[test]
fn token_offset_is_bound_once_per_iteration() {
    fn find_loop(block: &[Stmt]) -> Option<&[Stmt]> {
        for stmt in block {
            match stmt {
                Stmt::For {
                    law: Some(SerialLaw::StreamingSoftmax),
                    body,
                    ..
                } => return Some(body),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if let Some(body) = find_loop(then_block).or_else(|| find_loop(else_block)) {
                        return Some(body);
                    }
                }
                _ => {}
            }
        }
        None
    }
    for case in cases(Determinism::Deterministic) {
        let p = program(&case, &Target::metal());
        let body =
            find_loop(&p.stages[0].kernel().expect("kernel stage").body).expect("streaming loop");
        assert!(matches!(
            body.first(),
            Some(Stmt::Let {
                value: radix_kir::Expr::Arith(radix_kir::ir::ArithOp::WrapAdd, _, _),
                ..
            })
        ));
    }
}

#[test]
fn the_serial_law_needs_a_unit_step() {
    let mut p = program(&cases(Determinism::Bounded)[0], &Target::metal());
    fn widen(block: &mut [Stmt]) {
        for stmt in block {
            match stmt {
                Stmt::For {
                    law: Some(_), step, ..
                } => *step = Size::lit(2),
                Stmt::For { body, .. } | Stmt::Loop { body } => widen(body),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    widen(then_block);
                    widen(else_block);
                }
                _ => {}
            }
        }
    }
    let Some(kernel) = p.stages[0].kernel_mut() else {
        unreachable!("kernel stage")
    };
    widen(&mut kernel.body);
    let report = validate(&p, &Target::metal()).unwrap_err();
    assert!(
        report
            .iter()
            .any(|e| e.to_string().contains("streaming-softmax")),
        "{report:?}"
    );
}

#[test]
fn the_oracle_reference_matches_the_closed_form() {
    for case in cases(Determinism::Bounded) {
        let p = program(&case, &Target::metal());
        let inputs = memory(&case);
        let mut reference = inputs.clone();
        run_reference(&p, &mut reference).unwrap_or_else(|e| panic!("{:?}: {e}", case.cursor));
        let got = reference.reference("out").unwrap();
        let want = closed_form(&case, &inputs);
        for (index, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                "{:?} head_dim {} out[{index}]: {a} vs {b}",
                case.cursor,
                case.spec.head_dim
            );
        }
    }
}

#[test]
fn the_oracle_exact_run_is_within_the_bound() {
    for case in cases(Determinism::Bounded) {
        let p = program(&case, &Target::metal());
        let inputs = memory(&case);
        let mut exact = inputs.clone();
        run(&p, &mut exact).unwrap_or_else(|e| panic!("{:?}: {e}", case.cursor));
        let got = exact.buffer("out").unwrap().f32s();
        let want = closed_form(&case, &inputs);
        let bounds = tolerances(&case, &inputs);
        for (index, ((&g, w), t)) in got.iter().zip(&want).zip(&bounds).enumerate() {
            let Tolerance::Reduction { n, sum_abs } = t else {
                unreachable!()
            };
            assert!(
                radix_kir_oracle::reduction_within_bound(g, *w, *n, *sum_abs),
                "{:?} hd {} out[{index}]: {g} vs {w}",
                case.cursor,
                case.spec.head_dim
            );
        }
    }
}

/// A token whose score is `-inf` (a masked or overflowed key) carries no
/// weight, whether it is the first token or a later one; the running maximum
/// stays `-inf` until a finite score arrives and must not poison the
/// denominator with `exp(-inf - -inf)`.
#[test]
fn a_leading_token_scoring_negative_infinity_carries_no_weight() {
    let case = case(1, 1, 32, 5, 5, None, false, Determinism::Bounded);
    let (q, kv, out) = elems(&case);
    let hd = usize::try_from(case.spec.head_dim).unwrap();
    // Every query reads element 0 with weight one; token 0's key is `-inf`
    // there, so its score is `-inf` for every row.
    let mut queries = data(1, q, 3.0);
    for row in 0..usize::try_from(case.rows).unwrap() {
        queries[row * hd] = 1.0;
    }
    let mut keys = data(2, kv, 3.0);
    keys[0] = f32::NEG_INFINITY;
    let inputs = Memory::new()
        .with_buffer("q", Buffer::from_f32(&queries))
        .with_buffer("k", Buffer::from_f32(&keys))
        .with_buffer("v", Buffer::from_f32(&data(3, kv, 2.0)))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, out));
    let p = program(&case, &Target::metal());
    let mut exact = inputs.clone();
    run(&p, &mut exact).unwrap();
    let got = exact.buffer("out").unwrap().f32s();
    let want = closed_form(&case, &inputs);
    let bounds = tolerances(&case, &inputs);
    // Row 0 reads only token 0: every score is `-inf` and nothing is defined.
    // Every later row has a finite token.
    for (index, ((&g, w), t)) in got.iter().zip(&want).zip(&bounds).enumerate().skip(hd) {
        let Tolerance::Reduction { n, sum_abs } = t else {
            unreachable!()
        };
        assert!(
            radix_kir_oracle::reduction_within_bound(g, *w, *n, *sum_abs),
            "out[{index}]: {g} vs {w}"
        );
    }
}

#[test]
fn rows_the_cursor_excludes_write_zeros() {
    // Rows at or past the cursor's row count read no tokens.
    let case = case(
        2,
        2,
        64,
        5,
        12,
        Some([3, 6, 4]),
        false,
        Determinism::Bounded,
    );
    let p = program(&case, &Target::metal());
    let mut m = memory(&case);
    run(&p, &mut m).unwrap();
    let out = m.buffer("out").unwrap().f32s();
    let hidden =
        usize::try_from(case.spec.kv_heads * case.spec.q_per_kv * case.spec.head_dim).unwrap();
    assert!(out[4 * hidden..5 * hidden].iter().all(|&v| v == 0.0));
    assert!(out[3 * hidden..4 * hidden].iter().any(|&v| v != 0.0));
}

/// The packed launch: a 128-lane workgroup holds `128 / W` subgroups and
/// `ceil(pairs / (128 / W))` workgroups run the pairs; targets without the
/// subgroup broadcast and shuffle (and uniform-control WGSL) keep one pair
/// per workgroup. 54 pairs is a tail workgroup on metal (54 % 4 = 2) and a
/// whole one on amdgcn (54 % 2 = 0).
#[test]
fn the_launch_packs_subgroups_per_row_and_head() {
    let case = case(2, 3, 64, 9, 9, None, true, Determinism::Bounded);
    let pairs = 9 * 6u64;
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::wgsl(),
        Target::cranelift(),
    ] {
        let p = program(&case, &target);
        let launch = &p.stages[0].launch;
        let bindings = radix_kir::NamedExtents::new()
            .with("q", 2, 9)
            .with("k", 1, 9);
        let (workgroup, grid) = launch.eval(&bindings).unwrap();
        let packed = target.subgroup_width > 1
            && 128 % target.subgroup_width == 0
            && !target.uniform_control_required
            && target.supports(Feature::SubgroupBroadcast)
            && target.supports(Feature::SubgroupShuffle);
        if packed {
            let per_group = 128 / u64::from(target.subgroup_width);
            assert_eq!(workgroup, [128, 1, 1], "{}", target.id);
            assert_eq!(grid, [pairs.div_ceil(per_group), 1, 1], "{}", target.id);
        } else {
            assert_eq!(
                workgroup,
                [u64::from(target.subgroup_width), 1, 1],
                "{}",
                target.id
            );
            assert_eq!(grid, [pairs, 1, 1], "{}", target.id);
        }
    }
}

/// The packed butterfly and the `Defined(width)` fold are the same sum in
/// the same order: on every GPU target, each Deterministic case's oracle
/// output bytes are equal to the same program built for a clone target
/// without `SubgroupBroadcast`/`SubgroupShuffle` (the fold path, one pair
/// per workgroup). Cases with `rows * heads` indivisible by the packed
/// subgroup count (5 and 54 against 4 and 2) run tail workgroups whose dead
/// pairs write nothing.
#[test]
fn packed_attention_and_the_fold_path_give_the_same_oracle_bytes() {
    let fold_target = |target: &Target| {
        let mut clone = target.clone();
        clone.features.retain(|feature| {
            !matches!(
                feature,
                Feature::SubgroupBroadcast | Feature::SubgroupShuffle
            )
        });
        clone
    };
    for case in cases(Determinism::Deterministic) {
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let packed = program(&case, &target);
            let folded = program(&case, &fold_target(&target));
            let inputs = memory(&case);
            let mut packed_out = inputs.clone();
            run(&packed, &mut packed_out)
                .unwrap_or_else(|e| panic!("{} {:?}: {e}", target.id, case.cursor));
            let mut folded_out = inputs.clone();
            run(&folded, &mut folded_out)
                .unwrap_or_else(|e| panic!("{} {:?}: {e}", target.id, case.cursor));
            assert_eq!(
                packed_out.buffer("out").unwrap().bytes(),
                folded_out.buffer("out").unwrap().bytes(),
                "{} {:?}",
                target.id,
                case.cursor
            );
        }
    }
}

/// A pair count above `2^32 - 1` cannot wrap the unit arithmetic: the
/// packed binds compute the pair count and the workgroup count in u64, so a
/// shape whose `rows * heads` exceeds a u32 product builds and validates.
/// (A launched call of that size stays the dispatcher's refusal; this is
/// the kernel's arithmetic, which a narrower bind would wrap before that.)
#[test]
fn a_pair_count_above_two_to_the_32_builds_and_validates() {
    let mut spec = case(32, 32, 4, 1, 1, None, false, Determinism::Bounded).spec;
    // (2^22 + 1) * 2^10 = 2^32 + 1024 pairs; the packed grid is their
    // ceil(/4), far below every target's grid cap.
    spec.query_rows = Size::lit(4_194_305);
    spec.capacity = Size::lit(1);
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let p = build(&spec, &target, KernelTier::Default).expect("builds");
        validate(&p, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
    }
}

#[test]
fn unsupported_operands_are_refused_by_name() {
    let base = case(1, 1, 64, 4, 4, None, false, Determinism::Bounded);
    let refused = |edit: &dyn Fn(&mut AttentionSpec)| {
        let mut spec = base.spec.clone();
        edit(&mut spec);
        build(&spec, &Target::metal(), KernelTier::Default)
            .unwrap_err()
            .to_string()
    };
    assert!(refused(&|s| s.q.elem = ScalarType::F64).contains("f32 or bf16"));
    assert!(refused(&|s| s.head_dim = 0).contains("zero"));
    assert!(refused(&|s| s.head_dim = 4096).contains("wider"));
    assert!(refused(&|s| s.scale = AttentionScale::Literal(0.0)).contains("scale"));
    assert!(
        refused(
            &|s| s.cursor = Some(CursorSource::Buffer(AttentionOperand::new(
                "cursor",
                ScalarType::I32
            )))
        )
        .contains("cursor")
    );
}

#[test]
fn every_case_validates_for_gpu_targets() {
    for case in cases(Determinism::Bounded)
        .into_iter()
        .chain(cases(Determinism::Deterministic))
    {
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let p = program(&case, &target);
            validate(&p, &target)
                .unwrap_or_else(|e| panic!("{} {:?}: {e:?}", target.id, case.cursor));
        }
    }
}

#[test]
fn the_class_list_is_one_always_program() {
    let case = &cases(Determinism::Bounded)[0];
    let classes = build_classes(&case.spec, &Target::metal(), KernelTier::Default).unwrap();
    assert_eq!(classes.len(), 1);
    assert!(classes[0].selection.is_none());
}

#[test]
fn rescale_guard_handles_decreasing_and_infinite_scores() {
    let case = case(1, 1, 32, 2, 2, None, false, Determinism::Deterministic);
    let (q, kv, out) = elems(&case);
    let mut queries = vec![0.0; q];
    queries[0] = 1.0;
    queries[32] = 1.0;
    let mut keys = vec![0.0; kv];
    keys[0] = 2.0;
    keys[32] = 1.0;
    let mut values = vec![0.0; kv];
    values[0] = 2.0;
    values[32] = 6.0;
    let p = program(&case, &Target::metal());
    fn guarded(block: &[Stmt]) -> bool {
        block.iter().any(|stmt| match stmt {
            Stmt::For {
                law: Some(SerialLaw::StreamingSoftmax),
                body,
                ..
            } => body
                .iter()
                .any(|s| matches!(s, Stmt::If { else_block, .. } if !else_block.is_empty())),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => guarded(then_block) || guarded(else_block),
            _ => false,
        })
    }
    assert!(guarded(&p.stages[0].kernel().unwrap().body));
    let execute = |keys: &[f32]| {
        let mut mem = Memory::new()
            .with_buffer("q", Buffer::from_f32(&queries))
            .with_buffer("k", Buffer::from_f32(keys))
            .with_buffer("v", Buffer::from_f32(&values))
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, out));
        run(&p, &mut mem).unwrap();
        mem.buffer("out").unwrap().f32s()
    };
    let result = execute(&keys);
    let weight = (-match case.spec.scale {
        AttentionScale::Literal(value) => value,
        AttentionScale::Scalar(_) | AttentionScale::Neg(_) | AttentionScale::Binary(..) => {
            unreachable!()
        }
    })
    .exp();
    assert!((result[32] - (2.0 + 6.0 * weight) / (1.0 + weight)).abs() < 1e-6);
    keys[0] = f32::INFINITY;
    assert!(execute(&keys)[32].is_nan());
}

/// The query row index is computed in 64 bits. A packed launch admits more
/// than `2^32` `(row, head)` pairs, so a `head * query_rows + row` product
/// narrowed through a u32 conversion before it widens wraps and reads
/// another head's query row. The body converts each operand first, and the
/// pair and workgroup arithmetic is u64 too: no u64 conversion in the body
/// wraps a 32-bit sum or product.
#[test]
fn the_query_row_index_is_computed_in_64_bits() {
    let mut specs: Vec<(String, AttentionSpec)> = cases(Determinism::Bounded)
        .into_iter()
        .map(|case| (format!("{:?}", case.cursor), case.spec))
        .collect();
    // (2^22 + 1) * 2^10 = 2^32 + 1024 pairs: the shape whose u32 row-and-head
    // product wraps.
    let mut wide = case(32, 32, 4, 1, 1, None, false, Determinism::Bounded).spec;
    wide.query_rows = Size::lit(4_194_305);
    wide.capacity = Size::lit(1);
    specs.push(("2^32 pairs".to_owned(), wide));
    for (name, spec) in specs {
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
            Target::wgsl(),
        ] {
            let p = build(&spec, &target, KernelTier::Default).expect("builds");
            let body = &p.stages[0].kernel().expect("a kernel stage").body;
            let mut narrowed = Vec::new();
            let mut hit = |e: &Expr| {
                if let Expr::Convert { value, to, .. } = e
                    && *to == ScalarType::U64
                    && matches!(&**value, Expr::Arith(op, _, _)
                    if matches!(
                        op,
                        ArithOp::Mul | ArithOp::Add | ArithOp::WrapMul | ArithOp::WrapAdd
                    ))
                {
                    narrowed.push(format!("{e:?}"));
                }
            };
            walk_block(body, &mut hit);
            assert!(
                narrowed.is_empty(),
                "{} {name}: a u64 conversion wraps 32-bit arithmetic: {narrowed:#?}",
                target.id
            );
            let mut row_product = false;
            let mut hit = |e: &Expr| {
                if let Expr::Arith(op, a, b) = e
                    && *op == ArithOp::WrapMul
                    && matches!(
                        &**a,
                        Expr::Convert {
                            to: ScalarType::U64,
                            ..
                        }
                    )
                    && matches!(
                        &**b,
                        Expr::Convert {
                            to: ScalarType::U64,
                            ..
                        }
                    )
                {
                    row_product = true;
                }
            };
            walk_block(body, &mut hit);
            assert!(
                row_product,
                "{} {name}: no u64 product of converted row and head counts",
                target.id
            );
        }
    }
}

fn walk_block(block: &[Stmt], hit: &mut impl FnMut(&Expr)) {
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => walk_expr(value, hit),
            Stmt::Store { value, .. } => walk_expr(value, hit),
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                walk_expr(cond, hit);
                walk_block(then_block, hit);
                walk_block(else_block, hit);
            }
            Stmt::For { from, to, body, .. } => {
                walk_expr(from, hit);
                walk_expr(to, hit);
                walk_block(body, hit);
            }
            Stmt::Loop { body } => walk_block(body, hit),
            _ => {}
        }
    }
}

fn walk_expr(e: &Expr, hit: &mut impl FnMut(&Expr)) {
    hit(e);
    for child in e.children() {
        walk_expr(child, hit);
    }
}

#[test]
fn streaming_softmax_loop_has_no_checked_integer_adds() {
    fn find_loop(block: &[Stmt]) -> Option<&[Stmt]> {
        for stmt in block {
            match stmt {
                Stmt::For {
                    law: Some(SerialLaw::StreamingSoftmax),
                    body,
                    ..
                } => return Some(body),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if let Some(body) = find_loop(then_block).or_else(|| find_loop(else_block)) {
                        return Some(body);
                    }
                }
                _ => {}
            }
        }
        None
    }

    let mut specs: Vec<AttentionSpec> = cases(Determinism::Bounded)
        .into_iter()
        .map(|case| case.spec)
        .collect();
    let mut gqa_7b = case(4, 7, 128, 1, 16_384, None, false, Determinism::Bounded).spec;
    gqa_7b.name = "builtin_gqa_decode".to_owned();
    gqa_7b.cursor = Some(CursorSource::Scalars {
        valid_len: CursorScalar::Binding("valid_len".to_owned()),
        pos: CursorScalar::Binding("query_pos".to_owned()),
    });
    specs.push(gqa_7b);

    for spec in specs {
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let p = build(&spec, &target, KernelTier::Default).expect("builds");
            validate(&p, &target).expect("validates");
            let body = find_loop(&p.stages[0].kernel().expect("kernel stage").body).expect("loop");
            let mut checked_loads = Vec::new();
            let mut hit = |e: &Expr| {
                if let Expr::Load {
                    from: Place::Buffer { index, .. },
                    ..
                } = e
                    && !matches!(&**index, Expr::Arith(ArithOp::WrapAdd, _, _))
                {
                    checked_loads.push(format!("{e:?}"));
                }
                if let Expr::Arith(ArithOp::Add, a, b) = e
                    && (matches!(
                        &**a,
                        Expr::Convert { .. } | Expr::Const(Constant::Int { .. })
                    ) || matches!(
                        &**b,
                        Expr::Convert { .. } | Expr::Const(Constant::Int { .. })
                    ))
                {
                    checked_loads.push(format!("{e:?}"));
                }
            };
            walk_block(body, &mut hit);
            assert!(
                checked_loads.is_empty(),
                "{} {}: inner valid_len loop has checked address/index add: {checked_loads:#?}",
                target.id,
                spec.name
            );
        }
    }
}
