use super::*;
use radix_kir::build::expr::{convert, ge, lit_bool, lit_u64, lt};
use radix_kir::ir::{FaultRecord, StorePolicy};
use radix_kir_oracle::{Buffer, Memory, run};

fn virtual_spec(op: FoldOp, limit: u64, faulting: bool) -> GridReduceSpec {
    let coord = VarId(TERM_VAR_BASE);
    let mut block = Vec::new();
    if faulting {
        block.push(Stmt::If {
            cond: ge(Expr::Var(coord), lit_u64(5)),
            then_block: vec![Stmt::Fault(FaultRecord {
                code: radix_kir::FAULT_FATAL_BOUNDS,
                detail: None,
            })],
            else_block: Vec::new(),
        });
    }
    GridReduceSpec {
        ordered: true,
        name: "virtual".into(),
        op,
        elem: ScalarType::F32,
        value: crate::lane::ReduceValue::Number,
        term: None,
        virtual_domain: Some(VirtualDomain {
            extents: vec![10],
            term: TermStage {
                coords: vec![coord],
                element: VarId(TERM_VAR_BASE + 1),
                element_scalar: ScalarType::F32,
                element_lanes: 1,
                block,
                value: convert(Expr::Var(coord), ScalarType::F32),
                value_scalar: ScalarType::F32,
                captures: vec![],
            },
            membership: Some(VirtualPredicate {
                block: vec![],
                value: if limit == 0 {
                    lit_bool(false)
                } else {
                    lt(Expr::Var(coord), lit_u64(limit))
                },
                captures: vec![],
            }),
            result_presence: Some("present".into()),
            fallback: None,
        }),
        group: None,
        group_captures: vec![],
        group_empty: None,
        input: "unused".into(),
        output: "out".into(),
        output_elem: ScalarType::F32,
        output_policy: StorePolicy::Plain,
        out_index: OutIndex::Const(0),
        arg_coords: ArgCoords::Flat,
        count: Size::lit(10),
        determinism: Determinism::Deterministic,
        combine: GridCombine::TwoStage,
    }
}

#[test]
fn fused_virtual_sum_uses_coordinates_without_a_source_or_terms_scratch() {
    let spec = virtual_spec(FoldOp::Sum, 5, false);
    let target = Target::metal();
    let program = build(&spec, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    println!(
        "fused virtual sum KIR:\n{}",
        radix_kir::dump::dump(&program)
    );
    assert!(program.scratch.iter().all(|s| s.name != "virtual_terms"));
    let mut memory = Memory::new()
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 4))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 4));
    run(&program, &mut memory).unwrap();
    assert_eq!(memory.buffer("out").unwrap().f32s()[0], 10.0);
}

#[test]
fn virtual_tensor_reads_fuse_only_with_proven_bounds() {
    use radix_kir::build::expr::{buffer_at, load};
    for (count, fused) in [(10, true), (9, false)] {
        let mut spec = virtual_spec(FoldOp::ArgMin, 5, false);
        spec.output_elem = ScalarType::U64;
        let term = &mut spec.virtual_domain.as_mut().unwrap().term;
        term.value = load(buffer_at("table", Expr::Var(term.coords[0])));
        term.captures.push(TermCapture::Tensor {
            name: "table".into(),
            elem: ScalarType::F32,
            axes: vec![0],
            static_count: Some(count),
            static_extents: Some(vec![count]),
        });
        let target = Target::metal();
        let program = build(&spec, &target, KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
        assert_eq!(
            program.scratch.iter().all(|s| s.name != "virtual_terms"),
            fused
        );
        if fused {
            let mut memory = Memory::new()
                .with_buffer(
                    "table",
                    Buffer::from_f32(&[5., 3., 1., 1., 4., 0., 0., 0., 0., 0.]),
                )
                .with_buffer("out", Buffer::zeroed(ScalarType::U64, 1))
                .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
            run(&program, &mut memory).unwrap();
            assert_eq!(
                u64::from_le_bytes(memory.buffer("out").unwrap().bytes().try_into().unwrap()),
                2
            );
        }
    }
}

#[test]
fn virtual_multi_buffer_argmin_matches_independent_oracle() {
    use radix_kir::build::expr::{add, buffer_at, load};
    let left = [9., 1., 8., 2., 4., 3., 7., 6., 5., 0.];
    let right = [0., 5., 1., 0., 3., 1., 2., 1., 0., 9.];
    let expected = left
        .iter()
        .zip(right.iter())
        .enumerate()
        .min_by(|(_, (a, b)), (_, (c, d))| {
            let x: f32 = **a + **b;
            let y: f32 = **c + **d;
            x.total_cmp(&y)
        })
        .unwrap()
        .0 as u64;
    let mut spec = virtual_spec(FoldOp::ArgMin, 10, false);
    spec.output_elem = ScalarType::U64;
    let term = &mut spec.virtual_domain.as_mut().unwrap().term;
    let coord = Expr::Var(term.coords[0]);
    term.value = add(
        load(buffer_at("left", coord.clone())),
        load(buffer_at("right", coord)),
    );
    for name in ["left", "right"] {
        term.captures.push(TermCapture::Tensor {
            name: name.into(),
            elem: ScalarType::F32,
            axes: vec![0],
            static_count: Some(10),
            static_extents: Some(vec![10]),
        });
    }
    let target = Target::metal();
    let program = build(&spec, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    assert!(program.scratch.iter().all(|s| s.name != "virtual_terms"));
    let mut memory = Memory::new()
        .with_buffer("left", Buffer::from_f32(&left))
        .with_buffer("right", Buffer::from_f32(&right))
        .with_buffer("out", Buffer::zeroed(ScalarType::U64, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    run(&program, &mut memory).unwrap();
    assert_eq!(
        u64::from_le_bytes(memory.buffer("out").unwrap().bytes().try_into().unwrap()),
        expected
    );
}

#[test]
fn virtual_seven_table_reads_fuse_with_wide_score() {
    use radix_kir::build::expr::{add, buffer_at, lit_int, load};
    let mut spec = virtual_spec(FoldOp::ArgMin, 10, false);
    spec.output_elem = ScalarType::U64;
    let term = &mut spec.virtual_domain.as_mut().unwrap().term;
    let mut score = lit_int(ScalarType::I64, 0);
    for n in 0..7 {
        let id = VarId(TERM_VAR_BASE + 10 + n);
        term.block.push(Stmt::Let {
            var: id,
            value: convert(
                load(buffer_at("table", Expr::Var(term.coords[0]))),
                ScalarType::I64,
            ),
        });
        score = add(score, Expr::Var(id));
    }
    term.value = score;
    term.value_scalar = ScalarType::I64;
    term.captures.push(TermCapture::Tensor {
        name: "table".into(),
        elem: ScalarType::I32,
        axes: vec![0],
        static_count: Some(10),
        static_extents: Some(vec![10]),
    });
    let target = Target::metal();
    let program = build(&spec, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    assert!(program.scratch.iter().all(|s| s.name != "virtual_terms"));
}

#[test]
fn virtual_dependent_read_and_data_fault_remain_staged() {
    use radix_kir::build::expr::{buffer_at, lit_int, load};
    use radix_kir::ir::CompareOp;
    for dependent in [false, true] {
        let mut spec = virtual_spec(FoldOp::ArgMin, 5, false);
        spec.output_elem = ScalarType::U64;
        let term = &mut spec.virtual_domain.as_mut().unwrap().term;
        let read = load(buffer_at("table", Expr::Var(term.coords[0])));
        term.value_scalar = ScalarType::I32;
        term.captures.push(TermCapture::Tensor {
            name: "table".into(),
            elem: ScalarType::I32,
            axes: vec![0],
            static_count: Some(10),
            static_extents: Some(vec![10]),
        });
        if dependent {
            term.value = load(buffer_at("table", read));
        } else {
            let cell = VarId(TERM_VAR_BASE + 10);
            term.block.push(Stmt::Let {
                var: cell,
                value: read,
            });
            term.block.push(Stmt::If {
                cond: Expr::Compare(
                    CompareOp::Gt,
                    Box::new(Expr::Var(cell)),
                    Box::new(lit_int(ScalarType::I32, 0)),
                ),
                then_block: vec![Stmt::Fault(FaultRecord {
                    code: radix_kir::FAULT_FATAL_BOUNDS,
                    detail: None,
                })],
                else_block: vec![],
            });
            term.value = Expr::Var(cell);
        }
        let program = build(&spec, &Target::metal(), KernelTier::Default).unwrap();
        assert!(program.scratch.iter().any(|s| s.name == "virtual_terms"));
    }
}

#[test]
fn masked_faulting_term_and_extremum_presence_are_preserved() {
    for (limit, expected) in [(5, Some(4.0)), (0, None)] {
        let spec = virtual_spec(FoldOp::Max, limit, true);
        let target = Target::metal();
        let program = build(&spec, &target, KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
        println!(
            "staged virtual extremum KIR:\n{}",
            radix_kir::dump::dump(&program)
        );
        assert!(program.scratch.iter().any(|s| s.name == "virtual_terms"));
        let mut memory = Memory::new()
            .with_buffer("out", Buffer::from_f32(&[123.0]))
            .with_buffer("present", Buffer::zeroed(ScalarType::U32, 4));
        run(&program, &mut memory).unwrap();
        if let Some(value) = expected {
            assert_eq!(memory.buffer("out").unwrap().f32s()[0], value);
            assert_eq!(memory.buffer("present").unwrap().u32s()[0], 1);
        } else {
            assert_eq!(memory.buffer("out").unwrap().f32s()[0], 123.0);
            assert_eq!(memory.buffer("present").unwrap().u32s()[0], 0);
        }
    }
}

#[test]
fn virtual_identities_count_and_boolean_folds() {
    let target = Target::metal();
    for (op, expected) in [(FoldOp::Sum, 0.0), (FoldOp::Product, 1.0)] {
        let program = build(&virtual_spec(op, 0, false), &target, KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let mut memory = Memory::new()
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, 1))
            .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
        run(&program, &mut memory).unwrap();
        assert_eq!(memory.buffer("out").unwrap().f32s()[0], expected);
    }
    for (op, expected) in [(FoldOp::Count, 3u64), (FoldOp::All, 0), (FoldOp::Any, 1)] {
        let mut spec = virtual_spec(op, 5, false);
        let virtual_domain = spec.virtual_domain.as_mut().unwrap();
        virtual_domain.term.value = lt(Expr::Var(VarId(TERM_VAR_BASE)), lit_u64(3));
        virtual_domain.term.value_scalar = ScalarType::Bool;
        spec.output_elem = if op == FoldOp::Count {
            ScalarType::U64
        } else {
            ScalarType::Bool
        };
        let program = build(&spec, &target, KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let mut memory = Memory::new()
            .with_buffer("out", Buffer::zeroed(spec.output_elem, 1))
            .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
        run(&program, &mut memory).unwrap();
        let bytes = memory.buffer("out").unwrap().bytes();
        let actual = if op == FoldOp::Count {
            u64::from_le_bytes(bytes.try_into().unwrap())
        } else {
            u64::from(bytes[0])
        };
        assert_eq!(actual, expected, "{op:?}");
    }
}

fn run_cpu(program: &Program, output_elem: ScalarType) -> (Vec<u8>, Vec<u8>, bool) {
    run_cpu_with_cells(program, output_elem, 1)
}

fn run_cpu_with_cells(
    program: &Program,
    output_elem: ScalarType,
    cells: usize,
) -> (Vec<u8>, Vec<u8>, bool) {
    use radix_kir::{ConstantValue, NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    use std::collections::BTreeMap;
    let extents = NamedExtents::new();
    let mut buffers = BTreeMap::from([
        (
            "out".to_owned(),
            if output_elem == ScalarType::F32 {
                123.0f32.to_le_bytes().to_vec()
            } else {
                vec![0; cells * output_elem.size_bytes() as usize]
            },
        ),
        ("present".to_owned(), vec![0; cells * 4]),
    ]);
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let len = scratch.len.eval(&extents).unwrap() as usize * ty.size_bytes() as usize;
        buffers.insert(scratch.name.clone(), vec![0; len.max(4)]);
    }
    let mut faulted = false;
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &Target::cranelift(), stage)
            .unwrap_or_else(|error| panic!("CPU stage {stage}: {error:?}"));
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .unwrap(),
                BindingSource::FaultRecord => vec![0; 16],
                _ => vec![],
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let read = &snapshots[name];
                let write = buffers.get_mut(name).unwrap();
                args.push(PackedArgRepr {
                    read: read.as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: 4,
                });
            } else {
                let bytes = &mut inline[i];
                args.push(PackedArgRepr {
                    read: bytes.as_mut_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).unwrap();
        let mut status = [0; 4];
        // SAFETY: arguments and backing buffers remain alive during this call.
        unsafe {
            (compiled.entry())(
                0,
                workgroup[0] * grid[0],
                args.as_ptr(),
                args.len(),
                status.as_mut_ptr(),
            );
        }
        faulted |= status[0] != 0;
    }
    (
        buffers.remove("out").unwrap(),
        buffers.remove("present").unwrap(),
        faulted,
    )
}

#[test]
fn virtual_cpu_kir_runs_masked_terms_and_presence() {
    let target = Target::cranelift();
    for (op, limit, faulting, expected, present) in [
        (FoldOp::Sum, 5, false, 10.0, 1),
        (FoldOp::Max, 5, true, 4.0, 1),
        (FoldOp::Max, 0, true, 123.0, 0),
    ] {
        println!("CPU virtual case: {op:?}, limit={limit}, staged={faulting}");
        let program = build(
            &virtual_spec(op, limit, faulting),
            &target,
            KernelTier::Default,
        )
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let (out, seen, faulted) = run_cpu(&program, ScalarType::F32);
        assert!(!faulted);
        assert_eq!(f32::from_le_bytes(out.try_into().unwrap()), expected);
        assert_eq!(u32::from_le_bytes(seen.try_into().unwrap()), present);
    }

    let mut multi = virtual_spec(FoldOp::Sum, 512, false);
    multi.count = Size::lit(600);
    multi.virtual_domain.as_mut().unwrap().extents = vec![600];
    let program = build(&multi, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    let (out, seen, faulted) = run_cpu(&program, ScalarType::F32);
    assert!(!faulted);
    assert_eq!(f32::from_le_bytes(out.try_into().unwrap()), 130_816.0);
    assert_eq!(u32::from_le_bytes(seen.try_into().unwrap()), 1);
}

#[test]
fn virtual_arg_winners_ignore_masked_partials_and_keep_source_order() {
    use radix_kir::build::expr::{eq, lit_f32, or, select};
    for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
        let mut spec = virtual_spec(op, 5, false);
        spec.count = Size::lit(600);
        spec.output_elem = ScalarType::U32;
        let domain = spec.virtual_domain.as_mut().unwrap();
        domain.extents = vec![600];
        let coord = Expr::Var(VarId(TERM_VAR_BASE));
        domain.membership.as_mut().unwrap().value = ge(coord.clone(), lit_u64(256));
        let tied = or(eq(coord.clone(), lit_u64(300)), eq(coord, lit_u64(520)));
        let (best, other) = if op == FoldOp::ArgMax {
            (5.0, -1.0)
        } else {
            (-5.0, 1.0)
        };
        domain.term.value = select(tied, lit_f32(best), lit_f32(other));
        for target in [Target::cranelift(), Target::metal()] {
            let program = build(&spec, &target, KernelTier::Default).unwrap();
            radix_kir::validate(&program, &target).unwrap();
            if target.kind == TargetKind::Cranelift {
                let (out, seen, faulted) = run_cpu(&program, ScalarType::U32);
                assert!(!faulted);
                assert_eq!(u32::from_le_bytes(out.try_into().unwrap()), 300);
                assert_eq!(u32::from_le_bytes(seen.try_into().unwrap()), 1);
            } else {
                let mut memory = Memory::new()
                    .with_buffer("out", Buffer::zeroed(ScalarType::U32, 1))
                    .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
                run(&program, &mut memory).unwrap();
                assert_eq!(memory.buffer("out").unwrap().u32s()[0], 300);
                assert_eq!(memory.buffer("present").unwrap().u32s()[0], 1);
            }
        }
        spec.virtual_domain
            .as_mut()
            .unwrap()
            .membership
            .as_mut()
            .unwrap()
            .value = lit_bool(false);
        let program = build(&spec, &Target::cranelift(), KernelTier::Default).unwrap();
        let (_, seen, faulted) = run_cpu(&program, ScalarType::U32);
        assert!(!faulted);
        assert_eq!(u32::from_le_bytes(seen.try_into().unwrap()), 0);
    }
}

#[test]
fn virtual_arg_winners_handle_nan_and_signed_zero_ties() {
    use radix_kir::build::expr::{eq, lit_f32, select};
    for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
        for (term, expected) in [
            (lit_f32(f32::NAN), 256),
            (
                select(
                    eq(Expr::Var(VarId(TERM_VAR_BASE)), lit_u64(256)),
                    lit_f32(-0.0),
                    lit_f32(0.0),
                ),
                256,
            ),
            (
                select(
                    eq(Expr::Var(VarId(TERM_VAR_BASE)), lit_u64(520)),
                    lit_f32(1.0),
                    lit_f32(f32::NAN),
                ),
                520,
            ),
        ] {
            let mut spec = virtual_spec(op, 5, false);
            spec.count = Size::lit(600);
            spec.output_elem = ScalarType::U32;
            let domain = spec.virtual_domain.as_mut().unwrap();
            domain.extents = vec![600];
            domain.membership.as_mut().unwrap().value =
                ge(Expr::Var(VarId(TERM_VAR_BASE)), lit_u64(256));
            domain.term.value = term;
            let program = build(&spec, &Target::cranelift(), KernelTier::Default).unwrap();
            let (out, seen, faulted) = run_cpu(&program, ScalarType::U32);
            assert!(!faulted);
            assert_eq!(u32::from_le_bytes(out.try_into().unwrap()), expected);
            assert_eq!(u32::from_le_bytes(seen.try_into().unwrap()), 1);
        }
    }
}

#[test]
fn virtual_grouped_arg_winners_preserve_empty_buckets_and_positions() {
    use crate::scan::{KEY_VAR_BASE, KeyAxis, ScanGroup};
    use radix_kir::build::expr::{eq, lit_f32, ne, not};
    for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
        for keyed_axis in 0..2 {
            let mut spec = virtual_spec(op, 5, false);
            spec.count = Size::lit(9);
            spec.output_elem = ScalarType::U32;
            let i = VarId(TERM_VAR_BASE);
            let j = VarId(TERM_VAR_BASE + 1);
            let domain = spec.virtual_domain.as_mut().unwrap();
            domain.extents = vec![3, 3];
            domain.term.coords = vec![i, j];
            domain.term.value = add(
                mul(convert(Expr::Var(i), ScalarType::F32), lit_f32(10.0)),
                convert(Expr::Var(j), ScalarType::F32),
            );
            domain.membership.as_mut().unwrap().value = and(
                ne(Expr::Var(i), lit_u64(1)),
                not(and(
                    eq(Expr::Var(i), lit_u64(2)),
                    eq(Expr::Var(j), lit_u64(1)),
                )),
            );
            let coords = vec![VarId(KEY_VAR_BASE), VarId(KEY_VAR_BASE + 1)];
            spec.group = Some(ScanGroup {
                axes: vec![KeyAxis {
                    min: 0,
                    extent: 3,
                    block: vec![],
                    value: convert(Expr::Var(coords[keyed_axis]), ScalarType::I64),
                    coords,
                }],
            });
            let (values, flags) = match (op, keyed_axis) {
                (FoldOp::ArgMax, 0) => ([2, 0, 2], [1, 0, 1]),
                (FoldOp::ArgMax, _) => ([2, 0, 2], [1, 1, 1]),
                (_, 0) => ([0, 0, 0], [1, 0, 1]),
                _ => ([0, 0, 0], [1, 1, 1]),
            };
            for target in [Target::cranelift(), Target::metal()] {
                let program = build(&spec, &target, KernelTier::Default).unwrap();
                radix_kir::validate(&program, &target).unwrap();
                if target.kind == TargetKind::Cranelift {
                    let (out, seen, faulted) = run_cpu_with_cells(&program, ScalarType::U32, 3);
                    assert!(!faulted);
                    let words = |bytes: &[u8]| {
                        bytes
                            .chunks_exact(4)
                            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(words(&out), values);
                    assert_eq!(words(&seen), flags);
                } else {
                    let mut memory = Memory::new()
                        .with_buffer("out", Buffer::zeroed(ScalarType::U32, 3))
                        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 3));
                    run(&program, &mut memory).unwrap();
                    assert_eq!(memory.buffer("out").unwrap().u32s(), values);
                    assert_eq!(memory.buffer("present").unwrap().u32s(), flags);
                }
            }
            if keyed_axis == 0 {
                spec.group_empty = Some(99.0);
                let program = build(&spec, &Target::cranelift(), KernelTier::Default).unwrap();
                let (out, seen, faulted) = run_cpu_with_cells(&program, ScalarType::U32, 3);
                assert!(!faulted);
                let words = |bytes: &[u8]| {
                    bytes
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(words(&out), [values[0], 99, values[2]]);
                assert_eq!(words(&seen), [1, 1, 1]);
                spec.group.as_mut().unwrap().axes[0].value =
                    add(Expr::Var(VarId(KEY_VAR_BASE)), lit_u64(1));
                assert!(build(&spec, &Target::cranelift(), KernelTier::Default).is_err());
            }
        }
    }
}

#[test]
fn virtual_grouped_arg_ties_cross_chunks_after_masked_prefix() {
    use crate::scan::{KEY_VAR_BASE, KeyAxis, ScanGroup};
    use radix_kir::build::expr::lit_f32;
    for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
        let mut spec = virtual_spec(op, 5, false);
        spec.count = Size::lit(600);
        spec.output_elem = ScalarType::U32;
        let i = VarId(TERM_VAR_BASE);
        let j = VarId(TERM_VAR_BASE + 1);
        let domain = spec.virtual_domain.as_mut().unwrap();
        domain.extents = vec![2, 300];
        domain.term.coords = vec![i, j];
        domain.term.value = lit_f32(1.0);
        domain.membership.as_mut().unwrap().value = ge(Expr::Var(j), lit_u64(256));
        let coords = vec![VarId(KEY_VAR_BASE), VarId(KEY_VAR_BASE + 1)];
        spec.group = Some(ScanGroup {
            axes: vec![KeyAxis {
                min: 0,
                extent: 2,
                block: vec![],
                value: convert(Expr::Var(coords[0]), ScalarType::I64),
                coords,
            }],
        });
        let program = build(&spec, &Target::cranelift(), KernelTier::Default).unwrap();
        let (out, present, faulted) = run_cpu_with_cells(&program, ScalarType::U32, 2);
        assert!(!faulted);
        let words = |bytes: &[u8]| {
            bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(words(&out), [256, 256]);
        assert_eq!(words(&present), [1, 1]);
    }
}

#[test]
fn virtual_table_argmin_from_source_fuses() {
    virtual_table_argmin_from_source_fuses_for(radix_module::codegen::Target::HirTypeScript);
    virtual_table_argmin_from_source_fuses_for(radix_module::codegen::Target::MirMetal);
}

fn virtual_table_argmin_from_source_fuses_for(frontend_target: radix_module::codegen::Target) {
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;
    let source = r#"+++
locale = "en"
+++
space Choices {
    axis i32 x ∈ 0 ‥ 4
    axis i32 y ∈ 0 ‥ 4
    axis i32 z ∈ 0 ‥ 4
}
@ public
kernel best(tensor<i32, [61]> t) → point<Choices> {
    return reduce via argmin from Choices thread lane let p {
        let i32 x ← p.x
        let i32 y ← p.y
        let i32 z ← p.z
        return (t[0] ↦ i64) + (t[1 + x] ↦ i64) + (t[5 + y] ↦ i64) + (t[9 + z] ↦ i64) + (t[13 + 4 * x + y] ↦ i64) + (t[29 + 4 * x + z] ↦ i64) + (t[45 + 4 * y + z] ↦ i64)
    }
}
"#;
    if frontend_target == radix_module::codegen::Target::MirMetal {
        let external = source
            .replace(
                "tensor<i32, [61]> t)",
                "tensor<i32, [61]> t, point<Choices> q)",
            )
            .replace("let i32 x ← p.x", "let i32 x ← q.x");
        let result = analyze_prepared_program_name(
            &Session::new(Config::default().with_target(frontend_target)),
            "external-point.fab",
            &external,
        );
        match result {
            Err(errors) => assert!(
                errors.iter().any(|d| d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::KernelWideIntermediate)),
                "{errors:?}"
            ),
            Ok(_) => panic!("external point must not inherit space bounds"),
        }
    }
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(frontend_target)),
        "virtual-table.fab",
        source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).unwrap();
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap();
    let target = Target::metal();
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        Determinism::Deterministic,
    )
    .unwrap();
    radix_kir::validate(&programs[0], &target).unwrap();
    assert!(
        programs[0]
            .scratch
            .iter()
            .all(|s| s.name != "virtual_terms")
    );
}

#[test]
fn virtual_grouped_arg_from_source_reaches_kir() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;
    let source = r#"+++
locale = "en"
+++
space W { axis i64 x ∈ [10, 20, 30] axis i64 y ∈ [5, 7, 9] without x ≡ 20 }
@ kernel
@ public
fn rows() → tensor<i64 ∪ none, [3]> {
    return reduce via argmax from W at [i, j] per i thread lane let [x, y] ∴ y
}
@ kernel
@ public
fn columns() → tensor<i64 ∪ none, [3]> {
    return reduce via argmin from W at [i, j] per j thread lane let [x, y] ∴ x
}
"#;
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "virtual-group.fab",
        source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("MIR lowering");
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    assert_eq!(emissions.len(), 2);
    for (kernel, emission) in device.kernels.iter().zip(&emissions) {
        for target in [Target::cranelift(), Target::metal()] {
            let programs = crate::profile::lower_kernel(
                &lowered.validated,
                &lowered.device_function_metadata,
                kernel,
                emission,
                &target,
                Determinism::Deterministic,
            )
            .unwrap_or_else(|error| panic!("{target:?}: {error:?}"));
            radix_kir::validate(&programs[0], &target).unwrap();
            let dump = radix_kir::dump::dump(&programs[0]);
            assert!(dump.contains("virtual_group_winners"), "{dump}");
        }
    }
}

#[test]
fn extrema_keep_nan_and_integer_boundary_with_empty_first_partial() {
    use radix_kir::build::expr::{buffer_at, lit_int, load};
    let target = Target::metal();
    let coord = VarId(TERM_VAR_BASE);
    let mut nan_spec = virtual_spec(FoldOp::Max, 5, false);
    nan_spec.count = Size::lit(600);
    let domain = nan_spec.virtual_domain.as_mut().unwrap();
    domain.extents = vec![600];
    domain.membership.as_mut().unwrap().value = ge(Expr::Var(coord), lit_u64(256));
    domain.term.value = load(buffer_at("data", Expr::Var(coord)));
    domain.term.captures = vec![TermCapture::Tensor {
        name: "data".into(),
        elem: ScalarType::F32,
        axes: vec![],
        static_count: Some(600),
        static_extents: Some(vec![600]),
    }];
    let mut values = vec![f32::from_bits(0x7fc0_0022); 600];
    values[256] = f32::from_bits(0x7fc0_0011);
    let program = build(&nan_spec, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("data", Buffer::from_f32(&values))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    run(&program, &mut memory).unwrap();
    assert_eq!(memory.buffer("present").unwrap().u32s()[0], 1);
    assert_eq!(
        memory.buffer("out").unwrap().f32s()[0].to_bits(),
        0x7fc0_0011
    );

    let mut integer = virtual_spec(FoldOp::Max, 5, false);
    integer.count = Size::lit(600);
    integer.output_elem = ScalarType::I64;
    let domain = integer.virtual_domain.as_mut().unwrap();
    domain.extents = vec![600];
    domain.membership.as_mut().unwrap().value = ge(Expr::Var(coord), lit_u64(256));
    domain.term.value = lit_int(ScalarType::I64, i64::MIN as i128);
    domain.term.value_scalar = ScalarType::I64;
    let program = build(&integer, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    run(&program, &mut memory).unwrap();
    assert_eq!(memory.buffer("present").unwrap().u32s()[0], 1);
    assert_eq!(
        i64::from_le_bytes(memory.buffer("out").unwrap().bytes().try_into().unwrap()),
        i64::MIN
    );
}

#[test]
fn zero_extent_has_identity_or_absent_extremum_without_evaluation() {
    for op in [FoldOp::Sum, FoldOp::Product, FoldOp::Max] {
        let mut spec = virtual_spec(op, 5, true);
        spec.count = Size::lit(0);
        spec.virtual_domain.as_mut().unwrap().extents = vec![0];
        let target = Target::metal();
        let program = build(&spec, &target, KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let mut memory = Memory::new()
            .with_buffer("out", Buffer::from_f32(&[123.0]))
            .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
        run(&program, &mut memory).unwrap();
        let (value, present) = match op {
            FoldOp::Sum => (0.0, 1),
            FoldOp::Product => (1.0, 1),
            FoldOp::Max => (123.0, 0),
            _ => unreachable!(),
        };
        assert_eq!(memory.buffer("out").unwrap().f32s()[0], value);
        assert_eq!(memory.buffer("present").unwrap().u32s()[0], present);
    }
}

#[test]
fn patch_space_masked_samples_sum_is_624_without_point_storage() {
    use radix_kir::build::expr::{and, eq, not, select};
    use radix_kir::ir::ArithOp;
    let mut spec = virtual_spec(FoldOp::Sum, 5, false);
    spec.count = Size::lit(9);
    let domain = spec.virtual_domain.as_mut().unwrap();
    domain.extents = vec![3, 3];
    let row = VarId(TERM_VAR_BASE);
    let col = VarId(TERM_VAR_BASE + 1);
    domain.term.coords = vec![row, col];
    domain.term.element = VarId(TERM_VAR_BASE + 2);
    let edge = select(
        eq(Expr::Var(row), lit_u64(0)),
        lit_u64(2),
        select(eq(Expr::Var(row), lit_u64(1)), lit_u64(4), lit_u64(8)),
    );
    let channels = select(
        eq(Expr::Var(col), lit_u64(0)),
        lit_u64(1),
        select(eq(Expr::Var(col), lit_u64(1)), lit_u64(3), lit_u64(4)),
    );
    let square = Expr::arith(ArithOp::WrapMul, edge.clone(), edge);
    domain.term.value = convert(
        Expr::arith(ArithOp::WrapMul, square, channels),
        ScalarType::F32,
    );
    domain.membership.as_mut().unwrap().value = not(and(
        eq(Expr::Var(row), lit_u64(1)),
        eq(Expr::Var(col), lit_u64(1)),
    ));
    let target = Target::metal();
    let program = build(&spec, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    assert!(program.scratch.iter().all(|s| s.name != "virtual_terms"));
    let mut memory = Memory::new()
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 1))
        .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
    run(&program, &mut memory).unwrap();
    assert_eq!(memory.buffer("out").unwrap().f32s()[0], 624.0);
}

#[test]
fn fused_metal_single_pass_keeps_barriers_and_matches_two_stage() {
    let target = Target::metal();
    let mut two = virtual_spec(FoldOp::Sum, 5, false);
    two.ordered = false;
    two.determinism = Determinism::Bounded;
    let mut single = two.clone();
    single.combine = GridCombine::LastWorkgroup;
    let staged = build(&two, &target, KernelTier::Default).unwrap();
    let fused = build(&single, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&staged, &target).unwrap();
    radix_kir::validate(&fused, &target).unwrap();
    println!(
        "single-pass virtual KIR:\n{}",
        radix_kir::dump::dump(&fused)
    );
    assert_eq!(staged.stages.len(), 2);
    assert_eq!(fused.stages.len(), 1);
    assert!(fused.scratch.iter().all(|s| s.name != "virtual_terms"));
    let body = &fused.stages[0].kernel().unwrap().body;
    assert!(body.iter().any(|s| matches!(s, Stmt::Barrier)));
    for program in [&staged, &fused] {
        let mut memory = Memory::new()
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, 1))
            .with_buffer("present", Buffer::zeroed(ScalarType::U32, 1));
        run(program, &mut memory).unwrap();
        assert_eq!(memory.buffer("out").unwrap().f32s()[0], 10.0);
    }
}

#[test]
fn literal_extremum_fallback_is_used_only_when_unseen() {
    use radix_kir::ir::Constant;
    let target = Target::metal();
    for (extent, limit, expected) in [(10, 5, 4.0), (10, 0, 12.5), (0, 0, 12.5)] {
        let mut spec = virtual_spec(FoldOp::Max, limit, true);
        spec.count = Size::lit(extent);
        let domain = spec.virtual_domain.as_mut().unwrap();
        domain.extents = vec![extent];
        domain.result_presence = None;
        domain.fallback = Some(Constant::Float {
            ty: ScalarType::F32,
            value: 12.5,
        });
        let program = build(&spec, &target, KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 1));
        run(&program, &mut memory).unwrap();
        assert_eq!(memory.buffer("out").unwrap().f32s()[0], expected);
    }
    let mut invalid = virtual_spec(FoldOp::Max, 0, false);
    invalid.virtual_domain.as_mut().unwrap().fallback = Some(Constant::Bool(true));
    assert!(build(&invalid, &target, KernelTier::Default).is_err());
    let mut non_extremum = virtual_spec(FoldOp::Sum, 0, false);
    non_extremum.virtual_domain.as_mut().unwrap().fallback = Some(Constant::Float {
        ty: ScalarType::F32,
        value: 1.0,
    });
    assert!(build(&non_extremum, &target, KernelTier::Default).is_err());
}

#[test]
fn integer_fallback_keeps_u64_boundary_and_rejects_invalid_carriers() {
    use radix_kir::ir::Constant;
    let target = Target::metal();
    let mut spec = virtual_spec(FoldOp::Max, 0, false);
    spec.output_elem = ScalarType::U64;
    let domain = spec.virtual_domain.as_mut().unwrap();
    domain.term.value = lit_u64(0);
    domain.term.value_scalar = ScalarType::U64;
    domain.result_presence = None;
    domain.fallback = Some(Constant::Int {
        ty: ScalarType::U64,
        value: u64::MAX as i128,
    });
    let program = build(&spec, &target, KernelTier::Default).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U64, 1));
    run(&program, &mut memory).unwrap();
    assert_eq!(
        u64::from_le_bytes(memory.buffer("out").unwrap().bytes().try_into().unwrap()),
        u64::MAX
    );

    spec.virtual_domain.as_mut().unwrap().fallback = Some(Constant::Int {
        ty: ScalarType::U8,
        value: 256,
    });
    assert!(build(&spec, &target, KernelTier::Default).is_err());
    spec.virtual_domain.as_mut().unwrap().fallback = Some(Constant::Int {
        ty: ScalarType::I64,
        value: -1,
    });
    assert!(build(&spec, &target, KernelTier::Default).is_err());
}

#[test]
fn patch_space_from_source_fuses_without_staging() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;
    let source = r#"+++
locale = "en"
+++
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    fn samples() → size ∴ edge * edge * channels
}

space Patches = Patch<size 16>

space PatchWide<size Side> {
    axis size edge ∈ [2, 4, 8, 16]
    axis size channels ∈ [1, 2, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    without edge ≡ 8 and channels ≡ 2
    fn samples() → size ∴ edge * edge * channels
}

space PatchesWide = PatchWide<size 16>

space PatchMultiWorkgroup {
    axis size edge ∈ [2, 4, 8]
    axis size k ∈ 0 ‥ 120
    with 16 % edge ≡ 0
    without edge ≡ 4 and k ≡ 7
}

@ public
kernel glyph() → u64 {
    return ∑ from Patches at [i, j] thread lane let p ∴ p.samples()
}

@ public
kernel word() → u64 {
    return reduce via sum from Patches at [i, j] thread lane let p ∴ p.samples()
}

@ public
kernel wide() → u64 {
    return ∑ from PatchesWide at [i, j] thread lane let p ∴ p.samples()
}

@ public
kernel multi() → u64 {
    return ∑ from PatchMultiWorkgroup at [i, j] thread lane let p ∴ p.edge + p.k
}

@ public
kernel unproven_table(tensor<u64, [2]> table) → u64 {
    return ∑ from Patches at [i, j] thread lane let p ∴ table[i]
}
"#;
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::MirMetal)),
        "patch-sum.fab",
        source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("MIR lowering");
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    assert_eq!(device.kernels.len(), 5);

    let wide_expected: u64 = [2u64, 4, 8, 16]
        .into_iter()
        .flat_map(|e| [1u64, 2, 3, 4].into_iter().map(move |c| (e, c)))
        .filter(|&(e, c)| 16 % e == 0 && !(e == 4 && c == 3) && !(e == 8 && c == 2))
        .map(|(e, c)| e * e * c)
        .sum();
    let multi_expected: u64 = [2u64, 4, 8]
        .into_iter()
        .flat_map(|e| (0u64..120).map(move |k| (e, k)))
        .filter(|&(e, k)| 16 % e == 0 && !(e == 4 && k == 7))
        .map(|(e, k)| e + k)
        .sum();
    let cases = [
        (0usize, false, Some(624u64)),
        (1, false, Some(624u64)),
        (2, false, Some(wide_expected)),
        (3, false, Some(multi_expected)),
        (4, true, None),
    ];
    for (idx, expect_staged, expected) in cases {
        let kernel = &device.kernels[idx];
        let emission = &emissions[idx];
        let metal = crate::profile::lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            kernel,
            emission,
            &Target::metal(),
            Determinism::Bounded,
        )
        .unwrap();
        radix_kir::validate(&metal[0], &Target::metal()).unwrap();
        let staged = metal[0]
            .scratch
            .iter()
            .any(|s| s.name == "virtual_terms" || s.name == "virtual_membership");
        assert_eq!(
            staged, expect_staged,
            "kernel {} scratch: {:?}",
            kernel.entry, metal[0].scratch
        );
        if let Some(expected) = expected {
            let cpu = crate::profile::lower_kernel(
                &lowered.validated,
                &lowered.device_function_metadata,
                kernel,
                emission,
                &Target::cranelift(),
                Determinism::Bounded,
            )
            .unwrap();
            radix_kir::validate(&cpu[0], &Target::cranelift()).unwrap();
            let mut memory = Memory::new().with_buffer("b0", Buffer::zeroed(ScalarType::U64, 1));
            run(&metal[0], &mut memory).unwrap();
            let oracle =
                u64::from_le_bytes(memory.buffer("b0").unwrap().bytes().try_into().unwrap());
            assert_eq!(oracle, expected, "oracle kernel {}", kernel.entry);
            let out_bytes = run_cpu_u64_buffer(&cpu[0], "b0");
            assert_eq!(out_bytes, expected, "CPU KIR kernel {}", kernel.entry);
        }
    }
    // Live/unproven fault in a virtual term must remain staged and preserve
    // excluded-point fault suppression.
    let live = virtual_spec(FoldOp::Sum, 5, true);
    let live_program = build(&live, &Target::metal(), KernelTier::Default).unwrap();
    assert!(
        live_program
            .scratch
            .iter()
            .any(|s| s.name == "virtual_terms"),
        "live fault must stay staged"
    );
    // Out-of-range integer conversion in a virtual term must remain staged.
    let mut oob = virtual_spec(FoldOp::Sum, 5, false);
    oob.output_elem = ScalarType::U64;
    let domain = oob.virtual_domain.as_mut().unwrap();
    domain.term.value = convert(
        convert(Expr::Var(domain.term.coords[0]), ScalarType::U8),
        ScalarType::U64,
    );
    domain.term.value_scalar = ScalarType::U64;
    domain.extents = vec![300];
    oob.count = Size::lit(300);
    let oob_program = build(&oob, &Target::metal(), KernelTier::Default).unwrap();
    assert!(
        oob_program
            .scratch
            .iter()
            .any(|s| s.name == "virtual_terms"),
        "out-of-range conversion must stay staged"
    );
}

fn run_cpu_u64_buffer(program: &Program, output_name: &str) -> u64 {
    use radix_kir::{ConstantValue, NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    use std::collections::BTreeMap;
    let extents = NamedExtents::new();
    let mut buffers = BTreeMap::from([(output_name.to_owned(), vec![0u8; 8])]);
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let len = scratch.len.eval(&extents).unwrap() as usize * ty.size_bytes() as usize;
        buffers.insert(scratch.name.clone(), vec![0; len.max(4)]);
    }
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &Target::cranelift(), stage)
            .unwrap_or_else(|error| panic!("CPU stage {stage}: {error:?}"));
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .unwrap(),
                BindingSource::FaultRecord => vec![0; 16],
                _ => vec![],
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let read = &snapshots[name];
                let write = buffers.get_mut(name).unwrap();
                args.push(PackedArgRepr {
                    read: read.as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: 4,
                });
            } else {
                let bytes = &mut inline[i];
                args.push(PackedArgRepr {
                    read: bytes.as_mut_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).unwrap();
        let mut status = [0; 4];
        // SAFETY: arguments and backing buffers remain alive during this call.
        unsafe {
            (compiled.entry())(
                0,
                workgroup[0] * grid[0],
                args.as_ptr(),
                args.len(),
                status.as_mut_ptr(),
            );
        }
        assert_eq!(status[0], 0, "CPU stage {stage} faulted");
    }
    u64::from_le_bytes(buffers[output_name].as_slice().try_into().unwrap())
}

fn run_cpu_f32_buffer(program: &Program, output_name: &str, count: usize) -> (Vec<f32>, bool) {
    use radix_kir::{ConstantValue, NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    use std::collections::BTreeMap;

    let extents = NamedExtents::new();
    let mut buffers = BTreeMap::from([(output_name.to_owned(), vec![0u8; count * 4])]);
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let len = scratch.len.eval(&extents).unwrap() as usize * ty.size_bytes() as usize;
        buffers.insert(scratch.name.clone(), vec![0; len.max(4)]);
    }
    let mut faulted = false;
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &Target::cranelift(), stage)
            .unwrap_or_else(|error| panic!("CPU stage {stage}: {error:?}"));
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .unwrap(),
                BindingSource::FaultRecord => vec![0; 16],
                _ => vec![],
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let read = &snapshots[name];
                let write = buffers.get_mut(name).unwrap();
                args.push(PackedArgRepr {
                    read: read.as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: 4,
                });
            } else {
                let bytes = &mut inline[i];
                args.push(PackedArgRepr {
                    read: bytes.as_mut_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).unwrap();
        let mut status = [0; 4];
        // SAFETY: arguments and backing buffers remain alive during this call.
        unsafe {
            (compiled.entry())(
                0,
                workgroup[0] * grid[0],
                args.as_ptr(),
                args.len(),
                status.as_mut_ptr(),
            );
        }
        faulted |= status[0] != 0;
    }
    let values = buffers[output_name]
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    (values, faulted)
}

#[test]
fn virtual_grouped_sum_preserves_empty_buckets_fuses_and_guards_faults() {
    use crate::scan::{KEY_VAR_BASE, KeyAxis, ScanGroup};
    use radix_kir::build::expr::{eq, lit_f32, ne, not, select};

    let make_samples = |axes: &[usize]| {
        let mut spec = virtual_spec(FoldOp::Sum, 5, false);
        spec.count = Size::lit(12);
        spec.output_elem = ScalarType::F32;
        let i = VarId(TERM_VAR_BASE);
        let j = VarId(TERM_VAR_BASE + 1);
        let k = VarId(TERM_VAR_BASE + 2);
        let domain = spec.virtual_domain.as_mut().unwrap();
        domain.result_presence = None;
        domain.extents = vec![2, 2, 3];
        domain.term.coords = vec![i, j, k];
        domain.term.value = select(
            eq(Expr::Var(k), lit_u64(0)),
            lit_f32(1.0),
            select(eq(Expr::Var(k), lit_u64(1)), lit_f32(2.0), lit_f32(4.0)),
        );
        domain.membership.as_mut().unwrap().value = and(
            not(and(
                eq(Expr::Var(i), lit_u64(1)),
                eq(Expr::Var(j), lit_u64(0)),
            )),
            not(and(
                eq(Expr::Var(j), lit_u64(1)),
                eq(Expr::Var(k), lit_u64(1)),
            )),
        );
        spec.group = Some(ScanGroup {
            axes: axes
                .iter()
                .enumerate()
                .map(|(axis_index, &axis)| {
                    let base = KEY_VAR_BASE + (axis_index as u32) * crate::scan::KEY_VAR_SPAN;
                    let coords = vec![VarId(base), VarId(base + 1), VarId(base + 2)];
                    KeyAxis {
                        min: 0,
                        extent: domain.extents[axis],
                        block: vec![],
                        value: convert(Expr::Var(coords[axis]), ScalarType::I64),
                        coords,
                    }
                })
                .collect(),
        });
        spec
    };

    // Two-coordinate and single-coordinate grouped sums fuse without virtual_terms.
    for (axes, expected) in [
        (&[0, 1][..], vec![7.0, 5.0, 0.0, 5.0]),
        (&[0][..], vec![12.0, 5.0]),
        (&[1][..], vec![7.0, 10.0]),
    ] {
        let spec = make_samples(axes);
        for target in [Target::cranelift(), Target::metal()] {
            let program = build(&spec, &target, KernelTier::Default).unwrap();
            radix_kir::validate(&program, &target).unwrap();
            assert!(
                program
                    .scratch
                    .iter()
                    .all(|s| s.name != "virtual_terms" && s.name != "virtual_membership"),
                "fused grouped sum must not allocate per-point terms scratch: {:?}",
                program.scratch
            );
            assert!(
                program
                    .scratch
                    .iter()
                    .any(|s| s.name == "virtual_group_partials"),
                "expected bounded virtual_group_partials scratch: {:?}",
                program.scratch
            );
            if target.kind == TargetKind::Cranelift {
                let (out, faulted) = run_cpu_f32_buffer(&program, "out", expected.len());
                assert!(!faulted);
                assert_eq!(out, expected);
            } else {
                let mut memory = Memory::new()
                    .with_buffer("out", Buffer::zeroed(ScalarType::F32, expected.len()));
                run(&program, &mut memory).unwrap();
                assert_eq!(memory.buffer("out").unwrap().f32s(), expected);
            }
        }
    }

    // Masked faulting term stays staged and never evaluates excluded points.
    let mut faulting = make_samples(&[0, 1]);
    faulting.virtual_domain.as_mut().unwrap().term.block = vec![Stmt::If {
        cond: and(
            eq(Expr::Var(VarId(TERM_VAR_BASE)), lit_u64(1)),
            eq(Expr::Var(VarId(TERM_VAR_BASE + 1)), lit_u64(0)),
        ),
        then_block: vec![Stmt::Fault(FaultRecord {
            code: radix_kir::FAULT_FATAL_BOUNDS,
            detail: None,
        })],
        else_block: vec![],
    }];
    let program = build(&faulting, &Target::cranelift(), KernelTier::Default).unwrap();
    radix_kir::validate(&program, &Target::cranelift()).unwrap();
    assert!(
        program.scratch.iter().any(|s| s.name == "virtual_terms"),
        "faulting term must remain staged"
    );
    let (out, faulted) = run_cpu_f32_buffer(&program, "out", 4);
    assert!(!faulted);
    assert_eq!(out, vec![7.0, 5.0, 0.0, 5.0]);

    // Multi-chunk partial workgroup (100 elements -> 2 chunks of 64 and 36).
    let mut multi = virtual_spec(FoldOp::Sum, 5, false);
    multi.count = Size::lit(100);
    multi.output_elem = ScalarType::F32;
    let i = VarId(TERM_VAR_BASE);
    let j = VarId(TERM_VAR_BASE + 1);
    let k = VarId(TERM_VAR_BASE + 2);
    let domain = multi.virtual_domain.as_mut().unwrap();
    domain.result_presence = None;
    domain.extents = vec![2, 2, 25];
    domain.term.coords = vec![i, j, k];
    domain.term.value = convert(Expr::Var(k), ScalarType::F32);
    domain.membership.as_mut().unwrap().value = and(
        not(and(
            eq(Expr::Var(i), lit_u64(1)),
            eq(Expr::Var(j), lit_u64(0)),
        )),
        not(and(
            eq(Expr::Var(j), lit_u64(1)),
            eq(Expr::Var(k), lit_u64(24)),
        )),
    );
    multi.group = Some(ScanGroup {
        axes: [0, 1]
            .into_iter()
            .enumerate()
            .map(|(axis_index, axis)| {
                let base = KEY_VAR_BASE + (axis_index as u32) * crate::scan::KEY_VAR_SPAN;
                let coords = vec![VarId(base), VarId(base + 1), VarId(base + 2)];
                KeyAxis {
                    min: 0,
                    extent: 2,
                    block: vec![],
                    value: convert(Expr::Var(coords[axis]), ScalarType::I64),
                    coords,
                }
            })
            .collect(),
    });
    for target in [Target::cranelift(), Target::metal()] {
        let program = build(&multi, &target, KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let expected = vec![300.0, 276.0, 0.0, 276.0];
        if target.kind == TargetKind::Cranelift {
            let (out, faulted) = run_cpu_f32_buffer(&program, "out", 4);
            assert!(!faulted);
            assert_eq!(out, expected);
        } else {
            let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 4));
            run(&program, &mut memory).unwrap();
            assert_eq!(memory.buffer("out").unwrap().f32s(), expected);
        }
    }

    // Invalid keys remain refused.
    let mut bad_expr = make_samples(&[0]);
    bad_expr.group.as_mut().unwrap().axes[0].value =
        add(Expr::Var(VarId(KEY_VAR_BASE)), lit_u64(1));
    assert!(build(&bad_expr, &Target::cranelift(), KernelTier::Default).is_err());

    let mut dup_axis = make_samples(&[0, 0]);
    assert!(build(&dup_axis, &Target::cranelift(), KernelTier::Default).is_err());
    dup_axis.group.as_mut().unwrap().axes[1].extent = 1;
    assert!(build(&dup_axis, &Target::cranelift(), KernelTier::Default).is_err());

    // Empty domain writes additive identity into every bucket.
    let mut empty = make_samples(&[0, 1]);
    empty.count = Size::lit(0);
    empty.virtual_domain.as_mut().unwrap().extents = vec![0, 2, 3];
    let program = build(&empty, &Target::cranelift(), KernelTier::Default).unwrap();
    radix_kir::validate(&program, &Target::cranelift()).unwrap();
    let (out, faulted) = run_cpu_f32_buffer(&program, "out", 4);
    assert!(!faulted);
    assert_eq!(out, vec![0.0, 0.0, 0.0, 0.0]);
    // Also ensure ne is referenced for non-warning cleanliness if unused.
    let _ = ne(lit_u64(0), lit_u64(0));
}
