use super::aligned::{aligned_block, placeholder};
use super::{
    ArgCoords, GridCombine, GridReduceSpec, OutIndex, TERM_VAR_BASE, TermCapture, TermStage,
};
use radix_kir::ScalarType;
use radix_kir::build::expr::{buffer_at, convert, lit_bool, lit_int, load};
use radix_kir::ir::{ArithOp, CompareOp, Constant, Rounding, StorePolicy};
use radix_kir::{
    Determinism, Expr, FAULT_FATAL_BOUNDS, FoldOp, KernelTier, Size, Stmt, Target, VarId,
};

const COORD_I: VarId = VarId(TERM_VAR_BASE);
const COORD_J: VarId = VarId(TERM_VAR_BASE + 1);
const ELEMENT: VarId = VarId(TERM_VAR_BASE + 2);
const UNUSED: VarId = VarId(TERM_VAR_BASE + 3);
const STRIDE: VarId = VarId(TERM_VAR_BASE + 4);
const WIDTH: VarId = VarId(TERM_VAR_BASE + 5);
const ROW_START: VarId = VarId(TERM_VAR_BASE + 6);
const INDEX: VarId = VarId(TERM_VAR_BASE + 7);
const CELL: VarId = VarId(TERM_VAR_BASE + 8);

/// A term reading a captured tensor at the element's own coordinates the way
/// the term lowering does: the row-major index over the tensor's own extents,
/// its two bounds guards, the load, and `x * y`.
fn aligned_read_term(buffer: &str) -> TermStage {
    let extent = |axis: u8| Expr::Convert {
        value: Box::new(Expr::ExtentOf {
            buffer: buffer.to_owned(),
            axis,
        }),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let coordinate = |var: VarId| Expr::Convert {
        value: Box::new(Expr::Var(var)),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let guard = |op: CompareOp, right: Expr| Stmt::If {
        cond: Expr::Compare(op, Box::new(Expr::Var(INDEX)), Box::new(right)),
        then_block: vec![Stmt::Fault(radix_kir::ir::FaultRecord {
            code: FAULT_FATAL_BOUNDS,
            detail: Some(Expr::Var(INDEX)),
        })],
        else_block: vec![],
    };
    TermStage {
        coords: vec![COORD_I, COORD_J],
        element: ELEMENT,
        element_scalar: ScalarType::F32,
        element_lanes: 1,
        block: vec![
            Stmt::Var {
                var: UNUSED,
                ty: ScalarType::F32.into(),
            },
            Stmt::Var {
                var: STRIDE,
                ty: ScalarType::I64.into(),
            },
            Stmt::Let {
                var: WIDTH,
                value: extent(1),
            },
            Stmt::Assign {
                var: STRIDE,
                value: Expr::Var(WIDTH),
            },
            Stmt::Let {
                var: ROW_START,
                value: Expr::Arith(
                    ArithOp::Mul,
                    Box::new(coordinate(COORD_I)),
                    Box::new(Expr::Var(STRIDE)),
                ),
            },
            Stmt::Let {
                var: INDEX,
                value: Expr::Arith(
                    ArithOp::Add,
                    Box::new(Expr::Var(ROW_START)),
                    Box::new(coordinate(COORD_J)),
                ),
            },
            guard(
                CompareOp::Lt,
                Expr::Const(Constant::Int {
                    ty: ScalarType::I64,
                    value: 0,
                }),
            ),
            guard(
                CompareOp::Ge,
                Expr::Arith(ArithOp::Mul, Box::new(extent(0)), Box::new(extent(1))),
            ),
            Stmt::Let {
                var: CELL,
                value: load(buffer_at(buffer, Expr::Var(INDEX))),
            },
        ],
        value: Expr::Arith(
            ArithOp::Mul,
            Box::new(Expr::Var(ELEMENT)),
            Box::new(Expr::Var(CELL)),
        ),
        value_scalar: ScalarType::F32,
        captures: vec![TermCapture::Tensor {
            name: buffer.to_owned(),
            elem: ScalarType::F32,
            axes: vec![0, 1],
            static_count: None,
            static_extents: None,
        }],
    }
}

#[test]
fn source_read_at_own_coordinates_fuses_without_guards_or_arithmetic() {
    let term = aligned_read_term("src");
    let (block, reads) = aligned_block(&term, "src", None).expect("the source's own read fuses");
    assert_eq!(reads, vec![(placeholder(0), "src".to_owned())]);
    assert!(!super::contains_fault(&block));
    // The load is the placeholder, and nothing else but the term's own
    // declarations survives: the index arithmetic went with its guards.
    assert_eq!(
        block,
        vec![
            Stmt::Var {
                var: UNUSED,
                ty: ScalarType::F32.into(),
            },
            Stmt::Let {
                var: CELL,
                value: Expr::Var(placeholder(0)),
            },
        ]
    );
}

#[test]
fn another_aligned_captured_tensor_fuses_and_unread_or_other_rank_ones_keep_the_stage() {
    // A second tensor read at the element's own coordinates, under its own
    // guards, fuses: its placeholder names that tensor.
    let term = aligned_read_term("other");
    let (block, reads) = aligned_block(&term, "src", None).expect("a same-rank aligned read fuses");
    assert_eq!(reads, vec![(placeholder(0), "other".to_owned())]);
    assert!(!super::contains_fault(&block));
    // Unread, or of another rank than the source: the stage stays.
    let mut unread = aligned_read_term("src");
    unread.captures.push(TermCapture::Tensor {
        name: "other".into(),
        elem: ScalarType::F32,
        axes: vec![0, 1],
        static_count: None,
        static_extents: None,
    });
    assert!(aligned_block(&unread, "src", None).is_none());
    let mut flat = aligned_read_term("other");
    if let TermCapture::Tensor { axes, .. } = &mut flat.captures[0] {
        *axes = vec![0];
    }
    assert!(aligned_block(&flat, "src", None).is_none());
}

/// The lockstep term lowering writes a second source's index over the first
/// source's extents (the lockstep rule shape-checked them equal) and guards
/// it by its own. The fold's extent guard ties the shapes, so the read is
/// aligned and both guards go.
#[test]
fn a_capture_indexed_over_the_sources_extents_fuses() {
    fn rename_extents(expr: &mut Expr) {
        if let Expr::ExtentOf { buffer, .. } = expr {
            *buffer = "src".to_owned();
        }
        crate::lane::replace_expr_children(expr, rename_extents);
    }
    let mut term = aligned_read_term("other");
    for stmt in &mut term.block {
        let value = match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => value,
            _ => continue,
        };
        rename_extents(value);
    }
    let (block, reads) = aligned_block(&term, "src", None)
        .expect("a capture indexed over the source's extents fuses");
    assert_eq!(reads, [(placeholder(0), "other".to_owned())]);
    assert!(block.iter().all(|stmt| !matches!(stmt, Stmt::If { .. })));
}

#[test]
fn an_unaligned_or_rebound_source_read_keeps_the_stage() {
    // A read at `j * extent + i`: the coordinates swapped.
    let mut swapped = aligned_read_term("src");
    for stmt in &mut swapped.block {
        if let Stmt::Let {
            var: ROW_START,
            value: Expr::Arith(_, _, right),
        } = stmt
        {
            *right = Box::new(convert(Expr::Var(COORD_J), ScalarType::I64));
        }
        if let Stmt::Let {
            var: INDEX,
            value: Expr::Arith(_, _, right),
        } = stmt
        {
            *right = Box::new(convert(Expr::Var(COORD_I), ScalarType::I64));
        }
    }
    assert!(aligned_block(&swapped, "src", None).is_none());
    // An index rebound after its guard.
    let mut rebound = aligned_read_term("src");
    rebound.block.insert(
        8,
        Stmt::Assign {
            var: INDEX,
            value: Expr::Const(Constant::Int {
                ty: ScalarType::I64,
                value: 7,
            }),
        },
    );
    assert!(aligned_block(&rebound, "src", None).is_none());
}

/// The own-coordinate read needs no element-indexed lane (nothing in it can
/// fault), so every target folds it in one pass: no `terms` scratch, no stage.
#[test]
fn own_coordinate_read_fuses_on_every_target_including_the_cpu() {
    let target = Target::cranelift();
    let mut program = super::build(
        &GridReduceSpec {
            virtual_domain: None,
            ordered: false,
            name: "aligned_cpu".into(),
            op: FoldOp::Sum,
            elem: ScalarType::F32,
            value: crate::lane::ReduceValue::Number,
            term: Some(aligned_read_term("src")),
            group: None,
            group_captures: Vec::new(),
            group_empty: None,
            input: "src".into(),
            output: "out".into(),
            output_elem: ScalarType::F32,
            output_policy: StorePolicy::Plain,
            out_index: OutIndex::Const(0),
            arg_coords: ArgCoords::Flat,
            count: Size::extent("src", 0).times(Size::extent("src", 1)),
            determinism: Determinism::Deterministic,
            combine: GridCombine::TwoStage,
        },
        &target,
        KernelTier::Default,
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    assert!(!program.scratch.iter().any(|s| s.name == "terms"));
    assert!(
        program
            .stages
            .iter()
            .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
    );
    // A nonuniform source and a singleton: the squares, folded.
    for (shape, cells, expected) in [
        ((2, 3), &[1., 2., 3., 4., 5., 6.], 91.),
        ((1, 1), &[3., 0., 0., 0., 0., 0.], 9.),
    ] {
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer("src", radix_kir_oracle::Buffer::from_f32(cells))
            .with_buffer("out", radix_kir_oracle::Buffer::zeroed(ScalarType::F32, 1))
            .with_extent("src", 0, shape.0)
            .with_extent("src", 1, shape.1);
        radix_kir_oracle::run(&mut program, &mut memory).unwrap();
        assert_eq!(memory.buffer("out").unwrap().f32s(), [expected]);
    }
}

/// The lockstep `with b` form: the term reads a second tensor at the
/// element's own coordinates. It folds in one pass behind an extent guard,
/// and a second tensor of another shape faults instead of reading past it.
#[test]
fn distinct_lockstep_source_fuses_behind_an_extent_guard() {
    let target = Target::cranelift();
    let mut program = super::build(
        &GridReduceSpec {
            virtual_domain: None,
            ordered: false,
            name: "lockstep".into(),
            op: FoldOp::Sum,
            elem: ScalarType::F32,
            value: crate::lane::ReduceValue::Number,
            term: Some(aligned_read_term("other")),
            group: None,
            group_captures: Vec::new(),
            group_empty: None,
            input: "src".into(),
            output: "out".into(),
            output_elem: ScalarType::F32,
            output_policy: StorePolicy::Plain,
            out_index: OutIndex::Const(0),
            arg_coords: ArgCoords::Flat,
            count: Size::extent("src", 0).times(Size::extent("src", 1)),
            determinism: Determinism::Deterministic,
            combine: GridCombine::TwoStage,
        },
        &target,
        KernelTier::Default,
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    assert!(!program.scratch.iter().any(|s| s.name == "terms"));
    assert!(
        program
            .stages
            .iter()
            .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
    );
    // Products cell by cell: 1·1 + 2·2 + 3·3 + 4·4 + 5·5 + 6·6; a singleton.
    for (shape, cells, expected) in [
        ((2, 3), &[1., 2., 3., 4., 5., 6.], 91.),
        ((1, 1), &[3., 0., 0., 0., 0., 0.], 9.),
    ] {
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer("src", radix_kir_oracle::Buffer::from_f32(cells))
            .with_buffer("other", radix_kir_oracle::Buffer::from_f32(cells))
            .with_buffer("out", radix_kir_oracle::Buffer::zeroed(ScalarType::F32, 1))
            .with_extent("src", 0, shape.0)
            .with_extent("src", 1, shape.1)
            .with_extent("other", 0, shape.0)
            .with_extent("other", 1, shape.1);
        radix_kir_oracle::run(&mut program, &mut memory).unwrap();
        assert_eq!(memory.buffer("out").unwrap().f32s(), [expected]);
    }
    // A second tensor of another shape: the extent guard faults.
    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer(
            "src",
            radix_kir_oracle::Buffer::from_f32(&[1., 2., 3., 4., 5., 6.]),
        )
        .with_buffer(
            "other",
            radix_kir_oracle::Buffer::from_f32(&[1., 2., 3., 4., 5., 6.]),
        )
        .with_buffer("out", radix_kir_oracle::Buffer::zeroed(ScalarType::F32, 1))
        .with_extent("src", 0, 2)
        .with_extent("src", 1, 3)
        .with_extent("other", 0, 3)
        .with_extent("other", 1, 2);
    assert!(radix_kir_oracle::run(&mut program, &mut memory).is_err());
}

#[test]
fn unrelated_constant_upper_bound_keeps_the_stage() {
    let mut term = aligned_read_term("src");
    let Stmt::If {
        cond: Expr::Compare(CompareOp::Ge, _, limit),
        ..
    } = &mut term.block[7]
    else {
        panic!("expected upper bounds guard");
    };
    **limit = lit_int(ScalarType::I64, 1);
    for (count, staged) in [
        (Size::extent("src", 0).times(Size::extent("src", 1)), true),
        (Size::lit(6), true),
        (Size::lit(1), false),
    ] {
        let target = Target::nvptx_sm80();
        let program = super::build(
            &GridReduceSpec {
                virtual_domain: None,
                ordered: false,
                name: "aligned_guard".into(),
                op: FoldOp::Sum,
                elem: ScalarType::F32,
                value: crate::lane::ReduceValue::Number,
                term: Some(term.clone()),
                group: None,
                group_captures: Vec::new(),
                group_empty: None,
                input: "src".into(),
                output: "out".into(),
                output_elem: ScalarType::F32,
                output_policy: StorePolicy::Plain,
                out_index: OutIndex::Const(0),
                arg_coords: ArgCoords::Flat,
                count,
                determinism: Determinism::Deterministic,
                combine: GridCombine::TwoStage,
            },
            &target,
            KernelTier::Default,
        )
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        assert_eq!(program.scratch.iter().any(|s| s.name == "terms"), staged);
        let first = program.stages[0].kernel().unwrap();
        assert_eq!(first.name.ends_with(".terms"), staged);
        assert_eq!(super::contains_fault(&first.body), staged);
    }
}

/// A term reading `buffer` the way [`aligned_read_term`] does, its upper
/// guard against the literal `limit`, for a capture of static count
/// `static_count`.
fn literal_bound_term(buffer: &str, static_count: Option<u64>, limit: i128) -> TermStage {
    let mut term = aligned_read_term(buffer);
    let Stmt::If {
        cond: Expr::Compare(CompareOp::Ge, _, bound),
        ..
    } = &mut term.block[7]
    else {
        panic!("expected upper bounds guard");
    };
    **bound = lit_int(ScalarType::I64, limit);
    if let TermCapture::Tensor {
        static_count: slot, ..
    } = &mut term.captures[0]
    {
        *slot = static_count;
    }
    term
}

/// A captured tensor other than the source, its guard's limit a literal: only
/// that capture's own static count proves the guard never fires once the
/// fold's extent guard ties the capture's shape to the source's. Any other
/// literal on a six-cell capture, or any literal on a capture of run-time
/// shape, keeps the guard and so the stage.
#[test]
fn captured_tensor_literal_bound_must_be_its_own_static_count() {
    for (static_count, limit, fuses) in [
        (Some(6), 6, true),
        (Some(6), 7, false),
        (Some(6), 1, false),
        (Some(6), 0, false),
        (None, 6, false),
        (None, 1, false),
    ] {
        let term = literal_bound_term("other", static_count, limit);
        assert_eq!(
            aligned_block(&term, "src", None).is_some(),
            fuses,
            "static count {static_count:?}, limit {limit}"
        );
    }
}

/// Through the build: a six-cell lockstep capture guarded below its count
/// keeps its bounds fault, the `terms` scratch and the stage on the device;
/// guarded by its own count it folds in one pass behind the extent guard.
#[test]
fn captured_tensor_guard_below_its_count_keeps_the_stage() {
    let target = Target::nvptx_sm80();
    for (limit, staged) in [(6, false), (1, true)] {
        let program = super::build(
            &GridReduceSpec {
                virtual_domain: None,
                ordered: false,
                name: "aligned_capture_guard".into(),
                op: FoldOp::Sum,
                elem: ScalarType::F32,
                value: crate::lane::ReduceValue::Number,
                term: Some(literal_bound_term("other", Some(6), limit)),
                group: None,
                group_captures: Vec::new(),
                group_empty: None,
                input: "src".into(),
                output: "out".into(),
                output_elem: ScalarType::F32,
                output_policy: StorePolicy::Plain,
                out_index: OutIndex::Const(0),
                arg_coords: ArgCoords::Flat,
                count: Size::lit(6),
                determinism: Determinism::Deterministic,
                combine: GridCombine::TwoStage,
            },
            &target,
            KernelTier::Default,
        )
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        assert_eq!(
            program.scratch.iter().any(|s| s.name == "terms"),
            staged,
            "limit {limit}"
        );
        let first = program.stages[0].kernel().unwrap();
        assert_eq!(first.name.ends_with(".terms"), staged, "limit {limit}");
    }
}

#[test]
fn guard_before_alignment_keeps_the_stage() {
    let mut term = aligned_read_term("src");
    let Stmt::Let { var, value } = term.block.remove(5) else {
        panic!("expected aligned index");
    };
    term.block.insert(
        5,
        Stmt::Var {
            var,
            ty: ScalarType::I64.into(),
        },
    );
    let aligned = Stmt::Assign { var, value };
    term.block.insert(6, aligned);
    assert!(aligned_block(&term, "src", None).is_some());

    let aligned = term.block.remove(6);
    let early = Stmt::Assign {
        var,
        value: lit_int(ScalarType::I64, -1),
    };
    term.block.insert(
        6,
        Stmt::If {
            cond: lit_bool(true),
            then_block: vec![early.clone()],
            else_block: vec![early],
        },
    );
    // The lower bound sees -1 before the later assignment aligns the index.
    term.block.insert(8, aligned);
    assert!(aligned_block(&term, "src", None).is_none());
}

/// A statically shaped source's term lowering folds the row stride into a
/// literal. That literal is the source's column extent only when a captured
/// tensor of the source's rank declares it: the read fuses behind the fold's
/// extent guard. A capture of run-time shape, or another literal, keeps the
/// stage.
#[test]
fn a_literal_stride_fuses_only_as_the_declared_extent() {
    let term = |stride: i128, extents: Option<Vec<u64>>| {
        let mut term = aligned_read_term("other");
        for stmt in &mut term.block {
            if let Stmt::Let { var: WIDTH, value } = stmt {
                *value = lit_int(ScalarType::I64, stride);
            }
        }
        if let TermCapture::Tensor {
            static_count,
            static_extents,
            ..
        } = &mut term.captures[0]
        {
            *static_count = extents.as_ref().map(|e| e.iter().product());
            *static_extents = extents;
        }
        term
    };
    assert!(aligned_block(&term(3, Some(vec![2, 3])), "src", None).is_some());
    assert!(aligned_block(&term(3, None), "src", None).is_none());
    assert!(aligned_block(&term(2, Some(vec![2, 3])), "src", None).is_none());
    assert!(aligned_block(&term(6, Some(vec![2, 3])), "src", None).is_none());
}
