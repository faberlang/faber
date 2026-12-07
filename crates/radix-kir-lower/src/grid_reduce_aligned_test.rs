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
fn another_captured_tensor_keeps_the_stage() {
    let term = aligned_read_term("other");
    assert!(aligned_block(&term, "src", None).is_none());
    let mut unread = aligned_read_term("src");
    unread.captures.push(TermCapture::Tensor {
        name: "other".into(),
        elem: ScalarType::F32,
        axes: vec![0, 1],
    });
    assert!(aligned_block(&unread, "src", None).is_none());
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
