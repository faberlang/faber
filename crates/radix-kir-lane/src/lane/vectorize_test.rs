//! Load vectorization of proven unit-stride walks: the bodies are written the
//! way the lane lowering writes a serial row walk, `acc += src[row * width + k]`
//! over `k` in `0..end`, and the oracle runs the scalar and the vectorized body
//! over the same inputs, which must give the same bits.

use super::{ReadFacts, UNROLL_BODY_STATEMENTS, vectorize};
use radix_kir::build::expr::{self, add, convert, ge, lit_int, lt, mul};
use radix_kir::ir::StorePolicy;
use radix_kir::param::{Access, AlignFact, Param};
use radix_kir::program::KernelDomain;
use radix_kir::types::{AccessWidth, ElemType, Type};
use radix_kir::{
    Block, Expr, Kernel, KernelTier, Launch, Place, Program, ScalarType, Size, Stmt, Target, VarId,
};
use radix_kir_oracle::{Buffer, Memory, Value};
use std::collections::HashSet;

const ROWS: usize = 6;

fn i64_lit(value: i128) -> Expr {
    lit_int(ScalarType::I64, value)
}

fn var(id: u32) -> Expr {
    Expr::Var(VarId(id))
}

/// How the row walk's load is written.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// `src[row * width + k]`, recorded proven.
    Unit,
    /// The same load, recorded unproven (a checked read).
    Unproven,
    /// `src[row * width + k * 2]`.
    Strided,
    /// The walk's buffer is also stored into, inside the loop.
    Stored,
    /// The body has a `break` of its own loop.
    Breaks,
    /// A guard returns from the lane before the load: the proof that the
    /// read is in range rests on it, and the buffer ends where it stops.
    Guarded,
    /// The guard returns after the load.
    ExitAfter,
    /// The loop header counts its own evaluations in a variable the kernel
    /// reads after the loop.
    CountedHeader,
}

struct Walk {
    scalar: ScalarType,
    width: i128,
    end: i128,
    form: Form,
}

/// The kernel body in the lane lowering's shape, and the facts it records.
fn body(walk: &Walk) -> (Block, ReadFacts) {
    let f64_cell = walk.scalar == ScalarType::F64;
    let float = matches!(
        walk.scalar,
        ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16
    );
    let acc_ty = if f64_cell {
        ScalarType::F64
    } else if float {
        ScalarType::F32
    } else {
        ScalarType::I64
    };
    let zero = if f64_cell {
        Expr::Const(radix_kir::ir::Constant::Float {
            ty: ScalarType::F64,
            value: 0.0,
        })
    } else if float {
        Expr::f32(0.0)
    } else {
        i64_lit(0)
    };
    let load = Expr::Load {
        from: Place::Buffer {
            param: "src".into(),
            index: Box::new(var(16)),
        },
        width: AccessWidth::W1,
        align: AlignFact::Element,
    };
    let value = if f64_cell || float {
        load
    } else {
        convert(load, ScalarType::I64)
    };
    let index = if walk.form == Form::Strided {
        add(var(14), mul(var(8), i64_lit(2)))
    } else {
        add(var(14), var(8))
    };
    let mut iteration = Vec::new();
    if walk.form == Form::Guarded {
        iteration.push(Stmt::If {
            cond: ge(var(8), i64_lit(walk.width)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        });
    }
    iteration.extend([
        Stmt::Let {
            var: VarId(13),
            value: mul(var(3), i64_lit(walk.width)),
        },
        Stmt::Assign {
            var: VarId(14),
            value: var(13),
        },
        Stmt::Let {
            var: VarId(15),
            value: index,
        },
        Stmt::Assign {
            var: VarId(16),
            value: var(15),
        },
        Stmt::Let {
            var: VarId(17),
            value: value,
        },
        Stmt::Let {
            var: VarId(18),
            value: add(var(7), var(17)),
        },
        Stmt::Assign {
            var: VarId(19),
            value: var(18),
        },
        Stmt::Assign {
            var: VarId(7),
            value: var(19),
        },
    ]);
    if walk.form == Form::ExitAfter {
        iteration.push(Stmt::If {
            cond: expr::eq(var(8), i64_lit(5)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        });
    }
    if walk.form == Form::Stored {
        iteration.push(Stmt::Store {
            target: Place::Buffer {
                param: "src".into(),
                index: Box::new(var(16)),
            },
            value: var(7),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        });
    }
    if walk.form == Form::Breaks {
        iteration.push(Stmt::If {
            cond: expr::eq(var(8), i64_lit(1_000_000)),
            then_block: vec![Stmt::Break],
            else_block: Vec::new(),
        });
    }
    iteration.extend([
        Stmt::Let {
            var: VarId(20),
            value: add(var(8), var(10)),
        },
        Stmt::Assign {
            var: VarId(21),
            value: var(20),
        },
        Stmt::Assign {
            var: VarId(8),
            value: var(21),
        },
    ]);
    // The header counts how often it runs, and the kernel adds the count in
    // after the loop.
    let counted = walk.form == Form::CountedHeader;
    let header: Vec<Stmt> = if counted {
        vec![
            Stmt::Let {
                var: VarId(24),
                value: add(var(23), i64_lit(1)),
            },
            Stmt::Assign {
                var: VarId(23),
                value: var(24),
            },
        ]
    } else {
        Vec::new()
    };
    let mut body = vec![
        Stmt::Var {
            var: VarId(3),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(7),
            ty: Type::Scalar(acc_ty),
        },
        Stmt::Var {
            var: VarId(8),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(9),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(10),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(11),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(12),
            ty: Type::Scalar(ScalarType::Bool),
        },
    ];
    for id in [14, 16, 19, 21] {
        let ty = if id == 19 { acc_ty } else { ScalarType::I64 };
        body.push(Stmt::Var {
            var: VarId(id),
            ty: Type::Scalar(ty),
        });
    }
    if counted {
        body.push(Stmt::Var {
            var: VarId(23),
            ty: Type::Scalar(ScalarType::I64),
        });
        body.push(Stmt::Assign {
            var: VarId(23),
            value: i64_lit(0),
        });
    }
    body.extend([
        Stmt::Let {
            var: VarId(0),
            value: convert(expr::thread_x(), ScalarType::I64),
        },
        Stmt::If {
            cond: ge(var(0), i64_lit(ROWS as i128)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::Assign {
            var: VarId(3),
            value: var(0),
        },
        Stmt::Assign {
            var: VarId(7),
            value: zero,
        },
        Stmt::Assign {
            var: VarId(8),
            value: i64_lit(0),
        },
        Stmt::Assign {
            var: VarId(9),
            value: i64_lit(walk.end),
        },
        Stmt::Assign {
            var: VarId(10),
            value: i64_lit(1),
        },
        Stmt::Loop {
            body: header
                .into_iter()
                .chain([
                    Stmt::Let {
                        var: VarId(22),
                        value: lt(var(8), var(9)),
                    },
                    Stmt::Assign {
                        var: VarId(11),
                        value: var(22),
                    },
                    Stmt::If {
                        cond: var(11),
                        then_block: iteration,
                        else_block: vec![Stmt::Break],
                    },
                ])
                .collect(),
        },
    ]);
    if counted {
        body.push(Stmt::Assign {
            var: VarId(7),
            value: add(var(7), var(23)),
        });
    }
    body.push(Stmt::Store {
        target: Place::Buffer {
            param: "out".into(),
            index: Box::new(var(3)),
        },
        value: var(7),
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    });
    let mut facts = ReadFacts::default();
    facts.record("src", &var(16), walk.form != Form::Unproven);
    (body, facts)
}

fn params(walk: &Walk) -> Vec<Param> {
    let out = if walk.scalar == ScalarType::F64 {
        ScalarType::F64
    } else if matches!(
        walk.scalar,
        ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16
    ) {
        ScalarType::F32
    } else {
        ScalarType::I64
    };
    let mut src = Param::buffer("src", walk.scalar, Access::ReadWrite);
    if let Param::Buffer { align, .. } = &mut src {
        *align = AlignFact::Bytes(16);
    }
    vec![src, Param::buffer("out", out, Access::Write)]
}

fn program(walk: &Walk, body: Block, target: &Target) -> Program {
    let params = params(walk);
    let stage = Kernel {
        signature: params.clone(),
        domain: KernelDomain::Cooperative,
        name: "walk".into(),
        params,
        shared: Vec::new(),
        private: Vec::new(),
        body,
        assumptions: Vec::new(),
    };
    let mut builder = radix_kir::build::ProgramBuilder::new("walk", target, KernelTier::Default);
    builder.stage(stage, Launch::linear(Size::lit(64), Size::lit(1)));
    builder.build()
}

/// The output of a body over `src[row][j] = row * 10 + j * 3 - 7` (a mix of
/// signs, exact in `f32`).
fn run(walk: &Walk, body: Block) -> Vec<u8> {
    // A guarded walk's buffer ends where the guard stops it.
    let pad = if walk.form == Form::Guarded { 0 } else { 8 };
    let len = ROWS * walk.width as usize + pad;
    let cell = |i: usize| (i / walk.width as usize * 10 + i % walk.width as usize * 3) as i64 - 7;
    let mut src = Buffer::zeroed(walk.scalar, len);
    for i in 0..len {
        let value = if walk.scalar == ScalarType::F64 {
            Value::F64(cell(i) as f64 * 0.5)
        } else if matches!(
            walk.scalar,
            ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16
        ) {
            Value::F32(cell(i) as f32 * 0.5)
        } else {
            Value::Int(i128::from(
                if matches!(
                    walk.scalar,
                    ScalarType::U64 | ScalarType::U32 | ScalarType::U16 | ScalarType::U8
                ) {
                    cell(i) + 7
                } else {
                    cell(i)
                },
            ))
        };
        src.write(i as i128, &value, StorePolicy::Plain).unwrap();
    }
    let out = if walk.scalar == ScalarType::F64 {
        ScalarType::F64
    } else if matches!(
        walk.scalar,
        ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16
    ) {
        ScalarType::F32
    } else {
        ScalarType::I64
    };
    let target = if walk.scalar == ScalarType::F64 {
        Target::nvptx_sm80()
    } else {
        Target::metal()
    };
    let mut memory = Memory::new()
        .with_buffer("src", src)
        .with_buffer("out", Buffer::zeroed(out, ROWS));
    radix_kir_oracle::run(&program(walk, body, &target), &mut memory)
        .expect("the oracle runs the body");
    memory.buffers["out"].bytes().to_vec()
}

fn wide_loads(block: &Block) -> Vec<(AccessWidth, AlignFact)> {
    fn expr(e: &Expr, out: &mut Vec<(AccessWidth, AlignFact)>) {
        if let Expr::Load { width, align, .. } = e {
            if *width != AccessWidth::W1 {
                out.push((*width, *align));
            }
        }
        for child in e.children() {
            expr(child, out);
        }
    }
    fn walk(block: &Block, out: &mut Vec<(AccessWidth, AlignFact)>) {
        for stmt in block {
            match stmt {
                Stmt::Let { value, .. } | Stmt::Assign { value, .. } => expr(value, out),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk(then_block, out);
                    walk(else_block, out);
                }
                Stmt::Loop { body } => walk(body, out),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    walk(block, &mut out);
    out
}

fn vectorized(walk: &Walk) -> (Block, Block) {
    let (scalar, facts) = body(walk);
    let vector = vectorize(scalar.clone(), &facts, &params(walk));
    (scalar, vector)
}

#[test]
fn a_proven_unit_stride_walk_is_read_four_wide_and_gives_the_scalar_bits() {
    for scalar in [
        ScalarType::F32,
        ScalarType::I32,
        ScalarType::U32,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        // Widths and ends that leave no tail, a tail of three, and no group.
        for (width, end) in [(8, 8), (11, 11), (7, 3), (12, 12), (9, 0), (16, 13)] {
            let walk = Walk {
                scalar,
                width,
                end,
                form: Form::Unit,
            };
            let (before, after) = vectorized(&walk);
            let loads = wide_loads(&after);
            if end >= 4 {
                assert_eq!(
                    loads.len(),
                    if matches!(scalar, ScalarType::F32 | ScalarType::I32) {
                        1
                    } else {
                        2
                    },
                    "{scalar} {width}x{end}"
                );
                assert_eq!(loads[0].0, AccessWidth::W4);
                assert_eq!(
                    loads[0].1,
                    if width % 4 == 0 {
                        AlignFact::Bytes(4 * scalar.size_bytes())
                    } else {
                        AlignFact::Element
                    },
                    "{scalar} {width}x{end}"
                );
            } else {
                // The group never fits, but the vector loop is still written
                // (its trip count is not a literal the lowering folds).
                assert_eq!(
                    loads.len(),
                    if matches!(scalar, ScalarType::F32 | ScalarType::I32) {
                        1
                    } else {
                        2
                    },
                    "{scalar} {width}x{end}"
                );
            }
            assert_ne!(before, after);
            assert_eq!(
                run(&walk, before),
                run(&walk, after),
                "{scalar} {width}x{end}"
            );
        }
    }
}

#[test]
fn the_vector_loop_runs_whole_groups_and_the_original_loop_the_tail() {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 11,
        end: 11,
        form: Form::Unit,
    };
    let (_, after) = vectorized(&walk);
    let loops: Vec<&Block> = after
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Loop { body } => Some(body),
            _ => None,
        })
        .collect();
    let vector_loops: Vec<&Block> = after
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } if else_block.is_empty() => match then_block.as_slice() {
                [Stmt::Loop { body }] => Some(body),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(loops.len(), 1, "the original loop");
    assert_eq!(vector_loops.len(), 1, "the guarded vector loop");
    assert!(matches!(vector_loops[0].as_slice(), [Stmt::If { .. }]));
    assert!(
        wide_loads(&vec![Stmt::Loop {
            body: loops[0].clone()
        }])
        .is_empty()
    );
}

#[test]
fn the_vectorized_walk_renames_lets_in_a_stable_order() {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let (_, first) = vectorized(&walk);
    // A second lowering builds a new summary: its set of lets must iterate in
    // the same order, or the walk's fresh variables (and everything printed
    // from them) differ between runs.
    let (_, second) = vectorized(&walk);
    assert!(first == second, "the same walk lowers to the same body");

    // The first copy's `Let`s take consecutive fresh ids in the order the body
    // writes them, which is here their own id order.
    let vector = first
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } if else_block.is_empty() => match then_block.as_slice() {
                [Stmt::Loop { body }] => Some(body),
                _ => None,
            },
            _ => None,
        })
        .expect("the vector loop");
    let [
        Stmt::If {
            then_block: group, ..
        },
    ] = vector.as_slice()
    else {
        panic!("the vector loop's group guard");
    };
    // The group starts with the walk's vector load; the copy that follows binds
    // the body's five `Let`s.
    let fresh: Vec<u32> = group
        .iter()
        .skip(1)
        .filter_map(|stmt| match stmt {
            Stmt::Let { var, .. } => Some(var.0),
            _ => None,
        })
        .take(5)
        .collect();
    assert_eq!(fresh.len(), 5);
    assert!(
        fresh.windows(2).all(|pair| pair[0] + 1 == pair[1]),
        "fresh ids ascend: {fresh:?}"
    );
}

#[test]
fn a_walk_that_is_not_proven_unit_stride_stays_scalar() {
    for scalar in [
        ScalarType::F32,
        ScalarType::U32,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        for form in [Form::Unproven, Form::Strided, Form::Stored, Form::Breaks] {
            let walk = Walk {
                scalar,
                width: 8,
                end: 8,
                form,
            };
            let (before, after) = vectorized(&walk);
            assert_eq!(before, after, "stays as the body lowering wrote it");
            assert!(wide_loads(&after).is_empty());
        }
    }
}

#[test]
fn a_read_proven_in_one_place_and_unproven_in_another_stays_scalar() {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let (scalar, mut facts) = body(&walk);
    facts.record("src", &var(16), false);
    let after = vectorize(scalar.clone(), &facts, &params(&walk));
    assert_eq!(scalar, after);
}

/// The bindings no statement reads, in statement order: a `Let` or `Assign`
/// whose variable no other statement names, a `Var` declaration likewise.
fn unreferenced_bindings(block: &Block) -> Vec<VarId> {
    fn read_expr(expr: &Expr, reads: &mut HashSet<VarId>) {
        if let Expr::Var(var) = expr {
            reads.insert(*var);
        }
        for child in expr.children() {
            read_expr(child, reads);
        }
    }
    fn walk(block: &Block, defined: &mut Vec<VarId>, reads: &mut HashSet<VarId>) {
        for stmt in block {
            match stmt {
                Stmt::Let { var, value, .. } | Stmt::Assign { var, value, .. } => {
                    defined.push(*var);
                    read_expr(value, reads);
                }
                Stmt::Var { var, .. } => defined.push(*var),
                Stmt::Store { target, value, .. } => {
                    read_expr(target.index(), reads);
                    read_expr(value, reads);
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    read_expr(cond, reads);
                    walk(then_block, defined, reads);
                    walk(else_block, defined, reads);
                }
                Stmt::For { from, to, body, .. } => {
                    read_expr(from, reads);
                    read_expr(to, reads);
                    walk(body, defined, reads);
                }
                Stmt::Loop { body } => walk(body, defined, reads),
                _ => {}
            }
        }
    }
    let mut defined = Vec::new();
    let mut reads = HashSet::new();
    walk(block, &mut defined, &mut reads);
    let mut seen = HashSet::new();
    defined
        .into_iter()
        .filter(|var| !reads.contains(var))
        .filter(|var| seen.insert(*var))
        .collect()
}

/// The definitions whose value multiplies by `width` at the top level — the
/// walk's row address `lane * width` and the bindings only it feeds.
fn row_address_bindings(block: &Block, width: i128) -> Vec<VarId> {
    fn is_row_address(expr: &Expr, width: i128) -> bool {
        matches!(expr, Expr::Arith(..))
            && expr.children().iter().any(|child| {
                matches!(
                    child,
                    Expr::Const(radix_kir::ir::Constant::Int { value, .. }) if *value == width
                )
            })
    }
    fn count(block: &Block, width: i128, found: &mut Vec<VarId>) {
        for stmt in block {
            match stmt {
                Stmt::Let { var, value, .. } | Stmt::Assign { var, value, .. }
                    if is_row_address(value, width) =>
                {
                    found.push(*var);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    count(then_block, width, found);
                    count(else_block, width, found);
                }
                Stmt::Loop { body } => count(body, width, found),
                _ => {}
            }
        }
    }
    let mut found = Vec::new();
    count(block, width, &mut found);
    found
}

/// The walk body the way the lane lowering's unroller leaves it: the group's
/// vector load, per-lane copies that bind the address computations of the
/// scalar loads they replaced, and the original loop over the tail.
fn unrolled_body(walk: &Walk) -> Block {
    let end = i64_lit(walk.end);
    let group_size = 4i128;
    let mut body = vec![
        Stmt::Var {
            var: VarId(3),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(7),
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Var {
            var: VarId(8),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(9),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(10),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Let {
            var: VarId(0),
            value: convert(expr::thread_x(), ScalarType::I64),
        },
        Stmt::If {
            cond: ge(var(0), i64_lit(ROWS as i128)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::Assign {
            var: VarId(3),
            value: var(0),
        },
        Stmt::Assign {
            var: VarId(7),
            value: Expr::Const(radix_kir::ir::Constant::Float {
                ty: ScalarType::F32,
                value: 0.0,
            }),
        },
        Stmt::Assign {
            var: VarId(8),
            value: i64_lit(0),
        },
        Stmt::Assign {
            var: VarId(9),
            value: end.clone(),
        },
        Stmt::Assign {
            var: VarId(10),
            value: i64_lit(1),
        },
    ];
    // The guarded vector loop: a whole group is left while `counter < end - 3`.
    let mut group = vec![Stmt::Let {
        var: VarId(20),
        value: Expr::Load {
            from: Place::Buffer {
                param: "src".into(),
                index: Box::new(add(mul(var(3), i64_lit(walk.width)), var(8))),
            },
            width: AccessWidth::W4,
            align: AlignFact::Bytes(16),
        },
    }];
    for lane in 0..group_size as u32 {
        // The copies keep the address computations of the scalar loads the
        // unroller replaced with extracts: `lane * width` and its index sum,
        // bound and read by nothing.
        let address = VarId(30 + lane * 10);
        let index = VarId(31 + lane * 10);
        let value = VarId(32 + lane * 10);
        let step = VarId(33 + lane * 10);
        group.extend([
            Stmt::Let {
                var: address,
                value: mul(var(3), i64_lit(walk.width)),
            },
            Stmt::Let {
                var: index,
                value: add(var(address.0), var(8)),
            },
            Stmt::Let {
                var: value,
                value: Expr::Extract {
                    vector: Box::new(var(20)),
                    lane: lane as u8,
                },
            },
            Stmt::Assign {
                var: VarId(7),
                value: add(var(7), var(value.0)),
            },
            Stmt::Let {
                var: step,
                value: add(var(8), var(10)),
            },
            Stmt::Assign {
                var: VarId(8),
                value: var(step.0),
            },
        ]);
    }
    body.push(Stmt::If {
        cond: expr::gt(end.clone(), i64_lit(i128::from(i64::MIN) + group_size - 1)),
        then_block: vec![Stmt::Loop {
            body: vec![Stmt::If {
                cond: expr::lt(var(8), expr::sub(end.clone(), i64_lit(group_size - 1))),
                then_block: group,
                else_block: vec![Stmt::Break],
            }],
        }],
        else_block: Vec::new(),
    });
    // The original loop runs the tail.
    body.push(Stmt::Loop {
        body: vec![Stmt::If {
            cond: expr::lt(var(8), var(9)),
            then_block: vec![
                Stmt::Let {
                    var: VarId(13),
                    value: mul(var(3), i64_lit(walk.width)),
                },
                Stmt::Let {
                    var: VarId(15),
                    value: add(var(13), var(8)),
                },
                Stmt::Let {
                    var: VarId(17),
                    value: Expr::Load {
                        from: Place::Buffer {
                            param: "src".into(),
                            index: Box::new(var(15)),
                        },
                        width: AccessWidth::W1,
                        align: AlignFact::Element,
                    },
                },
                Stmt::Assign {
                    var: VarId(7),
                    value: add(var(7), var(17)),
                },
                Stmt::Let {
                    var: VarId(18),
                    value: add(var(8), var(10)),
                },
                Stmt::Assign {
                    var: VarId(8),
                    value: var(18),
                },
            ],
            else_block: vec![Stmt::Break],
        }],
    });
    body.push(Stmt::Store {
        target: Place::Buffer {
            param: "out".into(),
            index: Box::new(var(3)),
        },
        value: var(7),
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    });
    body
}

#[test]
fn the_unrolled_group_keeps_no_unreferenced_bindings() {
    for scalar in [ScalarType::F32, ScalarType::I32] {
        let walk = Walk {
            scalar,
            width: 8,
            end: 8,
            form: Form::Unit,
        };
        let (_, vector) = vectorized(&walk);
        // The unroller leaves the orphaned address bindings behind: the copies
        // of the iteration keep `lane * width` and its temporaries after the
        // loads they fed became extracts of the group's vector.
        assert!(
            !unreferenced_bindings(&vector).is_empty(),
            "{scalar}: the unrolled copies hold unreferenced bindings"
        );
        let pruned = super::super::simplify::after_unroll(vector.clone());
        assert!(
            unreferenced_bindings(&pruned).is_empty(),
            "{scalar}: nothing binds a variable no statement reads after the pass"
        );
        assert_eq!(
            run(&walk, vector),
            run(&walk, pruned),
            "{scalar}: the pruned body computes the same bits"
        );
    }
}

#[test]
fn the_unroller_copies_lose_their_orphaned_address_bindings() {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let scalar_bits = {
        let (scalar, _) = body(&walk);
        run(&walk, scalar)
    };
    let vectorized_body = unrolled_body(&walk);
    // The tail loop and each of the four lane copies bind `lane * width`.
    let bound = row_address_bindings(&vectorized_body, 8);
    assert_eq!(bound.len(), 5, "one address binding per copy and the tail");
    let pruned = super::super::simplify::after_unroll(vectorized_body.clone());
    // The copies' address bindings are gone; the tail loop keeps its own.
    let kept = row_address_bindings(&pruned, 8);
    assert_eq!(kept.len(), 1, "{pruned:?}");
    assert_eq!(kept[0], VarId(13), "the tail loop's own binding");
    for var in [30, 31, 40, 41, 50, 51, 60, 61] {
        assert!(
            !pruned.iter().any(|stmt| matches!(stmt,
                Stmt::Let { var: VarId(id), .. } if *id == var)),
            "the copy's address binding {var} is gone"
        );
    }
    assert!(unreferenced_bindings(&pruned).is_empty());
    assert_eq!(scalar_bits, run(&walk, pruned), "the same bits");
}

#[test]
fn a_computed_bound_a_loop_header_reads_stays_in_its_binding() {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let (mut scalar, facts) = body(&walk);
    // The walk's end becomes a computed sum instead of the literal, as a
    // derived bound would be.
    for stmt in &mut scalar {
        if let Stmt::Assign {
            var: VarId(9),
            value,
        } = stmt
        {
            *value = add(var(0), i64_lit(walk.end));
        }
    }
    let vector = vectorize(scalar.clone(), &facts, &params(&walk));
    let pruned = super::super::simplify::after_unroll(vector);
    // The bound stays bound: substituting it into the header would repeat its
    // arithmetic at every header evaluation.
    assert!(
        pruned.iter().any(|stmt| matches!(
            stmt,
            Stmt::Assign {
                var: VarId(9),
                value: Expr::Arith(..),
            }
        )),
        "{pruned:?}"
    );
    assert_eq!(run(&walk, scalar), run(&walk, pruned));
}

#[test]
fn a_nested_write_of_the_counter_before_the_loop_leaves_the_group_unaligned() {
    // The counter's last write before the loop is inside an `If`, so its value
    // at the loop's start is not known: the earlier top-level `counter = 0` is
    // not the last write, and the group keeps the element alignment.
    let walk = Walk {
        scalar: ScalarType::I32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let (scalar, facts) = body(&walk);
    let loop_at = scalar
        .iter()
        .position(|stmt| matches!(stmt, Stmt::Loop { .. }))
        .expect("the body holds the loop");
    let mut guarded = scalar.clone();
    guarded.insert(
        loop_at,
        Stmt::If {
            cond: ge(var(0), i64_lit(0)),
            then_block: vec![Stmt::Assign {
                var: VarId(8),
                value: i64_lit(0),
            }],
            else_block: Vec::new(),
        },
    );
    let after = vectorize(guarded.clone(), &facts, &params(&walk));
    assert_ne!(guarded, after, "the loop is still vectorized");
    assert_eq!(
        wide_loads(&after),
        vec![(AccessWidth::W4, AlignFact::Element)],
        "a nested last write keeps the element alignment"
    );
    assert_eq!(run(&walk, guarded), run(&walk, after));
}

#[test]
fn unsupported_cells_are_not_vectorized() {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let (scalar, facts) = body(&walk);
    let mut other = params(&walk);
    other[0] = Param::Buffer {
        name: "src".into(),
        elem: ElemType::Value(Type::Scalar(ScalarType::Bool)),
        access: Access::ReadWrite,
        align: AlignFact::Element,
    };
    assert_eq!(scalar, vectorize(scalar.clone(), &facts, &other));
}

#[test]
fn the_vectorized_body_validates() {
    for scalar in [
        ScalarType::F32,
        ScalarType::F64,
        ScalarType::I32,
        ScalarType::U32,
        ScalarType::I64,
        ScalarType::U64,
        ScalarType::I16,
        ScalarType::U16,
        ScalarType::I8,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        let walk = Walk {
            scalar,
            width: 8,
            end: 8,
            form: Form::Unit,
        };
        let (_, after) = vectorized(&walk);
        let targets: Vec<Target> = if scalar == ScalarType::F64 {
            vec![Target::nvptx_sm80(), Target::cranelift()]
        } else {
            vec![Target::metal(), Target::nvptx_sm80(), Target::cranelift()]
        };
        for target in targets {
            let program = program(&walk, after.clone(), &target);
            radix_kir::validate(&program, &target)
                .unwrap_or_else(|errors| panic!("{scalar} on {}: {errors:?}", target.id));
            radix_kir::legalize(&program, &target)
                .unwrap_or_else(|errors| panic!("legalize {scalar} on {}: {errors:?}", target.id));
        }
    }
}

#[test]
fn extended_scalar_walks_vectorize_and_print_on_gpu_printers() {
    for scalar in [
        ScalarType::I8,
        ScalarType::I16,
        ScalarType::U16,
        ScalarType::I64,
        ScalarType::U64,
        ScalarType::F64,
    ] {
        for width in [6, 8, 11] {
            let walk = Walk {
                scalar,
                width,
                end: width,
                form: Form::Unit,
            };
            let (before, after) = vectorized(&walk);
            assert_eq!(
                run(&walk, before),
                run(&walk, after),
                "{scalar} width {width}"
            );
        }
        let walk = Walk {
            scalar,
            width: 8,
            end: 8,
            form: Form::Unit,
        };
        let (_, after) = vectorized(&walk);
        let targets: &[Target] = if scalar == ScalarType::F64 {
            &[Target::nvptx_sm80()]
        } else {
            &[
                Target::metal(),
                Target::nvptx_sm80(),
                Target::amdgcn_gfx942(),
            ]
        };
        for target in targets {
            let prog = program(&walk, after.clone(), target);
            radix_kir::validate(&prog, target)
                .unwrap_or_else(|e| panic!("{scalar} {}: {e:?}", target.id));
        }
    }
}

fn is_vector_loop(stmt: &Stmt) -> bool {
    matches!(
        stmt,
        Stmt::If {
            else_block,
            then_block,
            ..
        } if else_block.is_empty() && matches!(then_block.as_slice(), [Stmt::Loop { .. }])
    )
}

/// Setup plus the W4 loop. The W2 cleanup and the scalar tail stay out.
fn through_w4(block: &Block) -> Block {
    let mut out = Vec::new();
    let mut vectors = 0;
    for stmt in block {
        if is_vector_loop(stmt) {
            vectors += 1;
            if vectors > 1 {
                break;
            }
        }
        if matches!(stmt, Stmt::Loop { .. }) {
            break;
        }
        out.push(stmt.clone());
    }
    assert!(vectors >= 1, "the W4 loop");
    out
}

fn with_src_align(walk: &Walk, align: AlignFact) -> Vec<Param> {
    let mut params = params(walk);
    if let Param::Buffer { align: slot, .. } = &mut params[0] {
        *slot = align;
    }
    params
}

fn set_counter_start(block: &mut Block, start: i128) {
    for stmt in block {
        if let Stmt::Assign {
            var: VarId(8),
            value,
        } = stmt
        {
            *value = i64_lit(start);
            return;
        }
    }
    panic!("the counter start");
}

fn w4_align(block: &Block) -> AlignFact {
    let facts: Vec<_> = wide_loads(block)
        .into_iter()
        .filter(|(width, _)| *width == AccessWidth::W4)
        .map(|(_, align)| align)
        .collect();
    assert_eq!(facts.len(), 1, "{facts:?}");
    facts[0]
}

#[test]
fn w4_64bit_keeps_a_proven_16_byte_alignment() {
    for scalar in [ScalarType::I64, ScalarType::U64, ScalarType::F64] {
        let walk = Walk {
            scalar,
            width: 8,
            end: 8,
            form: Form::Unit,
        };
        let (before, facts) = body(&walk);
        let after = vectorize(before.clone(), &facts, &params(&walk));
        assert_eq!(w4_align(&after), AlignFact::Bytes(16), "{scalar}");
        radix_kir::validate(
            &program(&walk, through_w4(&after), &Target::nvptx_sm80()),
            &Target::nvptx_sm80(),
        )
        .unwrap();

        let kept = vectorize(
            before.clone(),
            &facts,
            &with_src_align(&walk, AlignFact::Bytes(32)),
        );
        assert_eq!(w4_align(&kept), AlignFact::Bytes(32), "{scalar}");

        let loose = vectorize(
            before.clone(),
            &facts,
            &with_src_align(&walk, AlignFact::Element),
        );
        assert_eq!(w4_align(&loose), AlignFact::Element, "{scalar}");
        radix_kir::validate(
            &program(&walk, through_w4(&loose), &Target::nvptx_sm80()),
            &Target::nvptx_sm80(),
        )
        .unwrap();

        let mut odd = before.clone();
        set_counter_start(&mut odd, 1);
        let odd = vectorize(odd, &facts, &params(&walk));
        assert_eq!(w4_align(&odd), AlignFact::Element, "{scalar}");
        radix_kir::validate(
            &program(&walk, through_w4(&odd), &Target::nvptx_sm80()),
            &Target::nvptx_sm80(),
        )
        .unwrap();

        for width in [6, 8, 11] {
            let walk = Walk {
                scalar,
                width,
                end: width,
                form: Form::Unit,
            };
            let (scalar_body, vector_body) = vectorized(&walk);
            assert_eq!(
                run(&walk, scalar_body),
                run(&walk, vector_body),
                "{scalar} width {width}"
            );
        }
    }
}

#[test]
fn the_vectorized_walk_validates_on_every_gpu_target() {
    for scalar in [ScalarType::F32, ScalarType::I32] {
        for width in [8, 11] {
            let walk = Walk {
                scalar,
                width,
                end: width,
                form: Form::Unit,
            };
            let (_, after) = vectorized(&walk);
            for target in [
                Target::metal(),
                Target::nvptx_sm80(),
                Target::amdgcn_gfx942(),
            ] {
                let prog = program(&walk, after.clone(), &target);
                radix_kir::validate(&prog, &target)
                    .unwrap_or_else(|e| panic!("{} width {width}: {e:?}", target.id));
            }
        }
    }
}

#[test]
fn a_load_behind_a_return_guard_is_not_read_ahead_of_it() {
    // `if k >= width { return }` precedes the load, and the buffer ends where
    // the guard stops the walk: a group read ahead of the guard runs off it.
    for scalar in [
        ScalarType::F32,
        ScalarType::U32,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        let walk = Walk {
            scalar,
            width: 8,
            end: 64,
            form: Form::Guarded,
        };
        let (before, after) = vectorized(&walk);
        assert!(wide_loads(&after).is_empty(), "no read ahead of the guard");
        assert_eq!(run(&walk, before), run(&walk, after));
    }
}

#[test]
fn a_return_after_the_load_still_gives_the_scalar_bits() {
    for scalar in [ScalarType::F32, ScalarType::I32] {
        let walk = Walk {
            scalar,
            width: 8,
            end: 8,
            form: Form::ExitAfter,
        };
        let (before, after) = vectorized(&walk);
        assert_eq!(wide_loads(&after).len(), 1, "{scalar}");
        assert_eq!(run(&walk, before), run(&walk, after), "{scalar}");
    }
}

#[test]
fn a_header_that_counts_its_own_runs_stays_scalar() {
    let walk = Walk {
        scalar: ScalarType::I32,
        width: 11,
        end: 11,
        form: Form::CountedHeader,
    };
    let (before, after) = vectorized(&walk);
    assert_eq!(before, after);
    assert_eq!(run(&walk, before), run(&walk, after));
}

/// The guard of the vector loop, evaluated in checked `i64` arithmetic: whether
/// a whole group of four iterations is left for `counter` and `end`, or an
/// overflow.
fn group_fits(body: &Block, counter: i64, end: i64) -> Result<bool, &'static str> {
    use radix_kir::ir::{ArithOp, CompareOp, Constant};
    fn value(e: &Expr, counter: i64, end: i64) -> Result<i64, &'static str> {
        match e {
            Expr::Const(Constant::Int { value, .. }) => {
                i64::try_from(*value).map_err(|_| "constant")
            }
            Expr::Var(VarId(8)) => Ok(counter),
            Expr::Var(VarId(9)) => Ok(end),
            Expr::Arith(ArithOp::Add, a, b) => value(a, counter, end)?
                .checked_add(value(b, counter, end)?)
                .ok_or("add overflow"),
            Expr::Arith(ArithOp::Sub, a, b) => value(a, counter, end)?
                .checked_sub(value(b, counter, end)?)
                .ok_or("sub overflow"),
            other => panic!("unexpected {other:?}"),
        }
    }
    fn test(e: &Expr, counter: i64, end: i64) -> Result<bool, &'static str> {
        match e {
            Expr::Compare(op, a, b) => {
                let (a, b) = (value(a, counter, end)?, value(b, counter, end)?);
                Ok(match op {
                    CompareOp::Lt => a < b,
                    CompareOp::Gt => a > b,
                    other => panic!("unexpected {other:?}"),
                })
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    let [
        Stmt::If {
            cond: room,
            then_block,
            else_block,
        },
    ] = body.as_slice()
    else {
        panic!("room guard");
    };
    assert!(else_block.is_empty());
    if !test(room, counter, end)? {
        return Ok(false);
    }
    let [Stmt::Loop { body }] = then_block.as_slice() else {
        panic!("vector loop")
    };
    let [
        Stmt::If {
            cond: fits,
            else_block,
            ..
        },
    ] = body.as_slice()
    else {
        panic!("fits guard")
    };
    assert_eq!(else_block.as_slice(), [Stmt::Break]);
    test(fits, counter, end)
}

#[test]
fn the_group_guard_never_overflows_and_means_four_iterations_are_left() {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 11,
        end: 11,
        form: Form::Unit,
    };
    let (_, after) = vectorized(&walk);
    let wrapper = after.iter().find(|stmt| matches!(stmt,
        Stmt::If { then_block, else_block, .. } if else_block.is_empty() && matches!(then_block.as_slice(), [Stmt::Loop { .. }])
    )).expect("room guard");
    let body = vec![wrapper.clone()];
    let edges = [
        i64::MIN,
        i64::MIN + 1,
        i64::MIN + 3,
        i64::MIN + 4,
        -5,
        -1,
        0,
        1,
        3,
        4,
        i64::MAX - 5,
        i64::MAX - 4,
        i64::MAX - 3,
        i64::MAX - 2,
        i64::MAX - 1,
        i64::MAX,
    ];
    for counter in edges {
        for end in edges {
            let exact = i128::from(counter) + 3 < i128::from(end);
            assert_eq!(
                group_fits(&body, counter, end),
                Ok(exact),
                "counter {counter}, end {end}"
            );
        }
    }
}

#[test]
fn immutable_var_bases_resolve_alignment_without_trusting_mutable_bases() {
    for width in [8, 11] {
        for converted in [false, true] {
            for mutable in [false, true] {
                let walk = Walk {
                    scalar: ScalarType::I32,
                    width,
                    end: width,
                    form: Form::Unit,
                };
                let (mut before, facts) = body(&walk);
                let at = before
                    .iter()
                    .position(|s| matches!(s, Stmt::Loop { .. }))
                    .unwrap();
                let offset = mul(var(3), i64_lit(width));
                let value = if converted {
                    let mut value = convert(offset, ScalarType::I64);
                    let Expr::Convert { policy, .. } = &mut value else {
                        unreachable!()
                    };
                    *policy = StorePolicy::Wrapping;
                    value
                } else {
                    offset
                };
                if mutable {
                    before.insert(
                        at,
                        Stmt::Var {
                            var: VarId(30),
                            ty: Type::Scalar(ScalarType::I64),
                        },
                    );
                    before.insert(
                        at + 1,
                        Stmt::Assign {
                            var: VarId(30),
                            value,
                        },
                    );
                } else {
                    before.insert(
                        at,
                        Stmt::Let {
                            var: VarId(30),
                            value,
                        },
                    );
                }
                let loop_body = before
                    .iter_mut()
                    .find_map(|s| match s {
                        Stmt::Loop { body } => Some(body),
                        _ => None,
                    })
                    .unwrap();
                let iteration = loop_body
                    .iter_mut()
                    .find_map(|s| match s {
                        Stmt::If { then_block, .. } => Some(then_block),
                        _ => None,
                    })
                    .unwrap();
                let Stmt::Let { value, .. } = &mut iteration[0] else {
                    panic!("row offset")
                };
                *value = var(30);
                let after = vectorize(before.clone(), &facts, &params(&walk));
                assert_eq!(
                    wide_loads(&after),
                    vec![(
                        AccessWidth::W4,
                        if width == 8 && !mutable {
                            AlignFact::Bytes(16)
                        } else {
                            AlignFact::Element
                        }
                    )]
                );
                assert_eq!(run(&walk, before), run(&walk, after));
            }
        }
    }
}

#[test]
fn group_multiple_proof_requires_both_addends_but_only_one_factor() {
    use super::multiple_of_group;
    use std::collections::{HashMap, HashSet};

    let defs = HashMap::new();
    let types = HashMap::new();
    let group = mul(var(3), i64_lit(4));
    for (index, expected) in [
        (group.clone(), true),
        (add(group.clone(), i64_lit(8)), true),
        (add(group, i64_lit(1)), false),
        (mul(var(3), i64_lit(3)), false),
    ] {
        assert_eq!(
            multiple_of_group(&index, &defs, &types, &mut HashSet::new()),
            expected,
            "{index:?}"
        );
    }
}

#[test]
fn alignment_conversion_does_not_look_through_saturation_or_cycles() {
    use super::multiple_of_group;
    use std::collections::{HashMap, HashSet};
    let mut value = convert(i64_lit(256), ScalarType::I8);
    let Expr::Convert { policy, .. } = &mut value else {
        unreachable!()
    };
    *policy = StorePolicy::Saturating;
    assert!(!multiple_of_group(
        &value,
        &HashMap::new(),
        &HashMap::new(),
        &mut HashSet::new()
    ));
    let defs = HashMap::from([(VarId(30), var(31)), (VarId(31), var(30))]);
    assert!(!multiple_of_group(
        &var(30),
        &defs,
        &HashMap::new(),
        &mut HashSet::new()
    ));
}

#[test]
fn nested_writes_prevent_resolving_an_alignment_definition() {
    use super::alignment_defs;
    let before = vec![
        Stmt::Let {
            var: VarId(30),
            value: i64_lit(8),
        },
        Stmt::If {
            cond: expr::eq(i64_lit(1), i64_lit(1)),
            then_block: vec![Stmt::Assign {
                var: VarId(30),
                value: i64_lit(1),
            }],
            else_block: vec![],
        },
    ];
    assert!(!alignment_defs(&before, &vec![]).contains_key(&VarId(30)));
}

#[test]
fn wrapping_proven_walk_preserves_the_wide_load_index() {
    use radix_kir::ir::ArithOp;
    fn change(block: &mut Block, reversed: bool) {
        for stmt in block {
            match stmt {
                Stmt::Let {
                    var: VarId(15),
                    value,
                } => {
                    *value = if reversed {
                        expr::wrap_add(var(8), var(14))
                    } else {
                        expr::wrap_add(var(14), var(8))
                    };
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    change(then_block, reversed);
                    change(else_block, reversed);
                }
                Stmt::Loop { body } => change(body, reversed),
                _ => {}
            }
        }
    }
    fn has_wide_wrap(block: &Block) -> bool {
        block.iter().any(|stmt| match stmt {
            Stmt::Let {
                value:
                    Expr::Load {
                        from: Place::Buffer { index, .. },
                        width: AccessWidth::W4,
                        ..
                    },
                ..
            } => matches!(index.as_ref(), Expr::Arith(ArithOp::WrapAdd, _, _)),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => has_wide_wrap(then_block) || has_wide_wrap(else_block),
            Stmt::Loop { body } => has_wide_wrap(body),
            _ => false,
        })
    }
    for reversed in [false, true] {
        let walk = Walk {
            scalar: ScalarType::F32,
            width: 11,
            end: 11,
            form: Form::Unit,
        };
        let (mut before, facts) = body(&walk);
        change(&mut before, reversed);
        let after = vectorize(before.clone(), &facts, &params(&walk));
        assert!(has_wide_wrap(&after));
        assert_eq!(run(&walk, before), run(&walk, after));
    }
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 11,
        end: 11,
        form: Form::Unproven,
    };
    let (mut before, facts) = body(&walk);
    change(&mut before, false);
    assert_eq!(vectorize(before.clone(), &facts, &params(&walk)), before);
}

#[test]
fn requested_types_emit_aligned_pairs_and_quads_and_fallbacks() {
    for scalar in [
        ScalarType::U32,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        for (width, aligned) in [(8, true), (11, false)] {
            let walk = Walk {
                scalar,
                width,
                end: width,
                form: Form::Unit,
            };
            let (_, body) = vectorized(&walk);
            let loads = wide_loads(&body);
            assert_eq!(
                loads,
                vec![
                    (
                        AccessWidth::W4,
                        if aligned {
                            AlignFact::Bytes(4 * scalar.size_bytes())
                        } else {
                            AlignFact::Element
                        }
                    ),
                    (
                        AccessWidth::W2,
                        if aligned {
                            AlignFact::Bytes(2 * scalar.size_bytes())
                        } else {
                            AlignFact::Element
                        }
                    ),
                ]
            );
            for target in [Target::metal(), Target::nvptx_sm80()] {
                let prog = program(&walk, body.clone(), &target);
                radix_kir::validate(&prog, &target)
                    .unwrap_or_else(|e| panic!("{scalar} width {width} {}: {e:?}", target.id));
            }
        }
    }
}

#[test]
fn unit_stride_alignment_requires_a_buffer_base_proof() {
    for scalar in [
        ScalarType::U32,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        let walk = Walk {
            scalar,
            width: 8,
            end: 8,
            form: Form::Unit,
        };
        let (before, facts) = body(&walk);
        let size = scalar.size_bytes();
        for (base, quad, pair) in [
            (AlignFact::Element, AlignFact::Element, AlignFact::Element),
            (
                AlignFact::Bytes(size),
                AlignFact::Element,
                AlignFact::Element,
            ),
            (
                AlignFact::Bytes(2 * size),
                AlignFact::Element,
                AlignFact::Bytes(2 * size),
            ),
            (
                AlignFact::Bytes(4 * size),
                AlignFact::Bytes(4 * size),
                AlignFact::Bytes(2 * size),
            ),
            (
                AlignFact::Bytes(3 * size),
                AlignFact::Element,
                AlignFact::Element,
            ),
        ] {
            let mut parameters = params(&walk);
            if let Param::Buffer { align, .. } = &mut parameters[0] {
                *align = base;
            }
            let after = vectorize(before.clone(), &facts, &parameters);
            assert_eq!(
                wide_loads(&after),
                vec![(AccessWidth::W4, quad), (AccessWidth::W2, pair)],
                "{scalar:?} {base:?}"
            );
            assert_eq!(run(&walk, before.clone()), run(&walk, after));
        }
    }
}

#[test]
fn pairs_can_be_aligned_when_quads_are_not() {
    for scalar in [
        ScalarType::U32,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        let walk = Walk {
            scalar,
            width: 6,
            end: 6,
            form: Form::Unit,
        };
        let (before, after) = vectorized(&walk);
        assert_eq!(
            wide_loads(&after),
            vec![
                (AccessWidth::W4, AlignFact::Element),
                (AccessWidth::W2, AlignFact::Bytes(2 * scalar.size_bytes())),
            ]
        );
        assert_eq!(run(&walk, before), run(&walk, after));
    }
}

#[test]
fn requested_loads_preserve_lane_order_and_storage_values() {
    for scalar in [
        ScalarType::U32,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        let walk = Walk {
            scalar,
            width: 10,
            end: 10,
            form: Form::Unit,
        };
        let (mut before, facts) = body(&walk);
        before.pop(); // The per-row sum is not the output of this test.
        let Stmt::Loop { body: header } = before.last_mut().unwrap() else {
            panic!("loop")
        };
        let Stmt::If { then_block, .. } = header.last_mut().unwrap() else {
            panic!("condition")
        };
        let position = then_block
            .iter()
            .position(|s| matches!(s, Stmt::Let { var: VarId(17), .. }))
            .unwrap();
        then_block.insert(
            position + 1,
            Stmt::Store {
                target: Place::Buffer {
                    param: "out".into(),
                    index: Box::new(var(16)),
                },
                value: var(17),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: AlignFact::Element,
            },
        );
        let after = vectorize(before.clone(), &facts, &params(&walk));
        assert_eq!(wide_loads(&after).len(), 2);
        let len = ROWS * 10;
        let bytes: Vec<u8> = (0..len)
            .flat_map(|i| match scalar {
                ScalarType::U32 => [0u32, 1, 0x8000_0000, 0xffff_ffff, 0x1234_5678][i % 5]
                    .to_le_bytes()
                    .to_vec(),
                ScalarType::U8 => vec![[0, 1, 127, 128, 255][i % 5]],
                ScalarType::F16 => [0u16, 0x8000, 1, 0x3c00, 0xc020, 0x7c00][i % 6]
                    .to_le_bytes()
                    .to_vec(),
                ScalarType::Bf16 => [0u16, 0x8000, 1, 0x3f80, 0xc020, 0x7f80][i % 6]
                    .to_le_bytes()
                    .to_vec(),
                _ => unreachable!(),
            })
            .collect();
        let output_type = if matches!(scalar, ScalarType::F16 | ScalarType::Bf16) {
            ScalarType::F32
        } else {
            ScalarType::I64
        };
        let execute = |body| {
            let mut mem = Memory::new()
                .with_buffer("src", Buffer::from_bytes(scalar, bytes.clone()))
                .with_buffer("out", Buffer::zeroed(output_type, len));
            radix_kir_oracle::run(&program(&walk, body, &Target::metal()), &mut mem).unwrap();
            mem.buffers["out"].bytes().to_vec()
        };
        assert_eq!(execute(before), execute(after), "{scalar}");
    }
}

#[test]
fn the_pair_guard_never_overflows_at_integer_boundaries() {
    let walk = Walk {
        scalar: ScalarType::U8,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let (_, after) = vectorized(&walk);
    let guards: Vec<_> = after.iter().filter(|stmt| matches!(stmt,
        Stmt::If { then_block, else_block, .. } if else_block.is_empty() && matches!(then_block.as_slice(), [Stmt::Loop { .. }])
    )).collect();
    assert_eq!(guards.len(), 2);
    let pair = vec![guards[1].clone()];
    for counter in [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX] {
        for end in [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX] {
            assert_eq!(
                group_fits(&pair, counter, end),
                Ok(i128::from(counter) + 1 < i128::from(end))
            );
        }
    }
}

/// The standard walk's iteration with `extra` pure constant bindings woven in
/// ahead of the load: harmless statements that grow the copy cost.
fn padded_body(extra: usize) -> (Block, ReadFacts) {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let (mut body, facts) = body(&walk);
    // The iteration is the loop's `If` then-block; weave the constant chain
    // into its front so the walk detection still resolves.
    let loop_at = body
        .iter()
        .position(|stmt| matches!(stmt, Stmt::Loop { .. }))
        .expect("the walk body holds the loop");
    let Stmt::Loop { body: loop_body } = &mut body[loop_at] else {
        unreachable!("position found the loop");
    };
    let Some(Stmt::If { then_block, .. }) = loop_body.last_mut() else {
        panic!("the loop body ends in the condition");
    };
    let mut padding: Vec<Stmt> = Vec::new();
    let mut next = 100u32;
    let mut last = i64_lit(0);
    for _ in 0..extra {
        let id = VarId(next);
        next += 1;
        padding.push(Stmt::Let {
            var: id,
            value: last.clone(),
        });
        last = var(id.0);
    }
    for stmt in padding.iter().rev() {
        then_block.insert(0, stmt.clone());
    }
    (body, facts)
}

#[test]
fn a_nested_loop_body_stays_scalar() {
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let (mut before, facts) = body(&walk);
    // Weave a terminating nested loop into the iteration, ahead of the walk
    // load: its bindings are pure, so the walk detection would otherwise
    // resolve. The shape is the lowering's: condition temporaries, then
    // `if cond { body; step } else { break }`.
    let loop_at = before
        .iter()
        .position(|stmt| matches!(stmt, Stmt::Loop { .. }))
        .expect("the walk body holds the loop");
    for id in [30, 31, 33] {
        before.insert(
            loop_at,
            Stmt::Var {
                var: VarId(id),
                ty: Type::Scalar(ScalarType::I64),
            },
        );
    }
    before.insert(
        loop_at,
        Stmt::Var {
            var: VarId(32),
            ty: Type::Scalar(ScalarType::Bool),
        },
    );
    let Stmt::Loop { body: loop_body } = &mut before[loop_at + 4] else {
        unreachable!("position found the loop");
    };
    let Some(Stmt::If { then_block, .. }) = loop_body.last_mut() else {
        panic!("the loop body ends in the condition");
    };
    then_block.insert(
        0,
        Stmt::Assign {
            var: VarId(30),
            value: i64_lit(0),
        },
    );
    then_block.insert(
        1,
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(32),
                    value: lt(var(30), i64_lit(2)),
                },
                Stmt::If {
                    cond: var(32),
                    then_block: vec![
                        Stmt::Let {
                            var: VarId(31),
                            value: var(30),
                        },
                        Stmt::Let {
                            var: VarId(33),
                            value: add(var(30), i64_lit(1)),
                        },
                        Stmt::Assign {
                            var: VarId(30),
                            value: var(33),
                        },
                    ],
                    else_block: vec![Stmt::Break],
                },
            ],
        },
    );
    let after = vectorize(before.clone(), &facts, &params(&walk));
    assert!(
        wide_loads(&after).is_empty(),
        "a body that itself loops must not be split into vector loops"
    );
    assert_eq!(run(&walk, before.clone()), run(&walk, after));
}

#[test]
fn a_body_at_the_statement_cap_still_splits() {
    // The standard walk's loop body is 15 statements; pad to exactly the cap.
    let (before, facts) = padded_body(UNROLL_BODY_STATEMENTS - 15);
    let after = vectorize(
        before.clone(),
        &facts,
        &params(&Walk {
            scalar: ScalarType::F32,
            width: 8,
            end: 8,
            form: Form::Unit,
        }),
    );
    assert_eq!(
        wide_loads(&after).len(),
        1,
        "a body at the cap is still worth one group per walk"
    );
}

#[test]
fn a_body_over_the_statement_cap_stays_scalar() {
    let (before, facts) = padded_body(UNROLL_BODY_STATEMENTS - 14);
    let walk = Walk {
        scalar: ScalarType::F32,
        width: 8,
        end: 8,
        form: Form::Unit,
    };
    let after = vectorize(before.clone(), &facts, &params(&walk));
    assert!(
        wide_loads(&after).is_empty(),
        "a body over the cap must not be split into vector loops"
    );
    assert_eq!(run(&walk, before.clone()), run(&walk, after));
}

fn lower_loop_read_kernel(
    with_prelaunch_upper_bound: bool,
    tier: radix_kir::KernelTier,
) -> radix_kir::Program {
    lower_loop_read_kernel_with_advisories(with_prelaunch_upper_bound, tier).program
}

fn lower_loop_read_kernel_with_advisories(
    with_prelaunch_upper_bound: bool,
    tier: radix_kir::KernelTier,
) -> crate::lane::LoweredLaneKernel {
    use crate::lane::{
        LaneKernel, lower_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories,
    };
    use radix_kir::{Determinism, Target};
    use radix_lexer::{Interner, Span, Symbol};
    use radix_mir::{
        MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
        MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
        MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
        MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement,
        MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
        MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
    };
    use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let bool_id = types.primitive(Primitive::Bool);
    let void_id = types.primitive(Primitive::Void);
    let str_id = types.primitive(Primitive::String);
    let in_shape = types.intern_index(IndexExpr::Literal(16));
    let out_shape = types.intern_index(IndexExpr::Literal(1));
    let in_tensor = MirType::semantic(types.tensor_with_shape(f32_id, in_shape));
    let out_tensor = MirType::semantic(types.tensor_with_shape(f32_id, out_shape));
    let f32_ty = MirType::semantic(f32_id);
    let i64_ty = MirType::semantic(i64_id);
    let bool_ty = MirType::semantic(bool_id);
    let void_ty = MirType::semantic(void_id);
    let str_ty = MirType::semantic(str_id);
    let span = Span::default();

    let params = vec![
        MirParam {
            local: MirLocalId(0),
            name: None,
            ty: in_tensor,
            mode: MirParamMode::Owned,
            span,
        },
        MirParam {
            local: MirLocalId(1),
            name: None,
            ty: out_tensor,
            mode: MirParamMode::MutRef,
            span,
        },
        MirParam {
            local: MirLocalId(2),
            name: None,
            ty: i64_ty,
            mode: MirParamMode::Owned,
            span,
        },
    ];
    let assign_temp = |temp: u32, val_id: u32, kind: MirValueKind, ty: MirType| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(temp)),
            value: MirValue {
                id: MirValueId(val_id),
                kind,
                ty,
                span,
            },
        },
        span,
    };
    let assign_local = |local: u32, val_id: u32, op: MirOperand, ty: MirType| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(local)),
            value: MirValue {
                id: MirValueId(val_id),
                kind: MirValueKind::Operand(op),
                ty,
                span,
            },
        },
        span,
    };

    let mut next_val = 0u32;
    let mut val = || {
        let id = next_val;
        next_val += 1;
        id
    };

    let device = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: params.clone(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: in_tensor,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: out_tensor,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: i64_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: f32_ty,
                mutable: true,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: f32_ty,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: f32_ty,
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: i64_ty,
                span,
            },
        ],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    assign_local(3, val(), MirOperand::Constant(MirConstant::Int(0)), i64_ty),
                    assign_local(
                        4,
                        val(),
                        MirOperand::Constant(MirConstant::Float(0.0)),
                        f32_ty,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![assign_temp(
                    0,
                    val(),
                    MirValueKind::Binary {
                        op: MirBinOp::Lt,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    },
                    bool_ty,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    // Unproven `MirProjection::Index` so body lowering marks `(b0, k)`
                    // unproven in `ReadFacts` and emits a `FAULT_FATAL_BOUNDS` check.
                    assign_temp(
                        1,
                        val(),
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(3)),
                            ))],
                        })),
                        f32_ty,
                    ),
                    assign_temp(
                        2,
                        val(),
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                            rhs: MirOperand::Temp(MirTempId(1)),
                        },
                        f32_ty,
                    ),
                    assign_local(4, val(), MirOperand::Temp(MirTempId(2)), f32_ty),
                    assign_temp(
                        3,
                        val(),
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                        i64_ty,
                    ),
                    assign_local(3, val(), MirOperand::Temp(MirTempId(3)), i64_ty),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))],
                        },
                        value: MirValue {
                            id: MirValueId(val()),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(4),
                            ))),
                            ty: f32_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
        ],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let prelaunch = with_prelaunch_upper_bound.then(|| MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: params.clone(),
        locals: vec![MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: i64_ty,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: bool_ty,
            span,
        }],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign_temp(
                    0,
                    0,
                    MirValueKind::Binary {
                        op: MirBinOp::LtEq,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        rhs: MirOperand::Constant(MirConstant::Int(16)),
                    },
                    bool_ty,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Panic,
                            args: vec![MirOperand::Constant(MirConstant::String(Symbol(1)))],
                            return_ty: void_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::ReturnError(MirOperand::Constant(
                        MirConstant::String(Symbol(1)),
                    )),
                    span,
                },
                span,
            },
        ],
        return_ty: void_ty,
        error_ty: Some(str_ty),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    });

    let resource = |binding, local, ty, count, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            f32_ty,
            16,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        output: resource(
            1,
            1,
            f32_ty,
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_inputs: vec![resource(
            2,
            2,
            i64_ty,
            1,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        )],
        extra_outputs: vec![],
        accumulation_buffers: vec![],
        builtin_inputs: vec![],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let _interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "refresh_read_facts",
        function: &device,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
        &kernel,
        prelaunch.as_ref(),
        &Target::metal(),
        tier,
        Determinism::Bounded,
        1,
    )
    .expect("loop read kernel lowers")
}

fn block_has_bounds_fault(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Fault(record) => record.code == radix_kir::FAULT_FATAL_BOUNDS,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_bounds_fault(then_block) || block_has_bounds_fault(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => block_has_bounds_fault(body),
        _ => false,
    })
}

#[test]
fn kir_proof_refresh_vectorizes_unproven_unit_stride_read_at_default_and_relaxed_tiers() {
    for tier in [
        radix_kir::KernelTier::Default,
        radix_kir::KernelTier::Relaxed,
    ] {
        let program = lower_loop_read_kernel(true, tier);
        let kernel = program.stages[0].kernel().expect("kernel stage");
        assert!(
            !block_has_bounds_fault(&kernel.body),
            "prelaunch bound proof should eliminate the bounds fault check"
        );
        assert_eq!(
            wide_loads(&kernel.body).len(),
            1,
            "KIR-proven unit-stride read should vectorize to width-4 at {tier:?}"
        );
        let input: Vec<f32> = (1..=16).map(|i| i as f32).collect();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
            .with_scalar("b2", Value::Int(13));
        radix_kir_oracle::run(&program, &mut memory).expect("vectorized kernel executes");
        let Value::F32(sum) = memory.buffer("b1").unwrap().read(0).unwrap() else {
            panic!("expected f32 output")
        };
        assert_eq!(sum, (1..=13).sum::<i32>() as f32);
    }
}

#[test]
fn kir_proof_refresh_refuses_vectorization_when_bounds_check_remains_live() {
    for tier in [
        radix_kir::KernelTier::Default,
        radix_kir::KernelTier::Relaxed,
    ] {
        let program = lower_loop_read_kernel(false, tier);
        let kernel = program.stages[0].kernel().expect("kernel stage");
        assert!(
            block_has_bounds_fault(&kernel.body),
            "unproven upper bound should preserve the bounds fault check at {tier:?}"
        );
        assert!(
            wide_loads(&kernel.body).is_empty(),
            "live bounds check must refuse width-4 vectorization at {tier:?}"
        );
        let input: Vec<f32> = (1..=16).map(|i| i as f32).collect();
        let mut ok_mem = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
            .with_scalar("b2", Value::Int(13));
        radix_kir_oracle::run(&program, &mut ok_mem).expect("in-bounds scalar run succeeds");
        let Value::F32(sum) = ok_mem.buffer("b1").unwrap().read(0).unwrap() else {
            panic!("expected f32 output")
        };
        assert_eq!(sum, (1..=13).sum::<i32>() as f32);

        let mut oob_mem = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
            .with_scalar("b2", Value::Int(17));
        let oob_exec = radix_kir_oracle::run(&program, &mut oob_mem).expect("oracle runs");
        assert!(
            oob_exec.fault.is_some(),
            "out-of-bounds run must still fault at {tier:?}"
        );
    }
}

#[test]
fn kir_proof_refresh_keeps_var_unproven_when_any_load_is_unproven_or_checked_live() {
    use super::super::body::Bindings;
    use super::super::body::Buffer as LaneBuffer;
    use super::super::body::IndexBounds;
    use super::super::types::{Carrier, Cell};
    use radix_kir::build::expr::var;
    use radix_kir::ir::FaultRecord;
    use radix_kir::{FAULT_FATAL_BOUNDS, Launch, Size};
    use std::collections::HashMap;

    let idx = VarId(10);
    let idx_expr = var(idx);
    let load_b0 = Expr::Load {
        from: radix_kir::ir::Place::Buffer {
            param: "b0".to_owned(),
            index: Box::new(idx_expr.clone()),
        },
        width: AccessWidth::W1,
        align: AlignFact::Element,
    };

    let params = vec![Param::Buffer {
        name: "b0".to_owned(),
        elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
        access: Access::Read,
        align: AlignFact::Element,
    }];
    let mut bindings = Bindings::for_lane();
    bindings.policy.bounds = IndexBounds::Checked(HashMap::from([(
        "b0".to_owned(),
        lit_int(ScalarType::I64, 16),
    )]));
    bindings.buffers.map.insert(
        (radix_mir::MirLocalId(0), None),
        LaneBuffer {
            name: "b0".to_owned(),
            cell: Cell {
                scalar: ScalarType::F32,
                policy: StorePolicy::Plain,
                carrier: Carrier::F32,
                range: None,
            },
            lanes: None,
            packed: None,
            record: None,
        },
    );
    let launch = Launch::linear(Size::Literal(32), Size::Literal(1));

    // Case 1: first read is guarded by `idx < 16`, second read is outside the guard.
    let mixed_body = vec![
        Stmt::Let {
            var: idx,
            value: Expr::ThreadId(radix_kir::ir::Axis::X),
        },
        Stmt::If {
            cond: lt(idx_expr.clone(), lit_int(ScalarType::I64, 16)),
            then_block: vec![Stmt::Let {
                var: VarId(11),
                value: load_b0.clone(),
            }],
            else_block: Vec::new(),
        },
        Stmt::Let {
            var: VarId(12),
            value: load_b0.clone(),
        },
    ];
    let mut mixed_reads = ReadFacts::default();
    mixed_reads.record("b0", &idx_expr, false);
    mixed_reads.refresh(&mixed_body, &params, &launch, &[], &bindings);
    assert!(
        !mixed_reads.is_proven("b0", idx),
        "mixed proven + unproven reads of the same variable must stay unproven"
    );

    // Case 2: a surviving `FAULT_FATAL_BOUNDS` check right before a load must not self-prove it.
    let live_check_body = vec![
        Stmt::Let {
            var: idx,
            value: Expr::ThreadId(radix_kir::ir::Axis::X),
        },
        Stmt::If {
            cond: ge(idx_expr.clone(), lit_int(ScalarType::I64, 16)),
            then_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_BOUNDS,
                detail: Some(idx_expr.clone()),
            })],
            else_block: Vec::new(),
        },
        Stmt::Let {
            var: VarId(13),
            value: load_b0,
        },
    ];
    let mut live_reads = ReadFacts::default();
    live_reads.record("b0", &idx_expr, false);
    live_reads.refresh(&live_check_body, &params, &launch, &[], &bindings);
    assert!(
        !live_reads.is_proven("b0", idx),
        "surviving bounds fault check must never self-prove the following load"
    );
}

#[test]
fn kir_proof_refresh_invalidates_atomic_fold_scan_and_exit_arm_overwrites() {
    use super::super::body::Bindings;
    use super::super::body::Buffer as LaneBuffer;
    use super::super::body::IndexBounds;
    use super::super::flow_walk::{self, BoundsCheckPolicy};
    use super::super::types::{Carrier, Cell};
    use radix_kir::build::expr::var;
    use radix_kir::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope, SlotOrder};
    use radix_kir::ir::{AtomicOp, Constant, FaultRecord, MemoryOrder, Place, Scope};
    use radix_kir::range::Facts;
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
    use radix_kir::{FAULT_FATAL_BOUNDS, Launch, Size};
    use std::collections::HashMap;

    let idx = VarId(10);
    let other = VarId(11);
    let idx_expr = var(idx);
    let load_at = |target: &Expr| Expr::Load {
        from: Place::Buffer {
            param: "b0".to_owned(),
            index: Box::new(target.clone()),
        },
        width: AccessWidth::W1,
        align: AlignFact::Element,
    };
    let params = vec![
        Param::Buffer {
            name: "b0".to_owned(),
            elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::Scalar {
            name: "n".to_owned(),
            ty: Type::Scalar(ScalarType::I64),
        },
    ];
    let mut bindings = Bindings::for_lane();
    bindings.policy.bounds = IndexBounds::Checked(HashMap::from([(
        "b0".to_owned(),
        lit_int(ScalarType::I64, 16),
    )]));
    bindings.buffers.map.insert(
        (radix_mir::MirLocalId(0), None),
        LaneBuffer {
            name: "b0".to_owned(),
            cell: Cell {
                scalar: ScalarType::F32,
                policy: StorePolicy::Plain,
                carrier: Carrier::F32,
                range: None,
            },
            lanes: None,
            packed: None,
            record: None,
        },
    );
    let launch = Launch::linear(Size::Literal(32), Size::Literal(1));
    let guard_then_refresh = |stmts: Vec<Stmt>| {
        let mut reads = ReadFacts::default();
        reads.record("b0", &idx_expr, false);
        reads.refresh(&stmts, &params, &launch, &[], &bindings);
        reads.is_proven("b0", idx)
    };

    // Case 1: `Atomic { result: Some(idx), .. }` invalidates an earlier guard on `idx`.
    let atomic_body = vec![
        Stmt::Var {
            var: idx,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: idx,
            value: Expr::ThreadId(radix_kir::ir::Axis::X),
        },
        Stmt::If {
            cond: lt(idx_expr.clone(), lit_int(ScalarType::I64, 16)),
            then_block: vec![
                Stmt::Atomic {
                    op: AtomicOp::Add,
                    target: Place::Scratch {
                        name: "sc".to_owned(),
                        index: Box::new(lit_int(ScalarType::I64, 0)),
                    },
                    value: lit_int(ScalarType::I64, 1),
                    expected: None,
                    scope: Scope::Device,
                    order: MemoryOrder::Relaxed,
                    result: Some(idx),
                },
                Stmt::Let {
                    var: VarId(20),
                    value: load_at(&idx_expr),
                },
            ],
            else_block: Vec::new(),
        },
    ];
    assert!(
        !guard_then_refresh(atomic_body),
        "Atomic result write must invalidate prior flow guard on idx"
    );

    // Case 2: `Fold { result: idx, .. }` invalidates an earlier guard on `idx`.
    let fold_body = vec![
        Stmt::Var {
            var: idx,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: idx,
            value: Expr::ThreadId(radix_kir::ir::Axis::X),
        },
        Stmt::If {
            cond: lt(idx_expr.clone(), lit_int(ScalarType::I64, 16)),
            then_block: vec![
                Stmt::Fold(Fold {
                    op: FoldOp::Count,
                    ty: ScalarType::I64,
                    domain: Domain {
                        count: Size::Literal(4),
                        index: VarId(21),
                        elem: Box::new(Expr::Const(Constant::Bool(true))),
                    },
                    scope: FoldScope::Serial,
                    order: FoldOrder::Target,
                    result: idx,
                }),
                Stmt::Let {
                    var: VarId(22),
                    value: load_at(&idx_expr),
                },
            ],
            else_block: Vec::new(),
        },
    ];
    assert!(
        !guard_then_refresh(fold_body),
        "Fold result write must invalidate prior flow guard on idx"
    );

    // Case 3: `Scan` scopes/invalidates `domain.index` so an outer guard on the
    // same VarId cannot prove a load inside `domain.elem` or `output.index()`.
    let scan_body = vec![
        Stmt::Let {
            var: idx,
            value: Expr::ThreadId(radix_kir::ir::Axis::X),
        },
        Stmt::If {
            cond: lt(idx_expr.clone(), lit_int(ScalarType::I64, 16)),
            then_block: vec![Stmt::Scan(Scan {
                op: ScanOp::Sum,
                total: ScanTotal::Inclusive,
                domain: Domain {
                    count: Size::Literal(4),
                    index: idx,
                    elem: Box::new(load_at(&idx_expr)),
                },
                order: ScanOrder::Blocked {
                    block: Size::Literal(4),
                    carry_order: SlotOrder::Ascending,
                },
                output: Place::Buffer {
                    param: "b0".to_owned(),
                    index: Box::new(load_at(&idx_expr)),
                },
            })],
            else_block: Vec::new(),
        },
    ];
    assert!(
        !guard_then_refresh(scan_body),
        "Scan domain.index must not inherit an outer flow guard on the same VarId"
    );

    // Case 4: Exiting `then` arm must push `cond == false` *before* invalidating
    // variables assigned on the surviving `else` fallthrough path.
    let overwrite_body = vec![
        Stmt::Var {
            var: idx,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: idx,
            value: Expr::ThreadId(radix_kir::ir::Axis::X),
        },
        Stmt::If {
            cond: ge(idx_expr.clone(), lit_int(ScalarType::I64, 16)),
            then_block: vec![Stmt::Return],
            else_block: vec![
                Stmt::Let {
                    var: other,
                    value: Expr::ScalarOf("n".to_owned()),
                },
                Stmt::Assign {
                    var: idx,
                    value: var(other),
                },
            ],
        },
        Stmt::Let {
            var: VarId(23),
            value: load_at(&idx_expr),
        },
    ];
    assert!(
        !guard_then_refresh(overwrite_body),
        "fallthrough assignment in else_block must invalidate the exiting-arm guard"
    );

    // Case 5: Exiting `then` arm that does NOT overwrite `idx` DOES prove `idx < 16`.
    let clean_exit_body = vec![
        Stmt::Let {
            var: idx,
            value: Expr::ThreadId(radix_kir::ir::Axis::X),
        },
        Stmt::If {
            cond: ge(idx_expr.clone(), lit_int(ScalarType::I64, 16)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::Let {
            var: VarId(24),
            value: load_at(&idx_expr),
        },
    ];
    assert!(
        guard_then_refresh(clean_exit_body),
        "clean non-bounds exiting arm should prove idx < 16 on the fallthrough path"
    );

    // Case 6: BoundsCheckPolicy explicitly toggles FAULT_FATAL_BOUNDS self-proof.
    let bounds_arm_body = vec![
        Stmt::Let {
            var: idx,
            value: Expr::ThreadId(radix_kir::ir::Axis::X),
        },
        Stmt::If {
            cond: ge(idx_expr.clone(), lit_int(ScalarType::I64, 16)),
            then_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_BOUNDS,
                detail: Some(idx_expr.clone()),
            })],
            else_block: Vec::new(),
        },
        Stmt::Let {
            var: VarId(25),
            value: load_at(&idx_expr),
        },
    ];
    let extent = lit_int(ScalarType::I64, 16);
    for (policy, expected_proven) in [
        (BoundsCheckPolicy::ExemptFatalBoundsCheck, false),
        (BoundsCheckPolicy::GuardAllExits, true),
    ] {
        let mut facts = Facts::analyze_without_checks(&bounds_arm_body, &params, Some(&launch));
        let mut saw_load = None;
        flow_walk::walk_block(&mut facts, &bounds_arm_body, policy, &mut |facts, expr| {
            if matches!(expr, Expr::Load { .. }) {
                saw_load = Some(facts.proven_index(&idx_expr, &extent));
            }
        });
        assert_eq!(
            saw_load,
            Some(expected_proven),
            "unexpected proven_index result for {policy:?}"
        );
    }
}

#[test]
fn lane_advisories_report_surviving_bounds_fault_and_unproven_vectorization_until_proven() {
    use super::VectorizeDeclineReason;
    use crate::lane::{LaneAdvisory, LoopFaultKind};

    for tier in [
        radix_kir::KernelTier::Default,
        radix_kir::KernelTier::Relaxed,
    ] {
        let unproven = lower_loop_read_kernel_with_advisories(false, tier);
        assert!(
            unproven
                .advisories
                .contains(&LaneAdvisory::SurvivingLoopFault {
                    kind: LoopFaultKind::Bounds,
                }),
            "expected surviving bounds fault advisory at {tier:?}, got {:?}",
            unproven.advisories
        );
        assert!(
            unproven
                .advisories
                .contains(&LaneAdvisory::DeclinedVectorization {
                    buffer: "b0".to_owned(),
                    reason: VectorizeDeclineReason::UnprovenBounds,
                }),
            "expected unproven-bounds vectorize decline advisory at {tier:?}, got {:?}",
            unproven.advisories
        );

        let proven = lower_loop_read_kernel_with_advisories(true, tier);
        assert!(
            proven.advisories.is_empty(),
            "proven vectorized loop at {tier:?} must emit zero advisories, got {:?}",
            proven.advisories
        );
    }
}

#[test]
fn vectorize_with_advisories_distinguishes_decline_reasons_and_is_silent_when_vectorized() {
    use super::{VectorizeDeclineReason, vectorize_with_advisories};

    let clean = Walk {
        scalar: ScalarType::F32,
        width: 16,
        end: 16,
        form: Form::Unit,
    };
    let (clean_body, clean_facts) = body(&clean);
    let (_, clean_declined) =
        vectorize_with_advisories(clean_body, &clean_facts, &params(&clean), &HashSet::new());
    assert!(
        clean_declined.is_empty(),
        "clean unit-stride walk must emit zero declined advisories, got {clean_declined:?}"
    );

    let cases = [
        (Form::Unproven, VectorizeDeclineReason::UnprovenBounds),
        (Form::Strided, VectorizeDeclineReason::NonUnitStride),
        (Form::Stored, VectorizeDeclineReason::StoredInLoop),
        (Form::Guarded, VectorizeDeclineReason::ExitBeforeLoad),
        (
            Form::CountedHeader,
            VectorizeDeclineReason::HeaderSideEffect,
        ),
    ];
    for (form, expected_reason) in cases {
        let walk = Walk {
            scalar: ScalarType::F32,
            width: 16,
            end: 8,
            form,
        };
        let (walk_body, walk_facts) = body(&walk);
        let (_, declined) =
            vectorize_with_advisories(walk_body, &walk_facts, &params(&walk), &HashSet::new());
        assert_eq!(
            declined.len(),
            1,
            "expected one decline for {expected_reason:?}, got {declined:?}"
        );
        assert_eq!(declined[0].buffer, "src");
        assert_eq!(declined[0].reason, expected_reason);
    }

    // Large loop body exceeding UNROLL_BODY_STATEMENTS reports BodyTooLarge.
    let mut big = Walk {
        scalar: ScalarType::F32,
        width: 16,
        end: 16,
        form: Form::Unit,
    };
    let (mut big_body, big_facts) = body(&big);
    if let Some(Stmt::Loop { body: loop_body }) = big_body.iter_mut().rev().nth(1)
        && let Some(Stmt::If { then_block, .. }) = loop_body.last_mut()
    {
        let insert_at = then_block.len().saturating_sub(3);
        let mut extra = Vec::new();
        for n in 0..(UNROLL_BODY_STATEMENTS + 4) {
            extra.push(Stmt::Let {
                var: VarId(100 + n as u32),
                value: var(16),
            });
        }
        then_block.splice(insert_at..insert_at, extra);
    }
    big.form = Form::Unit;
    let (_, big_declined) =
        vectorize_with_advisories(big_body, &big_facts, &params(&big), &HashSet::new());
    assert_eq!(big_declined.len(), 1);
    assert_eq!(big_declined[0].buffer, "src");
    assert_eq!(big_declined[0].reason, VectorizeDeclineReason::BodyTooLarge);

    // Nested loop reports NestedLoop.
    let (mut nested_body, nested_facts) = body(&big);
    if let Some(Stmt::Loop { body: loop_body }) = nested_body.iter_mut().rev().nth(1)
        && let Some(Stmt::If { then_block, .. }) = loop_body.last_mut()
    {
        let insert_at = then_block.len().saturating_sub(3);
        then_block.insert(
            insert_at,
            Stmt::Loop {
                body: vec![Stmt::Break],
            },
        );
    }
    let (_, nested_declined) =
        vectorize_with_advisories(nested_body, &nested_facts, &params(&big), &HashSet::new());
    assert_eq!(nested_declined.len(), 1);
    assert_eq!(nested_declined[0].buffer, "src");
    assert_eq!(
        nested_declined[0].reason,
        VectorizeDeclineReason::NestedLoop
    );
}

#[test]
fn nested_2d_slice_offset_vectorizes_to_w4_and_matches_oracle() {
    // 2D slice load `src[(row * 16) + (col_base + k)]` requires additive
    // reassociation into `((row * 16) + col_base) + k`.
    let stride = 16i128;
    let col_base = 4i128;
    let end = 10i128;
    let mut facts = ReadFacts::default();
    facts.record("src", &var(16), true);

    let iteration = vec![
        Stmt::Let {
            var: VarId(13),
            value: mul(var(3), i64_lit(stride)),
        },
        Stmt::Assign {
            var: VarId(14),
            value: var(13),
        },
        Stmt::Let {
            var: VarId(12),
            value: add(i64_lit(col_base), var(8)),
        },
        Stmt::Let {
            var: VarId(15),
            value: add(var(14), var(12)),
        },
        Stmt::Assign {
            var: VarId(16),
            value: var(15),
        },
        Stmt::Let {
            var: VarId(17),
            value: Expr::Load {
                from: Place::Buffer {
                    param: "src".into(),
                    index: Box::new(var(16)),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            },
        },
        Stmt::Let {
            var: VarId(18),
            value: add(var(7), var(17)),
        },
        Stmt::Assign {
            var: VarId(7),
            value: var(18),
        },
        Stmt::Let {
            var: VarId(20),
            value: add(var(8), var(10)),
        },
        Stmt::Assign {
            var: VarId(8),
            value: var(20),
        },
    ];
    let mut before = Vec::new();
    for (id, ty) in [
        (3, ScalarType::I64),
        (7, ScalarType::F32),
        (8, ScalarType::I64),
        (9, ScalarType::I64),
        (10, ScalarType::I64),
        (11, ScalarType::Bool),
        (14, ScalarType::I64),
        (16, ScalarType::I64),
    ] {
        before.push(Stmt::Var {
            var: VarId(id),
            ty: Type::Scalar(ty),
        });
    }
    before.extend([
        Stmt::Let {
            var: VarId(0),
            value: convert(expr::thread_x(), ScalarType::I64),
        },
        Stmt::If {
            cond: ge(var(0), i64_lit(ROWS as i128)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::Assign {
            var: VarId(3),
            value: var(0),
        },
        Stmt::Assign {
            var: VarId(7),
            value: Expr::f32(0.0),
        },
        Stmt::Assign {
            var: VarId(8),
            value: i64_lit(0),
        },
        Stmt::Assign {
            var: VarId(9),
            value: i64_lit(end),
        },
        Stmt::Assign {
            var: VarId(10),
            value: i64_lit(1),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(22),
                    value: lt(var(8), var(9)),
                },
                Stmt::Assign {
                    var: VarId(11),
                    value: var(22),
                },
                Stmt::If {
                    cond: var(11),
                    then_block: iteration,
                    else_block: vec![Stmt::Break],
                },
            ],
        },
        Stmt::Store {
            target: Place::Buffer {
                param: "out".into(),
                index: Box::new(var(3)),
            },
            value: var(7),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        },
    ]);

    let params = vec![
        Param::Buffer {
            name: "src".into(),
            elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
            access: Access::Read,
            align: AlignFact::Element,
        },
        Param::Buffer {
            name: "out".into(),
            elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
            access: Access::Write,
            align: AlignFact::Element,
        },
    ];
    let after = vectorize(before.clone(), &facts, &params);
    assert_eq!(
        wide_loads(&after).len(),
        1,
        "2D slice `(row * stride) + (col_base + k)` must vectorize to W4"
    );

    let build = |body: Block| {
        let stage = Kernel {
            signature: params.clone(),
            domain: KernelDomain::Cooperative,
            name: "nested_2d".into(),
            params: params.clone(),
            shared: Vec::new(),
            private: Vec::new(),
            assumptions: Vec::new(),
            body,
        };
        let mut builder = radix_kir::build::ProgramBuilder::new(
            "nested_2d",
            &Target::metal(),
            KernelTier::Default,
        );
        builder.stage(stage, Launch::linear(Size::lit(ROWS as u64), Size::lit(1)));
        builder.build()
    };
    let input: Vec<f32> = (0..(ROWS * stride as usize))
        .map(|i| (i as f32) * 0.25 - 7.5)
        .collect();
    let mut mem_before = Memory::new()
        .with_buffer("src", Buffer::from_f32(&input))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, ROWS));
    let mut mem_after = mem_before.clone();
    radix_kir_oracle::run(&build(before), &mut mem_before).expect("scalar runs");
    radix_kir_oracle::run(&build(after), &mut mem_after).expect("vectorized runs");
    assert_eq!(
        mem_before.buffer("out").unwrap().bytes(),
        mem_after.buffer("out").unwrap().bytes(),
        "vectorized 2D slice output must match scalar bit-for-bit"
    );
}
