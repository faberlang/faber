//! Loop-produced `inf` handles: the lowering releases the operand handles it
//! materializes for one statement (`inf_int`) once that statement has read
//! them, and a tracked `inf` local (read only by arithmetic and by copies into
//! other tracked locals) releases its old handle once its overwrite's
//! right-hand side is computed, retaining every handle copied into it.

use crate::lower::{ProgramInput, lower_program_jit};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirPlace, MirProgram, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{Primitive, TypeTable};
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, Ordering};

/// One runtime call of the unbounded-integer stubs, in order.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Event {
    Int(usize),
    Binary(usize, usize, i32),
    Release(usize),
    Retain(usize),
}

static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static NEXT_HANDLE: AtomicI64 = AtomicI64::new(1);
/// The stubs log into the shared `EVENTS` and `NEXT_HANDLE`, so one program
/// runs at a time, from clearing the log through collecting it.
static RUN: Mutex<()> = Mutex::new(());

unsafe extern "C" fn install_display_tokens(
    _arena: *const std::ffi::c_void,
    _true: *const std::ffi::c_void,
    _true_len: i64,
    _false: *const std::ffi::c_void,
    _false_len: i64,
    _none: *const std::ffi::c_void,
    _none_len: i64,
    _tuple: *const std::ffi::c_void,
    _tuple_len: i64,
) {
}

unsafe extern "C" fn call_boundary_stub(_arena: *const std::ffi::c_void) {}

unsafe extern "C" fn trap_stub(_arena: *const std::ffi::c_void, _text: *const u8, _len: i64) {}

/// A constant's handle: an opaque address, never pooled and never released.
extern "C" fn inf_digits_stub(_arena: *const std::ffi::c_void, _digits: *const u8) -> *const u8 {
    0x10_usize as *const u8
}

/// A fresh opaque handle per materialized operand.
extern "C" fn inf_int_stub(_arena: *const std::ffi::c_void, _value: i64) -> *const u8 {
    let handle = NEXT_HANDLE.fetch_add(1, Ordering::SeqCst) as usize;
    EVENTS.lock().expect("events").push(Event::Int(handle));
    handle as *const u8
}

extern "C" fn inf_binary_stub(
    _arena: *const std::ffi::c_void,
    left: *const u8,
    right: *const u8,
    op: i32,
) -> *const u8 {
    EVENTS
        .lock()
        .expect("events")
        .push(Event::Binary(left as usize, right as usize, op));
    NEXT_HANDLE.fetch_add(1, Ordering::SeqCst) as *const u8
}

extern "C" fn inf_release_stub(_arena: *const std::ffi::c_void, handle: *const u8) {
    EVENTS
        .lock()
        .expect("events")
        .push(Event::Release(handle as usize));
}

extern "C" fn inf_retain_stub(_arena: *const std::ffi::c_void, handle: *const u8) {
    EVENTS
        .lock()
        .expect("events")
        .push(Event::Retain(handle as usize));
}

fn runtime() -> Vec<(&'static str, *const u8)> {
    [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            (install_display_tokens as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::CALL_ENTER.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::CALL_LEAVE.name,
            (call_boundary_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::INF_DIGITS.name,
            (inf_digits_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::INF_INT.name,
            (inf_int_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::INF_BINARY.name,
            (inf_binary_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::INF_RELEASE.name,
            (inf_release_stub as *const ()).cast::<u8>(),
        ),
        (
            crate::abi::INF_RETAIN.name,
            (inf_retain_stub as *const ()).cast::<u8>(),
        ),
        (crate::abi::TRAP.name, (trap_stub as *const ()).cast::<u8>()),
    ]
    .to_vec()
}

fn span() -> radix_lexer::Span {
    radix_lexer::Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    }
}

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: span(),
    }
}

fn place(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn assign(id: u32, destination: MirPlace, ty: MirType, kind: MirValueKind) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: destination,
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

fn binary(op: MirBinOp, lhs: MirOperand, rhs: MirOperand) -> MirValueKind {
    MirValueKind::Binary { op, lhs, rhs }
}

fn block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span: span() },
        span: span(),
    }
}

/// A loop over four iterations whose body is `body`, with `i ← i + 1` and the
/// head test `i ≺ 4`; the inf locals start at the constant `5`.
fn loop_program(
    types: &TypeTable,
    locals: Vec<MirLocal>,
    extra_temps: Vec<MirTemp>,
    body: Vec<MirStatement>,
) -> MirProgram {
    let counter = locals.last().expect("the counter local").id;
    let count = counter.0;
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let inf_locals = locals.iter().filter(|local| local.ty == locals[0].ty);
    let starts = inf_locals
        .enumerate()
        .map(|(index, local)| {
            assign(
                index as u32,
                MirPlace::local(local.id),
                local.ty,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus("5".to_owned()))),
            )
        })
        .collect::<Vec<_>>();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps: [vec![temp(0, boolean)], extra_temps].concat(),
            blocks: vec![
                block(
                    0,
                    [
                        starts,
                        vec![assign(
                            100,
                            MirPlace::local(counter),
                            int,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                        )],
                    ]
                    .concat(),
                    MirTerminatorKind::Goto(MirBlockId(1)),
                ),
                block(
                    1,
                    vec![assign(
                        101,
                        MirPlace::temp(MirTempId(0)),
                        boolean,
                        binary(
                            MirBinOp::Lt,
                            place(count),
                            MirOperand::Constant(MirConstant::Int(4)),
                        ),
                    )],
                    MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                ),
                block(
                    2,
                    [
                        body,
                        vec![assign(
                            102,
                            MirPlace::local(counter),
                            int,
                            binary(
                                MirBinOp::Add,
                                place(count),
                                MirOperand::Constant(MirConstant::Int(1)),
                            ),
                        )],
                    ]
                    .concat(),
                    MirTerminatorKind::Goto(MirBlockId(1)),
                ),
                block(3, Vec::new(), MirTerminatorKind::Return(None)),
            ],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    }
}

fn run(program: &MirProgram, types: &TypeTable) -> Vec<Event> {
    let _run = RUN.lock().expect("a run at a time");
    let interner = radix_lexer::Interner::new();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program,
        types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    EVENTS.lock().expect("events").clear();
    NEXT_HANDLE.store(0x100, Ordering::SeqCst);
    let jit = lower_program_jit(&input, &runtime()).expect("the loop lowers on the JIT");
    // SAFETY: every stub ignores the arena and treats handles as opaque.
    let status = unsafe { (jit.incipit())(std::ptr::null()) };
    assert_eq!(status, 0, "the entry returns cleanly");
    let events = EVENTS.lock().expect("events").clone();
    EVENTS.lock().expect("events").clear();
    events
}

/// `acc ← acc + 1` over four iterations: each materialized step handle is
/// read by exactly one arithmetic call and released right after it, and the
/// tracked accumulator releases its previous result when overwritten.
#[test]
fn inf_loop_reclaim_lowering_releases_each_materialized_operand_after_its_only_read() {
    let mut types = TypeTable::new();
    let inf =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let program = loop_program(
        &types,
        vec![local(0, inf.clone()), local(1, int)],
        vec![temp(1, inf.clone())],
        vec![
            assign(
                0,
                MirPlace::temp(MirTempId(1)),
                inf.clone(),
                binary(
                    MirBinOp::Add,
                    place(0),
                    MirOperand::Constant(MirConstant::Int(1)),
                ),
            ),
            assign(
                1,
                MirPlace::local(MirLocalId(0)),
                inf.clone(),
                MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
            ),
        ],
    );
    eprintln!(
        "TRACKED {:?}",
        super::inf_tracked_locals(&program.functions[0], &types)
    );
    let events = run(&program, &types);
    let materialized = events
        .iter()
        .filter(|event| matches!(event, Event::Int(_)))
        .collect::<Vec<_>>();
    assert_eq!(materialized.len(), 4, "one step handle per iteration");
    let mut released = Vec::new();
    for (index, event) in events.iter().enumerate() {
        let Event::Binary(_, right, _) = event else {
            continue;
        };
        let Event::Int(handle) = events[index - 1] else {
            panic!("the step is materialized right before the arithmetic: {events:?}");
        };
        assert_eq!(*right, handle, "the arithmetic reads the materialized step");
        assert_eq!(
            events[index + 1],
            Event::Release(handle),
            "the step handle is released right after its only read"
        );
        released.push(handle);
    }
    released.sort_unstable();
    let mut expected = materialized
        .iter()
        .map(|event| {
            let Event::Int(handle) = event else {
                unreachable!()
            };
            *handle
        })
        .collect::<Vec<_>>();
    expected.sort_unstable();
    assert_eq!(
        released, expected,
        "every materialized handle is released once"
    );
    // The accumulator is tracked: each `acc ← step handle` overwrites it, so
    // the old accumulator handle (a root constant, then the previous result
    // handed over by the single-use result temp) is released after the copy's
    // source was computed, and the copy from the result temp needs no retain.
    let accumulator_releases = events
        .iter()
        .filter(|event| matches!(event, Event::Release(handle) if !released.contains(handle)))
        .count();
    assert_eq!(
        accumulator_releases, 5,
        "the initial store and one old accumulator per iteration: {events:?}"
    );
    assert!(!events.iter().any(|event| matches!(event, Event::Retain(_))));
    let results = events
        .iter()
        .filter(|event| matches!(event, Event::Binary(..)))
        .count();
    assert_eq!(results, 4, "one accumulator result per iteration");
    // Each result is released once, by the next iteration's overwrite: the
    // third result stays live in `acc` after the loop.
    let result_releases = events
        .iter()
        .filter(|event| matches!(event, Event::Release(handle) if *handle >= 0x100 && !released.contains(handle)))
        .filter_map(|event| match event {
            Event::Release(handle) => Some(*handle),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        result_releases,
        [257, 259, 261],
        "each dead result is released once"
    );
}

#[test]
fn inf_loop_reclaim_lowering_excludes_inf_params_from_tracked_locals() {
    let mut types = TypeTable::new();
    let inf =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let callee = MirFunction {
        id: MirFunctionId(1),
        name: None,
        params: vec![radix_mir::MirParam {
            local: MirLocalId(0),
            ty: inf.clone(),
            mode: radix_mir::MirParamMode::Owned,
            name: None,
            span: span(),
        }],
        locals: vec![local(0, inf.clone())],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign(
                0,
                MirPlace::local(MirLocalId(0)),
                inf.clone(),
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(2))),
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
        )],
        return_ty: inf.clone(),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        source: None,
        span: span(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        name: None,
        params: vec![],
        locals: vec![local(0, inf.clone())],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::local(MirLocalId(0))),
                    callee: radix_mir::MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Constant(MirConstant::Int(77))],
                },
                span: span(),
            }],
            MirTerminatorKind::Return(None),
        )],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        source: None,
        span: span(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };

    let events = run(&program, &types);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Release(_))),
        "overwriting an inf param must not release the caller's handle: {events:?}"
    );
}

#[test]
fn inf_loop_reclaim_lowering_self_copy_does_not_release_local() {
    let mut types = TypeTable::new();
    let inf =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let entry = MirFunction {
        id: MirFunctionId(0),
        name: None,
        params: vec![],
        locals: vec![local(0, inf.clone())],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![
                assign(
                    0,
                    MirPlace::local(MirLocalId(0)),
                    inf.clone(),
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(5))),
                ),
                assign(
                    1,
                    MirPlace::local(MirLocalId(0)),
                    inf,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                ),
            ],
            MirTerminatorKind::Return(None),
        )],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        source: None,
        span: span(),
    };
    let program = MirProgram {
        functions: vec![entry],
    };

    let events = run(&program, &types);
    assert!(
        !events.contains(&Event::Release(256)),
        "self-copy `a <- a` must not release the local's handle: {events:?}"
    );
}

#[test]
fn inf_loop_reclaim_lowering_binary_value_operand_untracks_function() {
    let mut types = TypeTable::new();
    let inf =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let v = MirValueId(0);
    let entry = MirFunction {
        id: MirFunctionId(0),
        name: None,
        params: vec![],
        locals: vec![
            local(0, inf.clone()),
            local(1, inf.clone()),
            local(2, inf.clone()),
        ],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![
                assign(
                    0,
                    MirPlace::local(MirLocalId(0)),
                    inf.clone(),
                    binary(
                        MirBinOp::Add,
                        MirOperand::Constant(MirConstant::Int(1)),
                        MirOperand::Constant(MirConstant::Int(2)),
                    ),
                ),
                assign(
                    1,
                    MirPlace::local(MirLocalId(1)),
                    inf.clone(),
                    binary(
                        MirBinOp::Add,
                        MirOperand::Value(v),
                        MirOperand::Constant(MirConstant::Int(3)),
                    ),
                ),
                assign(
                    2,
                    MirPlace::local(MirLocalId(0)),
                    inf.clone(),
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(4))),
                ),
                assign(
                    3,
                    MirPlace::local(MirLocalId(2)),
                    inf,
                    binary(
                        MirBinOp::Add,
                        MirOperand::Value(v),
                        MirOperand::Constant(MirConstant::Int(5)),
                    ),
                ),
            ],
            MirTerminatorKind::Return(None),
        )],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        source: None,
        span: span(),
    };
    let program = MirProgram {
        functions: vec![entry],
    };

    let events = run(&program, &types);
    assert!(
        !events.contains(&Event::Release(258)),
        "Binary with MirOperand::Value must keep the function untracked: {events:?}"
    );
}

#[test]
fn inf_loop_reclaim_lowering_pre_loop_temp_retains_on_loop_copy() {
    let mut types = TypeTable::new();
    let inf =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let acc = MirLocalId(0);
    let i = MirLocalId(1);
    let t = MirTempId(0);
    let cond = MirTempId(1);
    let loop_head = MirBlockId(1);
    let loop_body = MirBlockId(2);
    let exit = MirBlockId(3);

    let entry = MirFunction {
        id: MirFunctionId(0),
        name: None,
        params: vec![],
        locals: vec![local(0, inf.clone()), local(1, int.clone())],
        temps: vec![temp(0, inf.clone()), temp(1, bool_ty.clone())],
        blocks: vec![
            block(
                0,
                vec![
                    assign(
                        0,
                        MirPlace::temp(t),
                        inf.clone(),
                        binary(
                            MirBinOp::Add,
                            MirOperand::Constant(MirConstant::Int(1)),
                            MirOperand::Constant(MirConstant::Int(2)),
                        ),
                    ),
                    assign(
                        1,
                        MirPlace::local(acc),
                        inf.clone(),
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    ),
                    assign(
                        2,
                        MirPlace::local(i),
                        int.clone(),
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    ),
                ],
                MirTerminatorKind::Goto(loop_head),
            ),
            block(
                1,
                vec![assign(
                    3,
                    MirPlace::temp(cond),
                    bool_ty,
                    binary(
                        MirBinOp::Lt,
                        MirOperand::Place(MirPlace::local(i)),
                        MirOperand::Constant(MirConstant::Int(2)),
                    ),
                )],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(cond),
                    then_block: loop_body,
                    else_block: exit,
                },
            ),
            block(
                2,
                vec![
                    assign(
                        4,
                        MirPlace::local(acc),
                        inf,
                        MirValueKind::Operand(MirOperand::Temp(t)),
                    ),
                    assign(
                        5,
                        MirPlace::local(i),
                        int,
                        binary(
                            MirBinOp::Add,
                            MirOperand::Place(MirPlace::local(i)),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ),
                    ),
                ],
                MirTerminatorKind::Goto(loop_head),
            ),
            block(3, vec![], MirTerminatorKind::Return(None)),
        ],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        source: None,
        span: span(),
    };
    let program = MirProgram {
        functions: vec![entry],
    };

    let events = run(&program, &types);
    let retains = events
        .iter()
        .filter(|event| matches!(event, Event::Retain(_)))
        .count();
    assert_eq!(
        retains, 2,
        "copying a pre-loop temp inside a loop must retain on each iteration: {events:?}"
    );
}

/// The Fibonacci-shaped loop `next ← a + b; a ← b; b ← next`: each of the
/// three locals is tracked, so every overwrite releases its old handle after
/// the right-hand side is computed, and each copy retains the handle it reads.
/// The runtime's counts keep a handle shared with another local alive.
#[test]
fn inf_loop_reclaim_lowering_fibonacci_loop_releases_overwritten_locals_and_retains_copies() {
    let mut types = TypeTable::new();
    let inf =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let program = loop_program(
        &types,
        vec![
            local(0, inf.clone()),
            local(1, inf.clone()),
            local(2, inf.clone()),
            local(3, int),
        ],
        Vec::new(),
        vec![
            assign(
                0,
                MirPlace::local(MirLocalId(2)),
                inf.clone(),
                binary(MirBinOp::Add, place(0), place(1)),
            ),
            assign(
                1,
                MirPlace::local(MirLocalId(0)),
                inf.clone(),
                MirValueKind::Operand(place(1)),
            ),
            assign(
                2,
                MirPlace::local(MirLocalId(1)),
                inf.clone(),
                MirValueKind::Operand(place(2)),
            ),
        ],
    );
    let events = run(&program, &types);
    // The three initial constant stores release the never-assigned slots first
    // (a null handle, a no-op in the runtime), then six events per iteration.
    assert_eq!(events.len(), 27, "six events per iteration: {events:?}");
    let events = events[3..].to_vec();
    let events = &events[..];
    let mut release_count = 0;
    let mut retain_count = 0;
    for (index, event) in events.iter().enumerate() {
        let within = index % 6;
        match within {
            0 => assert!(matches!(event, Event::Binary(..)), "{events:?}"),
            1 | 2 | 4 => {
                assert!(matches!(event, Event::Release(_)), "{events:?}");
                release_count += 1;
            }
            3 | 5 => {
                assert!(matches!(event, Event::Retain(_)), "{events:?}");
                retain_count += 1;
            }
            _ => panic!("six events per iteration: {events:?}"),
        }
    }
    assert_eq!((release_count, retain_count), (12, 8));
    // The constants all read as the stub's one opaque root handle.
    let root = 0x10_usize;
    // Second iteration: `a`, `b` and `next` hold the first copies and result.
    let second = &events[6..12];
    assert_eq!(
        second,
        &[
            Event::Binary(root, 0x100, 0),
            Event::Release(0x100),
            Event::Release(root),
            Event::Retain(0x100),
            Event::Release(0x100),
            Event::Retain(0x101),
        ],
        "the old handle is released after the right-hand side, the copy source retained"
    );
}

/// A local copied into a temp is not tracked: it keeps every handle on the
/// root-arena path, and nothing is released or retained.
#[test]
fn inf_loop_reclaim_lowering_keeps_untracked_local_reads_on_the_root_arena() {
    let mut types = TypeTable::new();
    let inf =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    // `acc ← acc + 1` then a copy of `acc` into a temp: a copy the lowering
    // does not retain defeats tracking for the whole function.
    let program = loop_program(
        &types,
        vec![local(0, inf.clone()), local(1, int)],
        vec![temp(1, inf.clone())],
        vec![
            assign(
                0,
                MirPlace::local(MirLocalId(0)),
                inf.clone(),
                binary(
                    MirBinOp::Add,
                    place(0),
                    MirOperand::Constant(MirConstant::Int(1)),
                ),
            ),
            assign(
                1,
                MirPlace::temp(MirTempId(1)),
                inf.clone(),
                MirValueKind::Operand(place(0)),
            ),
        ],
    );
    let events = run(&program, &types);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Binary(..)))
            .count(),
        4,
        "one step per iteration: {events:?}"
    );
    let materialized = events
        .iter()
        .filter_map(|event| match event {
            Event::Int(handle) => Some(*handle),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(materialized.len(), 4, "only the step is materialized");
    assert!(
        events.iter().all(|event| match event {
            Event::Release(handle) => materialized.contains(handle),
            Event::Retain(_) => false,
            _ => true,
        }),
        "an untracked local releases and retains nothing beyond its step operands: {events:?}"
    );
}
