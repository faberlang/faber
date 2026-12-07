//! Loop-produced `inf` handles: the lowering releases the operand handles it
//! materializes for one statement (`inf_int`) once that statement has read
//! them, and leaves every handle stored into a local on the root arena.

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
/// read by exactly one arithmetic call and released right after it, while
/// every arithmetic result (stored into `acc`) stays on the root arena.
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
    let results = events
        .iter()
        .filter(|event| matches!(event, Event::Binary(..)))
        .count();
    assert_eq!(results, 4, "the accumulator result escapes into a local");
    assert!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Release(handle) if *handle >= 0x100 && !released.contains(handle)))
            .count()
            == 0,
        "no arithmetic result is ever released"
    );
}

/// The Fibonacci-shaped loop `next ← a + b; a ← b; b ← next` materializes no
/// operand, so it releases nothing: its handles travel through locals whose
/// copies the lowering does not account for, and they stay on the root arena.
#[test]
fn inf_loop_reclaim_lowering_keeps_local_carried_handles_on_the_root_arena() {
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
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Binary(..)))
            .count(),
        4,
        "one Fibonacci step per iteration: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Int(_) | Event::Release(_))),
        "nothing is materialized or released: {events:?}"
    );
}
