//! Stepped cursor walks over effectful producers, run in-process against a stub producer
//! runtime with the `runtime/clif` rendezvous contract: the producer thread parks until the
//! consumer's next, and exactly one side runs at a time. The stub logs each printed value, so
//! the log is the interleaving the program printed.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_types::{Primitive, Type, TypeTable};

use crate::StructMeta;
use crate::lower::ProgramInput;

/// The stub runtime is process-global; tests that drive it take turns.
static SERIAL: Mutex<()> = Mutex::new(());

/// Printed values, in print order, from either thread.
static PRINTED: Mutex<Vec<i64>> = Mutex::new(Vec::new());
/// Producer body return codes, in completion order: 0 for completion, 1 for an error.
static BODY_CODES: Mutex<Vec<i64>> = Mutex::new(Vec::new());
/// Producer starts, nexts, yields and live finishes (a finish of a handle the stub still holds).
static COUNTS: Mutex<Counts> = Mutex::new(Counts::new());
/// Live stub producers by one-based handle.
static PRODUCERS: Mutex<Vec<Option<StubProducer>>> = Mutex::new(Vec::new());

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Counts {
    starts: usize,
    nexts: usize,
    yields: usize,
    live_finishes: usize,
    pushes: usize,
}

impl Counts {
    const fn new() -> Self {
        Self {
            starts: 0,
            nexts: 0,
            yields: 0,
            live_finishes: 0,
            pushes: 0,
        }
    }
}

enum StubOutcome {
    Yield(i64),
    Done,
    Error(i64),
}

struct StubProducer {
    resume: SyncSender<()>,
    outcome: Receiver<StubOutcome>,
}

/// The producer thread's ends: where it parks for a resume and where it delivers.
struct ProducerSide {
    resume: Receiver<()>,
    deliver: SyncSender<StubOutcome>,
}

thread_local! {
    static SIDE: RefCell<Option<ProducerSide>> =
        const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);
// SAFETY: the environment is read only by the producer body, on the producer thread.
unsafe impl Send for SendPtr {}

type Body = unsafe extern "C" fn(*mut c_void) -> i64;

unsafe extern "C" fn boundary(_: *const c_void) {}
unsafe extern "C" fn set_tokens(
    _: *const c_void,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}
/// An exact intermediate prints as its two halves; these tests print only small values.
unsafe extern "C" fn print_wide(_: *const c_void, _: i32, low: i64, _high: i64) {
    PRINTED.lock().unwrap().push(low);
}
unsafe extern "C" fn trap(_: *const c_void, _: *const u8, _: i64) {}
unsafe extern "C" fn print_i64(_: *const c_void, _: i32, value: i64) {
    PRINTED.lock().unwrap().push(value);
}
/// A test list whose prefix is the shared `FaberClifListHeader` layout, so inline
/// element access reads the same bytes a runtime list holds.
#[repr(C)]
struct TestList {
    header: radix_runtime_contract::clif_shapes::FaberClifListHeader,
    backing: Vec<radix_runtime_contract::clif_shapes::FaberClifListCell>,
}

impl TestList {
    fn new_boxed() -> *mut Self {
        let mut list = Box::new(Self {
            header: radix_runtime_contract::clif_shapes::FaberClifListHeader {
                items: std::ptr::null_mut(),
                len: 0,
                capacity: 0,
                wide_storage: std::ptr::null_mut(),
                wide_len: 0,
                wide_capacity: 0,
            },
            backing: Vec::new(),
        });
        list.sync();
        Box::into_raw(list)
    }

    fn sync(&mut self) {
        self.header.items = self.backing.as_mut_ptr();
        self.header.len = self.backing.len();
        self.header.capacity = self.backing.capacity();
    }
}

unsafe extern "C" fn list_new(_: *const c_void) -> *mut c_void {
    TestList::new_boxed().cast()
}
unsafe extern "C" fn list_push(_: *const c_void, list: *mut c_void, tag: i32, bits: i64) {
    // SAFETY: the handle came from `list_new` in this same call.
    let list = unsafe { &mut *list.cast::<TestList>() };
    list.backing
        .push(radix_runtime_contract::clif_shapes::FaberClifListCell { tag, _pad: 0, bits });
    list.sync();
    COUNTS.lock().unwrap().pushes += 1;
}
unsafe extern "C" fn list_get(_: *const c_void, list: *mut c_void, index: i64) -> i64 {
    // SAFETY: the handle came from `list_new` in this same call.
    let list = unsafe { &*list.cast::<TestList>() };
    list.backing[usize::try_from(index).expect("negative list index")].bits
}
unsafe extern "C" fn list_len(_: *const c_void, list: *mut c_void) -> i64 {
    // SAFETY: the handle came from `list_new` in this same call.
    let list = unsafe { &*list.cast::<TestList>() };
    i64::try_from(list.backing.len()).unwrap_or(i64::MAX)
}

unsafe extern "C" fn producer_start(_: *const c_void, body: Option<Body>, env: *mut c_void) -> i64 {
    let Some(body) = body else {
        return 0;
    };
    COUNTS.lock().unwrap().starts += 1;
    let (resume, resumed) = sync_channel::<()>(0);
    let (deliver, outcome) = sync_channel::<StubOutcome>(0);
    let env = SendPtr(env);
    std::thread::spawn(move || {
        let env = env;
        if resumed.recv().is_err() {
            return;
        }
        SIDE.with(|side| {
            *side.borrow_mut() = Some(ProducerSide {
                resume: resumed,
                deliver,
            });
        });
        // SAFETY: the generated trampoline and its environment, as the runtime contract has it.
        let code = unsafe { body(env.0) };
        BODY_CODES.lock().unwrap().push(code);
        let side = SIDE.with(|side| side.borrow_mut().take());
        if let Some(side) = side {
            let result = if code == 0 {
                StubOutcome::Done
            } else {
                StubOutcome::Error(code)
            };
            let _ = side.deliver.send(result);
        }
    });
    let mut table = PRODUCERS.lock().unwrap();
    table.push(Some(StubProducer { resume, outcome }));
    i64::try_from(table.len()).unwrap()
}

fn take(handle: i64) -> Option<(usize, StubProducer)> {
    let index = usize::try_from(handle).ok()?.checked_sub(1)?;
    let mut table = PRODUCERS.lock().unwrap();
    table.get_mut(index)?.take().map(|entry| (index, entry))
}

unsafe extern "C" fn producer_next(_: *const c_void, handle: i64, cell: *mut i64) -> i8 {
    COUNTS.lock().unwrap().nexts += 1;
    let Some((index, entry)) = take(handle) else {
        return 0;
    };
    let outcome = entry
        .resume
        .send(())
        .ok()
        .and_then(|()| entry.outcome.recv().ok());
    match outcome {
        Some(StubOutcome::Yield(bits)) => {
            PRODUCERS.lock().unwrap()[index] = Some(entry);
            // SAFETY: the generated out cell is a writable i64 stack slot.
            unsafe { *cell = bits };
            1
        }
        Some(StubOutcome::Error(bits)) => {
            // SAFETY: the generated out cell is a writable i64 stack slot.
            unsafe { *cell = bits };
            -1
        }
        Some(StubOutcome::Done) | None => 0,
    }
}

unsafe extern "C" fn producer_yield(_: *const c_void, value: i64) -> i8 {
    COUNTS.lock().unwrap().yields += 1;
    SIDE.with(|side| {
        let side = side.borrow();
        let Some(side) = side.as_ref() else {
            return 0;
        };
        if side.deliver.send(StubOutcome::Yield(value)).is_err() || side.resume.recv().is_err() {
            // Abandoned: never run another producer effect.
            loop {
                std::thread::park();
            }
        }
        1
    })
}

unsafe extern "C" fn producer_finish(_: *const c_void, handle: i64) {
    if take(handle).is_some() {
        COUNTS.lock().unwrap().live_finishes += 1;
    }
}

fn span() -> Span {
    Span::default()
}

fn statement(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
}

fn assign(place: MirPlace, id: u32, ty: MirType, kind: MirValueKind) -> MirStatement {
    statement(MirStatementKind::Assign {
        place,
        value: MirValue {
            id: MirValueId(id),
            kind,
            ty,
            span: span(),
        },
    })
}

fn runtime(
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    destination: Option<MirPlace>,
    return_ty: MirType,
) -> MirStatement {
    statement(MirStatementKind::RuntimeCall {
        destination,
        call: MirRuntimeCall {
            intrinsic,
            args,
            return_ty,
        },
    })
}

fn block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span: span() },
        span: span(),
    }
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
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

fn place_local(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn int(value: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(value))
}

fn nota(operand: MirOperand, vacuum: MirType) -> MirStatement {
    runtime(
        MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
        vec![operand],
        None,
        vacuum,
    )
}

/// The producer, `def#1`: `i = 0; dum (limit?) { nota(i + 100); cede i; i += 1 }`. With
/// `bounded` the loop runs while `i < limit` (a parameter); without it the loop never ends.
fn generator(types: &TypeTable, bounded: bool) -> MirFunction {
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    // Locals: 0 = i, 1 = limit. Temps: 0 = i + 100, 1 = cede result, 2 = i < limit.
    let body = vec![
        assign(
            MirPlace::temp(MirTempId(0)),
            1,
            number,
            MirValueKind::Binary {
                op: MirBinOp::Add,
                lhs: place_local(0),
                rhs: int(100),
            },
        ),
        nota(MirOperand::Temp(MirTempId(0)), vacuum),
        runtime(
            MirIntrinsic::Suspend,
            vec![place_local(0)],
            Some(MirPlace::temp(MirTempId(1))),
            number,
        ),
        assign(
            MirPlace::local(MirLocalId(0)),
            2,
            number,
            MirValueKind::Binary {
                op: MirBinOp::Add,
                lhs: place_local(0),
                rhs: int(1),
            },
        ),
    ];
    let blocks = if bounded {
        vec![
            block(
                0,
                vec![assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    number,
                    MirValueKind::Operand(int(0)),
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(
                1,
                vec![assign(
                    MirPlace::temp(MirTempId(2)),
                    3,
                    boolean,
                    MirValueKind::Binary {
                        op: MirBinOp::Lt,
                        lhs: place_local(0),
                        rhs: place_local(1),
                    },
                )],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(2)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(3),
                },
            ),
            block(2, body, MirTerminatorKind::Goto(MirBlockId(1))),
            block(3, Vec::new(), MirTerminatorKind::Return(None)),
        ]
    } else {
        vec![
            block(
                0,
                vec![assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    number,
                    MirValueKind::Operand(int(0)),
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(1, body, MirTerminatorKind::Goto(MirBlockId(1))),
        ]
    };
    MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: None,
        params: if bounded {
            vec![MirParam {
                local: MirLocalId(1),
                name: None,
                ty: number,
                mode: MirParamMode::Owned,
                span: span(),
            }]
        } else {
            Vec::new()
        },
        locals: if bounded {
            vec![local(0, number), local(1, number)]
        } else {
            vec![local(0, number)]
        },
        temps: vec![temp(0, number), temp(1, number), temp(2, boolean)],
        blocks,
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: true,
        shader_stage: None,
        span: span(),
    }
}

/// A plain helper, `def#2`, a producer body can call: it does nothing and returns unit.
fn helper(types: &TypeTable) -> MirFunction {
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(2)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![block(0, Vec::new(), MirTerminatorKind::Return(None))],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    }
}

/// The consumer, the entry: `itera ex producer(args) fixum x { nota(x); si x == stop { rumpe } }`
/// in the MIR stepped-walk shape: `Length` before each `cursor[i]` read.
fn consumer(types: &mut TypeTable, args: Vec<MirOperand>, stop: i64) -> MirFunction {
    consumer_of(types, DefId(1), args, stop)
}

/// [`consumer`] over the generator `callee`.
fn consumer_of(
    types: &mut TypeTable,
    callee: DefId,
    args: Vec<MirOperand>,
    stop: i64,
) -> MirFunction {
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let numerus = types.primitive(Primitive::Int);
    let list = MirType::semantic(types.intern(Type::Array(numerus)));
    // Locals: 0 = index, 1 = x. Temps: 0 = cursor, 1 = length, 2 = index < length, 3 = stop?,
    // 4 = index + 1.
    let cursor = MirPlace::temp(MirTempId(0));
    let element = MirPlace {
        base: MirPlaceBase::Temp(MirTempId(0)),
        projections: vec![MirProjection::Index(place_local(0))],
    };
    let blocks = vec![
        block(
            0,
            vec![
                runtime(
                    MirIntrinsic::CursorStream(MirCursorStream {
                        callee,
                        stepped: true,
                    }),
                    args,
                    Some(cursor.clone()),
                    list,
                ),
                assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    number,
                    MirValueKind::Operand(int(0)),
                ),
            ],
            MirTerminatorKind::Goto(MirBlockId(1)),
        ),
        block(
            1,
            vec![
                runtime(
                    MirIntrinsic::Collection(MirCollectionOp::Length),
                    vec![MirOperand::Place(cursor)],
                    Some(MirPlace::temp(MirTempId(1))),
                    number,
                ),
                assign(
                    MirPlace::temp(MirTempId(2)),
                    1,
                    boolean,
                    MirValueKind::Binary {
                        op: MirBinOp::Lt,
                        lhs: place_local(0),
                        rhs: MirOperand::Temp(MirTempId(1)),
                    },
                ),
            ],
            MirTerminatorKind::Branch {
                condition: MirOperand::Temp(MirTempId(2)),
                then_block: MirBlockId(2),
                else_block: MirBlockId(4),
            },
        ),
        block(
            2,
            vec![
                assign(
                    MirPlace::local(MirLocalId(1)),
                    2,
                    number,
                    MirValueKind::Operand(MirOperand::Place(element)),
                ),
                nota(place_local(1), vacuum),
                assign(
                    MirPlace::temp(MirTempId(3)),
                    3,
                    boolean,
                    MirValueKind::Binary {
                        op: MirBinOp::Eq,
                        lhs: place_local(1),
                        rhs: int(stop),
                    },
                ),
            ],
            MirTerminatorKind::Branch {
                condition: MirOperand::Temp(MirTempId(3)),
                then_block: MirBlockId(4),
                else_block: MirBlockId(3),
            },
        ),
        block(
            3,
            vec![
                assign(
                    MirPlace::temp(MirTempId(4)),
                    4,
                    number,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: place_local(0),
                        rhs: int(1),
                    },
                ),
                assign(
                    MirPlace::local(MirLocalId(0)),
                    5,
                    number,
                    MirValueKind::Operand(MirOperand::Temp(MirTempId(4))),
                ),
            ],
            MirTerminatorKind::Goto(MirBlockId(1)),
        ),
        block(4, Vec::new(), MirTerminatorKind::Return(None)),
    ];
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![local(0, number), local(1, number)],
        temps: vec![
            temp(0, list),
            temp(1, number),
            temp(2, boolean),
            temp(3, boolean),
            temp(4, number),
        ],
        blocks,
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    }
}

/// A filtering producer, `def#2`, whose body walks `def#1` (endless) and cedes only its even
/// values: `itera ex naturals() sit n { si n % 2 == 0 { cede n } }`. Its own walk runs as a
/// consumer inside its producer body.
fn evens(types: &mut TypeTable) -> MirFunction {
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let numerus = types.primitive(Primitive::Int);
    let list = MirType::semantic(types.intern(Type::Array(numerus)));
    // Locals: 0 = index, 1 = n. Temps: 0 = cursor, 1 = length, 2 = index < length,
    // 3 = n % 2, 4 = even?, 5 = cede result, 6 = index + 1.
    let cursor = MirPlace::temp(MirTempId(0));
    let element = MirPlace {
        base: MirPlaceBase::Temp(MirTempId(0)),
        projections: vec![MirProjection::Index(place_local(0))],
    };
    let blocks = vec![
        block(
            0,
            vec![
                runtime(
                    MirIntrinsic::CursorStream(MirCursorStream {
                        callee: DefId(1),
                        stepped: true,
                    }),
                    Vec::new(),
                    Some(cursor.clone()),
                    list,
                ),
                assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    number,
                    MirValueKind::Operand(int(0)),
                ),
            ],
            MirTerminatorKind::Goto(MirBlockId(1)),
        ),
        block(
            1,
            vec![
                runtime(
                    MirIntrinsic::Collection(MirCollectionOp::Length),
                    vec![MirOperand::Place(cursor)],
                    Some(MirPlace::temp(MirTempId(1))),
                    number,
                ),
                assign(
                    MirPlace::temp(MirTempId(2)),
                    1,
                    boolean,
                    MirValueKind::Binary {
                        op: MirBinOp::Lt,
                        lhs: place_local(0),
                        rhs: MirOperand::Temp(MirTempId(1)),
                    },
                ),
            ],
            MirTerminatorKind::Branch {
                condition: MirOperand::Temp(MirTempId(2)),
                then_block: MirBlockId(2),
                else_block: MirBlockId(5),
            },
        ),
        block(
            2,
            vec![
                assign(
                    MirPlace::local(MirLocalId(1)),
                    2,
                    number,
                    MirValueKind::Operand(MirOperand::Place(element)),
                ),
                assign(
                    MirPlace::temp(MirTempId(3)),
                    3,
                    number,
                    MirValueKind::Binary {
                        op: MirBinOp::Mod,
                        lhs: place_local(1),
                        rhs: int(2),
                    },
                ),
                assign(
                    MirPlace::temp(MirTempId(4)),
                    4,
                    boolean,
                    MirValueKind::Binary {
                        op: MirBinOp::Eq,
                        lhs: MirOperand::Temp(MirTempId(3)),
                        rhs: int(0),
                    },
                ),
            ],
            MirTerminatorKind::Branch {
                condition: MirOperand::Temp(MirTempId(4)),
                then_block: MirBlockId(3),
                else_block: MirBlockId(4),
            },
        ),
        block(
            3,
            vec![runtime(
                MirIntrinsic::Suspend,
                vec![place_local(1)],
                Some(MirPlace::temp(MirTempId(5))),
                number,
            )],
            MirTerminatorKind::Goto(MirBlockId(4)),
        ),
        block(
            4,
            vec![
                assign(
                    MirPlace::temp(MirTempId(6)),
                    5,
                    number,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: place_local(0),
                        rhs: int(1),
                    },
                ),
                assign(
                    MirPlace::local(MirLocalId(0)),
                    6,
                    number,
                    MirValueKind::Operand(MirOperand::Temp(MirTempId(6))),
                ),
            ],
            MirTerminatorKind::Goto(MirBlockId(1)),
        ),
        block(5, Vec::new(), MirTerminatorKind::Return(None)),
    ];
    MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(2)),
        name: None,
        params: Vec::new(),
        locals: vec![local(0, number), local(1, number)],
        temps: vec![
            temp(0, list),
            temp(1, number),
            temp(2, boolean),
            temp(3, number),
            temp(4, boolean),
            temp(5, number),
            temp(6, number),
        ],
        blocks,
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: true,
        shader_stage: None,
        span: span(),
    }
}

/// Lower and run a consumer/producer pair against the stub runtime; return what it printed and
/// the producer protocol counts.
fn run(program: &MirProgram, types: &TypeTable) -> (Vec<i64>, Counts) {
    let verdict = crate::capability::classify_with_types(program, types);
    assert!(
        verdict.is_capable(),
        "the stepped walk is admitted: {verdict:?}"
    );
    PRINTED.lock().unwrap().clear();
    BODY_CODES.lock().unwrap().clear();
    *COUNTS.lock().unwrap() = Counts::new();
    PRODUCERS.lock().unwrap().clear();
    let structs = StructMeta::default();
    let interner = Interner::new();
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
    let stubs = [
        (crate::abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::PRINT_I64.name, print_i64 as *const u8),
        (crate::abi::PRINT_WIDE.name, print_wide as *const u8),
        (crate::abi::TRAP.name, trap as *const u8),
        (crate::abi::LIST_NEW.name, list_new as *const u8),
        (crate::abi::LIST_PUSH.name, list_push as *const u8),
        (crate::abi::LIST_GET.name, list_get as *const u8),
        (crate::abi::LIST_LEN.name, list_len as *const u8),
        (crate::abi::PRODUCER_START.name, producer_start as *const u8),
        (crate::abi::PRODUCER_NEXT.name, producer_next as *const u8),
        (crate::abi::PRODUCER_YIELD.name, producer_yield as *const u8),
        (
            crate::abi::PRODUCER_FINISH.name,
            producer_finish as *const u8,
        ),
    ];
    let jit = crate::lower::lower_program_jit(&input, &stubs).expect("stepped walk lowers");
    // SAFETY: every runtime entry is a local stub with the declared ABI.
    assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
    let printed = PRINTED.lock().unwrap().clone();
    let counts = *COUNTS.lock().unwrap();
    (printed, counts)
}

#[test]
fn infinite_producer_interleaves_with_the_walk_and_break_cancels_it() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let entry = consumer(&mut types, Vec::new(), 3);
    let program = MirProgram {
        functions: vec![entry, generator(&types, false)],
    };
    let (printed, counts) = run(&program, &types);
    // Each producer line comes right before the consumer line of the value it ceded: an eager
    // drain would print every producer line first, and never end on this producer.
    assert_eq!(printed, [100, 0, 101, 1, 102, 2, 103, 3]);
    assert_eq!(counts.starts, 1);
    assert_eq!(
        counts.nexts, 4,
        "one resume per walk step, none after the break"
    );
    assert_eq!(
        counts.yields, 4,
        "the producer ran no further than its fourth cede"
    );
    assert_eq!(
        counts.live_finishes, 1,
        "leaving the walk early finishes the producer it abandoned"
    );
    assert_eq!(
        counts.pushes, 0,
        "a producer's cede never reaches a collector"
    );
}

#[test]
fn async_producer_interleaves_exactly_like_a_synchronous_one() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let entry = consumer(&mut types, Vec::new(), 3);
    let mut producer = generator(&types, false);
    producer.is_async = true;
    // The producer body also calls a plain helper before each cede.
    producer.blocks[1].statements.insert(
        2,
        statement(MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(2)),
            args: Vec::new(),
        }),
    );
    let program = MirProgram {
        functions: vec![entry, producer, helper(&types)],
    };
    let gaps: Vec<String> = crate::capability::classify_with_types(&program, &types)
        .gaps()
        .iter()
        .map(|gap| gap.shape().to_owned())
        .collect();
    assert!(gaps.is_empty(), "an async producer admits: {gaps:?}");
    let (printed, counts) = run(&program, &types);
    // The same printed order and protocol counts as the synchronous walk above: an awaited
    // producer is an ordinary effectful producer to the resumable lowering.
    assert_eq!(printed, [100, 0, 101, 1, 102, 2, 103, 3]);
    assert_eq!(counts.starts, 1);
    assert_eq!(
        counts.nexts, 4,
        "one resume per walk step, none after the break"
    );
    assert_eq!(
        counts.yields, 4,
        "the producer ran no further than its fourth cede"
    );
    assert_eq!(
        counts.live_finishes, 1,
        "leaving the walk early finishes the producer it abandoned"
    );
    assert_eq!(
        counts.pushes, 0,
        "a producer's cede never reaches a collector"
    );
}

#[test]
fn bounded_effectful_producer_runs_to_completion_in_step() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let entry = consumer(&mut types, vec![int(3)], -1);
    let program = MirProgram {
        functions: vec![entry, generator(&types, true)],
    };
    let (printed, counts) = run(&program, &types);
    assert_eq!(printed, [100, 0, 101, 1, 102, 2]);
    assert_eq!(counts.starts, 1);
    assert_eq!(
        counts.nexts, 4,
        "three values, then the exhausted resume that ends the walk"
    );
    assert_eq!(counts.yields, 3);
    assert_eq!(
        counts.live_finishes, 0,
        "an exhausted producer is already retired; no finish reaches its handle"
    );
}

#[test]
fn eager_cursor_stream_erases_a_unit_producer_parameter() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let mut entry = consumer(
        &mut types,
        vec![MirOperand::Constant(MirConstant::Unit), int(3)],
        -1,
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut entry.blocks[0].statements[0].kind else {
        panic!("the consumer starts with its cursor stream");
    };
    let MirIntrinsic::CursorStream(stream) = &mut call.intrinsic else {
        panic!("the consumer starts with its cursor stream");
    };
    stream.stepped = false;
    let mut producer = generator(&types, true);
    producer.params.insert(
        0,
        MirParam {
            local: MirLocalId(2),
            name: None,
            ty: unit,
            mode: MirParamMode::Owned,
            span: span(),
        },
    );
    producer.locals.push(local(2, unit));
    let program = MirProgram {
        functions: vec![entry, producer],
    };
    let (printed, _) = run(&program, &types);
    assert_eq!(printed, [100, 101, 102, 0, 1, 2]);
}

#[test]
fn early_exit_before_exhaustion_cancels_a_bounded_producer() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let entry = consumer(&mut types, vec![int(10)], 1);
    let program = MirProgram {
        functions: vec![entry, generator(&types, true)],
    };
    let (printed, counts) = run(&program, &types);
    assert_eq!(printed, [100, 0, 101, 1]);
    assert_eq!(counts.nexts, 2);
    assert_eq!(counts.yields, 2, "no producer effect after the break");
    assert_eq!(counts.live_finishes, 1);
}

#[test]
fn stepped_walk_admission_names_each_refused_shape() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let gaps = |program: &MirProgram, types: &TypeTable| -> Vec<String> {
        crate::capability::classify_with_types(program, types)
            .gaps()
            .iter()
            .map(|gap| gap.shape().to_owned())
            .collect()
    };

    // The cursor temp escaping its walk (here: printed) keeps the shape refusal.
    let mut escaped = consumer(&mut types, Vec::new(), 3);
    escaped.blocks[4].statements.push(nota(
        MirOperand::Place(MirPlace::temp(MirTempId(0))),
        vacuum,
    ));
    let program = MirProgram {
        functions: vec![escaped, generator(&types, false)],
    };
    assert!(
        gaps(&program, &types).contains(&crate::lower::STEPPED_SHAPE_GAP.to_owned()),
        "a cursor read outside its walk stays refused"
    );

    // An unstepped (eager) cursor stream over a failable generator stays refused.
    let mut eager_entry = consumer(&mut types, Vec::new(), 3);
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut eager_entry.blocks[0].statements[0].kind
        && let MirIntrinsic::CursorStream(stream) = &mut call.intrinsic
    {
        stream.stepped = false;
    }
    let mut failable = generator(&types, false);
    failable.error_ty = Some(number);
    let program = MirProgram {
        functions: vec![eager_entry, failable],
    };
    assert!(
        gaps(&program, &types).contains(&"failable generator function".to_owned()),
        "{:?}",
        gaps(&program, &types)
    );
}

/// A failable producer, `def#1`: after two cedes it throws `throw_value`:
/// `dum { nota(i + 100); cede i; i += 1 }`, with `si i == 2 { iace <throw_value> }` first.
fn throwing_generator(types: &TypeTable, throw_value: i64) -> MirFunction {
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let mut failable = generator(types, false);
    failable.error_ty = Some(number);
    failable.temps.push(temp(10, boolean));
    let throw_block = block(
        3,
        Vec::new(),
        MirTerminatorKind::ReturnError(int(throw_value)),
    );
    let old_body = failable.blocks.remove(1);
    let check_block = block(
        1,
        vec![assign(
            MirPlace::temp(MirTempId(10)),
            10,
            boolean,
            MirValueKind::Binary {
                op: MirBinOp::Eq,
                lhs: place_local(0),
                rhs: int(2),
            },
        )],
        MirTerminatorKind::Branch {
            condition: MirOperand::Temp(MirTempId(10)),
            then_block: MirBlockId(3),
            else_block: MirBlockId(4),
        },
    );
    let mut yield_block = old_body;
    yield_block.id = MirBlockId(4);
    yield_block.terminator.kind = MirTerminatorKind::Goto(MirBlockId(1));
    failable.blocks.push(check_block);
    failable.blocks.push(throw_block);
    failable.blocks.push(yield_block);
    failable
}

fn run_failable_looping_producer(
    throw_value: i64,
    propagate: bool,
    unit_arg: bool,
    is_async: bool,
) {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let mut failable = throwing_generator(&types, throw_value);
    failable.is_async = is_async;

    // Consumer: walk the failable generator, settle via TryCall into error_block which prints error.
    let args = if unit_arg {
        failable.params.push(MirParam {
            local: MirLocalId(2),
            name: None,
            ty: vacuum,
            mode: MirParamMode::Owned,
            span: span(),
        });
        failable.locals.push(local(2, vacuum));
        failable.params.push(MirParam {
            local: MirLocalId(3),
            name: None,
            ty: number,
            mode: MirParamMode::Owned,
            span: span(),
        });
        failable.locals.push(local(3, number));
        vec![MirOperand::Constant(MirConstant::Unit), int(123)]
    } else {
        Vec::new()
    };
    let mut entry = consumer(&mut types, args, -1);
    entry.locals.push(local(2, number));
    let error_place = MirPlace::local(MirLocalId(2));
    let ok_block = MirBlockId(5);
    let error_block = MirBlockId(6);
    entry.blocks[4].terminator.kind = MirTerminatorKind::TryCall {
        destination: None,
        callee: MirCallee::Value(MirOperand::Temp(MirTempId(0))),
        args: Vec::new(),
        ok_block,
        error_place: error_place.clone(),
        error_block,
    };
    entry
        .blocks
        .push(block(5, Vec::new(), MirTerminatorKind::Return(None)));
    if propagate {
        entry.id = MirFunctionId(2);
        entry.source = Some(DefId(2));
        entry.error_ty = Some(number);
        entry.blocks.push(block(
            6,
            Vec::new(),
            MirTerminatorKind::ReturnError(MirOperand::Place(error_place)),
        ));
        let mut wrapper = helper(&types);
        wrapper.id = MirFunctionId(0);
        wrapper.source = Some(DefId(0));
        wrapper.locals.push(local(0, number));
        let caught = MirPlace::local(MirLocalId(0));
        wrapper.blocks = vec![
            block(
                0,
                Vec::new(),
                MirTerminatorKind::TryCall {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(2)),
                    args: Vec::new(),
                    ok_block: MirBlockId(1),
                    error_place: caught.clone(),
                    error_block: MirBlockId(2),
                },
            ),
            block(
                1,
                vec![nota(int(-999), vacuum)],
                MirTerminatorKind::Return(None),
            ),
            block(
                2,
                vec![
                    nota(int(777), vacuum),
                    nota(MirOperand::Place(caught), vacuum),
                ],
                MirTerminatorKind::Return(None),
            ),
        ];
        let program = MirProgram {
            functions: vec![wrapper, failable, entry],
        };
        let (printed, counts) = run(&program, &types);
        assert_eq!(printed, [100, 0, 101, 1, 777, throw_value]);
        assert_eq!(counts.nexts, 3);
        return;
    }
    entry.blocks.push(block(
        6,
        vec![
            nota(int(777), vacuum),
            nota(MirOperand::Place(error_place), vacuum),
        ],
        MirTerminatorKind::Return(None),
    ));

    let program = MirProgram {
        functions: vec![entry, failable],
    };
    if is_async {
        let gaps: Vec<String> = crate::capability::classify_with_types(&program, &types)
            .gaps()
            .iter()
            .map(|gap| gap.shape().to_owned())
            .collect();
        assert!(
            gaps.is_empty(),
            "an async failable producer admits: {gaps:?}"
        );
    }
    let (printed, counts) = run(&program, &types);
    assert_eq!(printed, [100, 0, 101, 1, 777, throw_value]);
    assert_eq!(counts.starts, 1);
    assert_eq!(counts.nexts, 3);
    assert_eq!(counts.yields, 2);
    assert_eq!(counts.live_finishes, 0);
}

#[test]
fn failable_looping_producer_yields_in_order_and_settles_thrown_error() {
    run_failable_looping_producer(42, false, false, false);
}

#[test]
fn async_failable_looping_producer_interleaves_and_settles_thrown_error() {
    run_failable_looping_producer(42, false, false, true);
}

#[test]
fn failable_looping_producer_throwing_zero_settles_as_error_not_completion() {
    run_failable_looping_producer(0, false, false, false);
}

#[test]
fn failable_stepped_producer_completes_without_error() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut producer = generator(&types, true);
    producer.error_ty = Some(number);
    let mut entry = consumer(&mut types, vec![int(2)], -1);
    entry.locals.push(local(2, number));
    entry.blocks[4].terminator.kind = MirTerminatorKind::TryCall {
        destination: None,
        callee: MirCallee::Value(MirOperand::Temp(MirTempId(0))),
        args: Vec::new(),
        ok_block: MirBlockId(5),
        error_place: MirPlace::local(MirLocalId(2)),
        error_block: MirBlockId(6),
    };
    entry.blocks.push(block(
        5,
        vec![nota(int(888), vacuum)],
        MirTerminatorKind::Return(None),
    ));
    entry.blocks.push(block(
        6,
        vec![nota(int(777), vacuum)],
        MirTerminatorKind::Return(None),
    ));
    let (printed, counts) = run(
        &MirProgram {
            functions: vec![entry, producer],
        },
        &types,
    );
    assert_eq!(printed, [100, 0, 101, 1, 888]);
    assert_eq!(counts.nexts, 3);
}

#[test]
fn failable_stepped_consumer_propagates_zero_error() {
    run_failable_looping_producer(0, true, false, false);
}

/// A failable consumer that propagates the inner producer's error is itself a producer for a
/// second walk. Its trampoline returns status 1 with payload 0 in its environment, and the outer
/// walk catches that payload.
#[test]
fn failable_stepped_consumer_propagation_returns_status_one_and_payload() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    // Middle, `def#2`: walks the throwing producer (def#1) and rethrows its payload.
    let mut middle = consumer_of(&mut types, DefId(1), Vec::new(), -1);
    middle.id = MirFunctionId(2);
    middle.source = Some(DefId(2));
    middle.error_ty = Some(number);
    middle.is_generator = true;
    middle.locals.push(local(2, number));
    let propagated = MirPlace::local(MirLocalId(2));
    middle.blocks[4].terminator.kind = MirTerminatorKind::TryCall {
        destination: None,
        callee: MirCallee::Value(MirOperand::Temp(MirTempId(0))),
        args: Vec::new(),
        ok_block: MirBlockId(5),
        error_place: propagated.clone(),
        error_block: MirBlockId(6),
    };
    middle
        .blocks
        .push(block(5, Vec::new(), MirTerminatorKind::Return(None)));
    middle.blocks.push(block(
        6,
        Vec::new(),
        MirTerminatorKind::ReturnError(MirOperand::Place(propagated)),
    ));

    // Outer, the entry: walks the middle producer and prints the caught payload.
    let mut outer = consumer_of(&mut types, DefId(2), Vec::new(), -1);
    outer.locals.push(local(2, number));
    let caught = MirPlace::local(MirLocalId(2));
    outer.blocks[4].terminator.kind = MirTerminatorKind::TryCall {
        destination: None,
        callee: MirCallee::Value(MirOperand::Temp(MirTempId(0))),
        args: Vec::new(),
        ok_block: MirBlockId(5),
        error_place: caught.clone(),
        error_block: MirBlockId(6),
    };
    outer.blocks.push(block(
        5,
        vec![nota(int(888), vacuum)],
        MirTerminatorKind::Return(None),
    ));
    outer.blocks.push(block(
        6,
        vec![
            nota(int(777), vacuum),
            nota(MirOperand::Place(caught), vacuum),
        ],
        MirTerminatorKind::Return(None),
    ));

    let program = MirProgram {
        functions: vec![outer, throwing_generator(&types, 0), middle],
    };
    let (printed, counts) = run(&program, &types);
    assert_eq!(printed, [100, 0, 101, 1, 777, 0]);
    assert_eq!(
        *BODY_CODES.lock().unwrap(),
        [1, 1],
        "both failable producer bodies return status 1, the payload rides the environment"
    );
    assert_eq!(
        counts.starts, 2,
        "the middle producer and the throwing producer"
    );
    assert_eq!(
        counts.yields, 2,
        "no producer effect after the error, and the middle producer cedes nothing"
    );
}

#[test]
fn failable_stepped_producer_erases_unit_argument_before_error_word() {
    run_failable_looping_producer(42, false, true, false);
}

#[test]
fn a_producer_body_that_walks_an_endless_producer_filters_lazily() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let entry = consumer_of(&mut types, DefId(2), Vec::new(), 4);
    let filter = evens(&mut types);
    let program = MirProgram {
        functions: vec![entry, generator(&types, false), filter],
    };
    let (printed, counts) = run(&program, &types);
    // The endless producer prints `i + 100` before each of its cedes; the filter passes on only
    // the even values, so the walk sees 0, 2, 4 and stops.
    assert_eq!(printed, [100, 0, 101, 102, 2, 103, 104, 4]);
    assert_eq!(counts.starts, 2, "one start per producer");
    assert_eq!(
        counts.yields,
        5 + 3,
        "five naturals and three evens, then nothing"
    );
    assert_eq!(
        counts.live_finishes, 1,
        "the break finishes the filter it abandoned"
    );
}
