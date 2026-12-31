//! Stepped cursor walks over effectful producers, run in-process against a stub producer
//! runtime with the `runtime/clif` rendezvous contract: the producer thread parks until the
//! consumer's next, and exactly one side runs at a time. The stub logs each printed value, so
//! the log is the interleaving the program printed.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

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
static STACKLESS: Mutex<Vec<Option<StacklessProducer>>> = Mutex::new(Vec::new());
static STACKLESS_STARTS: AtomicUsize = AtomicUsize::new(0);
type Resume = unsafe extern "C" fn(*mut u8, *mut i64, i8) -> i8;
struct StacklessProducer {
    resume: Resume,
    env: usize,
    suspended: bool,
}

unsafe extern "C" fn producer_start_stackless(
    _: *const c_void,
    resume: Option<Resume>,
    env: *mut u8,
) -> i64 {
    let Some(resume) = resume else {
        return 0;
    };
    COUNTS.lock().unwrap().starts += 1;
    STACKLESS_STARTS.fetch_add(1, Ordering::SeqCst);
    let mut table = STACKLESS.lock().unwrap();
    table.push(Some(StacklessProducer {
        resume,
        env: env as usize,
        suspended: false,
    }));
    -(table.len() as i64)
}

fn take_stackless(handle: i64) -> Option<(usize, StacklessProducer)> {
    let index = usize::try_from(handle.checked_neg()?)
        .ok()?
        .checked_sub(1)?;
    STACKLESS
        .lock()
        .unwrap()
        .get_mut(index)?
        .take()
        .map(|entry| (index, entry))
}
/// Live producer OS threads currently running inside the stub runtime.
static ACTIVE_THREADS: AtomicUsize = AtomicUsize::new(0);
/// Peak concurrent producer OS threads observed during the current run.
static PEAK_THREADS: AtomicUsize = AtomicUsize::new(0);
/// Balanced call-frame depth across `CALL_ENTER` and `CALL_LEAVE`.
static CALL_DEPTH: AtomicIsize = AtomicIsize::new(0);
static STEP_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static STATIC_ROUTES: Mutex<Vec<(String, usize)>> = Mutex::new(Vec::new());

unsafe extern "C" fn register_static_route(
    _: *const c_void,
    route: *const u8,
    len: i64,
    handler: *const c_void,
) {
    if route.is_null() || handler.is_null() || len <= 0 {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(route, len as usize) };
    if let Ok(route) = std::str::from_utf8(bytes) {
        let mut routes = STATIC_ROUTES.lock().unwrap();
        routes.retain(|(name, _)| name != route);
        routes.push((route.to_owned(), handler as usize));
    }
}

unsafe extern "C" fn union_has_tag(_: *const c_void, handle: *const StubPresent, tag: i32) -> i8 {
    i8::from(unsafe { handle.as_ref() }.is_some_and(|present| present.tag == tag))
}

unsafe extern "C" fn step_entry(_arena: *const c_void, id: i64) {
    if id == 1 {
        STEP_ENTRIES.fetch_add(1, Ordering::SeqCst);
    }
}
unsafe extern "C" fn device_finish(_arena: *const c_void) {}
/// Stub conversation table mapping one-based handle -> live producer handle (if any).
static CONVERSATIONS: Mutex<Vec<Option<StubConversation>>> = Mutex::new(Vec::new());

struct StubConversation {
    producer: Option<i64>,
    env_copy: Vec<u128>,
    closed: bool,
}

#[repr(C)]
struct StubPresent {
    tag: i32,
    bits: i64,
}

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
    join: Option<JoinHandle<()>>,
}

struct ActiveThreadGuard;

impl Drop for ActiveThreadGuard {
    fn drop(&mut self) {
        ACTIVE_THREADS.fetch_sub(1, Ordering::AcqRel);
    }
}

fn close_stub(entry: StubProducer) {
    let StubProducer {
        resume,
        outcome,
        join,
    } = entry;
    drop((resume, outcome));
    if let Some(join) = join {
        join.join().expect("stub producer thread exited cleanly");
    }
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

unsafe extern "C" fn call_enter(_: *const c_void) {
    CALL_DEPTH.fetch_add(1, Ordering::AcqRel);
}
unsafe extern "C" fn call_leave(_: *const c_void) {
    CALL_DEPTH.fetch_sub(1, Ordering::AcqRel);
}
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
unsafe extern "C" fn console_open(_: *const c_void, ptr: *const u8, len: i64) -> i64 {
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr, len as usize) },
        b"consolum:dic"
    );
    1
}
unsafe extern "C" fn console_send(_: *const c_void, handle: i64, tag: i32, bits: i64) -> i8 {
    assert_eq!(handle, 1);
    assert_eq!(i64::from(tag), crate::abi::TAG_TEXT);
    let text = unsafe { read_text(bits as *const u8) };
    PRINTED.lock().unwrap().push(text.parse().unwrap());
    1
}
unsafe extern "C" fn text_i64(_: *const c_void, value: i64) -> *const u8 {
    alloc_text(value.to_string().as_bytes())
}
unsafe extern "C" fn text_wide(_: *const c_void, lo: i64, hi: i64) -> *const u8 {
    alloc_text(
        ((i128::from(hi) << 64) | i128::from(lo.cast_unsigned()))
            .to_string()
            .as_bytes(),
    )
}
unsafe extern "C" fn trap(_: *const c_void, _: *const u8, _: i64) {}
unsafe extern "C" fn trap_text(_: *const c_void, _: *const u8) {}
unsafe fn read_text(ptr: *const u8) -> String {
    let len = unsafe { ptr.cast::<usize>().read_unaligned() };
    String::from_utf8(unsafe { std::slice::from_raw_parts(ptr.add(8), len) }.to_vec()).unwrap()
}
fn alloc_text(bytes: &[u8]) -> *const u8 {
    let mut data = bytes.len().to_ne_bytes().to_vec();
    data.extend_from_slice(bytes);
    data.leak().as_ptr()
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
    let active = ACTIVE_THREADS.fetch_add(1, Ordering::AcqRel) + 1;
    PEAK_THREADS.fetch_max(active, Ordering::AcqRel);
    let join = std::thread::spawn(move || {
        let _guard = ActiveThreadGuard;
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
    table.push(Some(StubProducer {
        resume,
        outcome,
        join: Some(join),
    }));
    i64::try_from(table.len()).unwrap()
}

fn take(handle: i64) -> Option<(usize, StubProducer)> {
    let index = usize::try_from(handle).ok()?.checked_sub(1)?;
    let mut table = PRODUCERS.lock().unwrap();
    table.get_mut(index)?.take().map(|entry| (index, entry))
}

unsafe extern "C" fn producer_next(_: *const c_void, handle: i64, cell: *mut i64) -> i8 {
    COUNTS.lock().unwrap().nexts += 1;
    if handle < 0 {
        let Some((index, mut entry)) = take_stackless(handle) else {
            return 0;
        };
        let status = unsafe { (entry.resume)(entry.env as *mut u8, cell, 0) };
        if status == 1 {
            COUNTS.lock().unwrap().yields += 1;
            entry.suspended = true;
            STACKLESS.lock().unwrap()[index] = Some(entry);
        } else {
            assert!(status == 0 || status == -1);
            BODY_CODES.lock().unwrap().push(i64::from(status == -1));
        }
        return status;
    }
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
            close_stub(entry);
            // SAFETY: the generated out cell is a writable i64 stack slot.
            unsafe { *cell = bits };
            -1
        }
        Some(StubOutcome::Done) | None => {
            close_stub(entry);
            0
        }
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
            // Abandoned: report cancellation across the C-ABI boundary so the body exits cleanly.
            return -1;
        }
        1
    })
}

unsafe extern "C" fn producer_finish(_: *const c_void, handle: i64) {
    if handle < 0 {
        if let Some((_, entry)) = take_stackless(handle) {
            COUNTS.lock().unwrap().live_finishes += 1;
            if entry.suspended {
                let mut out = 0;
                let status = unsafe { (entry.resume)(entry.env as *mut u8, &mut out, 1) };
                assert_eq!(status, 0);
                BODY_CODES.lock().unwrap().push(0);
            }
        }
        return;
    }
    if let Some((_, entry)) = take(handle) {
        COUNTS.lock().unwrap().live_finishes += 1;
        close_stub(entry);
    }
}

unsafe extern "C" fn sermo_set_handler_stackless(
    arena: *const c_void,
    handle: i64,
    resume: Option<Resume>,
    env: *const u128,
    size: i64,
    _: i64,
    _: i32,
) -> i64 {
    let words = usize::try_from(size).unwrap().div_ceil(16);
    let mut copied = unsafe { std::slice::from_raw_parts(env, words) }.to_vec();
    let producer = unsafe { producer_start_stackless(arena, resume, copied.as_mut_ptr().cast()) };
    if producer == 0 {
        return 0;
    }
    let index = usize::try_from(handle).unwrap() - 1;
    let old = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let slot = table[index].as_mut().unwrap();
        let old = slot.producer.take();
        (old, std::mem::replace(&mut slot.env_copy, copied))
    };
    if let Some(id) = old.0 {
        unsafe { producer_finish(arena, id) };
    }
    CONVERSATIONS.lock().unwrap()[index]
        .as_mut()
        .unwrap()
        .producer = Some(producer);
    1
}

unsafe extern "C" fn sermo_open_handler(_: *const c_void, _: *const u8, _: i64) -> i64 {
    let mut table = CONVERSATIONS.lock().unwrap();
    table.push(Some(StubConversation {
        producer: None,
        env_copy: Vec::new(),
        closed: false,
    }));
    i64::try_from(table.len()).unwrap()
}

unsafe extern "C" fn sermo_set_handler_producer(
    arena: *const c_void,
    handle: i64,
    body: Option<Body>,
    env: *const u128,
    size: i64,
    _error_offset: i64,
    _reply_tag: i32,
) -> i64 {
    let words = usize::try_from(size).unwrap() / 16;
    // SAFETY: caller supplies `words` initialized 16-byte environment words.
    let mut copied = unsafe { std::slice::from_raw_parts(env, words) }.to_vec();
    let env_ptr = copied.as_mut_ptr().cast::<c_void>();
    let producer = unsafe { producer_start(arena, body, env_ptr) };
    if producer == 0 {
        return 0;
    }
    let index = usize::try_from(handle).unwrap() - 1;
    let old = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let slot = table[index].as_mut().unwrap();
        slot.env_copy = copied;
        slot.producer.replace(producer)
    };
    if let Some(old) = old {
        unsafe { producer_finish(arena, old) };
    }
    1
}

unsafe extern "C" fn sermo_receive(arena: *const c_void, handle: i64) -> *mut StubPresent {
    let index = usize::try_from(handle).unwrap() - 1;
    let producer = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let Some(slot) = table.get_mut(index).and_then(Option::as_mut) else {
            return std::ptr::null_mut();
        };
        if slot.closed {
            return std::ptr::null_mut();
        }
        slot.producer.take()
    };
    let Some(id) = producer else {
        return std::ptr::null_mut();
    };
    let mut value = 0_i64;
    let status = unsafe { producer_next(arena, id, &raw mut value) };
    let finish_id = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let slot = table[index].as_mut().unwrap();
        if status == 1 && !slot.closed {
            slot.producer = Some(id);
            None
        } else {
            (status == 1).then_some(id)
        }
    };
    if let Some(id) = finish_id {
        unsafe { producer_finish(arena, id) };
        return std::ptr::null_mut();
    }
    if status == 1 {
        Box::into_raw(Box::new(StubPresent {
            tag: i32::try_from(crate::abi::TAG_INT).unwrap(),
            bits: value,
        }))
    } else {
        std::ptr::null_mut()
    }
}

unsafe extern "C" fn sermo_close(arena: *const c_void, handle: i64) -> i8 {
    let index = usize::try_from(handle).unwrap() - 1;
    let producer = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let Some(slot) = table.get_mut(index).and_then(Option::as_mut) else {
            return 0;
        };
        if slot.closed {
            return 0;
        }
        slot.closed = true;
        slot.producer.take()
    };
    if let Some(id) = producer {
        unsafe { producer_finish(arena, id) };
    }
    1
}

unsafe extern "C" fn record_new(_: *const c_void, _: *const c_void, _: i32) -> *mut c_void {
    Box::into_raw(Box::new(0_i64)).cast()
}

unsafe extern "C" fn record_set(
    _: *const c_void,
    record: *mut c_void,
    _: *const u8,
    _: i64,
    _: i32,
    bits: i64,
) {
    // SAFETY: allocated by `record_new`.
    unsafe { *record.cast::<i64>() = bits };
}

unsafe extern "C" fn record_get(
    _: *const c_void,
    record: *mut c_void,
    _: *const u8,
    _: i64,
) -> i64 {
    // SAFETY: allocated by `record_new`.
    unsafe { *record.cast::<i64>() }
}

unsafe extern "C" fn opt_bits(_: *const c_void, opt: *mut StubPresent) -> i64 {
    // SAFETY: allocated by `sermo_receive` or `opt_some`.
    unsafe { (*opt).bits }
}

unsafe extern "C" fn opt_some(_: *const c_void, tag: i32, bits: i64) -> *mut StubPresent {
    Box::into_raw(Box::new(StubPresent { tag, bits }))
}

// This fixture exercises signed 128-bit slots, whose runtime layout is a header and two limbs.
#[repr(C)]
#[derive(Clone, Copy)]
struct TestWide {
    bits: u16,
    signed: u8,
    is_bits: u8,
    count: u32,
    lo: u64,
    hi: u64,
}
static WIDE_STATUS: AtomicIsize = AtomicIsize::new(0);
static WIDE_HIGH: AtomicIsize = AtomicIsize::new(0);

unsafe extern "C" fn wide_from_i64(
    _: *const c_void,
    out: *mut TestWide,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    assert_eq!((bits, signed, is_bits), (128, 1, 0));
    unsafe {
        out.write(TestWide {
            bits: 128,
            signed: 1,
            is_bits: 0,
            count: 2,
            lo: value as u64,
            hi: if value < 0 { u64::MAX } else { 0 },
        })
    };
}
unsafe extern "C" fn wide_copy(
    _: *const c_void,
    out: *mut TestWide,
    value: *const TestWide,
    bits: i32,
) {
    assert_eq!(bits, 128);
    unsafe { out.write(value.read()) };
}
unsafe extern "C" fn wide_add(
    _: *const c_void,
    out: *mut TestWide,
    op: i32,
    lhs: *const TestWide,
    rhs: *const TestWide,
    bits: i32,
    signed: i32,
) {
    assert_eq!((op, bits, signed), (0, 128, 1));
    let left = unsafe { lhs.read() };
    let right = unsafe { rhs.read() };
    for value in [left, right] {
        assert_eq!(
            (value.bits, value.signed, value.is_bits, value.count),
            (128, 1, 0, 2)
        );
    }
    let left = ((left.hi as i128) << 64) | i128::from(left.lo);
    let right = ((right.hi as i128) << 64) | i128::from(right.lo);
    let result = left
        .checked_add(right)
        .expect("fixture wide addition overflow");
    unsafe {
        out.write(TestWide {
            bits: 128,
            signed: 1,
            is_bits: 0,
            count: 2,
            lo: result as u64,
            hi: (result >> 64) as u64,
        })
    };
}
unsafe extern "C" fn wide_narrow(
    _: *const c_void,
    value: *const TestWide,
    lo_lo: i64,
    lo_hi: i64,
    hi_lo: i64,
    hi_hi: i64,
    policy: i32,
    _: *const u8,
    _: i64,
) -> i64 {
    let wide = unsafe { value.read() };
    assert_eq!(
        (wide.bits, wide.signed, wide.is_bits, wide.count),
        (128, 1, 0, 2)
    );
    let value = ((wide.hi as i128) << 64) | i128::from(wide.lo);
    let lo = ((lo_hi as i128) << 64) | i128::from(lo_lo as u64);
    let hi = ((hi_hi as i128) << 64) | i128::from(hi_lo as u64);
    assert!(
        value >= lo && value <= hi,
        "fixture wide conversion overflow (policy {policy})"
    );
    WIDE_STATUS.store(0, Ordering::SeqCst);
    WIDE_HIGH.store((value >> 64) as isize, Ordering::SeqCst);
    value as i64
}
unsafe extern "C" fn wide_status(_: *const c_void) -> i32 {
    WIDE_STATUS.load(Ordering::SeqCst) as i32
}
unsafe extern "C" fn wide_high(_: *const c_void) -> i64 {
    WIDE_HIGH.load(Ordering::SeqCst) as i64
}

unsafe extern "C" fn dyn_box(arena: *const c_void, tag: i32, bits: i64) -> *mut StubPresent {
    assert!(matches!(
        i64::from(tag),
        crate::abi::TAG_INT | crate::abi::TAG_FLOAT | crate::abi::TAG_BOOL | crate::abi::TAG_TEXT
    ));
    unsafe { opt_some(arena, tag, bits) }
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

use radix_mir_clif_abi::test_support as console_fixture_test;
use radix_mir_clif_abi::test_support::line as nota;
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

/// Lower and run a consumer/producer pair against the stub runtime; return what it printed and
/// the producer protocol counts.
fn run(program: &MirProgram, types: &TypeTable) -> (Vec<i64>, Counts) {
    run_with_meta(program, types, &StructMeta::default(), &Interner::new())
}

fn run_with_meta(
    program: &MirProgram,
    types: &TypeTable,
    structs: &StructMeta,
    interner: &Interner,
) -> (Vec<i64>, Counts) {
    run_with_meta_and_counter(program, types, structs, interner, false)
}

fn run_with_meta_and_counter(
    program: &MirProgram,
    types: &TypeTable,
    structs: &StructMeta,
    interner: &Interner,
    count: bool,
) -> (Vec<i64>, Counts) {
    let (program, types, interner) = console_fixture_test::finish(program, types, interner, false);
    let (program, types, interner) = (&program, &types, &interner);
    let verdict = crate::capability::classify_with_types(program, types);
    assert!(
        verdict.is_capable(),
        "the stepped walk is admitted: {verdict:?}"
    );
    PRINTED.lock().unwrap().clear();
    BODY_CODES.lock().unwrap().clear();
    *COUNTS.lock().unwrap() = Counts::new();
    PRODUCERS.lock().unwrap().clear();
    STACKLESS.lock().unwrap().clear();
    STACKLESS_STARTS.store(0, Ordering::SeqCst);
    CONVERSATIONS.lock().unwrap().clear();
    STATIC_ROUTES.lock().unwrap().clear();
    ACTIVE_THREADS.store(0, Ordering::SeqCst);
    PEAK_THREADS.store(0, Ordering::SeqCst);
    CALL_DEPTH.store(0, Ordering::SeqCst);
    let route = crate::capability::DeviceRoute {
        counted_functions: [MirFunctionId(1)].into_iter().collect(),
        ..Default::default()
    };
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: count.then_some(&route),
    };
    let stubs = [
        (crate::abi::device::STEP_ENTRY.name, step_entry as *const u8),
        (
            crate::abi::device::DEVICE_FINISH.name,
            device_finish as *const u8,
        ),
        (
            crate::abi::device::DEVICE_FLUSH.name,
            device_finish as *const u8,
        ),
        (crate::abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (crate::abi::CALL_ENTER.name, call_enter as *const u8),
        (crate::abi::CALL_LEAVE.name, call_leave as *const u8),
        (crate::abi::SERMO_OPEN.name, console_open as *const u8),
        (crate::abi::SERMO_SEND.name, console_send as *const u8),
        (crate::abi::TEXT_FROM_I64.name, text_i64 as *const u8),
        (crate::abi::TEXT_FROM_WIDE.name, text_wide as *const u8),
        (crate::abi::TRAP.name, trap as *const u8),
        (crate::abi::TRAP_TEXT.name, trap_text as *const u8),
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
        (
            crate::abi::SERMO_OPEN_HANDLER.name,
            sermo_open_handler as *const u8,
        ),
        (
            crate::abi::SERMO_SET_HANDLER_PRODUCER.name,
            sermo_set_handler_producer as *const u8,
        ),
        (crate::abi::SERMO_RECEIVE.name, sermo_receive as *const u8),
        (crate::abi::SERMO_CLOSE.name, sermo_close as *const u8),
        (crate::abi::RECORD_NEW.name, record_new as *const u8),
        (crate::abi::RECORD_SET.name, record_set as *const u8),
        (crate::abi::RECORD_GET.name, record_get as *const u8),
        (crate::abi::OPT_BITS.name, opt_bits as *const u8),
        (crate::abi::OPT_SOME.name, opt_some as *const u8),
        (crate::abi::DYN_BOX.name, dyn_box as *const u8),
        (
            crate::abi::WIDE_LIMBS_FROM_I64.name,
            wide_from_i64 as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_COPY.name, wide_copy as *const u8),
        (crate::abi::WIDE_LIMBS_BINOP.name, wide_add as *const u8),
        (
            crate::abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            wide_narrow as *const u8,
        ),
        (crate::abi::PARSE_STATUS.name, wide_status as *const u8),
        (crate::abi::WIDE_HI.name, wide_high as *const u8),
        (
            crate::abi::PRODUCER_START_STACKLESS.name,
            producer_start_stackless as *const u8,
        ),
        (
            crate::abi::SERMO_SET_HANDLER_STACKLESS.name,
            sermo_set_handler_stackless as *const u8,
        ),
        (crate::abi::UNION_HAS_TAG.name, union_has_tag as *const u8),
        (
            crate::abi::SERMO_REGISTER_STATIC_ROUTE.name,
            register_static_route as *const u8,
        ),
    ];
    let jit = crate::lower::lower_program_jit(&input, &stubs).expect("stepped walk lowers");
    // SAFETY: every runtime entry is a local stub with the declared ABI.
    assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
    assert_eq!(
        ACTIVE_THREADS.load(Ordering::Acquire),
        0,
        "every producer OS thread must terminate and be joined before incipit returns"
    );
    assert_eq!(
        CALL_DEPTH.load(Ordering::Acquire),
        0,
        "every entered function frame (including cancelled generators) must leave cleanly"
    );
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
    run_failable_looping_producer_mode(throw_value, propagate, unit_arg, is_async, false);
}

fn run_failable_looping_producer_mode(
    throw_value: i64,
    propagate: bool,
    unit_arg: bool,
    is_async: bool,
    stackless: bool,
) {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let mut failable = throwing_generator(&types, throw_value);
    failable.is_async = is_async;
    if stackless {
        failable
            .blocks
            .iter_mut()
            .find(|block| block.id == MirBlockId(4))
            .unwrap()
            .statements
            .remove(1);
    }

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
    if stackless {
        assert_eq!(printed, [0, 1, 777, throw_value]);
        assert_eq!(STACKLESS_STARTS.load(Ordering::Acquire), 1);
        assert_eq!(PEAK_THREADS.load(Ordering::Acquire), 0);
    } else {
        assert_eq!(printed, [100, 0, 101, 1, 777, throw_value]);
    }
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
fn failable_stackless_producer_preserves_zero_error_payload() {
    run_failable_looping_producer_mode(0, false, false, false, true);
}

#[test]
fn failable_stackless_producer_preserves_nonzero_error_payload() {
    run_failable_looping_producer_mode(42, false, false, false, true);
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
        counts.live_finishes, 2,
        "cancelling the filter leaves its frame cleanly, finishing the inner endless producer too"
    );
    assert_eq!(
        *BODY_CODES.lock().unwrap(),
        [0, 0],
        "both inner and outer cancelled producers exit cleanly without errors"
    );
}

/// Abandon 1,024 stepped lazy synchronous generators in a loop: each iteration pulls one value
/// and breaks early while the producer is parked at `yield`. Every producer thread and function
/// frame must be reclaimed before the next iteration (peak <= 1 live thread, balanced call depth).
#[test]
fn abandoning_over_one_thousand_stepped_generators_reclaims_threads_and_frames() {
    check_abandoned_generators(false);
}

#[test]
fn abandoning_over_one_thousand_stackless_generators_reclaims_frames_without_threads() {
    check_abandoned_generators(true);
}

#[test]
fn stepped_stackless_callback_ir() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let entry = consumer_of(&mut types, DefId(1), Vec::new(), 1);
    let mut producer = generator(&types, false);
    producer.blocks[1].statements.remove(1);
    producer.blocks[1].statements.insert(
        1,
        statement(MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(2)),
            args: Vec::new(),
        }),
    );
    let mut effect = helper(&types);
    effect.blocks[0].statements.push(nota(
        int(100),
        MirType::semantic(types.primitive(Primitive::Void)),
    ));
    let program = MirProgram {
        functions: vec![entry, producer, effect],
    };
    let ((printed, _), ir) = crate::lower::lower_test::with_captured_ir(|| run(&program, &types));
    assert_eq!(STACKLESS_STARTS.load(Ordering::Acquire), 1);
    assert_eq!(PEAK_THREADS.load(Ordering::Acquire), 0);
    assert_eq!(printed, [100, 0, 100, 1]);
    let callbacks: Vec<_> = ir
        .iter()
        .filter(|function| {
            function
                .lines()
                .next()
                .is_some_and(|header| header.contains("(i64, i64, i8) -> i8"))
        })
        .collect();
    assert_eq!(callbacks.len(), 1, "expected one resume callback");
    let callback = callbacks[0];
    assert!(
        callback.contains("load.i32"),
        "resume dispatch loads the program counter"
    );
    assert!(
        callback.contains("icmp") && callback.contains("brif"),
        "resume dispatch branches on the program counter"
    );
    assert!(
        callback
            .lines()
            .any(|line| line.trim_start().starts_with("store")),
        "yield saves the frame"
    );
    assert!(
        callback.contains("iconst.i8 1")
            && callback
                .lines()
                .any(|line| line.trim_start().starts_with("return ")),
        "yield returns the yielded status"
    );
}

#[test]
fn stepped_stackless_wide_temporary_dead_before_yield() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let wide = MirType::semantic(
        types.sized_numeric(Primitive::Int, radix_types::NumericWidth::SignedBits(128)),
    );
    let entry = consumer_of(&mut types, DefId(1), Vec::new(), 2);
    let mut producer = generator(&types, false);
    producer.temps.push(temp(3, wide));
    let body = &mut producer.blocks[1].statements;
    body.remove(1);
    body.insert(
        1,
        assign(
            MirPlace::temp(MirTempId(3)),
            20,
            wide,
            MirValueKind::Binary {
                op: MirBinOp::Add,
                lhs: place_local(0),
                rhs: int(1),
            },
        ),
    );
    body.insert(
        2,
        assign(
            MirPlace::local(MirLocalId(0)),
            21,
            number,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(3))),
        ),
    );
    body.pop();
    let program = MirProgram {
        functions: vec![entry, producer],
    };
    let (printed, _) = run(&program, &types);
    assert_eq!(printed, [1, 2]);
    assert_eq!(STACKLESS_STARTS.load(Ordering::Acquire), 1);
    assert_eq!(PEAK_THREADS.load(Ordering::Acquire), 0);
}

fn check_abandoned_generators(stackless: bool) {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    const ITERATIONS: i64 = 1_024;
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let numerus = types.primitive(Primitive::Int);
    let list = MirType::semantic(types.intern(Type::Array(numerus)));

    // Locals: 0 = outer counter k, 1 = walk index i, 2 = x.
    // Temps: 0 = cursor, 1 = length, 2 = i < length, 3 = k < ITERATIONS, 4 = k + 1.
    let cursor = MirPlace::temp(MirTempId(0));
    let element = MirPlace {
        base: MirPlaceBase::Temp(MirTempId(0)),
        projections: vec![MirProjection::Index(place_local(1))],
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: Vec::new(),
        locals: vec![local(0, number), local(1, number), local(2, number)],
        temps: vec![
            temp(0, list),
            temp(1, number),
            temp(2, boolean),
            temp(3, boolean),
            temp(4, number),
        ],
        blocks: vec![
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
                    MirPlace::temp(MirTempId(3)),
                    1,
                    boolean,
                    MirValueKind::Binary {
                        op: MirBinOp::Lt,
                        lhs: place_local(0),
                        rhs: int(ITERATIONS),
                    },
                )],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(3)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(5),
                },
            ),
            block(
                2,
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
                        MirPlace::local(MirLocalId(1)),
                        2,
                        number,
                        MirValueKind::Operand(int(0)),
                    ),
                    runtime(
                        MirIntrinsic::Collection(MirCollectionOp::Length),
                        vec![MirOperand::Place(cursor)],
                        Some(MirPlace::temp(MirTempId(1))),
                        number,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(2)),
                        3,
                        boolean,
                        MirValueKind::Binary {
                            op: MirBinOp::Lt,
                            lhs: place_local(1),
                            rhs: MirOperand::Temp(MirTempId(1)),
                        },
                    ),
                ],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(2)),
                    then_block: MirBlockId(3),
                    else_block: MirBlockId(4),
                },
            ),
            block(
                3,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(2)),
                        4,
                        number,
                        MirValueKind::Operand(MirOperand::Place(element)),
                    ),
                    nota(place_local(2), vacuum),
                ],
                // Break immediately after the first element while producer is parked at yield.
                MirTerminatorKind::Goto(MirBlockId(4)),
            ),
            block(
                4,
                vec![
                    assign(
                        MirPlace::temp(MirTempId(4)),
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
                        MirValueKind::Operand(MirOperand::Temp(MirTempId(4))),
                    ),
                ],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(5, Vec::new(), MirTerminatorKind::Return(None)),
        ],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let mut producer = generator(&types, false);
    if stackless {
        producer.blocks[1].statements.remove(1);
    } else {
        // A non-scalar temporary keeps this control on the legacy producer path.
        let id = producer.temps.iter().map(|t| t.id.0).max().unwrap_or(0) + 1;
        producer.temps.push(temp(
            id,
            MirType::semantic(types.primitive(Primitive::String)),
        ));
    }
    let program = MirProgram {
        functions: vec![entry, producer],
    };
    let (printed, counts) = run(&program, &types);
    assert_eq!(counts.starts, ITERATIONS as usize);
    assert_eq!(counts.yields, ITERATIONS as usize);
    assert_eq!(counts.live_finishes, ITERATIONS as usize);
    assert_eq!(
        PEAK_THREADS.load(Ordering::Acquire),
        usize::from(!stackless),
        "previous stepped generator thread is joined before starting the next"
    );
    assert_eq!(
        STACKLESS_STARTS.load(Ordering::Acquire),
        if stackless { ITERATIONS as usize } else { 0 }
    );
    if stackless {
        assert_eq!(printed, vec![0; ITERATIONS as usize]);
    } else {
        assert_eq!(printed.len(), (ITERATIONS as usize) * 2);
        assert!(printed.chunks_exact(2).all(|pair| pair == [100, 0]));
    }
}

/// A compiled `@ answer` generator route: closing early while parked at `yield` cancels the
/// generated body cleanly (no further producer side effects, thread joined, frame balanced),
/// while normal exhaustion yields all values and completes unchanged.
#[test]
fn ad_answer_generator_route_cancels_at_yield_and_preserves_exhaustion() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let conv_def = DefId(90);
    let frame_def = DefId(91);
    let conv_ty = MirType::semantic(types.intern(Type::Struct(conv_def)));
    let frame_id = types.intern(Type::Struct(frame_def));
    let opt_frame_ty = MirType::semantic(types.option(frame_id));
    let route_sym = interner.intern("numbers:all");
    let data_sym = interner.intern("data");

    let mut structs = StructMeta::default();
    structs.names.insert(frame_def, "Frame".to_owned());
    structs.order.insert(frame_def, vec![data_sym]);
    structs
        .fields
        .entry(frame_def)
        .or_default()
        .insert(data_sym, number);
    structs
        .handler_targets
        .insert("numbers:all".to_owned(), MirFunctionId(1));

    // Helper: build an entry that opens `numbers:all`, receives `pulls` frames, and closes it.
    let build_entry = |pulls: usize| -> MirFunction {
        let mut stmts = vec![runtime(
            MirIntrinsic::ChannelOpen,
            vec![MirOperand::Constant(MirConstant::String(route_sym))],
            Some(MirPlace::local(MirLocalId(0))),
            conv_ty,
        )];
        for _ in 0..pulls {
            stmts.push(runtime(
                MirIntrinsic::Channel(MirSermoOp::Receive { frame: frame_def }),
                vec![place_local(0)],
                Some(MirPlace::temp(MirTempId(0))),
                opt_frame_ty,
            ));
        }
        stmts.push(runtime(
            MirIntrinsic::Channel(MirSermoOp::Close),
            vec![place_local(0)],
            Some(MirPlace::local(MirLocalId(1))),
            boolean,
        ));
        MirFunction {
            id: MirFunctionId(0),
            source: Some(DefId(0)),
            name: None,
            params: Vec::new(),
            locals: vec![local(0, conv_ty), local(1, boolean)],
            temps: vec![temp(0, opt_frame_ty)],
            blocks: vec![block(0, stmts, MirTerminatorKind::Return(None))],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }
    };

    // Case 1: endless `@ answer` generator route abandoned while parked at its second yield.
    let mut endless_handler = generator(&types, false);
    endless_handler.return_ty = number;
    let program = MirProgram {
        functions: vec![build_entry(2), endless_handler],
    };
    let (printed, counts) = run_with_meta(&program, &types, &structs, &interner);
    assert_eq!(printed, [100, 101], "no side effects after close");
    assert_eq!(counts.starts, 1);
    assert_eq!(counts.yields, 2);
    assert_eq!(counts.live_finishes, 1);
    assert_eq!(*BODY_CODES.lock().unwrap(), [0]);

    // Case 2: bounded `@ answer` generator route run to normal exhaustion.
    let mut bounded_handler = generator(&types, true);
    bounded_handler.return_ty = number;
    bounded_handler.params.clear();
    // Replace parameter limit `local(1)` with constant `3`.
    bounded_handler.blocks[1].statements[0] = assign(
        MirPlace::temp(MirTempId(2)),
        3,
        boolean,
        MirValueKind::Binary {
            op: MirBinOp::Lt,
            lhs: place_local(0),
            rhs: int(3),
        },
    );
    let program = MirProgram {
        functions: vec![build_entry(4), bounded_handler],
    };
    let (printed, counts) = run_with_meta(&program, &types, &structs, &interner);
    assert_eq!(printed, [100, 101, 102]);
    assert_eq!(counts.starts, 1);
    assert_eq!(counts.yields, 3);
    assert_eq!(counts.live_finishes, 0);
    assert_eq!(*BODY_CODES.lock().unwrap(), [0]);
}

#[test]
fn designated_generator_counts_once_across_resumptions() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let entry = consumer(&mut types, Vec::new(), 3);
    let program = MirProgram {
        functions: vec![entry, generator(&types, false)],
    };
    STEP_ENTRIES.store(0, Ordering::SeqCst);
    let (_, counts) = run_with_meta_and_counter(
        &program,
        &types,
        &StructMeta::default(),
        &Interner::new(),
        true,
    );
    assert_eq!(counts.nexts, 4);
    assert_eq!(STEP_ENTRIES.load(Ordering::SeqCst), 1);
}
