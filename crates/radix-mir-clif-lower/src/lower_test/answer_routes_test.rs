//! End-to-end capability + Cranelift JIT execution tests for `@ answer` routes:
//! - single-turn `list<T>`, anonymous `record`, and nominal `class` replies;
//! - non-`int` generator routes (`string`, `f64`, `i32`, and `record`/`class`), including
//!   non-`int` opener parameters;
//! - regressions for previously supported single-turn (`int`, `string`, `void`) and
//!   `int`-generator routes.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_runtime_contract::clif_shapes::{
    FaberClifListCell, FaberClifListHeader, FaberClifRecordField, FaberClifRecordHeader,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

use crate::StructMeta;
use crate::abi;
use crate::lower::ProgramInput;

static SERIAL: Mutex<()> = Mutex::new(());
static OUTPUT: Mutex<Vec<String>> = Mutex::new(Vec::new());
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
static CONVERSATIONS: Mutex<Vec<Option<StubConversation>>> = Mutex::new(Vec::new());
static MATERIALIZE_LIST_DEPTHS: Mutex<Vec<i32>> = Mutex::new(Vec::new());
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

type Body = unsafe extern "C" fn(*mut c_void) -> i64;

struct StubConversation {
    reply: Option<(i32, i64)>,
    received: bool,
    producer: Option<i64>,
    generator_tag: i32,
    generator: bool,
    generator_result: Option<Vec<(i32, i64)>>,
    env_copy: Vec<u128>,
    closed: bool,
}

#[repr(C)]
struct StubPresent {
    tag: i32,
    bits: i64,
}

#[repr(C)]
struct TestList {
    header: FaberClifListHeader,
    backing: Vec<FaberClifListCell>,
}

impl TestList {
    fn from_items(items: &[(i32, i64)]) -> *mut Self {
        let backing: Vec<FaberClifListCell> = items
            .iter()
            .map(|&(tag, bits)| FaberClifListCell { tag, _pad: 0, bits })
            .collect();
        let mut list = Box::new(Self {
            header: FaberClifListHeader {
                items: std::ptr::null_mut(),
                len: 0,
                capacity: 0,
                wide_storage: std::ptr::null_mut(),
                wide_len: 0,
                wide_capacity: 0,
            },
            backing,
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

#[repr(C)]
struct TestRecord {
    header: FaberClifRecordHeader,
    backing: Vec<FaberClifRecordField>,
}

impl TestRecord {
    fn new_boxed() -> *mut Self {
        let mut rec = Box::new(Self {
            header: FaberClifRecordHeader {
                fields: std::ptr::null_mut(),
                len: 0,
                capacity: 0,
            },
            backing: Vec::new(),
        });
        rec.sync();
        Box::into_raw(rec)
    }

    fn sync(&mut self) {
        self.header.fields = self.backing.as_mut_ptr();
        self.header.len = self.backing.len();
        self.header.capacity = self.backing.capacity();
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

struct ProducerSide {
    resume: Receiver<()>,
    deliver: SyncSender<StubOutcome>,
}

thread_local! {
    static SIDE: RefCell<Option<ProducerSide>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);
unsafe impl Send for SendPtr {}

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

unsafe fn read_text(ptr: *const u8) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let len = unsafe { *(ptr.cast::<usize>()) };
    let bytes = unsafe { std::slice::from_raw_parts(ptr.add(8), len) };
    String::from_utf8_lossy(bytes).into_owned()
}

fn alloc_text(bytes: &[u8]) -> *const u8 {
    let mut buf = Vec::with_capacity(8 + bytes.len());
    buf.extend_from_slice(&bytes.len().to_ne_bytes());
    buf.extend_from_slice(bytes);
    let ptr = buf.as_ptr();
    std::mem::forget(buf);
    ptr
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
unsafe extern "C" fn call_enter(_: *const c_void) {}
unsafe extern "C" fn call_leave(_: *const c_void) {}
unsafe extern "C" fn trap(_: *const c_void, msg: *const u8, len: i64) -> ! {
    let text = if msg.is_null() || len <= 0 {
        String::new()
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(msg, usize::try_from(len).unwrap()) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    panic!("unexpected runtime trap: {text}");
}
unsafe extern "C" fn trap_text(_: *const c_void, handle: *const u8) -> ! {
    panic!("unexpected runtime trap_text: {handle:?}");
}
unsafe extern "C" fn trap_conversion_status(_: *const c_void, status: i32) -> ! {
    panic!("unexpected conversion trap status: {status}");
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
    OUTPUT.lock().unwrap().push(text);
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
unsafe extern "C" fn text_f64(_: *const c_void, value: f64, _: i32) -> *const u8 {
    alloc_text(value.to_string().as_bytes())
}
unsafe extern "C" fn list_new(_: *const c_void) -> *mut c_void {
    TestList::from_items(&[]).cast()
}
unsafe extern "C" fn list_push(_: *const c_void, list: *mut c_void, tag: i32, bits: i64) {
    let list = unsafe { &mut *list.cast::<TestList>() };
    list.backing.push(FaberClifListCell { tag, _pad: 0, bits });
    list.sync();
}
unsafe extern "C" fn list_get(_: *const c_void, list: *mut c_void, index: i64) -> i64 {
    let list = unsafe { &*list.cast::<TestList>() };
    list.backing[usize::try_from(index).unwrap()].bits
}
unsafe extern "C" fn list_len(_: *const c_void, list: *mut c_void) -> i64 {
    let list = unsafe { &*list.cast::<TestList>() };
    i64::try_from(list.backing.len()).unwrap()
}
unsafe extern "C" fn record_new(_: *const c_void, _: *const u8, _: i32) -> *mut c_void {
    TestRecord::new_boxed().cast()
}
unsafe extern "C" fn record_new_wide(
    _: *const c_void,
    _: *const u8,
    _: i32,
    _: i64,
    _: i64,
) -> *mut c_void {
    TestRecord::new_boxed().cast()
}
unsafe extern "C" fn record_set(
    _: *const c_void,
    record: *mut c_void,
    index: i64,
    name: *const u8,
    tag: i32,
    bits: i64,
) {
    let record = unsafe { &mut *record.cast::<TestRecord>() };
    let idx = usize::try_from(index).unwrap();
    if record.backing.len() <= idx {
        record.backing.resize(
            idx + 1,
            FaberClifRecordField {
                name: std::ptr::null(),
                tag: 0,
                initialized: 0,
                bits: 0,
            },
        );
    }
    record.backing[idx] = FaberClifRecordField {
        name,
        tag,
        initialized: 1,
        bits,
    };
    record.sync();
}
unsafe extern "C" fn record_get(_: *const c_void, record: *mut c_void, index: i64) -> i64 {
    let record = unsafe { &*record.cast::<TestRecord>() };
    record.backing[usize::try_from(index).unwrap()].bits
}
unsafe extern "C" fn opt_bits(_: *const c_void, opt: *mut StubPresent) -> i64 {
    unsafe { (*opt).bits }
}
unsafe extern "C" fn opt_bits_or(_: *const c_void, opt: *const StubPresent, fallback: i64) -> i64 {
    unsafe { opt.as_ref() }.map_or(fallback, |present| present.bits)
}
unsafe extern "C" fn opt_some(_: *const c_void, tag: i32, bits: i64) -> *mut StubPresent {
    Box::into_raw(Box::new(StubPresent { tag, bits }))
}

unsafe extern "C" fn dyn_box(arena: *const c_void, tag: i32, bits: i64) -> *mut StubPresent {
    assert!(matches!(
        i64::from(tag),
        abi::TAG_INT | abi::TAG_FLOAT | abi::TAG_BOOL | abi::TAG_TEXT
    ));
    unsafe { opt_some(arena, tag, bits) }
}
unsafe extern "C" fn duplicate(_: *const c_void, tag: i32, bits: i64) -> i64 {
    if bits == 0 {
        return 0;
    }
    if tag == i32::try_from(abi::TAG_LIST).unwrap() {
        let src = unsafe { &*(bits as *const TestList) };
        let items: Vec<(i32, i64)> = src.backing.iter().map(|c| (c.tag, c.bits)).collect();
        return TestList::from_items(&items) as i64;
    }
    if tag == i32::try_from(abi::TAG_STRUCT).unwrap() {
        let src = unsafe { &*(bits as *const TestRecord) };
        let dst = TestRecord::new_boxed();
        unsafe {
            (*dst).backing = src.backing.clone();
            (*dst).sync();
        }
        return dst as i64;
    }
    bits
}

unsafe extern "C" fn producer_start(_: *const c_void, body: Option<Body>, env: *mut c_void) -> i64 {
    let Some(body) = body else {
        return 0;
    };
    let (resume, resumed) = sync_channel::<()>(0);
    let (deliver, outcome) = sync_channel::<StubOutcome>(0);
    let env = SendPtr(env);
    let join = std::thread::spawn(move || {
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
        let code = unsafe { body(env.0) };
        if let Some(side) = SIDE.with(|side| side.borrow_mut().take()) {
            let outcome = if code == 0 {
                StubOutcome::Done
            } else {
                StubOutcome::Error(code)
            };
            let _ = side.deliver.send(outcome);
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

fn take_producer(handle: i64) -> Option<(usize, StubProducer)> {
    let idx = usize::try_from(handle).ok()?.checked_sub(1)?;
    PRODUCERS
        .lock()
        .unwrap()
        .get_mut(idx)?
        .take()
        .map(|e| (idx, e))
}

unsafe extern "C" fn producer_next(_: *const c_void, handle: i64, cell: *mut i64) -> i8 {
    if handle < 0 {
        let Some((index, mut entry)) = take_stackless(handle) else {
            return 0;
        };
        let status = unsafe { (entry.resume)(entry.env as *mut u8, cell, 0) };
        if status == 1 {
            entry.suspended = true;
            STACKLESS.lock().unwrap()[index] = Some(entry);
        } else {
            assert!(status == 0 || status == -1);
        }
        return status;
    }
    let Some((idx, entry)) = take_producer(handle) else {
        return 0;
    };
    let outcome = entry
        .resume
        .send(())
        .ok()
        .and_then(|()| entry.outcome.recv().ok());
    match outcome {
        Some(StubOutcome::Yield(bits)) => {
            PRODUCERS.lock().unwrap()[idx] = Some(entry);
            unsafe { *cell = bits };
            1
        }
        Some(StubOutcome::Error(bits)) => {
            close_stub(entry);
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
    SIDE.with(|side| {
        let side = side.borrow();
        let Some(side) = side.as_ref() else {
            return 0;
        };
        if side.deliver.send(StubOutcome::Yield(value)).is_err() || side.resume.recv().is_err() {
            return -1;
        }
        1
    })
}

unsafe extern "C" fn producer_finish(_: *const c_void, handle: i64) {
    if handle < 0 {
        if let Some((_, entry)) = take_stackless(handle) {
            if entry.suspended {
                let mut out = 0;
                let status = unsafe { (entry.resume)(entry.env as *mut u8, &mut out, 1) };
                assert_eq!(status, 0);
            }
        }
        return;
    }
    if let Some((_, entry)) = take_producer(handle) {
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
    reply_tag: i32,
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
        slot.generator = true;
        slot.generator_tag = reply_tag;
        slot.generator_result = None;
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
        reply: None,
        received: false,
        producer: None,
        generator_tag: i32::try_from(abi::TAG_INT).unwrap(),
        generator: false,
        generator_result: None,
        env_copy: Vec::new(),
        closed: false,
    }));
    i64::try_from(table.len()).unwrap()
}

unsafe extern "C" fn sermo_set_handler_reply(_: *const c_void, handle: i64, tag: i32, bits: i64) {
    let idx = usize::try_from(handle).unwrap() - 1;
    let copied = unsafe { duplicate(std::ptr::null(), tag, bits) };
    let mut table = CONVERSATIONS.lock().unwrap();
    let slot = table[idx].as_mut().unwrap();
    slot.reply = Some((tag, copied));
    slot.received = false;
}

unsafe extern "C" fn sermo_set_handler_producer(
    arena: *const c_void,
    handle: i64,
    body: Option<Body>,
    env: *const u128,
    size: i64,
    _error_offset: i64,
    reply_tag: i32,
) -> i64 {
    let words = usize::try_from(size).unwrap() / 16;
    let mut copied = unsafe { std::slice::from_raw_parts(env, words) }.to_vec();
    let env_ptr = copied.as_mut_ptr().cast::<c_void>();
    let producer = unsafe { producer_start(arena, body, env_ptr) };
    if producer == 0 {
        return 0;
    }
    let idx = usize::try_from(handle).unwrap() - 1;
    let old = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let slot = table[idx].as_mut().unwrap();
        slot.env_copy = copied;
        slot.generator = true;
        slot.generator_tag = reply_tag;
        slot.generator_result = None;
        slot.producer.replace(producer)
    };
    if let Some(old) = old {
        unsafe { producer_finish(arena, old) };
    }
    1
}

fn stub_generator_next(arena: *const c_void, handle: i64) -> Option<Option<(i32, i64)>> {
    let idx = usize::try_from(handle).ok()?.checked_sub(1)?;
    let (producer, tag) = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let slot = table.get_mut(idx)?.as_mut()?;
        if !slot.generator {
            return None;
        }
        if slot.closed {
            return Some(None);
        }
        (slot.producer.take(), slot.generator_tag)
    };
    let Some(id) = producer else {
        return Some(None);
    };
    let mut value = 0_i64;
    let status = unsafe { producer_next(arena, id, &raw mut value) };
    let finish_id = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let slot = table[idx].as_mut().unwrap();
        if status == 1 && !slot.closed {
            slot.producer = Some(id);
            None
        } else {
            (status == 1).then_some(id)
        }
    };
    if let Some(id) = finish_id {
        unsafe { producer_finish(arena, id) };
        return Some(None);
    }
    if status == 1 {
        let copied = unsafe { duplicate(arena, tag, value) };
        Some(Some((tag, copied)))
    } else {
        Some(None)
    }
}

fn stub_drain_list(arena: *const c_void, handle: i64, expected_tag: i32) -> *mut c_void {
    let idx = usize::try_from(handle).unwrap() - 1;
    let cached = {
        let table = CONVERSATIONS.lock().unwrap();
        table[idx].as_ref().and_then(|s| s.generator_result.clone())
    };
    if let Some(items) = cached {
        return TestList::from_items(&items).cast();
    }
    if let Some(first) = stub_generator_next(arena, handle) {
        let mut items = Vec::new();
        let mut next = first;
        while let Some((tag, bits)) = next {
            assert_eq!(tag, expected_tag, "generator yielded tag mismatch");
            items.push((tag, bits));
            next = stub_generator_next(arena, handle).flatten();
        }
        CONVERSATIONS.lock().unwrap()[idx]
            .as_mut()
            .unwrap()
            .generator_result = Some(items.clone());
        return TestList::from_items(&items).cast();
    }
    let reply = CONVERSATIONS.lock().unwrap()[idx].as_ref().unwrap().reply;
    match reply {
        Some((tag, bits)) if tag == i32::try_from(abi::TAG_LIST).unwrap() => unsafe {
            duplicate(arena, tag, bits) as *mut c_void
        },
        Some((tag, bits)) => {
            assert_eq!(tag, expected_tag, "single-turn reply tag mismatch");
            let copied = unsafe { duplicate(arena, tag, bits) };
            TestList::from_items(&[(tag, copied)]).cast()
        }
        None => TestList::from_items(&[]).cast(),
    }
}

unsafe extern "C" fn sermo_receive(arena: *const c_void, handle: i64) -> *mut StubPresent {
    if let Some(frame) = stub_generator_next(arena, handle) {
        return frame.map_or(std::ptr::null_mut(), |(tag, bits)| {
            Box::into_raw(Box::new(StubPresent { tag, bits }))
        });
    }
    let idx = usize::try_from(handle).unwrap() - 1;
    let reply = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let slot = table[idx].as_mut().unwrap();
        if slot.received {
            return std::ptr::null_mut();
        }
        slot.received = true;
        slot.reply
    };
    match reply {
        Some((tag, _)) if tag == i32::try_from(abi::TAG_UNIT).unwrap() => std::ptr::null_mut(),
        Some((tag, bits)) => {
            let copied = unsafe { duplicate(arena, tag, bits) };
            Box::into_raw(Box::new(StubPresent { tag, bits: copied }))
        }
        None => std::ptr::null_mut(),
    }
}

unsafe extern "C" fn sermo_materialize_ints(
    arena: *const c_void,
    handle: i64,
    _: *mut c_void,
) -> *mut c_void {
    stub_drain_list(arena, handle, i32::try_from(abi::TAG_INT).unwrap())
}
unsafe extern "C" fn sermo_materialize_strs(
    arena: *const c_void,
    handle: i64,
    _: *mut c_void,
) -> *mut c_void {
    stub_drain_list(arena, handle, i32::try_from(abi::TAG_TEXT).unwrap())
}
unsafe extern "C" fn sermo_materialize_list(
    arena: *const c_void,
    handle: i64,
    _: *mut c_void,
    expected_tag: i32,
    target_depth: i32,
) -> *mut c_void {
    MATERIALIZE_LIST_DEPTHS.lock().unwrap().push(target_depth);
    stub_drain_list(arena, handle, expected_tag)
}
unsafe extern "C" fn sermo_materialize_integer(
    _: *const c_void,
    handle: i64,
    fallback: i64,
    low: i64,
    high: i64,
) -> i64 {
    let idx = usize::try_from(handle).unwrap() - 1;
    match CONVERSATIONS.lock().unwrap()[idx].as_ref().unwrap().reply {
        Some((tag, bits))
            if tag == i32::try_from(abi::TAG_INT).unwrap() && (low..=high).contains(&bits) =>
        {
            bits
        }
        _ => fallback,
    }
}
unsafe extern "C" fn sermo_integer_status(_: *const c_void, _: i64) -> i32 {
    0
}
unsafe extern "C" fn sermo_materialize_text(
    _: *const c_void,
    handle: i64,
    fallback: *const u8,
) -> *const u8 {
    let idx = usize::try_from(handle).unwrap() - 1;
    match CONVERSATIONS.lock().unwrap()[idx].as_ref().unwrap().reply {
        Some((tag, bits)) if tag == i32::try_from(abi::TAG_TEXT).unwrap() => bits as *const u8,
        _ => fallback,
    }
}
unsafe extern "C" fn sermo_drain(_: *const c_void, _: i64) {}
unsafe extern "C" fn sermo_failed(_: *const c_void, _: i64) -> i8 {
    0
}
unsafe extern "C" fn sermo_fault_message(_: *const c_void, _: i64) -> *const u8 {
    alloc_text(b"")
}
unsafe extern "C" fn sermo_close(arena: *const c_void, handle: i64) -> i8 {
    let idx = usize::try_from(handle).unwrap() - 1;
    let producer = {
        let mut table = CONVERSATIONS.lock().unwrap();
        let slot = table[idx].as_mut().unwrap();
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

unsafe extern "C" fn sermo_release(arena: *const c_void, handle: i64) {
    let producer = {
        let mut table = CONVERSATIONS.lock().unwrap();
        usize::try_from(handle)
            .ok()
            .and_then(|index| index.checked_sub(1))
            .and_then(|index| table.get_mut(index))
            .and_then(Option::take)
            .and_then(|conversation| conversation.producer)
    };
    if let Some(id) = producer {
        unsafe { producer_finish(arena, id) };
    }
}

fn run_jit(
    program: &MirProgram,
    types: &TypeTable,
    structs: &StructMeta,
    interner: &Interner,
) -> Vec<String> {
    let (program, types, interner) = console_fixture_test::finish(program, types, interner, false);
    let (program, types, interner) = (&program, &types, &interner);
    let verdict = crate::capability::classify_with_types(program, types);
    assert!(
        verdict.is_capable(),
        "answer route program must be CLIF-capable without E0051: {verdict:?}"
    );
    OUTPUT.lock().unwrap().clear();
    PRODUCERS.lock().unwrap().clear();
    STACKLESS.lock().unwrap().clear();
    STACKLESS_STARTS.store(0, Ordering::SeqCst);
    CONVERSATIONS.lock().unwrap().clear();
    STATIC_ROUTES.lock().unwrap().clear();
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let stubs = [
        (abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (abi::CALL_ENTER.name, call_enter as *const u8),
        (abi::CALL_LEAVE.name, call_leave as *const u8),
        (abi::TRAP.name, trap as *const u8),
        (abi::TRAP_TEXT.name, trap_text as *const u8),
        (
            abi::TRAP_CONVERSION_STATUS.name,
            trap_conversion_status as *const u8,
        ),
        (crate::abi::SERMO_OPEN.name, console_open as *const u8),
        (crate::abi::SERMO_SEND.name, console_send as *const u8),
        (crate::abi::TEXT_FROM_I64.name, text_i64 as *const u8),
        (crate::abi::TEXT_FROM_WIDE.name, text_wide as *const u8),
        (crate::abi::TEXT_FROM_F64.name, text_f64 as *const u8),
        (abi::LIST_NEW.name, list_new as *const u8),
        (abi::LIST_PUSH.name, list_push as *const u8),
        (abi::LIST_GET.name, list_get as *const u8),
        (abi::LIST_LEN.name, list_len as *const u8),
        (abi::RECORD_NEW.name, record_new as *const u8),
        (abi::RECORD_NEW_WIDE.name, record_new_wide as *const u8),
        (abi::RECORD_SET.name, record_set as *const u8),
        (abi::RECORD_GET.name, record_get as *const u8),
        (abi::OPT_BITS.name, opt_bits as *const u8),
        (abi::OPT_BITS_OR.name, opt_bits_or as *const u8),
        (abi::OPT_SOME.name, opt_some as *const u8),
        (abi::DYN_BOX.name, dyn_box as *const u8),
        (
            abi::PRODUCER_START_STACKLESS.name,
            producer_start_stackless as *const u8,
        ),
        (
            abi::SERMO_SET_HANDLER_STACKLESS.name,
            sermo_set_handler_stackless as *const u8,
        ),
        (abi::UNION_HAS_TAG.name, union_has_tag as *const u8),
        (
            abi::SERMO_REGISTER_STATIC_ROUTE.name,
            register_static_route as *const u8,
        ),
        (abi::DUPLICATE.name, duplicate as *const u8),
        (abi::PRODUCER_START.name, producer_start as *const u8),
        (abi::PRODUCER_NEXT.name, producer_next as *const u8),
        (abi::PRODUCER_YIELD.name, producer_yield as *const u8),
        (abi::PRODUCER_FINISH.name, producer_finish as *const u8),
        (
            abi::SERMO_OPEN_HANDLER.name,
            sermo_open_handler as *const u8,
        ),
        (
            abi::SERMO_SET_HANDLER_REPLY.name,
            sermo_set_handler_reply as *const u8,
        ),
        (
            abi::SERMO_SET_HANDLER_PRODUCER.name,
            sermo_set_handler_producer as *const u8,
        ),
        (abi::SERMO_RECEIVE.name, sermo_receive as *const u8),
        (
            abi::SERMO_MATERIALIZE_INTS.name,
            sermo_materialize_ints as *const u8,
        ),
        (
            abi::SERMO_MATERIALIZE_STRS.name,
            sermo_materialize_strs as *const u8,
        ),
        (
            abi::SERMO_MATERIALIZE_LIST.name,
            sermo_materialize_list as *const u8,
        ),
        (
            abi::SERMO_MATERIALIZE_INTEGER.name,
            sermo_materialize_integer as *const u8,
        ),
        (
            abi::SERMO_INTEGER_STATUS.name,
            sermo_integer_status as *const u8,
        ),
        (
            abi::SERMO_MATERIALIZE_TEXT.name,
            sermo_materialize_text as *const u8,
        ),
        (abi::SERMO_DRAIN.name, sermo_drain as *const u8),
        (abi::SERMO_FAILED.name, sermo_failed as *const u8),
        (
            abi::SERMO_FAULT_MESSAGE.name,
            sermo_fault_message as *const u8,
        ),
        (abi::SERMO_CLOSE.name, sermo_close as *const u8),
        (abi::SERMO_RELEASE.name, sermo_release as *const u8),
    ];
    let jit = crate::lower::lower_program_jit(&input, &stubs)
        .expect("answer route program must lower without E0051");
    assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
    OUTPUT.lock().unwrap().clone()
}

fn span() -> Span {
    Span::default()
}
fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
}
fn rt(
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    destination: Option<MirPlace>,
    return_ty: MirType,
) -> MirStatement {
    stmt(MirStatementKind::RuntimeCall {
        destination,
        call: MirRuntimeCall {
            intrinsic,
            args,
            return_ty,
        },
    })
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
use radix_mir_clif_abi::test_support as console_fixture_test;
use radix_mir_clif_abi::test_support::line as print_val;
fn convert(source_ty: MirType, target_ty: MirType) -> MirIntrinsic {
    MirIntrinsic::Convert(MirConversion {
        store: None,
        flavor: MirConversionFlavor::Runtime,
        source_ty,
        target_ty,
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    })
}
fn index_read(
    dst: MirPlace,
    id: u32,
    list_local: u32,
    index: i64,
    elem_ty: MirType,
) -> MirStatement {
    stmt(MirStatementKind::Assign {
        place: dst,
        value: MirValue {
            id: MirValueId(id),
            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(list_local)),
                projections: vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::Int(index),
                ))],
            })),
            ty: elem_ty,
            span: span(),
        },
    })
}

#[test]
fn single_turn_list_int_and_list_f64_answer_routes_deliver_intact_lists() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let f64_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let list_int = MirType::semantic(types.array(int_ty.semantic_id()));
    let list_f64 = MirType::semantic(types.array(f64_ty.semantic_id()));
    let conv_ty = MirType::semantic(types.intern(Type::Struct(DefId(90))));

    let route_int = interner.intern("bad:list");
    let route_f64 = interner.intern("bad:flist");

    let mut structs = StructMeta::default();
    structs.handler_routes.insert("bad:list".to_owned());
    structs
        .handler_targets
        .insert("bad:list".to_owned(), MirFunctionId(1));
    structs.handler_routes.insert("bad:flist".to_owned());
    structs
        .handler_targets
        .insert("bad:flist".to_owned(), MirFunctionId(2));

    let mk_list_int = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: None,
        params: Vec::new(),
        locals: vec![local(0, list_int)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                    ]),
                    ty: list_int,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: list_int,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mk_list_f64 = MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(2)),
        name: None,
        params: Vec::new(),
        locals: vec![local(0, list_f64)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(1.5))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(2.5))),
                    ]),
                    ty: list_f64,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: list_f64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let entry = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: Vec::new(),
        locals: vec![
            local(0, conv_ty),
            local(1, list_int),
            local(2, conv_ty),
            local(3, list_f64),
        ],
        temps: vec![
            temp(0, int_ty),
            temp(1, int_ty),
            temp(2, f64_ty),
            temp(3, f64_ty),
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_int))],
                    Some(MirPlace::local(MirLocalId(0))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_int),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(1))),
                    list_int,
                ),
                index_read(MirPlace::temp(MirTempId(0)), 0, 1, 0, int_ty),
                index_read(MirPlace::temp(MirTempId(1)), 1, 1, 1, int_ty),
                print_val(MirOperand::Temp(MirTempId(0)), vacuum),
                print_val(MirOperand::Temp(MirTempId(1)), vacuum),
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_f64))],
                    Some(MirPlace::local(MirLocalId(2))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_f64),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    Some(MirPlace::local(MirLocalId(3))),
                    list_f64,
                ),
                index_read(MirPlace::temp(MirTempId(2)), 2, 3, 0, f64_ty),
                index_read(MirPlace::temp(MirTempId(3)), 3, 3, 1, f64_ty),
                print_val(MirOperand::Temp(MirTempId(2)), vacuum),
                print_val(MirOperand::Temp(MirTempId(3)), vacuum),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![entry, mk_list_int, mk_list_f64],
    };
    let output = run_jit(&program, &types, &structs, &interner);
    assert_eq!(output, ["1", "2", "1.5", "2.5"]);
}

#[test]
fn nested_list_materialization_passes_target_depth_for_collect_and_direct() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    MATERIALIZE_LIST_DEPTHS.lock().unwrap().clear();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f64_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let list_f64 = MirType::semantic(types.array(f64_ty.semantic_id()));
    let list_list_f64 = MirType::semantic(types.array(list_f64.semantic_id()));
    let list_triple_f64 = MirType::semantic(types.array(list_list_f64.semantic_id()));
    let conv_ty = MirType::semantic(types.intern(Type::Struct(DefId(90))));

    let route = interner.intern("bad:nested");

    let mut structs = StructMeta::default();
    structs.handler_routes.insert("bad:nested".to_owned());
    structs
        .handler_targets
        .insert("bad:nested".to_owned(), MirFunctionId(1));

    let handler = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: None,
        params: Vec::new(),
        locals: vec![local(0, list_f64), local(1, list_list_f64)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(
                                1.5,
                            ))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(
                                2.5,
                            ))),
                        ]),
                        ty: list_f64,
                    },
                }),
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        )]),
                        ty: list_list_f64,
                    },
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: list_list_f64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let entry = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: Vec::new(),
        locals: vec![
            local(0, conv_ty),
            local(1, list_triple_f64),
            local(2, conv_ty),
            local(3, list_list_f64),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(0))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_triple_f64),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(1))),
                    list_triple_f64,
                ),
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(MirPlace::local(MirLocalId(2))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_list_f64),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    Some(MirPlace::local(MirLocalId(3))),
                    list_list_f64,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![entry, handler],
    };
    let output = run_jit(&program, &types, &structs, &interner);
    assert!(output.is_empty(), "{output:?}");
    // Collect to `list<list<list<f64>>>` passes depth 3; direct to
    // `list<list<f64>>` passes depth 2, so the runtime can tell them apart.
    assert_eq!(*MATERIALIZE_LIST_DEPTHS.lock().unwrap(), [3, 2]);
}

#[test]
fn single_turn_record_and_class_answer_routes_deliver_fields_intact() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let conv_ty = MirType::semantic(types.intern(Type::Struct(DefId(90))));

    // Anonymous record `{ a: int, b: string }`
    let sym_a = interner.intern("a");
    let sym_b = interner.intern("b");
    let mut rec_fields = handroll::FxHashMap::default();
    rec_fields.insert(sym_a, int_ty.semantic_id());
    rec_fields.insert(sym_b, str_ty.semantic_id());
    let rec_ty = MirType::semantic(types.intern(Type::Record(rec_fields)));

    // Nominal class `Point { x: int, y: int }`
    let point_def = DefId(50);
    let sym_x = interner.intern("x");
    let sym_y = interner.intern("y");
    let point_ty = MirType::semantic(types.intern(Type::Struct(point_def)));
    let list_point_ty = MirType::semantic(types.array(point_ty.semantic_id()));

    // Frame<record>
    let frame_rec_def = DefId(91);
    let sym_data = interner.intern("data");
    let frame_rec_id = types.intern(Type::Struct(frame_rec_def));
    let opt_frame_rec = MirType::semantic(types.option(frame_rec_id));

    let route_rec = interner.intern("bad:rec");
    let route_cls = interner.intern("bad:cls");
    let hi_sym = interner.intern("hi");

    let mut structs = StructMeta::default();
    structs.names.insert(point_def, "Point".to_owned());
    structs.order.insert(point_def, vec![sym_x, sym_y]);
    structs
        .fields
        .entry(point_def)
        .or_default()
        .extend([(sym_x, int_ty), (sym_y, int_ty)]);
    structs.names.insert(frame_rec_def, "Frame".to_owned());
    structs.order.insert(frame_rec_def, vec![sym_data]);
    structs
        .fields
        .entry(frame_rec_def)
        .or_default()
        .insert(sym_data, rec_ty);
    structs.handler_routes.insert("bad:rec".to_owned());
    structs
        .handler_targets
        .insert("bad:rec".to_owned(), MirFunctionId(1));
    structs.handler_routes.insert("bad:cls".to_owned());
    structs
        .handler_targets
        .insert("bad:cls".to_owned(), MirFunctionId(2));

    let mk_rec = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, int_ty), local(1, rec_ty)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(1)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Record,
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: sym_a,
                            value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                        MirNamedOperand {
                            name: sym_b,
                            value: MirOperand::Constant(MirConstant::String(hi_sym)),
                        },
                    ]),
                    ty: rec_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: rec_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mk_cls = MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(2)),
        name: None,
        params: Vec::new(),
        locals: vec![local(0, point_ty)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Struct(point_def),
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: sym_x,
                            value: MirOperand::Constant(MirConstant::Int(3)),
                        },
                        MirNamedOperand {
                            name: sym_y,
                            value: MirOperand::Constant(MirConstant::Int(4)),
                        },
                    ]),
                    ty: point_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: point_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let entry = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: Vec::new(),
        locals: vec![
            local(0, conv_ty),
            local(1, opt_frame_rec),
            local(2, rec_ty),
            local(3, conv_ty),
            local(4, list_point_ty),
            local(5, point_ty),
        ],
        temps: vec![
            temp(0, MirType::semantic(frame_rec_id)),
            temp(1, int_ty),
            temp(2, str_ty),
            temp(3, int_ty),
            temp(4, int_ty),
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                // Single-turn record via opener + SERMO_RECEIVE
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_rec))],
                    Some(MirPlace::local(MirLocalId(0))),
                    conv_ty,
                ),
                rt(
                    MirIntrinsic::ChannelSetOpener,
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(7)),
                    ],
                    None,
                    vacuum,
                ),
                rt(
                    MirIntrinsic::Channel(MirSermoOp::Receive {
                        frame: frame_rec_def,
                    }),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(1))),
                    opt_frame_rec,
                ),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        ))),
                        ty: MirType::semantic(frame_rec_id),
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Temp(MirTempId(0)),
                            projections: vec![MirProjection::Field(sym_data)],
                        })),
                        ty: rec_ty,
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(1)),
                    value: MirValue {
                        id: MirValueId(2),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![MirProjection::Field(sym_a)],
                        })),
                        ty: int_ty,
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(2)),
                    value: MirValue {
                        id: MirValueId(3),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![MirProjection::Field(sym_b)],
                        })),
                        ty: str_ty,
                        span: span(),
                    },
                }),
                print_val(MirOperand::Temp(MirTempId(1)), vacuum),
                print_val(MirOperand::Temp(MirTempId(2)), vacuum),
                // Single-turn class via ↦ list<Point>
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_cls))],
                    Some(MirPlace::local(MirLocalId(3))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_point_ty),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(3)))],
                    Some(MirPlace::local(MirLocalId(4))),
                    list_point_ty,
                ),
                index_read(MirPlace::local(MirLocalId(5)), 4, 4, 0, point_ty),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(3)),
                    value: MirValue {
                        id: MirValueId(5),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(5)),
                            projections: vec![MirProjection::Field(sym_x)],
                        })),
                        ty: int_ty,
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(4)),
                    value: MirValue {
                        id: MirValueId(6),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(5)),
                            projections: vec![MirProjection::Field(sym_y)],
                        })),
                        ty: int_ty,
                        span: span(),
                    },
                }),
                print_val(MirOperand::Temp(MirTempId(3)), vacuum),
                print_val(MirOperand::Temp(MirTempId(4)), vacuum),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![entry, mk_rec, mk_cls],
    };
    let output = run_jit(&program, &types, &structs, &interner);
    assert_eq!(output, ["7", "hi", "3", "4"]);
}

#[test]
fn generator_string_f64_i32_and_record_answer_routes_deliver_values_in_order() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let f64_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let list_str = MirType::semantic(types.array(str_ty.semantic_id()));
    let list_f64 = MirType::semantic(types.array(f64_ty.semantic_id()));
    let list_i32 = MirType::semantic(types.array(i32_ty.semantic_id()));
    let conv_ty = MirType::semantic(types.intern(Type::Struct(DefId(90))));

    let pair_def = DefId(55);
    let sym_v = interner.intern("v");
    let pair_ty = MirType::semantic(types.intern(Type::Struct(pair_def)));
    let list_pair = MirType::semantic(types.array(pair_ty.semantic_id()));

    let route_strs = interner.intern("bad:strs");
    let route_f64s = interner.intern("bad:f64s");
    let route_i32s = interner.intern("bad:i32s");
    let route_recs = interner.intern("bad:recs");
    let sym_a = interner.intern("a");
    let sym_b = interner.intern("b");
    let sym_tag = interner.intern("tag");

    let mut structs = StructMeta::default();
    structs.names.insert(pair_def, "Pair".to_owned());
    structs.order.insert(pair_def, vec![sym_v]);
    structs
        .fields
        .entry(pair_def)
        .or_default()
        .insert(sym_v, int_ty);
    for (route, id) in [
        ("bad:strs", MirFunctionId(1)),
        ("bad:f64s", MirFunctionId(2)),
        ("bad:i32s", MirFunctionId(3)),
        ("bad:recs", MirFunctionId(4)),
    ] {
        structs.handler_routes.insert(route.to_owned());
        structs.handler_targets.insert(route.to_owned(), id);
    }

    // 1. string generator: yields "a", "b"
    let gen_strs = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![temp(0, str_ty), temp(1, str_ty)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(MirConstant::String(sym_a))],
                    Some(MirPlace::temp(MirTempId(0))),
                    str_ty,
                ),
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(MirConstant::String(sym_b))],
                    Some(MirPlace::temp(MirTempId(1))),
                    str_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: str_ty,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // 2. f64 generator: yields 1.5, -2.25
    let gen_f64s = MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(2)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![temp(0, f64_ty), temp(1, f64_ty)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(MirConstant::Float(1.5))],
                    Some(MirPlace::temp(MirTempId(0))),
                    f64_ty,
                ),
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(MirConstant::Float(-2.25))],
                    Some(MirPlace::temp(MirTempId(1))),
                    f64_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: f64_ty,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // 3. i32 generator with a string opener parameter: prints opener then yields 10, 20
    let gen_i32s = MirFunction {
        id: MirFunctionId(3),
        source: Some(DefId(3)),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: str_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, str_ty)],
        temps: vec![temp(0, i32_ty), temp(1, i32_ty)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                print_val(MirOperand::Place(MirPlace::local(MirLocalId(0))), vacuum),
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(MirConstant::Int(10))],
                    Some(MirPlace::temp(MirTempId(0))),
                    i32_ty,
                ),
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(MirConstant::Int(20))],
                    Some(MirPlace::temp(MirTempId(1))),
                    i32_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: i32_ty,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // 4. record/class generator: yields Pair { v: 100 }, Pair { v: 200 }
    let gen_recs = MirFunction {
        id: MirFunctionId(4),
        source: Some(DefId(4)),
        name: None,
        params: Vec::new(),
        locals: vec![local(0, pair_ty), local(1, pair_ty)],
        temps: vec![temp(0, pair_ty), temp(1, pair_ty)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Struct(pair_def),
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: sym_v,
                            value: MirOperand::Constant(MirConstant::Int(100)),
                        }]),
                        ty: pair_ty,
                    },
                }),
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::temp(MirTempId(0))),
                    pair_ty,
                ),
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Struct(pair_def),
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: sym_v,
                            value: MirOperand::Constant(MirConstant::Int(200)),
                        }]),
                        ty: pair_ty,
                    },
                }),
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    Some(MirPlace::temp(MirTempId(1))),
                    pair_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: pair_ty,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let entry = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: Vec::new(),
        locals: vec![
            local(0, conv_ty),
            local(1, list_str),
            local(2, conv_ty),
            local(3, list_f64),
            local(4, conv_ty),
            local(5, list_i32),
            local(6, conv_ty),
            local(7, list_pair),
            local(8, pair_ty),
            local(9, pair_ty),
        ],
        temps: vec![
            temp(0, str_ty),
            temp(1, str_ty),
            temp(2, f64_ty),
            temp(3, f64_ty),
            temp(4, i32_ty),
            temp(5, i32_ty),
            temp(6, int_ty),
            temp(7, int_ty),
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                // bad:strs -> list<string>
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_strs))],
                    Some(MirPlace::local(MirLocalId(0))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_str),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(1))),
                    list_str,
                ),
                index_read(MirPlace::temp(MirTempId(0)), 0, 1, 0, str_ty),
                index_read(MirPlace::temp(MirTempId(1)), 1, 1, 1, str_ty),
                print_val(MirOperand::Temp(MirTempId(0)), vacuum),
                print_val(MirOperand::Temp(MirTempId(1)), vacuum),
                // bad:f64s -> list<f64>
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_f64s))],
                    Some(MirPlace::local(MirLocalId(2))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_f64),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    Some(MirPlace::local(MirLocalId(3))),
                    list_f64,
                ),
                index_read(MirPlace::temp(MirTempId(2)), 2, 3, 0, f64_ty),
                index_read(MirPlace::temp(MirTempId(3)), 3, 3, 1, f64_ty),
                print_val(MirOperand::Temp(MirTempId(2)), vacuum),
                print_val(MirOperand::Temp(MirTempId(3)), vacuum),
                // bad:i32s("tag") -> list<i32>
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_i32s))],
                    Some(MirPlace::local(MirLocalId(4))),
                    conv_ty,
                ),
                rt(
                    MirIntrinsic::ChannelSetOpener,
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(4))),
                        MirOperand::Constant(MirConstant::String(sym_tag)),
                    ],
                    None,
                    vacuum,
                ),
                rt(
                    convert(conv_ty, list_i32),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(4)))],
                    Some(MirPlace::local(MirLocalId(5))),
                    list_i32,
                ),
                index_read(MirPlace::temp(MirTempId(4)), 4, 5, 0, i32_ty),
                index_read(MirPlace::temp(MirTempId(5)), 5, 5, 1, i32_ty),
                print_val(MirOperand::Temp(MirTempId(4)), vacuum),
                print_val(MirOperand::Temp(MirTempId(5)), vacuum),
                // bad:recs -> list<Pair>
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_recs))],
                    Some(MirPlace::local(MirLocalId(6))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_pair),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(6)))],
                    Some(MirPlace::local(MirLocalId(7))),
                    list_pair,
                ),
                index_read(MirPlace::local(MirLocalId(8)), 6, 7, 0, pair_ty),
                index_read(MirPlace::local(MirLocalId(9)), 7, 7, 1, pair_ty),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(6)),
                    value: MirValue {
                        id: MirValueId(8),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(8)),
                            projections: vec![MirProjection::Field(sym_v)],
                        })),
                        ty: int_ty,
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(7)),
                    value: MirValue {
                        id: MirValueId(9),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(9)),
                            projections: vec![MirProjection::Field(sym_v)],
                        })),
                        ty: int_ty,
                        span: span(),
                    },
                }),
                print_val(MirOperand::Temp(MirTempId(6)), vacuum),
                print_val(MirOperand::Temp(MirTempId(7)), vacuum),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![entry, gen_strs, gen_f64s, gen_i32s, gen_recs],
    };
    let output = run_jit(&program, &types, &structs, &interner);
    assert_eq!(
        output,
        ["a", "b", "1.5", "-2.25", "tag", "10", "20", "100", "200"]
    );
}

#[test]
fn regression_single_turn_int_string_void_and_int_generator_routes_retain_behavior() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let list_int = MirType::semantic(types.array(int_ty.semantic_id()));
    let conv_ty = MirType::semantic(types.intern(Type::Struct(DefId(90))));

    let route_int = interner.intern("reg:int");
    let route_str = interner.intern("reg:str");
    let route_void = interner.intern("reg:void");
    let route_ints = interner.intern("reg:ints");
    let sym_salve = interner.intern("salve");

    let mut structs = StructMeta::default();
    for (route, id) in [
        ("reg:int", MirFunctionId(1)),
        ("reg:str", MirFunctionId(2)),
        ("reg:void", MirFunctionId(3)),
        ("reg:ints", MirFunctionId(4)),
    ] {
        structs.handler_routes.insert(route.to_owned());
        structs.handler_targets.insert(route.to_owned(), id);
    }

    let fn_int = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, int_ty)],
        temps: vec![temp(0, int_ty)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(2)),
                    },
                    ty: int_ty,
                    span: span(),
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let fn_str = MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(2)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::String(
                    sym_salve,
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: str_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let fn_void = MirFunction {
        id: MirFunctionId(3),
        source: Some(DefId(3)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![print_val(
                MirOperand::Constant(MirConstant::Int(99)),
                vacuum,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let gen_ints = MirFunction {
        id: MirFunctionId(4),
        source: Some(DefId(4)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![temp(0, int_ty), temp(1, int_ty)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(MirConstant::Int(7))],
                    Some(MirPlace::temp(MirTempId(0))),
                    int_ty,
                ),
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(MirConstant::Int(8))],
                    Some(MirPlace::temp(MirTempId(1))),
                    int_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let entry = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: Vec::new(),
        locals: vec![
            local(0, conv_ty),
            local(1, conv_ty),
            local(2, conv_ty),
            local(3, conv_ty),
            local(4, list_int),
        ],
        temps: vec![
            temp(0, int_ty),
            temp(1, str_ty),
            temp(2, int_ty),
            temp(3, int_ty),
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_int))],
                    Some(MirPlace::local(MirLocalId(0))),
                    conv_ty,
                ),
                rt(
                    MirIntrinsic::ChannelSetOpener,
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(21)),
                    ],
                    None,
                    vacuum,
                ),
                rt(
                    convert(conv_ty, int_ty),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::temp(MirTempId(0))),
                    int_ty,
                ),
                print_val(MirOperand::Temp(MirTempId(0)), vacuum),
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_str))],
                    Some(MirPlace::local(MirLocalId(1))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, str_ty),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    Some(MirPlace::temp(MirTempId(1))),
                    str_ty,
                ),
                print_val(MirOperand::Temp(MirTempId(1)), vacuum),
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_void))],
                    Some(MirPlace::local(MirLocalId(2))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, vacuum),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    None,
                    vacuum,
                ),
                rt(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route_ints))],
                    Some(MirPlace::local(MirLocalId(3))),
                    conv_ty,
                ),
                rt(
                    convert(conv_ty, list_int),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(3)))],
                    Some(MirPlace::local(MirLocalId(4))),
                    list_int,
                ),
                index_read(MirPlace::temp(MirTempId(2)), 0, 4, 0, int_ty),
                index_read(MirPlace::temp(MirTempId(3)), 1, 4, 1, int_ty),
                print_val(MirOperand::Temp(MirTempId(2)), vacuum),
                print_val(MirOperand::Temp(MirTempId(3)), vacuum),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![entry, fn_int, fn_str, fn_void, gen_ints],
    };
    let output = run_jit(&program, &types, &structs, &interner);
    assert_eq!(output, ["42", "salve", "99", "7", "8"]);
    assert_eq!(STACKLESS_STARTS.load(Ordering::SeqCst), 1);
}

#[test]
fn generator_string_f64_i32_routes_deliver_frames_via_receive_and_complete() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let f64_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let conv_ty = MirType::semantic(types.intern(Type::Struct(DefId(90))));
    let sym_data = interner.intern("data");

    let frame_str_def = DefId(92);
    let frame_f64_def = DefId(93);
    let frame_i32_def = DefId(94);
    let frame_str_id = types.intern(Type::Struct(frame_str_def));
    let frame_f64_id = types.intern(Type::Struct(frame_f64_def));
    let frame_i32_id = types.intern(Type::Struct(frame_i32_def));
    let opt_frame_str = MirType::semantic(types.option(frame_str_id));
    let opt_frame_f64 = MirType::semantic(types.option(frame_f64_id));
    let opt_frame_i32 = MirType::semantic(types.option(frame_i32_id));

    let route_str = interner.intern("recv:str");
    let route_f64 = interner.intern("recv:f64");
    let route_i32 = interner.intern("recv:i32");
    let sym_x = interner.intern("x");
    let sym_y = interner.intern("y");

    let mut structs = StructMeta::default();
    for (def, ty) in [
        (frame_str_def, str_ty),
        (frame_f64_def, f64_ty),
        (frame_i32_def, i32_ty),
    ] {
        structs.names.insert(def, "Frame".to_owned());
        structs.order.insert(def, vec![sym_data]);
        structs.fields.entry(def).or_default().insert(sym_data, ty);
    }
    for (route, id) in [
        ("recv:str", MirFunctionId(1)),
        ("recv:f64", MirFunctionId(2)),
        ("recv:i32", MirFunctionId(3)),
    ] {
        structs.handler_routes.insert(route.to_owned());
        structs.handler_targets.insert(route.to_owned(), id);
    }

    let make_gen = |id: u32, ret: MirType, vals: [MirConstant; 2]| MirFunction {
        id: MirFunctionId(id),
        source: Some(DefId(id)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![temp(0, ret), temp(1, ret)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(vals[0].clone())],
                    Some(MirPlace::temp(MirTempId(0))),
                    ret,
                ),
                rt(
                    MirIntrinsic::Suspend,
                    vec![MirOperand::Constant(vals[1].clone())],
                    Some(MirPlace::temp(MirTempId(1))),
                    ret,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: ret,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let gen_str = make_gen(
        1,
        str_ty,
        [MirConstant::String(sym_x), MirConstant::String(sym_y)],
    );
    let gen_f64 = make_gen(
        2,
        f64_ty,
        [MirConstant::Float(3.5), MirConstant::Float(4.5)],
    );
    let gen_i32 = make_gen(3, i32_ty, [MirConstant::Int(-5), MirConstant::Int(12)]);

    // Pull two frames + one exhaustion receive from each route, printing each payload.
    let mut statements = Vec::new();
    let mut next_vid = 0_u32;
    let specs = [
        (
            0_u32,
            route_str,
            frame_str_def,
            frame_str_id,
            opt_frame_str,
            str_ty,
            0_u32,
        ),
        (
            1_u32,
            route_f64,
            frame_f64_def,
            frame_f64_id,
            opt_frame_f64,
            f64_ty,
            6_u32,
        ),
        (
            2_u32,
            route_i32,
            frame_i32_def,
            frame_i32_id,
            opt_frame_i32,
            i32_ty,
            12_u32,
        ),
    ];
    let mut temps = Vec::new();
    for (chan_local, route, frame_def, frame_id, opt_ty, data_ty, base_t) in specs {
        let frame_ty = MirType::semantic(frame_id);
        temps.extend([
            temp(base_t, opt_ty),
            temp(base_t + 1, frame_ty),
            temp(base_t + 2, data_ty),
            temp(base_t + 3, opt_ty),
            temp(base_t + 4, frame_ty),
            temp(base_t + 5, data_ty),
        ]);
        statements.push(rt(
            MirIntrinsic::ChannelOpen,
            vec![MirOperand::Constant(MirConstant::String(route))],
            Some(MirPlace::local(MirLocalId(chan_local))),
            conv_ty,
        ));
        for step in 0_u32..2 {
            let opt_t = base_t + step * 3;
            let frame_t = opt_t + 1;
            let data_t = opt_t + 2;
            statements.push(rt(
                MirIntrinsic::Channel(MirSermoOp::Receive { frame: frame_def }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(chan_local)))],
                Some(MirPlace::temp(MirTempId(opt_t))),
                opt_ty,
            ));
            statements.push(stmt(MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(frame_t)),
                value: MirValue {
                    id: MirValueId(next_vid),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(opt_t))),
                    ty: frame_ty,
                    span: span(),
                },
            }));
            next_vid += 1;
            statements.push(stmt(MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(data_t)),
                value: MirValue {
                    id: MirValueId(next_vid),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Temp(MirTempId(frame_t)),
                        projections: vec![MirProjection::Field(sym_data)],
                    })),
                    ty: data_ty,
                    span: span(),
                },
            }));
            next_vid += 1;
            statements.push(print_val(MirOperand::Temp(MirTempId(data_t)), vacuum));
        }
        // Third receive observes normal generator completion (exhausted -> none).
        statements.push(rt(
            MirIntrinsic::Channel(MirSermoOp::Receive { frame: frame_def }),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(chan_local)))],
            Some(MirPlace::temp(MirTempId(base_t))),
            opt_ty,
        ));
    }

    let entry = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: Vec::new(),
        locals: vec![local(0, conv_ty), local(1, conv_ty), local(2, conv_ty)],
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![entry, gen_str, gen_f64, gen_i32],
    };
    let output = run_jit(&program, &types, &structs, &interner);
    assert_eq!(output, ["x", "y", "3.5", "4.5", "-5", "12"]);
}
