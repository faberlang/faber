//! Shared in-process CLIF JIT test harness for `radix-mir-lower` tests.
//!
//! Provides a minimal host implementing the `radix_mir_clif::abi` runtime
//! callbacks (display tokens, text/list/record/option carriers, parameterized
//! floats, decimals, complex numbers, fault messages, stepped generator
//! producers, and trap capture) without depending on `runtime/clif`.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use handroll::Rational;
use handroll::binary_rational::BinaryImport;
use radix_hir::{HirExpression, HirExpressionKind};
use radix_lexer::Interner;
use radix_mir::{MirFunctionId, ValidatedMir};
use radix_mir_clif::abi;
use radix_runtime_contract::clif_shapes::{
    FaberClifListCell, FaberClifListHeader, FaberClifRecordField, FaberClifRecordHeader,
};
use radix_runtime_contract::display::{display_bivalens, display_fractus};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_runtime_contract::trap::Trap;
use radix_semantic::{Resolver, SymbolKind};
use radix_types::{FloatFormat, complex_math};

const F64_PACKED_FMT: i32 = (1 << 16) | (11 << 8) | 52;

#[repr(C)]
struct JitOptCell {
    tag: i32,
    bits: i64,
}

#[repr(C)]
struct JitComplex {
    re: f64,
    im: f64,
    narrow: u8,
}

#[repr(C)]
struct JitRecord {
    header: FaberClifRecordHeader,
    backing: Vec<FaberClifRecordField>,
    name: String,
    variant: bool,
}

impl JitRecord {
    fn new_boxed(name: String, variant: bool) -> Box<Self> {
        let mut rec = Box::new(Self {
            header: FaberClifRecordHeader { fields: std::ptr::null_mut(), len: 0, capacity: 0 },
            backing: Vec::new(),
            name,
            variant,
        });
        rec.sync();
        rec
    }

    fn sync(&mut self) {
        self.header.fields = self.backing.as_mut_ptr();
        self.header.len = self.backing.len();
        self.header.capacity = self.backing.capacity();
    }
}

#[repr(C)]
struct JitList {
    header: FaberClifListHeader,
    backing: Vec<FaberClifListCell>,
}

impl JitList {
    fn new_boxed() -> Box<Self> {
        let mut list = Box::new(Self {
            header: FaberClifListHeader {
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
        list
    }

    fn sync(&mut self) {
        self.header.items = self.backing.as_mut_ptr();
        self.header.len = self.backing.len();
        self.header.capacity = self.backing.capacity();
    }
}

#[derive(Clone)]
struct JitDecimal {
    value: Rational,
}

enum ProducerOutcome {
    Yield(i64),
    Done,
    Error(i64),
}

struct ProducerEntry {
    resume: SyncSender<()>,
    outcome: Receiver<ProducerOutcome>,
    join: Option<JoinHandle<()>>,
}

struct ProducerSide {
    resume: Receiver<()>,
    deliver: SyncSender<ProducerOutcome>,
}

thread_local! {
    static PRODUCER_SIDE: RefCell<Option<ProducerSide>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);
// SAFETY: producer bodies only access their environment and synchronized host mutexes.
unsafe impl Send for SendPtr {}

type ProducerBody = unsafe extern "C" fn(*mut c_void) -> i64;

struct JitHostInner {
    tokens: DisplayTokens,
    stdout_lines: Vec<String>,
    texts: Vec<Box<[u64]>>,
    opts: Vec<Box<JitOptCell>>,
    records: Vec<Box<JitRecord>>,
    lists: Vec<Box<JitList>>,
    decimals: Vec<Box<JitDecimal>>,
    integers: Vec<Box<radix_types::Magnus>>,
    complexes: Vec<Box<JitComplex>>,
    instants: Vec<Box<radix_runtime_contract::instans::Instans>>,
    producers: Vec<Option<ProducerEntry>>,
}

impl Default for JitHostInner {
    fn default() -> Self {
        Self {
            tokens: DisplayTokens {
                true_: "true".to_owned(),
                false_: "false".to_owned(),
                none: "none".to_owned(),
                tuple: "tuple".to_owned(),
            },
            stdout_lines: Vec::new(),
            texts: Vec::new(),
            opts: Vec::new(),
            records: Vec::new(),
            lists: Vec::new(),
            decimals: Vec::new(),
            integers: Vec::new(),
            complexes: Vec::new(),
            instants: Vec::new(),
            producers: Vec::new(),
        }
    }
}

impl JitHostInner {
    fn alloc_text(&mut self, bytes: &[u8]) -> *const u8 {
        let mut storage = vec![0u64; (8 + bytes.len()).div_ceil(8)].into_boxed_slice();
        let ptr = storage.as_mut_ptr().cast::<u8>();
        // SAFETY: `storage` has space for the i64 length header plus payload bytes.
        unsafe {
            ptr.cast::<i64>().write(i64::try_from(bytes.len()).unwrap());
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(8), bytes.len());
        }
        self.texts.push(storage);
        ptr
    }

    fn alloc_opt(&mut self, tag: i32, bits: i64) -> *mut c_void {
        let mut cell = Box::new(JitOptCell { tag, bits });
        let ptr: *mut JitOptCell = &raw mut *cell;
        self.opts.push(cell);
        ptr.cast()
    }

    fn alloc_decimal(&mut self, value: Rational) -> *mut c_void {
        let mut dec = Box::new(JitDecimal { value });
        let ptr: *mut JitDecimal = &raw mut *dec;
        self.decimals.push(dec);
        ptr.cast()
    }

    fn alloc_integer(&mut self, value: radix_types::Magnus) -> *const u8 {
        let mut integer = Box::new(value);
        let ptr = (&raw mut *integer).cast::<u8>();
        self.integers.push(integer);
        ptr
    }

    fn alloc_complex(&mut self, re: f64, im: f64, packed_fmt: i32) -> *mut c_void {
        let fmt = unpack_format(packed_fmt);
        let (re, im) = complex_math::round_pair(re, im, fmt);
        let narrow = u8::from(packed_fmt != F64_PACKED_FMT);
        let mut cell = Box::new(JitComplex { re, im, narrow });
        let ptr: *mut JitComplex = &raw mut *cell;
        self.complexes.push(cell);
        ptr.cast()
    }
}

pub(crate) struct ClifJitHost {
    inner: Mutex<JitHostInner>,
}

impl Default for ClifJitHost {
    fn default() -> Self {
        Self { inner: Mutex::new(JitHostInner::default()) }
    }
}

impl ClifJitHost {
    pub(crate) fn stdout_lines(&self) -> Vec<String> {
        self.inner.lock().unwrap().stdout_lines.clone()
    }
}

fn unpack_format(packed: i32) -> FloatFormat {
    let raw = packed.cast_unsigned();
    let signed = ((raw >> 16) & 1) != 0;
    let exp_bits = ((raw >> 8) & 0xFF) as u8;
    let mant_bits = (raw & 0xFF) as u8;
    FloatFormat::new(signed, exp_bits, mant_bits).expect("valid packed FloatFormat")
}

unsafe fn read_clif_text(ptr: *const u8) -> String {
    assert!(!ptr.is_null(), "null CLIF text handle");
    // SAFETY: CLIF text handles store an i64 byte length followed by UTF-8 bytes.
    let len = usize::try_from(unsafe { *ptr.cast::<i64>() }).expect("non-negative text len");
    let bytes = unsafe { std::slice::from_raw_parts(ptr.add(8), len) };
    String::from_utf8(bytes.to_vec()).expect("valid UTF-8 CLIF text")
}

unsafe fn read_raw_utf8(ptr: *const u8, len: i64) -> String {
    let count = usize::try_from(len).unwrap_or(0);
    if count == 0 || ptr.is_null() {
        return String::new();
    }
    // SAFETY: caller supplies a valid byte slice of `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, count) };
    String::from_utf8_lossy(bytes).into_owned()
}

fn format_float(value: f64, narrow: bool) -> String {
    if narrow {
        #[expect(clippy::cast_possible_truncation)]
        let s = format!("{}", value as f32);
        let integral = s
            .chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == '+');
        if integral { format!("{s}.0") } else { s }
    } else {
        display_fractus(value)
    }
}

fn format_complex(c: &JitComplex) -> String {
    let narrow = c.narrow != 0;
    let re_s = format_float(c.re, narrow);
    if c.im.is_sign_negative() && !c.im.is_nan() {
        let im_s = format_float(c.im.abs(), narrow);
        format!("{re_s} - {im_s}i")
    } else {
        let im_s = format_float(c.im, narrow);
        format!("{re_s} + {im_s}i")
    }
}

fn format_decimal(value: &Rational) -> String {
    let Some(scaled) = value.to_scaled_i64(8) else {
        return format!("{}/{}", value.numerator(), value.denominator());
    };
    let neg = scaled < 0;
    let abs = i128::from(scaled).abs();
    let whole = abs / 100_000_000;
    let frac = abs % 100_000_000;
    let sign = if neg { "-" } else { "" };
    if frac == 0 {
        format!("{sign}{whole}.0")
    } else {
        let mut frac_str = format!("{frac:08}");
        while frac_str.ends_with('0') && frac_str.len() > 1 {
            frac_str.pop();
        }
        format!("{sign}{whole}.{frac_str}")
    }
}

unsafe fn handle_trap(_: *mut ClifJitHost, message: &str) -> ! {
    panic!("unexpected CLIF JIT trap: {message}");
}

unsafe extern "C" fn set_display_tokens(
    host: *mut ClifJitHost,
    t_ptr: *const u8,
    t_len: i64,
    f_ptr: *const u8,
    f_len: i64,
    n_ptr: *const u8,
    n_len: i64,
    u_ptr: *const u8,
    u_len: i64,
) {
    // SAFETY: JIT passes a live host and valid UTF-8 static slices.
    let mut inner = unsafe { &*host }.inner.lock().unwrap();
    inner.tokens = DisplayTokens {
        true_: unsafe { read_raw_utf8(t_ptr, t_len) },
        false_: unsafe { read_raw_utf8(f_ptr, f_len) },
        none: unsafe { read_raw_utf8(n_ptr, n_len) },
        tuple: unsafe { read_raw_utf8(u_ptr, u_len) },
    };
}

extern "C" fn call_boundary(_: *mut ClifJitHost) {}

unsafe extern "C" fn console_open(_: *mut ClifJitHost, ptr: *const u8, len: i64) -> i64 {
    assert_eq!(unsafe { std::slice::from_raw_parts(ptr, len as usize) }, b"consolum:dic");
    1
}
unsafe extern "C" fn console_send(host: *mut ClifJitHost, handle: i64, tag: i32, bits: i64) -> i8 {
    assert_eq!(handle, 1);
    assert_eq!(i64::from(tag), abi::TAG_TEXT);
    let text = unsafe { read_clif_text(bits as *const u8) };
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .stdout_lines
        .push(text);
    1
}

unsafe extern "C" fn text_from_i64(host: *mut ClifJitHost, value: i64) -> *const u8 {
    // SAFETY: JIT passes a live host.
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(value.to_string().as_bytes())
}

unsafe extern "C" fn text_from_f64(host: *mut ClifJitHost, value: f64, narrow: i32) -> *const u8 {
    let text = format_float(value, narrow != 0);
    // SAFETY: JIT passes a live host.
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(text.as_bytes())
}

unsafe extern "C" fn text_from_bool(host: *mut ClifJitHost, value: i8) -> *const u8 {
    // SAFETY: JIT passes a live host.
    let mut inner = unsafe { &*host }.inner.lock().unwrap();
    let text = display_bivalens(value != 0, &inner.tokens).to_owned();
    inner.alloc_text(text.as_bytes())
}

unsafe extern "C" fn text_from_wide(host: *mut ClifJitHost, lo: i64, hi: i64) -> *const u8 {
    let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
    // SAFETY: JIT passes a live host.
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(val.to_string().as_bytes())
}

unsafe extern "C" fn text_concat(host: *mut ClifJitHost, left: *const u8, right: *const u8) -> *const u8 {
    // SAFETY: JIT passes two valid CLIF text handles.
    let mut out = unsafe { read_clif_text(left) };
    out.push_str(&unsafe { read_clif_text(right) });
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(out.as_bytes())
}

unsafe extern "C" fn text_join(host: *mut ClifJitHost, count: i64, parts: *const *const u8) -> *const u8 {
    // SAFETY: JIT passes `count` live CLIF text handles.
    let handles = unsafe { std::slice::from_raw_parts(parts, usize::try_from(count).unwrap()) };
    let mut out = String::new();
    for &handle in handles {
        out.push_str(&unsafe { read_clif_text(handle) });
    }
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(out.as_bytes())
}

unsafe extern "C" fn text_eq(_: *mut ClifJitHost, a: *const u8, b: *const u8) -> i8 {
    // SAFETY: JIT passes two valid CLIF text handles.
    i8::from(unsafe { read_clif_text(a) } == unsafe { read_clif_text(b) })
}

unsafe extern "C" fn opt_some(host: *mut ClifJitHost, tag: i32, bits: i64) -> *mut c_void {
    // SAFETY: JIT passes a live host.
    unsafe { &*host }.inner.lock().unwrap().alloc_opt(tag, bits)
}

unsafe extern "C" fn opt_bits(_: *mut ClifJitHost, opt: *const c_void) -> i64 {
    assert!(!opt.is_null(), "opt_bits on none");
    // SAFETY: non-null opt came from `opt_some`.
    unsafe { (*opt.cast::<JitOptCell>()).bits }
}

unsafe extern "C" fn opt_bits_or(_: *mut ClifJitHost, opt: *const c_void, fallback: i64) -> i64 {
    if opt.is_null() {
        return fallback;
    }
    // SAFETY: non-null opt came from `opt_some`.
    unsafe { (*opt.cast::<JitOptCell>()).bits }
}

unsafe extern "C" fn text_from_union(host: *mut ClifJitHost, opt: *const c_void, _: i32) -> *const u8 {
    assert!(!opt.is_null(), "expected a present union");
    let cell = unsafe { &*opt.cast::<JitOptCell>() };
    if i64::from(cell.tag) == abi::TAG_TEXT {
        return cell.bits as *const u8;
    }
    if i64::from(cell.tag) == abi::TAG_STRUCT {
        return unsafe { fault_record_message(host, cell.bits as *const c_void) };
    }
    panic!("unsupported union tag {}", cell.tag);
}

unsafe extern "C" fn union_has_tag(_: *mut ClifJitHost, opt: *const c_void, tag: i32) -> i8 {
    if opt.is_null() {
        return 0;
    }
    // SAFETY: non-null opt came from `opt_some`.
    i8::from(unsafe { (*opt.cast::<JitOptCell>()).tag } == tag)
}

unsafe extern "C" fn record_new(host: *mut ClifJitHost, name: *const u8, variant: i32) -> *mut c_void {
    // SAFETY: JIT passes a live host and CLIF text name handle.
    let name_str = unsafe { read_clif_text(name) };
    let mut rec = JitRecord::new_boxed(name_str, variant != 0);
    let ptr: *mut JitRecord = &raw mut *rec;
    unsafe { &*host }.inner.lock().unwrap().records.push(rec);
    ptr.cast()
}

unsafe extern "C" fn record_new_wide(
    host: *mut ClifJitHost,
    name: *const u8,
    variant: i32,
    _field_capacity: i64,
    _wide_words: i64,
) -> *mut c_void {
    // SAFETY: forwards to `record_new` with the same live host and text handle.
    unsafe { record_new(host, name, variant) }
}

unsafe extern "C" fn record_set(
    _: *mut ClifJitHost,
    record: *mut c_void,
    index: i64,
    field_name: *const u8,
    tag: i32,
    bits: i64,
) {
    // SAFETY: record came from `record_new`.
    let rec = unsafe { &mut *record.cast::<JitRecord>() };
    let idx = usize::try_from(index.max(0)).unwrap();
    if rec.backing.len() <= idx {
        rec.backing.resize(
            idx + 1,
            FaberClifRecordField { name: field_name, tag: 0, initialized: 0, bits: 0 },
        );
    }
    rec.backing[idx] = FaberClifRecordField { name: field_name, tag, initialized: 1, bits };
    rec.sync();
}

unsafe extern "C" fn record_get(_: *mut ClifJitHost, record: *const c_void, index: i64) -> i64 {
    // SAFETY: record came from `record_new`.
    let rec = unsafe { &*record.cast::<JitRecord>() };
    let Ok(idx) = usize::try_from(index) else {
        return 0;
    };
    rec.backing.get(idx).map_or(0, |f| f.bits)
}

unsafe extern "C" fn record_is_named(
    _: *mut ClifJitHost,
    record: *const c_void,
    expected: *const u8,
    variant: i32,
) -> i8 {
    if record.is_null() {
        return 0;
    }
    // SAFETY: record came from `record_new`, expected is a CLIF text handle.
    let rec = unsafe { &*record.cast::<JitRecord>() };
    let want = unsafe { read_clif_text(expected) };
    i8::from(rec.variant == (variant != 0) && (rec.name == want || rec.name.starts_with(&format!("{want}."))))
}

unsafe extern "C" fn union_is_struct(host: *mut ClifJitHost, opt: *const c_void, expected: *const u8) -> i8 {
    if opt.is_null() {
        return 0;
    }
    // SAFETY: opt came from `opt_some`.
    let cell = unsafe { &*opt.cast::<JitOptCell>() };
    if i64::from(cell.tag) != abi::TAG_STRUCT {
        return 0;
    }
    unsafe { record_is_named(host, cell.bits as *const c_void, expected, 0) }
}

unsafe extern "C" fn union_is_variant(host: *mut ClifJitHost, opt: *const c_void, expected: *const u8) -> i8 {
    if opt.is_null() {
        return 0;
    }
    // SAFETY: opt came from `opt_some`.
    let cell = unsafe { &*opt.cast::<JitOptCell>() };
    if i64::from(cell.tag) != abi::TAG_STRUCT {
        return 0;
    }
    unsafe { record_is_named(host, cell.bits as *const c_void, expected, 1) }
}

unsafe extern "C" fn fault_record_message(host: *mut ClifJitHost, record: *const c_void) -> *const u8 {
    if record.is_null() {
        return std::ptr::null();
    }
    // SAFETY: record came from `record_new`.
    let rec = unsafe { &*record.cast::<JitRecord>() };
    let Some((family, variant)) = rec.variant.then(|| rec.name.split_once('.')).flatten() else {
        return std::ptr::null();
    };
    let field_text = |key: &str| -> String {
        for field in &rec.backing {
            if field.initialized != 0
                && !field.name.is_null()
                && unsafe { read_clif_text(field.name) } == key
                && i64::from(field.tag) == abi::TAG_TEXT
            {
                return unsafe { read_clif_text(field.bits as *const u8) };
            }
        }
        String::new()
    };
    let from = field_text("from");
    let to = field_text("to");
    Trap::carrier_text(family, variant, &from, &to).map_or(std::ptr::null(), |text| {
        // SAFETY: JIT passes a live host.
        unsafe { &*host }
            .inner
            .lock()
            .unwrap()
            .alloc_text(text.as_bytes())
    })
}

unsafe extern "C" fn list_new(host: *mut ClifJitHost) -> *mut c_void {
    let mut list = JitList::new_boxed();
    let ptr: *mut JitList = &raw mut *list;
    // SAFETY: JIT passes a live host.
    unsafe { &*host }.inner.lock().unwrap().lists.push(list);
    ptr.cast()
}

unsafe extern "C" fn list_push(_: *mut ClifJitHost, list: *mut c_void, tag: i32, bits: i64) {
    // SAFETY: list came from `list_new`.
    let list = unsafe { &mut *list.cast::<JitList>() };
    list.backing.push(FaberClifListCell { tag, _pad: 0, bits });
    list.sync();
}

unsafe extern "C" fn list_get(_: *mut ClifJitHost, list: *const c_void, index: i64) -> i64 {
    // SAFETY: list came from `list_new`.
    let list = unsafe { &*list.cast::<JitList>() };
    list.backing[usize::try_from(index).expect("non-negative index")].bits
}

unsafe extern "C" fn list_set(_: *mut ClifJitHost, list: *mut c_void, index: i64, tag: i32, bits: i64) {
    // SAFETY: list came from `list_new`.
    let list = unsafe { &mut *list.cast::<JitList>() };
    let idx = usize::try_from(index).expect("non-negative index");
    list.backing[idx] = FaberClifListCell { tag, _pad: 0, bits };
    list.sync();
}

unsafe extern "C" fn list_len(_: *mut ClifJitHost, list: *const c_void) -> i64 {
    // SAFETY: list came from `list_new`.
    let list = unsafe { &*list.cast::<JitList>() };
    i64::try_from(list.backing.len()).unwrap_or(i64::MAX)
}

unsafe fn jit_cell_eq(tag: i32, left: i64, right: i64) -> bool {
    let wide = i64::from(tag);
    if wide == abi::TAG_LIST || wide == abi::TAG_TUPLE {
        // SAFETY: nested list/tuple payloads are live `JitList` pointers.
        return unsafe { list_eq(std::ptr::null_mut(), left as *const c_void, right as *const c_void) } != 0;
    }
    if wide == abi::TAG_INF {
        // SAFETY: `TAG_INF` payloads are live `Magnus` handles owned by the JIT host.
        return unsafe { inf_compare(std::ptr::null_mut(), left as *const u8, right as *const u8) } == 0;
    }
    if wide == abi::TAG_STRUCT {
        if left == right {
            return true;
        }
        if left == 0 || right == 0 {
            return false;
        }
        // SAFETY: both pointers came from `record_new`.
        let (l, r) = unsafe { (&*(left as *const JitRecord), &*(right as *const JitRecord)) };
        return l.backing.len() == r.backing.len()
            && l.backing
                .iter()
                .zip(&r.backing)
                .all(|(a, b)| a.tag == b.tag && unsafe { jit_cell_eq(a.tag, a.bits, b.bits) });
    }
    left == right
}

unsafe extern "C" fn list_reversed(host: *mut ClifJitHost, list: *const c_void) -> *mut c_void {
    // SAFETY: list came from `list_new`.
    let src = unsafe { &*list.cast::<JitList>() };
    let mut out = JitList::new_boxed();
    out.backing = src.backing.iter().copied().rev().collect();
    out.sync();
    let ptr: *mut JitList = &raw mut *out;
    // SAFETY: JIT passes a live host.
    unsafe { &*host }.inner.lock().unwrap().lists.push(out);
    ptr.cast()
}

unsafe extern "C" fn list_contains(_: *mut ClifJitHost, list: *const c_void, tag: i32, bits: i64) -> i8 {
    // SAFETY: list came from `list_new`.
    let list = unsafe { &*list.cast::<JitList>() };
    i8::from(
        list.backing
            .iter()
            .any(|cell| cell.tag == tag && unsafe { jit_cell_eq(tag, cell.bits, bits) }),
    )
}

unsafe extern "C" fn list_eq(_: *mut ClifJitHost, left: *const c_void, right: *const c_void) -> u8 {
    if left == right {
        return 1;
    }
    if left.is_null() || right.is_null() {
        return 0;
    }
    // SAFETY: both pointers came from `list_new`.
    let (left, right) = unsafe { (&*left.cast::<JitList>(), &*right.cast::<JitList>()) };
    if left.backing.len() != right.backing.len() {
        return 0;
    }
    for (a, b) in left.backing.iter().zip(&right.backing) {
        if a.tag != b.tag || !unsafe { jit_cell_eq(a.tag, a.bits, b.bits) } {
            return 0;
        }
    }
    1
}

extern "C" fn f16_to_bits(_: *mut ClifJitHost, value: f64) -> i64 {
    FloatFormat::new(true, 5, 10)
        .unwrap()
        .encode_f64(value)
        .cast_signed()
}

extern "C" fn f16_from_bits(_: *mut ClifJitHost, pattern: i64) -> f64 {
    FloatFormat::new(true, 5, 10)
        .unwrap()
        .decode_to_f64(pattern.cast_unsigned())
}

extern "C" fn param_float_round(_: *mut ClifJitHost, value: f64, packed: i32) -> f64 {
    unpack_format(packed).round_f64(value)
}

extern "C" fn param_float_saturating_round(_: *mut ClifJitHost, value: f64, packed: i32) -> f64 {
    unpack_format(packed).saturating_round_f64(value)
}

extern "C" fn param_float_to_bits(_: *mut ClifJitHost, value: f64, packed: i32) -> i64 {
    unpack_format(packed).encode_f64(value).cast_signed()
}

extern "C" fn param_float_from_bits(_: *mut ClifJitHost, pattern: i64, packed: i32) -> f64 {
    unpack_format(packed).decode_to_f64(pattern.cast_unsigned())
}

unsafe extern "C" fn dec_stored(host: *mut ClifJitHost, carrier: i64) -> *mut c_void {
    // SAFETY: JIT passes a live host.
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_decimal(Rational::from_scaled_decimal(i128::from(carrier), 8))
}

unsafe extern "C" fn dec_int(host: *mut ClifJitHost, value: i64) -> *mut c_void {
    // SAFETY: JIT passes a live host.
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_decimal(Rational::from_scaled_decimal(i128::from(value), 0))
}

unsafe extern "C" fn dec_compare(_: *mut ClifJitHost, lhs: *const c_void, rhs: *const c_void) -> i32 {
    // SAFETY: pointers came from `alloc_decimal`.
    let a = unsafe { &*lhs.cast::<JitDecimal>() };
    let b = unsafe { &*rhs.cast::<JitDecimal>() };
    match a.value.cmp(&b.value) {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

unsafe extern "C" fn dec_float_compare(_: *mut ClifJitHost, lhs: *const c_void, rhs: f64) -> i32 {
    // SAFETY: pointer came from `alloc_decimal`.
    let a = unsafe { &*lhs.cast::<JitDecimal>() };
    match Rational::from_f64(rhs) {
        BinaryImport::NaN => 2,
        BinaryImport::NegativeInfinity => 1,
        BinaryImport::PositiveInfinity => -1,
        BinaryImport::Finite(b) => match a.value.cmp(&b) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        },
    }
}

unsafe extern "C" fn dec_text(host: *mut ClifJitHost, dec: *const c_void) -> *const u8 {
    // SAFETY: pointer came from `alloc_decimal`.
    let d = unsafe { &*dec.cast::<JitDecimal>() };
    let text = format_decimal(&d.value);
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(text.as_bytes())
}

unsafe extern "C" fn dec_binary(
    host: *mut ClifJitHost,
    lhs: *const c_void,
    rhs: *const c_void,
    op: i32,
) -> *mut c_void {
    // SAFETY: pointers came from `alloc_decimal`.
    let a = unsafe { &*lhs.cast::<JitDecimal>() }.value.clone();
    let b = unsafe { &*rhs.cast::<JitDecimal>() }.value.clone();
    let result = match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a.div_exact(&b).expect("decimal division"),
        4 => a.mod_floor(&b).expect("decimal mod"),
        _ => panic!("unsupported decimal binary op {op}"),
    };
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_decimal(result)
}

unsafe extern "C" fn dec_store(host: *mut ClifJitHost, dec: *const c_void) -> *mut c_void {
    // SAFETY: pointer came from `alloc_decimal`.
    let d = unsafe { &*dec.cast::<JitDecimal>() };
    let Some(scaled) = d.value.to_scaled_i64(8) else {
        return std::ptr::null_mut();
    };
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_decimal(Rational::from_scaled_decimal(i128::from(scaled), 8))
}

// The JIT fixture host models the subset of inf and decimal operations used by
// conversion tests. Handles live in the host until execution completes.
unsafe extern "C" fn inf_int(host: *mut ClifJitHost, value: i64) -> *const u8 {
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_integer(radix_types::Magnus::from_i64(value))
}

unsafe extern "C" fn inf_wide(host: *mut ClifJitHost, lo: i64, hi: i64) -> *const u8 {
    let value = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_integer(radix_types::Magnus::from_i128(value))
}

unsafe extern "C" fn inf_digits(host: *mut ClifJitHost, text: *const u8) -> *const u8 {
    let text = unsafe { read_clif_text(text) };
    let value = radix_types::Magnus::parse_decimal(&text).expect("integer fixture");
    unsafe { &*host }.inner.lock().unwrap().alloc_integer(value)
}

unsafe extern "C" fn inf_text(host: *mut ClifJitHost, integer: *const u8) -> *const u8 {
    let text = unsafe { &*integer.cast::<radix_types::Magnus>() }.to_string();
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(text.as_bytes())
}

unsafe extern "C" fn inf_binary(host: *mut ClifJitHost, left: *const u8, right: *const u8, op: i32) -> *const u8 {
    let a = unsafe { &*left.cast::<radix_types::Magnus>() }.clone();
    let b = unsafe { &*right.cast::<radix_types::Magnus>() }.clone();
    let value = match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a.div_floor(&b).expect("inf div_floor"),
        4 => a.mod_floor(&b).expect("inf mod_floor"),
        5 => a.bit_and(&b),
        6 => a.bit_or(&b),
        7 => a.bit_xor(&b),
        other => panic!("unexpected inf binary op {other}"),
    };
    unsafe { &*host }.inner.lock().unwrap().alloc_integer(value)
}

unsafe extern "C" fn inf_shift(
    host: *mut ClifJitHost,
    value: *const u8,
    count: *const u8,
    direction: i32,
) -> *const u8 {
    let value = unsafe { &*value.cast::<radix_types::Magnus>() };
    let count = unsafe { &*count.cast::<radix_types::Magnus>() };
    assert!(!count.is_negative(), "negative inf shift count");
    let shifted = match direction {
        0 => {
            if value.is_zero() {
                radix_types::Magnus::zero()
            } else {
                let count = count.to_u64().expect("inf shift count too large");
                value
                    .shl_within(count, 1 << 31)
                    .expect("inf left shift exceeded ceiling")
            }
        }
        1 => value.shr(count.to_u64().unwrap_or(u64::MAX)),
        other => panic!("unexpected inf shift direction {other}"),
    };
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_integer(shifted)
}

unsafe extern "C" fn inf_compare(_host: *mut ClifJitHost, left: *const u8, right: *const u8) -> i32 {
    let a = unsafe { &*left.cast::<radix_types::Magnus>() };
    let b = unsafe { &*right.cast::<radix_types::Magnus>() };
    match a.cmp(b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

unsafe extern "C" fn inf_negative(_host: *mut ClifJitHost, value: *const u8) -> i8 {
    i8::from(unsafe { &*value.cast::<radix_types::Magnus>() }.is_negative())
}

unsafe extern "C" fn inf_to_int(_host: *mut ClifJitHost, value: *const u8, low: i64, high: i64) -> i64 {
    let value = unsafe { &*value.cast::<radix_types::Magnus>() };
    match value.to_i64() {
        Some(integer) if integer >= low && integer <= high => {
            PARSE_STATUS_SLOT.set(0);
            integer
        }
        _ => {
            PARSE_STATUS_SLOT.set(6);
            0
        }
    }
}

unsafe extern "C" fn inf_to_u64(_host: *mut ClifJitHost, value: *const u8) -> i64 {
    let value = unsafe { &*value.cast::<radix_types::Magnus>() };
    match value.to_u64() {
        Some(integer) => {
            PARSE_STATUS_SLOT.set(0);
            integer.cast_signed()
        }
        None => {
            PARSE_STATUS_SLOT.set(6);
            0
        }
    }
}

extern "C" fn inf_ref(_: *mut ClifJitHost, _: *const u8) {}

unsafe extern "C" fn dec_from_text(host: *mut ClifJitHost, text: *const u8) -> *mut c_void {
    let source = unsafe { read_clif_text(text) };
    let parsed = source.parse::<i128>();
    let Ok(value) = parsed else {
        PARSE_STATUS_SLOT.set(1);
        return std::ptr::null_mut();
    };
    let decimal = Rational::from_scaled_decimal(value, 0);
    if decimal.to_scaled_i64(8).is_none() {
        PARSE_STATUS_SLOT.set(2);
        return std::ptr::null_mut();
    }
    PARSE_STATUS_SLOT.set(0);
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_decimal(decimal)
}

unsafe extern "C" fn dec_from_float(host: *mut ClifJitHost, value: f64) -> *mut c_void {
    let BinaryImport::Finite(decimal) = Rational::from_f64(value) else {
        PARSE_STATUS_SLOT.set(1);
        return std::ptr::null_mut();
    };
    PARSE_STATUS_SLOT.set(0);
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_decimal(decimal)
}

unsafe extern "C" fn complex_new(host: *mut ClifJitHost, re: f64, im: f64, packed_fmt: i32) -> *mut c_void {
    // SAFETY: JIT passes a live host.
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_complex(re, im, packed_fmt)
}

unsafe extern "C" fn complex_re(_: *mut ClifJitHost, ptr: *const c_void) -> f64 {
    // SAFETY: pointer came from `alloc_complex`.
    unsafe { (*ptr.cast::<JitComplex>()).re }
}

unsafe extern "C" fn complex_im(_: *mut ClifJitHost, ptr: *const c_void) -> f64 {
    // SAFETY: pointer came from `alloc_complex`.
    unsafe { (*ptr.cast::<JitComplex>()).im }
}

unsafe extern "C" fn complex_abs(_: *mut ClifJitHost, ptr: *const c_void, packed_fmt: i32) -> f64 {
    // SAFETY: pointer came from `alloc_complex`.
    let c = unsafe { &*ptr.cast::<JitComplex>() };
    complex_math::abs((c.re, c.im), unpack_format(packed_fmt))
}

unsafe extern "C" fn complex_unary(
    host: *mut ClifJitHost,
    op: i32,
    ptr: *const c_void,
    packed_fmt: i32,
) -> *mut c_void {
    // SAFETY: pointer came from `alloc_complex`.
    let c = unsafe { &*ptr.cast::<JitComplex>() };
    let fmt = unpack_format(packed_fmt);
    let (re, im) = match op {
        0 => complex_math::neg((c.re, c.im), fmt),
        1 => complex_math::conj((c.re, c.im), fmt),
        2 => complex_math::exp((c.re, c.im), fmt),
        3 => complex_math::ln((c.re, c.im), fmt),
        4 => complex_math::sqrt((c.re, c.im), fmt),
        5 => complex_math::sin((c.re, c.im), fmt),
        6 => complex_math::cos((c.re, c.im), fmt),
        _ => (f64::NAN, f64::NAN),
    };
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_complex(re, im, packed_fmt)
}

unsafe extern "C" fn complex_binary(
    host: *mut ClifJitHost,
    op: i32,
    lhs: *const c_void,
    rhs: *const c_void,
    packed_fmt: i32,
) -> *mut c_void {
    // SAFETY: pointers came from `alloc_complex`.
    let a = unsafe { &*lhs.cast::<JitComplex>() };
    let b = unsafe { &*rhs.cast::<JitComplex>() };
    let fmt = unpack_format(packed_fmt);
    let (re, im) = match op {
        0 => complex_math::add((a.re, a.im), (b.re, b.im), fmt),
        1 => complex_math::sub((a.re, a.im), (b.re, b.im), fmt),
        2 => complex_math::mul((a.re, a.im), (b.re, b.im), fmt),
        3 => complex_math::div((a.re, a.im), (b.re, b.im), fmt),
        _ => (f64::NAN, f64::NAN),
    };
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_complex(re, im, packed_fmt)
}

unsafe extern "C" fn complex_cmp(_: *mut ClifJitHost, op: i32, lhs: *const c_void, rhs: *const c_void) -> i8 {
    // SAFETY: pointers came from `alloc_complex`.
    let a = unsafe { &*lhs.cast::<JitComplex>() };
    let b = unsafe { &*rhs.cast::<JitComplex>() };
    let res = match op {
        0 => complex_math::eq((a.re, a.im), (b.re, b.im)),
        1 => !complex_math::eq((a.re, a.im), (b.re, b.im)),
        2 => complex_math::approx_eq((a.re, a.im), (b.re, b.im), 1e-9, 0.0),
        3 => !complex_math::approx_eq((a.re, a.im), (b.re, b.im), 1e-9, 0.0),
        _ => false,
    };
    i8::from(res)
}

unsafe extern "C" fn complex_to_text(host: *mut ClifJitHost, ptr: *const c_void) -> *const u8 {
    // SAFETY: pointer came from `alloc_complex`.
    let text = format_complex(unsafe { &*ptr.cast::<JitComplex>() });
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(text.as_bytes())
}

fn close_producer(entry: ProducerEntry) {
    let ProducerEntry { resume, outcome, join } = entry;
    drop((resume, outcome));
    if let Some(join) = join {
        join.join().expect("producer thread exited cleanly");
    }
}

unsafe extern "C" fn producer_start(host: *mut ClifJitHost, body: Option<ProducerBody>, env: *mut c_void) -> i64 {
    let Some(body) = body else {
        return 0;
    };
    let (resume, resumed) = sync_channel::<()>(0);
    let (deliver, outcome) = sync_channel::<ProducerOutcome>(0);
    let env = SendPtr(env);
    let join = std::thread::spawn(move || {
        let env = env;
        if resumed.recv().is_err() {
            return;
        }
        PRODUCER_SIDE.with(|side| {
            *side.borrow_mut() = Some(ProducerSide { resume: resumed, deliver });
        });
        // SAFETY: generated trampoline and environment from CLIF stepped cursor.
        let code = unsafe { body(env.0) };
        if let Some(side) = PRODUCER_SIDE.with(|side| side.borrow_mut().take()) {
            let result = if code == 0 {
                ProducerOutcome::Done
            } else {
                ProducerOutcome::Error(code)
            };
            let _ = side.deliver.send(result);
        }
    });
    // SAFETY: JIT passes a live host.
    let mut inner = unsafe { &*host }.inner.lock().unwrap();
    inner
        .producers
        .push(Some(ProducerEntry { resume, outcome, join: Some(join) }));
    i64::try_from(inner.producers.len()).unwrap()
}

fn take_producer(host: *mut ClifJitHost, handle: i64) -> Option<(usize, ProducerEntry)> {
    let idx = usize::try_from(handle).ok()?.checked_sub(1)?;
    // SAFETY: JIT passes a live host.
    let mut inner = unsafe { &*host }.inner.lock().unwrap();
    inner
        .producers
        .get_mut(idx)?
        .take()
        .map(|entry| (idx, entry))
}

unsafe extern "C" fn producer_next(host: *mut ClifJitHost, handle: i64, cell: *mut i64) -> i8 {
    let Some((idx, entry)) = take_producer(host, handle) else {
        return 0;
    };
    let outcome = entry
        .resume
        .send(())
        .ok()
        .and_then(|()| entry.outcome.recv().ok());
    match outcome {
        Some(ProducerOutcome::Yield(bits)) => {
            // SAFETY: JIT passes a live host and writable i64 cell.
            unsafe { &*host }.inner.lock().unwrap().producers[idx] = Some(entry);
            unsafe { *cell = bits };
            1
        }
        Some(ProducerOutcome::Error(bits)) => {
            close_producer(entry);
            // SAFETY: cell is a writable i64 stack slot.
            unsafe { *cell = bits };
            -1
        }
        Some(ProducerOutcome::Done) | None => {
            close_producer(entry);
            0
        }
    }
}

unsafe extern "C" fn producer_yield(_: *mut ClifJitHost, value: i64) -> i8 {
    PRODUCER_SIDE.with(|side| {
        let side = side.borrow();
        let Some(side) = side.as_ref() else {
            return 0;
        };
        if side.deliver.send(ProducerOutcome::Yield(value)).is_err() || side.resume.recv().is_err() {
            return -1;
        }
        1
    })
}

unsafe extern "C" fn producer_finish(host: *mut ClifJitHost, handle: i64) {
    if let Some((_, entry)) = take_producer(host, handle) {
        close_producer(entry);
    }
}

unsafe extern "C" fn trap(host: *mut ClifJitHost, ptr: *const u8, len: i64) {
    // SAFETY: JIT passes a live host and valid UTF-8 message slice.
    let msg = unsafe { read_raw_utf8(ptr, len) };
    unsafe { handle_trap(host, &msg) };
}

unsafe extern "C" fn trap_conversion_status(host: *mut ClifJitHost, status: i32) {
    let text = radix_runtime_contract::trap::ConversionTrap::from_status(status).text();
    unsafe { handle_trap(host, &text) };
}

unsafe extern "C" fn trap_store(host: *mut ClifJitHost, value: i64, suffix: *const u8, len: i64, _: i8) {
    // SAFETY: JIT passes a live host and suffix slice.
    let suf = unsafe { read_raw_utf8(suffix, len) };
    unsafe { handle_trap(host, &format!("{value}{suf}")) };
}

unsafe extern "C" fn trap_store_wide(host: *mut ClifJitHost, lo: i64, hi: i64, suffix: *const u8, len: i64, _: i8) {
    let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
    // SAFETY: JIT passes a live host and suffix slice.
    let suf = unsafe { read_raw_utf8(suffix, len) };
    unsafe { handle_trap(host, &format!("{val}{suf}")) };
}

unsafe extern "C" fn trap_float_store(host: *mut ClifJitHost, value: f64, suffix: *const u8, len: i64) {
    // SAFETY: JIT passes a live host and suffix slice.
    let suf = unsafe { read_raw_utf8(suffix, len) };
    unsafe { handle_trap(host, &format!("{value}{suf}")) };
}

unsafe extern "C" fn trap_conversion_fault(host: *mut ClifJitHost, from: *const u8, to: *const u8, _: i8) {
    // SAFETY: JIT passes a live host and text handles.
    let f = unsafe { read_clif_text(from) };
    let t = unsafe { read_clif_text(to) };
    unsafe { handle_trap(host, &format!("conversion fault {f} -> {t}")) };
}

unsafe extern "C" fn abort_text(host: *mut ClifJitHost, ptr: *const u8) {
    // SAFETY: JIT passes a live host and CLIF text handle.
    let msg = unsafe { read_clif_text(ptr) };
    unsafe { handle_trap(host, &msg) };
}

unsafe extern "C" fn wide_div(_: *mut ClifJitHost, a_lo: i64, a_hi: i64, b_lo: i64, b_hi: i64, rem: i32) -> i64 {
    let a = (i128::from(a_hi) << 64) | i128::from(a_lo.cast_unsigned());
    let b = (i128::from(b_hi) << 64) | i128::from(b_lo.cast_unsigned());
    let out = if rem != 0 { a % b } else { a / b };
    WIDE_HI_SLOT.with(|slot| slot.set((out >> 64) as i64));
    out as i64
}

unsafe extern "C" fn wide_mul(_: *mut ClifJitHost, a_lo: i64, a_hi: i64, b_lo: i64, b_hi: i64) -> i64 {
    let a = (i128::from(a_hi) << 64) | i128::from(a_lo.cast_unsigned());
    let b = (i128::from(b_hi) << 64) | i128::from(b_lo.cast_unsigned());
    let out = a.checked_mul(b).expect("wide_mul overflow");
    WIDE_HI_SLOT.with(|slot| slot.set((out >> 64) as i64));
    out as i64
}

thread_local! {
    static WIDE_HI_SLOT: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}

extern "C" fn wide_hi(_: *mut ClifJitHost) -> i64 {
    WIDE_HI_SLOT.with(std::cell::Cell::get)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WideLimbsHeader {
    bits: u16,
    signed: u8,
    is_bits: u8,
    limb_count: u32,
}

unsafe fn write_wide_i128(out: *mut u8, bits: i32, signed: i32, is_bits: i32, value: i128) {
    let bits_u16 = u16::try_from(bits.max(1)).unwrap_or(128);
    let limb_count = usize::from(bits_u16).div_ceil(64);
    let header = WideLimbsHeader {
        bits: bits_u16,
        signed: u8::from(signed != 0),
        is_bits: u8::from(is_bits != 0),
        limb_count: u32::try_from(limb_count).unwrap(),
    };
    let raw = value.cast_unsigned();
    let fill = if signed != 0 && is_bits == 0 && value < 0 {
        u64::MAX
    } else {
        0
    };
    // SAFETY: caller supplies a writable stack slot sized for `header + limb_count * 8`.
    unsafe {
        out.cast::<WideLimbsHeader>().write(header);
        let limbs = out.add(8).cast::<u64>();
        for i in 0..limb_count {
            let word = match i {
                0 => raw as u64,
                1 => (raw >> 64) as u64,
                _ => fill,
            };
            limbs.add(i).write(word);
        }
    }
}

unsafe fn read_wide_i128(ptr: *const u8) -> (WideLimbsHeader, i128) {
    // SAFETY: pointer points to a `WideLimbsHeader` followed by `limb_count` u64 limbs.
    let header = unsafe { *ptr.cast::<WideLimbsHeader>() };
    let limbs = unsafe { std::slice::from_raw_parts(ptr.add(8).cast::<u64>(), header.limb_count as usize) };
    let lo = u128::from(*limbs.first().unwrap_or(&0));
    let hi = u128::from(*limbs.get(1).unwrap_or(&0));
    let mut val = (hi << 64) | lo;
    let bits = u32::from(header.bits);
    if bits < 128 {
        let mask = (1u128 << bits) - 1;
        val &= mask;
        if header.signed != 0 && header.is_bits == 0 && ((val >> (bits - 1)) & 1) != 0 {
            val |= !mask;
        }
    }
    (header, val.cast_signed())
}

unsafe extern "C" fn wide_limbs_from_i64(
    _: *mut ClifJitHost,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let v = if is_bits != 0 {
        i128::from(value.cast_unsigned())
    } else {
        i128::from(value)
    };
    unsafe { write_wide_i128(out, bits, signed, is_bits, v) };
}

unsafe extern "C" fn wide_limbs_from_u64(
    _: *mut ClifJitHost,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    unsafe { write_wide_i128(out, bits, signed, is_bits, i128::from(value.cast_unsigned())) };
}

unsafe extern "C" fn wide_limbs_from_i128(
    _: *mut ClifJitHost,
    out: *mut u8,
    lo: i64,
    hi: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
    unsafe { write_wide_i128(out, bits, signed, is_bits, val) };
}

unsafe extern "C" fn wide_limbs_copy(_: *mut ClifJitHost, dst: *mut u8, src: *const u8, dst_bits: i32) {
    // SAFETY: both pointers reference wide slots formatted with `WideLimbsHeader`.
    let header = unsafe { *src.cast::<WideLimbsHeader>() };
    let bits = if dst_bits == 0 {
        header.bits
    } else {
        u16::try_from(dst_bits).expect("wide bit width")
    };
    let src_limbs = unsafe { std::slice::from_raw_parts(src.add(8).cast::<u64>(), header.limb_count as usize) };
    let dst_count = usize::from(bits).div_ceil(64);
    let out_header = WideLimbsHeader {
        bits,
        signed: header.signed,
        is_bits: header.is_bits,
        limb_count: u32::try_from(dst_count).expect("wide limb count"),
    };
    let fill = if header.signed != 0
        && header.is_bits == 0
        && src_limbs
            .last()
            .is_some_and(|w| (*w >> ((u32::from(header.bits.saturating_sub(1))) % 64)) & 1 != 0)
    {
        u64::MAX
    } else {
        0
    };
    unsafe {
        dst.cast::<WideLimbsHeader>().write(out_header);
        let dst_limbs = std::slice::from_raw_parts_mut(dst.add(8).cast::<u64>(), dst_count);
        for (i, slot) in dst_limbs.iter_mut().enumerate() {
            *slot = src_limbs.get(i).copied().unwrap_or(fill);
        }
    }
}

unsafe extern "C" fn wide_limbs_from_inf(
    host: *mut ClifJitHost,
    out: *mut u8,
    handle: *const u8,
    bits: i32,
    signed: i32,
    policy: i32,
    _trap_ptr: *const u8,
    _trap_len: i64,
) {
    let bits = u16::try_from(bits).expect("wide bit width");
    let is_signed = signed != 0;
    let value = unsafe { &*handle.cast::<radix_types::Magnus>() };
    let limbs = match (policy, is_signed) {
        (1, _) => {
            let wrapped = handroll::wide_limbs::wrap_magnus_to_width(value, bits, is_signed);
            handroll::wide_limbs::limbs_from_magnus_wrapping(&wrapped, bits)
        }
        (_, true) => match handroll::wide_limbs::limbs_from_magnus_signed(value, bits) {
            Some(limbs) => limbs,
            None => unsafe { handle_trap(host, "wide signed conversion overflow") },
        },
        (_, false) => match handroll::wide_limbs::limbs_from_magnus_unsigned(value, bits) {
            Some(limbs) => limbs,
            None => unsafe { handle_trap(host, "wide unsigned conversion overflow") },
        },
    };
    let limb_count = u32::try_from(limbs.len()).expect("wide limb count");
    let header = WideLimbsHeader { bits, signed: u8::from(is_signed), is_bits: 0, limb_count };
    unsafe {
        out.cast::<WideLimbsHeader>().write(header);
        std::ptr::copy_nonoverlapping(limbs.as_ptr(), out.add(8).cast::<u64>(), limbs.len());
    }
}

unsafe extern "C" fn wide_limbs_to_inf(host: *mut ClifJitHost, handle: *const u8) -> *const u8 {
    // SAFETY: pointer points to a `WideLimbsHeader` followed by `limb_count` u64 limbs.
    let header = unsafe { *handle.cast::<WideLimbsHeader>() };
    let limbs = unsafe { std::slice::from_raw_parts(handle.add(8).cast::<u64>(), header.limb_count as usize) };
    let value = if header.signed != 0 && header.is_bits == 0 {
        handroll::wide_limbs::limbs_to_magnus_signed(limbs, header.bits)
    } else {
        handroll::wide_limbs::limbs_to_magnus_unsigned(limbs, header.bits)
    };
    // SAFETY: JIT passes a live host.
    unsafe { &*host }.inner.lock().unwrap().alloc_integer(value)
}

unsafe extern "C" fn wide_limbs_cmp(_: *mut ClifJitHost, lhs: *const u8, rhs: *const u8) -> i32 {
    let (_, a) = unsafe { read_wide_i128(lhs) };
    let (_, b) = unsafe { read_wide_i128(rhs) };
    match a.cmp(&b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

unsafe extern "C" fn wide_limbs_binop(
    _: *mut ClifJitHost,
    out: *mut u8,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    dst_bits: i32,
    dst_signed: i32,
) {
    let (_, a) = unsafe { read_wide_i128(lhs) };
    let (_, b) = unsafe { read_wide_i128(rhs) };
    let res = match op {
        0 => a.wrapping_add(b),
        1 => a.wrapping_sub(b),
        2 => a.wrapping_mul(b),
        3 => a / b,
        4 => a % b,
        _ => 0,
    };
    unsafe { write_wide_i128(out, dst_bits, dst_signed, 0, res) };
}

unsafe extern "C" fn wide_limbs_to_narrow_store(
    host: *mut ClifJitHost,
    operand: *const u8,
    lo_lo: i64,
    lo_hi: i64,
    hi_lo: i64,
    hi_hi: i64,
    policy: i32,
    trap_ptr: *const u8,
    trap_len: i64,
) -> i64 {
    let lo = (i128::from(lo_hi) << 64) | i128::from(lo_lo.cast_unsigned());
    let hi = (i128::from(hi_hi) << 64) | i128::from(hi_lo.cast_unsigned());
    let (_, val) = unsafe { read_wide_i128(operand) };
    let result = match policy {
        1 => {
            let width = hi.wrapping_sub(lo).wrapping_add(1);
            let shifted = (val - lo).rem_euclid(width);
            lo + shifted
        }
        2 => val.clamp(lo, hi),
        _ => {
            if val < lo || val > hi {
                if trap_len > 0 {
                    let kind = unsafe { read_raw_utf8(trap_ptr, trap_len) };
                    unsafe { handle_trap(host, &format!("value {val} does not fit in {kind} (integer overflow)")) };
                }
                PARSE_STATUS_SLOT.with(|s| s.set(1));
                WIDE_HI_SLOT.with(|slot| slot.set(0));
                return 0;
            }
            val
        }
    };
    PARSE_STATUS_SLOT.with(|s| s.set(0));
    WIDE_HI_SLOT.with(|slot| slot.set((result >> 64) as i64));
    result as i64
}

thread_local! {
    static PARSE_STATUS_SLOT: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

unsafe extern "C" fn parse_int(_: *mut ClifJitHost, text: *const u8, radix: i32, low: i64, high: i64) -> i64 {
    // SAFETY: PARSE_INT receives a live CLIF text handle from the compiled caller.
    let source = unsafe { read_clif_text(text) };
    let (status, result) = match i128::from_str_radix(&source, u32::try_from(radix).unwrap_or(10)) {
        Ok(value) if (i128::from(low)..=i128::from(high)).contains(&value) => (0, i64::try_from(value).unwrap()),
        Ok(_) => (2, 0),
        Err(_) => (1, 0),
    };
    PARSE_STATUS_SLOT.set(status);
    result
}

unsafe extern "C" fn convert_message(host: *mut ClifJitHost, status: i32) -> *const u8 {
    let text = radix_runtime_contract::trap::ConversionTrap::from_status(status).text();
    // SAFETY: JIT passes a live host.
    unsafe { &*host }
        .inner
        .lock()
        .unwrap()
        .alloc_text(text.as_bytes())
}

extern "C" fn parse_status(_: *mut ClifJitHost) -> i32 {
    PARSE_STATUS_SLOT.with(std::cell::Cell::get)
}

extern "C" fn unexpected_wide_limb_call() -> ! {
    std::process::abort();
}

unsafe extern "C" fn ins_parse(host: *mut ClifJitHost, text: *const u8, code: i32) -> *const u8 {
    use radix_runtime_contract::instans::{Instans, InstansPraecisio};
    let precision = match code {
        0 => InstansPraecisio::Secunda,
        1 => InstansPraecisio::Millisecunda,
        2 => InstansPraecisio::Microsecunda,
        _ => InstansPraecisio::Nanosecunda,
    };
    let Some(value) = Instans::from_rfc3339(&unsafe { read_clif_text(text) }, precision) else {
        return std::ptr::null();
    };
    let mut value = Box::new(value);
    let ptr = (&raw mut *value).cast::<u8>();
    unsafe { &*host }.inner.lock().unwrap().instants.push(value);
    ptr
}

unsafe extern "C" fn ins_epoch(_: *mut ClifJitHost, value: *const u8) -> i64 {
    unsafe { *value.cast::<radix_runtime_contract::instans::Instans>() }.to_epoch_integer()
}

pub(crate) fn clif_jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        (abi::INS_PARSE.name, ins_parse as *const u8),
        (abi::INS_EPOCH.name, ins_epoch as *const u8),
        (abi::SET_DISPLAY_TOKENS.name, set_display_tokens as *const u8),
        (abi::CALL_ENTER.name, call_boundary as *const u8),
        (abi::CALL_LEAVE.name, call_boundary as *const u8),
        (abi::SERMO_OPEN.name, console_open as *const u8),
        (abi::SERMO_SEND.name, console_send as *const u8),
        (abi::TEXT_FROM_I64.name, text_from_i64 as *const u8),
        (abi::TEXT_FROM_F64.name, text_from_f64 as *const u8),
        (abi::TEXT_FROM_BOOL.name, text_from_bool as *const u8),
        (abi::TEXT_FROM_WIDE.name, text_from_wide as *const u8),
        (abi::TEXT_CONCAT.name, text_concat as *const u8),
        (abi::TEXT_JOIN.name, text_join as *const u8),
        (abi::TEXT_EQ.name, text_eq as *const u8),
        (abi::OPT_SOME.name, opt_some as *const u8),
        (abi::OPT_BITS.name, opt_bits as *const u8),
        (abi::OPT_BITS_OR.name, opt_bits_or as *const u8),
        (abi::TEXT_FROM_UNION.name, text_from_union as *const u8),
        (abi::UNION_HAS_TAG.name, union_has_tag as *const u8),
        (abi::RECORD_NEW.name, record_new as *const u8),
        (abi::RECORD_NEW_WIDE.name, record_new_wide as *const u8),
        (abi::RECORD_SET.name, record_set as *const u8),
        (abi::RECORD_GET.name, record_get as *const u8),
        (abi::RECORD_IS_NAMED.name, record_is_named as *const u8),
        (abi::UNION_IS_STRUCT.name, union_is_struct as *const u8),
        (abi::UNION_IS_VARIANT.name, union_is_variant as *const u8),
        (abi::FAULT_RECORD_MESSAGE.name, fault_record_message as *const u8),
        (abi::LIST_NEW.name, list_new as *const u8),
        (abi::LIST_PUSH.name, list_push as *const u8),
        (abi::LIST_GET.name, list_get as *const u8),
        (abi::LIST_SET.name, list_set as *const u8),
        (abi::LIST_LEN.name, list_len as *const u8),
        (abi::LIST_REVERSED.name, list_reversed as *const u8),
        (abi::LIST_CONTAINS.name, list_contains as *const u8),
        (abi::LIST_EQ.name, list_eq as *const u8),
        (abi::F16_TO_BITS.name, f16_to_bits as *const u8),
        (abi::F16_FROM_BITS.name, f16_from_bits as *const u8),
        (abi::PARAM_FLOAT_ROUND.name, param_float_round as *const u8),
        (
            abi::PARAM_FLOAT_SATURATING_ROUND.name,
            param_float_saturating_round as *const u8,
        ),
        (abi::PARAM_FLOAT_TO_BITS.name, param_float_to_bits as *const u8),
        (abi::PARAM_FLOAT_FROM_BITS.name, param_float_from_bits as *const u8),
        (abi::DEC_STORED.name, dec_stored as *const u8),
        (abi::DEC_INT.name, dec_int as *const u8),
        (abi::DEC_FROM_TEXT.name, dec_from_text as *const u8),
        (abi::DEC_FROM_FLOAT.name, dec_from_float as *const u8),
        (abi::DEC_COMPARE.name, dec_compare as *const u8),
        (abi::DEC_FLOAT_COMPARE.name, dec_float_compare as *const u8),
        (abi::DEC_TEXT.name, dec_text as *const u8),
        (abi::DEC_BINARY.name, dec_binary as *const u8),
        (abi::DEC_STORE.name, dec_store as *const u8),
        (abi::COMPLEX_NEW.name, complex_new as *const u8),
        (abi::COMPLEX_RE.name, complex_re as *const u8),
        (abi::COMPLEX_IM.name, complex_im as *const u8),
        (abi::COMPLEX_ABS.name, complex_abs as *const u8),
        (abi::COMPLEX_UNARY.name, complex_unary as *const u8),
        (abi::COMPLEX_BINARY.name, complex_binary as *const u8),
        (abi::COMPLEX_CMP.name, complex_cmp as *const u8),
        (abi::COMPLEX_TO_TEXT.name, complex_to_text as *const u8),
        (abi::PRODUCER_START.name, producer_start as *const u8),
        (abi::PRODUCER_NEXT.name, producer_next as *const u8),
        (abi::PRODUCER_YIELD.name, producer_yield as *const u8),
        (abi::PRODUCER_FINISH.name, producer_finish as *const u8),
        (abi::WIDE_DIV.name, wide_div as *const u8),
        (abi::WIDE_MUL.name, wide_mul as *const u8),
        (abi::WIDE_HI.name, wide_hi as *const u8),
        (abi::WIDE_LIMBS_FROM_I64.name, wide_limbs_from_i64 as *const u8),
        (abi::WIDE_LIMBS_FROM_U64.name, wide_limbs_from_u64 as *const u8),
        (abi::WIDE_LIMBS_FROM_I128.name, wide_limbs_from_i128 as *const u8),
        (abi::WIDE_LIMBS_COPY.name, wide_limbs_copy as *const u8),
        (abi::WIDE_LIMBS_BINOP.name, wide_limbs_binop as *const u8),
        (abi::WIDE_LIMBS_CMP.name, wide_limbs_cmp as *const u8),
        (abi::WIDE_LIMBS_UNOP.name, unexpected_wide_limb_call as *const u8),
        (abi::WIDE_LIMBS_STORE.name, unexpected_wide_limb_call as *const u8),
        (abi::WIDE_LIMBS_TO_NARROW_STORE.name, wide_limbs_to_narrow_store as *const u8),
        (abi::WIDE_LIMBS_TO_INF.name, wide_limbs_to_inf as *const u8),
        (abi::WIDE_LIMBS_FROM_INF.name, wide_limbs_from_inf as *const u8),
        (abi::INF_INT.name, inf_int as *const u8),
        (abi::INF_WIDE.name, inf_wide as *const u8),
        (abi::INF_DIGITS.name, inf_digits as *const u8),
        (abi::INF_TEXT.name, inf_text as *const u8),
        (abi::INF_RETAIN.name, inf_ref as *const u8),
        (abi::INF_BINARY.name, inf_binary as *const u8),
        (abi::INF_SHIFT.name, inf_shift as *const u8),
        (abi::INF_COMPARE.name, inf_compare as *const u8),
        (abi::INF_NEGATIVE.name, inf_negative as *const u8),
        (abi::INF_TO_INT.name, inf_to_int as *const u8),
        (abi::INF_TO_U64.name, inf_to_u64 as *const u8),
        (abi::INF_RELEASE.name, inf_ref as *const u8),
        (abi::PARSE_INT.name, parse_int as *const u8),
        (abi::CONVERT_MESSAGE.name, convert_message as *const u8),
        (abi::PARSE_STATUS.name, parse_status as *const u8),
        (abi::TRAP.name, trap as *const u8),
        (abi::TRAP_TEXT.name, abort_text as *const u8),
        (abi::TRAP_CONVERSION.name, trap as *const u8),
        (abi::TRAP_CONVERSION_TEXT.name, abort_text as *const u8),
        (abi::TRAP_CONVERSION_STATUS.name, trap_conversion_status as *const u8),
        (abi::TRAP_STORE.name, trap_store as *const u8),
        (abi::TRAP_STORE_WIDE.name, trap_store_wide as *const u8),
        (abi::TRAP_FLOAT_STORE.name, trap_float_store as *const u8),
        (abi::TRAP_CONVERSION_FAULT.name, trap_conversion_fault as *const u8),
        (abi::ABORT_TEXT.name, abort_text as *const u8),
    ]
}

#[repr(C, align(16))]
struct JmpBuf([u64; 64]);

unsafe extern "C" {
    fn setjmp(env: *mut JmpBuf) -> i32;
    fn longjmp(env: *mut JmpBuf, val: i32) -> !;
}

thread_local! {
    static CAPTURED_ABORT: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    static ABORT_JMP_BUF: std::cell::Cell<*mut JmpBuf> = const { std::cell::Cell::new(std::ptr::null_mut()) };
}

unsafe extern "C" fn capture_abort_text(_host: *mut ClifJitHost, ptr: *const u8) -> ! {
    // SAFETY: JIT passes a live host and CLIF text handle.
    let msg = unsafe { read_clif_text(ptr) };
    CAPTURED_ABORT.with(|slot| *slot.borrow_mut() = Some(msg));
    let buf = ABORT_JMP_BUF.with(std::cell::Cell::get);
    assert!(!buf.is_null(), "capture_abort_text called without active jmp_buf");
    // SAFETY: `buf` points to the live `JmpBuf` on the caller frame of `run_clif_jit_function_catch_abort`,
    // and only Cranelift JIT frames (with no Rust destructors) sit between `setjmp` and here.
    unsafe { longjmp(buf, 1) }
}

/// Compile and execute a parameterless function on CLIF JIT, returning stdout lines on success
/// or the captured abort text when `MirIntrinsic::Panic` fires.
pub(crate) fn run_clif_jit_function_catch_abort(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    function: MirFunctionId,
) -> Result<Vec<String>, String> {
    let mut symbols = clif_jit_symbols();
    for (name, ptr) in &mut symbols {
        if *name == abi::ABORT_TEXT.name || *name == abi::TRAP_TEXT.name || *name == abi::TRAP_CONVERSION_TEXT.name {
            *ptr = capture_abort_text as *const u8;
        }
    }
    let image = radix_mir_clif::emit_jit_function(validated, interner, &symbols, None, function)
        .unwrap_or_else(|error| panic!("CLIF JIT compilation failed: {error:?}"));
    CAPTURED_ABORT.with(|slot| *slot.borrow_mut() = None);
    let mut host = ClifJitHost::default();
    let mut jmp_buf = JmpBuf([0; 64]);
    let prev_buf = ABORT_JMP_BUF.with(|slot| slot.replace(&raw mut jmp_buf));
    // SAFETY: `setjmp` returns 0 on initial call and 1 if `capture_abort_text` calls `longjmp`.
    let status = if unsafe { setjmp(&raw mut jmp_buf) } == 0 {
        // SAFETY: entry takes `&mut ClifJitHost` as hidden arena and returns i32 status.
        Ok(unsafe { (image.incipit())((&raw mut host).cast()) })
    } else {
        Err(CAPTURED_ABORT
            .with(|slot| slot.borrow_mut().take())
            .unwrap_or_else(|| "unknown CLIF JIT abort".to_owned()))
    };
    ABORT_JMP_BUF.with(|slot| slot.set(prev_buf));
    match status {
        Ok(0) => Ok(host.stdout_lines()),
        Ok(code) => Err(format!("non-zero exit status: {code}")),
        Err(message) => Err(message),
    }
}

/// Compile and execute a specific parameterless function on CLIF JIT, returning stdout lines.
pub(crate) fn run_clif_jit_function(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    function: MirFunctionId,
) -> Vec<String> {
    let symbols = clif_jit_symbols();
    let image = radix_mir_clif::emit_jit_function(validated, interner, &symbols, None, function)
        .unwrap_or_else(|error| panic!("CLIF JIT compilation failed: {error:?}"));
    let mut host = ClifJitHost::default();
    // SAFETY: entry takes `&mut ClifJitHost` as hidden arena and returns i32 status.
    let status = unsafe { (image.incipit())((&raw mut host).cast()) };
    assert_eq!(status, 0, "CLIF JIT function exited non-zero: {status}");
    host.stdout_lines()
}
