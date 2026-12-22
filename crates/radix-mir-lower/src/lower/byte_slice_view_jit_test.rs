#![cfg(feature = "private-tests")]
//! Source-to-CPU-CLIF JIT execution tests for checked sized byte views: nested
//! nonzero-offset views, child-overruns-parent failures, typed calls over ordinary bounded
//! storage and constructed windows, endian decodes, explicit copy-out and forwarded sizes.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use radix_mir_clif::abi;
use radix_runtime_contract::clif_shapes::{FaberClifListCell, FaberClifListHeader};
use std::ffi::c_void;
use std::sync::Mutex;

/// An owned list in the CLIF runtime `List` layout: the header is what a handle names, and
/// generated code bounds-checks and reads its cells inline, so owned-list indexing needs the
/// real shape rather than a test-only struct.
#[repr(C)]
struct TestList {
    header: FaberClifListHeader,
    cells: Vec<FaberClifListCell>,
}

impl TestList {
    fn from_cells(cells: Vec<FaberClifListCell>) -> *mut c_void {
        let mut list = Box::new(Self {
            header: FaberClifListHeader {
                items: std::ptr::null_mut(),
                len: 0,
                capacity: 0,
                wide_storage: std::ptr::null_mut(),
                wide_len: 0,
                wide_capacity: 0,
            },
            cells,
        });
        list.sync();
        Box::into_raw(list).cast()
    }

    fn sync(&mut self) {
        self.header.items = self.cells.as_mut_ptr();
        self.header.len = self.cells.len();
        self.header.capacity = self.cells.capacity();
    }
}

/// SAFETY: `list` was allocated by `TestList::from_cells` and `index` is inside its extent.
unsafe fn byte_at(list: *const TestList, index: usize) -> u8 {
    unsafe { (*(*list).header.items.add(index)).bits as u8 }
}

#[derive(Clone, Copy)]
struct TestWindow {
    root: *const TestList,
    offset: usize,
    len: usize,
}

// SAFETY: test-only raw pointer to leaked `TestList` backing; tests serialize via `JIT_LOCK`.
unsafe impl Send for TestWindow {}
// SAFETY: test-only raw pointer to leaked `TestList` backing; tests serialize via `JIT_LOCK`.
unsafe impl Sync for TestWindow {}

static JIT_LOCK: Mutex<()> = Mutex::new(());
static OUTPUT: Mutex<String> = Mutex::new(String::new());

unsafe extern "C" fn tokens(
    _: *mut c_void,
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

unsafe extern "C" fn boundary(_: *mut c_void) {}

unsafe extern "C" fn trap(_: *mut c_void, ptr: *const u8, len: i64) {
    // SAFETY: the JIT passes a valid constant trap message slice.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, usize::try_from(len).unwrap_or(0)) };
    panic!("unexpected JIT trap: {}", String::from_utf8_lossy(bytes));
}

unsafe extern "C" fn list_new(_: *mut c_void) -> *mut c_void {
    TestList::from_cells(Vec::new())
}

unsafe extern "C" fn list_push(_: *mut c_void, list: *mut c_void, tag: i32, bits: i64) {
    // SAFETY: `list` was allocated by `list_new`.
    let list = unsafe { &mut *list.cast::<TestList>() };
    list.cells.push(FaberClifListCell { tag, _pad: 0, bits });
    list.sync();
}

unsafe extern "C" fn list_set(_: *mut c_void, list: *mut c_void, index: i64, tag: i32, bits: i64) {
    // SAFETY: the JIT passes a live list and an in-bounds index.
    let list = unsafe { &mut *list.cast::<TestList>() };
    list.cells[usize::try_from(index).unwrap()] = FaberClifListCell { tag, _pad: 0, bits };
}

unsafe extern "C" fn list_len(_: *mut c_void, list: *const c_void) -> i64 {
    // SAFETY: `list` was allocated by `list_new`.
    let list = unsafe { &*list.cast::<TestList>() };
    CELLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(list.cells.iter().map(|cell| cell.bits as u8).collect());
    list.header.len as i64
}

unsafe extern "C" fn byte_list_len(_: *mut c_void, kind: i64, handle: *const c_void) -> i64 {
    KINDS.lock().unwrap_or_else(|e| e.into_inner()).push(kind);
    match kind {
        0 => {
            // SAFETY: `kind == 0` is a `TestList` pointer.
            let list = unsafe { &*handle.cast::<TestList>() };
            list.header.len as i64
        }
        2 => {
            // SAFETY: `kind == 2` is a `TestWindow` pointer.
            let window = unsafe { &*handle.cast::<TestWindow>() };
            window.len as i64
        }
        other => panic!("unexpected byte_list_len carrier kind {other}"),
    }
}

unsafe extern "C" fn byte_list_view(
    _: *mut c_void,
    kind: i64,
    handle: *const c_void,
    start: i64,
    size: i64,
) -> *mut c_void {
    let start = usize::try_from(start).expect("prevalidated non-negative start");
    let size = usize::try_from(size).expect("prevalidated non-negative size");
    let (root, base_offset, visible_len) = match kind {
        0 => {
            // SAFETY: `kind == 0` is a `TestList` pointer.
            let list = unsafe { &*handle.cast::<TestList>() };
            (handle.cast::<TestList>(), 0usize, list.header.len)
        }
        2 => {
            // SAFETY: `kind == 2` is a `TestWindow` pointer.
            let parent = unsafe { &*handle.cast::<TestWindow>() };
            (parent.root, parent.offset, parent.len)
        }
        other => panic!("unexpected byte_list_view carrier kind {other}"),
    };
    assert!(
        start
            .checked_add(size)
            .is_some_and(|end| end <= visible_len),
        "BYTE_LIST_VIEW called out of visible bounds: start={start} size={size} visible_len={visible_len}"
    );
    Box::into_raw(Box::new(TestWindow { root, offset: base_offset + start, len: size })).cast()
}

unsafe extern "C" fn byte_view_get(_: *mut c_void, view: *const c_void, index: i64) -> i64 {
    // SAFETY: `view` was allocated by `byte_list_view`.
    let window = unsafe { &*view.cast::<TestWindow>() };
    let index = usize::try_from(index).expect("checked non-negative index");
    assert!(index < window.len, "BYTE_VIEW_GET index {index} >= window.len {}", window.len);
    // SAFETY: `window.root` is a live `TestList` allocation.
    let root = window.root;
    i64::from(unsafe { byte_at(root, window.offset + index) })
}

/// Resolve a two-word `(kind, handle)` carrier to `(root, base offset, visible length)`.
// SAFETY: callers pass handles produced by `list_new` or `byte_list_view` under `JIT_LOCK`.
unsafe fn carrier_window(kind: i64, handle: *const c_void) -> (*const TestList, usize, usize) {
    match kind {
        0 => {
            // SAFETY: `kind == 0` is a `TestList` pointer.
            let list = unsafe { &*handle.cast::<TestList>() };
            (handle.cast::<TestList>(), 0usize, list.header.len)
        }
        2 => {
            // SAFETY: `kind == 2` is a `TestWindow` pointer.
            let window = unsafe { &*handle.cast::<TestWindow>() };
            (window.root, window.offset, window.len)
        }
        other => panic!("unexpected byte-list carrier kind {other}"),
    }
}

unsafe extern "C" fn byte_list_get(_: *mut c_void, kind: i64, handle: *const c_void, index: i64) -> i64 {
    // SAFETY: the handle names a live `TestList` or `TestWindow` carrier.
    let (root, offset, len) = unsafe { carrier_window(kind, handle) };
    let index = usize::try_from(index).expect("checked non-negative index");
    assert!(index < len, "BYTE_LIST_GET index {index} >= visible length {len}");
    // SAFETY: the carrier's root is a live `TestList` allocation.
    i64::from(unsafe { byte_at(root, offset + index) })
}

/// Carrier kinds observed by `byte_list_len`, in call order: `0` is ordinary list
/// storage and `2` a constructed window descriptor.
static KINDS: Mutex<Vec<i64>> = Mutex::new(Vec::new());

unsafe extern "C" fn list_get(_: *mut c_void, list: *const c_void, index: i64) -> i64 {
    // SAFETY: every list handle the JIT passes here was allocated by `TestList::from_cells`.
    let list = unsafe { &*list.cast::<TestList>() };
    let index = usize::try_from(index).expect("checked non-negative index");
    assert!(index < list.header.len, "LIST_GET index {index} >= length {}", list.header.len);
    list.cells[index].bits
}

unsafe extern "C" fn byte_list_read_scalar(
    _: *mut c_void,
    kind: i64,
    handle: *const c_void,
    width: i32,
    flags: i32,
) -> i64 {
    // SAFETY: the handle names a live `TestList` or `TestWindow` carrier.
    let (root, offset, len) = unsafe { carrier_window(kind, handle) };
    let count = usize::try_from(width).unwrap_or(0);
    assert!(count <= len, "BYTE_LIST_READ_SCALAR width {count} exceeds visible length {len}");
    assert!(flags & 0b100 == 0, "test host does not decode floats");
    let mut bits: u64 = 0;
    for i in 0..count {
        // SAFETY: the carrier's root is a live `TestList` allocation.
        let byte = u64::from(unsafe { byte_at(root, offset + i) });
        bits = if flags & 1 != 0 {
            (bits << 8) | byte
        } else {
            bits | (byte << (8 * i))
        };
    }
    let shift = 64 - 8 * count;
    if flags & 0b10 != 0 && shift < 64 {
        // Arithmetic shift: sign-extend the `count`-byte pattern into i64.
        bits = ((bits << shift) as i64 >> shift) as u64;
    }
    bits as i64
}

unsafe extern "C" fn byte_list_slice(
    _: *mut c_void,
    kind: i64,
    handle: *const c_void,
    start: i64,
    end: i64,
) -> *mut c_void {
    // SAFETY: the handle names a live `TestList` or `TestWindow` carrier.
    let (root, offset, len) = unsafe { carrier_window(kind, handle) };
    let start = usize::try_from(start.max(0)).unwrap_or(len).min(len);
    let end = usize::try_from(end.max(0)).unwrap_or(len).min(len);
    let end = end.max(start);
    // SAFETY: the carrier's root is a live `TestList` allocation.
    let root = unsafe { &*root };
    TestList::from_cells(root.cells[offset + start..offset + end].to_vec())
}

unsafe extern "C" fn list_slice(_: *mut c_void, list: *const c_void, start: i64, end: i64) -> *mut c_void {
    // SAFETY: every list handle the JIT passes here was allocated by `TestList::from_cells`.
    let list = unsafe { &*list.cast::<TestList>() };
    let len = list.header.len as i64;
    let start = start.max(0).min(len) as usize;
    let end = end.max(0).min(len).max(start as i64) as usize;
    TestList::from_cells(list.cells[start..end].to_vec())
}

unsafe extern "C" fn trap_conversion(_: *mut c_void, ptr: *const u8, len: i64, _a: i64, _b: i64, _c: *const c_void) {
    // SAFETY: the JIT passes a valid constant trap message slice.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, usize::try_from(len).unwrap_or(0)) };
    panic!("unexpected conversion trap: {}", String::from_utf8_lossy(bytes));
}

unsafe extern "C" fn opt_some(_: *mut c_void, _tag: i32, bits: i64) -> *mut c_void {
    Box::into_raw(Box::new(bits)).cast()
}

unsafe extern "C" fn opt_bits(_: *mut c_void, opt: *const c_void) -> i64 {
    assert!(!opt.is_null(), "OPT_BITS called on none");
    // SAFETY: `opt` was allocated by `opt_some`.
    unsafe { *opt.cast::<i64>() }
}

unsafe extern "C" fn opt_bits_or(_: *mut c_void, opt: *const c_void, fallback: i64) -> i64 {
    if opt.is_null() {
        fallback
    } else {
        // SAFETY: `opt` was allocated by `opt_some`.
        unsafe { *opt.cast::<i64>() }
    }
}

fn alloc_text(bytes: &[u8]) -> *mut c_void {
    let mut storage = vec![0u64; (8 + bytes.len()).div_ceil(8)].into_boxed_slice();
    let ptr = storage.as_mut_ptr().cast::<u8>();
    // SAFETY: storage has room for the 8-byte length header and payload.
    unsafe {
        ptr.cast::<i64>().write(bytes.len() as i64);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(8), bytes.len());
    }
    Box::leak(storage);
    ptr.cast()
}

fn read_text(ptr: *const c_void) -> String {
    // SAFETY: `ptr` points to a length-prefixed UTF-8 test text buffer.
    unsafe {
        let len = usize::try_from(ptr.cast::<i64>().read()).unwrap_or(0);
        let bytes = std::slice::from_raw_parts(ptr.cast::<u8>().add(8), len);
        String::from_utf8_lossy(bytes).into_owned()
    }
}

unsafe extern "C" fn text_from_opt(_: *mut c_void, opt: *const c_void, _tag: i32) -> *mut c_void {
    if opt.is_null() {
        alloc_text(b"none")
    } else {
        // SAFETY: `opt` was allocated by `opt_some` with a text handle as its payload.
        let text_ptr = unsafe { *opt.cast::<*const c_void>() };
        alloc_text(read_text(text_ptr).as_bytes())
    }
}

unsafe extern "C" fn text_from_i64(_: *mut c_void, value: i64) -> *mut c_void {
    alloc_text(value.to_string().as_bytes())
}

unsafe extern "C" fn format_int(_: *mut c_void, value: i64, _unsigned: i64, _spec: *const c_void) -> *mut c_void {
    alloc_text(value.to_string().as_bytes())
}

unsafe extern "C" fn format_text(_: *mut c_void, text: *const c_void, _spec: *const c_void) -> *mut c_void {
    alloc_text(read_text(text).as_bytes())
}

unsafe extern "C" fn text_concat(_: *mut c_void, left: *const c_void, right: *const c_void) -> *mut c_void {
    let mut combined = read_text(left);
    combined.push_str(&read_text(right));
    alloc_text(combined.as_bytes())
}

unsafe extern "C" fn text_join(_: *mut c_void, count: i64, parts: *const *const c_void) -> *mut c_void {
    let count = usize::try_from(count).unwrap_or(0);
    // SAFETY: `parts` points to `count` text handles on the caller's stack.
    let slice = unsafe { std::slice::from_raw_parts(parts, count) };
    let mut combined = String::new();
    for &part in slice {
        combined.push_str(&read_text(part));
    }
    alloc_text(combined.as_bytes())
}

unsafe extern "C" fn print_text(_: *mut c_void, _fd: i32, text: *const c_void) {
    let mut out = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
    out.push_str(&read_text(text));
    out.push('\n');
}

unsafe extern "C" fn print_i64(_: *mut c_void, _fd: i32, value: i64) {
    let mut out = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
    out.push_str(&value.to_string());
    out.push('\n');
}

unsafe extern "C" fn print_opt(_: *mut c_void, _fd: i32, opt: *const c_void, _kind: i32) {
    let mut out = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
    if opt.is_null() {
        out.push_str("none\n");
    } else {
        // SAFETY: `opt` was allocated by `opt_some`.
        let bits = unsafe { *opt.cast::<i64>() };
        out.push_str(&bits.to_string());
        out.push('\n');
    }
}

fn run_jit(source: &str) -> String {
    let _guard = JIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).clear();
    KINDS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    CELLS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
        let symbols = [
            (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
            (abi::CALL_ENTER.name, boundary as *const u8),
            (abi::CALL_LEAVE.name, boundary as *const u8),
            (abi::TRAP.name, trap as *const u8),
            (abi::TRAP_CONVERSION.name, trap as *const u8),
            (abi::LIST_NEW.name, list_new as *const u8),
            (abi::LIST_PUSH.name, list_push as *const u8),
            (abi::LIST_SET.name, list_set as *const u8),
            (abi::LIST_LEN.name, list_len as *const u8),
            (abi::LIST_GET.name, list_get as *const u8),
            (abi::LIST_SLICE.name, list_slice as *const u8),
            (abi::TRAP_CONVERSION.name, trap_conversion as *const u8),
            (abi::BYTE_LIST_READ_SCALAR.name, byte_list_read_scalar as *const u8),
            (abi::BYTE_LIST_SLICE.name, byte_list_slice as *const u8),
            (abi::BYTE_LIST_LEN.name, byte_list_len as *const u8),
            (abi::BYTE_LIST_VIEW.name, byte_list_view as *const u8),
            (abi::BYTE_LIST_GET.name, byte_list_get as *const u8),
            (abi::BYTE_VIEW_GET.name, byte_view_get as *const u8),
            (abi::OPT_SOME.name, opt_some as *const u8),
            (abi::OPT_BITS.name, opt_bits as *const u8),
            (abi::OPT_BITS_OR.name, opt_bits_or as *const u8),
            (abi::TEXT_FROM_OPT.name, text_from_opt as *const u8),
            (abi::TEXT_FROM_I64.name, text_from_i64 as *const u8),
            (abi::FORMAT_INT.name, format_int as *const u8),
            (abi::FORMAT_TEXT.name, format_text as *const u8),
            (abi::TEXT_CONCAT.name, text_concat as *const u8),
            (abi::TEXT_JOIN.name, text_join as *const u8),
            (abi::PRINT_TEXT.name, print_text as *const u8),
            (abi::PRINT_I64.name, print_i64 as *const u8),
            (abi::PRINT_OPT.name, print_opt as *const u8),
        ];
        let image = radix_mir_clif::emit_jit(validated, interner, &symbols).expect("JIT compilation");
        // SAFETY: all referenced runtime symbols are bound above; arena pointer is unused by stubs.
        unsafe { (image.incipit())(std::ptr::null()) };
    });
    OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[test]
fn nested_nonzero_offset_view_executes_at_composed_offset_in_jit() {
    const SOURCE: &str = r#"
main {
    let list<b8> raw ← |0a 14 1e 28 32 3c 46|
    let ref list<b8, [5]> outer ← raw.slice<size 5>(1)
    let ref list<b8, [3]> inner ← outer.slice<size 3>(2)
    let ref list<b8, [0]> emptyAtEnd ← inner.slice<size 0>(3)
    let ref list<b8, [1]> exactEnd ← inner.slice<size 1>(2)
    print inner.length()
    print inner[0] ↦ u8
    print inner[1] ↦ u8
    print inner[2] ↦ u8
    print emptyAtEnd.length()
    print exactEnd[0] ↦ u8
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(out, "3\n40\n50\n60\n0\n60\n");
}

#[test]
fn nested_child_fitting_root_but_overrunning_parent_fails_with_parent_bounds_in_jit() {
    const SOURCE: &str = r#"
main {
    let list<b8> raw ← |0a 14 1e 28 32 3c|
    let ref list<b8, [3]> outer ← raw.slice<size 3>(1)
    do {
        let ref list<b8, [2]> inner ← outer.slice<size 2>(2)
        print inner[0] ↦ u8
    }
    catch err {
        print "§"(err)
    }
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(out, "slice_view_out_of_range 2 4 3\n");
}

#[test]
fn negative_and_maximal_offsets_fail_with_saturating_display_end_in_jit() {
    const SOURCE: &str = r#"
main {
    let list<b8> raw ← |0a 14 1e 28|
    do {
        let ref list<b8, [2]> negative ← raw.slice<size 2>(-1)
        print negative[0] ↦ u8
    }
    catch err {
        print "§"(err)
    }
    do {
        let ref list<b8, [4]> maximal ← raw.slice<size 4>(9223372036854775807)
        print maximal[0] ↦ u8
    }
    catch err {
        print "§"(err)
    }
    do {
        let ref list<b8, [1]> pastEnd ← raw.slice<size 1>(4)
        print pastEnd[0] ↦ u8
    }
    catch err {
        print "§"(err)
    }
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(
        out,
        "slice_view_out_of_range -1 1 4\nslice_view_out_of_range 9223372036854775807 9223372036854775807 4\nslice_view_out_of_range 4 5 4\n"
    );
}

#[test]
fn unbounded_byte_list_ref_param_indexes_and_executes_in_jit() {
    const SOURCE: &str = r#"
fn inspect(ref list<b8> bytes) → void {
    print bytes.length()
    print bytes[0] ↦ u8
    print bytes[2] ↦ u8
}

main {
    let list<b8> bytes ← |01 80 ff|
    inspect(bytes)
    let ref list<b8> view ← bytes
    print view[1] ↦ u8
    inspect(bytes)
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(out, "3\n1\n255\n128\n3\n1\n255\n");
}

#[test]
fn bounded_byte_ref_param_returns_unchanged_and_executes_in_jit() {
    const SOURCE: &str = r#"
fn lend(ref list<b8, [4]> bytes) → ref list<b8, [4]> {
    return bytes
}

main {
    mut list<b8, [4]> source ← |01 02| ↦ list<b8, [4]>
    ref list<b8, [4]> view ← source
    ref list<b8, [4]> forwarded ← lend(view)
    print forwarded.length()
    print forwarded[1] ↦ u8
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(out, "2\n2\n");
}

#[test]
fn empty_window_at_root_end_and_nonempty_exact_end_execute_in_jit() {
    const SOURCE: &str = r#"
main {
    let list<b8> raw ← |0a 14 1e 28|
    let ref list<b8, [0]> emptyAtEnd ← raw.slice<size 0>(4)
    let ref list<b8, [4]> exactEnd ← raw.slice<size 4>(0)
    let ref list<b8, [2]> tail ← raw.slice<size 2>(2)
    print emptyAtEnd.length()
    print exactEnd.length()
    print tail[0] ↦ u8
    print tail[1] ↦ u8
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(out, "0\n4\n30\n40\n");
}

/// Owned lists, as byte cells, that `list_len` saw during the last `run_jit`, in call order.
static CELLS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// Carrier kinds `byte_list_len` saw during the last `run_jit`, in call order.
fn observed_kinds() -> Vec<i64> {
    KINDS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[test]
fn typed_calls_carry_ordinary_storage_and_constructed_windows_in_jit() {
    const SOURCE: &str = r#"
fn len_of(ref list<b8, [4]> bytes) → signed {
    return bytes.length()
}

fn relend(ref list<b8, [4]> bytes) → ref list<b8, [4]> {
    return bytes
}

fn decode(ref list<b8, [4]> bytes) → u32 {
    return bytes ↦ u32 via le
}

main {
    let list<b8, [4]> raw ← |2a 00 00 00| ↦ list<b8, [4]>
    let list<b8> bytes ← |ff 2a 00 00 00 07|
    ref list<b8, [4]> storage ← raw
    let ref list<b8, [4]> window ← bytes.slice<size 4>(1)
    print len_of(storage)
    print len_of(window)
    print relend(storage)[0] ↦ u8
    print relend(window)[3] ↦ u8
    print decode(storage)
    print decode(window)
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(out, "4\n4\n42\n0\n42\n42\n");
    // After the construction check on `bytes`, the first `len_of` receives ordinary bounded
    // storage (`LIST`) and the second a window descriptor (`WINDOW`) over the same declared
    // type; both read through the carrier.
    assert_eq!(&observed_kinds()[1..3], &[0, 2]);
}

#[test]
fn window_decodes_in_both_byte_orders_and_copies_out_through_an_owned_conversion_in_jit() {
    const SOURCE: &str = r#"
main {
    let list<b8> raw ← |ff 2a 00 00 00 07|
    let ref list<b8, [4]> window ← raw.slice<size 4>(1)
    print window ↦ u32 via le
    print window ↦ u32 via be
    let list<b8, [4]> owned ← window ↦ list<b8, [4]>
    print owned.length()
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(out, "42\n704643072\n4\n");
    // The owned copy holds exactly the window's four bytes, not the source list's six.
    assert_eq!(
        CELLS.lock().unwrap_or_else(|e| e.into_inner()).as_slice(),
        &[vec![0x2a, 0x00, 0x00, 0x00]]
    );
}

#[test]
fn byte_list_read_scalar_sign_extends_signed_window_decode() {
    // Direct host coverage: a two-byte window over [0xfe, 0xff] must sign-extend.
    // A logical-shift host would return the zero-extended positives 65534 / 65279.
    let list = TestList::from_cells(vec![
        FaberClifListCell { tag: 0, _pad: 0, bits: 0x00 },
        FaberClifListCell { tag: 0, _pad: 0, bits: 0xfe },
        FaberClifListCell { tag: 0, _pad: 0, bits: 0xff },
        FaberClifListCell { tag: 0, _pad: 0, bits: 0x07 },
    ]);
    let window = Box::into_raw(Box::new(TestWindow { root: list.cast(), offset: 1, len: 2 })).cast();
    // SAFETY: `window` names a live `TestWindow` over a live `TestList`.
    let le = unsafe { byte_list_read_scalar(std::ptr::null_mut(), 2, window, 2, 0b10) };
    let be = unsafe { byte_list_read_scalar(std::ptr::null_mut(), 2, window, 2, 0b11) };
    assert_eq!(le, -2, "LE 0xfffe as i16");
    assert_eq!(be, -257, "BE 0xfeff as i16");
}

#[test]
fn forwarded_size_instantiations_each_execute_their_own_bounds_in_jit() {
    const SOURCE: &str = r#"
fn first<size N>(list<b8> raw, signed off) → u8 ⇥ string {
    let ref list<b8, [N]> view ← raw.slice<size N>(off)
    return view[0] ↦ u8
}

main {
    let list<b8> raw ← |2a 30|
    do {
        print first<size 1>(raw, 1)
    }
    catch err {
        print "§"(err)
    }
    do {
        print first<size 2>(raw, 1)
    }
    catch err {
        print "§"(err)
    }
    do {
        print first<size 2>(raw, 0)
    }
    catch err {
        print "§"(err)
    }
}
"#;
    let out = run_jit(SOURCE);
    assert_eq!(out, "48\nslice_view_out_of_range 1 3 2\n42\n");
}

#[test]
fn two_argument_byte_slice_copies_before_source_mutation() {
    run_jit(
        r#"
main {
    mut list<b8> raw ← |10 2a 30 40|
    let list<b8> copy ← raw.slice(1, 3) ⊥ |00|
    raw[1] ← 99
    let string first ← "§\n"(copy[0] ↦ u8)
    let string second ← "§\n"(copy[1] ↦ u8)
    let signed a ← copy.length()
    let signed b ← raw.length()
}
"#,
    );
    assert_eq!(
        CELLS.lock().unwrap_or_else(|e| e.into_inner()).as_slice(),
        &[vec![0x2a, 0x30], vec![0x10, 99, 0x30, 0x40]]
    );
}
