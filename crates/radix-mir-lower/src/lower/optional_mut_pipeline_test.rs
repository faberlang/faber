#![cfg(feature = "private-tests")]
use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
unsafe extern "C" fn tokens(
    _: *mut std::ffi::c_void,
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
unsafe extern "C" fn boundary(_: *mut std::ffi::c_void) {}
unsafe extern "C" fn some(_: *mut std::ffi::c_void, _: i32, bits: i64) -> *mut std::ffi::c_void {
    Box::into_raw(Box::new(bits)).cast()
}
unsafe extern "C" fn bits(_: *mut std::ffi::c_void, value: *const std::ffi::c_void) -> i64 {
    // SAFETY: present cells are allocated by `some`.
    unsafe { *value.cast::<i64>() }
}
#[repr(C)]
struct Record {
    header: radix_runtime_contract::clif_shapes::FaberClifRecordHeader,
    field: Box<radix_runtime_contract::clif_shapes::FaberClifRecordField>,
}
unsafe extern "C" fn record(_: *mut std::ffi::c_void, _: *mut std::ffi::c_void, _: i32) -> *mut std::ffi::c_void {
    let mut field = Box::new(radix_runtime_contract::clif_shapes::FaberClifRecordField {
        name: std::ptr::null(),
        tag: 0,
        initialized: 0,
        bits: 0,
    });
    let header =
        radix_runtime_contract::clif_shapes::FaberClifRecordHeader { fields: &mut *field, len: 1, capacity: 1 };
    Box::into_raw(Box::new(Record { header, field })).cast()
}
unsafe extern "C" fn record_wide(
    arena: *mut std::ffi::c_void,
    name: *mut std::ffi::c_void,
    variant: i32,
    _field_capacity: i64,
    _wide_words: i64,
) -> *mut std::ffi::c_void {
    // SAFETY: forwards to the single-field fixture constructor.
    unsafe { record(arena, name, variant) }
}
unsafe extern "C" fn set(
    _: *mut std::ffi::c_void,
    record: *mut std::ffi::c_void,
    _: i64,
    _: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) {
    // SAFETY: records in this fixture have one field and are allocated by `record`.
    let field = unsafe { &mut *(*record.cast::<Record>()).field };
    field.tag = tag;
    field.initialized = 1;
    field.bits = bits;
}
unsafe extern "C" fn get(_: *mut std::ffi::c_void, record: *mut std::ffi::c_void, _: i64) -> i64 {
    // SAFETY: records in this fixture have one field and are allocated by `record`.
    unsafe { (*record.cast::<Record>()).field.bits }
}
#[repr(C)]
struct List {
    header: radix_runtime_contract::clif_shapes::FaberClifListHeader,
    cells: Vec<radix_runtime_contract::clif_shapes::FaberClifListCell>,
}
unsafe extern "C" fn list_new(_: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
    Box::into_raw(Box::new(List {
        header: radix_runtime_contract::clif_shapes::FaberClifListHeader {
            items: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
            wide_storage: std::ptr::null_mut(),
            wide_len: 0,
            wide_capacity: 0,
        },
        cells: Vec::new(),
    }))
    .cast()
}
unsafe extern "C" fn list_push(_: *mut std::ffi::c_void, list: *mut std::ffi::c_void, tag: i32, bits: i64) {
    // SAFETY: the handle is allocated by `list_new`.
    let list = unsafe { &mut *list.cast::<List>() };
    list.cells
        .push(radix_runtime_contract::clif_shapes::FaberClifListCell { tag, _pad: 0, bits });
    list.header.items = list.cells.as_mut_ptr();
    list.header.len = list.cells.len();
    list.header.capacity = list.cells.capacity();
}
unsafe extern "C" fn list_get(_: *mut std::ffi::c_void, list: *const std::ffi::c_void, index: i64) -> i64 {
    // SAFETY: the handle is allocated by `list_new` and indexing is checked by CLIF.
    unsafe { (&(*list.cast::<List>()).cells)[index as usize].bits }
}
unsafe extern "C" fn trap_store(_: *mut std::ffi::c_void, _: i64, _: i64, _: *const u8, _: i64, _: i8) {
    std::process::abort()
}
unsafe extern "C" fn trap(_: *mut std::ffi::c_void, _: *const u8, _: i64) {
    std::process::abort()
}
unsafe extern "C" fn is_struct(
    _: *mut std::ffi::c_void,
    value: *const std::ffi::c_void,
    _: *const std::ffi::c_void,
) -> i8 {
    i8::from(!value.is_null())
}

#[test]
fn optional_mut_record_jit_result() {
    let source = r#"
class Cache { let signed n }
fn put(mut Cache ∪ none a) → void { a ← Cache { n = 7 } }
fn forward(mut Cache ∪ none a) → void { put(mut a) }
fn forward_twice(mut Cache ∪ none a) → void { forward(mut a) }
fn clear(mut Cache ∪ none a) → void { a ← null }
fn failable(mut Cache ∪ none a, bool fail) → void ⇥ int {
    a ← Cache { n = 9 }
    if fail { throw 42 }
}
fn probe_success() → signed {
    mut Cache ∪ none a ← null
    do { failable(mut a, false) } catch error { return -2 }
    if a ⊨ Cache { return a.n }
    return -1
}
fn probe_failure() → signed {
    mut Cache ∪ none a ← null
    do { failable(mut a, true) } catch error { }
    if a ⊨ Cache { return a.n }
    return -1
}
fn put_list(mut list<signed> ∪ none a) → void { a ← [7] }
fn clear_list(mut list<signed> ∪ none a) → void { a ← null }
fn failable_list(mut list<signed> ∪ none a, bool fail) → void ⇥ int {
    a ← [9]
    if fail { throw 42 }
}
fn probe_list() → signed {
    mut list<signed> ∪ none a ← null
    put_list(mut a)
    return a![0]
}
fn probe_list_success() → signed {
    mut list<signed> ∪ none a ← [6]
    do { failable_list(mut a, false) } catch error { return -2 }
    return a![0]
}
fn probe_list_failure() → signed {
    mut list<signed> ∪ none a ← [6]
    do { failable_list(mut a, true) } catch error { }
    return a![0]
}
fn probe_list_clear() → signed {
    mut list<signed> ∪ none a ← [6]
    clear_list(mut a)
    if a ≡ null { return 17 }
    return -1
}
fn cached(mut Cache ∪ none a, mut i32 calls) → void {
    if a ≡ null {
        calls ← calls + 1
        a ← Cache { n = 7 }
    }
}
fn probe_siblings() → signed {
    mut Cache ∪ none a ← null
    mut i32 calls ← 0
    cached(mut a, mut calls)
    cached(mut a, mut calls)
    cached(mut a, mut calls)
    return calls
}
fn probe() → signed {
    mut Cache ∪ none a ← null
    forward_twice(mut a)
    if a ⊨ Cache { return a.n }
    return -1
}
fn probe_present() → signed {
    mut Cache ∪ none a ← Cache { n = 6 }
    put(mut a)
    if a ⊨ Cache { return a.n }
    return -1
}
fn probe_clear() → signed {
    mut Cache ∪ none a ← Cache { n = 6 }
    clear(mut a)
    if a ⊨ Cache { return a.n }
    return 17
}
fn probe_loop() → signed {
    mut Cache ∪ none a ← null
    for exclusive 3 let i { put(mut a) }
    if a ⊨ Cache { return a.n }
    return -1
}
"#;
    with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
        let symbols = [
            (radix_mir_clif::abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
            (radix_mir_clif::abi::TRAP.name, trap as *const u8),
            (radix_mir_clif::abi::TRAP_STORE_WIDE.name, trap_store as *const u8),
            (radix_mir_clif::abi::CALL_ENTER.name, boundary as *const u8),
            (radix_mir_clif::abi::CALL_LEAVE.name, boundary as *const u8),
            (radix_mir_clif::abi::UNION_IS_STRUCT.name, is_struct as *const u8),
            (radix_mir_clif::abi::OPT_SOME.name, some as *const u8),
            (radix_mir_clif::abi::OPT_BITS.name, bits as *const u8),
            (radix_mir_clif::abi::LIST_NEW.name, list_new as *const u8),
            (radix_mir_clif::abi::LIST_PUSH.name, list_push as *const u8),
            (radix_mir_clif::abi::LIST_GET.name, list_get as *const u8),
            (radix_mir_clif::abi::RECORD_NEW.name, record as *const u8),
            (radix_mir_clif::abi::RECORD_NEW_WIDE.name, record_wide as *const u8),
            (radix_mir_clif::abi::RECORD_SET.name, set as *const u8),
            (radix_mir_clif::abi::RECORD_GET.name, get as *const u8),
        ];
        for (name, expected) in [
            ("probe", 7),
            ("probe_siblings", 1),
            ("probe_present", 7),
            ("probe_clear", 17),
            ("probe_loop", 7),
            ("probe_success", 9),
            ("probe_failure", 9),
            ("probe_list", 7),
            ("probe_list_success", 9),
            ("probe_list_failure", 9),
            ("probe_list_clear", 17),
        ] {
            let function = validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.name
                        .is_some_and(|symbol| interner.resolve(symbol) == name)
                })
                .unwrap();
            let image = radix_mir_clif::emit_jit_value(validated, interner, &symbols, function.id).expect("JIT");
            // SAFETY: the fixture's runtime stubs do not use the arena.
            let mut cell = [0_i64; 2];
            unsafe { (image.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
            assert_eq!(cell[1], expected, "{name}");
        }
    });
}
