//! The conversation core over the shared native leaves: clock replies, a unit
//! reply, a leaf fault reduced to kind and path, a route no leaf owns, and the
//! C handle table's `open` export.

use super::{
    __faber_clif_v1_sermo_drain, __faber_clif_v1_sermo_failed, __faber_clif_v1_sermo_fault_kind,
    __faber_clif_v1_sermo_fault_message, __faber_clif_v1_sermo_fault_path,
    __faber_clif_v1_sermo_fault_record, __faber_clif_v1_sermo_materialize_bytes,
    __faber_clif_v1_sermo_materialize_i8, __faber_clif_v1_sermo_materialize_i64,
    __faber_clif_v1_sermo_materialize_strs, __faber_clif_v1_sermo_materialize_text,
    __faber_clif_v1_sermo_materialize_valor, __faber_clif_v1_sermo_open,
    __faber_clif_v1_sermo_set_opener_i64, __faber_clif_v1_sermo_set_opener_nil,
    __faber_clif_v1_sermo_set_opener_valor, CONVERSATIONS, Conversation, Opener, slot,
};
use faber_leaf::LeafErrorKind;

fn open(route: &str) -> i64 {
    unsafe {
        __faber_clif_v1_sermo_open(
            crate::test_arena_ptr(),
            route.as_ptr(),
            i64::try_from(route.len()).unwrap(),
        )
    }
}

/// The bytes one fault-field export reports for `handle`.
///
/// # Safety
///
/// The export must write its byte count through the pointer it is given.
unsafe fn raw_field(
    export: unsafe extern "C" fn(*const crate::Arena, i64, *mut i64) -> *const u8,
    handle: i64,
) -> Vec<u8> {
    let mut length = -1_i64;
    let bytes = unsafe { export(crate::test_arena_ptr(), handle, &raw mut length) };
    assert!(!bytes.is_null(), "a raw fault field is never null");
    let length = usize::try_from(length).expect("the export writes a byte count");
    unsafe { std::slice::from_raw_parts(bytes, length) }.to_vec()
}

#[test]
fn monotonic_route_opens_a_positive_handle() {
    const ROUTE: &str = "tempus:monotonicum";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");

    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = slot(&mut table, handle).expect("the handle names a slot");
    assert_eq!(opened.conversation.route(), ROUTE);
}

#[test]
fn set_opener_i64_reopens_the_conversation() {
    const ROUTE: &str = "tempus:dormiet";

    // An unknown handle is a no-op, not a panic.
    __faber_clif_v1_sermo_set_opener_nil(crate::test_arena_ptr(), 0);
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), i64::MAX, 1);

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), handle, 0);

    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = slot(&mut table, handle).expect("the handle names a slot");
    assert_eq!(
        opened.conversation,
        Conversation::open(ROUTE).with_opener(&[Opener::Int(0)])
    );
    assert!(opened.fault.is_none());
}

#[test]
fn valor_opener_reopens_a_numerus_conversation() {
    const ROUTE: &str = "tempus:dormiet";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    let boxed = crate::__faber_clif_v1_opt_some(crate::test_arena_ptr(), crate::TAG_INT, 7);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, boxed) };

    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = slot(&mut table, handle).expect("the handle names a slot");
    assert_eq!(opened.conversation.opener, [faber_leaf::Arg::Int(7)]);
}

#[test]
fn a_null_valor_opener_is_nihil() {
    const ROUTE: &str = "tempus:dormiet";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    unsafe {
        __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, std::ptr::null())
    };

    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = slot(&mut table, handle).expect("the handle names a slot");
    assert_eq!(opened.conversation.opener, [faber_leaf::Arg::Nil]);
}

#[test]
fn an_unsupported_tag_carries_no_argument() {
    const ROUTE: &str = "tempus:dormiet";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    let boxed = crate::__faber_clif_v1_opt_some(crate::test_arena_ptr(), crate::TAG_FLOAT, 0);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, boxed) };

    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = slot(&mut table, handle).expect("the handle names a slot");
    // The MIR runner's opener rule drops a payload no leaf argument can
    // carry; the leaf then faults on the missing argument, so the crossing
    // fails closed the same way.
    assert_eq!(opened.conversation.opener, []);
}

#[test]
fn set_opener_nil_reopens_the_conversation() {
    const ROUTE: &str = "tempus:dormiet";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_nil(crate::test_arena_ptr(), handle);

    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = slot(&mut table, handle).expect("the handle still names a slot");
    assert_eq!(
        opened.conversation,
        Conversation::open(ROUTE).with_opener(&[Opener::Nil])
    );
    assert!(opened.fault.is_none());
}

#[test]
fn monotonic_materializes_through_the_exports() {
    const ROUTE: &str = "tempus:monotonicum";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    // The clock is process-relative: its origin is set by the first read in the
    // process, so a first reading is 0 and only a later one must not go back.
    let nanos = __faber_clif_v1_sermo_materialize_i64(crate::test_arena_ptr(), handle, 0);
    assert!(nanos >= 0, "{ROUTE} materialized {nanos}");
    let again = __faber_clif_v1_sermo_materialize_i64(crate::test_arena_ptr(), open(ROUTE), 0);
    assert!(again >= nanos, "{ROUTE} went back: {nanos} then {again}");
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        0
    );
}

#[test]
fn invalid_handle_materializes_the_fallback() {
    assert_eq!(
        __faber_clif_v1_sermo_materialize_i64(crate::test_arena_ptr(), 0, 7),
        7
    );
    assert_eq!(__faber_clif_v1_sermo_failed(crate::test_arena_ptr(), 0), 1);
}

#[test]
fn wrong_reply_shape_faults_and_crosses_kind_and_path_raw() {
    const ROUTE: &str = "tempus:dormiet";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    // The route replies `nihil`, so asking for a number faults.
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), handle, 0);
    assert_eq!(
        __faber_clif_v1_sermo_materialize_i64(crate::test_arena_ptr(), handle, 7),
        7
    );
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        1
    );

    assert_eq!(
        unsafe { raw_field(__faber_clif_v1_sermo_fault_kind, handle) },
        LeafErrorKind::InvalidArgument.variant_name().as_bytes()
    );
    assert_eq!(
        unsafe { raw_field(__faber_clif_v1_sermo_fault_path, handle) },
        ROUTE.as_bytes()
    );
}

#[test]
fn no_fault_reports_an_empty_kind_and_path() {
    const ROUTE: &str = "tempus:nunc";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    let nanos = __faber_clif_v1_sermo_materialize_i64(crate::test_arena_ptr(), handle, 0);
    assert!(nanos > 0, "{ROUTE} materialized {nanos}");
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        0
    );

    assert!(unsafe { raw_field(__faber_clif_v1_sermo_fault_kind, handle) }.is_empty());
    assert!(unsafe { raw_field(__faber_clif_v1_sermo_fault_path, handle) }.is_empty());
}

#[test]
fn unsupported_route_opens_no_handle() {
    assert_eq!(open("tempus:ignotum"), 0);
}

#[test]
fn clock_routes_reply_with_an_integer() {
    for route in ["tempus:nunc", "tempus:monotonicum", "tempus:activum"] {
        let mut conversation = Conversation::open(route);
        let nanos = conversation.int().expect("a clock route replies numerus");
        assert!(nanos >= 0, "{route} replied {nanos}");
    }
}

#[test]
fn drain_serves_a_unit_route_and_clears_the_fault() {
    const ROUTE: &str = "tempus:dormiet";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), handle, 0);
    __faber_clif_v1_sermo_drain(crate::test_arena_ptr(), handle);
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        0
    );
}

fn assert_fault_exports_match_leaf(handle: i64, error: &faber_leaf::LeafError) {
    let (kind, path) = error.facts();
    assert_eq!(
        unsafe { raw_field(__faber_clif_v1_sermo_fault_kind, handle) },
        kind.as_bytes()
    );
    assert_eq!(
        unsafe { raw_field(__faber_clif_v1_sermo_fault_path, handle) },
        path.as_bytes()
    );
}

#[test]
fn drain_preserves_the_shared_empty_path_fault_facts() {
    const ROUTE: &str = "tempus:dormiet";

    let leaf_error = faber_leaf::serve(ROUTE, &[faber_leaf::Arg::Int(-1)])
        .expect("clock route")
        .expect_err("negative duration");
    assert_eq!(leaf_error.kind(), LeafErrorKind::InvalidArgument);
    assert!(leaf_error.path().is_empty());

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), handle, -1);
    __faber_clif_v1_sermo_drain(crate::test_arena_ptr(), handle);
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        1
    );
    assert_fault_exports_match_leaf(handle, &leaf_error);
}

#[test]
fn sleep_with_a_zero_duration_replies_unit() {
    let mut conversation = Conversation::open("tempus:dormiet").with_opener(&[Opener::Int(0)]);
    assert_eq!(conversation.unit(), Ok(()));
}

#[test]
fn missing_file_fault_carries_kind_and_path() {
    const PATH: &str = "/nonexistent/faber-clif-sermo/fault-kind";

    let mut conversation =
        Conversation::open("solum:lege").with_opener(&[Opener::Str(PATH.to_owned())]);
    let fault = conversation
        .materialize()
        .expect_err("a missing path cannot be read");

    assert_eq!(fault.kind(), LeafErrorKind::NotFound);
    assert_eq!(fault.kind_name(), LeafErrorKind::NotFound.variant_name());
    assert_eq!(fault.path(), PATH);
}

#[test]
fn c_fault_exports_preserve_the_shared_nonempty_path_facts() {
    const ROUTE: &str = "solum:lege";
    const PATH: &str = "/nonexistent/faber-clif-sermo/cross-lane-fault-path";

    let leaf_error = faber_leaf::serve(ROUTE, &[faber_leaf::Arg::Str(PATH.to_owned())])
        .expect("filesystem route")
        .expect_err("missing path");
    assert_eq!(leaf_error.kind(), LeafErrorKind::NotFound);
    assert_eq!(leaf_error.path(), PATH);

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    let text = crate::text_new(crate::test_arena_ptr(), PATH.as_bytes());
    let text_bits = i64::try_from(text as usize).expect("text pointer fits ABI payload");
    let boxed =
        crate::__faber_clif_v1_opt_some(crate::test_arena_ptr(), crate::TAG_TEXT, text_bits);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, boxed) };
    __faber_clif_v1_sermo_drain(crate::test_arena_ptr(), handle);
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        1
    );
    assert_fault_exports_match_leaf(handle, &leaf_error);
}

#[test]
fn unknown_route_fails_closed_naming_the_route() {
    const ROUTE: &str = "tempus:ignotum";

    let mut conversation = Conversation::open(ROUTE);
    let fault = conversation
        .materialize()
        .expect_err("no leaf owns this route");

    assert_eq!(fault.kind(), LeafErrorKind::Unavailable);
    assert_eq!(fault.path(), ROUTE);
}

/// A one-use temp directory, removed when the test ends.
struct TestTempDir(std::path::PathBuf);

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_path(label: &str) -> (TestTempDir, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("faber-clif-sermo-{label}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("test temp directory");
    (TestTempDir(dir.clone()), dir.join(label))
}

/// A runtime text handle in the test arena.
fn text_handle(bytes: &[u8]) -> i64 {
    text_bits(crate::text_new(crate::test_arena_ptr(), bytes))
}

fn text_bits(text: *const u8) -> i64 {
    i64::try_from(text as usize).expect("text pointer fits ABI payload")
}

/// A boxed opener payload: one `opt_some` box over the tagged bits.
fn boxed_opener(tag: i32, bits: i64) -> *const crate::Present {
    crate::__faber_clif_v1_opt_some(crate::test_arena_ptr(), tag, bits)
}

/// A boxed opener payload holding a list of tagged elements.
fn boxed_list(elements: &[(i32, i64)]) -> *const crate::Present {
    let list = crate::list_new_from(crate::test_arena_ptr(), elements.to_vec());
    boxed_opener(crate::TAG_LIST, ptr_bits(list))
}

fn ptr_bits(pointer: *mut crate::List) -> i64 {
    i64::try_from(pointer as usize).expect("list pointer fits ABI payload")
}

fn opener_of(handle: i64) -> Vec<faber_leaf::Arg> {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = slot(&mut table, handle).expect("the handle names a slot");
    opened.conversation.opener_arguments().to_vec()
}

#[test]
fn a_list_of_strings_opener_crosses_positionally() {
    let handle = open("solum:iunge");
    assert!(handle > 0, "open returned {handle}");
    let list = boxed_list(&[
        (crate::TAG_TEXT, text_handle(b"alpha")),
        (crate::TAG_TEXT, text_handle(b"beta")),
    ]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, list) };
    assert_eq!(
        opener_of(handle),
        [
            faber_leaf::Arg::Str("alpha".to_owned()),
            faber_leaf::Arg::Str("beta".to_owned())
        ]
    );

    let joined = __faber_clif_v1_sermo_materialize_text(crate::test_arena_ptr(), handle);
    assert_eq!(
        unsafe { super::super::text_bytes(joined) },
        b"alpha/beta".as_slice(),
        "solum:iunge joins its parts"
    );
}

#[test]
fn a_whole_byte_list_opener_is_one_bytes_argument() {
    let handle = open("consolum:funde");
    assert!(handle > 0, "open returned {handle}");
    let list = boxed_list(&[(crate::TAG_BITS, 0x61), (crate::TAG_BITS, 0x62)]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, list) };
    assert_eq!(
        opener_of(handle),
        [faber_leaf::Arg::Bytes(vec![0x61, 0x62])],
        "a lista<b8> payload is one byte argument, not one per byte"
    );
}

#[test]
fn a_list_of_openers_crosses_positionally() {
    let handle = open("solum:partem");
    assert!(handle > 0, "open returned {handle}");
    let path = boxed_opener(crate::TAG_TEXT, text_handle(b"/tmp/example"));
    let offset = boxed_opener(crate::TAG_INT, 2);
    let length = boxed_opener(crate::TAG_INT, 3);
    let list = boxed_list(&[
        (crate::TAG_OPT, i64::try_from(path as usize).unwrap()),
        (crate::TAG_OPT, i64::try_from(offset as usize).unwrap()),
        (crate::TAG_OPT, i64::try_from(length as usize).unwrap()),
    ]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, list) };
    assert_eq!(
        opener_of(handle),
        [
            faber_leaf::Arg::Str("/tmp/example".to_owned()),
            faber_leaf::Arg::Int(2),
            faber_leaf::Arg::Int(3)
        ]
    );
}

#[test]
fn a_value_reply_drains_as_unit() {
    // The runner's vacuum materialization discards the reply items, so a
    // route that answers a value still drains; only a leaf fault crosses.
    let handle = open("processus:sedes");
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_drain(crate::test_arena_ptr(), handle);
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        0
    );
}

#[test]
fn text_bool_and_strs_materialize_through_the_exports() {
    let cwd = open("processus:sedes");
    assert!(cwd > 0, "open returned {cwd}");
    let text = __faber_clif_v1_sermo_materialize_text(crate::test_arena_ptr(), cwd);
    assert!(
        !unsafe { super::super::text_bytes(text) }.is_empty(),
        "the working directory is a non-empty text"
    );

    let missing = open("solum:exstat");
    assert!(missing > 0, "open returned {missing}");
    unsafe {
        __faber_clif_v1_sermo_set_opener_valor(
            crate::test_arena_ptr(),
            missing,
            boxed_opener(
                crate::TAG_TEXT,
                text_handle(b"/nonexistent/faber-clif-sermo"),
            ),
        )
    };
    assert_eq!(
        __faber_clif_v1_sermo_materialize_i8(crate::test_arena_ptr(), missing, 1),
        0,
        "a missing path does not exist"
    );
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), missing),
        0
    );

    let (_temp, path) = temp_path("strs");
    std::fs::write(&path, b"first\nsecond\n").expect("write the read-lines fixture");
    let lines = open("solum:carpe");
    assert!(lines > 0, "open returned {lines}");
    unsafe {
        __faber_clif_v1_sermo_set_opener_valor(
            crate::test_arena_ptr(),
            lines,
            boxed_opener(
                crate::TAG_TEXT,
                text_handle(path.to_str().unwrap_or("").as_bytes()),
            ),
        )
    };
    let list = __faber_clif_v1_sermo_materialize_strs(crate::test_arena_ptr(), lines);
    assert_eq!(
        unsafe { crate::__faber_clif_v1_list_len(crate::test_arena_ptr(), list) },
        2,
        "the trailing newline does not add an empty final line"
    );
}

#[test]
fn a_byte_reply_materializes_as_b8_elements() {
    let (_temp, path) = temp_path("bytes");
    std::fs::write(&path, [0xde, 0xad, 0xbe, 0xef]).expect("write the byte fixture");
    let handle = open("solum:hauri");
    assert!(handle > 0, "open returned {handle}");
    unsafe {
        __faber_clif_v1_sermo_set_opener_valor(
            crate::test_arena_ptr(),
            handle,
            boxed_opener(
                crate::TAG_TEXT,
                text_handle(path.to_str().unwrap_or("").as_bytes()),
            ),
        )
    };
    let list = __faber_clif_v1_sermo_materialize_bytes(crate::test_arena_ptr(), handle);
    // SAFETY: `list` is the live list the export just built.
    unsafe {
        assert_eq!(
            crate::__faber_clif_v1_list_len(crate::test_arena_ptr(), list),
            4
        );
        for (index, byte) in [0xde, 0xad, 0xbe, 0xef].into_iter().enumerate() {
            assert_eq!(
                crate::__faber_clif_v1_list_get(
                    crate::test_arena_ptr(),
                    list,
                    i64::try_from(index).unwrap()
                ),
                i64::from(byte),
                "element {index} keeps its b8 pattern"
            );
        }
    }
}

#[test]
fn a_map_reply_materializes_as_open_data() {
    let handle = open("processus:captura");
    assert!(handle > 0, "open returned {handle}");
    let list = boxed_list(&[
        (crate::TAG_TEXT, text_handle(b"sh")),
        (crate::TAG_TEXT, text_handle(b"-c")),
        (crate::TAG_TEXT, text_handle(b"exit 7")),
    ]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, list) };
    let boxed = __faber_clif_v1_sermo_materialize_valor(crate::test_arena_ptr(), handle);
    let present = unsafe { boxed.as_ref() }.expect("a capture reply is open data");
    assert_eq!(present.tag, crate::TAG_MAP);
    let status = unsafe {
        crate::__faber_clif_v1_map_get(
            crate::test_arena_ptr(),
            present.bits as *mut crate::Map,
            crate::TAG_TEXT,
            text_handle(b"status"),
        )
    };
    assert_eq!(status, 7, "the captured exit status crosses in the record");
}

#[test]
fn the_fault_record_carries_kind_and_path() {
    const ROUTE: &str = "tempus:dormiet";

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), handle, 0);
    // The route replies `nihil`, so asking for a `bivalens` records a fault.
    __faber_clif_v1_sermo_materialize_i8(crate::test_arena_ptr(), handle, 0);
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        1
    );

    let record = __faber_clif_v1_sermo_fault_record(crate::test_arena_ptr(), handle);
    let present = unsafe { record.as_ref() }.expect("the fault is a boxed record");
    assert_eq!(present.tag, crate::TAG_MAP);
    let kind = unsafe {
        crate::__faber_clif_v1_map_get(
            crate::test_arena_ptr(),
            present.bits as *mut crate::Map,
            crate::TAG_TEXT,
            text_handle(b"kind"),
        )
    };
    assert_eq!(
        unsafe { super::super::text_bytes(kind as *const u8) },
        LeafErrorKind::InvalidArgument.variant_name().as_bytes()
    );

    let message = __faber_clif_v1_sermo_fault_message(crate::test_arena_ptr(), handle);
    assert_eq!(
        unsafe { super::super::text_bytes(message) },
        format!(
            "{} {}",
            LeafErrorKind::InvalidArgument.variant_name(),
            ROUTE
        )
        .as_bytes(),
        "the message joins the two facts the runner joins"
    );
}

#[test]
fn no_fault_answers_an_empty_record_and_message() {
    let handle = open("tempus:nunc");
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_materialize_i64(crate::test_arena_ptr(), handle, 0);
    assert!(
        __faber_clif_v1_sermo_fault_record(crate::test_arena_ptr(), handle).is_null(),
        "a served conversation has no fault record"
    );
    assert_eq!(
        unsafe {
            super::super::text_bytes(__faber_clif_v1_sermo_fault_message(
                crate::test_arena_ptr(),
                handle,
            ))
        },
        b"".as_slice()
    );
}

#[test]
fn the_exit_route_opens_and_fails_closed_on_a_non_numerus_opener() {
    let handle = open("processus:exi");
    assert!(handle > 0, "open returned {handle}");
    // A nihil opener cannot name an exit code: the builtin faults instead of
    // ending the process. The exit itself is the corpus process-exit case.
    __faber_clif_v1_sermo_set_opener_nil(crate::test_arena_ptr(), handle);
    __faber_clif_v1_sermo_drain(crate::test_arena_ptr(), handle);
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        1
    );
    assert_eq!(
        unsafe { raw_field(__faber_clif_v1_sermo_fault_kind, handle) },
        LeafErrorKind::InvalidArgument.variant_name().as_bytes()
    );
}
