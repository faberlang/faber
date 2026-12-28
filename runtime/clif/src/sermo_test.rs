//! The conversation core over the shared native leaves: clock replies, a unit
//! reply, a leaf fault reduced to kind and path, a route no leaf owns, and the
//! C handle table's `open` export.

use super::{
    __faber_clif_v1_sermo_close, __faber_clif_v1_sermo_close_error,
    __faber_clif_v1_sermo_close_failed, __faber_clif_v1_sermo_drain, __faber_clif_v1_sermo_failed,
    __faber_clif_v1_sermo_fault_kind, __faber_clif_v1_sermo_fault_message,
    __faber_clif_v1_sermo_fault_path, __faber_clif_v1_sermo_fault_record,
    __faber_clif_v1_sermo_finish, __faber_clif_v1_sermo_flush,
    __faber_clif_v1_sermo_materialize_bytes, __faber_clif_v1_sermo_materialize_i8,
    __faber_clif_v1_sermo_materialize_i64, __faber_clif_v1_sermo_materialize_strs,
    __faber_clif_v1_sermo_materialize_text, __faber_clif_v1_sermo_materialize_valor,
    __faber_clif_v1_sermo_open, __faber_clif_v1_sermo_receive, __faber_clif_v1_sermo_send,
    __faber_clif_v1_sermo_set_opener_bytes, __faber_clif_v1_sermo_set_opener_i64,
    __faber_clif_v1_sermo_set_opener_nil, __faber_clif_v1_sermo_set_opener_valor, CONVERSATIONS,
    Conversation, ConversationTable, Opener, Slot, slot,
};
use crate::arena::ArenaPointer;
use faber_leaf::{Arg, LeafErrorKind, Reply};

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
fn sermo_handles_are_run_scoped() {
    let mut table = ConversationTable::new();
    let first_arena = crate::Arena::new();
    let first_slot = first_arena.put_drop(Slot::new(Conversation::open("tempus:nunc")));
    let stale_handle = table.register(first_slot);
    assert!(stale_handle > 0);

    // Reset the registry before releasing the arena, as run_program does.
    table.reset();
    // Arena owns the Slot destructor; do not destroy it manually as well.
    drop(first_arena);

    let second_arena = crate::Arena::new();
    let second_slot = second_arena.put_drop(Slot::new(Conversation::open("tempus:monotonicum")));
    let current_handle = table.register(second_slot);
    assert!(current_handle > 0);
    assert_ne!(stale_handle, current_handle);
    assert!(slot(&mut table, stale_handle).is_none());
    assert!(slot(&mut table, -stale_handle).is_none());
    assert!(slot(&mut table, i64::MIN).is_none());
    assert_eq!(
        slot(&mut table, -current_handle)
            .unwrap()
            .conversation
            .route(),
        "tempus:monotonicum"
    );
    assert_eq!(
        slot(&mut table, current_handle)
            .expect("the current handle names its conversation")
            .conversation
            .route(),
        "tempus:monotonicum"
    );
    // The arena, not this test, owns and destroys this Slot.
}

#[test]
fn static_faber_handler_reply_and_error_are_cached_as_conversation_outcomes() {
    let arena = crate::test_arena_ptr();
    let route = b"fixture:clif-handler";
    let handle = unsafe {
        super::__faber_clif_v1_sermo_open_handler(
            arena,
            route.as_ptr(),
            i64::try_from(route.len()).unwrap(),
        )
    };
    assert!(handle > 0);

    let reply = crate::text_new(arena, b"salve");
    super::__faber_clif_v1_sermo_set_handler_reply(arena, handle, crate::TAG_TEXT, reply as i64);
    let materialized =
        super::__faber_clif_v1_sermo_materialize_text(arena, handle, std::ptr::null());
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(materialized)) },
        "salve"
    );
    assert_eq!(super::__faber_clif_v1_sermo_failed(arena, handle), 0);

    let failure = crate::text_new(arena, b"bad 4");
    unsafe { super::__faber_clif_v1_sermo_set_handler_error(arena, handle, failure) };
    assert!(
        super::__faber_clif_v1_sermo_materialize_text(arena, handle, std::ptr::null(),).is_null()
    );
    assert_eq!(super::__faber_clif_v1_sermo_failed(arena, handle), 1);
    let message = super::__faber_clif_v1_sermo_fault_message(arena, handle);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(message)) },
        "bad 4"
    );
}

#[test]
fn integer_materialization_preserves_handler_error_instead_of_serving_leaf() {
    let arena = crate::test_arena_ptr();
    let handle = open("runtime:echo");
    __faber_clif_v1_sermo_set_opener_i64(arena, handle, 5);
    let failure = crate::text_new(arena, b"handler failed");
    unsafe { super::__faber_clif_v1_sermo_set_handler_error(arena, handle, failure) };
    assert_eq!(__faber_clif_v1_sermo_materialize_i64(arena, handle, -1), -1);
    assert_eq!(super::__faber_clif_v1_sermo_failed(arena, handle), 1);
    let message = super::__faber_clif_v1_sermo_fault_message(arena, handle);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(message)) },
        "handler failed"
    );
    super::__faber_clif_v1_sermo_set_handler_reply(arena, handle, crate::TAG_INT, 42);
    assert_eq!(__faber_clif_v1_sermo_materialize_i64(arena, handle, -1), 42);
    assert_eq!(super::__faber_clif_v1_sermo_failed(arena, handle), 0);
}

#[test]
fn closing_a_finished_conversation_is_verum_once_and_reports_no_error() {
    let arena = crate::test_arena_ptr();
    let handle = open("runtime:echo");
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_i64(arena, handle, 5);
    assert_eq!(__faber_clif_v1_sermo_materialize_i64(arena, handle, 0), 5);

    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, handle), 0);
    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, handle), 0);
    assert_eq!(
        unsafe {
            crate::text_str(crate::text_bytes(__faber_clif_v1_sermo_close_error(
                arena, handle,
            )))
        },
        ""
    );
    // A second close closed nothing.
    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 0);
}

#[test]
fn closing_a_failed_conversation_keeps_and_releases_its_error() {
    let arena = crate::test_arena_ptr();
    let route = b"fixture:clif-close";
    let handle = unsafe {
        super::__faber_clif_v1_sermo_open_handler(
            arena,
            route.as_ptr(),
            i64::try_from(route.len()).unwrap(),
        )
    };
    assert!(handle > 0);
    let failure = crate::text_new(arena, b"defecit 7");
    unsafe { super::__faber_clif_v1_sermo_set_handler_error(arena, handle, failure) };
    // The failed read recovers; the ending error stays for the close mailbox.
    assert_eq!(__faber_clif_v1_sermo_materialize_i64(arena, handle, 0), 0);

    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, handle), 1);
    assert_eq!(
        unsafe {
            crate::text_str(crate::text_bytes(__faber_clif_v1_sermo_close_error(
                arena, handle,
            )))
        },
        "defecit 7"
    );
    // Taking the message consumed the mailbox; a repeated close clears it again either way.
    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, handle), 0);
    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 0);
}

#[test]
fn a_repeated_close_clears_an_unconsumed_close_mailbox() {
    let arena = crate::test_arena_ptr();
    let route = b"fixture:clif-repeat";
    let handle = unsafe {
        super::__faber_clif_v1_sermo_open_handler(
            arena,
            route.as_ptr(),
            i64::try_from(route.len()).unwrap(),
        )
    };
    assert!(handle > 0);
    let failure = crate::text_new(arena, b"defecit 9");
    unsafe { super::__faber_clif_v1_sermo_set_handler_error(arena, handle, failure) };

    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, handle), 1);
    // The repeat answered falsum but still cleared the mailbox the first close set.
    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 0);
    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, handle), 0);
}

#[test]
fn closing_a_faulted_leaf_conversation_reports_the_fault_message() {
    const ROUTE: &str = "tempus:dormiet";
    let arena = crate::test_arena_ptr();

    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_i64(arena, handle, -1);
    assert_eq!(__faber_clif_v1_sermo_materialize_i64(arena, handle, 0), 0);

    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, handle), 1);
    let fault = __faber_clif_v1_sermo_fault_message(arena, handle);
    let closed = __faber_clif_v1_sermo_close_error(arena, handle);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(closed)) },
        unsafe { crate::text_str(crate::text_bytes(fault)) },
        "a served leaf fault crosses as the same kind/path message"
    );
    assert!(!unsafe { crate::text_bytes(closed) }.is_empty());
}

#[test]
fn receive_returns_one_typed_echo_payload_then_none() {
    let arena = crate::test_arena_ptr();
    let handle = open("runtime:echo");
    assert!(handle > 0, "open returned {handle}");
    let text = crate::text_new(arena, b"salve");
    let boxed = crate::__faber_clif_v1_opt_some(arena, crate::TAG_TEXT, text as i64);
    unsafe { super::__faber_clif_v1_sermo_set_opener_valor(arena, handle, boxed) };

    let received = __faber_clif_v1_sermo_receive(arena, handle);
    let received = unsafe { received.as_ref() }.expect("echo produced one frame");
    assert_eq!(received.tag, crate::TAG_TEXT);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(received.bits as *const u8)) },
        "salve"
    );
    assert!(__faber_clif_v1_sermo_receive(arena, handle).is_null());
}

#[test]
fn receive_preserves_a_nil_frame_separately_from_the_terminal() {
    let arena = crate::test_arena_ptr();
    let handle = open("runtime:echo");
    __faber_clif_v1_sermo_set_opener_nil(arena, handle);

    let received = __faber_clif_v1_sermo_receive(arena, handle);
    let received = unsafe { received.as_ref() }.expect("echo produced a nil content frame");
    assert_eq!((received.tag, received.bits), (crate::TAG_OPT, 0));
    assert!(__faber_clif_v1_sermo_receive(arena, handle).is_null());
}

#[test]
fn flush_and_finish_close_the_outbound_half_of_an_echo_conversation() {
    let arena = crate::test_arena_ptr();
    let handle = open("runtime:echo");
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_nil(arena, handle);

    // An open send half flushes without effect.
    assert_eq!(__faber_clif_v1_sermo_flush(arena, handle), 1);

    // The outbound finish answers done and closes the send half; a repeated finish
    // answers done again, and the closed half is what a later flush reports.
    assert_eq!(__faber_clif_v1_sermo_finish(arena, handle), 0);
    assert_eq!(__faber_clif_v1_sermo_finish(arena, handle), 0);
    assert_eq!(__faber_clif_v1_sermo_flush(arena, handle), 0);
}

#[test]
fn send_queues_outbound_frames_and_rejects_closed_or_unknown_handles() {
    let arena = crate::test_arena_ptr();
    let handle = open("runtime:echo");
    assert!(handle > 0, "open returned {handle}");
    let opener = crate::text_new(arena, b"hello");
    let opener_box = arena.put(crate::Present {
        tag: crate::TAG_TEXT,
        bits: opener as i64,
    });
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, handle, opener_box) };

    let extra = crate::text_new(arena, b"extra");
    assert_eq!(
        __faber_clif_v1_sermo_send(arena, handle, crate::TAG_TEXT, extra as i64),
        1
    );
    let boxed_second = arena.put(crate::Present {
        tag: crate::TAG_TEXT,
        bits: crate::text_new(arena, b"second") as i64,
    });
    assert_eq!(
        __faber_clif_v1_sermo_send(arena, handle, crate::TAG_OPT, boxed_second as i64),
        1
    );
    assert_eq!(__faber_clif_v1_sermo_finish(arena, handle), 0);
    // Once finished, further outbound sends report closed (0) instead of enqueueing.
    assert_eq!(
        __faber_clif_v1_sermo_send(arena, handle, crate::TAG_TEXT, extra as i64),
        0
    );
    assert_eq!(
        __faber_clif_v1_sermo_send(arena, 0, crate::TAG_TEXT, extra as i64),
        0
    );

    let mut seen = Vec::new();
    loop {
        let received = __faber_clif_v1_sermo_receive(arena, handle);
        let Some(present) = (unsafe { received.as_ref() }) else {
            break;
        };
        assert_eq!(present.tag, crate::TAG_TEXT);
        let bytes = unsafe { crate::text_bytes(present.bits as *const u8) };
        seen.push(std::str::from_utf8(bytes).unwrap().to_owned());
    }
    assert_eq!(seen, vec!["hello", "extra", "second"]);
}

#[test]
fn materialize_echo_includes_queued_outbound_frames_in_fifo_order() {
    let arena = crate::test_arena_ptr();

    // Text materialization concatenates opener + sent text frames.
    let text_handle = open("runtime:echo");
    let opener = crate::text_new(arena, b"salve");
    let opener_box = arena.put(crate::Present {
        tag: crate::TAG_TEXT,
        bits: opener as i64,
    });
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, text_handle, opener_box) };
    let ping = crate::text_new(arena, b"ping");
    assert_eq!(
        __faber_clif_v1_sermo_send(arena, text_handle, crate::TAG_TEXT, ping as i64),
        1
    );
    let combined = __faber_clif_v1_sermo_materialize_text(arena, text_handle, std::ptr::null());
    assert_eq!(unsafe { crate::text_bytes(combined) }, b"salveping");
    assert_eq!(__faber_clif_v1_sermo_failed(arena, text_handle), 0);

    // String-list materialization returns [opener, sent...] in FIFO order (including valor-boxed sends).
    let strs_handle = open("runtime:echo");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, strs_handle, opener_box) };
    let boxed_ping = arena.put(crate::Present {
        tag: crate::TAG_TEXT,
        bits: ping as i64,
    });
    assert_eq!(
        __faber_clif_v1_sermo_send(arena, strs_handle, crate::TAG_OPT, boxed_ping as i64),
        1
    );
    let list = __faber_clif_v1_sermo_materialize_strs(arena, strs_handle, std::ptr::null_mut());
    assert!(!list.is_null());
    let items: Vec<String> = unsafe { &(*list).items }
        .iter()
        .map(|&(tag, bits)| {
            assert_eq!(tag, crate::TAG_TEXT);
            std::str::from_utf8(unsafe { crate::text_bytes(bits as *const u8) })
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(items, vec!["salve", "ping"]);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, strs_handle), 0);

    // Byte materialization concatenates UTF-8 bytes of opener + sent text frames.
    let bytes_handle = open("runtime:echo");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, bytes_handle, opener_box) };
    assert_eq!(
        __faber_clif_v1_sermo_send(arena, bytes_handle, crate::TAG_TEXT, ping as i64),
        1
    );
    let byte_list =
        __faber_clif_v1_sermo_materialize_bytes(arena, bytes_handle, std::ptr::null_mut());
    assert!(!byte_list.is_null());
    let bytes: Vec<u8> = unsafe { &(*byte_list).items }
        .iter()
        .map(|&(tag, bits)| {
            assert_eq!(tag, crate::TAG_BITS);
            u8::try_from(bits).unwrap()
        })
        .collect();
    assert_eq!(bytes, b"salveping");
    assert_eq!(__faber_clif_v1_sermo_failed(arena, bytes_handle), 0);
}

#[test]
fn finishing_the_outbound_half_keeps_the_conversation_readable() {
    let arena = crate::test_arena_ptr();
    let handle = open("runtime:echo");
    assert!(handle > 0, "open returned {handle}");
    __faber_clif_v1_sermo_set_opener_i64(arena, handle, 5);
    assert_eq!(__faber_clif_v1_sermo_finish(arena, handle), 0);

    // An outbound finish neither serves nor releases the conversation: the cached
    // reply is still there, and no fault was recorded.
    assert_eq!(__faber_clif_v1_sermo_materialize_i64(arena, handle, 0), 5);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 0);
}

#[test]
fn an_unknown_handle_fails_flush_closed_and_finishes_done() {
    let arena = crate::test_arena_ptr();
    assert_eq!(__faber_clif_v1_sermo_flush(arena, 0), 0);
    assert_eq!(__faber_clif_v1_sermo_finish(arena, 0), 0);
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
        __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, std::ptr::null());
    }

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
fn leaf_fault_and_recovery_keep_the_same_failure_facts() {
    const ROUTE: &str = "tempus:dormiet";
    let expected = faber_leaf::serve(ROUTE, &[Arg::Int(-1)])
        .expect("clock route")
        .expect_err("negative duration faults");

    for fallback in [0, 37] {
        let handle = open(ROUTE);
        __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), handle, -1);
        assert_eq!(
            __faber_clif_v1_sermo_materialize_i64(crate::test_arena_ptr(), handle, fallback),
            fallback,
            "a failure answers the selected fallback"
        );
        assert_eq!(
            __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
            1,
            "answering a recovery does not turn the leaf fault into success"
        );
        assert_fault_exports_match_leaf(handle, &expected);
    }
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

    assert_eq!(
        unsafe { raw_field(__faber_clif_v1_sermo_fault_kind, handle) },
        Vec::<u8>::new()
    );
    assert_eq!(
        unsafe { raw_field(__faber_clif_v1_sermo_fault_path, handle) },
        Vec::<u8>::new()
    );
}

#[test]
fn unsupported_route_opens_no_handle() {
    assert_eq!(open("tempus:ignotum"), 0);
}

#[test]
fn unwired_scoped_external_route_opens_and_faults_recoverably() {
    let arena = crate::test_arena_ptr();
    let handle = open("@demo/host:fetch");
    assert!(handle > 0, "scoped external route must open a handle");
    let fallback = crate::text_new(arena, b"fallback");
    let out = __faber_clif_v1_sermo_materialize_text(arena, handle, fallback);
    assert_eq!(out, fallback);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 1);
    assert_eq!(
        unsafe { raw_field(__faber_clif_v1_sermo_fault_kind, handle) },
        b"Unavailable"
    );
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

#[test]
fn the_echo_route_opens_and_answers_the_opener_as_one_item() {
    const ROUTE: &str = "runtime:echo";

    // The builtin is served in-process, so the open gate admits it.
    let handle = open(ROUTE);
    assert!(handle > 0, "open returned {handle}");
    let boxed = boxed_opener(crate::TAG_TEXT, text_handle(b"salve"));
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, boxed) };
    assert_eq!(
        opener_of(handle),
        [faber_leaf::Arg::Str("salve".to_owned())]
    );

    // The vacuum materialization drains the echoed item with no fault.
    __faber_clif_v1_sermo_drain(crate::test_arena_ptr(), handle);
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        0
    );

    // A textus materialization reads the opener back (the conversio
    // contract): the echoed item is the opener itself.
    let echoed =
        __faber_clif_v1_sermo_materialize_text(crate::test_arena_ptr(), handle, std::ptr::null());
    assert_eq!(
        unsafe { super::super::text_bytes(echoed) },
        b"salve".as_slice()
    );
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        0
    );
}

#[test]
fn text_materialization_concatenates_string_replies_like_the_runner() {
    let mut conversation = Conversation::open("runtime:echo")
        .with_opener(&[Opener::Strs(vec!["alpha".to_owned(), "beta".to_owned()])]);
    assert_eq!(conversation.text(), Ok("alphabeta".to_owned()));
}

#[test]
fn echo_answers_the_complete_opener_list() {
    let mut conversation = Conversation::open("runtime:echo")
        .with_opener(&[Opener::Str("first".to_owned()), Opener::Int(2)]);
    assert_eq!(
        conversation.reply(),
        Ok(Reply::List(vec![
            Reply::Str("first".to_owned()),
            Reply::Int(2),
        ])),
        "echo returns the complete opener, not only its first argument"
    );
}

#[test]
fn echo_preserves_a_single_item_list_opener() {
    let handle = open("runtime:echo");
    let list = boxed_list(&[(crate::TAG_TEXT, text_handle(b"single"))]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, list) };
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = slot(&mut table, handle).expect("the handle names a slot");
    assert_eq!(
        opened.conversation.reply(),
        Ok(Reply::List(vec![Reply::Str("single".to_owned())])),
        "flattening for leaf arguments must not change the echoed opener shape"
    );
}

#[test]
fn echo_keeps_the_opener_shapes_across_the_reply() {
    assert_eq!(
        Conversation::open("runtime:echo")
            .with_opener(&[Opener::Nil])
            .materialize()
            .cloned(),
        Ok(Reply::Nil),
        "a nihil opener echoes as the nil reply"
    );
    let mut conversation = Conversation::open("runtime:echo").with_opener(&[Opener::Int(7)]);
    assert_eq!(conversation.int(), Ok(7));

    // A conversation opened and never given an opener has no item to echo.
    let mut silent = Conversation::open("runtime:echo");
    assert_eq!(silent.unit(), Ok(()));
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
    assert_eq!(leaf_error.path(), "");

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
fn database_routes_are_served_by_the_shared_leaf_registry() {
    let (_temp, path) = temp_path("database");
    let path = path.to_string_lossy().into_owned();
    assert!(faber_leaf::is_route("db:open"));
    assert!(faber_leaf::is_route("db:close"));

    let mut open = Conversation::open("db:open").with_opener(&[Opener::Str(path)]);
    let handle = open.int().expect("the shared Db leaf opens a session");
    assert!(handle > 0, "database handle {handle}");

    let mut close = Conversation::open("db:close").with_opener(&[Opener::Int(handle)]);
    close.unit().expect("the shared Db leaf closes the session");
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
    let list = crate::list_new_from(crate::test_arena_ptr(), elements);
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

    let joined =
        __faber_clif_v1_sermo_materialize_text(crate::test_arena_ptr(), handle, std::ptr::null());
    assert_eq!(
        unsafe { super::super::text_bytes(joined) },
        b"alpha/beta".as_slice(),
        "solum:iunge joins its parts"
    );
}

#[test]
fn a_statically_typed_byte_list_opener_is_one_bytes_argument() {
    let handle = open("consolum:funde");
    assert!(handle > 0, "open returned {handle}");
    let first = boxed_opener(crate::TAG_BITS, 0x61);
    let second = boxed_opener(crate::TAG_BITS, 0x62);
    let list = boxed_list(&[
        (crate::TAG_OPT, i64::try_from(first as usize).unwrap()),
        (crate::TAG_OPT, i64::try_from(second as usize).unwrap()),
    ]);
    unsafe { __faber_clif_v1_sermo_set_opener_bytes(crate::test_arena_ptr(), handle, list) };
    assert_eq!(
        opener_of(handle),
        [faber_leaf::Arg::Bytes(vec![0x61, 0x62])],
        "a lista<b8> payload is one byte argument, not one per byte"
    );
}

#[test]
fn a_byte_list_open_data_box_is_one_bytes_argument() {
    let handle = open("consolum:funde");
    assert!(handle > 0, "open returned {handle}");
    // Boxing a list<b8> into valor ticks each byte as a widened integer behind
    // its own transparent box; the static byte-list decode must still see bytes.
    let list = boxed_list(&[
        (
            crate::TAG_OPT,
            i64::try_from(boxed_opener(crate::TAG_INT, 222) as usize).unwrap(),
        ),
        (
            crate::TAG_OPT,
            i64::try_from(boxed_opener(crate::TAG_INT, 173) as usize).unwrap(),
        ),
    ]);
    unsafe { __faber_clif_v1_sermo_set_opener_bytes(crate::test_arena_ptr(), handle, list) };
    assert_eq!(
        opener_of(handle),
        [faber_leaf::Arg::Bytes(vec![0xde, 0xad])]
    );
}

#[test]
fn small_integer_positional_frames_cross_positionally() {
    // A `[0 ↦ value]` frame (http:listen) and an `[id, n]` frame
    // (caelum:hauri) are lists of small integers. Neither is a byte list, so
    // each element is its own positional argument instead of one byte payload.
    let single = open("http:listen");
    assert!(single > 0, "open returned {single}");
    let frame = boxed_list(&[(
        crate::TAG_OPT,
        i64::try_from(boxed_opener(crate::TAG_INT, 0) as usize).unwrap(),
    )]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), single, frame) };
    assert_eq!(opener_of(single), [faber_leaf::Arg::Int(0)]);

    let pair = open("caelum:hauri");
    assert!(pair > 0, "open returned {pair}");
    let frame = boxed_list(&[(crate::TAG_INT, 7), (crate::TAG_INT, 2)]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), pair, frame) };
    assert_eq!(
        opener_of(pair),
        [faber_leaf::Arg::Int(7), faber_leaf::Arg::Int(2)]
    );
}

#[test]
fn a_typed_byte_list_opener_falls_back_when_the_payload_is_not_bytes() {
    // The byte specific export trusts the lowering's static type only as far as
    // its payload agrees; any other box keeps the positional crossing.
    let handle = open("solum:partem");
    assert!(handle > 0, "open returned {handle}");
    let list = boxed_list(&[(crate::TAG_TEXT, text_handle(b"/tmp/example"))]);
    unsafe { __faber_clif_v1_sermo_set_opener_bytes(crate::test_arena_ptr(), handle, list) };
    assert_eq!(
        opener_of(handle),
        [faber_leaf::Arg::Str("/tmp/example".to_owned())]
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
    let text =
        __faber_clif_v1_sermo_materialize_text(crate::test_arena_ptr(), cwd, std::ptr::null());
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
        );
    }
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
        );
    }
    let list = __faber_clif_v1_sermo_materialize_strs(
        crate::test_arena_ptr(),
        lines,
        std::ptr::null_mut(),
    );
    assert_eq!(
        unsafe { crate::__faber_clif_v1_list_len(crate::test_arena_ptr(), list) },
        2,
        "the trailing newline does not add an empty final line"
    );
}

#[test]
fn console_dimensions_reply_uses_the_shared_headered_aggregate_shape() {
    let handle = open("consolum:metire");
    assert!(handle > 0, "open returned {handle}");
    let boxed = __faber_clif_v1_sermo_materialize_valor(
        crate::test_arena_ptr(),
        handle,
        std::ptr::null_mut(),
    );
    let value = unsafe { boxed.as_ref() }.expect("the dimensions are an aggregate value");
    assert_eq!(value.tag, crate::TAG_LIST);
    let dimensions = super::list_elements(value.bits);
    assert_eq!(dimensions.len(), 2, "the reply is [columns, rows]");
    for (index, &(tag, bits)) in dimensions.iter().enumerate() {
        let dimension = unsafe { (bits as *const crate::Present).as_ref() }
            .expect("each scalar list element is present");
        assert_eq!(tag, crate::TAG_OPT, "dimension {index} is boxed");
        assert_eq!(
            dimension.tag,
            crate::TAG_INT,
            "dimension {index} is numerus"
        );
        assert!(dimension.bits >= 0, "dimension {index} is nonnegative");
    }
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        0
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
        );
    }
    let list = __faber_clif_v1_sermo_materialize_bytes(
        crate::test_arena_ptr(),
        handle,
        std::ptr::null_mut(),
    );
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
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn a_map_reply_materializes_as_open_data() {
    let handle = open("processus:captura");
    assert!(handle > 0, "open returned {handle}");
    let list = boxed_list(&[
        (crate::TAG_TEXT, text_handle(b"sh")),
        (crate::TAG_TEXT, text_handle(b"-c")),
        (crate::TAG_TEXT, text_handle(b"exit 7")),
    ]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, list) };
    let boxed = __faber_clif_v1_sermo_materialize_valor(
        crate::test_arena_ptr(),
        handle,
        std::ptr::null_mut(),
    );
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
fn a_nil_reply_crosses_as_the_nihil_element() {
    // SQL NULL is a value, not an absence: the nil element is the none
    // optional, the same payload the lowering's `null` constant crosses as,
    // and the runtime renders it as the none token.
    assert_eq!(
        super::reply_element(crate::test_arena_ptr(), &Reply::Nil),
        Some((crate::TAG_OPT, 0))
    );
    assert_eq!(crate::element_text(crate::TAG_OPT, 0), "none");
}

#[test]
fn nil_list_items_and_map_values_keep_their_element() {
    let arena = crate::test_arena_ptr();

    // A list item: the nil item stays an element, the none box, matching
    // the runner's `Value::Nil` item.
    let list = Reply::List(vec![Reply::Int(7), Reply::Nil]);
    let Some((crate::TAG_LIST, bits)) = super::reply_element(arena, &list) else {
        panic!("a list reply crosses as a list");
    };
    let elements = super::list_elements(bits);
    assert_eq!(elements.len(), 2, "a nil item is not dropped");
    assert_eq!(elements[0].0, crate::TAG_OPT, "the integer item is boxed");
    assert_eq!(
        elements[1],
        (crate::TAG_OPT, 0),
        "the nil item is the none box"
    );

    // A map value (a db row cell): the entry is kept, its value the nihil
    // element, matching the runner's `Value::Nil` entry.
    let map = Reply::Map(vec![("value".to_owned(), Reply::Nil)]);
    let Some((crate::TAG_MAP, bits)) = super::reply_element(arena, &map) else {
        panic!("a map reply crosses as a map");
    };
    // SAFETY: `bits` is the live map this module just built and the export
    // reads it read-only.
    let boxed = unsafe {
        crate::__faber_clif_v1_map_get_opt(
            arena,
            bits as *const crate::Map,
            crate::TAG_TEXT,
            text_handle(b"value"),
        )
    };
    // SAFETY: `boxed` is the live box the export just built.
    let value = unsafe { boxed.as_ref() }.expect("the nil value keeps its entry");
    assert_eq!(
        (value.tag, value.bits),
        (crate::TAG_OPT, 0),
        "the value is the nihil element"
    );
}

#[test]
fn a_nil_single_value_materializes_the_none_valor() {
    // The runner's single-value materialization answers `nihil` for a NULL
    // reply; the clif crossing is the null box, never a present wrapper
    // around a none.
    let handle = open("db:next");
    assert!(handle > 0, "open returned {handle}");
    {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slot(&mut table, handle)
            .expect("the handle names a slot")
            .conversation
            .served = Some(Ok(Reply::Nil));
    }
    let boxed = __faber_clif_v1_sermo_materialize_valor(
        crate::test_arena_ptr(),
        handle,
        std::ptr::null_mut(),
    );
    assert!(boxed.is_null(), "a nil single value is the none valor");
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
        0,
        "a served nil reply is not a fault"
    );
}

#[test]
fn a_db_null_column_and_the_row_end_cross_as_nihil() {
    let (_temp, path) = temp_path("db-nil");
    let database = |route: &str, args: Vec<Arg>| -> Reply {
        match faber_leaf::db::serve(route, &args) {
            Some(Ok(reply)) => reply,
            other => panic!("{route} did not serve: {other:?}"),
        }
    };
    // Setup runs on the leaf directly: the proof is about the reply
    // crossing, and the three-argument write openers are the runner test's
    // shape, not the clif opener surface.
    let Reply::Int(handle) = database(
        "db:open",
        vec![Arg::Str(path.to_string_lossy().into_owned())],
    ) else {
        panic!("db:open replies a handle");
    };
    let execute = |sql: &str| {
        database(
            "db:execute",
            vec![
                Arg::Int(handle),
                Arg::Str(sql.to_owned()),
                Arg::List(Vec::new()),
            ],
        );
    };
    execute("CREATE TABLE item (a INTEGER, b TEXT)");
    execute("INSERT INTO item VALUES (1, NULL)");
    database(
        "db:query",
        vec![
            Arg::Int(handle),
            Arg::Str("SELECT a, b FROM item".to_owned()),
            Arg::List(Vec::new()),
        ],
    );

    // The row: the NULL `b` column keeps its cell and its `value` entry as
    // the nihil element — the runner's `Value::Nil`, not a dropped entry
    // that would shorten the row.
    let row_call = open("db:next");
    assert!(row_call > 0, "open returned {row_call}");
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), row_call, handle);
    let boxed = __faber_clif_v1_sermo_materialize_valor(
        crate::test_arena_ptr(),
        row_call,
        std::ptr::null_mut(),
    );
    // SAFETY: `boxed` is the live valor box the export just built.
    let present = unsafe { boxed.as_ref() }.expect("a row reply is open data");
    assert_eq!(present.tag, crate::TAG_MAP);
    let row_map = present.bits as *const crate::Map;
    // SAFETY: `row_map` is the live map the reply built.
    unsafe {
        assert_eq!(
            crate::__faber_clif_v1_map_get(
                crate::test_arena_ptr(),
                row_map,
                crate::TAG_TEXT,
                text_handle(b"done")
            ),
            0,
            "the first row is not done"
        );
        let row = crate::__faber_clif_v1_map_get(
            crate::test_arena_ptr(),
            row_map,
            crate::TAG_TEXT,
            text_handle(b"row"),
        );
        let cells = super::list_elements(row);
        assert_eq!(cells.len(), 2, "the row keeps both columns");
        let cell = (cells[1].1 as *const crate::Present)
            .as_ref()
            .expect("the cell crosses as a box");
        assert_eq!(
            cell.tag,
            crate::TAG_MAP,
            "the cell is the kind/value record"
        );
        let cell_map = cell.bits as *const crate::Map;
        let kind = crate::__faber_clif_v1_map_get(
            crate::test_arena_ptr(),
            cell_map,
            crate::TAG_TEXT,
            text_handle(b"kind"),
        );
        // SAFETY: the kind is a live text handle the reply built.
        assert_eq!(
            super::super::text_bytes(kind as *const u8),
            b"null".as_slice(),
            "the NULL column reports the null kind"
        );
        let value = crate::__faber_clif_v1_map_get_opt(
            crate::test_arena_ptr(),
            cell_map,
            crate::TAG_TEXT,
            text_handle(b"value"),
        );
        let value = value
            .as_ref()
            .expect("the NULL column keeps its value entry");
        assert_eq!(
            (value.tag, value.bits),
            (crate::TAG_OPT, 0),
            "the NULL column is the nihil element"
        );
    }

    // End of rows: `row` answers SQL NULL and keeps its entry — the entry
    // the old no-element skip dropped.
    let end_call = open("db:next");
    assert!(end_call > 0, "open returned {end_call}");
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), end_call, handle);
    let boxed = __faber_clif_v1_sermo_materialize_valor(
        crate::test_arena_ptr(),
        end_call,
        std::ptr::null_mut(),
    );
    // SAFETY: `boxed` is the live valor box the export just built.
    let present = unsafe { boxed.as_ref() }.expect("the row end is open data");
    assert_eq!(present.tag, crate::TAG_MAP);
    let end_map = present.bits as *const crate::Map;
    // SAFETY: `end_map` is the live map the reply built.
    unsafe {
        assert_eq!(
            crate::__faber_clif_v1_map_has(
                crate::test_arena_ptr(),
                end_map,
                crate::TAG_TEXT,
                text_handle(b"row")
            ),
            1,
            "the row end keeps its entry"
        );
        assert_eq!(
            crate::__faber_clif_v1_map_get(
                crate::test_arena_ptr(),
                end_map,
                crate::TAG_TEXT,
                text_handle(b"row")
            ),
            0,
            "the row end is the nihil element"
        );
    }

    // The handle opener is the one argument `db:close` reads, so the close
    // crosses the conversation surface too.
    let close = open("db:close");
    assert!(close > 0, "open returned {close}");
    __faber_clif_v1_sermo_set_opener_i64(crate::test_arena_ptr(), close, handle);
    __faber_clif_v1_sermo_drain(crate::test_arena_ptr(), close);
    assert_eq!(
        __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), close),
        0
    );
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
    let fault_map = present.bits as *mut crate::Map;
    assert_eq!(
        unsafe { crate::__faber_clif_v1_map_len(crate::test_arena_ptr(), fault_map) },
        2,
        "the shared fault record contains only kind and path"
    );
    assert_eq!(
        unsafe {
            crate::__faber_clif_v1_map_has(
                crate::test_arena_ptr(),
                fault_map,
                crate::TAG_TEXT,
                text_handle(b"message"),
            )
        },
        0,
        "no platform message crosses in the fault record"
    );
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

#[test]
fn echo_text_materializes_as_one_text_frame_or_utf8_bytes() {
    let mut conversation =
        Conversation::open("runtime:echo").with_opener(&[Opener::Str("salve β".to_owned())]);
    assert_eq!(conversation.strs(), Ok(vec!["salve β".to_owned()]));
    assert_eq!(conversation.bytes(), Ok("salve β".as_bytes().to_vec()));
    let mut conversation = Conversation::open("runtime:echo")
        .with_opener(&[Opener::Strs(vec!["a".to_owned(), "β".to_owned()])]);
    assert_eq!(conversation.bytes(), Ok("aβ".as_bytes().to_vec()));
}

#[test]
fn conversation_display_does_not_serve_the_route() {
    let handle = open("runtime:echo");
    let text = super::__faber_clif_v1_sermo_text(crate::test_arena_ptr(), handle);
    // SAFETY: the describe export returns a live text in the test arena.
    assert_eq!(unsafe { crate::text_bytes(text) }, b"sermo(runtime:echo)");
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        slot(&mut table, handle)
            .expect("live conversation")
            .conversation
            .served
            .is_none()
    );
}

#[test]
fn sermo_generator_steps_in_order_and_close_cancels_without_draining() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static EFFECTS: AtomicUsize = AtomicUsize::new(0);
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static EXITS: AtomicUsize = AtomicUsize::new(0);
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            LIVE.fetch_sub(1, Ordering::SeqCst);
            EXITS.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe extern "C" fn body(env: *mut std::ffi::c_void) -> i64 {
        LIVE.fetch_add(1, Ordering::SeqCst);
        let _guard = Guard;
        let arena = unsafe { *(env as *const *const crate::Arena) };
        // A running producer can open another conversation without deadlocking the table.
        let route = b"nested";
        assert!(
            unsafe {
                super::__faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64)
            } > 0
        );
        for value in 0..3 {
            EFFECTS.fetch_add(1, Ordering::SeqCst);
            if unsafe { crate::producer::__faber_clif_v1_producer_yield(arena, value) } != 1 {
                return 0;
            }
        }
        0
    }
    let arena = crate::test_arena_ptr();
    let route = b"fixture:generator";
    let make = || {
        let handle = unsafe {
            super::__faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64)
        };
        let env = [arena as u128, 0];
        assert_eq!(
            unsafe {
                super::__faber_clif_v1_conversation_set_handler_producer(
                    arena,
                    handle,
                    Some(body),
                    env.as_ptr(),
                    32,
                    -1,
                    crate::TAG_INT,
                )
            },
            1
        );
        handle
    };
    EFFECTS.store(0, Ordering::SeqCst);
    LIVE.store(0, Ordering::SeqCst);
    EXITS.store(0, Ordering::SeqCst);
    let complete = make();
    assert_eq!(EFFECTS.load(Ordering::SeqCst), 0);
    let list = super::__faber_clif_v1_sermo_materialize_ints(arena, complete, std::ptr::null_mut());
    assert_eq!(
        unsafe { (*list).items.as_slice() },
        &[
            (crate::TAG_INT, 0),
            (crate::TAG_INT, 1),
            (crate::TAG_INT, 2)
        ]
    );
    assert_eq!(EFFECTS.load(Ordering::SeqCst), 3);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    assert_eq!(EXITS.load(Ordering::SeqCst), 1);
    assert!(
        slot(&mut CONVERSATIONS.lock().unwrap(), complete)
            .unwrap()
            .producer
            .is_none()
    );
    assert_eq!(__faber_clif_v1_sermo_close(arena, complete), 1);
    let again =
        super::__faber_clif_v1_sermo_materialize_ints(arena, complete, std::ptr::null_mut());
    assert_eq!(unsafe { (*again).items.as_slice() }, unsafe {
        (*list).items.as_slice()
    });
    let unopened = make();
    assert_eq!(__faber_clif_v1_sermo_close(arena, unopened), 1);
    assert_eq!(EFFECTS.load(Ordering::SeqCst), 3);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    assert_eq!(EXITS.load(Ordering::SeqCst), 1);
    let early = make();
    let first = __faber_clif_v1_sermo_receive(arena, early);
    assert_eq!(unsafe { (*first).bits }, 0);
    assert_eq!(EFFECTS.load(Ordering::SeqCst), 4);
    assert_eq!(LIVE.load(Ordering::SeqCst), 1);
    assert_eq!(__faber_clif_v1_sermo_close(arena, early), 1);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    assert_eq!(EXITS.load(Ordering::SeqCst), 2);
    assert!(__faber_clif_v1_sermo_receive(arena, early).is_null());
    assert_eq!(EFFECTS.load(Ordering::SeqCst), 4);
    let finished = make();
    let first = __faber_clif_v1_sermo_receive(arena, -finished);
    assert_eq!(unsafe { (*first).bits }, 0);
    assert_eq!(__faber_clif_v1_sermo_finish(arena, -finished), 2);
    assert_eq!(__faber_clif_v1_sermo_finish(arena, -finished), 2);
    assert_eq!(__faber_clif_v1_sermo_flush(arena, finished), 1);
    assert_eq!(__faber_clif_v1_sermo_finish(arena, finished), 0);
    // The separate outbound finish closed only the send half.
    assert_eq!(__faber_clif_v1_sermo_flush(arena, finished), 0);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    assert_eq!(EXITS.load(Ordering::SeqCst), 3);
    assert!(__faber_clif_v1_sermo_receive(arena, -finished).is_null());
    assert!(__faber_clif_v1_sermo_receive(arena, finished).is_null());
    assert_eq!(
        __faber_clif_v1_sermo_materialize_i64(arena, finished, -7),
        -7
    );
    assert_eq!(__faber_clif_v1_sermo_failed(arena, finished), 1);
    assert_eq!(EFFECTS.load(Ordering::SeqCst), 5);
}

#[test]
fn sermo_generator_abandoning_over_one_thousand_routes_reclaims_threads() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const ITERATIONS: usize = 1_200;
    static EFFECTS: AtomicUsize = AtomicUsize::new(0);
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static EXITS: AtomicUsize = AtomicUsize::new(0);
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            LIVE.fetch_sub(1, Ordering::AcqRel);
            EXITS.fetch_add(1, Ordering::AcqRel);
        }
    }
    unsafe extern "C" fn endless_route(env: *mut std::ffi::c_void) -> i64 {
        LIVE.fetch_add(1, Ordering::AcqRel);
        let _guard = Guard;
        let arena = unsafe { *(env as *const *const crate::Arena) };
        let mut value = 0_i64;
        loop {
            EFFECTS.fetch_add(1, Ordering::AcqRel);
            if unsafe { crate::producer::__faber_clif_v1_producer_yield(arena, value) } != 1 {
                return 0;
            }
            value += 1;
        }
    }
    EFFECTS.store(0, Ordering::SeqCst);
    LIVE.store(0, Ordering::SeqCst);
    EXITS.store(0, Ordering::SeqCst);
    let arena = crate::test_arena_ptr();
    let route = b"fixture:endless-generator";
    let mut peak_active = 0usize;
    for step in 1..=ITERATIONS {
        let handle = unsafe {
            super::__faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64)
        };
        let env = [arena as u128, 0];
        assert_eq!(
            unsafe {
                super::__faber_clif_v1_conversation_set_handler_producer(
                    arena,
                    handle,
                    Some(endless_route),
                    env.as_ptr(),
                    32,
                    -1,
                    crate::TAG_INT,
                )
            },
            1
        );
        let frame = __faber_clif_v1_sermo_receive(arena, handle);
        assert!(!frame.is_null());
        assert_eq!(unsafe { (*frame).bits }, 0);
        peak_active = peak_active.max(crate::producer::active_producer_threads());
        assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
        assert_eq!(
            LIVE.load(Ordering::Acquire),
            0,
            "route generator thread at step {step} must exit before close returns"
        );
        assert_eq!(
            EFFECTS.load(Ordering::Acquire),
            step,
            "route generator at step {step} must not run further side effects after close"
        );
    }
    assert_eq!(EXITS.load(Ordering::Acquire), ITERATIONS);
    assert!(
        peak_active < 64,
        "live producer threads must stay bounded across {ITERATIONS} abandoned generator routes, saw peak {peak_active}"
    );
}

#[test]
fn sermo_generator_terminal_error_is_reported_by_close() {
    unsafe extern "C" fn body(env: *mut std::ffi::c_void) -> i64 {
        let env = env as *mut u128;
        let arena = unsafe { *env as *const crate::Arena };
        let text = crate::text_new(arena, b"generator failed");
        unsafe { *env.add(1) = text as u128 };
        1
    }
    let arena = crate::test_arena_ptr();
    let route = b"fixture:generator-error";
    let handle = unsafe {
        super::__faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64)
    };
    let env = [arena as u128, 0];
    assert_eq!(
        unsafe {
            super::__faber_clif_v1_conversation_set_handler_producer(
                arena,
                handle,
                Some(body),
                env.as_ptr(),
                32,
                16,
                crate::TAG_INT,
            )
        },
        1
    );
    assert!(__faber_clif_v1_sermo_receive(arena, handle).is_null());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 1);
    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, handle), 1);
    let message = __faber_clif_v1_sermo_close_error(arena, handle);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(message)) },
        "generator failed"
    );
}

#[test]
fn matrix_boxed_as_open_data_crosses_channel_as_flat_arguments() {
    let arena = crate::test_arena_ptr();
    let matrix = crate::values::__faber_clif_v1_matrix_new(arena, 2, 2, crate::TAG_INT);
    unsafe {
        (*matrix)
            .cells
            .as_mut_slice()
            .copy_from_slice(&[1, 2, 3, 4])
    };
    let boxed =
        unsafe { crate::__faber_clif_v1_dyn_box(arena, crate::values::TAG_MATRIX, matrix as i64) };
    let handle = open("solum:iunge");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, handle, boxed) };
    assert_eq!(
        opener_of(handle),
        [Arg::Int(1), Arg::Int(2), Arg::Int(3), Arg::Int(4)]
    );
}

#[test]
fn raw_matrix_payloads_cross_as_their_flat_list_equivalent() {
    let arena = crate::test_arena_ptr();
    let matrix = crate::values::__faber_clif_v1_matrix_new(arena, 1, 2, crate::TAG_INT);
    unsafe { (*matrix).cells.as_mut_slice().copy_from_slice(&[256, 300]) };
    let handle = open("solum:iunge");
    let boxed = boxed_opener(crate::values::TAG_MATRIX, matrix as i64);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, handle, boxed) };
    assert_eq!(opener_of(handle), [Arg::Int(256), Arg::Int(300)]);
    {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(slot(&mut table, handle).unwrap().conversation.echo_list);
    }
    let nested = boxed_list(&[(crate::values::TAG_MATRIX, matrix as i64)]);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, handle, nested) };
    assert_eq!(
        opener_of(handle),
        [Arg::List(vec![Arg::Int(256), Arg::Int(300)])]
    );
}

#[test]
fn raw_bit_matrix_opener_matches_dynamic_boxing() {
    let arena = crate::test_arena_ptr();
    let matrix = crate::values::__faber_clif_v1_matrix_new(arena, 1, 2, crate::TAG_BITS);
    unsafe { (*matrix).cells.as_mut_slice().copy_from_slice(&[0, 255]) };
    let handle = open("solum:iunge");
    let raw = boxed_opener(crate::values::TAG_MATRIX, matrix as i64);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, handle, raw) };
    assert_eq!(opener_of(handle), [Arg::Int(0), Arg::Int(255)]);
    let boxed =
        unsafe { crate::__faber_clif_v1_dyn_box(arena, crate::values::TAG_MATRIX, matrix as i64) };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, handle, boxed) };
    assert_eq!(opener_of(handle), [Arg::Int(0), Arg::Int(255)]);
}

#[test]
fn append_octetos_native_conversation_crosses_boxed_chunks() {
    let path = std::env::temp_dir().join(format!("clif-append-octetos-{}.bin", std::process::id()));
    let name = path.to_string_lossy().into_owned();
    let _ = std::fs::remove_file(&path);
    for chunk in [&b"HD"[..], &[0, 255, 0xc0][..], &[][..], &[0x80, 7][..]] {
        let cells: Vec<_> = chunk
            .iter()
            .map(|&b| (crate::TAG_BITS, i64::from(b)))
            .collect();
        let inner = crate::list_new_from(crate::test_arena_ptr(), &cells);
        let opener = boxed_list(&[
            (crate::TAG_TEXT, text_handle(name.as_bytes())),
            (crate::TAG_LIST, ptr_bits(inner)),
        ]);
        let handle = open("solum:apponet");
        assert!(handle > 0);
        unsafe { __faber_clif_v1_sermo_set_opener_valor(crate::test_arena_ptr(), handle, opener) };
        __faber_clif_v1_sermo_drain(crate::test_arena_ptr(), handle);
        assert_eq!(
            __faber_clif_v1_sermo_failed(crate::test_arena_ptr(), handle),
            0
        );
        assert!(
            opener_of(handle).is_empty(),
            "served chunk must not be retained"
        );
    }
    assert_eq!(
        std::fs::read(&path).unwrap(),
        [72, 68, 0, 255, 0xc0, 0x80, 7]
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn db_opener_preserves_empty_all_string_small_int_and_null_param_lists() {
    let arena = crate::test_arena_ptr();

    let empty_params = crate::list_new_from(arena, &[]);
    let str_params = crate::list_new_from(
        arena,
        &[
            (crate::TAG_TEXT, text_handle(b"alpha")),
            (crate::TAG_TEXT, text_handle(b"beta")),
        ],
    );
    let small_int_params = crate::list_new_from(arena, &[(crate::TAG_INT, 0), (crate::TAG_INT, 1)]);
    let null_params = crate::list_new_from(
        arena,
        &[
            (crate::TAG_OPT, 0),
            (crate::TAG_TEXT, text_handle(b"gamma")),
            (crate::TAG_OPT, 0),
        ],
    );

    let cases: [(*mut crate::List, Vec<Arg>); 4] = [
        (empty_params, vec![]),
        (
            str_params,
            vec![Arg::Str("alpha".to_owned()), Arg::Str("beta".to_owned())],
        ),
        (small_int_params, vec![Arg::Int(0), Arg::Int(1)]),
        (
            null_params,
            vec![Arg::Nil, Arg::Str("gamma".to_owned()), Arg::Nil],
        ),
    ];

    for (params_list, expected_params) in cases {
        let opener = boxed_list(&[
            (crate::TAG_INT, 7),
            (crate::TAG_TEXT, text_handle(b"SELECT ?")),
            (crate::TAG_LIST, ptr_bits(params_list)),
        ]);
        let handle = open("db:execute");
        assert!(handle > 0);
        unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, handle, opener) };
        assert_eq!(
            opener_of(handle),
            vec![
                Arg::Int(7),
                Arg::Str("SELECT ?".to_owned()),
                Arg::List(expected_params),
            ]
        );
    }
}

#[test]
fn db_execute_and_query_roundtrip_empty_all_string_and_null_params() {
    let arena = crate::test_arena_ptr();
    let open_db = open("db:open");
    assert!(open_db > 0);
    let db_opener = boxed_opener(crate::TAG_TEXT, text_handle(b":memory:"));
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, open_db, db_opener) };
    let db_handle = __faber_clif_v1_sermo_materialize_i64(arena, open_db, -1);
    assert!(db_handle > 0, "db:open failed");

    // 1. CREATE TABLE with empty [] param list (must not coerce to Arg::Strs)
    let empty_params = crate::list_new_from(arena, &[]);
    let create_op = boxed_list(&[
        (crate::TAG_INT, db_handle),
        (
            crate::TAG_TEXT,
            text_handle(b"CREATE TABLE items (name TEXT NOT NULL, note TEXT)"),
        ),
        (crate::TAG_LIST, ptr_bits(empty_params)),
    ]);
    let create_call = open("db:execute");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, create_call, create_op) };
    __faber_clif_v1_sermo_drain(arena, create_call);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, create_call), 0);

    // 2. INSERT with [string, null] param list (must preserve Arg::Nil as SQL NULL)
    let null_insert_params = crate::list_new_from(
        arena,
        &[
            (crate::TAG_TEXT, text_handle(b"alpha")),
            (crate::TAG_OPT, 0),
        ],
    );
    let insert_op = boxed_list(&[
        (crate::TAG_INT, db_handle),
        (
            crate::TAG_TEXT,
            text_handle(b"INSERT INTO items (name, note) VALUES (?1, ?2)"),
        ),
        (crate::TAG_LIST, ptr_bits(null_insert_params)),
    ]);
    let insert_call = open("db:execute");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, insert_call, insert_op) };
    __faber_clif_v1_sermo_drain(arena, insert_call);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, insert_call), 0);

    // 3. SELECT with all-string ["alpha"] param list (must not coerce to Arg::Strs)
    let query_params = crate::list_new_from(arena, &[(crate::TAG_TEXT, text_handle(b"alpha"))]);
    let query_op = boxed_list(&[
        (crate::TAG_INT, db_handle),
        (
            crate::TAG_TEXT,
            text_handle(b"SELECT name, note FROM items WHERE name = ?1"),
        ),
        (crate::TAG_LIST, ptr_bits(query_params)),
    ]);
    let query_call = open("db:query");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, query_call, query_op) };
    __faber_clif_v1_sermo_drain(arena, query_call);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, query_call), 0);

    let next_call = open("db:next");
    __faber_clif_v1_sermo_set_opener_i64(arena, next_call, db_handle);
    let row_val = __faber_clif_v1_sermo_materialize_valor(arena, next_call, std::ptr::null_mut());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, next_call), 0);
    let row_present = unsafe { row_val.as_ref() }.expect("row map");
    assert_eq!(row_present.tag, crate::TAG_MAP);
    let row_map = row_present.bits as *mut crate::Map;
    let inner_row = unsafe {
        crate::__faber_clif_v1_map_get(arena, row_map, crate::TAG_TEXT, text_handle(b"row"))
    } as *mut crate::List;
    assert!(!inner_row.is_null(), "db:next must return a row list");
    let items = unsafe { &(*inner_row).items };
    assert_eq!(items.len(), 2, "row has 2 columns (name, note)");
    let (c0_tag, c0_bits) =
        super::unbox_open_element(items[0].0, items[0].1).expect("name cell map");
    assert_eq!(c0_tag, crate::TAG_MAP);
    let c0_val = unsafe {
        crate::__faber_clif_v1_map_get(
            arena,
            c0_bits as *mut crate::Map,
            crate::TAG_TEXT,
            text_handle(b"value"),
        )
    };
    assert_eq!(
        unsafe { super::super::text_bytes(c0_val as *const u8) },
        b"alpha"
    );

    let (c1_tag, c1_bits) =
        super::unbox_open_element(items[1].0, items[1].1).expect("note cell map");
    assert_eq!(c1_tag, crate::TAG_MAP);
    let c1_kind = unsafe {
        crate::__faber_clif_v1_map_get(
            arena,
            c1_bits as *mut crate::Map,
            crate::TAG_TEXT,
            text_handle(b"kind"),
        )
    };
    assert_eq!(
        unsafe { super::super::text_bytes(c1_kind as *const u8) },
        b"null",
        "SQL NULL parameter must round-trip with kind == null"
    );

    let close_call = open("db:close");
    __faber_clif_v1_sermo_set_opener_i64(arena, close_call, db_handle);
    __faber_clif_v1_sermo_drain(arena, close_call);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, close_call), 0);
}

#[test]
fn sermo_release_tombstones_slot_and_drops_reply_bytes_payload() {
    let arena = crate::Arena::new();
    let a = std::ptr::from_ref(&arena);
    let route = "runtime:echo";
    let payload: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
    let packed = crate::packed_byte_list::packed_new_from(a, &payload);
    let boxed = a.put(crate::Present {
        tag: crate::TAG_PACKED_BYTES,
        bits: packed as i64,
    });

    // Repeated one-shot open -> materialize -> release must reuse the slot and free Reply::Bytes.
    let mut prev_handle = 0_i64;
    let mut slot_count = None;
    for _ in 0..32 {
        let handle = unsafe { __faber_clif_v1_sermo_open(a, route.as_ptr(), route.len() as i64) };
        assert!(handle > 0);
        assert_ne!(handle, prev_handle);
        unsafe { __faber_clif_v1_sermo_set_opener_bytes(a, handle, boxed) };
        let out =
            super::__faber_clif_v1_sermo_materialize_packed_bytes(a, handle, std::ptr::null_mut());
        assert_eq!(__faber_clif_v1_sermo_failed(a, handle), 0);
        assert_eq!(
            unsafe { crate::packed_byte_list::packed_bytes(out) },
            payload.as_slice()
        );
        let raw_slot = {
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let open = slot(&mut table, handle).expect("live slot before release");
            assert!(matches!(
                open.conversation.served,
                Some(Ok(Reply::Bytes(_)))
            ));
            std::ptr::from_mut(open)
        };
        super::__faber_clif_v1_sermo_release(a, handle);
        // Cached payload is dropped immediately and the table entry is tombstoned.
        unsafe {
            assert!((*raw_slot).conversation.served.is_none());
            assert!((*raw_slot).conversation.opener.is_empty());
            assert!((*raw_slot).closed);
            assert!((*raw_slot).registered.is_none());
        }
        assert_eq!(__faber_clif_v1_sermo_failed(a, handle), 1);
        super::__faber_clif_v1_sermo_release(a, handle);
        let table_len = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .slots
            .len();
        match slot_count {
            None => slot_count = Some(table_len),
            Some(expected) => assert_eq!(table_len, expected, "CONVERSATIONS table grew"),
        }
        prev_handle = handle;
    }
    super::__faber_clif_v1_sermo_release(a, 0);
    super::__faber_clif_v1_sermo_release(a, i64::MAX);
}

#[test]
fn recursive_mixed_map_and_ledger_round_trip_through_echo() {
    let arena = crate::test_arena_ptr();
    let box_val = |tag: i32, bits: i64| -> (i32, i64) {
        (
            crate::TAG_OPT,
            arena.put(crate::Present { tag, bits }) as i64,
        )
    };
    let set = |map: *mut crate::Map, key: &[u8], tag: i32, bits: i64| unsafe {
        crate::__faber_clif_v1_map_set(arena, map, crate::TAG_TEXT, text_handle(key), tag, bits);
    };

    // Nested child map (with boxed values and null)
    let child_map = crate::__faber_clif_v1_map_new(arena, 0);
    let (boxed_count_tag, boxed_count_bits) = box_val(crate::TAG_INT, 99);
    let (boxed_null_tag, boxed_null_bits) = box_val(crate::TAG_OPT, 0);
    set(child_map, b"count", boxed_count_tag, boxed_count_bits);
    set(child_map, b"empty", boxed_null_tag, boxed_null_bits);
    set(child_map, b"label", crate::TAG_TEXT, text_handle(b"inner"));

    // Nested list inside map: mixed int (>255), string, bool, nil, nested map
    let list_child_map = crate::__faber_clif_v1_map_new(arena, 0);
    set(list_child_map, b"ok", crate::TAG_BOOL, 1);
    let mixed_list = crate::list_new_from(
        arena,
        &[
            box_val(crate::TAG_INT, 1024),
            box_val(crate::TAG_TEXT, text_handle(b"elem")),
            box_val(crate::TAG_BOOL, 0),
            (crate::TAG_OPT, 0),
            box_val(crate::TAG_MAP, list_child_map as i64),
        ],
    );

    // String list and packed bytes
    let strs_list = crate::list_new_from(
        arena,
        &[
            (crate::TAG_TEXT, text_handle(b"alpha")),
            (crate::TAG_TEXT, text_handle(b"beta")),
        ],
    );
    let packed_bytes = crate::packed_byte_list::packed_new_from(arena, &[0x00, 0x7f, 0xff]);

    // Outer map containing every supported value kind, plus a non-text key (skipped)
    let outer = crate::__faber_clif_v1_map_new(arena, 0);
    let (boxed_str_tag, boxed_str_bits) = box_val(crate::TAG_TEXT, text_handle(b"hello"));
    let (boxed_float_tag, boxed_float_bits) =
        box_val(crate::TAG_FLOAT, 3.25_f64.to_bits().cast_signed());
    let (boxed_child_tag, boxed_child_bits) = box_val(crate::TAG_MAP, child_map as i64);
    set(outer, b"str", boxed_str_tag, boxed_str_bits);
    set(outer, b"int", crate::TAG_INT, -42);
    set(outer, b"float", boxed_float_tag, boxed_float_bits);
    set(outer, b"bool", crate::TAG_BOOL, 1);
    set(outer, b"nil", crate::TAG_OPT, 0);
    set(
        outer,
        b"bytes",
        crate::TAG_PACKED_BYTES,
        packed_bytes as i64,
    );
    set(outer, b"strs", crate::TAG_LIST, ptr_bits(strs_list));
    set(outer, b"list", crate::TAG_LIST, ptr_bits(mixed_list));
    set(outer, b"nested", boxed_child_tag, boxed_child_bits);
    unsafe {
        crate::__faber_clif_v1_map_set(arena, outer, crate::TAG_INT, 7, crate::TAG_INT, 8);
    }

    let expected_arg = Arg::Map(vec![
        ("str".to_owned(), Arg::Str("hello".to_owned())),
        ("int".to_owned(), Arg::Int(-42)),
        ("float".to_owned(), Arg::Float(3.25)),
        ("bool".to_owned(), Arg::Bool(true)),
        ("nil".to_owned(), Arg::Nil),
        ("bytes".to_owned(), Arg::Bytes(vec![0x00, 0x7f, 0xff])),
        (
            "strs".to_owned(),
            Arg::Strs(vec!["alpha".to_owned(), "beta".to_owned()]),
        ),
        (
            "list".to_owned(),
            Arg::List(vec![
                Arg::Int(1024),
                Arg::Str("elem".to_owned()),
                Arg::Bool(false),
                Arg::Nil,
                Arg::Map(vec![("ok".to_owned(), Arg::Bool(true))]),
            ]),
        ),
        (
            "nested".to_owned(),
            Arg::Map(vec![
                ("count".to_owned(), Arg::Int(99)),
                ("empty".to_owned(), Arg::Nil),
                ("label".to_owned(), Arg::Str("inner".to_owned())),
            ]),
        ),
    ]);

    // 1. Direct opener encoding via TAG_MAP and TAG_LEDGER preserves recursive entries and order.
    let handle = open("faber:echo");
    assert!(handle > 0);
    let opener = boxed_opener(crate::TAG_MAP, outer as i64);
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, handle, opener) };
    assert_eq!(opener_of(handle), vec![expected_arg.clone()]);

    // 2. Round-trip through echo_reply -> reply_map -> materialize_valor -> map_arg.
    let echoed = __faber_clif_v1_sermo_materialize_valor(arena, handle, std::ptr::null_mut());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 0);
    let echoed_present = unsafe { echoed.as_ref() }.expect("echoed map present");
    assert_eq!(echoed_present.tag, crate::TAG_MAP);
    assert_eq!(super::map_arg(echoed_present.bits), expected_arg);

    // 3. TAG_LEDGER crosses identically via element_arg -> map_arg.
    assert_eq!(
        super::element_arg(crate::TAG_LEDGER, outer as i64),
        Some(expected_arg)
    );
}
