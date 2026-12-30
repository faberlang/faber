//! Handler reply and typed generator tests for `faber-host-clif` conversations:
//! single-turn lists/records/classes with deep-copy isolation, typed `string`/`f64`/`i32`/record
//! generator streams, and regressions for scalar/void/`int`-generator routes.

use super::{
    __faber_clif_v1_conversation_materialize_list,
    __faber_clif_v1_conversation_set_handler_producer, __faber_clif_v1_sermo_close,
    __faber_clif_v1_sermo_close_error, __faber_clif_v1_sermo_close_failed,
    __faber_clif_v1_sermo_drain, __faber_clif_v1_sermo_failed, __faber_clif_v1_sermo_fault_message,
    __faber_clif_v1_sermo_materialize_f64, __faber_clif_v1_sermo_materialize_i64,
    __faber_clif_v1_sermo_materialize_integer, __faber_clif_v1_sermo_materialize_ints,
    __faber_clif_v1_sermo_materialize_strs, __faber_clif_v1_sermo_materialize_text,
    __faber_clif_v1_sermo_materialize_valor, __faber_clif_v1_sermo_open_handler,
    __faber_clif_v1_sermo_receive, __faber_clif_v1_sermo_set_handler_reply,
};

fn open_handler(arena: *const crate::Arena, route: &str) -> i64 {
    let handle = unsafe {
        __faber_clif_v1_sermo_open_handler(
            arena,
            route.as_ptr(),
            i64::try_from(route.len()).unwrap(),
        )
    };
    assert!(handle > 0, "handler route {route} should open");
    handle
}

fn make_record(
    arena: *const crate::Arena,
    name: &str,
    fields: &[(&str, i32, i64)],
) -> *mut crate::Record {
    let name_ptr = crate::text_new(arena, name.as_bytes());
    let record = unsafe { crate::values::__faber_clif_v1_record_new(arena, name_ptr, 0) };
    for (index, &(field_name, tag, bits)) in fields.iter().enumerate() {
        let field_ptr = crate::text_new(arena, field_name.as_bytes());
        unsafe {
            crate::values::__faber_clif_v1_record_set(
                arena,
                record,
                i64::try_from(index).unwrap(),
                field_ptr,
                tag,
                bits,
            );
        }
    }
    record
}

#[test]
fn single_turn_list_replies_materialize_and_receive_with_deep_copy_isolation() {
    let arena = crate::test_arena_ptr();

    // list<int>: [10, 20, 30]
    let list_handle = open_handler(arena, "bad:list");
    let source = crate::list_new_from(
        arena,
        &[
            (crate::TAG_INT, 10),
            (crate::TAG_INT, 20),
            (crate::TAG_INT, 30),
        ],
    );
    __faber_clif_v1_sermo_set_handler_reply(arena, list_handle, crate::TAG_LIST, source as i64);
    // Mutate the original list after caching; the handler reply must stay isolated.
    unsafe { (*source).items.as_mut_slice()[0].1 = 999 };

    let materialized =
        __faber_clif_v1_sermo_materialize_ints(arena, list_handle, std::ptr::null_mut());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, list_handle), 0);
    assert_eq!(
        unsafe { (*materialized).items.as_slice() },
        &[
            (crate::TAG_INT, 10),
            (crate::TAG_INT, 20),
            (crate::TAG_INT, 30)
        ]
    );

    let frame = __faber_clif_v1_sermo_receive(arena, list_handle);
    let present = unsafe { frame.as_ref() }.expect("single-turn list produces one frame");
    assert_eq!(present.tag, crate::TAG_LIST);
    assert_eq!(
        unsafe { (*(present.bits as *const crate::List)).items.as_slice() },
        &[
            (crate::TAG_INT, 10),
            (crate::TAG_INT, 20),
            (crate::TAG_INT, 30)
        ]
    );
    assert!(__faber_clif_v1_sermo_receive(arena, list_handle).is_null());

    // list<f64>: [1.5, -2.25]
    let floats_handle = open_handler(arena, "bad:floats");
    let float_list = crate::list_new_from(
        arena,
        &[
            (crate::TAG_FLOAT, 1.5_f64.to_bits() as i64),
            (crate::TAG_FLOAT, (-2.25_f64).to_bits() as i64),
        ],
    );
    __faber_clif_v1_sermo_set_handler_reply(
        arena,
        floats_handle,
        crate::TAG_LIST,
        float_list as i64,
    );
    let out = __faber_clif_v1_conversation_materialize_list(
        arena,
        floats_handle,
        std::ptr::null_mut(),
        crate::TAG_FLOAT,
        1,
    );
    assert_eq!(__faber_clif_v1_sermo_failed(arena, floats_handle), 0);
    let out_floats: Vec<f64> = unsafe { (*out).items.as_slice() }
        .iter()
        .map(|&(tag, bits)| {
            assert_eq!(tag, crate::TAG_FLOAT);
            f64::from_bits(bits.cast_unsigned())
        })
        .collect();
    assert_eq!(out_floats, [1.5, -2.25]);
}

#[test]
fn single_turn_record_and_class_replies_cross_receive_list_and_valor_intact() {
    let arena = crate::test_arena_ptr();
    let label = crate::text_new(arena, b"origin");
    let point = make_record(
        arena,
        "Point",
        &[
            ("x", crate::TAG_INT, 3),
            ("y", crate::TAG_INT, 4),
            ("label", crate::TAG_TEXT, label as i64),
        ],
    );

    let handle = open_handler(arena, "geom:point");
    __faber_clif_v1_sermo_set_handler_reply(arena, handle, crate::TAG_STRUCT, point as i64);
    // Mutate the original record field after caching to verify deep-copy isolation.
    unsafe { (*point).fields.as_mut_slice()[0].bits = -999 };

    // Receive path (`s.theirs().get()`)
    let received = __faber_clif_v1_sermo_receive(arena, handle);
    let present = unsafe { received.as_ref() }.expect("record reply delivers one frame");
    assert_eq!(present.tag, crate::TAG_STRUCT);
    let cells = unsafe { crate::values::record_cells(present.bits as *const crate::Record) };
    assert_eq!(cells.len(), 3);
    assert_eq!(
        (cells[0].0.as_str(), cells[0].1, cells[0].2),
        ("x", crate::TAG_INT, 3)
    );
    assert_eq!(
        (cells[1].0.as_str(), cells[1].1, cells[1].2),
        ("y", crate::TAG_INT, 4)
    );
    assert_eq!(cells[2].0, "label");
    assert_eq!(cells[2].1, crate::TAG_TEXT);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(cells[2].2 as *const u8)) },
        "origin"
    );
    assert!(__faber_clif_v1_sermo_receive(arena, handle).is_null());

    // List materialization path (`call 'geom:point' ↦ list<Point>`)
    let as_list = __faber_clif_v1_conversation_materialize_list(
        arena,
        handle,
        std::ptr::null_mut(),
        crate::TAG_STRUCT,
        1,
    );
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 0);
    let list_items = unsafe { (*as_list).items.as_slice() };
    assert_eq!(list_items.len(), 1);
    assert_eq!(list_items[0].0, crate::TAG_STRUCT);
    let list_cells =
        unsafe { crate::values::record_cells(list_items[0].1 as *const crate::Record) };
    assert_eq!(list_cells[0].2, 3);
    assert_eq!(list_cells[1].2, 4);

    // Open-data materialization path (`loose ↦ value`)
    let as_valor = __faber_clif_v1_sermo_materialize_valor(arena, handle, std::ptr::null_mut());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 0);
    let valor = unsafe { as_valor.as_ref() }.expect("record materializes as present value");
    assert_eq!(valor.tag, crate::TAG_STRUCT);
    let valor_cells = unsafe { crate::values::record_cells(valor.bits as *const crate::Record) };
    assert_eq!(valor_cells[0].2, 3);
    assert_eq!(valor_cells[1].2, 4);
}

#[test]
fn generator_string_f64_i32_and_record_routes_deliver_ordered_values_and_complete() {
    let arena = crate::test_arena_ptr();

    // 1. string generator
    unsafe extern "C" fn str_body(env: *mut std::ffi::c_void) -> i64 {
        let arena = unsafe { *(env as *const *const crate::Arena) };
        for piece in [&b"alpha"[..], &b"beta"[..], &b"gamma"[..]] {
            let text = crate::text_new(arena, piece);
            if unsafe { crate::producer::__faber_clif_v1_producer_yield(arena, text as i64) } != 1 {
                return 0;
            }
        }
        0
    }
    let env = [arena as u128, 0];

    let str_recv = open_handler(arena, "gen:strs-recv");
    assert_eq!(
        unsafe {
            __faber_clif_v1_conversation_set_handler_producer(
                arena,
                str_recv,
                Some(str_body),
                env.as_ptr(),
                32,
                -1,
                crate::TAG_TEXT,
            )
        },
        1
    );
    let mut got_strs = Vec::new();
    loop {
        let frame = __faber_clif_v1_sermo_receive(arena, str_recv);
        let Some(present) = (unsafe { frame.as_ref() }) else {
            break;
        };
        assert_eq!(present.tag, crate::TAG_TEXT);
        got_strs.push(
            unsafe { crate::text_str(crate::text_bytes(present.bits as *const u8)) }.into_owned(),
        );
    }
    assert_eq!(got_strs, ["alpha", "beta", "gamma"]);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, str_recv), 0);

    let str_list = open_handler(arena, "gen:strs-list");
    assert_eq!(
        unsafe {
            __faber_clif_v1_conversation_set_handler_producer(
                arena,
                str_list,
                Some(str_body),
                env.as_ptr(),
                32,
                -1,
                crate::TAG_TEXT,
            )
        },
        1
    );
    let materialized =
        __faber_clif_v1_sermo_materialize_strs(arena, str_list, std::ptr::null_mut());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, str_list), 0);
    let items: Vec<String> = unsafe { (*materialized).items.as_slice() }
        .iter()
        .map(|&(tag, bits)| {
            assert_eq!(tag, crate::TAG_TEXT);
            unsafe { crate::text_str(crate::text_bytes(bits as *const u8)) }.into_owned()
        })
        .collect();
    assert_eq!(items, ["alpha", "beta", "gamma"]);
    let joined = __faber_clif_v1_sermo_materialize_text(arena, str_list, std::ptr::null());
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(joined)) },
        "alphabetagamma"
    );

    // 2. f64 generator
    unsafe extern "C" fn float_body(env: *mut std::ffi::c_void) -> i64 {
        let arena = unsafe { *(env as *const *const crate::Arena) };
        for value in [1.5_f64, -2.25_f64, 3.75_f64] {
            let bits = value.to_bits() as i64;
            if unsafe { crate::producer::__faber_clif_v1_producer_yield(arena, bits) } != 1 {
                return 0;
            }
        }
        0
    }
    let float_list_h = open_handler(arena, "gen:floats");
    assert_eq!(
        unsafe {
            __faber_clif_v1_conversation_set_handler_producer(
                arena,
                float_list_h,
                Some(float_body),
                env.as_ptr(),
                32,
                -1,
                crate::TAG_FLOAT,
            )
        },
        1
    );
    let float_list = __faber_clif_v1_conversation_materialize_list(
        arena,
        float_list_h,
        std::ptr::null_mut(),
        crate::TAG_FLOAT,
        1,
    );
    assert_eq!(__faber_clif_v1_sermo_failed(arena, float_list_h), 0);
    let got_floats: Vec<f64> = unsafe { (*float_list).items.as_slice() }
        .iter()
        .map(|&(tag, bits)| {
            assert_eq!(tag, crate::TAG_FLOAT);
            f64::from_bits(bits.cast_unsigned())
        })
        .collect();
    assert_eq!(got_floats, [1.5, -2.25, 3.75]);
    assert_eq!(
        __faber_clif_v1_sermo_materialize_f64(arena, float_list_h, 0.0),
        1.5
    );

    // 3. i32 generator
    unsafe extern "C" fn i32_body(env: *mut std::ffi::c_void) -> i64 {
        let arena = unsafe { *(env as *const *const crate::Arena) };
        for value in [10_i64, -20_i64, 30_i64] {
            if unsafe { crate::producer::__faber_clif_v1_producer_yield(arena, value) } != 1 {
                return 0;
            }
        }
        0
    }
    let i32_h = open_handler(arena, "gen:i32s");
    assert_eq!(
        unsafe {
            __faber_clif_v1_conversation_set_handler_producer(
                arena,
                i32_h,
                Some(i32_body),
                env.as_ptr(),
                32,
                -1,
                crate::TAG_INT,
            )
        },
        1
    );
    let i32_list = __faber_clif_v1_conversation_materialize_list(
        arena,
        i32_h,
        std::ptr::null_mut(),
        crate::TAG_INT,
        1,
    );
    assert_eq!(__faber_clif_v1_sermo_failed(arena, i32_h), 0);
    assert_eq!(
        unsafe { (*i32_list).items.as_slice() },
        &[
            (crate::TAG_INT, 10),
            (crate::TAG_INT, -20),
            (crate::TAG_INT, 30)
        ]
    );
    assert_eq!(
        __faber_clif_v1_sermo_materialize_integer(
            arena,
            i32_h,
            -1,
            i64::from(i32::MIN),
            i64::from(i32::MAX),
        ),
        10
    );

    // 4. record generator mutating its local record between yields (proves per-yield deep copy)
    unsafe extern "C" fn record_body(env: *mut std::ffi::c_void) -> i64 {
        let arena = unsafe { *(env as *const *const crate::Arena) };
        let rec = make_record(arena, "Row", &[("id", crate::TAG_INT, 1)]);
        if unsafe { crate::producer::__faber_clif_v1_producer_yield(arena, rec as i64) } != 1 {
            return 0;
        }
        unsafe { (*rec).fields.as_mut_slice()[0].bits = 2 };
        let _ = unsafe { crate::producer::__faber_clif_v1_producer_yield(arena, rec as i64) };
        0
    }
    let rec_h = open_handler(arena, "gen:records");
    assert_eq!(
        unsafe {
            __faber_clif_v1_conversation_set_handler_producer(
                arena,
                rec_h,
                Some(record_body),
                env.as_ptr(),
                32,
                -1,
                crate::TAG_STRUCT,
            )
        },
        1
    );
    let rec_list = __faber_clif_v1_conversation_materialize_list(
        arena,
        rec_h,
        std::ptr::null_mut(),
        crate::TAG_STRUCT,
        1,
    );
    assert_eq!(__faber_clif_v1_sermo_failed(arena, rec_h), 0);
    let ids: Vec<i64> = unsafe { (*rec_list).items.as_slice() }
        .iter()
        .map(|&(tag, bits)| {
            assert_eq!(tag, crate::TAG_STRUCT);
            let cells = unsafe { crate::values::record_cells(bits as *const crate::Record) };
            cells[0].2
        })
        .collect();
    assert_eq!(ids, [1, 2]);
}

#[test]
fn single_turn_regressions_and_typed_generator_error_keep_expected_behavior() {
    let arena = crate::test_arena_ptr();

    // Single-turn int, string, and void regressions
    let int_h = open_handler(arena, "reg:int");
    __faber_clif_v1_sermo_set_handler_reply(arena, int_h, crate::TAG_INT, 42);
    assert_eq!(__faber_clif_v1_sermo_materialize_i64(arena, int_h, -1), 42);

    let str_h = open_handler(arena, "reg:str");
    let hi = crate::text_new(arena, b"hello");
    __faber_clif_v1_sermo_set_handler_reply(arena, str_h, crate::TAG_TEXT, hi as i64);
    let got_hi = __faber_clif_v1_sermo_materialize_text(arena, str_h, std::ptr::null());
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(got_hi)) },
        "hello"
    );

    let void_h = open_handler(arena, "reg:void");
    __faber_clif_v1_sermo_set_handler_reply(arena, void_h, crate::TAG_UNIT, 0);
    __faber_clif_v1_sermo_drain(arena, void_h);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, void_h), 0);
    assert!(__faber_clif_v1_sermo_receive(arena, void_h).is_null());

    // Failing string generator surfaces error on materialize and close
    unsafe extern "C" fn failing_str_body(env: *mut std::ffi::c_void) -> i64 {
        let env = env as *mut u128;
        let arena = unsafe { *env as *const crate::Arena };
        let first = crate::text_new(arena, b"first");
        if unsafe { crate::producer::__faber_clif_v1_producer_yield(arena, first as i64) } != 1 {
            return 0;
        }
        let err = crate::text_new(arena, b"stream boom");
        unsafe { *env.add(1) = err as u128 };
        1
    }
    let fail_h = open_handler(arena, "gen:str-fail");
    let env = [arena as u128, 0];
    assert_eq!(
        unsafe {
            __faber_clif_v1_conversation_set_handler_producer(
                arena,
                fail_h,
                Some(failing_str_body),
                env.as_ptr(),
                32,
                16,
                crate::TAG_TEXT,
            )
        },
        1
    );
    assert!(__faber_clif_v1_sermo_materialize_strs(arena, fail_h, std::ptr::null_mut()).is_null());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, fail_h), 1);
    let fault = __faber_clif_v1_sermo_fault_message(arena, fail_h);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(fault)) },
        "stream boom"
    );
    assert_eq!(__faber_clif_v1_sermo_close(arena, fail_h), 1);
    assert_eq!(__faber_clif_v1_sermo_close_failed(arena, fail_h), 1);
    let close_msg = __faber_clif_v1_sermo_close_error(arena, fail_h);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(close_msg)) },
        "stream boom"
    );
}

#[test]
fn single_turn_nested_list_reply_collects_one_level_deeper_without_losing_a_level() {
    fn float_cells(list: *mut crate::List) -> Vec<f64> {
        unsafe { (*list).items.as_slice() }
            .iter()
            .map(|&(tag, bits)| {
                assert_eq!(tag, crate::TAG_FLOAT);
                f64::from_bits(bits.cast_unsigned())
            })
            .collect()
    }

    let arena = crate::test_arena_ptr();

    // Single-turn reply R = [[1.0, 2.0]] (`list<list<f64>>`).
    let inner = crate::list_new_from(
        arena,
        &[
            (crate::TAG_FLOAT, 1.0_f64.to_bits() as i64),
            (crate::TAG_FLOAT, 2.0_f64.to_bits() as i64),
        ],
    );
    let reply = crate::list_new_from(arena, &[(crate::TAG_LIST, inner as i64)]);
    let handle = open_handler(arena, "bad:nested-floats");
    __faber_clif_v1_sermo_set_handler_reply(arena, handle, crate::TAG_LIST, reply as i64);

    // Collect form: `ch ↦ list<list<list<f64>>>` (depth 3) wraps the one reply
    // instead of unwrapping it as the target, which previously handed float
    // cells to list readers and segfaulted on iteration.
    let collected = __faber_clif_v1_conversation_materialize_list(
        arena,
        handle,
        std::ptr::null_mut(),
        crate::TAG_LIST,
        3,
    );
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 0);
    let collected_items = unsafe { (*collected).items.as_slice() };
    assert_eq!(collected_items.len(), 1);
    assert_eq!(collected_items[0].0, crate::TAG_LIST);
    let middle = collected_items[0].1 as *mut crate::List;
    let middle_items = unsafe { (*middle).items.as_slice() };
    assert_eq!(middle_items.len(), 1);
    assert_eq!(middle_items[0].0, crate::TAG_LIST);
    assert_eq!(
        float_cells(middle_items[0].1 as *mut crate::List),
        [1.0, 2.0]
    );

    // Direct form: `ch ↦ list<list<f64>>` (depth 2) answers the reply as-is.
    let direct = __faber_clif_v1_conversation_materialize_list(
        arena,
        handle,
        std::ptr::null_mut(),
        crate::TAG_LIST,
        2,
    );
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 0);
    let direct_items = unsafe { (*direct).items.as_slice() };
    assert_eq!(direct_items.len(), 1);
    assert_eq!(direct_items[0].0, crate::TAG_LIST);
    assert_eq!(
        float_cells(direct_items[0].1 as *mut crate::List),
        [1.0, 2.0]
    );
}
