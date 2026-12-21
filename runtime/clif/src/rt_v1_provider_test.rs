use std::path::PathBuf;

use radix_runtime_contract::clif_cli::{Field, Kind, Source, encode_native_dispatch};

use crate::arena::Arena;
use crate::rt_v1::{
    __faber_rt_v1_array_get, __faber_rt_v1_array_length, __faber_rt_v1_array_new,
    __faber_rt_v1_array_push, __faber_rt_v1_valor_get_i64_or, __faber_rt_v1_valor_get_text_or,
    __faber_rt_v1_valor_i64, __faber_rt_v1_valor_text,
};
use crate::rt_v1_provider::*;
use crate::text::text_bytes;
use crate::values::{TAG_BOOL, TAG_FLOAT, TAG_INT, TAG_LIST, TAG_OPT, TAG_TEXT};
use crate::with_run_arena;

fn with_aligned_static_buf<R>(payload: &[u8], f: impl FnOnce(*const u8) -> R) -> R {
    let len = i64::try_from(payload.len()).expect("len fits i64");
    let mut raw = Vec::with_capacity(8 + payload.len());
    raw.extend_from_slice(&len.to_le_bytes());
    raw.extend_from_slice(payload);
    let words_len = raw.len().div_ceil(8);
    let mut words = vec![0_u64; words_len];
    let dst = words.as_mut_ptr().cast::<u8>();
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), dst, raw.len());
    }
    f(dst.cast_const())
}

fn push_boxed_val(
    arena_ptr: *const Arena,
    arr: *mut crate::rt_v1::RtArray,
    val: *mut crate::values::Present,
) {
    let bits = i64::try_from(val.addr()).expect("ptr fits i64");
    unsafe {
        __faber_rt_v1_array_push(arena_ptr, arr, bits);
    }
}

fn encode_fields(fields: &[Field<'_>]) -> String {
    let mut out = String::new();
    for field in fields {
        field.encode(&mut out);
    }
    out
}

fn run_isolated(test_name: &str, body: impl FnOnce()) {
    const ENV_KEY: &str = "FABER_RT_V1_PROVIDER_TEST_CHILD";
    if std::env::var_os(ENV_KEY).is_some() {
        body();
        return;
    }
    let exe = std::env::current_exe().expect("current test binary");
    let status = std::process::Command::new(exe)
        .arg("--exact")
        .arg(test_name)
        .arg("--nocapture")
        .env(ENV_KEY, "1")
        .status()
        .expect("spawn isolated test child");
    assert!(
        status.success(),
        "isolated test {test_name} failed with {status}"
    );
}

#[test]
fn rt_v1_arguments_captures_exact_argv_in_arena() {
    run_isolated(
        "rt_v1_provider::rt_v1_provider_test::rt_v1_arguments_captures_exact_argv_in_arena",
        || {
            let argv = vec![
                "alpha".to_owned(),
                "beta with spaces".to_owned(),
                "γ".to_owned(),
            ];
            unsafe {
                with_run_arena(argv.clone(), |raw_arena| {
                    let arena_ptr = raw_arena.cast::<Arena>();
                    let arr = __faber_rt_v1_arguments(arena_ptr);
                    assert!(!arr.is_null());
                    assert_eq!(__faber_rt_v1_array_length(arena_ptr, arr), 3);
                    for (idx, expected) in argv.iter().enumerate() {
                        let raw = __faber_rt_v1_array_get(
                            arena_ptr,
                            arr,
                            i64::try_from(idx).expect("idx fits i64"),
                        );
                        let text_ptr = raw as *const u8;
                        assert_eq!(text_bytes(text_ptr), expected.as_bytes());
                    }
                });
            }
        },
    );
}

#[test]
fn rt_v1_cli_dispatch_and_entry_record_unpack_all_field_kinds() {
    run_isolated(
        "rt_v1_provider::rt_v1_provider_test::rt_v1_cli_dispatch_and_entry_record_unpack_all_field_kinds",
        || {
            rt_v1_cli_dispatch_entry_body();
        },
    );
}

#[test]
fn rt_v1_cli_subcommand_dispatch_and_record() {
    run_isolated(
        "rt_v1_provider::rt_v1_provider_test::rt_v1_cli_subcommand_dispatch_and_record",
        || {
            rt_v1_cli_subcommand_body();
        },
    );
}

fn rt_v1_cli_dispatch_entry_body() {
    // Field order in input intentionally unsorted to verify lexical slot parity with LIR.
    let fields = [
        Field {
            name: "verbose",
            kind: Kind::Bool,
            source: Source::Option {
                short: "v",
                long: "verbose",
                flag: true,
            },
            default: Some("false"),
        },
        Field {
            name: "count",
            kind: Kind::Int,
            source: Source::Option {
                short: "n",
                long: "count",
                flag: false,
            },
            default: None,
        },
        Field {
            name: "name",
            kind: Kind::Text,
            source: Source::Operand { rest: false },
            default: None,
        },
        Field {
            name: "ratio",
            kind: Kind::Float,
            source: Source::Option {
                short: "r",
                long: "ratio",
                flag: false,
            },
            default: Some("1.5"),
        },
        Field {
            name: "raw",
            kind: Kind::Bytes,
            source: Source::Option {
                short: "b",
                long: "raw",
                flag: false,
            },
            default: Some("ok"),
        },
        Field {
            name: "rest",
            kind: Kind::Text,
            source: Source::Operand { rest: true },
            default: None,
        },
    ];
    let descriptor = encode_fields(&fields);
    // Lexically sorted slots: 0=count, 1=name, 2=ratio, 3=raw, 4=rest, 5=verbose.
    let argv = [
        "-v",
        "--count=7",
        "--ratio",
        "2.25",
        "hello",
        "extra1",
        "extra2",
    ]
    .map(str::to_owned)
    .to_vec();

    unsafe {
        with_run_arena(argv, |raw_arena| {
            let arena_ptr = raw_arena.cast::<Arena>();
            let rec = __faber_rt_v1_cli_entry_record(
                arena_ptr,
                descriptor.as_ptr(),
                i64::try_from(descriptor.len()).expect("len"),
            );
            assert!(!rec.is_null());

            // 0: count (Option<Int>)
            assert_eq!(
                __faber_rt_v1_cli_record_field_tag(arena_ptr, rec, 0),
                TAG_OPT
            );
            assert_eq!(
                __faber_rt_v1_cli_record_field_opt_tag(arena_ptr, rec, 0),
                TAG_INT
            );
            assert_eq!(
                __faber_rt_v1_cli_record_field_opt_bits(arena_ptr, rec, 0),
                7
            );

            // 1: name (Text)
            assert_eq!(
                __faber_rt_v1_cli_record_field_tag(arena_ptr, rec, 1),
                TAG_TEXT
            );
            let name_ptr = __faber_rt_v1_cli_record_field_bits(arena_ptr, rec, 1) as *const u8;
            assert_eq!(text_bytes(name_ptr), b"hello");

            // 2: ratio (Float)
            assert_eq!(
                __faber_rt_v1_cli_record_field_tag(arena_ptr, rec, 2),
                TAG_FLOAT
            );
            let ratio_bits = __faber_rt_v1_cli_record_field_bits(arena_ptr, rec, 2);
            assert!((f64::from_bits(ratio_bits.cast_unsigned()) - 2.25).abs() < f64::EPSILON);

            // 3: raw (Bytes -> length-prefixed HandleKind::Bytes)
            assert_eq!(
                __faber_rt_v1_cli_record_field_tag(arena_ptr, rec, 3),
                TAG_LIST
            );
            let bytes_ptr = __faber_rt_v1_cli_record_field_bytes(arena_ptr, rec, 3);
            let len = std::ptr::read(bytes_ptr.cast::<i64>());
            assert_eq!(len, 2);
            assert_eq!(std::slice::from_raw_parts(bytes_ptr.add(8), 2), b"ok");

            // 4: rest (List<Text> wrapped as RtArray)
            assert_eq!(
                __faber_rt_v1_cli_record_field_tag(arena_ptr, rec, 4),
                TAG_LIST
            );
            let rest_arr = __faber_rt_v1_cli_record_field_array(arena_ptr, rec, 4, 14);
            assert_eq!(__faber_rt_v1_array_length(arena_ptr, rest_arr), 2);
            let item0 = __faber_rt_v1_array_get(arena_ptr, rest_arr, 0) as *const u8;
            let item1 = __faber_rt_v1_array_get(arena_ptr, rest_arr, 1) as *const u8;
            assert_eq!(text_bytes(item0), b"extra1");
            assert_eq!(text_bytes(item1), b"extra2");

            // 5: verbose (Bool)
            assert_eq!(
                __faber_rt_v1_cli_record_field_tag(arena_ptr, rec, 5),
                TAG_BOOL
            );
            assert_eq!(__faber_rt_v1_cli_record_field_bits(arena_ptr, rec, 5), 1);

            // Out-of-bounds slot returns safe sentinels.
            assert_eq!(__faber_rt_v1_cli_record_field_tag(arena_ptr, rec, 99), -1);
            assert_eq!(__faber_rt_v1_cli_record_field_bits(arena_ptr, rec, 99), 0);
            assert_eq!(
                __faber_rt_v1_cli_record_field_opt_tag(arena_ptr, rec, 99),
                -1
            );
        });
    }
}

fn rt_v1_cli_subcommand_body() {
    // Subcommand dispatch and subcommand record parsing.
    let globals = encode_fields(&[Field {
        name: "flag",
        kind: Kind::Bool,
        source: Source::Option {
            short: "f",
            long: "flag",
            flag: true,
        },
        default: Some("false"),
    }]);
    let mut dispatch_desc = String::new();
    encode_native_dispatch(
        &mut dispatch_desc,
        &globals,
        [&["run", "r"][..], &["info"][..]],
    );
    let sub_desc = encode_fields(&[
        Field {
            name: "flag",
            kind: Kind::Bool,
            source: Source::Option {
                short: "f",
                long: "flag",
                flag: true,
            },
            default: Some("false"),
        },
        Field {
            name: "target",
            kind: Kind::Text,
            source: Source::Operand { rest: false },
            default: None,
        },
    ]);

    unsafe {
        with_run_arena(
            ["-f", "r", "widget"].map(str::to_owned).to_vec(),
            |raw_arena| {
                let arena_ptr = raw_arena.cast::<Arena>();
                let idx = __faber_rt_v1_cli_dispatch(
                    arena_ptr,
                    dispatch_desc.as_ptr(),
                    i64::try_from(dispatch_desc.len()).expect("len"),
                );
                assert_eq!(idx, 0);
                let rec = __faber_rt_v1_cli_subcommand_record(
                    arena_ptr,
                    sub_desc.as_ptr(),
                    i64::try_from(sub_desc.len()).expect("len"),
                );
                // Sorted: 0=flag, 1=target
                assert_eq!(__faber_rt_v1_cli_record_field_bits(arena_ptr, rec, 0), 1);
                let target = __faber_rt_v1_cli_record_field_bits(arena_ptr, rec, 1) as *const u8;
                assert_eq!(text_bytes(target), b"widget");
            },
        );
    }
}

#[test]
fn rt_v1_cli_optional_option_absent_returns_negative_opt_tag() {
    run_isolated(
        "rt_v1_provider::rt_v1_provider_test::rt_v1_cli_optional_option_absent_returns_negative_opt_tag",
        || {
            let descriptor = encode_fields(&[Field {
                name: "note",
                kind: Kind::Text,
                source: Source::Option {
                    short: "",
                    long: "note",
                    flag: false,
                },
                default: None,
            }]);
            unsafe {
                with_run_arena(Vec::new(), |raw_arena| {
                    let arena_ptr = raw_arena.cast::<Arena>();
                    let rec = __faber_rt_v1_cli_entry_record(
                        arena_ptr,
                        descriptor.as_ptr(),
                        i64::try_from(descriptor.len()).expect("len"),
                    );
                    assert_eq!(
                        __faber_rt_v1_cli_record_field_tag(arena_ptr, rec, 0),
                        TAG_OPT
                    );
                    assert_eq!(
                        __faber_rt_v1_cli_record_field_opt_tag(arena_ptr, rec, 0),
                        -1
                    );
                    assert_eq!(
                        __faber_rt_v1_cli_record_field_opt_bits(arena_ptr, rec, 0),
                        0
                    );
                });
            }
        },
    );
}

#[test]
fn rt_v1_provider_call_executes_live_faber_leaves() {
    run_isolated(
        "rt_v1_provider::rt_v1_provider_test::rt_v1_provider_call_executes_live_faber_leaves",
        || {
            rt_v1_provider_leaves_body();
        },
    );
}

fn rt_v1_provider_leaves_body() {
    let tmp_base: PathBuf =
        std::env::temp_dir().join(format!("faber-rt-v1-provider-test-{}", std::process::id()));
    let _created = std::fs::create_dir_all(&tmp_base);
    let file_path = tmp_base.join("roundtrip.txt");
    let file_path_str = file_path.to_string_lossy().into_owned();
    let dir_str = tmp_base.to_string_lossy().into_owned();

    unsafe {
        with_run_arena(
            ["arg0".to_owned(), "arg1".to_owned()].to_vec(),
            |raw_arena| {
                let arena_ptr = raw_arena.cast::<Arena>();

                // 1. Built-in echo round-trip via boxed RtArray args.
                with_aligned_static_buf(b"faber:echo", |route| {
                    with_aligned_static_buf(b"hello-provider", |msg| {
                        let args = __faber_rt_v1_array_new(arena_ptr, 15);
                        push_boxed_val(arena_ptr, args, __faber_rt_v1_valor_text(arena_ptr, msg));
                        let got = __faber_rt_v1_provider_call_text_or(
                            arena_ptr,
                            route,
                            args,
                            std::ptr::null(),
                        );
                        assert!(!got.is_null(), "faber:echo text reply was null");
                        assert_eq!(text_bytes(got), b"hello-provider");

                        let got_val = __faber_rt_v1_provider_call(arena_ptr, route, args);
                        assert!(!got_val.is_null(), "faber:echo valor reply was null");
                        let unboxed =
                            __faber_rt_v1_valor_get_text_or(arena_ptr, got_val, std::ptr::null());
                        assert!(!unboxed.is_null(), "faber:echo unboxed text was null");
                        assert_eq!(text_bytes(unboxed), b"hello-provider");
                    });
                });

                // 2. norma:process live leaf routes (pid, cwd).
                with_aligned_static_buf(b"processus:identitas", |route| {
                    let pid =
                        __faber_rt_v1_provider_call_i64_or(arena_ptr, route, std::ptr::null(), -1);
                    assert_eq!(pid, i64::from(std::process::id()));
                });
                with_aligned_static_buf(b"processus:sedes", |route| {
                    let cwd = __faber_rt_v1_provider_call_text_or(
                        arena_ptr,
                        route,
                        std::ptr::null(),
                        std::ptr::null(),
                    );
                    assert!(!cwd.is_null(), "processus:sedes returned null");
                    assert!(!text_bytes(cwd).is_empty());
                });

                // 3. norma:time live leaf route (monotonicum).
                with_aligned_static_buf(b"tempus:monotonicum", |route| {
                    let t1 =
                        __faber_rt_v1_provider_call_i64_or(arena_ptr, route, std::ptr::null(), -1);
                    let t2 =
                        __faber_rt_v1_provider_call_i64_or(arena_ptr, route, std::ptr::null(), -1);
                    assert!(t1 >= 0 && t2 >= t1);
                });

                // 4. norma:fs live round-trip (scribe, exstat, lege, amputa).
                with_aligned_static_buf(file_path_str.as_bytes(), |p| {
                    with_aligned_static_buf(b"faber-fs-payload", |content| {
                        with_aligned_static_buf(b"solum:scribe", |route| {
                            let args = __faber_rt_v1_array_new(arena_ptr, 15);
                            push_boxed_val(arena_ptr, args, __faber_rt_v1_valor_text(arena_ptr, p));
                            push_boxed_val(
                                arena_ptr,
                                args,
                                __faber_rt_v1_valor_text(arena_ptr, content),
                            );
                            let _res = __faber_rt_v1_provider_call(arena_ptr, route, args);
                        });
                    });
                    with_aligned_static_buf(b"solum:exstat", |route| {
                        let args = __faber_rt_v1_array_new(arena_ptr, 15);
                        push_boxed_val(arena_ptr, args, __faber_rt_v1_valor_text(arena_ptr, p));
                        let exists = __faber_rt_v1_provider_call_i1_or(arena_ptr, route, args, 0);
                        assert_eq!(exists, 1);
                    });
                    with_aligned_static_buf(b"solum:lege", |route| {
                        let args = __faber_rt_v1_array_new(arena_ptr, 15);
                        push_boxed_val(arena_ptr, args, __faber_rt_v1_valor_text(arena_ptr, p));
                        let read_back = __faber_rt_v1_provider_call_text_or(
                            arena_ptr,
                            route,
                            args,
                            std::ptr::null(),
                        );
                        assert!(!read_back.is_null(), "solum:lege returned null");
                        assert_eq!(text_bytes(read_back), b"faber-fs-payload");
                    });
                });

                // Clean up temp dir via leaf route.
                with_aligned_static_buf(dir_str.as_bytes(), |d| {
                    with_aligned_static_buf(b"solum:amputa", |route| {
                        let args = __faber_rt_v1_array_new(arena_ptr, 15);
                        push_boxed_val(arena_ptr, args, __faber_rt_v1_valor_text(arena_ptr, d));
                        let _res = __faber_rt_v1_provider_call(arena_ptr, route, args);
                    });
                });

                // 5. Verify echo on integer survives valor unboxing.
                with_aligned_static_buf(b"faber:echo", |route| {
                    let args = __faber_rt_v1_array_new(arena_ptr, 15);
                    push_boxed_val(arena_ptr, args, __faber_rt_v1_valor_i64(arena_ptr, 42));
                    let echoed = __faber_rt_v1_provider_call(arena_ptr, route, args);
                    assert_eq!(__faber_rt_v1_valor_get_i64_or(arena_ptr, echoed, -1), 42);
                });
            },
        );
    }
}

fn run_isolated_expect_trap(test_name: &str, expected_substr: &str, body: impl FnOnce()) {
    const ENV_KEY: &str = "FABER_RT_V1_PROVIDER_TEST_CHILD";
    if std::env::var_os(ENV_KEY).is_some() {
        body();
        return;
    }
    let exe = std::env::current_exe().expect("current test binary");
    let output = std::process::Command::new(exe)
        .arg("--exact")
        .arg(test_name)
        .arg("--nocapture")
        .env(ENV_KEY, "1")
        .output()
        .expect("spawn isolated trap test child");
    assert!(
        !output.status.success(),
        "expected {test_name} to trap with nonzero exit status"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(expected_substr),
        "expected stderr to contain {expected_substr:?}, got: {stderr:?}"
    );
}

#[test]
fn rt_v1_provider_unknown_route_traps_nonzero() {
    run_isolated_expect_trap(
        "rt_v1_provider::rt_v1_provider_test::rt_v1_provider_unknown_route_traps_nonzero",
        "unknown provider route",
        || unsafe {
            with_run_arena(Vec::new(), |raw_arena| {
                let arena_ptr = raw_arena.cast::<Arena>();
                with_aligned_static_buf(b"unknown:route", |route| {
                    let _ =
                        __faber_rt_v1_provider_call_i64_or(arena_ptr, route, std::ptr::null(), 99);
                });
            });
        },
    );
}

#[test]
fn rt_v1_cli_nested_bytes_rest_wraps_inner_rt_arrays() {
    run_isolated(
        "rt_v1_provider::rt_v1_provider_test::rt_v1_cli_nested_bytes_rest_wraps_inner_rt_arrays",
        || {
            let fields = [Field {
                name: "data",
                kind: Kind::Bytes,
                source: Source::Operand { rest: true },
                default: None,
            }];
            let desc = encode_fields(&fields);
            unsafe {
                with_run_arena(vec!["Az".to_owned(), "Q".to_owned()], |raw_arena| {
                    let arena = raw_arena.cast::<Arena>();
                    let rec = __faber_rt_v1_cli_entry_record(
                        arena,
                        desc.as_ptr(),
                        i64::try_from(desc.len()).expect("len fits i64"),
                    );
                    assert!(!rec.is_null());
                    let outer = __faber_rt_v1_cli_record_field_array(arena, rec, 0, 7);
                    assert!(!outer.is_null());
                    assert_eq!(__faber_rt_v1_array_length(arena, outer), 2);
                    let row0 =
                        __faber_rt_v1_array_get(arena, outer, 0) as *const crate::rt_v1::RtArray;
                    let row1 =
                        __faber_rt_v1_array_get(arena, outer, 1) as *const crate::rt_v1::RtArray;
                    assert_eq!(__faber_rt_v1_array_length(arena, row0), 2);
                    assert_eq!(__faber_rt_v1_array_length(arena, row1), 1);
                    assert_eq!(__faber_rt_v1_array_get(arena, row0, 0), i64::from(b'A'));
                    assert_eq!(__faber_rt_v1_array_get(arena, row0, 1), i64::from(b'z'));
                    assert_eq!(__faber_rt_v1_array_get(arena, row1, 0), i64::from(b'Q'));
                });
            }
        },
    );
}

#[test]
fn rt_v1_provider_missing_file_traps_nonzero() {
    run_isolated_expect_trap(
        "rt_v1_provider::rt_v1_provider_test::rt_v1_provider_missing_file_traps_nonzero",
        "error:",
        || unsafe {
            with_run_arena(Vec::new(), |raw_arena| {
                let arena_ptr = raw_arena.cast::<Arena>();
                with_aligned_static_buf(b"solum:lege", |route| {
                    with_aligned_static_buf(
                        b"/tmp/faber-rt-v1-nonexistent-file-for-trap-test.txt",
                        |missing| {
                            let args = __faber_rt_v1_array_new(arena_ptr, 15);
                            push_boxed_val(
                                arena_ptr,
                                args,
                                __faber_rt_v1_valor_text(arena_ptr, missing),
                            );
                            let _ = __faber_rt_v1_provider_call_text_or(
                                arena_ptr,
                                route,
                                args,
                                std::ptr::null(),
                            );
                        },
                    );
                });
            });
        },
    );
}
