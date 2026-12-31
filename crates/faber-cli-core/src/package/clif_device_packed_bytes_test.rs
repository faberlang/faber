//! Unit tests for direct zero-expansion `PackedByteList` and `ByteListCarrier` tensor decoding.

use super::*;
use crate::package::clif_device::cells::{
    lookup_tensor, push_cell, tensor_get, tensor_get_rank1, text_cell,
};
use crate::package::clif_device::{record_tensor_specs, tensor_length};

fn install_test_bridge(label: &str) {
    install_host_tensors(
        Vec::new(),
        PathBuf::from(label),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        },
    );
}

unsafe fn make_packed_bytes(arena: &Arena, bytes: &[u8]) -> *mut PackedByteList {
    let list = faber_rt_clif::__faber_clif_v1_packed_byte_list_new(arena);
    for &byte in bytes {
        unsafe { faber_rt_clif::__faber_clif_v1_packed_byte_list_push(arena, list, byte) };
    }
    list
}

unsafe fn make_shape_list(arena: &Arena, dims: &[i64]) -> *mut List {
    let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
    for &dim in dims {
        unsafe { push_cell(arena, list, abi::TAG_INT as i32, dim) };
    }
    list
}

#[test]
fn tensor_from_packed_bytes_decodes_dense_and_small_widths() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_test_bridge("packed-bytes-dense-test");

        // Empty shapes with empty buffer.
        for dims in [&[0_i64][..], &[0_i64, 4][..]] {
            let handle = unsafe {
                tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &[]),
                    make_shape_list(arena, dims),
                    device::DENSE_KIND_U32,
                    0,
                )
            };
            assert_ne!(handle, 0);
            assert_eq!(unsafe { tensor_length(arena, handle) }, 0);
        }

        // U32 LE and BE.
        let words: [u32; 3] = [0x0102_0304, 0xdead_beef, 0x8000_0001];
        for flags in [0, 1] {
            let raw: Vec<u8> = words
                .iter()
                .flat_map(|w| {
                    if flags == 1 {
                        w.to_be_bytes()
                    } else {
                        w.to_le_bytes()
                    }
                })
                .collect();
            let handle = unsafe {
                tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &raw),
                    make_shape_list(arena, &[3]),
                    device::DENSE_KIND_U32,
                    flags,
                )
            };
            assert_ne!(handle, 0);
            for (i, &w) in words.iter().enumerate() {
                assert_eq!(
                    unsafe { tensor_get_rank1(arena, handle, i as i64) } as u32,
                    w
                );
            }
            // Short buffer returns 0.
            let short = unsafe {
                tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &raw[..raw.len() - 1]),
                    make_shape_list(arena, &[3]),
                    device::DENSE_KIND_U32,
                    flags,
                )
            };
            assert_eq!(short, 0);
        }

        // F32 LE and BE.
        let floats: [f32; 3] = [-0.0, 1.5, -42.25];
        for flags in [0, 1] {
            let raw: Vec<u8> = floats
                .iter()
                .flat_map(|f| {
                    if flags == 1 {
                        f.to_be_bytes()
                    } else {
                        f.to_le_bytes()
                    }
                })
                .collect();
            let handle = unsafe {
                tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &raw),
                    make_shape_list(arena, &[3]),
                    device::DENSE_KIND_F32,
                    flags,
                )
            };
            assert_ne!(handle, 0);
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, handle);
                let got = tensor
                    .borrow()
                    .data
                    .with_slice::<f32, _>(|s| s.iter().map(|f| f.to_bits()).collect::<Vec<_>>());
                assert_eq!(got, Some(floats.iter().map(|f| f.to_bits()).collect()));
            });
        }

        // U8 direct copy.
        let u8_raw = [0_u8, 1, 127, 255];
        let u8_handle = unsafe {
            tensor_from_packed_bytes(
                arena,
                make_packed_bytes(arena, &u8_raw),
                make_shape_list(arena, &[2, 2]),
                device::DENSE_KIND_U8,
                0,
            )
        };
        assert_ne!(u8_handle, 0);
        with_bridge(arena, |state| {
            let tensor = lookup_tensor(arena, state, u8_handle);
            assert_eq!(
                tensor.borrow().data.with_slice::<u8, _>(|s| s.to_vec()),
                Some(u8_raw.to_vec())
            );
        });

        // Small widths: i8, i16 (LE/BE), u16 (LE/BE).
        let i8_handle = unsafe {
            tensor_from_packed_bytes(
                arena,
                make_packed_bytes(arena, &[0x80, 0xff, 0x00, 0x7f]),
                make_shape_list(arena, &[4]),
                device::TENSOR_KIND_I8,
                0,
            )
        };
        assert_ne!(i8_handle, 0);
        for (i, expected) in [-128_i64, -1, 0, 127].iter().enumerate() {
            assert_eq!(
                unsafe { tensor_get_rank1(arena, i8_handle, i as i64) },
                *expected
            );
        }

        let i16_vals: [i16; 2] = [-12345, 23456];
        for flags in [0, 1] {
            let raw: Vec<u8> = i16_vals
                .iter()
                .flat_map(|v| {
                    if flags == 1 {
                        v.to_be_bytes()
                    } else {
                        v.to_le_bytes()
                    }
                })
                .collect();
            let h_i16 = unsafe {
                tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &raw),
                    make_shape_list(arena, &[2]),
                    device::TENSOR_KIND_I16,
                    flags,
                )
            };
            let h_u16 = unsafe {
                tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &raw),
                    make_shape_list(arena, &[2]),
                    device::TENSOR_KIND_U16,
                    flags,
                )
            };
            assert_ne!(h_i16, 0);
            assert_ne!(h_u16, 0);
            for (i, &v) in i16_vals.iter().enumerate() {
                assert_eq!(
                    unsafe { tensor_get_rank1(arena, h_i16, i as i64) },
                    i64::from(v)
                );
                assert_eq!(
                    unsafe { tensor_get_rank1(arena, h_u16, i as i64) },
                    i64::from(v.cast_unsigned())
                );
            }
        }

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn packed_tensor_from_packed_bytes_decodes_and_zeroes_padding() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_test_bridge("packed-bytes-packed-int-test");

        // 2 rows of 3 unsigned 3-bit values: 1 word per row, high bits dirty.
        let dirty_words = [0xffff_ff80_u32 | 0b111_010_001, 0xaaaa_a000 | 0b101_000_011];
        let clean_words = [0b111_010_001_u32, 0b101_000_011];
        for big in [0, 1] {
            let raw: Vec<u8> = dirty_words
                .iter()
                .flat_map(|w| {
                    if big == 1 {
                        w.to_be_bytes()
                    } else {
                        w.to_le_bytes()
                    }
                })
                .collect();
            let handle = unsafe {
                packed_tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &raw),
                    make_shape_list(arena, &[2, 3]),
                    3,
                    0,
                    big,
                )
            };
            assert_ne!(handle, 0);
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, handle);
                let words = tensor
                    .borrow()
                    .data
                    .with_words_b32(|words| words.to_vec())
                    .expect("packed words");
                assert_eq!(words, clean_words);
            });
            // Length mismatch returns 0.
            let short = unsafe {
                packed_tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &raw[..7]),
                    make_shape_list(arena, &[2, 3]),
                    3,
                    0,
                    big,
                )
            };
            assert_eq!(short, 0);
        }

        // Empty shape returns a live empty tensor for empty bytes.
        let empty = unsafe {
            packed_tensor_from_packed_bytes(
                arena,
                make_packed_bytes(arena, &[]),
                make_shape_list(arena, &[0, 3]),
                3,
                0,
                0,
            )
        };
        assert_ne!(empty, 0);

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_from_record_packed_bytes_decodes_rows_and_checks_length() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        use radix::module::lexer::{Interner, Span};
        use radix_mir::{
            MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
            MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
        };
        use radix_types::{DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

        let mut types = TypeTable::new();
        let integer16 = types.sized_numeric(Primitive::Int, NumericWidth::I16);
        let integer8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
        let four = types.intern_index(IndexExpr::Literal(4));
        let array = types.bounded_array(integer8, four);
        let def = DefId(9911);
        let record_ty = types.intern(Type::Struct(def));
        let two = types.intern_index(IndexExpr::Literal(2));
        let tensor_type = types.intern(Type::Tensor(record_ty, two));
        let void = types.primitive(Primitive::Void);
        let mut interner = Interner::new();
        let n = interner.intern("n");
        let values = interner.intern("values");
        let mut context = MirValidationContext::new(&types);
        context.struct_fields.insert(
            def,
            handroll::FxHashMap::from_iter([
                (n, MirType::semantic(integer16)),
                (values, MirType::semantic(array)),
            ]),
        );
        context.struct_field_order.insert(def, vec![n, values]);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(tensor_type),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                }],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: MirType::semantic(void),
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let validated = ValidatedMir::new(program, context).expect("valid record tensor MIR");
        let (record_layouts, record_cells) = record_tensor_specs(&validated, &interner);
        install_test_bridge("packed-bytes-record-test");
        BRIDGE.with(|bridge| {
            let mut bridge = bridge.borrow_mut();
            let state = bridge.as_mut().expect("bridge installed");
            state.value_specs.record_layouts = record_layouts;
            state.value_specs.record_cells = record_cells;
        });

        let raw: [u8; 12] = [1, 0, 10, 20, 30, 40, 5, 0, 50, 60, 70, 80];
        unsafe {
            let shape = make_shape_list(arena, &[2]);
            let handle = tensor_from_record_packed_bytes(
                arena,
                make_packed_bytes(arena, &raw),
                shape,
                i64::from(record_ty.0),
            );
            assert_ne!(handle, 0);
            let idx1 = make_shape_list(arena, &[1]);
            let rec = tensor_get(arena, handle, idx1) as *mut faber_rt_clif::Record;
            assert_eq!(faber_rt_clif::__faber_clif_v1_record_get(arena, rec, 0), 5);
            // Length mismatch returns 0 without allocating.
            let short = tensor_from_record_packed_bytes(
                arena,
                make_packed_bytes(arena, &raw[..11]),
                shape,
                i64::from(record_ty.0),
            );
            assert_eq!(short, 0);
        }

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn byte_list_tensor_decodes_packed_text_and_list_carriers_directly() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_test_bridge("byte-list-carrier-direct-test");

        let words: [u32; 2] = [0x0102_0304, 0x0506_0708];
        let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        unsafe {
            let shape = make_shape_list(arena, &[2]);
            let packed = make_packed_bytes(arena, &raw);
            let text = text_cell(&raw) as *const u8;
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
            for &b in &raw {
                push_cell(arena, list, abi::TAG_BITS as i32, i64::from(b));
            }
            for (kind, handle) in [
                (abi::BYTE_LIST_CARRIER_PACKED, packed.cast_const().cast()),
                (abi::BYTE_LIST_CARRIER_TEXT, text),
                (abi::BYTE_LIST_CARRIER_LIST, list.cast_const().cast()),
            ] {
                let tensor =
                    byte_list_tensor(arena, kind, handle, shape, device::DENSE_KIND_U32, 0);
                assert_ne!(tensor, 0, "carrier kind {kind}");
                for (i, &w) in words.iter().enumerate() {
                    assert_eq!(tensor_get_rank1(arena, tensor, i as i64) as u32, w);
                }
            }
            let mismatch = byte_list_tensor(
                arena,
                abi::BYTE_LIST_CARRIER_PACKED,
                make_packed_bytes(arena, &raw[..4]).cast_const().cast(),
                shape,
                device::DENSE_KIND_U32,
                0,
            );
            assert_eq!(mismatch, 0);
        }

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_from_packed_bytes_traps_on_negative_shape() {
    const PROBE: &str = "FABER_TEST_PACKED_BYTES_NEG_SHAPE";
    const TEST_PATH: &str = "package::clif_device::packed_bytes::packed_bytes_test::tensor_from_packed_bytes_traps_on_negative_shape";
    if std::env::var_os(PROBE).is_some() {
        unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
            let arena = unsafe { &*pointer.cast::<Arena>() };
            install_test_bridge("packed-bytes-neg-shape-trap");
            unsafe {
                let _ = tensor_from_packed_bytes(
                    arena,
                    make_packed_bytes(arena, &[]),
                    make_shape_list(arena, &[-1]),
                    device::DENSE_KIND_U8,
                    0,
                );
            }
            std::process::exit(101);
        }
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), entry) };
        panic!("negative shape must trap, got {status}");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", TEST_PATH, "--nocapture"])
        .env(PROBE, "1")
        .output()
        .expect("spawn negative shape trap probe");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "expected trap exit: {stderr}");
    assert!(
        stderr.contains("size lift must be non-negative"),
        "unexpected trap message: {stderr}"
    );
}
