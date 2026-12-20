use super::{promote_to_arena, try_promote_to_arena};
use crate::arena::{
    Arena, ArenaBuf, ArenaPointer, arena_detach_active, arena_enter_child, arena_release_child,
};
use crate::complex::{__faber_clif_v1_complex_new, complex_eq, complex_ref};
use crate::dec::{self, __faber_clif_v1_dec_binary, __faber_clif_v1_dec_int};
use crate::inf;
use crate::ins::{self, __faber_clif_v1_ins_from_epoch};
use crate::list::{List, list_new_from, list_ref};
use crate::map::{Map, map_equal, map_find, map_new_from_entries};
use crate::pages::{self, __faber_clif_v1_pages_zero};
use crate::tensor::{
    __faber_clif_v1_tensor_create, __faber_clif_v1_tensor_create_lanes, __faber_clif_v1_tensor_get,
    __faber_clif_v1_tensor_set, __faber_clif_v1_tensor_transpose,
};
use crate::text::{
    __faber_clif_v1_text_slice, TextView, ascii_single_handle, char_text, empty_text_handle,
    text_bytes, text_new, text_str,
};
use crate::values::{
    __faber_clif_v1_matrix_new, __faber_clif_v1_opt_some, __faber_clif_v1_opt_some_wide,
    __faber_clif_v1_record_new, __faber_clif_v1_record_set, __faber_clif_v1_record_set_wide,
    Matrix, Present, Record, TAG_BITS, TAG_BITS_WIDTH_BASE, TAG_BOOL, TAG_CHAR, TAG_COMPLEX,
    TAG_DEC, TAG_FLOAT, TAG_FLOAT32, TAG_FUNCTION_CODE, TAG_INF, TAG_INS, TAG_INT, TAG_LEDGER,
    TAG_LIST, TAG_MAP, TAG_MATCH, TAG_MATRIX, TAG_OPT, TAG_PAGES, TAG_REGEX, TAG_STRUCT,
    TAG_TENSOR, TAG_TENSOR_VALUE, TAG_TEXT, TAG_TUPLE, TAG_U64, TAG_UNIT, TAG_WIDE_BITS,
    TAG_WIDE_INT,
};
use crate::wide_limbs::{__faber_clif_v1_wide_limbs_from_i64, wide_slot_words};
use radix_runtime_contract::clif_shapes::FaberClifRecordField;

const F64_PACKED_FMT: i32 = (1 << 16) | (11 << 8) | 52;
const F32_PACKED_FMT: i32 = (1 << 16) | (8 << 8) | 23;

/// Run `build` inside a fresh child arena, detach, promote `(tag, bits)` into the
/// parent, release the child back to the pool, then clobber the pooled child chunk
/// with fresh allocations filled with `0xA5` so any dangling pointer fails loudly.
fn promote_and_clobber(
    root: *const Arena,
    build: impl FnOnce(*const Arena) -> (i32, i64),
) -> (i32, i64, *const Arena) {
    let prev = arena_enter_child(root);
    let (tag, bits) = build(root);
    let child = arena_detach_active(root, prev);
    let promoted = promote_to_arena(root, child, tag, bits);
    arena_release_child(root, child);

    // Re-acquire the pooled warm child and overwrite its bump memory.
    let prev_clobber = arena_enter_child(root);
    let clobber = unsafe { &*root }.active_arena();
    let junk = clobber.alloc_raw(32 * 1024, 16);
    unsafe { std::ptr::write_bytes(junk, 0xA5, 32 * 1024) };
    let clobber_child = arena_detach_active(root, prev_clobber);
    arena_release_child(root, clobber_child);

    (tag, promoted, child)
}

fn make_wide_stack_slot(arena: *const Arena, value: i64, bits: i32, is_bits: i32) -> Vec<u64> {
    let words = wide_slot_words(bits as u16);
    let mut slot = vec![0_u64; words];
    unsafe {
        __faber_clif_v1_wide_limbs_from_i64(
            arena,
            slot.as_mut_ptr().cast::<u8>(),
            value,
            bits,
            i32::from(is_bits == 0),
            is_bits,
        );
    }
    slot
}

#[test]
fn pass_through_scalars_and_tensor_do_not_allocate() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let prev = arena_enter_child(root_ptr);
    let child = arena_detach_active(root_ptr, prev);

    let cases: &[(i32, i64)] = &[
        (TAG_INT, -42),
        (TAG_U64, u64::MAX.cast_signed()),
        (TAG_FLOAT, std::f64::consts::PI.to_bits().cast_signed()),
        (TAG_FLOAT32, f64::from(1.5_f32).to_bits().cast_signed()),
        (TAG_BOOL, 1),
        (TAG_UNIT, 0),
        (TAG_BITS, 0xAB),
        (TAG_BITS + 1, 0xBEEF),
        (TAG_BITS + 2, 0xDEAD_BEEF),
        (TAG_BITS + 3, 0x1234_5678_9ABC_DEF0),
        (TAG_BITS_WIDTH_BASE + 13, 0x1555),
        (TAG_TENSOR, 77),
    ];

    let before = root.alloc_stats();
    for &(tag, bits) in cases {
        let out = promote_to_arena(root_ptr, child, tag, bits);
        assert_eq!(out, bits, "tag {tag} must pass through unchanged");
    }
    let delta = root.alloc_stats().delta_since(before);
    assert_eq!(delta.allocations, 0);
    assert_eq!(delta.committed_bytes, 0);

    arena_release_child(root_ptr, child);
}

#[test]
fn owns_ptr_fast_path_skips_parent_and_static_values() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // Static rodata-like inline text (lives in test binary, not in any arena).
    #[repr(C, align(8))]
    struct StaticText {
        len: i64,
        bytes: [u8; 8],
    }
    static RODATA_TEXT: StaticText = StaticText {
        len: 5,
        bytes: *b"hello\0\0\0",
    };
    let rodata_ptr = (&raw const RODATA_TEXT).cast::<u8>();

    let parent_text = text_new(root_ptr, b"parent-owned-text");
    let parent_rec = unsafe { __faber_clif_v1_record_new(root_ptr, rodata_ptr, 0) };
    unsafe {
        __faber_clif_v1_record_set(
            root_ptr,
            parent_rec,
            0,
            rodata_ptr,
            TAG_TEXT,
            parent_text as i64,
        );
    }
    let parent_list = list_new_from(root_ptr, &[(TAG_TEXT, parent_text as i64)]);
    let parent_map = map_new_from_entries(
        root_ptr,
        false,
        false,
        &[(TAG_TEXT, parent_text as i64, TAG_INT, 9)],
    );
    let parent_opt = __faber_clif_v1_opt_some(root_ptr, TAG_TEXT, parent_text as i64);
    let parent_inf = inf::__faber_clif_v1_inf_wide(root_ptr, 123, 456);
    let parent_pages = __faber_clif_v1_pages_zero(root_ptr, 1);
    let parent_empty = empty_text_handle();
    let parent_ascii = ascii_single_handle(b'Z');

    let prev = arena_enter_child(root_ptr);
    let child = arena_detach_active(root_ptr, prev);

    let before = root.alloc_stats();
    let cases: &[(i32, i64)] = &[
        (TAG_TEXT, rodata_ptr as i64),
        (TAG_TEXT, parent_empty as i64),
        (TAG_TEXT, parent_ascii as i64),
        (TAG_TEXT, parent_text as i64),
        (TAG_CHAR, parent_ascii as i64),
        (TAG_STRUCT, parent_rec as i64),
        (TAG_STRUCT, 0),
        (TAG_LIST, parent_list as i64),
        (TAG_MAP, parent_map as i64),
        (TAG_OPT, 0),
        (TAG_OPT, parent_opt as i64),
        (TAG_INF, parent_inf as i64),
        (TAG_PAGES, parent_pages as i64),
    ];
    for &(tag, bits) in cases {
        let out = promote_to_arena(root_ptr, child, tag, bits);
        assert_eq!(out, bits, "non-child ptr for tag {tag} must keep identity");
    }
    let delta = root.alloc_stats().delta_since(before);
    assert_eq!(delta.allocations, 0);
    assert_eq!(delta.committed_bytes, 0);

    arena_release_child(root_ptr, child);
}

#[test]
fn promotes_text_variants_and_char_across_child_clobber() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // Short inline text (<= 64 B).
    let (_, short_ptr, child) = promote_and_clobber(root_ptr, |a| {
        (TAG_TEXT, text_new(a, b"child short text") as i64)
    });
    assert!(!unsafe { &*child }.owns_ptr(short_ptr as *const u8));
    assert!(root.owns_ptr(short_ptr as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(short_ptr as *const u8)) },
        "child short text"
    );

    // Long TextView (> 64 B).
    let long_data = "abcdefghijklmnopqrstuvwxyz0123456789_".repeat(4);
    let (_, long_ptr, _) = promote_and_clobber(root_ptr, |a| {
        (TAG_TEXT, text_new(a, long_data.as_bytes()) as i64)
    });
    assert!(root.owns_ptr(long_ptr as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(long_ptr as *const u8)) },
        long_data
    );

    // Long TextView slice pointing into child bytes (> 64 B slice stays TextView).
    let slice_expected = &long_data[10..110];
    let (_, long_slice, _) = promote_and_clobber(root_ptr, |a| {
        let base = text_new(a, long_data.as_bytes());
        let sliced = unsafe { __faber_clif_v1_text_slice(a, base, 10, 110) };
        (TAG_TEXT, sliced as i64)
    });
    assert!(root.owns_ptr(long_slice as *const u8));
    let view = unsafe { Arena::text_view_ref(long_slice as *const u8) };
    assert!(root.owns_ptr(view.ptr));
    assert_eq!(
        unsafe { text_str(text_bytes(long_slice as *const u8)) },
        slice_expected
    );

    // TextView slice created in child over a parent-owned long TextView.
    let parent_long = text_new(root_ptr, long_data.as_bytes());
    let (_, parent_slice, _) = promote_and_clobber(root_ptr, |a| {
        let sliced = unsafe { __faber_clif_v1_text_slice(a, parent_long, 5, 95) };
        assert!(unsafe { std::ptr::read_unaligned(sliced.cast::<i64>()) } < 0);
        (TAG_TEXT, sliced as i64)
    });
    let parent_slice_ref: &TextView = unsafe { Arena::text_view_ref(parent_slice as *const u8) };
    assert!(root.owns_ptr(parent_slice as *const u8));
    assert!(root.owns_ptr(parent_slice_ref.ptr));
    assert_eq!(
        unsafe { text_str(text_bytes(parent_slice as *const u8)) },
        &long_data[5..95]
    );

    // Multi-byte UTF-8 TAG_CHAR.
    let (_, char_ptr, _) = promote_and_clobber(root_ptr, |a| (TAG_CHAR, char_text(a, 'λ') as i64));
    assert!(root.owns_ptr(char_ptr as *const u8));
    assert_eq!(unsafe { text_str(text_bytes(char_ptr as *const u8)) }, "λ");
}

#[test]
fn promotes_record_with_nested_union_wide_fields_display_order_and_child_names() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    let (_, promoted, _) = promote_and_clobber(root_ptr, |a| {
        let rec_name = text_new(a, b"Outer");
        let variant_name = text_new(a, b"Choice.Wide");
        let field_a = text_new(a, b"alpha");
        let field_b = text_new(a, b"beta");
        let field_c = text_new(a, b"nested");
        let inner_field = text_new(a, b"payload");
        let wide128 = make_wide_stack_slot(a, -999, 128, 0);
        let wide256 = make_wide_stack_slot(a, 0x1234_5678, 256, 1);

        let inner = unsafe { __faber_clif_v1_record_new(a, variant_name, 1) };
        unsafe {
            __faber_clif_v1_record_set_wide(
                a,
                inner,
                0,
                inner_field,
                TAG_WIDE_INT,
                wide128.as_ptr().cast::<u8>(),
                128,
            );
        }

        let outer = unsafe { __faber_clif_v1_record_new(a, rec_name, 0) };
        // Insert index 2, then 0, then 1 (leaving slot 3 uninitialized) to verify display_order.
        unsafe {
            __faber_clif_v1_record_set(a, outer, 2, field_c, TAG_STRUCT, inner as i64);
            __faber_clif_v1_record_set(
                a,
                outer,
                0,
                field_a,
                TAG_TEXT,
                text_new(a, b"val-a") as i64,
            );
            __faber_clif_v1_record_set_wide(
                a,
                outer,
                1,
                field_b,
                TAG_WIDE_BITS,
                wide256.as_ptr().cast::<u8>(),
                256,
            );
            outer.as_mut().map(|r| {
                r.fields.push(
                    a,
                    FaberClifRecordField {
                        name: field_a,
                        tag: TAG_STRUCT,
                        initialized: 0,
                        bits: 0x1234,
                    },
                );
            });
        }
        (TAG_STRUCT, outer as i64)
    });

    let rec = unsafe { &*(promoted as *const Record) };
    assert!(root.owns_ptr(promoted as *const u8));
    assert!(root.owns_ptr(rec.name));
    assert_eq!(unsafe { text_str(text_bytes(rec.name)) }, "Outer");
    assert!(!rec.variant);
    assert_eq!(rec.display_order.as_slice(), &[2, 0, 1]);
    assert_eq!(rec.fields.len(), 4);

    let f0 = rec.fields[0];
    assert!(root.owns_ptr(f0.name));
    assert_eq!(unsafe { text_str(text_bytes(f0.name)) }, "alpha");
    assert_eq!(
        unsafe { text_str(text_bytes(f0.bits as *const u8)) },
        "val-a"
    );

    let f1 = rec.fields[1];
    assert_eq!(f1.tag, TAG_WIDE_BITS);
    assert!(root.owns_ptr(f1.bits as *const u8));
    assert_eq!(
        unsafe { crate::wide_limbs::text(f1.bits as *const u8) },
        "0x0000000000000000000000000000000000000000000000000000000012345678"
    );

    let f2 = rec.fields[2];
    let inner = unsafe { &*(f2.bits as *const Record) };
    assert!(inner.variant);
    assert!(root.owns_ptr(inner.name));
    assert_eq!(unsafe { text_str(text_bytes(inner.name)) }, "Choice.Wide");
    assert_eq!(
        unsafe { crate::wide_limbs::text(inner.fields[0].bits as *const u8) },
        "-999"
    );

    assert_eq!(rec.fields[3].initialized, 0);
    assert_eq!(rec.fields[3].bits, 0x1234);
}

#[test]
fn promotes_lists_tuples_tensor_values_and_matrices() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    for tag in [TAG_LIST, TAG_TUPLE, TAG_TENSOR_VALUE] {
        let (_, promoted, _) = promote_and_clobber(root_ptr, |a| {
            let w = make_wide_stack_slot(a, -777, 128, 0);
            let txt = text_new(a, b"item-text");
            let list = list_new_from(
                a,
                &[
                    (TAG_INT, 42),
                    (TAG_TEXT, txt as i64),
                    (TAG_WIDE_INT, w.as_ptr() as i64),
                ],
            );
            (tag, list as i64)
        });
        let list = unsafe { list_ref(promoted as *const List) };
        assert!(root.owns_ptr(promoted as *const u8));
        assert_eq!(list.items.len(), 3);
        assert_eq!(list.items[0], (TAG_INT, 42));
        assert!(root.owns_ptr(list.items[1].1 as *const u8));
        assert_eq!(
            unsafe { text_str(text_bytes(list.items[1].1 as *const u8)) },
            "item-text"
        );
        assert!(root.owns_ptr(list.items[2].1 as *const u8));
        assert_eq!(
            unsafe { crate::wide_limbs::text(list.items[2].1 as *const u8) },
            "-777"
        );
    }

    // Scalar-only list fast path.
    let (_, scalar_list, _) = promote_and_clobber(root_ptr, |a| {
        (
            TAG_LIST,
            list_new_from(a, &[(TAG_INT, 1), (TAG_INT, 2), (TAG_INT, 3)]) as i64,
        )
    });
    let scalar_ref = unsafe { list_ref(scalar_list as *const List) };
    assert_eq!(
        scalar_ref.items.as_slice(),
        &[(TAG_INT, 1), (TAG_INT, 2), (TAG_INT, 3)]
    );

    // Text matrix and wide matrix.
    let (_, text_mat, _) = promote_and_clobber(root_ptr, |a| {
        let m = __faber_clif_v1_matrix_new(a, 1, 2, TAG_TEXT);
        unsafe {
            (*m).cells.set(0, text_new(a, b"row0-col0") as i64);
            (*m).cells.set(1, text_new(a, b"row0-col1") as i64);
        }
        (TAG_MATRIX, m as i64)
    });
    let m_ref = unsafe { &*(text_mat as *const Matrix) };
    assert!(root.owns_ptr(text_mat as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(m_ref.cells[0] as *const u8)) },
        "row0-col0"
    );
    assert_eq!(
        unsafe { text_str(text_bytes(m_ref.cells[1] as *const u8)) },
        "row0-col1"
    );

    let (_, wide_mat, _) = promote_and_clobber(root_ptr, |a| {
        let w = make_wide_stack_slot(a, 555, 128, 0);
        let boxed =
            unsafe { crate::wide_limbs::__faber_clif_v1_wide_limbs_box(a, w.as_ptr().cast()) };
        let m = __faber_clif_v1_matrix_new(a, 1, 1, TAG_WIDE_INT);
        unsafe { (*m).cells.set(0, boxed as i64) };
        (TAG_MATRIX, m as i64)
    });
    let wm_ref = unsafe { &*(wide_mat as *const Matrix) };
    assert!(root.owns_ptr(wm_ref.cells[0] as *const u8));
    assert_eq!(
        unsafe { crate::wide_limbs::text(wm_ref.cells[0] as *const u8) },
        "555"
    );
}

#[test]
fn promotes_map_string_keys_and_values_set_ledger_and_wide_entries() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // map<string, int>
    let (_, map_si, _) = promote_and_clobber(root_ptr, |a| {
        let k1 = text_new(a, b"first-key");
        let k2 = text_new(a, b"second-key");
        let m = map_new_from_entries(
            a,
            false,
            false,
            &[
                (TAG_TEXT, k1 as i64, TAG_INT, 10),
                (TAG_TEXT, k2 as i64, TAG_INT, 20),
            ],
        );
        (TAG_MAP, m as i64)
    });
    let map_si_ref = unsafe { &*(map_si as *const Map) };
    let lookup_k1 = text_new(root_ptr, b"first-key");
    let lookup_k2 = text_new(root_ptr, b"second-key");
    assert_eq!(map_find(map_si_ref, TAG_TEXT, lookup_k1 as i64), Some(0));
    assert_eq!(map_find(map_si_ref, TAG_TEXT, lookup_k2 as i64), Some(1));
    assert!(root.owns_ptr(map_si_ref.entries[0].1 as *const u8));
    assert!(root.owns_ptr(map_si_ref.entries[1].1 as *const u8));

    // map<string, Record>
    let (_, map_sr, _) = promote_and_clobber(root_ptr, |a| {
        let key = text_new(a, b"record-key");
        let name = text_new(a, b"Entry");
        let field = text_new(a, b"msg");
        let rec = unsafe { __faber_clif_v1_record_new(a, name, 0) };
        unsafe {
            __faber_clif_v1_record_set(a, rec, 0, field, TAG_TEXT, text_new(a, b"alive") as i64);
        }
        let m = map_new_from_entries(
            a,
            false,
            false,
            &[(TAG_TEXT, key as i64, TAG_STRUCT, rec as i64)],
        );
        (TAG_MAP, m as i64)
    });
    let map_sr_ref = unsafe { &*(map_sr as *const Map) };
    let lookup_rk = text_new(root_ptr, b"record-key");
    let idx = map_find(map_sr_ref, TAG_TEXT, lookup_rk as i64);
    assert_eq!(idx, Some(0));
    let promoted_rec = unsafe { &*(map_sr_ref.entries[0].3 as *const Record) };
    assert!(root.owns_ptr(map_sr_ref.entries[0].1 as *const u8));
    assert!(root.owns_ptr(map_sr_ref.entries[0].3 as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(promoted_rec.fields[0].bits as *const u8)) },
        "alive"
    );

    // Set of strings + Ledger order preservation + wide keys/values.
    let (_, set_ptr, _) = promote_and_clobber(root_ptr, |a| {
        let s1 = text_new(a, b"alpha-set");
        let s2 = text_new(a, b"beta-set");
        let m = map_new_from_entries(
            a,
            true,
            false,
            &[
                (TAG_TEXT, s1 as i64, TAG_UNIT, 0),
                (TAG_TEXT, s2 as i64, TAG_UNIT, 0),
            ],
        );
        (TAG_MAP, m as i64)
    });
    let expected_set = map_new_from_entries(
        root_ptr,
        true,
        false,
        &[
            (
                TAG_TEXT,
                text_new(root_ptr, b"alpha-set") as i64,
                TAG_UNIT,
                0,
            ),
            (
                TAG_TEXT,
                text_new(root_ptr, b"beta-set") as i64,
                TAG_UNIT,
                0,
            ),
        ],
    );
    assert!(map_equal(
        unsafe { &*(set_ptr as *const Map) },
        unsafe { &*expected_set },
        false
    ));

    let (_, ledger_ptr, _) = promote_and_clobber(root_ptr, |a| {
        let wk = make_wide_stack_slot(a, -123, 128, 0);
        let wv = make_wide_stack_slot(a, 456, 256, 1);
        let m = map_new_from_entries(
            a,
            false,
            true,
            &[
                (
                    TAG_TEXT,
                    text_new(a, b"second") as i64,
                    TAG_WIDE_BITS,
                    wv.as_ptr() as i64,
                ),
                (
                    TAG_WIDE_INT,
                    wk.as_ptr() as i64,
                    TAG_TEXT,
                    text_new(a, b"first") as i64,
                ),
            ],
        );
        (TAG_LEDGER, m as i64)
    });
    let ledger = unsafe { &*(ledger_ptr as *const Map) };
    assert!(ledger.ledger);
    assert_eq!(ledger.entries.len(), 2);
    assert_eq!(
        unsafe { text_str(text_bytes(ledger.entries[0].1 as *const u8)) },
        "second"
    );
    assert!(root.owns_ptr(ledger.entries[0].3 as *const u8));
    assert_eq!(
        unsafe { crate::wide_limbs::text(ledger.entries[1].1 as *const u8) },
        "-123"
    );
    assert_eq!(
        unsafe { text_str(text_bytes(ledger.entries[1].3 as *const u8)) },
        "first"
    );
}

#[test]
fn promotes_opt_narrow_and_wide_payloads() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    let (_, opt_text, _) = promote_and_clobber(root_ptr, |a| {
        let t = text_new(a, b"present-text");
        (
            TAG_OPT,
            __faber_clif_v1_opt_some(a, TAG_TEXT, t as i64) as i64,
        )
    });
    let present = unsafe { &*(opt_text as *const Present) };
    assert!(root.owns_ptr(opt_text as *const u8));
    assert!(root.owns_ptr(present.bits as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(present.bits as *const u8)) },
        "present-text"
    );

    let (_, opt_wide, _) = promote_and_clobber(root_ptr, |a| {
        let w = make_wide_stack_slot(a, -8888, 128, 0);
        let p = unsafe { __faber_clif_v1_opt_some_wide(a, TAG_WIDE_INT, w.as_ptr().cast(), 128) };
        (TAG_OPT, p as i64)
    });
    let wp = unsafe { &*(opt_wide as *const Present) };
    assert!(root.owns_ptr(opt_wide as *const u8));
    assert!(root.owns_ptr(wp.bits as *const u8));
    assert_eq!(
        unsafe { crate::wide_limbs::text(wp.bits as *const u8) },
        "-8888"
    );
}

#[test]
fn promotes_dec_complex_ins_inf_pages_and_standalone_wide_values() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // Narrow decimal.
    let (_, dec_narrow, _) = promote_and_clobber(root_ptr, |a| {
        (TAG_DEC, __faber_clif_v1_dec_int(a, 123_456) as i64)
    });
    let expected_narrow = __faber_clif_v1_dec_int(root_ptr, 123_456);
    assert!(unsafe { dec::order(dec_narrow as *const u8, expected_narrow) }.is_eq());

    // Wide Magnus-backed decimal (independent DropNode on parent).
    let (_, dec_wide, _) = promote_and_clobber(root_ptr, |a| {
        let x = __faber_clif_v1_dec_int(a, i64::MAX);
        let x2 = unsafe { __faber_clif_v1_dec_binary(a, x, x, 2) };
        let x3 = unsafe { __faber_clif_v1_dec_binary(a, x2, x, 2) };
        (TAG_DEC, x3 as i64)
    });
    assert!(root.owns_ptr(dec_wide as *const u8));
    let expected_x = __faber_clif_v1_dec_int(root_ptr, i64::MAX);
    let expected_x2 = unsafe { __faber_clif_v1_dec_binary(root_ptr, expected_x, expected_x, 2) };
    let expected_x3 = unsafe { __faber_clif_v1_dec_binary(root_ptr, expected_x2, expected_x, 2) };
    assert!(unsafe { dec::order(dec_wide as *const u8, expected_x3) }.is_eq());

    // Complex (f64 and narrow f32).
    let (_, c64, _) = promote_and_clobber(root_ptr, |a| {
        (
            TAG_COMPLEX,
            __faber_clif_v1_complex_new(a, 3.5, -2.25, F64_PACKED_FMT) as i64,
        )
    });
    let expected_c64 = __faber_clif_v1_complex_new(root_ptr, 3.5, -2.25, F64_PACKED_FMT);
    assert!(unsafe { complex_eq(c64 as *const u8, expected_c64) });
    assert_eq!(unsafe { complex_ref(c64 as *const u8) }.narrow, 0);

    let (_, c32, _) = promote_and_clobber(root_ptr, |a| {
        (
            TAG_COMPLEX,
            __faber_clif_v1_complex_new(a, 1.25, 4.5, F32_PACKED_FMT) as i64,
        )
    });
    assert_eq!(unsafe { complex_ref(c32 as *const u8) }.narrow, 1);

    // Instant.
    let (_, ins_ptr, _) = promote_and_clobber(root_ptr, |a| {
        (
            TAG_INS,
            __faber_clif_v1_ins_from_epoch(a, 1_700_000_000, 0) as i64,
        )
    });
    let expected_ins = __faber_clif_v1_ins_from_epoch(root_ptr, 1_700_000_000, 0);
    assert!(unsafe { ins::order(ins_ptr as *const u8, expected_ins) }.is_eq());

    // Pooled inf (Magnus > i64, survives child pool reset + clobber).
    let (_, inf_ptr, _) = promote_and_clobber(root_ptr, |a| {
        let handle = inf::__faber_clif_v1_inf_wide(a, 42, 99);
        (TAG_INF, handle as i64)
    });
    assert!(root.owns_ptr(inf_ptr as *const u8));
    let expected_inf = inf::__faber_clif_v1_inf_wide(root_ptr, 42, 99);
    assert!(unsafe { inf::order(inf_ptr as *const u8, expected_inf) }.is_eq());
    assert!(!root.inf_refs.borrow().contains_key(&(inf_ptr as usize)));

    // Pages (independent 4 KiB-aligned allocation with own DropNode).
    let mut src_buf_ptr: *mut u8 = std::ptr::null_mut();
    let (_, pages_ptr, _) = promote_and_clobber(root_ptr, |a| {
        let p = __faber_clif_v1_pages_zero(a, 2);
        let obj = unsafe { &mut *p.cast::<pages::Pages>() };
        src_buf_ptr = obj.ptr;
        unsafe {
            std::ptr::write_bytes(obj.ptr, 0x3C, 4096);
            std::ptr::write_bytes(obj.ptr.add(4096), 0x7E, 4096);
        }
        (TAG_PAGES, p as i64)
    });
    let promoted_pages = unsafe { &*(pages_ptr as *const pages::Pages) };
    assert!(root.owns_ptr(pages_ptr as *const u8));
    assert_ne!(promoted_pages.ptr, src_buf_ptr);
    assert_eq!(promoted_pages.ptr as usize % 4096, 0);
    assert_eq!(promoted_pages.byte_len, 8192);
    let page_bytes =
        unsafe { std::slice::from_raw_parts(promoted_pages.ptr, promoted_pages.byte_len) };
    assert!(page_bytes[..4096].iter().all(|&b| b == 0x3C));
    assert!(page_bytes[4096..].iter().all(|&b| b == 0x7E));

    // Standalone wide int and wide bits.
    let (_, wi_ptr, _) = promote_and_clobber(root_ptr, |a| {
        let w = make_wide_stack_slot(a, -321, 128, 0);
        let boxed =
            unsafe { crate::wide_limbs::__faber_clif_v1_wide_limbs_box(a, w.as_ptr().cast()) };
        (TAG_WIDE_INT, boxed as i64)
    });
    assert!(root.owns_ptr(wi_ptr as *const u8));
    assert_eq!(
        unsafe { crate::wide_limbs::text(wi_ptr as *const u8) },
        "-321"
    );

    let (_, wb_ptr, _) = promote_and_clobber(root_ptr, |a| {
        let w = make_wide_stack_slot(a, 0x55AA, 128, 1);
        let boxed =
            unsafe { crate::wide_limbs::__faber_clif_v1_wide_limbs_box(a, w.as_ptr().cast()) };
        (TAG_WIDE_BITS, boxed as i64)
    });
    assert!(root.owns_ptr(wb_ptr as *const u8));
    assert_eq!(
        unsafe { crate::wide_limbs::text(wb_ptr as *const u8) },
        "0x000000000000000000000000000055aa"
    );
}

#[test]
fn preserves_dag_sharing_and_handles_cycles() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // DAG sharing: two fields in Record and two elements in List point to the same child allocations.
    let (_, dag_ptr, _) = promote_and_clobber(root_ptr, |a| {
        let shared_name = text_new(a, b"shared");
        let shared_rec = unsafe { __faber_clif_v1_record_new(a, shared_name, 0) };
        unsafe {
            __faber_clif_v1_record_set(a, shared_rec, 0, shared_name, TAG_TEXT, shared_name as i64);
        }
        let holder = unsafe { __faber_clif_v1_record_new(a, shared_name, 0) };
        unsafe {
            __faber_clif_v1_record_set(a, holder, 0, shared_name, TAG_STRUCT, shared_rec as i64);
            __faber_clif_v1_record_set(a, holder, 1, shared_name, TAG_STRUCT, shared_rec as i64);
        }
        (TAG_STRUCT, holder as i64)
    });
    let holder = unsafe { &*(dag_ptr as *const Record) };
    assert_eq!(holder.fields[0].bits, holder.fields[1].bits);
    assert_eq!(holder.name, holder.fields[0].name);
    let inner = unsafe { &*(holder.fields[0].bits as *const Record) };
    assert_eq!(inner.name, holder.name);
    assert_eq!(inner.fields[0].bits, holder.name as i64);

    // Self-referential Record cycle.
    let (_, rec_cycle, _) = promote_and_clobber(root_ptr, |a| {
        let name = text_new(a, b"Node");
        let node = unsafe { __faber_clif_v1_record_new(a, name, 0) };
        unsafe {
            __faber_clif_v1_record_set(a, node, 0, name, TAG_STRUCT, node as i64);
        }
        (TAG_STRUCT, node as i64)
    });
    let node = unsafe { &*(rec_cycle as *const Record) };
    assert!(root.owns_ptr(rec_cycle as *const u8));
    assert_eq!(node.fields[0].bits, rec_cycle);

    // Self-referential List cycle.
    let (_, list_cycle, _) = promote_and_clobber(root_ptr, |a| {
        let list = a.put(List {
            items: ArenaBuf::new(),
            wide_storage: ArenaBuf::new(),
        });
        unsafe { (*list).items.push(a, (TAG_LIST, list as i64)) };
        (TAG_LIST, list as i64)
    });
    let list_ref_val = unsafe { list_ref(list_cycle as *const List) };
    assert!(root.owns_ptr(list_cycle as *const u8));
    assert_eq!(list_ref_val.items[0], (TAG_LIST, list_cycle));

    // Record -> Opt -> Record cycle.
    let (_, opt_cycle, _) = promote_and_clobber(root_ptr, |a| {
        let name = text_new(a, b"OptNode");
        let node = unsafe { __faber_clif_v1_record_new(a, name, 0) };
        let opt = __faber_clif_v1_opt_some(a, TAG_STRUCT, node as i64);
        unsafe {
            __faber_clif_v1_record_set(a, node, 0, name, TAG_OPT, opt as i64);
        }
        (TAG_STRUCT, node as i64)
    });
    let opt_node = unsafe { &*(opt_cycle as *const Record) };
    let opt_back = unsafe { &*(opt_node.fields[0].bits as *const Present) };
    assert_eq!(opt_back.bits, opt_cycle);

    // Map value cycle.
    let (_, map_cycle, _) = promote_and_clobber(root_ptr, |a| {
        let map = a.put(Map {
            set: false,
            ledger: false,
            entries: ArenaBuf::new(),
            wide_storage: ArenaBuf::new(),
            slots: ArenaBuf::new(),
            index_mask: 0,
            indexed_len: 0,
        });
        let k = text_new(a, b"self");
        unsafe {
            (*map)
                .entries
                .push(a, (TAG_TEXT, k as i64, TAG_MAP, map as i64))
        };
        (TAG_MAP, map as i64)
    });
    let map_val = unsafe { &*(map_cycle as *const Map) };
    assert!(root.owns_ptr(map_cycle as *const u8));
    assert_eq!(map_val.entries[0].3, map_cycle);
}

#[test]
fn promotes_from_nested_inner_child_into_outer_child_without_touching_root() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    let prev_outer = arena_enter_child(root_ptr);
    let outer_ptr = root.active_arena() as *const Arena;

    let prev_inner = arena_enter_child(root_ptr);
    let inner_text = text_new(root_ptr, b"nested-child-payload");
    let inner_ptr = arena_detach_active(root_ptr, prev_inner);

    let root_before = root.alloc_stats();
    let promoted = promote_to_arena(root_ptr, inner_ptr, TAG_TEXT, inner_text as i64);
    let root_after = root.alloc_stats().delta_since(root_before);
    assert_eq!(root_after.allocations, 0);
    assert_eq!(root_after.committed_bytes, 0);

    arena_release_child(root_ptr, inner_ptr);
    assert!(unsafe { &*outer_ptr }.owns_ptr(promoted as *const u8));
    assert!(!root.owns_ptr(promoted as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(promoted as *const u8)) },
        "nested-child-payload"
    );

    let outer_detached = arena_detach_active(root_ptr, prev_outer);
    arena_release_child(root_ptr, outer_detached);
}

#[test]
fn non_promotable_tags_fail_closed_top_level_and_nested() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    let prev = arena_enter_child(root_ptr);
    let dummy_list = list_new_from(root_ptr, &[(TAG_INT, 1)]);
    let bad_tags = [TAG_REGEX, TAG_MATCH, TAG_FUNCTION_CODE, 999];
    let nested_bad_lists: Vec<(i32, i64)> = bad_tags
        .iter()
        .map(|&bad| {
            (
                bad,
                list_new_from(root_ptr, &[(bad, dummy_list as i64)]) as i64,
            )
        })
        .collect();
    let nested_bad_maps: Vec<(i32, i64)> = bad_tags
        .iter()
        .map(|&bad| {
            let k = text_new(root_ptr, b"k");
            (
                bad,
                map_new_from_entries(
                    root_ptr,
                    false,
                    false,
                    &[(TAG_TEXT, k as i64, bad, dummy_list as i64)],
                ) as i64,
            )
        })
        .collect();
    let nested_bad_opts: Vec<(i32, i64)> = bad_tags
        .iter()
        .map(|&bad| {
            (
                bad,
                __faber_clif_v1_opt_some(root_ptr, bad, dummy_list as i64) as i64,
            )
        })
        .collect();
    let nested_bad_mats: Vec<(i32, i64)> = bad_tags
        .iter()
        .map(|&bad| (bad, __faber_clif_v1_matrix_new(root_ptr, 1, 1, bad) as i64))
        .collect();
    let nested_bad_records: Vec<(i32, i64)> = bad_tags
        .iter()
        .map(|&bad| {
            let name = text_new(root_ptr, b"Bad");
            let rec = unsafe { __faber_clif_v1_record_new(root_ptr, name, 0) };
            unsafe {
                __faber_clif_v1_record_set(root_ptr, rec, 0, name, bad, dummy_list as i64);
            }
            (bad, rec as i64)
        })
        .collect();
    let child = arena_detach_active(root_ptr, prev);

    for &bad in &bad_tags {
        assert_eq!(
            try_promote_to_arena(root_ptr, child, bad, dummy_list as i64),
            Err(bad)
        );
    }
    for &(bad, ptr) in &nested_bad_lists {
        assert_eq!(
            try_promote_to_arena(root_ptr, child, TAG_LIST, ptr),
            Err(bad)
        );
    }
    for &(bad, ptr) in &nested_bad_maps {
        assert_eq!(
            try_promote_to_arena(root_ptr, child, TAG_MAP, ptr),
            Err(bad)
        );
    }
    for &(bad, ptr) in &nested_bad_opts {
        assert_eq!(
            try_promote_to_arena(root_ptr, child, TAG_OPT, ptr),
            Err(bad)
        );
    }
    for &(bad, ptr) in &nested_bad_mats {
        assert_eq!(
            try_promote_to_arena(root_ptr, child, TAG_MATRIX, ptr),
            Err(bad)
        );
    }
    for &(bad, ptr) in &nested_bad_records {
        assert_eq!(
            try_promote_to_arena(root_ptr, child, TAG_STRUCT, ptr),
            Err(bad)
        );
    }

    arena_release_child(root_ptr, child);
}

const TENSOR_KIND_F64: i64 = 1;
const TENSOR_KIND_I64: i64 = 3;
const TENSOR_KIND_U8: i64 = 4;
const TENSOR_KIND_BOOL: i64 = 7;
const TENSOR_KIND_TEXT: i64 = 9;
const TENSOR_KIND_OPT: i64 = 13;
const TENSOR_KIND_CF32: i64 = 16;
const TENSOR_KIND_CF64: i64 = 17;

#[test]
fn scalar_dense_tensors_remain_zero_alloc_pass_through() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let shape = list_new_from(root_ptr, &[(TAG_INT, 4)]);
    let handles = [
        unsafe { __faber_clif_v1_tensor_create(root_ptr, TAG_FLOAT, 0, shape, TENSOR_KIND_F64) },
        unsafe { __faber_clif_v1_tensor_create(root_ptr, TAG_INT, 7, shape, TENSOR_KIND_I64) },
        unsafe { __faber_clif_v1_tensor_create(root_ptr, TAG_INT, 3, shape, TENSOR_KIND_U8) },
        unsafe { __faber_clif_v1_tensor_create(root_ptr, TAG_BOOL, 1, shape, TENSOR_KIND_BOOL) },
    ];

    let prev = arena_enter_child(root_ptr);
    let child = arena_detach_active(root_ptr, prev);

    let before = root.alloc_stats();
    for handle in handles {
        let out = promote_to_arena(root_ptr, child, TAG_TENSOR, handle);
        assert_eq!(out, handle);
    }
    let delta = root.alloc_stats().delta_since(before);
    assert_eq!(delta.allocations, 0);
    assert_eq!(delta.committed_bytes, 0);

    arena_release_child(root_ptr, child);
}

#[test]
fn promotes_pointer_bearing_tensors_text_opt_complex_across_child_clobber() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let parent_text = text_new(root_ptr, b"parent-stable");

    // tensor<string>: child short text, child long TextView slice, shared child DAG text, parent text.
    let long_data = "tensor_slice_payload_0123456789_".repeat(4);
    let mut shared_before_ptr: *const u8 = std::ptr::null();
    let (_, text_tensor, child) = promote_and_clobber(root_ptr, |a| {
        let shape = list_new_from(a, &[(TAG_INT, 4)]);
        let shared = text_new(a, b"shared-cell");
        shared_before_ptr = shared;
        let long_base = text_new(a, long_data.as_bytes());
        let sliced = unsafe { __faber_clif_v1_text_slice(a, long_base, 7, 97) };
        let t = unsafe {
            __faber_clif_v1_tensor_create(a, TAG_TEXT, shared as i64, shape, TENSOR_KIND_TEXT)
        };
        let i1 = list_new_from(a, &[(TAG_INT, 1)]);
        let i2 = list_new_from(a, &[(TAG_INT, 2)]);
        let i3 = list_new_from(a, &[(TAG_INT, 3)]);
        unsafe {
            __faber_clif_v1_tensor_set(a, t, i1, TAG_TEXT, sliced as i64);
            __faber_clif_v1_tensor_set(a, t, i2, TAG_TEXT, parent_text as i64);
            __faber_clif_v1_tensor_set(a, t, i3, TAG_TEXT, shared as i64);
        }
        (TAG_TENSOR, t)
    });
    let idx = |i: i64| list_new_from(root_ptr, &[(TAG_INT, i)]);
    let c0 = unsafe { __faber_clif_v1_tensor_get(root_ptr, text_tensor, idx(0)) } as *const u8;
    let c1 = unsafe { __faber_clif_v1_tensor_get(root_ptr, text_tensor, idx(1)) } as *const u8;
    let c2 = unsafe { __faber_clif_v1_tensor_get(root_ptr, text_tensor, idx(2)) } as *const u8;
    let c3 = unsafe { __faber_clif_v1_tensor_get(root_ptr, text_tensor, idx(3)) } as *const u8;
    assert!(root.owns_ptr(c0));
    assert!(!unsafe { &*child }.owns_ptr(c0));
    assert_ne!(c0, shared_before_ptr);
    assert_eq!(c0, c3, "DAG sharing across tensor cells must be preserved");
    assert_eq!(unsafe { text_str(text_bytes(c0)) }, "shared-cell");
    assert!(root.owns_ptr(c1));
    assert_eq!(unsafe { text_str(text_bytes(c1)) }, &long_data[7..97]);
    assert_eq!(c2, parent_text, "parent-owned cell keeps identity");

    // tensor<T?>: none (0), Some(child text), Some(child Record).
    let (_, opt_tensor, _) = promote_and_clobber(root_ptr, |a| {
        let shape = list_new_from(a, &[(TAG_INT, 3)]);
        let t = unsafe { __faber_clif_v1_tensor_create(a, TAG_OPT, 0, shape, TENSOR_KIND_OPT) };
        let some_txt = __faber_clif_v1_opt_some(a, TAG_TEXT, text_new(a, b"opt-cell") as i64);
        let rec_name = text_new(a, b"Item");
        let rec = unsafe { __faber_clif_v1_record_new(a, rec_name, 0) };
        unsafe {
            __faber_clif_v1_record_set(
                a,
                rec,
                0,
                rec_name,
                TAG_TEXT,
                text_new(a, b"in-rec") as i64,
            );
        }
        let some_rec = __faber_clif_v1_opt_some(a, TAG_STRUCT, rec as i64);
        unsafe {
            __faber_clif_v1_tensor_set(
                a,
                t,
                list_new_from(a, &[(TAG_INT, 1)]),
                TAG_OPT,
                some_txt as i64,
            );
            __faber_clif_v1_tensor_set(
                a,
                t,
                list_new_from(a, &[(TAG_INT, 2)]),
                TAG_OPT,
                some_rec as i64,
            );
        }
        (TAG_TENSOR, t)
    });
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_get(root_ptr, opt_tensor, idx(0)) },
        0
    );
    let o1 =
        unsafe { &*(__faber_clif_v1_tensor_get(root_ptr, opt_tensor, idx(1)) as *const Present) };
    assert!(root.owns_ptr(std::ptr::from_ref(o1).cast::<u8>()));
    assert!(root.owns_ptr(o1.bits as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(o1.bits as *const u8)) },
        "opt-cell"
    );
    let o2 =
        unsafe { &*(__faber_clif_v1_tensor_get(root_ptr, opt_tensor, idx(2)) as *const Present) };
    let o2_rec = unsafe { &*(o2.bits as *const Record) };
    assert!(root.owns_ptr(o2_rec.fields[0].bits as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(o2_rec.fields[0].bits as *const u8)) },
        "in-rec"
    );

    // tensor<complex<f32>> and tensor<complex<f64>>.
    let (_, cf32_tensor, _) = promote_and_clobber(root_ptr, |a| {
        let shape = list_new_from(a, &[(TAG_INT, 2)]);
        let fill = __faber_clif_v1_complex_new(a, 1.5, -2.5, F32_PACKED_FMT);
        let t = unsafe {
            __faber_clif_v1_tensor_create(a, TAG_COMPLEX, fill as i64, shape, TENSOR_KIND_CF32)
        };
        let second = __faber_clif_v1_complex_new(a, 3.0, 4.0, F32_PACKED_FMT);
        unsafe {
            __faber_clif_v1_tensor_set(
                a,
                t,
                list_new_from(a, &[(TAG_INT, 1)]),
                TAG_COMPLEX,
                second as i64,
            );
        }
        (TAG_TENSOR, t)
    });
    let z0 = unsafe { __faber_clif_v1_tensor_get(root_ptr, cf32_tensor, idx(0)) } as *const u8;
    let z1 = unsafe { __faber_clif_v1_tensor_get(root_ptr, cf32_tensor, idx(1)) } as *const u8;
    let exp_z0 = __faber_clif_v1_complex_new(root_ptr, 1.5, -2.5, F32_PACKED_FMT);
    let exp_z1 = __faber_clif_v1_complex_new(root_ptr, 3.0, 4.0, F32_PACKED_FMT);
    assert!(root.owns_ptr(z0));
    assert!(root.owns_ptr(z1));
    assert_eq!(unsafe { complex_ref(z0) }.narrow, 1);
    assert!(unsafe { complex_eq(z0, exp_z0) });
    assert!(unsafe { complex_eq(z1, exp_z1) });

    let (_, cf64_tensor, _) = promote_and_clobber(root_ptr, |a| {
        let shape = list_new_from(a, &[(TAG_INT, 2)]);
        let fill = __faber_clif_v1_complex_new(a, 6.25, -7.75, F64_PACKED_FMT);
        let t = unsafe {
            __faber_clif_v1_tensor_create(a, TAG_COMPLEX, fill as i64, shape, TENSOR_KIND_CF64)
        };
        let second = __faber_clif_v1_complex_new(a, 9.5, 10.125, F64_PACKED_FMT);
        unsafe {
            __faber_clif_v1_tensor_set(
                a,
                t,
                list_new_from(a, &[(TAG_INT, 1)]),
                TAG_COMPLEX,
                second as i64,
            );
        }
        (TAG_TENSOR, t)
    });
    let w0 = unsafe { __faber_clif_v1_tensor_get(root_ptr, cf64_tensor, idx(0)) } as *const u8;
    let w1 = unsafe { __faber_clif_v1_tensor_get(root_ptr, cf64_tensor, idx(1)) } as *const u8;
    let exp_w0 = __faber_clif_v1_complex_new(root_ptr, 6.25, -7.75, F64_PACKED_FMT);
    let exp_w1 = __faber_clif_v1_complex_new(root_ptr, 9.5, 10.125, F64_PACKED_FMT);
    assert!(root.owns_ptr(w0));
    assert!(root.owns_ptr(w1));
    assert_eq!(unsafe { complex_ref(w0) }.narrow, 0);
    assert!(unsafe { complex_eq(w0, exp_w0) });
    assert!(unsafe { complex_eq(w1, exp_w1) });
}

#[test]
fn promotes_nested_transposed_cyclic_and_lane_tensors_and_rejects_bad_opt_cell() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // Transposed 2x2 tensor<string> wrapped in a list, map, record, opt, and matrix.
    let mut base_handle: i64 = 0;
    let (_, wrapper_rec, _) = promote_and_clobber(root_ptr, |a| {
        let shape = list_new_from(a, &[(TAG_INT, 2), (TAG_INT, 2)]);
        let t = unsafe {
            __faber_clif_v1_tensor_create(
                a,
                TAG_TEXT,
                text_new(a, b"t00") as i64,
                shape,
                TENSOR_KIND_TEXT,
            )
        };
        base_handle = t;
        let p01 = list_new_from(a, &[(TAG_INT, 0), (TAG_INT, 1)]);
        unsafe {
            __faber_clif_v1_tensor_set(a, t, p01, TAG_TEXT, text_new(a, b"t01") as i64);
        }
        let view = unsafe { __faber_clif_v1_tensor_transpose(a, t) };
        let lst = list_new_from(a, &[(TAG_TENSOR, view)]);
        let map = map_new_from_entries(
            a,
            false,
            false,
            &[(TAG_TEXT, text_new(a, b"k") as i64, TAG_TENSOR, view)],
        );
        let opt = __faber_clif_v1_opt_some(a, TAG_TENSOR, view);
        let mat = __faber_clif_v1_matrix_new(a, 1, 1, TAG_TENSOR);
        unsafe { (*mat).cells.set(0, view) };
        let name = text_new(a, b"Wrap");
        let rec = unsafe { __faber_clif_v1_record_new(a, name, 0) };
        unsafe {
            __faber_clif_v1_record_set(a, rec, 0, name, TAG_LIST, lst as i64);
            __faber_clif_v1_record_set(a, rec, 1, name, TAG_MAP, map as i64);
            __faber_clif_v1_record_set(a, rec, 2, name, TAG_OPT, opt as i64);
            __faber_clif_v1_record_set(a, rec, 3, name, TAG_MATRIX, mat as i64);
        }
        (TAG_STRUCT, rec as i64)
    });
    let wrap = unsafe { &*(wrapper_rec as *const Record) };
    let lst = unsafe { list_ref(wrap.fields[0].bits as *const List) };
    let view_handle = lst.items[0].1;
    let p10 = list_new_from(root_ptr, &[(TAG_INT, 1), (TAG_INT, 0)]);
    let read_transposed = unsafe { __faber_clif_v1_tensor_get(root_ptr, view_handle, p10) };
    assert!(root.owns_ptr(read_transposed as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(read_transposed as *const u8)) },
        "t01"
    );
    let read_base = unsafe {
        __faber_clif_v1_tensor_get(
            root_ptr,
            base_handle,
            list_new_from(root_ptr, &[(TAG_INT, 0), (TAG_INT, 1)]),
        )
    };
    assert_eq!(read_base, read_transposed);

    // Cycle: Record -> tensor<Opt> -> Record (must terminate without RefCell double-borrow).
    let (_, cyc_rec, _) = promote_and_clobber(root_ptr, |a| {
        let shape = list_new_from(a, &[(TAG_INT, 1)]);
        let t = unsafe { __faber_clif_v1_tensor_create(a, TAG_OPT, 0, shape, TENSOR_KIND_OPT) };
        let name = text_new(a, b"CycleNode");
        let rec = unsafe { __faber_clif_v1_record_new(a, name, 0) };
        let some_rec = __faber_clif_v1_opt_some(a, TAG_STRUCT, rec as i64);
        unsafe {
            __faber_clif_v1_record_set(a, rec, 0, name, TAG_TENSOR, t);
            __faber_clif_v1_tensor_set(
                a,
                t,
                list_new_from(a, &[(TAG_INT, 0)]),
                TAG_OPT,
                some_rec as i64,
            );
        }
        (TAG_STRUCT, rec as i64)
    });
    let node = unsafe { &*(cyc_rec as *const Record) };
    let cyc_tensor = node.fields[0].bits;
    let back_opt = unsafe {
        &*(__faber_clif_v1_tensor_get(
            root_ptr,
            cyc_tensor,
            list_new_from(root_ptr, &[(TAG_INT, 0)]),
        ) as *const Present)
    };
    assert_eq!(back_opt.bits, cyc_rec);

    // Nested inner child -> outer child tensor<string> promotion does not allocate on root.
    let prev_outer = arena_enter_child(root_ptr);
    let outer_ptr = root.active_arena() as *const Arena;
    let prev_inner = arena_enter_child(root_ptr);
    let inner_shape = list_new_from(root_ptr, &[(TAG_INT, 1)]);
    let inner_t = unsafe {
        __faber_clif_v1_tensor_create(
            root_ptr,
            TAG_TEXT,
            text_new(root_ptr, b"inner-tensor-str") as i64,
            inner_shape,
            TENSOR_KIND_TEXT,
        )
    };
    let inner_ptr = arena_detach_active(root_ptr, prev_inner);
    let root_before = root.alloc_stats();
    promote_to_arena(root_ptr, inner_ptr, TAG_TENSOR, inner_t);
    let root_after = root.alloc_stats().delta_since(root_before);
    assert_eq!(root_after.allocations, 0);
    arena_release_child(root_ptr, inner_ptr);
    let outer_cell = unsafe {
        __faber_clif_v1_tensor_get(root_ptr, inner_t, list_new_from(root_ptr, &[(TAG_INT, 0)]))
    } as *const u8;
    assert!(unsafe { &*outer_ptr }.owns_ptr(outer_cell));
    assert!(!root.owns_ptr(outer_cell));
    assert_eq!(
        unsafe { text_str(text_bytes(outer_cell)) },
        "inner-tensor-str"
    );
    let outer_detached = arena_detach_active(root_ptr, prev_outer);
    arena_release_child(root_ptr, outer_detached);

    // Lane tensor carrying child-owned text cell.
    let (_, lane_tensor, _) = promote_and_clobber(root_ptr, |a| {
        let shape = list_new_from(a, &[(TAG_INT, 1)]);
        let fill = list_new_from(a, &[(TAG_TEXT, text_new(a, b"lane-str") as i64)]);
        let t = unsafe { __faber_clif_v1_tensor_create_lanes(a, fill, shape, TENSOR_KIND_TEXT, 1) };
        (TAG_TENSOR, t)
    });
    let lane_list = unsafe {
        list_ref(__faber_clif_v1_tensor_get(
            root_ptr,
            lane_tensor,
            list_new_from(root_ptr, &[(TAG_INT, 0)]),
        ) as *const List)
    };
    assert!(root.owns_ptr(lane_list.items[0].1 as *const u8));
    assert_eq!(
        unsafe { text_str(text_bytes(lane_list.items[0].1 as *const u8)) },
        "lane-str"
    );

    // Non-promotable tag inside tensor<T?> fails closed.
    let prev_bad = arena_enter_child(root_ptr);
    let bad_shape = list_new_from(root_ptr, &[(TAG_INT, 1)]);
    let bad_opt = __faber_clif_v1_opt_some(root_ptr, TAG_REGEX, 123);
    let bad_tensor = unsafe {
        __faber_clif_v1_tensor_create(
            root_ptr,
            TAG_OPT,
            bad_opt as i64,
            bad_shape,
            TENSOR_KIND_OPT,
        )
    };
    let bad_child = arena_detach_active(root_ptr, prev_bad);
    assert_eq!(
        try_promote_to_arena(root_ptr, bad_child, TAG_TENSOR, bad_tensor),
        Err(TAG_REGEX)
    );
    arena_release_child(root_ptr, bad_child);
}
