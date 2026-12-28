use crate::arena::{Arena, ArenaPointer};
use crate::list::{list_new_from, list_ref};
use crate::map::map_new_from_entries;
use crate::rt_v1::{
    __faber_rt_v1_valor_display, __faber_rt_v1_valor_i64, RtArray, RtMap, length_prefixed_bytes,
};
use crate::rt_v1_instans::{
    __faber_rt_v1_valor_get_struct_map_or, __faber_rt_v1_valor_is_genus_or_map,
    __faber_rt_v1_valor_struct_from_ledger,
};
use crate::rt_v1_tensor::*;
use crate::text::{text_bytes, text_new, text_str};
use crate::values::{
    Present, TAG_FLOAT, TAG_FLOAT32, TAG_INT, TAG_MAP, TAG_OPT, TAG_TENSOR, TAG_TENSOR_VALUE,
    TAG_TEXT,
};
use crate::with_run_arena;

const KIND_F32: i64 = 0;
const KIND_F64: i64 = 1;
const KIND_I64: i64 = 3;
const KIND_U32: i64 = 5;

fn make_int_array(arena: *const Arena, values: &[i64]) -> *mut RtArray {
    let cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_INT, v)).collect();
    let list = list_new_from(arena, &cells);
    arena.put(RtArray {
        elem_tag: TAG_INT,
        list,
    })
}

fn make_f64_array(arena: *const Arena, values: &[f64]) -> *mut RtArray {
    let cells: Vec<(i32, i64)> = values
        .iter()
        .map(|&v| (TAG_FLOAT, v.to_bits().cast_signed()))
        .collect();
    let list = list_new_from(arena, &cells);
    arena.put(RtArray {
        elem_tag: TAG_FLOAT,
        list,
    })
}

fn read_int_array(arr: *mut RtArray) -> Vec<i64> {
    unsafe { list_ref((*arr).list) }
        .items
        .as_slice()
        .iter()
        .map(|&(_, b)| b)
        .collect()
}

fn read_text(ptr: *const u8) -> String {
    text_str(unsafe { text_bytes(ptr) }).into_owned()
}

#[test]
fn valor_genus_struct_from_ledger_prints_in_order_and_round_trips() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let punctum_name = text_new(arena, b"Punctum");
            let other_name = text_new(arena, b"Other");
            let kx = text_new(arena, b"x");
            let ky = text_new(arena, b"y");
            let vx = __faber_rt_v1_valor_i64(arena, 3);
            let vy = __faber_rt_v1_valor_i64(arena, 4);

            let map = map_new_from_entries(
                arena,
                false,
                true,
                &[
                    (TAG_TEXT, kx as i64, TAG_OPT, vx as i64),
                    (TAG_TEXT, ky as i64, TAG_OPT, vy as i64),
                ],
            );
            let ledger = arena.put(RtMap {
                key_tag: TAG_TEXT,
                val_tag: TAG_OPT,
                map,
                key_desc: std::ptr::null(),
                key_desc_required: false,
            });

            let boxed = __faber_rt_v1_valor_struct_from_ledger(arena, punctum_name, ledger);
            assert!(!boxed.is_null());

            // Dynamic display prints declaration/insertion order JSON object.
            let dyn_disp = __faber_rt_v1_valor_display(arena, boxed, 1);
            assert_eq!(read_text(dyn_disp), "{\"x\": 3, \"y\": 4}");

            // Typed display prints nominal record form.
            let typed_disp = __faber_rt_v1_valor_display(arena, boxed, 0);
            assert_eq!(read_text(typed_disp), "Punctum { x = 3, y = 4 }");

            // Identity predicate matches only Punctum (and still admits TAG_MAP).
            assert_eq!(
                __faber_rt_v1_valor_is_genus_or_map(arena, boxed, punctum_name),
                1
            );
            assert_eq!(
                __faber_rt_v1_valor_is_genus_or_map(arena, boxed, other_name),
                0
            );
            assert_eq!(
                __faber_rt_v1_valor_is_genus_or_map(arena, vx, punctum_name),
                0
            );
            assert_eq!(
                __faber_rt_v1_valor_is_genus_or_map(arena, std::ptr::null(), punctum_name),
                0
            );

            let plain_map = arena.put(Present {
                tag: TAG_MAP,
                bits: map as i64,
            });
            assert_eq!(
                __faber_rt_v1_valor_is_genus_or_map(arena, plain_map, other_name),
                1
            );

            // Extraction round-trips fields for matching name and returns fallback otherwise.
            let fallback_map = map_new_from_entries(arena, false, true, &[]);
            let fallback = arena.put(RtMap {
                key_tag: TAG_TEXT,
                val_tag: TAG_OPT,
                map: fallback_map,
                key_desc: std::ptr::null(),
                key_desc_required: false,
            });
            assert_eq!(
                __faber_rt_v1_valor_get_struct_map_or(arena, boxed, other_name, fallback),
                fallback
            );
            let extracted =
                __faber_rt_v1_valor_get_struct_map_or(arena, boxed, punctum_name, fallback);
            assert_ne!(extracted, fallback);
            let entries = (*(*extracted).map).entries.as_slice();
            assert_eq!(entries.len(), 2);
            let mut pairs = Vec::new();
            for &(kt, kb, vt, vb) in entries {
                assert_eq!(kt, TAG_TEXT);
                assert_eq!(vt, TAG_OPT);
                let k = read_text(std::ptr::with_exposed_provenance(kb as usize));
                let p = &*std::ptr::with_exposed_provenance::<Present>(vb as usize);
                assert_eq!(p.tag, TAG_INT);
                pairs.push((k, p.bits));
            }
            assert_eq!(pairs, vec![("x".to_owned(), 3), ("y".to_owned(), 4)]);

            // TAG_MAP extraction wraps map for defaults path.
            let from_map =
                __faber_rt_v1_valor_get_struct_map_or(arena, plain_map, other_name, fallback);
            assert_ne!(from_map, fallback);
            assert_eq!((*(*from_map).map).entries.len(), 2);
        });
    }
}

#[test]
fn tensor_create_fill_access_arithmetic_matmul_sum_shape_format_and_valor() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let empty = __faber_rt_v1_tensor_empty(arena);
            assert_ne!(empty, 0);
            assert_eq!(__faber_rt_v1_tensor_rank(arena, empty), 0);

            let shape_2x2 = make_int_array(arena, &[2, 2]);
            let a = __faber_rt_v1_tensor_create(arena, TAG_INT, 2, shape_2x2, KIND_I64);
            assert_ne!(a, 0);
            assert_eq!(__faber_rt_v1_tensor_length(arena, a), 4);
            assert_eq!(__faber_rt_v1_tensor_rank(arena, a), 2);
            assert_eq!(__faber_rt_v1_tensor_extent(arena, a, 0), 2);
            assert_eq!(__faber_rt_v1_tensor_extent(arena, a, 1), 2);
            assert_eq!(read_int_array(__faber_rt_v1_tensor_shape(arena, a)), [2, 2]);

            // Set / get / index.
            let idx_01 = make_int_array(arena, &[0, 1]);
            __faber_rt_v1_tensor_set(arena, a, idx_01, TAG_INT, 5);
            assert_eq!(__faber_rt_v1_tensor_get(arena, a, idx_01), 5);
            assert_eq!(__faber_rt_v1_tensor_index(arena, a, 1), 5);
            assert_eq!(__faber_rt_v1_tensor_index_unchecked(arena, a, 0), 2);
            __faber_rt_v1_tensor_set_index_unchecked(arena, a, 2, 7);
            assert_eq!(__faber_rt_v1_tensor_index(arena, a, 2), 7);
            assert_eq!(__faber_rt_v1_tensor_sum(arena, a, KIND_I64), 2 + 5 + 7 + 2);
            assert_eq!(__faber_rt_v1_sparse_nonzero_count(arena, a), 4);

            // Fill copy vs in-place.
            let b_copy = __faber_rt_v1_tensor_fill(arena, a, TAG_INT, 3, 1);
            assert_ne!(b_copy, a);
            assert_eq!(__faber_rt_v1_tensor_sum(arena, b_copy, KIND_I64), 12);
            assert_eq!(__faber_rt_v1_tensor_sum(arena, a, KIND_I64), 16);
            assert_eq!(__faber_rt_v1_tensor_whole_eq(arena, a, b_copy), 0);

            // Arithmetic add (op = 0).
            let c = __faber_rt_v1_tensor_arithmetic(
                arena, 0, TAG_TENSOR, a, TAG_TENSOR, b_copy, KIND_I64,
            );
            assert_eq!(__faber_rt_v1_tensor_sum(arena, c, KIND_I64), 28);
            assert_eq!(
                read_text(__faber_rt_v1_tensor_format(arena, c)),
                "[5, 8, 10, 5]"
            );

            // Valor boxing uses TAG_TENSOR_VALUE and renders cleanly.
            let boxed = __faber_rt_v1_valor_tensor(arena, c);
            assert_eq!((*boxed).tag, TAG_TENSOR_VALUE);
            let dyn_disp = __faber_rt_v1_valor_display(arena, boxed, 1);
            assert_eq!(read_text(dyn_disp), "[5, 8, 10, 5]");

            // Duplicate + whole_eq + transpose + reshape + materialize.
            let dup = __faber_rt_v1_tensor_duplicate(arena, c);
            assert_eq!(__faber_rt_v1_tensor_whole_eq(arena, c, dup), 1);
            let tr = __faber_rt_v1_tensor_transpose(arena, c);
            assert_eq!(__faber_rt_v1_tensor_index(arena, tr, 1), 10);
            let flat_shape = make_int_array(arena, &[4]);
            let reshaped = __faber_rt_v1_tensor_reshape(arena, dup, flat_shape);
            assert_eq!(__faber_rt_v1_tensor_rank(arena, reshaped), 1);
            let mat = __faber_rt_v1_tensor_materialize(arena, tr);
            assert_eq!(__faber_rt_v1_tensor_index(arena, mat, 2), 8);

            // Float matmul + mean + topk.
            let f_lhs = __faber_rt_v1_tensor_from_flat_cells(
                arena,
                make_f64_array(arena, &[1.0, 2.0, 3.0, 4.0]),
                shape_2x2,
                KIND_F64,
                TAG_FLOAT,
                0,
                0,
            );
            let f_rhs = __faber_rt_v1_tensor_from_flat_cells(
                arena,
                make_f64_array(arena, &[2.0, 0.0, 0.0, 2.0]),
                shape_2x2,
                KIND_F64,
                TAG_FLOAT,
                0,
                0,
            );
            let prod = __faber_rt_v1_tensor_matmul(arena, f_lhs, f_rhs, KIND_F64);
            let prod_mean = __faber_rt_v1_tensor_mean(arena, prod);
            assert!((prod_mean - 5.0).abs() < 1e-12);
            let topk = __faber_rt_v1_tensor_topk(arena, prod, 1, 1, 1);
            assert_eq!((*topk).elem_tag, TAG_TENSOR);
            let topk_items = list_ref((*topk).list).items.as_slice();
            assert_eq!(topk_items.len(), 2);
            assert_eq!(topk_items[0].0, TAG_TENSOR);
            assert_eq!(topk_items[1].0, TAG_TENSOR);

            // Flatten returns RtArray matching element tag.
            let flat_i64 = __faber_rt_v1_tensor_flatten(arena, c, TAG_INT);
            assert_eq!(read_int_array(flat_i64), [5, 8, 10, 5]);
        });
    }
}

#[test]
fn tensor_bytes_round_trip_and_flat_failure_and_arena_pinning() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let shape_3 = make_int_array(arena, &[3]);

            // u32 to_bytes / from_bytes round-trip (width=4, flags=0).
            let u32_vals = make_int_array(arena, &[1, 258, 65539]);
            let u32_t = __faber_rt_v1_tensor_from_flat_cells(
                arena, u32_vals, shape_3, KIND_U32, TAG_INT, 0, 0,
            );
            assert_ne!(u32_t, 0);
            let bytes = __faber_rt_v1_tensor_to_bytes(arena, u32_t, 4, 0);
            assert_eq!(bytes.addr() % align_of::<i64>(), 0);
            assert_eq!(length_prefixed_bytes(bytes).len(), 12);
            let decoded_u32 = __faber_rt_v1_tensor_from_bytes(arena, bytes, shape_3, KIND_U32, 0);
            assert_eq!(__faber_rt_v1_tensor_whole_eq(arena, u32_t, decoded_u32), 1);

            // f32 to_bytes / from_bytes round-trip (width=4, flags=4).
            let f32_vals = list_new_from(
                arena,
                &[
                    (TAG_FLOAT32, 1.5_f64.to_bits().cast_signed()),
                    (TAG_FLOAT32, (-2.25_f64).to_bits().cast_signed()),
                    (TAG_FLOAT32, 4.0_f64.to_bits().cast_signed()),
                ],
            );
            let f32_arr = arena.put(RtArray {
                elem_tag: TAG_FLOAT32,
                list: f32_vals,
            });
            let f32_t = __faber_rt_v1_tensor_from_flat_cells(
                arena,
                f32_arr,
                shape_3,
                KIND_F32,
                TAG_FLOAT32,
                0,
                0,
            );
            let f32_bytes = __faber_rt_v1_tensor_to_bytes(arena, f32_t, 4, 4);
            assert_eq!(length_prefixed_bytes(f32_bytes).len(), 12);
            let decoded_f32 =
                __faber_rt_v1_tensor_from_bytes(arena, f32_bytes, shape_3, KIND_F32, 4);
            assert_eq!(__faber_rt_v1_tensor_whole_eq(arena, f32_t, decoded_f32), 1);

            // Flat count mismatch returns 0 and populates flat_failure message.
            let too_short = make_int_array(arena, &[10, 20]);
            let bad = __faber_rt_v1_tensor_from_flat_cells(
                arena, too_short, shape_3, KIND_I64, TAG_INT, 0, 0,
            );
            assert_eq!(bad, 0);
            let msg = read_text(__faber_rt_v1_tensor_flat_failure(arena));
            assert!(!msg.is_empty());

            // Arena pinning keeps early tensor handles alive past multiple GC cycles
            // (COLLECT_FLOOR = 64) with zero shadow root stack.
            let shape_1 = make_int_array(arena, &[1]);
            let first = __faber_rt_v1_tensor_create(arena, TAG_INT, 777, shape_1, KIND_I64);
            for i in 0..200_i64 {
                let _ = __faber_rt_v1_tensor_create(arena, TAG_INT, i, shape_1, KIND_I64);
            }
            assert_eq!(__faber_rt_v1_tensor_index(arena, first, 0), 777);
        });
    }
}
