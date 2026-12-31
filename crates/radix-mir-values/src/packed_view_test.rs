//! Zero-copy view contract over packed backings (prior work Phase 2 wave 1).
//!
//! Faber tensor views over `DenseStorage::PackedWords` are strictly shared
//! views: outer reshape/slice keep the inner row (and therefore 32-bit word
//! alignment) and share the backing `DenseCell`; any view that crosses
//! row-padding boundaries (changing the inner axis, a transpose, slicing the
//! only/inner axis) is refused rather than silently copied or repacked.

use crate::kernel_dispatch::{DeviceToken, ElementRange, KernelDispatcher};
use crate::tensor_edge::{BuiltinEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeResolution};
use crate::value::{TensorValue, Value};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

/// Minimal dispatcher that counts host synchronizations and performs none;
/// the fixture host buffer is already the data every export should read.
struct CountingDispatcher {
    downloads: Rc<Cell<usize>>,
}

impl KernelDispatcher for CountingDispatcher {
    fn dispatch(
        &mut self,
        _function: radix_mir_core::MirFunctionId,
        _args: &mut [Value],
        _span: radix_lexer::Span,
    ) -> Result<Option<Value>, crate::RunnerError> {
        Err(crate::RunnerError::internal(
            radix_lexer::Span::default(),
            "unused dispatcher",
        ))
    }

    fn make_host_current(
        &mut self,
        _token: DeviceToken,
        _range: ElementRange,
    ) -> Result<(), crate::RunnerError> {
        self.downloads.set(self.downloads.get() + 1);
        Ok(())
    }
}

/// Mark `tensor` device-resident with a stale host copy, then prove `export`
/// made the host backing current exactly once before reading it.
fn assert_export_downloads(export: impl Fn(&TensorValue) -> bool) {
    let tensor = packed_u6(&[2, 8], (0..16).collect());
    let downloads = Rc::new(Cell::new(0));
    tensor.mark_device_resident(
        DeviceToken(1),
        Rc::new(RefCell::new(CountingDispatcher {
            downloads: Rc::clone(&downloads),
        })),
        false,
    );
    assert!(export(&tensor));
    assert_eq!(downloads.get(), 1, "export must synchronize host storage");
}

fn packed_u6(dims: &[u64], values: Vec<i64>) -> TensorValue {
    let values = values.into_iter().map(Value::Int).collect();
    TensorValue::packed_from_values(6, false, dims, values).expect("packed fixture")
}

/// Read element `logical` of a view through its affine offset into the
/// shared backing, the path the runner's logical reads take.
fn read_at(view: &TensorValue, logical: usize) -> Value {
    let offset = view
        .physical_offset(logical)
        .unwrap_or_else(|| panic!("logical index {logical} has an affine offset"));
    view.data.get(offset).expect("backing element")
}

#[test]
fn outer_reshape_is_zero_copy_over_packed_rows() {
    // 64 elements of u6; [2, 4, 8] -> [8, 8] keeps the inner row of 8.
    let values: Vec<i64> = (0..64).map(|i| i64::try_from(i % 63).unwrap()).collect();
    let tensor = packed_u6(&[2, 4, 8], values.clone());
    let reshaped = tensor
        .reshaped_view(vec![8, 8])
        .expect("outer reshape over an unchanged inner row is zero-copy");
    assert!(
        Arc::ptr_eq(&reshaped.data, &tensor.data),
        "no copy or repack"
    );
    assert_eq!(reshaped.shape, vec![8, 8]);
    for logical in 0..64 {
        let expected = Value::Int(values[logical]);
        assert_eq!(read_at(&reshaped, logical), expected, "element {logical}");
    }

    // An identical shape is also admitted (strides kept).
    let same = tensor
        .reshaped_view(vec![2, 4, 8])
        .expect("same-shape reshape");
    assert!(Arc::ptr_eq(&same.data, &tensor.data));
}

#[test]
fn inner_dim_reshape_is_refused() {
    let tensor = packed_u6(
        &[2, 8],
        (0..16).map(|i| i64::try_from(i % 63).unwrap()).collect(),
    );
    // Changing the inner axis crosses row-padding boundaries.
    assert!(tensor.reshaped_view(vec![4, 4]).is_none());
    assert!(tensor.reshaped_view(vec![8, 2]).is_none());
    // A rank-one flatten changes the inner axis even when the count matches.
    assert!(tensor.reshaped_view(vec![16]).is_none());
    assert!(tensor.reshaped_view(Vec::new()).is_none());
}

#[test]
fn outer_slice_is_zero_copy_on_rank_at_least_two() {
    let values: Vec<i64> = (0..32).map(|i| i64::try_from(i % 63).unwrap()).collect();
    let tensor = packed_u6(&[4, 8], values.clone());
    let slice = tensor
        .sliced_axis_zero(1, 3, 1)
        .expect("outer rows stay word-aligned");
    assert!(Arc::ptr_eq(&slice.data, &tensor.data), "no copy or repack");
    assert_eq!(slice.shape, vec![2, 8]);
    for logical in 0..16 {
        let expected = Value::Int(values[8 + logical]);
        assert_eq!(read_at(&slice, logical), expected, "element {logical}");
    }

    // A stepped outer slice keeps whole rows too.
    let stepped = tensor
        .sliced_axis_zero(0, 4, 2)
        .expect("stepped outer rows keep whole words");
    assert!(Arc::ptr_eq(&stepped.data, &tensor.data));
    assert_eq!(stepped.shape, vec![2, 8]);
    assert_eq!(read_at(&stepped, 0), Value::Int(values[0]));
    assert_eq!(read_at(&stepped, 8), Value::Int(values[16]));
}

#[test]
fn slicing_the_inner_axis_is_refused() {
    // Rank one: the only axis is the inner row.
    let vector = packed_u6(&[16], (0..16).collect());
    assert!(vector.sliced_axis_zero(0, 4, 1).is_none());

    // A rank-two tensor whose last axis is not the packed inner row (a view
    // that left alignment) is refused as well; the base stays admitted.
    let tensor = packed_u6(&[2, 8], (0..16).collect());
    let misaligned = tensor.reshaped_view(vec![8, 2]);
    assert!(misaligned.is_none(), "cannot build a misaligned view first");
    assert!(tensor.sliced_axis_zero(0, 1, 1).is_some());
}

#[test]
fn packed_views_require_the_aligned_inner_row() {
    let tensor = packed_u6(&[4, 8], (0..32).collect());
    // Row-aligned absolute offsets are admitted; mid-row offsets are refused.
    assert!(tensor.view(vec![2, 8], vec![8, 1], 8).is_some());
    assert!(tensor.view(vec![2, 8], vec![8, 1], 4).is_none());
    assert!(tensor.logical_view(vec![2, 8], vec![8, 1], 4).is_none());
    assert!(
        tensor
            .view_allowing_out_of_bounds(vec![8], vec![1], 4)
            .is_none()
    );
    // A rank-one slice changes the inner width, and a swapped inner stride
    // reads a column instead of the row.
    assert!(tensor.view(vec![4], vec![1], 0).is_none());
    assert!(tensor.view(vec![2, 8], vec![1, 8], 0).is_none());
    // Broadcasting that keeps the inner row is admitted; stretching the inner
    // singleton gives it a zero stride and is refused.
    assert!(tensor.expanded_view(vec![3, 4, 8]).is_some());
    let singleton_inner = packed_u6(&[2, 1], (0..2).collect());
    assert!(singleton_inner.expanded_view(vec![2, 8]).is_none());
}

#[test]
fn packed_exports_follow_the_view_row_window() {
    let values: Vec<i64> = (0..32).collect();
    let tensor = packed_u6(&[4, 8], values.clone());
    let slice = tensor
        .sliced_axis_zero(1, 3, 1)
        .expect("aligned outer slice");
    let expected_words = tensor
        .data
        .with_words_b32(|words| words[2..6].to_vec())
        .unwrap();
    assert_eq!(slice.packed_to_word_values().unwrap().len(), 4);
    assert_eq!(
        slice.with_words_b32(|words| words.to_vec()).unwrap(),
        expected_words
    );
    assert_eq!(slice.to_bytes_le_be(false).unwrap().len(), 16);
    assert_eq!(slice.packed_to_byte_values(true).unwrap().len(), 16);
    let expected_values: Vec<Value> = values[8..24].iter().copied().map(Value::Int).collect();
    assert_eq!(slice.to_packed_values().unwrap(), expected_values);
    // The base tensor still exports every row.
    assert_eq!(tensor.to_packed_values().unwrap().len(), 32);
}

#[test]
fn zero_extent_packed_exports_stay_empty() {
    let tensor = TensorValue::packed_zeros(6, false, &[2, 0]).expect("zero-extent packed");
    assert_eq!(tensor.packed_to_word_values().unwrap(), Vec::<Value>::new());
    assert_eq!(tensor.to_bytes_le_be(false).unwrap(), Vec::<u8>::new());
    assert_eq!(tensor.to_packed_values().unwrap(), Vec::<Value>::new());
    assert_eq!(tensor.with_words_b32(<[u32]>::len).unwrap(), 0);
}

#[test]
fn packed_exports_refuse_edge_history() {
    let mut tensor = packed_u6(&[2, 8], (0..16).collect());
    tensor.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1, 0]));
    assert!(tensor.is_contiguous());
    assert_eq!(tensor.value_at_coordinates(&[0, 0]), Some(Value::Int(8)));
    for resolved in [false, true] {
        if resolved {
            assert!(
                tensor.resolve_edge_shift(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Wrap))
            );
        }
        assert!(tensor.packed_to_word_values().is_none());
        assert!(tensor.packed_to_byte_values(false).is_none());
        assert!(tensor.packed_to_byte_values(true).is_none());
        assert!(tensor.with_words_b32(|_| ()).is_none());
        assert!(tensor.to_bytes_le_be(false).is_none());
        assert!(tensor.to_bytes_le_be(true).is_none());
        assert!(tensor.to_packed_values().is_none());
    }
    let mut empty = TensorValue::packed_zeros(6, false, &[2, 0]).unwrap();
    empty.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1, 0]));
    assert!(empty.to_packed_values().is_none());
    assert!(empty.with_words_b32(|_| ()).is_none());
}

#[test]
fn packed_exports_synchronize_device_resident_host_copies() {
    assert_export_downloads(|tensor| tensor.to_packed_values().is_some());
    assert_export_downloads(|tensor| tensor.packed_to_word_values().is_some());
    assert_export_downloads(|tensor| tensor.packed_to_byte_values(false).is_some());
    assert_export_downloads(|tensor| tensor.to_bytes_le_be(true).is_some());
    assert_export_downloads(|tensor| tensor.with_words_b32(|_| ()).is_some());
}

#[test]
fn stepped_packed_exports_are_refused() {
    let tensor = packed_u6(&[4, 8], (0..32).collect());
    let stepped = tensor
        .sliced_axis_zero(0, 4, 2)
        .expect("stepped outer view");
    assert!(stepped.with_words_b32(|words| words.to_vec()).is_none());
    assert!(stepped.packed_to_word_values().is_none());
    assert!(stepped.packed_to_byte_values(false).is_none());
    assert!(stepped.to_bytes_le_be(false).is_none());
    assert!(stepped.to_packed_values().is_none());
}

#[test]
fn transpose_is_refused_over_packed_storage() {
    let tensor = packed_u6(&[2, 8], (0..16).collect());
    assert!(tensor.transposed_view().is_none());
}

#[test]
fn writes_through_a_view_share_the_packed_backing() {
    let tensor = packed_u6(&[4, 8], vec![0; 32]);
    let slice = tensor.sliced_axis_zero(1, 2, 1).expect("outer slice");
    // Element 0 of the slice is backing element 8; write through the base.
    assert!(tensor.data.set(8, &Value::Int(63)));
    assert_eq!(read_at(&slice, 0), Value::Int(63));
    // Write through the view's shared backing (offset 9 of the base).
    let offset = slice.physical_offset(1).unwrap();
    assert!(slice.data.set(offset, &Value::Int(41)));
    assert_eq!(tensor.data.get(9), Some(Value::Int(41)));
    // The word image still satisfies the padding invariant.
    tensor
        .data
        .with_words_b32(|words| {
            assert_eq!(words.len(), 8, "4 rows x ceil(48/32) = 8 words");
        })
        .unwrap();
}

#[test]
fn packed_fixture_wiring_matches_the_word_count_contract() {
    let dims = [2_u64, 8];
    let tensor = packed_u6(&dims, (0..16).collect());
    tensor
        .data
        .with_words_b32(|words| {
            assert_eq!(
                u64::try_from(words.len()).unwrap(),
                radix_types::packed_tensor_word_count(&dims, 6).unwrap()
            );
        })
        .unwrap();
    // `list<b32>` and `list<b8>` (le|be) round trips through the value codec.
    let word_values = tensor.packed_to_word_values().unwrap();
    let rebuilt =
        TensorValue::packed_from_word_values(6, false, &dims, &word_values).expect("b32 rebuild");
    assert_eq!(
        rebuilt.to_packed_values().unwrap(),
        tensor.to_packed_values().unwrap()
    );
    for big_endian in [false, true] {
        let byte_values = tensor.packed_to_byte_values(big_endian).unwrap();
        // 2 rows x ceil(8 * 6 / 32) = 2 words -> 16 bytes.
        assert_eq!(byte_values.len(), 16);
        let rebuilt =
            TensorValue::packed_from_byte_values(6, false, &dims, &byte_values, big_endian)
                .expect("b8 rebuild");
        assert_eq!(
            rebuilt.to_packed_values().unwrap(),
            tensor.to_packed_values().unwrap()
        );
    }
}
