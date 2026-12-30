//! The catalogue's slot-allocating packed entries report that they collect.
//!
//! `runtime/clif` registers a packed view through `register_packed`, which calls
//! `collect_if_due` before it takes the new handle (`runtime/clif/src/tensor.rs`), exactly
//! like the dense view exports. A catalogue entry for such an export that is missing from
//! `collects_tensors` lets any lowering that emits it skip root publication, so a collection
//! inside the call could free a tensor the frame still holds.

use super::*;

#[test]
fn packed_exports_that_register_a_slot_report_collection() {
    for symbol in [
        &device::TENSOR_FROM_PACKED_BYTES,
        &device::PACKED_TENSOR_FROM_BYTES,
        &device::PACKED_TENSOR_FROM_PACKED_BYTES,
        &device::TENSOR_FROM_RECORD_PACKED_BYTES,
        &device::PACKED_TENSOR_RESHAPE,
        &device::PACKED_TENSOR_SLICE,
        &device::PACKED_TENSOR_SLICE_ND,
    ] {
        assert!(
            device::collects_tensors(symbol),
            "{} registers a packed slot, so a call can collect",
            symbol.name
        );
    }
}

/// A transposition always ends the run with the repacking trap before the runtime registers a
/// slot, and byte export never registers one, so neither publishes roots.
#[test]
fn packed_view_exports_that_register_no_slot_do_not_report_collection() {
    for symbol in [
        &device::PACKED_TENSOR_TRANSPOSE,
        &device::PACKED_TENSOR_TO_BYTES,
        &device::TENSOR_TO_BYTES,
        &device::TENSOR_TO_PACKED_BYTES,
    ] {
        assert!(
            !device::collects_tensors(symbol),
            "{} registers no packed slot, so a call cannot collect",
            symbol.name
        );
    }
}

/// The dense view entries the packed ones mirror already report collection; the packed entries
/// added beside them must not fall out of that set.
#[test]
fn dense_and_packed_view_entries_agree_on_collection() {
    for (dense, packed) in [
        (&device::TENSOR_RESHAPE, &device::PACKED_TENSOR_RESHAPE),
        (&device::TENSOR_SLICE, &device::PACKED_TENSOR_SLICE),
        (&device::TENSOR_SLICE_ND, &device::PACKED_TENSOR_SLICE_ND),
    ] {
        assert!(device::collects_tensors(dense), "{}", dense.name);
        assert!(device::collects_tensors(packed), "{}", packed.name);
    }
}
