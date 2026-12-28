/// Cell tag the generator emits for a tensor handle (see `abi::TAG_TENSOR`).
pub(crate) const TAG_TENSOR: i32 = 19;
/// Cell tag of an integer carrier (see `abi::TAG_INT`).
pub(super) const TAG_INT: i32 = 0;
pub(super) const TAG_U64: i32 = crate::TAG_U64;
/// Cell tag of a list carrier (a register vector crosses as one list of lane cells).
pub(super) const TAG_LIST: i32 = crate::TAG_LIST;
/// Cell tag of a binary64 carrier (see `abi::TAG_FLOAT`).
pub(super) const TAG_FLOAT: i32 = 1;
/// Cell tag of a boolean carrier (see `abi::TAG_BOOL`).
pub(super) const TAG_BOOL: i32 = 2;
/// Cell tag of the `f32` float carrier (see `abi::TAG_FLOAT32`).
pub(super) const TAG_FLOAT32: i32 = 18;

/// The flat-list count mismatch text of the packed import: the Rust carrier's
/// `TensorPacked::from_flat` failure (`Tensor::structa`'s text).
pub(super) const ERR_TENSOR_COUNT_MISMATCH: &str = "tensor element count does not match shape";

/// The cell tag of a `list<b8>` element (see `words.rs`).
pub(super) const TAG_B8: i32 = crate::TAG_BITS;
/// The cell tag of a `list<b32>` element (see `words.rs`).
pub(super) const TAG_B32: i32 = crate::TAG_BITS + 2;

/// Registrations that must pass between collections, however few tensors are live.
pub(super) const COLLECT_FLOOR: usize = 64;

/// Highest generation whose signed high word stays nonnegative and can be decoded.
pub(super) const MAX_HANDLE_GENERATION: u32 = i32::MAX as u32;

/// Words on the root stack: eight megabytes of address space, committed as frames use it.
pub(super) const ROOT_WORDS: usize = 1 << 20;
