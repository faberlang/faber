//! Packed integer tensor word-image conversion plans.

use super::{BitsWidth, Primitive, Type, TypeId, TypeTable, abi, resolve};

/// The `(bits, signed)` facts of a bare non-native integer tensor element
/// (`tensor<uK|iK, …>`), the element check both whole-word routes share. Packed
/// floats and `bits` cells have no word image, and the policy-word wrappers keep
/// whole native register cells — exactly what the interpreter's
/// `packed_int_of_type` admits.
fn packed_word_element(table: &TypeTable, element: TypeId) -> Option<(u8, bool)> {
    if !matches!(
        resolve(table, element),
        Type::SizedNumeric(Primitive::Int, _)
    ) {
        return None;
    }
    abi::device::packed_kind_of(super::packed_tensor_kind_code(table, element)?)
}

/// Plan `tensor<uK|iK, dims> ↦ lista<b32>`: the tensor's row-padded whole-word
/// image. The source must be a packed-int tensor and the target element `b32`,
/// mirroring the interpreter's `source_is_packed_tensor` plus `b32` check; every
/// other export stays unplanned.
pub(crate) fn tensor_word_list_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<(u8, bool)> {
    let Type::Tensor(element, _) = resolve(table, source) else {
        return None;
    };
    if !matches!(
        resolve(table, target),
        Type::Array(to) if matches!(resolve(table, *to), Type::Bits(BitsWidth::B32))
    ) {
        return None;
    }
    packed_word_element(table, *element)
}

/// Plan `lista<b32> ↦ tensor<uK|iK, dims>`: the word image builds the packed
/// tensor. Literal target dimensions only: a non-literal target has no word
/// count to hold the list against, so the flat route declines it — the flat
/// route's parity choice, leaving the interpreter's infer-one-flat-dimension
/// fallback to its own route.
pub(crate) fn words_tensor_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<(u8, bool)> {
    let Type::Array(element) = resolve(table, source) else {
        return None;
    };
    if !matches!(resolve(table, *element), Type::Bits(BitsWidth::B32)) {
        return None;
    }
    let Type::Tensor(tensor_element, _) = resolve(table, target) else {
        return None;
    };
    let facts = packed_word_element(table, *tensor_element)?;
    radix_mir_core::list_tensor_conversion::literal_tensor_dims(target, table)?;
    Some(facts)
}
