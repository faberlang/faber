//! Type-driven validation for the internal routed expert contraction.

use radix_types::routed_contraction::RoutedAxis as AxisSize;
pub use radix_types::routed_contraction::RoutedContraction;
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Reasons a routed contraction cannot be represented by this contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoutedContractionError {
    BankRank,
    IdsRank,
    GatesRank,
    XRank,
    ResultRank,
    FloatElement,
    ElementMismatch,
    IdsElement,
    RoutingShape,
    TokenExtent,
    ContractExtent,
    ResultShape,
    ZeroExtent,
    UnresolvedExtent,
}

fn tensor_axes(types: &TypeTable, ty: TypeId, rank: usize) -> Option<(TypeId, Vec<IndexId>)> {
    let Type::Tensor(element, shape) = types.get(ty) else {
        return None;
    };
    let axes = match types.get_index(*shape) {
        IndexExpr::Tuple(axes) => axes.clone(),
        _ => vec![*shape],
    };
    (axes.len() == rank).then_some((*element, axes))
}

/// Validate the operand and result types without allocating diagnostics.
/// Literal zero extents are refused; symbolic extents require a runtime positivity guard.
pub fn validate_routed_contraction(
    types: &TypeTable,
    bank: TypeId,
    ids: TypeId,
    gates: TypeId,
    x: TypeId,
    result: TypeId,
) -> Result<RoutedContraction, RoutedContractionError> {
    use RoutedContractionError as E;
    let (f, b) = tensor_axes(types, bank, 3).ok_or(E::BankRank)?;
    let (id, d) = tensor_axes(types, ids, 2).ok_or(E::IdsRank)?;
    let (g, a) = tensor_axes(types, gates, 2).ok_or(E::GatesRank)?;
    let (xe, v) = tensor_axes(types, x, 2).ok_or(E::XRank)?;
    let (re, r) = tensor_axes(types, result, 2).ok_or(E::ResultRank)?;
    if !matches!(
        types.get(f),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
    ) {
        return Err(E::FloatElement);
    }
    if f != g || f != xe || f != re {
        return Err(E::ElementMismatch);
    }
    if !matches!(
        types.get(id),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32)
    ) {
        return Err(E::IdsElement);
    }
    let equal = |a, b| types.index_equals(a, b);
    if !equal(d[0], a[0]) || !equal(d[1], a[1]) {
        return Err(E::RoutingShape);
    }
    if !equal(d[0], v[0]) {
        return Err(E::TokenExtent);
    }
    if !equal(b[2], v[1]) {
        return Err(E::ContractExtent);
    }
    if !equal(d[0], r[0]) || !equal(b[1], r[1]) {
        return Err(E::ResultShape);
    }
    let extents = [b[0], d[0], d[1], b[1], b[2]];
    let mut sizes = [AxisSize::Literal(0); 5];
    for (size, extent) in sizes.iter_mut().zip(extents) {
        *size = match types.get_index(extent) {
            IndexExpr::Literal(0) => return Err(E::ZeroExtent),
            IndexExpr::Literal(n) => AxisSize::Literal(*n),
            IndexExpr::Param(symbol) => AxisSize::Parameter(*symbol),
            IndexExpr::Runtime(_) => AxisSize::Runtime,
            _ => return Err(E::UnresolvedExtent),
        };
    }
    Ok(RoutedContraction {
        bank,
        ids,
        gates,
        x,
        result,
        extents: sizes,
    })
}
