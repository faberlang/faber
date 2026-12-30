//! Collection and aggregate expression lowering for the Swift backend.
//!
//! This module owns the emission of array literals, index/subscript access,
//! map and set construction through Verte expressions, iteration over
//! collections, and collection method calls (adde/remove/longitudo).
//!
//! TARGET CONTRACTS
//! ============
//! - `list` literals → Swift `[elem, ...]`
//! - `tabula` literals → Swift `[key: val, ...]`
//! - `copia` literals → Swift `Set([elem, ...])`
//! - Index access: `coll[index]` → `coll[index]`
//! - Slice ranges: `list[a..b]` → a checked window copy of `list`
//! - Spread in collection literals: `...expr` → `expr` elements inlined (no
//!   Swift spread syntax — use array concatenation when needed)
//! - Collection methods: `adde` → `.append`, `remove` → `.remove(at:)`,
//!   `longitudo` → `.count`

use crate::SwiftCodegen;
use crate::types::{not_yet, type_to_swift};
use radix_codegen_shared::names::{BindingKind, prefixed_binding_name};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirArrayElement, HirCallArg, HirExpression, HirExpressionKind, HirForMode, HirObjectField,
    HirObjectKey, HirParam, HirRangeKind,
};
use radix_intrinsics::IntrinsicId;
use radix_types::{IndexExpr, IndexId, Primitive, RuntimeExtentId, Type, TypeId};

use super::generate_expr;
use super::generate_expr_for_dest;
use super::generate_narrowed_use_expr;

/// Compiler-inserted bindings inside the nil-safe subscript IIFE closure.
///
/// CTO8-4 eval-once: the receiver and index source expressions are each
/// evaluated exactly once; the nil-check and the subscript both reference
/// these bindings instead of re-emitting the source expression. The leading
/// underscore keeps collisions with user identifiers unlikely (same
/// convention as `control.rs::CONVERSIO_TEMP`), and the closure body is its
/// own scope, so no outer binding can be shadowed.
pub(crate) const NIL_SAFE_RECEIVER_TEMP: &str = "_fabrecv";
pub(crate) const NIL_SAFE_INDEX_TEMP: &str = "_fabidx";

/// Compiler-inserted bindings inside the scalar-index IIFE closures.
///
/// Eval-once: the receiver and index source expressions are each evaluated
/// exactly once; the character-collection and scalar bindings hold derived
/// values. The leading underscore keeps collisions with user identifiers
/// unlikely (same convention as the `NIL_SAFE`_* temps above), and each
/// closure body is its own scope, so no outer binding can be shadowed.
const SCALAR_RECEIVER_TEMP: &str = "_fabrecv";
const SCALAR_INDEX_TEMP: &str = "_fabidx";
const SCALAR_CHARS_TEMP: &str = "_fabchars";
const SCALAR_VALUE_TEMP: &str = "_fabscalar";

/// Binding inside the checked map-read closure (same underscore convention).
const MAP_READ_VALUE_TEMP: &str = "_fabmapval";

pub(super) fn matrix_type_parts(
    codegen: &SwiftCodegen<'_>,
    ty: Option<TypeId>,
) -> Option<(TypeId, IndexId)> {
    let mut ty = ty?;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Matrix(element, shape) => return Some((*element, *shape)),
            _ => return None,
        }
    }
}

pub(super) fn matrix_shape_dimensions(
    codegen: &SwiftCodegen<'_>,
    shape: IndexId,
) -> Result<(u64, u64), CodegenError> {
    let IndexExpr::Tuple(dimensions) = codegen.types.get_index(shape) else {
        return Err(not_yet("Matrix"));
    };
    let [rows, cols] = dimensions.as_slice() else {
        return Err(not_yet("Matrix"));
    };
    let (IndexExpr::Literal(rows), IndexExpr::Literal(cols)) = (
        codegen.types.get_index(*rows),
        codegen.types.get_index(*cols),
    ) else {
        return Err(not_yet("Matrix"));
    };
    Ok((*rows, *cols))
}

fn matrix_is_array_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Array(_) | Type::BoundedArray { .. } => return true,
            _ => return false,
        }
    }
}

fn matrix_source_is_rows(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    if let Some(mut ty) = source.ty {
        ty = codegen.types.peel_access_marker(ty).1;
        loop {
            match codegen.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Array(element) | Type::BoundedArray { element, .. } => {
                    return matrix_is_array_type(codegen, *element);
                }
                _ => break,
            }
        }
    }
    matches!(
        &source.kind,
        HirExpressionKind::Array(elements)
            if elements.first().is_some_and(|element| matches!(
                element,
                HirArrayElement::Expr(value) if matches!(value.kind, HirExpressionKind::Array(_))
            ))
    )
}

pub(super) fn generate_vector_empty(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    width: IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let IndexExpr::Literal(width) = codegen.types.get_index(width) else {
        return Err(not_yet("Vector"));
    };
    let element_type = type_to_swift(codegen, element)?;
    writer.write("[");
    writer.write(&element_type);
    writer.write("](repeating: ");
    writer.write(&element_type);
    writer.write(".zero, count: ");
    writer.write(&width.to_string());
    writer.write(")");
    Ok(())
}

pub(super) fn generate_matrix_empty(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    shape: IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (rows, cols) = matrix_shape_dimensions(codegen, shape)?;
    writer.write("FaberMatrix<");
    writer.write(&type_to_swift(codegen, element)?);
    writer.write(">.zero(rows: ");
    writer.write(&rows.to_string());
    writer.write(", cols: ");
    writer.write(&cols.to_string());
    writer.write(")");
    Ok(())
}

pub(super) fn generate_matrix_from_source(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some((element, shape)) = matrix_type_parts(codegen, Some(target)) else {
        return Err(not_yet("Matrix"));
    };
    let (rows, cols) = matrix_shape_dimensions(codegen, shape)?;
    writer.write("FaberMatrix<");
    writer.write(&type_to_swift(codegen, element)?);
    writer.write(">(data: (");
    generate_expr(codegen, source, writer)?;
    if matrix_source_is_rows(codegen, source) {
        writer.write(").flatMap { $0 }, rows: ");
    } else {
        writer.write("), rows: ");
    }
    writer.write(&rows.to_string());
    writer.write(", cols: ");
    writer.write(&cols.to_string());
    writer.write(")");
    Ok(())
}

/// A plain tensor is a reference carrier with explicit shape and checked
/// coordinate access; unlike native Swift arrays, it is not subscripted by a
/// single integer.
pub(crate) fn generate_tensor_empty(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    shape: IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("FaberTensor<");
    writer.write(&type_to_swift(codegen, element)?);
    writer.write(">.empty(");
    write_tensor_shape_literal(codegen, shape, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit a fully static row-major shape literal. Runtime-derived and inferred
/// extents have no Swift size-parameter ABI yet and fail closed as Tensor.
pub(super) fn write_tensor_shape_literal(
    codegen: &SwiftCodegen<'_>,
    shape: IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_tensor_shape_literal_with_holes(codegen, shape, false, writer)
}

/// Emit a row-major shape literal carrying exactly one inferable extent
/// (`nil`), for the holed `fromList(data:holedShape:)` conversion route.
/// Every known extent follows the plain literal's rules, including the
/// runtime-extent guard wrapper; any other hole count is a refusal.
pub(super) fn write_tensor_holed_shape_literal(
    codegen: &SwiftCodegen<'_>,
    shape: IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_tensor_shape_literal_with_holes(codegen, shape, true, writer)
}

/// Count the inferable (`nil`) extents of a shape. A shape that is neither a
/// tuple nor a literal counts as hole-free and stays on the plain route's
/// fail-closed literal.
pub(super) fn tensor_shape_hole_count(codegen: &SwiftCodegen<'_>, shape: IndexId) -> usize {
    match codegen.types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions
            .iter()
            .filter(|dimension| matches!(codegen.types.get_index(**dimension), IndexExpr::Infer(_)))
            .count(),
        _ => 0,
    }
}

fn write_tensor_shape_literal_with_holes(
    codegen: &SwiftCodegen<'_>,
    shape: IndexId,
    holed: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let dimensions: Vec<IndexId> = match codegen.types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions.clone(),
        IndexExpr::Literal(_) if !holed => vec![shape],
        _ => return Err(not_yet("Tensor")),
    };
    let is_hole =
        |dimension: IndexId| matches!(codegen.types.get_index(dimension), IndexExpr::Infer(_));
    let hole_count = if holed {
        dimensions
            .iter()
            .filter(|dimension| is_hole(**dimension))
            .count()
    } else {
        0
    };
    if holed && hole_count != 1 {
        return Err(not_yet("Tensor"));
    }
    let needs_check = dimensions.iter().any(|dimension| {
        matches!(
            codegen.types.get_index(*dimension),
            IndexExpr::Runtime(
                RuntimeExtentId::ScalarBinding(_) | RuntimeExtentId::FunctionParameterAxis { .. }
            )
        )
    });
    if needs_check {
        writer.write(if holed {
            "({ let _fabshape: [Int?] = "
        } else {
            "({ let _fabshape = "
        });
    }
    writer.write("[");
    for (axis, dimension) in dimensions.iter().enumerate() {
        if axis > 0 {
            writer.write(", ");
        }
        if holed && is_hole(*dimension) {
            writer.write("nil");
        } else {
            write_tensor_shape_extent(codegen, *dimension, writer)?;
        }
    }
    writer.write("]");
    if needs_check {
        codegen.uses_trap_helpers.set(true);
        writer.write(if holed { "; guard _fabshape.allSatisfy({ $0.map { $0 >= 0 } ?? true }) else { faberFail(\"tensor shape scalar is negative\", 70) }; return _fabshape })()" } else { "; guard _fabshape.allSatisfy({ $0 >= 0 }) else { faberFail(\"tensor shape scalar is negative\", 70) }; return _fabshape })()" });
    }
    Ok(())
}

/// Emit one known shape extent: the rules shared by the plain and holed
/// shape literals.
fn write_tensor_shape_extent(
    codegen: &SwiftCodegen<'_>,
    dimension: IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.types.get_index(dimension) {
        IndexExpr::Literal(value) => writer.write(&value.to_string()),
        // A `magnitudo N` extent names the enclosing function's size witness,
        // emitted as a `let N = <witness>` prologue line by decl.rs. Without a
        // recorded witness the name has no Swift binding, so this fails closed.
        IndexExpr::Param(name) => {
            if !codegen.current_function_has_size_witness(*name) {
                return Err(not_yet("Tensor"));
            }
            writer.write(&codegen.resolve_ident(*name));
        }
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
            writer.write("Int(");
            writer.write(&codegen.resolve_def(*binding));
            writer.write(")");
        }
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, axis }) => {
            let Some((binding, ty)) = codegen.current_function_parameter(*parameter) else {
                return Err(not_yet("Tensor"));
            };
            let name = codegen.resolve_def(binding);
            writer.write(&crate::shape_boundary::axis_expr_for_type(
                &name,
                *axis,
                ty,
                codegen.types,
            ));
        }
        _ => return Err(not_yet("Tensor")),
    }
    Ok(())
}

/// Find a sparse tensor's numeric element and declared shape through
/// reference and alias wrappers.
fn sparsa_type_parts(codegen: &SwiftCodegen<'_>, ty: Option<TypeId>) -> Option<(TypeId, IndexId)> {
    let mut ty = ty?;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Sparse(element, shape) => return Some((*element, *shape)),
            _ => return None,
        }
    }
}

/// Read a static sparse shape, which Swift can retain in its generated
/// coordinate loops and dense conversion.
fn sparsa_dimensions(codegen: &SwiftCodegen<'_>, shape: IndexId) -> Result<Vec<u64>, CodegenError> {
    let axes = match codegen.types.get_index(shape) {
        IndexExpr::Tuple(axes) => axes.clone(),
        IndexExpr::Literal(_) => vec![shape],
        _ => return Err(not_yet("Sparsa")),
    };
    axes.into_iter()
        .map(|axis| match codegen.types.get_index(axis) {
            IndexExpr::Literal(value) => Ok(*value),
            _ => Err(not_yet("Sparsa")),
        })
        .collect()
}

fn sparsa_element_count(dimensions: &[u64]) -> Result<u64, CodegenError> {
    dimensions
        .iter()
        .try_fold(1_u64, |count, axis| count.checked_mul(*axis))
        .ok_or_else(|| not_yet("Sparsa"))
}

/// Render a flat row-major offset as the coordinate-list key used by the
/// Swift sparse dictionary. Extents are static on this target lane.
fn write_sparsa_coordinates(dimensions: &[u64], offset: &str, writer: &mut CodeWriter) {
    writer.write("[");
    for (axis, extent) in dimensions.iter().enumerate() {
        if axis > 0 {
            writer.write(", ");
        }
        let stride = dimensions[axis + 1..]
            .iter()
            .copied()
            .fold(1_u64, u64::saturating_mul);
        if *extent <= 1 {
            writer.write("0");
        } else {
            if stride > 1 {
                writer.write(&format!("{offset} / {stride}"));
            } else {
                writer.write(offset);
            }
            writer.write(&format!(" % {extent}"));
        }
    }
    writer.write("]");
}

fn write_sparsa_index_validation(
    codegen: &SwiftCodegen<'_>,
    dimensions: &[u64],
    indices: &str,
    writer: &mut CodeWriter,
) {
    codegen.uses_trap_helpers.set(true);
    writer.write(&format!(
        "guard {indices}.count == {} else {{ faberFail(\"sparse index rank does not match shape rank\", 70) }}; ",
        dimensions.len()
    ));
    writer.write(&format!(
        "guard {indices}.allSatisfy({{ $0 >= 0 }}) else {{ faberFail(\"sparse index must be non-negative\", 70) }}; "
    ));
    writer.write(&format!(
        "guard {indices}.indices.allSatisfy({{ {indices}[$0] < ["
    ));
    for (axis, extent) in dimensions.iter().enumerate() {
        if axis > 0 {
            writer.write(", ");
        }
        writer.write(&extent.to_string());
    }
    writer.write("][$0] }) else { faberFail(\"sparse index out of bounds\", 70) }; ");
}

/// Emit the sparse dictionary's dense row-major materialization.
fn write_sparsa_to_tensor(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    element: TypeId,
    shape: IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let dimensions = sparsa_dimensions(codegen, shape)?;
    let count = sparsa_element_count(&dimensions)?;
    writer.write("({ let _fabsparse = ");
    generate_expr(codegen, source, writer)?;
    writer.write("; return FaberTensor<");
    writer.write(&type_to_swift(codegen, element)?);
    writer.write(">(data: (0..<");
    writer.write(&count.to_string());
    writer.write(").map { _faboffset in _fabsparse[");
    write_sparsa_coordinates(&dimensions, "_faboffset", writer);
    writer.write("] ?? 0 }, shape: ");
    write_tensor_shape_literal(codegen, shape, writer)?;
    writer.write(") })()");
    Ok(())
}

/// Emit the row-major dense-to-sparse conversion, omitting zero-valued cells.
fn write_tensor_to_sparsa(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    element: TypeId,
    shape: IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let dimensions = sparsa_dimensions(codegen, shape)?;
    writer.write("({ let _fabtensor = ");
    generate_expr(codegen, source, writer)?;
    writer.write("; var _fabsparse: [[Int]: ");
    writer.write(&type_to_swift(codegen, element)?);
    writer.write("] = [:]; for (_faboffset, _fabvalue) in _fabtensor.data.enumerated() { let _fabcoords: [Int] = ");
    write_sparsa_coordinates(&dimensions, "_faboffset", writer);
    writer.write(
        "; if _fabvalue != 0 { _fabsparse[_fabcoords] = _fabvalue } }; return _fabsparse })()",
    );
    Ok(())
}

/// Handle the dense/sparse representation bridge and its `densata()` method.
pub(super) fn try_generate_sparsa_conversion(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if let Some((element, shape)) = sparsa_type_parts(codegen, Some(target))
        && let Some((source_element, _)) = source.ty.and_then(|ty| tensor_type_parts(codegen, ty))
    {
        if !codegen.types.equals(element, source_element) {
            return Err(not_yet("Sparsa"));
        }
        write_tensor_to_sparsa(codegen, source, element, shape, writer)?;
        return Ok(true);
    }
    if let Type::Tensor(element, shape) = codegen.types.get(target)
        && let Some((source_element, _)) = sparsa_type_parts(codegen, source.ty)
    {
        if !codegen.types.equals(*element, source_element) {
            return Err(not_yet("Sparsa"));
        }
        write_sparsa_to_tensor(codegen, source, *element, *shape, writer)?;
        return Ok(true);
    }
    Ok(false)
}

/// Find a tensor's element type through reference and alias wrappers.
pub(crate) fn tensor_element_type(
    codegen: &SwiftCodegen<'_>,
    ty: Option<TypeId>,
) -> Option<TypeId> {
    tensor_type_parts(codegen, ty?).map(|(element, _)| element)
}

/// Peel reference and alias wrappers to a tensor's element and shape.
pub(super) fn tensor_type_parts(
    codegen: &SwiftCodegen<'_>,
    ty: TypeId,
) -> Option<(TypeId, IndexId)> {
    let mut ty = ty;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(element, shape) => return Some((*element, *shape)),
            _ => return None,
        }
    }
}

/// Whether a plain ascription's source already spells the target's Swift
/// tensor carrier. A source of another carrier family does not, and its
/// emitted text can only fail swiftc, so the ascription declines by name
/// instead; an unresolved generic source (`Type::Param`, through reference
/// and alias wrappers) takes the explicit `as!` cast instead — see
/// [`ascription_source_is_type_param`].
fn ascription_source_spells_carrier(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    if tensor_type_parts(codegen, source_ty).is_none() {
        return Ok(false);
    }
    Ok(type_to_swift(codegen, source_ty)? == type_to_swift(codegen, target)?)
}

/// Whether a plain ascription's source is an unresolved type parameter
/// (`Type::Param`, through reference and alias wrappers). The checker
/// trusted such an ascription, so Swift spells it as an explicit `as!` cast
/// to the target carrier instead of refusing; a concrete source of another
/// carrier family still declines by name.
fn ascription_source_is_type_param(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    let Some(mut ty) = source.ty else {
        return false;
    };
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Param(_) => return true,
            _ => return false,
        }
    }
}

fn tensor_index_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        ty = codegen.types.peel_access_marker(ty).1;
        match codegen.types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

fn write_tensor_index_elements<'a>(
    codegen: &SwiftCodegen<'_>,
    elements: impl IntoIterator<Item = &'a HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("[");
    for (position, element) in elements.into_iter().enumerate() {
        if position > 0 {
            writer.write(", ");
        }
        writer.write("Int(");
        generate_expr(codegen, element, writer)?;
        writer.write(")");
    }
    writer.write("]");
    Ok(())
}

pub(super) fn write_tensor_indices(
    codegen: &SwiftCodegen<'_>,
    indices: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ty = indices.ty.map(|ty| tensor_index_type(codegen, ty));
    if let HirExpressionKind::Tuple(elements, _) = &indices.kind {
        // The checker carries a one-coordinate array inside a one-element
        // tuple for the method-call ABI. It is already the full coordinate
        // vector, not a nested tensor index.
        if let [only] = elements.as_slice()
            && only.ty.is_some_and(|ty| {
                matches!(
                    codegen.types.get(tensor_index_type(codegen, ty)),
                    Type::Array(_) | Type::BoundedArray { .. }
                )
            })
        {
            return write_tensor_indices(codegen, only, writer);
        }
        return write_tensor_index_elements(codegen, elements.iter(), writer);
    }
    if let HirExpressionKind::Array(elements) = &indices.kind {
        if elements.is_empty() {
            writer.write("[Int]()");
            return Ok(());
        }
        let exprs: Vec<&HirExpression> = elements
            .iter()
            .filter_map(|element| match element {
                HirArrayElement::Expr(expr) => Some(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect();
        if exprs.len() == elements.len() {
            return write_tensor_index_elements(codegen, exprs, writer);
        }
    }
    if ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(ty),
            Type::Array(_) | Type::BoundedArray { .. }
        )
    }) {
        generate_expr(codegen, indices, writer)?;
        writer.write(".map { Int($0) }");
        return Ok(());
    }
    writer.write("[Int(");
    generate_expr(codegen, indices, writer)?;
    writer.write(")]");
    Ok(())
}

fn write_tensor_throw_prefix(codegen: &SwiftCodegen<'_>, writer: &mut CodeWriter) -> bool {
    codegen.uses_runtime_error.set(true);
    if codegen.in_call_default.get() {
        return false;
    }
    let prefix = codegen.at_read_try();
    let unhandled = prefix == "try! ";
    if unhandled {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { try ");
    } else {
        writer.write(prefix);
    }
    unhandled
}

fn write_tensor_throw_suffix(unhandled: bool, writer: &mut CodeWriter) {
    if unhandled {
        writer.write(" }");
    }
}

/// Emit a checked tensor read as a value expression. Runtime failures throw
/// through the same handler and function channels as list and map `at` reads.
/// Whether the type is a tensor, through reference and alias wrappers.
pub(super) fn is_tensor_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    tensor_type_parts(codegen, ty).is_some()
}

/// Whether an authored conversion builds a tensor from a flat source: either
/// a tensor of exactly the target's element, or a static list literal of that
/// element, or an array literal of integer constants, which adopt the tensor
/// element at typecheck and whose in-range spellings the Swift literal
/// accepts. A higher-rank target admits only a nested literal whose nesting
/// depth equals the rank, so its flatten yields one row of cells rather than
/// one row of arrays; a runtime flat source stays on the checked `fromList`
/// conversion route that reports a count mismatch through the declared error
/// channel instead of trapping in the direct initializer.
pub(super) fn tensor_from_flat_applies(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    let Some((element, shape)) = tensor_type_parts(codegen, target) else {
        return false;
    };
    let rank = match codegen.types.get_index(shape) {
        IndexExpr::Tuple(axes) => axes.len(),
        IndexExpr::Literal(_) => 1,
        _ => return false,
    };
    if rank > 1 {
        return numeric_literal_depth(source) == Some(rank);
    }
    let Some((source_element, source_is_tensor)) = source.ty.and_then(|ty| {
        let mut ty = ty;
        loop {
            match codegen.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Tensor(element, _) => return Some((*element, true)),
                Type::Array(element) => return Some((*element, false)),
                _ => return None,
            }
        }
    }) else {
        return false;
    };
    if codegen.types.equals(source_element, element) {
        // A tensor source reinterprets its flat row-major cells, and a static
        // array literal keeps the direct initializer. A runtime `lista` value
        // stays on the checked `fromList` conversion route: its count
        // mismatch reports through the declared error channel (and a `cape`
        // handler) instead of trapping inside the initializer. A spread makes
        // the literal's count runtime-variable, so it stays on that route too.
        return source_is_tensor
            || matches!(&source.kind, HirExpressionKind::Array(items)
                if items.iter().all(|item| matches!(item, HirArrayElement::Expr(_))));
    }
    // The literal adoption row: integer constants take the tensor element at
    // typecheck, and the runner keeps exact cells.
    matches!(&source.kind, HirExpressionKind::Array(items) if items
    .iter()
    .all(|item| match item {
        HirArrayElement::Expr(expr) => static_integer_literal(expr),
        HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
    }))
}

/// The nesting depth of an array literal tree whose leaves are numeric
/// constants. `None` for a non-literal leaf or mixed depths, which keeps their
/// named refusal instead of guessing a conversion.
fn numeric_literal_depth(expr: &HirExpression) -> Option<usize> {
    match &expr.kind {
        HirExpressionKind::Literal(
            radix_hir::HirLiteral::Int(_)
            | radix_hir::HirLiteral::Infinity
            | radix_hir::HirLiteral::NaN
            | radix_hir::HirLiteral::Float(_)
            | radix_hir::HirLiteral::FloatText { .. },
        ) => Some(0),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(
                radix_hir::HirLiteral::Int(_)
                | radix_hir::HirLiteral::Infinity
                | radix_hir::HirLiteral::NaN
                | radix_hir::HirLiteral::Float(_)
                | radix_hir::HirLiteral::FloatText { .. },
            ) => Some(0),
            _ => None,
        },
        HirExpressionKind::Array(items) => {
            let mut depth = None;
            for item in items {
                let HirArrayElement::Expr(expr) = item else {
                    return None;
                };
                let item_depth = numeric_literal_depth(expr)?;
                if depth.is_some_and(|depth| depth != item_depth) {
                    return None;
                }
                depth = Some(item_depth);
            }
            depth.map(|depth| depth + 1)
        }
        _ => None,
    }
}

/// Whether the expression is an integer constant with an optional unary sign.
fn static_integer_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(_)) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => matches!(
            inner.kind,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(_))
        ),
        _ => false,
    }
}

/// Emit a tensor built from a flat source: `FaberTensor<T>(data: <source>,
/// shape: [...])`. The reference carrier takes the cells as they are; the
/// cast fallback this row replaces (`as!`) could never succeed at runtime.
pub(super) fn generate_tensor_from_flat(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some((element, shape)) = tensor_type_parts(codegen, target) else {
        return Err(not_yet("Tensor"));
    };
    let source_is_tensor = source
        .ty
        .is_some_and(|ty| tensor_type_parts(codegen, ty).is_some())
        && !matches!(source.kind, HirExpressionKind::Array(_));
    writer.write("FaberTensor<");
    writer.write(&type_to_swift(codegen, element)?);
    writer.write(">(data: ");
    let nested_depth = numeric_literal_depth(source).filter(|depth| *depth > 1);
    if nested_depth.is_some() {
        writer.write("(");
    }
    generate_expr(codegen, source, writer)?;
    if let Some(depth) = nested_depth {
        writer.write(")");
        for _ in 1..depth {
            writer.write(".flatMap { $0 }");
        }
    }
    if source_is_tensor {
        writer.write(".data");
    }
    writer.write(", shape: ");
    write_tensor_shape_literal(codegen, shape, writer)?;
    writer.write(")");
    Ok(())
}

pub(super) const TENSOR_CHECKED_READ: &str = "readElementChecked";
pub(super) const TENSOR_CHECKED_WRITE: &str = "writeElementChecked";

/// Emit a checked tensor read as a value expression. The receiver and
/// coordinate list are each evaluated once; failures use the runner's text.
fn write_tensor_checked_read(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    indices: &HirExpression,
    fallible: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Inside an active kernel lane launch, an element read of a launch root
    // reads the launch-start snapshot instead of the live handle.
    if super::lane_launch::write_lane_launch_read(codegen, receiver, indices, writer)? {
        return Ok(());
    }
    if !fallible {
        writer.write("({ let _fabtensor = ");
        generate_expr(codegen, receiver, writer)?;
        writer.write("; let _fabindices = ");
        write_tensor_indices(codegen, indices, writer)?;
        writer.write(&format!("; switch _fabtensor.{TENSOR_CHECKED_READ}(_fabindices) {{ case .success(let _fabvalue): return _fabvalue; case .failure(let _faberror): faberFail(_faberror, 70) }} }})()"));
        return Ok(());
    }
    let unhandled = write_tensor_throw_prefix(codegen, writer);
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(".readElement(");
    write_tensor_indices(codegen, indices, writer)?;
    writer.write(")");
    write_tensor_throw_suffix(unhandled, writer);
    Ok(())
}

/// Emit a checked tensor element store. `value` is lowered at the element
/// destination so numeric-width and policy conversions remain store-only.
pub(super) fn write_tensor_checked_store(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    indices: &HirExpression,
    element: TypeId,
    fallible: bool,
    write_value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // The lane-write hook consumes the value emitter only when the store
    // targets a launch root; otherwise the sequential path still needs it.
    let mut write_value = Some(write_value);
    // Inside an active kernel lane launch, an element store into a launch
    // root appends to the per-chunk write log instead of writing the handle.
    if super::lane_launch::write_lane_launch_store(
        codegen,
        receiver,
        indices,
        element,
        &mut write_value,
        writer,
    )? {
        return Ok(());
    }
    let Some(write_value) = write_value.take() else {
        return Ok(());
    };
    if !fallible {
        // A failable context lowers the stored value into a throwing closure
        // (a kernel `thread` reduction), so the wrapper carries the throw out
        // to the enclosing function just as its value expression does.
        let throws = codegen.handler_depth.get() > 0 || codegen.in_failable_fn.get();
        if throws {
            writer.write("try ({ () throws -> Void in let _fabtensor = ");
        } else {
            writer.write("({ let _fabtensor = ");
        }
        generate_expr(codegen, receiver, writer)?;
        writer.write("; let _fabindices = ");
        write_tensor_indices(codegen, indices, writer)?;
        writer.write("; let _fabvalue: ");
        writer.write(&type_to_swift(codegen, element)?);
        writer.write(" = ");
        write_value(writer)?;
        writer.write(&format!("; let _fabresult = _fabtensor.{TENSOR_CHECKED_WRITE}(_fabindices, _fabvalue); if case .failure(let _faberror) = _fabresult {{ faberFail(_faberror, 70) }}; return () }})()"));
        return Ok(());
    }
    let unhandled = write_tensor_throw_prefix(codegen, writer);
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(".writeElement(");
    write_tensor_indices(codegen, indices, writer)?;
    writer.write(", ");
    writer.write(&type_to_swift(codegen, element)?);
    writer.write("(");
    write_value(writer)?;
    writer.write("))");
    write_tensor_throw_suffix(unhandled, writer);
    Ok(())
}

fn generate_sparsa_method_call(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some((element, shape)) = sparsa_type_parts(codegen, receiver.ty) else {
        return Err(not_yet("Sparsa"));
    };
    let dimensions = sparsa_dimensions(codegen, shape)?;
    let method = match method_name {
        "get" => Some(IntrinsicId::Get),
        "set" => Some(IntrinsicId::Set),
        "length" => Some(IntrinsicId::Length),
        "densify" => Some(IntrinsicId::Densify),
        "contains" => Some(IntrinsicId::Has),
        _ => IntrinsicId::from_canonical_key(method_name),
    };
    match (method, args) {
        (Some(IntrinsicId::Get), [indices]) => {
            writer.write("({ let _fabsparse = ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("; let _fabindices = ");
            generate_expr(codegen, &indices.expr, writer)?;
            writer.write("; ");
            write_sparsa_index_validation(codegen, &dimensions, "_fabindices", writer);
            writer.write("return _fabsparse[_fabindices] ?? 0 })()");
        }
        (Some(IntrinsicId::Set), [indices, value]) => {
            writer.write("({ let _fabindices = ");
            generate_expr(codegen, &indices.expr, writer)?;
            writer.write("; let _fabvalue: ");
            writer.write(&type_to_swift(codegen, element)?);
            writer.write(" = ");
            super::generate_expr_for_dest(codegen, &value.expr, Some(element), writer)?;
            writer.write("; ");
            write_sparsa_index_validation(codegen, &dimensions, "_fabindices", writer);
            writer.write("if _fabvalue == 0 { ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".removeValue(forKey: _fabindices) } else { ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("[_fabindices] = _fabvalue }; return () })()");
        }
        (Some(IntrinsicId::Length), []) => {
            writer.write(&sparsa_element_count(&dimensions)?.to_string());
        }
        (Some(IntrinsicId::CountNonzero), []) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".count");
        }
        (Some(IntrinsicId::Shape), []) => {
            write_tensor_shape_literal(codegen, shape, writer)?;
        }
        (Some(IntrinsicId::Rank), []) => writer.write(&dimensions.len().to_string()),
        (Some(IntrinsicId::Densify), []) => {
            write_sparsa_to_tensor(codegen, receiver, element, shape, writer)?;
        }
        (Some(IntrinsicId::Has), [indices]) => {
            writer.write("(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("[");
            generate_expr(codegen, &indices.expr, writer)?;
            writer.write("] != nil)");
        }
        (Some(IntrinsicId::IsEmpty), []) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".isEmpty");
        }
        _ => return Err(not_yet("Sparsa")),
    }
    Ok(())
}

/// Emit whole-tensor `maxima`/`minima` as a seeded row-major fold.
///
/// The seed is the element family's neutral value, so an empty tensor yields
/// it. Float ties and NaN follow the shared tensor-lift extremum ordering.
fn write_whole_tensor_extremum(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    element: TypeId,
    is_max: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let typed = type_to_swift(codegen, element)?;
    let (seed, combine) = if crate::float_display::is_float(codegen, element) {
        (
            if is_max {
                format!("-{typed}.infinity")
            } else {
                format!("{typed}.infinity")
            },
            super::tensor_lift::float_extremum_body(is_max, "a", "b"),
        )
    } else if matches!(
        codegen.types.get(element),
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
    ) {
        let width = radix_types::numeric_width::numerus_integer_width(codegen.types, element)
            .ok_or_else(|| not_yet("Tensor"))?;
        let (minimum, maximum) = width.integer_range().ok_or_else(|| not_yet("Tensor"))?;
        (
            format!("{typed}({})", if is_max { minimum } else { maximum }),
            if is_max {
                "a > b ? a : b".to_owned()
            } else {
                "a < b ? a : b".to_owned()
            },
        )
    } else {
        return Err(not_yet("Tensor"));
    };
    writer.write("(");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(").data.reduce(");
    writer.write(&seed);
    writer.write(") { (a: ");
    writer.write(&typed);
    writer.write(", b: ");
    writer.write(&typed);
    writer.write(") -> ");
    writer.write(&typed);
    writer.write(" in ");
    writer.write(&combine);
    writer.write(" }");
    Ok(())
}

fn generate_tensor_method_call(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(element) = tensor_element_type(codegen, receiver.ty) else {
        return Err(not_yet("Tensor"));
    };
    match (
        (IntrinsicId::from_canonical_key(method_name), method_name),
        args,
    ) {
        ((Some(IntrinsicId::Transpose), _) | (_, "__faber_glyph_transpose"), []) => {
            let Some((_, shape)) = receiver.ty.and_then(|ty| tensor_type_parts(codegen, ty)) else {
                return Err(not_yet("Tensor"));
            };
            if !matches!(
                codegen.types.get_index(shape),
                IndexExpr::Tuple(dimensions) if dimensions.len() == 2
            ) {
                return Err(not_yet("Tensor"));
            }
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".transposed()");
        }
        ((Some(IntrinsicId::Materialize), _), []) => {
            // `transpone` materializes a dense result on this backend, so a
            // following explicit materialization is already satisfied.
            generate_narrowed_use_expr(codegen, receiver, writer)?;
        }
        ((Some(IntrinsicId::Length), _), []) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".length()");
        }
        ((Some(IntrinsicId::Rank), _), []) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".rank()");
        }
        ((Some(IntrinsicId::Shape), _), []) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".shape");
        }
        ((Some(IntrinsicId::Get), _), [index]) => {
            write_tensor_checked_read(codegen, receiver, &index.expr, true, writer)?;
        }
        ((Some(IntrinsicId::Set), _), [index, value]) => {
            write_tensor_checked_store(
                codegen,
                receiver,
                &index.expr,
                element,
                true,
                |writer| {
                    crate::expr::generate_expr_for_dest(codegen, &value.expr, Some(element), writer)
                },
                writer,
            )?;
        }
        ((Some(IntrinsicId::Fill), _) | (_, "fill"), [value]) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".filled(");
            crate::expr::generate_expr_for_dest(codegen, &value.expr, Some(element), writer)?;
            writer.write(")");
        }
        ((Some(IntrinsicId::Create), _), [value, shape]) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".created(");
            crate::expr::generate_expr_for_dest(codegen, &value.expr, Some(element), writer)?;
            writer.write(", ");
            generate_expr(codegen, &shape.expr, writer)?;
            writer.write(")");
        }
        ((Some(IntrinsicId::Flatten), _), []) => {
            // The flat cells themselves: a rank-one tensor is already its
            // element array.
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".data");
        }
        ((Some(IntrinsicId::Mean), _), []) => {
            let (swift, convert) = match codegen.ty(element) {
                Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32) => {
                    ("Float", false)
                }
                Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64)
                | Type::Primitive(Primitive::Float) => ("Double", false),
                Type::Primitive(Primitive::Int) => ("Double", true),
                Type::SizedNumeric(Primitive::Int, width) if width.integer_range().is_some() => {
                    ("Double", true)
                }
                _ => return Err(not_yet("Tensor")),
            };
            let mut body = CodeWriter::new();
            body.write("let _fabmean = ");
            generate_narrowed_use_expr(codegen, receiver, &mut body)?;
            if convert {
                body.write("; return _fabmean.data.reduce(Double(0)) { $0 + Double($1) } / Double(_fabmean.data.count)");
            } else {
                body.write(&format!(
                    "; return _fabmean.data.reduce({swift}(0), +) / {swift}(_fabmean.data.count)"
                ));
            }
            super::control::write_effect_propagating_iife(swift, &body.finish(), writer);
        }
        ((Some(IntrinsicId::Max), _), []) => {
            write_whole_tensor_extremum(codegen, receiver, element, true, writer)?;
        }
        ((Some(IntrinsicId::Min), _), []) => {
            write_whole_tensor_extremum(codegen, receiver, element, false, writer)?;
        }
        _ => return Err(not_yet("Tensor")),
    }
    Ok(())
}

/// Emit a storage-preserving tensor copy. Bind both operands once, in source
/// evaluation order, and let the runtime carrier copy values into the existing
/// target allocation so aliases continue to observe the write.
///
/// # Errors
///
/// Returns a named Tensor codegen error when either operand is not a tensor or
/// their element types differ, and propagates any error from operand emission.
pub(super) fn generate_tensor_copy_into(
    codegen: &SwiftCodegen<'_>,
    target: &HirExpression,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(target_element) = tensor_element_type(codegen, target.ty) else {
        return Err(not_yet("Tensor"));
    };
    let Some(source_element) = tensor_element_type(codegen, source.ty) else {
        return Err(not_yet("Tensor"));
    };
    if !codegen.types.equals(target_element, source_element) {
        return Err(not_yet("Tensor"));
    }

    let try_prefix = codegen.at_read_try();
    let unhandled = try_prefix == "try! ";
    // `faberFail` is referenced on both paths, so the helper must ship even
    // when a failable caller takes the `try` branch rather than `try!`.
    codegen.uses_trap_helpers.set(true);
    if unhandled {
        codegen.uses_try_bang.set(true);
        writer.write("faberTryBang { try (");
    } else {
        writer.write(try_prefix);
        writer.write("(");
    }
    writer.write("{ () throws -> Void in let _fabtarget = ");
    codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
        generate_narrowed_use_expr(codegen, target, writer)?;
        writer.write("; let _fabsource = ");
        generate_expr(codegen, source, writer)
    })?;
    writer.write("; let _fabresult = _fabtarget.writeValues(_fabsource); if case .failure(let _faberror) = _fabresult { faberFail(_faberror, 70) }; return () })()");
    if unhandled {
        writer.write(" }");
    }
    Ok(())
}

/// Element type of a homogeneous Swift array-backed Faber collection.
fn array_element_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> Option<TypeId> {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::Queue(element)
            | Type::Stack(element) => return Some(*element),
            _ => return None,
        }
    }
}

/// Emit one array literal element, using the contextual union case when
/// the collection's element carrier is a synthesized sum type.
fn generate_array_element(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    element_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(element_ty) = element_ty
        && (super::is_value_union_type(codegen, element_ty)
            || super::bounded_string::is_bounded(codegen, element_ty))
    {
        generate_expr_for_dest(codegen, expr, Some(element_ty), writer)
    } else {
        generate_expr(codegen, expr, writer)
    }
}

fn unresolved_array_shape() -> CodegenError {
    CodegenError {
        message: "unresolved shape inference hole reached Swift codegen".to_owned(),
        args: vec![DiagnosticArg::new(
            "issue",
            "swift_shape_inference_hole_unresolved",
        )],
    }
}

/// Emit an array literal as Swift `[elem, ...]`.
pub(super) fn generate_array_expr(
    codegen: &SwiftCodegen<'_>,
    elements: &[HirArrayElement],
    array_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_ty = array_ty.and_then(|ty| array_element_type(codegen, ty));
    let needs_spread = elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Spread(_)));

    if needs_spread {
        return generate_spread_array_expr(codegen, elements, element_ty, writer);
    }

    writer.write("[");
    for (i, element) in elements.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        match element {
            HirArrayElement::Expr(expr) => {
                generate_array_element(codegen, expr, element_ty, writer)?;
            }
            HirArrayElement::Spread(_) => {
                // Handled by spread-aware path above; unreachable here.
                return Err(CodegenError {
                    message: "spread in array literal requires Swift concatenation".to_owned(),
                    args: vec![],
                });
            }
            HirArrayElement::Infer(_) => {
                return Err(unresolved_array_shape());
            }
        }
    }
    writer.write("]");
    Ok(())
}

/// Emit an array literal with spread using Swift array concatenation.
///
/// Swift does not have a spread operator for array literals. We interleave
/// non-spread groups (emitted as array literals) with spread elements
/// (emitted directly) using `+` concatenation, preserving source order.
fn generate_spread_array_expr(
    codegen: &SwiftCodegen<'_>,
    elements: &[HirArrayElement],
    element_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Partition into alternating groups of [non-spread, spread, non-spread, ...].
    // Each group is either `Group::Base(Vec<&HirExpression>)` or `Group::Spread(&HirExpression)`.
    enum Group<'a> {
        Base(Vec<&'a HirExpression>),
        Spread(&'a HirExpression),
    }

    let mut groups: Vec<Group<'_>> = Vec::new();
    let mut current_base: Vec<&HirExpression> = Vec::new();

    for element in elements {
        match element {
            HirArrayElement::Expr(expr) => current_base.push(expr),
            HirArrayElement::Spread(spread_expr) => {
                if !current_base.is_empty() {
                    groups.push(Group::Base(std::mem::take(&mut current_base)));
                }
                groups.push(Group::Spread(spread_expr));
            }
            HirArrayElement::Infer(_) => {
                return Err(unresolved_array_shape());
            }
        }
    }
    if !current_base.is_empty() {
        groups.push(Group::Base(current_base));
    }

    // Emit groups concatenated with +.
    let mut first = true;
    for group in &groups {
        if !first {
            writer.write(" + ");
        }
        first = false;

        match group {
            Group::Base(exprs) => {
                writer.write("[");
                for (i, expr) in exprs.iter().enumerate() {
                    if i > 0 {
                        writer.write(", ");
                    }
                    generate_array_element(codegen, expr, element_ty, writer)?;
                }
                writer.write("]");
            }
            Group::Spread(spread_expr) => {
                generate_expr(codegen, spread_expr, writer)?;
            }
        }
    }
    Ok(())
}

/// Emit a tuple construction as a Swift tuple, `(a, b)`.
///
/// Swift infers each position from the tuple type the context supplies, the
/// way a list literal takes its element type.
pub(super) fn generate_tuple_expr(
    codegen: &SwiftCodegen<'_>,
    elements: &[HirExpression],
    ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let slots = ty.and_then(|ty| match codegen.ty(peel_collection_type(codegen, ty)) {
        Type::Tuple(slots) => Some(slots.as_slice()),
        _ => None,
    });
    writer.write("(");
    for (idx, element) in elements.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        let destination = slots.and_then(|slots| slots.get(idx)).copied();
        super::bounded_string::write_typed_value(codegen, element, destination, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// The constant position and tuple arity of a tuple read, `t[1]` or `pair.gw`
/// (the label is presentation data; lowering rewrote it to the same constant
/// index).
pub(super) fn tuple_position(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Option<(u64, usize)> {
    let mut ty = object.ty?;
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    let Type::Tuple(elements) = codegen.types.get(ty) else {
        return None;
    };
    match &index.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(position)) => {
            Some((*position, elements.len()))
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IndexAccess {
    Read,
    AssignTarget,
    MutateTarget,
}

/// Emit a receiver expression in a mutating context (e.g. `m["k"].append(2)`).
///
/// WHY: a plain map index read unwraps through a closure, which returns an
/// immutable rvalue in Swift. Mutating receivers must preserve lvalue access
/// through `.faberMapValue` (`_modify`) so value-type containers inside maps
/// mutate in-place.
pub(super) fn generate_mutating_receiver_expr(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Index(object, index) => generate_index_with(
            codegen,
            object,
            index,
            expr.ty,
            IndexAccess::MutateTarget,
            writer,
        ),
        HirExpressionKind::Field(object, field) => {
            generate_mutating_receiver_expr(codegen, object, writer)?;
            writer.write(".");
            writer.write(&crate::ident::swift_ident(codegen.resolve_symbol(*field)));
            Ok(())
        }
        HirExpressionKind::NonNull(inner, _) => {
            generate_mutating_receiver_expr(codegen, inner, writer)?;
            codegen.uses_trap_helpers.set(true);
            writer.write(".faberUnwrapped");
            Ok(())
        }
        _ => generate_narrowed_use_expr(codegen, expr, writer),
    }
}

/// Emit an index/subscript expression: `object[index]`.
///
/// When the index is a range (`Intervallum`), emits a checked window copy
/// so the result is `[T]`, not `ArraySlice<T>`.
pub(super) fn generate_index_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_index_with(codegen, object, index, result_ty, IndexAccess::Read, writer)
}

/// Emit an index expression as an assignable place.
///
/// WHY: a map read of a non-optional value unwraps through a closure
/// ([`generate_index_expr`]), which Swift cannot assign through. A store
/// target keeps the plain subscript.
pub(super) fn generate_index_place_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_index_with(
        codegen,
        object,
        index,
        None,
        IndexAccess::AssignTarget,
        writer,
    )
}

/// The carrier type of an index receiver, with aliases and the `own`/`ref`/`mut`
/// access marker peeled.
///
/// WHY: a marked parameter (`own text s`) is `Type::Ref(_, text)`; matching
/// the raw type misses the text/ascii/map branches and emits a plain
/// subscript that swiftc rejects (String) or that yields an Optional (map).
fn peeled_object_type<'a>(
    codegen: &'a SwiftCodegen<'_>,
    object: &HirExpression,
) -> Option<&'a Type> {
    object
        .ty
        .map(|ty| codegen.types.get(codegen.types.peel_access_marker(ty).1))
}

/// Whether `object` is a Swift `Array` (`list<T>` or `list<T, size N>`) whose
/// subscript should use the bounds-checked `faberChecked:` helper.
pub(super) fn is_checked_array_object(codegen: &SwiftCodegen<'_>, object: &HirExpression) -> bool {
    matches!(
        peeled_object_type(codegen, object),
        Some(Type::Array(_) | Type::BoundedArray { .. })
    )
}

fn generate_index_with(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    result_ty: Option<radix_types::TypeId>,
    access: IndexAccess,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let object_ty = peeled_object_type(codegen, object);
    if matrix_type_parts(codegen, object.ty).is_some() {
        if access == IndexAccess::Read {
            generate_narrowed_use_expr(codegen, object, writer)?;
        } else {
            generate_mutating_receiver_expr(codegen, object, writer)?;
        }
        writer.write("[");
        write_tensor_indices(codegen, index, writer)?;
        writer.write("]");
        return Ok(());
    }

    if matches!(object_ty, Some(Type::Tensor(_, _))) {
        if matches!(index.kind, HirExpressionKind::Range { .. }) {
            return Err(CodegenError::not_yet(
                "tensor range indexing requires a shared strided view, which the Swift tensor carrier does not have",
                vec![DiagnosticArg::new("issue", "swift_tensor_view_unsupported")],
            ));
        }
        if access != IndexAccess::Read {
            return Err(not_yet("Tensor"));
        }
        return write_tensor_checked_read(codegen, object, index, false, writer);
    }

    // Detect slice ranges and delegate to the dedicated slice emitter.
    if let HirExpressionKind::Range {
        start,
        end,
        step: None,
        kind,
        ..
    } = &index.kind
    {
        let inclusive = matches!(kind, HirRangeKind::Inclusive);
        if matches!(
            object_ty,
            Some(Type::Primitive(Primitive::String) | Type::BoundedString { .. })
        ) {
            return generate_textus_window_expr(
                codegen, object, start, end, None, inclusive, writer,
            );
        }
        return generate_slice_expr(codegen, object, start, end, inclusive, writer);
    }

    // A stepped text range `text[a‥b step n]` is a `String` of every n-th
    // scalar of the window. Swift `String` has no range subscript, so it
    // never takes the generic subscript path below.
    if let HirExpressionKind::Range {
        start,
        end,
        step: Some(step),
        kind,
        ..
    } = &index.kind
        && matches!(
            object_ty,
            Some(Type::Primitive(Primitive::String) | Type::BoundedString { .. })
        )
    {
        let inclusive = matches!(kind, HirRangeKind::Inclusive);
        return generate_textus_window_expr(
            codegen,
            object,
            start,
            end,
            Some(step),
            inclusive,
            writer,
        );
    }

    // A stepped list window `xs[a‥b step n]` strides the slice. Swift has no
    // `Array` subscript taking a `StrideTo`, so the window is built element by
    // element, mirroring the stepped text window. Any other stepped
    // receiver fails closed by name rather than emitting a Swift subscript
    // that does not compile (and never a silent step-1).
    if let HirExpressionKind::Range {
        start,
        end,
        step: Some(step),
        kind,
        ..
    } = &index.kind
    {
        let inclusive = matches!(kind, HirRangeKind::Inclusive);
        return generate_lista_window_expr(codegen, object, start, end, step, inclusive, writer);
    }

    // Textus/ascii scalar index: single-character ascii values, not the
    // generic native subscript (Swift `String` has no integer subscript, and
    // the ascii `[UInt8]` subscript would return a bare byte). A range index
    // is handled by the window branches above, never here.
    if access == IndexAccess::Read && !matches!(index.kind, HirExpressionKind::Range { .. }) {
        // The typechecker re-annotates the node with the destination's
        // expected type, so a node typed `text` means the value lands in a
        // `string` cell and is emitted as a Swift `String`, not the
        // `ascii<1>` byte carrier.
        // WHY: a bounded `string<N>` is the same Swift `String` carrier and a
        // bounded `ascii<N>` the same `[UInt8]` carrier as the bare types, so a
        // scalar read on either must take the helper below: the native
        // subscript yields a `Character` (text) or a bare `UInt8` (ascii),
        // neither of which is the `Unicode.Scalar` the read is typed as.
        let as_text = result_ty.is_some_and(|ty| {
            matches!(
                codegen.types.get(ty),
                Type::Primitive(Primitive::String) | Type::BoundedString { .. }
            )
        });
        if matches!(
            object_ty,
            Some(Type::Primitive(Primitive::String) | Type::BoundedString { .. })
        ) {
            return generate_textus_scalar_index_expr(codegen, object, index, as_text, writer);
        }
        if matches!(
            object_ty,
            Some(Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. })
        ) {
            if as_text {
                writer.write("String(");
            }
            generate_ascii_scalar_index_expr(codegen, object, index, writer)?;
            if as_text {
                writer.write(")");
            }
            return Ok(());
        }
    }

    // A Swift tuple has no subscript: a position is a member, `t.0`. A
    // singleton tuple is represented by its element, so its only valid
    // position (zero) reads the value directly rather than emitting `.0`.
    if let Some((position, arity)) = tuple_position(codegen, object, index) {
        if access == IndexAccess::Read {
            generate_narrowed_use_expr(codegen, object, writer)?;
        } else {
            generate_mutating_receiver_expr(codegen, object, writer)?;
        }
        if arity != 1 || position != 0 {
            writer.write(&format!(".{position}"));
        }
        return Ok(());
    }

    if access == IndexAccess::Read && map_read_unwraps(codegen, object, result_ty) {
        return generate_map_trap_read_expr(codegen, object, index, writer);
    }

    let checked_array = is_checked_array_object(codegen, object);
    if access == IndexAccess::Read {
        generate_narrowed_use_expr(codegen, object, writer)?;
    } else {
        generate_mutating_receiver_expr(codegen, object, writer)?;
    }
    writer.write("[");
    if checked_array {
        codegen.uses_trap_helpers.set(true);
        writer.write("faberChecked: ");
    }
    super::exact::generate_index_operand(codegen, object, index, writer)?;
    writer.write("]");
    if access == IndexAccess::MutateTarget && map_read_unwraps(codegen, object, result_ty) {
        codegen.uses_trap_helpers.set(true);
        writer.write(".faberMapValue");
    }
    Ok(())
}

/// Whether a map index read yields a non-optional value in Faber.
///
/// WHY: Swift's dictionary subscript always returns `V?`, but a plain `tabula`
/// read of a non-optional value type is a `V`. A read whose Faber result type
/// is already optional (`map<_, T ∪ none>`, or an optional-typed index) keeps
/// the subscript's `Optional` unchanged.
pub(super) fn map_read_unwraps(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    result_ty: Option<radix_types::TypeId>,
) -> bool {
    let Some(Type::Map(_, value_ty)) = peeled_object_type(codegen, object) else {
        return false;
    };
    let read_ty = result_ty.unwrap_or(*value_ty);
    !matches!(codegen.types.get(read_ty), Type::Option(_))
}

/// Trap message for a plain `tabula` read of an absent key. This is the
/// spelling the Rust, Go and TypeScript backends use for the same read.
const MAP_MISSING_KEY_TRAP: &str = "map missing key";

/// Emit a plain `tabula` read of a non-optional value as an unwrap that traps
/// with a message on a missing key.
fn generate_map_trap_read_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ guard let ");
    writer.write(MAP_READ_VALUE_TEMP);
    writer.write(" = ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("[");
    super::exact::generate_index_operand(codegen, object, index, writer)?;
    writer.write("] else { faberFail(\"");
    writer.write(MAP_MISSING_KEY_TRAP);
    writer.write("\", 70) }; return ");
    writer.write(MAP_READ_VALUE_TEMP);
    writer.write(" })()");
    Ok(())
}

/// Emit a scalar index on a `text` value in Swift.
///
/// WHY: `text[i]` is the i-th Unicode scalar value as a one-character
/// value, like the MIR runner. On the Swift surface that carrier is a
/// `[UInt8]`, so a non-ASCII scalar is its UTF-8 bytes (consumers decode with
/// `String(decoding:as:)`). `unicodeScalars` yields the code point at the
/// position. A negative index and an index past the end have distinct trap
/// text. `as_text` emits the one-character `String` for a `string` destination
/// instead of the `[UInt8]` carrier.
fn generate_textus_scalar_index_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    as_text: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ let ");
    writer.write(SCALAR_RECEIVER_TEMP);
    writer.write(" = ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("; let ");
    writer.write(SCALAR_INDEX_TEMP);
    writer.write(" = ");
    super::exact::generate_index_operand(codegen, object, index, writer)?;
    writer.write("; if ");
    writer.write(SCALAR_INDEX_TEMP);
    writer.write(" < 0 { faberFail(\"");
    writer.write(radix_runtime_contract::trap::text::NEGATIVE_INDEX);
    writer.write("\", 70) }; let ");
    writer.write(SCALAR_CHARS_TEMP);
    writer.write(" = ");
    writer.write(SCALAR_RECEIVER_TEMP);
    writer.write(".unicodeScalars; guard let _fabpos = ");
    writer.write(SCALAR_CHARS_TEMP);
    writer.write(".index(");
    writer.write(SCALAR_CHARS_TEMP);
    writer.write(".startIndex, offsetBy: ");
    writer.write(SCALAR_INDEX_TEMP);
    writer.write(", limitedBy: ");
    writer.write(SCALAR_CHARS_TEMP);
    writer.write(".endIndex), _fabpos < ");
    writer.write(SCALAR_CHARS_TEMP);
    writer.write(".endIndex else { faberFail(\"");
    writer.write(radix_runtime_contract::trap::text::TEXT_INDEX_OUT_OF_BOUNDS);
    writer.write("\", 70) }; let ");
    writer.write(SCALAR_VALUE_TEMP);
    writer.write(" = ");
    writer.write(SCALAR_CHARS_TEMP);
    writer.write("[_fabpos]; return ");
    if as_text {
        // The cell is a `string`: the scalar is the one-character String.
        writer.write("String(");
        writer.write(SCALAR_VALUE_TEMP);
        writer.write(")");
    } else {
        writer.write(SCALAR_VALUE_TEMP);
    }
    writer.write(" })()");
    Ok(())
}

/// Emit a scalar index on an `ascii` value in Swift.
///
/// WHY: `ascii` is `[UInt8]` on the Swift surface, so `ascii[i]` returns the
/// byte as one `Unicode.Scalar` (`littera`, D10.3). Every byte is an ASCII
/// character, so no non-ASCII check is needed; OOB traps via `faberFail`,
/// mirroring the `"ascii index trap"` spelling of the sibling backends.
fn generate_ascii_scalar_index_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ let ");
    writer.write(SCALAR_RECEIVER_TEMP);
    writer.write(" = ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("; let ");
    writer.write(SCALAR_INDEX_TEMP);
    writer.write(" = ");
    super::exact::generate_index_operand(codegen, object, index, writer)?;
    writer.write("; if ");
    writer.write(SCALAR_INDEX_TEMP);
    writer.write(" < 0 || ");
    writer.write(SCALAR_INDEX_TEMP);
    writer.write(" >= ");
    writer.write(SCALAR_RECEIVER_TEMP);
    writer.write(".count { faberFail(\"ascii index trap\", 70) }; return Unicode.Scalar(");
    writer.write(SCALAR_RECEIVER_TEMP);
    writer.write("[");
    writer.write(SCALAR_INDEX_TEMP);
    writer.write("]) })()");
    Ok(())
}

/// Emit a typed literal construction through Verte.
///
/// Handles:
/// - `list<T>` / `[T]` → Swift array literal
/// - `tabula<K,V>` / `[K:V]` → Swift dictionary literal
/// - `copia<T>` / `Set<T>` → Swift `Set([...])`
///
/// When `entries` is `None`, the Verte is a plain type-ascription
/// (`<expr> ∷ <type>`); the source expression is emitted unchanged because the
/// target type is carried by the surrounding annotation or the receiver type.
pub(super) fn generate_verte_expr(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    entries: Option<&[HirObjectField]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // An explicitly parameterised constructor (`Cista<int> { … }`) carries the
    // applied struct as the cast target: construct it like the bare struct,
    // spelling the applied type (`Cista<Int>(item: 7)`).
    let applied_struct = match codegen.types.get(target) {
        Type::Applied(base, _) if entries.is_some() => match codegen.types.get(*base) {
            Type::Struct(def_id) => Some(*def_id),
            _ => None,
        },
        _ => None,
    };
    let struct_def = match codegen.types.get(target) {
        Type::Struct(def_id) => Some(*def_id),
        _ => applied_struct,
    };
    match codegen.types.get(target) {
        Type::Array(elem) => {
            // Array literal: [a, b, c]
            if let Some(fields) = entries {
                write_array_from_fields(codegen, fields, *elem, writer)?;
            } else {
                generate_expr(codegen, source, writer)?;
            }
        }
        Type::Map(_, value) => {
            // Dictionary literal: [k1: v1, k2: v2]
            if let Some(fields) = entries {
                write_dict_from_fields(codegen, fields, *value, writer)?;
            } else {
                generate_expr(codegen, source, writer)?;
            }
        }
        Type::Set(_) => {
            // Set literal: Set([e1, e2, ...])
            writer.write("Set(");
            if let Some(fields) = entries {
                write_set_from_fields(codegen, fields, writer)?;
            } else {
                generate_expr(codegen, source, writer)?;
            }
            writer.write(")");
        }
        Type::Struct(_) | Type::Applied(..) if struct_def.is_some() => {
            let Some(def_id) = &struct_def else {
                generate_expr(codegen, source, writer)?;
                return Ok(());
            };
            // Struct literal: TypeName(field1: value1, ...)
            // Include all fields, using explicit values where provided and
            // default initializers from the HIR for omitted fields.
            // Spread syntax is not supported in Swift struct initializers.
            let Some(fields) = entries else {
                // Type-ascription of an existing struct value: emit the source.
                generate_expr(codegen, source, writer)?;
                return Ok(());
            };
            if let Some(update_source) = fields.iter().find_map(|f| match &f.key {
                HirObjectKey::Spread(update_source) => Some(update_source),
                _ => None,
            }) {
                // An applied struct (`Cista<int> { … } from c`) spells its
                // type arguments: a bare generic name is not a Swift type.
                let type_name = if applied_struct.is_some() {
                    type_to_swift(codegen, target)?
                } else {
                    codegen.qualified_nominal_name(*def_id)
                };
                return write_struct_update(
                    codegen,
                    *def_id,
                    Some(target),
                    &type_name,
                    fields,
                    update_source,
                    false,
                    writer,
                );
            }
            let type_name = if applied_struct.is_some() {
                type_to_swift(codegen, target)?
            } else {
                codegen.qualified_nominal_name(*def_id)
            };
            let instance_fields = codegen.struct_instance_fields(*def_id);
            let sizes = crate::nominal_size::construction_sizes(codegen, *def_id, Some(target))?;
            let named = fields
                .iter()
                .map(|field| match (&field.key, &field.value) {
                    (HirObjectKey::Ident(name) | HirObjectKey::String(name), Some(value)) => {
                        Some((*name, value))
                    }
                    _ => None,
                })
                .collect::<Option<Vec<_>>>();
            if let Some(named) = named
                && write_reordered_struct(
                    codegen,
                    *def_id,
                    &type_name,
                    &named,
                    instance_fields,
                    applied_struct.is_some() || !codegen.generic_genus(*def_id),
                    &sizes,
                    writer,
                )?
            {
                // Written-order evaluation is preserved by the closure.
            } else {
                writer.write(&type_name);
                write_struct_field_entries(
                    codegen,
                    *def_id,
                    fields,
                    instance_fields,
                    &sizes,
                    writer,
                )?;
            }
        }
        Type::Record(record_fields) => {
            // Record literal: the named carrier's memberwise initializer.
            // `prepare_record_type_names` names every solved structural record,
            // so `type_to_swift` spells the `__FaberRecordN` carrier declared
            // in the same unit. A bare type-ascription (no entries) emits its
            // source expression unchanged. A spread entry is the
            // copy-with-changes source: omitted labels read from it, which for
            // a Swift struct copies the value and leaves the source unchanged.
            if let Some(fields) = entries {
                if let Some(update_source) = fields.iter().find_map(|f| match &f.key {
                    HirObjectKey::Spread(update_source) => Some(update_source),
                    _ => None,
                }) {
                    return write_record_update(
                        codegen,
                        target,
                        record_fields,
                        fields,
                        update_source,
                        writer,
                    );
                }
                write_record_literal(codegen, target, record_fields, fields, writer)?;
            } else {
                generate_expr(codegen, source, writer)?;
            }
        }
        Type::Matrix(_, _) => {
            if entries.is_some() {
                return Err(not_yet("Matrix"));
            }
            if matrix_type_parts(codegen, source.ty).is_some() {
                generate_expr(codegen, source, writer)?;
            } else {
                generate_matrix_from_source(codegen, source, target, writer)?;
            }
        }
        _ => {
            if entries.is_some() {
                // Non-collection construction with fields — keep the existing
                // fail-closed contract (e.g. variant construction with fields).
                return Err(CodegenError::not_yet(
                    format!(
                        "Swift Verte lowering for {:?} is not yet implemented",
                        codegen.types.get(target)
                    ),
                    vec![],
                ));
            }
            // Plain type-ascription (`<expr> ∷ <type>`): emit the source, lifting only
            // when the destination is the unbounded integer carrier. A tensor
            // destination lifts its source by carrier: one that already spells the
            // same Swift carrier emits unchanged; an unresolved generic source
            // (`T`, trusted by the checker) becomes an explicit unchecked cast to
            // the carrier; a concrete source of another carrier has no Swift
            // spelling (it only fails swiftc), so it declines by name instead of
            // emitting a bare source that reaches the toolchain half-built.
            if crate::expr::inf::is_inf_type(codegen, target) {
                crate::expr::inf::write_inf_destination(codegen, source, writer)?;
            } else if is_tensor_type(codegen, target) {
                if ascription_source_spells_carrier(codegen, source, target)? {
                    generate_expr(codegen, source, writer)?;
                } else if ascription_source_is_type_param(codegen, source) {
                    writer.write("(");
                    generate_expr(codegen, source, writer)?;
                    writer.write(" as! ");
                    writer.write(&type_to_swift(codegen, target)?);
                    writer.write(")");
                } else {
                    return Err(not_yet("Tensor"));
                }
            } else {
                generate_expr(codegen, source, writer)?;
            }
        }
    }
    Ok(())
}

/// Emit an ordinary HIR struct construction, applying destination-aware
/// boxing to dynamic-value list members.
pub(super) fn generate_struct_expr(
    codegen: &SwiftCodegen<'_>,
    def_id: radix_hir::DefId,
    ty: Option<TypeId>,
    fields: &[(radix_lexer::Symbol, HirExpression)],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let type_name =
        if let Some(ty) = ty.filter(|ty| matches!(codegen.types.get(*ty), Type::Applied(..))) {
            type_to_swift(codegen, ty)?
        } else {
            codegen.qualified_nominal_name(def_id)
        };
    let instance_fields = codegen.struct_instance_fields(def_id);
    let sizes = crate::nominal_size::construction_sizes(codegen, def_id, ty)?;
    let named = fields
        .iter()
        .map(|(name, value)| (*name, value))
        .collect::<Vec<_>>();
    let annotate_return =
        !codegen.generic_genus(def_id) || type_name != codegen.qualified_nominal_name(def_id);
    if write_reordered_struct(
        codegen,
        def_id,
        &type_name,
        &named,
        instance_fields,
        annotate_return,
        &sizes,
        writer,
    )? {
        return Ok(());
    }
    writer.write(&type_name);
    writer.write("(");
    for (index, (name, value)) in fields.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(&codegen.resolve_ident(*name));
        writer.write(": ");
        let member = instance_fields
            .and_then(|members| members.iter().find(|(member, _, _)| member == name));
        let destination = member.map(|(_, ty, _)| *ty);
        let sponte = member.is_some_and(|(_, _, sponte)| *sponte);
        if codegen.is_boxed_field(def_id, *name) {
            if sponte {
                super::write_collection_box_expr_optional(codegen, value, destination, writer)?;
            } else {
                super::write_collection_box_expr(codegen, value, destination, writer)?;
            }
        } else {
            write_struct_field_value(codegen, value, destination, writer)?;
        }
    }
    crate::nominal_size::write_arguments(writer, !fields.is_empty(), sizes);
    writer.write(")");
    Ok(())
}

// Swift requires memberwise initializer arguments in declaration order, while
// Faber evaluates the authored fields in their written order.
fn write_reordered_struct(
    codegen: &SwiftCodegen<'_>,
    def_id: radix_hir::DefId,
    type_name: &str,
    fields: &[(radix_lexer::Symbol, &HirExpression)],
    instance_fields: Option<&[(radix_lexer::Symbol, TypeId, bool)]>,
    annotate_return: bool,
    sizes: &[(String, String)],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(members) = instance_fields else {
        return Ok(false);
    };
    let positions = fields
        .iter()
        .map(|(name, _)| members.iter().position(|(member, _, _)| member == name))
        .collect::<Option<Vec<_>>>();
    let Some(positions) = positions else {
        return Ok(false);
    };
    if positions.windows(2).all(|pair| pair[0] < pair[1]) {
        return Ok(false);
    }
    let mut body = CodeWriter::new();
    for (i, ((name, value), position)) in fields.iter().zip(&positions).enumerate() {
        let (_, ty, sponte) = members[*position];
        let is_boxed = codegen.is_boxed_field(def_id, *name);
        body.write(&format!("let __faber_field_{i}"));
        if !type_mentions_param(codegen, ty, 0) {
            let swift_ty = type_to_swift(codegen, ty)?;
            if is_boxed {
                body.write(&format!(
                    ": FaberRef<{swift_ty}>{}",
                    if sponte { "?" } else { "" }
                ));
            } else {
                body.write(&format!(": {swift_ty}{}", if sponte { "?" } else { "" }));
            }
        }
        body.write(" = ");
        if is_boxed {
            if sponte {
                super::write_collection_box_expr_optional(codegen, value, Some(ty), &mut body)?;
            } else {
                super::write_collection_box_expr(codegen, value, Some(ty), &mut body)?;
            }
        } else {
            write_struct_field_value(codegen, value, Some(ty), &mut body)?;
        }
        body.write("; ");
    }
    body.write(&format!("return {type_name}("));
    let mut first = true;
    for (position, (name, _, _)) in members.iter().enumerate() {
        if let Some(i) = positions.iter().position(|p| *p == position) {
            if !first {
                body.write(", ");
            }
            first = false;
            body.write(&format!(
                "{}: __faber_field_{i}",
                codegen.resolve_ident(*name)
            ));
        }
    }
    crate::nominal_size::write_arguments(&mut body, !first, sizes.iter().cloned());
    body.write(")");
    let body = body.finish();
    let (has_try, has_await) = swift_expr_escaping_effects(&body);
    if has_try {
        writer.write("try ");
    }
    if has_await {
        writer.write("await ");
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if has_try { " throws" } else { "" };
    // A bare generic nominal is not a Swift type; let the closure infer it
    // from its initializer and contextual result instead.
    let return_type = if annotate_return {
        format!(" -> {type_name}")
    } else {
        String::new()
    };
    writer.write(&format!(
        "{{ (){async_kw}{throws_kw}{return_type} in {body} }}()"
    ));
    Ok(true)
}

/// Emit a struct initializer's parenthesized field list.
fn write_struct_field_entries(
    codegen: &SwiftCodegen<'_>,
    def_id: radix_hir::DefId,
    fields: &[HirObjectField],
    instance_fields: Option<&[(radix_lexer::Symbol, TypeId, bool)]>,
    sizes: &[(String, String)],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        match &field.key {
            HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                writer.write(&codegen.resolve_ident(*name));
                writer.write(": ");
            }
            HirObjectKey::Computed(_) => {
                writer.write("_: ");
            }
            HirObjectKey::Spread(_) => {
                // Spread entries were routed to `write_struct_update` above.
                return Err(CodegenError {
                    message: "spread entry inside a struct initializer".to_owned(),
                    args: Vec::new(),
                });
            }
        }
        if let Some(value) = &field.value {
            let field_sym = match &field.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => Some(*name),
                _ => None,
            };
            let member = field_sym.and_then(|name| {
                instance_fields
                    .and_then(|members| members.iter().find(|(member, _, _)| *member == name))
            });
            let destination = member.map(|(_, ty, _)| *ty);
            let sponte = member.is_some_and(|(_, _, sponte)| *sponte);
            if field_sym.is_some_and(|name| codegen.is_boxed_field(def_id, name)) {
                if sponte {
                    super::write_collection_box_expr_optional(codegen, value, destination, writer)?;
                } else {
                    super::write_collection_box_expr(codegen, value, destination, writer)?;
                }
            } else {
                write_struct_field_value(codegen, value, destination, writer)?;
            }
        }
    }
    crate::nominal_size::write_arguments(writer, !fields.is_empty(), sizes.iter().cloned());
    writer.write(")");
    Ok(())
}

fn write_struct_field_value(
    codegen: &SwiftCodegen<'_>,
    value: &HirExpression,
    destination: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(destination) =
        destination.filter(|ty| super::bounded_string::is_bounded(codegen, *ty))
    {
        generate_expr_for_dest(codegen, value, Some(destination), writer)?;
    } else if let Some(destination) = destination.filter(|ty| is_valor_array(codegen, *ty)) {
        // Typed genera may have a list<valor> member initialized from a
        // statically typed list (the builtin forma capture is the important
        // case). Swift cannot convert `[String]` to `[FaberValor]` through an
        // initializer's contextual type.
        if let HirExpressionKind::Array(elements) = &value.kind {
            write_valor_array_literal(codegen, elements, destination, writer)?;
        } else if let Some(source) = value.ty.filter(|ty| is_array(codegen, *ty)) {
            if is_valor_array(codegen, source) {
                generate_expr(codegen, value, writer)?;
            } else {
                crate::expr::control::write_valor_box(codegen, value, Some(destination), writer)?;
            }
        } else {
            generate_expr(codegen, value, writer)?;
        }
    } else {
        generate_expr(codegen, value, writer)?;
    }
    Ok(())
}

fn is_array(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Array(_) | Type::BoundedArray { .. } => return true,
            _ => return false,
        }
    }
}

/// Whether `ty` is a `lista<valor>` carrier, including transparent aliases.
fn is_valor_array(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                let mut element = *element;
                loop {
                    match codegen.ty(element) {
                        Type::Alias(_, inner) | Type::Ref(_, inner) => element = *inner,
                        Type::Primitive(Primitive::Value) => return true,
                        _ => return false,
                    }
                }
            }
            _ => return false,
        }
    }
}

fn is_valor_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Value) => return true,
            _ => return false,
        }
    }
}

fn is_direct_valor(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let carrier_ty = match &expr.kind {
        // A use-site HIR type can widen a scalar path to `valor`, but the
        // stored Swift value still has the binding's declared carrier. Only
        // an actually stored valor can pass through without boxing.
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id).or(expr.ty),
        _ => expr.ty,
    };
    carrier_ty.is_some_and(|ty| is_valor_type(codegen, ty))
        && !matches!(
            expr.kind,
            HirExpressionKind::Literal(_)
                | HirExpressionKind::Array(_)
                | HirExpressionKind::Tuple(..)
                | HirExpressionKind::Struct(..)
                | HirExpressionKind::FormatCall(..)
        )
}

/// Emit one `lista<valor>` literal, boxing each constructed value but leaving
/// already dynamic values intact. A spread source is converted as a list.
fn write_valor_array_literal(
    codegen: &SwiftCodegen<'_>,
    elements: &[HirArrayElement],
    destination: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    enum Group<'a> {
        Base(Vec<&'a HirExpression>),
        Spread(&'a HirExpression),
    }
    let mut groups = Vec::new();
    let mut base = Vec::new();
    for element in elements {
        match element {
            HirArrayElement::Expr(expr) => base.push(expr),
            HirArrayElement::Spread(expr) => {
                if !base.is_empty() {
                    groups.push(Group::Base(std::mem::take(&mut base)));
                }
                groups.push(Group::Spread(expr));
            }
            HirArrayElement::Infer(_) => {
                return Err(unresolved_array_shape());
            }
        }
    }
    if !base.is_empty() {
        groups.push(Group::Base(base));
    }

    let mut first = true;
    for group in groups {
        if !first {
            writer.write(" + ");
        }
        first = false;
        match group {
            Group::Base(values) => {
                writer.write("[");
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        writer.write(", ");
                    }
                    if is_direct_valor(codegen, value) {
                        generate_expr(codegen, value, writer)?;
                    } else {
                        crate::expr::control::write_valor_box(codegen, value, None, writer)?;
                    }
                }
                writer.write("]");
            }
            Group::Spread(expr) => {
                if let HirExpressionKind::Array(elements) = &expr.kind {
                    write_valor_array_literal(codegen, elements, destination, writer)?;
                } else if expr.ty.is_some_and(|ty| is_valor_array(codegen, ty)) {
                    generate_expr(codegen, expr, writer)?;
                } else {
                    crate::expr::control::write_valor_box(
                        codegen,
                        expr,
                        Some(destination),
                        writer,
                    )?;
                }
            }
        }
    }
    if first {
        writer.write("[]");
    }
    Ok(())
}

/// Emit a structural record literal, evaluating out-of-order field expressions
/// in written order before passing them to the sorted memberwise initializer.
fn write_record_literal(
    codegen: &SwiftCodegen<'_>,
    target: radix_types::TypeId,
    record_fields: &handroll::FxHashMap<radix_lexer::Symbol, radix_types::TypeId>,
    fields: &[HirObjectField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let type_name = type_to_swift(codegen, target)?;
    if fields.is_empty() {
        writer.write(&type_name);
        writer.write("()");
        return Ok(());
    }
    let mut sorted_indices: Vec<usize> = (0..fields.len()).collect();
    sorted_indices.sort_by_key(|idx| match &fields[*idx].key {
        HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
            Some(codegen.resolve_symbol(*name))
        }
        HirObjectKey::Computed(_) | HirObjectKey::Spread(_) => None,
    });
    let already_sorted = sorted_indices.iter().enumerate().all(|(i, idx)| i == *idx);
    let written_labels: Vec<String> = fields
        .iter()
        .filter_map(|field| match &field.key {
            HirObjectKey::Ident(name) | HirObjectKey::String(name) => Some(
                super::literal::escape_swift_string(codegen.resolve_symbol(*name)),
            ),
            HirObjectKey::Computed(_) | HirObjectKey::Spread(_) => None,
        })
        .collect();
    let order_field = crate::types::record_order_field(codegen, record_fields);

    if already_sorted {
        writer.write(&type_name);
        writer.write("(");
        for (i, field) in fields.iter().enumerate() {
            if i > 0 {
                writer.write(", ");
            }
            let destination = match &field.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    writer.write(&codegen.resolve_ident(*name));
                    writer.write(": ");
                    record_fields.get(name).copied()
                }
                HirObjectKey::Computed(_) => {
                    writer.write("_: ");
                    None
                }
                HirObjectKey::Spread(_) => {
                    return Err(CodegenError {
                        message: "spread entry inside a struct initializer".to_owned(),
                        args: vec![],
                    });
                }
            };
            if let Some(value) = &field.value {
                write_struct_field_value(codegen, value, destination, writer)?;
            }
        }
        if !written_labels.is_empty() {
            writer.write(&format!(", {order_field}: [{}]", written_labels.join(", ")));
        }
        writer.write(")");
        return Ok(());
    }

    let base = radix_codegen_shared::hygiene::UPDATE_BASE;
    let mut body_writer = CodeWriter::new();
    let mut temps: Vec<String> = Vec::with_capacity(fields.len());
    for (i, field) in fields.iter().enumerate() {
        let temp = format!("{base}_rec_{i}");
        let field_ty = match &field.key {
            HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                record_fields.get(name).copied()
            }
            _ => None,
        };
        if let Some(ty) = field_ty {
            body_writer.write(&format!("let {temp}: {} = ", type_to_swift(codegen, ty)?));
        } else {
            body_writer.write(&format!("let {temp} = "));
        }
        if let Some(value) = &field.value {
            write_struct_field_value(codegen, value, field_ty, &mut body_writer)?;
        }
        body_writer.write("; ");
        temps.push(temp);
    }
    let body = body_writer.finish();
    let (has_try, has_await) = swift_expr_escaping_effects(&body);
    match (has_try, has_await) {
        (true, true) => writer.write("try await "),
        (true, false) => writer.write("try "),
        (false, true) => writer.write("await "),
        (false, false) => {}
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if has_try { " throws" } else { "" };
    writer.write(&format!("({{ (){async_kw}{throws_kw} -> {type_name} in "));
    writer.write(&body);
    writer.write(&format!("return {type_name}("));
    for (i, idx) in sorted_indices.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        match &fields[*idx].key {
            HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                writer.write(&codegen.resolve_ident(*name));
                writer.write(": ");
            }
            HirObjectKey::Computed(_) => {
                writer.write("_: ");
            }
            HirObjectKey::Spread(_) => {
                return Err(CodegenError {
                    message: "spread entry inside a struct initializer".to_owned(),
                    args: vec![],
                });
            }
        }
        writer.write(&temps[*idx]);
    }
    if !written_labels.is_empty() {
        writer.write(&format!(", {order_field}: [{}]", written_labels.join(", ")));
    }
    writer.write(") })()");
    Ok(())
}

fn is_standalone_swift_keyword(bytes: &[u8], pos: usize, kw: &[u8]) -> bool {
    bytes[pos..].starts_with(kw)
        && (pos == 0 || (!bytes[pos - 1].is_ascii_alphanumeric() && bytes[pos - 1] != b'_'))
        && matches!(
            bytes.get(pos + kw.len()).copied(),
            Some(b' ' | b'\t' | b'\n' | b'\r' | b'(')
        )
}

fn is_handled_try_len(bytes: &[u8], pos: usize) -> Option<usize> {
    if !bytes[pos..].starts_with(b"try") {
        return None;
    }
    if pos > 0 && (bytes[pos - 1].is_ascii_alphanumeric() || bytes[pos - 1] == b'_') {
        return None;
    }
    let mut j = pos + 3;
    while matches!(bytes.get(j).copied(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
        j += 1;
    }
    if matches!(bytes.get(j).copied(), Some(b'?' | b'!')) {
        Some(j + 1 - pos)
    } else {
        None
    }
}

/// How a `{` relates to effects that escape the surrounding closure.
enum BraceEffect {
    /// `for` / `if` / uncaught `do` / `catch`: both `try` and `await` stay visible.
    Visible,
    /// Nested closure or `defer`: both effects stay inside.
    Opaque,
    /// `do` with a `catch`: errors are handled here, suspension still escapes.
    HandlesTry,
}

/// Classifies the `{` at `open` by its statement header. The header walk is
/// region-aware (see `code_region_ids`), so delimiters inside string literals
/// or comments never count as header syntax.
fn brace_effect(bytes: &[u8], regions: &[u32], parents: &[u32], open: usize) -> BraceEffect {
    match header_control_keyword(bytes, regions, parents, open) {
        Some("for" | "while" | "if" | "else" | "switch" | "repeat" | "guard" | "catch") => {
            BraceEffect::Visible
        }
        Some("do") if do_brace_has_catch(bytes, open) => BraceEffect::HandlesTry,
        Some("do") => BraceEffect::Visible,
        // `defer`, closures, and any brace we cannot attribute to a statement.
        _ => BraceEffect::Opaque,
    }
}

/// Lexical code-region id for each byte. `0` is string text or a comment.
/// Top-level code is region `1`. Each `\(` … `)` interpolation is its own
/// region so a header walk cannot leave a closure through a string, while
/// delimiters inside a literal still do not count in the surrounding region.
/// The second vector maps each region id to its parent region (`0` for the
/// top level): an interpolation's parent is the code region holding its
/// string, so a header walk can skip a complete descendant interpolation
/// yet still stop when crossing from an interpolation back to an ancestor.
fn code_region_ids(bytes: &[u8]) -> (Vec<u32>, Vec<u32>) {
    #[derive(Clone, Copy)]
    enum Mode {
        Code(u32),
        String(u32),
        Interp { depth: usize, id: u32 },
        LineComment,
        BlockComment { depth: usize },
    }

    fn active_id(stack: &[Mode]) -> u32 {
        match stack.last() {
            Some(Mode::Code(id) | Mode::Interp { id, .. }) => *id,
            _ => 0,
        }
    }

    let mut ids = vec![0u32; bytes.len()];
    // Indexed by region id; slot 0 (literal/comment) and slot 1 (top-level
    // code) have no parent.
    let mut parents = vec![0u32; 2];
    let mut stack = vec![Mode::Code(1)];
    let mut next_id = 2u32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match stack.last().copied() {
            Some(Mode::LineComment) => {
                if b == b'\n' {
                    stack.pop();
                    ids[i] = active_id(&stack);
                }
                i += 1;
            }
            Some(Mode::BlockComment { depth }) => {
                if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    if let Some(Mode::BlockComment { depth }) = stack.last_mut() {
                        *depth += 1;
                    }
                    i += 2;
                } else if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    if depth == 1 {
                        stack.pop();
                    } else if let Some(Mode::BlockComment { depth }) = stack.last_mut() {
                        *depth -= 1;
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            Some(Mode::String(parent)) => {
                if b == b'\\' {
                    if bytes.get(i + 1) == Some(&b'(') {
                        let id = next_id;
                        next_id += 1;
                        parents.push(parent);
                        stack.push(Mode::Interp { depth: 1, id });
                    }
                    i += 2;
                } else if b == b'"' {
                    stack.pop();
                    i += 1;
                } else {
                    i += 1;
                }
            }
            Some(Mode::Interp { depth, id }) => {
                if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
                    stack.push(Mode::LineComment);
                    i += 2;
                } else if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    stack.push(Mode::BlockComment { depth: 1 });
                    i += 2;
                } else if b == b'"' {
                    stack.push(Mode::String(id));
                    i += 1;
                } else if b == b'(' {
                    if let Some(Mode::Interp { depth, .. }) = stack.last_mut() {
                        *depth += 1;
                    }
                    ids[i] = id;
                    i += 1;
                } else if b == b')' {
                    if depth == 1 {
                        stack.pop();
                    } else if let Some(Mode::Interp { depth, .. }) = stack.last_mut() {
                        *depth -= 1;
                        ids[i] = id;
                    }
                    i += 1;
                } else {
                    ids[i] = id;
                    i += 1;
                }
            }
            Some(Mode::Code(id)) => {
                if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
                    stack.push(Mode::LineComment);
                    i += 2;
                } else if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    stack.push(Mode::BlockComment { depth: 1 });
                    i += 2;
                } else if b == b'"' {
                    stack.push(Mode::String(id));
                    i += 1;
                } else {
                    ids[i] = id;
                    i += 1;
                }
            }
            None => break,
        }
    }
    (ids, parents)
}

/// Whether `id` is nested inside `ancestor` through interpolation parents.
/// Parents always hold smaller ids, so the chain reaches `0`.
fn region_is_descendant(id: u32, ancestor: u32, parents: &[u32]) -> bool {
    let mut cur = id;
    while cur != 0 {
        if cur == ancestor {
            return true;
        }
        cur = parents.get(cur as usize).copied().unwrap_or(0);
    }
    false
}

/// Control keyword that introduces the statement whose body opens at `open`.
///
/// Assignment (`let f = { … }`, trailing closures) stays `None` so the brace
/// is treated as a closure. `while let x = y {` still sees `while`.
fn header_control_keyword(
    bytes: &[u8],
    regions: &[u32],
    parents: &[u32],
    open: usize,
) -> Option<&'static str> {
    let region = regions.get(open).copied().unwrap_or(0);
    if region == 0 {
        return None;
    }
    let mut i = open;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut saw_assign = false;
    while i > 0 {
        i -= 1;
        let here = regions.get(i).copied().unwrap_or(0);
        // Literal text and comments are not delimiters. A descendant
        // interpolation region is a complete `\( … )` segment of this
        // header: skip it whole. Any other region is an ancestor (or an
        // unrelated region), so crossing into it would leave the header.
        if here == 0 {
            continue;
        }
        if here != region {
            if !region_is_descendant(here, region, parents) {
                break;
            }
            continue;
        }
        let b = bytes[i];
        if paren == 0 && bracket == 0 && matches!(b, b'{' | b'}' | b';') {
            break;
        }
        if paren == 0 && bracket == 0 && b == b'=' {
            let prev = i.checked_sub(1).map(|p| bytes[p]);
            let next = bytes.get(i + 1).copied();
            let comparison = prev == Some(b'=')
                || next == Some(b'=')
                || matches!(prev, Some(b'!' | b'<' | b'>'));
            if !comparison {
                saw_assign = true;
            }
            continue;
        }
        if b == b')' {
            paren += 1;
            continue;
        }
        if b == b'(' {
            if paren == 0 {
                break;
            }
            paren -= 1;
            continue;
        }
        if b == b']' {
            bracket += 1;
            continue;
        }
        if b == b'[' {
            if bracket == 0 {
                break;
            }
            bracket -= 1;
            continue;
        }
        if paren != 0 || bracket != 0 || !is_ident_byte(b) {
            continue;
        }
        let end = i;
        while i > 0 && regions.get(i - 1).copied() == Some(region) && is_ident_byte(bytes[i - 1]) {
            i -= 1;
        }
        let Some(kw) = control_keyword(&bytes[i..=end]) else {
            continue;
        };
        if matches!(
            kw,
            "in" | "where" | "as" | "is" | "try" | "await" | "case" | "let" | "var"
        ) {
            continue;
        }
        if saw_assign {
            if matches!(kw, "while" | "if" | "guard" | "for") {
                return Some(kw);
            }
            break;
        }
        return Some(kw);
    }
    None
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn control_keyword(word: &[u8]) -> Option<&'static str> {
    Some(match word {
        b"for" => "for",
        b"while" => "while",
        b"if" => "if",
        b"else" => "else",
        b"switch" => "switch",
        b"repeat" => "repeat",
        b"guard" => "guard",
        b"catch" => "catch",
        b"do" => "do",
        b"defer" => "defer",
        b"in" => "in",
        b"where" => "where",
        b"as" => "as",
        b"is" => "is",
        b"try" => "try",
        b"await" => "await",
        b"case" => "case",
        b"let" => "let",
        b"var" => "var",
        _ => return None,
    })
}

/// True when the `do` body that opens at `open` is followed by `catch`.
fn do_brace_has_catch(bytes: &[u8], open: usize) -> bool {
    let Some(end) = matching_brace_end(bytes, open) else {
        return true;
    };
    let mut j = end + 1;
    while matches!(bytes.get(j).copied(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
        j += 1;
    }
    is_standalone_swift_keyword(bytes, j, b"catch")
}

fn matching_brace_end(bytes: &[u8], open: usize) -> Option<usize> {
    let mut depth = 1usize;
    let mut i = open + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            i += 1;
            continue;
        }
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Whether emitted Swift contains unguarded `try`, `throw`, or `await` that
/// escapes into the enclosing closure. A direct `throw` sets the try flag:
/// the wrapper must be `throws` and invoked with `try`. Loop and `if` bodies
/// stay visible. Nested closures hide both effects. A `do` with `catch`
/// handles `try`/`throw` in its body and still lets `await` escape; errors in
/// the `catch` body escape unless an outer catch handles them.
/// Returns `(has_try, has_await)`.
pub(crate) fn swift_expr_escaping_effects(src: &str) -> (bool, bool) {
    #[derive(Clone, Copy)]
    enum ScanMode {
        Code,
        StringLiteral,
        InterpParen { depth: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = src.as_bytes();
    let (regions, region_parents) = code_region_ids(bytes);
    let mut stack = vec![ScanMode::Code];
    let mut braces: Vec<BraceEffect> = Vec::new();
    let mut opaque_depth = 0usize;
    // Caught `do` bodies currently on the stack. `try` inside them is local.
    let mut handled_try_regions = 0usize;
    let mut delim_depth = 0usize;
    let mut handled_try_depth: Option<usize> = None;
    let mut has_try = false;
    let mut has_await = false;
    let mut i = 0usize;
    while i < bytes.len() && !(has_try && has_await) {
        let b = bytes[i];
        match stack.last_mut() {
            Some(ScanMode::LineComment) => {
                if b == b'\n' {
                    stack.pop();
                }
                i += 1;
            }
            Some(ScanMode::BlockComment { depth }) => {
                if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    *depth += 1;
                    i += 2;
                } else if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    if *depth == 1 {
                        stack.pop();
                    } else {
                        *depth -= 1;
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            Some(ScanMode::StringLiteral) => {
                if b == b'\\' {
                    if bytes.get(i + 1) == Some(&b'(') {
                        stack.push(ScanMode::InterpParen { depth: 1 });
                    }
                    i += 2;
                } else if b == b'"' {
                    stack.pop();
                    i += 1;
                } else {
                    i += 1;
                }
            }
            Some(mode @ (ScanMode::Code | ScanMode::InterpParen { .. })) => {
                if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
                    stack.push(ScanMode::LineComment);
                    i += 2;
                } else if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    stack.push(ScanMode::BlockComment { depth: 1 });
                    i += 2;
                } else if b == b'"' {
                    stack.push(ScanMode::StringLiteral);
                    i += 1;
                } else if b == b'{' {
                    let effect = if opaque_depth > 0 {
                        BraceEffect::Opaque
                    } else {
                        brace_effect(bytes, &regions, &region_parents, i)
                    };
                    if matches!(effect, BraceEffect::Opaque) {
                        opaque_depth += 1;
                    } else if matches!(effect, BraceEffect::HandlesTry) {
                        handled_try_regions += 1;
                    }
                    braces.push(effect);
                    i += 1;
                } else if b == b'}' {
                    match braces.pop() {
                        Some(BraceEffect::Opaque) => {
                            opaque_depth = opaque_depth.saturating_sub(1);
                        }
                        Some(BraceEffect::HandlesTry) => {
                            handled_try_regions = handled_try_regions.saturating_sub(1);
                        }
                        Some(BraceEffect::Visible) | None => {}
                    }
                    i += 1;
                } else if let ScanMode::InterpParen { depth } = mode
                    && b == b'('
                {
                    *depth += 1;
                    i += 1;
                } else if let ScanMode::InterpParen { depth } = mode
                    && b == b')'
                {
                    if *depth == 1 {
                        stack.pop();
                    } else {
                        *depth -= 1;
                    }
                    i += 1;
                } else if opaque_depth == 0 && (b == b'(' || b == b'[') {
                    delim_depth += 1;
                    i += 1;
                } else if opaque_depth == 0 && (b == b')' || b == b']') {
                    if handled_try_depth == Some(delim_depth) {
                        handled_try_depth = None;
                    }
                    delim_depth = delim_depth.saturating_sub(1);
                    i += 1;
                } else if opaque_depth == 0
                    && (b == b';'
                        || ((b == b',' || b == b':') && handled_try_depth == Some(delim_depth)))
                {
                    handled_try_depth = None;
                    i += 1;
                } else if opaque_depth == 0
                    && let Some(len) = is_handled_try_len(bytes, i)
                {
                    if delim_depth > 0 && handled_try_depth.is_none() {
                        handled_try_depth = Some(delim_depth);
                    }
                    i += len;
                } else if opaque_depth == 0 && is_standalone_swift_keyword(bytes, i, b"try") {
                    if handled_try_depth.is_none() && handled_try_regions == 0 {
                        has_try = true;
                    }
                    i += 3;
                } else if opaque_depth == 0 && is_standalone_swift_keyword(bytes, i, b"await") {
                    has_await = true;
                    i += 5;
                } else if opaque_depth == 0 && is_standalone_swift_keyword(bytes, i, b"throw") {
                    // Same effect as `try`: the enclosing closure must throw,
                    // unless a surrounding caught `do` handles it locally.
                    if handled_try_regions == 0 {
                        has_try = true;
                    }
                    i += 5;
                } else {
                    i += 1;
                }
            }
            None => break,
        }
    }
    (has_try, has_await)
}

/// Emit record copy-with-changes (`record { … } ex source`): overrides evaluate
/// first, then the source, and every omitted label is read from the source copy.
fn write_record_update(
    codegen: &SwiftCodegen<'_>,
    target: radix_types::TypeId,
    record_fields: &handroll::FxHashMap<radix_lexer::Symbol, radix_types::TypeId>,
    fields: &[HirObjectField],
    update_source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let base = radix_codegen_shared::hygiene::UPDATE_BASE;
    let destination = writer;
    let mut body_writer = CodeWriter::new();
    let writer = &mut body_writer;
    let mut overrides = Vec::new();
    for field in fields {
        let (HirObjectKey::Ident(name) | HirObjectKey::String(name)) = &field.key else {
            continue;
        };
        let Some(value) = &field.value else { continue };
        let Some(field_ty) = record_fields.get(name) else {
            return Err(CodegenError {
                message: format!(
                    "copy-with-changes references unknown field '{}'",
                    codegen.resolve_ident(*name)
                ),
                args: vec![],
            });
        };
        let temp = format!("{base}_{}", overrides.len() + 1);
        writer.write(&format!(
            "let {temp}: {} = ",
            type_to_swift(codegen, *field_ty)?
        ));
        generate_expr(codegen, value, writer)?;
        writer.write("; ");
        overrides.push((*name, temp));
    }
    writer.write(&format!("let {base} = "));
    generate_expr(codegen, update_source, writer)?;
    writer.write("; ");
    let mut names = record_fields.iter().collect::<Vec<_>>();
    names.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
    let needs_memo = names.iter().any(|(name, ty)| {
        !overrides.iter().any(|(field, _)| field == *name)
            && type_holds_class_instance(codegen, **ty, 0)
    });
    if needs_memo {
        writer.write("var __faber_copy_memo: [ObjectIdentifier: AnyObject] = [:]; ");
    }
    let helpers_offset = writer.as_str().len();
    let record_type = type_to_swift(codegen, target)?;
    writer.write(&format!("return {record_type}("));
    let mut state = CopyState::new(Vec::new());
    for (index, (name, field_ty)) in names.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        let field_name = codegen.resolve_ident(**name);
        writer.write(&field_name);
        writer.write(": ");
        match overrides
            .iter()
            .find(|(override_name, _)| override_name == *name)
        {
            Some((_, temp)) => writer.write(temp),
            None => {
                let source = format!("{base}.{field_name}");
                if type_holds_class_instance(codegen, **field_ty, 0) {
                    writer.write("{ () in __faber_copy_memo.removeAll(); return ");
                    write_value_copy(codegen, **field_ty, false, &source, writer, &mut state)?;
                    writer.write(" }()");
                } else {
                    writer.write(&source);
                }
            }
        }
    }
    if !names.is_empty() {
        let order_field = crate::types::record_order_field(codegen, record_fields);
        writer.write(&format!(", {order_field}: {base}.{order_field}"));
    }
    writer.write(")");
    let helpers = write_copy_helpers(codegen, &mut state)?;
    let mut body = body_writer.finish();
    body.insert_str(helpers_offset, &helpers);
    let (has_try, has_await) = swift_expr_escaping_effects(&body);
    match (has_try, has_await) {
        (true, true) => destination.write("try await "),
        (true, false) => destination.write("try "),
        (false, true) => destination.write("await "),
        (false, false) => {}
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if has_try { " throws" } else { "" };
    destination.write(&format!(
        "{{ (){async_kw}{throws_kw} -> {record_type} in {body} }}()"
    ));
    Ok(())
}

/// Overrides and the source evaluate in order. Omitted fields are copied by
/// value; a whole-value copy shares a memo across fields, while `from` copies
/// each inherited field independently.
fn write_struct_update(
    codegen: &SwiftCodegen<'_>,
    def_id: radix_hir::DefId,
    target: Option<TypeId>,
    type_name: &str,
    fields: &[HirObjectField],
    update_source: &HirExpression,
    preserve_graph: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if codegen.struct_instance_fields(def_id).is_none() {
        return Err(CodegenError {
            message: format!(
                "copy-with-changes of '{}' needs its field list in Swift codegen",
                codegen.resolve_def_raw(def_id),
            ),
            args: vec![],
        });
    }
    write_struct_fields_copy(
        codegen,
        def_id,
        target,
        type_name,
        fields,
        update_source,
        preserve_graph,
        writer,
    )
}

pub(super) fn write_struct_fields_copy(
    codegen: &SwiftCodegen<'_>,
    def_id: radix_hir::DefId,
    target: Option<TypeId>,
    type_name: &str,
    fields: &[HirObjectField],
    update_source: &HirExpression,
    preserve_graph: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(instance_fields) = codegen.struct_instance_fields(def_id) else {
        return Err(CodegenError {
            message: format!(
                "copy of '{}' needs its field list in Swift codegen",
                codegen.resolve_def_raw(def_id)
            ),
            args: vec![],
        });
    };
    let bindings = match target.map(|ty| codegen.ty(ty)) {
        Some(Type::Applied(base, args)) if matches!(codegen.ty(*base), Type::Struct(id) if *id == def_id) => {
            applied_field_bindings(codegen, def_id, args)
        }
        _ => None,
    };
    let instance_fields = instance_fields
        .iter()
        .map(|(name, ty, sponte)| {
            let instantiated = match &bindings {
                Some(bindings) => instantiate_field_type(codegen, *ty, bindings, 0),
                None if type_mentions_param(codegen, *ty, 0) => None,
                None => Some(*ty),
            };
            (*name, *ty, instantiated, *sponte)
        })
        .collect::<Vec<_>>();
    let base = radix_codegen_shared::hygiene::UPDATE_BASE;
    let destination = writer;
    let mut body_writer = CodeWriter::new();
    let writer = &mut body_writer;
    let mut overrides = Vec::new();
    for field in fields {
        let (HirObjectKey::Ident(name) | HirObjectKey::String(name)) = &field.key else {
            continue;
        };
        let Some(value) = &field.value else { continue };
        let Some((_, ty, _, sponte)) = instance_fields
            .iter()
            .find(|(field_name, _, _, _)| field_name == name)
        else {
            return Err(CodegenError {
                message: format!(
                    "copy-with-changes references unknown field '{}'",
                    codegen.resolve_symbol(*name)
                ),
                args: vec![],
            });
        };
        let temp = format!("{base}_{}", overrides.len() + 1);
        // A field typed by the genus's own type parameter (`T item`) has no
        // name outside the generic declaration: the closure sits in a
        // concrete context, so the constant takes the override's own type and
        // the memberwise initializer (typed by the applied arguments) checks it.
        let is_boxed = codegen.is_boxed_field(def_id, *name);
        if type_mentions_param(codegen, *ty, 0) {
            writer.write(&format!("let {temp}"));
        } else if is_boxed {
            writer.write(&format!(
                "let {temp}: FaberRef<{}>",
                type_to_swift(codegen, *ty)?
            ));
            if *sponte {
                writer.write("?");
            }
        } else {
            writer.write(&format!("let {temp}: {}", type_to_swift(codegen, *ty)?));
            if *sponte {
                writer.write("?");
            }
        }
        writer.write(" = ");
        if is_boxed {
            if *sponte {
                super::write_collection_box_expr_optional(codegen, value, Some(*ty), writer)?;
            } else {
                super::write_collection_box_expr(codegen, value, Some(*ty), writer)?;
            }
        } else {
            generate_expr(codegen, value, writer)?;
        }
        writer.write("; ");
        overrides.push((*name, temp));
    }
    writer.write(&format!("let {base} = "));
    generate_expr(codegen, update_source, writer)?;
    writer.write("; ");
    if instance_fields.iter().any(|(name, _, ty, _)| {
        !overrides.iter().any(|(field, _)| field == name)
            && (codegen.is_boxed_field(def_id, *name)
                || ty.is_some_and(|ty| type_holds_class_instance(codegen, ty, 0)))
    }) {
        writer.write("var __faber_copy_memo: [ObjectIdentifier: AnyObject] = [:]; ");
    }
    let helpers_offset = writer.as_str().len();
    writer.write(&format!("return {type_name}("));
    let mut state = CopyState::new(target.into_iter().collect());
    for (i, (name, _, ty, sponte)) in instance_fields.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        let field_name = codegen.resolve_ident(*name);
        writer.write(&field_name);
        writer.write(": ");
        match overrides
            .iter()
            .find(|(override_name, _)| override_name == name)
        {
            Some((_, temp)) => writer.write(temp),
            None => {
                let field_error = |error: CodegenError| CodegenError {
                    message: format!(
                        "copy-with-changes of '{}' inherits field '{}': {}",
                        codegen.resolve_def_raw(def_id),
                        codegen.resolve_symbol(*name),
                        error.message
                    ),
                    args: {
                        let mut args = error.args;
                        args.push(DiagnosticArg::new("field", codegen.resolve_symbol(*name)));
                        args
                    },
                };
                let ty = ty.ok_or_else(copy_unsupported).map_err(field_error)?;
                let is_boxed = codegen.is_boxed_field(def_id, *name);
                let needs_memo_reset =
                    !preserve_graph && (is_boxed || type_holds_class_instance(codegen, ty, 0));
                if needs_memo_reset {
                    writer.write("{ () in __faber_copy_memo.removeAll(); return ");
                }
                if target.is_some() {
                    state
                        .mutable_edges
                        .push(is_boxed || codegen.copy_mutable_fields.contains(&(def_id, *name)));
                }
                if is_boxed {
                    let box_source = format!("{base}._fabbox_{field_name}");
                    write_boxed_collection_field_copy(
                        codegen,
                        ty,
                        *sponte,
                        &box_source,
                        writer,
                        &mut state,
                    )
                    .map_err(field_error)?;
                } else {
                    let source = format!("{base}.{field_name}");
                    write_value_copy(codegen, ty, *sponte, &source, writer, &mut state)
                        .map_err(field_error)?;
                }
                if target.is_some() {
                    state.mutable_edges.pop();
                }
                if needs_memo_reset {
                    writer.write(" }()");
                }
            }
        }
    }
    crate::nominal_size::write_arguments(
        writer,
        !instance_fields.is_empty(),
        codegen
            .nominal_size_fields(def_id)
            .iter()
            .map(|(_, name)| (name, format!("{base}.{name}"))),
    );
    writer.write(")");
    let helpers = write_copy_helpers(codegen, &mut state)?;
    let mut body = body_writer.finish();
    body.insert_str(helpers_offset, &helpers);
    let writer = destination;
    let (has_try, has_await) = swift_expr_escaping_effects(&body);
    match (has_try, has_await) {
        (true, true) => writer.write("try await "),
        (true, false) => writer.write("try "),
        (false, true) => writer.write("await "),
        (false, false) => {}
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if has_try { " throws" } else { "" };
    writer.write(&format!(
        "{{ (){async_kw}{throws_kw} -> {type_name} in {body} }}()"
    ));
    Ok(())
}

// Bound expansion of adversarial recursive or exponentially branching types.
struct CopyState {
    visiting: Vec<TypeId>,
    // Edges are indexed by their source in `visiting`; an incoming mutable
    // edge outside the repeated type's cycle cannot make that cycle mutable.
    mutable_edges: Vec<bool>,
    remaining: usize,
    helpers: Vec<TypeId>,
    next_var: usize,
}

impl CopyState {
    fn new(visiting: Vec<TypeId>) -> Self {
        Self {
            visiting,
            mutable_edges: Vec::new(),
            remaining: 1024,
            helpers: Vec::new(),
            next_var: 0,
        }
    }

    fn fresh_var(&mut self, prefix: &str) -> String {
        let id = self.next_var;
        self.next_var += 1;
        format!("__faber_{prefix}_{id}")
    }
}

/// Copy supported nominal graphs and containers holding class instances,
/// retaining aliases within one snapshot through `__faber_copy_memo`.
/// Unsupported carriers are rejected rather than silently sharing references.
fn write_value_copy(
    codegen: &SwiftCodegen<'_>,
    ty: radix_types::TypeId,
    optional: bool,
    source: &str,
    writer: &mut CodeWriter,
    state: &mut CopyState,
) -> Result<(), CodegenError> {
    if state.remaining == 0 || state.visiting.len() > 32 {
        return Err(copy_unsupported());
    }
    state.remaining -= 1;
    if !optional && let Some(start) = state.visiting.iter().position(|seen| *seen == ty) {
        debug_assert_eq!(state.mutable_edges.len(), state.visiting.len());
        if state.mutable_edges[start..].iter().any(|edge| *edge) {
            return Err(copy_unsupported());
        }
        let index = match state.helpers.iter().position(|seen| *seen == ty) {
            Some(index) => index,
            None => {
                state.helpers.push(ty);
                state.helpers.len() - 1
            }
        };
        writer.write(&format!("__faber_copy_recursive_{index}({source})"));
        return Ok(());
    }
    if optional {
        let val = state.fresh_var("value");
        writer.write(&format!("{source}.map {{ {val} in "));
        write_value_copy(codegen, ty, false, &val, writer, state)?;
        writer.write(" }");
        return Ok(());
    }
    match codegen.ty(ty) {
        Type::Alias(_, inner) => write_value_copy(codegen, *inner, false, source, writer, state),
        Type::Ref(marker, inner)
            if matches!(
                marker,
                radix_types::SemanticMutability::Immutable
                    | radix_types::SemanticMutability::Copy
                    | radix_types::SemanticMutability::Own
            ) =>
        {
            write_value_copy(codegen, *inner, false, source, writer, state)
        }
        Type::Option(inner) => write_value_copy(codegen, *inner, true, source, writer, state),
        Type::Union(members) if members.len() == 2 => {
            let inner = members.iter().find(|t| {
                !matches!(
                    codegen.ty(**t),
                    Type::Primitive(radix_types::Primitive::None)
                )
            });
            if members.iter().any(|t| {
                matches!(
                    codegen.ty(*t),
                    Type::Primitive(radix_types::Primitive::None)
                )
            }) {
                if let Some(inner) = inner {
                    return write_value_copy(codegen, *inner, true, source, writer, state);
                }
            }
            write_tagged_union_copy(codegen, ty, members, source, writer, state)
        }
        Type::Union(members) => {
            write_tagged_union_copy(codegen, ty, members, source, writer, state)
        }
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::Queue(elem)
        | Type::BoundedQueue { element: elem, .. }
        | Type::Stack(elem)
        | Type::BoundedStack { element: elem, .. }
            if type_holds_class_instance(codegen, *elem, 0) =>
        {
            let elem_var = state.fresh_var("elem");
            writer.write(&format!("{source}.map {{ {elem_var} in "));
            write_value_copy(codegen, *elem, false, &elem_var, writer, state)?;
            writer.write(" }");
            Ok(())
        }
        Type::Map(key, value)
            if type_holds_class_instance(codegen, *key, 0)
                || type_holds_class_instance(codegen, *value, 0) =>
        {
            if !type_holds_class_instance(codegen, *key, 0) {
                let val_var = state.fresh_var("val");
                writer.write(&format!("{source}.mapValues {{ {val_var} in "));
                write_value_copy(codegen, *value, false, &val_var, writer, state)?;
                writer.write(" }");
            } else {
                let key_var = state.fresh_var("key");
                let val_var = state.fresh_var("val");
                writer.write(&format!(
                    "Dictionary(uniqueKeysWithValues: {source}.map {{ ({key_var}, {val_var}) in ("
                ));
                write_value_copy(codegen, *key, false, &key_var, writer, state)?;
                writer.write(", ");
                write_value_copy(codegen, *value, false, &val_var, writer, state)?;
                writer.write(") })");
            }
            Ok(())
        }
        Type::Set(elem) if type_holds_class_instance(codegen, *elem, 0) => {
            let elem_var = state.fresh_var("elem");
            writer.write(&format!("Set({source}.map {{ {elem_var} in "));
            write_value_copy(codegen, *elem, false, &elem_var, writer, state)?;
            writer.write(" })");
            Ok(())
        }
        Type::Tuple(members) if type_holds_class_instance(codegen, ty, 0) => {
            if members.len() == 1 {
                return write_value_copy(codegen, members[0], false, source, writer, state);
            }
            if members.len() < 2 {
                return Err(copy_unsupported());
            }
            let tup_ty = type_to_swift(codegen, ty)?;
            let tup_var = state.fresh_var("tup");
            writer.write(&format!(
                "{{ () -> {tup_ty} in let {tup_var} = {source}; return ("
            ));
            for (index, member) in members.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                write_value_copy(
                    codegen,
                    *member,
                    false,
                    &format!("{tup_var}.{index}"),
                    writer,
                    state,
                )?;
            }
            writer.write(") }()");
            Ok(())
        }
        Type::Record(fields) if type_holds_class_instance(codegen, ty, 0) => {
            let Some(record_name) = codegen.record_type_name(ty) else {
                return Err(copy_unsupported());
            };
            let rec_var = state.fresh_var("rec");
            let mut names = fields.iter().collect::<Vec<_>>();
            names.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
            writer.write(&format!(
                "{{ () -> {record_name} in let {rec_var} = {source}; return {record_name}("
            ));
            for (index, (name, field_ty)) in names.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                let field_name = codegen.resolve_ident(**name);
                writer.write(&format!("{field_name}: "));
                write_value_copy(
                    codegen,
                    **field_ty,
                    false,
                    &format!("{rec_var}.{field_name}"),
                    writer,
                    state,
                )?;
            }
            if !names.is_empty() {
                let order_field = crate::types::record_order_field(codegen, fields);
                writer.write(&format!(", {order_field}: {rec_var}.{order_field}"));
            }
            writer.write(") }()");
            Ok(())
        }
        Type::Struct(def_id) => {
            if codegen.generic_genus(*def_id)
                || codegen.struct_method_defs.keys().any(|(owner, method)| {
                    *owner == *def_id && codegen.resolve_symbol(*method) == "creo"
                })
            {
                return Err(copy_unsupported());
            }
            let Some(fields) = codegen.struct_instance_fields(*def_id) else {
                return Err(copy_unsupported());
            };
            let name = codegen.qualified_nominal_name(*def_id);
            writer.write(&format!("{{ () -> {name} in let __faber_source = {source}; let __faber_id = ObjectIdentifier(__faber_source); if let __faber_cached = __faber_copy_memo[__faber_id] as? {name} {{ return __faber_cached }}; let __faber_result = {name}("));
            state.visiting.push(ty);
            for (i, (field, field_ty, sponte)) in fields.iter().enumerate() {
                if i > 0 {
                    writer.write(", ");
                }
                let is_boxed = codegen.is_boxed_field(*def_id, *field);
                state
                    .mutable_edges
                    .push(is_boxed || codegen.copy_mutable_fields.contains(&(*def_id, *field)));
                let field_ident = codegen.resolve_ident(*field);
                writer.write(&format!("{field_ident}: "));
                if is_boxed {
                    write_boxed_collection_field_copy(
                        codegen,
                        *field_ty,
                        *sponte,
                        &format!("__faber_source._fabbox_{field_ident}"),
                        writer,
                        state,
                    )?;
                } else {
                    write_value_copy(
                        codegen,
                        *field_ty,
                        *sponte,
                        &format!("__faber_source.{field_ident}"),
                        writer,
                        state,
                    )?;
                }
                state.mutable_edges.pop();
            }
            state.visiting.pop();
            writer.write(
                "); __faber_copy_memo[__faber_id] = __faber_result; return __faber_result }()",
            );
            Ok(())
        }
        Type::Applied(base, args) => {
            // An applied genus (`Cista<int>`) is the concrete instantiation:
            // its memberwise initializer is spelled with the written arguments
            // and inherited fields copy at their instantiated types. A bare
            // generic genus stays refused above.
            let Type::Struct(def_id) = codegen.ty(*base) else {
                if type_holds_class_instance(codegen, ty, 0) {
                    return Err(copy_unsupported());
                }
                writer.write(source);
                return Ok(());
            };
            if codegen.struct_method_defs.keys().any(|(owner, method)| {
                *owner == *def_id && codegen.resolve_symbol(*method) == "creo"
            }) {
                return Err(copy_unsupported());
            }
            let Some(fields) = codegen.struct_instance_fields(*def_id) else {
                return Err(copy_unsupported());
            };
            let Some(bindings) = applied_field_bindings(codegen, *def_id, args) else {
                return Err(copy_unsupported());
            };
            let name = type_to_swift(codegen, ty)?;
            writer.write(&format!("{{ () -> {name} in let __faber_source = {source}; let __faber_id = ObjectIdentifier(__faber_source); if let __faber_cached = __faber_copy_memo[__faber_id] as? {name} {{ return __faber_cached }}; let __faber_result = {name}("));
            state.visiting.push(ty);
            for (i, (field, field_ty, sponte)) in fields.iter().enumerate() {
                if i > 0 {
                    writer.write(", ");
                }
                let is_boxed = codegen.is_boxed_field(*def_id, *field);
                state
                    .mutable_edges
                    .push(is_boxed || codegen.copy_mutable_fields.contains(&(*def_id, *field)));
                let field_ident = codegen.resolve_ident(*field);
                writer.write(&format!("{field_ident}: "));
                let field_ty = instantiate_field_type(codegen, *field_ty, &bindings, 0)
                    .ok_or_else(copy_unsupported)?;
                if is_boxed {
                    write_boxed_collection_field_copy(
                        codegen,
                        field_ty,
                        *sponte,
                        &format!("__faber_source._fabbox_{field_ident}"),
                        writer,
                        state,
                    )?;
                } else {
                    write_value_copy(
                        codegen,
                        field_ty,
                        *sponte,
                        &format!("__faber_source.{field_ident}"),
                        writer,
                        state,
                    )?;
                }
                state.mutable_edges.pop();
            }
            crate::nominal_size::write_arguments(
                writer,
                !fields.is_empty(),
                codegen
                    .nominal_size_fields(*def_id)
                    .iter()
                    .map(|(_, name)| (name, format!("__faber_source.{name}"))),
            );
            state.visiting.pop();
            writer.write(
                "); __faber_copy_memo[__faber_id] = __faber_result; return __faber_result }()",
            );
            Ok(())
        }
        _ if type_holds_class_instance(codegen, ty, 0) => Err(copy_unsupported()),
        _ => {
            writer.write(source);
            Ok(())
        }
    }
}

/// Deep-copy a synthesized tagged-union enum whose payload variants may hold
/// class instances; shared-protocol existentials stay refused.
fn write_tagged_union_copy(
    codegen: &SwiftCodegen<'_>,
    ty: radix_types::TypeId,
    members: &[radix_types::TypeId],
    source: &str,
    writer: &mut CodeWriter,
    state: &mut CopyState,
) -> Result<(), CodegenError> {
    if !type_holds_class_instance(codegen, ty, 0) {
        writer.write(source);
        return Ok(());
    }
    let Some(carrier) = codegen.union_carrier_name_for(members) else {
        return Err(copy_unsupported());
    };
    writer.write(&format!("{{ () -> {carrier} in switch {source} {{ "));
    for member in members {
        let Some(case_name) = codegen.union_member_case_name(members, *member) else {
            return Err(copy_unsupported());
        };
        let case_ident = crate::ident::swift_ident(&case_name);
        let payload_var = state.fresh_var("union");
        writer.write(&format!(
            "case .{case_ident}(let {payload_var}): return .{case_ident}("
        ));
        write_value_copy(codegen, *member, false, &payload_var, writer, state)?;
        writer.write("); ");
    }
    writer.write("} }()");
    Ok(())
}

/// Deep-detach a `FaberRef`-boxed value-collection field during `copy`,
/// preserving aliases within the snapshot through `__faber_copy_memo` while
/// allocating fresh storage and deep-copying any nested class elements.
fn write_boxed_collection_field_copy(
    codegen: &SwiftCodegen<'_>,
    ty: radix_types::TypeId,
    optional: bool,
    source: &str,
    writer: &mut CodeWriter,
    state: &mut CopyState,
) -> Result<(), CodegenError> {
    codegen.uses_ref_box.set(true);
    let inner_ty = type_to_swift(codegen, ty)?;
    let box_ty = format!("FaberRef<{inner_ty}>");
    if optional {
        let val = state.fresh_var("box");
        writer.write(&format!(
            "{source}.map {{ {val} in {{ () -> {box_ty} in let __faber_source = {val}; let __faber_id = ObjectIdentifier(__faber_source); if let __faber_cached = __faber_copy_memo[__faber_id] as? {box_ty} {{ return __faber_cached }}; let __faber_result = FaberRef("
        ));
        write_value_copy(codegen, ty, false, "__faber_source.value", writer, state)?;
        writer.write(
            "); __faber_copy_memo[__faber_id] = __faber_result; return __faber_result }() }",
        );
    } else {
        writer.write(&format!(
            "{{ () -> {box_ty} in let __faber_source = {source}; let __faber_id = ObjectIdentifier(__faber_source); if let __faber_cached = __faber_copy_memo[__faber_id] as? {box_ty} {{ return __faber_cached }}; let __faber_result = FaberRef("
        ));
        write_value_copy(codegen, ty, false, "__faber_source.value", writer, state)?;
        writer
            .write("); __faber_copy_memo[__faber_id] = __faber_result; return __faber_result }()");
    }
    Ok(())
}

/// Emit local functions only for recursive nominal paths. Immutable recursive
/// edges cannot form cycles, so inserting into the memo after construction is safe.
fn write_copy_helpers(
    codegen: &SwiftCodegen<'_>,
    state: &mut CopyState,
) -> Result<String, CodegenError> {
    let mut writer = CodeWriter::new();
    let mut index = 0;
    while index < state.helpers.len() {
        let ty = state.helpers[index];
        let name = type_to_swift(codegen, ty)?;
        writer.write(&format!("func __faber_copy_recursive_{index}(_ __faber_recursive_input: {name}) -> {name} {{ return "));
        state.visiting.clear();
        state.mutable_edges.clear();
        write_value_copy(
            codegen,
            ty,
            false,
            "__faber_recursive_input",
            &mut writer,
            state,
        )?;
        writer.write(" }; ");
        index += 1;
    }
    Ok(writer.finish())
}

fn copy_unsupported() -> CodegenError {
    CodegenError {
        message:
            "copy-with-changes cannot copy this class-containing field by value (need 38a83ac8)"
                .into(),
        args: vec![],
    }
}

/// Deep-copy any class-holding value (optional, collection, tuple, record,
/// tagged union, or nominal) using one graph-preserving memo.
pub(crate) fn write_value_duplicate(
    codegen: &SwiftCodegen<'_>,
    ty: radix_types::TypeId,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_value_duplicate_with(codegen, ty, writer, |w| generate_expr(codegen, source, w))
}

/// Deep-copy a pre-emitted Swift expression string (used for parameter entry
/// prologues such as `_fabparam_<name>`).
pub(crate) fn write_value_duplicate_expr_str(
    codegen: &SwiftCodegen<'_>,
    ty: radix_types::TypeId,
    source: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_value_duplicate_with(codegen, ty, writer, |w| {
        w.write(source);
        Ok(())
    })
}

fn write_value_duplicate_with(
    codegen: &SwiftCodegen<'_>,
    ty: radix_types::TypeId,
    destination: &mut CodeWriter,
    write_source: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let swift_ty = type_to_swift(codegen, ty)?;
    let mut body_writer = CodeWriter::new();
    let writer = &mut body_writer;
    writer.write(&format!("let __faber_input: {swift_ty} = "));
    write_source(writer)?;
    writer.write("; var __faber_copy_memo: [ObjectIdentifier: AnyObject] = [:]; ");
    let helpers_offset = writer.as_str().len();
    writer.write("return ");
    let mut state = CopyState::new(Vec::new());
    write_value_copy(codegen, ty, false, "__faber_input", writer, &mut state)?;
    let helpers = write_copy_helpers(codegen, &mut state)?;
    let mut body = body_writer.finish();
    body.insert_str(helpers_offset, &helpers);
    let (has_try, has_await) = swift_expr_escaping_effects(&body);
    match (has_try, has_await) {
        (true, true) => destination.write("try await "),
        (true, false) => destination.write("try "),
        (false, true) => destination.write("await "),
        (false, false) => {}
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if has_try { " throws" } else { "" };
    destination.write(&format!(
        "{{ (){async_kw}{throws_kw} -> {swift_ty} in {body} }}()"
    ));
    Ok(())
}

/// Whether a value of `ty` can hold a Swift class instance (a genus or an
/// interface), directly or through a container, so a shallow copy would
/// share it with the source.
pub(crate) fn type_holds_class_instance(
    codegen: &SwiftCodegen<'_>,
    ty: radix_types::TypeId,
    depth: u8,
) -> bool {
    if depth > 8 {
        return true;
    }
    let next = depth + 1;
    match codegen.ty(ty) {
        Type::Struct(_) | Type::Interface(_) | Type::Param(_) => true,
        Type::Applied(base, args) => {
            type_holds_class_instance(codegen, *base, next)
                || args.iter().any(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => {
                        type_holds_class_instance(codegen, *id, next)
                    }
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => false,
                })
        }
        Type::Array(element)
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::Set(element)
        | Type::Option(element)
        | Type::Atomic(element)
        | Type::Ref(_, element)
        | Type::Alias(_, element)
        | Type::BoundedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => type_holds_class_instance(codegen, *element, next),
        Type::Map(key, value) | Type::Ledger(key, value) => {
            type_holds_class_instance(codegen, *key, next)
                || type_holds_class_instance(codegen, *value, next)
        }
        Type::Record(fields) => fields
            .values()
            .any(|field| type_holds_class_instance(codegen, *field, next)),
        Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
            .iter()
            .any(|member| type_holds_class_instance(codegen, *member, next)),
        _ => false,
    }
}

/// Bind an applied genus's declared type parameters to its written type
/// arguments (one `AppliedArg` row per declared parameter, in declaration
/// order). Sizes travel separately as hidden stored fields. A policy argument
/// or a mismatched type argument count still leaves the copy unsupported.
fn applied_field_bindings(
    codegen: &SwiftCodegen<'_>,
    def_id: radix_hir::DefId,
    args: &[radix_types::AppliedArg],
) -> Option<Vec<(radix_lexer::Symbol, TypeId)>> {
    let params = codegen.struct_type_params(def_id)?;
    let type_args = args
        .iter()
        .filter(|arg| !matches!(arg, radix_types::AppliedArg::Size(_)))
        .map(|arg| match arg {
            radix_types::AppliedArg::Type(id) => Some(*id),
            radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
        })
        .collect::<Option<Vec<_>>>()?;
    if params.len() != type_args.len() {
        return None;
    }
    Some(params.iter().copied().zip(type_args).collect())
}

/// Instantiate a genus field type at an applied genus's arguments: bind the
/// declared type parameters so inherited fields copy at their written types.
/// A carrier the rebuild cannot spell returns `None`, refusing the copy.
fn instantiate_field_type(
    codegen: &SwiftCodegen<'_>,
    ty: TypeId,
    bindings: &[(radix_lexer::Symbol, TypeId)],
    depth: u8,
) -> Option<TypeId> {
    if depth > 8 {
        return None;
    }
    if !type_mentions_param(codegen, ty, 0) {
        return Some(ty);
    }
    let rebuild = |shape: Type| codegen.types.find_equal(&shape);
    let next = depth + 1;
    match codegen.ty(ty) {
        Type::Param(name) => bindings
            .iter()
            .find(|(param, _)| param == name)
            .map(|(_, arg)| *arg),
        Type::Alias(def, inner) => {
            let inner = instantiate_field_type(codegen, *inner, bindings, next)?;
            rebuild(Type::Alias(*def, inner))
        }
        Type::Ref(marker, inner) => {
            let inner = instantiate_field_type(codegen, *inner, bindings, next)?;
            rebuild(Type::Ref(*marker, inner))
        }
        Type::Option(inner) => {
            let inner = instantiate_field_type(codegen, *inner, bindings, next)?;
            rebuild(Type::Option(inner))
        }
        Type::Array(inner) => {
            let inner = instantiate_field_type(codegen, *inner, bindings, next)?;
            rebuild(Type::Array(inner))
        }
        Type::Queue(inner) => {
            let inner = instantiate_field_type(codegen, *inner, bindings, next)?;
            rebuild(Type::Queue(inner))
        }
        Type::Stack(inner) => {
            let inner = instantiate_field_type(codegen, *inner, bindings, next)?;
            rebuild(Type::Stack(inner))
        }
        Type::Set(inner) => {
            let inner = instantiate_field_type(codegen, *inner, bindings, next)?;
            rebuild(Type::Set(inner))
        }
        Type::Atomic(inner) => {
            let inner = instantiate_field_type(codegen, *inner, bindings, next)?;
            rebuild(Type::Atomic(inner))
        }
        Type::BoundedArray { element, capacity } => {
            let element = instantiate_field_type(codegen, *element, bindings, next)?;
            rebuild(Type::BoundedArray {
                element,
                capacity: *capacity,
            })
        }
        Type::BoundedQueue { element, capacity } => {
            let element = instantiate_field_type(codegen, *element, bindings, next)?;
            rebuild(Type::BoundedQueue {
                element,
                capacity: *capacity,
            })
        }
        Type::BoundedStack { element, capacity } => {
            let element = instantiate_field_type(codegen, *element, bindings, next)?;
            rebuild(Type::BoundedStack {
                element,
                capacity: *capacity,
            })
        }
        Type::Map(key, value) | Type::Ledger(key, value) => {
            let key = instantiate_field_type(codegen, *key, bindings, next)?;
            let value = instantiate_field_type(codegen, *value, bindings, next)?;
            rebuild(match codegen.ty(ty) {
                Type::Map(_, _) => Type::Map(key, value),
                _ => Type::Ledger(key, value),
            })
        }
        Type::Tuple(members) => {
            let members = members
                .iter()
                .map(|member| instantiate_field_type(codegen, *member, bindings, next))
                .collect::<Option<Vec<_>>>()?;
            rebuild(Type::Tuple(members))
        }
        Type::Applied(base, args) => {
            let base = instantiate_field_type(codegen, *base, bindings, next)?;
            let args = args
                .iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => Some(radix_types::AppliedArg::Type(
                        instantiate_field_type(codegen, *id, bindings, next)?,
                    )),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                        Some(*arg)
                    }
                })
                .collect::<Option<Vec<_>>>()?;
            rebuild(Type::Applied(base, args))
        }
        // Unhandled parameterized carriers, including unions, must not be
        // copied using their uninstantiated field type.
        _ => None,
    }
}

/// Emit `b ← copy c` for a genus value as a fresh instance built from the
/// source's fields, retaining identity between supported nested class fields.
pub(super) fn write_struct_duplicate(
    codegen: &SwiftCodegen<'_>,
    def_id: radix_hir::DefId,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let type_name = codegen.qualified_nominal_name(def_id);
    write_struct_fields_copy(codegen, def_id, None, &type_name, &[], source, true, writer)
}

pub(super) fn write_applied_struct_duplicate(
    codegen: &SwiftCodegen<'_>,
    def_id: radix_hir::DefId,
    ty: radix_types::TypeId,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let type_name = type_to_swift(codegen, ty)?;
    write_struct_fields_copy(
        codegen,
        def_id,
        Some(ty),
        &type_name,
        &[],
        source,
        true,
        writer,
    )
}

/// Whether `ty` mentions a generic type parameter, directly or inside a
/// container, so its spelling would name a symbol that only the enclosing
/// generic declaration binds.
fn type_mentions_param(codegen: &SwiftCodegen<'_>, ty: radix_types::TypeId, depth: u8) -> bool {
    if depth > 8 {
        return true;
    }
    let next = depth + 1;
    match codegen.ty(ty) {
        Type::Param(_) => true,
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::Queue(element)
        | Type::BoundedQueue { element, .. }
        | Type::Stack(element)
        | Type::BoundedStack { element, .. }
        | Type::Set(element)
        | Type::Atomic(element)
        | Type::Option(element)
        | Type::Ref(_, element)
        | Type::Alias(_, element) => type_mentions_param(codegen, *element, next),
        Type::Map(key, value) | Type::Ledger(key, value) => {
            type_mentions_param(codegen, *key, next) || type_mentions_param(codegen, *value, next)
        }
        Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
            .iter()
            .any(|member| type_mentions_param(codegen, *member, next)),
        Type::Record(fields) => fields
            .values()
            .any(|field| type_mentions_param(codegen, *field, next)),
        Type::Applied(base, args) => {
            type_mentions_param(codegen, *base, next)
                || args.iter().any(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => type_mentions_param(codegen, *id, next),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => false,
                })
        }
        _ => false,
    }
}

/// Emit array elements from object fields: `[v0, v1, ...]`.
fn write_array_from_fields(
    codegen: &SwiftCodegen<'_>,
    fields: &[HirObjectField],
    element_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("[");
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        match &field.key {
            HirObjectKey::Spread(spread_expr) => {
                generate_expr(codegen, spread_expr, writer)?;
            }
            _ => {
                if let Some(value) = &field.value {
                    super::bounded_string::write_typed_value(
                        codegen,
                        value,
                        Some(element_ty),
                        writer,
                    )?;
                }
            }
        }
    }
    writer.write("]");
    Ok(())
}

/// Emit dictionary entries from object fields: `[k0: v0, k1: v1, ...]`.
///
/// When the fields contain `HirObjectKey::Spread` entries, delegates to
/// [`generate_spread_dict_expr`] which uses `.merging()` chains since Swift
/// does not support spread syntax inside dictionary literals.
fn write_dict_from_fields(
    codegen: &SwiftCodegen<'_>,
    fields: &[HirObjectField],
    value_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let has_spread = fields
        .iter()
        .any(|f| matches!(f.key, HirObjectKey::Spread(_)));
    if has_spread {
        return generate_spread_dict_expr(codegen, fields, value_ty, writer);
    }

    writer.write("[");
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        match &field.key {
            HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                let key_str = codegen.resolve_symbol(*name);
                writer.write("\"");
                writer.write(key_str);
                writer.write("\"");
            }
            HirObjectKey::Computed(expr) => {
                generate_expr(codegen, expr, writer)?;
            }
            HirObjectKey::Spread(_) => {
                // Spread entries were routed to `generate_spread_dict_expr` above.
                return Err(CodegenError {
                    message: "spread entry inside a plain dictionary literal".to_owned(),
                    args: Vec::new(),
                });
            }
        }
        writer.write(": ");
        if let Some(value) = &field.value {
            super::bounded_string::write_typed_value(codegen, value, Some(value_ty), writer)?;
        }
    }
    writer.write("]");
    Ok(())
}

/// Emit a dictionary literal with spread using Swift `.merging()` chains.
///
/// Swift does not support spread syntax in dictionary literals. We partition
/// the fields into alternating groups of [literal-group, spread, literal-group, ...]
/// and chain them with `.merging()`:
///
/// ```swift
/// [k1: v1].merging(spreadExpr) { (_, new) in new }.merging([k3: v3]) { (_, new) in new }
/// ```
fn generate_spread_dict_expr(
    codegen: &SwiftCodegen<'_>,
    fields: &[HirObjectField],
    value_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Partition into alternating groups.
    enum Group<'a> {
        /// Literal key-value pairs that can be emitted as `[k: v, ...]`.
        Literal(Vec<(LiteralKey<'a>, Option<&'a HirExpression>)>),
        /// A spread expression whose elements are merged into the result.
        Spread(&'a HirExpression),
    }

    /// A dictionary-literal key inside a merge chain: an identifier/string
    /// key (carried pre-quoted) or a computed key expression.
    enum LiteralKey<'a> {
        Name(String),
        Computed(&'a HirExpression),
    }

    let mut groups: Vec<Group<'_>> = Vec::new();
    let mut current_literal: Vec<(LiteralKey<'_>, Option<&HirExpression>)> = Vec::new();

    for field in fields {
        let key = match &field.key {
            HirObjectKey::Spread(spread_expr) => {
                if !current_literal.is_empty() {
                    groups.push(Group::Literal(std::mem::take(&mut current_literal)));
                }
                groups.push(Group::Spread(spread_expr));
                continue;
            }
            HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                LiteralKey::Name(format!("\"{}\"", codegen.resolve_symbol(*name)))
            }
            HirObjectKey::Computed(expr) => LiteralKey::Computed(expr),
        };
        current_literal.push((key, field.value.as_ref()));
    }
    if !current_literal.is_empty() {
        groups.push(Group::Literal(current_literal));
    }

    // Emit the merge chain: literal groups and spreads are chained with
    // `.merging(x) { (_, new) in new }` so each non-first group opens and
    // closes exactly once.
    let mut first = true;
    for group in &groups {
        if !first {
            writer.write(".merging(");
        }

        match group {
            Group::Literal(pairs) => {
                writer.write("[");
                for (i, (key, value)) in pairs.iter().enumerate() {
                    if i > 0 {
                        writer.write(", ");
                    }
                    match key {
                        LiteralKey::Name(name) => writer.write(name),
                        LiteralKey::Computed(expr) => {
                            generate_expr(codegen, expr, writer)?;
                        }
                    }
                    writer.write(": ");
                    if let Some(val) = value {
                        super::bounded_string::write_typed_value(
                            codegen,
                            val,
                            Some(value_ty),
                            writer,
                        )?;
                    }
                }
                writer.write("]");
            }
            Group::Spread(spread_expr) => {
                generate_expr(codegen, spread_expr, writer)?;
            }
        }

        if !first {
            writer.write(") { (_, new) in new }");
        }
        first = false;
    }

    Ok(())
}

/// Emit set elements from object fields: `[e0, e1, ...]`.
///
/// A `HirObjectKey::Spread` entry (`copia<T> { … } from source`) carries the
/// copy source in its key, not in `field.value`; the source joins the literal
/// with Swift's array concatenation (`[e0] + source`) so no source element is
/// dropped. A lone spread is the source itself.
fn write_set_from_fields(
    codegen: &SwiftCodegen<'_>,
    fields: &[HirObjectField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Swift set literals have no spread operator: partition into alternating
    // groups of literal values and copy sources and concatenate the groups.
    enum Group<'a> {
        Values(Vec<&'a HirExpression>),
        Spread(&'a HirExpression),
    }

    let mut groups: Vec<Group<'_>> = Vec::new();
    let mut current_values: Vec<&HirExpression> = Vec::new();
    for field in fields {
        match &field.key {
            HirObjectKey::Spread(spread_expr) => {
                if !current_values.is_empty() {
                    groups.push(Group::Values(std::mem::take(&mut current_values)));
                }
                groups.push(Group::Spread(spread_expr));
            }
            _ => {
                if let Some(value) = &field.value {
                    current_values.push(value);
                }
            }
        }
    }
    if !current_values.is_empty() {
        groups.push(Group::Values(current_values));
    }

    if groups.is_empty() {
        // Keep the empty literal spelled as before (`Set([])`), not `Set()`.
        writer.write("[]");
        return Ok(());
    }

    for (i, group) in groups.iter().enumerate() {
        if i > 0 {
            writer.write(" + ");
        }
        match group {
            Group::Values(values) => {
                writer.write("[");
                for (j, value) in values.iter().enumerate() {
                    if j > 0 {
                        writer.write(", ");
                    }
                    generate_expr(codegen, value, writer)?;
                }
                writer.write("]");
            }
            Group::Spread(spread_expr) => {
                // A set-typed source is a Swift `Set`, and `[T] + Set<T>` is
                // not a Swift operator; materialize it as an array so the
                // concatenation is `[T] + [T]`.
                if spread_source_is_set(codegen, spread_expr) {
                    writer.write("Array(");
                    generate_expr(codegen, spread_expr, writer)?;
                    writer.write(")");
                } else {
                    generate_expr(codegen, spread_expr, writer)?;
                }
            }
        }
    }
    Ok(())
}

/// Whether a set-literal copy source is itself a Swift `Set`, looking through
/// references and aliases. Such a source cannot meet an array literal under
/// `+` without an explicit `Array(...)` materialization.
fn spread_source_is_set(codegen: &SwiftCodegen<'_>, spread_expr: &HirExpression) -> bool {
    let Some(start) = spread_expr.ty else {
        return false;
    };
    let mut ty = start;
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    matches!(codegen.types.get(ty), Type::Set(_))
}

/// Emit iteration over a collection: `for elem in collection { ... }`.
pub(super) fn generate_collection_iter_expr(
    codegen: &SwiftCodegen<'_>,
    mode: HirForMode,
    coordinate_name: Option<radix_lexer::Symbol>,
    binding_name: radix_lexer::Symbol,
    mutable: bool,
    iter: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let held_temp = codegen
        .product_entry(iter.id)
        .and_then(|entry| match entry {
            super::product::HeldEntry::Collection { temp } => Some(temp),
            _ => None,
        });
    let write_source = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
        if let Some(temp) = held_temp.as_deref() {
            writer.write(temp);
            Ok(())
        } else {
            super::generate_expr_paren_if_closure(codegen, iter, writer)
        }
    };
    let binding = prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(binding_name));
    writer.write(super::control::for_keyword(mutable));

    if tensor_element_type(codegen, iter.ty).is_some() {
        if mode != HirForMode::From {
            return Err(not_yet("Tensor"));
        }
        if let Some(coordinate) = coordinate_name {
            let Some((_, shape)) = iter.ty.and_then(|ty| tensor_type_parts(codegen, ty)) else {
                return Err(not_yet("Tensor"));
            };
            if !matches!(codegen.types.get_index(shape), IndexExpr::Tuple(axes) if axes.len() == 1)
            {
                return Err(not_yet("Tensor"));
            }
            // FaberTensor iterates in flat row-major order. For rank one, the
            // enumerated offset is the source coordinate used by `apud [i]`.
            writer.write("(");
            writer.write(&prefixed_binding_name(
                BindingKind::Local,
                codegen.resolve_symbol(coordinate),
            ));
            writer.write(", ");
            writer.write(&binding);
            writer.write(") in ");
            write_source(writer)?;
            writer.write(".enumerated()");
        } else {
            writer.write(&binding);
            writer.write(" in ");
            write_source(writer)?;
        }
        return Ok(());
    }

    // `itera de` → iterate over keys/indices, `itera ex` → iterate over values
    match mode {
        HirForMode::Ref => {
            // `de` iterates keys of a map or indices of a list.
            if let Some(iter_ty) = iter.ty {
                let mut iter_type = codegen.types.get(iter_ty);
                while let Type::Ref(_, inner) | Type::Alias(_, inner) = iter_type {
                    iter_type = codegen.types.get(*inner);
                }
                match iter_type {
                    Type::Map(_, _) => {
                        writer.write(&binding);
                        writer.write(" in ");
                        write_source(writer)?;
                        writer.write(".keys");
                    }
                    Type::Array(_) | Type::BoundedArray { .. } => {
                        writer.write(&binding);
                        writer.write(" in ");
                        write_source(writer)?;
                        writer.write(".indices");
                    }
                    _ => {
                        writer.write(&binding);
                        writer.write(" in ");
                        write_source(writer)?;
                    }
                }
            } else {
                writer.write(&binding);
                writer.write(" in ");
                write_source(writer)?;
            }
        }
        HirForMode::From => {
            // `ex` iterates key-value pairs or values.
            if let Some(iter_ty) = iter.ty {
                let mut iter_type = codegen.types.get(iter_ty);
                while let Type::Ref(_, inner) | Type::Alias(_, inner) = iter_type {
                    iter_type = codegen.types.get(*inner);
                }
                if let Type::Enum(def) = iter_type
                    && matches!(iter.kind, HirExpressionKind::Path(path_def) if path_def == *def)
                    && let Some(enum_item) = codegen.enum_item(*def)
                    && enum_item.type_params.is_empty()
                    && enum_item.commune_fields.is_empty()
                    && enum_item
                        .variants
                        .iter()
                        .all(|variant| variant.fields.is_empty())
                {
                    writer.write(&binding);
                    writer.write(" in [");
                    for (index, variant) in enum_item.variants.iter().enumerate() {
                        if index > 0 {
                            writer.write(", ");
                        }
                        writer.write(&codegen.resolve_ident(enum_item.name));
                        writer.write(".");
                        writer.write(&codegen.resolve_ident(variant.name));
                    }
                    writer.write("]");
                    return Ok(());
                }
                if let Some(adapter) = text_element_adapter(iter_type) {
                    // Text binds `littera` (D10.1), one `Unicode.Scalar`
                    // per step, with no non-ASCII trap.
                    writer.write(&binding);
                    writer.write(" in (");
                    write_source(writer)?;
                    writer.write(")");
                    writer.write(adapter);
                } else if let Type::Map(_, _) = iter_type {
                    // iterate over key-value pairs: `for (key, value) in tabula`;
                    // an `at [k]` coordinate names the key and the element
                    // binding names the value. Without a coordinate the
                    // binding takes the value and the key is discarded.
                    writer.write("(");
                    if let Some(coordinate) = coordinate_name {
                        writer.write(&prefixed_binding_name(
                            BindingKind::Local,
                            codegen.resolve_symbol(coordinate),
                        ));
                    } else {
                        writer.write("_");
                    }
                    writer.write(", ");
                    writer.write(&binding);
                    writer.write(") in ");
                    write_source(writer)?;
                } else if matches!(
                    iter_type,
                    Type::Array(_)
                        | Type::BoundedArray { .. }
                        | Type::Queue(_)
                        | Type::BoundedQueue { .. }
                        | Type::Stack(_)
                        | Type::BoundedStack { .. }
                ) {
                    let is_stack = matches!(iter_type, Type::Stack(_) | Type::BoundedStack { .. });
                    // A stack's access order is top-first, while a queue and
                    // list retain their stored order.
                    if let Some(coordinate) = coordinate_name {
                        writer.write("(");
                        writer.write(&prefixed_binding_name(
                            BindingKind::Local,
                            codegen.resolve_symbol(coordinate),
                        ));
                        writer.write(", ");
                        writer.write(&binding);
                        writer.write(") in ");
                        write_source(writer)?;
                        if is_stack {
                            writer.write(".reversed()");
                        }
                        writer.write(".enumerated()");
                    } else {
                        writer.write(&binding);
                        writer.write(" in ");
                        write_source(writer)?;
                        if is_stack {
                            writer.write(".reversed()");
                        }
                    }
                } else {
                    writer.write(&binding);
                    writer.write(" in ");
                    write_source(writer)?;
                }
            } else {
                writer.write(&binding);
                writer.write(" in ");
                write_source(writer)?;
            }
        }
        HirForMode::Range => {
            // `ab` is stepped iteration — already handled by range lowering
            writer.write(&binding);
            writer.write(" in ");
            write_source(writer)?;
        }
    }

    Ok(())
}

/// Element adapter for `itera ex` over bare text (D10.1): `text` walks its
/// Unicode scalars; `ascii` (`[UInt8]`) lifts each byte to its scalar.
fn text_element_adapter(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Primitive(Primitive::String) => Some(".unicodeScalars"),
        Type::Primitive(Primitive::Ascii) => {
            Some(".map({ (b) -> Unicode.Scalar in Unicode.Scalar(b) })")
        }
        _ => None,
    }
}

/// Emit a checked text window `text[start‥end]` as a `String` in Swift.
///
/// WHY: Swift `String` has no integer range subscript, and a text range
/// outside the value dies (the MIR runner: `text range a‥b outside 0‥len`).
/// The window is taken over `unicodeScalars`, so it is by Unicode scalar
/// value, and a start past the end or an end past the length traps via
/// `faberFail` with the runner's message.
///
/// A `step` keeps every step-th scalar of the window, counted from its start
/// (the TS emitter's rule); the step must be positive. Swift has no
/// `String` subscript by range, so the result is built over
/// `String.UnicodeScalarView`, never the generic `Array(...)` slice path.
/// The bounds keep their own integer types and are normalized by the shared
/// `faberWindowBounds` helper before any comparison or inclusive advance.
fn generate_textus_window_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    inclusive: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ let _fabrecv = ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("; let _fablo = ");
    generate_expr(codegen, start, writer)?;
    writer.write("; let _fabend = ");
    generate_expr(codegen, end, writer)?;
    if let Some(step) = step {
        writer.write("; let _fabstep = ");
        generate_expr(codegen, step, writer)?;
        // A non-positive computed step is an ordinary program-logic fault with
        // the runner's words, not a Swift precondition trap.
        writer.write("; if _fabstep <= 0 { faberFail(\"interval step must be positive\", 70) }");
    }
    writer.write("; let _fabchars = _fabrecv.unicodeScalars; let _fabcount = _fabchars.count");
    write_checked_window(codegen, "_fabcount", "text", inclusive, writer);
    writer.write(
        "; let _fabstart = _fabchars.index(_fabchars.startIndex, offsetBy: _fabrange.lowerBound); \
         let _fabstop = _fabchars.index(_fabstart, offsetBy: _fabrange.count); ",
    );
    if step.is_some() {
        writer.write(
            "let _fabstride = faberWindowStep(_fabstep, _fabcount); \
             var _fabview = String.UnicodeScalarView(); var _fabpos = _fabstart; \
             while _fabpos < _fabstop { _fabview.append(_fabchars[_fabpos]); \
             guard let _fabnext = _fabchars.index(_fabpos, offsetBy: _fabstride, limitedBy: _fabstop) else { break }; \
             _fabpos = _fabnext }; return String(_fabview) })()",
        );
    } else {
        writer.write("return String(_fabchars[_fabstart..<_fabstop]) })()");
    }
    Ok(())
}

/// Emit a stepped list window `xs[start‥end step n]` as a fresh `[T]`.
///
/// WHY: Swift has no `Array` subscript taking a `StrideTo`, so the staged
/// `stride(from:to:by:)` value cannot index the receiver. The window is
/// appended element by element instead, the last element below the exclusive
/// bound `end` (inclusive bounds add one, as the textus window does). The
/// step must be positive. The range must run forward and lie fully inside
/// `0‥count`, or the run dies: a reversed or negative empty range would
/// otherwise stride to an empty result instead of trapping, so the bounds are
/// checked up front, as the textus window does. A bounded list
/// `lista<T, magnitudo N>` shares the `[T]` carrier (its capacity is a construction
/// fact, never a bound here), so it takes the same window.
fn generate_lista_window_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    step: &HirExpression,
    inclusive: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(
        Type::Array(element_ty)
        | Type::BoundedArray {
            element: element_ty,
            ..
        },
    ) = peeled_object_type(codegen, object)
    else {
        return Err(not_yet("stepped range window"));
    };
    writer.write("({ let _fabrecv = ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("; let _fablo = ");
    generate_expr(codegen, start, writer)?;
    writer.write("; let _fabend = ");
    generate_expr(codegen, end, writer)?;
    writer.write("; let _fabstep = ");
    generate_expr(codegen, step, writer)?;
    // A non-positive computed step is an ordinary program-logic fault with
    // the runner's words, not a Swift precondition trap.
    writer.write("; if _fabstep <= 0 { faberFail(\"interval step must be positive\", 70) }");
    write_checked_window(codegen, "_fabrecv.count", "list", inclusive, writer);
    writer.write("; var _fabout: [");
    writer.write(&type_to_swift(codegen, *element_ty)?);
    writer.write(
        "] = []; for _fabn in stride(from: _fabrange.lowerBound, to: _fabrange.upperBound, \
         by: faberWindowStep(_fabstep, _fabrecv.count)) { \
         _fabout.append(_fabrecv[_fabn]) }; return _fabout })()",
    );
    Ok(())
}

/// Bind `_fabrange`, the checked half-open window `_fablo‥_fabend` inside
/// `0‥count`, through the shared `faberWindowBounds` helper: a negative bound
/// dies with the index words before an inclusive end is advanced, and the
/// bounds are widened exactly before they are compared.
fn write_checked_window(
    codegen: &SwiftCodegen<'_>,
    count: &str,
    kind: &str,
    inclusive: bool,
    writer: &mut CodeWriter,
) {
    codegen.uses_trap_helpers.set(true);
    writer.write(&format!(
        "; let _fabrange = faberWindowBounds(_fablo, _fabend, inclusive: {inclusive}, {count}, \"{kind}\")"
    ));
}

/// Emit an unstepped slice range access: `lista[a‥b]` → a fresh `[T]` copied
/// from the checked half-open window, as [`generate_lista_window_expr`] does
/// for a stepped one.
///
/// WHY: the raw `Array(xs[Int(a)..<Int(b)])` subscript dies in a Swift
/// precondition on a negative or oversized bound, where the MIR runner
/// raises the negative-index or outside-window words (`xs[lo‥hi]` outside
/// `0‥len`). The receiver, start and end are bound in order, then the bounds
/// are normalized through the shared `faberWindowBounds` helper, so an
/// ordinary list window fails exactly like a stepped or text one.
pub(super) fn generate_slice_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    inclusive: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ let _fabrecv = ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("; let _fablo = ");
    generate_expr(codegen, start, writer)?;
    writer.write("; let _fabend = ");
    generate_expr(codegen, end, writer)?;
    write_checked_window(codegen, "_fabrecv.count", "list", inclusive, writer);
    writer.write("; return Array(_fabrecv[_fabrange]) })()");
    Ok(())
}

/// Peel access markers, type aliases, and reference wrappers from a type.
fn peel_collection_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        ty = codegen.types.peel_access_marker(ty).1;
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

/// `ordina(key)` / `ordinata(key)` (D1.7) as a sorted copy.
///
/// WHY: Swift documents `sorted(by:)` as not guaranteed stable, so the
/// offset breaks key ties explicitly. Text keys compare their scalar views
/// (code-point order, as D1.6 does for `≺`); Swift `String <` would compare
/// canonical equivalents instead.
fn write_sort_by_key(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    key: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let key_ret = match key
        .ty
        .map(|ty| codegen.types.get(peel_collection_type(codegen, ty)))
    {
        Some(Type::Func(sig)) => peel_collection_type(codegen, sig.ret),
        _ => {
            return Err(CodegenError {
                message: "Swift ordina key selector has no function type".to_owned(),
                args: vec![],
            });
        }
    };
    let elem = match receiver
        .ty
        .map(|ty| codegen.types.get(peel_collection_type(codegen, ty)))
    {
        Some(Type::Array(elem) | Type::BoundedArray { element: elem, .. }) => *elem,
        _ => {
            return Err(CodegenError {
                message: "Swift ordina receiver is not a lista".to_owned(),
                args: vec![],
            });
        }
    };
    let elem_swift = type_to_swift(codegen, elem)?;
    let key_swift = type_to_swift(codegen, key_ret)?;
    let less = if matches!(
        codegen.types.get(key_ret),
        Type::Primitive(Primitive::String)
    ) {
        "{ (x: String, y: String) -> Bool in x.unicodeScalars.lexicographicallyPrecedes(y.unicodeScalars) }"
            .to_owned()
    } else {
        format!("{{ (x: {key_swift}, y: {key_swift}) -> Bool in x < y }}")
    };
    writer.write(&format!(
        "{{ () -> [{elem_swift}] in let __key: ({elem_swift}) -> {key_swift} = "
    ));
    generate_expr(codegen, key, writer)?;
    writer.write(&format!("; let __less = {less}; return "));
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(
        ".enumerated().sorted { let ka = __key($0.element), kb = __key($1.element); \
         return __less(ka, kb) || (!__less(kb, ka) && $0.offset < $1.offset) }.map { $0.element } }()",
    );
    Ok(())
}

/// Emit a method call on a collection receiver.
///
/// `set.mappata(f)`: Swift's `Set.map` returns an `Array`, so the mapped
/// elements are rebuilt into a `Set`. A closure that returns a narrower
/// carrier than the result set's element (a `u8` store into a `set<int>`)
/// converts each element to the result element type.
///
/// Returns `false` for any other receiver or method, leaving it to
/// [`generate_method_call_expr`].
pub(super) fn try_generate_set_map(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[HirCallArg],
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let is_set = receiver
        .ty
        .map(|ty| codegen.types.peel_access_marker(ty).1)
        .is_some_and(|ty| matches!(codegen.types.get(ty), Type::Set(_)));
    if !is_set
        || IntrinsicId::from_canonical_key(codegen.resolve_symbol(method)) != Some(IntrinsicId::Map)
        || args.len() != 1
    {
        return Ok(false);
    }
    let closure_ret = args[0].expr.ty.and_then(|ty| match codegen.types.get(ty) {
        Type::Func(sig) => Some(sig.ret),
        _ => None,
    });
    let out_elem = result_ty.and_then(|ty| match codegen.types.get(ty) {
        Type::Set(elem) => Some(*elem),
        _ => None,
    });
    writer.write("Set(");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(".map ");
    write_higher_order_arg(codegen, args, 0, writer)?;
    if let (Some(closure_ret), Some(out_elem)) = (closure_ret, out_elem) {
        let from = type_to_swift(codegen, closure_ret)?;
        let to = type_to_swift(codegen, out_elem)?;
        if from != to {
            writer.write(&format!(".map {{ {to}($0) }}"));
        }
    }
    writer.write(")");
    Ok(true)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QueueStackKind {
    Queue,
    Stack,
}

fn queue_stack_kind(ty: &Type) -> Option<QueueStackKind> {
    match ty {
        Type::Queue(_) | Type::BoundedQueue { .. } => Some(QueueStackKind::Queue),
        Type::Stack(_) | Type::BoundedStack { .. } => Some(QueueStackKind::Stack),
        _ => None,
    }
}

fn bounded_queue_stack_capacity(
    codegen: &SwiftCodegen<'_>,
    ty: Option<TypeId>,
) -> Result<Option<u64>, CodegenError> {
    let Some(ty) = ty else {
        return Ok(None);
    };
    let ty = peel_collection_type(codegen, ty);
    let (Type::BoundedQueue { capacity, .. } | Type::BoundedStack { capacity, .. }) =
        codegen.types.get(ty)
    else {
        return Ok(None);
    };
    match codegen.types.get_index(*capacity) {
        IndexExpr::Literal(capacity) => Ok(Some(*capacity)),
        _ => Err(CodegenError::not_yet(
            "Swift bounded queue/stack append requires a literal capacity".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_queue_stack_symbolic_capacity_unsupported",
            )],
        )),
    }
}

/// Emit queue/stack intrinsics over the shared native `[T]` carrier. Bounded
/// pushes throw through Faber's alternate-exit channel; FIFO/LIFO order is
/// supplied by the distinct pop and iteration paths.
fn generate_queue_stack_method_call(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    kind: QueueStackKind,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match (
        kind,
        IntrinsicId::from_canonical_key(method_name),
        args.len(),
    ) {
        (_, Some(IntrinsicId::Append), 1) => {
            if let Some(capacity) = bounded_queue_stack_capacity(codegen, receiver.ty)? {
                codegen.uses_runtime_error.set(true);
                write_bounded_append(
                    codegen,
                    receiver,
                    capacity,
                    true,
                    |writer| generate_expr(codegen, &args[0].expr, writer),
                    writer,
                )?;
            } else {
                generate_mutating_receiver_expr(codegen, receiver, writer)?;
                writer.write(".append(");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(")");
            }
            Ok(true)
        }
        (QueueStackKind::Queue, Some(IntrinsicId::RemoveFirst), 0)
        | (QueueStackKind::Stack, Some(IntrinsicId::RemoveLast), 0) => {
            write_collection_pop(codegen, receiver, kind == QueueStackKind::Queue, writer)?;
            Ok(true)
        }
        (_, Some(IntrinsicId::Length), 0) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".count");
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Maps the collection method surface to Swift: list access/query
/// (`primus`/`ultimus`/`accipe`/`vacua`/`continet`), copy/slice/reorder
/// (`addita`/`sectio`/`prima`/`ultima`/`omissa`/`inversa`/`ordinata`),
/// mutation (`adde`/`appende`/`decapita`/`detrahe`/`inverte`/`ordina`),
/// higher-order (`filtrata`/`mappata`/`reducta`), map access/mutation
/// (`pone`/`accipe`/`habet`/`dele`/`longitudo`/`vacua`), and the legacy
/// `remove`/`longitudo` mappings. Unmapped methods fall through to the
/// generic `.method(args)` call shape.
pub(super) fn generate_method_call_expr(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A `ref` access view or an alias of a collection is still that
    // collection: peel access markers and aliases before classifying the
    // receiver.
    let receiver_ty = receiver.ty.map(|ty| peel_collection_type(codegen, ty));
    let method_name = codegen.resolve_symbol(method);
    if let Some(kind) = receiver_ty.and_then(|ty| queue_stack_kind(codegen.types.get(ty)))
        && generate_queue_stack_method_call(codegen, receiver, kind, method_name, args, writer)?
    {
        return Ok(());
    }
    if matrix_type_parts(codegen, receiver.ty).is_some() {
        match (
            (IntrinsicId::from_canonical_key(method_name), method_name),
            args,
        ) {
            ((_, "added"), [other]) => {
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(".added(");
                generate_expr(codegen, &other.expr, writer)?;
                writer.write(")");
            }
            ((Some(IntrinsicId::Get), _), [indices]) => {
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(".get(");
                write_tensor_indices(codegen, &indices.expr, writer)?;
                writer.write(")");
            }
            ((Some(IntrinsicId::At), _), [indices]) => {
                let unhandled = write_tensor_throw_prefix(codegen, writer);
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(".readElement(");
                write_tensor_indices(codegen, &indices.expr, writer)?;
                writer.write(")");
                write_tensor_throw_suffix(unhandled, writer);
            }
            ((Some(IntrinsicId::Set), _), [indices, value]) => {
                let unhandled = write_tensor_throw_prefix(codegen, writer);
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(".set(");
                write_tensor_indices(codegen, &indices.expr, writer)?;
                writer.write(", ");
                generate_expr(codegen, &value.expr, writer)?;
                writer.write(")");
                write_tensor_throw_suffix(unhandled, writer);
            }
            ((Some(IntrinsicId::Length), _), []) => {
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(".length()");
            }
            _ => return Err(not_yet("Matrix")),
        }
        return Ok(());
    }
    if sparsa_type_parts(codegen, receiver.ty).is_some() {
        return generate_sparsa_method_call(codegen, receiver, method_name, args, writer);
    }
    if tensor_element_type(codegen, receiver.ty).is_some() {
        return generate_tensor_method_call(codegen, receiver, method_name, args, writer);
    }
    if let Some((element, width)) = super::vector::vector_type_parts(codegen, receiver.ty) {
        return super::vector::generate_vector_method_call(
            codegen,
            receiver,
            element,
            width,
            method_name,
            args,
            writer,
        );
    }
    let is_collection = receiver_ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(ty),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::BoundedBytes { .. }
                | Type::Queue(_)
                | Type::BoundedQueue { .. }
                | Type::Stack(_)
                | Type::BoundedStack { .. }
                | Type::Map(_, _)
                | Type::Sparse(_, _)
                | Type::Set(_)
                | Type::Primitive(Primitive::Bytes)
        )
    });

    if !is_collection {
        // Non-collection method calls — deferred to SC-004.
        return Err(CodegenError::not_yet(
            "Swift method call lowering for non-collection types is not yet implemented (SC-004)"
                .to_owned(),
            vec![],
        ));
    }

    // Catalog-identified intrinsics (set algebra, argmax/argmin, sort) first;
    // the name arms below keep everything the catalog path does not take.
    if super::intrinsic::try_generate_receiver_intrinsic(codegen, receiver, method, args, writer)? {
        return Ok(());
    }

    // The sink method on a collection receiver is the write `⇇` lowers to:
    // append on a list, insert on a set.
    if (method_name == "sink"
        || IntrinsicId::from_canonical_key(method_name) == Some(IntrinsicId::Sink))
        && receiver_ty.is_some_and(|ty| {
            matches!(
                codegen.types.get(ty),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::BoundedBytes { .. }
                    | Type::Set(_)
            )
        })
    {
        let Some(payload_ty) = receiver_ty else {
            return Err(CodegenError {
                message: "sink method receiver is missing its type".to_owned(),
                args: vec![],
            });
        };
        let Some(item) = args.first() else {
            return Err(CodegenError {
                message: "the sink method writes exactly one item".to_owned(),
                args: vec![],
            });
        };
        write_sink_write(codegen, receiver, payload_ty, &item.expr, writer)?;
        return Ok(());
    }

    let is_array = receiver_ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(ty),
            Type::Array(_) | Type::BoundedArray { .. } | Type::BoundedBytes { .. }
        )
    });

    if generate_access_query_method(codegen, receiver, method_name, args, is_array, writer)?
        || generate_copy_reorder_method(codegen, receiver, method_name, args, writer)?
        || generate_mutation_method(codegen, receiver, method_name, args, writer)?
        || generate_higher_order_method(codegen, receiver, method_name, args, writer)?
        || generate_map_method(codegen, receiver, method_name, args, writer)?
    {
        return Ok(());
    }
    generate_generic_method_call(codegen, receiver, method_name, args, writer)
}

/// Emit collection access and query methods when recognized.
fn generate_access_query_method(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    is_array: bool,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match (IntrinsicId::from_canonical_key(method_name), method_name) {
        (Some(IntrinsicId::First), _) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".first");
        }
        (Some(IntrinsicId::Last), _) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".last");
        }
        (Some(IntrinsicId::Get), _) if is_array => {
            // lista accipe(i) → nil-safe subscript (CTO8-4 eval-once). The
            // closure's result type is spelled: an enclosing coercion (`Int(
            // …  ?? 0)`) would otherwise steer the inference to the coerced
            // optional and reject the element ternary.
            let result = receiver.ty.and_then(|ty| {
                let mut ty = ty;
                let element = loop {
                    match codegen.types.get(ty) {
                        Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                        Type::Array(element) | Type::BoundedArray { element, .. } => {
                            break Some(*element);
                        }
                        _ => break None,
                    }
                };
                element.and_then(|element| type_to_swift(codegen, element).ok())
            });
            match result {
                Some(element) => {
                    writer.write("({ () -> ");
                    writer.write(&element);
                    writer.write("? in let ");
                }
                None => writer.write("({ let "),
            }
            writer.write(NIL_SAFE_RECEIVER_TEMP);
            writer.write(" = ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("; let ");
            writer.write(NIL_SAFE_INDEX_TEMP);
            writer.write(" = ");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write("; return ");
            writer.write(NIL_SAFE_RECEIVER_TEMP);
            writer.write(".indices.contains(");
            writer.write(NIL_SAFE_INDEX_TEMP);
            writer.write(") ? ");
            writer.write(NIL_SAFE_RECEIVER_TEMP);
            writer.write("[");
            writer.write(NIL_SAFE_INDEX_TEMP);
            writer.write("] : nil })()");
        }
        (Some(IntrinsicId::Get), _) => {
            // Optional-valued map entries read as V??; flatten to V? as before.
            let optional_value = receiver.ty.and_then(|ty| match codegen.types.get(ty) {
                Type::Map(_, value) if matches!(codegen.types.get(*value), Type::Option(_)) => {
                    Some(*value)
                }
                _ => None,
            });
            if optional_value.is_some() {
                writer.write("(");
            }
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("[");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write("]");
            if let Some(value_ty) = optional_value {
                writer.write(".flatMap { $0 } as ");
                writer.write(&crate::types::type_to_swift(codegen, value_ty)?);
                writer.write(")");
            }
        }
        (Some(IntrinsicId::IsEmpty), _) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".isEmpty");
        }
        (Some(IntrinsicId::Contains), _) => {
            let is_map = receiver.ty.is_some_and(|ty| {
                matches!(
                    codegen.types.get(codegen.types.peel_access_marker(ty).1),
                    Type::Map(_, _)
                )
            });
            if is_map {
                writer.write("(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("[");
                write_call_arg(codegen, args, 0, writer)?;
                writer.write("] != nil)");
            } else {
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(".contains(");
                write_call_arg(codegen, args, 0, writer)?;
                writer.write(")");
            }
        }
        (Some(IntrinsicId::Sum), _) if is_array && args.is_empty() => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".reduce(0, +)");
        }
        (Some(IntrinsicId::Length), _) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".count");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Emit collection copy, slicing, and reorder methods when recognized.
fn generate_copy_reorder_method(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match (IntrinsicId::from_canonical_key(method_name), method_name) {
        (Some(IntrinsicId::Added), _) => {
            writer.write("(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(" + [");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write("])");
        }
        (Some(IntrinsicId::Slice), _) => {
            writer.write("Array(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("[");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write("..<");
            write_call_arg(codegen, args, 1, writer)?;
            writer.write("])");
        }
        (Some(IntrinsicId::Take), _) => {
            writer.write("Array(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".prefix(");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write("))");
        }
        (Some(IntrinsicId::TakeLast), _) => {
            writer.write("Array(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".suffix(");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write("))");
        }
        (Some(IntrinsicId::Drop), _) => {
            writer.write("Array(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".dropFirst(");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write("))");
        }
        (Some(IntrinsicId::Invert), _) => {
            writer.write("Array(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".reversed())");
        }
        (Some(IntrinsicId::Sorted), _) if args.len() == 1 => {
            write_sort_by_key(codegen, receiver, &args[0].expr, writer)?;
        }
        (Some(IntrinsicId::Sort), _) if args.len() == 1 => {
            generate_mutating_receiver_expr(codegen, receiver, writer)?;
            writer.write(" = ");
            write_sort_by_key(codegen, receiver, &args[0].expr, writer)?;
        }
        (Some(IntrinsicId::Sorted), _) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".sorted()");
        }
        (Some(IntrinsicId::Join), _)
            if args.len() == 1 && receiver_element_is_text(codegen, receiver) =>
        {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".joined(separator: ");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Return a bounded array's literal capacity after peeling access and alias wrappers.
fn bounded_array_capacity(
    codegen: &SwiftCodegen<'_>,
    ty: Option<TypeId>,
) -> Result<Option<u64>, CodegenError> {
    let Some(ty) = ty else {
        return Ok(None);
    };
    let ty = peel_collection_type(codegen, ty);
    let (Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity }) =
        codegen.types.get(ty)
    else {
        return Ok(None);
    };
    let IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity) else {
        return Err(CodegenError::not_yet(
            "a bounded array with a symbolic capacity is not supported in the Swift backend"
                .to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_bounded_array_symbolic_capacity_unsupported",
            )],
        ));
    };
    Ok(Some(*capacity))
}

fn write_bound_mutating_receiver(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    is_outermost: bool,
    next_idx: &mut usize,
    bindings: &mut CodeWriter,
    place: &mut String,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Index(object, index) => {
            write_bound_mutating_receiver(codegen, object, false, next_idx, bindings, place)?;
            if let Some((position, arity)) = tuple_position(codegen, object, index) {
                if arity != 1 || position != 0 {
                    place.push_str(&format!(".{position}"));
                }
            } else {
                let idx_name = format!("_fabidx{}", *next_idx);
                *next_idx += 1;
                bindings.write(&format!("let {idx_name} = "));
                super::exact::generate_index_operand(codegen, object, index, bindings)?;
                bindings.write("; ");
                place.push_str(&format!("[{idx_name}]"));
                if map_read_unwraps(codegen, object, expr.ty) {
                    codegen.uses_trap_helpers.set(true);
                    place.push_str(".faberMapValue");
                }
                if !is_outermost {
                    bindings.write(&format!("_ = {place}; "));
                }
            }
            Ok(())
        }
        HirExpressionKind::Field(object, field) => {
            write_bound_mutating_receiver(codegen, object, false, next_idx, bindings, place)?;
            place.push('.');
            place.push_str(&crate::ident::swift_ident(codegen.resolve_symbol(*field)));
            Ok(())
        }
        HirExpressionKind::NonNull(inner, _) => {
            write_bound_mutating_receiver(codegen, inner, false, next_idx, bindings, place)?;
            codegen.uses_trap_helpers.set(true);
            place.push_str(".faberUnwrapped");
            if !is_outermost {
                bindings.write(&format!("_ = {place}; "));
            }
            Ok(())
        }
        HirExpressionKind::Path(_) => {
            let mut tmp = CodeWriter::new();
            generate_narrowed_use_expr(codegen, expr, &mut tmp)?;
            place.push_str(&tmp.finish());
            Ok(())
        }
        _ => {
            let root_name = format!("_fabroot{}", *next_idx);
            *next_idx += 1;
            bindings.write(&format!("let {root_name} = "));
            generate_narrowed_use_expr(codegen, expr, bindings)?;
            bindings.write("; ");
            place.push_str(&root_name);
            Ok(())
        }
    }
}

fn write_bounded_append(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    capacity: u64,
    throws_overflow: bool,
    write_value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut bindings_writer = CodeWriter::new();
    let mut place = String::new();
    let mut next_idx = 0usize;
    write_bound_mutating_receiver(
        codegen,
        receiver,
        true,
        &mut next_idx,
        &mut bindings_writer,
        &mut place,
    )?;
    let bindings = bindings_writer.finish();

    let overflow_stmt = if throws_overflow {
        "throw FaberRuntimeError.error(\"queue/stack append overflow\")"
    } else {
        codegen.uses_trap_helpers.set(true);
        "faberFail(\"bounded collection push at capacity\", 70)"
    };

    let mut body_writer = CodeWriter::new();
    body_writer.write(&bindings);
    body_writer.write(&format!(
        "if {place}.count >= {capacity} {{ {overflow_stmt} }}; let _fabval = "
    ));
    codegen.within_throwing_closure(|| write_value(&mut body_writer))?;
    body_writer.write(&format!(
        "; if {place}.count >= {capacity} {{ {overflow_stmt} }}; {place}.append(_fabval)"
    ));
    let body = body_writer.finish();

    let (expr_try, has_await) = swift_expr_escaping_effects(&body);
    let has_try = throws_overflow || expr_try;
    let unhandled_throw = throws_overflow && codegen.at_read_try() == "try! ";
    if unhandled_throw {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { ");
    }
    match (has_try && !codegen.in_call_default.get(), has_await) {
        (true, true) => writer.write("try await "),
        (true, false) => writer.write("try "),
        (false, true) => writer.write("await "),
        (false, false) => {}
    }
    if has_try || has_await {
        let async_kw = if has_await { " async" } else { "" };
        let throws_kw = if has_try { " throws" } else { "" };
        writer.write(&format!("({{ (){async_kw}{throws_kw} -> Void in "));
    } else {
        writer.write("({ ");
    }
    writer.write(&body);
    writer.write(" })()");
    if unhandled_throw {
        writer.write(" }");
    }
    Ok(())
}

/// Emit an array append, checking a bounded receiver immediately before growth.
fn write_collection_append(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    write_value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(capacity) = bounded_array_capacity(codegen, receiver.ty)? {
        write_bounded_append(codegen, receiver, capacity, false, write_value, writer)?;
    } else {
        generate_mutating_receiver_expr(codegen, receiver, writer)?;
        writer.write(".append(");
        write_value(writer)?;
        writer.write(")");
    }
    Ok(())
}

fn collection_element_type(codegen: &SwiftCodegen<'_>, ty: Option<TypeId>) -> Option<TypeId> {
    let mut ty = codegen.types.peel_access_marker(ty?).1;
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    match codegen.types.get(ty) {
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::Queue(elem)
        | Type::BoundedQueue { element: elem, .. }
        | Type::Stack(elem)
        | Type::BoundedStack { element: elem, .. } => Some(*elem),
        _ => None,
    }
}

/// Emit `decapita`/`detrahe` via an `inout` closure so the mutating receiver
/// (including map-indexed places like `m[nextKey()].detrahe()`) is evaluated
/// once before both the emptiness check and the removal.
fn write_collection_pop(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    pop_first: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let elem_ty = collection_element_type(codegen, receiver.ty).ok_or_else(|| CodegenError {
        message: "pop receiver is missing its element type".to_owned(),
        args: vec![],
    })?;
    let elem_swift = type_to_swift(codegen, elem_ty)?;
    let remove = if pop_first {
        "removeFirst"
    } else {
        "removeLast"
    };
    writer.write(&format!(
        "({{ (xs: inout [{elem_swift}]) -> {elem_swift}? in xs.isEmpty ? nil : xs.{remove}() }})(&"
    ));
    generate_mutating_receiver_expr(codegen, receiver, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit in-place collection mutation methods when recognized.
fn generate_mutation_method(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match (IntrinsicId::from_canonical_key(method_name), method_name) {
        (Some(IntrinsicId::Extend), _) if args.len() == 1 => {
            if bounded_array_capacity(codegen, receiver.ty)?.is_some() {
                return Err(CodegenError::not_yet(
                    "Swift does not lower list extend into a bounded receiver".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "swift_list_extend_bounded_receiver_unsupported",
                    )],
                ));
            }
            generate_mutating_receiver_expr(codegen, receiver, writer)?;
            writer.write(".append(contentsOf: ");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write(")");
        }
        (Some(IntrinsicId::Add), _) | (Some(IntrinsicId::Append), _) => {
            if receiver
                .ty
                .is_some_and(|ty| matches!(codegen.ty(ty), Type::Set(_)))
            {
                generate_mutating_receiver_expr(codegen, receiver, writer)?;
                writer.write(".insert(");
                if receiver.ty.is_some_and(|ty| matches!(codegen.ty(ty), Type::Set(element) if super::inf::is_inf_type(codegen, *element))) {
                    super::inf::write_inf_operand(codegen, &args[0].expr, writer)?;
                } else {
                    write_call_arg(codegen, args, 0, writer)?;
                }
                writer.write(")");
            } else {
                write_collection_append(
                    codegen,
                    receiver,
                    |writer| write_call_arg(codegen, args, 0, writer),
                    writer,
                )?;
            }
        }
        (Some(IntrinsicId::RemoveFirst), _) | (Some(IntrinsicId::RemoveLast), _) => {
            write_collection_pop(
                codegen,
                receiver,
                IntrinsicId::from_canonical_key(method_name) == Some(IntrinsicId::RemoveFirst),
                writer,
            )?;
        }
        (Some(IntrinsicId::Reverse), _) => {
            generate_mutating_receiver_expr(codegen, receiver, writer)?;
            writer.write(".reverse()");
        }
        (Some(IntrinsicId::Sort), _) => {
            generate_mutating_receiver_expr(codegen, receiver, writer)?;
            writer.write(".sort()");
        }
        (_, "remove") => {
            generate_mutating_receiver_expr(codegen, receiver, writer)?;
            writer.write(".remove(at: ");
            write_call_arg(codegen, args, 0, writer)?;
            writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Emit higher-order collection methods when recognized.
fn generate_higher_order_method(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match (IntrinsicId::from_canonical_key(method_name), method_name) {
        (Some(IntrinsicId::FindMatching), _) if args.len() == 1 => {
            return Err(CodegenError::not_yet(
                "Swift does not lower the list predicate search `find` (reperta)".to_owned(),
                vec![DiagnosticArg::new("issue", "swift_list_find_unsupported")],
            ));
        }
        (Some(IntrinsicId::Filter), _) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".filter ");
            write_higher_order_arg(codegen, args, 0, writer)?;
        }
        (Some(IntrinsicId::Map), _) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".map ");
            write_higher_order_arg(codegen, args, 0, writer)?;
        }
        (Some(IntrinsicId::Reduce), _) => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".reduce(");
            write_call_arg(codegen, args, 1, writer)?;
            writer.write(") ");
            write_higher_order_arg(codegen, args, 0, writer)?;
        }
        (Some(IntrinsicId::Cumulate), _) if args.len() == 2 => {
            write_cumulata_expr(codegen, receiver, args, writer)?;
        }
        (Some(IntrinsicId::All), _) if args.len() == 1 => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".allSatisfy ");
            write_higher_order_arg(codegen, args, 0, writer)?;
        }
        (Some(IntrinsicId::Any), _) if args.len() == 1 => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".contains(where: ");
            write_higher_order_arg(codegen, args, 0, writer)?;
            writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Emit dictionary keys in their declared carrier, as for subscripts.
fn write_map_key_arg(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if receiver.ty.is_some_and(
        |ty| matches!(codegen.ty(ty), Type::Map(key, _) if super::inf::is_inf_type(codegen, *key)),
    ) {
        if let Some(arg) = args.first() {
            return super::inf::write_inf_operand(codegen, &arg.expr, writer);
        }
    }
    write_call_arg(codegen, args, 0, writer)
}

/// Emit dictionary access/mutation methods when recognized.
fn generate_map_method(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match (IntrinsicId::from_canonical_key(method_name), method_name) {
        (Some(IntrinsicId::Put), _) => {
            generate_mutating_receiver_expr(codegen, receiver, writer)?;
            writer.write("[");
            write_map_key_arg(codegen, receiver, args, writer)?;
            writer.write("] = ");
            write_call_arg(codegen, args, 1, writer)?;
        }
        (Some(IntrinsicId::Has), _) => {
            if receiver
                .ty
                .is_some_and(|ty| matches!(codegen.ty(ty), Type::Set(_)))
            {
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(".contains(");
                if receiver.ty.is_some_and(|ty| matches!(codegen.ty(ty), Type::Set(element) if super::inf::is_inf_type(codegen, *element))) {
                    super::inf::write_inf_operand(codegen, &args[0].expr, writer)?;
                } else {
                    write_call_arg(codegen, args, 0, writer)?;
                }
                writer.write(")");
            } else {
                writer.write("(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("[");
                write_map_key_arg(codegen, receiver, args, writer)?;
                writer.write("] != nil)");
            }
        }
        (Some(IntrinsicId::Delete), _) => {
            writer.write("(");
            generate_mutating_receiver_expr(codegen, receiver, writer)?;
            writer.write(".removeValue(forKey: ");
            write_map_key_arg(codegen, receiver, args, writer)?;
            writer.write(") != nil)");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn receiver_element_is_text(codegen: &SwiftCodegen<'_>, receiver: &HirExpression) -> bool {
    let Some(ty) = receiver.ty else {
        return false;
    };
    let element = match codegen.types.get(peel_collection_type(codegen, ty)) {
        Type::Array(element) | Type::BoundedArray { element, .. } => *element,
        _ => return false,
    };
    matches!(
        codegen.types.get(element),
        Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
    )
}

/// Emit the fallback Swift method-call shape.
///
/// A catalog intrinsic that reached this point has no Swift lowering. Printing
/// its Latin name would be a method the target does not define.
fn generate_generic_method_call(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if IntrinsicId::from_canonical_key(method_name).is_some() {
        return Err(CodegenError::not_yet(
            format!("Swift has no lowering for intrinsic `{method_name}`"),
            vec![DiagnosticArg::new("issue", "swift_intrinsic_unlowered")],
        ));
    }
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(".");
    writer.write(&crate::ident::swift_ident(method_name));
    writer.write("(");
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// Emit `cumulata(closure, seed)` as a serial prefix map over the receiver
/// (the caller guarantees exactly two arguments).
///
/// The explicit closure type gives Swift's untyped trailing closure
/// parameters the same context as reduce/map would provide.
fn write_cumulata_expr(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let reducer = format!("_fabcumulata{}", receiver.id.0);
    let accumulator = format!("_fabacc{}", receiver.id.0);
    let Some(acc_ty) = args[1].expr.ty else {
        return Err(CodegenError {
            message: "cumulata seed is missing its inferred type".to_owned(),
            args: vec![],
        });
    };
    let Some(elem_ty) = receiver.ty.and_then(|ty| match codegen.types.get(ty) {
        Type::Array(inner) | Type::BoundedArray { element: inner, .. } => Some(*inner),
        _ => None,
    }) else {
        return Err(CodegenError {
            message: "cumulata receiver is missing its lista element type".to_owned(),
            args: vec![],
        });
    };
    let acc_swift_ty = type_to_swift(codegen, acc_ty)?;
    let elem_swift_ty = type_to_swift(codegen, elem_ty)?;
    writer.write("{ var ");
    writer.write(&reducer);
    writer.write(": (");
    writer.write(&acc_swift_ty);
    writer.write(", ");
    writer.write(&elem_swift_ty);
    writer.write(") -> ");
    writer.write(&acc_swift_ty);
    writer.write(" = ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write("; var ");
    writer.write(&accumulator);
    writer.write(" = ");
    write_call_arg(codegen, args, 1, writer)?;
    writer.write("; return ");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(".map { x in ");
    writer.write(&accumulator);
    writer.write(" = ");
    writer.write(&reducer);
    writer.write("(");
    writer.write(&accumulator);
    writer.write(", x); return ");
    writer.write(&accumulator);
    writer.write(" } }()");
    Ok(())
}

/// Emit a single call argument by index (missing arguments emit nothing).
fn write_call_arg(
    codegen: &SwiftCodegen<'_>,
    args: &[HirCallArg],
    idx: usize,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(arg) = args.get(idx) {
        generate_expr(codegen, &arg.expr, writer)?;
    }
    Ok(())
}

/// Emit a higher-order argument for filter/map/reduce.
///
/// Faber closure literals lower to Swift trailing-closure bodies. Callable
/// values (a closure variable or named function) are adapted to that same
/// shape with a forwarding closure, so each collection method receives a
/// closure argument rather than an invalid bare identifier.
fn write_higher_order_arg(
    codegen: &SwiftCodegen<'_>,
    args: &[HirCallArg],
    idx: usize,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(arg) = args.get(idx) else {
        return Err(CodegenError {
            message: "missing higher-order collection method argument".to_owned(),
            args: vec![],
        });
    };
    if let HirExpressionKind::Closure(params, ret_ty, err_ty, body) = &arg.expr.kind {
        generate_closure_expr(codegen, params, *ret_ty, *err_ty, arg.expr.ty, body, writer)
    } else {
        let param_count = arg.expr.ty.and_then(|mut ty| {
            loop {
                match codegen.types.get(ty) {
                    Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                    Type::Func(sig) => break Some(sig.params.len()),
                    _ => break None,
                }
            }
        });
        if let Some(param_count) = param_count {
            writer.write("{ ");
            generate_expr(codegen, &arg.expr, writer)?;
            writer.write("(");
            for idx in 0..param_count {
                if idx > 0 {
                    writer.write(", ");
                }
                writer.write(&format!("${idx}"));
            }
            writer.write(") }");
            Ok(())
        } else {
            writer.write("(");
            generate_expr(codegen, &arg.expr, writer)?;
            writer.write(")");
            Ok(())
        }
    }
}

/// Emit a Faber closure (`params ∴ body`) as a Swift trailing-closure body:
/// `{ p1, p2 in <body> }`.
///
/// Parameter types are erased: Swift infers them from the collection method
/// context (e.g. `filter`/`map`/`reduce` on `[T]`).
pub(super) fn generate_closure_expr(
    codegen: &SwiftCodegen<'_>,
    params: &[HirParam],
    return_type: Option<TypeId>,
    error_type: Option<TypeId>,
    callable_type: Option<TypeId>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_hir::visit::{HirVisitor, walk_expr};
    struct Captures<'a, 'b> {
        codegen: &'b SwiftCodegen<'a>,
        declared: handroll::FxHashSet<radix_hir::DefId>,
        captured: Vec<radix_hir::DefId>,
    }
    impl HirVisitor for Captures<'_, '_> {
        fn visit_param(&mut self, param: &HirParam) {
            self.declared.insert(param.def_id);
        }
        fn visit_def(&mut self, id: radix_hir::DefId, _: radix_lexer::Symbol) {
            self.declared.insert(id);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(id) = &expr.kind
                && !self.declared.contains(id)
                && self.codegen.mutable_loop_binders.contains(id)
                && !self.captured.contains(id)
            {
                self.captured.push(*id);
            }
            walk_expr(self, expr);
        }
    }
    // Swift captures mutable locals by reference; loop binders instead need a
    // fresh writable cell for each closure created in an iteration.
    let mut captures = Captures {
        codegen,
        declared: params.iter().map(|p| p.def_id).collect(),
        captured: Vec::new(),
    };
    captures.visit_expr(body);
    if !captures.captured.is_empty() {
        let ty = callable_type.ok_or_else(|| CodegenError {
            message: "capturing closure has no callable type".to_owned(),
            args: vec![],
        })?;
        writer.write("({ () -> ");
        writer.write(&type_to_swift(codegen, ty)?);
        writer.write(" in ");
        for id in &captures.captured {
            let name = codegen.resolve_def(*id);
            writer.write(&format!("var {name} = {name}; "));
        }
        writer.write("return ");
    }
    writer.write("{ ");
    for (i, param) in params.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        let source_name = codegen.resolve_symbol(param.name);
        if source_name == "?" {
            writer.write("_");
        } else {
            writer.write(&prefixed_binding_name(BindingKind::Param, source_name));
        }
    }
    if !params.is_empty() {
        writer.write(" in ");
    }
    // Return statements in this body target the closure, not its enclosing callable.
    let was_return_type = codegen.replace_current_return_type(return_type);
    let was_failable = codegen.replace_in_failable_fn(error_type.is_some());
    let was_err_ty = codegen.replace_current_err_ty(error_type);
    let was_main = if error_type.is_some() {
        Some(codegen.replace_in_main_frame(false))
    } else {
        None
    };
    let was_handler_depth = codegen.handler_depth.replace(0);
    // A deferred closure body has its own call context. An ordinal from an
    // enclosing argument cannot be attributed to it by index identity alone.
    let nested_in_call = !codegen.enclosing_shape_calls.borrow().is_empty();
    if nested_in_call {
        codegen
            .enclosing_shape_calls
            .borrow_mut()
            .push(crate::shape_boundary::EnclosingCall {
                witnesses: Vec::new(),
                arguments: Vec::new(),
            });
    }
    // Emit a closure block directly: an extra IIFE would need its own `try`
    // and would incorrectly become the target of the block's returns.
    let result = if let HirExpressionKind::Block(block) = &body.kind
        && block.breakable.is_none()
    {
        (|| {
            for statement in &block.statements {
                crate::stmt::generate_stmt(codegen, statement, writer)?;
            }
            if let Some(tail) = &block.expr {
                writer.write("return ");
                generate_expr_for_dest(codegen, tail, return_type, writer)?;
                writer.newline();
            }
            Ok(())
        })()
    } else if return_type.is_some_and(|ty| {
        codegen.types.is_ref_view(ty) && super::bounded_string::is_bounded(codegen, ty)
    }) {
        // Keep the boxed carrier at the return boundary, rather than
        // materializing the native String used for value reads.
        if matches!(body.kind, HirExpressionKind::Block(_)) {
            super::generate_slot_expr(codegen, body, writer)
        } else {
            generate_expr_for_dest(codegen, body, return_type, writer)
        }
    } else {
        generate_expr(codegen, body, writer)
    };
    if nested_in_call {
        codegen.enclosing_shape_calls.borrow_mut().pop();
    }
    codegen.replace_current_return_type(was_return_type);
    codegen.replace_in_failable_fn(was_failable);
    codegen.replace_current_err_ty(was_err_ty);
    if let Some(was_main) = was_main {
        codegen.replace_in_main_frame(was_main);
    }
    codegen.handler_depth.set(was_handler_depth);
    result?;
    writer.write(" }");
    if !captures.captured.is_empty() {
        writer.write(" })()");
    }
    Ok(())
}

/// Emit a field access on an expression.
///
/// Maps `longitudo` → `.count` on collections; falls through to raw field
/// access for other cases (deferred to SC-004).
pub(super) fn generate_field_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    field: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let field_name = codegen.resolve_symbol(field);

    // Collection field mapping: longitudo → count. A `ref`-marked list or an
    // alias of one is still a collection, so peel before classifying.
    let is_collection = super::is_collection_receiver(codegen, object.ty);

    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(".");

    if is_collection && IntrinsicId::from_canonical_key(field_name) == Some(IntrinsicId::Length) {
        writer.write("count");
    } else if is_collection {
        // Unknown collection field — emit as-is.
        writer.write(&crate::ident::swift_ident(field_name));
    } else {
        // Non-collection field — deferred to SC-004.
        return Err(CodegenError::not_yet(
            "Swift field access lowering for non-collection types is not yet implemented (SC-004)"
                .to_owned(),
            vec![],
        ));
    }

    Ok(())
}

/// Emit a sink write `sink ⇇ item`: append on a list, insert on a set, and
/// the receiver's `Sink` implementation method otherwise — the contract send,
/// where a failed write dies at the operator (`try!`; the method form
/// reports).
pub(super) fn generate_sink_into_expr(
    codegen: &SwiftCodegen<'_>,
    sink: &HirExpression,
    item: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(sink_ty) = sink.ty else {
        return Err(CodegenError {
            message: "sink-into receiver is missing its type".to_owned(),
            args: vec![],
        });
    };
    // A `ref` access view or an alias of a collection is still that
    // collection: peel access markers and aliases before classifying.
    let mut payload = codegen.types.peel_access_marker(sink_ty).1;
    while let Type::Alias(_, next) | Type::Ref(_, next) = codegen.types.get(payload) {
        payload = *next;
    }
    if matches!(
        codegen.types.get(payload),
        Type::Array(_) | Type::BoundedArray { .. } | Type::Set(_)
    ) {
        return write_sink_write(codegen, sink, payload, item, writer);
    }
    // The peeled payload names the receiver's declaration directly; the
    // unpeeled fallback covers an optional receiver.
    let receiver_def = match codegen.types.get(payload) {
        Type::Struct(def_id) | Type::Interface(def_id) => Some(*def_id),
        _ => codegen
            .receiver_struct_def(sink)
            .or_else(|| codegen.receiver_interface_def(sink)),
    };
    let Some(method) = receiver_def.and_then(|def| codegen.sink_method(def)) else {
        return Err(CodegenError::not_yet(
            "Swift does not lower a sink write into this receiver shape".to_owned(),
            vec![DiagnosticArg::new("issue", "swift_sink_into_unsupported")],
        ));
    };
    // A failed contract write dies at the operator: the abort carries the
    // thrown message, not Swift's `try!` trap wording.
    codegen.uses_try_bang.set(true);
    codegen.uses_trap_helpers.set(true);
    writer.write("faberTryBang { try ");
    super::access::generate_method_call_expr(
        codegen,
        sink,
        method,
        &[radix_hir::HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: item.clone(),
            span: item.span,
        }],
        writer,
    )?;
    writer.write(" }");
    Ok(())
}

/// Emit the collection sink write: append on a list, insert on a set.
fn write_sink_write(
    codegen: &SwiftCodegen<'_>,
    sink: &HirExpression,
    payload: TypeId,
    item: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let is_set = matches!(codegen.types.get(payload), Type::Set(_));
    if is_set {
        generate_mutating_receiver_expr(codegen, sink, writer)?;
        writer.write(".insert(");
        generate_expr(codegen, item, writer)?;
        writer.write(")");
    } else {
        write_collection_append(
            codegen,
            sink,
            |writer| generate_expr(codegen, item, writer),
            writer,
        )?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "collection_test.rs"]
mod tests;

#[cfg(test)]
#[path = "from_copy_test.rs"]
mod from_copy_tests;
