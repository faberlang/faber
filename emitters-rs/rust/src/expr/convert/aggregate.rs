//! HIR → Rust aggregate/tensor/sparsa conversion emission.
//!
//! Owns tensor↔tensor element conversion, tensor↔sparsa densification, and
//! cross-collection bridges (array↔set, array↔tensor, array↔vector, cursor↔array,
//! map↔array).

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Owned-arg signatures are the emitter contract.
#![allow(clippy::needless_pass_by_value)]
use radix_hir::HirArrayElement;

use super::{
    CodegenError, ExprEmitter, HirExpression, HirExpressionKind,
    LIST_TO_TENSOR_STRUCTURE_COUNT_MSG, ListToTensorShape, Primitive, ResultAbort, Type, TypeId,
    analyze_flat_list_literal, analyze_rank_one_list_literal, analyze_rectangular_list_literal,
    begin_handled_conversion_match, conversion_aborts, conversion_propagates,
    generate_vector_literal_expr, resolve_list_to_tensor_shape, type_from_id, type_to_rust,
    write_result_conversion_outcome_at,
};

pub(super) fn try_emit_tensor_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    _target_id: TypeId,
    target_ty: &Type,
) -> Result<bool, CodegenError> {
    match (source_ty, target_ty) {
        (Type::Tensor(src_elem, _), Type::Tensor(tgt_elem, _)) => {
            if emitter.types.equals(*src_elem, *tgt_elem) {
                emitter.expr(source)?;
                return Ok(true);
            }

            // The packed carrier has no `convert_elements`: read its flat
            // carrier and rebuild at the target's own carrier.
            if crate::types::packed_tensor_element_width(*src_elem, emitter.types).is_some() {
                return emit_packed_tensor_element_conversion(
                    emitter, source, *src_elem, *tgt_elem,
                );
            }

            let src_rust = type_to_rust(emitter.codegen, *src_elem, emitter.types);
            let tgt_rust = type_to_rust(emitter.codegen, *tgt_elem, emitter.types);
            // WHY: `convert_elements` reads the logical view, which fails on an
            // unresolved edge read; route the `Result` through the outcome ladder.
            let mark = begin_handled_conversion_match(emitter, None);
            emitter.expr(source)?;
            if integer_narrowing(&src_rust, &tgt_rust) {
                if !conversion_aborts(emitter, None) {
                    emitter.writer.write(".try_convert_elements(|v: ");
                    emitter.writer.write(&src_rust);
                    emitter.writer.write(&format!(
                        "| <{tgt_rust} as TryFrom<{src_rust}>>::try_from(v).map_err(|_| \
                         format!(\"{{v}} does not fit in `{tgt_rust}` (tensor element conversion)\")))"
                    ));
                } else {
                    // WHY: the width limit applies at the store; a narrowing element
                    // conversion is the store, so an element outside the target traps.
                    emitter.writer.write(".convert_elements(|v: ");
                    emitter.writer.write(&src_rust);
                    emitter.writer.write("| faber::exact::store::<");
                    emitter.writer.write(&tgt_rust);
                    emitter
                        .writer
                        .write(">(i128::from(v), \"tensor element conversion\"))");
                }
            } else {
                emitter.writer.write(".convert_elements(|v: ");
                emitter.writer.write(&src_rust);
                emitter.writer.write("| v as ");
                emitter.writer.write(&tgt_rust);
                emitter.writer.write(")");
            }
            write_result_conversion_outcome_at(
                emitter,
                mark,
                None,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
                ResultAbort::OkStatic,
            )?;
            Ok(true)
        }
        (Type::Tensor(elem, _), Type::Matrix(matrix_elem, shape))
            if emitter.types.equals(*elem, *matrix_elem) =>
        {
            let Some((rows, columns)) =
                crate::matrix_shape::literal_matrix_shape(*shape, emitter.types)
            else {
                return Ok(false);
            };
            // Read the logical view once, then fill the register carrier in
            // row-major order. A raw `as [[T; C]; R]` cannot convert a Tensor.
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, None)?;
            let temp = emitter.codegen.temp_name('t', source.id.0);
            emitter.writer.write(&format!("{{ let {temp} = "));
            let mark = begin_handled_conversion_match(emitter, None);
            emitter.expr(source)?;
            emitter
                .writer
                .write(&crate::types::packed_planata(*elem, emitter.types));
            write_result_conversion_outcome_at(
                emitter,
                mark,
                None,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
                ResultAbort::OkStatic,
            )?;
            emitter.writer.write(&format!(
                "; std::array::from_fn::<_, {rows}, _>(|row| \
                 std::array::from_fn::<_, {columns}, _>(|column| \
                 {temp}[row * {columns} + column].clone())) }}"
            ));
            Ok(true)
        }
        (Type::Tensor(src_elem, _), Type::Sparse(tgt_elem, _))
            if emitter.types.equals(*src_elem, *tgt_elem) =>
        {
            let elem_rust = type_to_rust(emitter.codegen, *tgt_elem, emitter.types);
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, None)?;
            let mark = begin_handled_conversion_match(emitter, None);
            emitter.writer.write("faber::Sparsa::<");
            emitter.writer.write(&elem_rust);
            emitter.writer.write(">::from_tensor(&(");
            emitter.expr(source)?;
            emitter.writer.write("))");
            write_result_conversion_outcome_at(
                emitter,
                mark,
                None,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
                ResultAbort::OkStatic,
            )?;
            Ok(true)
        }
        (Type::Sparse(src_elem, _), Type::Tensor(tgt_elem, _))
            if emitter.types.equals(*src_elem, *tgt_elem) =>
        {
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, None)?;
            let mark = begin_handled_conversion_match(emitter, None);
            emitter.expr(source)?;
            emitter.writer.write(".densata()");
            write_result_conversion_outcome_at(
                emitter,
                mark,
                None,
                crate::runtime_contract_sparsa::ERR_ELEMENT_COUNT_OVERFLOW,
                ResultAbort::OkStatic,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum CollectionConversionFamily {
    Array,
    Vector,
    Set,
    Map,
    Queue,
    Stack,
    Tensor,
    Matrix,
    Cursor,
    Promissum,
}

fn collection_conversion_family(ty: &Type) -> Option<CollectionConversionFamily> {
    match ty {
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => {
            Some(CollectionConversionFamily::Array)
        }
        Type::Vector(_, _) => Some(CollectionConversionFamily::Vector),
        Type::Set(_) => Some(CollectionConversionFamily::Set),
        Type::Map(_, _) => Some(CollectionConversionFamily::Map),
        Type::Queue(_) => Some(CollectionConversionFamily::Queue),
        Type::Stack(_) => Some(CollectionConversionFamily::Stack),
        Type::Tensor(_, _) => Some(CollectionConversionFamily::Tensor),
        Type::Matrix(_, _) => Some(CollectionConversionFamily::Matrix),
        Type::Cursor(_) => Some(CollectionConversionFamily::Cursor),
        Type::Promise(_) | Type::PromiseFailable(_, _) => {
            Some(CollectionConversionFamily::Promissum)
        }
        _ => None,
    }
}

/// Emit cross-collection `↦` lowerings accepted by typecheck. Returns `false`
/// when the pair is not a handled collection bridge.
pub(super) fn try_emit_collection_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    target_id: TypeId,
    target_ty: &Type,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let Some(source_family) = collection_conversion_family(source_ty) else {
        return Ok(false);
    };
    let Some(target_family) = collection_conversion_family(target_ty) else {
        return Ok(false);
    };
    if source_family == target_family {
        return Ok(false);
    }

    match (source_ty, target_ty) {
        (
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. },
            Type::Queue(target_elem) | Type::Stack(target_elem),
        ) if emitter.types.equals(*elem, *target_elem) => {
            // Conversion copies carrier order, not the stack's top-first walk.
            // Borrowing through `to_vec` also keeps a named source available.
            let carrier = if matches!(target_ty, Type::Queue(_)) {
                "Queue"
            } else {
                "Stack"
            };
            let element = type_to_rust(emitter.codegen, *target_elem, emitter.types);
            emitter
                .writer
                .write(&format!("faber::{carrier}::<{element}>::from(("));
            if let HirExpressionKind::Array(elements) = &source.kind {
                super::super::generate_array_expr(
                    emitter,
                    source.id,
                    source.ty,
                    elements,
                    Some(*target_elem),
                )?;
            } else {
                emitter.expr(source)?;
            }
            emitter.writer.write(").to_vec())");
            Ok(true)
        }
        (Type::Queue(elem) | Type::Stack(elem), Type::Array(target_elem))
            if emitter.types.equals(*elem, *target_elem) =>
        {
            emitter.writer.write("(");
            emitter.expr(source)?;
            emitter.writer.write(").to_vec()");
            Ok(true)
        }
        // Bounded literal sources share the dynamic list arms (7562d0cf1
        // gave array literals exact `lista<T, magnitudo N>` bounds).
        (
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. },
            Type::Set(set_elem),
        ) if emitter.types.equals(*elem, *set_elem) => {
            // WHY: `lista ↦ copia` dedupes; order is not preserved.
            // A `LazyLock` static cannot store `!Sync` `Rc<RefCell<...>>`, so
            // const-item emission keeps the bare `HashSet` and use sites wrap.
            let wrap_shared =
                emitter.codegen.uses_shared_collection_handles() && !emitter.policy.in_const_item;
            if wrap_shared {
                emitter
                    .writer
                    .write("std::rc::Rc::new(std::cell::RefCell::new(");
            }
            if emitter.policy.in_const_item {
                if matches!(&source.kind, HirExpressionKind::Array(elements) if elements.is_empty())
                {
                    emitter.writer.write("HashSet::new()");
                } else {
                    // Const-item policy emits the source as a `&'static [...]`
                    // slice; a chained collect takes the slice's borrows (E0308)
                    // and the leading `&` stays on the initializer. Bind the
                    // slice to a temp and collect owned elements.
                    let temp = emitter.codegen.temp_name('t', source.id.0);
                    emitter.writer.write("{ let ");
                    emitter.writer.write(&temp);
                    emitter.writer.write(" = ");
                    emitter.expr(source)?;
                    emitter.writer.write("; ");
                    emitter.writer.write(&temp);
                    match type_from_id(*elem, emitter.types) {
                        Type::Primitive(Primitive::String) => {
                            emitter
                                .writer
                                .write(".iter().map(|e| e.to_string()).collect::<HashSet<_>>()");
                        }
                        Type::Array(_) => {
                            emitter.writer.write(".iter().map(|e| e");
                            super::super::write_const_list_owned_suffix_for_type(emitter, *elem);
                            emitter.writer.write(").collect::<HashSet<_>>()");
                        }
                        _ => {
                            emitter
                                .writer
                                .write(".iter().cloned().collect::<HashSet<_>>()");
                        }
                    }
                    emitter.writer.write(" }");
                }
            } else {
                emitter.expr(source)?;
                write_conversion_source_clone(emitter, source)?;
                emitter.writer.write(".into_iter().collect::<HashSet<_>>()");
            }
            if wrap_shared {
                emitter.writer.write("))");
            }
            Ok(true)
        }
        (Type::Set(elem), Type::Array(array_elem)) if emitter.types.equals(*elem, *array_elem) => {
            // WHY: `copia ↦ lista` materializes elements; `HashSet` order is unspecified.
            emitter.generate_narrowed_use(source)?;
            emitter.writer.write(".iter().cloned().collect::<Vec<_>>()");
            Ok(true)
        }
        (Type::Tensor(elem, _), Type::Array(array_elem))
            if emitter.types.equals(*elem, *array_elem) =>
        {
            // WHY: `tensor ↦ lista` is the default flatten; shaped reads stay on `sectio`.
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, None)?;
            let mark = begin_handled_conversion_match(emitter, None);
            emitter.expr(source)?;
            emitter
                .writer
                .write(&crate::types::packed_planata(*elem, emitter.types));
            write_result_conversion_outcome_at(
                emitter,
                mark,
                None,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
                ResultAbort::OkStatic,
            )?;
            Ok(true)
        }
        // WHY: `matrix ↦ lista` drops the Figura and yields the cells in
        // row-major order. The matrix carrier is a nested `[[T; C]; R]` fixed
        // array, so a flat `Vec` is a two-level flatten — the generic array
        // constructor would emit the wrong shape. Borrow the source, never
        // move it out from under its later reads.
        (Type::Matrix(elem, _), Type::Array(array_elem))
            if emitter.types.equals(*elem, *array_elem) =>
        {
            let temp = emitter.codegen.temp_name('t', source.id.0);
            emitter.writer.write("{ let ");
            emitter.writer.write(&temp);
            emitter.writer.write(" = &(");
            emitter.expr(source)?;
            emitter.writer.write("); ");
            emitter.writer.write(&temp);
            emitter
                .writer
                .write(".iter().flatten().cloned().collect::<Vec<_>>() }");
            Ok(true)
        }
        (Type::Array(elem), Type::Tensor(tensor_elem, _))
            if emitter.types.equals(*elem, *tensor_elem) =>
        {
            generate_list_to_tensor(emitter, source, *elem, target_id, recovery)
        }
        // WHY: `lista<T> ↦ matrix<T, [R, C]>` has no primitive cast: the flat
        // carrier fills the nested fixed-size array row-major.
        (Type::Array(elem), Type::Matrix(matrix_elem, shape))
            if emitter.types.equals(*elem, *matrix_elem) =>
        {
            generate_list_to_matrix(emitter, source, *elem, *shape)
        }
        // Route C (AEU-5): bounded `lista<T, magnitudo N>` snapshots into a padded
        // `tensor<T, [N]>`. The `⊥` value names the dead-slot fill; without
        // one the fill is the numeric zero of `T` — a real value, never a
        // read of the carrier's uninitialized slots.
        (Type::BoundedArray { element, capacity }, Type::Tensor(tensor_elem, _))
            if emitter.types.equals(*element, *tensor_elem) =>
        {
            generate_bounded_list_to_padded_tensor(emitter, source, *element, *capacity, recovery)
        }
        (
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. },
            Type::Tensor(_, _),
        ) => generate_rectangular_list_literal_to_tensor(emitter, source, target_id, recovery),
        (Type::Array(elem), Type::Vector(vector_elem, width))
            if emitter.types.equals(*elem, *vector_elem) =>
        {
            generate_list_literal_to_vector(emitter, source, *vector_elem, *width)
        }
        (Type::Cursor(elem), Type::Array(array_elem))
            if emitter.types.equals(*elem, *array_elem) =>
        {
            // Materialization is explicit: a cursor value itself stays lazy.
            emitter.writer.write("(");
            emitter.expr(source)?;
            emitter.writer.write(").collect::<Vec<_>>()");
            Ok(true)
        }
        (
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. },
            Type::Cursor(cursor_elem),
        ) if emitter.types.equals(*elem, *cursor_elem) => {
            // The list conversion keeps a snapshot, then exposes the common
            // lazy carrier rather than leaking a Vec into cursor slots.
            emitter.writer.write("faber::Gen::from_iterator((");
            emitter.expr(source)?;
            emitter
                .writer
                .write(").iter().cloned().collect::<Vec<_>>().into_iter())");
            Ok(true)
        }
        (Type::Map(key, _value), Type::Array(elem)) => {
            emitter.generate_narrowed_use(source)?;
            if emitter.types.equals(*key, *elem) {
                // WHY: `tabula ↦ lista<K>` projects keys; target element type
                // disambiguates. Borrow and clone: `↦` reads its source, so a
                // `var` map stays usable for a second projection.
                emitter.writer.write(".keys().cloned().collect::<Vec<_>>()");
            } else {
                emitter
                    .writer
                    .write(".values().cloned().collect::<Vec<_>>()");
            }
            Ok(true)
        }
        // WHY: `matrix ↦ tensor` carries the matrix's cells row-major into the
        // tensor's flat carrier. The Rust matrix carrier is the nested fixed
        // array `[[T; C]; R]`, so a raw `as`-cast is E0605 and the generic
        // array constructor would build the wrong shape: a two-level flatten
        // produces the flat `Vec` `structa` takes.
        (Type::Matrix(elem, shape), Type::Tensor(tensor_elem, _))
            if emitter.types.equals(*elem, *tensor_elem) =>
        {
            let Some((rows, columns)) =
                crate::matrix_shape::literal_matrix_shape(*shape, emitter.types)
            else {
                return Ok(false);
            };
            let dims = vec![i64::from(rows), i64::from(columns)];
            let elem_rust = type_to_rust(emitter.codegen, *tensor_elem, emitter.types);
            let temp = emitter.codegen.temp_name('t', source.id.0);
            emitter.writer.write("{ let ");
            emitter.writer.write(&temp);
            emitter.writer.write(" = &(");
            emitter.expr(source)?;
            emitter.writer.write("); ");
            generate_tensor_structa_call(
                emitter,
                &elem_rust,
                None,
                |emitter| {
                    emitter.writer.write(&temp);
                    emitter
                        .writer
                        .write(".iter().flatten().cloned().collect::<Vec<_>>()");
                    Ok(())
                },
                TensorStructaShape::Literal(&dims),
                // The source carrier has exactly the shape product.
                true,
                recovery,
            )?;
            emitter.writer.write(" }");
            Ok(true)
        }
        // WHY: `vector ↦ tensor` carries the lanes of the `[T; N]` register
        // carrier in order into the rank-1 tensor; a raw `as`-cast is E0605.
        (Type::Vector(elem, width), Type::Tensor(tensor_elem, _))
            if emitter.types.equals(*elem, *tensor_elem) =>
        {
            let Some(bound) = crate::figura::i64s_from_literal_index(*width, emitter.types)
                .and_then(|dims| dims.first().copied())
            else {
                return Ok(false);
            };
            let dims = vec![bound];
            let elem_rust = type_to_rust(emitter.codegen, *tensor_elem, emitter.types);
            let temp = emitter.codegen.temp_name('t', source.id.0);
            emitter.writer.write("{ let ");
            emitter.writer.write(&temp);
            emitter.writer.write(" = &(");
            emitter.expr(source)?;
            emitter.writer.write("); ");
            generate_tensor_structa_call(
                emitter,
                &elem_rust,
                None,
                |emitter| {
                    emitter.writer.write(&temp);
                    emitter.writer.write(".to_vec()");
                    Ok(())
                },
                TensorStructaShape::Literal(&dims),
                // The source carrier has exactly the shape product.
                true,
                recovery,
            )?;
            emitter.writer.write(" }");
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Append `.clone()` after a consuming conversion source (`.into_iter()`,
/// `structa`) when the operand is a named place, so `↦` reads its source
/// instead of moving it out from under later reads (E0382) or out of a borrowed
/// field/element (E0507). A decided plan row is authoritative; the plan does
/// not cover conversion operands yet, so an unplanned place stays conservative,
/// like the call-argument fallback. Rvalue sources are moved, never cloned.
fn write_conversion_source_clone(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    let clones_source = match crate::expr::planned_clone_at(emitter.codegen, source.id)? {
        Some(planned) => planned,
        None => matches!(
            source.kind,
            HirExpressionKind::Path(_)
                | HirExpressionKind::Field(_, _)
                | HirExpressionKind::Index(_, _)
        ),
    };
    if clones_source {
        emitter.writer.write(".clone()");
    }
    Ok(())
}

/// Emit a nested array literal at a literal-shape matrix target as the Rust
/// fixed-size nested array `[[a, b], [c, d]]` the `[[T; C]; R]` carrier
/// stores. Returns `false` (caller keeps its fallback) unless the source is a
/// literal of exactly `rows` array rows of `columns` plain elements.
pub(in crate::expr) fn generate_matrix_literal_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    elem: TypeId,
    shape: radix_types::IndexId,
) -> Result<bool, CodegenError> {
    let Some((rows, columns)) = crate::matrix_shape::literal_matrix_shape(shape, emitter.types)
    else {
        return Ok(false);
    };
    let HirExpressionKind::Array(row_exprs) = &source.kind else {
        return Ok(false);
    };
    let mut grid = Vec::with_capacity(row_exprs.len());
    for row in row_exprs {
        let HirArrayElement::Expr(HirExpression {
            kind: HirExpressionKind::Array(cells),
            ..
        }) = row
        else {
            return Ok(false);
        };
        let mut leaves = Vec::with_capacity(cells.len());
        for cell in cells {
            let HirArrayElement::Expr(leaf) = cell else {
                return Ok(false);
            };
            leaves.push(leaf);
        }
        if leaves.len() != usize::from(columns) {
            return Ok(false);
        }
        grid.push(leaves);
    }
    if grid.len() != usize::from(rows) {
        return Ok(false);
    }
    emitter.writer.write("[");
    for (row_index, leaves) in grid.iter().enumerate() {
        if row_index > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write("[");
        for (col_index, leaf) in leaves.iter().enumerate() {
            if col_index > 0 {
                emitter.writer.write(", ");
            }
            emitter.expr_as_type(leaf, elem)?;
        }
        emitter.writer.write("]");
    }
    emitter.writer.write("]");
    Ok(true)
}

fn generate_list_literal_to_vector(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    elem: TypeId,
    width: radix_types::IndexId,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Array(elements) = &source.kind else {
        return Ok(false);
    };
    generate_vector_literal_expr(emitter, elements, elem, width)?;
    Ok(true)
}

/// Build a tensor from a flat list via `structa` and the target-witnessed shape.
fn generate_list_to_tensor(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    elem_ty: TypeId,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let elem_rust = type_to_rust(emitter.codegen, elem_ty, emitter.types);
    let shape =
        resolve_list_to_tensor_shape(target_ty, emitter.types).ok_or_else(|| CodegenError {
            message: "lista to tensor conversio target missing tensor shape".to_owned(),
            args: Vec::new(),
        })?;
    let temp = emitter.codegen.temp_name('t', source.id.0);
    // A declared shape renders as `structa`'s operand only when every dim is
    // an in-scope read (literals, binding-keyed runtime extents). `size`
    // params and expression-keyed extents have no in-scope value here, so
    // those targets keep the flat-length fallback emit.
    let in_scope_shape = match &shape {
        ListToTensorShape::Symbolic { shape, .. }
            if crate::list_tensor_conversion::shape_reads_in_scope_bindings(
                *shape,
                emitter.types,
            ) =>
        {
            Some(*shape)
        }
        _ => None,
    };
    let literal_dims = match (&shape, in_scope_shape) {
        (ListToTensorShape::Literal(dims), _) => Some(dims.as_slice()),
        _ => None,
    };
    // The whole target shape is the enclosing function's result-shape
    // argument: the caller instantiated it, so `structa` keeps the count
    // contract instead of the flat-length fallback.
    let return_shape = match &shape {
        ListToTensorShape::Symbolic { shape, .. } => return_shape_ident(emitter, *shape),
        _ => None,
    };
    emitter.writer.write("{ let ");
    emitter.writer.write(&temp);
    emitter.writer.write(" = ");
    emitter.expr(source)?;
    // `structa` consumes the data, so a named list is duplicated at this use
    // rather than moved out from under its later reads (E0382).
    write_conversion_source_clone(emitter, source)?;
    let hole_dims = match &shape {
        ListToTensorShape::Holes(dims) => Some(dims.as_slice()),
        _ => None,
    };
    if in_scope_shape.is_none()
        && literal_dims.is_none()
        && hole_dims.is_none()
        && return_shape.is_none()
    {
        emitter.writer.write("; let ");
        emitter.writer.write(&temp);
        emitter.writer.write("_len = ");
        emitter.writer.write(&temp);
        emitter.writer.write(".len() as i64");
    }
    let structa_shape = match in_scope_shape {
        Some(shape) => TensorStructaShape::Symbolic { shape, source },
        None => match (literal_dims, hole_dims) {
            (Some(dims), _) => TensorStructaShape::Literal(dims),
            (None, Some(dims)) => TensorStructaShape::Holes(dims),
            (None, None) => match &return_shape {
                Some(ident) => TensorStructaShape::ReturnShape(ident),
                None => TensorStructaShape::InferOneDLen { list_temp: &temp },
            },
        },
    };
    emitter.writer.write("; ");
    generate_tensor_structa_call(
        emitter,
        &elem_rust,
        crate::types::packed_tensor_element_width(elem_ty, emitter.types),
        |emitter| {
            emitter.writer.write(&temp);
            // Const-item policy emits the list carrier as a `&'static [...]`
            // slice; `structa` takes an owned `Vec<T>` (E0308 otherwise).
            if emitter.policy.in_const_item {
                emitter.writer.write(".to_vec()");
            }
            Ok(())
        },
        structa_shape,
        false,
        recovery,
    )?;
    emitter.writer.write(" }");
    Ok(true)
}

/// Route C padded snapshot: materialize the bounded carrier's live prefix and
/// `resize` the tail to the literal bound with the fill before `structa`.
fn generate_bounded_list_to_padded_tensor(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    elem_ty: TypeId,
    capacity: radix_types::IndexId,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let Some(bound) = crate::figura::i64s_from_literal_index(capacity, emitter.types)
        .and_then(|dims| dims.first().copied())
    else {
        return Err(CodegenError {
            message: "bounded lista to padded tensor conversio capacity is not a literal"
                .to_owned(),
            args: Vec::new(),
        });
    };
    let elem_rust = type_to_rust(emitter.codegen, elem_ty, emitter.types);
    let temp = emitter.codegen.temp_name('t', source.id.0);
    let data_temp = format!("{temp}_data");
    let dims = vec![bound];
    emitter.writer.write("{ let ");
    emitter.writer.write(&temp);
    emitter.writer.write(" = &(");
    emitter.expr(source)?;
    emitter.writer.write("); let mut ");
    emitter.writer.write(&data_temp);
    emitter.writer.write(" = ");
    emitter.writer.write(&temp);
    emitter.writer.write(".to_vec(); ");
    emitter.writer.write(&data_temp);
    emitter.writer.write(".resize(");
    emitter.writer.write(&bound.to_string());
    emitter.writer.write(", ");
    if let Some(fill) = recovery {
        emitter.expr(fill)?;
    } else {
        emitter.writer.write("0 as ");
        emitter.writer.write(&elem_rust);
    }
    emitter.writer.write("); ");
    // `structa` cannot fail here (the resize pinned the count to the literal
    // bound), so the `⊥` fill is not also a failure recovery.
    generate_tensor_structa_call(
        emitter,
        &elem_rust,
        crate::types::packed_tensor_element_width(elem_ty, emitter.types),
        |emitter| {
            emitter.writer.write(&data_temp);
            Ok(())
        },
        TensorStructaShape::Literal(&dims),
        true,
        None,
    )?;
    emitter.writer.write(" }");
    Ok(true)
}

/// `lista<T> ↦ matrix<T, [R, C]>`: fill the nested fixed-size array row-major
/// from the flat carrier. A non-literal shape keeps the caller's fallback.
fn generate_list_to_matrix(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    elem: radix_types::TypeId,
    shape: radix_types::IndexId,
) -> Result<bool, CodegenError> {
    let Some((rows, cols)) = crate::matrix_shape::literal_matrix_shape(shape, emitter.types) else {
        return Ok(false);
    };
    let temp = emitter.codegen.temp_name('t', source.id.0);
    let matrix = emitter.codegen.temp_name('m', source.id.0);
    let elem_rust = type_to_rust(emitter.codegen, elem, emitter.types);
    let fail = crate::expr::trap_form::raise_conversion("list", "matrix");
    let cells = usize::from(rows) * usize::from(cols);
    emitter.writer.write("{ let ");
    emitter.writer.write(&temp);
    emitter.writer.write(" = &(");
    emitter.expr(source)?;
    emitter.writer.write("); ");
    // WHY: the flat carrier must hold exactly one cell per matrix cell; a short
    // list silently zero-padded and a long one indexed past `rows*cols` and
    // panicked in Rust. A length mismatch is a Faber trap.
    emitter
        .writer
        .write(&format!("if {temp}.len() != {cells} {{ {fail}; }} "));
    emitter.writer.write("let mut ");
    emitter.writer.write(&matrix);
    emitter.writer.write(" = [[0 as ");
    emitter.writer.write(&elem_rust);
    emitter.writer.write("; ");
    emitter.writer.write(&cols.to_string());
    emitter.writer.write("]; ");
    emitter.writer.write(&rows.to_string());
    emitter.writer.write("]; for (i, x) in ");
    emitter.writer.write(&temp);
    emitter.writer.write(".iter().enumerate() { ");
    emitter.writer.write(&matrix);
    emitter.writer.write("[i / ");
    emitter.writer.write(&cols.to_string());
    emitter.writer.write("][i % ");
    emitter.writer.write(&cols.to_string());
    emitter.writer.write("] = x.clone(); } ");
    emitter.writer.write(&matrix);
    emitter.writer.write(" }");
    Ok(true)
}

fn generate_rectangular_list_literal_to_tensor(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    if let Some(flat) = analyze_rank_one_list_literal(source, target_ty, emitter.types) {
        let elem_rust = type_to_rust(emitter.codegen, flat.leaf_elem, emitter.types);
        generate_tensor_structa_call(
            emitter,
            &elem_rust,
            crate::types::packed_tensor_element_width(flat.leaf_elem, emitter.types),
            |emitter| write_leaf_vec(emitter, flat.leaves.iter().copied(), Some(flat.leaf_elem)),
            TensorStructaShape::Literal(&flat.dims),
            // The rank-one analyzer checks that the counts match.
            true,
            recovery,
        )?;
        return Ok(true);
    }
    // A flat literal at a fully literal target of any other rank constructs
    // through the same shape-carrying call: the raw-cast fallback would emit
    // `vec![..] as faber::Tensor<..>`, which rustc refuses with E0605.
    if let Some(flat) = analyze_flat_list_literal(source, target_ty, emitter.types) {
        let elem_rust = type_to_rust(emitter.codegen, flat.leaf_elem, emitter.types);
        generate_tensor_structa_call(
            emitter,
            &elem_rust,
            crate::types::packed_tensor_element_width(flat.leaf_elem, emitter.types),
            |emitter| write_leaf_vec(emitter, flat.leaves.iter().copied(), Some(flat.leaf_elem)),
            TensorStructaShape::Literal(&flat.dims),
            false,
            recovery,
        )?;
        return Ok(true);
    }
    let Ok(rectangular) = analyze_rectangular_list_literal(source, target_ty, emitter.types) else {
        return Ok(false);
    };
    let elem_rust = type_to_rust(emitter.codegen, rectangular.leaf_elem, emitter.types);
    generate_tensor_structa_call(
        emitter,
        &elem_rust,
        crate::types::packed_tensor_element_width(rectangular.leaf_elem, emitter.types),
        |emitter| write_leaf_vec(emitter, rectangular.flat_leaves.iter().copied(), None),
        TensorStructaShape::Literal(&rectangular.dims),
        false,
        recovery,
    )?;
    Ok(true)
}

/// Emit a `vec![a, b, ..]` literal for `leaves`: each element is emitted at
/// `cast_to` through `expr_as_type` when given, and through `expr` otherwise.
fn write_leaf_vec<'a>(
    emitter: &mut ExprEmitter<'_, '_>,
    leaves: impl IntoIterator<Item = &'a HirExpression>,
    cast_to: Option<TypeId>,
) -> Result<(), CodegenError> {
    emitter.writer.write("vec![");
    for (index, leaf) in leaves.into_iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        match cast_to {
            Some(elem) => emitter.expr_as_type(leaf, elem)?,
            None => emitter.expr(leaf)?,
        }
    }
    emitter.writer.write("]");
    Ok(())
}

enum TensorStructaShape<'a> {
    Literal(&'a [i64]),
    /// Declared runtime shape (`[2, size n]`): rank dims rendered as
    /// in-scope reads, witnessed against the conversion source operand.
    Symbolic {
        shape: radix_types::IndexId,
        source: &'a HirExpression,
    },
    /// Literal dims with one hole (`[2, _]`): `structa_with_holes` solves the
    /// hole from the flat count and keeps `structa`'s count error.
    Holes(&'a [Option<i64>]),
    /// The enclosing function's trailing result-shape argument, already the
    /// `&[Option<i64>]` operand `structa_with_holes` reads.
    ReturnShape(&'a str),
    InferOneDLen {
        list_temp: &'a str,
    },
}

fn generate_tensor_structa_call(
    emitter: &mut ExprEmitter<'_, '_>,
    elem_rust: &str,
    packed: Option<(u8, &'static str)>,
    flat: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
    shape: TensorStructaShape<'_>,
    infallible: bool,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if !infallible {
        super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    }
    // The bit-packed carrier packs native-carrier elements into row-padded
    // 32-bit words: the constructors take the width's own bit count.
    let (packed_bits, packed_carrier) = match packed {
        Some((bits, carrier)) => (bits, carrier),
        None => (0, ""),
    };
    // For a concrete shape available at this site, check the flat count before
    // `structa` so an unhandled mismatch retains the runner's count diagnostic.
    if recovery.is_none()
        && emitter.policy.handled_result_label.is_none()
        && !conversion_propagates(emitter, None)
        && matches!(
            shape,
            TensorStructaShape::Literal(_) | TensorStructaShape::Symbolic { .. }
        )
    {
        let flat_temp = emitter.codegen.temp_name('f', 1);
        let shape_temp = format!("{flat_temp}_shape");
        emitter.writer.write("({ let ");
        emitter.writer.write(&flat_temp);
        emitter.writer.write(" = ");
        flat(emitter)?;
        if let TensorStructaShape::Symbolic { shape, source } = &shape {
            emitter.writer.write("; let ");
            emitter.writer.write(&shape_temp);
            emitter.writer.write(" = ");
            write_symbolic_shape(emitter, *shape, source)?;
        }
        emitter.writer.write("; let ");
        emitter.writer.write(&flat_temp);
        emitter.writer.write("_n = ");
        emitter.writer.write(&flat_temp);
        emitter
            .writer
            .write(".len(); if !faber::tensor::tensor_shape_has_element_count(");
        write_prechecked_tensor_shape(emitter, &shape, &shape_temp)?;
        emitter.writer.write(", ");
        emitter.writer.write(&flat_temp);
        emitter
            .writer
            .write("_n) { faber::tensor::conversion_count_mismatch(");
        write_prechecked_tensor_shape(emitter, &shape, &shape_temp)?;
        emitter.writer.write(", ");
        emitter.writer.write(&flat_temp);
        emitter.writer.write("_n); } match ");
        if packed.is_some() {
            emitter.writer.write(&format!(
                "faber::TensorPacked::from_flat::<{packed_carrier}>({packed_bits}_u8, &"
            ));
        } else {
            emitter
                .writer
                .write(&format!("faber::Tensor::<{elem_rust}>::structa("));
        }
        emitter.writer.write(&flat_temp);
        emitter.writer.write(", ");
        write_prechecked_tensor_shape(emitter, &shape, &shape_temp)?;
        emitter
            .writer
            .write(") { Ok(value) => value, Err(_) => faber::tensor::conversion_count_mismatch(");
        write_prechecked_tensor_shape(emitter, &shape, &shape_temp)?;
        emitter.writer.write(", ");
        emitter.writer.write(&flat_temp);
        emitter.writer.write("_n) } })");
        return Ok(());
    }
    let mark = begin_handled_conversion_match(emitter, recovery);
    if packed.is_some() {
        emitter.writer.write(&format!(
            "faber::TensorPacked::{}::<{packed_carrier}>({packed_bits}_u8, ",
            if matches!(
                shape,
                TensorStructaShape::Holes(_) | TensorStructaShape::ReturnShape(_)
            ) {
                "from_flat_with_holes"
            } else {
                "from_flat"
            }
        ));
    } else {
        emitter.writer.write("faber::Tensor::<");
        emitter.writer.write(elem_rust);
        emitter.writer.write(
            if matches!(
                shape,
                TensorStructaShape::Holes(_) | TensorStructaShape::ReturnShape(_)
            ) {
                ">::structa_with_holes("
            } else {
                ">::structa("
            },
        );
    }
    if packed.is_some() {
        emitter.writer.write("&(");
        flat(emitter)?;
        emitter.writer.write(")");
    } else {
        flat(emitter)?;
    }
    emitter.writer.write(", ");
    match shape {
        TensorStructaShape::Literal(dims) => write_literal_shape(emitter, dims),
        TensorStructaShape::Symbolic { shape, source } => {
            write_symbolic_shape(emitter, shape, source)?;
        }
        TensorStructaShape::Holes(dims) => {
            emitter.writer.write("&[");
            for (index, dim) in dims.iter().enumerate() {
                if index > 0 {
                    emitter.writer.write(", ");
                }
                match dim {
                    Some(dim) => emitter.writer.write(&format!("Some({dim})")),
                    None => emitter.writer.write("None"),
                }
            }
            emitter.writer.write("]");
        }
        TensorStructaShape::ReturnShape(ident) => emitter.writer.write(ident),
        TensorStructaShape::InferOneDLen { list_temp } => {
            emitter.writer.write("&[");
            emitter.writer.write(list_temp);
            emitter.writer.write("_len]");
        }
    }
    emitter.writer.write(")");
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        LIST_TO_TENSOR_STRUCTURE_COUNT_MSG,
        // The runtime's own structa failure lacks the `structa` word the
        // `tensor/method-errors.fab` oracle expects, so the label is kept.
        ResultAbort::Ok,
    )
}

/// The Rust identifier of the enclosing function's result-shape argument when
/// `shape` is exactly the size parameter it stands for.
fn return_shape_ident(
    emitter: &ExprEmitter<'_, '_>,
    shape: radix_types::IndexId,
) -> Option<String> {
    let name = crate::return_shape::single_param_shape(shape, emitter.types)?;
    let (ident, size) = emitter.codegen.current_return_shape()?;
    (size == name).then_some(ident)
}

/// Render a declared runtime shape (`[2, size n]`) as `structa`'s `&[i64]`
/// operand. Each dim becomes an ordinary in-scope read — the same witness
/// rendering the `from_flat` shape-argument route uses — so the constructed
/// rank matches the target figura and `structa` keeps the element-count
/// contract instead of the flat-length one-dimensional fallback.
fn write_symbolic_shape(
    emitter: &mut ExprEmitter<'_, '_>,
    shape: radix_types::IndexId,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    // A whole-shape runtime list (`tensor<f32, dyn_shape>`): the binding is
    // the shape itself, so `structa` takes it as its `&[i64]` operand.
    if let radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(binding)) =
        emitter.types.get_index(shape)
        && emitter.codegen.binding_type(*binding).is_some_and(|ty| {
            matches!(
                crate::type_shape::type_from_id(ty, emitter.types),
                Type::Array(_)
            )
        })
    {
        emitter.writer.write("&");
        emitter.writer.write(emitter.codegen.resolve_def(*binding));
        emitter.writer.write("[..]");
        return Ok(());
    }
    let owned_dimensions = match emitter.types.get_index(shape) {
        radix_types::IndexExpr::Tuple(dims) => dims.clone(),
        _ => vec![shape],
    };
    emitter.writer.write("&[");
    for (axis, dimension) in owned_dimensions.iter().enumerate() {
        if axis > 0 {
            emitter.writer.write(", ");
        }
        crate::expr::call::write_shape_dimension_i64(emitter, *dimension, source, None)?;
    }
    emitter.writer.write("]");
    Ok(())
}

fn write_literal_shape(emitter: &mut ExprEmitter<'_, '_>, dims: &[i64]) {
    emitter.writer.write("&[");
    for (index, dim) in dims.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write(&dim.to_string());
    }
    emitter.writer.write("]");
}

/// Render the shape operand used by the uncaught count check and `structa`.
fn write_prechecked_tensor_shape(
    emitter: &mut ExprEmitter<'_, '_>,
    shape: &TensorStructaShape<'_>,
    shape_temp: &str,
) -> Result<(), CodegenError> {
    match shape {
        TensorStructaShape::Literal(dims) => write_literal_shape(emitter, dims),
        TensorStructaShape::Symbolic { .. } => emitter.writer.write(shape_temp),
        _ => {
            return Err(CodegenError {
                message: "uncaught tensor count check needs a concrete shape".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// `tensor<packed E, ..> ↦ tensor<F, ..>`: read the packed source's flat
/// carrier through `.planata::<carrier>()`, map each element through the
/// dense arm's closure family, and rebuild at the target's carrier —
/// `Tensor::structa` for a dense target, `TensorPacked::from_flat` at the
/// target's own width for a packed one. The shape is the source's own
/// `magnitudines`.
fn emit_packed_tensor_element_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    src_elem: TypeId,
    tgt_elem: TypeId,
) -> Result<bool, CodegenError> {
    let Some((_, src_carrier)) = crate::types::packed_tensor_element_width(src_elem, emitter.types)
    else {
        return Ok(false);
    };
    let tgt_packed = crate::types::packed_tensor_element_width(tgt_elem, emitter.types);
    let src_rust = type_to_rust(emitter.codegen, src_elem, emitter.types);
    let tgt_rust = type_to_rust(emitter.codegen, tgt_elem, emitter.types);
    let temp = emitter.codegen.temp_name('t', source.id.0);
    let vals = emitter.codegen.temp_name('v', source.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&temp);
    // WHY: borrow — `↦` reads its source, so a named packed tensor stays
    // usable after the conversion instead of moving out (E0382).
    emitter.writer.write(" = &(");
    emitter.expr(source)?;
    emitter.writer.write("); let ");
    emitter.writer.write(&vals);
    emitter.writer.write(" = ");
    // WHY: the flat read fails on an unresolved edge read like the dense
    // logical view; route it through the same outcome ladder.
    let read_mark = begin_handled_conversion_match(emitter, None);
    emitter.writer.write(&temp);
    emitter
        .writer
        .write(&format!(".planata::<{src_carrier}>()"));
    write_result_conversion_outcome_at(
        emitter,
        read_mark,
        None,
        crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
        ResultAbort::OkStatic,
    )?;
    emitter
        .writer
        .write(&format!(".into_iter().map(|v: {src_rust}| "));
    // A packed target can be narrower than its Rust carrier, even when the
    // two carriers are identical. Check its logical range before packing.
    let try_elements = (tgt_packed.is_some() || integer_narrowing(&src_rust, &tgt_rust))
        && !conversion_aborts(emitter, None);
    if let Some((bits, carrier)) = tgt_packed {
        let signed = carrier.starts_with('i');
        let min = if signed { -(1_i128 << (bits - 1)) } else { 0 };
        let max = if signed {
            (1_i128 << (bits - 1)) - 1
        } else {
            (1_i128 << bits) - 1
        };
        let error =
            format!("format!(\"{{v}} does not fit in `{tgt_rust}` (tensor element conversion)\")");
        if try_elements {
            emitter.writer.write(&format!(
                "{{ let n = i128::from(v); if n < {min}_i128 || n > {max}_i128 {{ Err({error}) }} else {{ Ok(v as {tgt_rust}) }} }}"
            ));
        } else {
            emitter.writer.write(&format!(
                "{{ let n = i128::from(v); if n < {min}_i128 || n > {max}_i128 {{ panic!(\"{{}}\", {error}); }} v as {tgt_rust} }}"
            ));
        }
    } else if integer_narrowing(&src_rust, &tgt_rust) {
        if !conversion_aborts(emitter, None) {
            emitter.writer.write(&format!(
                "<{tgt_rust} as TryFrom<{src_rust}>>::try_from(v).map_err(|_| \
                 format!(\"{{v}} does not fit in `{tgt_rust}` (tensor element conversion)\"))"
            ));
        } else {
            // WHY: the width limit applies at the store; a narrowing element
            // conversion is the store, so an element outside the target traps.
            emitter.writer.write(&format!(
                "faber::exact::store::<{tgt_rust}>(i128::from(v), \"tensor element conversion\")"
            ));
        }
    } else {
        emitter.writer.write(&format!("v as {tgt_rust}"));
    }
    if try_elements {
        emitter
            .writer
            .write(&format!(").collect::<Result<Vec<{tgt_rust}>, String>>()"));
    } else {
        emitter
            .writer
            .write(&format!(").collect::<Vec<{tgt_rust}>>()"));
    }
    emitter.writer.write("; ");
    let mark = begin_handled_conversion_match(emitter, None);
    if try_elements {
        // The collect already carries the per-element failure as `String`;
        // the builder's own `&'static str` joins it.
        emitter.writer.write(&vals);
        emitter.writer.write(".and_then(|");
        let built = emitter.codegen.temp_name('b', source.id.0);
        emitter.writer.write(&built);
        emitter.writer.write("| ");
        write_packed_conversion_build(emitter, &built, &temp, tgt_packed, &tgt_rust);
        emitter.writer.write(".map_err(|err| err.to_owned()))");
    } else {
        write_packed_conversion_build(emitter, &vals, &temp, tgt_packed, &tgt_rust);
    }
    write_result_conversion_outcome_at(
        emitter,
        mark,
        None,
        crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
        ResultAbort::OkStatic,
    )?;
    emitter.writer.write(" }");
    Ok(true)
}

/// Build the conversion target from the mapped flat carrier: `structa` for a
/// dense target, `TensorPacked::from_flat` at the target's own bit width for
/// a packed one. Both read the shape off the borrowed source tensor.
fn write_packed_conversion_build(
    emitter: &mut ExprEmitter<'_, '_>,
    vals: &str,
    source_temp: &str,
    tgt_packed: Option<(u8, &'static str)>,
    tgt_rust: &str,
) {
    match tgt_packed {
        Some((bits, carrier)) => {
            emitter.writer.write(&format!(
                "faber::TensorPacked::from_flat::<{carrier}>({bits}_u8, &{vals}, \
                 &{source_temp}.magnitudines())"
            ));
        }
        None => {
            emitter.writer.write(&format!(
                "faber::Tensor::<{tgt_rust}>::structa({vals}, \
                 &{source_temp}.magnitudines())"
            ));
        }
    }
}

/// Bit width and signedness of a sized Rust integer name, or `None`.
fn rust_int_shape(name: &str) -> Option<(u32, bool)> {
    match name {
        "i8" => Some((8, true)),
        "i16" => Some((16, true)),
        "i32" => Some((32, true)),
        "i64" | "isize" => Some((64, true)),
        "u8" => Some((8, false)),
        "u16" => Some((16, false)),
        "u32" => Some((32, false)),
        "u64" | "usize" => Some((64, false)),
        _ => None,
    }
}

/// True when converting integer `src` to integer `tgt` can lose a value.
fn integer_narrowing(src: &str, tgt: &str) -> bool {
    let (Some((sb, ss)), Some((tb, ts))) = (rust_int_shape(src), rust_int_shape(tgt)) else {
        return false;
    };
    match (ss, ts) {
        (true, true) | (false, false) => tb < sb,
        (false, true) => tb <= sb,
        (true, false) => true,
    }
}
