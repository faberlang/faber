//! Compiler-owned receiver intrinsic translations for Rust call emission.
//!
//! Dispatches method calls to intrinsic codegen by receiver type (array, text,
//! numeric, map, set, tensor, vector, matrix, intervallum, sparsa). Each
//! intrinsic maps a Faber method name to emitted Rust source.

#![allow(clippy::match_same_arms, clippy::too_many_lines)]
#[path = "checked_scalar_shift.rs"]
mod checked_scalar_shift;
#[path = "heap.rs"]
mod heap;
#[path = "list_bisect.rs"]
mod list_bisect;
#[path = "list_mutation.rs"]
mod list_mutation;
#[path = "rounding_glyph.rs"]
mod rounding_glyph;
use super::super::conversion_outcome::ResultAbort;
use super::super::trap_wrap::{ReceiverMark, wrap_ok, wrap_ok_static, wrap_some};
use super::saturating_word::generate_saturating_word_numeric_method;
use super::scalar_activation::{
    generate_scalar_gelu, generate_scalar_sigmoid, generate_scalar_silu,
};
use super::scalar_float_ops::{generate_scalar_fma, generate_scalar_ldexp};
use super::{
    CodegenError, ExprEmitter, HirArrayElement, HirCallArg, HirExpression, HirExpressionKind,
    HirLiteral, Primitive, Symbol, Type, TypeId, type_from_id, type_to_rust,
};
use crate::intrinsics::{self, IntrinsicId, IntrinsicMirKind, MethodIntrinsic, MirCollectionOp};
use checked_scalar_shift::generate_checked_scalar_shift;
pub(super) use heap::generate_heap_push;
use list_bisect::generate_list_bisect;
use radix_codegen_shared::runtime_api::{
    DEC_STORE, EXACT_ADD, EXACT_FIT, EXACT_MUL, EXACT_POW, EXACT_STORE, REGEX_ESCAPE, REGEX_FIND,
    REGEX_FIND_ALL, REGEX_MATCH_END, REGEX_MATCH_GROUP, REGEX_MATCH_NAMED, REGEX_MATCH_START,
    REGEX_MATCH_TEXT, REGEX_MATCHES, REGEX_REPLACE, REGEX_REPLACE_WITH, REGEX_SPLIT, RuntimeItem,
    TRAP_FAIL, TRAP_OK_STATIC,
};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_types::CharClassification;

pub(super) fn try_generate_intrinsic_method_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_dropped: bool,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    // TARGET: intrinsic methods are recognized by receiver type, not by every
    // method name globally. This keeps ordinary user methods free to share
    // Latin names without being captured by the Rust backend.
    let Some(receiver_type_id) = receiver.ty else {
        return Ok(false);
    };
    let method_name = emitter.codegen.resolve_symbol(method);
    let rounding_glyph_name = method_name.strip_prefix("__faber_glyph_round:");
    let is_rounding_glyph = rounding_glyph_name.is_some();
    let lookup_name = rounding_glyph_name.unwrap_or(method_name);
    let entry = match intrinsics::lookup_method_for_type_id(
        receiver_type_id,
        emitter.types,
        lookup_name,
        args.len(),
    ) {
        Some(entry) => entry,
        // The type-expression constructor (size-type Z2) synthesizes a `crea`
        // call on a vacua receiver pre-typed with the claimed type
        // (`lower_construct`; the check lane rewrites its symbol to the
        // canonical spelling). The retired receiver row no longer resolves
        // it, so the constructor dispatches through its own entry.
        None if matches!(receiver.kind, HirExpressionKind::Empty)
            && method_name == "crea"
            && args.len() == 2 =>
        {
            &intrinsics::TENSOR_CONSTRUCTOR_ENTRY
        }
        None => return Ok(false),
    };
    let is_tensor_softmax = matches!(
        entry.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::TensorSoftmax)
    ) && matches!(
        type_from_id(
            emitter.types.peel_access_marker(receiver_type_id).1,
            emitter.types
        ),
        Type::Tensor(_, _)
    );
    let softmax_policy = if is_tensor_softmax {
        super::tensor_policy::tensor_softmax_mask_word(emitter, call_id, type_args)?
    } else {
        None
    };
    let is_list_sort = matches!(entry.receiver, intrinsics::IntrinsicReceiver::List)
        && matches!(entry.id(), Some(IntrinsicId::Sort | IntrinsicId::Sorted));
    let is_list_selection = matches!(entry.receiver, intrinsics::IntrinsicReceiver::List)
        && matches!(entry.id(), Some(IntrinsicId::Argsort | IntrinsicId::TopK));
    let list_sort_descending = if is_list_sort {
        super::sort_policy::resolve_list_sort_descending(emitter, call_id, type_args)?
    } else if is_list_selection {
        super::sort_policy::resolve_list_direction(
            emitter,
            call_id,
            type_args,
            entry.id() == Some(IntrinsicId::TopK),
        )?
    } else {
        false
    };
    let is_list_bisect = matches!(entry.receiver, intrinsics::IntrinsicReceiver::List)
        && entry.id() == Some(IntrinsicId::Bisect);
    let list_bisect_upper = if is_list_bisect {
        super::sort_policy::resolve_list_bisect_upper(emitter, call_id, type_args)?
    } else {
        false
    };
    if !type_args.is_empty()
        && softmax_policy.is_none()
        && !is_list_sort
        && !is_list_selection
        && !is_list_bisect
        && !matches!(
            entry.mir_kind,
            IntrinsicMirKind::ByteSliceView
                | IntrinsicMirKind::TensorEdgePolicy
                | IntrinsicMirKind::Collection(
                    MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf
                )
        )
    {
        return Err(CodegenError {
            message: "intrinsic method call cannot carry explicit type arguments".to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "rust_tensor_intrinsic_explicit_type_arguments_unsupported",
            )],
        });
    }
    let (_, receiver_payload_id) = emitter.types.peel_access_marker(receiver_type_id);
    let receiver_ty = type_from_id(receiver_payload_id, emitter.types);

    if entry.id() == Some(IntrinsicId::SinCos) {
        generate_scalar_sincos(emitter, receiver, &receiver_ty)?;
        return Ok(true);
    }

    match receiver_ty {
        Type::Array(elem_ty)
        | Type::BoundedArray {
            element: elem_ty, ..
        }
        | Type::RangedArray {
            element: elem_ty, ..
        } => generate_list_method(
            emitter,
            receiver,
            entry,
            elem_ty,
            args,
            result_ty,
            list_sort_descending,
            list_bisect_upper,
        ),
        Type::Heap {
            element, capacity, ..
        } => heap::generate_method(emitter, receiver, entry, args, element, capacity.is_some()),
        Type::Queue(elem_ty) | Type::Stack(elem_ty) => {
            generate_queue_stack_method(emitter, receiver, entry, elem_ty, args, false)
        }
        Type::BoundedQueue { element, .. } | Type::BoundedStack { element, .. } => {
            generate_queue_stack_method(emitter, receiver, entry, element, args, true)
        }
        Type::BoundedString { capacity } => {
            if let IntrinsicMirKind::CharClassification(predicate) = entry.mir_kind
                && matches!(
                    emitter.types.get_index(capacity),
                    radix_types::IndexExpr::Literal(1)
                )
            {
                generate_char_classification(emitter, receiver, predicate)
            } else if entry.id() == Some(IntrinsicId::Append) {
                generate_bounded_cord_append(emitter, receiver, &args[0].expr, BoundedCord::Text)
            } else {
                generate_text_method(emitter, receiver, entry, args, TextCarrier::BoundedString)
            }
        }
        Type::BoundedAscii { capacity } => {
            if let IntrinsicMirKind::CharClassification(predicate) = entry.mir_kind
                && matches!(
                    emitter.types.get_index(capacity),
                    radix_types::IndexExpr::Literal(1)
                )
            {
                generate_char_classification(emitter, receiver, predicate)
            } else if entry.id() == Some(IntrinsicId::Append) {
                generate_bounded_cord_append(emitter, receiver, &args[0].expr, BoundedCord::Ascii)
            } else if matches!(
                intrinsics::mir_collection_op(entry),
                Some(MirCollectionOp::CordCursor)
            ) {
                generate_ascii_method(emitter, receiver, entry, true)
            } else {
                generate_text_method(emitter, receiver, entry, args, TextCarrier::BoundedAscii)
            }
        }
        // WHY: `octeti` unifies with `lista<numerus<u8>>` (DEFER-029). Route
        // bytes receivers through the list codegen path with the u8 element
        // type so every `lista` method emits correctly on an bytes value. The
        // u8 id is looked up immutably because codegen holds `&TypeTable`; it is
        // guaranteed present whenever an bytes method argument is assignable to
        // `numerus<u8>`.
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
            let Some(elem_ty) = emitter
                .types
                .find_sized_numeric(radix_types::Primitive::Int, radix_types::NumericWidth::U8)
            else {
                return Err(CodegenError {
                    message: "list<b8> method requires u8 to be interned".to_owned(),
                    args: Vec::new(),
                });
            };
            generate_list_method(
                emitter,
                receiver,
                entry,
                elem_ty,
                args,
                result_ty,
                list_sort_descending,
                list_bisect_upper,
            )
        }
        Type::Primitive(Primitive::String) => {
            generate_text_method(emitter, receiver, entry, args, TextCarrier::Unbounded)
        }
        Type::Primitive(Primitive::Ascii) => {
            if matches!(
                intrinsics::mir_collection_op(entry),
                Some(MirCollectionOp::CordCursor)
            ) {
                generate_ascii_method(emitter, receiver, entry, false)
            } else {
                generate_text_method(emitter, receiver, entry, args, TextCarrier::Unbounded)
            }
        }
        Type::Primitive(Primitive::Regex) => generate_regex_method(emitter, receiver, entry, args),
        Type::Primitive(Primitive::Match) => generate_match_method(emitter, receiver, entry, args),
        Type::Primitive(
            primitive @ (Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Decimal),
        ) => {
            let target_ty = emitter.types.primitive(primitive);
            generate_numeric_method(
                emitter,
                receiver,
                entry,
                is_rounding_glyph,
                &receiver_ty,
                target_ty,
                result_ty,
                args,
            )
        }
        Type::SizedNumeric(_, _)
        | Type::ModularWord(_)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. } => generate_numeric_method(
            emitter,
            receiver,
            entry,
            is_rounding_glyph,
            &receiver_ty,
            receiver_type_id,
            result_ty,
            args,
        ),
        Type::SaturatingWord(width) => generate_saturating_word_numeric_method(
            emitter,
            receiver,
            entry,
            width,
            receiver_type_id,
            args,
        ),
        Type::Map(key_ty, value_ty) => {
            generate_tabula_method(emitter, receiver, entry, key_ty, value_ty, args)
        }
        Type::Set(elem_ty) => {
            generate_copia_method(emitter, receiver, entry, elem_ty, args, result_ty)
        }
        Type::Tensor(elem_ty, shape)
            if matches!(entry.mir_kind, IntrinsicMirKind::TensorEdgePolicy) =>
        {
            generate_tensor_limes(emitter, receiver, elem_ty, shape, type_args, result_ty)
        }
        Type::Tensor(elem_ty, _)
            if matches!(
                entry.mir_kind,
                IntrinsicMirKind::Collection(
                    MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf
                )
            ) =>
        {
            super::tensor_policy::generate_tensor_rope(
                emitter, call_id, receiver, elem_ty, type_args, args,
            )
        }
        Type::Tensor(elem_ty, _) => generate_tensor_method(
            emitter,
            receiver,
            entry,
            elem_ty,
            args,
            softmax_policy,
            result_dropped,
            result_ty,
        ),
        Type::Sparse(elem_ty, _) => super::sparsa::generate_sparsa_method(
            emitter, receiver, entry, elem_ty, args, result_ty,
        ),
        Type::Atomic(_) => generate_atomic_method(emitter, receiver, entry, args),
        Type::Range(bound_ty, _) => generate_range_method(emitter, receiver, entry, bound_ty, args),
        Type::Vector(elem_ty, width) => {
            generate_vector_method(emitter, receiver, entry, elem_ty, width, args)
        }
        Type::Matrix(elem_ty, shape) => {
            generate_matrix_method(emitter, receiver, entry, elem_ty, shape, args)
        }
        _ => Ok(false),
    }
}

fn generate_atomic_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let IntrinsicMirKind::Atomic(op) = entry.mir_kind else {
        return Ok(false);
    };
    emitter.generate_narrowed_use(receiver)?;
    match op {
        crate::intrinsics::MirAtomicOp::Load => {
            emitter
                .writer
                .write(".load(std::sync::atomic::Ordering::SeqCst)");
        }
        crate::intrinsics::MirAtomicOp::Store => {
            emitter.writer.write(".store(");
            emitter.expr(&args[0].expr)?;
            emitter
                .writer
                .write(", std::sync::atomic::Ordering::SeqCst)");
        }
        crate::intrinsics::MirAtomicOp::Exchange => {
            emitter.writer.write(".swap(");
            emitter.expr(&args[0].expr)?;
            emitter
                .writer
                .write(", std::sync::atomic::Ordering::SeqCst)");
        }
        crate::intrinsics::MirAtomicOp::CompareExchange => {
            emitter.writer.write(".compare_exchange(");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write(", ");
            emitter.expr(&args[1].expr)?;
            emitter
                .writer
                .write(", std::sync::atomic::Ordering::SeqCst, ");
            emitter
                .writer
                .write("std::sync::atomic::Ordering::SeqCst).is_ok()");
        }
    }
    Ok(true)
}

fn emit_matrix_coordinate_option(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    let matrix = emitter.codegen.temp_name('m', receiver.id.0);
    let coordinates = emitter.codegen.temp_name('c', index.id.0);
    emitter.writer.write(&format!(
        "{{ trait __FaberMatrixClone {{ fn __faber_clone(&self) -> Self; }} \
         impl<T: Clone, const R: usize, const C: usize> __FaberMatrixClone for [[T; C]; R] {{ \
         fn __faber_clone(&self) -> Self {{ self.clone() }} \
         }} let {matrix} = ("
    ));
    emitter.generate_narrowed_use(receiver)?;
    emitter
        .writer
        .write(&format!(").__faber_clone(); let {coordinates} = "));
    write_tensor_or_matrix_coordinate_list(emitter, index)?;
    emitter.writer.write(&format!(
        "; if {coordinates}.len() == 2 {{ \
         {matrix}.get({coordinates}[0] as usize).and_then(|row| \
         row.get({coordinates}[1] as usize)).cloned() \
         }} else {{ None }} }}"
    ));
    Ok(())
}

fn generate_matrix_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    shape: radix_types::IndexId,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let Some((rows, columns)) = crate::matrix_shape::literal_matrix_shape(shape, emitter.types)
    else {
        return Err(CodegenError {
            message: "Rust matrix intrinsic requires concrete matrix shape".to_owned(),
            args: Vec::new(),
        });
    };
    match entry.id() {
        Some(IntrinsicId::Added) => {
            generate_matrix_elementwise(emitter, receiver, rows, columns, "+", &args[0].expr)
        }
        Some(IntrinsicId::Subtracted) => {
            generate_matrix_elementwise(emitter, receiver, rows, columns, "-", &args[0].expr)
        }
        Some(IntrinsicId::Multiplied) => {
            generate_matrix_elementwise(emitter, receiver, rows, columns, "*", &args[0].expr)
        }
        Some(IntrinsicId::Divided) => {
            generate_matrix_elementwise(emitter, receiver, rows, columns, "/", &args[0].expr)
        }
        Some(IntrinsicId::Matmul) => {
            generate_matrix_matmul(emitter, receiver, rows, columns, &args[0].expr)
        }
        Some(IntrinsicId::Apply) => {
            generate_matrix_applica(emitter, receiver, rows, columns, &args[0].expr)
        }
        Some(IntrinsicId::Invert) => generate_matrix_inversa(emitter, receiver, rows, columns),
        Some(IntrinsicId::Transpose) => generate_matrix_transpone(emitter, receiver, rows, columns),
        // Q-X1: `longitudo` is the element count, rows times columns.
        Some(IntrinsicId::Length) => {
            emitter.writer.write("(");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(&format!(".len() * {columns}) as i64"));
            Ok(true)
        }
        Some(IntrinsicId::Get) => {
            emit_matrix_coordinate_option(emitter, receiver, &args[0].expr)?;
            Ok(true)
        }
        Some(IntrinsicId::At) => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emit_matrix_coordinate_option(emitter, receiver, &args[0].expr)?;
            emitter.writer.write(&format!(
                ".ok_or({:?})",
                crate::runtime_contract_tensor::ERR_ACCIPE_INVALID_INDEX
            ));
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_ACCIPE_INVALID_INDEX,
            )?;
            Ok(true)
        }
        Some(IntrinsicId::Set) => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            let mut temps = Vec::new();
            let coordinates = emitter.codegen.temp_name('c', args[0].expr.id.0);
            let stored = emitter.codegen.temp_name('v', args[1].expr.id.0);
            let matrix = emitter.codegen.temp_name('m', receiver.id.0);
            emitter.writer.write("{ ");
            super::super::ops::pre_eval_matrix_place(emitter, receiver, &mut temps)?;
            emitter.writer.write(&format!("let {coordinates} = "));
            write_tensor_or_matrix_coordinate_list(emitter, &args[0].expr)?;
            emitter.writer.write(&format!("; let {stored} = "));
            emitter.expr_as_type(&args[1].expr, elem_ty)?;
            emitter.writer.write(&format!("; let {matrix} = &mut ("));
            super::super::ops::write_assignment_place_object_with_temps(emitter, receiver, &temps)?;
            emitter.writer.write(&format!(
                "); if let Some(slot) = (if {coordinates}.len() == 2 {{ \
                 {matrix}.get_mut({coordinates}[0] as usize).and_then(|row| \
                 row.get_mut({coordinates}[1] as usize)) \
                 }} else {{ None }}) {{ *slot = {stored}; Ok(()) }} else {{ Err({:?}) }} }}",
                crate::runtime_contract_tensor::ERR_PONDE_INVALID_INDEX
            ));
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_PONDE_INVALID_INDEX,
            )?;
            Ok(true)
        }
        Some(IntrinsicId::Fma) => Err(CodegenError::not_yet(
            "matrix fma",
            vec![DiagnosticArg::new("issue", "rust_matrix_fma_unsupported")],
        )),
        Some(IntrinsicId::Ldexp) => Err(CodegenError::not_yet(
            "matrix ldexp",
            vec![DiagnosticArg::new("issue", "rust_matrix_ldexp_unsupported")],
        )),
        _ => Ok(false),
    }
}

pub(crate) fn generate_matrix_elementwise(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    rows: u8,
    columns: u8,
    op: &str,
    arg: &HirExpression,
) -> Result<bool, CodegenError> {
    let left = emitter.codegen.temp_name('t', receiver.id.0);
    let right = emitter.codegen.temp_name('t', arg.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.expr(arg)?;
    emitter.writer.write("; std::array::from_fn::<_, ");
    emitter.writer.write(&rows.to_string());
    emitter.writer.write(", _>(|row| std::array::from_fn::<_, ");
    emitter.writer.write(&columns.to_string());
    emitter.writer.write(", _>(|column| ");
    // Integer lanes fold in the exact ether and narrow once at the store,
    // like the vector elementwise twin.
    let element_rust = matrix_element_rust(emitter, receiver);
    let right_lane = if matrix_method_arg_is_matrix(emitter, arg) {
        format!("{right}[row][column]")
    } else {
        right.clone()
    };
    if matches!(op, "+" | "-" | "*") && is_integer_rust_type(&element_rust) {
        emitter.writer.write(&format!(
            "faber::exact::store::<{element_rust}>(\
             ({}[row][column] as i128) {op} ({right_lane} as i128), \
             \"collection element\")",
            left
        ));
    } else {
        emitter.writer.write(&left);
        emitter.writer.write("[row][column] ");
        emitter.writer.write(op);
        emitter.writer.write(" ");
        emitter.writer.write(&right_lane);
    }
    emitter.writer.write(")) }");
    Ok(true)
}

fn matrix_method_arg_is_matrix(emitter: &ExprEmitter<'_, '_>, arg: &HirExpression) -> bool {
    let Some(mut ty) = arg.ty else {
        return false;
    };
    ty = emitter.types.peel_access_marker(ty).1;
    while let Type::Alias(_, inner) = emitter.types.get(ty) {
        ty = *inner;
    }
    matches!(type_from_id(ty, emitter.types), Type::Matrix(_, _))
}

/// Rust spelling of a matrix receiver's element type, for an explicit
/// `sum::<T>()` (a bare `sum::<_>()` inside `from_fn::<_, N, _>` leaves rustc
/// nothing to infer from).
fn matrix_element_rust(emitter: &ExprEmitter<'_, '_>, receiver: &HirExpression) -> String {
    receiver
        .ty
        .map(|ty| emitter.types.peel_access_marker(ty).1)
        .and_then(|ty| match type_from_id(ty, emitter.types) {
            Type::Matrix(element, _) => Some(type_to_rust(emitter.codegen, element, emitter.types)),
            _ => None,
        })
        .unwrap_or_else(|| "_".to_owned())
}

fn matrix_integer_element(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Option<TypeId> {
    let receiver_ty = receiver.ty?;
    let (_, payload_ty) = emitter.types.peel_access_marker(receiver_ty);
    let Type::Matrix(element, _) = type_from_id(payload_ty, emitter.types) else {
        return None;
    };
    radix_types::numeric_width::numerus_integer_width(emitter.types, element)
        .filter(|width| !width.is_unbounded())?;
    Some(element)
}

/// Emit one bounded integer contraction using the exact carrier and narrow it
/// once at the collection-element store.
fn write_integer_matrix_contraction(
    emitter: &mut ExprEmitter<'_, '_>,
    element: TypeId,
    columns: u8,
    left: &str,
    left_access: &str,
    right: &str,
    right_access: &str,
) -> Result<(), CodegenError> {
    let add = super::super::exact_int::helper(&EXACT_ADD)?;
    let mul = super::super::exact_int::helper(&EXACT_MUL)?;
    let site = HirStoreSite {
        kind: HirStoreKind::Element,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    };
    let store = super::super::exact_int::store_helper(&EXACT_STORE, &site)?;
    let element_rust = type_to_rust(emitter.codegen, element, emitter.types);
    let expression = format!(
        "{store}::<{element_rust}>((0..{columns}).fold(0_i128, |__acc, k| {add}(__acc, {mul}({left}{left_access} as i128, {right}{right_access} as i128))), \"collection element\")"
    );
    emitter.writer.write(&expression);
    Ok(())
}

/// Emit `matrix<T, [R, C]>.matmul(rhs: matrix<T, [C, P]>) -> matrix<T, [R, P]>`.
///
/// Extracts `P` (the inner column count of `rhs`) from the HIR argument type.
pub(crate) fn generate_matrix_matmul(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    rows: u8,
    columns: u8,
    arg: &HirExpression,
) -> Result<bool, CodegenError> {
    // Determine P = rhs inner column count from the arg type.
    let arg_ty_id = arg.ty.ok_or_else(|| CodegenError {
        message: "matrix matmul argument missing type".to_owned(),
        args: Vec::new(),
    })?;
    let p = match type_from_id(arg_ty_id, emitter.types) {
        Type::Matrix(_, shape) => crate::matrix_shape::literal_matrix_shape(shape, emitter.types)
            .map(|(_, p)| p)
            .ok_or_else(|| CodegenError {
                message: "matrix matmul requires concrete rhs matrix shape".to_owned(),
                args: Vec::new(),
            })?,
        _ => {
            return Err(CodegenError {
                message: "matrix matmul requires a matrix argument".to_owned(),
                args: Vec::new(),
            });
        }
    };

    let integer_element = matrix_integer_element(emitter, receiver);
    let left = emitter.codegen.temp_name('t', receiver.id.0);
    let right = emitter.codegen.temp_name('t', arg.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.expr(arg)?;
    emitter.writer.write("; std::array::from_fn::<_, ");
    emitter.writer.write(&rows.to_string());
    emitter.writer.write(", _>(|row| std::array::from_fn::<_, ");
    emitter.writer.write(&p.to_string());
    emitter.writer.write(", _>(|col| ");
    if let Some(element) = integer_element {
        write_integer_matrix_contraction(
            emitter, element, columns, &left, "[row][k]", &right, "[k][col]",
        )?;
    } else {
        emitter.writer.write("(0..");
        emitter.writer.write(&columns.to_string());
        emitter.writer.write(").map(|k| ");
        emitter.writer.write(&left);
        emitter.writer.write("[row][k] * ");
        emitter.writer.write(&right);
        emitter.writer.write("[k][col]).sum::<");
        emitter
            .writer
            .write(&matrix_element_rust(emitter, receiver));
        emitter.writer.write(">()");
    }
    emitter.writer.write(")) }");
    Ok(true)
}

/// Emit `matrix<T, [R, C]>.applica(rhs: vector<T, size C>) -> vector<T, size R>`.
///
/// WHY: typecheck specializes `applica` to a vector peer, so this is always
/// matrix-vector multiplication (each row dotted with the vector).
pub(crate) fn generate_matrix_applica(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    rows: u8,
    columns: u8,
    arg: &HirExpression,
) -> Result<bool, CodegenError> {
    let integer_element = matrix_integer_element(emitter, receiver);
    let left = emitter.codegen.temp_name('t', receiver.id.0);
    let right = emitter.codegen.temp_name('t', arg.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.expr(arg)?;
    emitter.writer.write("; std::array::from_fn::<_, ");
    emitter.writer.write(&rows.to_string());
    emitter.writer.write(", _>(|row| ");
    if let Some(element) = integer_element {
        write_integer_matrix_contraction(
            emitter, element, columns, &left, "[row][k]", &right, "[k]",
        )?;
    } else {
        emitter.writer.write("(0..");
        emitter.writer.write(&columns.to_string());
        emitter.writer.write(").map(|col| ");
        emitter.writer.write(&left);
        emitter.writer.write("[row][col] * ");
        emitter.writer.write(&right);
        emitter.writer.write("[col]).sum::<");
        emitter
            .writer
            .write(&matrix_element_rust(emitter, receiver));
        emitter.writer.write(">()");
    }
    emitter.writer.write(") }");
    Ok(true)
}

/// Emit `lhs ⊗ rhs` — the binop outer product `vector<T, size N> ⊗ vector<T, size M>`
/// → `matrix<T, [N, M]>`. TENSOR-GLYPHS-1B host carrier for the rank-sum rule.
pub(crate) fn generate_binop_outer_product(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    rows: u8,
    columns: u8,
) -> Result<bool, CodegenError> {
    let left = emitter.codegen.temp_name('t', lhs.id.0);
    let right = emitter.codegen.temp_name('t', rhs.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.expr(lhs)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.expr(rhs)?;
    emitter.writer.write("; std::array::from_fn::<_, ");
    emitter.writer.write(&rows.to_string());
    emitter.writer.write(", _>(|row| std::array::from_fn::<_, ");
    emitter.writer.write(&columns.to_string());
    emitter.writer.write(", _>(|column| ");
    emitter.writer.write(&left);
    emitter.writer.write("[row] * ");
    emitter.writer.write(&right);
    emitter.writer.write("[column])) }");
    Ok(true)
}

/// Emit `matrix<T, [R, C]>.transpone() -> matrix<T, [C, R]>` as an inline
/// nested-array build with the dimensions swapped.
///
/// WHY: the generic fall-through emitted `.transpone()`, which arrays do not
/// have; the shape is concrete here, so the transpose is built in place.
fn generate_matrix_transpone(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    rows: u8,
    columns: u8,
) -> Result<bool, CodegenError> {
    let m = emitter.codegen.temp_name('t', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&m);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; std::array::from_fn::<_, ");
    emitter.writer.write(&columns.to_string());
    emitter
        .writer
        .write(", _>(|column| std::array::from_fn::<_, ");
    emitter.writer.write(&rows.to_string());
    emitter.writer.write(", _>(|row| ");
    emitter.writer.write(&m);
    emitter.writer.write("[row][column])) }");
    Ok(true)
}

/// Emit `matrix<T, [N, N]>.inversa() -> Option<matrix<T, [N, N]>>`.
///
/// Supports 2×2 analytic inverse. Returns `None` for singular matrices.
/// Larger square matrices return an error (not yet supported).
fn generate_matrix_inversa(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    rows: u8,
    columns: u8,
) -> Result<bool, CodegenError> {
    if rows != columns {
        return Err(CodegenError {
            message: "matrix inverse requires a square matrix".to_owned(),
            args: Vec::new(),
        });
    }
    let m = emitter.codegen.temp_name('t', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&m);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; ");
    match rows {
        2 => {
            // 2×2 analytic inverse: (1/det) * [[d, -b], [-c, a]]
            emitter.writer.write("let det = ");
            emitter.writer.write(&m);
            emitter.writer.write("[0][0] * ");
            emitter.writer.write(&m);
            emitter.writer.write("[1][1] - ");
            emitter.writer.write(&m);
            emitter.writer.write("[0][1] * ");
            emitter.writer.write(&m);
            emitter
                .writer
                .write("[1][0]; if det == 0.0 { None } else { let inv_det = 1.0 / det; Some([");
            emitter.writer.write("[inv_det * ");
            emitter.writer.write(&m);
            emitter.writer.write("[1][1], inv_det * -");
            emitter.writer.write(&m);
            emitter.writer.write("[0][1]],\n            [inv_det * -");
            emitter.writer.write(&m);
            emitter.writer.write("[1][0], inv_det * ");
            emitter.writer.write(&m);
            emitter.writer.write("[0][0]]]) } }");
        }
        _ => {
            return Err(CodegenError::not_yet(
                format!("matrix inversa: {rows}x{rows} not yet supported; only 2x2 is supported"),
                Vec::new(),
            ));
        }
    }
    Ok(true)
}

fn generate_vector_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    width: radix_types::IndexId,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    // S0-G3R: a parametric width (`vector<f32, size N>` under `fn add<size N>`)
    // renders as `[f32; N]`, so width-agnostic bodies (elementwise, dot,
    // crea) proceed with the width unknown; only width-specialized bodies
    // (cross, swizzle, longitudo, normalizata) require the concrete width.
    let width = crate::vector_width::literal_vector_width(width, emitter.types);
    match entry.id() {
        Some(IntrinsicId::Dot) => {
            generate_vector_productum(emitter, receiver, elem_ty, &args[0].expr)
        }
        Some(IntrinsicId::Dot4) => {
            let left = emitter.codegen.temp_name('t', receiver.id.0);
            let right = emitter.codegen.temp_name('t', args[0].expr.id.0);
            emitter.writer.write("{ let ");
            emitter.writer.write(&left);
            emitter.writer.write(" = ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&right);
            emitter.writer.write(" = ");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write("; ");
            emitter.writer.write(&left);
            emitter.writer.write(".into_iter().zip(");
            emitter.writer.write(&right);
            emitter
                .writer
                .write(").map(|(left, right)| (left as i32) * (right as i32)).sum::<i32>() }");
            Ok(true)
        }
        Some(IntrinsicId::Cross) => match width {
            Some(width) => generate_vector_transversum(emitter, receiver, width, &args[0].expr),
            None => Err(CodegenError {
                message: "Rust vector cross product requires concrete vector width".to_owned(),
                args: Vec::new(),
            }),
        },
        Some(IntrinsicId::Added) => {
            generate_vector_elementwise(emitter, receiver, "+", &args[0].expr)
        }
        Some(IntrinsicId::Subtracted) => {
            generate_vector_elementwise(emitter, receiver, "-", &args[0].expr)
        }
        Some(IntrinsicId::Multiplied) => {
            generate_vector_elementwise(emitter, receiver, "*", &args[0].expr)
        }
        Some(IntrinsicId::Divided) => {
            generate_vector_elementwise(emitter, receiver, "/", &args[0].expr)
        }
        // Q-X1: `longitudo` is the lane count even for a parametric width.
        Some(IntrinsicId::Length) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".len() as i64");
            Ok(true)
        }
        Some(IntrinsicId::Norm) => match width {
            Some(width) => generate_vector_norma(emitter, receiver, width, elem_ty),
            None => Err(CodegenError {
                message: "Rust vector norm requires concrete vector width".to_owned(),
                args: Vec::new(),
            }),
        },
        Some(IntrinsicId::Normalize) => match width {
            Some(width) => generate_vector_normalizata(emitter, receiver, width, elem_ty),
            None => Err(CodegenError {
                message: "Rust vector normalizata requires concrete vector width".to_owned(),
                args: Vec::new(),
            }),
        },
        Some(IntrinsicId::Create) => generate_vector_crea(emitter, width, elem_ty),
        Some(IntrinsicId::Fma) => Err(CodegenError::not_yet(
            "vector fma",
            vec![DiagnosticArg::new("issue", "rust_vector_fma_unsupported")],
        )),
        Some(IntrinsicId::Ldexp) => Err(CodegenError::not_yet(
            "vector ldexp",
            vec![DiagnosticArg::new("issue", "rust_vector_ldexp_unsupported")],
        )),
        _ => Ok(false),
    }
}

pub(crate) fn generate_vector_productum(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    elem_ty: TypeId,
    arg: &HirExpression,
) -> Result<bool, CodegenError> {
    let elem_rust = type_to_rust(emitter.codegen, elem_ty, emitter.types);
    let left = emitter.codegen.temp_name('t', receiver.id.0);
    let right = emitter.codegen.temp_name('t', arg.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.expr(arg)?;
    emitter.writer.write("; ");
    emitter.writer.write(&left);
    emitter.writer.write(".into_iter().zip(");
    emitter.writer.write(&right);
    emitter
        .writer
        .write(").map(|(left, right)| left * right).sum::<");
    emitter.writer.write(&elem_rust);
    emitter.writer.write(">() }");
    Ok(true)
}

pub(crate) fn generate_vector_elementwise(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    op: &str,
    arg: &HirExpression,
) -> Result<bool, CodegenError> {
    let left = emitter.codegen.temp_name('t', receiver.id.0);
    let right = emitter.codegen.temp_name('t', arg.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.expr(arg)?;
    // A literal width pins the array length, so the result also types in a
    // position with no annotation (`print a + b`).
    let width = receiver
        .ty
        .and_then(|ty| match type_from_id(ty, emitter.types) {
            Type::Vector(_, width) => {
                crate::vector_width::literal_vector_width(width, emitter.types)
            }
            _ => None,
        });
    let element_rust = vector_element_rust_type(emitter, receiver);
    let right_lane = if vector_method_arg_is_vector(emitter, arg) {
        format!("{right}[i]")
    } else {
        right.clone()
    };
    match width {
        Some(width) => emitter
            .writer
            .write(&format!("; std::array::from_fn::<_, {width}, _>(|i| ")),
        None => emitter.writer.write("; std::array::from_fn(|i| "),
    }
    // Integer lanes fold in the exact ether and narrow once at the store
    // (the arithmetic runs unbounded; the lane width applies only there), so
    // an overflowing lane traps the store instead of panicking mid-lane.
    if matches!(op, "+" | "-" | "*") && is_integer_rust_type(&element_rust) {
        emitter.writer.write(&format!(
            "faber::exact::store::<{element_rust}>(\
             ({}[i] as i128) {op} ({right_lane} as i128), \
             \"collection element\")",
            left
        ));
    } else {
        emitter.writer.write(&left);
        emitter.writer.write("[i] ");
        emitter.writer.write(op);
        emitter.writer.write(" ");
        emitter.writer.write(&right_lane);
    }
    emitter.writer.write(") }");
    Ok(true)
}

/// Rust spelling of a vector receiver's element type.
fn vector_element_rust_type(emitter: &ExprEmitter<'_, '_>, receiver: &HirExpression) -> String {
    receiver
        .ty
        .map(|ty| emitter.types.peel_access_marker(ty).1)
        .and_then(|ty| match type_from_id(ty, emitter.types) {
            Type::Vector(element, _) => Some(type_to_rust(emitter.codegen, element, emitter.types)),
            _ => None,
        })
        .unwrap_or_else(|| "_".to_owned())
}

fn vector_method_arg_is_vector(emitter: &ExprEmitter<'_, '_>, arg: &HirExpression) -> bool {
    let Some(mut ty) = arg.ty else {
        return false;
    };
    ty = emitter.types.peel_access_marker(ty).1;
    while let Type::Alias(_, inner) = emitter.types.get(ty) {
        ty = *inner;
    }
    matches!(type_from_id(ty, emitter.types), Type::Vector(_, _))
}

/// Whether a Rust primitive carrier is an integer lane (not float, not bool).
fn is_integer_rust_type(rust: &str) -> bool {
    matches!(
        rust,
        "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64" | "usize"
    )
}

pub(crate) fn generate_vector_transversum(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    width: u8,
    arg: &HirExpression,
) -> Result<bool, CodegenError> {
    if width != 3 {
        return Err(CodegenError {
            message: "Rust vector cross product requires width 3".to_owned(),
            args: Vec::new(),
        });
    }
    let left = emitter.codegen.temp_name('t', receiver.id.0);
    let right = emitter.codegen.temp_name('t', arg.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.expr(arg)?;
    emitter.writer.write("; [");
    emitter.writer.write(&left);
    emitter.writer.write("[1] * ");
    emitter.writer.write(&right);
    emitter.writer.write("[2] - ");
    emitter.writer.write(&left);
    emitter.writer.write("[2] * ");
    emitter.writer.write(&right);
    emitter.writer.write("[1], ");
    emitter.writer.write(&left);
    emitter.writer.write("[2] * ");
    emitter.writer.write(&right);
    emitter.writer.write("[0] - ");
    emitter.writer.write(&left);
    emitter.writer.write("[0] * ");
    emitter.writer.write(&right);
    emitter.writer.write("[2], ");
    emitter.writer.write(&left);
    emitter.writer.write("[0] * ");
    emitter.writer.write(&right);
    emitter.writer.write("[1] - ");
    emitter.writer.write(&left);
    emitter.writer.write("[1] * ");
    emitter.writer.write(&right);
    emitter.writer.write("[0]] }");
    Ok(true)
}

fn vector_sum_of_squares(recv: &str, width: u8) -> String {
    use std::fmt::Write as _;
    let mut sum = format!("({recv}[0] * {recv}[0]");
    for i in 1..width {
        write!(sum, " + {recv}[{i}] * {recv}[{i}]").ok();
    }
    sum.push(')');
    sum
}

/// Emit `vector<T, size N>.norm() -> T` — vector magnitude (sqrt of sum of squares).
///
/// For integer element types, emits `((sum of squares) as f64).sqrt() as <T>`
/// with `<T>` the element carrier. For floating-point element types, emits
/// `(sum of squares).sqrt()`.
fn generate_vector_norma(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    width: u8,
    elem_ty: TypeId,
) -> Result<bool, CodegenError> {
    let recv = emitter.codegen.temp_name('t', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&recv);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; ");
    let sum_of_squares = vector_sum_of_squares(&recv, width);
    match type_from_id(elem_ty, emitter.types) {
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
            let carrier = type_to_rust(emitter.codegen, elem_ty, emitter.types);
            emitter
                .writer
                .write(&format!("({sum_of_squares} as f64).sqrt() as {carrier} }}"));
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            emitter.writer.write(&format!("{sum_of_squares}.sqrt() }}"));
        }
        _ => {
            return Err(CodegenError {
                message: "vector norm requires numeric element type".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(true)
}

/// Emit `vector<T, size N>.normalizata() -> vector<T, size N>` — normalized unit vector.
///
/// Divides each element by `norm()`. Uses f64 intermediate for integer types.
fn generate_vector_normalizata(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    width: u8,
    elem_ty: TypeId,
) -> Result<bool, CodegenError> {
    let recv = emitter.codegen.temp_name('t', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&recv);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let longo = ");
    let sum_of_squares = vector_sum_of_squares(&recv, width);
    match type_from_id(elem_ty, emitter.types) {
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
            let carrier = type_to_rust(emitter.codegen, elem_ty, emitter.types);
            emitter.writer.write(&format!(
                "({sum_of_squares} as f64).sqrt(); std::array::from_fn(|i| ("
            ));
            emitter.writer.write(&recv);
            emitter
                .writer
                .write(&format!("[i] as f64 / longo) as {carrier}) }}"));
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            emitter.writer.write(&format!(
                "{sum_of_squares}.sqrt(); std::array::from_fn(|i| "
            ));
            emitter.writer.write(&recv);
            emitter.writer.write("[i] / longo) }");
        }
        _ => {
            return Err(CodegenError {
                message: "vector normalizata requires numeric element type".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(true)
}

/// Emit `vector<T, size N>.crea() -> vector<T, size N>` — create a zero-filled vector.
///
/// Produces a zero-initialized fixed-size array.
fn generate_vector_crea(
    emitter: &mut ExprEmitter<'_, '_>,
    width: Option<u8>,
    elem_ty: TypeId,
) -> Result<bool, CodegenError> {
    let Some(width) = width else {
        return Err(CodegenError {
            message: "Rust vector crea requires concrete vector width".to_owned(),
            args: Vec::new(),
        });
    };
    match type_from_id(elem_ty, emitter.types) {
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
            emitter.writer.write("[0; ");
            emitter.writer.write(&width.to_string());
            emitter.writer.write("]");
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            emitter.writer.write("[0.0; ");
            emitter.writer.write(&width.to_string());
            emitter.writer.write("]");
        }
        _ => {
            return Err(CodegenError {
                message: "vector crea requires numeric element type".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(true)
}

fn generate_range_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    bound_ty: TypeId,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    match entry.id() {
        Some(IntrinsicId::Contains) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".continet(&");
            emitter.expr_as_type(&args[0].expr, bound_ty)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Some(IntrinsicId::Intersect) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".inter(");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Some(IntrinsicId::UnionShared) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".union(");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Some(IntrinsicId::Length) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".longitudo()");
            Ok(true)
        }
        Some(IntrinsicId::Subset)
        | Some(IntrinsicId::Subseteq)
        | Some(IntrinsicId::Supset)
        | Some(IntrinsicId::Supseteq) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".");
            emitter.writer.write(entry.faber_name);
            emitter.writer.write("(&");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Some(IntrinsicId::Clamp) => {
            let arg_is_range = args[0]
                .expr
                .ty
                .is_some_and(|ty| matches!(type_from_id(ty, emitter.types), Type::Range(..)));
            emitter.generate_narrowed_use(receiver)?;
            if arg_is_range {
                emitter.writer.write(".coercere_intervallum(&");
                emitter.expr(&args[0].expr)?;
                emitter.writer.write(")");
            } else {
                emitter.writer.write(".coercere(");
                emitter.expr(&args[0].expr)?;
                emitter.writer.write(")");
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[derive(Clone, Copy)]
enum BoundedCord {
    Text,
    Ascii,
}

/// Emit an append through a bounded cord's real scalar carrier API.
///
/// The semantic append parameter is `ascii<1>` for text/ascii cords, which
/// lowers to the unbounded `faber::Ascii` carrier in Rust. The bounded runtime
/// APIs take their scalar payloads instead: `char` for `TextusN` and `u8` for
/// `AsciiN`. Convert the wrapper at this boundary rather than relying on a
/// Rust cast or passing the wrapper to the carrier.
fn generate_bounded_cord_append(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    value: &HirExpression,
    cord: BoundedCord,
) -> Result<bool, CodegenError> {
    let value_ty = value.ty.ok_or_else(|| CodegenError {
        message: "bounded cord append argument missing type".to_owned(),
        args: Vec::new(),
    })?;
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.generate_narrowed_use_mut(receiver)?;
    emitter.writer.write(".appende(");
    let argument_mark = ReceiverMark::here(emitter.writer);
    emitter.expr_as_type(value, value_ty)?;
    match cord {
        BoundedCord::Text => {
            emitter.writer.write(".to_textus().chars().next()");
            wrap_some(
                emitter.writer,
                argument_mark,
                "textus append argument must be one scalar",
            );
        }
        BoundedCord::Ascii => {
            emitter.writer.write(".to_byte()");
            wrap_some(
                emitter.writer,
                argument_mark,
                "ascii append argument must be one byte",
            );
        }
    }
    emitter.writer.write(")");
    super::super::conversion_outcome::write_result_conversion_outcome_at(
        emitter,
        mark,
        None,
        "bounded cord append overflow",
        ResultAbort::Ok,
    )?;
    Ok(true)
}

fn generate_queue_stack_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    args: &[HirCallArg],
    bounded: bool,
) -> Result<bool, CodegenError> {
    let IntrinsicMirKind::Collection(op) = entry.mir_kind else {
        return Ok(false);
    };
    match op {
        MirCollectionOp::Append => {
            if bounded {
                // Bounded queue/stack append has the same typed Result carrier
                // as bounded list append. The active conversion policy decides
                // between `?`, a handled break, and an explicit expect.
                let mark =
                    super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
                emitter.generate_narrowed_use_mut(receiver)?;
                emitter.writer.write(".appende(");
                write_list_append_element(emitter, &args[0].expr, elem_ty)?;
                emitter.writer.write(")");
                super::super::conversion_outcome::write_result_conversion_outcome_at(
                    emitter,
                    mark,
                    None,
                    "queue/stack append overflow",
                    ResultAbort::Ok,
                )?;
            } else {
                emitter.generate_narrowed_use_mut(receiver)?;
                emitter.writer.write(".appende(");
                write_list_append_element(emitter, &args[0].expr, elem_ty)?;
                emitter.writer.write(")");
            }
        }
        MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast => {
            emitter.generate_narrowed_use_mut(receiver)?;
            emitter.writer.write(".");
            emitter.writer.write(entry.faber_name);
            emitter.writer.write("()");
        }
        MirCollectionOp::Length => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".longitudo()");
        }
        _ => {
            return Err(CodegenError::not_yet(
                "queue/stack intrinsic has no HIR lane lowering".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_queue_stack_method_unsupported",
                )],
            ));
        }
    }
    Ok(true)
}

/// A list `.summa()` over integers (ruling 21): the running total is exact in
/// `i128` and checked against the 64-bit cap only, then typed by the range
/// rule (`i64` for signed elements, `u64` for unsigned). The slot policy is
/// applied by the store the typechecker puts after the sum.
fn write_exact_integer_sum(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    cap: &str,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(&super::super::exact_int::helper(&EXACT_FIT)?);
    emitter.writer.write("::<");
    emitter.writer.write(cap);
    emitter.writer.write(">(");
    super::super::exact_int::write_exact_list_sum(emitter, receiver)?;
    emitter.writer.write(")");
    Ok(())
}

/// `lista<T>.argmaxima()/argminima()` — best-index scan (LSR-W0 contract).
///
/// First-index ties win (strict improvement only replaces the incumbent),
/// an empty source yields `None` (nihil), and for `fractus` elements the NaN
/// law mirrors `max from`'s `f64::max` fold: NaN never wins while a number
/// participates, and an all-NaN source keeps index 0.
fn generate_list_arg_extremum(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    elem_ty: TypeId,
    is_max: bool,
) -> Result<bool, CodegenError> {
    let source = emitter.codegen.temp_name('t', receiver.id.0);
    let best = format!("{source}_best");
    let ordering = if is_max { ">" } else { "<" };
    let is_float = matches!(
        type_from_id(elem_ty, emitter.types),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    );
    emitter.writer.write("{ let ");
    emitter.writer.write(&source);
    emitter.writer.write(" = &");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let mut ");
    emitter.writer.write(&best);
    emitter
        .writer
        .write(": Option<usize> = None; for (i, x) in ");
    emitter.writer.write(&source);
    emitter.writer.write(".iter().enumerate() { if ");
    emitter.writer.write(&best);
    emitter.writer.write(".is_none_or(|b| ");
    if is_float {
        emitter.writer.write("!x.is_nan() && (");
        emitter.writer.write(&source);
        emitter.writer.write("[b].is_nan() || *x ");
        emitter.writer.write(ordering);
        emitter.writer.write(" ");
        emitter.writer.write(&source);
        emitter.writer.write("[b])");
    } else {
        emitter.writer.write("*x ");
        emitter.writer.write(ordering);
        emitter.writer.write(" ");
        emitter.writer.write(&source);
        emitter.writer.write("[b]");
    }
    emitter.writer.write(") { ");
    emitter.writer.write(&best);
    emitter.writer.write(" = Some(i); } } ");
    emitter.writer.write(&best);
    emitter.writer.write(".map(|b| b as i64) }");
    Ok(true)
}

pub(super) fn is_float_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            // A policy cell (unranged or ranged) reads as its bare float width
            // (ruling 2026-11-25): method math computes as the plain carrier,
            // so the IEEE extremum body with its NaN and signed-zero rules is
            // the correct route.
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
    )
}

/// IEEE 754-2019 `minimum`/`maximum` over two already-bound float operands
/// (operator ruling 2026-09-24): NaN in either operand propagates and -0.0
/// orders below +0.0. Rust's `f64::min`/`max` ignore NaN and leave the zero
/// sign unspecified, and `f64::minimum`/`maximum` are not yet stable.
pub(in crate::expr) fn ieee_extremum_body(is_max: bool, l: &str, r: &str) -> String {
    let (cmp, sign) = if is_max {
        (">", "is_sign_positive")
    } else {
        ("<", "is_sign_negative")
    };
    format!(
        "if {l}.is_nan() || {r}.is_nan() {{ {l} + {r} }} else if {l} {cmp} {r} || ({l} == {r} && {l}.{sign}()) {{ {l} }} else {{ {r} }}"
    )
}

/// Annotate a float operand binding so its IEEE `minimum`/`maximum` method
/// calls never meet an ambiguous `{float}` literal type.
fn write_float_binding_type(emitter: &mut ExprEmitter<'_, '_>, ty: TypeId) {
    if is_float_type(&type_from_id(ty, emitter.types)) {
        emitter.writer.write(": ");
        let rust_ty = type_to_rust(emitter.codegen, ty, emitter.types);
        emitter.writer.write(&rust_ty);
    }
}

/// The report text of a failed `at` read; it is the text the MIR lowering
/// reports (`diagnostic_at_out_of_range` in `radix-module`), so a handler sees
/// the same failure on the runner and on Rust (need 65f5bb07).
const ERR_AT_OUT_OF_RANGE: &str = "at: index out of range or key missing";

/// Which receiver an `at` read (la `apud`) is over.
#[derive(Clone, Copy)]
enum AtRead {
    List,
    Text(TextCarrier),
    Map(TypeId),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextCarrier {
    Unbounded,
    BoundedString,
    BoundedAscii,
}

fn write_text_char_get(
    emitter: &mut ExprEmitter<'_, '_>,
    index: &HirExpression,
    carrier: TextCarrier,
) -> Result<(), CodegenError> {
    let (prefix, suffix) = match carrier {
        TextCarrier::Unbounded => (".chars().nth(", ")"),
        TextCarrier::BoundedString => (".as_scalars().get(", ").copied()"),
        TextCarrier::BoundedAscii => (".as_bytes().get(", ").copied().map(char::from)"),
    };
    emitter.writer.write(prefix);
    super::super::access::write_usize_cast(emitter, index)?;
    emitter.writer.write(suffix);
    Ok(())
}

/// Whether `entry` is the failable positional read `c.at(i)` / `c.apud(i)`.
fn is_at_read(entry: &MethodIntrinsic, args: &[HirCallArg]) -> bool {
    entry.failable && entry.id() == Some(IntrinsicId::At) && args.len() == 1
}

/// Emit `c.at(i)`: the checked element read as a `Result<T, &'static str>`
/// carrier, finished through the same outcome ladder as the tensor `accipe`
/// (a `fac`/`cape` handler or `⊥` default takes the failure, a `⇥ textus`
/// function propagates it, an unhandled one traps with the report text).
fn generate_at_read(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    index: &HirExpression,
    shape: AtRead,
) -> Result<bool, CodegenError> {
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.generate_narrowed_use(receiver)?;
    match shape {
        AtRead::List => {
            emitter.writer.write(".get(");
            super::super::access::write_usize_cast(emitter, index)?;
            emitter.writer.write(").cloned()");
        }
        AtRead::Text(carrier) => write_text_char_get(emitter, index, carrier)?,
        AtRead::Map(key_ty) => {
            emitter.writer.write(".get(");
            write_map_lookup_key_arg(emitter, index, key_ty)?;
            emitter.writer.write(").cloned()");
        }
    }
    emitter
        .writer
        .write(&format!(".ok_or({ERR_AT_OUT_OF_RANGE:?})"));
    write_tensor_result_outcome(emitter, mark, ERR_AT_OUT_OF_RANGE)?;
    Ok(true)
}

/// Whether `entry` is the failable `lista` window `sectio` (`slice`).
///
/// A list window reports an out-of-range bound on `⇥` (operator ruling
/// 2026-10-17, Q3), the same fault family as the `at` read: the payload is
/// data (start, end, list length), never prose.
fn is_checked_list_slice(entry: &MethodIntrinsic, args: &[HirCallArg]) -> bool {
    entry.failable
        && entry.id() == Some(IntrinsicId::Slice)
        && args.len() == 2
        && matches!(
            entry.mir_kind,
            IntrinsicMirKind::Collection(MirCollectionOp::Slice)
        )
}

/// Whether `entry` is a failable `lista` count window: `prima` (`take`),
/// `ultima` (`take_last`) or `omissa` (`drop`).
fn is_checked_list_take(entry: &MethodIntrinsic, args: &[HirCallArg]) -> bool {
    entry.failable
        && matches!(
            entry.id(),
            Some(IntrinsicId::Take | IntrinsicId::TakeLast | IntrinsicId::Drop)
        )
        && args.len() == 1
        && matches!(
            entry.mir_kind,
            IntrinsicMirKind::Collection(
                MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst
            )
        )
}

/// Where a checked list window sends its failure.
///
/// The payload is already the `String` the MIR runner reports
/// (`slice_out_of_range 1 9 3`, digits only), so this ladder never invents a
/// message the way `conversio_outcome`'s `ResultAbort` variants do: a handler
/// or `⊥` default takes it, a `⇥ textus` function propagates it unchanged, and
/// an unhandled one traps with that exact text — the text the runner prints
/// for the unhandled form.
#[derive(Clone, Copy)]
enum TrimOutcome {
    Handled(&'static str),
    Propagate,
    Trap,
}

fn trim_outcome(emitter: &ExprEmitter<'_, '_>) -> TrimOutcome {
    let string_channel =
        crate::types::throw_payload_stringifies(emitter.codegen.current_err_ty(), emitter.types);
    if let Some(label) = emitter.policy.handled_result_label {
        if !string_channel {
            return TrimOutcome::Trap;
        }
        return TrimOutcome::Handled(label);
    }
    if string_channel && super::super::conversion_outcome::conversion_propagates(emitter, None) {
        return TrimOutcome::Propagate;
    }
    TrimOutcome::Trap
}

/// Emit the checked window (`slice(lo, hi)`):
///
/// ```text
/// match { let t = &recv; let l = t.len() as i64; let s = lo; let e = hi;
///   if 0 <= s && s <= e && e <= l { Ok(t[s as usize..e as usize].to_vec()) }
///   else { Err(format!("slice_out_of_range {} {} {}", s, e, l)) } }
/// ```
///
/// The fault carries the requested bounds and the list length as data, never
/// prose, and the strict window only runs once the guard admits it, so no
/// range index can panic. `TrimOutcome` finishes the carrier.
///
/// A `textus` window (Q-B3) takes the same shape over Unicode scalars: the
/// length is the `chars().count()` and the admitted window collects the
/// characters `start..end` into a `String`. `text` is `None` for a list and
/// `Some(bounded)` for a text receiver.
fn generate_checked_list_slice(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
    text: Option<bool>,
) -> Result<bool, CodegenError> {
    let outcome = trim_outcome(emitter);
    // A propagating carrier keeps its `Err` and takes `?` after the block.
    if !matches!(outcome, TrimOutcome::Propagate) {
        emitter.writer.write("match ");
    }
    let source = emitter.codegen.temp_name('t', receiver.id.0);
    let length = emitter.codegen.temp_name('l', receiver.id.0);
    let start = emitter.codegen.temp_name('s', receiver.id.0);
    let end = emitter.codegen.temp_name('e', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&source);
    emitter.writer.write(" = ");
    if text == Some(true) {
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write(".to_textus()");
    } else {
        emitter.writer.write("&");
        emitter.generate_narrowed_use(receiver)?;
    }
    emitter.writer.write("; let ");
    emitter.writer.write(&length);
    emitter.writer.write(" = ");
    emitter.writer.write(&source);
    emitter.writer.write(if text.is_some() {
        ".chars().count() as i64; let "
    } else {
        ".len() as i64; let "
    });
    emitter.writer.write(&start);
    emitter.writer.write(" = ");
    emitter.expr_unwrapped(&args[0].expr)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&end);
    emitter.writer.write(" = ");
    emitter.expr_unwrapped(&args[1].expr)?;
    emitter.writer.write("; if 0 <= ");
    emitter.writer.write(&start);
    emitter.writer.write(" && ");
    emitter.writer.write(&start);
    emitter.writer.write(" <= ");
    emitter.writer.write(&end);
    emitter.writer.write(" && ");
    emitter.writer.write(&end);
    emitter.writer.write(" <= ");
    emitter.writer.write(&length);
    emitter.writer.write(" { Ok(");
    emitter.writer.write(&source);
    if text.is_some() {
        emitter.writer.write(".chars().skip(");
        emitter.writer.write(&start);
        emitter.writer.write(" as usize).take((");
        emitter.writer.write(&end);
        emitter.writer.write(" - ");
        emitter.writer.write(&start);
        emitter.writer.write(") as usize).collect::<String>()");
    } else {
        emitter.writer.write("[");
        emitter.writer.write(&start);
        emitter.writer.write(" as usize..");
        emitter.writer.write(&end);
        emitter.writer.write(" as usize].to_vec()");
    }
    emitter
        .writer
        .write(") } else { Err(format!(\"slice_out_of_range {} {} {}\", ");
    emitter.writer.write(&start);
    emitter.writer.write(", ");
    emitter.writer.write(&end);
    emitter.writer.write(", ");
    emitter.writer.write(&length);
    emitter.writer.write(")) } }");
    match outcome {
        TrimOutcome::Handled(label) => {
            super::super::conversion_outcome::write_handled_match_suffix(emitter, label)?;
        }
        TrimOutcome::Propagate => emitter.writer.write("?"),
        TrimOutcome::Trap => {
            emitter
                .writer
                .write(" { Ok(fac_value) => fac_value, Err(fac_err) => ");
            emitter
                .writer
                .write(&crate::runtime_spelling::runtime_helper(&TRAP_FAIL));
            emitter.writer.write("(fac_err) }");
        }
    }
    Ok(true)
}

/// Emit a checked list count window (`take(n)`, `take_last(n)`, `drop(n)`) with
/// the requested count and list length carried as data on failure.
fn generate_checked_list_take(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
    op: MirCollectionOp,
) -> Result<bool, CodegenError> {
    let outcome = trim_outcome(emitter);
    // A propagating carrier keeps its `Err` and takes `?` after the block.
    if !matches!(outcome, TrimOutcome::Propagate) {
        emitter.writer.write("match ");
    }
    let source = emitter.codegen.temp_name('t', receiver.id.0);
    let length = emitter.codegen.temp_name('l', receiver.id.0);
    let count = emitter.codegen.temp_name('n', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&source);
    emitter.writer.write(" = &");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&length);
    emitter.writer.write(" = ");
    emitter.writer.write(&source);
    emitter.writer.write(".len() as i64; let ");
    emitter.writer.write(&count);
    emitter.writer.write(" = ");
    emitter.expr_unwrapped(&args[0].expr)?;
    emitter.writer.write("; if 0 <= ");
    emitter.writer.write(&count);
    emitter.writer.write(" && ");
    emitter.writer.write(&count);
    emitter.writer.write(" <= ");
    emitter.writer.write(&length);
    emitter.writer.write(" { Ok(");
    emitter.writer.write(&source);
    if op == MirCollectionOp::Take {
        emitter.writer.write(".iter().take(");
        emitter.writer.write(&count);
        emitter.writer.write(" as usize)");
    } else if op == MirCollectionOp::TakeLast {
        emitter.writer.write(".iter().skip((");
        emitter.writer.write(&length);
        emitter.writer.write(" - ");
        emitter.writer.write(&count);
        emitter.writer.write(") as usize)");
    } else {
        emitter.writer.write(".iter().skip(");
        emitter.writer.write(&count);
        emitter.writer.write(" as usize)");
    }
    emitter
        .writer
        .write(".cloned().collect::<Vec<_>>()) } else { Err(format!(\"");
    emitter.writer.write(if op == MirCollectionOp::Take {
        "take_out_of_range"
    } else if op == MirCollectionOp::TakeLast {
        "take_last_out_of_range"
    } else {
        "drop_out_of_range"
    });
    emitter.writer.write(" {} {}\", ");
    emitter.writer.write(&count);
    emitter.writer.write(", ");
    emitter.writer.write(&length);
    emitter.writer.write(")) } }");
    match outcome {
        TrimOutcome::Handled(label) => {
            super::super::conversion_outcome::write_handled_match_suffix(emitter, label)?;
        }
        TrimOutcome::Propagate => emitter.writer.write("?"),
        TrimOutcome::Trap => {
            emitter
                .writer
                .write(" { Ok(fac_value) => fac_value, Err(fac_err) => ");
            emitter
                .writer
                .write(&crate::runtime_spelling::runtime_helper(&TRAP_FAIL));
            emitter.writer.write("(fac_err) }");
        }
    }
    Ok(true)
}

/// Failure text of a push past the maximum of a list length range; the same
/// words as `faber::lista_range::PUSH_PAST_MAXIMUM` and the interpreter.
const RANGED_PUSH_MESSAGE: &str = "list length range: push past the maximum";
/// Failure text of a removal below the minimum of a list length range.
const RANGED_REMOVE_MESSAGE: &str = "list length range: removal below the minimum";

/// The `(min, max)` of a list-length-range receiver, `None` for any other
/// receiver.
pub(in crate::expr) fn ranged_receiver(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Option<(u64, Option<u64>)> {
    let (_, payload) = emitter.types.peel_access_marker(receiver.ty?);
    match type_from_id(payload, emitter.types) {
        Type::RangedArray { min, max, .. } => Some((min, max)),
        _ => None,
    }
}

/// Emit the checked sized byte view (`slice<size N>(off)`):
///
/// ```text
/// match { let t = &recv; let l = t.len() as i64; let s = off;
///   if 0 <= s && N <= l - s { Ok(&t[s as usize..(s + N) as usize]) }
///   else { Err(format!("slice_view_out_of_range {} {} {}", s, s.saturating_add(N), l)) } }
/// ```
///
/// The guard admits the window before the range index runs, and the result is
/// a borrow of the receiver's bytes rather than a copied list. `N` comes from
/// the call's checked result type; semantic analysis has already required it to
/// be a literal or forwarded size parameter.
fn generate_checked_byte_view(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let Some(result_ty) = result_ty else {
        return Err(CodegenError {
            message: "byte slice view requires its checked result type".to_owned(),
            args: Vec::new(),
        });
    };
    let (_, payload) = emitter.types.peel_access_marker(result_ty);
    let Type::BoundedBytes { capacity } = type_from_id(payload, emitter.types) else {
        return Err(CodegenError {
            message: "byte slice view requires a sized byte-list result".to_owned(),
            args: Vec::new(),
        });
    };
    let size = crate::figura::format_figura(capacity, emitter.types, emitter.codegen.interner());
    let size_check = matches!(
        emitter.types.get_index(capacity),
        radix_types::IndexExpr::Param(_)
    )
    .then(|| format!("i64::try_from({size}).is_ok() && "));
    let size = if size_check.is_some() {
        format!("i64::try_from({size}).unwrap_or(i64::MAX)")
    } else {
        size
    };
    let outcome = trim_outcome(emitter);
    if !matches!(outcome, TrimOutcome::Propagate) {
        emitter.writer.write("match ");
    }
    let source = emitter.codegen.temp_name('t', receiver.id.0);
    let length = emitter.codegen.temp_name('l', receiver.id.0);
    let start = emitter.codegen.temp_name('s', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&source);
    emitter.writer.write(" = &");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&length);
    emitter.writer.write(" = ");
    emitter.writer.write(&source);
    emitter.writer.write(".len() as i64; let ");
    emitter.writer.write(&start);
    emitter.writer.write(" = ");
    emitter.expr_unwrapped(&args[0].expr)?;
    emitter.writer.write("; if 0 <= ");
    emitter.writer.write(&start);
    emitter.writer.write(" && ");
    if let Some(size_check) = &size_check {
        emitter.writer.write(size_check);
    }
    emitter.writer.write(&size);
    emitter.writer.write(" <= ");
    emitter.writer.write(&length);
    emitter.writer.write(" - ");
    emitter.writer.write(&start);
    emitter.writer.write(" { Ok(&");
    emitter.writer.write(&source);
    emitter.writer.write("[");
    emitter.writer.write(&start);
    emitter.writer.write(" as usize..(");
    emitter.writer.write(&start);
    emitter.writer.write(" + ");
    emitter.writer.write(&size);
    emitter
        .writer
        .write(") as usize]) } else { Err(format!(\"slice_view_out_of_range {} {} {}\", ");
    emitter.writer.write(&start);
    emitter.writer.write(", ");
    emitter.writer.write(&start);
    emitter.writer.write(".saturating_add(");
    emitter.writer.write(&size);
    emitter.writer.write("), ");
    emitter.writer.write(&length);
    emitter.writer.write(")) } }");
    match outcome {
        TrimOutcome::Handled(label) => {
            super::super::conversion_outcome::write_handled_match_suffix(emitter, label)?;
        }
        TrimOutcome::Propagate => emitter.writer.write("?"),
        TrimOutcome::Trap => {
            emitter
                .writer
                .write(" { Ok(fac_value) => fac_value, Err(fac_err) => ");
            emitter
                .writer
                .write(&crate::runtime_spelling::runtime_helper(&TRAP_FAIL));
            emitter.writer.write("(fac_err) }");
        }
    }
    Ok(true)
}

fn generate_list_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
    list_sort_descending: bool,
    list_bisect_upper: bool,
) -> Result<bool, CodegenError> {
    // SCR-09M-c: argmax/argmin are CodegenOnly; their leaf MIR op lives upstream.
    match entry.id() {
        Some(IntrinsicId::Argmax | IntrinsicId::Argmin) if args.is_empty() => {
            return generate_list_arg_extremum(
                emitter,
                receiver,
                elem_ty,
                entry.id() == Some(IntrinsicId::Argmax),
            );
        }
        Some(IntrinsicId::Argsort) if args.is_empty() => {
            super::sort_policy::generate_list_argsort(
                emitter,
                receiver,
                elem_ty,
                list_sort_descending,
            )?;
            return Ok(true);
        }
        Some(IntrinsicId::TopK) if args.len() == 1 => {
            super::sort_policy::generate_list_topk(
                emitter,
                receiver,
                elem_ty,
                &args[0].expr,
                list_sort_descending,
            )?;
            return Ok(true);
        }
        _ => {}
    }
    let bounded = receiver.ty.is_some_and(|ty| {
        let (_, payload) = emitter.types.peel_access_marker(ty);
        matches!(
            type_from_id(payload, emitter.types),
            Type::BoundedArray { .. } | Type::BoundedBytes { .. }
        )
    });
    // The bounded list carrier reports its overflow as the runner's own
    // `&'static str` wording (`faber::lista_bounded::push`); the bounded cord
    // carrier keeps its structured overflow error.
    let bounded_list = receiver.ty.is_some_and(|ty| {
        let (_, payload) = emitter.types.peel_access_marker(ty);
        matches!(
            type_from_id(payload, emitter.types),
            Type::BoundedArray { .. }
        )
    });
    if entry.id() == Some(IntrinsicId::Bisect) {
        return generate_list_bisect(emitter, receiver, &args[0].expr, elem_ty, list_bisect_upper);
    }
    if is_at_read(entry, args) {
        return generate_at_read(emitter, receiver, &args[0].expr, AtRead::List);
    }
    if matches!(entry.mir_kind, IntrinsicMirKind::ByteSliceView) {
        return generate_checked_byte_view(emitter, receiver, args, result_ty);
    }
    // need 7797c432: a list window reports an out-of-range bound on `⇥`
    // instead of panicking out of the Rust range index.
    if is_checked_list_slice(entry, args) {
        return generate_checked_list_slice(emitter, receiver, args, None);
    }
    if is_checked_list_take(entry, args) {
        let IntrinsicMirKind::Collection(op) = entry.mir_kind else {
            return Ok(false);
        };
        generate_checked_list_take(emitter, receiver, args, op)?;
        return Ok(true);
    }
    match entry.mir_kind {
        IntrinsicMirKind::ListInsert | IntrinsicMirKind::ListSwap => {
            return list_mutation::generate(emitter, receiver, entry, elem_ty, args);
        }
        IntrinsicMirKind::Collection(op) => match op {
            MirCollectionOp::Append => {
                let ranged = ranged_receiver(emitter, receiver);
                if let Some((_, Some(max))) = ranged {
                    // need 2fc3aac7: a push past the maximum of a length range
                    // reports on `⇥`, like a bounded append; the list keeps
                    // its length.
                    let mark = super::super::conversion_outcome::begin_handled_conversion_match(
                        emitter, None,
                    );
                    emitter.writer.write("faber::lista_range::push(&mut ");
                    emitter.generate_narrowed_use_mut(receiver)?;
                    emitter.writer.write(", ");
                    write_list_append_element(emitter, &args[0].expr, elem_ty)?;
                    emitter.writer.write(&format!(", {max})"));
                    write_tensor_result_outcome(emitter, mark, RANGED_PUSH_MESSAGE)?;
                } else if bounded {
                    // D6: bounded append is a recoverable Result, not
                    // Vec::push. The bounded list helper reports the runner's
                    // own wording as a `&'static str`, so the uncaught trap
                    // names the failure without a Debug dump of the carrier
                    // error; the bounded cord keeps its structured overflow.
                    let mark = super::super::conversion_outcome::begin_handled_conversion_match(
                        emitter, None,
                    );
                    if bounded_list {
                        emitter.generate_narrowed_use_mut(receiver)?;
                        emitter.writer.write(".push(");
                        write_list_append_element(emitter, &args[0].expr, elem_ty)?;
                        emitter.writer.write(")");
                        write_tensor_result_outcome(
                            emitter,
                            mark,
                            "bounded collection push at capacity",
                        )?;
                    } else {
                        emitter.generate_narrowed_use_mut(receiver)?;
                        emitter.writer.write(".appende(");
                        write_list_append_element(emitter, &args[0].expr, elem_ty)?;
                        emitter.writer.write(")");
                        super::super::conversion_outcome::write_result_conversion_outcome_at(
                            emitter,
                            mark,
                            None,
                            "bounded collection push at capacity",
                            ResultAbort::Ok,
                        )?;
                    }
                } else {
                    emitter.generate_narrowed_use_mut(receiver)?;
                    emitter.writer.write(".push(");
                    write_list_append_element(emitter, &args[0].expr, elem_ty)?;
                    emitter.writer.write(")");
                }
            }
            MirCollectionOp::Length => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".len() as i64");
            }
            MirCollectionOp::IsEmpty => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".is_empty()");
            }
            MirCollectionOp::Contains => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".contains(&");
                write_collection_element_as_type(emitter, &args[0].expr, elem_ty)?;
                emitter.writer.write(")");
            }
            MirCollectionOp::Index => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".get(");
                emitter.expr_unwrapped(&args[0].expr)?;
                emitter.writer.write(" as usize).cloned()");
                // need cb2b9c47: an optional element read is `T ∪ none`, not
                // `Option<Option<T>>`; a present none and an absent index are
                // both none, as the runner prints them.
                if matches!(type_from_id(elem_ty, emitter.types), Type::Option(_)) {
                    emitter.writer.write(".flatten()");
                }
            }
            MirCollectionOp::First if ranged_receiver(emitter, receiver).is_some() => {
                // need 2fc3aac7: a range of at least one element is never
                // empty, so the read is the element, not `T ∪ none`.
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".first().cloned().unwrap()");
            }
            MirCollectionOp::Last if ranged_receiver(emitter, receiver).is_some() => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".last().cloned().unwrap()");
            }
            MirCollectionOp::First => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".first().cloned()");
                // need 6685bd0f: same flattening as the Index read above.
                if matches!(type_from_id(elem_ty, emitter.types), Type::Option(_)) {
                    emitter.writer.write(".flatten()");
                }
            }
            MirCollectionOp::Last => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".last().cloned()");
                // need 6685bd0f: same flattening as the Index read above.
                if matches!(type_from_id(elem_ty, emitter.types), Type::Option(_)) {
                    emitter.writer.write(".flatten()");
                }
            }
            MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast
                if ranged_receiver(emitter, receiver).is_some() =>
            {
                // need 2fc3aac7: a removal below the minimum reports on `⇥`.
                let (min, _) = ranged_receiver(emitter, receiver).unwrap_or((0, None));
                let helper = if matches!(op, MirCollectionOp::RemoveFirst) {
                    "remove_first"
                } else {
                    "remove_last"
                };
                let mark =
                    super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
                emitter
                    .writer
                    .write(&format!("faber::lista_range::{helper}(&mut "));
                emitter.generate_narrowed_use_mut(receiver)?;
                emitter.writer.write(&format!(", {min})"));
                write_tensor_result_outcome(emitter, mark, RANGED_REMOVE_MESSAGE)?;
            }
            MirCollectionOp::RemoveFirst if bounded => {
                emitter.generate_narrowed_use_mut(receiver)?;
                emitter.writer.write(".remove_first()");
            }
            MirCollectionOp::RemoveLast if bounded => {
                emitter.generate_narrowed_use_mut(receiver)?;
                emitter.writer.write(".remove_last()");
            }
            MirCollectionOp::RemoveFirst => {
                emitter.writer.write("if ");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".is_empty() { None } else { Some(");
                emitter.generate_narrowed_use_mut(receiver)?;
                emitter.writer.write(".remove(0)) }");
            }
            MirCollectionOp::RemoveLast => {
                emitter.generate_narrowed_use_mut(receiver)?;
                emitter.writer.write(".pop()");
            }
            MirCollectionOp::AppendImmutable => {
                let temp = emitter.codegen.temp_name('t', receiver.id.0);
                emitter.writer.write("{ let mut ");
                emitter.writer.write(&temp);
                emitter.writer.write(" = ");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".clone(); ");
                emitter.writer.write(&temp);
                emitter.writer.write(".push(");
                write_list_append_element(emitter, &args[0].expr, elem_ty)?;
                emitter.writer.write("); ");
                emitter.writer.write(&temp);
                emitter.writer.write(" }");
            }
            MirCollectionOp::Reverse => {
                let temp = emitter.codegen.temp_name('t', receiver.id.0);
                emitter.writer.write("{ let mut ");
                emitter.writer.write(&temp);
                emitter.writer.write(" = ");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".clone(); ");
                emitter.writer.write(&temp);
                emitter.writer.write(".reverse(); ");
                emitter.writer.write(&temp);
                emitter.writer.write(" }");
            }
            MirCollectionOp::ReverseInPlace => {
                emitter.generate_narrowed_use_mut(receiver)?;
                emitter.writer.write(if bounded {
                    ".as_mut_slice().reverse()"
                } else {
                    ".reverse()"
                });
            }
            MirCollectionOp::Sort => {
                let temp = emitter.codegen.temp_name('t', receiver.id.0);
                emitter.writer.write("{ let mut ");
                emitter.writer.write(&temp);
                emitter.writer.write(" = ");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".clone(); ");
                emitter.writer.write(&temp);
                if is_float_type(&type_from_id(elem_ty, emitter.types)) {
                    emitter.writer.write(if list_sort_descending {
                        super::sort_policy::FLOAT_TOTAL_ORDER_SORT_DESC
                    } else {
                        super::sort_policy::FLOAT_TOTAL_ORDER_SORT
                    });
                    emitter.writer.write("; ");
                } else if list_sort_descending {
                    emitter.writer.write(super::sort_policy::ORD_SORT_DESC);
                    emitter.writer.write("; ");
                } else {
                    emitter.writer.write(".sort(); ");
                }
                emitter.writer.write(&temp);
                emitter.writer.write(" }");
            }
            MirCollectionOp::Slice => {
                let source = emitter.codegen.temp_name('t', receiver.id.0);
                let start = emitter.codegen.temp_name('s', receiver.id.0);
                let end = emitter.codegen.temp_name('e', receiver.id.0);
                emitter.writer.write("{ let ");
                emitter.writer.write(&source);
                emitter.writer.write(" = ");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".clone(); let ");
                emitter.writer.write(&start);
                emitter.writer.write(" = ");
                emitter.expr_unwrapped(&args[0].expr)?;
                emitter.writer.write(" as usize; let ");
                emitter.writer.write(&end);
                emitter.writer.write(" = ");
                emitter.expr_unwrapped(&args[1].expr)?;
                emitter.writer.write(" as usize; ");
                emitter.writer.write(&source);
                emitter.writer.write("[");
                emitter.writer.write(&start);
                emitter.writer.write("..");
                emitter.writer.write(&end);
                emitter.writer.write("].to_vec() }");
            }
            MirCollectionOp::Take => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".iter().take(");
                emitter.expr_unwrapped(&args[0].expr)?;
                emitter
                    .writer
                    .write(" as usize).cloned().collect::<Vec<_>>()");
            }
            MirCollectionOp::TakeLast => {
                let source = emitter.codegen.temp_name('t', receiver.id.0);
                let count = emitter.codegen.temp_name('c', receiver.id.0);
                emitter.writer.write("{ let ");
                emitter.writer.write(&source);
                emitter.writer.write(" = ");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".clone(); let ");
                emitter.writer.write(&count);
                emitter.writer.write(" = ");
                emitter.expr_unwrapped(&args[0].expr)?;
                emitter.writer.write(" as usize; ");
                emitter.writer.write(&source);
                emitter.writer.write(".iter().skip(");
                emitter.writer.write(&source);
                emitter.writer.write(".len().saturating_sub(");
                emitter.writer.write(&count);
                emitter.writer.write(")).cloned().collect::<Vec<_>>() }");
            }
            MirCollectionOp::DropFirst => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".iter().skip(");
                emitter.expr_unwrapped(&args[0].expr)?;
                emitter
                    .writer
                    .write(" as usize).cloned().collect::<Vec<_>>()");
            }
            MirCollectionOp::Sum => match type_from_id(elem_ty, emitter.types) {
                Type::Primitive(Primitive::Int) => {
                    write_exact_integer_sum(emitter, receiver, "i64")?;
                }
                Type::Primitive(Primitive::Float) => {
                    emitter.generate_narrowed_use(receiver)?;
                    // A fold from `+0.0`: `Iterator::sum` on floats starts at
                    // `-0.0`, so an empty list would sum to `-0.0`.
                    emitter
                        .writer
                        .write(".iter().copied().fold(0.0_f64, |acc, x| acc + x)");
                }
                Type::SizedNumeric(Primitive::Int, width) if width.integer_range().is_some() => {
                    let signed = width.integer_range().is_some_and(|(lo, _)| lo < 0);
                    write_exact_integer_sum(emitter, receiver, if signed { "i64" } else { "u64" })?;
                }
                Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
                    super::super::big_integer_int::write_list_sum(emitter, receiver)?;
                }
                Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
                    let rust_ty =
                        crate::types::type_to_rust(emitter.codegen, elem_ty, emitter.types);
                    emitter.generate_narrowed_use(receiver)?;
                    if matches!(
                        type_from_id(elem_ty, emitter.types),
                        Type::SizedNumeric(Primitive::Float, _)
                    ) {
                        // A fold from `+0.0`, as the bare float sum above.
                        emitter.writer.write(&format!(
                            ".iter().copied().fold(0.0_{rust_ty}, |acc, x| acc + x)"
                        ));
                        return Ok(true);
                    }
                    emitter.writer.write(".iter().copied().sum::<");
                    emitter.writer.write(&rust_ty);
                    emitter.writer.write(">()");
                }
                // A word sums exactly like its width; the store applies the
                // word's policy (the checker types the sum at the 64-bit cap).
                Type::ModularWord(width)
                | Type::SaturatingWord(width)
                | Type::RangedInt { width, .. } => {
                    let signed = width.integer_range().is_some_and(|(lo, _)| lo < 0);
                    write_exact_integer_sum(emitter, receiver, if signed { "i64" } else { "u64" })?;
                }
                _ => return Ok(false),
            },
            // SCR-09M-c: elementwise clamp twins — `maximus(k)` lifts every
            // element to at least `k`, `minimus(k)` caps it at `k`.
            MirCollectionOp::Maximum | MirCollectionOp::Minimum => {
                let rust_method = match op {
                    MirCollectionOp::Maximum => "max",
                    _ => "min",
                };
                let source = emitter.codegen.temp_name('t', receiver.id.0);
                let bound = format!("{source}_clamp_bound");
                emitter.writer.write("{ let ");
                emitter.writer.write(&source);
                emitter.writer.write(" = ");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".clone(); let ");
                emitter.writer.write(&bound);
                write_float_binding_type(emitter, elem_ty);
                emitter.writer.write(" = ");
                emitter.expr_as_type(&args[0].expr, elem_ty)?;
                emitter.writer.write("; ");
                emitter.writer.write(&source);
                if is_float_type(&type_from_id(elem_ty, emitter.types)) {
                    emitter.writer.write(".iter().map(|x| { let x = *x; ");
                    emitter.writer.write(&ieee_extremum_body(
                        matches!(op, MirCollectionOp::Maximum),
                        "x",
                        &bound,
                    ));
                    emitter.writer.write(" }).collect::<Vec<_>>() }");
                } else {
                    emitter.writer.write(".iter().map(|x| (*x).");
                    emitter.writer.write(rust_method);
                    emitter.writer.write("(");
                    emitter.writer.write(&bound);
                    emitter.writer.write(")).collect::<Vec<_>>() }");
                }
            }
            _ => return Ok(false),
        },
        IntrinsicMirKind::ListExtend => {
            // WHY: the source is copied out first, so `xs.extend(xs)` holds no
            // borrow of the receiver while it grows and a source binding is not
            // moved. A bounded byte buffer reads its initialized prefix with
            // `as_bytes`; every other list carrier iterates directly. The
            // elements are cloned in list order, one per source element.
            let Some(source_ty) = args[0].expr.ty else {
                return Ok(false);
            };
            let source = emitter.codegen.temp_name('x', receiver.id.0);
            emitter.writer.write("{ let ");
            emitter.writer.write(&source);
            emitter.writer.write(": Vec<_> = ");
            emitter.generate_narrowed_use(&args[0].expr)?;
            if matches!(
                type_from_id(source_ty, emitter.types),
                Type::BoundedBytes { .. }
            ) {
                emitter.writer.write(".as_bytes()");
            }
            emitter.writer.write(".iter().cloned().collect(); ");
            emitter.generate_narrowed_use_mut(receiver)?;
            emitter.writer.write(".extend(");
            emitter.writer.write(&source);
            emitter.writer.write(") }");
        }
        IntrinsicMirKind::HigherOrderFilter => {
            write_higher_order_filtrata(emitter, receiver, args, "Vec<_>")?;
        }
        IntrinsicMirKind::HigherOrderFind => {
            // WHY: same shape as `any` (owned element, left to right, stops at
            // the first match); `Iterator::find` hands the predicate a
            // reference, so the closure clones back to the owned element the
            // `Predicate` contract takes. The result is the `Option<T>` the
            // `T ∪ nihil` return kind names.
            let predicate = emitter.codegen.temp_name('f', receiver.id.0);
            emitter.writer.write("{ let mut ");
            emitter.writer.write(&predicate);
            emitter.writer.write(" = ");
            emitter.callback_expr(&args[0].expr)?;
            emitter.writer.write("; ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".iter().cloned().find(|");
            emitter
                .writer
                .write(radix_codegen_shared::hygiene::CLOSURE_ITEM);
            emitter.writer.write("| ");
            emitter.writer.write(&predicate);
            emitter.writer.write("(");
            emitter
                .writer
                .write(radix_codegen_shared::hygiene::CLOSURE_ITEM);
            emitter.writer.write(".clone()))");
            let mut item_ty = elem_ty;
            while let Type::Alias(_, inner) = type_from_id(item_ty, emitter.types) {
                item_ty = inner;
            }
            // `find` over an optional element has the same flattened result
            // shape as an optional index read: found-none and no-match are
            // both `None`, never `Some(None)`.
            if matches!(type_from_id(item_ty, emitter.types), Type::Option(_)) {
                emitter.writer.write(".flatten()");
            }
            emitter.writer.write(" }");
        }
        IntrinsicMirKind::HigherOrderPosition => {
            // The index twin of `find`: the predicate still receives an owned
            // cloned element, and the first true position is the result. The
            // optional carrier is `Option<i64>` because the semantic result is
            // `int ∪ none`, not the element type.
            let receiver_temp = emitter.codegen.temp_name('x', receiver.id.0);
            let predicate = emitter.codegen.temp_name('f', receiver.id.0);
            emitter.writer.write("{ let ");
            emitter.writer.write(&receiver_temp);
            emitter.writer.write(" = &(");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("); let mut ");
            emitter.writer.write(&predicate);
            emitter.writer.write(" = ");
            emitter.callback_expr(&args[0].expr)?;
            emitter.writer.write("; ");
            emitter.writer.write(&receiver_temp);
            emitter.writer.write(".iter().cloned().position(|");
            emitter
                .writer
                .write(radix_codegen_shared::hygiene::CLOSURE_ITEM);
            emitter.writer.write("| ");
            emitter.writer.write(&predicate);
            emitter.writer.write("(");
            emitter
                .writer
                .write(radix_codegen_shared::hygiene::CLOSURE_ITEM);
            emitter.writer.write(")).map(|position| position as i64) }");
        }
        IntrinsicMirKind::HigherOrderAll | IntrinsicMirKind::HigherOrderAny => {
            // WHY: `.iter().cloned()` gives the predicate an owned element,
            // matching the `Predicate` parameter contract without borrowing
            // the receiver. Iterator::all/any preserve left-to-right order
            // and short-circuit on the decisive predicate result; their empty
            // laws are true/false respectively.
            let predicate = emitter.codegen.temp_name('f', receiver.id.0);
            // The outer arm admits only the two predicate folds, so the
            // selection is total without a panic arm.
            let method = if matches!(entry.mir_kind, IntrinsicMirKind::HigherOrderAll) {
                "all"
            } else {
                "any"
            };
            emitter.writer.write("{ let mut ");
            emitter.writer.write(&predicate);
            emitter.writer.write(" = ");
            emitter.callback_expr(&args[0].expr)?;
            emitter.writer.write("; ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".iter().cloned().");
            emitter.writer.write(method);
            emitter.writer.write("(|");
            emitter
                .writer
                .write(radix_codegen_shared::hygiene::CLOSURE_ITEM);
            emitter.writer.write("| ");
            emitter.writer.write(&predicate);
            emitter.writer.write("(");
            emitter
                .writer
                .write(radix_codegen_shared::hygiene::CLOSURE_ITEM);
            emitter.writer.write(")) }");
        }
        IntrinsicMirKind::HigherOrderMap => {
            write_higher_order_map(emitter, receiver, args, "Vec<_>", result_ty)?;
        }
        IntrinsicMirKind::Atomic(_)
        | IntrinsicMirKind::CharClassification(_)
        | IntrinsicMirKind::FloatClassification(_)
        | IntrinsicMirKind::WordBit(_)
        | IntrinsicMirKind::TextBytesView => return Ok(false),
        IntrinsicMirKind::CodegenOnly if entry.id() == Some(IntrinsicId::Sort) => {
            emitter.generate_narrowed_use_mut(receiver)?;
            if is_float_type(&type_from_id(elem_ty, emitter.types)) {
                emitter.writer.write(if list_sort_descending {
                    super::sort_policy::FLOAT_TOTAL_ORDER_SORT_DESC
                } else {
                    super::sort_policy::FLOAT_TOTAL_ORDER_SORT
                });
            } else if list_sort_descending {
                emitter.writer.write(super::sort_policy::ORD_SORT_DESC);
            } else {
                emitter.writer.write(".sort()");
            }
        }
        IntrinsicMirKind::HigherOrderReduce => {
            // WHY: .iter().cloned() ensures Iterator<Item = T> so the reducer
            // receives T (ParamMode::Owned). For Copy types the clone is a
            // no-op; for non-Copy types it is one allocation per element.
            let reducer = emitter.codegen.temp_name('h', receiver.id.0);
            emitter.writer.write("{ let mut ");
            emitter.writer.write(&reducer);
            emitter.writer.write(" = ");
            emitter.callback_expr(&args[0].expr)?;
            emitter.writer.write("; ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".iter().cloned().fold(");
            // U8 cause H: the identity fills the fold accumulator slot, so a
            // borrowed `textus` identity promotes to the owned `String` the
            // reducer takes. Non-text identities emit unchanged.
            match args[1].expr.ty {
                Some(identity_ty) => emitter.expr_as_type(&args[1].expr, identity_ty)?,
                None => emitter.expr(&args[1].expr)?,
            }
            emitter.writer.write(&format!(
                ", |{}, {}| ",
                radix_codegen_shared::hygiene::CLOSURE_ACC,
                radix_codegen_shared::hygiene::CLOSURE_ITEM
            ));
            emitter.writer.write(&reducer);
            emitter.writer.write(&format!(
                "({}, {})) }}",
                radix_codegen_shared::hygiene::CLOSURE_ACC,
                radix_codegen_shared::hygiene::CLOSURE_ITEM
            ));
        }
        IntrinsicMirKind::HigherOrderScan => {
            // WHY: a scan emits one prefix result per source element. Keep the
            // fold serial and carry the accumulator in a mutable map closure;
            // cloning the result preserves the owned accumulator for the next
            // prefix while producing an owned Vec element.
            let reducer = emitter.codegen.temp_name('h', receiver.id.0);
            let accumulator = format!("{reducer}_acc");
            emitter.writer.write("{ let mut ");
            emitter.writer.write(&reducer);
            emitter.writer.write(" = ");
            emitter.callback_expr(&args[0].expr)?;
            emitter.writer.write("; let mut ");
            emitter.writer.write(&accumulator);
            emitter.writer.write(" = ");
            // U8 cause H: the scan identity seeds the same fold accumulator
            // slot; promote a borrowed `textus` identity to owned `String`.
            match args[1].expr.ty {
                Some(identity_ty) => emitter.expr_as_type(&args[1].expr, identity_ty)?,
                None => emitter.expr(&args[1].expr)?,
            }
            emitter.writer.write("; ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".iter().cloned().map(|");
            emitter
                .writer
                .write(radix_codegen_shared::hygiene::CLOSURE_ITEM);
            emitter.writer.write("| { ");
            emitter.writer.write(&accumulator);
            emitter.writer.write(" = ");
            emitter.writer.write(&reducer);
            emitter.writer.write("(");
            emitter.writer.write(&accumulator);
            emitter.writer.write(", ");
            emitter
                .writer
                .write(radix_codegen_shared::hygiene::CLOSURE_ITEM);
            emitter.writer.write("); ");
            emitter.writer.write(&accumulator);
            emitter.writer.write(".clone() }).collect::<Vec<_>>() }");
        }
        IntrinsicMirKind::HigherOrderSortBy => {
            let float_key = args[0]
                .expr
                .ty
                .and_then(|ty| match type_from_id(ty, emitter.types) {
                    Type::Func(sig) => Some(is_float_type(&type_from_id(sig.ret, emitter.types))),
                    _ => None,
                })
                .unwrap_or(false);
            super::sort_policy::generate_list_sort_by_key(
                emitter,
                receiver,
                entry,
                &args[0].expr,
                list_sort_descending,
                float_key,
            )?;
        }
        IntrinsicMirKind::TensorEdgePolicy => {
            return Err(CodegenError {
                message: "tensor edge resolution policy dispatch requires its dedicated emitter"
                    .to_owned(),
                args: Vec::new(),
            });
        }
        // Lane-lifted vector/matrix math is MIR-expansion only: this emitter
        // has no per-lane form for it, and falling through would emit an
        // unqualified method call the target cannot compile.
        IntrinsicMirKind::RegisterMath(_) => {
            return Err(CodegenError {
                message: "lane-lifted vector/matrix math requires the MIR expansion path"
                    .to_owned(),
                args: Vec::new(),
            });
        }
        IntrinsicMirKind::Complex(_) => {
            return Err(CodegenError {
                message: "complex operations are not supported on the Rust target yet".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "complex_type_target_unsupported_not_yet",
                )],
            });
        }
        IntrinsicMirKind::ByteSliceView => {
            return Err(CodegenError {
                message: "byte slice views are not supported on the Rust target yet".to_owned(),
                args: Vec::new(),
            });
        }
        IntrinsicMirKind::TensorSliceView => {
            return Err(CodegenError {
                message: "tensor slice views unsupported on Rust".to_owned(),
                args: Vec::new(),
            });
        }
        IntrinsicMirKind::CodegenOnly => return Ok(false),
    }
    Ok(true)
}

/// Emit a list append element, cloning a loop-carried owned `textus` path.
///
/// ER-11 / F12: `novum.push(cohaesum)` inside a `while` is rustc E0382 — the
/// binding is moved on the first iteration. Clone only the traced owned-String
/// path shape; literals and Copy elements stay uncloned.
pub(super) fn write_list_append_element(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
    elem_ty: TypeId,
) -> Result<(), CodegenError> {
    write_collection_element_as_type(emitter, value, elem_ty)?;
    if super::super::owned_text_move_needs_clone(emitter, value) {
        emitter.writer.write(".clone()");
    }
    Ok(())
}

/// Emit a value stored into a collection whose element (or map value) type is
/// `T ∪ none` (need f4d9d5de). Rust storage is `Option<T>`: a plain `T` is
/// wrapped in `Some(...)`, while an argument that already yields an option
/// (`null`, an optional binding) passes through. Other element types follow
/// the ordinary typed-argument path.
pub(super) fn write_collection_element_as_type(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
    elem_ty: TypeId,
) -> Result<(), CodegenError> {
    if crate::type_shape::type_id_is_option(elem_ty, emitter.types) {
        let inner = crate::type_shape::option_inner_or_self(elem_ty, emitter.types);
        emitter.expr_as_optional_target(value, inner)
    } else {
        emitter.expr_as_type(value, elem_ty)
    }
}

/// Emit a tabula insert key or value, cloning an owned non-Copy Path.
///
/// G3 tokenizer `build_tables`: `per_id.insert(id, token)` then
/// `vocabulum.insert(token, id)` is rustc E0382 — the first insert moves the
/// String. Literals and Copy bindings stay uncloned.
fn write_tabula_insert_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
    ty: TypeId,
) -> Result<(), CodegenError> {
    write_collection_element_as_type(emitter, value, ty)?;
    if tabula_insert_clones_owned_path(emitter, value) {
        emitter.writer.write(".clone()");
    }
    Ok(())
}

pub(in crate::expr) fn tabula_insert_clones_owned_path(
    emitter: &ExprEmitter<'_, '_>,
    value: &HirExpression,
) -> bool {
    let HirExpressionKind::Path(def_id) = &value.kind else {
        return false;
    };
    emitter
        .codegen
        .binding_type(*def_id)
        .or(value.ty)
        .is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::Array(_)
                    | Type::Map(_, _)
                    | Type::Record(_)
                    | Type::Struct(_)
                    | Type::Enum(_)
                    | Type::Set(_)
                    | Type::Option(_)
                    | Type::Tuple(_)
                    | Type::Primitive(Primitive::String | Primitive::Bytes)
                    | Type::SizedNumeric(_, radix_types::NumericWidth::Inf)
            )
        })
}

fn generate_ascii_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    bounded: bool,
) -> Result<bool, CodegenError> {
    let Some(op) = intrinsics::mir_collection_op(entry) else {
        return Ok(false);
    };
    match op {
        MirCollectionOp::Length if bounded => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".len() as i64");
            Ok(true)
        }
        MirCollectionOp::IsEmpty if bounded => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".vacua()");
            Ok(true)
        }
        // Snapshot the characters, then use the common cursor carrier.
        MirCollectionOp::CordCursor => {
            emitter.writer.write("faber::Gen::from_iterator((");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(
                ").as_bytes().iter().copied().map(char::from).collect::<Vec<char>>().into_iter())",
            );
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn generate_text_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    args: &[HirCallArg],
    carrier: TextCarrier,
) -> Result<bool, CodegenError> {
    let bounded = carrier != TextCarrier::Unbounded;
    if is_at_read(entry, args) {
        return generate_at_read(emitter, receiver, &args[0].expr, AtRead::Text(carrier));
    }
    if is_checked_list_slice(entry, args) {
        return generate_checked_list_slice(emitter, receiver, args, Some(bounded));
    }
    if matches!(entry.mir_kind, IntrinsicMirKind::TextBytesView) {
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write(".as_bytes()");
        return Ok(true);
    }
    let Some(op) = intrinsics::mir_collection_op(entry) else {
        return Ok(false);
    };
    match op {
        MirCollectionOp::Find => super::text_find::write(emitter, receiver, args, bounded)?,
        // WHY: text indexes Unicode scalars, not UTF-8 bytes (DEFER-047).
        MirCollectionOp::Length if bounded => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".len() as i64");
        }
        MirCollectionOp::Length => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".chars().count() as i64");
        }
        MirCollectionOp::IsEmpty if bounded => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".vacua()");
        }
        MirCollectionOp::IsEmpty => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".is_empty()");
        }
        MirCollectionOp::Index => {
            emitter.generate_narrowed_use(receiver)?;
            write_text_char_get(emitter, &args[0].expr, carrier)?;
        }
        MirCollectionOp::Contains => {
            write_text_str_method(emitter, receiver, &args[0].expr, "contains", bounded)?;
        }
        MirCollectionOp::StartsWith => {
            write_text_str_method(emitter, receiver, &args[0].expr, "starts_with", bounded)?;
        }
        MirCollectionOp::EndsWith => {
            write_text_str_method(emitter, receiver, &args[0].expr, "ends_with", bounded)?;
        }
        MirCollectionOp::Uppercase => {
            write_text_receiver(emitter, receiver, bounded)?;
            emitter.writer.write(".to_uppercase()");
        }
        MirCollectionOp::Lowercase => {
            write_text_receiver(emitter, receiver, bounded)?;
            emitter.writer.write(".to_lowercase()");
        }
        MirCollectionOp::Trim => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".trim().to_string()");
        }
        MirCollectionOp::Slice => {
            let source = emitter.codegen.temp_name('t', receiver.id.0);
            let length = emitter.codegen.temp_name('l', receiver.id.0);
            let start = emitter.codegen.temp_name('s', receiver.id.0);
            let end = emitter.codegen.temp_name('e', receiver.id.0);
            emitter.writer.write("{ let ");
            emitter.writer.write(&source);
            emitter.writer.write(" = ");
            if bounded {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".to_textus()");
            } else {
                emitter.writer.write("&");
                emitter.generate_narrowed_use(receiver)?;
            }
            emitter.writer.write("; let ");
            emitter.writer.write(&length);
            emitter.writer.write(" = ");
            emitter.writer.write(&source);
            emitter.writer.write(".chars().count() as i64; let ");
            emitter.writer.write(&start);
            emitter.writer.write(" = ");
            emitter.expr_unwrapped(&args[0].expr)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&end);
            emitter.writer.write(" = ");
            emitter.expr_unwrapped(&args[1].expr)?;
            emitter.writer.write("; if 0 <= ");
            emitter.writer.write(&start);
            emitter.writer.write(" && ");
            emitter.writer.write(&start);
            emitter.writer.write(" <= ");
            emitter.writer.write(&end);
            emitter.writer.write(" && ");
            emitter.writer.write(&end);
            emitter.writer.write(" <= ");
            emitter.writer.write(&length);
            emitter.writer.write(" { ");
            emitter.writer.write(&source);
            emitter.writer.write(".chars().skip(");
            emitter.writer.write(&start);
            emitter.writer.write(" as usize).take((");
            emitter.writer.write(&end);
            emitter.writer.write(" - ");
            emitter.writer.write(&start);
            emitter
                .writer
                .write(") as usize).collect::<String>() } else { ");
            emitter
                .writer
                .write(&crate::runtime_spelling::runtime_helper(&TRAP_FAIL));
            emitter
                .writer
                .write("(format!(\"text range {}‥{} outside 0‥{}\", ");
            emitter.writer.write(&start);
            emitter.writer.write(", ");
            emitter.writer.write(&end);
            emitter.writer.write(", ");
            emitter.writer.write(&length);
            emitter.writer.write(")) } }");
        }
        MirCollectionOp::Split => {
            let separator = emitter.codegen.temp_name('j', receiver.id.0);
            let text_ty = emitter.types.primitive(Primitive::String);
            emitter.writer.write("{ let ");
            emitter.writer.write(&separator);
            emitter.writer.write(": String = ");
            write_text_argument_as_string(emitter, &args[0].expr, text_ty)?;
            emitter.writer.write("; ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".split(");
            emitter.writer.write(&separator);
            emitter.writer.write(&format!(
                ".as_str()).map(|{}| {}.to_string()).collect::<Vec<_>>() }}",
                radix_codegen_shared::hygiene::CLOSURE_SPLIT,
                radix_codegen_shared::hygiene::CLOSURE_SPLIT
            ));
        }
        MirCollectionOp::Replace => {
            let old = emitter.codegen.temp_name('o', receiver.id.0);
            let new = emitter.codegen.temp_name('p', receiver.id.0);
            let text_ty = emitter.types.primitive(Primitive::String);
            emitter.writer.write("{ let ");
            emitter.writer.write(&old);
            emitter.writer.write(": String = ");
            write_text_argument_as_string(emitter, &args[0].expr, text_ty)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&new);
            emitter.writer.write(": String = ");
            write_text_argument_as_string(emitter, &args[1].expr, text_ty)?;
            emitter.writer.write("; ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".replace(");
            emitter.writer.write(&old);
            emitter.writer.write(".as_str(), ");
            emitter.writer.write(&new);
            emitter.writer.write(".as_str()) }");
        }
        // Snapshot every Unicode scalar in one UTF-8 pass.
        MirCollectionOp::CordCursor => {
            emitter.writer.write("faber::Gen::from_iterator((");
            emitter.generate_narrowed_use(receiver)?;
            if bounded {
                emitter.writer.write(".to_textus()");
            }
            emitter
                .writer
                .write(").chars().collect::<Vec<char>>().into_iter())");
        }
        // RD-6: `textus.munita()` is a pattern text matching the receiver
        // literally; the escaper is the `regex` runtime row.
        MirCollectionOp::TextEscape => {
            emitter
                .writer
                .write(&super::super::exact_int::helper(&REGEX_ESCAPE)?);
            emitter.writer.write("(");
            if bounded
                || !matches!(
                    &receiver.kind,
                    HirExpressionKind::Literal(HirLiteral::String(_))
                )
            {
                emitter.writer.write("&");
            }
            emitter.generate_narrowed_use(receiver)?;
            if bounded {
                emitter.writer.write(".to_textus()");
            }
            emitter.writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn write_text_str_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    method: &str,
    bounded: bool,
) -> Result<(), CodegenError> {
    let bound = emitter.codegen.temp_name('a', receiver.id.0);
    let text_ty = emitter.types.primitive(Primitive::String);
    emitter.writer.write("{ let ");
    emitter.writer.write(&bound);
    emitter.writer.write(": String = ");
    write_text_argument_as_string(emitter, arg, text_ty)?;
    emitter.writer.write("; ");
    write_text_receiver(emitter, receiver, bounded)?;
    emitter.writer.write(".");
    emitter.writer.write(method);
    emitter.writer.write("(");
    emitter.writer.write(&bound);
    emitter.writer.write(".as_str()) }");
    Ok(())
}

pub(super) fn write_text_argument_as_string(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    text_ty: TypeId,
) -> Result<(), CodegenError> {
    if !matches!(arg.kind, HirExpressionKind::Path(..))
        && (matches!(arg.kind, HirExpressionKind::Literal(HirLiteral::Ascii(_)))
            || arg.ty.is_some_and(|ty| {
                matches!(
                    type_from_id(ty, emitter.types),
                    Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
                )
            }))
    {
        emitter.expr(arg)?;
        emitter.writer.write(".to_textus()");
        return Ok(());
    }
    if matches!(arg.kind, HirExpressionKind::Path(..)) {
        let widens_ascii = super::super::source_expr_ty(emitter, arg)
            .is_some_and(|ty| emitter.types.ascii_payload_widens_to_textus(ty));
        emitter.generate_narrowed_owned(arg)?;
        emitter.writer.write(".clone()");
        if widens_ascii {
            emitter.writer.write(".to_textus()");
        }
    } else {
        emitter.expr_as_type(arg, text_ty)?;
    }
    Ok(())
}

pub(super) fn write_text_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    bounded: bool,
) -> Result<(), CodegenError> {
    emitter.generate_narrowed_use(receiver)?;
    if bounded {
        emitter.writer.write(".to_textus()");
    }
    Ok(())
}

fn generate_tabula_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    key_ty: TypeId,
    value_ty: TypeId,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    if is_at_read(entry, args) {
        return generate_at_read(emitter, receiver, &args[0].expr, AtRead::Map(key_ty));
    }
    let Some(op) = intrinsics::mir_collection_op(entry) else {
        return Ok(false);
    };
    match op {
        MirCollectionOp::Put => {
            // G3 tokenizer `build_tables`: `per_id.put(id, token)` then
            // `vocabulum.put(token, id)` — HashMap::insert takes ownership.
            // Clone an owned non-Copy Path at each put so the second site is
            // not rustc E0382 (same class as ER-11's String append clone).
            emitter.generate_narrowed_use_mut(receiver)?;
            emitter.writer.write(".insert(");
            write_tabula_insert_arg(emitter, &args[0].expr, key_ty)?;
            emitter.writer.write(", ");
            write_tabula_insert_arg(emitter, &args[1].expr, value_ty)?;
            emitter.writer.write(")");
        }
        MirCollectionOp::Index => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".get(");
            write_map_lookup_key_arg(emitter, &args[0].expr, key_ty)?;
            emitter.writer.write(").cloned()");
            // need cb2b9c47: same flattening as the list read above.
            if matches!(type_from_id(value_ty, emitter.types), Type::Option(_)) {
                emitter.writer.write(".flatten()");
            }
        }
        MirCollectionOp::Contains => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".contains_key(");
            write_map_lookup_key_arg(emitter, &args[0].expr, key_ty)?;
            emitter.writer.write(")");
        }
        MirCollectionOp::Delete => {
            emitter.generate_narrowed_use_mut(receiver)?;
            emitter.writer.write(".remove(");
            write_map_lookup_key_arg(emitter, &args[0].expr, key_ty)?;
            emitter.writer.write(").is_some()");
        }
        MirCollectionOp::Length => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".len() as i64");
        }
        MirCollectionOp::IsEmpty => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".is_empty()");
        }
        MirCollectionOp::Keys => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".keys().cloned().collect::<Vec<_>>()");
        }
        MirCollectionOp::Values => {
            emitter.generate_narrowed_use(receiver)?;
            emitter
                .writer
                .write(".values().cloned().collect::<Vec<_>>()");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Imperativus unary update (`nega`, `complementa`): assign `place = <op>value` with a
/// single read of the operand when the receiver is not a bare path.
fn generate_imperativus_unary_assign(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    unary_op: &str,
) -> Result<(), CodegenError> {
    if matches!(receiver.kind, HirExpressionKind::Path(_)) {
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write(" = ");
        emitter.writer.write(unary_op);
        emitter.generate_narrowed_use(receiver)?;
        return Ok(());
    }

    let tmp = emitter.codegen.temp_name('t', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&tmp);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(" = ");
    emitter.writer.write(unary_op);
    emitter.writer.write(&tmp);
    emitter.writer.write("; }");
    Ok(())
}

/// The decimal scale of a receiver type: its carrier fraction digits and the
/// factor (`d64` = 8 and 10^8). `None` for a non-decimal receiver.
fn decimal_scale(ty: &Type) -> Option<(u32, i128)> {
    match ty {
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => width
            .decimal_scale()
            .zip(radix_codegen_shared::decimal::decimal_scale_factor(*width)),
        _ => None,
    }
}

/// Receiver/catalog parity for `potentia` until `⋆` ships.
/// float receivers use libm `powf` (IEEE 754 pow results); integer
/// receivers use native Rust `.pow` without the floating-point path; a
/// decimal receiver raises the exact carrier `(c^n, 8n)` and lets the store
/// round once (D11.7), since `c` is already a scale-8 carrier.
///
/// Annotate the backend-created base temporary with the receiver's Rust width
pub(in crate::expr) fn scalar_arith_is_handled_or_propagating(
    emitter: &ExprEmitter<'_, '_>,
) -> bool {
    !matches!(trim_outcome(emitter), TrimOutcome::Trap)
}

pub(in crate::expr) fn finish_scalar_arith_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
) -> Result<(), CodegenError> {
    match trim_outcome(emitter) {
        TrimOutcome::Handled(label) => {
            super::super::conversion_outcome::write_handled_match_suffix(emitter, label)?;
        }
        TrimOutcome::Propagate => emitter.writer.write("?"),
        TrimOutcome::Trap => {
            emitter
                .writer
                .write(" { Ok(fac_value) => fac_value, Err(fac_err) => ");
            emitter
                .writer
                .write(&crate::runtime_spelling::runtime_helper(&TRAP_FAIL));
            emitter.writer.write("(fac_err) }");
        }
    }
    Ok(())
}

fn generate_checked_scalar_div_or_mod(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
    arg: &HirExpression,
    target_ty: TypeId,
    is_mod: bool,
    in_place: bool,
) -> Result<(), CodegenError> {
    let is_float = is_float_type(receiver_ty);
    let rhs = emitter.codegen.temp_name('r', receiver.id.0);
    let place = emitter.codegen.temp_name('p', receiver.id.0);
    if in_place {
        emitter.writer.write("{ let ");
        emitter.writer.write(&place);
        emitter.writer.write(" = &mut ");
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write("; ");
    }
    let outcome = trim_outcome(emitter);
    if is_float {
        let op = if is_mod { "%" } else { "/" };
        let lhs_ref = if in_place {
            format!("*{place}")
        } else {
            place.clone()
        };
        if in_place {
            emitter.writer.write("let ");
            let val = emitter.codegen.temp_name('v', receiver.id.0);
            emitter.writer.write(&val);
            emitter.writer.write(" = ");
        }
        if !matches!(outcome, TrimOutcome::Propagate) {
            emitter.writer.write("match ");
        }
        if in_place {
            emitter.writer.write("{ let ");
        } else {
            emitter.writer.write("{ let ");
            emitter.writer.write(&place);
            emitter.writer.write(" = ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; let ");
        }
        emitter.writer.write(&rhs);
        emitter.writer.write(" = ");
        emitter.expr_as_type(arg, target_ty)?;
        emitter.writer.write("; ");
        emitter.writer.write(&format!(
            "if {rhs} == 0.0 {{ Err(\"integer division failed\".to_string()) }} else {{ Ok({lhs_ref} {op} {rhs}) }}"
        ));
        emitter.writer.write(" }");
        finish_scalar_arith_outcome(emitter)?;
        if in_place {
            let val = emitter.codegen.temp_name('v', receiver.id.0);
            emitter.writer.write(&format!("; *{place} = {val}; }}"));
        }
    } else {
        let lhs_ref = if in_place {
            format!("(*{place})")
        } else {
            place.clone()
        };
        if in_place {
            emitter.writer.write("let ");
            let val = emitter.codegen.temp_name('v', receiver.id.0);
            emitter.writer.write(&val);
            emitter.writer.write(" = ");
        }
        if !matches!(outcome, TrimOutcome::Propagate) {
            emitter.writer.write("match ");
        }
        if in_place {
            emitter.writer.write("{ let ");
        } else {
            emitter.writer.write("{ let ");
            emitter.writer.write(&place);
            emitter.writer.write(" = ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; let ");
        }
        emitter.writer.write(&rhs);
        emitter.writer.write(" = ");
        emitter.expr_as_type(arg, target_ty)?;
        emitter.writer.write("; ");
        if is_mod {
            emitter.writer.write(&format!(
                "if {rhs} == 0 {{ Err(\"integer division failed\".to_string()) }} else {{ Ok({lhs_ref}.wrapping_rem({rhs})) }}"
            ));
        } else {
            emitter.writer.write(&format!(
                "{lhs_ref}.checked_div({rhs}).ok_or_else(|| \"integer division failed\".to_string())"
            ));
        }
        emitter.writer.write(" }");
        finish_scalar_arith_outcome(emitter)?;
        if in_place {
            let val = emitter.codegen.temp_name('v', receiver.id.0);
            emitter.writer.write(&format!("; *{place} = {val}; }}"));
        }
    }
    Ok(())
}

/// Emit a numeric `potentia` expression.
///
/// The float branch passes an explicit `f64`/`f32` type onto the exponent expression
/// so an unsuffixed float literal is not `{float}` at `.powf()` (rustc E0689).
fn generate_potentia_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
    args: &[HirCallArg],
    target_ty: TypeId,
) -> Result<(), CodegenError> {
    let base = emitter.codegen.temp_name('t', receiver.id.0);
    let exp = emitter
        .codegen
        .temp_name('t', receiver.id.0.wrapping_add(1));
    let rust_ty = type_to_rust(emitter.codegen, target_ty, emitter.types);
    let decimal = decimal_scale(receiver_ty);
    let outcome = trim_outcome(emitter);
    if !matches!(outcome, TrimOutcome::Propagate) {
        emitter.writer.write("match ");
    }
    emitter.writer.write("{ let ");
    emitter.writer.write(&base);
    emitter.writer.write(": ");
    emitter.writer.write(&rust_ty);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&exp);
    if let Some((digits, factor)) = decimal {
        emitter.writer.write(": i64 = ");
        emitter.expr_as_type(&args[0].expr, target_ty)?;
        emitter.writer.write(" / ");
        emitter.writer.write(&factor.to_string());
        emitter.writer.write("i64; if (");
        emitter.writer.write(&exp);
        emitter.writer.write(" as i128) < 0 { Err(\"integer power failed: negative exponent\".to_string()) } else { Ok(");
        emitter.writer.write(&format!(
            "{}(({}({} as i128, {} as i128), ({} as u32).saturating_mul({}u32)), \"\", \"\")",
            super::super::exact_int::helper(&DEC_STORE)?,
            super::super::exact_int::helper(&EXACT_POW)?,
            base,
            exp,
            exp,
            digits,
        ));
        emitter.writer.write(") } }");
    } else if is_float_type(receiver_ty) {
        emitter.writer.write(" = ");
        emitter.expr_as_type(&args[0].expr, target_ty)?;
        // IEEE 754 pow (operator ruling 2026-09-24): libm `powf`, no domain guard.
        emitter.writer.write("; Ok::<_, String>(");
        emitter.writer.write(&base);
        emitter.writer.write(".powf(");
        emitter.writer.write(&exp);
        emitter.writer.write(")) }");
    } else {
        emitter.writer.write(" = ");
        emitter.expr_as_type(&args[0].expr, target_ty)?;
        emitter.writer.write("; if (");
        emitter.writer.write(&exp);
        emitter.writer.write(" as i128) < 0 { Err(\"integer power failed: negative exponent\".to_string()) } else { u32::try_from(");
        emitter.writer.write(&exp);
        emitter.writer.write(").ok().and_then(|e| ");
        emitter.writer.write(&base);
        emitter
            .writer
            .write(".checked_pow(e)).ok_or_else(|| \"integer overflow\".to_string()) } }");
    }
    finish_scalar_arith_outcome(emitter)?;
    Ok(())
}

/// Whether `expr` emits as a Rust reference already: a non-null assertion over
/// an option is `(x).as_ref().expect(..)`, a `&T`, so borrowing it again would
/// be a needless `&&T`.
fn emits_as_reference(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value)
            if super::super::option::expr_type_is_option(object, emitter.types)
    )
}

/// Emit `<helper>(<&receiver>` and leave the call open for the arguments.
fn write_regex_call_open(
    emitter: &mut ExprEmitter<'_, '_>,
    item: &RuntimeItem,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(&super::super::exact_int::helper(item)?);
    emitter.writer.write("(");
    if !emits_as_reference(emitter, receiver) {
        emitter.writer.write("&");
    }
    emitter.generate_narrowed_use(receiver)?;
    Ok(())
}

/// Emit a `textus` argument as a borrowed `&str` argument: `, <&text>`. A
/// string literal is already a `&str`.
fn write_regex_text_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write(", ");
    if matches!(&arg.kind, HirExpressionKind::Literal(HirLiteral::String(_))) {
        return emitter.expr(arg);
    }
    emitter.writer.write("&");
    emitter.generate_narrowed_owned(arg)
}

fn generate_regex_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let Some(op) = intrinsics::mir_collection_op(entry) else {
        return Ok(false);
    };
    let item = match op {
        MirCollectionOp::RegexMatches => &REGEX_MATCHES,
        MirCollectionOp::RegexFind => &REGEX_FIND,
        MirCollectionOp::RegexFindAll => &REGEX_FIND_ALL,
        MirCollectionOp::RegexSplit => &REGEX_SPLIT,
        MirCollectionOp::RegexReplace => {
            return generate_regex_replace(emitter, receiver, args);
        }
        _ => return Ok(false),
    };
    write_regex_call_open(emitter, item, receiver)?;
    write_regex_text_arg(emitter, &args[0].expr)?;
    emitter.writer.write(")");
    Ok(true)
}

/// `regex.muta(text, replacement)`: one row, two forms picked by the second
/// argument's type (RD-5). A `textus` replacement is literal; a
/// `(match) → textus` closure runs once per match of the `find_all` iteration.
fn generate_regex_replace(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let replacer = &args[1].expr;
    let closure_form = replacer
        .ty
        .is_some_and(|ty| crate::types::type_is_function_value(ty, emitter.types));
    if !closure_form {
        write_regex_call_open(emitter, &REGEX_REPLACE, receiver)?;
        write_regex_text_arg(emitter, &args[0].expr)?;
        write_regex_text_arg(emitter, replacer)?;
        emitter.writer.write(")");
        return Ok(true);
    }
    write_regex_call_open(emitter, &REGEX_REPLACE_WITH, receiver)?;
    write_regex_text_arg(emitter, &args[0].expr)?;
    emitter.writer.write(", ");
    if matches!(replacer.kind, HirExpressionKind::Closure(..)) {
        emitter.callback_expr(replacer)?;
    } else {
        // A function value is an `Rc<dyn Fn>`: the runtime takes a plain `Fn`.
        let found = emitter.codegen.temp_name('m', receiver.id.0);
        emitter.writer.write("|");
        emitter.writer.write(&found);
        emitter.writer.write(": ");
        emitter.writer.write(&type_to_rust(
            emitter.codegen,
            emitter.types.primitive(Primitive::Match),
            emitter.types,
        ));
        emitter.writer.write("| (");
        emitter.expr(replacer)?;
        emitter.writer.write(")(");
        emitter.writer.write(&found);
        emitter.writer.write(")");
    }
    emitter.writer.write(")");
    Ok(true)
}

/// The five accessors of a match value, through the `regex` runtime rows.
fn generate_match_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let Some(op) = intrinsics::mir_collection_op(entry) else {
        return Ok(false);
    };
    let item = match op {
        MirCollectionOp::MatchText => &REGEX_MATCH_TEXT,
        MirCollectionOp::MatchStart => &REGEX_MATCH_START,
        MirCollectionOp::MatchEnd => &REGEX_MATCH_END,
        MirCollectionOp::MatchGroup => &REGEX_MATCH_GROUP,
        MirCollectionOp::MatchNamed => &REGEX_MATCH_NAMED,
        _ => return Ok(false),
    };
    write_regex_call_open(emitter, item, receiver)?;
    match op {
        MirCollectionOp::MatchGroup => {
            let number_ty = emitter.types.primitive(Primitive::Int);
            emitter.writer.write(", ");
            emitter.expr_as_type(&args[0].expr, number_ty)?;
        }
        MirCollectionOp::MatchNamed => write_regex_text_arg(emitter, &args[0].expr)?,
        _ => {}
    }
    emitter.writer.write(")");
    Ok(true)
}

fn generate_numeric_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    is_rounding_glyph: bool,
    receiver_ty: &Type,
    target_ty: TypeId,
    result_ty: Option<TypeId>,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    if let Type::ModularWord(width) = receiver_ty {
        return generate_modular_word_method(emitter, receiver, entry, *width, target_ty, args);
    }
    if entry.id() == Some(IntrinsicId::Sigmoid) && args.is_empty() {
        generate_scalar_sigmoid(emitter, receiver, receiver_ty)?;
        return Ok(true);
    }
    if entry.id() == Some(IntrinsicId::Gelu) && args.is_empty() {
        generate_scalar_gelu(
            emitter,
            receiver,
            receiver_ty,
            result_ty.unwrap_or(target_ty),
        )?;
        return Ok(true);
    }
    if entry.id() == Some(IntrinsicId::Silu) && args.is_empty() {
        generate_scalar_silu(
            emitter,
            receiver,
            receiver_ty,
            result_ty.unwrap_or(target_ty),
        )?;
        return Ok(true);
    }
    if let IntrinsicMirKind::FloatClassification(predicate) = entry.mir_kind {
        write_float_method_receiver(emitter, receiver, receiver_ty)?;
        let suffix = match predicate {
            radix_types::FloatClassification::Finite => ".is_finite()",
            radix_types::FloatClassification::Infinite => ".is_infinite()",
            radix_types::FloatClassification::Nan => ".is_nan()",
        };
        emitter.writer.write(suffix);
        return Ok(true);
    }
    if let Some(op) = intrinsics::mir_collection_op(entry) {
        match op {
            MirCollectionOp::Absolute => {
                write_float_method_receiver(emitter, receiver, receiver_ty)?;
                emitter.writer.write(".abs()");
            }
            MirCollectionOp::Signum => {
                // D11.7: a stored `d64` is a scale-8 carrier, so the decimal
                // sign scales back into the slot; a bare `.signum()` reads as
                // ±10^-8 (`-0.00000001`) instead of the decimal -1/0/1.
                let scale = decimal_scale(receiver_ty).map(|(_, factor)| factor);
                if scale.is_some() {
                    emitter.writer.write("(");
                }
                if scale.is_some() && super::super::decimal::is_computation(emitter, receiver) {
                    emitter.writer.write("(");
                    super::super::decimal::write_dec(emitter, receiver)?;
                    emitter.writer.write(").0.signum() as i64");
                } else {
                    write_float_method_receiver(emitter, receiver, receiver_ty)?;
                    emitter.writer.write(".signum()");
                }
                if let Some(factor) = scale {
                    emitter.writer.write(" * ");
                    emitter.writer.write(&factor.to_string());
                    emitter.writer.write("i64");
                    emitter.writer.write(")");
                }
            }
            op @ (MirCollectionOp::Minimum | MirCollectionOp::Maximum)
                if is_float_type(receiver_ty) =>
            {
                let l = emitter.codegen.temp_name('b', receiver.id.0);
                let r = emitter.codegen.temp_name('r', receiver.id.0);
                emitter.writer.write("{ let (");
                emitter.writer.write(&l);
                emitter.writer.write(", ");
                emitter.writer.write(&r);
                emitter.writer.write("): (");
                let rust_ty = type_to_rust(emitter.codegen, target_ty, emitter.types);
                emitter.writer.write(&rust_ty);
                emitter.writer.write(", ");
                emitter.writer.write(&rust_ty);
                emitter.writer.write(") = (");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(", ");
                emitter.expr_as_type(&args[0].expr, target_ty)?;
                emitter.writer.write("); ");
                emitter.writer.write(&ieee_extremum_body(
                    matches!(op, MirCollectionOp::Maximum),
                    &l,
                    &r,
                ));
                emitter.writer.write(" }");
            }
            MirCollectionOp::Minimum => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".min(");
                emitter.expr_as_type(&args[0].expr, target_ty)?;
                emitter.writer.write(")");
            }
            MirCollectionOp::Maximum => {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".max(");
                emitter.expr_as_type(&args[0].expr, target_ty)?;
                emitter.writer.write(")");
            }
            op @ (MirCollectionOp::Round
            | MirCollectionOp::Floor
            | MirCollectionOp::Ceiling
            | MirCollectionOp::Truncate)
                if is_float_type(receiver_ty) =>
            {
                let rust_method = match op {
                    MirCollectionOp::Round => "round_ties_even",
                    MirCollectionOp::Floor => "floor",
                    MirCollectionOp::Ceiling => "ceil",
                    MirCollectionOp::Truncate => "trunc",
                    _ => return Ok(false),
                };
                if is_rounding_glyph {
                    rounding_glyph::generate(emitter, receiver, rust_method)?;
                } else {
                    let outcome = trim_outcome(emitter);
                    if !matches!(outcome, TrimOutcome::Propagate) {
                        emitter.writer.write("match ");
                    }
                    let float_var = emitter.codegen.temp_name('f', receiver.id.0);
                    emitter.writer.write("{ let ");
                    emitter.writer.write(&float_var);
                    emitter.writer.write(" = (");
                    write_float_method_receiver(emitter, receiver, receiver_ty)?;
                    emitter.writer.write(" as f64).");
                    emitter.writer.write(rust_method);
                    emitter.writer.write("(); if ");
                    emitter.writer.write(&float_var);
                    emitter.writer.write(".is_finite() { i64::try_from(");
                    emitter.writer.write(&float_var);
                    emitter.writer.write(" as i128).map_err(|_| ");
                    emitter.writer.write(&format!(
                        "{:?}.to_string()",
                        radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
                    ));
                    emitter.writer.write(") } else { Err(");
                    emitter.writer.write(&format!(
                        "{:?}.to_string()",
                        radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
                    ));
                    emitter.writer.write(") } }");
                    match outcome {
                        TrimOutcome::Handled(label) => {
                            super::super::conversion_outcome::write_handled_match_suffix(
                                emitter, label,
                            )?;
                        }
                        TrimOutcome::Propagate => emitter.writer.write("?"),
                        TrimOutcome::Trap => {
                            emitter
                                .writer
                                .write(" { Ok(fac_value) => fac_value, Err(fac_err) => ");
                            emitter
                                .writer
                                .write(&crate::runtime_spelling::runtime_helper(&TRAP_FAIL));
                            emitter.writer.write("(fac_err) }");
                        }
                    }
                }
            }
            MirCollectionOp::ScalarMath(function) => {
                generate_scalar_math(emitter, receiver, function, receiver_ty)?;
            }
            MirCollectionOp::Atan2 | MirCollectionOp::Hypot => {
                generate_scalar_atan2(
                    emitter,
                    receiver,
                    receiver_ty,
                    target_ty,
                    args,
                    if matches!(op, MirCollectionOp::Atan2) {
                        "atan2"
                    } else {
                        "hypot"
                    },
                )?;
            }
            MirCollectionOp::Fma => {
                generate_scalar_fma(emitter, receiver, receiver_ty, target_ty, args)?;
            }
            MirCollectionOp::Ldexp => {
                generate_scalar_ldexp(emitter, receiver, receiver_ty, args)?;
            }
            MirCollectionOp::Approximate => {
                // DEFER-036 — (ego - aliud).abs() ≼ toleratio; float abs → f64::abs.
                emitter.writer.write("((");
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(" - ");
                // SCR-09P-03: an operator-shaped rhs operand (float `a - b`)
                // would re-associate bare under the subtraction.
                if super::super::ops::operand_needs_parens_in_operator(
                    &super::super::ops::expr_emission_shape(
                        &args[0].expr,
                        emitter.types,
                        emitter.codegen,
                    ),
                    super::super::ops::RANK_ADDITIVE,
                    true,
                ) {
                    emitter.writer.write("(");
                    emitter.expr_as_type(&args[0].expr, target_ty)?;
                    emitter.writer.write(")");
                } else {
                    emitter.expr_as_type(&args[0].expr, target_ty)?;
                }
                emitter.writer.write(").abs() <= ");
                emitter.expr_as_type(&args[1].expr, target_ty)?;
                emitter.writer.write(")");
            }
            _ => return Ok(false),
        }
        return Ok(true);
    }

    match entry.id() {
        // Arithmetic Perfectum (glyph twins).
        // Always parenthesize: method chaining is left-associative in Faber
        // (`x.addita(1).multiplicata(3)` ≡ `(x + 1) * 3`), but bare Rust
        // `x + 1 * 3` follows operator precedence and silently miscomputes.
        Some(IntrinsicId::Added) => {
            emitter.writer.write("(");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" + ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
            emitter.writer.write(")");
        }
        Some(IntrinsicId::Subtracted) => {
            emitter.writer.write("(");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" - ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
            emitter.writer.write(")");
        }
        Some(IntrinsicId::Multiplied) => {
            emitter.writer.write("(");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" * ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
            emitter.writer.write(")");
        }
        Some(IntrinsicId::Divided) => {
            generate_checked_scalar_div_or_mod(
                emitter,
                receiver,
                receiver_ty,
                &args[0].expr,
                target_ty,
                false,
                false,
            )?;
        }
        Some(IntrinsicId::Modulo) => {
            generate_checked_scalar_div_or_mod(
                emitter,
                receiver,
                receiver_ty,
                &args[0].expr,
                target_ty,
                true,
                false,
            )?;
        }
        Some(IntrinsicId::Negated) => {
            emitter.writer.write("-(");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(")");
        }
        Some(IntrinsicId::Power) => {
            generate_potentia_expr(emitter, receiver, receiver_ty, args, target_ty)?;
        }
        // Arithmetic Imperativus (in-place)
        Some(IntrinsicId::Add) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" += ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::Subtract) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" -= ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::Multiply) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" *= ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::Divide) => {
            generate_checked_scalar_div_or_mod(
                emitter,
                receiver,
                receiver_ty,
                &args[0].expr,
                target_ty,
                false,
                true,
            )?;
        }
        Some(IntrinsicId::ModuloAssign) => {
            generate_checked_scalar_div_or_mod(
                emitter,
                receiver,
                receiver_ty,
                &args[0].expr,
                target_ty,
                true,
                true,
            )?;
        }
        Some(IntrinsicId::Negate) => {
            generate_imperativus_unary_assign(emitter, receiver, "-")?;
        }
        // Ordering queries
        Some(IntrinsicId::Less) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" < ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::Greater) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" > ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::AtMost) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" <= ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::AtLeast) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" >= ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        // Bitwise (integer integer)
        Some(IntrinsicId::BitAnd) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" & ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::BitOr) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" | ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::Flipped) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" ^ ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::Complemented) => {
            emitter.writer.write("!");
            emitter.generate_narrowed_use(receiver)?;
        }
        Some(IntrinsicId::BitAndAssign) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" &= ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::BitOrAssign) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" |= ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::Flip) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" ^= ");
            emitter.expr_as_type(&args[0].expr, target_ty)?;
        }
        Some(IntrinsicId::Complement) => {
            generate_imperativus_unary_assign(emitter, receiver, "!")?;
        }
        // Shift (integer integer)
        Some(IntrinsicId::ShiftedLeft) => {
            generate_checked_scalar_shift(
                emitter,
                receiver,
                receiver_ty,
                &args[0].expr,
                target_ty,
                false,
                false,
            )?;
        }
        Some(IntrinsicId::ShiftedRight) => {
            generate_checked_scalar_shift(
                emitter,
                receiver,
                receiver_ty,
                &args[0].expr,
                target_ty,
                true,
                false,
            )?;
        }
        Some(IntrinsicId::ShiftLeft) => {
            generate_checked_scalar_shift(
                emitter,
                receiver,
                receiver_ty,
                &args[0].expr,
                target_ty,
                false,
                true,
            )?;
        }
        Some(IntrinsicId::ShiftRight) => {
            generate_checked_scalar_shift(
                emitter,
                receiver,
                receiver_ty,
                &args[0].expr,
                target_ty,
                true,
                true,
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn generate_modular_word_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    width: radix_types::numeric_width::NumericWidth,
    target_ty: TypeId,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    match entry.id() {
        Some(IntrinsicId::Added) => generate_modular_binary_expr(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "wrapping_add",
        ),
        Some(IntrinsicId::Subtracted) => generate_modular_binary_expr(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "wrapping_sub",
        ),
        Some(IntrinsicId::Multiplied) => generate_modular_binary_expr(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "wrapping_mul",
        ),
        Some(IntrinsicId::Divided) => generate_modular_checked_binary_expr(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "checked_div",
        ),
        Some(IntrinsicId::Modulo) => generate_modular_checked_binary_expr(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "checked_rem",
        ),
        Some(IntrinsicId::Negated) => {
            write_modular_receiver(emitter, receiver)?;
            emitter.writer.write(".wrapping_neg()");
            Ok(true)
        }
        Some(IntrinsicId::Add) => generate_modular_assign_binary(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "wrapping_add",
        ),
        Some(IntrinsicId::Subtract) => generate_modular_assign_binary(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "wrapping_sub",
        ),
        Some(IntrinsicId::Multiply) => generate_modular_assign_binary(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "wrapping_mul",
        ),
        Some(IntrinsicId::Divide) => generate_modular_assign_checked_binary(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "checked_div",
        ),
        Some(IntrinsicId::ModuloAssign) => generate_modular_assign_checked_binary(
            emitter,
            receiver,
            &args[0].expr,
            target_ty,
            "checked_rem",
        ),
        Some(IntrinsicId::Negate) => {
            generate_modular_assign_unary(emitter, receiver, "wrapping_neg")
        }
        Some(IntrinsicId::Less) => {
            generate_modular_raw_binary_expr(emitter, receiver, &args[0].expr, target_ty, " < ")
        }
        Some(IntrinsicId::Greater) => {
            generate_modular_raw_binary_expr(emitter, receiver, &args[0].expr, target_ty, " > ")
        }
        Some(IntrinsicId::AtMost) => {
            generate_modular_raw_binary_expr(emitter, receiver, &args[0].expr, target_ty, " <= ")
        }
        Some(IntrinsicId::AtLeast) => {
            generate_modular_raw_binary_expr(emitter, receiver, &args[0].expr, target_ty, " >= ")
        }
        Some(IntrinsicId::BitAnd) => {
            generate_modular_raw_binary_expr(emitter, receiver, &args[0].expr, target_ty, " & ")
        }
        Some(IntrinsicId::BitOr) => {
            generate_modular_raw_binary_expr(emitter, receiver, &args[0].expr, target_ty, " | ")
        }
        Some(IntrinsicId::Flipped) => {
            generate_modular_raw_binary_expr(emitter, receiver, &args[0].expr, target_ty, " ^ ")
        }
        Some(IntrinsicId::Complemented) => {
            emitter.writer.write("!(");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Some(IntrinsicId::BitAndAssign) => {
            generate_modular_assign_raw_binary(emitter, receiver, &args[0].expr, target_ty, " & ")
        }
        Some(IntrinsicId::BitOrAssign) => {
            generate_modular_assign_raw_binary(emitter, receiver, &args[0].expr, target_ty, " | ")
        }
        Some(IntrinsicId::Flip) => {
            generate_modular_assign_raw_binary(emitter, receiver, &args[0].expr, target_ty, " ^ ")
        }
        Some(IntrinsicId::Complement) => generate_modular_assign_unary_raw(emitter, receiver, "!"),
        Some(IntrinsicId::ShiftedLeft) => {
            generate_modular_shift_expr(emitter, receiver, width, &args[0].expr, false)
        }
        Some(IntrinsicId::ShiftedRight) => {
            generate_modular_shift_expr(emitter, receiver, width, &args[0].expr, true)
        }
        Some(IntrinsicId::ShiftLeft) => {
            generate_modular_assign_shift(emitter, receiver, width, &args[0].expr, false)
        }
        Some(IntrinsicId::ShiftRight) => {
            generate_modular_assign_shift(emitter, receiver, width, &args[0].expr, true)
        }
        _ => Ok(false),
    }
}

fn generate_modular_binary_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    target_ty: TypeId,
    method: &str,
) -> Result<bool, CodegenError> {
    write_modular_receiver(emitter, receiver)?;
    emitter.writer.write(".");
    emitter.writer.write(method);
    emitter.writer.write("(");
    emitter.expr_as_type(arg, target_ty)?;
    emitter.writer.write(")");
    Ok(true)
}

fn generate_modular_checked_binary_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    target_ty: TypeId,
    method: &str,
) -> Result<bool, CodegenError> {
    let outcome = trim_outcome(emitter);
    if !matches!(outcome, TrimOutcome::Propagate) {
        emitter.writer.write("match ");
    }
    write_modular_receiver(emitter, receiver)?;
    emitter.writer.write(".");
    emitter.writer.write(method);
    emitter.writer.write("(");
    emitter.expr_as_type(arg, target_ty)?;
    emitter
        .writer
        .write(").ok_or_else(|| \"modular division failed\".to_string())");
    finish_scalar_arith_outcome(emitter)?;
    Ok(true)
}

fn generate_modular_raw_binary_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    target_ty: TypeId,
    operator: &str,
) -> Result<bool, CodegenError> {
    write_modular_receiver(emitter, receiver)?;
    emitter.writer.write(operator);
    emitter.expr_as_type(arg, target_ty)?;
    Ok(true)
}

fn write_modular_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write("(");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(")");
    Ok(())
}

fn write_modular_shift_body(
    emitter: &mut ExprEmitter<'_, '_>,
    width: radix_types::numeric_width::NumericWidth,
    is_shr: bool,
    lhs_expr: &str,
    count_expr: &str,
) -> Result<(), CodegenError> {
    emitter.writer.write("if (");
    emitter.writer.write(count_expr);
    emitter
        .writer
        .write(" as i128) < 0 { Err(\"negative shift count\".to_string()) } else { Ok(");
    if width.is_non_native_int() {
        let bits = width.int_bit_width().ok_or_else(|| CodegenError {
            message: "modular word shift expected a fixed integer width".to_owned(),
            args: Vec::new(),
        })?;
        let shift = if is_shr { ">>" } else { "<<" };
        let fill = if width.is_signed_int() && is_shr {
            format!("if {lhs_expr} < 0 {{ -1_i128 }} else {{ 0_i128 }}")
        } else {
            "0_i128".to_owned()
        };
        emitter.writer.write("{ let __count = (");
        emitter.writer.write(count_expr);
        emitter.writer.write(") as u128; ");
        super::super::ops::write_word_reduced_value(emitter, width, |emitter| {
            emitter.writer.write(&format!(
                "if __count < {bits}u128 {{ ({lhs_expr} as i128) {shift} (__count as u32) }} else {{ "
            ));
            emitter.writer.write(&fill);
            emitter.writer.write(" }");
            Ok(())
        })?;
        emitter.writer.write(" }");
    } else if width.is_signed_int() && is_shr {
        emitter.writer.write("u32::try_from(");
        emitter.writer.write(count_expr);
        emitter.writer.write(").ok().and_then(|count| ");
        emitter.writer.write(width.rust_type());
        emitter.writer.write("::checked_shr(");
        emitter.writer.write(lhs_expr);
        emitter.writer.write(", count)).unwrap_or(if ");
        emitter.writer.write(lhs_expr);
        emitter.writer.write(" < 0 { -1 } else { 0 })");
    } else {
        let method = if is_shr { "checked_shr" } else { "checked_shl" };
        emitter.writer.write("u32::try_from(");
        emitter.writer.write(count_expr);
        emitter.writer.write(").ok().and_then(|count| ");
        emitter.writer.write(width.rust_type());
        emitter.writer.write("::");
        emitter.writer.write(method);
        emitter.writer.write("(");
        emitter.writer.write(lhs_expr);
        emitter.writer.write(", count)).unwrap_or(0)");
    }
    emitter.writer.write(") }");
    Ok(())
}

fn write_modular_shift_count(
    emitter: &mut ExprEmitter<'_, '_>,
    count_name: &str,
    arg: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write("let ");
    emitter.writer.write(count_name);
    if let Some(arg_ty) = arg.ty {
        emitter.writer.write(": ");
        emitter
            .writer
            .write(&type_to_rust(emitter.codegen, arg_ty, emitter.types));
    }
    emitter.writer.write(" = ");
    super::super::ops::write_narrowed_binary_operand(emitter, arg)?;
    emitter.writer.write("; ");
    Ok(())
}

fn generate_modular_shift_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    width: radix_types::numeric_width::NumericWidth,
    arg: &HirExpression,
    is_shr: bool,
) -> Result<bool, CodegenError> {
    let outcome = trim_outcome(emitter);
    if !matches!(outcome, TrimOutcome::Propagate) {
        emitter.writer.write("match ");
    }
    let lhs_temp = emitter.codegen.temp_name('v', receiver.id.0);
    let count = emitter.codegen.temp_name('c', arg.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&lhs_temp);
    emitter.writer.write(" = ");
    write_modular_receiver(emitter, receiver)?;
    emitter.writer.write("; ");
    write_modular_shift_count(emitter, &count, arg)?;
    write_modular_shift_body(emitter, width, is_shr, &lhs_temp, &count)?;
    emitter.writer.write(" }");
    finish_scalar_arith_outcome(emitter)?;
    Ok(true)
}

fn generate_modular_assign_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    target_ty: TypeId,
    method: &str,
) -> Result<bool, CodegenError> {
    generate_modular_assign_with_arg(
        emitter,
        receiver,
        arg,
        target_ty,
        |emitter, value, argument| {
            write_modular_assign_value(emitter, value);
            emitter.writer.write(".");
            emitter.writer.write(method);
            emitter.writer.write("(");
            emitter.writer.write(argument);
            emitter.writer.write(")");
            Ok(())
        },
    )
}

fn generate_modular_assign_checked_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    target_ty: TypeId,
    method: &str,
) -> Result<bool, CodegenError> {
    generate_modular_assign_with_arg(
        emitter,
        receiver,
        arg,
        target_ty,
        |emitter, value, argument| {
            let outcome = trim_outcome(emitter);
            if !matches!(outcome, TrimOutcome::Propagate) {
                emitter.writer.write("match ");
            }
            write_modular_assign_value(emitter, value);
            emitter.writer.write(".");
            emitter.writer.write(method);
            emitter.writer.write("(");
            emitter.writer.write(argument);
            emitter
                .writer
                .write(").ok_or_else(|| \"modular division failed\".to_string())");
            finish_scalar_arith_outcome(emitter)?;
            Ok(())
        },
    )
}

fn generate_modular_assign_raw_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    target_ty: TypeId,
    operator: &str,
) -> Result<bool, CodegenError> {
    generate_modular_assign_with_arg(
        emitter,
        receiver,
        arg,
        target_ty,
        |emitter, value, argument| {
            write_modular_assign_value(emitter, value);
            emitter.writer.write(operator);
            emitter.writer.write(argument);
            Ok(())
        },
    )
}

fn generate_modular_assign_shift(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    width: radix_types::numeric_width::NumericWidth,
    arg: &HirExpression,
    is_shr: bool,
) -> Result<bool, CodegenError> {
    let arg_temp = emitter.codegen.temp_name('t', arg.id.0);
    super::super::ops::write_modular_mutation(
        emitter,
        receiver,
        |emitter| write_modular_shift_count(emitter, &arg_temp, arg),
        |emitter, value| {
            let outcome = trim_outcome(emitter);
            if !matches!(outcome, TrimOutcome::Propagate) {
                emitter.writer.write("match ");
            }
            let lhs_temp = emitter.codegen.temp_name('v', receiver.id.0);
            emitter.writer.write("{ let ");
            emitter.writer.write(&lhs_temp);
            emitter.writer.write(" = ");
            write_modular_assign_value(emitter, value);
            emitter.writer.write("; ");
            write_modular_shift_body(emitter, width, is_shr, &lhs_temp, &arg_temp)?;
            emitter.writer.write(" }");
            finish_scalar_arith_outcome(emitter)?;
            Ok(())
        },
    )?;
    Ok(true)
}

fn generate_modular_assign_unary(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: &str,
) -> Result<bool, CodegenError> {
    generate_modular_assign_with(emitter, receiver, |emitter, value| {
        write_modular_assign_value(emitter, value);
        emitter.writer.write(".");
        emitter.writer.write(method);
        emitter.writer.write("()");
        Ok(())
    })
}

fn generate_modular_assign_unary_raw(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    operator: &str,
) -> Result<bool, CodegenError> {
    generate_modular_assign_with(emitter, receiver, |emitter, value| {
        emitter.writer.write(operator);
        write_modular_assign_value(emitter, value);
        Ok(())
    })
}

fn generate_modular_assign_with(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    rhs: impl FnOnce(&mut ExprEmitter<'_, '_>, &str) -> Result<(), CodegenError>,
) -> Result<bool, CodegenError> {
    super::super::ops::write_modular_mutation(emitter, receiver, |_| Ok(()), rhs)?;
    Ok(true)
}

fn generate_modular_assign_with_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    target_ty: TypeId,
    rhs: impl FnOnce(&mut ExprEmitter<'_, '_>, &str, &str) -> Result<(), CodegenError>,
) -> Result<bool, CodegenError> {
    let arg_temp = emitter.codegen.temp_name('t', arg.id.0);
    super::super::ops::write_modular_mutation(
        emitter,
        receiver,
        |emitter| {
            emitter.writer.write("let ");
            emitter.writer.write(&arg_temp);
            emitter.writer.write(" = ");
            emitter.expr_as_type(arg, target_ty)?;
            emitter.writer.write("; ");
            Ok(())
        },
        |emitter, value| rhs(emitter, value, &arg_temp),
    )?;
    Ok(true)
}

fn write_modular_assign_value(emitter: &mut ExprEmitter<'_, '_>, value: &str) {
    emitter.writer.write("(*");
    emitter.writer.write(value);
    emitter.writer.write(")");
}

/// `filtrata` over an owned-element iterator, collected into `collect_ty`
/// (`Vec<_>` for a list, `HashSet<_>` for a copia).
///
/// WHY: `.iter().cloned()` ensures Iterator<Item = T> so collect produces the
/// owned collection. `filter()` wraps Item back in &T for its closure, so
/// `((*x).clone())` converts &T -> T for the predicate (which takes T by
/// `ParamMode::Owned`). For Copy types the clone is a no-op; for non-Copy types
/// it is one allocation per element.
fn write_higher_order_filtrata(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
    collect_ty: &str,
) -> Result<(), CodegenError> {
    let pred = emitter.codegen.temp_name('f', receiver.id.0);
    let shared_result =
        collect_ty.starts_with("HashSet") && emitter.codegen.uses_shared_collection_handles();
    if shared_result {
        emitter
            .writer
            .write("std::rc::Rc::new(std::cell::RefCell::new(");
    }
    emitter.writer.write("{ let mut ");
    emitter.writer.write(&pred);
    emitter.writer.write(" = ");
    emitter.callback_expr(&args[0].expr)?;
    emitter.writer.write("; ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(&format!(
        ".iter().cloned().filter(|{}| ",
        radix_codegen_shared::hygiene::CLOSURE_ITEM
    ));
    emitter.writer.write(&pred);
    emitter.writer.write(&format!(
        "((*{}).clone())).collect::<{collect_ty}>() }}",
        radix_codegen_shared::hygiene::CLOSURE_ITEM
    ));
    if shared_result {
        emitter.writer.write("))");
    }
    Ok(())
}

/// `mappata` over an owned-element iterator, collected into `collect_ty`
/// (`Vec<_>` for a list, `HashSet<_>` for a copia).
///
/// WHY: `.iter().cloned()` ensures Iterator<Item = T> so the mapper receives T
/// (`ParamMode::Owned`) and collect produces the owned collection. For Copy
/// types the clone is a no-op; for non-Copy types it is one allocation per
/// element.
fn write_higher_order_map(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
    collect_ty: &str,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let mapper = emitter.codegen.temp_name('m', receiver.id.0);
    let shared_result =
        collect_ty.starts_with("HashSet") && emitter.codegen.uses_shared_collection_handles();
    if shared_result {
        emitter
            .writer
            .write("std::rc::Rc::new(std::cell::RefCell::new(");
    }
    emitter.writer.write("{ let mut ");
    emitter.writer.write(&mapper);
    emitter.writer.write(" = ");
    emitter.callback_expr(&args[0].expr)?;
    emitter.writer.write("; ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(&format!(
        ".iter().cloned().map(|{}| ",
        radix_codegen_shared::hygiene::CLOSURE_ITEM
    ));
    // The mapper body may be typed narrower than the result's element cell
    // (`x % 2` fits `u8` while the cell is `int`); widen at the store.
    let widen = mapper_widening_cast(emitter, &args[0].expr, result_ty);
    if widen.is_some() {
        emitter.writer.write("(");
    }
    emitter.writer.write(&mapper);
    emitter.writer.write(&format!(
        "({})",
        radix_codegen_shared::hygiene::CLOSURE_ITEM
    ));
    if let Some(rust_ty) = widen {
        emitter.writer.write(&format!(") as {rust_ty}"));
    }
    emitter
        .writer
        .write(&format!(").collect::<{collect_ty}>() }}"));
    if shared_result {
        emitter.writer.write("))");
    }
    Ok(())
}

/// The Rust numeric type a mapper result must be cast to, when the callback's
/// declared return type is a different number type than the result
/// collection's element cell.
fn mapper_widening_cast(
    emitter: &ExprEmitter<'_, '_>,
    callback: &HirExpression,
    result_ty: Option<TypeId>,
) -> Option<String> {
    let (Type::Array(result_elem) | Type::Set(result_elem)) =
        type_from_id(result_ty?, emitter.types)
    else {
        return None;
    };
    let Type::Func(sig) = type_from_id(callback.ty?, emitter.types) else {
        return None;
    };
    let is_number = |ty: TypeId| {
        matches!(
            type_from_id(ty, emitter.types),
            Type::Primitive(Primitive::Int | Primitive::Float) | Type::SizedNumeric(..)
        )
    };
    (sig.ret != result_elem && is_number(sig.ret) && is_number(result_elem))
        .then(|| crate::types::type_to_rust(emitter.codegen, result_elem, emitter.types))
}

fn write_set_operand_borrow(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write("&");
    emitter.generate_narrowed_use(operand)?;
    Ok(())
}

fn generate_copia_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    match entry.mir_kind {
        IntrinsicMirKind::HigherOrderFilter => {
            write_higher_order_filtrata(emitter, receiver, args, "HashSet<_>")?;
            return Ok(true);
        }
        IntrinsicMirKind::HigherOrderMap => {
            write_higher_order_map(emitter, receiver, args, "HashSet<_>", result_ty)?;
            return Ok(true);
        }
        _ => {}
    }
    let Some(op) = intrinsics::mir_collection_op(entry) else {
        return Ok(false);
    };
    match op {
        MirCollectionOp::Append => {
            emitter.generate_narrowed_use_mut(receiver)?;
            emitter.writer.write(".insert(");
            write_collection_element_as_type(emitter, &args[0].expr, elem_ty)?;
            emitter.writer.write(")");
        }
        MirCollectionOp::Contains => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".contains(&");
            write_collection_element_as_type(emitter, &args[0].expr, elem_ty)?;
            emitter.writer.write(")");
        }
        MirCollectionOp::Delete => {
            emitter.generate_narrowed_use_mut(receiver)?;
            emitter.writer.write(".remove(&");
            emitter.expr_as_type(&args[0].expr, elem_ty)?;
            emitter.writer.write(")");
        }
        MirCollectionOp::Length => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".len() as i64");
        }
        MirCollectionOp::IsEmpty => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".is_empty()");
        }
        MirCollectionOp::Union
        | MirCollectionOp::Intersection
        | MirCollectionOp::Difference
        | MirCollectionOp::SymmetricDifference => {
            if emitter.codegen.uses_shared_collection_handles() {
                emitter
                    .writer
                    .write("std::rc::Rc::new(std::cell::RefCell::new(");
            }
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(match op {
                MirCollectionOp::Union => ".union(",
                MirCollectionOp::Intersection => ".intersection(",
                MirCollectionOp::Difference => ".difference(",
                MirCollectionOp::SymmetricDifference => ".symmetric_difference(",
                _ => {
                    return Err(CodegenError {
                        message: "unsupported set operation reached Rust emission".to_owned(),
                        args: Vec::new(),
                    });
                }
            });
            write_set_operand_borrow(emitter, &args[0].expr)?;
            emitter.writer.write(").cloned().collect::<HashSet<_>>()");
            if emitter.codegen.uses_shared_collection_handles() {
                emitter.writer.write("))");
            }
        }
        MirCollectionOp::IsSubset | MirCollectionOp::IsSuperset => {
            emitter.generate_narrowed_use(receiver)?;
            emitter
                .writer
                .write(if matches!(op, MirCollectionOp::IsSubset) {
                    ".is_subset("
                } else {
                    ".is_superset("
                });
            write_set_operand_borrow(emitter, &args[0].expr)?;
            emitter.writer.write(")");
        }
        MirCollectionOp::IsStrictSubset | MirCollectionOp::IsStrictSuperset => {
            let (cmp, method) = if op == MirCollectionOp::IsStrictSubset {
                ("<", "is_subset")
            } else {
                (">", "is_superset")
            };
            emitter.writer.write(&format!(
                "(|__left: &std::collections::HashSet<_>, __right: &std::collections::HashSet<_>| __left.len() {cmp} __right.len() && __left.{method}(__right))("
            ));
            write_set_operand_borrow(emitter, receiver)?;
            emitter.writer.write(", ");
            write_set_operand_borrow(emitter, &args[0].expr)?;
            emitter.writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// The flat-buffer operand of `structa` / `structa_with_holes`, passed by
/// value. An intrinsic operand has no ownership-plan row, so a place read
/// (`flat` used again later) is cloned instead of moved out of its binding.
fn write_flat_data_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    data: &HirExpression,
) -> Result<(), CodegenError> {
    if let Some(list_ty) = data.ty {
        emitter.expr_as_type(data, list_ty)?;
    } else {
        emitter.expr(data)?;
    }
    let clones = match crate::expr::planned_clone_at(emitter.codegen, data.id)? {
        Some(planned) => planned,
        None => matches!(
            data.kind,
            HirExpressionKind::Path(_)
                | HirExpressionKind::Field(_, _)
                | HirExpressionKind::Index(_, _)
        ),
    };
    if clones {
        emitter.writer.write(".clone()");
    }
    Ok(())
}

/// Finish a tensor / sparsa call whose runtime result is
/// `Result<_, &'static str>`: an unrecovered failure is
/// `faber::trap::ok_static(recv)`, printing the runtime's own failure text.
pub(in crate::expr) fn write_tensor_result_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    label: &str,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::write_result_conversion_outcome_at(
        emitter,
        mark,
        None,
        label,
        ResultAbort::OkStatic,
    )
}

fn generate_char_classification(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    predicate: CharClassification,
) -> Result<bool, CodegenError> {
    let temp = emitter.codegen.temp_name('t', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&temp);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; ");
    match predicate {
        CharClassification::Digit => {
            emitter
                .writer
                .write("faber::char_classification::is_decimal_digit(");
            emitter.writer.write(&temp);
            emitter
                .writer
                .write(").unwrap_or_else(|error| panic!(\"{error}\"))");
        }
        CharClassification::Letter => {
            emitter.writer.write(&temp);
            emitter.writer.write(".is_alphabetic()");
        }
        CharClassification::Space => {
            emitter.writer.write(&temp);
            emitter.writer.write(".is_whitespace()");
        }
        CharClassification::Upper => {
            emitter.writer.write(&temp);
            emitter.writer.write(".is_uppercase()");
        }
        CharClassification::Lower => {
            emitter.writer.write(&temp);
            emitter.writer.write(".is_lowercase()");
        }
        CharClassification::Control => {
            emitter.writer.write(&temp);
            emitter.writer.write(".is_control()");
        }
        CharClassification::Ascii => {
            emitter.writer.write(&temp);
            emitter.writer.write(".is_ascii()");
        }
    }
    emitter.writer.write(" }");
    Ok(true)
}

/// Host SiLU uses the fused carrier method with the composed path's errors.
fn generate_tensor_silu(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Result<bool, CodegenError> {
    let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.writer.write("{ let ");
    emitter.writer.write(&recv_temp);
    emitter.writer.write(" = &");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("; ");
    emitter.writer.write(&recv_temp);
    emitter.writer.write(".silu() }");
    super::super::conversion_outcome::write_result_exact_err_outcome_at(emitter, mark, None)?;
    Ok(true)
}

/// Emit a lifted math function over a tensor as `convert_elements`.
///
/// `f32` elements compute in `f64` and round back, exactly as the MIR runner
/// stores them, so both lanes print the same digits. Integer `abs` follows the
/// range-typed scalar `abs`: a signed element becomes its unsigned twin
/// (`unsigned_abs`), an unsigned element is unchanged. Any other element
/// width has no Rust spelling here and fails closed.
fn generate_tensor_math(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    function: radix_types::MirMathFunction,
    elem_ty: TypeId,
) -> Result<(), CodegenError> {
    use radix_types::{MirMathFunction, NumericWidth};
    let not_yet = |what: &str| {
        CodegenError::not_yet(
            format!(
                "Rust tensor `{}` is not supported for {what} elements",
                function.name()
            ),
            Vec::new(),
        )
    };
    let element = type_from_id(elem_ty, emitter.types);
    let body = if is_float_type(&element) {
        let width = crate::float_cell::effective_width(emitter.types, elem_ty);
        let call = match function {
            MirMathFunction::Abs => "abs",
            MirMathFunction::Sqrt => "sqrt",
            MirMathFunction::Cbrt => "cbrt",
            MirMathFunction::Exp => "exp",
            MirMathFunction::Ln => "ln",
            MirMathFunction::Log10 => "log10",
            MirMathFunction::Sin => "sin",
            MirMathFunction::Cos => "cos",
            MirMathFunction::Tan => "tan",
            MirMathFunction::Asin => "asin",
            MirMathFunction::Acos => "acos",
            MirMathFunction::Atan => "atan",
            MirMathFunction::Sinh => "sinh",
            MirMathFunction::Cosh => "cosh",
            MirMathFunction::Tanh => "tanh",
            MirMathFunction::Asinh => "asinh",
            MirMathFunction::Acosh => "acosh",
            MirMathFunction::Atanh => "atanh",
            MirMathFunction::Exp2 => "exp2",
            MirMathFunction::Log2 => "log2",
            MirMathFunction::Expm1 => "exp_m1",
            MirMathFunction::Log1p => "ln_1p",
            MirMathFunction::Rsqrt => "sqrt",
            MirMathFunction::Sign => "signum",
            MirMathFunction::Floor => "floor",
            MirMathFunction::Ceiling => "ceil",
            MirMathFunction::Round => "round_ties_even",
            MirMathFunction::Truncate => "trunc",
        };
        match (function, width) {
            (MirMathFunction::Rsqrt, Some(NumericWidth::F64)) => "(1.0 / x.sqrt())".to_owned(),
            (MirMathFunction::Rsqrt, Some(NumericWidth::F32)) => {
                "((1.0f64 / (x as f64).sqrt()) as f32)".to_owned()
            }
            (_, Some(NumericWidth::F64)) => format!("x.{call}()"),
            (_, Some(NumericWidth::F32)) => format!("((x as f64).{call}() as f32)"),
            _ => return Err(not_yet("this float width")),
        }
    } else if function == MirMathFunction::Abs {
        match radix_types::numeric_width::numerus_integer_width(emitter.types, elem_ty) {
            Some(width) if width.is_signed_int() => "x.unsigned_abs()".to_owned(),
            Some(_) => "x".to_owned(),
            // Decimal carriers keep their type; the carrier is a signed integer.
            None => "x.abs()".to_owned(),
        }
    } else {
        return Err(not_yet("non-float"));
    };
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(".convert_elements(|x| ");
    emitter.writer.write(&body);
    emitter.writer.write(")");
    write_tensor_result_outcome(
        emitter,
        mark,
        crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
    )
}

/// Host-Rust spelling of the logistic activation over a tensor: the same
/// composed identity as the MIR lane, applied once per element, with an `f32`
/// element rounded at each step.
fn generate_tensor_sigmoid(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    elem_ty: TypeId,
) -> Result<bool, CodegenError> {
    use radix_types::NumericWidth;
    let element = type_from_id(elem_ty, emitter.types);
    let body = if is_float_type(&element) {
        match crate::float_cell::effective_width(emitter.types, elem_ty) {
            Some(NumericWidth::F64) => "0.5 * (1.0 + (x * 0.5).tanh())".to_owned(),
            Some(NumericWidth::F32) => {
                "0.5f32 * (1.0f32 + (((x * 0.5f32) as f64).tanh() as f32))".to_owned()
            }
            _ => {
                return Err(CodegenError::not_yet(
                    "Rust tensor `sigmoid` is not supported for this float width",
                    Vec::new(),
                ));
            }
        }
    } else {
        return Err(CodegenError::not_yet(
            "Rust tensor `sigmoid` is not supported for non-float elements",
            Vec::new(),
        ));
    };
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(".convert_elements(|x| ");
    emitter.writer.write(&body);
    emitter.writer.write(")");
    write_tensor_result_outcome(
        emitter,
        mark,
        crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
    )?;
    Ok(true)
}

/// Emit a built-in math function on a scalar float (`x.sqrt()`, `x.sin()`).
///
/// `f32` computes in `f64` and rounds back, exactly as the MIR runner stores
/// the result, so both lanes print the same digits. The std `f64` functions
/// are IEEE: a domain miss is NaN and an overflow is infinity, nothing traps.
/// A float width with no Rust spelling here fails closed.
fn generate_scalar_math(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    function: radix_types::MirMathFunction,
    receiver_ty: &Type,
) -> Result<(), CodegenError> {
    use radix_types::NumericWidth;
    let width = match receiver_ty {
        Type::Primitive(Primitive::Float) => Some(NumericWidth::F64),
        // A policy-float cell computes at its bare width (ruling 2026-11-25).
        Type::PolicyFloat(_, width)
        | Type::RangedFloat { width, .. }
        | Type::SizedNumeric(Primitive::Float, width) => Some(*width),
        _ => None,
    };
    if function == radix_types::MirMathFunction::Rsqrt {
        // The std has no reciprocal-root method; compose it the way the MIR
        // runner does, staying IEEE for zero (infinity) and negatives (NaN).
        return match width {
            Some(NumericWidth::F64) => {
                emitter.writer.write("(1.0 / (");
                write_float_method_receiver(emitter, receiver, receiver_ty)?;
                emitter.writer.write(".sqrt()))");
                Ok(())
            }
            Some(NumericWidth::F32) => {
                emitter.writer.write("((1.0f64 / ((");
                write_float_method_receiver(emitter, receiver, receiver_ty)?;
                emitter.writer.write(" as f64).sqrt())) as f32)");
                Ok(())
            }
            _ => Err(CodegenError::not_yet(
                "Rust scalar `rsqrt` is not supported for this float width",
                Vec::new(),
            )),
        };
    }
    let call = match function {
        radix_types::MirMathFunction::Expm1 => "exp_m1",
        radix_types::MirMathFunction::Log1p => "ln_1p",
        radix_types::MirMathFunction::Sign => "signum",
        radix_types::MirMathFunction::Ceiling => "ceil",
        radix_types::MirMathFunction::Round => "round_ties_even",
        radix_types::MirMathFunction::Truncate => "trunc",
        other => other.name(),
    };
    match width {
        Some(NumericWidth::F64) => {
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(".");
            emitter.writer.write(call);
            emitter.writer.write("()");
        }
        Some(NumericWidth::F32) => {
            emitter.writer.write("((");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" as f64).");
            emitter.writer.write(call);
            emitter.writer.write("() as f32)");
        }
        _ => {
            return Err(CodegenError::not_yet(
                format!("Rust scalar `{call}` is not supported for this float width"),
                vec![DiagnosticArg::new(
                    "issue",
                    "rust_scalar_math_width_unsupported",
                )],
            ));
        }
    }
    Ok(())
}

/// Evaluate once in f64 and round the members, not the receiver's argument to libm.
fn generate_scalar_sincos(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
) -> Result<(), CodegenError> {
    use radix_codegen_shared::runtime_api::{FLOAT_SINCOS, FLOAT_SINCOS_BF16, FLOAT_SINCOS_F16};
    use radix_types::NumericWidth;
    let (helper, narrow) = match receiver_ty {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => (&FLOAT_SINCOS, false),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => (&FLOAT_SINCOS, true),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => (&FLOAT_SINCOS_F16, false),
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => (&FLOAT_SINCOS_BF16, false),
        _ => {
            return Err(CodegenError::not_yet(
                "Rust scalar `sincos` is not supported for this float width",
                Vec::new(),
            ));
        }
    };
    if narrow {
        emitter.writer.write("{ let (fac_sine, fac_cosine) = ");
    }
    emitter
        .writer
        .write(&crate::runtime_spelling::runtime_item(helper)?);
    emitter.writer.write("((");
    write_float_method_receiver(emitter, receiver, receiver_ty)?;
    emitter.writer.write(") as f64)");
    if narrow {
        emitter
            .writer
            .write("; (fac_sine as f32, fac_cosine as f32) }");
    }
    Ok(())
}

/// `y.atan2(x)` / `y.hypot(x)` as Rust's `f64::atan2` / `f64::hypot`; an `f32`
/// pair computes in f64 and rounds back, as the runner stores the result.
fn generate_scalar_atan2(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
    target_ty: TypeId,
    args: &[HirCallArg],
    name: &str,
) -> Result<(), CodegenError> {
    use radix_types::NumericWidth;
    let [x] = args else {
        return Err(CodegenError {
            message: format!("Rust `{name}` takes one argument"),
            args: Vec::new(),
        });
    };
    let width = match receiver_ty {
        Type::Primitive(Primitive::Float) => Some(NumericWidth::F64),
        // A policy-float cell computes at its bare width (ruling 2026-11-25).
        Type::PolicyFloat(_, width)
        | Type::RangedFloat { width, .. }
        | Type::SizedNumeric(Primitive::Float, width) => Some(*width),
        _ => None,
    };
    match width {
        Some(NumericWidth::F64) => {
            write_float_method_receiver(emitter, receiver, receiver_ty)?;
            emitter.writer.write(".");
            emitter.writer.write(name);
            emitter.writer.write("(");
            emitter.expr_as_type(&x.expr, target_ty)?;
            emitter.writer.write(")");
        }
        Some(NumericWidth::F32) => {
            emitter.writer.write("((");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(" as f64).");
            emitter.writer.write(name);
            emitter.writer.write("((");
            emitter.expr_as_type(&x.expr, target_ty)?;
            emitter.writer.write(") as f64) as f32)");
        }
        _ => {
            return Err(CodegenError::not_yet(
                format!("Rust scalar `{name}` is not supported for this float width"),
                Vec::new(),
            ));
        }
    }
    Ok(())
}

/// Emit a float receiver for a Rust method call. A bare float literal has no
/// concrete type for a method call (E0689), so it is cast to the receiver's
/// own width; any other receiver is emitted as is.
pub(super) fn write_float_method_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
) -> Result<(), CodegenError> {
    use radix_types::NumericWidth;
    // Decimal widths emit a scaled integer carrier, not a float literal.
    let width = match receiver_ty {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::PolicyFloat(_, NumericWidth::F64)
        | Type::RangedFloat {
            width: NumericWidth::F64,
            ..
        } => Some("f64"),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        | Type::PolicyFloat(_, NumericWidth::F32)
        | Type::RangedFloat {
            width: NumericWidth::F32,
            ..
        } => Some("f32"),
        _ => None,
    }
    .filter(|_| is_float_literal(receiver));
    if width.is_some() {
        emitter.writer.write("(");
    }
    emitter.generate_narrowed_use(receiver)?;
    if let Some(width) = width {
        emitter.writer.write(" as ");
        emitter.writer.write(width);
        emitter.writer.write(")");
    }
    Ok(())
}

/// Whether `expr` is a float literal, possibly negated.
fn is_float_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => true,
        HirExpressionKind::Unary(_, inner) => is_float_literal(inner),
        _ => false,
    }
}

/// Emit a tensor or sparsa `shape()` list.
///
/// A receiver of static rank types the call as the bounded
/// `lista<numerus, magnitudo R>`, which Rust spells `faber::ListaN<i64, R>`, while the
/// runtime `magnitudines()` returns `Vec<i64>`; the bounded form loads the
/// rank-sized vector into the carrier. The rank equals the capacity, so the
/// load cannot overflow.
pub(super) fn write_shape_list(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let bounded = result_ty.and_then(|ty| match type_from_id(ty, emitter.types) {
        Type::BoundedArray { element, capacity } => Some((element, capacity)),
        _ => None,
    });
    let Some((element, capacity)) = bounded else {
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write(".magnitudines()");
        return Ok(());
    };
    let element_text = type_to_rust(emitter.codegen, element, emitter.types);
    let capacity_text =
        crate::figura::format_figura(capacity, emitter.types, emitter.codegen.interner());
    let mark = ReceiverMark::here(emitter.writer);
    emitter.writer.write(&format!(
        "faber::ListaN::<{element_text}, {capacity_text}>::try_from_vec("
    ));
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(".magnitudines())");
    wrap_ok(emitter.writer, mark, "tensor shape exceeds its static rank");
    Ok(())
}

fn generate_tensor_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    args: &[HirCallArg],
    softmax_policy: Option<super::tensor_policy::PolicyPick>,
    result_dropped: bool,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    if matches!(entry.mir_kind, IntrinsicMirKind::TensorEdgePolicy) {
        return Err(CodegenError {
            message: "tensor edge resolution requires its resolved policy type argument".to_owned(),
            args: Vec::new(),
        });
    }
    if entry.id() == Some(IntrinsicId::Silu) {
        return generate_tensor_silu(emitter, receiver);
    }
    if entry.id() == Some(IntrinsicId::Sigmoid) {
        return generate_tensor_sigmoid(emitter, receiver, elem_ty);
    }
    let elem_rust =
        super::super::super::types::type_to_rust(emitter.codegen, elem_ty, emitter.types);
    // A bit-packed tensor reads and writes through the element's native
    // carrier; the accessors pin it at the call.
    let packed = crate::types::packed_tensor_element_width(elem_ty, emitter.types);
    let packed_carrier = packed.map(|(_, carrier)| carrier);
    let Some(op) = intrinsics::mir_collection_op(entry) else {
        return Ok(false);
    };
    match op {
        MirCollectionOp::Length => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".longitudo()");
        }
        MirCollectionOp::TensorRank => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".rank()");
        }
        MirCollectionOp::TensorNorm => {
            // Q-X1: `sqrt(sum x²)` over the logical elements, accumulated in
            // f64 and cast to the element carrier (an integer element
            // truncates), the same arithmetic as the MIR runner.
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let flat = format!("{recv_temp}_flat");
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&flat);
            emitter.writer.write(" = ");
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write(&recv_temp);
            emitter
                .writer
                .write(&crate::types::packed_planata(elem_ty, emitter.types));
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
            )?;
            emitter.writer.write("; ");
            emitter.writer.write(&flat);
            emitter
                .writer
                .write(".iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt() as ");
            emitter.writer.write(&elem_rust);
            emitter.writer.write(" }");
        }
        MirCollectionOp::TensorShape => {
            write_shape_list(emitter, receiver, result_ty)?;
        }
        MirCollectionOp::TensorReshape => {
            // WHY: runtime `forma` returns `Result<_, &'static str>` on shape
            // mismatch. Route through the conversion outcome ladder so a `fac`/`cape`
            // or failable context recovers/propagates instead of bare-aborting.
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            let has_hole = hir_shape_argument_has_hole(&args[0].expr);
            // The bit-packed carrier spells its zero-copy reshape in English;
            // the dense carrier keeps its contract name.
            match packed_carrier {
                Some(_) => emitter.writer.write(if has_hole {
                    ".reshape_with_holes("
                } else {
                    ".reshape(&"
                }),
                None => emitter.writer.write(if has_hole {
                    ".forma_with_holes("
                } else {
                    ".forma(&"
                }),
            }
            if has_hole {
                write_optional_shape_argument(emitter, &args[0].expr)?;
            } else {
                write_list_i64_arg(emitter, &args[0].expr)?;
            }
            emitter.writer.write(")");
            write_tensor_result_outcome(
                emitter,
                mark,
                if has_hole {
                    crate::runtime_contract_tensor::ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED
                } else {
                    crate::runtime_contract_tensor::ERR_FORMA_RESHAPE_COUNT
                },
            )?;
        }
        MirCollectionOp::TensorGet => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            match packed_carrier {
                Some(carrier) => emitter
                    .writer
                    .write(&format!(".accipe_checked::<{carrier}>(&")),
                None => emitter.writer.write(".accipe_checked(&"),
            }
            write_tensor_or_matrix_coordinate_list(emitter, &args[0].expr)?;
            // WHY: the runtime keeps the `Option` layer (`Result<Option<T>>`)
            // so its shape matches `accipe`; the Faber call yields the plain
            // element (K11-b), so fold the (never-`None`) layer into the same
            // text error before the outcome ladder. No consumer re-unwraps.
            emitter.writer.write(").and_then(|value| value.ok_or(");
            emitter.writer.write(&format!(
                "{:?}",
                crate::runtime_contract_tensor::ERR_ACCIPE_INVALID_INDEX
            ));
            emitter.writer.write("))");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_ACCIPE_INVALID_INDEX,
            )?;
        }
        MirCollectionOp::TensorSet => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use_mut(receiver)?;
            match packed_carrier {
                Some(carrier) => emitter.writer.write(&format!(".ponde::<{carrier}>(&")),
                None => emitter.writer.write(".ponde(&"),
            }
            write_list_i64_arg(emitter, &args[0].expr)?;
            emitter.writer.write(", ");
            emitter.expr_as_type(&args[1].expr, elem_ty)?;
            emitter.writer.write(")");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_PONDE_INVALID_INDEX,
            )?;
        }
        MirCollectionOp::TensorFill => {
            // WHY: the runtime `reple` mutates its receiver in place and
            // returns `()`, while the intrinsic's semantic result is a filled
            // tensor (SameAsReceiver). When the call value is dropped the
            // in-place call is the mutation statement; when it is bound/used
            // (e.g. shape-generic `sit x ← t.reple(v)`), fill a fresh clone
            // and yield it — mirroring the `AppendImmutable` list pattern.
            // `reple` is fallible (an edge view is read-only): the `Result`
            // goes through the outcome ladder like the other tensor writes.
            if result_dropped {
                let mark =
                    super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
                emitter.generate_narrowed_use(receiver)?;
                if let Some((_, carrier)) = packed {
                    emitter.writer.write(&format!(".reple::<{carrier}>("));
                } else {
                    emitter.writer.write(".reple(");
                }
                emitter.expr_as_type(&args[0].expr, elem_ty)?;
                emitter.writer.write(")");
                write_tensor_result_outcome(
                    emitter,
                    mark,
                    crate::runtime_contract_tensor::ERR_TENSOR_EDGE_READ_ONLY,
                )?;
            } else {
                // WHY: a bound fill must not alias its receiver — the
                // runtime `Tensor::clone` shares the flat storage, so
                // repling a clone overwrites the source. Build a fresh
                // tensor of the receiver's own shape instead; the
                // dropped-result statement form above stays the in-place
                // mutation. `crea` is fallible (negative extent/overflow),
                // so the same outcome ladder applies.
                let mark =
                    super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
                if let Some((bits, carrier)) = packed {
                    emitter.writer.write(&format!(
                        "faber::TensorPacked::crea::<{carrier}>({bits}_u8, &"
                    ));
                } else {
                    emitter.writer.write("faber::Tensor::<");
                    emitter.writer.write(&elem_rust);
                    emitter.writer.write(">::crea(&");
                }
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".magnitudines(), ");
                emitter.expr_as_type(&args[0].expr, elem_ty)?;
                emitter.writer.write(")");
                write_tensor_result_outcome(
                    emitter,
                    mark,
                    crate::runtime_contract_tensor::ERR_CREA_INVALID_SHAPE,
                )?;
            }
        }
        MirCollectionOp::TensorCreate => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            if let Some((bits, carrier)) = packed {
                emitter.writer.write(&format!(
                    "faber::TensorPacked::crea::<{carrier}>({bits}_u8, &"
                ));
            } else {
                emitter.writer.write("faber::Tensor::<");
                emitter.writer.write(&elem_rust);
                emitter.writer.write(">::crea(&");
            }
            if hir_shape_argument_has_hole(&args[1].expr) {
                write_shape_argument_with_result_witness(
                    emitter,
                    &args[1].expr,
                    result_ty,
                    receiver,
                    None,
                )?;
            } else {
                write_list_i64_arg(emitter, &args[1].expr)?;
            }
            emitter.writer.write(", ");
            emitter.expr_as_type(&args[0].expr, elem_ty)?;
            emitter.writer.write(")");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_CREA_INVALID_SHAPE,
            )?;
        }
        MirCollectionOp::TensorFromFlat => {
            // WHY: runtime `structa` returns `Result<_, &'static str>` when the
            // flat element count does not match the supplied shape. Use the
            // outcome ladder (propagate in failable context, labeled expect
            // otherwise) rather than `unwrap()` so mismatch is recoverable.
            // AEU-5 Route C: a trailing third operand is the dead-slot fill;
            // the flat prefix is padded with that real value up to the shape
            // product instead of failing the exact-count contract.
            let has_hole = hir_shape_argument_has_hole(&args[1].expr);
            if let Some(fill) = args.get(2) {
                let data_temp = emitter.codegen.temp_name('t', args[0].expr.id.0);
                emitter.writer.write("{ let mut ");
                emitter.writer.write(&data_temp);
                emitter.writer.write(" = ");
                emitter.expr(&args[0].expr)?;
                emitter.writer.write(".to_vec(); let ");
                emitter.writer.write(&data_temp);
                emitter.writer.write("_shape = ");
                if has_hole {
                    write_shape_argument_with_result_witness(
                        emitter,
                        &args[1].expr,
                        result_ty,
                        receiver,
                        None,
                    )?;
                } else {
                    write_list_i64_arg(emitter, &args[1].expr)?;
                }
                emitter.writer.write("; let ");
                emitter.writer.write(&data_temp);
                // WHY: the padding count feeds `Vec::resize` before the
                // constructor validates the shape. An unchecked `d as usize`
                // on a negative run-time extent (for example an affine
                // `n - 5` with `n = 2`) wraps to a huge capacity and
                // allocates there instead of reaching the count failure.
                // Mirror the bytes runtime-shape guard: a negative or
                // overflowing extent folds to 0, and the constructor then
                // reports the shape mismatch through the ordinary failure arm.
                emitter.writer.write("_total: usize = ");
                emitter.writer.write(&data_temp);
                emitter.writer.write(
                    "_shape.iter().try_fold(1usize, |acc, &d| usize::try_from(d).ok().and_then(|d| acc.checked_mul(d))).unwrap_or(0); ",
                );
                emitter.writer.write(&data_temp);
                emitter.writer.write(".resize(");
                emitter.writer.write(&data_temp);
                emitter.writer.write("_total, ");
                emitter.expr(&fill.expr)?;
                emitter.writer.write("); ");
                let mark =
                    super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
                if let Some((bits, carrier)) = packed {
                    // The resize already pinned the flat count to the shape
                    // product, so `from_flat` keeps `structa`'s contract.
                    emitter.writer.write(&format!(
                        "faber::TensorPacked::from_flat::<{carrier}>({bits}_u8, &"
                    ));
                    emitter.writer.write(&data_temp);
                    emitter.writer.write(", &");
                    emitter.writer.write(&data_temp);
                } else {
                    emitter.writer.write("faber::Tensor::<");
                    emitter.writer.write(&elem_rust);
                    emitter.writer.write(">::structa(");
                    emitter.writer.write(&data_temp);
                    emitter.writer.write(", &");
                    emitter.writer.write(&data_temp);
                }
                emitter.writer.write("_shape)");
                write_tensor_result_outcome(
                    emitter,
                    mark,
                    if has_hole {
                        crate::runtime_contract_tensor::ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED
                    } else {
                        crate::list_tensor_conversion::LIST_TO_TENSOR_STRUCTURE_COUNT_MSG
                    },
                )?;
                emitter.writer.write(" }");
            } else if has_hole {
                let mark =
                    super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
                if let Some((bits, carrier)) = packed {
                    emitter.writer.write(&format!(
                        "faber::TensorPacked::from_flat_with_holes::<{carrier}>({bits}_u8, &("
                    ));
                    write_flat_data_arg(emitter, &args[0].expr)?;
                    emitter.writer.write("), ");
                } else {
                    emitter.writer.write("faber::Tensor::<");
                    emitter.writer.write(&elem_rust);
                    emitter.writer.write(">::structa_with_holes(");
                    write_flat_data_arg(emitter, &args[0].expr)?;
                    emitter.writer.write(", ");
                }
                write_optional_shape_argument(emitter, &args[1].expr)?;
                emitter.writer.write(")");
                write_tensor_result_outcome(
                    emitter,
                    mark,
                    crate::runtime_contract_tensor::ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED,
                )?;
            } else {
                let mark =
                    super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
                if let Some((bits, carrier)) = packed {
                    emitter.writer.write(&format!(
                        "faber::TensorPacked::from_flat::<{carrier}>({bits}_u8, &("
                    ));
                    write_flat_data_arg(emitter, &args[0].expr)?;
                    emitter.writer.write("), &");
                } else {
                    emitter.writer.write("faber::Tensor::<");
                    emitter.writer.write(&elem_rust);
                    emitter.writer.write(">::structa(");
                    write_flat_data_arg(emitter, &args[0].expr)?;
                    emitter.writer.write(", &");
                }
                write_list_i64_arg(emitter, &args[1].expr)?;
                emitter.writer.write(")");
                write_tensor_result_outcome(
                    emitter,
                    mark,
                    crate::list_tensor_conversion::LIST_TO_TENSOR_STRUCTURE_COUNT_MSG,
                )?;
            }
        }
        MirCollectionOp::TensorFlatten => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter
                .writer
                .write(&crate::types::packed_planata(elem_ty, emitter.types));
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
            )?;
        }
        MirCollectionOp::TensorMaterialize => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".materialize()");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_MATERIALIZE_UNRESOLVED,
            )?;
        }
        MirCollectionOp::TensorSlice => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(if args.len() == 3 {
                ".sectio_strided("
            } else {
                ".sectio("
            });
            emitter.expr_unwrapped(&args[0].expr)?;
            emitter.writer.write(", ");
            emitter.expr_unwrapped(&args[1].expr)?;
            if let Some(step) = args.get(2) {
                emitter.writer.write(", ");
                emitter.expr_unwrapped(&step.expr)?;
            }
            emitter.writer.write(")");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_SECTIO_INVALID_SLICE_BOUNDS,
            )?;
        }
        MirCollectionOp::TensorExpand => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            if hir_shape_argument_has_hole(&args[0].expr) {
                let result_shape = result_ty.and_then(|ty| tensor_shape_index(ty, emitter.types));
                let needs_receiver_temp = result_shape.is_some_and(|shape| {
                    shape_dimensions(shape, emitter.types).is_some_and(|dims| {
                        dims.iter().any(|dim| {
                            matches!(
                                emitter.types.get_index(*dim),
                                radix_types::IndexExpr::Runtime(
                                    radix_types::RuntimeExtentId::ExpressionAxis { expression, .. }
                                ) if *expression == receiver.id.0
                            )
                        })
                    })
                });
                let receiver_temp =
                    needs_receiver_temp.then(|| radix_codegen_shared::hygiene::temp(receiver.id.0));
                if let Some(temp) = receiver_temp.as_deref() {
                    emitter.writer.write("{ let ");
                    emitter.writer.write(temp);
                    emitter.writer.write(" = &");
                    emitter.generate_narrowed_use(receiver)?;
                    emitter.writer.write("; ");
                    emitter.writer.write(temp);
                } else {
                    emitter.generate_narrowed_use(receiver)?;
                }
                emitter.writer.write(".expanded_with_witness(");
                write_optional_shape_argument(emitter, &args[0].expr)?;
                emitter.writer.write(", ");
                write_result_shape_witness(emitter, result_ty, receiver, receiver_temp.as_deref())?;
                emitter.writer.write(")");
                if receiver_temp.is_some() {
                    emitter.writer.write(" }");
                }
            } else {
                emitter.generate_narrowed_use(receiver)?;
                emitter.writer.write(".expanded(&");
                write_list_i64_arg(emitter, &args[0].expr)?;
                emitter.writer.write(")");
            }
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_BROADCAST_SHAPE,
            )?;
        }
        MirCollectionOp::TensorShift => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".shift(&");
            write_list_i64_arg(emitter, &args[0].expr)?;
            emitter.writer.write(")");
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_RANK_MISMATCH,
            )?;
        }
        // WHY: elementwise broadcast arithmetic lowers to recoverable
        // `faber::Tensor` kernels. The receiver is bound once so any
        // side-effecting receiver expression evaluates exactly once and the
        // borrow checker is satisfied across the argument emission.
        // ER-16: Latin `addita_bias` registers as TensorAdd and therefore
        // emits `.addita` plus this Result ladder — no runtime alias.
        MirCollectionOp::TensorAdd
        | MirCollectionOp::TensorSub
        | MirCollectionOp::TensorMul
        | MirCollectionOp::TensorDiv => {
            let method_name = match op {
                MirCollectionOp::TensorAdd => "addita",
                MirCollectionOp::TensorSub => "subtrahe",
                MirCollectionOp::TensorMul => "multiplica",
                MirCollectionOp::TensorDiv => "divide",
                _ => {
                    return Err(CodegenError {
                        message:
                            "tensor arithmetic intrinsic called with non-arithmetic collection op"
                                .to_owned(),
                        args: Vec::new(),
                    });
                }
            };
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(".");
            emitter.writer.write(method_name);
            emitter.writer.write("(&(");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write(")) }");
            super::super::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        // WHY: typecheck proves static rank-2 contractions, but externally
        // constructed tensors can still carry invalid runtime shapes. Route
        // through the tensor result outcome path instead of assuming infallible
        // runtime assertions. The shared selector keeps bounded integer cells
        // exact and reserves parallel contraction for concrete float cells.
        MirCollectionOp::TensorMatMul => {
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let method = super::super::ops::tensor_matmul_method(elem_ty, emitter.types);
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(".");
            emitter.writer.write(method);
            emitter.writer.write("(&(");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write(")) }");
            super::super::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        // WHY: the runtime carrier uses English names (`transpose_rank2`,
        // `softmax`, `layernorm`). Passing the Latin stems through produces
        // E0599. Same Result unwrap/`?` ladder as `matmul`.
        MirCollectionOp::TensorTranspose => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".transpose_rank2()");
            super::super::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        MirCollectionOp::TensorSoftmax => {
            super::tensor_policy::generate_tensor_softmax(emitter, receiver, softmax_policy)?;
        }
        // ER-21: runtime `gelu` returns `Result<Tensor, &'static str>`. Same
        // unary Result unwrap/`?` ladder as softmax. Do not add a Latin alias.
        MirCollectionOp::TensorGelu => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".gelu()");
            super::super::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        MirCollectionOp::TensorLayerNorm => {
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(".layernorm(");
            emitter.expr_unwrapped(&args[0].expr)?;
            emitter.writer.write(", ");
            emitter.expr_as_type(&args[1].expr, elem_ty)?;
            if args.len() >= 3 {
                emitter.writer.write(", Some(&(");
                emitter.expr(&args[2].expr)?;
                emitter.writer.write("))");
            } else {
                emitter.writer.write(", None");
            }
            if args.len() >= 4 {
                emitter.writer.write(", Some(&(");
                emitter.expr(&args[3].expr)?;
                emitter.writer.write("))");
            } else {
                emitter.writer.write(", None");
            }
            emitter.writer.write(") }");
            super::super::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        // WHY: the runtime Tensor has no `rms_norm` method, so the LAST-axis
        // RMSNorm row walk is emitted inline (same contract as the runner's
        // tensor_rms_norm): per row, mean(x²) over the row, scale =
        // 1/sqrt(mean+ε), y = x·scale·γ[col]. Construction uses the
        // Result-returning `structa` with `expect`, matching the swiglu
        // wrapper pattern. MIR layout: [receiver, axis const, epsilon,
        // gamma] — the axis is validated LAST by the typechecker contract.
        MirCollectionOp::TensorRmsNorm => {
            let recv = emitter.codegen.temp_name('t', receiver.id.0);
            let shape = format!("{recv}_rms_shape");
            let cols = format!("{recv}_rms_cols");
            let eps = format!("{recv}_rms_eps");
            let flat = format!("{recv}_rms_flat");
            let gflat = format!("{recv}_rms_gamma");
            let out = format!("{recv}_rms_out");
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&eps);
            emitter.writer.write(" = ");
            emitter.expr_as_type(&args[1].expr, elem_ty)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&shape);
            emitter.writer.write(" = ");
            emitter.writer.write(&recv);
            emitter.writer.write(".magnitudines(); let ");
            emitter.writer.write(&cols);
            emitter.writer.write(" = *");
            emitter.writer.write(&shape);
            emitter.writer.write(".last().unwrap_or(&1); let ");
            emitter.writer.write(&flat);
            emitter.writer.write(" = ");
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write(&recv);
            emitter
                .writer
                .write(&crate::types::packed_planata(elem_ty, emitter.types));
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
            )?;
            emitter.writer.write("; let ");
            emitter.writer.write(&gflat);
            emitter.writer.write(" = ");
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            let gamma_ty = args[2].expr.ty.ok_or_else(|| CodegenError {
                message: "rms_norm gamma has no checked tensor type".to_owned(),
                args: Vec::new(),
            })?;
            let mut gamma_ty = type_from_id(gamma_ty, emitter.types);
            while let Type::Ref(_, inner) = gamma_ty {
                gamma_ty = type_from_id(inner, emitter.types);
            }
            let Type::Tensor(gamma_elem, _) = gamma_ty else {
                return Err(CodegenError {
                    message: "rms_norm gamma has no checked tensor element type".to_owned(),
                    args: Vec::new(),
                });
            };
            emitter.generate_narrowed_use(&args[2].expr)?;
            emitter
                .writer
                .write(&crate::types::packed_planata(gamma_elem, emitter.types));
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
            )?;
            emitter.writer.write("; let mut ");
            emitter.writer.write(&out);
            emitter.writer.write(": Vec<f32> = Vec::with_capacity(");
            emitter.writer.write(&recv);
            emitter.writer.write(".element_count()); for row in 0..(");
            emitter.writer.write(&recv);
            emitter.writer.write(".element_count() as i64 / ");
            emitter.writer.write(&cols);
            emitter
                .writer
                .write(") { let mut sumsq: f32 = 0.0; for j in 0..");
            emitter.writer.write(&cols);
            emitter.writer.write(" { let v: f32 = ");
            emitter.writer.write(&flat);
            emitter.writer.write("[(row * ");
            emitter.writer.write(&cols);
            emitter.writer.write(
                " + j) as usize]; sumsq = sumsq + (v * v); } let scale: f32 = 1.0 / (sumsq / ",
            );
            emitter.writer.write(&cols);
            emitter.writer.write(" as f32 + ");
            emitter.writer.write(&eps);
            emitter.writer.write(").sqrt(); for j in 0..");
            emitter.writer.write(&cols);
            emitter.writer.write(" { let v: f32 = ");
            emitter.writer.write(&flat);
            emitter.writer.write("[(row * ");
            emitter.writer.write(&cols);
            emitter.writer.write(" + j) as usize]; ");
            emitter.writer.write(&out);
            emitter.writer.write(".push(v * scale * ");
            emitter.writer.write(&gflat);
            emitter.writer.write("[j as usize]); } } ");
            let structa_mark = ReceiverMark::here(emitter.writer);
            emitter.writer.write("faber::Tensor::<f32>::structa(");
            emitter.writer.write(&out);
            emitter.writer.write(", &");
            emitter.writer.write(&shape);
            emitter.writer.write(")");
            wrap_ok_static(emitter.writer, structa_mark);
            emitter.writer.write(" }");
        }
        // K5 (rule 15): the lifted built-in math functions. `convert_elements`
        // preserves shape and never fails, so IEEE results (NaN on a domain
        // miss, infinity on overflow) match the runner. The carrier's own
        // `sqrt`/`exp` reject non-finite input and are not used here.
        MirCollectionOp::TensorMath(function) => {
            generate_tensor_math(emitter, receiver, function, elem_ty)?;
        }
        MirCollectionOp::TensorNeg => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".neg()");
            super::super::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        // WHY: this carrier fold is the fallback for a float element, a
        // modular word, and a const item (the exact pipeline bails in a const
        // item). A bounded integer tensor sum does not reach here: it runs
        // through the exact pipeline (`collection_sum_cap` -> `summa_exacta`,
        // unit 3c2e2acf-3), which keeps the partials in `i128` and narrows once
        // at the consumer store.
        MirCollectionOp::Sum => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            if let Some((_, carrier)) = packed {
                emitter.writer.write(&format!(
                    ".summa_exacta().map(faber::exact::fit::<{carrier}>)"
                ));
            } else {
                emitter.writer.write(".summa()");
            }
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
            )?;
        }
        // SCR-09M-c: elementwise clamp twins on the tensor carrier —
        // `maximus(k)` lifts every element to at least `k`, `minimus(k)`
        // caps it at `k`; shape is preserved by `convert_elements`.
        MirCollectionOp::Maximum | MirCollectionOp::Minimum => {
            let rust_method = match op {
                MirCollectionOp::Maximum => "max",
                _ => "min",
            };
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let bound = format!("{recv_temp}_clamp_bound");
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&bound);
            write_float_binding_type(emitter, elem_ty);
            emitter.writer.write(" = ");
            emitter.expr_as_type(&args[0].expr, elem_ty)?;
            emitter.writer.write("; ");
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write(&recv_temp);
            if is_float_type(&type_from_id(elem_ty, emitter.types)) {
                emitter.writer.write(".convert_elements(|x| { ");
                emitter.writer.write(&ieee_extremum_body(
                    matches!(op, MirCollectionOp::Maximum),
                    "x",
                    &bound,
                ));
                emitter.writer.write(" })");
            } else {
                emitter.writer.write(".convert_elements(|x| x.");
                emitter.writer.write(rust_method);
                emitter.writer.write("(");
                emitter.writer.write(&bound);
                emitter.writer.write("))");
            }
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
            )?;
            emitter.writer.write(" }");
        }
        // WHY: `media` reduces to a float (f64 for integer, matching width for
        // float) to dodge integer division. Sum in the target float type so a
        // large integer tensor whose mean is representable does not overflow.
        MirCollectionOp::TensorMean => {
            // WHY: typecheck's numeric-element gate guarantees a width here;
            // fall back to f64 (the integer-family media dtype) rather than panic
            // if a future regression ever reaches codegen with a non-numeric element.
            let media_width =
                radix_types::numeric_width::tensor_media_width(emitter.types, elem_ty)
                    .unwrap_or(radix_types::NumericWidth::F64);
            let float_rust = media_width.rust_type();
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let acc = emitter.codegen.temp_name('c', receiver.id.0);
            let flat = format!("{acc}_flat");
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&flat);
            emitter.writer.write(" = ");
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write(&recv_temp);
            emitter
                .writer
                .write(&crate::types::packed_planata(elem_ty, emitter.types));
            write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
            )?;
            emitter.writer.write("; let ");
            emitter.writer.write(&acc);
            emitter.writer.write(": ");
            emitter.writer.write(float_rust);
            emitter.writer.write(" = ");
            emitter.writer.write(&flat);
            emitter.writer.write(".iter().map(|x| *x as ");
            emitter.writer.write(float_rust);
            emitter.writer.write(").sum(); ");
            emitter.writer.write(&acc);
            emitter.writer.write(" / ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(".element_count() as ");
            emitter.writer.write(float_rust);
            emitter.writer.write(" }");
        }
        // WHY: the runtime carrier is `Tensor::relu`, not the Latin stem; the
        // generic fall-through emitted `.activatio_relu()` (E0599). Same unary
        // Result unwrap/`?` ladder as softmax and gelu.
        MirCollectionOp::TensorRelu => {
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".relu()");
            super::super::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        // WHY: the runtime carrier `crux_entropia(&targets)` returns
        // `Result<f32, &'static str>`; the generic fall-through borrowed
        // nothing and unwrapped nothing. Same Result ladder as `matmul`.
        MirCollectionOp::TensorCruxEntropia => {
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(".crux_entropia(&(");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write(")) }");
            super::super::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        // WHY: the runtime carrier `gather(&[i64])` (faber/runtime/rust/src/
        // tensor.rs) mirrors the MIR runner: a rank-2 table, rank-1 integer
        // ids in `0..rows`, rows copied in id order. Ids that are not a
        // signed-width integer tensor keep the refusal: the runner reads
        // signed integers only (`u64` storage arrives as unsigned values,
        // floats and booleans are not ids at all).
        MirCollectionOp::TensorGather => {
            let Some(ids_ty) = args.first().and_then(|arg| arg.expr.ty) else {
                return Err(gather_no_carrier_refusal());
            };
            let mut ids_element = type_from_id(ids_ty, emitter.types);
            while let Type::Ref(_, inner) = ids_element {
                ids_element = type_from_id(inner, emitter.types);
            }
            let Type::Tensor(ids_element, _) = ids_element else {
                return Err(gather_no_carrier_refusal());
            };
            let ids_rust = type_to_rust(emitter.codegen, ids_element, emitter.types);
            let ids_map = match ids_rust.as_str() {
                "i64" => ".iter().copied().collect::<Vec<i64>>()",
                "i8" | "i16" | "i32" | "isize" | "u8" | "u16" | "u32" => {
                    ".iter().map(|&__id| __id as i64).collect::<Vec<i64>>()"
                }
                _ => return Err(gather_no_carrier_refusal()),
            };
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let ids_temp = emitter.codegen.temp_name('t', args[0].expr.id.0);
            let ids_flat = format!("{ids_temp}_flat");
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&ids_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(&args[0].expr)?;
            emitter.writer.write("; let ");
            emitter.writer.write(&ids_flat);
            emitter.writer.write(" = ");
            emitter
                .writer
                .write(&crate::runtime_spelling::runtime_helper(&TRAP_OK_STATIC));
            emitter.writer.write("(");
            emitter.writer.write(&ids_temp);
            emitter
                .writer
                .write(&crate::types::packed_planata(ids_element, emitter.types));
            emitter.writer.write("); ");
            emitter.writer.write(&format!(
                "{}({recv_temp}.gather(&{ids_flat}{ids_map})) }}",
                crate::runtime_spelling::runtime_helper(&TRAP_OK_STATIC),
            ));
        }
        // The binary tensor lifts have no Rust-carrier spelling yet: refuse by
        // name instead of falling through to a generic collection spelling.
        MirCollectionOp::TensorMath2(function) => {
            return Err(CodegenError::not_yet(
                format!("tensor {}", function.name()),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_tensor_math2_unsupported",
                )],
            ));
        }
        MirCollectionOp::TensorFma => {
            return Err(CodegenError::not_yet(
                "tensor fma",
                vec![DiagnosticArg::new("issue", "rust_tensor_fma_unsupported")],
            ));
        }
        MirCollectionOp::TensorLdexp => {
            return Err(CodegenError::not_yet(
                "tensor ldexp",
                vec![DiagnosticArg::new("issue", "rust_tensor_ldexp_unsupported")],
            ));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// The named refusal for a gather call the lane cannot spell: a non-tensor
/// id argument, or an id element that is not a signed-width integer (the
/// runner reads signed integers only).
fn gather_no_carrier_refusal() -> CodegenError {
    CodegenError::not_yet("Rust target lowers Tensor::gather only for signed integer id tensors: the runtime carrier reads ids as i64"
                .to_owned(), vec![
            radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_tensor_gather_ids_unsupported",
            ),
            radix_diagnostics::DiagnosticArg::new("row", "gather"),
        ])
}

/// Emit the static policy adapter consumed by `faber::Tensor::limes`.
///
/// The carrier's function pointers stay noncapturing. Custom policy identity
/// is resolved from the concrete source type argument, and its zero-field
/// instance is reconstructed inside each callback.
fn generate_tensor_limes(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    shifted_element_ty: TypeId,
    shape: radix_types::IndexId,
    type_args: &[TypeId],
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let [policy_ty] = type_args else {
        return Err(CodegenError {
            message: "tensor edge resolution requires exactly one concrete policy type argument"
                .to_owned(),
            args: Vec::new(),
        });
    };
    // The shifted receiver is typed as `Tensor<T ∪ none>`, but the Rust
    // carrier keeps `Tensor<T>` and limes resolves the logical optional edge
    // reads back into that original element type. Provider validation and its
    // trait parameter must therefore come from the checked limes result.
    let limes_element_ty = result_ty
        .and_then(|type_id| match type_from_id(type_id, emitter.types) {
            Type::Tensor(element, _) => Some(element),
            _ => None,
        })
        .ok_or_else(|| CodegenError {
            message: "tensor edge resolution has no checked tensor result element type".to_owned(),
            args: Vec::new(),
        })?;
    let Type::Option(shifted_inner_ty) = type_from_id(shifted_element_ty, emitter.types) else {
        return Err(CodegenError {
            message: "tensor edge resolution receiver is not a checked shifted optional view"
                .to_owned(),
            args: Vec::new(),
        });
    };
    if !emitter.types.equals(shifted_inner_ty, limes_element_ty) {
        return Err(CodegenError {
            message: "tensor edge resolution result element does not match its shifted receiver"
                .to_owned(),
            args: Vec::new(),
        });
    }
    let elem_rust = type_to_rust(emitter.codegen, limes_element_ty, emitter.types);
    let mark = match type_from_id(*policy_ty, emitter.types) {
        Type::TensorEdgePolicy(policy) => {
            let variant = match policy {
                radix_types::BuiltinTensorEdgePolicy::Clamp => "Clamp",
                radix_types::BuiltinTensorEdgePolicy::Reflect => "Reflect",
                radix_types::BuiltinTensorEdgePolicy::Wrap => "Wrap",
            };
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".limes(faber::TensorEdgePolicy::<");
            emitter.writer.write(&elem_rust);
            emitter.writer.write(">::");
            emitter.writer.write(variant);
            emitter.writer.write(")");
            mark
        }
        Type::Param(policy_param) => {
            let rank = tensor_rank(shape, emitter)?;
            let policy_rust = emitter.codegen.resolve_symbol(policy_param);
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            write_tensor_limes_provider_call(emitter, policy_rust, &elem_rust, rank);
            mark
        }
        Type::Struct(_) | Type::Applied(_, _) => {
            let rank = tensor_rank(shape, emitter)?;
            if !emitter.codegen.has_tensor_edge_policy_provider(
                *policy_ty,
                limes_element_ty,
                rank,
                emitter.types,
            ) {
                return Err(CodegenError {
                    message:
                        "custom tensor edge policy has no checked Rust provider implementation"
                            .to_owned(),
                    args: Vec::new(),
                });
            }
            let policy_rust = type_to_rust(emitter.codegen, *policy_ty, emitter.types);
            let mark =
                super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            write_tensor_limes_provider_call(emitter, &policy_rust, &elem_rust, rank);
            mark
        }
        _ => {
            return Err(CodegenError {
                message:
                    "tensor edge resolution policy type must be a built-in marker or concrete nominal class"
                        .to_owned(),
                args: Vec::new(),
            });
        }
    };
    write_tensor_result_outcome(
        emitter,
        mark,
        "tensor edge resolution requires an unresolved shifted view",
    )?;
    Ok(true)
}

fn tensor_rank(
    shape: radix_types::IndexId,
    emitter: &ExprEmitter<'_, '_>,
) -> Result<usize, CodegenError> {
    match emitter.types.get_index(shape) {
        radix_types::IndexExpr::Tuple(dims) => Ok(dims.len()),
        radix_types::IndexExpr::Literal(_)
        | radix_types::IndexExpr::Param(_)
        | radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::LengthRange { .. }
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Scale { .. }
        | radix_types::IndexExpr::Add { .. }
        | radix_types::IndexExpr::Subtract { .. }
        | radix_types::IndexExpr::Divide { .. } => Ok(1),
        radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => {
            Err(CodegenError {
                message: "tensor edge resolution provider requires a statically known tensor rank"
                    .to_owned(),
                args: Vec::new(),
            })
        }
    }
}

fn write_tensor_limes_provider_call(
    emitter: &mut ExprEmitter<'_, '_>,
    policy_rust: &str,
    elem_rust: &str,
    rank: usize,
) {
    emitter.writer.write(".limes(<");
    emitter.writer.write(policy_rust);
    emitter.writer.write(" as faber::TensorEdgePolicyProvider<");
    emitter.writer.write(elem_rust);
    emitter.writer.write(", ");
    emitter.writer.write(&rank.to_string());
    emitter.writer.write(">>::edge_policy())");
}

fn write_map_lookup_key_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    key_ty: TypeId,
) -> Result<(), CodegenError> {
    // WHY: `HashMap<String, _>::get` accepts `&str` literals directly; owned
    // `String` keys need a borrow at the call site.
    if matches!(
        type_from_id(key_ty, emitter.types),
        Type::Primitive(Primitive::String)
    ) {
        if !matches!(arg.kind, HirExpressionKind::Literal(HirLiteral::String(_))) {
            emitter.writer.write("&");
        }
        emitter.expr(arg)
    } else {
        emitter.writer.write("&");
        emitter.expr_as_type(arg, key_ty)
    }
}

pub(crate) fn write_list_i64_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    let temp = emitter.codegen.temp_name('t', expr.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&temp);
    emitter.writer.write(" = &");
    emitter.expr(expr)?;
    emitter.writer.write("; ");
    emitter.writer.write(&temp);
    emitter
        .writer
        .write(".iter().copied().map(|value| value as i64).collect::<Vec<i64>>() }");
    Ok(())
}

/// Emit tensor/matrix coordinate lists, preserving element-store policy for
/// computed coordinate elements while keeping safe literals on stack arrays.
pub(in crate::expr) fn write_tensor_or_matrix_coordinate_list(
    emitter: &mut ExprEmitter<'_, '_>,
    indices: &HirExpression,
) -> Result<(), CodegenError> {
    if tensor_get_literal_indices_are_i64_safe(indices, emitter.types) {
        super::super::access::write_tensor_bracket_index_list(emitter, indices)
    } else {
        // Computed coordinates may carry an implicit element store
        // whose policy must run before the `i64` index ABI cast.
        write_list_i64_arg(emitter, indices)
    }
}

/// Literal tensor coordinates within the `i64` ABI range need no element
/// store policy, so they can bypass the temporary `Vec`. Computed values keep
/// the original array-emission path before widening to the index ABI.
fn tensor_get_literal_indices_are_i64_safe(
    expr: &HirExpression,
    types: &radix_types::TypeTable,
) -> bool {
    let HirExpressionKind::Array(elements) = &expr.kind else {
        return false;
    };
    let Some(index_ty) = expr.ty else {
        return false;
    };
    let (_, index_ty) = types.peel_access_marker(index_ty);
    let Ok(length) = u64::try_from(elements.len()) else {
        return false;
    };
    let element_ty = match type_from_id(index_ty, types) {
        Type::Array(element) => element,
        Type::BoundedArray { element, capacity } => {
            let radix_types::IndexExpr::Literal(capacity) = types.get_index(capacity) else {
                return false;
            };
            if *capacity < length {
                return false;
            }
            element
        }
        Type::RangedArray { element, min, max } => {
            if min > length || max.is_some_and(|maximum| length > maximum) {
                return false;
            }
            element
        }
        _ => return false,
    };
    if !matches!(
        type_from_id(element_ty, types),
        Type::Primitive(Primitive::Int)
            | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64)
    ) {
        return false;
    }
    elements.iter().all(|element| {
        matches!(
            element,
            HirArrayElement::Expr(HirExpression {
                kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
                ..
            }) if i64::try_from(*value).is_ok()
        )
    })
}

fn hir_shape_argument_has_hole(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Array(elements)
            if elements.iter().any(|element| matches!(element, HirArrayElement::Infer(_)))
    )
}

fn write_optional_shape_argument(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Array(elements) = &expr.kind else {
        return Err(shape_codegen_error(
            "shape hole argument is not a structural array",
        ));
    };
    emitter.writer.write("&[");
    for (index, element) in elements.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        match element {
            HirArrayElement::Expr(value) => {
                emitter.writer.write("Some((");
                emitter.expr(value)?;
                emitter.writer.write(") as i64)");
            }
            HirArrayElement::Infer(_) => emitter.writer.write("None"),
            HirArrayElement::Spread(_) => {
                return Err(shape_codegen_error(
                    "shape spread reached tensor shape-hole codegen",
                ));
            }
        }
    }
    emitter.writer.write("]");
    Ok(())
}

fn tensor_shape_index(
    type_id: TypeId,
    types: &radix_types::TypeTable,
) -> Option<radix_types::IndexId> {
    let (_, payload_id) = types.peel_access_marker(type_id);
    match type_from_id(payload_id, types) {
        Type::Tensor(_, shape) => Some(shape),
        _ => None,
    }
}

fn shape_dimensions(
    shape: radix_types::IndexId,
    types: &radix_types::TypeTable,
) -> Option<Vec<radix_types::IndexId>> {
    match types.get_index(shape) {
        radix_types::IndexExpr::Tuple(dimensions) => Some(dimensions.clone()),
        radix_types::IndexExpr::Unspecified => None,
        _ => Some(vec![shape]),
    }
}

/// Emit a complete `Vec<i64>` shape by taking structural holes from the
/// already-checked result tensor witness. Explicit dimensions remain source
/// expressions and are each evaluated exactly once.
fn write_shape_argument_with_result_witness(
    emitter: &mut ExprEmitter<'_, '_>,
    shape_expr: &HirExpression,
    result_ty: Option<TypeId>,
    receiver: &HirExpression,
    receiver_temp: Option<&str>,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Array(elements) = &shape_expr.kind else {
        return Err(shape_codegen_error(
            "shape hole argument is not a structural array",
        ));
    };
    let witness = result_ty
        .and_then(|ty| tensor_shape_index(ty, emitter.types))
        .and_then(|shape| shape_dimensions(shape, emitter.types))
        .ok_or_else(|| shape_codegen_error("shape hole has no tensor result-shape witness"))?;
    if witness.len() != elements.len() {
        return Err(shape_codegen_error(
            "shape hole rank does not match its tensor result-shape witness",
        ));
    }

    emitter.writer.write("vec![");
    for (index, element) in elements.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        match element {
            HirArrayElement::Expr(value) => {
                emitter.writer.write("(");
                emitter.expr(value)?;
                emitter.writer.write(") as i64");
            }
            HirArrayElement::Infer(_) => {
                write_shape_dimension_i64(emitter, witness[index], receiver, receiver_temp)?;
            }
            HirArrayElement::Spread(_) => {
                return Err(shape_codegen_error(
                    "shape spread reached tensor shape-hole codegen",
                ));
            }
        }
    }
    emitter.writer.write("]");
    Ok(())
}

fn write_result_shape_witness(
    emitter: &mut ExprEmitter<'_, '_>,
    result_ty: Option<TypeId>,
    receiver: &HirExpression,
    receiver_temp: Option<&str>,
) -> Result<(), CodegenError> {
    let dimensions = result_ty
        .and_then(|ty| tensor_shape_index(ty, emitter.types))
        .and_then(|shape| shape_dimensions(shape, emitter.types))
        .ok_or_else(|| shape_codegen_error("expanded hole has no tensor result-shape witness"))?;
    emitter.writer.write("&[");
    for (index, dimension) in dimensions.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        write_shape_dimension_i64(emitter, *dimension, receiver, receiver_temp)?;
    }
    emitter.writer.write("]");
    Ok(())
}

/// A shape-hole leaf override: writes an i64-typed Rust expression for the
/// dimension and returns `Ok(true)`, or returns `Ok(false)` to fall through
/// to the built-in leaf arms.
pub(crate) type ShapeLeafWriter = for<'a, 'b> fn(
    &mut ExprEmitter<'a, 'b>,
    radix_types::IndexId,
    &HirExpression,
) -> Result<bool, CodegenError>;

/// Write one shape dimension as an i64-typed leaf measure, consulting the
/// optional override first. Every arm writes an i64-typed Rust expression.
fn write_shape_leaf_i64(
    emitter: &mut ExprEmitter<'_, '_>,
    dimension: radix_types::IndexId,
    receiver: &HirExpression,
    receiver_temp: Option<&str>,
    leaf_override: Option<ShapeLeafWriter>,
) -> Result<(), CodegenError> {
    use radix_types::{IndexExpr, RuntimeExtentId};

    if let Some(write_leaf) = leaf_override
        && write_leaf(emitter, dimension, receiver)?
    {
        return Ok(());
    }

    match emitter.types.get_index(dimension) {
        IndexExpr::Literal(value) => {
            let value = i64::try_from(*value)
                .map_err(|_| shape_codegen_error("shape witness exceeds i64"))?;
            emitter.writer.write(&value.to_string());
        }
        IndexExpr::Param(symbol) => {
            emitter.writer.write("(");
            emitter
                .writer
                .write(emitter.codegen.resolve_symbol(*symbol));
            emitter.writer.write(" as i64)");
        }
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
            emitter.writer.write("(");
            emitter.writer.write(emitter.codegen.resolve_def(*binding));
            emitter.writer.write(" as i64)");
        }
        IndexExpr::Runtime(RuntimeExtentId::TensorBindingAxis { binding, axis }) => {
            emitter.writer.write(emitter.codegen.resolve_def(*binding));
            emitter.writer.write(".magnitudines()[");
            emitter.writer.write(&axis.to_string());
            emitter.writer.write("] as i64");
        }
        IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis { expression, axis })
            if *expression == receiver.id.0 =>
        {
            let temp = receiver_temp.ok_or_else(|| {
                shape_codegen_error(
                    "receiver-derived result-shape witness was not bound before use",
                )
            })?;
            emitter.writer.write(temp);
            emitter.writer.write(".magnitudines()[");
            emitter.writer.write(&axis.to_string());
            emitter.writer.write("] as i64");
        }
        IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Tuple(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => {
            return Err(shape_codegen_error(
                "shape witness dimension has no supported Rust runtime source",
            ));
        }
    }
    Ok(())
}

/// Write one shape dimension as an i128-typed Rust expression. Every affine
/// add and floor division stays in the wide domain; the narrowing to i64
/// happens once, at the final extent, in
/// [`write_shape_dimension_i64_with`].
fn write_shape_dimension_i128(
    emitter: &mut ExprEmitter<'_, '_>,
    dimension: radix_types::IndexId,
    receiver: &HirExpression,
    receiver_temp: Option<&str>,
    leaf_override: Option<ShapeLeafWriter>,
) -> Result<(), CodegenError> {
    use radix_types::IndexExpr;

    match emitter.types.get_index(dimension) {
        IndexExpr::Literal(value) => {
            emitter.writer.write(&value.to_string());
            emitter.writer.write("i128");
        }
        IndexExpr::Affine { base, offset } => {
            emitter.writer.write("(");
            write_shape_dimension_i128(emitter, *base, receiver, receiver_temp, leaf_override)?;
            emitter.writer.write(").saturating_add(");
            emitter.writer.write(&offset.to_string());
            emitter.writer.write("i128)");
        }
        IndexExpr::Add { lhs, rhs } => {
            emitter.writer.write("(");
            write_shape_dimension_i128(emitter, *lhs, receiver, receiver_temp, leaf_override)?;
            emitter.writer.write(").saturating_add(");
            write_shape_dimension_i128(emitter, *rhs, receiver, receiver_temp, leaf_override)?;
            emitter.writer.write(")");
        }
        IndexExpr::Subtract { lhs, rhs } => {
            emitter.writer.write("(");
            write_shape_dimension_i128(emitter, *lhs, receiver, receiver_temp, leaf_override)?;
            emitter.writer.write(").saturating_sub(");
            write_shape_dimension_i128(emitter, *rhs, receiver, receiver_temp, leaf_override)?;
            emitter.writer.write(")");
        }
        IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            // WHY: Faber `/` is floor division (operator ruling 2026-09-29),
            // but Rust `/` truncates toward zero: a numerator of `-1` over 2
            // would land on 0, an extent the byte-length guard accepts as an
            // empty tensor. `div_euclid` with a positive divisor is floor
            // division, so the negative extent survives to the guard.
            emitter.writer.write("(");
            write_shape_dimension_i128(
                emitter,
                *numerator,
                receiver,
                receiver_temp,
                leaf_override,
            )?;
            emitter.writer.write(").div_euclid(");
            emitter.writer.write(&divisor.to_string());
            emitter.writer.write("i128)");
        }
        _ => {
            emitter.writer.write("i128::from(");
            write_shape_leaf_i64(emitter, dimension, receiver, receiver_temp, leaf_override)?;
            emitter.writer.write(")");
        }
    }
    Ok(())
}

/// Write one shape dimension as an i64-typed Rust expression, evaluating an
/// affine or positive-divisor dimension across the whole wide i128 tree and
/// narrowing only the final extent.
pub(crate) fn write_shape_dimension_i64_with(
    emitter: &mut ExprEmitter<'_, '_>,
    dimension: radix_types::IndexId,
    receiver: &HirExpression,
    receiver_temp: Option<&str>,
    leaf_override: Option<ShapeLeafWriter>,
) -> Result<(), CodegenError> {
    use radix_types::IndexExpr;

    let narrows_only_at_the_extent = match emitter.types.get_index(dimension) {
        IndexExpr::Affine { .. } | IndexExpr::Add { .. } | IndexExpr::Subtract { .. } => true,
        IndexExpr::Divide { divisor, .. } => *divisor > 0,
        _ => false,
    };
    if narrows_only_at_the_extent {
        // WHY: the extent is evaluated ahead of the byte-length guard, so
        // every affine add and floor division runs in i128 and only the final
        // extent narrows. An out-of-range FINAL extent still lands on the
        // negative i64::MIN every consumer rejects: the byte-length guard
        // fails the conversion (for the bytes byte-to-tensor route, the
        // length-mismatch recovery), never arithmetic. Narrowing per node
        // would instead replace a wide intermediate with i64::MIN and reject
        // a dimension whose final extent is representable.
        emitter.writer.write("i64::try_from(");
        write_shape_dimension_i128(emitter, dimension, receiver, receiver_temp, leaf_override)?;
        emitter.writer.write(").unwrap_or(i64::MIN)");
        return Ok(());
    }
    write_shape_leaf_i64(emitter, dimension, receiver, receiver_temp, leaf_override)
}

pub(crate) fn write_shape_dimension_i64(
    emitter: &mut ExprEmitter<'_, '_>,
    dimension: radix_types::IndexId,
    receiver: &HirExpression,
    receiver_temp: Option<&str>,
) -> Result<(), CodegenError> {
    write_shape_dimension_i64_with(emitter, dimension, receiver, receiver_temp, None)
}

fn shape_codegen_error(message: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: Vec::new(),
    }
}

#[cfg(test)]
#[path = "position_order_test.rs"]
mod position_order_test;
