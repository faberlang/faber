//! Tensor intrinsic method and shape-argument code generation for Rust emission.
//!
//! Extracted from `intrinsics.rs` to keep individual source files compact.

#![allow(clippy::match_same_arms, clippy::too_many_lines)]

use super::super::tensor_policy;
use super::{
    CodegenError, ExprEmitter, HirArrayElement, HirCallArg, HirExpression, HirExpressionKind,
    HirLiteral, IntrinsicMirKind, MethodIntrinsic, MirCollectionOp, Primitive, Type, TypeId,
    generate_tensor_math, generate_tensor_sigmoid, generate_tensor_silu, ieee_extremum_body,
    is_float_type, type_from_id, type_to_rust, write_flat_data_arg, write_float_binding_type,
    write_tensor_result_outcome,
};
use crate::expr::trap_wrap::{ReceiverMark, wrap_ok, wrap_ok_static};
use crate::intrinsics::{self, IntrinsicId};
use radix_codegen_shared::runtime_api::TRAP_OK_STATIC;
use radix_diagnostics::DiagnosticArg;

/// Emit a tensor or sparsa `shape()` list.
///
/// A receiver of static rank types the call as the bounded
/// `lista<numerus, magnitudo R>`, which Rust spells `faber::ListaN<i64, R>`, while the
/// runtime `magnitudines()` returns `Vec<i64>`; the bounded form loads the
/// rank-sized vector into the carrier. The rank equals the capacity, so the
/// load cannot overflow.
pub(crate) fn write_shape_list(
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

pub(super) fn generate_tensor_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    args: &[HirCallArg],
    softmax_policy: Option<tensor_policy::PolicyPick>,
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
    let elem_rust = crate::types::type_to_rust(emitter.codegen, elem_ty, emitter.types);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                    crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                    crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                    crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                    crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                    crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
            crate::expr::conversion_outcome::write_result_exact_err_outcome_at(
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
            let method = crate::expr::ops::tensor_matmul_method(elem_ty, emitter.types);
            let mark =
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
            crate::expr::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        // WHY: the runtime carrier uses English names (`transpose_rank2`,
        // `softmax`, `layernorm`). Passing the Latin stems through produces
        // E0599. Same Result unwrap/`?` ladder as `matmul`.
        MirCollectionOp::TensorTranspose => {
            let mark =
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".transpose_rank2()");
            crate::expr::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        MirCollectionOp::TensorSoftmax => {
            tensor_policy::generate_tensor_softmax(emitter, receiver, softmax_policy)?;
        }
        // ER-21: runtime `gelu` returns `Result<Tensor, &'static str>`. Same
        // unary Result unwrap/`?` ladder as softmax. Do not add a Latin alias.
        MirCollectionOp::TensorGelu => {
            let mark =
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".gelu()");
            crate::expr::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        MirCollectionOp::TensorLayerNorm => {
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let mark =
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
            crate::expr::conversion_outcome::write_result_exact_err_outcome_at(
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".neg()");
            crate::expr::conversion_outcome::write_result_exact_err_outcome_at(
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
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
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".relu()");
            crate::expr::conversion_outcome::write_result_exact_err_outcome_at(
                emitter, mark, None,
            )?;
        }
        // WHY: the runtime carrier `crux_entropia(&targets)` returns
        // `Result<f32, &'static str>`; the generic fall-through borrowed
        // nothing and unwrapped nothing. Same Result ladder as `matmul`.
        MirCollectionOp::TensorCruxEntropia => {
            let recv_temp = emitter.codegen.temp_name('t', receiver.id.0);
            let mark =
                crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write("{ let ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(" = &");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; ");
            emitter.writer.write(&recv_temp);
            emitter.writer.write(".crux_entropia(&(");
            emitter.expr(&args[0].expr)?;
            emitter.writer.write(")) }");
            crate::expr::conversion_outcome::write_result_exact_err_outcome_at(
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
/// The carrier's function pointers stay noncapturing. Resolved builtin,
/// custom, and deferred policies are read from the checked edge-policy table
/// keyed by `call_id` so locale-sensitive `via` markers never leak into Rust
/// type positions.
pub(super) fn generate_tensor_limes(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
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
    let mark = match emitter.codegen.tensor_edge_call_policy(call_id) {
        Some(radix_hir::ResolvedTensorEdgePolicy::Builtin(policy)) => {
            write_builtin_tensor_limes(emitter, receiver, &elem_rust, policy)?
        }
        Some(radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, .. }) => {
            let rank = tensor_rank(shape, emitter)?;
            let provider_ty = emitter
                .codegen
                .tensor_edge_custom_provider_type(policy_def, limes_element_ty, rank, emitter.types)
                .ok_or_else(|| CodegenError {
                    message:
                        "custom tensor edge policy has no checked Rust provider implementation"
                            .to_owned(),
                    args: Vec::new(),
                })?;
            let policy_rust = provider_type_to_rust(emitter, provider_ty);
            write_provider_tensor_limes(emitter, receiver, &policy_rust, &elem_rust, rank)?
        }
        Some(radix_hir::ResolvedTensorEdgePolicy::Deferred { policy_type }) => {
            let rank = tensor_rank(shape, emitter)?;
            let Type::Param(policy_param) = type_from_id(policy_type, emitter.types) else {
                return Err(CodegenError {
                    message:
                        "deferred tensor edge resolution policy must name a policy type parameter"
                            .to_owned(),
                    args: Vec::new(),
                });
            };
            let raw = emitter.codegen.resolve_symbol(policy_param);
            let policy_rust = radix_types::parse_explicit_policy(raw).unwrap_or(raw);
            write_provider_tensor_limes(emitter, receiver, policy_rust, &elem_rust, rank)?
        }
        None => match type_from_id(*policy_ty, emitter.types) {
            Type::TensorEdgePolicy(policy) => {
                write_builtin_tensor_limes(emitter, receiver, &elem_rust, policy)?
            }
            Type::Param(policy_param) => {
                let raw = emitter.codegen.resolve_symbol(policy_param);
                if let Some(operand) = radix_types::parse_explicit_policy(raw) {
                    if let Some(policy) = radix_types::BuiltinTensorEdgePolicy::from_latin(operand)
                    {
                        write_builtin_tensor_limes(emitter, receiver, &elem_rust, policy)?
                    } else {
                        let rank = tensor_rank(shape, emitter)?;
                        let mut matches = emitter
                            .codegen
                            .tensor_edge_policy_provider_rows()
                            .iter()
                            .filter(|provider| {
                                provider.rank == rank
                                    && emitter
                                        .types
                                        .equals(provider.element_type, limes_element_ty)
                                    && matches!(
                                        provider.policy,
                                        radix_hir::ResolvedTensorEdgePolicy::Custom {
                                            policy_def,
                                            ..
                                        } if emitter.codegen.resolve_def(policy_def) == operand
                                    )
                            });
                        let first = matches.next();
                        let ambiguous = matches.next().is_some();
                        let Some(provider) = first.filter(|_| !ambiguous) else {
                            return Err(CodegenError {
                                message: "tensor edge resolution policy has no checked Rust builtin or provider implementation".to_owned(),
                                args: Vec::new(),
                            });
                        };
                        let policy_rust = provider_type_to_rust(emitter, provider.policy_type);
                        write_provider_tensor_limes(
                            emitter,
                            receiver,
                            &policy_rust,
                            &elem_rust,
                            rank,
                        )?
                    }
                } else {
                    let rank = tensor_rank(shape, emitter)?;
                    write_provider_tensor_limes(emitter, receiver, raw, &elem_rust, rank)?
                }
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
                write_provider_tensor_limes(emitter, receiver, &policy_rust, &elem_rust, rank)?
            }
            _ => {
                return Err(CodegenError {
                    message:
                        "tensor edge resolution policy type must be a built-in marker or concrete nominal class"
                            .to_owned(),
                    args: Vec::new(),
                });
            }
        },
    };
    write_tensor_result_outcome(
        emitter,
        mark,
        "tensor edge resolution requires an unresolved shifted view",
    )?;
    Ok(true)
}

fn provider_type_to_rust(emitter: &ExprEmitter<'_, '_>, mut provider_ty: TypeId) -> String {
    while let Type::Alias(_, inner) = emitter.types.get(provider_ty) {
        provider_ty = *inner;
    }
    type_to_rust(emitter.codegen, provider_ty, emitter.types)
}

fn write_builtin_tensor_limes(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    elem_rust: &str,
    policy: radix_types::BuiltinTensorEdgePolicy,
) -> Result<crate::expr::trap_wrap::ReceiverMark, CodegenError> {
    let variant = match policy {
        radix_types::BuiltinTensorEdgePolicy::Clamp => "Clamp",
        radix_types::BuiltinTensorEdgePolicy::Reflect => "Reflect",
        radix_types::BuiltinTensorEdgePolicy::Wrap => "Wrap",
    };
    let mark = crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(".limes(faber::TensorEdgePolicy::<");
    emitter.writer.write(elem_rust);
    emitter.writer.write(">::");
    emitter.writer.write(variant);
    emitter.writer.write(")");
    Ok(mark)
}

fn write_provider_tensor_limes(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    policy_rust: &str,
    elem_rust: &str,
    rank: usize,
) -> Result<crate::expr::trap_wrap::ReceiverMark, CodegenError> {
    let mark = crate::expr::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.generate_narrowed_use(receiver)?;
    write_tensor_limes_provider_call(emitter, policy_rust, elem_rust, rank);
    Ok(mark)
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

pub(super) fn write_map_lookup_key_arg(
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
        if crate::expr::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, arg) {
            return crate::expr::write_alias_place_borrow(emitter, arg, false);
        }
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
        crate::expr::access::write_tensor_bracket_index_list(emitter, indices)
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
