//! Term helper entry points (`lower_term`, `lower_term_with_config`) for
//! reduction, scan, and group-key expressions inside a lane kernel.

use super::body::{self, Buffer, Term, TermArg, TermLowering, record_tensor};
use super::types::{cell, internal, non_native_width, not_yet, tensor_element, vector_shape};
use super::{LaneKernel, TermParam};
use crate::LowerError;
use radix_mir::{MirFunction, MirKernelSignature, MirValidationContext};
use std::collections::HashMap;

/// A term helper lowered inline: statements to run first (variable
/// declarations among them) and the expression holding its value.
#[doc(hidden)]
pub struct LoweredTerm {
    pub block: radix_kir::Block,
    pub value: radix_kir::Expr,
    pub scalar: radix_kir::ScalarType,
    /// The scalar type each parameter is held in: the type an expression given
    /// as `scalar: None` must have. None for a record, read by field.
    pub params: Vec<Option<radix_kir::ScalarType>>,
    /// How many variables the block declares past the `first_var` it was
    /// given.
    pub vars: u32,
    /// Immutable constant private arrays (e.g., lookup tables) allocated
    /// while lowering this term when permitted by the caller.
    pub private_arrays: Vec<radix_kir::program::PrivateArray>,
    /// Next free private-array id after `private_arrays`.
    pub next_private: u32,
}

/// Options for [`lower_term_with_config`].
pub(super) struct TermConfig<'a> {
    pub(super) float64: bool,
    pub(super) faults_ok: bool,
    pub(super) first_var: u32,
    pub(super) allow_const_private: bool,
    pub(super) first_private: u32,
    pub(super) proven_context: Option<(&'a [radix_kir::Param], &'a [radix_kir::Expr])>,
    pub(super) pre_bindings: Vec<(radix_kir::VarId, radix_kir::Expr)>,
}

/// Lower a reduction or scan term helper to a KIR block and result expression.
///
/// `first_var` is the starting variable id for the lowered block.
///
/// # Errors
/// [`LowerError::Unsupported`] naming the first form the lowering does not take.
#[doc(hidden)]
pub fn lower_term(
    function: &MirFunction,
    functions: &[MirFunction],
    signature: &MirKernelSignature,
    context: &MirValidationContext<'_>,
    args: Vec<TermParam>,
    faults_ok: bool,
    first_var: u32,
) -> Result<LoweredTerm, LowerError> {
    lower_term_with_config(
        function,
        functions,
        signature,
        context,
        args,
        TermConfig {
            float64: true,
            faults_ok,
            first_var,
            allow_const_private: false,
            first_private: 0,
            proven_context: None,
            pre_bindings: Vec::new(),
        },
    )
}

/// Lower the helper `function` (a reduction or scan term, or a group key) as
/// statements over `args`, one per parameter. Calls to other functions of
/// `functions` are inlined. The helper may branch and return a value; it may
/// not loop. A term may not fault (a zero divisor or an index the checker did
/// not prove has no fault record in the stage a term runs in) unless the stage
/// has the fault record, which `faults_ok` states. Variables are numbered from
/// `first_var`.
///
/// # Errors
/// [`LowerError::Unsupported`] naming the first form the lowering does not take.
pub(super) fn lower_term_with_config(
    function: &MirFunction,
    functions: &[MirFunction],
    signature: &MirKernelSignature,
    context: &MirValidationContext<'_>,
    args: Vec<TermParam>,
    config: TermConfig<'_>,
) -> Result<LoweredTerm, LowerError> {
    let types = context.types.as_table();
    let interner = context.interner.as_interner();
    let kernel = LaneKernel {
        name: "term",
        function,
        signature,
        context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    if args.len() != function.params.len() {
        return Err(internal("a term helper called with another argument count"));
    }
    let mut counts = HashMap::new();
    let mut lowered = Vec::with_capacity(args.len());
    for (arg, param) in args.into_iter().zip(&function.params) {
        lowered.push(match arg {
            TermParam::Scalar { expr, scalar } => TermArg::Scalar { expr, scalar },
            TermParam::Record(record) => TermArg::Record(record),
            TermParam::RecordCell {
                buffer_name,
                element_ty,
                row,
                in_domain,
            } => {
                let record = record_tensor(context, element_ty)?
                    .ok_or_else(|| internal("a record cell argument for a non-record type"))?;
                TermArg::RecordCell {
                    buffer_name,
                    record,
                    row,
                    in_domain,
                }
            }
            TermParam::Vector(lanes) => TermArg::Vector(lanes),
            TermParam::TensorFields(record, fields) => {
                let mut buffers = Vec::with_capacity(fields.len());
                for (field, name, ty, count, axes) in fields {
                    let element = tensor_element(context, ty)
                        .ok_or_else(|| internal("a field resource that is not a tensor"))?;
                    if vector_shape(types, element).is_some()
                        || non_native_width(types, element).is_some()
                        || record_tensor(context, element)?.is_some()
                    {
                        return Err(not_yet("a non-scalar tensor field captured by a term"));
                    }
                    counts.insert(name.clone(), count);
                    buffers.push((
                        field,
                        Buffer {
                            name,
                            cell: cell(types, element)?,
                            lanes: None,
                            packed: None,
                            record: None,
                        },
                        axes,
                    ));
                }
                TermArg::TensorFields(record, buffers)
            }
            TermParam::Tensor { name, count, axes } => {
                let element = tensor_element(context, param.ty)
                    .ok_or_else(|| internal("a tensor argument for a parameter that is not one"))?;
                if vector_shape(types, element).is_some() {
                    return Err(not_yet("a vector tensor captured by a term"));
                }
                if non_native_width(types, element).is_some() {
                    return Err(not_yet(
                        "a bit-packed tensor<uK|iK> captured by a term helper",
                    ));
                }
                if record_tensor(context, element)?.is_some() {
                    return Err(not_yet("a record-element tensor captured by a term helper"));
                }
                counts.insert(name.clone(), count);
                TermArg::Buffer(
                    Buffer {
                        name,
                        cell: cell(types, element)?,
                        lanes: None,
                        packed: None,
                        record: None,
                    },
                    axes,
                )
            }
        });
    }
    // Every unproven index is a fault. A stage with no fault record refuses
    // it: the empty count table makes the body refuse an index the checker did
    // not prove. A stage with one checks it against the tensor's count.
    let mut term: Term = body::lower_term(TermLowering {
        kernel: &kernel,
        functions,
        types,
        interner,
        args: lowered,
        counts: Some(counts),
        float64: config.float64,
        faults_ok: config.faults_ok,
        first_var: config.first_var,
        allow_const_private: config.allow_const_private,
        first_private: config.first_private,
        capture_proven: config.proven_context.is_some(),
    })?;
    if !config.pre_bindings.is_empty() {
        let mut prefixed = Vec::with_capacity(config.pre_bindings.len() + term.block.len());
        for (var, value) in config.pre_bindings {
            prefixed.push(radix_kir::Stmt::Let { var, value });
        }
        prefixed.extend(term.block);
        term.block = prefixed;
    }
    if let Some((params, assumptions)) = config.proven_context {
        term.resolve_proven_and_simplify(params, assumptions);
    }
    Ok(term.into_lowered())
}
