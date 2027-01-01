//! Term helper lowering and inline helper calls for lane kernel bodies.
//!
//! A term helper is an acyclic MIR function (branches and returns, no loops)
//! lowered inline into a caller's KIR block with its own parameter bindings and
//! variable counter slice. Calls to other program helpers are inlined up to
//! [`TERM_CALL_DEPTH`].

use super::ops::convert;
use super::state::{Bindings, InlineCarry, ProvenIndexCapture};
use super::{Body, Buffer, RecordParam, Val};
use crate::LowerError;
use crate::lane::LaneKernel;
use crate::lane::types::{Carrier, carrier, internal, not_yet, resolve, vector_shape};
use radix_kir::{Block, Expr, ScalarType, Stmt};
use radix_lexer::{Interner, Symbol};
use radix_mir::structurize::{Region, structurize, structurize_duplicating_tails};
use radix_mir::{
    MirCallee, MirFunction, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection,
    MirStatementKind,
};
use radix_types::{Primitive, Type, TypeTable};
use std::collections::HashMap;

/// The deepest chain of helpers a term may call.
pub(super) const TERM_CALL_DEPTH: u32 = 8;

/// How a parameter of a term helper is given: a scalar value, or a tensor
/// parameter of the stage the term is lowered into.
pub(in crate::lane) enum TermArg {
    /// The value of the parameter, of KIR scalar type `scalar`; `None` when it
    /// already has the scalar type of the parameter's carrier.
    Scalar {
        expr: Expr,
        scalar: Option<ScalarType>,
    },
    /// A tensor of the stage the term is lowered into, and the axes whose
    /// run-time extents the stage binds.
    Buffer(Buffer, Vec<u8>),
    /// A class parameter, with an optional packed record and flattened tensor fields.
    TensorFields(Option<RecordParam>, Vec<(Symbol, Buffer, Vec<u8>)>),
    /// A record the stage binds as one packed parameter.
    Record(RecordParam),
    /// One element of a packable record-element tensor buffer, addressed by `row`.
    RecordCell {
        buffer_name: String,
        record: super::RecordTensor,
        row: Expr,
        in_domain: bool,
    },
    /// A vector, given lane by lane: each lane's expression and its scalar type.
    Vector(Vec<(Expr, ScalarType)>),
}

/// A term helper lowered inline: its statements (variable declarations
/// first), the expression holding its result, and the result's scalar type.
pub(in crate::lane) struct Term {
    pub block: Block,
    pub value: Expr,
    pub scalar: ScalarType,
    /// The KIR scalar type each parameter is held in (its carrier's); none
    /// for a record, which is read by field.
    pub params: Vec<Option<ScalarType>>,
    /// How many variables the statements declare, from the `first_var` the
    /// caller gave: the caller's own counter moves past them.
    pub vars: u32,
    pub(super) carry: InlineCarry,
    /// Per-lane values for a vector result, available only for an inline call.
    vector_value: Option<Vec<Val>>,
    record_value: Option<Vec<super::record::InlineRecordValue>>,
}

impl Term {
    pub(in crate::lane) fn into_lowered(self) -> crate::lane::LoweredTerm {
        crate::lane::LoweredTerm {
            block: self.block,
            value: self.value,
            scalar: self.scalar,
            params: self.params,
            vars: self.vars,
            private_arrays: self.carry.private_arrays,
            next_private: self.carry.next_private,
        }
    }

    pub(in crate::lane) fn resolve_proven_and_simplify(
        &mut self,
        params: &[radix_kir::Param],
        assumptions: &[Expr],
    ) {
        let proven = std::mem::replace(
            &mut self.carry.proven,
            super::state::ProvenIndexCapture::Disabled,
        )
        .into_output();
        let block = std::mem::take(&mut self.block);
        let block = crate::lane::proven_index::resolve_proven_indexes_with_assumptions(
            block,
            proven.placeholders,
            params,
            None,
            assumptions,
        );
        let block = crate::lane::proven_index::wrap_proven_index_definitions_with_assumptions(
            block,
            &proven.vars,
            &self.carry.temp_results,
            params,
            None,
            assumptions,
        );
        let block = crate::lane::simplify::simplify_term(block, params, assumptions);
        self.block = crate::lane::proven_index::wrap_proven_index_definitions_with_assumptions(
            block,
            &proven.vars,
            &self.carry.temp_results,
            params,
            None,
            assumptions,
        );
    }
}

/// Inputs to [`lower_term`], grouped to keep call sites readable and avoid
/// argument-count suppressions.
pub(in crate::lane) struct TermLowering<'a> {
    pub kernel: &'a LaneKernel<'a>,
    pub functions: &'a [MirFunction],
    pub types: &'a TypeTable,
    pub interner: Option<&'a Interner>,
    pub args: Vec<TermArg>,
    pub counts: Option<HashMap<String, Expr>>,
    pub float64: bool,
    pub faults_ok: bool,
    pub first_var: u32,
    pub allow_const_private: bool,
    pub first_private: u32,
    pub capture_proven: bool,
}

/// Cursor and mode parameters passed into [`run_term`] by both [`lower_term`]
/// and [`Body::inline_call`].
pub(super) struct TermCursor {
    pub(super) first_var: u32,
    pub(super) proven: ProvenIndexCapture,
    pub(super) first_private: u32,
    pub(super) inherited_private: Vec<radix_kir::program::PrivateArray>,
    pub(super) depth: u32,
    pub(super) cpu: bool,
    pub(super) call_stack: Vec<radix_mir::MirFunctionId>,
    pub(super) aggregate_result: bool,
    pub(super) assumptions: Vec<Expr>,
    pub(super) record_args:
        HashMap<MirLocalId, (radix_mir::MirType, Vec<super::record::InlineRecordValue>)>,
    pub(super) record_views: Vec<(MirLocalId, super::record_cell::RecordView)>,
}

/// Arguments marshaled for one inlined helper call.
#[derive(Default)]
struct InlineArgs {
    presets: HashMap<MirLocalId, Val>,
    buffers: HashMap<(MirLocalId, Option<Symbol>), Buffer>,
    records: HashMap<MirLocalId, RecordParam>,
    record_values: HashMap<MirLocalId, (radix_mir::MirType, Vec<super::record::InlineRecordValue>)>,
    vectors: HashMap<MirLocalId, Vec<(Expr, ScalarType)>>,
    assumptions: Vec<Expr>,
}

/// Lower the term helper `request.kernel.function`, called with `request.args`
/// (one per parameter), as statements and a result expression. Calls to other
/// functions of `request.functions` are inlined; the body is acyclic (branches
/// and returns, no loops); a body that can fault (a zero divisor, an unproven
/// index) is refused when `!request.faults_ok`, since a term stage has no fault
/// record.
///
/// # Errors
///
/// [`LowerError::Unsupported`] naming the first form the lowering does not take.
pub(in crate::lane) fn lower_term(request: TermLowering<'_>) -> Result<Term, LowerError> {
    let function = request.kernel.function;
    if request.args.len() != function.params.len() {
        return Err(internal("a term helper called with another argument count"));
    }
    let mut bindings = Bindings::for_term(request.counts, request.float64, request.faults_ok);
    let mut presets = HashMap::new();
    let mut record_views = Vec::new();
    let mut params = Vec::with_capacity(request.args.len());
    for (param, arg) in function.params.iter().zip(request.args) {
        match arg {
            TermArg::Buffer(buffer, axes) => {
                params.push(Some(buffer.cell.scalar));
                for axis in axes {
                    bindings.buffers.extents.insert((buffer.name.clone(), axis));
                }
                bindings.buffers.map.insert((param.local, None), buffer);
            }
            TermArg::TensorFields(record, fields) => {
                params.push(None);
                if let Some(record) = record {
                    bindings.params.records.insert(param.local, record);
                }
                for (field, buffer, axes) in fields {
                    for axis in axes {
                        bindings.buffers.extents.insert((buffer.name.clone(), axis));
                    }
                    bindings
                        .buffers
                        .map
                        .insert((param.local, Some(field)), buffer);
                }
            }
            TermArg::Record(record) => {
                // A record has no scalar of its own: it is read by field.
                params.push(None);
                bindings.params.records.insert(param.local, record);
            }
            TermArg::RecordCell {
                buffer_name,
                record,
                row,
                in_domain,
            } => {
                // The row parameter enters the lowered term as its `i64` flat
                // row index; field reads decode directly from the packed buffer.
                params.push(Some(ScalarType::I64));
                record_views.push((
                    param.local,
                    super::record_cell::RecordView {
                        buffer_name,
                        record,
                        row: Val {
                            expr: row,
                            carrier: Carrier::Int,
                        },
                        row_var: None,
                        in_domain,
                    },
                ));
            }
            TermArg::Vector(lanes) => {
                // A vector has no scalar of its own: it is read by lane.
                params.push(None);
                bindings.params.vectors.insert(param.local, lanes);
            }
            TermArg::Scalar { expr, scalar } => {
                let carrier = carrier(request.types, param.ty)?;
                if carrier.is_decimal() {
                    return Err(not_yet("a decimal parameter of a term"));
                }
                let expr = if scalar.is_none_or(|scalar| scalar == carrier.scalar()) {
                    expr
                } else {
                    convert(expr, carrier.scalar())
                };
                params.push(Some(carrier.scalar()));
                presets.insert(param.local, Val { expr, carrier });
            }
        }
    }
    let mut term = run_term(
        request.kernel,
        request.functions,
        request.types,
        request.interner,
        &bindings,
        presets,
        TermCursor {
            first_var: request.first_var,
            proven: if request.capture_proven {
                super::state::ProvenIndexCapture::enabled_from(u32::MAX)
            } else {
                ProvenIndexCapture::Disabled
            },
            first_private: request.first_private,
            inherited_private: Vec::new(),
            depth: 0,
            cpu: false,
            call_stack: vec![request.kernel.function.id],
            aggregate_result: false,
            assumptions: Vec::new(),
            record_args: HashMap::new(),
            record_views,
        },
    )?;
    if !request.allow_const_private && !term.carry.private_arrays.is_empty() {
        return Err(not_yet("a lane-local tensor inside a term helper"));
    }
    term.params = params;
    Ok(term)
}

/// The body of one term helper, the shared part of [`lower_term`] and an
/// inlined call.
fn run_term(
    kernel: &LaneKernel<'_>,
    functions: &[MirFunction],
    types: &TypeTable,
    interner: Option<&Interner>,
    bindings: &Bindings,
    presets: HashMap<MirLocalId, Val>,
    cursor: TermCursor,
) -> Result<Term, LowerError> {
    let function = kernel.function;
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Assign { place, .. } = &statement.kind
                && matches!(place.base, MirPlaceBase::Local(local)
                    if function.params.iter().any(|param| param.local == local))
            {
                return Err(not_yet("a term that assigns to its parameter"));
            }
        }
    }
    let region = structurize(function)
        .or_else(|_| structurize_duplicating_tails(function))
        .map_err(|error| not_yet(format!("control flow with no structured form: {error:?}")))?;
    let result_ty = if function.id == kernel.function.id
        && types
            .nullable_inner(function.return_ty.semantic_id())
            .is_some()
    {
        kernel.signature.output.element_ty
    } else {
        function.return_ty
    };
    let void_result = cursor.aggregate_result
        && matches!(
            types.get(resolve(types, result_ty)),
            Type::Primitive(Primitive::Void)
        );
    let shape = cursor
        .aggregate_result
        .then(|| vector_shape(types, result_ty))
        .flatten();
    let record_result = cursor.aggregate_result
        && radix_mir::class_param::struct_def_of_type(result_ty, kernel.context).is_some();
    let scalar_rc = if void_result {
        Some(Carrier::Bool) // The term frame still needs a slot; a void call never reads it.
    } else if record_result {
        None
    } else {
        let rc = carrier(types, shape.map_or(result_ty, |shape| shape.element))?;
        if rc.is_decimal() {
            return Err(not_yet("a decimal term"));
        }
        Some(rc)
    };
    let first_var = cursor.first_var;
    let mut record_args: Vec<_> = cursor.record_args.iter().collect();
    record_args.sort_by_key(|(local, _)| local.0);
    let record_args: Vec<_> = record_args
        .into_iter()
        .map(|(local, value)| (*local, value.clone()))
        .collect();
    let record_views = cursor.record_views.clone();
    let assumptions = cursor.assumptions.clone();
    let mut body = Body::new_term(
        kernel, types, interner, bindings, functions, presets, cursor,
    );
    body.record_prologue()?;
    body.vector_prologue()?;
    for (local, view) in record_views {
        body.records.views.insert(super::Slot::Local(local), view);
    }
    for (local, (ty, values)) in record_args {
        body.store_inline_record(&MirPlace::local(local), ty, values)?;
    }
    let (result, rc) = if let Some(rc) = scalar_rc {
        (body.enter_term_body(rc)?, rc)
    } else {
        let leaves = body.inline_record_result(result_ty)?;
        let first = leaves
            .first()
            .ok_or_else(|| not_yet("an empty record result"))?;
        let (result, rc) = (first.var, first.carrier);
        body.mode = body.mode.enter_term((result, rc))?;
        body.record_result = Some((result_ty, leaves));
        (result, rc)
    };
    if let Some(shape) = shape {
        let mut vars = vec![result];
        for _ in 1..shape.width {
            vars.push(body.declare_var(rc));
        }
        body.vector_result = Some((shape, vars));
    }
    body.term_run(vec![&region], void_result)?;
    if body.private.arrays.iter().any(|arr| arr.init.is_none()) {
        return Err(not_yet("a lane-local tensor inside a term helper"));
    }
    let vector_value = body.vector_result.take().map(|(_, vars)| {
        vars.into_iter()
            .map(|var| Val {
                expr: Expr::Var(var),
                carrier: rc,
            })
            .collect()
    });
    let record_value = body
        .record_result
        .take()
        .map(|(_, leaves)| leaves.into_iter().map(|leaf| leaf.value()).collect());
    let (out, proven, next_var) = body.emit.finish()?;
    let out = if !bindings.policy.faults_ok {
        crate::lane::simplify::simplify_term(out, &[], &assumptions)
    } else {
        out
    };
    if !bindings.policy.faults_ok && faults(&out) {
        return Err(not_yet("a term that can fault"));
    }
    let vars = next_var - first_var;
    Ok(Term {
        block: out,
        value: Expr::Var(result),
        scalar: rc.scalar(),
        vector_value,
        record_value,
        params: Vec::new(),
        vars,
        carry: InlineCarry {
            proven,
            temp_results: body.facts.temp_results,
            private_arrays: body.private.arrays,
            next_private: body.private.next_id,
        },
    })
}

/// Whether `block` holds a fault statement.
pub(super) fn faults(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Fault(_) => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => faults(then_block) || faults(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => faults(body),
        _ => false,
    })
}

fn region_may_return(region: &Region) -> bool {
    match region {
        Region::Return(_) => true,
        Region::Block(_) => false,
        Region::Seq(inner) => inner.iter().any(region_may_return),
        Region::If {
            then_region,
            else_region,
            ..
        } => region_may_return(then_region) || region_may_return(else_region),
        _ => true,
    }
}

impl Body<'_> {
    /// Lower `items` in order as a term body: branches and returns only. A
    /// branch carries what follows it into both arms, so a return in one arm
    /// never falls into the code after the branch.
    fn term_run(&mut self, items: Vec<&Region>, void_result: bool) -> Result<(), LowerError> {
        let Some((first, rest)) = items.split_first() else {
            return Ok(());
        };
        match first {
            Region::Seq(inner) => {
                let mut next: Vec<&Region> = inner.iter().collect();
                next.extend_from_slice(rest);
                self.term_run(next, void_result)
            }
            Region::Block(id) => {
                self.block(*id)?;
                self.term_run(rest.to_vec(), void_result)
            }
            Region::If {
                cond,
                then_region,
                else_region,
            } => {
                let cond = self.operand(cond, Some(Carrier::Bool))?;
                if cond.carrier != Carrier::Bool {
                    return Err(internal("a branch on a value that is not a flag"));
                }
                let carry_rest = !rest.is_empty()
                    && (region_may_return(then_region) || region_may_return(else_region));
                let saved_temp_slots = carry_rest.then(|| {
                    self.scalars
                        .slots
                        .iter()
                        .filter(|(slot, _)| matches!(slot, super::Slot::Temp(_)))
                        .map(|(slot, entry)| (*slot, *entry))
                        .collect::<Vec<_>>()
                });
                let saved_values = carry_rest.then(|| self.scalars.values.clone());
                let then_block = self.nested(|this| {
                    let mut next: Vec<&Region> = vec![&**then_region];
                    if carry_rest {
                        next.extend_from_slice(rest);
                    }
                    this.term_run(next, void_result)
                })?;
                if let (Some(slots), Some(values)) = (saved_temp_slots, saved_values) {
                    self.scalars
                        .slots
                        .retain(|slot, _| !matches!(slot, super::Slot::Temp(_)));
                    self.scalars.slots.extend(slots);
                    self.scalars.values = values;
                }
                let else_block = self.nested(|this| {
                    let mut next: Vec<&Region> = vec![&**else_region];
                    if carry_rest {
                        next.extend_from_slice(rest);
                    }
                    this.term_run(next, void_result)
                })?;
                self.push(Stmt::If {
                    cond: cond.expr,
                    then_block,
                    else_block,
                });
                if !carry_rest && !rest.is_empty() {
                    self.term_run(rest.to_vec(), void_result)?;
                }
                Ok(())
            }
            Region::Return(None) if void_result => Ok(()),
            Region::Return(Some(operand)) => {
                if let Some((ty, leaves)) = self.record_result.clone() {
                    self.return_inline_record(operand, ty, &leaves)?;
                    return Ok(());
                }
                if let Some((shape, vars)) = self.vector_result.clone() {
                    let values = self.vector_operand(operand, shape)?;
                    if values.len() != vars.len() {
                        return Err(internal("a vector result of another width"));
                    }
                    for (var, value) in vars.into_iter().zip(values) {
                        let value = self.coerce(value, carrier(self.types(), shape.element)?)?;
                        self.push(Stmt::Assign { var, value });
                    }
                    return Ok(());
                }
                let (var, carrier) = self
                    .mode
                    .term_result()
                    .ok_or_else(|| internal("a return outside a term"))?;
                let value = self.operand(operand, Some(carrier))?;
                let value = self.coerce(value, carrier)?;
                self.push(Stmt::Assign { var, value });
                Ok(())
            }
            _ => Err(not_yet(
                "control flow in a term other than branches and a returned value",
            )),
        }
    }

    /// A call to another function of the program, inlined: its body is lowered
    /// as a term over the arguments and its result stored to `destination`.
    pub(super) fn inline_call(
        &mut self,
        destination: Option<&MirPlace>,
        callee: &MirCallee,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let MirCallee::Function(id) = callee else {
            return Err(not_yet("a call statement"));
        };
        let Some((functions, depth)) = self.mode.inline_call_context() else {
            return Err(not_yet("a call statement"));
        };
        if self.call_stack.contains(id) {
            return Err(not_yet("recursive helper calls"));
        }
        if depth + 1 >= TERM_CALL_DEPTH {
            return Err(not_yet("helper calls nested too deep"));
        }
        let callee_function = functions
            .iter()
            .find(|function| function.id == *id)
            .ok_or_else(|| internal("a call to a function the program lacks"))?;
        if callee_function.is_async
            || callee_function.is_generator
            || callee_function.error_ty.is_some()
        {
            return Err(not_yet(
                "an asynchronous, generator or failable helper call",
            ));
        }
        // Nullable term results use the enclosing kernel's output type in the
        // standalone term path. That representation is not valid for a nested
        // call: never reinterpret the helper's result as the caller's output.
        if self
            .types()
            .nullable_inner(callee_function.return_ty.semantic_id())
            .is_some()
        {
            return Err(not_yet("a nullable helper result"));
        }
        if args.len() != callee_function.params.len() {
            return Err(internal("a call with another argument count"));
        }
        if let Some(destination) = destination {
            let returned =
                crate::lane::types::param_float_format(self.types(), callee_function.return_ty);
            let received = self
                .slot_of(destination)
                .ok()
                .and_then(|(_, ty)| crate::lane::types::param_float_format(self.types(), ty));
            if returned != received && (returned.is_some() || received.is_some()) {
                return Err(not_yet(
                    "implicit conversion of a parameterized float helper result",
                ));
            }
        }
        let inline_args = self.marshal_inline_args(callee_function, args)?;
        // WHY: the callee runs at the same outer coordinate in the same
        // workgroup, so `for_inline_call` inherits the cooperative width and
        // slab origins while dropping any spanned lane window.
        let bindings = self.bindings().for_inline_call(
            inline_args.buffers,
            inline_args.records,
            inline_args.vectors,
        );
        let child_kernel = LaneKernel {
            name: self.kernel().name,
            function: callee_function,
            signature: self.kernel().signature,
            context: self.kernel().context,
            domain: self.kernel().domain,
            rank: self.kernel().rank,
            nested_workgroup: self.kernel().nested_workgroup,
            functions: self.kernel().functions,
            recoverable: &[],
            checked_slots: &[],
        };
        let term = run_term(
            &child_kernel,
            functions,
            self.types(),
            self.interner(),
            &bindings,
            inline_args.presets,
            TermCursor {
                first_var: self.emit.next_var(),
                proven: self.emit.child_proven(),
                first_private: self.private.next_id,
                inherited_private: self
                    .private
                    .inherited
                    .iter()
                    .chain(&self.private.arrays)
                    .filter(|array| array.init.is_some())
                    .cloned()
                    .collect(),
                depth: depth + 1,
                cpu: self.mode.is_cpu_lane(),
                aggregate_result: true,
                assumptions: inline_args.assumptions,
                record_args: inline_args.record_values,
                record_views: Vec::new(),
                call_stack: {
                    let mut stack = self.call_stack.clone();
                    stack.push(*id);
                    stack
                },
            },
        )?;
        self.merge_inline_term(term.vars, term.carry, term.block);
        if let Some(values) = term.record_value {
            if let Some(destination) = destination {
                self.store_inline_record(destination, callee_function.return_ty, values)?;
            }
            return Ok(());
        }
        if let Some(values) = term.vector_value {
            if let Some(destination) = destination {
                let shape = vector_shape(self.types(), callee_function.return_ty)
                    .ok_or_else(|| internal("a vector result without a vector type"))?;
                self.store_vector(destination, values, shape)?;
            }
            return Ok(());
        }
        if matches!(
            self.types()
                .get(resolve(self.types(), callee_function.return_ty)),
            Type::Primitive(Primitive::Void)
        ) {
            return if destination.is_none() {
                Ok(())
            } else {
                Err(internal("a destination on a void helper call"))
            };
        }
        let carrier = carrier(self.types(), callee_function.return_ty)?;
        let value = Val {
            expr: term.value,
            carrier,
        };
        match destination {
            Some(destination) => self.store_place(destination, value, super::RangeCheck::Required),
            None => Ok(()),
        }
    }

    fn marshal_inline_args(
        &mut self,
        callee_function: &MirFunction,
        args: &[MirOperand],
    ) -> Result<InlineArgs, LowerError> {
        let mut out = InlineArgs::default();
        for (param, arg) in callee_function.params.iter().zip(args) {
            if let Some(buffer) = self.inline_buffer_arg(arg) {
                out.buffers.insert((param.local, None), buffer);
                continue;
            }
            // A record parameter of the kernel, passed whole: the callee reads
            // it by field from the same packed parameter.
            if let Some(record) = self.inline_record_arg(arg) {
                out.records.insert(param.local, record);
                continue;
            }
            if self.is_record(param.ty) {
                let values = self.read_inline_record(arg, param.ty)?;
                out.record_values.insert(param.local, (param.ty, values));
                continue;
            }
            // A vector argument, passed by lane.
            if let Some(shape) = vector_shape(self.types(), param.ty) {
                let lanes = self.vector_operand(arg, shape)?;
                out.vectors.insert(
                    param.local,
                    lanes
                        .into_iter()
                        .map(|lane| (lane.expr, lane.carrier.scalar()))
                        .collect(),
                );
                continue;
            }
            let param_format = crate::lane::types::param_float_format(self.types(), param.ty);
            let arg_format = radix_mir::local_ty::operand_ty(self.function(), arg)
                .and_then(|ty| crate::lane::types::param_float_format(self.types(), ty));
            if param_format != arg_format && (param_format.is_some() || arg_format.is_some()) {
                return Err(not_yet(
                    "implicit conversion of a parameterized float helper argument",
                ));
            }
            let carrier = carrier(self.types(), param.ty)?;
            if carrier.is_decimal() {
                return Err(not_yet("a decimal argument of a helper call"));
            }
            let value = self.operand(arg, Some(carrier))?;
            // A parameter is a typed slot. Check an exact intermediate before
            // changing carriers; a same-typed local has already landed in a slot.
            let range = crate::lane::types::plain_int_range(self.types(), param.ty)
                .filter(|(low, high)| *low == 0 && *high < i128::from(u64::MAX))
                .filter(|_| carrier.is_int() && value.carrier.is_int());
            let value = if range.is_some() {
                let already_fits = matches!(arg, MirOperand::Place(place)
                    if place.projections.is_empty()
                    && matches!(place.base, radix_mir::MirPlaceBase::Local(_))
                    && self.place_type(place).is_ok_and(|ty| ty == param.ty));
                let check = if already_fits {
                    super::RangeCheck::AlreadyInRange
                } else {
                    super::RangeCheck::Required
                };
                self.fit_or_fault(value, param.ty, check)
            } else {
                value
            };
            let value = self.coerce(value, carrier)?;
            let value = self.bind(Val {
                expr: value,
                carrier,
            });
            if let Some((_, high)) = range {
                let (zero, max) = if carrier == Carrier::UInt {
                    (super::uint_const(0), super::uint_const(high as u64))
                } else {
                    (
                        super::int_const(0),
                        super::int_const(high.min(i128::from(i64::MAX)) as i64),
                    )
                };
                out.assumptions
                    .push(radix_kir::build::expr::ge(value.expr.clone(), zero));
                out.assumptions
                    .push(radix_kir::build::expr::le(value.expr.clone(), max));
            }
            out.presets.insert(param.local, value);
        }
        Ok(out)
    }

    fn inline_buffer_arg(&self, arg: &MirOperand) -> Option<Buffer> {
        let MirOperand::Place(place) = arg else {
            return None;
        };
        let key = match (&place.base, place.projections.as_slice()) {
            (MirPlaceBase::Local(local), []) => (*local, None),
            (MirPlaceBase::Local(local), [MirProjection::Field(field)]) => (*local, Some(*field)),
            _ => return None,
        };
        self.bindings().buffers.map.get(&key).cloned()
    }

    fn inline_record_arg(&self, arg: &MirOperand) -> Option<RecordParam> {
        let MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) = arg
        else {
            return None;
        };
        if !projections.is_empty() {
            return None;
        }
        self.bindings().params.records.get(local).cloned()
    }

    fn merge_inline_term(&mut self, vars: u32, carry: InlineCarry, block: Block) {
        self.emit.merge_inline(vars, carry.proven, block);
        self.private.next_id = carry.next_private;
        self.private.arrays.extend(carry.private_arrays);
        self.facts.temp_results.extend(carry.temp_results);
    }
}
