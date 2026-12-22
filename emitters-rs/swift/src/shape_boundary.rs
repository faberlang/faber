//! Runtime tensor shape obligations consumed by the Swift emitter.
//!
//! These leaf carriers are copied from semantic analysis by `radix-module`.

use handroll::FxHashMap;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirId};
use radix_lexer::{Span, Symbol};
use radix_types::IndexId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeRelationBoundary {
    Call,
    FunctionEntry,
    FunctionReturn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeRelation {
    pub left: IndexId,
    pub right: IndexId,
    pub span: Span,
    pub boundary: ShapeRelationBoundary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeSizeBinding {
    pub parameter: u32,
    pub witness: IndexId,
    pub span: Span,
}

#[derive(Debug, Clone, Default)]
pub struct SwiftShapeObligations {
    pub calls: FxHashMap<HirId, Vec<ShapeRelation>>,
    pub call_size_bindings: FxHashMap<HirId, Vec<RuntimeSizeBinding>>,
    pub functions: FxHashMap<DefId, Vec<ShapeRelation>>,
    pub function_size_bindings: FxHashMap<DefId, Vec<RuntimeSizeBinding>>,
}

impl SwiftShapeObligations {
    #[must_use]
    pub fn call_relations(&self, call: HirId) -> &[ShapeRelation] {
        self.calls.get(&call).map_or(&[], Vec::as_slice)
    }

    #[must_use]
    pub fn call_size_bindings(&self, call: HirId) -> &[RuntimeSizeBinding] {
        self.call_size_bindings
            .get(&call)
            .map_or(&[], Vec::as_slice)
    }

    #[must_use]
    pub fn function_size_bindings(&self, function: DefId) -> &[RuntimeSizeBinding] {
        self.function_size_bindings
            .get(&function)
            .map_or(&[], Vec::as_slice)
    }
}

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirCallArg, HirParam};
use radix_types::{IndexExpr, RuntimeExtentId, Type, TypeId, TypeTable};

/// Witnesses visible while an enclosing call evaluates one of its arguments.
/// Only earlier argument temporaries are available at that point.
pub(crate) struct EnclosingCall {
    pub witnesses: Vec<IndexId>,
    pub arguments: Vec<Option<(String, TypeId)>>,
}

fn enclosing_argument_axis(
    codegen: &SwiftCodegen<'_>,
    index: IndexId,
    name: Symbol,
) -> Option<Result<String, CodegenError>> {
    let IndexExpr::Runtime(RuntimeExtentId::CallArgumentAxis { argument, axis }) =
        codegen.types.get_index(index)
    else {
        return None;
    };
    let scopes = codegen.enclosing_shape_calls.borrow();
    let mut matching = scopes
        .iter()
        .filter(|scope| scope.witnesses.contains(&index));
    let Some(scope) = matching.next() else {
        // An enclosing call may have supplied this unqualified ordinal even
        // when its sidecar does not expose a usable witness.
        return if scopes.is_empty() {
            None
        } else {
            Some(Err(axis_unsupported(codegen, name)))
        };
    };
    // RuntimeExtentId has no call identity. Two matching enclosing calls are
    // ambiguous, so do not guess which of their argument ordinals owns it.
    if matching.next().is_some() || scopes.last().is_none_or(|last| !std::ptr::eq(scope, last)) {
        return Some(Err(axis_unsupported(codegen, name)));
    }
    Some((|| {
        let (value, ty) = scope
            .arguments
            .get(*argument as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| axis_unsupported(codegen, name))?;
        if !suitable_axis_carrier(codegen.types, *ty, *axis) {
            return Err(axis_unsupported(codegen, name));
        }
        Ok(axis_expr_for_type(value, *axis, *ty, codegen.types))
    })())
}

fn suitable_axis_carrier(types: &TypeTable, ty: TypeId, axis: u32) -> bool {
    let mut carrier = types.peel_access_marker(ty).1;
    loop {
        match types.get(carrier) {
            Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => carrier = *inner,
            Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Sparse(_, shape) => {
                return match types.get_index(*shape) {
                    IndexExpr::Tuple(dimensions) => (axis as usize) < dimensions.len(),
                    _ => true,
                };
            }
            Type::Vector(..) => return axis == 0,
            _ => return false,
        }
    }
}

/// Render one dimension in the already-evaluated call or formal-parameter scope.
pub(crate) fn index_value(
    codegen: &SwiftCodegen<'_>,
    types: &TypeTable,
    index: IndexId,
    scope: ShapeScope<'_>,
    depth: usize,
) -> Result<String, CodegenError> {
    optional_index_value(codegen, types, index, scope, depth).map(|(value, _)| value)
}

/// Render one dimension along with whether the Swift expression is optional (`Int?`)
/// because it reads a shape through an optional tensor (`FaberTensor<T>?`).
pub(crate) fn optional_index_value(
    codegen: &SwiftCodegen<'_>,
    types: &TypeTable,
    index: IndexId,
    scope: ShapeScope<'_>,
    depth: usize,
) -> Result<(String, bool), CodegenError> {
    if depth > types.index_count() {
        return Err(unsupported("cyclic shape witness"));
    }
    match types.get_index(index) {
        IndexExpr::Literal(value) => Ok((format!("{value}"), false)),
        IndexExpr::Param(name) => match scope {
            ShapeScope::Call { call, callee, .. } => {
                let ordinal = codegen
                    .function_size_parameter_ordinal(callee, *name)
                    .ok_or_else(|| {
                        unsupported("generic size parameter has no descriptor ordinal")
                    })?;
                let witness = codegen
                    .shape_call_size_binding(call, ordinal)
                    .ok_or_else(|| unsupported("generic size parameter has no runtime witness"))?;
                optional_index_value(codegen, types, witness, scope, depth + 1)
            }
            ShapeScope::Function { .. } => Ok((codegen.resolve_ident(*name).into_owned(), false)),
            ShapeScope::Local if codegen.current_function_has_size_witness(*name) => {
                Ok((codegen.resolve_ident(*name).into_owned(), false))
            }
            ShapeScope::Local => Err(unsupported("unbound size parameter")),
        },
        IndexExpr::Runtime(source) => runtime_value_optional(codegen, source, scope),
        IndexExpr::Affine { base, offset } => {
            let (base, opt) = optional_index_value(codegen, types, *base, scope, depth + 1)?;
            if opt {
                Ok((format!("({base}).map {{ $0 + ({offset}) }}"), true))
            } else {
                Ok((format!("({base} + ({offset}))"), false))
            }
        }
        IndexExpr::Add { lhs, rhs } => {
            let (lhs, l_opt) = optional_index_value(codegen, types, *lhs, scope, depth + 1)?;
            let (rhs, r_opt) = optional_index_value(codegen, types, *rhs, scope, depth + 1)?;
            match (l_opt, r_opt) {
                (false, false) => Ok((format!("({lhs} + {rhs})"), false)),
                (true, false) => Ok((format!("({lhs}).map {{ $0 + {rhs} }}"), true)),
                (false, true) => Ok((format!("({rhs}).map {{ {lhs} + $0 }}"), true)),
                (true, true) => Ok((
                    format!(
                        "({lhs}).flatMap {{ _fabl in ({rhs}).map {{ _fabr in _fabl + _fabr }} }}"
                    ),
                    true,
                )),
            }
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let (lhs, l_opt) = optional_index_value(codegen, types, *lhs, scope, depth + 1)?;
            let (rhs, r_opt) = optional_index_value(codegen, types, *rhs, scope, depth + 1)?;
            match (l_opt, r_opt) {
                (false, false) => Ok((format!("({lhs} - {rhs})"), false)),
                (true, false) => Ok((format!("({lhs}).map {{ $0 - {rhs} }}"), true)),
                (false, true) => Ok((format!("({rhs}).map {{ {lhs} - $0 }}"), true)),
                (true, true) => Ok((
                    format!(
                        "({lhs}).flatMap {{ _fabl in ({rhs}).map {{ _fabr in _fabl - _fabr }} }}"
                    ),
                    true,
                )),
            }
        }
        IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            let (numerator, opt) =
                optional_index_value(codegen, types, *numerator, scope, depth + 1)?;
            // WHY: Shape operands are tuple fields or shape reads, so this exactness test is safe to repeat.
            if opt {
                Ok((
                    format!("({numerator}).map {{ $0 % {divisor} == 0 ? $0 / {divisor} : -1 }}"),
                    true,
                ))
            } else {
                Ok((
                    format!("({numerator} % {divisor} == 0 ? {numerator} / {divisor} : -1)"),
                    false,
                ))
            }
        }
        _ => Err(unsupported("unsupported runtime shape term")),
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ShapeScope<'a> {
    Call {
        call: HirId,
        callee: DefId,
        tuple: &'a str,
        args: &'a [HirCallArg],
    },
    Function {
        params: &'a [HirParam],
    },
    Local,
}

pub(crate) fn axis_expr_for_type(value: &str, axis: u32, ty: TypeId, types: &TypeTable) -> String {
    axis_expr_for_type_optional(value, axis, ty, types).0
}

pub(crate) fn axis_expr_for_type_optional(
    value: &str,
    axis: u32,
    ty: TypeId,
    types: &TypeTable,
) -> (String, bool) {
    let mut current = types.peel_access_marker(ty).1;
    let mut is_optional = false;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => current = *inner,
            Type::Option(inner) => {
                is_optional = true;
                current = *inner;
            }
            Type::Vector(..) if axis == 0 => {
                let dot = if is_optional { "?." } else { "." };
                return (format!("{value}{dot}count"), is_optional);
            }
            _ => {
                let dot = if is_optional { "?." } else { "." };
                return (format!("{value}{dot}shape[{axis}]"), is_optional);
            }
        }
    }
}

fn runtime_value_optional(
    codegen: &SwiftCodegen<'_>,
    source: &RuntimeExtentId,
    scope: ShapeScope<'_>,
) -> Result<(String, bool), CodegenError> {
    match source {
        RuntimeExtentId::ScalarBinding(binding) => {
            Ok((format!("Int({})", codegen.resolve_def(*binding)), false))
        }
        RuntimeExtentId::TensorBindingAxis { binding, axis } => {
            let value = codegen.resolve_def(*binding);
            if let Some(ty) = codegen.binding_type(*binding) {
                Ok(axis_expr_for_type_optional(
                    &value,
                    *axis,
                    ty,
                    codegen.types,
                ))
            } else {
                Ok((format!("{value}.shape[{axis}]"), false))
            }
        }
        RuntimeExtentId::TensorFieldAxis {
            binding,
            fields,
            axis,
        } => {
            let ty = codegen.binding_type(*binding);
            field_axis(
                codegen,
                codegen.resolve_def(*binding).into_owned(),
                ty,
                fields,
                *axis,
            )
        }
        RuntimeExtentId::FunctionParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => {
            let (value, ty) = match scope {
                ShapeScope::Call { tuple, args, .. } => (
                    format!("{tuple}.{parameter}"),
                    args.get(*parameter as usize).and_then(|arg| arg.expr.ty),
                ),
                ShapeScope::Function { params } => {
                    let param = params
                        .get(*parameter as usize)
                        .ok_or_else(|| unsupported("record parameter ordinal is out of range"))?;
                    (
                        codegen.resolve_def(param.def_id).into_owned(),
                        Some(param.ty),
                    )
                }
                ShapeScope::Local => {
                    let (binding, ty) = codegen
                        .current_function_parameter(*parameter)
                        .ok_or_else(|| unsupported("record parameter ordinal is out of range"))?;
                    (codegen.resolve_def(binding).into_owned(), Some(ty))
                }
            };
            field_axis(codegen, value, ty, fields, *axis)
        }
        RuntimeExtentId::CallArgumentFieldAxis {
            argument,
            fields,
            axis,
        } => {
            let ShapeScope::Call { tuple, args, .. } = scope else {
                return Err(unsupported(
                    "call argument field axis outside its argument tuple",
                ));
            };
            field_axis(
                codegen,
                format!("{tuple}.{argument}"),
                args.get(*argument as usize).and_then(|arg| arg.expr.ty),
                fields,
                *axis,
            )
        }
        RuntimeExtentId::FunctionParameterAxis { parameter, axis } => match scope {
            ShapeScope::Call { tuple, args, .. } => {
                let value = format!("{tuple}.{parameter}");
                if let Some(ty) = args.get(*parameter as usize).and_then(|arg| arg.expr.ty) {
                    Ok(axis_expr_for_type_optional(
                        &value,
                        *axis,
                        ty,
                        codegen.types,
                    ))
                } else {
                    Ok((format!("{value}.shape[{axis}]"), false))
                }
            }
            ShapeScope::Function { params } => {
                let param = params
                    .get(*parameter as usize)
                    .ok_or_else(|| unsupported("tensor parameter ordinal is out of range"))?;
                Ok(axis_expr_for_type_optional(
                    &codegen.resolve_def(param.def_id),
                    *axis,
                    param.ty,
                    codegen.types,
                ))
            }
            ShapeScope::Local => {
                let (binding, ty) = codegen
                    .current_function_parameter(*parameter)
                    .ok_or_else(|| unsupported("tensor parameter ordinal is out of range"))?;
                Ok(axis_expr_for_type_optional(
                    &codegen.resolve_def(binding),
                    *axis,
                    ty,
                    codegen.types,
                ))
            }
        },
        RuntimeExtentId::CallArgumentAxis { argument, axis } => match scope {
            ShapeScope::Call { tuple, args, .. } => {
                let value = format!("{tuple}.{argument}");
                if let Some(ty) = args.get(*argument as usize).and_then(|arg| arg.expr.ty) {
                    Ok(axis_expr_for_type_optional(
                        &value,
                        *axis,
                        ty,
                        codegen.types,
                    ))
                } else {
                    Ok((format!("{value}.shape[{axis}]"), false))
                }
            }
            ShapeScope::Function { .. } | ShapeScope::Local => {
                Err(unsupported("call argument axis outside its argument tuple"))
            }
        },
        RuntimeExtentId::ScalarParameter { parameter } => match scope {
            ShapeScope::Call { tuple, .. } => Ok((format!("Int({tuple}.{parameter})"), false)),
            ShapeScope::Function { params } => {
                let param = params
                    .get(*parameter as usize)
                    .ok_or_else(|| unsupported("scalar parameter ordinal is out of range"))?;
                Ok((format!("Int({})", codegen.resolve_def(param.def_id)), false))
            }
            ShapeScope::Local => {
                let (binding, _) = codegen
                    .current_function_parameter(*parameter)
                    .ok_or_else(|| unsupported("scalar parameter ordinal is out of range"))?;
                Ok((format!("Int({})", codegen.resolve_def(binding)), false))
            }
        },
        _ => Err(unsupported("unsupported runtime shape source")),
    }
}

fn field_axis(
    codegen: &SwiftCodegen<'_>,
    mut value: String,
    mut ty: Option<TypeId>,
    fields: &[Symbol],
    axis: u32,
) -> Result<(String, bool), CodegenError> {
    let mut is_optional = false;
    for field in fields {
        let mut carrier = ty.ok_or_else(|| unsupported("shape field has no type"))?;
        let mut step_optional = false;
        let next = loop {
            match codegen.ty(carrier) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => {
                    carrier = *inner
                }
                Type::Option(inner) => {
                    step_optional = true;
                    carrier = *inner;
                }
                Type::Struct(def) => {
                    break codegen
                        .struct_instance_fields(*def)
                        .and_then(|fields| {
                            fields
                                .iter()
                                .find(|(name, _, sponte)| name == field && !sponte)
                        })
                        .map(|(_, ty, _)| *ty);
                }
                _ => break None,
            }
        };
        ty = next;
        if step_optional {
            is_optional = true;
            value.push_str("?.");
        } else {
            value.push('.');
        }
        value.push_str(&codegen.resolve_ident(*field));
    }
    let Some(mut final_ty) = ty else {
        return Err(unsupported("shape field does not carry a tensor"));
    };
    let mut final_optional = false;
    loop {
        match codegen.ty(final_ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => final_ty = *inner,
            Type::Option(inner) => {
                final_optional = true;
                final_ty = *inner;
            }
            _ => break,
        }
    }
    let shape = crate::tensor_shape(codegen.types, final_ty)
        .ok_or_else(|| unsupported("shape field does not carry a tensor"))?;
    if let IndexExpr::Tuple(axes) = codegen.types.get_index(shape)
        && axis as usize >= axes.len()
    {
        return Err(unsupported("tensor field axis is out of range"));
    }
    let dot = if final_optional || is_optional {
        is_optional = true;
        "?."
    } else {
        "."
    };
    Ok((format!("{value}{dot}shape[{axis}]"), is_optional))
}

pub(crate) fn local_size_value(
    codegen: &SwiftCodegen<'_>,
    index: IndexId,
) -> Result<String, CodegenError> {
    index_value(codegen, codegen.types, index, ShapeScope::Local, 0)
}

pub(crate) fn function_witness(
    codegen: &SwiftCodegen<'_>,
    types: &TypeTable,
    witness: IndexId,
    params: &[HirParam],
) -> Result<String, CodegenError> {
    index_value(codegen, types, witness, ShapeScope::Function { params }, 0)
}

pub(crate) fn function_witness_optional(
    codegen: &SwiftCodegen<'_>,
    types: &TypeTable,
    witness: IndexId,
    params: &[HirParam],
) -> Result<(String, bool), CodegenError> {
    optional_index_value(codegen, types, witness, ShapeScope::Function { params }, 0)
}

pub(crate) fn write_call_guards(
    codegen: &SwiftCodegen<'_>,
    types: &TypeTable,
    call: HirId,
    callee: DefId,
    tuple: &str,
    args: &[HirCallArg],
    throw_on_fail: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let scope = ShapeScope::Call {
        call,
        callee,
        tuple,
        args,
    };
    let mut inherited_axis_name = None;
    for binding in codegen.shape_call_size_bindings(call) {
        let inherited = codegen
            .return_only_size_params(callee)
            .into_iter()
            .find(|name| {
                codegen.function_size_parameter_ordinal(callee, *name) == Some(binding.parameter)
            })
            .and_then(|name| {
                enclosing_argument_axis(codegen, binding.witness, name).map(|value| (name, value))
            });
        let (value, is_opt) = match inherited {
            Some((name, value)) => {
                inherited_axis_name = Some(name);
                let val = value?;
                let opt = val.contains("?.");
                (val, opt)
            }
            None => optional_index_value(codegen, types, binding.witness, scope, 0)?,
        };
        let fail_body = if throw_on_fail {
            codegen.uses_runtime_error.set(true);
            "throw FaberRuntimeError.error(\"tensor shape scalar is negative\")"
        } else {
            "faberFail(\"tensor shape scalar is negative\", 70)"
        };
        if is_opt {
            writer.write(&format!(
                "if let _fabv = {value} {{ guard _fabv >= 0 else {{ {fail_body} }} }}; "
            ));
        } else {
            writer.write(&format!("guard {value} >= 0 else {{ {fail_body} }}; "));
        }
    }
    // Relation terms do not carry call provenance either. Until those can be
    // distinguished, do not read an inner tuple for an inherited witness.
    if let Some(name) = inherited_axis_name
        && !codegen.shape_call_relations(call).is_empty()
    {
        return Err(axis_unsupported(codegen, name));
    }
    for relation in codegen.shape_call_relations(call) {
        if relation.boundary != ShapeRelationBoundary::Call {
            return Err(unsupported(
                "non-call relation appeared in call obligations",
            ));
        }
        write_relation_guard(codegen, types, *relation, scope, throw_on_fail, writer)?;
    }
    Ok(())
}

fn write_relation_guard(
    codegen: &SwiftCodegen<'_>,
    types: &TypeTable,
    relation: ShapeRelation,
    scope: ShapeScope<'_>,
    throw_on_fail: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (left, left_opt) = optional_index_value(codegen, types, relation.left, scope, 0)?;
    let (right, right_opt) = optional_index_value(codegen, types, relation.right, scope, 0)?;
    let fail_body = if throw_on_fail {
        codegen.uses_runtime_error.set(true);
        "throw FaberRuntimeError.error(\"tensor runtime shape boundary check failed\")"
    } else {
        "faberFail(\"tensor runtime shape boundary check failed\", 70)"
    };
    match (left_opt, right_opt) {
        (false, false) => writer.write(&format!(
            "guard {left} >= 0 && {right} >= 0 && {left} == {right} else {{ {fail_body} }}; "
        )),
        (true, false) => writer.write(&format!(
            "if let _fabl = {left} {{ guard _fabl >= 0 && {right} >= 0 && _fabl == {right} else {{ {fail_body} }} }}; "
        )),
        (false, true) => writer.write(&format!(
            "if let _fabr = {right} {{ guard {left} >= 0 && _fabr >= 0 && {left} == _fabr else {{ {fail_body} }} }}; "
        )),
        (true, true) => writer.write(&format!(
            "if let _fabl = {left}, let _fabr = {right} {{ guard _fabl >= 0 && _fabr >= 0 && _fabl == _fabr else {{ {fail_body} }} }}; "
        )),
    }
    Ok(())
}

fn unsupported(reason: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("Swift target cannot lower runtime tensor shape boundary: {reason}"),
        Vec::new(),
    )
}

/// Whether an index expression mentions a size parameter, including inside
/// arithmetic terms. This does not attempt to solve such terms.
pub(crate) fn index_mentions_param(
    types: &TypeTable,
    index: IndexId,
    name: radix_lexer::Symbol,
) -> bool {
    match types.get_index(index) {
        IndexExpr::Param(param) => *param == name,
        IndexExpr::Affine { base, .. } => index_mentions_param(types, *base, name),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_mentions_param(types, *lhs, name) || index_mentions_param(types, *rhs, name)
        }
        IndexExpr::Divide { numerator, .. } => index_mentions_param(types, *numerator, name),
        IndexExpr::Tuple(axes) => axes
            .iter()
            .any(|axis| index_mentions_param(types, *axis, name)),
        _ => false,
    }
}

/// Investigate `ty`'s tensor shape for a size parameter, peeling the same
/// access markers, `ref` views, and aliases the return-shape scan peels.
pub(crate) fn type_mentions_param(types: &TypeTable, ty: TypeId, name: Symbol) -> bool {
    let mut current = types.peel_access_marker(ty).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => current = *inner,
            Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Sparse(_, shape) => {
                return index_mentions_param(types, *shape, name);
            }
            Type::Vector(_, width) => return index_mentions_param(types, *width, name),
            _ => return false,
        }
    }
}

/// Find a size parameter's instantiated axis without deriving it from a flat count.
/// Repeated occurrences must agree, and arithmetic dimensions remain unsupported.
pub(crate) fn return_size_axis(
    types: &TypeTable,
    declared: IndexId,
    instantiated: IndexId,
    name: radix_lexer::Symbol,
) -> Option<IndexId> {
    let (IndexExpr::Tuple(declared), IndexExpr::Tuple(instantiated)) =
        (types.get_index(declared), types.get_index(instantiated))
    else {
        return None;
    };
    if declared.len() != instantiated.len() {
        return None;
    }
    let mut found = None;
    for (&formal, &actual) in declared.iter().zip(instantiated) {
        if matches!(types.get_index(formal), IndexExpr::Param(param) if *param == name) {
            if !matches!(
                types.get_index(actual),
                IndexExpr::Literal(_) | IndexExpr::Param(_) | IndexExpr::Runtime(_)
            ) {
                return None;
            }
            if let Some(previous) = found
                && !types.index_equals(previous, actual)
            {
                return None;
            }
            found = Some(actual);
        } else if index_mentions_param(types, formal, name) {
            // An arithmetic occurrence cannot be recovered by matching axes.
            return None;
        }
    }
    found
}

/// Trailing Swift `Int` arguments for a direct call's return-only size
/// parameters, in the callee's declaration order.
///
/// Each value comes from the call's recorded size witness when one exists, and
/// otherwise from matching declared tensor axes or nominal size slots against
/// the corresponding positions in the instantiated result. A count, an
/// arithmetic dimension, or an absent match refuses: no size is inferred from
/// a flat element count.
///
/// `evaluated` is the already-evaluated argument tuple of the emitted call when
/// it has one, so an argument-axis witness reads that carrier instead of
/// evaluating the argument a second time.
pub(crate) fn return_only_call_args(
    codegen: &SwiftCodegen<'_>,
    call: HirId,
    callee: DefId,
    result_ty: Option<TypeId>,
    evaluated: Option<(&str, &[HirCallArg])>,
) -> Result<Vec<String>, CodegenError> {
    let params = codegen.return_only_size_params(callee);
    if params.is_empty() {
        return Ok(Vec::new());
    }
    let declared = codegen
        .callable_ret_ty(callee)
        .ok_or_else(|| call_unsupported("the callee declares no return type"))?;
    let instantiated =
        result_ty.ok_or_else(|| call_unsupported("the call result is not instantiated"))?;
    let tensor_shapes = crate::tensor_shape(codegen.types, declared)
        .zip(crate::tensor_shape(codegen.types, instantiated));
    let mut values = Vec::with_capacity(params.len());
    for name in params {
        let ordinal = codegen
            .function_size_parameter_ordinal(callee, name)
            .ok_or_else(|| call_unsupported("a size parameter has no descriptor"))?;
        // Validate the positional match even when semantic analysis supplied a
        // witness: arithmetic occurrences and inconsistent axes must refuse.
        let matched = match tensor_shapes {
            Some((formal, actual)) => return_size_axis(codegen.types, formal, actual, name),
            None => {
                crate::nominal_size::match_return_size(codegen.types, declared, instantiated, name)
            }
        }
        .ok_or_else(|| axis_unsupported(codegen, name))?;
        let axis = codegen
            .shape_call_size_binding(call, ordinal)
            .unwrap_or(matched);
        values.push(size_value(codegen, axis, name, evaluated)?);
    }
    Ok(values)
}

/// The return-only size parameter of a callable value's signature, when the
/// signature's result shape mentions a size parameter that no parameter type
/// carries. A function value has no declaration-owned witness to pass, so a
/// call through one refuses.
pub(crate) fn func_type_return_only_size(
    codegen: &SwiftCodegen<'_>,
    ty: Option<TypeId>,
) -> Option<Symbol> {
    let Some(Type::Func(sig)) = ty.map(|ty| codegen.ty(ty)) else {
        return None;
    };
    let shape = crate::tensor_shape(codegen.types, sig.ret);
    sig.type_params
        .iter()
        .filter(|param| param.sort == radix_types::GenericParamSort::Size)
        .map(|param| param.name)
        .find(|name| {
            (shape.is_some_and(|shape| index_mentions_param(codegen.types, shape, *name))
                || crate::nominal_size::mentions(codegen.types, sig.ret, *name))
                && !sig.params.iter().any(|param| {
                    type_mentions_param(codegen.types, param.ty, *name)
                        || (!param.optional
                            && crate::nominal_size::parameter_witness(codegen, param.ty, *name)
                                .is_some())
                })
        })
}

fn size_value(
    codegen: &SwiftCodegen<'_>,
    index: IndexId,
    name: Symbol,
    evaluated: Option<(&str, &[HirCallArg])>,
) -> Result<String, CodegenError> {
    if let Some(value) = enclosing_argument_axis(codegen, index, name) {
        return value;
    }
    match codegen.types.get_index(index) {
        IndexExpr::Literal(value) => Ok(value.to_string()),
        IndexExpr::Param(param) if codegen.current_function_has_size_witness(*param) => {
            Ok(codegen.resolve_ident(*param).into_owned())
        }
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
            Ok(format!("Int({})", codegen.resolve_def(*binding)))
        }
        IndexExpr::Runtime(RuntimeExtentId::TensorBindingAxis { binding, axis }) => {
            Ok(format!("{}.shape[{axis}]", codegen.resolve_def(*binding)))
        }
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, axis }) => {
            let Some((binding, ty)) = codegen.current_function_parameter(*parameter) else {
                return Err(axis_unsupported(codegen, name));
            };
            let binding = codegen.resolve_def(binding);
            Ok(axis_expr_for_type(&binding, *axis, ty, codegen.types))
        }
        IndexExpr::Runtime(RuntimeExtentId::CallArgumentAxis { argument, axis }) => {
            // WHY: the argument is already evaluated into the call's tuple, so a
            // second read of the source expression would duplicate any effect.
            let Some((tuple, args)) = evaluated else {
                return Err(axis_unsupported(codegen, name));
            };
            let Some(arg) = args.get(*argument as usize) else {
                return Err(axis_unsupported(codegen, name));
            };
            let value = format!("{tuple}.{argument}");
            if let Some(ty) = arg.expr.ty {
                // A nested call can inherit an enclosing call's axis witness.
                // Do not emit a shape read on an unrelated scalar or list.
                if !suitable_axis_carrier(codegen.types, ty, *axis) {
                    return Err(axis_unsupported(codegen, name));
                }
                Ok(axis_expr_for_type(&value, *axis, ty, codegen.types))
            } else {
                Ok(format!("{value}.shape[{axis}]"))
            }
        }
        _ => Err(axis_unsupported(codegen, name)),
    }
}

fn call_unsupported(reason: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("Swift target cannot pass a return-only size argument: {reason}"),
        vec![DiagnosticArg::new(
            "issue",
            "swift_return_only_size_callee_unsupported",
        )],
    )
}

fn axis_unsupported(codegen: &SwiftCodegen<'_>, name: Symbol) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "Swift target cannot recover return-only size parameter `{}` from the call result",
            codegen.resolve_symbol(name)
        ),
        vec![
            DiagnosticArg::new("issue", "swift_return_only_size_axis_unsupported"),
            DiagnosticArg::new("param", codegen.resolve_symbol(name)),
        ],
    )
}
