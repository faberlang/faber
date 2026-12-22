//! Runtime tensor shape boundary facts consumed by Rust code generation.
//!
//! The semantic crate owns analysis and persistence. This small target input
//! keeps the Rust leaf independent of that crate while preserving the typed
//! index terms and stable HIR/definition identities needed by emission.

use crate::RustCodegen;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::CodegenError;
use radix_hir::{DefId, HirCallArg, HirId, HirParam};
use radix_lexer::Span;
use radix_types::{IndexExpr, IndexId, RuntimeExtentId, TypeTable};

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
pub struct RustShapeObligations {
    pub calls: FxHashMap<HirId, Vec<ShapeRelation>>,
    pub call_size_bindings: FxHashMap<HirId, Vec<RuntimeSizeBinding>>,
    pub functions: FxHashMap<DefId, Vec<ShapeRelation>>,
    pub function_size_bindings: FxHashMap<DefId, Vec<RuntimeSizeBinding>>,
}

impl RustShapeObligations {
    #[must_use]
    pub fn call_relations(&self, call: HirId) -> &[ShapeRelation] {
        self.calls.get(&call).map_or(&[], Vec::as_slice)
    }

    #[must_use]
    pub fn function_relations(&self, function: DefId) -> &[ShapeRelation] {
        self.functions.get(&function).map_or(&[], Vec::as_slice)
    }

    #[must_use]
    pub fn call_size_binding(&self, call: HirId, parameter: u32) -> Option<IndexId> {
        self.call_size_bindings
            .get(&call)?
            .iter()
            .find(|binding| binding.parameter == parameter)
            .map(|binding| binding.witness)
    }

    #[must_use]
    pub fn call_size_bindings(&self, call: HirId) -> &[RuntimeSizeBinding] {
        self.call_size_bindings
            .get(&call)
            .map_or(&[], Vec::as_slice)
    }

    #[must_use]
    pub fn function_size_binding(&self, function: DefId, parameter: u32) -> Option<IndexId> {
        self.function_size_bindings
            .get(&function)?
            .iter()
            .find(|binding| binding.parameter == parameter)
            .map(|binding| binding.witness)
    }
}

#[derive(Clone, Copy)]
pub(super) enum ShapeValueScope<'a> {
    Call {
        call: HirId,
        args: &'a [HirCallArg],
        tuple: &'a str,
        callee: Option<DefId>,
        receiver: Option<(&'a radix_hir::HirExpression, &'a str)>,
    },
    Function {
        function: DefId,
        params: &'a [HirParam],
    },
    FunctionReturn {
        function: DefId,
        params: &'a [HirParam],
        result: &'a str,
        expression: u32,
        witness_snapshots: &'a [(IndexId, String, Option<String>)],
    },
}

pub(super) fn write_return_shape_witness_snapshots(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    function: DefId,
    params: &[HirParam],
    witnesses: &[IndexId],
    prefix: &str,
    writer: &mut CodeWriter,
) -> Result<Vec<(IndexId, String, Option<String>)>, CodegenError> {
    let scope = ShapeValueScope::Function { function, params };
    let mut snapshots = Vec::with_capacity(witnesses.len());
    for (ordinal, witness) in witnesses.iter().copied().enumerate() {
        let name = format!("{prefix}_expected_{ordinal}");
        let (value, guard) = index_value_option_with_guard(codegen, types, witness, &scope, 0)?;
        writer.write("let ");
        writer.write(&name);
        writer.write(" = ");
        writer.write(&value);
        writer.writeln(";");
        let guard_name = if let Some(guard_expr) = guard {
            let guard_var = format!("{prefix}_expected_guard_{ordinal}");
            writer.write("let ");
            writer.write(&guard_var);
            writer.write(" = ");
            writer.write(&guard_expr);
            writer.writeln(";");
            Some(guard_var)
        } else {
            None
        };
        snapshots.push((witness, name, guard_name));
    }
    Ok(snapshots)
}

pub(super) fn write_relation_guard(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    relations: &[ShapeRelation],
    scope: ShapeValueScope<'_>,
    policy: crate::expr::ExprEmitPolicy,
) -> Result<(), CodegenError> {
    for relation in relations {
        let (left, left_guard) =
            index_value_option_with_guard(codegen, types, relation.left, &scope, 0)?;
        let (right, right_guard) =
            index_value_option_with_guard(codegen, types, relation.right, &scope, 0)?;
        let mut guards = Vec::new();
        if let Some(guard) = left_guard {
            guards.push(guard);
        }
        if let Some(guard) = right_guard {
            guards.push(guard);
        }
        let invalid = if guards.is_empty() {
            format!("!matches!(({left}, {right}), (Some(left), Some(right)) if left == right)")
        } else {
            let guard = guards.join(" && ");
            format!(
                "({guard}) && !matches!(({left}, {right}), (Some(left), Some(right)) if left == right)"
            )
        };
        crate::expr::write_tensor_shape_boundary_failure_if(
            codegen, types, writer, &invalid, policy,
        )?;
        writer.newline();
    }
    Ok(())
}

pub(super) fn relation_matches_expression(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    relation: ShapeRelation,
    scope: ShapeValueScope<'_>,
) -> Result<String, CodegenError> {
    let (left, left_guard) =
        index_value_option_with_guard(codegen, types, relation.left, &scope, 0)?;
    let (right, right_guard) =
        index_value_option_with_guard(codegen, types, relation.right, &scope, 0)?;
    let mut guards = Vec::new();
    if let Some(guard) = left_guard {
        guards.push(guard);
    }
    if let Some(guard) = right_guard {
        guards.push(guard);
    }
    if guards.is_empty() {
        Ok(format!(
            "matches!(({left}, {right}), (Some(left), Some(right)) if left == right)"
        ))
    } else {
        let guard = guards.join(" && ");
        Ok(format!(
            "(!({guard}) || matches!(({left}, {right}), (Some(left), Some(right)) if left == right))"
        ))
    }
}

pub(super) fn index_is_valid_expression(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    index: IndexId,
    scope: ShapeValueScope<'_>,
) -> Result<String, CodegenError> {
    let (value, guard) = index_value_option_with_guard(codegen, types, index, &scope, 0)?;
    if let Some(guard) = guard {
        Ok(format!("(!({guard}) || ({value}).is_some())"))
    } else {
        Ok(format!("({value}).is_some()"))
    }
}

pub(super) fn index_value_option_with_guard(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    index: IndexId,
    scope: &ShapeValueScope<'_>,
    depth: usize,
) -> Result<(String, Option<String>), CodegenError> {
    if let ShapeValueScope::FunctionReturn {
        witness_snapshots, ..
    } = scope
        && let Some((_, value, guard)) = witness_snapshots
            .iter()
            .find(|(snapshot, _, _)| *snapshot == index)
    {
        return Ok((value.clone(), guard.clone()));
    }
    if depth > types.index_count() {
        return Err(unsupported_shape_source("cyclic shape witness"));
    }
    match types.get_index(index) {
        IndexExpr::Literal(value) => Ok((format!("Some({value}i128)"), None)),
        IndexExpr::Param(name) => {
            let (binding, parameter_scope) = match scope {
                ShapeValueScope::Call { call, callee, .. } => {
                    let Some(callee) = callee else {
                        return Err(unsupported_shape_source(
                            "generic shape relation has no named callee",
                        ));
                    };
                    let Some(parameter) = codegen.function_size_parameter_ordinal(*callee, *name)
                    else {
                        return Err(unsupported_shape_source(
                            "generic shape parameter has no descriptor ordinal",
                        ));
                    };
                    (codegen.shape_call_size_binding(*call, parameter), None)
                }
                ShapeValueScope::Function { function, .. }
                | ShapeValueScope::FunctionReturn { function, .. } => {
                    let Some(parameter) = codegen.function_size_parameter_ordinal(*function, *name)
                    else {
                        return Err(unsupported_shape_source(
                            "generic shape parameter has no descriptor ordinal",
                        ));
                    };
                    (
                        codegen.shape_function_size_binding(*function, parameter),
                        Some((*function, *name)),
                    )
                }
            };
            if let Some(witness) = binding {
                return index_value_option_with_guard(codegen, types, witness, scope, depth + 1);
            }
            if let Some((function, name)) = parameter_scope
                && let Some(witness) =
                    formal_exact_divide_witness(codegen, types, function, name, scope)
            {
                return Ok((witness, None));
            }
            Err(not_yet("generic shape parameter has no runtime witness"))
        }
        IndexExpr::Runtime(source) => {
            // An optional tensor parameter's boundary check applies only when
            // the argument is present: pair the axis read with an
            // `is_some()` guard so an absent argument skips the relation
            // check instead of trapping on a `None` extent.
            if let RuntimeExtentId::FunctionParameterAxis { parameter, .. } = source
                && let ShapeValueScope::Function { params, .. }
                | ShapeValueScope::FunctionReturn { params, .. } = scope
                && let Some(param) = params.get(*parameter as usize)
                && param.optional
            {
                let (value, _) = runtime_value_option_with_guard(codegen, types, source, scope)?;
                let name = codegen.resolve_def(param.def_id).to_owned();
                return Ok((value, Some(format!("{name}.is_some()"))));
            }
            // Call-site extents over optional tensor arguments: the tuple
            // field is `Option<Tensor<…>>`, so pair presence with the axis
            // read the same way function entry does for optional params.
            if let (
                RuntimeExtentId::FunctionParameterAxis { parameter, .. }
                | RuntimeExtentId::CallArgumentAxis {
                    argument: parameter,
                    ..
                },
                ShapeValueScope::Call { args, tuple, .. },
            ) = (source, scope)
                && call_arg_is_optional_tensor(args.get(*parameter as usize), types)
            {
                let (value, _) = runtime_value_option_with_guard(codegen, types, source, scope)?;
                let field = format!("{tuple}.{parameter}");
                return Ok((value, Some(format!("{field}.is_some()"))));
            }
            runtime_value_option_with_guard(codegen, types, source, scope)
        }
        IndexExpr::Affine { base, offset } => {
            let (base, guard) =
                index_value_option_with_guard(codegen, types, *base, scope, depth + 1)?;
            Ok((
                format!(
                    "{base}.and_then(|value| value.checked_add({offset}i128)).filter(|value| *value >= 0)"
                ),
                guard,
            ))
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            let (lhs_expr, lhs_guard) =
                index_value_option_with_guard(codegen, types, *lhs, scope, depth + 1)?;
            let (rhs_expr, rhs_guard) =
                index_value_option_with_guard(codegen, types, *rhs, scope, depth + 1)?;
            let op = if matches!(types.get_index(index), IndexExpr::Add { .. }) {
                "checked_add"
            } else {
                "checked_sub"
            };
            let guard = match (lhs_guard, rhs_guard) {
                (Some(a), Some(b)) => Some(format!("({a}) && ({b})")),
                (a, b) => a.or(b),
            };
            Ok((
                format!(
                    "{lhs_expr}.and_then(|left| {rhs_expr}.and_then(|right| left.{op}(right))).filter(|value| *value >= 0)"
                ),
                guard,
            ))
        }
        IndexExpr::Scale { base, factor } => {
            let (base, guard) =
                index_value_option_with_guard(codegen, types, *base, scope, depth + 1)?;
            Ok((
                format!("{base}.and_then(|value| value.checked_mul({factor}i128))"),
                guard,
            ))
        }
        IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            let (numerator, guard) =
                index_value_option_with_guard(codegen, types, *numerator, scope, depth + 1)?;
            Ok((
                format!(
                    "{numerator}.and_then(|value| (value % {divisor}i128 == 0).then(|| value / {divisor}i128)).filter(|value| *value >= 0)"
                ),
                guard,
            ))
        }
        IndexExpr::Divide { .. } => Err(unsupported_shape_source(
            "shape division has a zero divisor",
        )),
        IndexExpr::LengthRange { .. } => {
            Err(not_yet("bounded shape dimension has no runtime witness"))
        }
        IndexExpr::Tuple(_) => Err(unsupported_shape_source(
            "rank tuple used where one extent was required",
        )),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => Err(unsupported_shape_source(
            "shape obligation contains an unresolved extent",
        )),
    }
}

fn formal_exact_divide_witness(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    function: DefId,
    name: radix_lexer::Symbol,
    scope: &ShapeValueScope<'_>,
) -> Option<String> {
    let params = match scope {
        ShapeValueScope::Function {
            function: current,
            params,
        }
        | ShapeValueScope::FunctionReturn {
            function: current,
            params,
            ..
        } if *current == function => *params,
        _ => return None,
    };
    for (parameter, param) in params.iter().enumerate() {
        let (_, carrier) = types.peel_access_marker(param.ty);
        let radix_types::Type::Tensor(_, shape) = crate::type_shape::type_from_id(carrier, types)
        else {
            continue;
        };
        let dimensions = match types.get_index(shape) {
            IndexExpr::Tuple(dimensions) => dimensions.as_slice(),
            _ => std::slice::from_ref(&shape),
        };
        for (axis, dimension) in dimensions.iter().enumerate() {
            let IndexExpr::Divide { numerator, divisor } = types.get_index(*dimension) else {
                continue;
            };
            if *divisor == 0
                || !matches!(types.get_index(*numerator), IndexExpr::Param(symbol) if *symbol == name)
            {
                continue;
            }
            let (Ok(parameter), Ok(axis)) = (u32::try_from(parameter), u32::try_from(axis)) else {
                continue;
            };
            let param = params.get(parameter as usize)?;
            let axis_value = axis_option_for_type(
                codegen.resolve_def(param.def_id).to_owned(),
                axis,
                param.ty,
                types,
            );
            return Some(format!(
                "({axis_value}).and_then(|value| value.checked_mul({divisor}i128)).filter(|value| *value >= 0)"
            ));
        }
    }
    None
}

fn runtime_value_option_with_guard(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    source: &RuntimeExtentId,
    scope: &ShapeValueScope<'_>,
) -> Result<(String, Option<String>), CodegenError> {
    match source {
        RuntimeExtentId::FunctionParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => match scope {
            ShapeValueScope::Call { tuple, callee, .. } => {
                let param_ty = callee
                    .and_then(|def_id| codegen.function_params(def_id))
                    .and_then(|params| params.get(*parameter as usize))
                    .map(|param| param.ty);
                Ok(field_axis_option_with_type(
                    codegen,
                    types,
                    format!("{tuple}.{parameter}"),
                    param_ty,
                    fields,
                    *axis,
                ))
            }
            ShapeValueScope::Function { params, .. }
            | ShapeValueScope::FunctionReturn { params, .. } => {
                let param = params.get(*parameter as usize).ok_or_else(|| {
                    unsupported_shape_source("record parameter ordinal is out of range")
                })?;
                Ok(field_axis_option_with_type(
                    codegen,
                    types,
                    codegen.resolve_def(param.def_id).to_owned(),
                    Some(param.ty),
                    fields,
                    *axis,
                ))
            }
        },
        RuntimeExtentId::CallArgumentFieldAxis {
            argument,
            fields,
            axis,
        } => match scope {
            ShapeValueScope::Call { args, tuple, .. } => {
                let arg_ty = args.get(*argument as usize).and_then(|arg| arg.expr.ty);
                Ok(field_axis_option_with_type(
                    codegen,
                    types,
                    format!("{tuple}.{argument}"),
                    arg_ty,
                    fields,
                    *axis,
                ))
            }
            ShapeValueScope::Function { .. } | ShapeValueScope::FunctionReturn { .. } => Err(
                not_yet("call argument field extent appeared at function entry"),
            ),
        },
        _ => runtime_value_option(codegen, types, source, scope).map(|value| (value, None)),
    }
}

fn runtime_value_option(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    source: &RuntimeExtentId,
    scope: &ShapeValueScope<'_>,
) -> Result<String, CodegenError> {
    match source {
        RuntimeExtentId::ScalarParameter { parameter } => {
            scalar_parameter_option(codegen, types, *parameter, scope)
        }
        RuntimeExtentId::FunctionParameterAxis { parameter, axis } => match scope {
            ShapeValueScope::Call { tuple, args, .. } => {
                let field = format!("{tuple}.{parameter}");
                if call_arg_is_optional_tensor(args.get(*parameter as usize), types) {
                    Ok(format!(
                        "{field}.as_ref().and_then(|tensor| {})",
                        axis_option("tensor".to_owned(), *axis)
                    ))
                } else {
                    Ok(axis_option(field, *axis))
                }
            }
            ShapeValueScope::Function { params, .. }
            | ShapeValueScope::FunctionReturn { params, .. } => {
                let param = params.get(*parameter as usize).ok_or_else(|| {
                    unsupported_shape_source("tensor parameter ordinal is out of range")
                })?;
                let name = codegen.resolve_def(param.def_id);
                // An optional tensor parameter stores `Option<Tensor>`; the
                // axis read unwraps first, and a `None` argument guards the
                // boundary check (the narrowed call below runs only on
                // `Some`).
                if param.optional {
                    Ok(format!(
                        "{}.as_ref().and_then(|tensor| {})",
                        name,
                        axis_option("tensor".to_owned(), *axis)
                    ))
                } else {
                    Ok(axis_option_for_type(
                        name.to_owned(),
                        *axis,
                        param.ty,
                        types,
                    ))
                }
            }
        },
        RuntimeExtentId::FunctionParameterElementAxis { parameter, axis } => match scope {
            ShapeValueScope::Call { tuple, .. } => {
                Ok(element_axis_option(format!("{tuple}.{parameter}"), *axis))
            }
            ShapeValueScope::Function { params, .. }
            | ShapeValueScope::FunctionReturn { params, .. } => {
                let param = params.get(*parameter as usize).ok_or_else(|| {
                    unsupported_shape_source("list parameter ordinal is out of range")
                })?;
                Ok(element_axis_option(
                    codegen.resolve_def(param.def_id).to_owned(),
                    *axis,
                ))
            }
        },
        RuntimeExtentId::TensorBindingElementAxis { binding, axis } => Ok(element_axis_option(
            receiver_binding_value(*binding, scope)
                .unwrap_or_else(|| codegen.resolve_def(*binding).to_owned()),
            *axis,
        )),
        RuntimeExtentId::FunctionParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => match scope {
            ShapeValueScope::Call { tuple, .. } => Ok(axis_option(
                field_path(codegen, format!("{tuple}.{parameter}"), fields),
                *axis,
            )),
            ShapeValueScope::Function { params, .. }
            | ShapeValueScope::FunctionReturn { params, .. } => {
                let param = params.get(*parameter as usize).ok_or_else(|| {
                    unsupported_shape_source("record parameter ordinal is out of range")
                })?;
                Ok(axis_option(
                    field_path(
                        codegen,
                        codegen.resolve_def(param.def_id).to_owned(),
                        fields,
                    ),
                    *axis,
                ))
            }
        },
        RuntimeExtentId::CallArgumentAxis { argument, axis } => match scope {
            ShapeValueScope::Call { tuple, args, .. } => {
                let field = format!("{tuple}.{argument}");
                if call_arg_is_optional_tensor(args.get(*argument as usize), types) {
                    Ok(format!(
                        "{field}.as_ref().and_then(|tensor| {})",
                        axis_option("tensor".to_owned(), *axis)
                    ))
                } else {
                    Ok(axis_option(field, *axis))
                }
            }
            ShapeValueScope::Function { .. } | ShapeValueScope::FunctionReturn { .. } => {
                Err(not_yet("call argument extent appeared at function entry"))
            }
        },
        RuntimeExtentId::CallArgumentElementAxis { argument, axis } => match scope {
            ShapeValueScope::Call { tuple, .. } => {
                Ok(element_axis_option(format!("{tuple}.{argument}"), *axis))
            }
            ShapeValueScope::Function { .. } | ShapeValueScope::FunctionReturn { .. } => Err(
                not_yet("call argument element extent appeared at function entry"),
            ),
        },
        RuntimeExtentId::CallArgumentFieldAxis {
            argument,
            fields,
            axis,
        } => match scope {
            ShapeValueScope::Call { tuple, .. } => Ok(axis_option(
                field_path(codegen, format!("{tuple}.{argument}"), fields),
                *axis,
            )),
            ShapeValueScope::Function { .. } | ShapeValueScope::FunctionReturn { .. } => Err(
                not_yet("call argument field extent appeared at function entry"),
            ),
        },
        RuntimeExtentId::ScalarBinding(binding) => Ok(scalar_option(
            receiver_binding_value(*binding, scope)
                .unwrap_or_else(|| codegen.resolve_def(*binding).to_owned()),
        )),
        RuntimeExtentId::TensorBindingAxis { binding, axis } => Ok(axis_option(
            receiver_binding_value(*binding, scope)
                .unwrap_or_else(|| codegen.resolve_def(*binding).to_owned()),
            *axis,
        )),
        RuntimeExtentId::TensorFieldAxis {
            binding,
            fields,
            axis,
        } => Ok(axis_option(
            field_path(
                codegen,
                receiver_binding_value(*binding, scope)
                    .unwrap_or_else(|| codegen.resolve_def(*binding).to_owned()),
                fields,
            ),
            *axis,
        )),
        RuntimeExtentId::ScalarExpression { expression }
        | RuntimeExtentId::ExpressionAxis { expression, .. }
        | RuntimeExtentId::ExpressionFieldAxis { expression, .. } => {
            expression_extent_value(codegen, source, *expression, scope)
        }
    }
}

/// Resolves a scalar function-parameter extent to a runtime option string for
/// the current emission scope.
fn scalar_parameter_option(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    parameter: u32,
    scope: &ShapeValueScope<'_>,
) -> Result<String, CodegenError> {
    match scope {
        ShapeValueScope::Call { tuple, callee, .. } => {
            let Some(callee) = callee else {
                return Err(unsupported_shape_source(
                    "scalar parameter extent has no named callee",
                ));
            };
            let value = format!("{tuple}.{parameter}");
            let borrowed = codegen
                .function_params(*callee)
                .and_then(|params| params.get(parameter as usize))
                .is_some_and(|param| {
                    matches!(
                        types.peel_access_marker(param.ty).0,
                        Some(radix_types::AccessMarker::Ref | radix_types::AccessMarker::Mut)
                    )
                });
            Ok(scalar_option(if borrowed {
                format!("*({value})")
            } else {
                value
            }))
        }
        ShapeValueScope::Function { params, .. }
        | ShapeValueScope::FunctionReturn { params, .. } => {
            let param = params.get(parameter as usize).ok_or_else(|| {
                unsupported_shape_source("scalar parameter ordinal is out of range")
            })?;
            let name = codegen.resolve_def(param.def_id);
            let value = if codegen.binding_is_borrowed_param(param.def_id) {
                format!("*{name}")
            } else {
                name.to_owned()
            };
            Ok(scalar_option(value))
        }
    }
}

/// Resolves an expression-keyed extent to a runtime option string for the
/// value that expression evaluated to in the current scope.
fn expression_extent_value(
    codegen: &RustCodegen<'_>,
    source: &RuntimeExtentId,
    expression: u32,
    scope: &ShapeValueScope<'_>,
) -> Result<String, CodegenError> {
    match scope {
        ShapeValueScope::Call {
            args,
            tuple,
            receiver,
            ..
        } => {
            let value = args
                .iter()
                .position(|argument| argument.expr.id.0 == expression)
                .map(|ordinal| format!("{tuple}.{ordinal}"))
                .or_else(|| {
                    receiver
                        .as_ref()
                        .filter(|(receiver, _)| receiver.id.0 == expression)
                        .map(|(_, value)| (*value).to_owned())
                })
                .ok_or_else(|| not_yet("expression extent is not an evaluated call operand"))?;
            expression_extent_option(codegen, source, value)
        }
        ShapeValueScope::Function { .. } => Err(not_yet(
            "expression extent cannot be resolved at function entry",
        )),
        ShapeValueScope::FunctionReturn {
            result,
            expression: return_expression,
            ..
        } => {
            if expression != *return_expression {
                return Err(unsupported_shape_source(
                    "return extent belongs to a different expression",
                ));
            }
            expression_extent_option(codegen, source, (*result).to_owned())
        }
    }
}

/// Renders the runtime extent option for an extent keyed by an expression,
/// given the Rust value that expression evaluated to.
fn expression_extent_option(
    codegen: &RustCodegen<'_>,
    source: &RuntimeExtentId,
    value: String,
) -> Result<String, CodegenError> {
    match source {
        RuntimeExtentId::ScalarExpression { .. } => Ok(scalar_option(value)),
        RuntimeExtentId::ExpressionAxis { axis, .. } => Ok(axis_option(value, *axis)),
        RuntimeExtentId::ExpressionFieldAxis { fields, axis, .. } => {
            Ok(axis_option(field_path(codegen, value, fields), *axis))
        }
        _ => Err(unsupported_shape_source(
            "extent is not keyed by an expression",
        )),
    }
}

fn receiver_binding_value(binding: DefId, scope: &ShapeValueScope<'_>) -> Option<String> {
    let ShapeValueScope::Call {
        receiver: Some((expression, value)),
        ..
    } = scope
    else {
        return None;
    };
    matches!(&expression.kind, radix_hir::HirExpressionKind::Path(def_id) if *def_id == binding)
        .then(|| (*value).to_owned())
}

fn scalar_option(value: String) -> String {
    format!("i128::try_from({value}).ok().filter(|value| *value >= 0)")
}

fn axis_option(value: String, axis: u32) -> String {
    format!(
        "{value}.magnitudines().get({axis}usize).and_then(|dimension| i128::try_from(*dimension).ok())"
    )
}

/// The axis extent of a list's first element; an empty list has none.
fn element_axis_option(list: String, axis: u32) -> String {
    format!(
        "{list}.first().and_then(|element| {})",
        axis_option("element".to_owned(), axis)
    )
}

fn axis_option_for_type(
    value: String,
    axis: u32,
    type_id: radix_types::TypeId,
    types: &TypeTable,
) -> String {
    let (_, carrier) = types.peel_access_marker(type_id);
    if axis == 0
        && matches!(
            crate::type_shape::type_from_id(carrier, types),
            radix_types::Type::Vector(..)
        )
    {
        format!("i128::try_from({value}.len()).ok()")
    } else {
        axis_option(value, axis)
    }
}

fn lookup_struct_field<'a>(
    codegen: &'a RustCodegen<'a>,
    types: &TypeTable,
    mut ty: radix_types::TypeId,
    field: radix_lexer::Symbol,
) -> Option<crate::module::StructFieldInfo<'a>> {
    loop {
        let (_, carrier) = types.peel_access_marker(ty);
        match types.get(carrier) {
            radix_types::Type::Ref(_, inner)
            | radix_types::Type::Alias(_, inner)
            | radix_types::Type::Applied(inner, _)
            | radix_types::Type::Option(inner) => ty = *inner,
            radix_types::Type::Struct(def_id) => {
                return codegen.struct_field_info(*def_id, field);
            }
            _ => return None,
        }
    }
}

fn peel_option_type(types: &TypeTable, mut ty: radix_types::TypeId) -> radix_types::TypeId {
    loop {
        let (_, carrier) = types.peel_access_marker(ty);
        match types.get(carrier) {
            radix_types::Type::Option(inner) | radix_types::Type::Alias(_, inner) => ty = *inner,
            _ => return carrier,
        }
    }
}

/// Whether a call argument's HIR type is `Option` of a tensor (after peeling
/// access markers and aliases): call-site extents then unwrap before reading
/// `.magnitudines()`.
fn call_arg_is_optional_tensor(arg: Option<&HirCallArg>, types: &TypeTable) -> bool {
    let Some(ty) = arg.and_then(|arg| arg.expr.ty) else {
        return false;
    };
    let (_, carrier) = types.peel_access_marker(ty);
    match types.get(carrier) {
        radix_types::Type::Option(inner) => {
            let (_, payload) = types.peel_access_marker(*inner);
            matches!(types.get(payload), radix_types::Type::Tensor(..))
        }
        radix_types::Type::Alias(_, inner) => call_arg_is_optional_tensor_ty(*inner, types),
        _ => false,
    }
}

fn call_arg_is_optional_tensor_ty(ty: radix_types::TypeId, types: &TypeTable) -> bool {
    let (_, carrier) = types.peel_access_marker(ty);
    match types.get(carrier) {
        radix_types::Type::Option(inner) => {
            let (_, payload) = types.peel_access_marker(*inner);
            matches!(types.get(payload), radix_types::Type::Tensor(..))
        }
        radix_types::Type::Alias(_, inner) => call_arg_is_optional_tensor_ty(*inner, types),
        _ => false,
    }
}

fn field_axis_option_with_type(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    mut value: String,
    mut current_ty: Option<radix_types::TypeId>,
    fields: &[radix_lexer::Symbol],
    axis: u32,
) -> (String, Option<String>) {
    let mut optional_wrappers: Vec<(String, String)> = Vec::new();
    for (depth, field) in fields.iter().enumerate() {
        value.push('.');
        value.push_str(&codegen.rust_field_ident(*field));
        if let Some(ty) = current_ty {
            if let Some(info) = lookup_struct_field(codegen, types, ty, *field) {
                let is_optional =
                    info.sponte || matches!(types.get(info.ty), radix_types::Type::Option(_));
                if is_optional {
                    let binding = format!("__opt_{depth}");
                    optional_wrappers.push((value, binding.clone()));
                    value = binding;
                    current_ty = Some(peel_option_type(types, info.ty));
                } else {
                    current_ty = Some(info.ty);
                }
            } else {
                current_ty = None;
            }
        }
    }
    let guard = if optional_wrappers.is_empty() {
        None
    } else if optional_wrappers.len() == 1 {
        Some(format!("{}.is_some()", optional_wrappers[0].0))
    } else {
        let mut presence = "Some(())".to_owned();
        for (opt_path, binding) in optional_wrappers.iter().rev() {
            presence = format!("{opt_path}.as_ref().and_then(|{binding}| {presence})");
        }
        Some(format!("{presence}.is_some()"))
    };
    let mut expr = axis_option(value, axis);
    for (opt_path, binding) in optional_wrappers.into_iter().rev() {
        expr = format!("{opt_path}.as_ref().and_then(|{binding}| {expr})");
    }
    (expr, guard)
}

fn field_path(
    codegen: &RustCodegen<'_>,
    mut value: String,
    fields: &[radix_lexer::Symbol],
) -> String {
    for field in fields {
        value.push('.');
        value.push_str(&codegen.rust_field_ident(*field));
    }
    value
}

/// A valid feature this crate has not implemented yet.
fn not_yet(message: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("Rust target cannot lower runtime tensor shape boundary: {message}"),
        Vec::new(),
    )
}

fn unsupported_shape_source(message: &str) -> CodegenError {
    CodegenError {
        message: format!("Rust target cannot lower runtime tensor shape boundary: {message}"),
        args: Vec::new(),
    }
}
