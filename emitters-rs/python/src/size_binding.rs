//! Bind compile-time `size` generic parameters from tensor parameter shapes.
//!
//! Python erases `size` (`magnitudo`) generic parameters from function
//! signatures. When a function or kernel body reads a `size` parameter as a
//! runtime value (for example as a loop bound or local tensor shape), bind it
//! at function entry from the first non-nullable tensor parameter axis that
//! names it. When every tensor witness for a read scalar size parameter on a
//! free function is nullable, accept an optional keyword-only fallback filled
//! from the call site and fail closed with `not_yet` whenever no witness or
//! representable fallback exists.

use crate::PythonCodegen;
use crate::error::not_yet;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local};
use radix_hir::{
    DefId, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLocal,
    HirModule, HirParam, HirTypeParam,
};
use radix_lexer::Symbol;
use radix_syntax::GenericParamKind;
use radix_types::{
    GenericBindingSource, GenericParamSort, GenericWitness, IndexExpr, IndexId, RuntimeExtentId,
    Type, TypeId, TypeTable,
};

/// One scalar `size` parameter of a local free function that is read (or
/// forwarded to another fallback callee) and has only nullable tensor axis
/// witnesses.
#[derive(Debug, Clone)]
pub(crate) struct FallbackSizeParam {
    pub(crate) def_id: DefId,
    pub(crate) name: Symbol,
    /// `(param_index, param_name)` pairs for every tensor parameter carrying
    /// `name` on at least one axis.
    pub(crate) witness_params: Vec<(usize, Symbol)>,
}

/// Precomputed size-binding facts for local free functions in one module.
#[derive(Debug, Clone, Default)]
pub(crate) struct SizeBindingFacts {
    /// Free functions that accept keyword-only fallback parameters for
    /// all-nullable read scalar size parameters, in declaration order.
    pub(crate) fallbacks: FxHashMap<DefId, Vec<FallbackSizeParam>>,
    /// Every `size` parameter each local free function must bind at entry
    /// (direct body reads plus transitive forwards to fallback callees).
    pub(crate) needed_sizes: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Every local free function with a body defined in this module.
    pub(crate) local_free_fns: FxHashSet<DefId>,
}

/// Peel aliases and references without stripping `Type::Option`.
fn peel_type(types: &TypeTable, mut ty: TypeId) -> TypeId {
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = types.get(ty) {
        ty = *inner;
    }
    ty
}

/// Peel aliases, references, and any nullable `Type::Option` wrapper on a
/// parameter type, returning `(inner_ty, is_nullable)`.
fn peel_nullable_type(types: &TypeTable, mut ty: TypeId, mut nullable: bool) -> (TypeId, bool) {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Option(inner) => {
                nullable = true;
                ty = *inner;
            }
            _ => return (ty, nullable),
        }
    }
}

/// Peel aliases, references, and any nullable `Type::Option` wrapper on a
/// parameter type, returning `(inner_ty, is_nullable)`.
fn peel_nullable_param_ty(codegen: &PythonCodegen<'_>, param: &HirParam) -> (TypeId, bool) {
    peel_nullable_type(codegen.types, param.ty, param.optional)
}

fn tuple_contains_size_param(types: &TypeTable, shape: IndexId, size_name: Symbol) -> bool {
    let IndexExpr::Tuple(dims) = types.get_index(shape) else {
        return false;
    };
    dims.iter()
        .any(|dim| matches!(types.get_index(*dim), IndexExpr::Param(name) if *name == size_name))
}

fn has_non_nullable_axis_source_in_params(
    types: &TypeTable,
    params: &[HirParam],
    size_name: Symbol,
) -> bool {
    params.iter().any(|param| {
        if param.optional && param.default.is_none() {
            return false;
        }
        let Type::Tensor(_, shape) = types.get(peel_type(types, param.ty)) else {
            return false;
        };
        tuple_contains_size_param(types, *shape, size_name)
    })
}

fn witness_params_for_size(
    types: &TypeTable,
    params: &[HirParam],
    size_name: Symbol,
) -> Vec<(usize, Symbol)> {
    params
        .iter()
        .enumerate()
        .filter_map(|(idx, param)| {
            let (inner_ty, _) = peel_nullable_type(types, param.ty, param.optional);
            let Type::Tensor(_, shape) = types.get(inner_ty) else {
                return None;
            };
            tuple_contains_size_param(types, *shape, size_name).then_some((idx, param.name))
        })
        .collect()
}

fn collect_index_size_params(
    types: &TypeTable,
    index: IndexId,
    out: &mut FxHashSet<Symbol>,
    depth: usize,
) {
    if depth > types.index_count() {
        return;
    }
    match types.get_index(index) {
        IndexExpr::Param(name) => {
            out.insert(*name);
        }
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            collect_index_size_params(types, *base, out, depth + 1);
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            collect_index_size_params(types, *lhs, out, depth + 1);
            collect_index_size_params(types, *rhs, out, depth + 1);
        }
        IndexExpr::Divide { numerator, .. } => {
            collect_index_size_params(types, *numerator, out, depth + 1);
        }
        _ => {}
    }
}

/// Collect fallback size-parameter facts for every local free function in `hir`.
pub(crate) fn collect_size_binding_facts(hir: &HirModule, types: &TypeTable) -> SizeBindingFacts {
    let mut free_fns = Vec::new();
    let mut local_free_fns = FxHashSet::default();
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && func.body.is_some()
        {
            free_fns.push((item.def_id, func.as_ref()));
            local_free_fns.insert(item.def_id);
        }
    }

    let mut needed_sizes: FxHashMap<DefId, FxHashSet<DefId>> = FxHashMap::default();
    for (def_id, func) in &free_fns {
        let Some(body) = &func.body else {
            continue;
        };
        let used = used_paths(body);
        let direct: FxHashSet<DefId> = func
            .type_params
            .iter()
            .filter(|param| param.kind == GenericParamKind::Size && used.contains(&param.def_id))
            .map(|param| param.def_id)
            .collect();
        needed_sizes.insert(*def_id, direct);
    }

    let mut fallbacks: FxHashMap<DefId, Vec<FallbackSizeParam>> = FxHashMap::default();
    loop {
        fallbacks.clear();
        for (def_id, func) in &free_fns {
            let Some(needed) = needed_sizes.get(def_id) else {
                continue;
            };
            let mut fn_fallbacks = Vec::new();
            for size in func.type_params.iter().filter(|param| {
                param.kind == GenericParamKind::Size && needed.contains(&param.def_id)
            }) {
                if has_non_nullable_axis_source_in_params(types, &func.params, size.name) {
                    continue;
                }
                let witness_params = witness_params_for_size(types, &func.params, size.name);
                if !witness_params.is_empty() {
                    fn_fallbacks.push(FallbackSizeParam {
                        def_id: size.def_id,
                        name: size.name,
                        witness_params,
                    });
                }
            }
            if !fn_fallbacks.is_empty() {
                fallbacks.insert(*def_id, fn_fallbacks);
            }
        }

        let mut changed = false;
        for (def_id, func) in &free_fns {
            let Some(body) = &func.body else {
                continue;
            };
            if !func
                .type_params
                .iter()
                .any(|param| param.kind == GenericParamKind::Size)
            {
                continue;
            }
            struct ForwardFinder<'a> {
                types: &'a TypeTable,
                fallbacks: &'a FxHashMap<DefId, Vec<FallbackSizeParam>>,
                forwarded_names: FxHashSet<Symbol>,
            }
            impl HirVisitor for ForwardFinder<'_> {
                fn visit_expr(&mut self, expr: &HirExpression) {
                    if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                        && let HirExpressionKind::Path(callee_def) = callee.kind
                        && let Some(callee_fallbacks) = self.fallbacks.get(&callee_def)
                        && let Some(row) = radix_types::find_resolved_generic_call(
                            &self.types.resolved_generic_calls,
                            Some(callee_def),
                            expr.id,
                        )
                    {
                        for fb in callee_fallbacks {
                            if let Some(binding) = row.bindings.iter().find(|binding| {
                                binding.name == fb.name
                                    && matches!(binding.witness, GenericWitness::Size(_))
                            }) && let GenericWitness::Size(index) = binding.witness
                            {
                                collect_index_size_params(
                                    self.types,
                                    index,
                                    &mut self.forwarded_names,
                                    0,
                                );
                            }
                        }
                    }
                    walk_expr(self, expr);
                }
            }
            let mut finder = ForwardFinder {
                types,
                fallbacks: &fallbacks,
                forwarded_names: FxHashSet::default(),
            };
            finder.visit_block(body);
            if !finder.forwarded_names.is_empty() {
                let entry = needed_sizes.entry(*def_id).or_default();
                for size in func.type_params.iter().filter(|param| {
                    param.kind == GenericParamKind::Size
                        && finder.forwarded_names.contains(&param.name)
                }) {
                    if entry.insert(size.def_id) {
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            break;
        }
    }

    SizeBindingFacts {
        fallbacks,
        needed_sizes,
        local_free_fns,
    }
}

/// Python keyword-only parameter name carrying the call-site fallback for one
/// all-nullable scalar size parameter.
pub(crate) fn fallback_param_name(
    codegen: &PythonCodegen<'_>,
    size_def_id: DefId,
) -> Result<String, CodegenError> {
    Ok(format!(
        "_faber_size_fallback_{}",
        codegen.resolve_def(size_def_id)?
    ))
}

/// Emit entry-time bindings for any `size` generic parameters read by `func`'s body.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn write_size_bindings(
    codegen: &PythonCodegen<'_>,
    func: &HirFunction,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_size_bindings_inner(codegen, None, func, true, writer).map(|_| ())
}

/// Emit entry-time bindings for `func`, returning the map of bound size
/// parameter names to their Python local variable names for body emission.
pub(crate) fn write_function_size_bindings(
    codegen: &PythonCodegen<'_>,
    def_id: DefId,
    func: &HirFunction,
    is_free: bool,
    writer: &mut CodeWriter,
) -> Result<FxHashMap<Symbol, String>, CodegenError> {
    write_size_bindings_inner(codegen, Some(def_id), func, is_free, writer)
}

fn write_size_bindings_inner(
    codegen: &PythonCodegen<'_>,
    def_id: Option<DefId>,
    func: &HirFunction,
    is_free: bool,
    writer: &mut CodeWriter,
) -> Result<FxHashMap<Symbol, String>, CodegenError> {
    // Repeated size parameters denote equal axes. Check them before the body
    // executes, after Python has evaluated all call arguments.
    let mut witnessed = FxHashSet::default();
    for size in func
        .type_params
        .iter()
        .filter(|p| p.kind == GenericParamKind::Size)
    {
        let witness = format!("_faber_size_witness_{}", codegen.resolve_def(size.def_id)?);
        let mut started = false;
        for param in &func.params {
            let (inner_ty, nullable) = peel_nullable_param_ty(codegen, param);
            let Type::Tensor(_, shape) = codegen.types.get(inner_ty) else {
                continue;
            };
            let IndexExpr::Tuple(dims) = codegen.types.get_index(*shape) else {
                continue;
            };
            for (axis, dim) in dims.iter().enumerate() {
                if !matches!(codegen.types.get_index(*dim), IndexExpr::Param(name) if *name == size.name)
                {
                    continue;
                }
                let name = codegen.resolve_def(param.def_id)?;
                let extent = if dims.len() == 1 {
                    format!("len({name})")
                } else {
                    format!("{name}.shape[{axis}]")
                };
                if !started {
                    writer.writeln(&format!("{witness} = None"));
                    started = true;
                }
                if nullable {
                    writer.writeln(&format!("if {name} is not None:"));
                    writer.indent();
                }
                writer.writeln(&format!("if {witness} is None:"));
                writer.indent();
                writer.writeln(&format!("{witness} = {extent}"));
                writer.dedent();
                writer.writeln(&format!("elif {witness} != {extent}:"));
                writer.indent();
                writer.writeln("raise FaberError(\"tensor runtime shape boundary check failed\")");
                writer.dedent();
                if nullable {
                    writer.dedent();
                }
            }
        }
        if started {
            witnessed.insert(size.def_id);
        }
    }
    let Some(body) = &func.body else {
        return Ok(FxHashMap::default());
    };
    let direct_used = used_paths(body);
    let extra_needed = def_id.and_then(|id| codegen.needed_size_params(id));
    let mut bound = FxHashMap::default();
    for size in func.type_params.iter().filter(|param| {
        param.kind == GenericParamKind::Size
            && (direct_used.contains(&param.def_id)
                || extra_needed.is_some_and(|needed| needed.contains(&param.def_id)))
    }) {
        let local = codegen.resolve_def(size.def_id)?.to_owned();
        if let Some((param, axis, rank_one)) = non_nullable_axis_source(codegen, func, size) {
            let source = codegen.resolve_def(param.def_id)?;
            if rank_one {
                writer.writeln(&format!("{local} = len({source})"));
            } else {
                writer.writeln(&format!("{local} = {source}.shape[{axis}]"));
            }
            bound.insert(size.name, local);
        } else if witnessed.contains(&size.def_id) {
            let witness = format!("_faber_size_witness_{local}");
            if is_free && def_id.is_some_and(|id| codegen.has_fallback_size_param(id, size.def_id))
            {
                let fallback = fallback_param_name(codegen, size.def_id)?;
                writer.writeln(&format!("if {witness} is None:"));
                writer.indent();
                writer.writeln(&format!("if {fallback} is None:"));
                writer.indent();
                writer.writeln("raise FaberError(\"tensor runtime shape boundary check failed\")");
                writer.dedent();
                writer.writeln(&format!("{witness} = {fallback}"));
                writer.dedent();
                writer.writeln(&format!(
                    "elif {fallback} is not None and {witness} != {fallback}:"
                ));
                writer.indent();
                writer.writeln("raise FaberError(\"tensor runtime shape boundary check failed\")");
                writer.dedent();
                writer.writeln(&format!("{local} = {witness}"));
                bound.insert(size.name, local);
            } else if !is_free {
                let name = codegen.resolve_symbol(size.name);
                return Err(not_yet(
                    "size_param",
                    format!(
                        "size parameter `{name}` on non-free function has only nullable tensor witnesses"
                    ),
                ));
            } else {
                writer.writeln(&format!("{local} = {witness}"));
                bound.insert(size.name, local);
            }
        } else {
            let name = codegen.resolve_symbol(size.name);
            return Err(not_yet(
                "size_param",
                format!("size parameter `{name}` has no tensor parameter witness"),
            ));
        }
    }
    Ok(bound)
}

/// Compute keyword-only fallback size arguments `(keyword, python_expr)` for a
/// call expression, failing closed with `not_yet("size_param", ...)` whenever a
/// needed fallback cannot be represented.
pub(crate) fn call_size_fallback_keywords(
    codegen: &PythonCodegen<'_>,
    call_expr: &HirExpression,
    callee: &HirExpression,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
) -> Result<Vec<(String, String)>, CodegenError> {
    if crate::expr::bridge_call(call_expr, &codegen.bridge_bindings) {
        return Ok(Vec::new());
    }
    if let Some(def_id) = callee_def
        && codegen.is_local_free_fn(def_id)
    {
        let fallbacks = codegen.fallback_size_params(def_id);
        if fallbacks.is_empty() {
            return Ok(Vec::new());
        }
        let row = radix_types::find_resolved_generic_call(
            &codegen.types.resolved_generic_calls,
            Some(def_id),
            call_expr.id,
        );
        let mut keywords = Vec::new();
        for fb in fallbacks {
            let has_present = has_guaranteed_present_witness(codegen, &fb.witness_params, args);
            let binding = row.and_then(|row| {
                row.bindings
                    .iter()
                    .find_map(|binding| match binding.witness {
                        GenericWitness::Size(index) if binding.name == fb.name => {
                            Some((binding.source, index))
                        }
                        _ => None,
                    })
            });
            match binding {
                Some((source, index)) => {
                    if source == GenericBindingSource::Inferred && has_present {
                        continue;
                    }
                    let Some(value_expr) = render_size_index(codegen, index)? else {
                        let size_name = codegen.resolve_symbol(fb.name);
                        return Err(not_yet(
                            "size_param",
                            format!(
                                "explicit size `{size_name}` cannot be represented at call site"
                            ),
                        ));
                    };
                    keywords.push((fallback_param_name(codegen, fb.def_id)?, value_expr));
                }
                None => {
                    if has_present {
                        continue;
                    }
                    let size_name = codegen.resolve_symbol(fb.name);
                    return Err(not_yet(
                        "size_param",
                        format!(
                            "size parameter `{size_name}` has no representable call-site fallback"
                        ),
                    ));
                }
            }
        }
        return Ok(keywords);
    }

    // Non-local or indirect call: Python cannot carry size fallbacks across
    // imported or indirect call boundaries. Decline before an absent nullable
    // witness could escape.
    let Some(callee_ty) = callee.ty else {
        return Ok(Vec::new());
    };
    let Type::Func(sig) = codegen.types.get(peel_type(codegen.types, callee_ty)) else {
        return Ok(Vec::new());
    };
    let row = radix_types::find_resolved_generic_call(
        &codegen.types.resolved_generic_calls,
        callee_def,
        call_expr.id,
    );
    for size in sig
        .type_params
        .iter()
        .filter(|param| param.sort == GenericParamSort::Size)
    {
        let has_non_nullable = sig.params.iter().any(|param| {
            let Type::Tensor(_, shape) = codegen.types.get(peel_type(codegen.types, param.ty))
            else {
                return false;
            };
            !(param.optional && param.sponte)
                && tuple_contains_size_param(codegen.types, *shape, size.name)
        });
        if has_non_nullable {
            continue;
        }
        let witness_indices: Vec<usize> = sig
            .params
            .iter()
            .enumerate()
            .filter_map(|(idx, param)| {
                let (inner_ty, _) = peel_nullable_type(codegen.types, param.ty, param.optional);
                let Type::Tensor(_, shape) = codegen.types.get(inner_ty) else {
                    return None;
                };
                tuple_contains_size_param(codegen.types, *shape, size.name).then_some(idx)
            })
            .collect();
        let has_present = !args.iter().any(|arg| arg.spread || arg.name.is_some())
            && witness_indices.iter().any(|idx| {
                args.get(*idx)
                    .is_some_and(|arg| is_guaranteed_non_null_tensor_expr(codegen, &arg.expr))
            });
        let explicit_or_defaulted = row.is_some_and(|row| {
            row.bindings.iter().any(|binding| {
                binding.name == size.name
                    && matches!(binding.witness, GenericWitness::Size(_))
                    && binding.source != GenericBindingSource::Inferred
            })
        });
        if explicit_or_defaulted || (!witness_indices.is_empty() && !has_present) {
            let size_name = codegen.resolve_symbol(size.name);
            return Err(not_yet(
                "size_param",
                format!("non-local call cannot carry fallback for size parameter `{size_name}`"),
            ));
        }
    }
    Ok(Vec::new())
}

fn has_guaranteed_present_witness(
    codegen: &PythonCodegen<'_>,
    witness_params: &[(usize, Symbol)],
    args: &[HirCallArg],
) -> bool {
    if args.iter().any(|arg| arg.spread) {
        return false;
    }
    for (idx, arg) in args.iter().enumerate() {
        let is_witness = match arg.name {
            Some(name) => witness_params
                .iter()
                .any(|(_, param_name)| *param_name == name),
            None => witness_params
                .iter()
                .any(|(param_idx, _)| *param_idx == idx),
        };
        if is_witness && is_guaranteed_non_null_tensor_expr(codegen, &arg.expr) {
            return true;
        }
    }
    false
}

fn is_guaranteed_non_null_tensor_expr(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    if matches!(
        expr.kind,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
    ) {
        return false;
    }
    if expr_type_is_non_null_tensor(codegen, expr.ty) {
        return true;
    }
    // A nullable formal coerces the actual's type to `T ∪ none`. The value is
    // still present when the binding was declared as a non-null tensor.
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return false;
    };
    declared_non_null_tensor(codegen, *def_id)
}

fn expr_type_is_non_null_tensor(codegen: &PythonCodegen<'_>, ty: Option<TypeId>) -> bool {
    let Some(ty) = ty else {
        return false;
    };
    matches!(
        codegen.types.get(peel_type(codegen.types, ty)),
        Type::Tensor(_, _)
    )
}

fn declared_non_null_tensor(codegen: &PythonCodegen<'_>, def_id: DefId) -> bool {
    struct Finder<'a, 'b> {
        def_id: DefId,
        codegen: &'a PythonCodegen<'b>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_param(&mut self, param: &HirParam) {
            if param.def_id == self.def_id && !param.optional {
                self.found = expr_type_is_non_null_tensor(self.codegen, Some(param.ty));
            }
        }

        fn visit_local(&mut self, local: &HirLocal) {
            if local.def_id == self.def_id {
                self.found = expr_type_is_non_null_tensor(self.codegen, local.ty)
                    || local
                        .init
                        .as_ref()
                        .is_some_and(|init| expr_type_is_non_null_tensor(self.codegen, init.ty));
            }
            walk_local(self, local);
        }
    }
    let mut finder = Finder {
        def_id,
        codegen,
        found: false,
    };
    finder.visit_program(codegen.hir);
    finder.found
}

fn render_size_index(
    codegen: &PythonCodegen<'_>,
    index: IndexId,
) -> Result<Option<String>, CodegenError> {
    match radix_types::evaluate_index_dimension(index, codegen.types) {
        Ok(Some(value)) => Ok(Some(value.to_string())),
        Err(_) => Ok(None),
        Ok(None) => render_symbolic_index(codegen, index, 0),
    }
}

fn render_symbolic_index(
    codegen: &PythonCodegen<'_>,
    index: IndexId,
    depth: usize,
) -> Result<Option<String>, CodegenError> {
    if depth > codegen.types.index_count() {
        return Ok(None);
    }
    match codegen.types.get_index(index) {
        IndexExpr::Literal(value) => Ok(Some(value.to_string())),
        IndexExpr::Param(name) => Ok(codegen.bound_size_param(*name)),
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def_id)) => {
            Ok(Some(codegen.resolve_def(*def_id)?.to_owned()))
        }
        IndexExpr::Affine { base, offset } => {
            let Some(base_expr) = render_symbolic_index(codegen, *base, depth + 1)? else {
                return Ok(None);
            };
            if *offset == 0 {
                Ok(Some(base_expr))
            } else if *offset < 0 {
                Ok(Some(format!("({base_expr} - {})", offset.unsigned_abs())))
            } else {
                Ok(Some(format!("({base_expr} + {offset})")))
            }
        }
        IndexExpr::Add { lhs, rhs } => {
            let (Some(l), Some(r)) = (
                render_symbolic_index(codegen, *lhs, depth + 1)?,
                render_symbolic_index(codegen, *rhs, depth + 1)?,
            ) else {
                return Ok(None);
            };
            Ok(Some(format!("({l} + {r})")))
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let (Some(l), Some(r)) = (
                render_symbolic_index(codegen, *lhs, depth + 1)?,
                render_symbolic_index(codegen, *rhs, depth + 1)?,
            ) else {
                return Ok(None);
            };
            Ok(Some(format!("({l} - {r})")))
        }
        IndexExpr::Scale { base, factor } => {
            let Some(base_expr) = render_symbolic_index(codegen, *base, depth + 1)? else {
                return Ok(None);
            };
            Ok(Some(format!("({base_expr} * {factor})")))
        }
        IndexExpr::Divide { numerator, divisor } => {
            if *divisor == 0 {
                return Ok(None);
            }
            let Some(num_expr) = render_symbolic_index(codegen, *numerator, depth + 1)? else {
                return Ok(None);
            };
            Ok(Some(format!("({num_expr} // {divisor})")))
        }
        _ => Ok(None),
    }
}

fn used_paths(body: &radix_hir::HirBlock) -> FxHashSet<DefId> {
    struct Paths(FxHashSet<DefId>);
    impl HirVisitor for Paths {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = &expr.kind {
                self.0.insert(*def_id);
            }
            walk_expr(self, expr);
        }
    }
    let mut paths = Paths(FxHashSet::default());
    paths.visit_block(body);
    paths.0
}

fn non_nullable_axis_source<'f>(
    codegen: &PythonCodegen<'_>,
    func: &'f HirFunction,
    size: &HirTypeParam,
) -> Option<(&'f HirParam, usize, bool)> {
    func.params.iter().find_map(|param| {
        if param.optional && param.default.is_none() {
            return None;
        }
        let Type::Tensor(_, shape) = codegen.types.get(crate::arith::peel(codegen, param.ty))
        else {
            return None;
        };
        let IndexExpr::Tuple(dims) = codegen.types.get_index(*shape) else {
            return None;
        };
        let axis = dims.iter().position(|dim| {
            matches!(codegen.types.get_index(*dim), IndexExpr::Param(name) if *name == size.name)
        })?;
        Some((param, axis, dims.len() == 1))
    })
}
