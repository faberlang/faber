//! Size parameters read as values (K11 finding 7.3).
//!
//! A `magnitudo` generic is a compile-time size name. Go has no type level for
//! it, so a body that reads the name as a value (`redde Rows * Cols`) would
//! reference an identifier nothing defines. The emitter binds each such name as
//! a local at function entry from the extent of the first tensor parameter axis
//! that names it. Tensor vacua also bind sizes used only in their shapes, from
//! a present tensor parameter.
//!
//! A witness-less size a free function reads as a value or mentions as a tuple
//! axis becomes a leading `int` parameter, filled at the call site from the
//! explicit size argument; a shape-only mention, a kernel, a method, and an
//! imported callee keep the fail-closed `go_size_value_unbound` decline.

use crate::GoCodegen;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirParam, HirTypeParam,
};
use radix_lexer::Symbol;
use radix_syntax::GenericParamKind;
use radix_types::{IndexExpr, Type, TypeId};

/// The tensor parameter and axis that supply one size name, if any.
fn axis_source<'f>(
    types: &radix_types::TypeTable,
    func: &'f HirFunction,
    size: &HirTypeParam,
    require_present: bool,
) -> Option<(&'f HirParam, usize)> {
    func.params.iter().find_map(|param| {
        if require_present && param.optional && param.default.is_none() {
            return None;
        }
        let mut ty: TypeId = param.ty;
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = types.get(ty) {
            ty = *inner;
        }
        let Type::Tensor(_, shape) = types.get(ty) else {
            return None;
        };
        let dims = match types.get_index(*shape) {
            IndexExpr::Tuple(dims) => dims.clone(),
            _ => vec![*shape],
        };
        dims.iter()
            .position(
                |dim| matches!(types.get_index(*dim), IndexExpr::Param(name) if *name == size.name),
            )
            .map(|axis| (param, axis))
    })
}

/// The `DefId`s the body reads as values. Mirrors the emitter's use counts: a
/// plain store does not count (`declared and not used`), only the stored value
/// does. Size parameters are function-scoped, so a body walk and a program
/// walk agree on them.
fn body_value_reads(func: &HirFunction) -> FxHashSet<radix_hir::DefId> {
    struct Reads {
        reads: FxHashSet<radix_hir::DefId>,
    }
    impl HirVisitor for Reads {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Path(def_id) => {
                    self.reads.insert(*def_id);
                }
                HirExpressionKind::Assign(target, value)
                    if matches!(target.kind, HirExpressionKind::Path(_)) =>
                {
                    self.visit_expr(value);
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut visitor = Reads {
        reads: FxHashSet::default(),
    };
    if let Some(body) = &func.body {
        visitor.visit_block(body);
    }
    visitor.reads
}

/// Size parameters consumed by emitted shapes or ranged stores.
struct VacuaSizes<'a> {
    types: &'a radix_types::TypeTable,
    axes: FxHashSet<Symbol>,
    whole_shapes: FxHashSet<Symbol>,
    ranged: FxHashSet<Symbol>,
}

impl VacuaSizes<'_> {
    fn contains(&self, name: &Symbol) -> bool {
        self.axes.contains(name) || self.whole_shapes.contains(name) || self.ranged.contains(name)
    }

    fn record_index(&mut self, index: radix_types::IndexId, depth: usize) {
        if depth > 64 {
            return;
        }
        match self.types.get_index(index) {
            IndexExpr::Param(name) => {
                self.ranged.insert(*name);
            }
            IndexExpr::Affine { base, .. } => self.record_index(*base, depth + 1),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                self.record_index(*lhs, depth + 1);
                self.record_index(*rhs, depth + 1);
            }
            IndexExpr::Divide { numerator, .. } => self.record_index(*numerator, depth + 1),
            _ => {}
        }
    }

    fn record_type(&mut self, ty: TypeId, depth: usize) {
        if depth > 64 {
            return;
        }
        match self.types.get(ty) {
            Type::WitnessRangedInt { lo, hi, .. } => {
                self.record_index(*lo, 0);
                self.record_index(*hi, 0);
            }
            Type::Alias(_, inner) | Type::Ref(_, inner) => self.record_type(*inner, depth + 1),
            _ => {}
        }
    }

    fn record_shape(&mut self, shape: radix_types::IndexId) {
        match self.types.get_index(shape) {
            IndexExpr::Param(name) => {
                self.whole_shapes.insert(*name);
            }
            IndexExpr::Tuple(dims) => {
                for dim in dims {
                    if let IndexExpr::Param(name) = self.types.get_index(*dim) {
                        self.axes.insert(*name);
                    }
                }
            }
            _ => {}
        }
    }
}

impl HirVisitor for VacuaSizes<'_> {
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if let Some(ty) = local.ty {
            self.record_type(ty, 0);
        }
        radix_hir::visit::walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(ty),
            ..
        } = &expr.kind
        {
            self.record_type(*ty, 0);
        }
        if matches!(expr.kind, HirExpressionKind::Empty)
            && let Some(ty) = expr.ty
            && let Type::Tensor(_, shape) = self.types.get(ty)
        {
            self.record_shape(*shape);
        }
        if let HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target),
            ..
        } = &expr.kind
            && let Type::Tensor(_, shape) = self.types.get(*target)
        {
            self.record_shape(*shape);
        }
        walk_expr(self, expr);
    }
}

#[derive(Default)]
pub(crate) struct SizeBindings {
    pub lines: Vec<String>,
    /// Leading run-time parameters the call site fills from the explicit size
    /// arguments, each named and flagged when it carries a whole shape.
    pub params: Vec<(String, bool)>,
    /// True when the binding is a whole shape rather than a scalar axis.
    pub names: FxHashMap<Symbol, (String, bool)>,
}

/// Whether a witness-less size becomes a leading run-time parameter: the body
/// must read it as a value or mention it in a tensor shape, and no tensor
/// parameter axis may already supply it.
fn wants_runtime_param(
    types: &radix_types::TypeTable,
    func: &HirFunction,
    size: &HirTypeParam,
    mentions: &VacuaSizes<'_>,
    reads: &FxHashSet<radix_hir::DefId>,
) -> bool {
    let read_as_value = reads.contains(&size.def_id);
    let shape_mention = mentions.contains(&size.name);
    (read_as_value || shape_mention) && axis_source(types, func, size, false).is_none()
}

/// Whether a witness-less runtime size carries a whole shape (`tensor<T, S>`)
/// rather than a scalar axis, so its Go parameter is `[]int`.
fn whole_shape_param(
    size: &HirTypeParam,
    mentions: &VacuaSizes<'_>,
    reads: &FxHashSet<radix_hir::DefId>,
) -> bool {
    !reads.contains(&size.def_id)
        && !mentions.axes.contains(&size.name)
        && !mentions.ranged.contains(&size.name)
        && mentions.whole_shapes.contains(&size.name)
}

/// The witness-less size parameters a free function takes as leading run-time
/// parameters; `GoCodegen` delegates to the shared descriptor core.
pub(crate) fn unbound_size_params(
    codegen: &GoCodegen<'_>,
    func: &HirFunction,
) -> Vec<(usize, Symbol, bool)> {
    unbound_size_param_descriptors(codegen.types, func)
}

/// The witness-less size parameters a free function takes as leading run-time
/// parameters, with their position among the function's `size` parameters —
/// the position of the call's marked size argument that fills them.
///
/// Public so a carried provider's exported functions share the exact admission
/// the provider's own emission computes: a consumer module reads these across
/// the import edge and fills the provider's leading slots at the call site.
#[must_use]
pub fn unbound_size_param_descriptors(
    types: &radix_types::TypeTable,
    func: &HirFunction,
) -> Vec<(usize, Symbol, bool)> {
    let Some(body) = &func.body else {
        return Vec::new();
    };
    let reads = body_value_reads(func);
    let mut mentions = VacuaSizes {
        types,
        axes: FxHashSet::default(),
        whole_shapes: FxHashSet::default(),
        ranged: FxHashSet::default(),
    };
    mentions.visit_block(body);
    func.type_params
        .iter()
        .filter(|param| param.kind == GenericParamKind::Size)
        .enumerate()
        .filter(|(_, size)| {
            (reads.contains(&size.def_id) || mentions.contains(&size.name))
                && wants_runtime_param(types, func, size, &mentions, &reads)
        })
        .map(|(index, size)| (index, size.name, whole_shape_param(size, &mentions, &reads)))
        .collect()
}

/// Repeated scalar size parameters must agree before the function body runs.
/// Each entry is the full condition of one check.
///
/// A present optional tensor (`tensor<f32, [N]> ∪ none … coalesce null`) is a
/// nilable Go pointer, so its extent reads through the pointer and the check
/// runs only when every optional operand of the pair is present. Every prior
/// occurrence is kept, not just the first: when the first optional tensor is
/// absent but two later ones are present, their pair must still be checked.
fn repeated_size_axes(codegen: &GoCodegen<'_>, func: &HirFunction) -> Vec<String> {
    /// The nil guard and the extent of one axis of a parameter.
    fn axis_extent(
        codegen: &GoCodegen<'_>,
        param: &HirParam,
        axis: usize,
    ) -> (Option<String>, String) {
        let place = codegen.place_name(param.def_id);
        let mut ty = param.ty;
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = codegen.types.get(ty) {
            ty = *inner;
        }
        match codegen.types.get(ty) {
            Type::Option(_) => (
                Some(format!("{place} != nil")),
                format!("(*{place}).Magnitudines()[{axis}]"),
            ),
            _ => (None, format!("{place}.Magnitudines()[{axis}]")),
        }
    }
    let mut prior: FxHashMap<Symbol, Vec<(Option<String>, String)>> = FxHashMap::default();
    let mut checks = Vec::new();
    for param in &func.params {
        if param.optional && param.default.is_none() {
            continue;
        }
        let mut ty = param.ty;
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = codegen.types.get(ty) {
            ty = *inner;
        }
        if let Type::Option(inner) = codegen.types.get(ty) {
            ty = *inner;
        }
        let Type::Tensor(_, shape) = codegen.types.get(ty) else {
            continue;
        };
        let IndexExpr::Tuple(dims) = codegen.types.get_index(*shape) else {
            continue;
        };
        for (axis, dim) in dims.iter().enumerate() {
            let IndexExpr::Param(name) = codegen.types.get_index(*dim) else {
                continue;
            };
            if !func
                .type_params
                .iter()
                .any(|p| p.kind == GenericParamKind::Size && p.name == *name)
            {
                continue;
            }
            let (guard, extent) = axis_extent(codegen, param, axis);
            if let Some(previous) = prior.get(name) {
                for (previous_guard, previous_extent) in previous {
                    let mut conjuncts: Vec<String> =
                        previous_guard.iter().chain(guard.iter()).cloned().collect();
                    conjuncts.push(format!("{previous_extent} != {extent}"));
                    checks.push(conjuncts.join(" && "));
                }
            }
            prior.entry(*name).or_default().push((guard, extent));
        }
    }
    checks
}

pub(crate) fn needs_repeated_size_check(codegen: &GoCodegen<'_>, func: &HirFunction) -> bool {
    func.body.is_some()
        && func.err_ty.is_some()
        && !func.is_generator
        && !repeated_size_axes(codegen, func).is_empty()
}

/// Entry-time short declarations that define every size name the body reads.
///
/// # Errors
///
/// Returns [`CodegenError`] naming a size parameter that the body reads but no
/// tensor parameter axis can supply.
pub(crate) fn size_binding_lines(
    codegen: &GoCodegen<'_>,
    func: &HirFunction,
    allow_runtime_params: bool,
) -> Result<SizeBindings, CodegenError> {
    let mut bindings = SizeBindings::default();
    let reads = body_value_reads(func);
    let mut mentions = VacuaSizes {
        types: codegen.types,
        axes: FxHashSet::default(),
        whole_shapes: FxHashSet::default(),
        ranged: FxHashSet::default(),
    };
    if let Some(body) = &func.body {
        mentions.visit_block(body);
    }
    for size in func
        .type_params
        .iter()
        .filter(|param| param.kind == GenericParamKind::Size)
        .filter(|param| codegen.is_used(param.def_id) || mentions.contains(&param.name))
    {
        let name = codegen.resolve_symbol(size.name).to_owned();
        let Some((param, axis)) =
            axis_source(codegen.types, func, size, mentions.contains(&size.name))
        else {
            if allow_runtime_params
                && wants_runtime_param(codegen.types, func, size, &mentions, &reads)
            {
                let local = codegen.resolve_def(size.def_id).to_owned();
                let whole = whole_shape_param(size, &mentions, &reads);
                bindings.params.push((local.clone(), whole));
                bindings.names.insert(size.name, (local, whole));
                continue;
            }
            return Err(CodegenError {
                message: format!(
                    "size parameter `{name}` is read as a value but no tensor parameter axis names it, so Go codegen cannot bind it"
                ),
                args: vec![
                    DiagnosticArg::new("issue", "go_size_value_unbound"),
                    DiagnosticArg::new("size", name),
                ],
            });
        };
        let mut ty = param.ty;
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = codegen.types.get(ty) {
            ty = *inner;
        }
        let whole_witness = matches!(codegen.types.get(ty), Type::Tensor(_, shape) if matches!(codegen.types.get_index(*shape), IndexExpr::Param(name) if *name == size.name));
        if whole_witness
            && ((codegen.is_used(size.def_id) && mentions.contains(&size.name))
                || mentions.ranged.contains(&size.name))
        {
            return Err(CodegenError {
                message: format!(
                    "size parameter `{name}` cannot be used both as a whole tensor shape and as a scalar in Go codegen"
                ),
                args: vec![
                    DiagnosticArg::new("issue", "go_size_value_unbound"),
                    DiagnosticArg::new("size", name),
                ],
            });
        }
        let whole = whole_witness && !codegen.is_used(size.def_id);
        let extent = if whole {
            format!("{}.Magnitudines()", codegen.place_name(param.def_id))
        } else {
            format!(
                "{}.Magnitudines()[{axis}]",
                codegen.place_name(param.def_id)
            )
        };
        let local = codegen.resolve_def(size.def_id).to_owned();
        bindings.lines.push(format!("{local} := {extent}"));
        if mentions.ranged.contains(&size.name) {
            bindings.lines.push(format!("_ = {local}"));
        }
        if mentions.contains(&size.name) {
            bindings.names.insert(size.name, (local, whole));
        }
    }
    if needs_repeated_size_check(codegen, func) {
        if crate::types::throw_payload_stringifies(codegen, func.err_ty) {
            let zero = if let Some(ret) = func.ret_ty {
                let ty = crate::types::type_to_go(codegen, ret)?;
                if ty.is_empty() {
                    String::new()
                } else {
                    format!("{}, ", crate::types::zero_value_to_go(codegen, ret)?)
                }
            } else {
                String::new()
            };
            for condition in repeated_size_axes(codegen, func) {
                bindings.lines.push(format!(
                    "if {condition} {{ return {zero}fmt.Errorf(\"tensor shape mismatch\") }}"
                ));
            }
        } else {
            // A shape failure has no value of the declared nominal error type.
            // It must terminate rather than enter a catch expecting that type.
            let trap = crate::trap_form::fail(codegen, "tensor shape mismatch");
            for condition in repeated_size_axes(codegen, func) {
                bindings.lines.push(format!("if {condition} {{ {trap} }}"));
            }
        }
    }
    bindings.lines.extend(copy_param_lines(codegen, func)?);
    Ok(bindings)
}

/// Entry-time duplicates for `copy` parameters: the callee owns an
/// independent value it may write, so the caller's lists, sets, maps and the
/// storage inside a genus stay untouched.
fn copy_param_lines(
    codegen: &GoCodegen<'_>,
    func: &HirFunction,
) -> Result<Vec<String>, CodegenError> {
    let mut lines = Vec::new();
    for param in &func.params {
        let Type::Ref(radix_types::SemanticMutability::Copy, inner) = codegen.types.get(param.ty)
        else {
            continue;
        };
        let name = codegen.place_name(param.def_id);
        if let Some(copied) = crate::copy_value::copy_expr(codegen, *inner, &name)? {
            lines.push(format!("{name} = {copied}"));
        }
    }
    Ok(lines)
}

#[cfg(test)]
#[path = "size_binding_test.rs"]
mod tests;
