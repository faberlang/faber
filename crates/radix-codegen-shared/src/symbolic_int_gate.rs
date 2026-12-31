//! Detection of symbolic integer widths reachable from types the emitted module uses.
//!
//! The gate walks analyzed HIR for the type roots the backends can emit (signatures,
//! declarations, and expression/local types) and then closes those roots over the interned type
//! graph. An interned symbolic integer that no emitted declaration or expression mentions is not a
//! refusal. HIR nodes and the arena must come from the same analysis; missing expression types are
//! skipped rather than repaired. No HIR, side table or arena is mutated, and no I/O is performed.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{
    HirVisitor, walk_cape, walk_expr, walk_field, walk_function, walk_item, walk_local,
    walk_pattern, walk_program,
};
use radix_hir::{
    HirCatch, HirExpression, HirExpressionKind, HirField, HirFunction, HirItem, HirItemKind,
    HirLocal, HirModule, HirParam, HirPattern, HirTypeParam, HirTypeParamConstraint, HirVariant,
    HirVariantField,
};
use radix_target::Target;
use radix_types::{AppliedArg, ContractRef, SemanticGenericParamDefault, Type, TypeId, TypeTable};
use std::collections::HashSet;

const ISSUE: &str = "param_int_width_target_unsupported";

/// Reject a symbolic parameterized integer (`signed[W]` / `unsigned[W]`) that the emitted module
/// actually mentions.
///
/// `hir` and `types` must belong to the same analysis. An empty or symbolic-free module generates
/// cleanly even when an unused symbolic integer is interned in `types`.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `param_int_width_target_unsupported_not_yet`, the type
/// spelling, and the target's canonical CLI spelling for the first reachable symbolic integer in HIR
/// visitor order.
pub fn reject_symbolic_int_type(
    hir: &HirModule,
    types: &TypeTable,
    target: Target,
) -> Result<(), CodegenError> {
    let Some(spelling) = symbolic_int_in_hir(hir, types) else {
        return Ok(());
    };
    let issue = if spelling == "bits[W]" {
        "non_byte_bits_target_unsupported_not_yet"
    } else {
        ISSUE
    };
    Err(CodegenError::not_yet(
        format!("the parameterized type `{spelling}` has no {target} lowering yet"),
        vec![
            DiagnosticArg::new("issue", issue),
            DiagnosticArg::new("type", spelling),
            DiagnosticArg::new("target", target.as_str()),
        ],
    ))
}

/// Find the first symbolic integer reachable from a type the module's HIR mentions.
///
/// Roots are the signature, declaration and binding types the backends emit, plus the type
/// operands carried outside an expression's own `ty` (explicit call type arguments, ascription and
/// conversion targets, closure return/error types, `↦` targets, and the loop, catch and reduction
/// state slots). Nominal declaration members are supplied as declaration roots; they are not type
/// graph edges. Roots outside `types` are ignored so a foreign or stale identifier cannot panic
/// this gate.
#[must_use]
pub fn symbolic_int_in_hir(hir: &HirModule, types: &TypeTable) -> Option<&'static str> {
    types_in_hir(hir, types, |ty| match ty {
        Type::SymbolicSigned { .. } => Some("signed[W]"),
        Type::SymbolicUnsigned { .. } => Some("unsigned[W]"),
        Type::SymbolicBits { .. } => Some("bits[W]"),
        _ => None,
    })
}

/// Collect every `TypeId` the module's declarations and expressions mention.
///
/// Traversal is structural HIR order, so the first refusal is reproducible. Method annotations are
/// not visited (the default method walker skips them), and a constant's authored `static`
/// initializer is not a root because only the folded value is emitted.
pub(crate) struct TypeRoots<'a> {
    roots: &'a mut Vec<TypeId>,
}

impl<'a> TypeRoots<'a> {
    pub(crate) fn new(roots: &'a mut Vec<TypeId>) -> Self {
        Self { roots }
    }

    pub(crate) fn push(&mut self, ty: Option<TypeId>) {
        if let Some(ty) = ty {
            self.roots.push(ty);
        }
    }

    pub(crate) fn extend(&mut self, tys: impl IntoIterator<Item = TypeId>) {
        self.roots.extend(tys);
    }

    pub(crate) fn extend_contracts(&mut self, contracts: &[ContractRef]) {
        self.extend(
            contracts
                .iter()
                .flat_map(|contract| contract.args.iter().copied()),
        );
    }

    pub(crate) fn extend_variant_fields(&mut self, fields: &[HirVariantField]) {
        self.extend(fields.iter().map(|field| field.ty));
    }

    pub(crate) fn visit_function_signature(&mut self, function: &HirFunction) {
        self.push(function.ret_ty);
        self.push(function.err_ty);
    }

    pub(crate) fn visit_pattern_types(&mut self, pattern: &HirPattern) {
        match pattern {
            HirPattern::TypeTest { ty, .. } => self.roots.push(*ty),
            HirPattern::Family { resolved, .. } => self.push(*resolved),
            _ => {}
        }
    }

    pub(crate) fn visit_expr_types(&mut self, expr: &HirExpression) {
        self.push(expr.ty);
        match &expr.kind {
            HirExpressionKind::Call(_, type_args, _, _)
            | HirExpressionKind::MethodCall(_, _, type_args, _, _) => {
                self.extend(type_args.iter().copied());
            }
            HirExpressionKind::Tuple(_, Some(type_args)) => {
                self.extend(type_args.iter().copied());
            }
            HirExpressionKind::Closure(_, ret_ty, err_ty, _) => {
                self.push(*ret_ty);
                self.push(*err_ty);
            }
            HirExpressionKind::Ascribe { target, .. } => self.roots.push(*target),
            HirExpressionKind::Conversion { target, .. } => match target {
                radix_hir::HirConversionTarget::Type(ty) => self.roots.push(*ty),
            },
            HirExpressionKind::Widen { from, to, .. } => {
                self.roots.push(*from);
                self.roots.push(*to);
            }
            HirExpressionKind::TypeCheck { ty, .. } => self.roots.push(*ty),
            HirExpressionKind::CarriedReduce { state_ty, .. } => self.push(*state_ty),
            HirExpressionKind::CallDefault { err_ty, .. } => self.push(*err_ty),
            HirExpressionKind::For { binding_ty, .. } => self.push(*binding_ty),
            _ => {}
        }
    }
}

impl HirVisitor for TypeRoots<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Struct(strukt) => self.extend_contracts(&strukt.implements),
            HirItemKind::Enum(enumeratio) => {
                self.extend(enumeratio.commune_fields.iter().map(|field| field.ty));
            }
            HirItemKind::Interface(interfacium) => {
                for method in &interfacium.methods {
                    self.push(method.ret_ty);
                    self.push(method.err_ty);
                }
            }
            HirItemKind::TypeAlias(alias) => self.roots.push(alias.ty),
            HirItemKind::Schema(schema) => {
                self.extend(schema.columns.iter().map(|column| column.ty));
            }
            HirItemKind::Constant(constant) => self.push(constant.ty),
            HirItemKind::Space(space) => {
                for axis in &space.axes {
                    self.roots.push(axis.ty);
                }
                for method in &space.methods {
                    self.roots.push(method.ret_ty);
                }
            }
            HirItemKind::Function(_) | HirItemKind::Import(_) => {}
        }
        walk_item(self, item);
    }

    fn visit_function(&mut self, function: &HirFunction) {
        self.visit_function_signature(function);
        walk_function(self, function);
    }

    fn visit_type_param(&mut self, type_param: &HirTypeParam) {
        if let HirTypeParamConstraint::OneOf(members) = &type_param.constraint {
            self.extend(members.iter().copied());
        }
        if let HirTypeParamConstraint::Implements(contracts) = &type_param.constraint {
            self.extend_contracts(contracts);
        }
        if let Some(SemanticGenericParamDefault::Type(ty)) = &type_param.default {
            self.roots.push(*ty);
        }
    }

    fn visit_param(&mut self, param: &HirParam) {
        self.roots.push(param.ty);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    fn visit_field(&mut self, field: &HirField) {
        self.roots.push(field.ty);
        walk_field(self, field);
    }

    fn visit_variant(&mut self, variant: &HirVariant) {
        self.extend_variant_fields(&variant.fields);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.push(local.ty);
        walk_local(self, local);
    }

    fn visit_cape(&mut self, cape: &HirCatch) {
        self.push(cape.binding_ty);
        walk_cape(self, cape);
    }

    fn visit_pattern(&mut self, pattern: &HirPattern) {
        self.visit_pattern_types(pattern);
        walk_pattern(self, pattern);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.visit_expr_types(expr);
        walk_expr(self, expr);
    }
}

/// Find a symbolic integer inside the supplied type graph, including nested types.
///
/// Roots and all reachable type IDs must belong to `types`. Nominal declaration
/// bodies are not stored in the type arena and must be supplied separately.
///
/// # Panics
///
/// Panics if a reachable type ID is not in `types`.
pub fn symbolic_int_in_types(
    types: &TypeTable,
    roots: impl IntoIterator<Item = TypeId>,
) -> Option<&'static str> {
    find_type(types, roots, |ty| match ty {
        Type::SymbolicSigned { .. } => Some("signed[W]"),
        Type::SymbolicUnsigned { .. } => Some("unsigned[W]"),
        Type::SymbolicBits { .. } => Some("bits[W]"),
        _ => None,
    })
}

/// Find a type reachable from the analyzed HIR's type roots.
#[must_use]
pub fn types_in_hir<T>(
    hir: &HirModule,
    types: &TypeTable,
    predicate: impl Fn(&Type) -> Option<T>,
) -> Option<T> {
    let mut roots = Vec::new();
    walk_program(&mut TypeRoots { roots: &mut roots }, hir);
    find_type(
        types,
        roots
            .into_iter()
            .filter(|id| (id.0 as usize) < types.type_count()),
        predicate,
    )
}

fn find_type<T>(
    types: &TypeTable,
    roots: impl IntoIterator<Item = TypeId>,
    predicate: impl Fn(&Type) -> Option<T>,
) -> Option<T> {
    let mut seen = HashSet::new();
    let mut pending: Vec<_> = roots.into_iter().collect();
    // The stack pops from the end, but HIR roots arrive in visitor order.
    pending.reverse();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let ty = types.get(id);
        if let Some(found) = predicate(ty) {
            return Some(found);
        }
        push_child_types(ty, &mut pending);
    }
    None
}

pub(crate) fn push_child_types(ty: &Type, pending: &mut Vec<TypeId>) {
    match ty {
        Type::Array(t)
        | Type::Queue(t)
        | Type::Stack(t)
        | Type::Set(t)
        | Type::Promise(t)
        | Type::Cursor(t)
        | Type::Atomic(t)
        | Type::Complex(t)
        | Type::Range(t, _)
        | Type::Option(t)
        | Type::Ref(_, t)
        | Type::Alias(_, t)
        | Type::BoundedArray { element: t, .. }
        | Type::RangedArray { element: t, .. }
        | Type::BoundedQueue { element: t, .. }
        | Type::BoundedStack { element: t, .. }
        | Type::Heap { element: t, .. }
        | Type::Tensor(t, _)
        | Type::Vector(t, _)
        | Type::Matrix(t, _)
        | Type::Sparse(t, _) => pending.push(*t),
        Type::Map(a, b)
        | Type::Ledger(a, b)
        | Type::PromiseFailable(a, b)
        | Type::AsyncCursor(a, b) => pending.extend([*a, *b]),
        Type::Record(fields) => pending.extend(fields.values().copied()),
        Type::Func(sig) => {
            pending.push(sig.ret);
            pending.extend(sig.err);
            pending.extend(sig.params.iter().map(|p| p.ty));
            pending.extend(sig.type_params.iter().filter_map(|p| match &p.default {
                Some(SemanticGenericParamDefault::Type(t)) => Some(*t),
                _ => None,
            }));
        }
        Type::Applied(base, args) => {
            pending.push(*base);
            pending.extend(args.iter().filter_map(|arg| match arg {
                AppliedArg::Type(t) => Some(*t),
                _ => None,
            }));
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
            pending.extend(members.iter().copied());
        }
        Type::Point(space) | Type::Field { domain: space, .. } => {
            fn push_space_types(space: &radix_types::SpaceRef, pending: &mut Vec<TypeId>) {
                match space {
                    radix_types::SpaceRef::Named(_) => {}
                    radix_types::SpaceRef::Specialize { base, args } => {
                        push_space_types(base, pending);
                        for arg in args {
                            if let radix_types::AppliedArg::Type(ty) = arg {
                                pending.push(*ty);
                            }
                        }
                    }
                    radix_types::SpaceRef::Refine { base, .. }
                    | radix_types::SpaceRef::Apply { base, .. } => push_space_types(base, pending),
                    radix_types::SpaceRef::Mapping {
                        domain: left,
                        codomain: right,
                    }
                    | radix_types::SpaceRef::Binder {
                        domain: left,
                        body: right,
                        ..
                    }
                    | radix_types::SpaceRef::Binary { left, right, .. }
                    | radix_types::SpaceRef::Relation { left, right } => {
                        push_space_types(left, pending);
                        push_space_types(right, pending);
                    }
                }
            }
            push_space_types(space, pending);
            if let Type::Field { element, .. } = ty {
                pending.push(*element);
            }
        }
        Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::Rational
        | Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. }
        | Type::SymbolicDecimal { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => {}
    }
}

#[cfg(test)]
#[path = "symbolic_int_gate_test.rs"]
mod tests;

/// Reject rational types reachable from Go HIR.
///
/// # Errors
/// Returns the rational target refusal for a reachable rational type.
pub fn reject_go_rational_in_hir(hir: &HirModule, types: &TypeTable) -> Result<(), CodegenError> {
    crate::reject_rational_in_hir(hir, types, "go")
}
