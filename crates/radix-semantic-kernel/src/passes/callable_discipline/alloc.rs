//! Allocation-family checks, type peeling, copy-marker checks, and interface-boxing detection.
//!
//! Shared between `StaticVerifier` (`walk.rs` / `calls.rs`) and `FactScanner` (`facts.rs`) so
//! verification and fixed-point inference apply the exact same static falsifiers.

use super::StaticVerifier;
use crate::passes::kernel_legality::ModuleFacts;
use crate::passes::kernel_legality_types::{allocating_family, direct_allocating_family};
use crate::{AccessMarker, Primitive, Resolver, Type, TypeId, TypeTable};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirCallArg, HirExpression, HirExpressionKind,
    HirLiteral, HirLocal, HirNonNullKind, HirOptionalChainKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::FuncSig;

impl StaticVerifier<'_> {
    pub(super) fn check_allocating_type(&mut self, ty: TypeId, span: Span) {
        if let Some(family) = allocating_family(ty, self.types, self.facts) {
            self.report_allocation(family, span);
        }
    }

    pub(super) fn check_direct_allocating_type(&mut self, ty: TypeId, span: Span) {
        if let Some(family) = direct_allocating_family(ty, self.types, self.facts) {
            self.report_allocation(family, span);
        }
    }

    /// Reject implicit boxing of a concrete value into an interface carrier.
    pub(super) fn check_interface_boxing(
        &mut self,
        target_ty: TypeId,
        source: &HirExpression,
        span: Span,
    ) {
        if is_interface_boxing(
            target_ty,
            source,
            self.types,
            self.resolver,
            &self.binding_types,
        ) {
            self.check_allocating_type(target_ty, span);
        }
    }

    pub(super) fn check_copy_args(&mut self, args: &[HirCallArg]) {
        for arg in args {
            if arg.marker == Some(HirArgMarker::Copy)
                && let Some(ty) = arg.expr.ty
            {
                self.check_allocating_type(ty, arg.span);
            }
        }
    }

    pub(super) fn check_param_interface_boxing(
        &mut self,
        param_types: &[TypeId],
        args: &[HirCallArg],
    ) {
        for (&param_ty, arg) in param_types.iter().zip(args.iter()) {
            self.check_interface_boxing(param_ty, &arg.expr, arg.span);
        }
    }
}

fn peel_wrappers(
    mut ty: TypeId,
    types: &TypeTable,
    peel_option: bool,
    peel_applied: bool,
) -> TypeId {
    loop {
        if let Type::Alias(_, inner) | Type::Ref(_, inner) = types.get(ty) {
            ty = *inner;
        } else if peel_option && let Type::Option(inner) = types.get(ty) {
            ty = *inner;
        } else if peel_applied && let Type::Applied(base, _) = types.get(ty) {
            ty = *base;
        } else {
            return ty;
        }
    }
}

pub(super) fn func_sig_from_type(ty: TypeId, types: &TypeTable) -> Option<&FuncSig> {
    if let Type::Func(sig) = types.get(peel_wrappers(ty, types, true, false)) {
        Some(sig)
    } else {
        None
    }
}

pub(super) fn struct_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    if let Type::Struct(def_id) = types.get(peel_wrappers(ty, types, false, true)) {
        Some(*def_id)
    } else {
        None
    }
}

pub(super) fn interface_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    if let Type::Interface(def_id) = types.get(peel_wrappers(ty, types, false, true)) {
        Some(*def_id)
    } else {
        None
    }
}

/// Return the local's type when its access marker triggers an implicit copy not already covered
/// by a `copy` marker on the initializer expression.
pub(super) fn unmarked_copy_local_type(local: &HirLocal, types: &TypeTable) -> Option<TypeId> {
    let local_ty = local.ty?;
    let init_is_copy_marked = local.init.as_ref().is_some_and(|init| {
        matches!(
            init.kind,
            HirExpressionKind::Marked {
                marker: HirArgMarker::Copy,
                ..
            }
        )
    });
    (types.peel_access_marker(local_ty).0 == Some(AccessMarker::Copy) && !init_is_copy_marked)
        .then_some(local_ty)
}

/// Return whether any argument carries an allocating `copy` marker.
pub(super) fn has_allocating_copy_arg(
    args: &[HirCallArg],
    types: &TypeTable,
    facts: &ModuleFacts,
) -> bool {
    args.iter().any(|arg| {
        arg.marker == Some(HirArgMarker::Copy)
            && arg
                .expr
                .ty
                .is_some_and(|ty| allocating_family(ty, types, facts).is_some())
    })
}

/// Single-source static action classification for one HIR expression.
///
/// Shared by `StaticVerifier` (`walk.rs`) and `FactScanner` (`facts.rs`) so
/// verification and fixed-point inference dispatch identically over every
/// `HirExpressionKind` variant without wildcard fallbacks.
pub(super) enum StaticExprAction<'a> {
    Allocating(TypeId),
    DirectAllocating(TypeId),
    AllocatingFamily(&'static str),
    Assign {
        target: &'a HirExpression,
        value: &'a HirExpression,
    },
    Call {
        callee: &'a HirExpression,
        args: &'a [HirCallArg],
    },
    MethodCall {
        receiver: &'a HirExpression,
        method: Symbol,
        type_arg_count: usize,
        args: &'a [HirCallArg],
        result_ty: Option<TypeId>,
    },
    None,
}

/// Classify a non-closure HIR expression for static checking and fact scanning.
///
/// Exhaustive over `HirExpressionKind` so new expression variants force an
/// explicit static-discipline decision rather than falling through silently.
pub(super) fn classify_static_expr<'a>(
    expr: &'a HirExpression,
    types: &TypeTable,
) -> StaticExprAction<'a> {
    match &expr.kind {
        // Bare string literals live in static rodata with zero heap allocation, and
        // `null` (`Nil`) never allocates even when checked against an optional
        // allocating slot (`string ∪ none`, `Box ∪ none`, etc.). Formatted strings
        // (`FormatCall` / `Format`) and concatenation (`Binary`) remain checked below.
        HirExpressionKind::Literal(HirLiteral::String(_) | HirLiteral::Nil) => {
            StaticExprAction::None
        }
        HirExpressionKind::FormatCall(..)
        | HirExpressionKind::Format { .. }
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::Sort { .. }
        | HirExpressionKind::SortKeys { .. } => expr
            .ty
            .map_or(StaticExprAction::None, StaticExprAction::Allocating),
        HirExpressionKind::Array(_)
        | HirExpressionKind::Struct(..)
        | HirExpressionKind::Tuple(..)
        | HirExpressionKind::Conversion { .. }
        | HirExpressionKind::Widen { .. }
        | HirExpressionKind::Unary(_, _) => expr
            .ty
            .map_or(StaticExprAction::None, StaticExprAction::DirectAllocating),
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => {
            let effective = expr.ty.unwrap_or(*target);
            if entries.is_none()
                && matches!(
                    source.kind,
                    HirExpressionKind::Literal(HirLiteral::String(_))
                )
                && matches!(
                    types.get(types.peel_access_marker(effective).1),
                    Type::Primitive(Primitive::String) | Type::BoundedString { .. }
                )
            {
                StaticExprAction::None
            } else if entries.is_none()
                && matches!(
                    source.kind,
                    HirExpressionKind::Empty | HirExpressionKind::Array(_)
                )
                && source.ty.is_some_and(|src| types.equals(src, effective))
            {
                StaticExprAction::None
            } else {
                StaticExprAction::DirectAllocating(effective)
            }
        }
        HirExpressionKind::ConversionAssign { target, .. } => expr
            .ty
            .or(target.ty)
            .map_or(StaticExprAction::None, StaticExprAction::DirectAllocating),
        HirExpressionKind::Binary(op, _, _) => (!matches!(op, HirBinOp::Coalesce))
            .then_some(expr.ty)
            .flatten()
            .map_or(StaticExprAction::None, StaticExprAction::DirectAllocating),
        HirExpressionKind::Marked {
            marker: HirArgMarker::Copy,
            expr: inner,
        } => expr
            .ty
            .or(inner.ty)
            .map_or(StaticExprAction::None, StaticExprAction::Allocating),
        HirExpressionKind::CopyInto { target, value } => target
            .ty
            .or(value.ty)
            .map_or(StaticExprAction::None, StaticExprAction::Allocating),
        HirExpressionKind::SinkInto { sink, .. } => sink
            .ty
            .filter(|ty| {
                matches!(
                    types.get(types.peel_access_marker(*ty).1),
                    Type::Heap { .. }
                )
            })
            .map_or(StaticExprAction::None, StaticExprAction::Allocating),
        HirExpressionKind::Assign(target, value) => StaticExprAction::Assign { target, value },
        HirExpressionKind::Call(callee, _, args, _)
        | HirExpressionKind::OptionalChain(callee, HirOptionalChainKind::Call(args))
        | HirExpressionKind::NonNull(callee, HirNonNullKind::Call(args)) => {
            StaticExprAction::Call { callee, args }
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
            StaticExprAction::MethodCall {
                receiver,
                method: *method,
                type_arg_count: type_args.len(),
                args,
                result_ty: expr.ty,
            }
        }
        HirExpressionKind::ReadLine => expr.ty.map_or(
            StaticExprAction::AllocatingFamily(Primitive::String.canonical_name()),
            StaticExprAction::Allocating,
        ),
        HirExpressionKind::Route { .. } => StaticExprAction::AllocatingFamily("route"),
        // A field map builds a new record, so its result allocates.
        HirExpressionKind::MapFields { .. } => expr
            .ty
            .map_or(StaticExprAction::None, StaticExprAction::Allocating),
        // A range index copies the window into a fresh container, so it allocates
        // even when the result type alone would not say so. An index is otherwise a
        // read of one existing element and stays a read regardless of its result
        // type (arm below); optional and non-null index forms take a single
        // position and stay reads too.
        HirExpressionKind::Index(_, index) if index_has_slice_range(index) => expr
            .ty
            .map_or(StaticExprAction::None, StaticExprAction::Allocating),
        // Closures are handled before `classify_static_expr`; remaining variants are
        // non-allocating reads, non-copy markers, control flow, or checked via nested exprs.
        HirExpressionKind::Marked {
            marker: HirArgMarker::Ref | HirArgMarker::Mut | HirArgMarker::Own | HirArgMarker::Axis,
            ..
        }
        | HirExpressionKind::Path(_)
        | HirExpressionKind::Gradient { .. }
        | HirExpressionKind::Field(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::OptionalChain(
            _,
            HirOptionalChainKind::Member(_) | HirOptionalChainKind::Index(_),
        )
        | HirExpressionKind::NonNull(
            _,
            HirNonNullKind::Value | HirNonNullKind::Member(_) | HirNonNullKind::Index(_),
        )
        | HirExpressionKind::Block(_)
        | HirExpressionKind::If { .. }
        | HirExpressionKind::Match { .. }
        | HirExpressionKind::PolicyDispatch { .. }
        | HirExpressionKind::PolicyTest { .. }
        | HirExpressionKind::For { .. }
        | HirExpressionKind::ForLockstep { .. }
        | HirExpressionKind::ForFields { .. }
        | HirExpressionKind::ForRange { .. }
        | HirExpressionKind::Range { .. }
        | HirExpressionKind::Comptime(_)
        | HirExpressionKind::Embed { .. }
        | HirExpressionKind::Assert { .. }
        | HirExpressionKind::Panic(_)
        | HirExpressionKind::Throw(_)
        | HirExpressionKind::Handled { .. }
        | HirExpressionKind::Trap(_)
        | HirExpressionKind::CallDefault { .. }
        | HirExpressionKind::Closure(..)
        | HirExpressionKind::LegacySuspend(..)
        | HirExpressionKind::ReturnAwait(..)
        | HirExpressionKind::Await(..)
        | HirExpressionKind::Yield(..)
        | HirExpressionKind::Ref(..)
        | HirExpressionKind::Deref(_)
        | HirExpressionKind::TypeCheck { .. }
        | HirExpressionKind::Error
        | HirExpressionKind::Reduction { .. }
        | HirExpressionKind::CarriedReduction { .. }
        | HirExpressionKind::CarriedReduce { .. }
        | HirExpressionKind::Scan { .. }
        | HirExpressionKind::ShapedConversion(_)
        | HirExpressionKind::ShapedConversionAssign(_)
        | HirExpressionKind::ShapedCompare { .. }
        | HirExpressionKind::PointConstruct { .. }
        | HirExpressionKind::SpaceSpecialize { .. } => StaticExprAction::None,
    }
}

/// Whether an index expression selects a range window instead of one element.
///
/// A bare range (`xs[0 ‥ 2]`) or an axis list holding one (`m[0 ‥ 2, 1 ‥ 3]`)
/// copies the window into a fresh container; every other index form reads one
/// element.
fn index_has_slice_range(index: &HirExpression) -> bool {
    match &index.kind {
        HirExpressionKind::Range { .. } => true,
        HirExpressionKind::Array(elements) => elements.iter().any(|element| {
            matches!(
                element,
                HirArrayElement::Expr(expr)
                    if matches!(expr.kind, HirExpressionKind::Range { .. })
            )
        }),
        _ => false,
    }
}

/// Type checking can overwrite a path's type with the expected interface type.
/// Prefer its binding type when deciding whether an interface box is needed.
pub(super) fn is_interface_boxing(
    target: TypeId,
    source: &HirExpression,
    types: &TypeTable,
    resolver: &Resolver,
    bindings: &FxHashMap<DefId, TypeId>,
) -> bool {
    let is_interface = |ty: TypeId| {
        matches!(
            types.get(peel_wrappers(ty, types, true, true)),
            Type::Interface(_)
        )
    };
    if !is_interface(target) {
        return false;
    }
    if matches!(source.kind, HirExpressionKind::Struct(..)) {
        return true;
    }
    let source_ty = if let HirExpressionKind::Path(def) = &source.kind {
        bindings
            .get(def)
            .copied()
            .or_else(|| resolver.get_symbol(*def).and_then(|s| s.ty))
            .or(source.ty)
    } else {
        source.ty
    };
    let Some(src) = source_ty else {
        return false;
    };
    if is_interface(src) {
        return false;
    }
    !matches!(
        types.get(peel_wrappers(src, types, false, false)),
        Type::Primitive(Primitive::None | Primitive::Never) | Type::Error
    )
}
