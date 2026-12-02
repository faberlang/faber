//! Allocation-family checks, type peeling, copy-marker checks, and interface-boxing detection.

use super::StaticVerifier;
use crate::passes::kernel_legality_types::allocating_family;
use crate::{Primitive, Type, TypeId};
use radix_hir::{DefId, HirArgMarker, HirCallArg, HirExpression, HirExpressionKind};
use radix_lexer::Span;
use radix_types::FuncSig;

impl StaticVerifier<'_> {
    pub(super) fn check_allocating_type(&mut self, ty: TypeId, span: Span) {
        if let Some(family) = allocating_family(ty, self.types, self.facts) {
            self.report_allocation(family, span);
        }
    }

    pub(super) fn func_sig_from_type(&self, mut ty: TypeId) -> Option<&FuncSig> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Func(sig) => return Some(sig),
                _ => return None,
            }
        }
    }

    pub(super) fn struct_def_from_type(&self, mut ty: TypeId) -> Option<DefId> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                Type::Struct(def_id) => return Some(*def_id),
                _ => return None,
            }
        }
    }

    pub(super) fn interface_def_from_type(&self, mut ty: TypeId) -> Option<DefId> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                Type::Interface(def_id) => return Some(*def_id),
                _ => return None,
            }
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

/// Type checking can overwrite a path's type with the expected interface type.
/// Prefer its binding type when deciding whether an interface box is needed.
pub(super) fn is_interface_boxing(
    target: TypeId,
    source: &HirExpression,
    types: &crate::TypeTable,
    resolver: &crate::Resolver,
    bindings: &handroll::FxHashMap<DefId, TypeId>,
) -> bool {
    fn is_interface(mut ty: TypeId, types: &crate::TypeTable) -> bool {
        loop {
            match types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                Type::Interface(_) => return true,
                _ => return false,
            }
        }
    }
    if !is_interface(target, types) {
        return false;
    }
    if matches!(source.kind, HirExpressionKind::Struct(..)) {
        return true;
    }
    let source_ty = match &source.kind {
        HirExpressionKind::Path(def) => bindings
            .get(def)
            .copied()
            .or_else(|| resolver.get_symbol(*def).and_then(|s| s.ty))
            .or(source.ty),
        _ => source.ty,
    };
    let Some(mut src) = source_ty else {
        return false;
    };
    if is_interface(src, types) {
        return false;
    }
    loop {
        match types.get(src) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => src = *inner,
            Type::Primitive(Primitive::None | Primitive::Never) | Type::Error => return false,
            _ => return true,
        }
    }
}
