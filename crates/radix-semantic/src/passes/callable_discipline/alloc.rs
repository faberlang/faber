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

    fn is_interface_type(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                Type::Interface(_) => return true,
                _ => return false,
            }
        }
    }

    fn is_none_or_error_type(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Primitive(Primitive::None | Primitive::Never) | Type::Error => return true,
                _ => return false,
            }
        }
    }

    /// Reject implicit boxing of a concrete value into an interface carrier.
    ///
    /// Typecheck overwrites `Path.ty` with the expected slot type during store
    /// checking, so consult the binding's own declared type first to distinguish
    /// passing an existing interface value from boxing a concrete class instance.
    pub(super) fn check_interface_boxing(
        &mut self,
        target_ty: TypeId,
        source: &HirExpression,
        span: Span,
    ) {
        if !self.is_interface_type(target_ty) {
            return;
        }
        if matches!(source.kind, HirExpressionKind::Struct(..)) {
            self.check_allocating_type(target_ty, span);
            return;
        }
        let source_ty = match &source.kind {
            HirExpressionKind::Path(def_id) => self
                .binding_types
                .get(def_id)
                .copied()
                .or_else(|| self.resolver.get_symbol(*def_id).and_then(|s| s.ty))
                .or(source.ty),
            _ => source.ty,
        };
        let Some(src) = source_ty else {
            return;
        };
        if self.is_interface_type(src) || self.is_none_or_error_type(src) {
            return;
        }
        self.check_allocating_type(target_ty, span);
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
