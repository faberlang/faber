//! Callee contract verification and unbounded receiver growth checks.

use super::StaticVerifier;
use crate::SymbolKind;
use crate::passes::kernel_legality_types::allocating_family;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::{is_mutating_receiver, lookup_method_for_type_id};
use radix_lexer::{Span, Symbol};

impl StaticVerifier<'_> {
    pub(super) fn check_call_target(
        &mut self,
        callee: &HirExpression,
        args: &[HirCallArg],
        call_span: Span,
    ) {
        self.check_copy_args(args);

        if let HirExpressionKind::Path(def_id) = &callee.kind
            && let Some(contract) = self.contracts.functions.get(def_id).cloned()
        {
            self.check_param_interface_boxing(&contract.param_types, args);
            if !contract.is_static {
                self.report(DiagnosticId::StaticCallForbidden, call_span);
            }
            return;
        }

        let callee_sig_info = callee
            .ty
            .and_then(|ty| self.func_sig_from_type(ty))
            .or_else(|| {
                if let HirExpressionKind::Path(def_id) = &callee.kind {
                    self.resolver
                        .get_symbol(*def_id)
                        .and_then(|symbol| symbol.ty)
                        .and_then(|ty| self.func_sig_from_type(ty))
                } else {
                    None
                }
            })
            .map(|sig| {
                (
                    sig.is_static,
                    sig.params.iter().map(|p| p.ty).collect::<Vec<_>>(),
                )
            });

        if let Some((is_static, param_types)) = callee_sig_info {
            self.check_param_interface_boxing(&param_types, args);
            if !is_static {
                self.report(DiagnosticId::StaticCallForbidden, call_span);
            }
        }
    }

    pub(super) fn check_method_call_target(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        call_span: Span,
    ) {
        self.check_copy_args(args);

        if let HirExpressionKind::Path(def_id) = &receiver.kind
            && let Some(symbol) = self.resolver.get_symbol(*def_id)
            && symbol.kind == SymbolKind::Module
        {
            if let Some(sig) = self
                .resolver
                .namespace_file_function_canonical(symbol.name, method)
            {
                let param_types: Vec<_> = sig.params.iter().map(|p| p.ty).collect();
                self.check_param_interface_boxing(&param_types, args);
            }
            if let Some((_, _, false)) = self
                .resolver
                .namespace_export_callable_discipline(symbol.name, method)
            {
                self.report(DiagnosticId::StaticCallForbidden, call_span);
            }
            return;
        }

        let Some(receiver_ty) = receiver.ty else {
            return;
        };

        if let Some(struct_def) = self.struct_def_from_type(receiver_ty) {
            if let Some(contract) = self
                .contracts
                .struct_methods
                .get(&(struct_def, method))
                .cloned()
            {
                self.check_param_interface_boxing(&contract.param_types, args);
                if !contract.is_static {
                    self.report(DiagnosticId::StaticCallForbidden, call_span);
                }
            } else if let Some(&ty) = self.contracts.struct_fields.get(&(struct_def, method))
                && let Some(sig) = self.func_sig_from_type(ty)
            {
                let is_static = sig.is_static;
                let param_types: Vec<_> = sig.params.iter().map(|p| p.ty).collect();
                self.check_param_interface_boxing(&param_types, args);
                if !is_static {
                    self.report(DiagnosticId::StaticCallForbidden, call_span);
                }
            }
            return;
        }

        if let Some(iface_def) = self.interface_def_from_type(receiver_ty) {
            if let Some(contract) = self
                .contracts
                .interface_methods
                .get(&(iface_def, method))
                .cloned()
            {
                self.check_param_interface_boxing(&contract.param_types, args);
                if !contract.is_static {
                    self.report(DiagnosticId::StaticCallForbidden, call_span);
                }
            }
            return;
        }

        // Unbounded collection growth/mutation on an allocating receiver is an allocation site.
        if let Some(family) = allocating_family(receiver_ty, self.types, self.facts)
            && lookup_method_for_type_id(
                receiver_ty,
                self.types,
                self.interner.resolve(method),
                args.len(),
            )
            .is_some_and(is_mutating_receiver)
        {
            self.report_allocation(family, call_span);
        }
    }
}
