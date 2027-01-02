//! Callee contract resolution, verification, and unbounded receiver growth checks.
//!
//! Resolution helpers are shared by `StaticVerifier` and `FactScanner` so inferred edges,
//! argument interface boxing, and signature-only contracts cannot drift from verification.

use super::StaticVerifier;
use super::alloc::{func_sig_from_type, interface_def_from_type, struct_def_from_type};
use super::signatures::CallableContracts;
use crate::passes::kernel_legality::ModuleFacts;
use crate::passes::kernel_legality_types::allocating_family;
use crate::{CollectionKind, Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_diagnostics::DiagnosticId;
use radix_hir::{DefId, HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::{
    IntrinsicId, IntrinsicMirKind, IntrinsicReceiver, is_allocating_intrinsic,
    is_mutating_receiver, lookup_method_for_type_id, lookup_method_generic,
    lookup_namespace_method, receivers_for_type_id,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{MirCollectionOp, TensorFamilyKind};

/// Read-only module context required to resolve call and method-call contracts.
pub(super) struct CallResolutionCtx<'a> {
    pub contracts: &'a CallableContracts,
    pub resolver: &'a Resolver,
    pub types: &'a TypeTable,
    pub facts: &'a ModuleFacts,
    pub interner: &'a Interner,
}

/// Resolved direct or indirect function call contract.
pub(super) enum ResolvedCall {
    /// Indexed function from `contracts.functions` (same-module function).
    Function {
        def_id: DefId,
        is_static: bool,
        is_pure: bool,
        param_types: Vec<TypeId>,
    },
    /// Function-typed callee (imported function, local/param binding, or expression).
    Signature {
        is_static: bool,
        is_pure: bool,
        param_types: Vec<TypeId>,
    },
    /// Unresolved or non-callable expression (already diagnosed earlier).
    Unknown,
}

/// Resolved method call contract or mutating intrinsic growth site.
pub(super) enum ResolvedMethodCall {
    /// Imported module namespace call (`ns.fn(...)`).
    Namespace {
        is_static: Option<bool>,
        is_pure: Option<bool>,
        param_types: Vec<TypeId>,
    },
    /// Struct method (`s.method(...)`), same-module or imported.
    StructMethod {
        struct_def: DefId,
        method: Symbol,
        is_static: bool,
        is_pure: bool,
        param_types: Vec<TypeId>,
    },
    /// Callable struct field (`s.field(...)`).
    StructField {
        is_static: bool,
        is_pure: bool,
        param_types: Vec<TypeId>,
    },
    /// Interface method (`iface.method(...)`); always signature-only.
    InterfaceMethod {
        is_static: bool,
        is_pure: bool,
        param_types: Vec<TypeId>,
    },
    /// Unbounded collection growth/mutation intrinsic on an allocating receiver.
    MutatingReceiverGrowth { family: &'static str },
    /// Intrinsic method that allocates a fresh heap/arena value (e.g. `trim`, `sorted`, `keys`).
    AllocatingIntrinsic { family: &'static str },
    /// Non-allocating intrinsic or unresolved call.
    Other,
}

pub(super) fn resolve_call_target(
    callee: &HirExpression,
    ctx: &CallResolutionCtx<'_>,
) -> ResolvedCall {
    if let HirExpressionKind::Path(def_id) = &callee.kind
        && let Some(contract) = ctx.contracts.functions.get(def_id)
    {
        return ResolvedCall::Function {
            def_id: *def_id,
            is_static: contract.is_static,
            is_pure: contract.is_pure,
            param_types: contract.param_types.clone(),
        };
    }

    let callee_sig = callee
        .ty
        .and_then(|ty| func_sig_from_type(ty, ctx.types))
        .or_else(|| {
            if let HirExpressionKind::Path(def_id) = &callee.kind {
                ctx.resolver
                    .get_symbol(*def_id)
                    .and_then(|symbol| symbol.ty)
                    .and_then(|ty| func_sig_from_type(ty, ctx.types))
            } else {
                None
            }
        });

    if let Some(sig) = callee_sig {
        ResolvedCall::Signature {
            is_static: sig.is_static,
            is_pure: sig.is_pure,
            param_types: sig.params.iter().map(|p| p.ty).collect(),
        }
    } else {
        ResolvedCall::Unknown
    }
}

pub(super) fn resolve_method_call_target(
    receiver: &HirExpression,
    method: Symbol,
    type_arg_count: usize,
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
    ctx: &CallResolutionCtx<'_>,
) -> ResolvedMethodCall {
    if let HirExpressionKind::Path(def_id) = &receiver.kind
        && let Some(symbol) = ctx.resolver.get_symbol(*def_id)
        && symbol.kind == SymbolKind::Module
    {
        if ctx.interner.resolve(symbol.name) == TensorFamilyKind::Tensor.canonical_name()
            && lookup_namespace_method(
                TensorFamilyKind::Tensor.canonical_name(),
                ctx.interner.resolve(method),
                args.len(),
            )
            .is_some()
        {
            let family = result_ty
                .and_then(|ty| allocating_family(ty, ctx.types, ctx.facts))
                .unwrap_or(TensorFamilyKind::Tensor.canonical_name());
            return ResolvedMethodCall::AllocatingIntrinsic { family };
        }
        let param_types = ctx
            .resolver
            .namespace_file_function_canonical(symbol.name, method)
            .map(|sig| sig.params.iter().map(|p| p.ty).collect())
            .unwrap_or_default();
        let is_static = ctx
            .resolver
            .namespace_export_callable_discipline(symbol.name, method)
            .map(|(_, _, is_static)| is_static);
        return ResolvedMethodCall::Namespace {
            is_pure: ctx.resolver.namespace_export_is_pure(symbol.name, method),
            is_static,
            param_types,
        };
    }

    let Some(receiver_ty) = receiver.ty else {
        return ResolvedMethodCall::Other;
    };

    if let Some(struct_def) = struct_def_from_type(receiver_ty, ctx.types) {
        if let Some(contract) = ctx.contracts.struct_methods.get(&(struct_def, method)) {
            return ResolvedMethodCall::StructMethod {
                struct_def,
                method,
                is_static: contract.is_static,
                is_pure: contract.is_pure,
                param_types: contract.param_types.clone(),
            };
        }
        if let Some(&ty) = ctx.contracts.struct_fields.get(&(struct_def, method))
            && let Some(sig) = func_sig_from_type(ty, ctx.types)
        {
            return ResolvedMethodCall::StructField {
                is_static: sig.is_static,
                is_pure: sig.is_pure,
                param_types: sig.params.iter().map(|p| p.ty).collect(),
            };
        }
        return ResolvedMethodCall::Other;
    }

    if let Some(iface_def) = interface_def_from_type(receiver_ty, ctx.types) {
        if let Some(contract) = ctx.contracts.interface_methods.get(&(iface_def, method)) {
            return ResolvedMethodCall::InterfaceMethod {
                is_static: contract.is_static,
                is_pure: contract.is_pure,
                param_types: contract.param_types.clone(),
            };
        }
        return ResolvedMethodCall::Other;
    }

    let method_name = radix_semantic_core::passes::shared::normalize_power_glyph_name(
        ctx.interner.resolve(method),
    );
    let entry =
        lookup_method_for_type_id(receiver_ty, ctx.types, method_name, args.len()).or_else(|| {
            receivers_for_type_id(receiver_ty, ctx.types)
                .iter()
                .find_map(|family| {
                    lookup_method_generic(*family, method_name, type_arg_count, args.len())
                })
        });
    if let Some(entry) = entry {
        // Unbounded collection growth/mutation on an allocating receiver is an allocation site.
        // Dense tensor element stores (`TensorSet`) mutate fixed pre-allocated storage in place.
        if is_mutating_receiver(entry)
            && !matches!(
                entry.mir_kind,
                IntrinsicMirKind::Collection(MirCollectionOp::TensorSet)
            )
            && let Some(family) = allocating_family(receiver_ty, ctx.types, ctx.facts)
        {
            return ResolvedMethodCall::MutatingReceiverGrowth { family };
        }
        let is_zero_copy_tensor_view = matches!(
            entry.mir_kind,
            IntrinsicMirKind::TensorSliceView | IntrinsicMirKind::TensorEdgePolicy
        ) || matches!(
            IntrinsicId::from_canonical_key(entry.faber_name),
            Some(
                IntrinsicId::Slice
                    | IntrinsicId::Shift
                    | IntrinsicId::Transpose
                    | IntrinsicId::Reshape
                    | IntrinsicId::Expanded
                    | IntrinsicId::Edge
            )
        );
        let allocates_tensor_result = matches!(
            entry.receiver,
            IntrinsicReceiver::Tensor | IntrinsicReceiver::Sparse
        ) && !is_zero_copy_tensor_view
            && result_ty.is_some_and(|ty| {
                let peeled = ctx.types.peel_access_marker(ty).1;
                matches!(ctx.types.get(peeled), Type::Tensor(..) | Type::Sparse(..))
            });
        if is_allocating_intrinsic(entry) || allocates_tensor_result {
            let family = result_ty
                .and_then(|ty| allocating_family(ty, ctx.types, ctx.facts))
                .or_else(|| allocating_family(receiver_ty, ctx.types, ctx.facts))
                .unwrap_or(CollectionKind::List.canonical_name());
            return ResolvedMethodCall::AllocatingIntrinsic { family };
        }
    }

    ResolvedMethodCall::Other
}

impl StaticVerifier<'_> {
    fn call_ctx(&self) -> CallResolutionCtx<'_> {
        CallResolutionCtx {
            contracts: &self.contracts,
            resolver: self.resolver,
            types: self.types,
            facts: self.facts,
            interner: self.interner,
        }
    }

    pub(super) fn check_call_target(
        &mut self,
        callee: &HirExpression,
        args: &[HirCallArg],
        call_span: Span,
    ) {
        self.check_copy_args(args);

        let resolved = resolve_call_target(callee, &self.call_ctx());
        match resolved {
            ResolvedCall::Function {
                is_static,
                param_types,
                ..
            }
            | ResolvedCall::Signature {
                is_static,
                param_types,
                ..
            } => {
                self.check_param_interface_boxing(&param_types, args);
                if !is_static {
                    self.report(DiagnosticId::StaticCallForbidden, call_span);
                }
            }
            ResolvedCall::Unknown => {}
        }
    }

    pub(super) fn check_method_call_target(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        type_arg_count: usize,
        args: &[HirCallArg],
        result_ty: Option<TypeId>,
        call_span: Span,
    ) {
        self.check_copy_args(args);

        let resolved = resolve_method_call_target(
            receiver,
            method,
            type_arg_count,
            args,
            result_ty,
            &self.call_ctx(),
        );
        match resolved {
            ResolvedMethodCall::Namespace {
                is_static,
                param_types,
                ..
            } => {
                self.check_param_interface_boxing(&param_types, args);
                if is_static == Some(false) {
                    self.report(DiagnosticId::StaticCallForbidden, call_span);
                }
            }
            ResolvedMethodCall::StructMethod {
                is_static,
                param_types,
                ..
            }
            | ResolvedMethodCall::StructField {
                is_static,
                param_types,
                ..
            }
            | ResolvedMethodCall::InterfaceMethod {
                is_static,
                param_types,
                ..
            } => {
                self.check_param_interface_boxing(&param_types, args);
                if !is_static {
                    self.report(DiagnosticId::StaticCallForbidden, call_span);
                }
            }
            ResolvedMethodCall::MutatingReceiverGrowth { family }
            | ResolvedMethodCall::AllocatingIntrinsic { family } => {
                self.report_allocation(family, call_span);
            }
            ResolvedMethodCall::Other => {}
        }
    }
}
