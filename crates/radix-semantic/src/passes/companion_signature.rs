//! Post-HIR companion signature attachment for call-site typecheck.
//!
//! This pass runs after HIR lowering and before typecheck. For each backward
//! companion registered in `RadixLaneMetadata`, it builds the typed `FuncSig`
//! from the primal HIR function and returns a `CompanionSignatures` map for
//! typecheck to register directly in its `functions` table.
//!
//! The companion signature is the Stage 0 / reverse-AD ABI built by
//! `transform_reverse_ad`, read from the one shared description in
//! `radix_types::companion_abi` so both phases cannot drift:
//!
//! ```text
//! companion(all_primal_params..., residual_bundle: (), upstream: R)
//!   -> (grad_T1, grad_T2, ...)
//! ```
//!
//! Every primal parameter is forwarded (tensor and non-tensor alike); the
//! result tuple carries one gradient slot per tensor-typed parameter.
//!
//! HIR stubs are intentionally NOT injected here. Bodyless HIR function items
//! with tuple return types poison MIR lowering (the LLVM codegen cannot emit
//! a default return for physical aggregates). Instead, signatures are passed
//! to typecheck's `collect_items` via `CompanionSignatures` for direct
//! insertion into the call-site type validation table.
//!
//! The resolver symbol's `ty` is still set here so diagnostics and other
//! symbol-level queries see the full function type.
//!
//! INVARIANTS
//! ==========
//! - Companion `DefId` identity is stable: this pass reads the pre-established
//!   companion `DefId` from `RadixBackward` and never allocates a new one.
//! - Only functions with both `@ radix lane "air"` and `@ radix backward "name"`
//!   receive a companion signature.
//! - The gradient-slot filter is the shared `companion_abi::differentiates`,
//!   the same predicate the reverse-AD transform applies when it lays out the
//!   result tuple.

use crate::{FuncSig, ParamType, RadixLaneMetadata, Resolver, SemanticParamMode, Type, TypeTable};
use handroll::FxHashMap;
use radix_hir::{DefId, HirItemKind, HirTypeParam};
use radix_lexer::Interner;
use radix_types::BackwardCompanionAbi;

/// Companion signatures ready for typecheck's `collect_items` registration.
#[derive(Debug, Clone, Default)]
pub struct CompanionSignatures {
    /// Companion `DefId` → typed signature.
    pub functions: FxHashMap<DefId, FuncSig>,
}

/// Build companion `FuncSig`s from primal HIR functions and attach typed
/// signatures to resolver symbols.
///
/// Returns a `CompanionSignatures` map for typecheck to register directly in
/// its `functions` table, bypassing HIR stub injection.
///
/// # Panics
///
/// Panics if a primal HIR function is not found for a backward companion entry.
pub fn attach_signatures(
    hir: &radix_hir::HirModule,
    radix_lanes: &RadixLaneMetadata,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    _interner: &mut Interner,
) -> CompanionSignatures {
    let mut companions = CompanionSignatures::default();

    // Index HIR functions once — O(1) per companion instead of O(items).
    let functions_by_def: FxHashMap<DefId, &radix_hir::HirFunction> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(func) => Some((item.def_id, func.as_ref())),
            _ => None,
        })
        .collect();

    for (primal_def_id, backward) in radix_lanes.iter_backward() {
        let companion_def_id = backward.companion_def_id;

        let Some(primal) = functions_by_def.get(&primal_def_id).copied() else {
            continue;
        };

        // One ABI description for the semantic signature and the generated
        // companion: all primal params forward, tensor params take slots.
        let ret = primal.ret_ty.unwrap_or_else(|| types.unit());
        let abi = BackwardCompanionAbi::describe(
            &primal.params.iter().map(|p| p.ty).collect::<Vec<_>>(),
            ret,
            types,
        );

        // Build gradient tuple return type: (grad_T1, grad_T2, ...)
        let gradient_tuple_ty = types.tuple(abi.gradient_slots.clone());

        // -- Build companion FuncSig --
        let mut sig_params: Vec<ParamType> = abi
            .primal_params
            .iter()
            .map(|ty| ParamType {
                ty: *ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect();

        // Residual: empty tuple, owned.
        sig_params.push(ParamType {
            ty: abi.residual,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        });

        // Upstream: primal return type, owned.
        sig_params.push(ParamType {
            ty: abi.upstream,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        });

        let sig = FuncSig {
            type_params: HirTypeParam::descriptors(&primal.type_params),
            params: sig_params,
            ret: gradient_tuple_ty,
            err: None,
            is_async: false,
            is_generator: false,
        };

        // Attach the typed signature to the resolver symbol.
        let func_type_id = types.intern(Type::Func(sig.clone()));
        if let Some(symbol) = resolver.get_symbol_mut(companion_def_id) {
            symbol.ty = Some(func_type_id);
        }

        companions.functions.insert(companion_def_id, sig);
    }

    companions
}
