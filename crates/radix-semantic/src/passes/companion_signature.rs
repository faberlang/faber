//! Attach backward-companion call signatures after HIR lowering and before typechecking.
//!
//! Reads primal HIR functions and `RadixLaneMetadata` from the same analysis. Each metadata entry
//! whose primal is a top-level HIR function contributes a `FuncSig`, keyed by its existing
//! companion `DefId`; missing primals are skipped. Lane eligibility and annotation errors belong to
//! `radix_lane::collect`, not this pass.
//!
//! `radix_types::BackwardCompanionAbi` supplies the common ABI: all primal parameters, a vacuum
//! residual bundle, and the primal return type as upstream cotangent; the result is a tuple with
//! one slot per differentiable tensor parameter. An absent HIR return type selects the empty tuple
//! here, distinct from the residual's vacuum primitive. The shared ABI predicate, rather than a
//! second local tensor test, determines the gradient slots. Slots retain the original parameter
//! types, even when classification peels an alias or access marker; scalar parameters are forwarded
//! but contribute no slot. This describes positional call types, not differentiability of a body.
//!
//! The returned map feeds typecheck's function table. Resolver symbols, when present, also receive
//! an interned function type; the type arena may grow, but HIR and companion identities do not
//! change. Reattaching replaces those symbol types without verifying their previous kind or type.
//! Keeping signatures separate from bodyless HIR stubs avoids sending generated companions through
//! ordinary item lowering before their bodies exist. Body generation is a later transform, not
//! proof supplied by this map.
//!
//! This pass emits no diagnostics, reads no files, and runs no tools. Missing resolver symbols do
//! not prevent a signature from being returned; callers must retain coherent HIR, metadata, and
//! arenas rather than treating this pass as an identity validator.

use crate::{FuncSig, ParamType, RadixLaneMetadata, Resolver, SemanticParamMode, Type, TypeTable};
use handroll::FxHashMap;
use radix_hir::{DefId, HirItemKind, HirTypeParam};
use radix_lexer::Interner;
use radix_types::BackwardCompanionAbi;

/// Generated-companion signatures consumed by typecheck's `collect_items` registration.
///
/// This side table makes calls checkable without adding HIR items. It does not assert that the
/// companion body has been generated, and its type IDs require the arena used during attachment.
#[derive(Debug, Clone, Default)]
pub struct CompanionSignatures {
    /// Existing companion definition IDs mapped to their call signatures.
    /// Empty means no metadata entry had a matching top-level primal HIR function, including when
    /// there were no backward entries. Hash iteration order is not declaration or parameter order.
    pub functions: FxHashMap<DefId, FuncSig>,
}

/// Build call signatures for metadata-backed companions and type their resolver symbols.
///
/// Supply HIR after lowering, before call-site typechecking, with metadata, resolver, and types
/// from that analysis. Existing companion IDs are reused, never allocated here. Primal type
/// parameters are retained; every generated parameter is required and owned, and companions have
/// neither an error channel nor async/generator posture. `selected_params` metadata does not filter
/// this ABI. Gradient slots follow primal parameter order, while primal generic descriptors are
/// copied for call-site substitution rather than specialized to concrete shapes here.
///
/// Missing primal functions are skipped without a diagnostic. A missing companion resolver symbol
/// is left absent while its signature still enters the returned map. The type table interns tuple
/// and function types; HIR is borrowed unchanged. `interner` resolves the record gradient schema
/// behind [`radix_types::companion_abi::gradient_slot`]. A record parameter whose gradient plan is
/// refused contributes no signature: the companion is skipped, not given a slot the AIR transform
/// cannot generate. There is no fallible result for missing entries and no validation that
/// companion IDs are unique across metadata rows; callers must maintain that identity invariant.
///
/// # Panics
///
/// Panics if a parameter type or a traversed alias/access payload is outside `types`, through the
/// shared ABI classifier. Alias chains must terminate. The primal result is forwarded as a type
/// handle, not independently validated by this pass.
pub fn attach_signatures(
    hir: &radix_hir::HirModule,
    radix_lanes: &RadixLaneMetadata,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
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

        // Only top-level HIR functions participate; methods with a matching-looking identity are
        // not a fallback for absent primal items.
        let Some(primal) = functions_by_def.get(&primal_def_id).copied() else {
            continue;
        };

        // One ABI description for the semantic signature and the generated
        // companion: all primal params forward, tensor params and record
        // params take slots. A record slot is `gradient_slot`'s planned
        // `gradient_type`, the same plan the AIR transform builds, and a
        // record whose shape cannot be planned is refused here rather than
        // given a slot the transform cannot produce.
        let ret = primal.ret_ty.unwrap_or_else(|| types.unit());
        let Ok(abi) = BackwardCompanionAbi::describe(
            &primal.params.iter().map(|p| p.ty).collect::<Vec<_>>(),
            ret,
            types,
            interner,
        ) else {
            continue;
        };

        // Use a tuple result at every arity, including zero or one; callers share this ABI.
        let gradient_tuple_ty = types.tuple(abi.gradient_slots.clone());

        // Generated calls use owned ABI values rather than preserving authored parameter modes.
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

        // The shared ABI supplies a vacuum residual, not an independently chosen tuple type.
        sig_params.push(ParamType {
            ty: abi.residual,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        });

        // The upstream cotangent uses the primal result type, with an empty-tuple default.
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
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };

        // Symbol queries and typecheck's separate function table must observe the same signature.
        let func_type_id = types.intern(Type::Func(sig.clone()));
        if let Some(symbol) = resolver.get_symbol_mut(companion_def_id) {
            symbol.ty = Some(func_type_id);
        }

        companions.functions.insert(companion_def_id, sig);
    }

    companions
}
