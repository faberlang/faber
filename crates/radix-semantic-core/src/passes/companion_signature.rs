//! Attach backward-companion call signatures after HIR lowering and before typechecking.
//!
//! Reads primal HIR functions and `RadixLaneMetadata` from the same analysis. Each metadata entry
//! whose primal is a top-level HIR function contributes a `FuncSig`, keyed by its existing
//! companion `DefId`; missing primals are skipped. Lane eligibility and annotation errors belong to
//! `radix_lane::collect`, not this pass.
//!
//! `radix_types::BackwardCompanionAbi` supplies the common ABI: all primal parameters,
//! an empty `nihil` residual, and the primal return type as upstream cotangent; the result is a tuple with one slot per differentiable
//! tensor parameter. An absent HIR return type selects the empty tuple here. The shared ABI
//! predicate, rather than a second local tensor test, determines the gradient slots. Slots retain the original parameter
//! types, even when classification peels an alias or access marker; scalar parameters are forwarded
//! but contribute no slot. This describes positional call types, not differentiability of a body.
//!
//! A braced `forward_saved` request makes the pair a saved one: the companion takes the opaque
//! saves bundle before the upstream cotangent, `(primals..., Saves, upstream)`, and the
//! forward-with-saves companion returns `(Y, Saves)`. `Saves` is one nominal `Type::Struct`
//! identity per primal, bound to its `saves_type` name when the annotation gives one, so a
//! bundle from another primal is a type mismatch. [`SavedBackwardAbi`] states that layout;
//! both signatures are laid out from it, so a Phase 3 `custom_vjp` pair checked against the
//! same contract is call-compatible with a generated one.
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

use crate::{
    FuncSig, ParamType, RadixLaneMetadata, Resolver, SemanticError, SemanticErrorKind,
    SemanticParamMode, Type, TypeTable,
};
use handroll::FxHashMap;
use radix_hir::{DefId, HirItemKind, HirTypeParam};
use radix_lexer::Interner;
use radix_types::companion_abi::gradient_slot_type_existing;
use radix_types::{BackwardCompanionAbi, SavedBackwardAbi};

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
/// neither an error channel nor async/generator posture. An absent `selected_params` gives one
/// gradient slot per differentiable parameter in primal parameter order; a present one gives a
/// slot per listed parameter with a planned gradient, in written `wrt` order, so the signature
/// and the generated tuple agree slot for slot. Primal generic descriptors are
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

        // An explicit `wrt` reorders and narrows the shared slots to the parameters it
        // names; a name without a planned gradient was already rejected by
        // `validate_selected_params` and contributes no slot here.
        let gradient_slots: Vec<radix_types::TypeId> = match &backward.selected_params {
            None => abi.gradient_slots.clone(),
            Some(names) => names
                .iter()
                .filter_map(|name| selected_param_slot(primal, *name, types, interner))
                .collect(),
        };

        // Use a tuple result at every arity, including zero or one; callers share this ABI.
        let gradient_tuple_ty = types.tuple(gradient_slots.clone());

        // The ABI the generated pair is laid out from: the same primals and upstream, with
        // the `wrt`-narrowed slots, so a saved pair's contract carries the pruned VJP.
        let abi = BackwardCompanionAbi {
            primal_params: abi.primal_params,
            gradient_slots,
            upstream: abi.upstream,
        };

        // A saved pair shares one nominal bundle type per primal, so a bundle from
        // another primal does not typecheck here.
        let saves_ty = backward.forward_saved.as_ref().map(|saved| {
            let saves_ty = types.intern(Type::Struct(saved.saves_def_id));
            if let Some(symbol) = resolver.get_symbol_mut(saved.saves_def_id) {
                symbol.ty = Some(saves_ty);
            }
            saves_ty
        });
        let saved = saves_ty.map(|saves_ty| SavedBackwardAbi::new(&abi, saves_ty));

        // Generated calls use owned ABI values rather than preserving authored parameter modes.
        // `(primals..., residual, upstream)`: the saved contract puts the bundle before the
        // upstream cotangent, which is the primal result type with an empty-tuple default.
        let backward_params: Vec<radix_types::TypeId> = match &saved {
            Some(saved) => saved.backward_params(),
            None => abi.backward_params(types.primitive(radix_types::Primitive::None)),
        };
        let sig_params: Vec<ParamType> = backward_params
            .iter()
            .map(|ty| ParamType {
                ty: *ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect();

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

        let (Some(saved), Some(request)) = (saved.as_ref(), backward.forward_saved.as_ref()) else {
            continue;
        };
        // Its forward companion: `forward_saved(primals...) -> (Y, Saves)`.
        let value_and_saves = types.tuple(saved.forward_saved_return().to_vec());
        let forward_sig = FuncSig {
            type_params: HirTypeParam::descriptors(&primal.type_params),
            params: saved
                .forward_saved_params()
                .iter()
                .map(|ty| ParamType {
                    ty: *ty,
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                })
                .collect(),
            ret: value_and_saves,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        let forward_type_id = types.intern(Type::Func(forward_sig.clone()));
        if let Some(symbol) = resolver.get_symbol_mut(request.companion_def_id) {
            symbol.ty = Some(forward_type_id);
        }
        companions
            .functions
            .insert(request.companion_def_id, forward_sig);
    }

    companions
}

/// The planned gradient slot of the primal parameter named `name`, if it has one.
fn selected_param_slot(
    primal: &radix_hir::HirFunction,
    name: radix_lexer::Symbol,
    types: &TypeTable,
    interner: &Interner,
) -> Option<radix_types::TypeId> {
    let param = primal.params.iter().find(|param| param.name == name)?;
    if !matches!(types.get(param.ty), radix_types::Type::Tensor { .. }) {
        return None;
    }
    gradient_slot_type_existing(param.ty, types, interner)
        .ok()
        .flatten()
}

/// Reject an explicit `wrt` name whose primal parameter takes no gradient slot.
///
/// Names absent from the primal are left to `radix_lane::collect`, which owns that check.
/// Each refusal is an `AnnotationInvalid` diagnostic at the parameter's span, naming the
/// parameter. A primal without HIR is skipped, as in [`attach_signatures`].
pub fn validate_selected_params(
    hir: &radix_hir::HirModule,
    radix_lanes: &RadixLaneMetadata,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<SemanticError> {
    let mut errors = Vec::new();
    for (primal_def_id, backward) in radix_lanes.iter_backward() {
        let Some(names) = &backward.selected_params else {
            continue;
        };
        let Some(primal) = hir.items.iter().find_map(|item| {
            (item.def_id == primal_def_id)
                .then(|| match &item.kind {
                    HirItemKind::Function(func) => Some(func.as_ref()),
                    _ => None,
                })
                .flatten()
        }) else {
            continue;
        };
        for &name in names {
            let Some(param) = primal.params.iter().find(|param| param.name == name) else {
                continue;
            };
            if selected_param_slot(primal, name, types, interner).is_some() {
                continue;
            }
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::BackwardWrtNonDifferentiable,
                    SemanticErrorKind::AnnotationInvalid,
                    param.span,
                )
                .with_arg("annotation", "@ radix backward")
                .with_arg("param", interner.resolve(name)),
            );
        }
    }
    errors
}
