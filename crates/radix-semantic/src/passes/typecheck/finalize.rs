//! Write inferred types back to checked HIR and authored-type presentation witnesses.
//!
//! `check_program` in `mod.rs` runs this visitor after checking items and the entry block.
//! The HIR, resolver, type/index arenas, substitutions, and accumulated union-hole members must
//! belong to the same checker run. Canonicalization follows aliases and substitutions, rebuilds
//! the compound types handled below, and interns results in that same type table. Index-hole
//! solving is owned by `index_infer`; local bounded-list literals may supply a final capacity
//! constraint here. This visitor updates HIR slots, not resolver declarations or the checker's
//! collected signature tables. `typecheck_with_config` later calls `finalize_authored_forms`
//! on presentation from the same lowering run; those witnesses never drive semantic decisions.
//!
//! This is writeback and diagnosis, not a new constraint-gathering pass for missing contracts.
//! Unresolved inference produces missing-annotation errors at the relevant visitor sites; hole
//! shape warnings are collected before writeback erases the source hole identity. Declaration
//! slots retain their canonical result even on error, whereas expression slots keep their prior
//! annotation when unresolved inference is reported. Absent optional slots are left absent.
//! Parameters and handler metadata are normalized without a new unresolved-inference diagnostic.
//!
//! The pass mutates HIR/presentation, type/index arenas, checker caches, and diagnostics; it also
//! resets a thread-local warning deduplication set per HIR traversal. It performs no file or
//! process I/O. A traversed module is not a success certificate: the semantic coordinator must
//! reject error-bearing analysis before output consumers or HIR-to-MIR lowering use it.

use crate::{WarningKind, format_faber_type_for_locale};
use radix_hir::HirField;
use radix_hir::visit::{
    HirVisitorMut, walk_expr_mut, walk_field_mut, walk_function_mut, walk_local_mut, walk_stmt_mut,
};
use radix_lexer::Span;

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

// A declaration and its initializer can share one hole. Deduplicate warnings by variable,
// not node, and reset at `finalize_hir` entry so independent analyses on one thread do not
// suppress one another. Direct warning-collection calls share this thread-local set.
thread_local! {
    static WARNED_HOLE_VARS: RefCell<std::collections::HashSet<InferVar>> =
        RefCell::new(std::collections::HashSet::new());
}

impl TypeChecker<'_> {
    /// Normalize the visited type slots of an already-checked module in place.
    ///
    /// Call after checking the whole module with this checker and its companion arenas. Resets
    /// hole-warning deduplication, then visits declarations, expressions, and handler bindings.
    /// Missing constraints append diagnostics to `errors` rather than aborting traversal; this
    /// method does not promise that every type is resolved or that every optional slot is filled.
    /// The item override handles functions, constants, and struct fields/methods only; other
    /// item kinds are not recursively finalized. Node identities and spans are preserved.
    ///
    /// Canonical results remain cached on the checker after this call. Rechecking a mutated
    /// module with changed substitutions requires discarding or invalidating those cached facts.
    pub fn finalize_hir(&mut self, hir: &mut HirModule) {
        WARNED_HOLE_VARS.with(|cell| cell.borrow_mut().clear());
        self.infer.canonical_cache.clear();
        self.finalize_pending_policy_calls();
        self.visit_program_mut(hir);
        self.canonicalize_resolved_generic_calls();
        self.validate_resolved_generic_call_bodies(hir);
    }

    /// Resolve, validate, or refuse deferred call-site `via _` policy holes
    /// once enclosing call and binding constraints have unified.
    ///
    /// Drains `pending_policy_calls` so repeated invocations (before field-walk
    /// template specialization and at finalization entry) process each call once.
    pub(super) fn finalize_pending_policy_calls(&mut self) {
        let pending = std::mem::take(&mut self.pending_policy_calls);
        for call in pending {
            let mut has_unsolved_hole = false;
            let mut rejected = false;
            for hole in &call.holes {
                let resolved = self.resolve_policy(radix_types::GenericPolicyArg::Infer(hole.var));
                if matches!(resolved, radix_types::GenericPolicyArg::Infer(_)) {
                    has_unsolved_hole = true;
                    continue;
                }
                if self.reject_inferred_policy_witness(
                    hole.domain.as_ref(),
                    Some(&call.enclosing_policy_domains),
                    resolved,
                    call.span,
                ) {
                    rejected = true;
                }
            }
            if has_unsolved_hole {
                self.error_id(
                    SemanticErrorKind::LoweringError,
                    radix_diagnostics::DiagnosticId::PolicyHoleUnsolved,
                    call.span,
                );
                continue;
            }
            if rejected {
                continue;
            }
            let Some(mut bindings) = call.bindings else {
                continue;
            };
            let mut still_unresolved_policy = false;
            for binding in &mut bindings {
                match binding.witness {
                    GenericWitness::Type(ty) => {
                        binding.witness = GenericWitness::Type(self.resolve_inferred_type(ty));
                    }
                    GenericWitness::Size(size) => {
                        binding.witness = GenericWitness::Size(self.resolve_index(size));
                    }
                    GenericWitness::Policy(policy) => {
                        let resolved = self.resolve_policy(policy);
                        if matches!(resolved, radix_types::GenericPolicyArg::Infer(_)) {
                            still_unresolved_policy = true;
                            break;
                        }
                        let literal_in_domain = match (policy, resolved) {
                            (
                                radix_types::GenericPolicyArg::Infer(var),
                                radix_types::GenericPolicyArg::Policy(member),
                            ) => call.holes.iter().any(|hole| {
                                hole.var == var
                                    && hole
                                        .domain
                                        .as_ref()
                                        .is_some_and(|domain| domain.contains(member))
                            }),
                            _ => false,
                        };
                        binding.witness =
                            if matches!(policy, radix_types::GenericPolicyArg::Infer(_))
                                && !literal_in_domain
                            {
                                self.canonicalize_direction_policy_witness(GenericWitness::Policy(
                                    resolved,
                                ))
                            } else {
                                GenericWitness::Policy(resolved)
                            };
                    }
                }
            }
            if still_unresolved_policy {
                continue;
            }
            let resolved_call = ResolvedGenericCall {
                call_span: call.span,
                call_id: call.call_id,
                callee: call.callee,
                bindings,
            };
            if !resolved_call.bindings.is_empty() {
                self.tensor_policy.tensor_edge_generic_calls.push(
                    super::tensor_edge_policy_generic::GenericPolicyCall {
                        caller: call.caller,
                        callee: call.policy_callee,
                        span: call.span,
                        bindings: resolved_call.bindings.clone(),
                    },
                );
            }
            self.types.resolved_generic_calls.push(resolved_call);
        }
    }

    /// Rewrite solved type and policy inference holes inside recorded generic
    /// call witnesses so downstream specialization never sees an already-solved
    /// `GenericPolicyArg::Infer`.
    fn canonicalize_resolved_generic_calls(&mut self) {
        let count = self.types.resolved_generic_calls.len();
        for index in 0..count {
            let binding_count = self.types.resolved_generic_calls[index].bindings.len();
            for binding_index in 0..binding_count {
                let witness =
                    self.types.resolved_generic_calls[index].bindings[binding_index].witness;
                let canonical = match witness {
                    GenericWitness::Type(ty) => GenericWitness::Type(self.canonicalize_type(ty)),
                    GenericWitness::Size(size) => {
                        GenericWitness::Size(self.canonicalize_index(size))
                    }
                    GenericWitness::Policy(policy) => {
                        let resolved = self.resolve_policy(policy);
                        if matches!(policy, radix_types::GenericPolicyArg::Infer(_)) {
                            self.canonicalize_direction_policy_witness(GenericWitness::Policy(
                                resolved,
                            ))
                        } else {
                            GenericWitness::Policy(resolved)
                        }
                    }
                };
                self.types.resolved_generic_calls[index].bindings[binding_index].witness =
                    canonical;
            }
        }
    }

    /// Normalize semantic type witnesses in the matching module's authored-type and discard
    /// binding sidecars.
    ///
    /// Call after semantic checking with presentation from the same lowering run. Canonicalizes
    /// authored types, resolves typed-discard slots, and advances discard-binding expression
    /// identities when checking wrapped an initializer in-place while preserving authored syntax.
    /// Unresolved witnesses may remain on an erroneous analysis. This does not walk HIR or replace
    /// `finalize_hir`; authored size arguments are not canonicalized here.
    pub fn finalize_authored_forms(&mut self, presentation: &mut HirPresentation) {
        for authored in &mut presentation.authored_types {
            if authored.site.slot == radix_hir::HirTypeSlot::DiscardBinding
                && let radix_hir::HirOwnerRef::Hir(id) = &mut authored.site.owner
                && let Some(&remapped) = self.presentation.discard_binding_remaps.get(id)
            {
                *id = remapped;
            }
            self.canonicalize_form(&mut authored.form);
        }
        for discard in &mut presentation.bindings.discards {
            if let Some(&remapped) = self
                .presentation
                .discard_binding_remaps
                .get(&discard.expr_id)
            {
                discard.expr_id = remapped;
            }
            self.resolve_optional_type(&mut discard.ty);
        }
    }

    /// Preserve the source form while updating only semantic type witnesses, recursively.
    fn canonicalize_form(&mut self, form: &mut HirTypeForm) {
        form.ty = self.canonicalize_type(form.ty);
        for arg in &mut form.args {
            if let HirTypeFormArg::Type(child) = arg {
                self.canonicalize_form(child);
            }
        }
    }

    /// Resolve a table-local type and rebuild the compound forms handled by this pass.
    ///
    /// Uses checker substitutions, union members, and index inference; may intern new types
    /// and indexes. Unsolved holes remain visible, and this routine emits no diagnostics.
    /// Results are memoized by input `TypeId`: callers that change inference state must not
    /// reuse stale cache entries. This is not a general recursive walk of every type variant;
    /// unhandled variants are returned as resolved by `resolve_inferred_type`. Recursive
    /// substitutions and compound terms must be acyclic; this walk has no cycle guard.
    /// Unlike outer resolution, this can materialize an accumulated union hole. An explicit
    /// `Type::Union` only has its children rebuilt; member deduplication here belongs specifically
    /// to the union-hole solve, not to every union encountered by this walk.
    pub(super) fn canonicalize_type(&mut self, ty: TypeId) -> TypeId {
        if let Some(&cached) = self.infer.canonical_cache.get(&ty) {
            return cached;
        }
        let result = self.canonicalize_type_uncached(ty);
        self.infer.canonical_cache.insert(ty, result);
        result
    }

    /// Compute one canonical result; recursive children go through the memoized entry point.
    fn canonicalize_type_uncached(&mut self, ty: TypeId) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        // Conversation type arguments constrain checking, but consumers match the bare
        // runtime carrier. Erase them before rebuilding ordinary applied types.
        if let Some(erased) = crate::builtins::frame_types::erase_conversation_type(
            self.types,
            self.resolver,
            resolved,
        ) {
            return erased;
        }
        // Vector applications expose their concrete lanes to emission. Local
        // tensor aliases must also expose the substituted carrier here:
        // rebuilding their application would peel the alias declaration, so a
        // later normalization would mistake size arguments for the full shape
        // and drop fixed dimensions.
        let carrier = self.normalize_applied_alias(resolved);
        let local_tensor_alias = matches!(self.types.get(carrier), Type::Tensor(..))
            && matches!(self.types.get(resolved), Type::Applied(base, _)
                if matches!(self.types.get(*base), Type::Alias(def, _)
                    if self.nominals.alias_type_params.contains_key(def)));
        if carrier != resolved
            && (matches!(
                self.types.get(carrier),
                Type::Vector(..) | Type::Heap { .. }
            ) || local_tensor_alias)
        {
            return self.canonicalize_type(carrier);
        }
        match self.types.get(resolved).clone() {
            Type::Infer(var) => {
                let subst = self.infer.substitutions.borrow().get(&var).copied();
                if let Some(subst) = subst {
                    self.canonicalize_type(subst)
                } else {
                    resolved
                }
            }
            Type::Array(inner) => {
                let inner = self.canonicalize_type(inner);
                self.types.array(inner)
            }
            Type::RangedArray { element, min, max } => {
                let element = self.canonicalize_type(element);
                self.types.ranged_array(element, min, max)
            }
            Type::Queue(element) => {
                let element = self.canonicalize_type(element);
                self.types.queue(element)
            }
            Type::Heap {
                element,
                capacity,
                direction,
            } => {
                let element = self.canonicalize_type(element);
                let capacity = capacity.map(|capacity| self.canonicalize_index(capacity));
                self.types.heap(element, capacity, direction)
            }
            Type::BoundedQueue { element, capacity } => {
                let element = self.canonicalize_type(element);
                let capacity = self.canonicalize_index(capacity);
                self.types.bounded_queue(element, capacity)
            }
            Type::Stack(element) => {
                let element = self.canonicalize_type(element);
                self.types.stack(element)
            }
            Type::BoundedStack { element, capacity } => {
                let element = self.canonicalize_type(element);
                let capacity = self.canonicalize_index(capacity);
                self.types.bounded_stack(element, capacity)
            }
            Type::Atomic(element) => {
                let element = self.canonicalize_type(element);
                self.types.atomic(element)
            }
            Type::Complex(element) => {
                let element = self.canonicalize_type(element);
                self.types.complex(element)
            }
            Type::Range(element, step) => {
                let element = self.canonicalize_type(element);
                let step = self.canonicalize_index(step);
                self.types.intervallum_with_step(element, step)
            }
            Type::Map(key, value) => {
                let key = self.canonicalize_type(key);
                let value = self.canonicalize_type(value);
                self.types.map(key, value)
            }
            Type::Ledger(key, value) => {
                let key = self.canonicalize_type(key);
                let value = self.canonicalize_type(value);
                self.types.ledger(key, value)
            }
            Type::Set(inner) => {
                let inner = self.canonicalize_type(inner);
                self.types.set(inner)
            }
            Type::Promise(inner) => {
                let inner = self.canonicalize_type(inner);
                self.types.promissum(inner)
            }
            Type::PromiseFailable(success, alternate) => {
                let success = self.canonicalize_type(success);
                let alternate = self.canonicalize_type(alternate);
                self.types.promissum_failable(success, alternate)
            }
            Type::Cursor(inner) => {
                let inner = self.canonicalize_type(inner);
                self.types.cursor(inner)
            }
            Type::AsyncCursor(item, alternate) => {
                let item = self.canonicalize_type(item);
                let alternate = self.canonicalize_type(alternate);
                self.types.async_cursor(item, alternate)
            }
            Type::Option(inner) => {
                let inner = self.canonicalize_type(inner);
                if self
                    .types
                    .equals(inner, self.types.primitive(Primitive::Never))
                {
                    self.types.primitive(Primitive::None)
                } else {
                    self.types.option(inner)
                }
            }
            Type::Ref(mutability, inner) => {
                let inner = self.canonicalize_type(inner);
                self.types.reference(mutability, inner)
            }
            Type::Record(fields) => {
                let canonical = fields
                    .into_iter()
                    .map(|(name, field_ty)| (name, self.canonicalize_type(field_ty)))
                    .collect();
                self.types.intern(Type::Record(canonical))
            }
            Type::Tuple(elements) => {
                let canonical = elements
                    .into_iter()
                    .map(|elem| self.canonicalize_type(elem))
                    .collect();
                self.types.intern(Type::Tuple(canonical))
            }
            Type::Union(members) => {
                let canonical = members
                    .into_iter()
                    .map(|member| self.canonicalize_type(member))
                    .collect();
                self.types.union_absorb_never(canonical)
            }
            Type::Func(sig) => {
                let params = sig
                    .params
                    .into_iter()
                    .map(|param| ParamType {
                        ty: self.canonicalize_type(param.ty),
                        ..param
                    })
                    .collect();
                let ret = self.canonicalize_type(sig.ret);
                let err = sig.err.map(|err_ty| self.canonicalize_type(err_ty));
                self.types.function(FuncSig {
                    type_params: sig.type_params.clone(),
                    params,
                    ret,
                    err,
                    is_async: sig.is_async,
                    is_generator: sig.is_generator,
                    is_capturing: sig.is_capturing,
                    is_pure: sig.is_pure,
                    is_readonly: sig.is_readonly,
                    is_static: sig.is_static,
                })
            }
            Type::Tensor(elem, shape) => {
                let elem = self.canonicalize_type(elem);
                let shape = self.canonicalize_index(shape);
                self.types.tensor_with_shape(elem, shape)
            }
            Type::Vector(elem, width) => {
                let elem = self.canonicalize_type(elem);
                let width = self.canonicalize_index(width);
                self.types.vector_with_width(elem, width)
            }
            Type::Matrix(elem, shape) => {
                let elem = self.canonicalize_type(elem);
                let shape = self.canonicalize_index(shape);
                self.types.matrix_with_shape(elem, shape)
            }
            Type::Sparse(elem, shape) => {
                let elem = self.canonicalize_type(elem);
                let shape = self.canonicalize_index(shape);
                self.types.sparsa_with_shape(elem, shape)
            }
            Type::BoundedAscii { capacity } => {
                let capacity = self.canonicalize_index(capacity);
                self.types.bounded_ascii(capacity)
            }
            Type::BoundedString { capacity } => {
                let capacity = self.canonicalize_index(capacity);
                self.types.bounded_textus(capacity)
            }
            Type::BoundedBytes { capacity } => {
                let capacity = self.canonicalize_index(capacity);
                self.types.bounded_octeti(capacity)
            }
            Type::Pages { count } => {
                let count = self.canonicalize_index(count);
                self.types.pages(count)
            }
            Type::SymbolicFloat { sign, exp, mant } => {
                let sign = self.canonicalize_index(sign);
                let exp = self.canonicalize_index(exp);
                let mant = self.canonicalize_index(mant);
                self.types.symbolic_float(sign, exp, mant)
            }
            Type::SymbolicSigned { width } => {
                let width = self.canonicalize_index(width);
                self.types.symbolic_signed(width)
            }
            Type::SymbolicUnsigned { width } => {
                let width = self.canonicalize_index(width);
                self.types.symbolic_unsigned(width)
            }
            Type::SymbolicBits { width } => {
                let width = self.canonicalize_index(width);
                self.types.symbolic_bits(width)
            }
            Type::SymbolicDecimal { width, scale } => {
                let width = self.canonicalize_index(width);
                let scale = self.canonicalize_index(scale);
                self.types.symbolic_decimal(width, scale)
            }
            Type::BoundedArray { element, capacity } => {
                let element = self.canonicalize_type(element);
                let capacity = self.canonicalize_index(capacity);
                self.types.bounded_array(element, capacity)
            }
            Type::Applied(base, args) => {
                // Rebuild the application so nested holes in the arguments
                // (a `capta` boundary's `T` slot rides here as
                // `trapped<R, ∪>`) solve with the rest of the type.
                let base = self.canonicalize_type(base);
                let args = args
                    .into_iter()
                    .map(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            radix_types::AppliedArg::Type(self.canonicalize_type(id))
                        }
                        radix_types::AppliedArg::Size(size) => {
                            radix_types::AppliedArg::Size(self.canonicalize_index(size))
                        }
                        radix_types::AppliedArg::Policy(policy) => {
                            radix_types::AppliedArg::Policy(self.resolve_policy(policy))
                        }
                    })
                    .collect::<Vec<_>>();
                self.types.intern(Type::Applied(base, args))
            }
            Type::InferUnion(var) => {
                // Solve only after member accumulation has finished. Members can themselves
                // contain ordinary inference holes, so normalize before deduplicating; otherwise
                // two members that resolve to the same type would remain spuriously distinct.
                let members = self.union_members_snapshot(var);
                if members.is_empty() {
                    // No constraints reached the hole: leave it visible so
                    // `report_unresolved_type_inference` can raise the
                    // `cannot_infer_union_type` error instead of leaking an
                    // open hole past finalize.
                    return resolved;
                }
                let canonical = self.canonicalize_union_members(members);
                match canonical.len() {
                    // All members errored out: keep the hole unresolved so the
                    // missing-annotation error still fires.
                    0 => resolved,
                    // Degenerate solve: `∪` collapsed to one inhabitant.
                    // WARN017 is emitted by the finalize visitor site (it owns
                    // the span); the solve itself stays silent here.
                    1 => canonical[0],
                    _ => self.types.intern(Type::Union(canonical)),
                }
            }
            _ => resolved,
        }
    }

    /// Copy a union hole's accumulated members without retaining the interior borrow across
    /// recursive canonicalization. An absent entry means no members were accumulated.
    fn union_members_snapshot(&self, var: InferVar) -> Vec<TypeId> {
        let borrowed = self.infer.union_members.borrow();
        borrowed.get(&var).cloned().unwrap_or_default()
    }

    /// Drop error members and structurally deduplicate canonical survivors in accumulation
    /// order. Shared by union solving and warning classification so their member counts agree.
    /// An empty result tells the solver to leave the hole unresolved rather than invent a type.
    fn canonicalize_union_members(&mut self, members: Vec<TypeId>) -> Vec<TypeId> {
        let mut canonical: Vec<TypeId> = Vec::new();
        for member in members {
            if member == self.error_type {
                continue;
            }
            let c = self.canonicalize_type(member);
            if c == self.error_type {
                continue;
            }
            if !canonical
                .iter()
                .any(|existing| self.types.equals(*existing, c))
            {
                canonical.push(c);
            }
        }
        let never = self.types.primitive(Primitive::Never);
        if canonical
            .iter()
            .any(|&member| !self.types.equals(member, never))
        {
            canonical.retain(|&member| !self.types.equals(member, never));
        }
        canonical
    }

    /// Finalize a declaration type that may be part of a public contract.
    ///
    /// Declarations cannot silently keep unresolved inference variables because
    /// later passes and generated code treat their `TypeId`s as stable contract
    /// facts. Missing constraints become missing-annotation diagnostics. `None` is left alone;
    /// a present slot is written back even when its canonical result still contains a hole.
    fn finalize_decl_type(
        &mut self,
        ty: &mut Option<TypeId>,
        span: Span,
        issue: radix_diagnostics::DiagnosticId,
    ) {
        if let Some(current) = *ty {
            self.collect_hole_shape_warnings(current, span);
            let canonical = self.canonicalize_type(current);
            self.report_unresolved_type_inference(canonical, span, issue);
            self.validate_complex_types_in(canonical, span);
            *ty = Some(canonical);
        }
    }

    /// Normalize a mandatory field slot, warning before writeback and reporting unresolved
    /// inference with the caller's issue. Unlike an optional declaration, this always has a type.
    fn finalize_required_type(
        &mut self,
        ty: &mut TypeId,
        span: Span,
        issue: radix_diagnostics::DiagnosticId,
    ) {
        self.collect_hole_shape_warnings(*ty, span);
        let canonical = self.canonicalize_type(*ty);
        self.report_unresolved_type_inference(canonical, span, issue);
        self.validate_complex_types_in(canonical, span);
        *ty = canonical;
    }

    /// Write the normalized solution into a function or closure parameter slot.
    ///
    /// Solved union holes materialize as their member type or union. Unsolved holes stay
    /// visible for signature validation and use-site checks; this helper adds no warning
    /// or missing-annotation diagnostic of its own.
    fn finalize_param_type(&mut self, param: &mut HirParam) {
        param.ty = self.canonicalize_type(param.ty);
        if matches!(
            self.types.get(self.types.peel_access_marker(param.ty).1),
            Type::Heap { .. }
        ) || crate::numeric_width::contains_rational_with(self.types, param.ty, &|def| {
            let mut fields: Vec<TypeId> = self
                .nominals
                .structs
                .get(&def)
                .into_iter()
                .flat_map(|info| info.fields.values().map(|field| field.ty))
                .collect();
            for (variant, parent) in &self.variants.variant_parent {
                if *parent == def {
                    fields.extend(
                        self.variants
                            .variant_fields
                            .get(variant)
                            .into_iter()
                            .flatten()
                            .copied(),
                    );
                }
            }
            fields
        }) {
            self.validate_complex_types_in(param.ty, param.span);
        }
    }

    /// Normalize a present expression annotation after surrounding constraints ran.
    ///
    /// `None` remains absent. If unresolved inference is diagnosed, keep the original slot
    /// rather than replacing it with the partially canonical result.
    fn finalize_expr_type(&mut self, ty: &mut Option<TypeId>, span: Span) {
        if let Some(current) = *ty {
            self.collect_hole_shape_warnings(current, span);
            let canonical = self.canonicalize_type(current);
            if !self.report_unresolved_type_inference(
                canonical,
                span,
                radix_diagnostics::DiagnosticId::CannotInferExpressionType,
            ) {
                self.validate_complex_types_in(canonical, span);
                *ty = Some(canonical);
            }
        }
    }

    /// An empty list may acquire its element type from later uses. Diagnose
    /// only after those constraints have converged; conversion to `valor`
    /// erases the list shape and supplies no element type of its own.
    fn finalize_empty_list_type(&mut self, expr: &HirExpression) {
        let HirExpressionKind::Array(elements) = &expr.kind else {
            return;
        };
        if !elements.is_empty() {
            return;
        }
        let Some(ty) = expr.ty else {
            return;
        };
        let ty = self.canonicalize_type(ty);
        let element = match self.types.get(ty) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => *element,
            _ => return,
        };
        if self.is_infer(element) {
            self.missing_type_annotation(
                radix_diagnostics::DiagnosticId::CannotInferEmptyListElementType,
                expr.span,
            );
        }
    }

    /// Report the first applicable unresolved-inference category and return whether one fired.
    ///
    /// Ordinary holes use `issue`; marker, union, and shape/capacity holes have dedicated
    /// issues. The input should already be canonicalized. This does not replace the type.
    fn report_unresolved_type_inference(
        &mut self,
        ty: TypeId,
        span: Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> bool {
        if self.is_infer(ty) {
            self.missing_type_annotation(issue, span);
            return true;
        }
        if matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::MarkerHole { .. }
        ) {
            self.missing_type_annotation(
                radix_diagnostics::DiagnosticId::MarkerWidthUnsolved,
                span,
            );
            return true;
        }
        // An unsolved union hole is an error, not a shape warning. Inspect supported compound
        // forms too: an unconstrained list element must not hide behind a known outer type.
        if self.type_has_unsolved_union_hole(ty) {
            self.missing_type_annotation(
                radix_diagnostics::DiagnosticId::CannotInferUnionType,
                span,
            );
            return true;
        }
        if self.tensor_shape_has_unresolved_hole(ty) {
            let peeled = self.resolve_inferred_type(ty);
            let issue = match self.types.get(peeled) {
                Type::BoundedAscii { .. }
                | Type::BoundedString { .. }
                | Type::BoundedBytes { .. }
                | Type::Pages { .. }
                | Type::BoundedArray { .. } => {
                    radix_diagnostics::DiagnosticId::BoundedCapacityUnsolved
                }
                _ => radix_diagnostics::DiagnosticId::CannotInferTensorShape,
            };
            self.missing_type_annotation(issue, span);
            return true;
        }
        if self.type_has_unsolved_policy_hole(ty) {
            self.error_id(
                SemanticErrorKind::LoweringError,
                radix_diagnostics::DiagnosticId::PolicyHoleUnsolved,
                span,
            );
            return true;
        }
        false
    }

    /// Whether an unsolved `via _` policy hole remains in `ty`.
    ///
    /// Expects a canonicalized input: solved policy holes have already been
    /// substituted with their witnesses by `canonicalize_type`.
    fn type_has_unsolved_policy_hole(&self, ty: TypeId) -> bool {
        let mut seen = FxHashSet::default();
        self.type_has_unsolved_policy_hole_inner(ty, &mut seen)
    }

    fn type_has_unsolved_policy_hole_inner(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        match self.types.get(ty) {
            Type::Array(inner)
            | Type::RangedArray { element: inner, .. }
            | Type::BoundedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => self.type_has_unsolved_policy_hole_inner(*inner, seen),
            Type::Map(a, b)
            | Type::Ledger(a, b)
            | Type::PromiseFailable(a, b)
            | Type::AsyncCursor(a, b) => {
                self.type_has_unsolved_policy_hole_inner(*a, seen)
                    || self.type_has_unsolved_policy_hole_inner(*b, seen)
            }
            Type::Record(fields) => fields
                .values()
                .any(|field_ty| self.type_has_unsolved_policy_hole_inner(*field_ty, seen)),
            Type::Tuple(elements) => elements
                .iter()
                .any(|elem| self.type_has_unsolved_policy_hole_inner(*elem, seen)),
            Type::Union(members) | Type::Intersection(members) => members
                .iter()
                .any(|member| self.type_has_unsolved_policy_hole_inner(*member, seen)),
            Type::Func(sig) => {
                sig.params
                    .iter()
                    .any(|param| self.type_has_unsolved_policy_hole_inner(param.ty, seen))
                    || self.type_has_unsolved_policy_hole_inner(sig.ret, seen)
                    || sig
                        .err
                        .is_some_and(|err| self.type_has_unsolved_policy_hole_inner(err, seen))
            }
            Type::Applied(base, args) => {
                self.type_has_unsolved_policy_hole_inner(*base, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.type_has_unsolved_policy_hole_inner(*id, seen)
                        }
                        radix_types::AppliedArg::Size(_) => false,
                        radix_types::AppliedArg::Policy(policy) => {
                            matches!(policy, radix_types::GenericPolicyArg::Infer(_))
                        }
                    })
            }
            _ => false,
        }
    }

    /// Canonicalize a non-inferred declaration type slot and report any
    /// remaining unsolved `via _` policy hole.
    fn finalize_non_inferred_policy_slot(&mut self, ty: &mut TypeId, span: Span) {
        let canonical = self.canonicalize_type(*ty);
        if self.type_has_unsolved_policy_hole(canonical) {
            self.error_id(
                SemanticErrorKind::LoweringError,
                radix_diagnostics::DiagnosticId::PolicyHoleUnsolved,
                span,
            );
        }
        *ty = canonical;
    }

    /// Whether a union hole remains in one of the compound positions matched below.
    ///
    /// Requires a canonicalized input: a solved hole is already replaced by its solution.
    /// Unmatched variants are not traversed, so `false` is limited to this walk's coverage.
    fn type_has_unsolved_union_hole(&self, ty: TypeId) -> bool {
        match self.types.get(ty) {
            Type::InferUnion(_) => true,
            Type::Array(inner)
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner) => self.type_has_unsolved_union_hole(*inner),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.type_has_unsolved_union_hole(*key) || self.type_has_unsolved_union_hole(*value)
            }
            Type::PromiseFailable(success, alternate) => {
                self.type_has_unsolved_union_hole(*success)
                    || self.type_has_unsolved_union_hole(*alternate)
            }
            Type::AsyncCursor(item, alternate) => {
                self.type_has_unsolved_union_hole(*item)
                    || self.type_has_unsolved_union_hole(*alternate)
            }
            Type::Record(fields) => fields
                .values()
                .any(|field_ty| self.type_has_unsolved_union_hole(*field_ty)),
            Type::Tuple(elements) => elements
                .iter()
                .any(|elem| self.type_has_unsolved_union_hole(*elem)),
            Type::Union(members) => members
                .iter()
                .any(|member| self.type_has_unsolved_union_hole(*member)),
            Type::Func(sig) => {
                sig.params
                    .iter()
                    .any(|param| self.type_has_unsolved_union_hole(param.ty))
                    || self.type_has_unsolved_union_hole(sig.ret)
                    || sig
                        .err
                        .is_some_and(|err| self.type_has_unsolved_union_hole(err))
            }
            Type::Tensor(elem, _)
            | Type::Vector(elem, _)
            | Type::Matrix(elem, _)
            | Type::Sparse(elem, _) => self.type_has_unsolved_union_hole(*elem),
            Type::Applied(base, args) => {
                self.type_has_unsolved_union_hole(*base)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => self.type_has_unsolved_union_hole(*id),
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            _ => false,
        }
    }

    /// Recognize a union with at least two non-`nihil` members for the ordinary-hole warning.
    ///
    /// Peels aliases/substitutions, but expects member deduplication to have happened already.
    /// `Option` is deliberately not multi-member: nullable shape alone is not a union surprise.
    fn is_multi_member_union(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Union(members) => {
                members
                    .iter()
                    .filter(|member| {
                        !matches!(self.types.get(**member), Type::Primitive(Primitive::None))
                    })
                    .count()
                    >= 2
            }
            _ => false,
        }
    }

    /// Render a warning's type argument with Faber spelling when an interner is available.
    /// Definition names fall back to `Def` plus their numeric ID; without an interner the
    /// result is the type's debug representation, not source syntax.
    fn format_type_value(&self, ty: TypeId) -> String {
        match self.interner {
            Some(interner) => format_faber_type_for_locale(
                ty,
                self.types,
                interner,
                self.config.locale_pack,
                &|def_id| format!("Def{}", def_id.0),
            ),
            None => format!("{:?}", self.types.get(ty)),
        }
    }

    /// Emit one shape warning for a hole variable, deduplicated across warning kinds.
    /// A declaration and initializer sharing that variable must not each warn; the first
    /// visited site supplies the diagnostic span and the type argument's display text.
    fn warn_hole_shape_once(
        &mut self,
        var: InferVar,
        kind: WarningKind,
        id: radix_diagnostics::DiagnosticId,
        type_arg: &'static str,
        span: Span,
        value: &str,
    ) {
        let first = WARNED_HOLE_VARS.with(|cell| {
            let mut warned = cell.borrow_mut();
            if warned.contains(&var) {
                false
            } else {
                warned.insert(var);
                true
            }
        });
        if !first {
            return;
        }
        let error = SemanticError::from_id(id, SemanticErrorKind::Warning(kind), span)
            .with_arg(type_arg, value.to_owned());
        self.errors.push(error);
    }

    /// Warn about source holes whose solved shape differs from the annotation's posture.
    ///
    /// Call with the original type and its annotation/expression span before writeback removes
    /// hole identities. Source ordinary holes warn on a multi-member union; union holes warn
    /// on a single surviving member. Ordinary checker-internal holes and trapped-error union
    /// holes are exempt. Traverses only the compound forms matched below; explicit aliases are
    /// not searched, though an ordinary hole's substitution may resolve through an alias.
    ///
    /// Appends structured warnings to `errors` and deduplicates by variable in thread-local
    /// state reset by `finalize_hir`. It may populate canonicalization caches, but does not
    /// write HIR or diagnose unresolved holes. Direct callers share the current deduplication
    /// state and must use types from this checker's arenas.
    pub fn collect_hole_shape_warnings(&mut self, ty: TypeId, span: Span) {
        match self.types.get(ty).clone() {
            Type::Infer(var) => {
                // Only source `_` holes qualify for WARN016: checker-internal
                // inference vars (`fresh_infer`) are not annotation holes and
                // must never warn when a flow happens to resolve them to a
                // union.
                if self.infer.infer_ids.contains_key(&var) {
                    return;
                }
                let subst = self.infer.substitutions.borrow().get(&var).copied();
                if let Some(subst) = subst {
                    let canonical = self.canonicalize_type(subst);
                    if self.is_multi_member_union(canonical) {
                        let display = self.format_type_value(canonical);
                        self.warn_hole_shape_once(
                            var,
                            WarningKind::MonomorphicHoleSolvedToUnion,
                            radix_diagnostics::DiagnosticId::WarnMonomorphicHoleSolvedToUnion016,
                            "union",
                            span,
                            &display,
                        );
                    }
                }
            }
            Type::InferUnion(var) => {
                // A `capta` boundary's `T` slot solves to exactly the escaping
                // error types: one member is the healthy single-error-channel
                // case, never a cross-shape surprise, so WARN017 stays silent
                // (the empty channel carries `trap_error_channel_empty`).
                if self.infer.trap_error_holes.contains(&var) {
                    return;
                }
                let members = self.union_members_snapshot(var);
                let canonical = self.canonicalize_union_members(members);
                if canonical.len() == 1 {
                    let display = self.format_type_value(canonical[0]);
                    self.warn_hole_shape_once(
                        var,
                        WarningKind::UnionHoleSolvedMonomorphically,
                        radix_diagnostics::DiagnosticId::WarnUnionHoleSolvedMonomorphically017,
                        "type",
                        span,
                        &display,
                    );
                }
            }
            Type::Array(inner)
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner) => self.collect_hole_shape_warnings(inner, span),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.collect_hole_shape_warnings(key, span);
                self.collect_hole_shape_warnings(value, span);
            }
            Type::PromiseFailable(success, alternate) => {
                self.collect_hole_shape_warnings(success, span);
                self.collect_hole_shape_warnings(alternate, span);
            }
            Type::AsyncCursor(item, alternate) => {
                self.collect_hole_shape_warnings(item, span);
                self.collect_hole_shape_warnings(alternate, span);
            }
            Type::Record(fields) => {
                for (_, field_ty) in fields {
                    self.collect_hole_shape_warnings(field_ty, span);
                }
            }
            Type::Tuple(elements) => {
                for elem in elements {
                    self.collect_hole_shape_warnings(elem, span);
                }
            }
            Type::Union(members) => {
                for member in members {
                    self.collect_hole_shape_warnings(member, span);
                }
            }
            Type::Func(sig) => {
                for param in sig.params {
                    self.collect_hole_shape_warnings(param.ty, span);
                }
                self.collect_hole_shape_warnings(sig.ret, span);
                if let Some(err) = sig.err {
                    self.collect_hole_shape_warnings(err, span);
                }
            }
            Type::Tensor(elem, _)
            | Type::Vector(elem, _)
            | Type::Matrix(elem, _)
            | Type::Sparse(elem, _) => self.collect_hole_shape_warnings(elem, span),
            Type::Applied(base, args) => {
                self.collect_hole_shape_warnings(base, span);
                for arg in args {
                    if let radix_types::AppliedArg::Type(id) = arg {
                        self.collect_hole_shape_warnings(id, span);
                    }
                }
            }
            // Explicit alias uses are not source holes. Other unmatched forms are not
            // traversed here, even if they carry nested types.
            _ => {}
        }
    }

    /// Resolve optional metadata types that do not require an annotation error.
    ///
    /// Handler binding annotations are derived from local control-flow analysis;
    /// if they exist, they should be canonicalized for downstream passes. `None` stays absent;
    /// unresolved results are retained without adding an annotation diagnostic.
    fn resolve_optional_type(&mut self, ty: &mut Option<TypeId>) {
        if let Some(current) = *ty {
            *ty = Some(self.canonicalize_type(current));
        }
    }

    /// Normalize signature slots before walking parameters and the optional body.
    /// The supplied item/body span anchors return-contract diagnostics, not parameter uses.
    fn finalize_function(&mut self, function: &mut HirFunction, span: Span) {
        if function.field_walk_template {
            return;
        }
        self.finalize_decl_type(
            &mut function.ret_ty,
            span,
            radix_diagnostics::DiagnosticId::CannotInferReturnType,
        );
        self.finalize_decl_type(
            &mut function.err_ty,
            span,
            radix_diagnostics::DiagnosticId::CannotInferAlternateExitType,
        );
        for param in &mut function.params {
            self.finalize_param_type(param);
        }

        walk_function_mut(self, function);
    }

    /// Solve a bounded-list capacity hole when its initializer is an exact
    /// array-literal witness. Dynamic expressions and spread elements decline;
    /// they retain the unresolved-capacity diagnostic instead of inventing a bound. An empty
    /// literal supplies zero. A failed equality constraint is reported by index inference.
    fn solve_bounded_array_capacity_from_literal(&mut self, ty: TypeId, expr: &HirExpression) {
        let resolved = self.resolve_inferred_type(ty);
        let Type::BoundedArray { capacity, .. } = self.types.get(resolved).clone() else {
            return;
        };
        if !self.is_unresolved_index_hole(capacity) {
            return;
        }
        let HirExpressionKind::Array(elements) = &expr.kind else {
            return;
        };
        if elements
            .iter()
            .any(|element| matches!(element, HirArrayElement::Spread(_)))
        {
            return;
        }
        let witness = self
            .types
            .intern_index(IndexExpr::Literal(elements.len() as u64));
        self.constrain_index_equal(capacity, witness, expr.span);
    }

    /// Give an exact literal its last chance to solve capacity before diagnosing the local.
    /// Walking the initializer afterward lets its type see the same index substitution.
    fn finalize_local(&mut self, local: &mut HirLocal, span: Span) {
        if let (Some(ty), Some(init)) = (local.ty, local.init.as_ref()) {
            self.solve_bounded_array_capacity_from_literal(ty, init);
        }
        self.finalize_decl_type(
            &mut local.ty,
            span,
            radix_diagnostics::DiagnosticId::CannotInferVariableType,
        );

        walk_local_mut(self, local);
    }
}

impl HirVisitorMut for TypeChecker<'_> {
    /// Finalize function, constant, and struct field/method types before their child nodes.
    /// Other item kinds are not traversed by this override: adding a type-bearing item to the
    /// general HIR walker alone does not extend this finalization walk.
    fn visit_item_mut(&mut self, item: &mut HirItem) {
        match &mut item.kind {
            HirItemKind::Function(function) => self.finalize_function(function, item.span),
            HirItemKind::Constant(const_item) => {
                self.finalize_decl_type(
                    &mut const_item.ty,
                    const_item.value.span,
                    radix_diagnostics::DiagnosticId::CannotInferConstantType,
                );
                self.visit_expr_mut(&mut const_item.value);
            }
            HirItemKind::Struct(struct_item) => {
                for contract in &mut struct_item.implements {
                    for arg in &mut contract.args {
                        self.finalize_non_inferred_policy_slot(arg, item.span);
                    }
                }
                for field in &mut struct_item.fields {
                    self.visit_field_mut(field);
                }
                for method in &mut struct_item.methods {
                    self.finalize_function(&mut method.func, method.span);
                }
            }
            HirItemKind::Enum(enum_item) => {
                for field in &mut enum_item.commune_fields {
                    self.finalize_non_inferred_policy_slot(&mut field.ty, field.span);
                }
                for variant in &mut enum_item.variants {
                    for field in &mut variant.fields {
                        self.finalize_non_inferred_policy_slot(&mut field.ty, field.span);
                    }
                }
            }
            HirItemKind::TypeAlias(alias_item) => {
                self.finalize_non_inferred_policy_slot(&mut alias_item.ty, item.span);
            }
            HirItemKind::Space(space) => {
                if let Some(derived) = &mut space.derived {
                    self.visit_space_expr_mut(derived);
                }
                for axis in &mut space.axes {
                    self.visit_space_axis_mut(axis);
                }
                for method in &mut space.methods {
                    self.visit_space_method_mut(method);
                }
                for constraint in &mut space.constraints {
                    self.visit_space_constraint_mut(constraint);
                }
            }
            _ => {}
        }
    }

    /// Finalize statically declared axis types and domain expressions distinctly from runtime bounds.
    fn visit_space_axis_mut(&mut self, axis: &mut radix_hir::HirSpaceAxis) {
        self.finalize_non_inferred_policy_slot(&mut axis.ty, axis.span);
        self.visit_space_axis_domain_mut(&mut axis.domain);
    }

    /// Canonicalize expression types inside a statically declared axis domain.
    fn visit_space_axis_domain_mut(&mut self, domain: &mut HirExpression) {
        self.visit_expr_mut(domain);
    }

    /// Finalize a space method's return slot and body expression types.
    fn visit_space_method_mut(&mut self, method: &mut radix_hir::HirSpaceMethod) {
        self.finalize_non_inferred_policy_slot(&mut method.ret_ty, method.span);
        self.visit_expr_mut(&mut method.body);
    }

    /// Finalize function return and alternate-exit contracts before body nodes.
    fn visit_function_mut(&mut self, function: &mut HirFunction) {
        let span = function
            .body
            .as_ref()
            .map_or(Span::default(), |body| body.span);
        self.finalize_function(function, span);
    }

    /// Fields have mandatory type slots; normalize before walking any default expression.
    fn visit_field_mut(&mut self, field: &mut HirField) {
        self.finalize_required_type(
            &mut field.ty,
            field.span,
            radix_diagnostics::DiagnosticId::CannotInferFieldType,
        );

        walk_field_mut(self, field);
    }

    /// Use the declaration statement's span for local errors, and avoid a second local walk.
    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        if let HirStatementKind::Local(local) = &mut stmt.kind {
            self.finalize_local(local, stmt.span);
            return;
        }

        walk_stmt_mut(self, stmt);
    }

    /// Finalize local declaration types before visiting their initializer.
    fn visit_local_mut(&mut self, local: &mut HirLocal) {
        let span = local
            .init
            .as_ref()
            .map_or(Span::default(), |expr| expr.span);
        self.finalize_local(local, span);
    }

    /// Finalize expression type annotations after inference has converged.
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        self.finalize_expr_type(&mut expr.ty, expr.span);
        self.finalize_empty_list_type(expr);
        if let HirExpressionKind::For { binding_ty, .. } = &mut expr.kind {
            self.resolve_optional_type(binding_ty);
        }
        if let HirExpressionKind::CarriedReduce { state_ty, .. } = &mut expr.kind {
            self.resolve_optional_type(state_ty);
        }
        if let HirExpressionKind::ShapedCompare(compare) = &mut expr.kind {
            compare.ty.element = self.canonicalize_type(compare.ty.element);
            compare.ty.shape = self.canonicalize_index(compare.ty.shape);
        }
        if let HirExpressionKind::ShapedConversion(conversion) = &mut expr.kind {
            conversion.target_element = self.canonicalize_type(conversion.target_element);
        }
        // Closure parameters may be inferred solely from an expected signature, including
        // builtin parameter types with no source name. Write those solutions into the HIR
        // parameter slots as well as the expression type consumed by lowering.
        if let HirExpressionKind::Closure(params, ..) = &mut expr.kind {
            for param in params {
                self.finalize_param_type(param);
            }
        }

        walk_expr_mut(self, expr);
    }

    /// Canonicalize handler binding types derived from failable control flow.
    fn visit_cape_mut(&mut self, cape: &mut HirCatch) {
        self.resolve_optional_type(&mut cape.binding_ty);

        radix_hir::visit::walk_cape_mut(self, cape);
    }
}
