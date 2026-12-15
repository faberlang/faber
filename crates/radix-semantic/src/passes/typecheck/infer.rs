//! Checker-local type constraints, structural unification, and substitution resolution.
//!
//! HIR checking supplies `TypeId`s from the shared `TypeTable`, spans for diagnostics,
//! and the checker's collected nominal/alias metadata. This module returns arena-local
//! types, interns reconstructed compound types, binds monomorphic and marker holes in
//! `substitutions`, and accumulates union-hole members separately in `union_members`.
//! Index equality and shape witnesses use `index_infer`, `tensor_index`, and the current
//! call/return boundary context; they are not encoded as type substitutions.
//!
//! Resolution follows outer aliases and substitutions only. Compound children remain
//! partial until `finalize.rs` canonicalizes checked HIR and diagnoses unsolved holes.
//! Union holes deliberately remain open during checking: resolving one to a concrete
//! member snapshot would lose later constraints. Copying members between two union holes,
//! however, copies only the current snapshot; it does not install a dependency edge.
//! All IDs and side tables must come from the same analysis. Alias/substitution chains
//! and structural type children must be acyclic: occurs checks guard new bindings over
//! the arena children they traverse, not arbitrary mutations of the public side tables.
//!
//! Assignment is directional, joins accept either assignability direction, and most
//! container arguments are invariant. Nominal conformance is checked at the assignment
//! entry point, not during invariant recursion. Expression/store coercions live in
//! `expr.rs` and `store.rs`; a successful type relation here does not insert HIR conversions.
//!
//! Failures append structured diagnostics and generally return the checker error type;
//! recursive reconstruction can instead retain error-typed children, and some index
//! failures recover with the actual index. There is no rollback of prior constraints.
//! Callers must consult diagnostics rather than treat a non-error outer type as proof of
//! success. Resolution path-compresses substitutions even through `&self`. Invalid visited
//! arena IDs panic rather than produce source diagnostics; recursive walks assume the
//! acyclic inputs above. No file or process I/O is performed here.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

/// Compatibility policy for outer types and recursive structural positions.
///
/// These policies select the primitive numeric join and fallback comparison, not a
/// blanket predicate over the whole type tree. Each compound arm explicitly chooses
/// its child policy, and inference-hole binding happens before fallback comparison.
#[derive(Copy, Clone)]
enum UnifyPolicy {
    /// Accept either assignability direction at the fallback comparison.
    /// The primitive integer/float join also selects the float type under this policy.
    Join,
    /// Accept source-to-destination assignability at the fallback comparison only.
    Assign,
    /// A type-argument position: the two sides must be the same type, with
    /// only inference holes free to bind. A container of one element type is
    /// never a container of another: both names would share storage, and the store
    /// policy belongs to the destination cell, not the alias used to write through it.
    Invariant,
}

impl TypeChecker<'_> {
    /// Test whether `var` is reachable through `ty`'s resolved type children.
    ///
    /// Both tokens must refer to this checker's inference/arena state. Monomorphic,
    /// union, and marker holes are recognized by identity; structural children include
    /// function results, alternate exits, and `OneOf` type constraints. Index arguments
    /// and a union hole's separately accumulated members are not traversed here.
    ///
    /// The result is memoized by `(var, resolved type)`. Successful substitution binds
    /// clear that cache so a formerly absent occurrence can be found after binding.
    /// This query emits no diagnostics and does not bind a variable, although resolving
    /// substitutions can path-compress the map. This is not a transitive query through
    /// `union_members`: a `false` answer cannot certify that the separate accumulation
    /// graph has no cycle. Existing arena-child cycles are also outside this contract.
    ///
    /// # Panics
    ///
    /// Panics if any inspected type ID is outside this checker's type arena.
    pub fn occurs_in(&mut self, var: InferVar, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        if let Some(&cached) = self.infer.occurs_cache.get(&(var, resolved)) {
            return cached;
        }
        let result = self.occurs_in_uncached(var, resolved);
        self.infer.occurs_cache.insert((var, resolved), result);
        result
    }

    /// Inspect one resolved type, delegating child traversal to the memoized occurs check.
    ///
    /// Nominal declarations are leaves: only type children stored in the arena entry are
    /// followed, not fields looked up through declaration metadata or index expressions.
    fn occurs_in_uncached(&mut self, var: InferVar, resolved: TypeId) -> bool {
        if let Some(found) = self.infer_var_of(resolved) {
            return found == var;
        }
        if let Some(found) = self.infer_union_var_of(resolved) {
            return found == var;
        }
        if let Type::MarkerHole { var: found, .. } = self.types.get(resolved) {
            return *found == var;
        }
        // Clone children out of the table first — recursive occurs needs `&mut self`.
        let children: Vec<TypeId> = match self.types.get(resolved) {
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::BoundedQueue { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::BoundedStack { element: inner, .. }
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Set(inner)
            | Type::Alias(_, inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => vec![*inner],
            Type::Map(key, value)
            | Type::Ledger(key, value)
            | Type::PromiseFailable(key, value)
            | Type::AsyncCursor(key, value) => {
                vec![*key, *value]
            }
            Type::Func(sig) => {
                let mut kids: Vec<TypeId> = sig.params.iter().map(|p| p.ty).collect();
                kids.push(sig.ret);
                if let Some(err) = sig.err {
                    kids.push(err);
                }
                for param in &sig.type_params {
                    if let TypeParamConstraint::OneOf(types) = &param.constraint {
                        kids.extend(types.iter().copied());
                    }
                }
                kids
            }
            Type::Applied(base, args) => {
                let mut kids = vec![*base];
                kids.extend(args.iter().filter_map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => Some(*id),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
                }));
                kids
            }
            Type::Union(types) | Type::Intersection(types) => types.clone(),
            Type::Tuple(elems) => elems.clone(),
            Type::Record(fields) => fields.values().copied().collect(),
            _ => return false,
        };
        children.into_iter().any(|child| self.occurs_in(var, child))
    }

    /// Bind an unbound monomorphic variable, or join an existing binding with `ty`.
    ///
    /// The caller must supply a monomorphic variable from this run; union holes take the
    /// accumulation path instead. New bindings resolve `ty`, reject an occurs cycle with
    /// a `TypeMismatch` carrying `issue` at `span`, and clear the occurs cache before
    /// insertion. Existing bindings are unified with join policy, not overwritten.
    ///
    /// Returns the resolved/newly joined type, or a recovery type after a diagnostic.
    /// Earlier bindings are retained on failure; even a compound return may contain
    /// error children, so diagnostics remain authoritative.
    pub(crate) fn bind_infer_with_diagnostic(
        &mut self,
        var: InferVar,
        ty: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        let existing = self.infer.substitutions.borrow().get(&var).copied();
        if let Some(existing) = existing {
            return self.unify_with_policy(existing, resolved, span, issue, UnifyPolicy::Join);
        }

        if self.occurs_in(var, resolved) {
            self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
            return self.error_type;
        }

        self.infer.bind(var, resolved);
        resolved
    }

    /// Bind a family-specific marker hole using an exact, same-family witness.
    ///
    /// A witness from another family reports `issue` and returns the error type.
    /// Existing bindings must be equal, not merely assignable; this keeps a numeric
    /// policy or precision marker from widening while inference is gathering constraints.
    fn bind_marker_hole(
        &mut self,
        var: InferVar,
        family: MarkerFamily,
        witness: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        let Some(witness) = self.materialize_marker_witness(family, witness) else {
            self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
            return self.error_type;
        };
        let before = self.errors.len();
        self.bind_infer_exact_issue(var, witness, span, issue);
        if self.errors.len() > before {
            return self.error_type;
        }
        self.infer
            .substitutions
            .borrow()
            .get(&var)
            .copied()
            .unwrap_or(witness)
    }

    /// Resolve a witness and retain only forms admitted by the requested marker family.
    ///
    /// Admits modular words, saturating integer/float cells, instant precisions, and an
    /// open marker hole of the same family. `None` means no witness, with no diagnostic;
    /// successful concrete cases may intern their canonical carrier in the type arena.
    fn materialize_marker_witness(
        &mut self,
        family: MarkerFamily,
        witness: TypeId,
    ) -> Option<TypeId> {
        let witness = self.resolve_inferred_type(witness);
        match (family, self.types.get(witness).clone()) {
            (MarkerFamily::Wrapping, Type::ModularWord(width)) => {
                Some(self.types.intern(Type::ModularWord(width)))
            }
            (MarkerFamily::Saturating, Type::SaturatingWord(width)) => {
                Some(self.types.intern(Type::SaturatingWord(width)))
            }
            (
                MarkerFamily::Saturating,
                Type::PolicyFloat(radix_types::FloatPolicy::Saturating, width),
            ) => Some(self.types.intern(Type::PolicyFloat(
                radix_types::FloatPolicy::Saturating,
                width,
            ))),
            (MarkerFamily::Instant, Type::SizedInstant(precision)) => {
                Some(self.types.sized_instans(precision))
            }
            (MarkerFamily::Instant, Type::Primitive(Primitive::Instant)) => {
                Some(self.types.primitive(Primitive::Instant))
            }
            (expected, Type::MarkerHole { family: other, .. }) if expected == other => {
                Some(witness)
            }
            _ => None,
        }
    }

    /// Bind a variable for equality, refusing assignable-but-distinct types.
    ///
    /// `var` must be a bindable monomorphic or marker variable in this checker, never a
    /// union accumulator. A new binding resolves `ty` and checks for an occurs cycle;
    /// an existing binding is compared through `TypeTable::equals` without replacement.
    /// Unlike join binding, this cannot widen an authored annotation.
    ///
    /// A mismatch or occurs cycle appends `TypeMismatch` with `issue` at `span` and
    /// leaves the binding unchanged. There is no result flag: callers needing one must
    /// inspect diagnostics. Successful new bindings invalidate the occurs cache.
    ///
    /// # Panics
    ///
    /// Panics if a visited type ID is outside the arena. Alias/substitution chains
    /// and structural children must satisfy the module's acyclicity requirements.
    pub fn bind_infer_exact_issue(
        &mut self,
        var: InferVar,
        ty: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) {
        let resolved = self.resolve_inferred_type(ty);
        let existing = self.infer.substitutions.borrow().get(&var).copied();
        if let Some(existing) = existing {
            let existing_resolved = self.resolve_inferred_type(existing);
            if !self.types.equals(existing_resolved, resolved) {
                self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
            }
            return;
        }

        if self.occurs_in(var, resolved) {
            self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
            return;
        }

        self.infer.bind(var, resolved);
    }

    /// Join two partial arena-local types using compatibility in either direction.
    ///
    /// Resolves aliases and binds inference holes while reconstructing supported compound
    /// shapes. The fallback accepts either assignability direction; most container
    /// arguments still recurse invariantly, and union holes accumulate rather than close.
    /// This is not a general least-upper-bound or union constructor, nor is it a store
    /// conversion. Directional source-to-slot checks use `unify_assign_issue` instead.
    ///
    /// Incompatibility appends a diagnostic using `issue` and `span`. The result may be
    /// the error type or a compound containing error children; earlier constraints are
    /// not rolled back. Inputs and the result belong to this checker's type arena.
    ///
    /// # Panics
    ///
    /// Panics for an out-of-arena visited type ID; inputs must satisfy the module's
    /// acyclic type/substitution invariant.
    pub fn unify_join(
        &mut self,
        a: TypeId,
        b: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        if let Some(ty) = self.bottom_join(a, b) {
            return ty;
        }
        self.unify_with_policy(a, b, span, issue, UnifyPolicy::Join)
    }

    /// Check source type `a` against destination `b`, binding partial types as needed.
    ///
    /// Inputs belong to this checker's arena. The outer assignment first checks `sermo`
    /// routing and declared nominal conformance, then applies directional unification.
    /// That outer conformance rule is not inherited by invariant container arguments.
    /// A typed integer entering a float slot selects the explicit-conversion diagnostic
    /// instead of the supplied `issue`; other failures normally use `issue` at `span`.
    ///
    /// Returns the accepted/reconstructed type, which can still be an open hole, or a
    /// recovery type on failure. Diagnostics are authoritative: compound results can
    /// contain error children. Constraints already recorded are not rolled back, and
    /// no expression, store, or runtime conversion is inserted here.
    ///
    /// # Panics
    ///
    /// Panics for an out-of-arena visited type ID; inputs and nominal metadata must
    /// satisfy the module's same-analysis and acyclicity requirements.
    pub fn unify_assign_issue(
        &mut self,
        a: TypeId,
        b: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        if self.is_bottom(a) {
            return b;
        }
        if self.rational_widening(a, b) {
            return b;
        }
        // Contract subsumption enters at one insertion point, Assign only,
        // before the `types.is_assignable` delegation. Implemented as a
        // pre-check at this public funnel entry rather than an arm inside
        // `unify_with_policy`'s fallthrough: every funnel site (argument,
        // initializer, return, `⇥` channel) calls here, while the structural
        // arms recurse through `unify_with_policy` directly — so conformance
        // never leaks into type-argument positions and parameterized types
        // stay invariant (`lista<Concrete>` is not `lista<Contract>`).
        if let Some(rejected) = self.sermo_assign_precheck(a, b, span) {
            return rejected;
        }
        if let Some(destination) = self.conformance_destination(a, b) {
            return destination;
        }
        let issue = if self.is_integer_into_float(a, b) {
            radix_diagnostics::DiagnosticId::IntegerToFloatRequiresConversion
        } else {
            issue
        };
        self.unify_with_policy(a, b, span, issue, UnifyPolicy::Assign)
    }

    /// Relate two types invariantly (no implicit numeric widening), reporting `issue` on mismatch.
    pub(in crate::passes::typecheck) fn unify_invariant_issue(
        &mut self,
        a: TypeId,
        b: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant)
    }

    /// Recognize a typed non-decimal plain integer flowing into a plain float slot.
    ///
    /// Resolves outer aliases/substitutions, but does not strip access or optional
    /// wrappers. Policy words and policy floats are not included in this predicate.
    pub(super) fn is_integer_into_float(&self, a: TypeId, b: TypeId) -> bool {
        let from = self.peel_nominal_aliases(a);
        let to = self.peel_nominal_aliases(b);
        matches!(
            (self.types.get(from), self.types.get(to)),
            (
                Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _),
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
            )
        ) && !matches!(self.types.get(from), Type::SizedNumeric(_, w) if w.is_decimal())
    }

    /// Return the alias-peeled destination when outer assignment accepts conformance.
    ///
    /// Bare structures match only the same nominal definition; interfaces require a
    /// recorded `implet` clause. Union destinations accept any member, intersections
    /// require every member, with ordinary assignability also considered per member.
    /// `None` leaves checking to structural unification. This neither binds inference
    /// holes nor establishes conformance inside parameterized types.
    fn conformance_destination(&self, a: TypeId, b: TypeId) -> Option<TypeId> {
        let from = self.peel_nominal_aliases(a);
        let to = self.peel_nominal_aliases(b);
        if self.accepts_via_conformance(from, to) {
            return Some(to);
        }
        None
    }

    /// Resolve outer substitutions and aliases without removing structural wrappers.
    ///
    /// The returned ID is local to this arena; optional, access, and applied-type
    /// wrappers remain for the consumer to interpret. No missing type is synthesized.
    pub(super) fn peel_nominal_aliases(&self, ty: TypeId) -> TypeId {
        let mut resolved = self.resolve_inferred_type(ty);
        loop {
            match self.types.get(resolved) {
                Type::Alias(_, inner) => resolved = *inner,
                _ => return resolved,
            }
        }
    }

    pub(super) fn is_bottom(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.peel_nominal_aliases(ty)),
            Type::Primitive(Primitive::Never)
        )
    }

    pub(super) fn bottom_join(&self, a: TypeId, b: TypeId) -> Option<TypeId> {
        if self.is_bottom(a) {
            Some(b)
        } else if self.is_bottom(b) {
            Some(a)
        } else {
            None
        }
    }

    /// An operand with no normal value: the eager operator reading it never completes.
    pub(super) fn bottom_operand(&self, ty: TypeId) -> Option<TypeId> {
        self.is_bottom(ty).then(|| self.resolve_inferred_type(ty))
    }

    /// Result type of an eager operator over checked operands. An operand with no
    /// normal value means the operation itself never completes, so the result is
    /// that bottom type; unlike [`Self::bottom_join`], the peer type is not the result.
    pub(super) fn eager_bottom(&self, a: TypeId, b: TypeId) -> Option<TypeId> {
        self.bottom_operand(a).or_else(|| self.bottom_operand(b))
    }

    /// Test nominal identity or recorded interface implementation at the destination.
    ///
    /// Union/intersection members combine this test with ordinary assignability. The
    /// top-level caller supplies alias-peeled types; this recursive helper does not
    /// independently normalize every destination member or solve inference holes.
    fn accepts_via_conformance(&self, from: TypeId, to: TypeId) -> bool {
        match self.types.get(to) {
            // Slot law: a union destination accepts when any member accepts.
            // `types.is_assignable` already covers non-contract members; this
            // arm adds contract acceptance per member (the `⇥` channel case).
            Type::Union(members) => members.iter().any(|member| {
                self.accepts_via_conformance(from, *member)
                    || self.types.is_assignable(from, *member)
            }),
            // `(_, Intersection(to))` under Assign: every constituent holds.
            Type::Intersection(members) => members.iter().all(|member| {
                self.accepts_via_conformance(from, *member)
                    || self.types.is_assignable(from, *member)
            }),
            Type::Struct(base) => self
                .struct_def_from_type(from)
                .is_some_and(|from_def| from_def == *base),
            Type::Interface(iface) => self
                .struct_def_from_type(from)
                .is_some_and(|from_def| self.struct_implements(from_def, *iface)),
            _ => false,
        }
    }

    /// Query collected interface IDs for a nominal definition; absent metadata is `false`.
    fn struct_implements(&self, from: DefId, iface: DefId) -> bool {
        self.contracts
            .implemented_interfaces
            .get(&from)
            .is_some_and(|interfaces| interfaces.contains(&iface))
    }

    /// Assign `a` to `b` after stripping their outer access-marker wrappers.
    ///
    /// Resolve both arena-local types before peeling, then use `unify_assign_issue` for
    /// payload compatibility and diagnostic recovery. This checks payload shape only:
    /// ownership, binding, and borrow legality must be checked at their respective sites.
    /// It may bind holes, intern types, or append diagnostics, but does not rewrite HIR.
    /// Peeling removes aliases and at most one access marker on each side, not nested
    /// optionals or arbitrary layers of access markers.
    ///
    /// # Panics
    ///
    /// Has the arena-ID and acyclicity requirements of `unify_assign_issue`.
    pub fn unify_carrier_assign(
        &mut self,
        a: TypeId,
        b: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        let a = self
            .types
            .peel_access_marker(self.resolve_inferred_type(a))
            .1;
        let b = self
            .types
            .peel_access_marker(self.resolve_inferred_type(b))
            .1;
        self.unify_assign_issue(a, b, span, issue)
    }

    /// Accept concrete bounded ASCII capacities only in nondecreasing order.
    ///
    /// Resolves both arena-local index IDs; unknown/index-parameter terms return
    /// `false`, leaving equality-shaped inference to the index unifier.
    fn is_bounded_ascii_capacity_assignable(
        &mut self,
        from: crate::IndexId,
        to: crate::IndexId,
    ) -> bool {
        let from = self.resolve_index(from);
        let to = self.resolve_index(to);
        match (self.types.get_index(from), self.types.get_index(to)) {
            (IndexExpr::Literal(from), IndexExpr::Literal(to)) => from <= to,
            _ => false,
        }
    }

    /// Recognize a resolved literal capacity of one, the implicit scalar-to-ASCII case.
    fn bounded_ascii_capacity_is_one(&mut self, capacity: crate::IndexId) -> bool {
        let capacity = self.resolve_index(capacity);
        matches!(self.types.get_index(capacity), IndexExpr::Literal(1))
    }

    /// Recursively relate two partial types under the requested compatibility policy.
    ///
    /// Outer aliases normalize before holes bind. Union accumulators precede ordinary
    /// variables so they cannot accidentally become monomorphic substitutions. Compound
    /// cases explicitly choose their child policy; index/shape relations are delegated
    /// to their own solver and may record boundary obligations. Failure is diagnostic,
    /// not transactional: a later rejected child does not undo earlier successful binds.
    /// Equal normalized IDs return immediately, without inspecting structural children;
    /// this operation relates partial types, it is not a whole-type validity walk.
    fn unify_with_policy(
        &mut self,
        a: TypeId,
        b: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
        policy: UnifyPolicy,
    ) -> TypeId {
        let left = self.normalize_applied_alias(self.resolve_inferred_type(a));
        let right = self.normalize_applied_alias(self.resolve_inferred_type(b));
        if left == right {
            return left;
        }

        // Union-hole accumulation arms run before the monomorphic bind
        // path. A `∪` hole (`Type::InferUnion`) never binds through
        // `substitutions`; direct flows into the slot accumulate members and
        // the hole itself is returned so later flows keep accumulating.
        if let Some(var) = self.infer_union_var_of(left) {
            return self.accumulate_into_union_hole(var, right, span, issue);
        }
        if let Some(var) = self.infer_union_var_of(right) {
            return self.accumulate_into_union_hole(var, left, span, issue);
        }

        if let Some(var) = self.infer_var_of(left) {
            return self.bind_infer_with_diagnostic(var, right, span, issue);
        }
        if let Some(var) = self.infer_var_of(right) {
            return self.bind_infer_with_diagnostic(var, left, span, issue);
        }

        // Generic parameters must be substituted with fresh inference holes in
        // `generic.rs` before assignment checks; binding declaration params here
        // would accidentally share constraints between independent instantiations.

        let left_ty = self.types.get(left).clone();
        let right_ty = self.types.get(right).clone();

        if let Type::MarkerHole { family, var } = &left_ty {
            return self.bind_marker_hole(*var, *family, right, span, issue);
        }
        if let Type::MarkerHole { family, var } = &right_ty {
            return self.bind_marker_hole(*var, *family, left, span, issue);
        }

        match (left_ty, right_ty) {
            (Type::Primitive(Primitive::Int), Type::Primitive(Primitive::Float))
            | (Type::Primitive(Primitive::Float), Type::Primitive(Primitive::Int))
                if matches!(policy, UnifyPolicy::Join) =>
            {
                return self.float_type();
            }
            (Type::Primitive(a), Type::Primitive(b)) if a == b => return left,
            (Type::Array(a), Type::Array(b)) => {
                // A list of tensors relates its elements through the first one; only an
                // outermost list, with no record path above it, names such a carrier.
                let outer = self.shape_site.enter_element();
                let inner = self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant);
                self.shape_site.exit_element(outer);
                return self.types.array(inner);
            }
            (Type::Queue(a), Type::Queue(b)) => {
                let inner = self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant);
                return self.types.queue(inner);
            }
            (Type::Stack(a), Type::Stack(b)) => {
                let inner = self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant);
                return self.types.stack(inner);
            }
            (Type::Map(ka, va), Type::Map(kb, vb)) => {
                let key = self.unify_with_policy(ka, kb, span, issue, UnifyPolicy::Invariant);
                let value = self.unify_with_policy(va, vb, span, issue, UnifyPolicy::Invariant);
                return self.types.map(key, value);
            }
            (Type::Ledger(ka, va), Type::Ledger(kb, vb)) => {
                let key = self.unify_with_policy(ka, kb, span, issue, UnifyPolicy::Invariant);
                let value = self.unify_with_policy(va, vb, span, issue, UnifyPolicy::Invariant);
                return self.types.ledger(key, value);
            }
            (Type::Set(a), Type::Set(b)) => {
                let inner = self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant);
                return self.types.set(inner);
            }
            (Type::Promise(a), Type::Promise(b)) => {
                let inner = self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant);
                return self.types.promissum(inner);
            }
            (Type::Promise(a), Type::PromiseFailable(b, err))
                if matches!(policy, UnifyPolicy::Assign) =>
            {
                let err = self.resolve_inferred_type(err);
                if self.infer_var_of(err).is_some() {
                    self.infer.empty_promise_witnesses.push(err);
                }
                let success = self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant);
                return self.types.promissum(success);
            }
            (Type::PromiseFailable(asuccess, aerr), Type::PromiseFailable(bsuccess, berr)) => {
                let success =
                    self.unify_with_policy(asuccess, bsuccess, span, issue, UnifyPolicy::Invariant);
                let alternate =
                    self.unify_with_policy(aerr, berr, span, issue, UnifyPolicy::Invariant);
                return self.types.promissum_failable(success, alternate);
            }
            (Type::Cursor(a), Type::Cursor(b)) => {
                let inner = self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant);
                return self.types.cursor(inner);
            }
            (Type::AsyncCursor(aitem, aerr), Type::AsyncCursor(bitem, berr)) => {
                let item =
                    self.unify_with_policy(aitem, bitem, span, issue, UnifyPolicy::Invariant);
                let alternate =
                    self.unify_with_policy(aerr, berr, span, issue, UnifyPolicy::Invariant);
                return self.types.async_cursor(item, alternate);
            }
            (Type::Option(a), Type::Option(b)) => {
                let inner = self.unify_with_policy(a, b, span, issue, policy);
                return self.types.option(inner);
            }
            (Type::Tuple(from), Type::Tuple(to)) => {
                if from.len() != to.len() {
                    self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                    return self.error_type;
                }
                let elements = from
                    .into_iter()
                    .zip(to)
                    .map(|(from, to)| {
                        self.unify_with_policy(from, to, span, issue, UnifyPolicy::Invariant)
                    })
                    .collect();
                return self.types.tuple(elements);
            }
            (Type::Intersection(from), Type::Intersection(to)) => {
                return self.unify_intersection_members(from, to, span, issue, policy);
            }
            // `T ∩ Contract` after call-site substitution is an intersection
            // whose `T` position is a fresh inference hole. Bind the hole to
            // the source and check the remaining nominal members through the
            // ordinary assignment path, exactly as `lista<T>` binds its
            // element. Without an inference hole the conformance pre-check
            // already covers the intersection, so the guard keeps this arm
            // out of plain structural joins.
            (_, Type::Intersection(members))
                if members.iter().any(|member| {
                    self.infer_var_of(self.resolve_inferred_type(*member))
                        .is_some()
                }) =>
            {
                return self.unify_into_destination_intersection(left, members, span, issue);
            }
            (Type::Record(from), Type::Record(to)) => {
                if from.len() != to.len() {
                    self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                    return self.error_type;
                }
                let mut fields = Vec::with_capacity(from.len());
                for (name, from_ty) in from {
                    let Some(to_ty) = to.get(&name).copied() else {
                        self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                        return self.error_type;
                    };
                    // Preserve the field path while relating tensor children so a
                    // retained equation reads this field, not the outer record's axes.
                    self.shape_site.fields.push(name);
                    let unified = self.unify_with_policy(from_ty, to_ty, span, issue, policy);
                    self.shape_site.fields.pop();
                    fields.push((name, unified));
                }
                return self.types.record(fields);
            }
            (Type::Ref(ma, a), Type::Ref(mb, b)) if ma == mb => {
                let inner = self.unify_with_policy(a, b, span, issue, UnifyPolicy::Invariant);
                return self.types.reference(ma, inner);
            }
            (Type::Tensor(ea, sa), Type::Tensor(eb, sb)) => {
                let elem = self.unify_with_policy(ea, eb, span, issue, UnifyPolicy::Invariant);
                let shape = match self.unify_shape_at_boundary(sa, sb, span) {
                    Some(Ok(shape)) => shape,
                    Some(Err(())) => return self.error_type,
                    None => {
                        match super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span) {
                            Ok(shape) => shape,
                            Err(()) => return self.error_type,
                        }
                    }
                };
                return self.types.tensor_with_shape(elem, shape);
            }
            (Type::Applied(base_a, args_a), Type::Applied(base_b, args_b))
                if self.types.equals(base_a, base_b) && args_a.len() == args_b.len() =>
            {
                let Some(args) =
                    self.unify_applied_args(args_a, args_b, span, issue, UnifyPolicy::Invariant)
                else {
                    return self.error_type;
                };
                return self.types.intern(Type::Applied(base_a, args));
            }
            // Register carriers need both invariant elements and related shape indices;
            // plain arena assignability cannot bind holes inside either component.
            (Type::Vector(ea, wa), Type::Vector(eb, wb)) => {
                let elem = self.unify_with_policy(ea, eb, span, issue, UnifyPolicy::Invariant);
                let Ok(width) = super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                else {
                    return self.error_type;
                };
                return self.types.vector_with_width(elem, width);
            }
            (Type::Matrix(ea, sa), Type::Matrix(eb, sb)) => {
                let elem = self.unify_with_policy(ea, eb, span, issue, UnifyPolicy::Invariant);
                let Ok(shape) = super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span)
                else {
                    return self.error_type;
                };
                return self.types.matrix_with_shape(elem, shape);
            }
            (Type::Sparse(ea, sa), Type::Sparse(eb, sb)) => {
                let elem = self.unify_with_policy(ea, eb, span, issue, UnifyPolicy::Invariant);
                let Ok(shape) = super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span)
                else {
                    return self.error_type;
                };
                return self.types.sparsa_with_shape(elem, shape);
            }
            // The one-byte bounded carrier produced by a char literal or
            // scalar index may flow into bare unbounded ascii. The reverse
            // direction remains explicit-only.
            (Type::BoundedAscii { capacity }, Type::Primitive(Primitive::Ascii))
                if matches!(policy, UnifyPolicy::Assign)
                    && self.bounded_ascii_capacity_is_one(capacity) =>
            {
                return right;
            }
            (Type::BoundedAscii { capacity: ca }, Type::BoundedAscii { capacity: cb }) => {
                // Capacity widening is directional assignment only. Joins and
                // equality-shaped inference remain invariant in `N`.
                if matches!(policy, UnifyPolicy::Assign)
                    && self.is_bounded_ascii_capacity_assignable(ca, cb)
                {
                    return right;
                }
                let Ok(capacity) =
                    super::tensor_index::unify_tensor_shape_indices(self, ca, cb, span)
                else {
                    return self.error_type;
                };
                return self.types.bounded_ascii(capacity);
            }
            (Type::BoundedString { capacity: ca }, Type::BoundedString { capacity: cb }) => {
                let Ok(capacity) =
                    super::tensor_index::unify_tensor_shape_indices(self, ca, cb, span)
                else {
                    return self.error_type;
                };
                return self.types.bounded_textus(capacity);
            }
            (Type::BoundedBytes { capacity: ca }, Type::BoundedBytes { capacity: cb }) => {
                let Ok(capacity) =
                    super::tensor_index::unify_tensor_shape_indices(self, ca, cb, span)
                else {
                    return self.error_type;
                };
                return self.types.bounded_octeti(capacity);
            }
            (Type::Pages { count: ca }, Type::Pages { count: cb }) => {
                if radix_types::index_terms_linear_equal(ca, cb, self.types) {
                    return self.types.pages(ca);
                }
                let Ok(count) = super::tensor_index::unify_tensor_shape_indices(self, ca, cb, span)
                else {
                    return self.error_type;
                };
                return self.types.pages(count);
            }
            (
                Type::SymbolicFloat {
                    sign: sa,
                    exp: ea,
                    mant: ma,
                },
                Type::SymbolicFloat {
                    sign: sb,
                    exp: eb,
                    mant: mb,
                },
            ) => {
                let (Ok(sign), Ok(exp), Ok(mant)) = (
                    super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span),
                    super::tensor_index::unify_tensor_shape_indices(self, ea, eb, span),
                    super::tensor_index::unify_tensor_shape_indices(self, ma, mb, span),
                ) else {
                    return self.error_type;
                };
                return self.types.symbolic_float(sign, exp, mant);
            }
            (
                Type::SymbolicFloat {
                    sign: sa,
                    exp: ea,
                    mant: ma,
                },
                Type::SizedNumeric(Primitive::Float, width),
            )
            | (
                Type::SizedNumeric(Primitive::Float, width),
                Type::SymbolicFloat {
                    sign: sa,
                    exp: ea,
                    mant: ma,
                },
            ) => {
                if let Some(format) = width.float_format() {
                    let sb = self
                        .types
                        .intern_index(radix_types::IndexExpr::Literal(u64::from(
                            format.sign_bits(),
                        )));
                    let eb = self
                        .types
                        .intern_index(radix_types::IndexExpr::Literal(u64::from(
                            format.exp_bits(),
                        )));
                    let mb = self
                        .types
                        .intern_index(radix_types::IndexExpr::Literal(u64::from(
                            format.mant_bits(),
                        )));
                    let (Ok(sign), Ok(exp), Ok(mant)) = (
                        super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span),
                        super::tensor_index::unify_tensor_shape_indices(self, ea, eb, span),
                        super::tensor_index::unify_tensor_shape_indices(self, ma, mb, span),
                    ) else {
                        return self.error_type;
                    };
                    return self.types.symbolic_float(sign, exp, mant);
                }
            }
            (
                Type::SymbolicFloat {
                    sign: sa,
                    exp: ea,
                    mant: ma,
                },
                Type::Primitive(Primitive::Float),
            )
            | (
                Type::Primitive(Primitive::Float),
                Type::SymbolicFloat {
                    sign: sa,
                    exp: ea,
                    mant: ma,
                },
            ) => {
                let sb = self.types.intern_index(radix_types::IndexExpr::Literal(1));
                let eb = self.types.intern_index(radix_types::IndexExpr::Literal(11));
                let mb = self.types.intern_index(radix_types::IndexExpr::Literal(52));
                let (Ok(sign), Ok(exp), Ok(mant)) = (
                    super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span),
                    super::tensor_index::unify_tensor_shape_indices(self, ea, eb, span),
                    super::tensor_index::unify_tensor_shape_indices(self, ma, mb, span),
                ) else {
                    return self.error_type;
                };
                return self.types.symbolic_float(sign, exp, mant);
            }
            (Type::SymbolicSigned { width: wa }, Type::SymbolicSigned { width: wb }) => {
                if matches!(policy, UnifyPolicy::Assign) && self.types.is_assignable(left, right) {
                    return right;
                }
                let Ok(width) = super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                else {
                    return self.error_type;
                };
                return self.types.symbolic_signed(width);
            }
            (Type::SymbolicUnsigned { width: wa }, Type::SymbolicUnsigned { width: wb }) => {
                if matches!(policy, UnifyPolicy::Assign) && self.types.is_assignable(left, right) {
                    return right;
                }
                let Ok(width) = super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                else {
                    return self.error_type;
                };
                return self.types.symbolic_unsigned(width);
            }
            (Type::SymbolicBits { width: wa }, Type::SymbolicBits { width: wb }) => {
                if radix_types::index_terms_linear_equal(wa, wb, self.types) {
                    return self.types.symbolic_bits(wa);
                }
                let Ok(width) = super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                else {
                    return self.error_type;
                };
                return self.types.symbolic_bits(width);
            }
            (Type::SymbolicBits { width: wa }, Type::Bits(width))
            | (Type::Bits(width), Type::SymbolicBits { width: wa }) => {
                let wb = self
                    .types
                    .intern_index(radix_types::IndexExpr::Literal(u64::from(width.bits())));
                let Ok(width) = super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                else {
                    return self.error_type;
                };
                return self.types.symbolic_bits(width);
            }
            (Type::SymbolicSigned { width: wa }, Type::SizedNumeric(Primitive::Int, width))
            | (Type::SizedNumeric(Primitive::Int, width), Type::SymbolicSigned { width: wa }) => {
                if width.is_signed_int()
                    && let Some(bits) = width.int_bit_width()
                {
                    let wb = self
                        .types
                        .intern_index(radix_types::IndexExpr::Literal(u64::from(bits)));
                    let Ok(width) =
                        super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                    else {
                        return self.error_type;
                    };
                    return self.types.symbolic_signed(width);
                }
            }
            (Type::SymbolicUnsigned { width: wa }, Type::SizedNumeric(Primitive::Int, width))
            | (Type::SizedNumeric(Primitive::Int, width), Type::SymbolicUnsigned { width: wa }) => {
                if width.is_unsigned_int()
                    && let Some(bits) = width.int_bit_width()
                {
                    let wb = self
                        .types
                        .intern_index(radix_types::IndexExpr::Literal(u64::from(bits)));
                    let Ok(width) =
                        super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                    else {
                        return self.error_type;
                    };
                    return self.types.symbolic_unsigned(width);
                }
            }
            (
                Type::SymbolicSigned { width: wa },
                Type::Primitive(Primitive::Int | Primitive::Signed),
            )
            | (
                Type::Primitive(Primitive::Int | Primitive::Signed),
                Type::SymbolicSigned { width: wa },
            ) => {
                let wb = self.types.intern_index(radix_types::IndexExpr::Literal(64));
                let Ok(width) = super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                else {
                    return self.error_type;
                };
                return self.types.symbolic_signed(width);
            }
            (Type::SymbolicUnsigned { width: wa }, Type::Primitive(Primitive::Unsigned))
            | (Type::Primitive(Primitive::Unsigned), Type::SymbolicUnsigned { width: wa }) => {
                let wb = self.types.intern_index(radix_types::IndexExpr::Literal(64));
                let Ok(width) = super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span)
                else {
                    return self.error_type;
                };
                return self.types.symbolic_unsigned(width);
            }
            (
                Type::SymbolicDecimal {
                    width: wa,
                    scale: sa,
                },
                Type::SymbolicDecimal {
                    width: wb,
                    scale: sb,
                },
            ) => {
                let (Ok(width), Ok(scale)) = (
                    super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span),
                    super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span),
                ) else {
                    return self.error_type;
                };
                return self.types.symbolic_decimal(width, scale);
            }
            (
                Type::SymbolicDecimal {
                    width: wa,
                    scale: sa,
                },
                Type::SizedNumeric(Primitive::Int, width),
            )
            | (
                Type::SizedNumeric(Primitive::Int, width),
                Type::SymbolicDecimal {
                    width: wa,
                    scale: sa,
                },
            ) => {
                if let Some(fmt) = width.decimal_format() {
                    let wb = self
                        .types
                        .intern_index(radix_types::IndexExpr::Literal(u64::from(fmt.bits())));
                    let sb = self
                        .types
                        .intern_index(radix_types::IndexExpr::Literal(u64::from(fmt.scale())));
                    let (Ok(width), Ok(scale)) = (
                        super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span),
                        super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span),
                    ) else {
                        return self.error_type;
                    };
                    return self.types.symbolic_decimal(width, scale);
                }
            }
            (
                Type::SymbolicDecimal {
                    width: wa,
                    scale: sa,
                },
                Type::Primitive(Primitive::Decimal),
            )
            | (
                Type::Primitive(Primitive::Decimal),
                Type::SymbolicDecimal {
                    width: wa,
                    scale: sa,
                },
            ) => {
                let wb = self.types.intern_index(radix_types::IndexExpr::Literal(64));
                let sb = self.types.intern_index(radix_types::IndexExpr::Literal(8));
                let (Ok(width), Ok(scale)) = (
                    super::tensor_index::unify_tensor_shape_indices(self, wa, wb, span),
                    super::tensor_index::unify_tensor_shape_indices(self, sa, sb, span),
                ) else {
                    return self.error_type;
                };
                return self.types.symbolic_decimal(width, scale);
            }
            (
                Type::BoundedArray {
                    element: ea,
                    capacity: ca,
                },
                Type::BoundedArray {
                    element: eb,
                    capacity: cb,
                },
            ) => {
                let element = self.unify_with_policy(ea, eb, span, issue, UnifyPolicy::Invariant);
                let Ok(capacity) =
                    super::tensor_index::unify_tensor_shape_indices(self, ca, cb, span)
                else {
                    return self.error_type;
                };
                return self.types.bounded_array(element, capacity);
            }
            (
                Type::Heap {
                    element: ea,
                    capacity: ca,
                    direction: da,
                },
                Type::Heap {
                    element: eb,
                    capacity: cb,
                    direction: db,
                },
            ) if da == db && ca.is_some() == cb.is_some() => {
                let element = self.unify_with_policy(ea, eb, span, issue, UnifyPolicy::Invariant);
                let capacity = match (ca, cb) {
                    (Some(ca), Some(cb)) => {
                        let Ok(cap) =
                            super::tensor_index::unify_tensor_shape_indices(self, ca, cb, span)
                        else {
                            return self.error_type;
                        };
                        Some(cap)
                    }
                    _ => None,
                };
                return self.types.heap(element, capacity, da);
            }
            (
                Type::BoundedQueue {
                    element: ea,
                    capacity: ca,
                },
                Type::BoundedQueue {
                    element: eb,
                    capacity: cb,
                },
            ) => {
                let element = self.unify_with_policy(ea, eb, span, issue, UnifyPolicy::Invariant);
                let Ok(capacity) =
                    super::tensor_index::unify_tensor_shape_indices(self, ca, cb, span)
                else {
                    return self.error_type;
                };
                return self.types.bounded_queue(element, capacity);
            }
            (
                Type::BoundedStack {
                    element: ea,
                    capacity: ca,
                },
                Type::BoundedStack {
                    element: eb,
                    capacity: cb,
                },
            ) => {
                let element = self.unify_with_policy(ea, eb, span, issue, UnifyPolicy::Invariant);
                let Ok(capacity) =
                    super::tensor_index::unify_tensor_shape_indices(self, ca, cb, span)
                else {
                    return self.error_type;
                };
                return self.types.bounded_stack(element, capacity);
            }
            (Type::Atomic(inner_a), Type::Atomic(inner_b)) => {
                let inner =
                    self.unify_with_policy(inner_a, inner_b, span, issue, UnifyPolicy::Invariant);
                return self.types.atomic(inner);
            }
            (Type::Complex(inner_a), Type::Complex(inner_b)) => {
                let inner =
                    self.unify_with_policy(inner_a, inner_b, span, issue, UnifyPolicy::Invariant);
                return self.types.complex(inner);
            }
            (Type::Range(inner_a, a_step), Type::Range(inner_b, b_step)) => {
                let inner = self.unify_with_policy(inner_a, inner_b, span, issue, policy);
                // Steps are part of the type identity (`TypeTable::is_assignable`),
                // so an assignment across steps is a type error, never a silent
                // conversion to step 1.
                if !self.types.index_equals(a_step, b_step) {
                    self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                    return self.error_type;
                }
                return self.types.intervallum_with_step(inner, b_step);
            }
            (Type::Func(sig_a), Type::Func(sig_b)) => {
                return self.unify_function_signatures(&sig_a, &sig_b, span, issue, policy);
            }
            _ => match policy {
                UnifyPolicy::Join => {
                    if self.types.is_assignable(left, right) {
                        return right;
                    }
                    if self.types.is_assignable(right, left) {
                        return left;
                    }
                }
                UnifyPolicy::Assign => {
                    // Assigning a non-nullable value into a nullable slot (`T ∪ none` or `Option<T>`)
                    // unifies against the nullable payload so generic/size holes inside the slot solve
                    // and record shape obligations just as for a direct `T` slot.
                    if self.types.nullable_inner(left).is_none()
                        && !matches!(
                            self.types.get(self.peel_nominal_aliases(left)),
                            Type::Primitive(Primitive::None) | Type::Union(_) | Type::Option(_)
                        )
                        && let Some(right_inner) = self.types.nullable_inner(right)
                    {
                        let inner = self.unify_with_policy(left, right_inner, span, issue, policy);
                        return if matches!(self.types.get(right), Type::Option(_)) {
                            self.types.option(inner)
                        } else {
                            let nihil = self.types.primitive(Primitive::None);
                            self.types.intern(Type::Union(vec![inner, nihil]))
                        };
                    }
                    if self.types.is_assignable(left, right) {
                        return right;
                    }
                }
                UnifyPolicy::Invariant => {
                    if self.types.equals(left, right) {
                        return right;
                    }
                }
            },
        }

        self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
        self.error_type
    }

    /// Unify two canonical intersection member lists by structural pairing.
    ///
    /// `TypeTable::intern` sorts members by `TypeId` ordinal, which follows
    /// arena allocation order, so list position says nothing about which
    /// source member a destination member corresponds to. Every destination
    /// member that is not an inference hole is first paired with the source
    /// member of the same `TypeId`. Only the members left over, which is where
    /// the call-site holes (`T ∩ Contract` → `Infer ∩ Contract`) bind, are
    /// paired in their remaining list order. Unequal counts or a rejected pair emit
    /// diagnostics and return the error type; prior successful binds remain. An empty
    /// pair of lists interns an empty intersection rather than failing here.
    fn unify_intersection_members(
        &mut self,
        from: Vec<TypeId>,
        to: Vec<TypeId>,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
        policy: UnifyPolicy,
    ) -> TypeId {
        if from.len() != to.len() {
            self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
            return self.error_type;
        }
        let mut from_pool = from;
        let mut open_to = Vec::with_capacity(to.len());
        let mut pairs = Vec::with_capacity(from_pool.len());
        for to_member in to {
            let resolved = self.resolve_inferred_type(to_member);
            if self.infer_var_of(resolved).is_none()
                && let Some(index) = from_pool
                    .iter()
                    .position(|member| self.resolve_inferred_type(*member) == resolved)
            {
                pairs.push((from_pool.remove(index), to_member));
                continue;
            }
            open_to.push(to_member);
        }
        pairs.extend(from_pool.into_iter().zip(open_to));

        let mut members = Vec::with_capacity(pairs.len());
        for (from_member, to_member) in pairs {
            let unified = self.unify_with_policy(from_member, to_member, span, issue, policy);
            if unified == self.error_type {
                return self.error_type;
            }
            members.push(unified);
        }
        self.types.intern(Type::Intersection(members))
    }

    /// Bind destination intersection holes from `source` and assign to nominal members.
    ///
    /// The caller has found at least one direct monomorphic hole among `members`. Each
    /// hole receives the whole source type; other members use ordinary assignment and
    /// conformance. Returns the interned intersection, or the error type after a failed
    /// member check. Binds performed before a later failure remain in place.
    fn unify_into_destination_intersection(
        &mut self,
        source: TypeId,
        members: Vec<TypeId>,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        let mut unified = Vec::with_capacity(members.len());
        for member in members {
            let resolved = self.resolve_inferred_type(member);
            if let Some(var) = self.infer_var_of(resolved) {
                unified.push(self.bind_infer_with_diagnostic(var, source, span, issue));
                continue;
            }
            let checked = self.unify_assign_issue(source, resolved, span, issue);
            if checked == self.error_type {
                return self.error_type;
            }
            unified.push(checked);
        }
        self.types.intern(Type::Intersection(unified))
    }

    /// Relate paired arguments of two same-base `Type::Applied` entries.
    ///
    /// The caller has checked base identity and equal lengths. Type arguments use the
    /// supplied policy (currently invariant); size arguments first use call/return
    /// boundary provenance, then ordinary index unification. A size mismatch can emit
    /// an index diagnostic while retaining the actual index as recovery.
    ///
    /// Returns `None` after a kind mismatch diagnostic using `issue`. `Some`, including
    /// an empty vector for an argument-free application, is not proof of no diagnostics:
    /// type children can be error-typed, and earlier constraints are not rolled back.
    fn unify_applied_args(
        &mut self,
        args_a: Vec<radix_types::AppliedArg>,
        args_b: Vec<radix_types::AppliedArg>,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
        policy: UnifyPolicy,
    ) -> Option<Vec<radix_types::AppliedArg>> {
        let mut args = Vec::with_capacity(args_a.len());
        for (arg_a, arg_b) in args_a.into_iter().zip(args_b) {
            match (arg_a, arg_b) {
                (radix_types::AppliedArg::Type(a), radix_types::AppliedArg::Type(b)) => {
                    args.push(radix_types::AppliedArg::Type(
                        self.unify_with_policy(a, b, span, issue, policy),
                    ));
                }
                (
                    radix_types::AppliedArg::Size(actual),
                    radix_types::AppliedArg::Size(expected),
                ) => {
                    args.push(radix_types::AppliedArg::Size(
                        self.unify_size_at_boundary(actual, expected, span)
                            .unwrap_or_else(|| {
                                super::tensor_index::unify_tensor_shape_indices(
                                    self, actual, expected, span,
                                )
                                .unwrap_or(actual)
                            }),
                    ));
                }
                (
                    radix_types::AppliedArg::Policy(actual),
                    radix_types::AppliedArg::Policy(expected),
                ) => {
                    let unified = self.unify_applied_policy(actual, expected, span, issue)?;
                    args.push(radix_types::AppliedArg::Policy(unified));
                }
                _ => {
                    self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                    return None;
                }
            }
        }
        Some(args)
    }

    /// Allocate a fresh policy inference hole from the shared type-table counter.
    pub(super) fn fresh_policy_hole(&self) -> radix_types::GenericPolicyArg {
        radix_types::GenericPolicyArg::Infer(self.types.fresh_policy_var())
    }

    /// Resolve a policy argument through the active policy inference table.
    ///
    /// Solved holes return their concrete or forwarded witness; unsolved holes
    /// and already-concrete/forwarded policies return unchanged.
    pub(super) fn resolve_policy(
        &self,
        policy: radix_types::GenericPolicyArg,
    ) -> radix_types::GenericPolicyArg {
        match policy {
            radix_types::GenericPolicyArg::Infer(var) => {
                self.policy_infer.witness(var).unwrap_or(policy)
            }
            other => other,
        }
    }

    /// Format a policy witness for structured diagnostic arguments.
    fn format_policy_arg_for_diagnostic(&self, policy: radix_types::GenericPolicyArg) -> String {
        match policy {
            radix_types::GenericPolicyArg::Policy(sym)
            | radix_types::GenericPolicyArg::Param(sym) => self.interner.map_or_else(
                || "policy".to_owned(),
                |interner| interner.resolve(sym).to_owned(),
            ),
            radix_types::GenericPolicyArg::Infer(_) => "_".to_owned(),
        }
    }

    /// Unify two `AppliedArg::Policy` slots.
    ///
    /// Two mismatched non-hole witnesses remain an ordinary type mismatch with
    /// the caller's `issue`. When either side is a `via _` inference hole, the
    /// pair unifies through `policy_infer`, mapping any conflicting witnesses
    /// to `SEM008:policy_hole_conflict`.
    fn unify_applied_policy(
        &mut self,
        actual: radix_types::GenericPolicyArg,
        expected: radix_types::GenericPolicyArg,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> Option<radix_types::GenericPolicyArg> {
        let term_a = radix_types::policy_inference::PolicyTerm::from_arg(actual);
        let term_b = radix_types::policy_inference::PolicyTerm::from_arg(expected);
        let involves_hole = matches!(
            (term_a, term_b),
            (radix_types::policy_inference::PolicyTerm::Infer(_), _)
                | (_, radix_types::policy_inference::PolicyTerm::Infer(_))
        );
        if !involves_hole {
            if actual == expected {
                return Some(actual);
            }
            self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
            return None;
        }
        match self.policy_infer.unify(term_a, term_b) {
            Ok(()) => Some(self.resolve_policy(expected)),
            Err(conflict) => {
                let existing = self.format_policy_arg_for_diagnostic(conflict.existing);
                let incoming = self.format_policy_arg_for_diagnostic(conflict.incoming);
                let error = SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::PolicyHoleConflict,
                    SemanticErrorKind::LoweringError,
                    span,
                )
                .with_arg("existing", existing)
                .with_arg("incoming", incoming);
                self.errors.push(error);
                None
            }
        }
    }

    /// Relate nominal size terms at an active call or function-return boundary.
    ///
    /// `None` means neither boundary is active; the caller must use ordinary index
    /// equality. Otherwise resolves the actual term, substitutes runtime parameters in
    /// the expected term, and tries index unification. Equal static dimensions become
    /// a literal; unequal static dimensions emit an incompatible-index diagnostic and
    /// recover with `Some(actual)`. Non-static residual relations are recorded as shape
    /// obligations with the actual term's provenance, not a fabricated tensor-axis read.
    fn unify_size_at_boundary(
        &mut self,
        actual: crate::IndexId,
        expected: crate::IndexId,
        span: radix_lexer::Span,
    ) -> Option<crate::IndexId> {
        let boundary = match self.shape_site.active_boundary() {
            ShapeBoundaryKind::Argument(_) => ShapeRelationBoundary::Call,
            ShapeBoundaryKind::ReturnExpr(_) => ShapeRelationBoundary::FunctionReturn,
            ShapeBoundaryKind::None => return None,
        };
        let actual = self.resolve_index(actual);
        let expected = self.runtime_substitute_shape_params(expected);
        let mut unifier = self.index_infer.unifier(self.types);
        if let Ok(result) = unifier.unify(actual, expected) {
            return Some(result);
        }
        if self.index_contains_length_range(actual) || self.index_contains_length_range(expected) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
                span,
            );
            return Some(actual);
        }
        let actual_static = radix_types::evaluate_index_dimension(actual, self.types)
            .ok()
            .flatten();
        let expected_static = radix_types::evaluate_index_dimension(expected, self.types)
            .ok()
            .flatten();
        if let (Some(left), Some(right)) = (actual_static, expected_static) {
            if left != right {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
                    span,
                );
                return Some(actual);
            }
            return Some(self.types.intern_index(IndexExpr::Literal(left)));
        }
        self.record_shape_relation(actual, expected, span, boundary);
        Some(actual)
    }

    fn index_contains_length_range(&self, index: crate::IndexId) -> bool {
        match self.types.get_index(index) {
            IndexExpr::LengthRange { .. } => true,
            IndexExpr::Tuple(dimensions) => dimensions
                .iter()
                .any(|dimension| self.index_contains_length_range(*dimension)),
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                self.index_contains_length_range(*base)
            }
            IndexExpr::Divide { numerator, .. } => self.index_contains_length_range(*numerator),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                self.index_contains_length_range(*lhs) || self.index_contains_length_range(*rhs)
            }
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => false,
        }
    }

    /// Whether a resolved index tree reads a call argument's first list element.
    ///
    /// WHY: such a term cannot serve as an unconditional run-time equation at a
    /// call boundary, because an empty list has no first element to read;
    /// `record_shape_relation` drops those rows instead of lowering a trapping
    /// read. Traversal mirrors `index_contains_length_range` (affine, division,
    /// and tuple children) and does not chase inference substitutions, so
    /// callers must pass canonicalized terms.
    pub(super) fn index_reads_call_argument_element(&self, index: crate::IndexId) -> bool {
        match self.types.get_index(index) {
            IndexExpr::Runtime(RuntimeExtentId::CallArgumentElementAxis { .. }) => true,
            IndexExpr::Tuple(dimensions) => dimensions
                .iter()
                .any(|dimension| self.index_reads_call_argument_element(*dimension)),
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                self.index_reads_call_argument_element(*base)
            }
            IndexExpr::Divide { numerator, .. } => {
                self.index_reads_call_argument_element(*numerator)
            }
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                self.index_reads_call_argument_element(*lhs)
                    || self.index_reads_call_argument_element(*rhs)
            }
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => false,
        }
    }

    /// Rebuild a function type with invariant parameter, return, and alternate-exit types.
    ///
    /// Arity, async/generator posture, parameter mode, optionality, and `sponte` must
    /// match. Alternate exits must either both exist or both be absent. Mismatches emit
    /// the caller's issue (arity mismatches use `ArityMismatch`); some result failures
    /// remain error children of the rebuilt function. Generic descriptors are copied
    /// from `sig_a`, not unified here. This is not a function-subtyping variance rule.
    fn unify_function_signatures(
        &mut self,
        sig_a: &FuncSig,
        sig_b: &FuncSig,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
        policy: UnifyPolicy,
    ) -> TypeId {
        if sig_a.params.len() != sig_b.params.len() {
            self.error_id(SemanticErrorKind::ArityMismatch, issue, span);
            return self.error_type;
        }
        if sig_a.is_async != sig_b.is_async || sig_a.is_generator != sig_b.is_generator {
            self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
            return self.error_type;
        }
        let (is_capturing, is_pure, is_readonly, is_static) = match policy {
            UnifyPolicy::Assign => {
                if (sig_a.is_capturing && !sig_b.is_capturing)
                    || (!sig_a.is_pure && sig_b.is_pure)
                    || (!sig_a.is_readonly && sig_b.is_readonly)
                    || (!sig_a.is_static && sig_b.is_static)
                {
                    self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                    return self.error_type;
                }
                (
                    sig_b.is_capturing,
                    sig_b.is_pure,
                    sig_b.is_readonly,
                    sig_b.is_static,
                )
            }
            UnifyPolicy::Invariant => {
                if sig_a.is_capturing != sig_b.is_capturing
                    || sig_a.is_pure != sig_b.is_pure
                    || sig_a.is_readonly != sig_b.is_readonly
                    || sig_a.is_static != sig_b.is_static
                {
                    self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                    return self.error_type;
                }
                (
                    sig_b.is_capturing,
                    sig_b.is_pure,
                    sig_b.is_readonly,
                    sig_b.is_static,
                )
            }
            UnifyPolicy::Join => (
                sig_a.is_capturing || sig_b.is_capturing,
                sig_a.is_pure && sig_b.is_pure,
                sig_a.is_readonly && sig_b.is_readonly,
                sig_a.is_static && sig_b.is_static,
            ),
        };
        let mut params = Vec::with_capacity(sig_a.params.len());
        for (param_a, param_b) in sig_a.params.iter().zip(sig_b.params.iter()) {
            if param_a.mode != param_b.mode
                || param_a.optional != param_b.optional
                || param_a.sponte != param_b.sponte
            {
                self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                return self.error_type;
            }
            // Function types are invariant:
            // a parameter or result of another type is another function type.
            let param_ty =
                self.unify_with_policy(param_b.ty, param_a.ty, span, issue, UnifyPolicy::Invariant);
            if self.resolve_inferred_type(param_ty) == self.error_type {
                return self.error_type;
            }
            params.push(ParamType {
                ty: param_ty,
                mode: param_a.mode,
                optional: param_a.optional,
                sponte: param_a.sponte,
            });
        }
        let ret = self.unify_with_policy(sig_a.ret, sig_b.ret, span, issue, UnifyPolicy::Invariant);
        let err = match (sig_a.err, sig_b.err) {
            (Some(a_err), Some(b_err)) => {
                Some(self.unify_with_policy(a_err, b_err, span, issue, UnifyPolicy::Invariant))
            }
            (None, None) => None,
            _ => {
                self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
                return self.error_type;
            }
        };
        self.types.function(FuncSig {
            type_params: sig_a.type_params.clone(),
            params,
            ret,
            err,
            is_async: sig_a.is_async,
            is_generator: sig_a.is_generator,
            is_capturing,
            is_pure,
            is_readonly,
            is_static,
        })
    }

    /// Test whether the supplied arena entry is directly a monomorphic inference hole.
    ///
    /// This does not resolve aliases or substitutions: callers wanting the current
    /// representative must call `resolve_inferred_type` first. Union and marker holes
    /// return `false`, so they cannot enter a monomorphic-only path accidentally.
    ///
    /// # Panics
    ///
    /// Panics if `ty` is outside this checker's type arena.
    pub fn is_infer(&self, ty: TypeId) -> bool {
        self.infer_var_of(ty).is_some()
    }

    /// Extract a monomorphic variable from a direct `Type::Infer` arena entry.
    ///
    /// `None` means a different outer type, not necessarily a fully solved type. No
    /// aliases/substitutions are followed; the token is meaningful only in this run.
    ///
    /// # Panics
    ///
    /// Panics if `ty` is outside this checker's type arena.
    pub fn infer_var_of(&self, ty: TypeId) -> Option<InferVar> {
        match self.types.get(ty) {
            Type::Infer(var) => Some(*var),
            _ => None,
        }
    }

    /// Extract a union accumulator token from a direct `Type::InferUnion` arena entry.
    ///
    /// Does not resolve aliases/substitutions. `None` includes monomorphic and marker
    /// holes as well as concrete types. The returned token indexes `union_members`, not
    /// the monomorphic substitution map, and is local to this analysis.
    ///
    /// # Panics
    ///
    /// Panics if `ty` is outside this checker's type arena.
    pub fn infer_union_var_of(&self, ty: TypeId) -> Option<InferVar> {
        match self.types.get(ty) {
            Type::InferUnion(var) => Some(*var),
            _ => None,
        }
    }

    /// Follow outer aliases and checker-local substitutions to their current representative.
    ///
    /// The input and result belong to this checker's arena. Bound monomorphic and marker
    /// holes are chased and path-compressed through interior mutability even under
    /// `&self`; alias entries themselves are never rewritten. Unbound holes are returned
    /// unchanged. Structural children and applied alias bodies are not normalized here.
    ///
    /// Union holes stay open: their separately accumulated members are solved only by
    /// finalization. Callers must not mistake this outer resolution for canonicalization
    /// of a fully checked type. The loop assumes acyclic alias/substitution chains;
    /// it has no independent cycle diagnostic or iteration limit.
    ///
    /// # Panics
    ///
    /// Panics if the input or a followed alias/substitution references a type ID
    /// outside this arena. Existing `RefCell` borrows must permit substitution reads
    /// and, when a bound-hole path is compressed, a mutable borrow of the map.
    pub fn resolve_inferred_type(&self, ty: TypeId) -> TypeId {
        let mut current = ty;
        let mut path: Vec<InferVar> = Vec::new();
        loop {
            if let Some(infer) = self.infer_var_of(current)
                && let Some(subst) = self.infer.substitutions.borrow().get(&infer).copied()
            {
                path.push(infer);
                current = subst;
                continue;
            }
            match self.types.get(current) {
                Type::Alias(_, resolved) => current = *resolved,
                Type::MarkerHole { var, .. } => {
                    if let Some(subst) = self.infer.substitutions.borrow().get(var).copied() {
                        path.push(*var);
                        current = subst;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        let representative = current;
        if !path.is_empty() {
            let mut subs = self.infer.substitutions.borrow_mut();
            for var in path {
                if subs.get(&var).copied() != Some(representative) {
                    subs.insert(var, representative);
                }
            }
        }
        representative
    }

    /// Expand a generic alias application so unification sees its substituted body.
    ///
    /// Local aliases use declaration parameter names in `alias_type_params` to
    /// substitute type and size arguments. A register-carrier base takes the imported
    /// alias route through `rebuild_carrier_with_size_args` instead; that route replaces
    /// shape slots using the applied size arguments, not nominal type arguments.
    ///
    /// Unsupported bases, missing alias metadata, or unmatched arity leave the original
    /// ID unchanged without diagnostics. Nominal struct/enum/interface applications
    /// remain invariant and are not expanded. Successful expansion can intern types and
    /// substitute generic parameters; chained alias applications are normalized
    /// recursively rather than left wrapped around the resulting carrier.
    pub(super) fn normalize_applied_alias(&mut self, ty: TypeId) -> TypeId {
        let Type::Applied(base, args) = self.types.get(ty).clone() else {
            return ty;
        };
        let base_resolved = self.resolve_inferred_type(base);
        // A local tensor alias with size parameters retains its declaration
        // metadata; substituting those parameters preserves fixed dimensions.
        // The wrapper-free imported route still reconstructs the whole shape.
        let local_tensor_sizes = matches!(self.types.get(base), Type::Alias(def, _) if self.nominals.alias_type_params.get(def).is_some_and(|params| params.len() == args.len()))
            && matches!(self.types.get(base_resolved), Type::Tensor(_, _))
            && args
                .iter()
                .all(|arg| matches!(arg, radix_types::AppliedArg::Size(_)));
        if !local_tensor_sizes
            && matches!(
                self.types.get(base_resolved),
                Type::Vector(_, _) | Type::Matrix(_, _) | Type::Tensor(_, _) | Type::Sparse(_, _)
            )
        {
            return self
                .rebuild_carrier_with_size_args(base_resolved, &args)
                .unwrap_or(ty);
        }
        let Type::Alias(def, body) = self.types.get(base).clone() else {
            return ty;
        };
        let Some(param_names) = self.nominals.alias_type_params.get(&def).cloned() else {
            return self
                .resolver
                .generic_param_descriptors(def)
                .and_then(|descriptors| {
                    crate::heap_type::apply_alias(self.types, body, descriptors, &args)
                })
                .unwrap_or(ty);
        };
        if param_names.len() != args.len() {
            return ty;
        }
        let mut vars = FxHashMap::default();
        let mut shape_vars = FxHashMap::default();
        for (param, arg) in param_names.iter().zip(args.iter()) {
            match arg {
                radix_types::AppliedArg::Type(id) => {
                    vars.insert(*param, *id);
                }
                radix_types::AppliedArg::Size(id) => {
                    shape_vars.insert(*param, *id);
                }
                radix_types::AppliedArg::Policy(_) => {}
            }
        }
        let substituted = self.substitute_type_params(
            body,
            &mut vars,
            (!shape_vars.is_empty()).then_some(&mut shape_vars),
        );
        let substituted = self.resolve_inferred_type(substituted);
        // Peel chained alias applications (`type Y<T> = X<T>`).
        match self.types.get(substituted).clone() {
            Type::Applied(base, _) => {
                match self.types.get(self.resolve_inferred_type(base)).clone() {
                    Type::Alias(_, _) => self.normalize_applied_alias(substituted),
                    _ => substituted,
                }
            }
            _ => substituted,
        }
    }

    /// Expose a transparent alias's carrier for value-level dispatch.
    ///
    /// Resolves outer arena-local aliases/substitutions, then expands supported applied
    /// aliases for operators, intrinsic receivers, conversions, and assignment. Ordinary
    /// nominal applications and unsupported alias applications remain unchanged; access
    /// and optional wrappers are not stripped. May intern substituted carrier types, but
    /// does not diagnose an unexpandable application or rewrite any HIR node.
    pub(crate) fn value_carrier_type(&mut self, ty: TypeId) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        self.normalize_applied_alias(resolved)
    }

    /// Fill an imported/signature alias carrier's shape slots from applied size arguments.
    ///
    /// The caller treats the base shape as placeholders and the supplied arguments as
    /// authoritative; this helper checks only carrier kind, argument kind, and arity.
    /// A vector takes one size arg, a matrix two, a sparse carrier one, and a tensor any
    /// nonempty list. The existing shape is replaced, not compared for equal rank.
    /// Returns `None` for other bases, type arguments, or unaccepted arities without a
    /// diagnostic. Successful results preserve the element type and intern a new carrier
    /// (and a tuple index for non-vector shapes) in this checker's arena.
    fn rebuild_carrier_with_size_args(
        &mut self,
        base: TypeId,
        args: &[radix_types::AppliedArg],
    ) -> Option<TypeId> {
        let size_args: Vec<crate::IndexId> = args
            .iter()
            .map(|arg| match arg {
                radix_types::AppliedArg::Size(index) => Some(*index),
                radix_types::AppliedArg::Type(_) | radix_types::AppliedArg::Policy(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        match self.types.get(base).clone() {
            Type::Vector(element, _) if size_args.len() == 1 => {
                Some(self.types.vector_with_width(element, size_args[0]))
            }
            Type::Sparse(element, _) if size_args.len() == 1 => {
                let shape = self
                    .types
                    .intern_index(radix_types::IndexExpr::Tuple(size_args));
                Some(self.types.sparsa_with_shape(element, shape))
            }
            Type::Matrix(element, _) if size_args.len() == 2 => {
                let shape = self
                    .types
                    .intern_index(radix_types::IndexExpr::Tuple(size_args));
                Some(self.types.matrix_with_shape(element, shape))
            }
            Type::Tensor(element, _) if !size_args.is_empty() => {
                let shape = self
                    .types
                    .intern_index(radix_types::IndexExpr::Tuple(size_args));
                Some(self.types.tensor_with_shape(element, shape))
            }
            _ => None,
        }
    }

    /// Allocate an unbound monomorphic hole and record it as checker-synthesized.
    ///
    /// Interns `Type::Infer` in this arena and records `infer_ids`, which also lets
    /// finalization distinguish internal holes from authored annotation holes. HIR may
    /// use the ID immediately, but later constraints must bind it or finalization can
    /// diagnose a missing annotation. The caller must keep `next_infer` collision-free
    /// and below exhaustion; the counter uses ordinary `u32` increment, not a checked
    /// allocation/error protocol. No substitution is installed by allocation alone.
    ///
    /// # Panics
    ///
    /// Debug builds panic if incrementing `next_infer` overflows. Exhaustion must be
    /// prevented even without overflow checks, since wrapping would reuse a token.
    pub fn fresh_infer(&mut self) -> TypeId {
        let var = self.infer.allocate_var();
        let id = self.types.intern(Type::Infer(var));
        self.infer.infer_ids.insert(var, id);
        id
    }

    /// Intern the arena-local type for an existing union accumulator token.
    ///
    /// Value-based interning reuses the same entry as lowering when `var` names an
    /// authored hole. This does not allocate a token, add members, or solve the hole;
    /// the caller must supply a token from this analysis.
    pub(crate) fn union_hole_type_id(&mut self, var: InferVar) -> TypeId {
        self.types.intern(Type::InferUnion(var))
    }

    /// Reserve an unbound union-hole token for synthesized constraints such as `capta`.
    ///
    /// Uses the same `next_infer` counter as `fresh_infer`, but does not intern a type
    /// or record `infer_ids` or members. Call `union_hole_type_id` to obtain its type.
    /// The caller must maintain the counter's collision-free allocation range and avoid
    /// `u32` exhaustion; no checked overflow diagnostic is provided here.
    ///
    /// # Panics
    ///
    /// Debug builds panic if incrementing `next_infer` overflows.
    pub(crate) fn fresh_union_hole(&mut self) -> InferVar {
        self.infer.allocate_var()
    }

    /// Mark alternate-exit flow toward the active trap and return its union-hole type.
    ///
    /// The caller supplies the active trap token and restores `trap_error_flow` when
    /// leaving that context. This sets the flag even before members are accumulated;
    /// subsequent ordinary unification contributes the actual payload type.
    pub(crate) fn trap_sink_type(&mut self, var: InferVar) -> TypeId {
        self.body.mark_trap_flow(var);
        self.union_hole_type_id(var)
    }

    /// Accumulate one member type into a union hole, deduplicated via
    /// structural `TypeTable::equals` so repeated flows do not inflate the set.
    fn accumulate_union_member(&mut self, var: InferVar, ty: TypeId) {
        let duplicate = {
            let members = self.infer.union_members.borrow();
            members.get(&var).is_some_and(|entry| {
                entry
                    .iter()
                    .any(|existing| self.types.equals(*existing, ty))
            })
        };
        self.infer.accumulate_member(var, ty, duplicate);
    }

    /// Occurs-guarded member push: accumulating a type that contains the hole
    /// itself would form a recursive semantic type when finalize builds the
    /// `Union`, so the flow is rejected with a type mismatch instead.
    ///
    /// Returns `true` when the member was accepted (including an existing duplicate).
    /// An error-type member returns `false` without another diagnostic; a detected
    /// cycle returns `false` after emitting `issue` at `span`.
    fn push_union_member_guarded(
        &mut self,
        var: InferVar,
        member: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> bool {
        if member == self.error_type {
            return false;
        }
        if self.occurs_in(var, member) {
            self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
            return false;
        }
        self.accumulate_union_member(var, member);
        true
    }

    /// Contribute a pattern member to an open expected type rather than assign a value.
    ///
    /// A monomorphic expected hole is first bound to a fresh union hole; an existing
    /// union hole receives the member directly. Returns `true` when the constraint path
    /// handled the expected type, including diagnostic recovery, not just on success.
    /// Returns `false` for a concrete expectation so the caller can check membership.
    /// Mutates substitutions/member sets and can append `issue` at `span`; previous
    /// constraints are retained if a later contribution fails.
    pub(crate) fn constrain_type_pattern(
        &mut self,
        expected: TypeId,
        member: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> bool {
        let expected = self.resolve_inferred_type(expected);
        let union_var = if let Some(var) = self.infer_union_var_of(expected) {
            var
        } else if let Some(source_var) = self.infer_var_of(expected) {
            let union_var = self.fresh_union_hole();
            let union_hole = self.union_hole_type_id(union_var);
            let before = self.errors.len();
            self.bind_infer_with_diagnostic(source_var, union_hole, span, issue);
            if self.errors.len() != before {
                return true;
            }
            union_var
        } else {
            return false;
        };

        self.accumulate_into_union_hole(union_var, member, span, issue);
        true
    }

    /// Add the resolved incoming type to `var` and return its still-open hole type.
    ///
    /// The caller supplies a union token from this run. A concrete type contributes one
    /// member, an explicit union contributes its members, and another union hole copies
    /// its current member snapshot (no persistent link is installed). An unresolved
    /// monomorphic hole is retained as a pending member for finalization to resolve.
    /// Repeated members are deduplicated by structural equality.
    ///
    /// An incoming error type returns the checker error type without a new diagnostic.
    /// A detected occurs cycle reports `issue` at `span` and also returns the error type;
    /// previous contributions are not rolled back. Copying an empty source hole succeeds
    /// without adding members and does not close either hole. Finalization decides the
    /// meaning of an empty or single-member accumulated set: no surviving members
    /// leave the hole unresolved; one surviving canonical member collapses to that
    /// member, and multiple survivors form a union. That decision is not made here.
    pub(crate) fn accumulate_into_union_hole(
        &mut self,
        var: InferVar,
        incoming: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> TypeId {
        let incoming = self.resolve_inferred_type(incoming);
        if incoming == self.error_type {
            return self.error_type;
        }
        if let Some(other_var) = self.infer_union_var_of(incoming) {
            if other_var == var {
                // Same hole — `unify_with_policy` already short-circuits `left == right`.
                return self.union_hole_type_id(var);
            }
            // Union-with-union: copy the other hole's accumulated members in.
            let borrowed = self.infer.union_members.borrow();
            let other_members: Vec<TypeId> = borrowed.get(&other_var).cloned().unwrap_or_default();
            drop(borrowed);
            for member in other_members {
                if !self.push_union_member_guarded(var, member, span, issue) {
                    return self.error_type;
                }
            }
            return self.union_hole_type_id(var);
        }
        match self.types.get(incoming).clone() {
            Type::Union(members) => {
                for member in members {
                    if !self.push_union_member_guarded(var, member, span, issue) {
                        return self.error_type;
                    }
                }
            }
            Type::Infer(mono_var) => {
                // Cross-shape `_` → `∪`: contribute the monomorphic resolution
                // when known; otherwise keep the pending hole as a member.
                let subst = self.infer.substitutions.borrow().get(&mono_var).copied();
                match subst {
                    Some(ty) => {
                        if !self.push_union_member_guarded(var, ty, span, issue) {
                            return self.error_type;
                        }
                    }
                    None => {
                        if !self.push_union_member_guarded(var, incoming, span, issue) {
                            return self.error_type;
                        }
                    }
                }
            }
            _ => {
                if !self.push_union_member_guarded(var, incoming, span, issue) {
                    return self.error_type;
                }
            }
        }
        self.union_hole_type_id(var)
    }
}
