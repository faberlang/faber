//! Control-expression typing and checker-local flow facts over resolved HIR.
//!
//! This module owns local error sinks for handled blocks, `cape`, `capta`, and
//! call defaults; result-type joins for `si` and `discerne`; and the lifetime of
//! binding, field, and integer-interval refinements across branches, assertions,
//! stores, and loops. `expr.rs` dispatches to these routines and records their
//! returned types on expression nodes. `stmt.rs` owns ordinary block traversal,
//! `pattern.rs` owns pattern compatibility and bindings, and `ops.rs` owns stores.
//! Interval algebra is in `flow_range.rs`; its sibling producer and consumer
//! modules derive bounds and use them for access proofs.
//!
//! Entry requires lowered HIR and declaration metadata from the same analysis as
//! the checker. `DefId`s identify resolved definitions, `TypeId`s belong to its
//! shared type arena, and field `Symbol`s belong to its interner. Expression types
//! may be absent or still contain inference holes. An optional expected type is
//! an inference hint, not an assertion that checking has already succeeded.
//!
//! Checking annotates nested HIR, interns types, adds inference constraints and
//! diagnostics, and updates checker-local scopes and flow tables. Catch bindings
//! and match-pattern bindings are immutable locals whose scopes are removed on
//! normal return. Error sinks are nested: the previous sink is restored before a
//! catch or default is checked, so failure there belongs to the outer context.
//! Normal result types and alternate-exit types are inferred separately.
//!
//! Type refinements use both the lexical scopes and `binding_shadow`; restoring
//! only one would let a later scope pop resurrect a stale type. Branch snapshots
//! capture binding types, assignment markers, and interval state, but not field
//! facts. Selected binding facts can persist through a normal-edge join; field
//! facts are branch-local, except the immutable-field facts a diverging guard
//! arms for its fallthrough, which persist until a call or store into the root
//! ends them. Assertion frames retain only binding types.
//! Interval restoration and mutation-version handling are separate from lexical
//! scope cleanup. The helpers below specify which parts each boundary restores;
//! these are syntax-directed rules, not a general control-flow fixed-point pass.
//!
//! Source failures append structured diagnostics and continue with recovery
//! types; some routines keep a normal result type even after reporting errors.
//! A returned type alone is therefore not proof of successful analysis. Missing
//! built-in `trapped` registration trips a debug assertion and otherwise returns
//! the error type. Coherent arena IDs and balanced caller-owned scopes/frames
//! are assumed; underlying table access and range-version overflow can panic on
//! violated internal invariants. There is no file I/O or process execution here.
//!
//! `finalize.rs` resolves remaining inference state back into HIR. Subsequent
//! semantic analyses and the driver establish admission for HIR consumers or
//! HIR-to-MIR lowering; this module does not itself authorize code generation.

use super::flow_range::{Endpoint, FactValue, IntRange, RangeSnapshot};
use super::state::{
    BindingJoinOutcome, JoinEdgeFact, join_binding_fact, join_single_edge_bindings,
};
use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use crate::passes::normal_exit::{ExitAnalysis, Exits};
use crate::tensor_type_directed::CountTerm;
use radix_hir::HirCallArg;
use radix_hir::HirStoreKind;
use radix_hir::HirUnOp;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};

/// A snapshot of the visible binding state at one control-flow edge.
///
/// The edge state type itself is the pure [`FlowEdgeState`] machine in
/// `state.rs`; the checker fills it from the scope stack and range engine and
/// the join decision runs through [`join_binding_fact`]. Assignment markers
/// are kept separately so a branch that writes a binding cannot accidentally
/// rejoin with a stale fact from another edge. All identities are local to
/// the checker; field facts and lexical ownership are deliberately outside
/// the edge state.
/// One leaf condition's `(then_fact, else_fact)` pair.
///
/// Null probes, nominal member tests, and integer guards produce optional
/// `(FactKey, FactValue)` entries. `None` means no fact is available for that
/// edge, not that the edge is unreachable. A value can carry a narrowed type,
/// an integer interval, or both; consumers explicitly choose which to apply.
pub(super) type LeafRefinement = (Option<(FactKey, FactValue)>, Option<(FactKey, FactValue)>);

/// Facts available on one condition edge, in composition order.
///
/// This is not a map: repeated keys are allowed and consumers apply entries
/// in order. An empty vector adds no knowledge and does not mark a dead edge.
type Facts = Vec<(FactKey, FactValue)>;

/// A flow fact's subject in this checker's definition and symbol namespaces.
///
/// Field-type facts apply inside their proving branch and across short-circuit
/// RHS edges; immutable-field facts armed by a diverging guard or break-free
/// `while` exit persist until a call or store into the root ends them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum FactKey {
    /// The fact refines the binding's whole value.
    Binding(DefId),
    /// The fact refines one field path of `base`'s value (`base.path…`);
    /// `base` itself keeps its visible type.
    ///
    /// `base` is the root binding's resolved definition. `path` holds field
    /// symbols in root-to-leaf order; producers use `Binding` for an empty
    /// path. This key stores names, not resolved field-definition IDs.
    Field { base: DefId, path: Vec<Symbol> },
    /// The live lengths of two collection bindings are equal.
    EqualLengths { left: DefId, right: DefId },
    /// A named collection's live length is at least another's (`source.length() ≽ floor.length()`).
    LengthAtLeast { source: DefId, floor: DefId },
    /// A named collection's live length is at least `min_len` (`min_len > 0`).
    MinLength { source: DefId, min_len: i128 },
    /// Two normalized element-count products of immutable size parameters are
    /// equal. Unlike `EqualLengths`, no store can invalidate these terms, so
    /// the fact survives effects and unwinds only with its introducing scope
    /// or assertion frame.
    EqualCounts { left: CountTerm, right: CountTerm },
}

/// `(then_facts, else_facts)` for a whole condition, including the compound
/// `and` / `or` / `not` shapes composed from leaf conditions.
type ConditionRefinement = (Facts, Facts);

impl TypeChecker<'_> {
    /// Open the collecting error slot of a lexical catch (`fac … cape`).
    ///
    /// The slot is a union hole: every throw, failable call and checked route
    /// in the protected body accumulates its error type into it, exactly as a
    /// `capta` boundary does. The hole is registered as an error slot so
    /// finalization never reports a monomorphic solve: a single distinct member
    /// is the healthy single-error case, and the empty case is `ignotum`.
    pub fn fresh_catch_slot(&mut self) -> TypeId {
        let var = self.fresh_union_hole();
        self.infer.trap_error_holes.insert(var);
        self.union_hole_type_id(var)
    }

    /// Solve a closed catch slot into the handler's binding type.
    ///
    /// Reuses the `capta` solver: members are resolved, structural unions are
    /// flattened and deduplicated by semantic type equality, and error sentinels
    /// are dropped. One distinct member binds directly and several intern the
    /// canonical union. An empty slot keeps the `cape` binding `ignotum`.
    pub fn solve_catch_slot(&mut self, slot: TypeId) -> TypeId {
        let unknown = self.types.primitive(Primitive::Unknown);
        let Some(var) = self.infer_union_var_of(slot) else {
            return unknown;
        };
        if !self.infer.union_members.borrow().contains_key(&var) {
            return unknown;
        }
        // Only error-recovery sentinels flowed: the solver leaves the hole
        // open, which for a catch binding is the empty `ignotum` case.
        let solved = self.solve_trap_error_slot(var);
        if self.infer_union_var_of(solved).is_some() {
            return unknown;
        }
        solved
    }

    /// Check a catch clause using its enclosing handled body's error type.
    ///
    /// Writes `catch.binding_ty = Some(resolved_error_type)`, then introduces
    /// the caught value as an immutable local visible only in the catch body.
    /// The caller passes the solved slot: a single distinct error type binds
    /// directly, several distinct types bind the canonical union, and an empty
    /// protected body leaves the binding `ignotum`. The catch body's normal type is ignored
    /// and it receives no expected-type hint.
    ///
    /// The caller must restore the outer error sink before calling: a throw
    /// or failable call in the catch is not handled by the catch itself. Body
    /// diagnostics accumulate without rolling back the recorded binding type.
    pub fn check_cape(&mut self, catch: &mut HirCatch, err_ty: TypeId) {
        let err_ty = match self.resolve_inferred_type(err_ty) {
            resolved if self.is_infer(resolved) => self.types.primitive(Primitive::Unknown),
            resolved => resolved,
        };
        catch.binding_ty = Some(err_ty);

        self.push_scope();
        self.insert_binding(catch.binding_def_id, err_ty);
        self.check_block(&mut catch.body, None);
        self.pop_scope();
    }

    /// Check a block with an attached catch and return the body's normal type.
    ///
    /// A fresh `ErrorSink::Local` receives alternate-exit constraints from
    /// throws, failable calls, and other error-producing forms in the body.
    /// `expected == None` leaves the body's tail unhinted; `Some` guides that
    /// tail only, not the caught error or catch result. The previous sink is
    /// restored before `check_cape` checks the catch.
    ///
    /// The catch does not participate in the expression's result-type join.
    /// Diagnostics from either body remain on the checker, so returning a
    /// non-error body type does not imply that the whole construct is valid.
    pub fn check_handled_block(
        &mut self,
        body: &mut HirBlock,
        catch: &mut HirCatch,
        expected: Option<TypeId>,
    ) -> TypeId {
        let slot = self.fresh_catch_slot();
        let body_ty = self.with_error_sink(Some(ErrorSink::Local(slot)), |tc| {
            tc.check_block(body, expected)
        });

        let err_ty = self.solve_catch_slot(slot);
        self.check_cape(catch, err_ty);
        let exits = self.exit_analysis();
        if self.is_bottom(body_ty)
            && exits.block(body).has(Exits::ERROR)
            && exits.block(&catch.body).has(Exits::NORMAL)
        {
            self.vacuum_type()
        } else {
            body_ty
        }
    }

    /// Check `capta { ... }` and construct its tagged `trapped<R, T>` type.
    ///
    /// The body is checked without an expected result type. Its normal type
    /// becomes `R`; error-producing forms targeting this boundary accumulate
    /// their types in a fresh union hole for `T`. Nested handlers intercept
    /// their own errors rather than adding them to this hole. Both the outer
    /// error sink and its error-flow flag are restored on normal return.
    ///
    /// The closed boundary's distinct error members are solved locally so
    /// following patterns can use them before finalization. Pending members
    /// can still contain inference holes. A success and error of the same
    /// type remain distinguishable because the result has separate variants.
    ///
    /// If no error flowed, `T` is `numquam` and a `trap_error_channel_empty`
    /// warning is appended at `span`. Other body diagnostics are retained;
    /// the result can contain recovery types rather than itself be `error_type`.
    /// The returned application and any new types belong to this checker.
    ///
    /// # Panics
    ///
    /// With debug assertions enabled, panics if the resolver has no registered
    /// built-in `trapped` definition. Without them, returns `error_type` for
    /// that compiler-ordering failure without adding a diagnostic here.
    pub fn check_trap(&mut self, body: &mut HirBlock, span: radix_lexer::Span) -> TypeId {
        let var = self.fresh_union_hole();
        let (success_ty, error_flowed) = self.with_trap_sink(var, |tc| tc.check_block(body, None));

        // A single escaping error type is a valid error channel, so finalization
        // must not warn that this union hole solved monomorphically. The separate
        // empty-channel warning below handles a boundary that received no errors.
        self.infer.trap_error_holes.insert(var);

        let error_ty = if error_flowed {
            self.solve_trap_error_slot(var)
        } else {
            self.push_warning(
                WarningKind::TrapErrorChannelEmpty,
                radix_diagnostics::DiagnosticId::WarnTrapErrorChannelEmpty036,
                span,
                &[],
            );
            self.types.primitive(Primitive::Never)
        };

        let Some(trapped_def) = self.resolver.builtin_trapped_def_id() else {
            // The genus registers before any declaration is collected, so
            // this is a compiler-ordering bug, not a source error; recover
            // with the error type so later phases fail closed.
            debug_assert!(
                false,
                "builtin trapped genus must register before check_trap"
            );
            return self.error_type;
        };

        crate::builtins::trapped::applied_type(self.types, trapped_def, success_ty, error_ty)
    }

    /// Compute the current error type from a closed trap hole's members.
    ///
    /// Call after restoring the boundary's outer error sink: this boundary
    /// must no longer receive members while its result is constructed. Outer
    /// aliases and substitutions are resolved, unions are flattened, error sentinels
    /// are removed, and equal members are deduplicated in accumulation order. A singleton is returned
    /// directly; multiple members intern a union.
    ///
    /// No members after filtering returns the original open hole so finalize
    /// can diagnose missing information. Members' structural inference holes
    /// are not recursively solved here. This does not bind the hole, populate
    /// the canonicalization cache, or append diagnostics.
    fn solve_trap_error_slot(&mut self, var: InferVar) -> TypeId {
        let members: Vec<TypeId> = {
            let borrowed = self.infer.union_members.borrow();
            borrowed.get(&var).cloned().unwrap_or_default()
        };
        let mut distinct: Vec<TypeId> = Vec::new();
        let mut pending: Vec<TypeId> = members.into_iter().rev().collect();
        while let Some(member) = pending.pop() {
            let member = self.resolve_inferred_type(member);
            // A pending inference variable can have solved to a union since it was
            // accumulated. Flatten it just like a union supplied at the original edge.
            if let Type::Union(nested) = self.types.get(member) {
                pending.extend(nested.iter().rev().copied());
                continue;
            }
            if member != self.error_type
                && !distinct.iter().any(|seen| self.types.equals(*seen, member))
            {
                distinct.push(member);
            }
        }
        // Total over the slice shape: zero, one, or two-or-more members.
        match distinct.as_slice() {
            [] => self.union_hole_type_id(var),
            [only] => *only,
            [_, _, ..] => self.types.intern(Type::Union(distinct)),
        }
    }

    /// Check `call ⊥ default` and return the call body's normal result type.
    ///
    /// Lowering supplies the call as `body`; this routine does not validate
    /// that shape. `expected` guides its tail, or leaves it unhinted when
    /// `None`. A fresh local error sink collects its handled channel, then the
    /// outer sink is restored before the default is checked. A failable
    /// default consequently needs a handler in that outer context.
    ///
    /// If the error variable remains unconstrained, appends
    /// `call_default_on_infallible_call`, checks the default without a hint,
    /// leaves `err_slot` unchanged, and returns `error_type`. Otherwise writes
    /// `Some(resolved_error_type)` into `err_slot` for downstream consumers.
    /// Callers normally supply an empty slot; a preexisting value is not read.
    ///
    /// The default is checked at a conversion-default store site against the
    /// resolved success type. Store diagnostics and `call_default_type_mismatch`
    /// do not replace the returned body type or roll back the error slot.
    pub(super) fn check_call_default(
        &mut self,
        body: &mut HirBlock,
        default: &mut HirExpression,
        err_slot: &mut Option<TypeId>,
        expected: Option<TypeId>,
        store: Option<StoreSite>,
        span: radix_lexer::Span,
    ) -> TypeId {
        let err_ty = self.fresh_infer();
        let checkpoint = self.failable_calls.begin_call_default();
        let body_ty = self.with_error_sink(Some(ErrorSink::Local(err_ty)), |tc| {
            // Propagate an enclosing store site into a single-expression `expr ⊥ default`
            // body so exact/policy computations (e.g. `saturating<u8>.sinistrata(2) ⊥ 0`)
            // coerce into the destination slot at the store boundary rather than failing
            // rigid unification against the slot type.
            if body.statements.is_empty()
                && let (Some(_), Some(site)) = (expected, store)
            {
                tc.store_state.pending = Some(site);
            }
            let ty = tc.check_block(body, expected);
            tc.store_state.pending = None;
            ty
        });
        // WHY: a positive delta that is entirely proven means the body cannot reach
        // the default's error path, so the authored `⊥` value is unreachable.
        self.failable_calls
            .finish_call_default(checkpoint, default.span);

        let resolved_err = self.resolve_inferred_type(err_ty);
        if self.is_infer(resolved_err) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::CallDefaultOnInfallibleCall,
                span,
            );
            self.check_expr(default);
            return self.error_type;
        }
        *err_slot = Some(resolved_err);

        let success_ty = self.resolve_inferred_type(body_ty);
        let site = StoreSite::new(HirStoreKind::ConversionDefault);
        if self.is_bottom(success_ty) {
            // Only the caught edge can produce a value.
            return match expected {
                Some(slot) => self.check_store_expr(default, slot, site),
                None => self.check_expr(default),
            };
        }
        let expected_bounded_text = expected.is_some_and(|ty| {
            let resolved = self.resolve_inferred_type(ty);
            let (_, bare) = self.types.peel_access_marker(resolved);
            matches!(
                self.types.get(bare),
                Type::BoundedString { .. } | Type::BoundedAscii { .. }
            )
        });
        let success_bounded_cap = match self.types.get(success_ty) {
            Type::BoundedString { capacity } => Some((false, *capacity)),
            Type::BoundedAscii { capacity } => Some((true, *capacity)),
            _ => None,
        };
        if let Some((is_ascii, capacity)) = success_bounded_cap
            && !expected_bounded_text
        {
            let cap = self.resolve_index(capacity);
            let literal_matches_cap = match (self.types.get_index(cap), &default.kind) {
                (IndexExpr::Literal(n), HirExpressionKind::Literal(lit)) => {
                    let family_ok = if is_ascii {
                        matches!(lit, HirLiteral::Ascii(_))
                    } else {
                        matches!(lit, HirLiteral::String(_))
                    };
                    family_ok && self.decoded_text_literal_len(default) == i128::try_from(*n).ok()
                }
                _ => false,
            };
            if literal_matches_cap {
                let default_ty = self.check_store_expr(default, success_ty, site);
                self.unify_assign_issue(
                    default_ty,
                    success_ty,
                    default.span,
                    radix_diagnostics::DiagnosticId::CallDefaultTypeMismatch,
                );
                return body_ty;
            }
            let family_ty = self.types.primitive(if is_ascii {
                Primitive::Ascii
            } else {
                Primitive::String
            });
            let default_ty = self.check_expr(default);
            let default_resolved = self.resolve_inferred_type(default_ty);
            let mismatch = !self.types.is_assignable(default_resolved, family_ty);
            self.unify_assign_issue(
                default_ty,
                family_ty,
                default.span,
                radix_diagnostics::DiagnosticId::CallDefaultTypeMismatch,
            );
            if mismatch {
                return family_ty;
            }
            return self.common_type(success_ty, default_resolved, default.span);
        }
        let default_ty = self.check_store_expr(default, success_ty, site);
        self.unify_assign_issue(
            default_ty,
            success_ty,
            default.span,
            radix_diagnostics::DiagnosticId::CallDefaultTypeMismatch,
        );
        body_ty
    }

    /// Check a `discerne` expression and merge its arm result types in order.
    ///
    /// Scrutinees are checked once without hints before any arm scope opens.
    /// Each arm receives an isolated scope for pattern bindings. Type-test
    /// targets are settled against the corresponding scrutinee before pattern
    /// checking; a bare-path scrutinee is narrowed only after all that arm's
    /// patterns have been checked. The body receives `expected` unchanged,
    /// with `None` meaning no contextual type.
    ///
    /// Lowering owns subject/pattern count validation: this routine zips the
    /// slices and does not report unmatched entries. HIR arms have no guard.
    /// Pattern compatibility is delegated to `pattern.rs`, and coverage is
    /// checked later by `passes::exhaustive`, not established by this result.
    ///
    /// No arms yields `vacuum`. Otherwise `common_type_with_consts` joins body
    /// types, retaining a constant hull only while every preceding arm has
    /// constant evidence. Mismatches append diagnostics and can produce a
    /// recovery type. Arm-local bindings and overrides are popped afterward;
    /// interval state is not separately snapshotted for each arm here.
    ///
    /// Loop-alias maps follow the same incoming-clone + `join_loop_aliases`
    /// discipline as `si`/`secus`: each arm is checked from the pre-match
    /// snapshot so an assignment in one arm cannot invent a false `E1192` in
    /// a sibling, and non-diverging arms are may-joined so a clearing
    /// reassignment in one arm cannot erase an alias that another arm keeps.
    pub fn check_match(
        &mut self,
        scrutinees: &mut [HirExpression],
        arms: &mut [HirMatchArm],
        expected: Option<TypeId>,
    ) -> TypeId {
        let scrutinee_tys: Vec<_> = scrutinees
            .iter_mut()
            .map(|scrutinee| self.check_expr(scrutinee))
            .collect();
        // The MIR type-test route accepts only type tests, variants, and defaults.
        // Refuse mixed patterns here instead of allowing an unsupported lowering.
        let type_test_match = arms.iter().flat_map(|arm| &arm.patterns).any(|pattern| {
            matches!(
                pattern,
                HirPattern::TypeTest { .. } | HirPattern::Family { .. }
            )
        });
        if type_test_match {
            for arm in arms.iter() {
                for pattern in &arm.patterns {
                    if !matches!(
                        pattern,
                        HirPattern::TypeTest { .. }
                            | HirPattern::Family { .. }
                            | HirPattern::Variant(..)
                            | HirPattern::Wildcard
                            | HirPattern::Binding(..)
                    ) {
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::MixedTypeTestPatternUnsupported,
                            arm.span,
                            &[("issue", "mixed_type_test_pattern_unsupported".to_owned())],
                        );
                    }
                }
            }
        }
        if type_test_match && let [subject_ty] = scrutinee_tys.as_slice() {
            let resolved = self.resolve_inferred_type(*subject_ty);
            if let Type::Union(members) = self.types.get(resolved).clone() {
                for arm in arms.iter() {
                    if let [HirPattern::Variant(variant, _)] = arm.patterns.as_slice()
                        && let Some(parent) = self.variants.variant_parent.get(variant).copied()
                        && members
                            .iter()
                            .filter(|member| self.enum_def_from_type(**member) == Some(parent))
                            .count()
                            != 1
                    {
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::VariantParentAmbiguousInTypeTest,
                            arm.span,
                            &[("issue", "variant_parent_ambiguous_in_type_test".to_owned())],
                        );
                    }
                }
            }
        }
        let mut result_ty = None;
        let mut result_const = None;
        let incoming_loop_aliases = self.loop_facts.loop_aliases.clone();
        let mut joined_loop_aliases: Option<
            FxHashMap<DefId, Vec<super::loop_shape::LoopAliasGroup>>,
        > = None;

        for arm in &mut *arms {
            self.loop_facts.loop_aliases = incoming_loop_aliases.clone();
            self.push_scope();
            // A type-test pattern (`est M`) over a bare-path scrutinee
            // narrows the scrutinee binding for this arm's body. The override
            // is applied only after every pattern of the arm is checked, so
            // pattern checking — which binds names against the declared
            // scrutinee types — is unaffected, while the body reads the
            // narrowed one.
            let mut refinements = Vec::new();
            for (index, (pattern, scrutinee_ty)) in arm
                .patterns
                .iter_mut()
                .zip(scrutinee_tys.iter().copied())
                .enumerate()
            {
                let narrowed =
                    super::pattern::resolve_type_test_target(self, pattern, scrutinee_ty, arm.span);
                self.check_pattern(pattern, scrutinee_ty, arm.span);
                if let (Some(narrowed), Some(HirExpressionKind::Path(def_id))) = (
                    narrowed,
                    scrutinees.get(index).map(|scrutinee| &scrutinee.kind),
                ) {
                    refinements.push((*def_id, narrowed));
                }
            }
            for (def_id, narrowed) in refinements {
                self.override_binding(def_id, narrowed);
            }
            let body_ty = self.check_expr_with_expected(&mut arm.body, expected);
            let body_const = Self::const_join_range(&arm.body);
            let arm_diverges = !self.exit_analysis().expr(&arm.body).has(Exits::NORMAL);
            let arm_loop_aliases = std::mem::take(&mut self.loop_facts.loop_aliases);
            if !arm_diverges {
                joined_loop_aliases = Some(match joined_loop_aliases.take() {
                    None => arm_loop_aliases,
                    Some(existing) => {
                        super::loop_shape::join_loop_aliases(&existing, &arm_loop_aliases)
                    }
                });
            }
            result_ty = Some(match result_ty {
                None => {
                    result_const = body_const;
                    body_ty
                }
                Some(existing) => {
                    let joined = self.common_type_with_consts(
                        (existing, result_const),
                        (body_ty, body_const),
                        arm.span,
                    );
                    result_const = match (result_const, body_const) {
                        // A constant range survives only when both joined
                        // results are constant; any non-constant arm drops it.
                        (Some(a), Some(b)) => Some(radix_types::numeric_range::hull(a, b)),
                        (None, _) | (_, None) => None,
                    };
                    joined
                }
            });
            self.pop_scope();
        }

        self.loop_facts.loop_aliases = match joined_loop_aliases {
            None => incoming_loop_aliases,
            Some(joined) => {
                // Invert local + imported `variant_parent` so total enum matches
                // (every variant arm, no catch-all) prove coverage. An empty map
                // would leave those matches non-total and spuriously seed the
                // incoming may-alias.
                let enum_variants = {
                    let mut map: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
                    for (variant, parent) in &self.variants.variant_parent {
                        map.entry(*parent).or_default().push(*variant);
                    }
                    map
                };
                // An open `elige` without `ceterum` (and any other non-total
                // match) has a legal no-arm fallthrough that preserves incoming
                // aliases, mirroring a missing `secus` on `si`. Query coverage
                // after pattern resolution so `HirPattern::Family` and
                // type-test candidates have settled targets.
                if crate::passes::exhaustive::discerne_definitely_covered(
                    scrutinees,
                    arms,
                    self.types,
                    &enum_variants,
                ) {
                    joined
                } else {
                    super::loop_shape::join_loop_aliases(&incoming_loop_aliases, &joined)
                }
            }
        };
        let result = result_ty.unwrap_or_else(|| self.vacuum_type());
        if self.is_rational_type(result) {
            for arm in arms {
                if let Some(ty) = arm.body.ty {
                    self.widen_into_rational(&mut arm.body, ty, result);
                }
            }
        }
        result
    }

    /// Typecheck a compile-time policy dispatch (`discerne P { casu a { ... } }`).
    ///
    /// Validates that `param` has a bounded policy domain and that every bare member
    /// pattern belongs to that domain, then checks every arm body in its own scope and
    /// joins arm result types identically to [`Self::check_match`].
    pub fn check_policy_dispatch(
        &mut self,
        param: Symbol,
        param_span: Span,
        arms: &mut [radix_hir::HirPolicyDispatchArm],
        expected: Option<TypeId>,
    ) -> TypeId {
        fn check_pattern_members(
            checker: &mut TypeChecker<'_>,
            pattern: &radix_hir::HirPolicyPattern,
            domain: &radix_types::PolicyDomain,
            arm_span: Span,
        ) {
            match pattern {
                radix_hir::HirPolicyPattern::Member(member) => {
                    if !domain.contains(*member) {
                        checker.error_id(
                            SemanticErrorKind::OperandTypesInvalid,
                            radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
                            arm_span,
                        );
                    }
                }
                radix_hir::HirPolicyPattern::Wildcard => {}
                radix_hir::HirPolicyPattern::Or(alternatives) => {
                    for alternative in alternatives {
                        check_pattern_members(checker, alternative, domain, arm_span);
                    }
                }
            }
        }

        if let Some(domain) = self.fn_scope.generics.policy_domains.get(&param).cloned() {
            for arm in arms.iter() {
                check_pattern_members(self, &arm.pattern, &domain, arm.span);
            }
        } else {
            self.error_id(
                SemanticErrorKind::OperandTypesInvalid,
                radix_diagnostics::DiagnosticId::PolicyDispatchRequiresDomain,
                param_span,
            );
        }

        let mut result_ty = None;
        let mut result_const = None;
        let incoming_loop_aliases = self.loop_facts.loop_aliases.clone();
        let policy_member_map: FxHashMap<Symbol, Vec<Symbol>> = self
            .fn_scope
            .generics
            .policy_domains
            .iter()
            .map(|(key, domain)| (*key, domain.members.clone()))
            .collect();
        let mut joined_loop_aliases: Option<
            FxHashMap<DefId, Vec<super::loop_shape::LoopAliasGroup>>,
        > = if crate::passes::exhaustive::policy_dispatch_definitely_covered(
            param,
            arms,
            &policy_member_map,
            self.types,
        ) {
            None
        } else {
            Some(incoming_loop_aliases.clone())
        };
        for arm in &mut *arms {
            self.loop_facts.loop_aliases = incoming_loop_aliases.clone();
            self.push_scope();
            let body_ty = self.check_expr_with_expected(&mut arm.body, expected);
            let body_const = Self::const_join_range(&arm.body);
            let arm_diverges = !self.exit_analysis().expr(&arm.body).has(Exits::NORMAL);
            let arm_loop_aliases = std::mem::take(&mut self.loop_facts.loop_aliases);
            if !arm_diverges {
                joined_loop_aliases = Some(match joined_loop_aliases.take() {
                    None => arm_loop_aliases,
                    Some(existing) => {
                        super::loop_shape::join_loop_aliases(&existing, &arm_loop_aliases)
                    }
                });
            }
            result_ty = Some(match result_ty {
                None => {
                    result_const = body_const;
                    body_ty
                }
                Some(existing) => {
                    let joined = self.common_type_with_consts(
                        (existing, result_const),
                        (body_ty, body_const),
                        arm.span,
                    );
                    result_const = match (result_const, body_const) {
                        // A constant range survives only when both joined
                        // results are constant; any non-constant arm drops it.
                        (Some(a), Some(b)) => Some(radix_types::numeric_range::hull(a, b)),
                        (None, _) | (_, None) => None,
                    };
                    joined
                }
            });
            self.pop_scope();
        }
        self.loop_facts.loop_aliases = joined_loop_aliases.unwrap_or(incoming_loop_aliases);
        let result = result_ty.unwrap_or_else(|| self.vacuum_type());
        if self.is_rational_type(result) {
            for arm in arms {
                if let Some(ty) = arm.body.ty {
                    self.widen_into_rational(&mut arm.body, ty, result);
                }
            }
        }
        result
    }

    /// Typecheck a compile-time policy equality test (`P ≡ a` / `P ≢ a`).
    ///
    /// Requires `param` to declare a scoped policy domain and `member` to belong to it;
    /// always yields `bivalens` (`bool`).
    pub fn check_policy_test(
        &mut self,
        param: Symbol,
        member: Symbol,
        member_span: Span,
        expr_span: Span,
    ) -> TypeId {
        if let Some(domain) = self.fn_scope.generics.policy_domains.get(&param) {
            if !domain.contains(member) {
                self.error_id(
                    SemanticErrorKind::OperandTypesInvalid,
                    radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
                    member_span,
                );
            }
        } else {
            self.error_id(
                SemanticErrorKind::OperandTypesInvalid,
                radix_diagnostics::DiagnosticId::PolicyDispatchRequiresDomain,
                expr_span,
            );
        }
        self.types.primitive(Primitive::Bool)
    }

    /// Check a truth-value condition and annotate its nested expressions.
    ///
    /// Normally supplies a `bivalens` hint. A syntactic probe for an import
    /// receiver or visible `ignotum` path suppresses the hint so it cannot
    /// produce a premature mismatch. After checking, any resolved `ignotum`
    /// is accepted, not just values whose import provenance is established.
    /// This routine accepts that dynamic condition without inserting a cast.
    ///
    /// Boolean results are accepted; an open monomorphic hole is constrained to
    /// `bivalens`. The error sentinel suppresses a follow-on diagnostic. Other
    /// results append the mask/truth-value diagnostic; unlike `check_if`,
    /// this entry point never admits an aggregate select mask. No success
    /// flag is returned: the checker retains diagnostics and HIR annotations.
    pub fn check_condition(&mut self, cond: &mut HirExpression) {
        let bivalens = self.bool_type();
        // An `ignotum` path can make the result dynamic. Suppress the boolean
        // hint so checking does not replace that result with a mismatch first.
        let cond_ty = if self.condition_may_observe_import(cond) {
            self.check_expr(cond)
        } else {
            self.check_expr_with_expected(cond, Some(bivalens))
        };
        let resolved = self.resolve_inferred_type(cond_ty);
        if resolved == self.error_type {
            return;
        }
        if self.is_bool(cond_ty) {
            return;
        }
        if matches!(
            self.types.get(resolved),
            Type::Primitive(Primitive::Unknown)
        ) {
            return;
        }
        // An open hole binds to `bivalens`; anything else stays a mask report.
        if self.is_infer(resolved) {
            self.unify_assign_issue(
                cond_ty,
                bivalens,
                cond.span,
                radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
            );
            return;
        }
        self.report_mask_not_truth_value(cond_ty, cond.span);
    }

    /// Probe for an import receiver or visible `ignotum` path anywhere below
    /// `cond`, including operands of comparisons whose result can be dynamic.
    ///
    /// This is a syntactic hint-suppression heuristic, not a provenance proof
    /// or a prediction of the condition's final type. It uses current binding
    /// facts without typechecking the expression or introducing nested scopes.
    fn condition_may_observe_import(&self, cond: &HirExpression) -> bool {
        /// Stop descending as soon as one path makes the boolean hint unsafe.
        struct IgnotumPathProbe<'a, 'b> {
            /// Current binding/import context; expression traversal is read-only.
            checker: &'a TypeChecker<'b>,
            /// Sticky result; once true, remaining subtrees cannot change it.
            found: bool,
        }

        impl HirVisitor for IgnotumPathProbe<'_, '_> {
            /// Skip remaining subtrees once a dynamic path has suppressed the hint.
            fn visit_expr(&mut self, expr: &HirExpression) {
                if self.found {
                    return;
                }
                if let HirExpressionKind::Path(def_id) = &expr.kind
                    && self.checker.path_reads_as_ignotum(*def_id)
                {
                    self.found = true;
                    return;
                }
                walk_expr(self, expr);
            }
        }

        let mut probe = IgnotumPathProbe {
            checker: self,
            found: false,
        };
        probe.visit_expr(cond);
        probe.found
    }

    /// Whether a resolved path reads as `ignotum`, either because it names a
    /// target-native import receiver or because its visible binding is typed
    /// `ignotum`.
    fn path_reads_as_ignotum(&self, def_id: DefId) -> bool {
        if self.imports.import_receivers.contains(&def_id) {
            return true;
        }
        let Some(binding) = self.lookup_binding(def_id) else {
            return false;
        };
        let ty = self.resolve_inferred_type(binding.ty);
        let ty = self.peel_nominal_aliases(ty);
        let ty = self.types.peel_access_marker(ty).1;
        matches!(
            self.types.get(self.peel_nominal_aliases(ty)),
            Type::Primitive(Primitive::Unknown)
        )
    }

    /// Check a condition once, returning `Some(type)` only for an aggregate mask.
    ///
    /// `None` covers an accepted boolean or `ignotum`, an inference hole bound
    /// to `bivalens`, an existing error, or a reported invalid condition; callers
    /// must not interpret it as proof that the condition is valid. Boolean
    /// lists are refused rather than admitted as elementwise select masks.
    fn check_condition_or_mask(&mut self, cond: &mut HirExpression) -> Option<TypeId> {
        // A boolean hint would replace a mask result with the error type before
        // it could be recognized. Checking unhinted preserves that distinction;
        // the unification below still constrains unresolved holes to `bivalens`.
        let cond_ty = self.check_expr(cond);
        let resolved = self.resolve_inferred_type(cond_ty);
        if resolved == self.error_type {
            return None;
        }
        if self.is_bool(cond_ty) {
            return None;
        }
        // Dynamic values are accepted here without classifying their provenance.
        // They use the truth-value route, never the aggregate-select route.
        if matches!(
            self.types.get(self.peel_nominal_aliases(resolved)),
            Type::Primitive(Primitive::Unknown)
        ) {
            return None;
        }
        if self.is_aggregate_mask_type(cond_ty) {
            return Some(cond_ty);
        }
        // A `lista<bivalens>` is a mask, never a truth value and never a
        // select mask: name the reductions.
        if self.is_bool_list_mask(cond_ty) {
            self.report_mask_not_truth_value(cond_ty, cond.span);
            return None;
        }
        // Same report as the hinted check: an open hole binds to `bivalens`,
        // anything else is one expression mismatch (no follow-on error).
        let bivalens = self.bool_type();
        self.unify_assign_issue(
            cond_ty,
            bivalens,
            cond.span,
            radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
        );
        None
    }

    /// Check `si`, returning its joined value type or its aggregate-select type.
    ///
    /// Checks the condition once. A tensor/vector/matrix mask delegates to
    /// `check_tensor_select`: it requires two plain expression blocks and no
    /// then-catch, and types an elementwise select rather than control-flow
    /// branches. A catch on a mask appends a truth-value diagnostic and returns
    /// `error_type` without checking the branches here.
    ///
    /// For a scalar condition, the taken and fallthrough facts are computed
    /// before either branch is checked. `expected == None` leaves tails
    /// unhinted; otherwise `branch_expected` filters hints that would bind
    /// monomorphic holes or shape integer branches too early. A then-catch
    /// handles only the then-body's alternate exits, contributes no result
    /// type, and is checked after the outer error sink has been restored.
    ///
    /// A missing else contributes `vacuum` and a normal edge carrying the
    /// condition's fallthrough binding and interval facts. The incoming snapshot
    /// is restored before checking the else branch and again before the join.
    /// Syntactically diverging edges are excluded from that flow join, but
    /// their body types still participate in the value-type join. Selected binding facts can
    /// persist in the enclosing scope; field facts are not captured in edges.
    ///
    /// An expected union hole keeps accumulating branch types; other results
    /// use the constant-aware common-type join. Diagnostics are retained even
    /// when a normal result type is returned. This is not a reachability or
    /// exhaustiveness proof, nor a guarantee that all inference is solved.
    pub fn check_if(
        &mut self,
        expr_id: radix_hir::HirId,
        cond: &mut HirExpression,
        then_block: &mut HirBlock,
        then_catch: Option<&mut HirCatch>,
        mut else_block: Option<&mut HirBlock>,
        expected: Option<TypeId>,
    ) -> TypeId {
        // The condition is checked once against the incoming facts. Both edge
        // refinements must be computed before either branch can mutate the
        // visible binding map.
        let mut incoming = self.capture_flow_edge_state();
        self.remember_flow_bases(&incoming);
        // A `tensor<bivalens, S>` condition is the mask of the `✓ ✗` select,
        // not a branch condition: both branches are evaluated.
        let mask = self.check_condition_or_mask(cond);
        // The condition runs on every path: a call inside it kills interval
        // facts before either edge starts, so both edges begin from the facts
        // that survive it, not from the pre-condition snapshot.
        incoming.set_ranges(self.flow.range_flow.snapshot());
        if let Some(mask_ty) = mask {
            if then_catch.is_some() {
                self.report_mask_not_truth_value(mask_ty, cond.span);
                return self.error_type;
            }
            return self.check_tensor_select(cond, mask_ty, then_block, else_block, expected);
        }
        let (then_refine, else_refine) = self.condition_refinement(cond);

        let block_expected = self.branch_expected(expected);
        let then_const = then_block.expr.as_deref().and_then(Self::const_join_range);
        let else_const = else_block
            .as_deref()
            .and_then(|block| block.expr.as_deref())
            .and_then(Self::const_join_range);
        let incoming_loop_aliases = self.loop_facts.loop_aliases.clone();
        let field_before_branches = self.flow.field_facts.clone();
        let persistent_before_branches = self.flow.persistent_field_facts.clone();
        let has_then_catch = then_catch.is_some();
        let incoming_bindings: handroll::FxHashSet<DefId> =
            incoming.bindings.keys().copied().collect();
        self.fact_warnings
            .push_if_frame(incoming.ranges.clone(), incoming_bindings);
        let (then_ty, then_state, then_diverges, then_tail_range) = self.with_flow_frame(|tc| {
            if let Some(catch) = then_catch {
                let slot = tc.fresh_catch_slot();
                let (ty, state, _) = tc.with_error_sink(Some(ErrorSink::Local(slot)), |tc| {
                    tc.check_block_with_refinement(then_block, block_expected, then_refine)
                });
                let protected = tc.exit_analysis().block(then_block);
                // A handler can start after any effect in the protected
                // block, not with facts from its successful tail.
                let touched = assignment_targets_in_block(then_block);
                for &def_id in &touched {
                    tc.invalidate_flow_fact(def_id);
                }
                tc.kill_ranges_for_loop_effects(then_block);
                let err_ty = tc.solve_catch_slot(slot);
                tc.check_cape(catch, err_ty);
                let handler = tc.exit_analysis().block(&catch.body);
                let recovered = protected.has(Exits::ERROR) && handler.has(Exits::NORMAL);
                let state = if recovered {
                    tc.kill_ranges_for_loop_effects(&catch.body);
                    let mut caught = tc.capture_flow_edge_state();
                    caught.mark_all_invalidated(touched);
                    caught.mark_all_invalidated(assignment_targets_in_block(&catch.body));
                    if protected.has(Exits::NORMAL) {
                        tc.join_flow_states(&incoming, &[&state, &caught])
                    } else {
                        caught
                    }
                } else {
                    state
                };
                let ty = if recovered && tc.is_bottom(ty) {
                    tc.vacuum_type()
                } else {
                    ty
                };
                (
                    ty,
                    state,
                    !protected.handled_by(handler).has(Exits::NORMAL),
                    None,
                )
            } else {
                let (ty, state, tail_range) =
                    tc.check_block_with_refinement(then_block, block_expected, then_refine);
                let diverges = !tc.exit_analysis().block(then_block).has(Exits::NORMAL);
                (ty, state, diverges, tail_range)
            }
        });

        let then_field_after = self.flow.field_facts.clone();
        let then_persistent_after = self.flow.persistent_field_facts.clone();
        self.flow.field_facts = field_before_branches;
        self.flow.persistent_field_facts = persistent_before_branches;

        // The then frame pop restored the incoming edge before the
        // fallthrough. A diverging then edge leaves the statement's
        // continuation post-dominated by the fallthrough: its immutable-field
        // facts, rooted at immutable bindings, are armed for the continuation
        // and end at any later writing call or store into the root.
        if then_diverges && self.condition_allows_field_facts(cond) {
            self.arm_persistent_field_facts(&else_refine);
        }
        let then_loop_aliases =
            std::mem::replace(&mut self.loop_facts.loop_aliases, incoming_loop_aliases);
        // A missing else is still a real normal edge: it carries the incoming
        // facts plus any refinement proven by the negated condition.
        let (else_ty, else_state, else_diverges, else_tail_range) =
            self.with_flow_frame(|tc| match else_block.as_deref_mut() {
                Some(block) => {
                    let (ty, state, tail_range) =
                        tc.check_block_with_refinement(block, block_expected, else_refine);
                    let diverges = !tc.exit_analysis().block(block).has(Exits::NORMAL);
                    (ty, state, diverges, tail_range)
                }
                None => (
                    tc.vacuum_type(),
                    tc.state_with_refinement(else_refine),
                    false,
                    None,
                ),
            });
        match (then_diverges, else_diverges) {
            (false, true) => {
                self.flow.field_facts = then_field_after;
                self.flow.persistent_field_facts = then_persistent_after;
            }
            (false, false) => {
                self.flow
                    .field_facts
                    .retain(|key, _| then_field_after.contains_key(key));
                self.flow
                    .persistent_field_facts
                    .retain(|key, _| then_persistent_after.contains_key(key));
            }
            (true, false) | (true, true) => {}
        }

        let already_recorded_in_if = self.fact_warnings.pop_if_frame();
        self.record_if_expr_symbolic_range(
            expr_id,
            &incoming,
            !has_then_catch && else_block.is_some(),
            (
                then_diverges,
                then_block.expr.as_deref(),
                then_tail_range,
                &then_state,
            ),
            (
                else_diverges,
                else_block
                    .as_deref()
                    .and_then(|block| block.expr.as_deref()),
                else_tail_range,
                &else_state,
            ),
            cond.span,
        );

        // Apply the normal-edge join to the statement's continuation. The
        // second frame pop already restored the incoming edge. Diverging
        // edges do not contribute; selected member sets and intervals use the
        // separate policies in `join_flow_states` and the range-flow table.
        if !(then_diverges && else_diverges) {
            let normal_states: Vec<&FlowEdgeState> = [
                (!then_diverges).then_some(&then_state),
                (!else_diverges).then_some(&else_state),
            ]
            .into_iter()
            .flatten()
            .collect();
            let mutated_defs: handroll::FxHashSet<DefId> = normal_states
                .iter()
                .flat_map(|state| state.invalidated.iter().copied())
                .collect();
            let joined = self.join_flow_states(&incoming, &normal_states);
            self.apply_flow_state(&incoming, &joined);
            self.record_if_join_fact_degradations(
                &incoming.ranges,
                &joined.ranges,
                &mutated_defs,
                &already_recorded_in_if,
                cond.span,
            );
        }
        self.loop_facts.loop_aliases = match (then_diverges, else_diverges) {
            (false, false) => super::loop_shape::join_loop_aliases(
                &then_loop_aliases,
                &self.loop_facts.loop_aliases,
            ),
            (false, true) => then_loop_aliases,
            (true, false) | (true, true) => std::mem::take(&mut self.loop_facts.loop_aliases),
        };

        // Under a `∪`-hole expectation the branch join is an accumulation,
        // not a monomorphic `common_type` join. Each branch already flowed
        // its type into the hole var through `check_block` (with `expected`);
        // the final join keeps the hole open. The issue tag mirrors
        // `common_type`'s; a hole-vs-hole join short-circuits in
        // `unify_with_policy` before any diagnostic can fire.
        if let Some(expected) = expected
            && self
                .infer_union_var_of(self.resolve_inferred_type(expected))
                .is_some()
        {
            return self.unify_join(
                then_ty,
                else_ty,
                cond.span,
                radix_diagnostics::DiagnosticId::CommonTypeMismatch,
            );
        }

        let joined =
            self.common_type_with_consts((then_ty, then_const), (else_ty, else_const), cond.span);
        if self.is_rational_type(joined) {
            if let Some(expr) = then_block.expr.as_deref_mut() {
                self.widen_into_rational(expr, then_ty, joined);
            }
            if let Some(expr) = else_block.and_then(|block| block.expr.as_deref_mut()) {
                self.widen_into_rational(expr, else_ty, joined);
            }
        }
        joined
    }

    /// Derive taken and fallthrough facts from an already-checked condition.
    ///
    /// Null probes admit visible bindings and rooted genus-field paths,
    /// including mutable bindings; nominal member tests admit immutable bare
    /// bindings only. Integer comparisons delegate to `guard_refinement`.
    /// An absent fact means no knowledge, not proof of an unreachable edge.
    ///
    /// `x non est nihil` records the non-null core on the taken edge, while
    /// `x est nihil` records it on the fallthrough edge; the other edge adds
    /// nothing. A nominal `r est M` selects `M` on the taken edge and removes
    /// it on the fallthrough edge when a remainder exists. Negative tests swap
    /// these edges. Absent members yield no facts; expression checking owns
    /// the dead-member warning.
    ///
    /// `A et B` concatenates taken facts; its false edge adds nothing because
    /// either operand could have failed. `A aut B` concatenates fallthrough
    /// facts and adds nothing to the true edge. `non` swaps edges. Interval
    /// halves invalidated by later effects are removed before facts are used;
    /// this query does not install the returned refinements in the checker.
    fn condition_refinement(&mut self, cond: &HirExpression) -> ConditionRefinement {
        match &cond.kind {
            // Both conjuncts hold when `A and B` is true, at any depth. Its
            // falsity forces neither conjunct, so the else edge learns nothing.
            //
            // The facts are read from the flow state as it stands once the
            // whole condition has been checked, so an effect in a conjunct
            // evaluated later than a fact's conjunct has already moved the
            // state under it: that fact's interval half dies.
            HirExpressionKind::Binary(HirBinOp::And, lhs, rhs) => {
                let (mut then_facts, _) = self.condition_refinement(lhs);
                let rhs_then = self
                    .with_temporary_type_facts(&then_facts, |tc| tc.condition_refinement(rhs).0);
                self.drop_facts_killed_by(&mut then_facts, rhs);
                then_facts.extend(rhs_then);
                (then_facts, Vec::new())
            }
            // Both disjuncts are false when `A or B` is false, so the else
            // edge (and the fallthrough of a diverging `si A aut B`) carries
            // both negations. Its truth forces neither disjunct.
            HirExpressionKind::Binary(HirBinOp::Or, lhs, rhs) => {
                let (_, mut else_facts) = self.condition_refinement(lhs);
                let rhs_else = self
                    .with_temporary_type_facts(&else_facts, |tc| tc.condition_refinement(rhs).1);
                self.drop_facts_killed_by(&mut else_facts, rhs);
                else_facts.extend(rhs_else);
                (Vec::new(), else_facts)
            }
            // `non (...)` swaps the edges.
            HirExpressionKind::Unary(HirUnOp::Not, inner) => {
                let (then_facts, else_facts) = self.condition_refinement(inner);
                (else_facts, then_facts)
            }
            // Every other condition shape is a leaf: `leaf_refinement` decides
            // whether its probe proves a fact, and compound shapes are never
            // introduced here, so newly added expression kinds fall through to
            // the leaf policy instead of a silent arm.
            _ => {
                let (then_fact, else_fact) = self.leaf_refinement(cond);
                let mut then_facts: Facts = then_fact.into_iter().collect();
                let mut else_facts: Facts = else_fact.into_iter().collect();
                if let Some((secondary_then, secondary_else)) =
                    self.secondary_offset_guard_refinement(cond)
                {
                    then_facts.extend(secondary_then);
                    else_facts.extend(secondary_else);
                }
                if let Some((left, right, equality_on_true)) = self.equal_length_guard(cond) {
                    let fact = (FactKey::EqualLengths { left, right }, FactValue::default());
                    if equality_on_true {
                        then_facts.push(fact);
                    } else {
                        else_facts.push(fact);
                    }
                }
                if let Some((left, right, equality_on_true)) = self.count_product_guard(cond) {
                    let fact = (FactKey::EqualCounts { left, right }, FactValue::default());
                    if equality_on_true {
                        then_facts.push(fact);
                    } else {
                        else_facts.push(fact);
                    }
                }
                let (then_min, else_min) = self.live_length_min_guard(cond);
                then_facts.extend(then_min);
                else_facts.extend(else_min);
                let (then_str, else_str) = self.string_guard_facts(cond);
                then_facts.extend(then_str);
                else_facts.extend(else_str);
                // An effect inside the leaf itself (`i ≺ f(mut xs)`) runs
                // after the operands the fact was read from.
                self.drop_facts_killed_by(&mut then_facts, cond);
                self.drop_facts_killed_by(&mut else_facts, cond);
                (then_facts, else_facts)
            }
        }
    }

    /// Extract an equality fact from a direct comparison of two collection-length
    /// calls. The bool says whether equality holds on the condition's true edge;
    /// `≢` proves it on the false edge.
    fn equal_length_guard(&self, cond: &HirExpression) -> Option<(DefId, DefId, bool)> {
        let HirExpressionKind::Binary(op, lhs, rhs) = &cond.kind else {
            return None;
        };
        let equality_on_true = match op {
            HirBinOp::Eq | HirBinOp::StrictEq => true,
            HirBinOp::NotEq | HirBinOp::StrictNotEq => false,
            // Only equality comparisons prove two live lengths equal; other
            // operators compare values, not collection lengths.
            _ => return None,
        };
        let left = self.length_equality_source(lhs)?;
        let right = self.length_equality_source(rhs)?;
        (left != right).then_some((left, right, equality_on_true))
    }

    /// Extract an element-count equality fact from a direct comparison of two
    /// products of positive integer literals, compile-time size/integer
    /// constants, and immutable size parameters. The bool says whether
    /// equality holds on the condition's true edge; `≢`/`!=` proves it on the
    /// false edge.
    ///
    /// Only `*`-chains of positive integer literals, positive compile-time
    /// constants, and size-parameter paths are recognized; zero, negative,
    /// overflowing, or computed operands decline rather than guess.
    /// Pure-literal comparisons with no size parameters on either side also
    /// decline so contradictory constant assertions cannot pollute count facts.
    fn count_product_guard(&self, cond: &HirExpression) -> Option<(CountTerm, CountTerm, bool)> {
        let HirExpressionKind::Binary(op, lhs, rhs) = &cond.kind else {
            return None;
        };
        let equality_on_true = match op {
            HirBinOp::Eq | HirBinOp::StrictEq => true,
            HirBinOp::NotEq | HirBinOp::StrictNotEq => false,
            // Only equality comparisons prove two count products equal; other
            // operators compare values, not normalized size terms.
            _ => return None,
        };
        let left = self.size_param_product(lhs)?;
        let right = self.size_param_product(rhs)?;
        if left == right || (left.factors.is_empty() && right.factors.is_empty()) {
            return None;
        }
        Some((left, right, equality_on_true))
    }

    /// Normalize a `*`-chain of positive integer literals, positive compile-time
    /// constants, and size-parameter paths into a count term.
    ///
    /// Returns `None` when any leaf is zero, negative, non-constant, or not a
    /// declared size parameter of the active function (or a resolvable index
    /// parameter), or when the literal coefficient product overflows `u64`;
    /// callers then treat the comparison as carrying no count fact.
    fn size_param_product(&self, expr: &HirExpression) -> Option<CountTerm> {
        let mut coefficient = 1_u64;
        let mut factors = Vec::new();
        self.collect_size_param_product(expr, &mut coefficient, &mut factors)?;
        factors.sort_unstable_by_key(|symbol| symbol.0);
        Some(CountTerm {
            coefficient,
            factors,
        })
    }

    /// Accumulate one product operand's positive constant factors and
    /// size-parameter leaves, or refuse it.
    fn collect_size_param_product(
        &self,
        expr: &HirExpression,
        coefficient: &mut u64,
        factors: &mut Vec<Symbol>,
    ) -> Option<()> {
        match &expr.kind {
            HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
                self.collect_size_param_product(lhs, coefficient, factors)?;
                self.collect_size_param_product(rhs, coefficient, factors)
            }
            HirExpressionKind::Literal(HirLiteral::Int(value)) if *value > 0 => {
                *coefficient = coefficient.checked_mul(*value)?;
                Some(())
            }
            HirExpressionKind::Path(def_id) => {
                if let Some(symbol) = self.size_param_symbol(*def_id) {
                    factors.push(symbol);
                    return Some(());
                }
                let value = self.const_positive_size_factor(*def_id)?;
                *coefficient = coefficient.checked_mul(value)?;
                Some(())
            }
            // Only `*`-chains of positive integer literals, positive
            // compile-time constants, and bare size-parameter paths form a
            // count term; zero, negative, overflowing, calls, and other
            // computed leaves decline rather than guess.
            _ => None,
        }
    }

    /// Positive `u64` value of a compile-time `const size` or `const` integer
    /// binding, or `None` for runtime, zero, negative, or oversized bindings.
    fn const_positive_size_factor(&self, def_id: DefId) -> Option<u64> {
        if let Some(&value) = self.const_values.static_size_values.get(&def_id) {
            return (value > 0).then_some(value);
        }
        if self.const_values.module_const_ints.contains(&def_id)
            || self.const_values.compile_time_locals.contains(&def_id)
        {
            let value = *self.const_values.const_int_values.get(&def_id)?;
            return u64::try_from(value).ok().filter(|&v| v > 0);
        }
        None
    }

    /// The source symbol of a declared size parameter, or `None`.
    ///
    /// Active-function `magnitudo` parameters resolve through the function
    /// scope; other definitions fall back to the resolver's index parameters,
    /// mirroring `size_param_bound`.
    fn size_param_symbol(&self, def_id: DefId) -> Option<Symbol> {
        if self.fn_scope.size_params.contains_def(def_id) {
            self.fn_scope.size_params.name_for_def(def_id)
        } else {
            let symbol = self.resolver.get_symbol(def_id)?;
            (symbol.kind == crate::SymbolKind::IndexParam).then_some(symbol.name)
        }
    }

    /// Return a direct collection binding used by a zero-argument `length()` call;
    /// projections and computed sources are not accepted as flow-equality identities.
    fn length_equality_source(&self, expr: &HirExpression) -> Option<DefId> {
        let HirExpressionKind::MethodCall(receiver, name, _, args, _) = &expr.kind else {
            return None;
        };
        if !args.is_empty() || !self.is_pure_length_call(receiver, *name, args) {
            return None;
        }
        let HirExpressionKind::Path(def_id) = &receiver.kind else {
            return None;
        };
        self.length_source(receiver).is_some().then_some(*def_id)
    }

    /// Temporarily install binding and field type facts while extracting
    /// refinements from a later operand of a compound condition (`and` / `or`),
    /// then restore the prior state unconditionally.
    fn with_temporary_type_facts<T>(
        &mut self,
        facts: &Facts,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let mut saved: Vec<(DefId, Option<BindingInfo>)> = Vec::new();
        let mut field_saved: Vec<(DefId, Vec<Symbol>, Option<TypeId>)> = Vec::new();
        for (key, value) in facts {
            let Some(ty) = value.ty else { continue };
            match key {
                FactKey::Binding(def_id) => {
                    saved.push((*def_id, self.override_binding(*def_id, ty)));
                }
                FactKey::Field { base, path } => {
                    let prev = self.flow.field_facts.insert((*base, path.clone()), ty);
                    field_saved.push((*base, path.clone(), prev));
                }
                FactKey::EqualLengths { .. }
                | FactKey::LengthAtLeast { .. }
                | FactKey::MinLength { .. }
                | FactKey::EqualCounts { .. } => {}
            }
        }
        let result = body(self);
        for (def_id, original) in saved.into_iter().rev() {
            if let Some(original) = original {
                self.restore_binding(def_id, original);
            }
        }
        for (base, path, prev) in field_saved.into_iter().rev() {
            if let Some(prev) = prev {
                self.flow.field_facts.insert((base, path), prev);
            } else {
                self.flow.field_facts.remove(&(base, path));
            }
        }
        result
    }

    /// Strip facts (type narrowings, intervals, and equal-length facts) that the
    /// effects in `later` can invalidate.
    ///
    /// Rebuilds effect information from syntax after checking has already run.
    /// Bare stores kill their subjects' type, interval, field-rooted, and
    /// equal-length facts; field stores kill field facts rooted at the base and
    /// mutable-source ranges; calls and projected stores kill mutable subjects,
    /// non-persistently-immutable field paths, and live-length endpoints with
    /// mutable or list sources, except registry-proven read-only intrinsics and
    /// pure read-only calls.
    fn drop_facts_killed_by(&mut self, facts: &mut Facts, later: &HirExpression) {
        if facts.is_empty() {
            return;
        }
        let (targets, field_roots, kills_ranges) = {
            let read_only_call =
                |callee: &HirExpression, args: &[HirCallArg]| self.is_read_only_call(callee, args);
            let read_only_method = |receiver: &HirExpression, name: Symbol, args: &[HirCallArg]| {
                self.is_read_only_method_call(receiver, name, args)
            };
            let mut effects =
                AssignmentTargetCollector::with_read_only(&read_only_call, &read_only_method);
            effects.visit_expr(later);
            (effects.targets, effects.field_roots, effects.kills_ranges)
        };
        if targets.is_empty() && field_roots.is_empty() && !kills_ranges {
            return;
        }
        if kills_ranges {
            facts.retain(|(key, _)| {
                !matches!(
                    key,
                    FactKey::EqualLengths { .. } | FactKey::LengthAtLeast { .. }
                )
            });
        }
        let mut sources: Vec<DefId> = facts
            .iter()
            .flat_map(|(key, _)| match key {
                FactKey::EqualLengths { left, right } => vec![*left, *right],
                FactKey::LengthAtLeast { source, floor } => vec![*source, *floor],
                FactKey::MinLength { source, .. } => vec![*source],
                // Length sources exist only for live-length facts: binding
                // and field facts have no live-length identity, and count
                // terms name immutable size parameters no store can kill.
                FactKey::Binding(_) | FactKey::Field { .. } | FactKey::EqualCounts { .. } => {
                    Vec::new()
                }
            })
            .collect();
        sources.sort_by_key(|def_id| def_id.0);
        sources.dedup();
        for source in sources {
            let source_mutable = self.scopes.lookup(&source).is_none_or(|info| info.mutable);
            if targets.contains(&source)
                || (kills_ranges && (source_mutable || self.is_list_source(source)))
            {
                facts.retain(|(key, _)| match key {
                    FactKey::EqualLengths { left, right } => *left != source && *right != source,
                    FactKey::LengthAtLeast { source: s, floor } => *s != source && *floor != source,
                    FactKey::MinLength { source: s, .. } => *s != source,
                    _ => true,
                });
            }
        }
        for (key, value) in facts.iter_mut() {
            match key {
                FactKey::Binding(subject) => {
                    if targets.contains(subject) {
                        value.ty = None;
                        value.range = None;
                        continue;
                    }
                    let Some(range) = value.range.take() else {
                        continue;
                    };
                    let subject_mutable =
                        self.scopes.lookup(subject).is_none_or(|info| info.mutable);
                    if kills_ranges && subject_mutable {
                        continue;
                    }
                    let strip = |endpoint: Option<Endpoint>| {
                        endpoint.filter(|endpoint| {
                            !endpoint
                                .key
                                .live_length_source()
                                .is_some_and(|(source, _)| {
                                    let source_mutable =
                                        self.scopes.lookup(&source).is_none_or(|info| info.mutable);
                                    targets.contains(&source)
                                        || (kills_ranges
                                            && (source_mutable || self.is_list_source(source)))
                                })
                        })
                    };
                    let ceilings: Vec<Endpoint> = range
                        .ceilings()
                        .cloned()
                        .filter_map(|endpoint| strip(Some(endpoint)))
                        .collect();
                    let mut range = IntRange {
                        lo: strip(range.lo),
                        hi: None,
                        extra_hi: Vec::new(),
                    };
                    range.set_ceilings(ceilings);
                    if !range.is_unbounded() {
                        value.range = Some(range);
                    }
                }
                FactKey::Field { base, path } => {
                    value.range = None;
                    if targets.contains(base)
                        || field_roots.contains(base)
                        || (kills_ranges && !self.field_path_is_persistently_immutable(*base, path))
                    {
                        value.ty = None;
                    }
                }
                FactKey::EqualLengths { .. }
                | FactKey::LengthAtLeast { .. }
                | FactKey::MinLength { .. }
                | FactKey::EqualCounts { .. } => {}
            }
        }
        facts.retain(|(key, value)| {
            matches!(
                key,
                FactKey::EqualLengths { .. }
                    | FactKey::LengthAtLeast { .. }
                    | FactKey::MinLength { .. }
                    | FactKey::EqualCounts { .. }
            ) || value.ty.is_some()
                || value.range.is_some()
        });
    }

    /// Derive one leaf's edge facts, trying integer guards before null/member
    /// tests and null equality in either operand order.
    ///
    /// Unrecognized forms return `(None, None)`. This does not diagnose or
    /// install facts; the expression must already have been checked.
    fn leaf_refinement(&mut self, cond: &HirExpression) -> LeafRefinement {
        // Integer guards (`x ≺ n`, `x ≡ y`, …) carry interval facts; any other
        // leaf falls through to the null and member probes.
        if let Some(guard) = self.guard_refinement(cond) {
            return guard;
        }
        if let HirExpressionKind::TypeCheck {
            positive, expr, ty, ..
        } = &cond.kind
        {
            // A type test against the null type is the null-presence probe:
            // `x non est nihil` narrows the taken branch, `x est nihil` the
            // fallthrough. Every other target is a member test.
            if self.type_is_nihil(*ty) {
                return self.nil_probe_refinement(*positive, expr);
            }
            return self.type_check_refinement(*positive, expr, *ty);
        }
        let HirExpressionKind::Binary(op, lhs, rhs) = &cond.kind else {
            return (None, None);
        };
        let point_space_pair = match op {
            HirBinOp::Between => Some((true, lhs, rhs)),
            HirBinOp::NotBetween => Some((false, lhs, rhs)),
            HirBinOp::Contains => Some((true, rhs, lhs)),
            HirBinOp::NotContains => Some((false, rhs, lhs)),
            _ => None,
        };
        if let Some((positive, point_expr, space_expr)) = point_space_pair
            && let HirExpressionKind::Path(def_id) = point_expr.kind
            && let Some(space_ty) = space_expr.ty
            && let space_payload = self
                .types
                .peel_access_marker(self.peel_nominal_aliases(self.resolve_inferred_type(space_ty)))
                .1
            && let Type::Space(target_space) = self.types.get(space_payload).clone()
            && let Some(info) = self.lookup_binding(def_id)
        {
            let (marker, payload) = self.types.peel_access_marker(info.ty);
            let payload = self.resolve_inferred_type(payload);
            if let Type::Point(source_ref) = self.types.get(payload).clone() {
                let target_ref = radix_types::SpaceRef::Named(target_space);
                if self.types.space_ref_subset(&target_ref, &source_ref) == Some(true) {
                    let inner = self.types.point(target_ref);
                    let refined = match marker {
                        Some(marker) => self.types.access_marker(marker, inner),
                        None => inner,
                    };
                    let fact = (FactKey::Binding(def_id), FactValue::ty(refined));
                    return if positive {
                        (Some(fact), None)
                    } else {
                        (None, Some(fact))
                    };
                }
            }
        }
        // `x ≡ nulla` / `x ≢ nulla` (either operand order) is the null probe
        // spelled as value equality; it narrows exactly like `x est nihil` /
        // `x non est nihil`.
        if let Some(equals) = match op {
            HirBinOp::Eq | HirBinOp::StrictEq => Some(true),
            HirBinOp::NotEq | HirBinOp::StrictNotEq => Some(false),
            // Only equality comparisons spell the null probe as a value test;
            // other operators are ordinary binary conditions.
            _ => None,
        } {
            let is_nil = |expr: &HirExpression| {
                matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil))
            };
            let operand = match (is_nil(lhs), is_nil(rhs)) {
                (false, true) => lhs,
                (true, false) => rhs,
                // Both operands nil, or neither: there is no single operand
                // whose null-ness this comparison probes.
                (true, true) | (false, false) => return (None, None),
            };
            return self.nil_probe_refinement(equals, operand);
        }
        (None, None)
    }

    /// Return whether a type id is exactly the null type `nihil`.
    fn type_is_nihil(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Primitive(Primitive::None)
        )
    }

    /// Resolve the current type of a binding or field chain for narrowing
    /// probes, consulting active branch-local and persistent field facts
    /// before projecting declared struct or record fields.
    fn resolve_refinement_path_type(&mut self, base: DefId, path: &[Symbol]) -> Option<TypeId> {
        let mut ty = self.lookup_binding(base)?.ty;
        for index in 1..=path.len() {
            let prefix = (base, path[..index].to_vec());
            let known = self
                .flow
                .field_facts
                .get(&prefix)
                .or_else(|| self.flow.persistent_field_facts.get(&prefix))
                .copied();
            if let Some(known) = known {
                ty = known;
                continue;
            }
            ty = self.try_genus_field_type(ty, path[index - 1])?;
        }
        Some(ty)
    }

    /// Refinement for a type test against the null type (`x non est nihil`
    /// narrows the taken branch, `x est nihil` the fallthrough). The opposite
    /// edge narrows a bare binding to `nihil`, so consumers can prove absence.
    ///
    /// The operand is a binding, or a genus/record field path rooted at a
    /// binding, whose leaf type peels a null member. Missing bindings,
    /// unprojectable fields, or types with no removable null member yield
    /// `(None, None)`. Known field facts take precedence over declared field
    /// projection while walking the path. Binding mutability does not prevent
    /// this null probe.
    ///
    /// An access-marker wrapper rides along: a `ref` cursor over `Node ∪ nihil`
    /// narrows its payload while staying a cursor. The probe peels the marker,
    /// narrows the payload, and re-wraps it so write-through checks still see
    /// the read-only access posture.
    fn nil_probe_refinement(&mut self, positive: bool, expr: &HirExpression) -> LeafRefinement {
        let Some((base, path)) = field_path_key(expr) else {
            return (None, None);
        };
        let Some(ty) = self.resolve_refinement_path_type(base, &path) else {
            return (None, None);
        };
        let (marker, payload_ty) = self.types.peel_access_marker(ty);
        let nihil = self.types.primitive(Primitive::None);
        let Some(refined_payload) = self.peel_member_type(payload_ty, nihil) else {
            return (None, None);
        };
        let refined = match marker {
            Some(marker) => self.types.access_marker(marker, refined_payload),
            None => refined_payload,
        };
        let is_bare_path = path.is_empty();
        let key = if is_bare_path {
            FactKey::Binding(base)
        } else {
            FactKey::Field { base, path }
        };
        let absent = if matches!(key, FactKey::Binding(_)) {
            let ty = match marker {
                Some(marker) => self.types.access_marker(marker, nihil),
                None => nihil,
            };
            Some((key.clone(), FactValue::ty(ty)))
        } else {
            None
        };
        let find_range = if is_bare_path
            && let Some(origin) = self.flow.range_flow.find_origin(base)
            && let Some(neg_min) = origin.needle_min_len.checked_neg()
        {
            Some(IntRange {
                lo: Some(Endpoint::new(
                    super::flow_range::BoundKey::Const(origin.min_offset.max(0)),
                    false,
                )),
                hi: Some(Endpoint::new(
                    super::flow_range::BoundKey::LiveLength {
                        source: origin.haystack,
                        version: origin.haystack_version,
                        offset: neg_min,
                    },
                    false,
                )),
                extra_hi: Vec::new(),
            })
        } else {
            None
        };
        let refined_fact = FactValue {
            ty: Some(refined),
            range: find_range,
        };
        if positive {
            (absent, Some((key, refined_fact)))
        } else {
            (Some((key, refined_fact)), absent)
        }
    }

    /// Refinement for a `TypeCheck` condition (`r ⊨ M` / `r ⊭ M`).
    ///
    /// Admits immutable or mutable bindings and genus/record field paths
    /// rooted at a binding, mirroring `nil_probe_refinement`; stores, field
    /// mutations, and potentially writing calls invalidate mutable facts.
    /// Expansion uses `union_members_of`, including options and enum variants.
    /// The taken branch of the positive test is the matched subset; the
    /// fallthrough is the union minus the matched subset, collapsing to a
    /// single remaining member and left unrefined when nothing remains.
    /// The negative test mirrors. Unsupported operands and absent members
    /// return `(None, None)` silently.
    fn type_check_refinement(
        &mut self,
        positive: bool,
        expr: &HirExpression,
        target: TypeId,
    ) -> LeafRefinement {
        let Some((base, path)) = field_path_key(expr) else {
            return (None, None);
        };
        let Some(ty) = self.resolve_refinement_path_type(base, &path) else {
            return (None, None);
        };
        let (marker, payload_ty) = self.types.peel_access_marker(ty);
        let payload_ty = self.resolve_inferred_type(payload_ty);
        let Some(operand_members) = self.union_members_of(payload_ty) else {
            return (None, None);
        };
        let target_members = self.type_check_target_members(target);
        let mut matched = Vec::new();
        let mut complement = Vec::new();
        for candidate in operand_members {
            if target_members
                .iter()
                .copied()
                .any(|t| self.member_type_equals(candidate, t))
            {
                matched.push(candidate);
            } else {
                complement.push(candidate);
            }
        }
        if matched.is_empty() {
            return (None, None);
        }
        let wrap = |tc: &mut Self, ty: Option<TypeId>| {
            ty.map(|inner| match marker {
                Some(marker) => tc.types.access_marker(marker, inner),
                None => inner,
            })
        };
        let matched_collapsed = self.collapse_union_members(matched);
        let complement_collapsed = self.collapse_union_members(complement);
        let matched_ty = wrap(self, matched_collapsed);
        let complement_ty = wrap(self, complement_collapsed);
        let key = if path.is_empty() {
            FactKey::Binding(base)
        } else {
            FactKey::Field { base, path }
        };
        if positive {
            (
                matched_ty.map(|ty| (key.clone(), FactValue::ty(ty))),
                complement_ty.map(|ty| (key, FactValue::ty(ty))),
            )
        } else {
            (
                complement_ty.map(|ty| (key.clone(), FactValue::ty(ty))),
                matched_ty.map(|ty| (key, FactValue::ty(ty))),
            )
        }
    }

    /// Install a block-scoped persistent field fact, keeping any active
    /// branch-local entry for the same path synchronized so an outer `if`
    /// fact cannot shadow a tighter inner `assert` or guard fact.
    fn install_persistent_field_fact(&mut self, base: DefId, path: Vec<Symbol>, ty: TypeId) {
        let key = (base, path);
        if self.flow.field_facts.contains_key(&key) {
            self.flow.field_facts.insert(key.clone(), ty);
        }
        self.flow.persistent_field_facts.insert(key, ty);
    }

    /// Restore surviving entry values for both field-fact tables at block exit.
    ///
    /// Facts armed inside the block are dropped so they do not leak out;
    /// facts killed inside stay absent so mutations or writing calls are not
    /// resurrected; facts present at entry and refined more tightly inside
    /// return to their entry types.
    pub(super) fn restore_field_facts_at_block_exit(
        &mut self,
        field_at_entry: &FxHashMap<(DefId, Vec<Symbol>), TypeId>,
        persistent_at_entry: &FxHashMap<(DefId, Vec<Symbol>), TypeId>,
    ) {
        self.flow.persistent_field_facts.retain(|key, value| {
            if let Some(&entry_ty) = persistent_at_entry.get(key) {
                *value = entry_ty;
                true
            } else {
                false
            }
        });
        self.flow.field_facts.retain(|key, value| {
            if let Some(&entry_ty) = field_at_entry.get(key) {
                *value = entry_ty;
                true
            } else {
                false
            }
        });
    }

    /// Arm post-guard field facts proven by a diverging guard's fallthrough.
    ///
    /// Only field facts whose whole path is immutable fields rooted at an
    /// immutable binding are armed: a mutable root or field can be re-pointed
    /// by a store, so its narrowing stays branch-local. Arming happens before
    /// the fallthrough body is checked, so writing calls and stores inside that
    /// body end the fact; block exit drops facts armed inside while keeping the
    /// kills made inside, mirroring how a join-installed binding fact ends
    /// with its scope.
    fn arm_persistent_field_facts(&mut self, facts: &Facts) {
        for (key, value) in facts {
            let FactKey::Field { base, path } = key else {
                continue;
            };
            let Some(ty) = value.ty else {
                continue;
            };
            if self.field_path_is_persistently_immutable(*base, path) {
                self.install_persistent_field_fact(*base, path.clone(), ty);
            }
        }
    }

    /// Whether every hop of a field path is an immutable field of an
    /// immutable binding, so only a writing call or a store into the root can
    /// change the path's value. Known field facts, branch-local or persistent,
    /// are consulted while walking, mirroring the null probe's projection walk.
    fn field_path_is_persistently_immutable(&mut self, base: DefId, path: &[Symbol]) -> bool {
        let Some(binding) = self.lookup_binding(base) else {
            return false;
        };
        let mut ty = binding.ty;
        if binding.mutable {
            return false;
        }
        for (index, name) in path.iter().enumerate() {
            let prefix = (base, path[..index].to_vec());
            if let Some(known) = self
                .flow
                .field_facts
                .get(&prefix)
                .or_else(|| self.flow.persistent_field_facts.get(&prefix))
            {
                ty = *known;
            }
            let peeled = self
                .types
                .peel_access_marker(self.resolve_inferred_type(ty))
                .1;
            let peeled = self.resolve_inferred_type(peeled);
            let immutable_record_field = matches!(
                self.types.get(peeled),
                Type::Record(fields) if fields.contains_key(name)
            );
            let immutable_struct_field = self
                .struct_def_from_type(ty)
                .and_then(|def| self.nominals.structs.get(&def))
                .and_then(|info| info.fields.get(name))
                .is_some_and(|field| field.modifier == Some(radix_syntax::FieldModifier::Let));
            if !immutable_record_field && !immutable_struct_field {
                return false;
            }
            let Some(next) = self.try_genus_field_type(ty, *name) else {
                return false;
            };
            ty = next;
        }
        true
    }

    /// Drop every persistent field fact and every non-immutable branch-local
    /// field fact: a potentially writing call or projected store can mutate any
    /// mutable field path and ends post-guard/assert field narrowings.
    pub fn kill_persistent_field_facts(&mut self) {
        for key in self.flow.persistent_field_facts.keys() {
            self.flow.field_facts.remove(key);
        }
        self.flow.persistent_field_facts.clear();
        let keys: Vec<(DefId, Vec<Symbol>)> = self.flow.field_facts.keys().cloned().collect();
        for key in keys {
            if !self.field_path_is_persistently_immutable(key.0, &key.1) {
                self.flow.field_facts.remove(&key);
            }
        }
    }

    /// Remove both branch-local and persistent field facts rooted at a
    /// binding: a store into the root re-points the whole place.
    fn drop_field_facts_rooted_at(&mut self, root: DefId) {
        self.flow.field_facts.retain(|(base, _), _| *base != root);
        self.flow
            .persistent_field_facts
            .retain(|(base, _), _| *base != root);
    }

    /// Warn when a type-test target is absent from a union-like operand.
    ///
    /// Expands options and enum variants as well as stored unions. A matching
    /// member or a type with no union-like expansion produces no diagnostic;
    /// otherwise appends `type_test_member_absent` at `span` with displayed
    /// `type` and `union` arguments. The test's polarity is not an input, so
    /// this also diagnoses negative tests that are statically true.
    ///
    /// Does not alter the operand, choose branch facts, or reject the program
    /// by itself. Member expansion may intern enum-variant types.
    pub fn warn_dead_type_test(
        &mut self,
        operand_ty: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) {
        let Some(members) = self.union_members_of(operand_ty) else {
            return;
        };
        let target = self.resolve_inferred_type(target);
        let target_members = self.type_check_target_members(target);
        if target_members.iter().copied().any(|wanted| {
            members
                .iter()
                .copied()
                .any(|candidate| self.member_type_equals(candidate, wanted))
        }) {
            return;
        }
        let member_display = if target_members.len() > 1 {
            target_members
                .iter()
                .map(|candidate| self.display_union_constituent(*candidate))
                .collect::<Vec<_>>()
                .join(" ∪ ")
        } else {
            self.display_union_constituent(target)
        };
        let operand_display = members
            .iter()
            .map(|candidate| self.display_union_constituent(*candidate))
            .collect::<Vec<_>>()
            .join(" ∪ ");
        self.push_warning(
            WarningKind::TypeTestMemberAbsent,
            radix_diagnostics::DiagnosticId::WarnTypeTestMemberAbsent023,
            span,
            &[("type", member_display), ("union", operand_display)],
        );
    }

    /// Expand a type-check RHS into its tested constituent types.
    ///
    /// Follows aliases, access wrappers, unions, and options (`T ∪ none`)
    /// recursively while keeping nominal types (including enums) intact as
    /// single tested members.
    fn type_check_target_members(&mut self, ty: TypeId) -> Vec<TypeId> {
        let mut out = Vec::new();
        self.collect_type_check_target_members(ty, 0, &mut out);
        out
    }

    fn collect_type_check_target_members(&mut self, ty: TypeId, depth: u8, out: &mut Vec<TypeId>) {
        if depth >= 8 {
            if !out
                .iter()
                .any(|existing| self.member_type_equals(*existing, ty))
            {
                out.push(ty);
            }
            return;
        }
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved).clone() {
            Type::Alias(_, inner) | Type::Ref(_, inner) => {
                self.collect_type_check_target_members(inner, depth + 1, out);
            }
            Type::Union(members) => {
                for member in members {
                    self.collect_type_check_target_members(member, depth + 1, out);
                }
            }
            Type::Option(inner) => {
                self.collect_type_check_target_members(inner, depth + 1, out);
                let nihil = self.types.primitive(Primitive::None);
                if !out
                    .iter()
                    .any(|existing| self.member_type_equals(*existing, nihil))
                {
                    out.push(nihil);
                }
            }
            _ => {
                if !out
                    .iter()
                    .any(|existing| self.member_type_equals(*existing, resolved))
                {
                    out.push(resolved);
                }
            }
        }
    }

    /// Re-intern a non-empty subset of union constituents in canonical form,
    /// matching `lower_union_type` (`Option` for nullable subsets, single type
    /// for singletons, `Union` for multi-member non-nullable subsets).
    fn collapse_union_members(&mut self, members: Vec<TypeId>) -> Option<TypeId> {
        let nihil = self.types.primitive(Primitive::None);
        let mut had_nihil = false;
        let mut non_nil = Vec::with_capacity(members.len());
        for member in members {
            if self.member_type_equals(member, nihil) {
                had_nihil = true;
            } else {
                non_nil.push(member);
            }
        }
        non_nil
            .sort_by_key(|candidate| (self.types.union_member_sort_key(*candidate).0, candidate.0));
        non_nil.dedup_by(|a, b| self.member_type_equals(*a, *b));
        match (non_nil.len(), had_nihil) {
            (0, false) => None,
            (0, true) => Some(nihil),
            (1, false) => Some(non_nil.remove(0)),
            (1, true) => Some(self.types.option(non_nil.remove(0))),
            (_, false) => Some(self.types.intern(Type::Union(non_nil))),
            (_, true) => {
                let inner = self.types.intern(Type::Union(non_nil));
                Some(self.types.option(inner))
            }
        }
    }

    /// Compare member types after following outer aliases and substitutions.
    ///
    /// Arena identity is the fast path; structural equality is the fallback.
    /// Both IDs must belong to this checker. This does not unify holes, report
    /// a mismatch, or compare assignability; resolution may compress existing
    /// substitution paths through interior mutability.
    pub fn member_type_equals(&self, lhs: TypeId, rhs: TypeId) -> bool {
        let lhs = self.resolve_inferred_type(lhs);
        let rhs = self.resolve_inferred_type(rhs);
        lhs == rhs || self.types.equals(lhs, rhs)
    }

    /// Peel one member from a union type, when the type is representable as a
    /// member-test narrowing.
    ///
    /// `Option(T)` narrows to `T` only for the implicit `nihil` member; a
    /// union narrows to the union of its remaining members (collapsed to the
    /// single member when only one remains). Types with no such layer — and
    /// the degenerate union that is entirely the peeled member, which has
    /// nothing left to narrow to — return `None` so callers leave the binding
    /// unchanged.
    fn peel_member_type(&mut self, ty: TypeId, member: TypeId) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(ty);
        if let Type::Option(inner) = self.types.get(resolved) {
            // Only the implicit `nihil` member peels an `Option` layer.
            let nihil = self.types.primitive(Primitive::None);
            let member = self.resolve_inferred_type(member);
            return (self.types.equals(member, nihil) || member == nihil).then_some(*inner);
        }
        let mut remaining: Vec<TypeId> = self
            .union_members_of(resolved)?
            .into_iter()
            .filter(|candidate| !self.member_type_equals(*candidate, member))
            .collect();
        match remaining.len() {
            0 => None,
            1 => Some(remaining.remove(0)),
            // Two or more survivors stay a union; the slice-shape match is
            // total over 0/1/n≥2 members, so no domain variant is dropped.
            _ => {
                remaining.sort_unstable_by_key(|candidate| candidate.0);
                Some(self.types.intern(Type::Union(remaining)))
            }
        }
    }

    /// Check a branch under ordered facts and capture its outgoing edge state.
    ///
    /// `expected` hints the tail only; an absent tail yields `vacuum`. The
    /// returned snapshot is taken before assert-frame and lexical cleanup so
    /// nested joins and assertions are observable by the enclosing join. Its
    /// assignment set includes every syntactic bare-binding store in the body.
    /// Branch-local bindings can appear in the snapshot; the outer join's
    /// application filters them against incoming bindings.
    ///
    /// This mirrors `check_block` rather than calling it because ordinary
    /// cleanup would discard precisely the facts the join needs to observe.
    /// Entry intervals and saved binding overrides are restored afterward;
    /// field entries installed for this branch are removed, not snapshotted,
    /// and persistent field facts armed inside die with the branch while
    /// ones killed inside stay dead.
    /// Diagnostics and HIR/inference changes are retained. The caller owns
    /// the surrounding flow snapshot and any active error sink.
    fn check_block_with_refinement(
        &mut self,
        block: &mut HirBlock,
        expected: Option<TypeId>,
        refine: Facts,
    ) -> (TypeId, FlowEdgeState, Option<super::flow_range::IntRange>) {
        let mut saved: Vec<(DefId, Option<BindingInfo>)> = Vec::new();
        // Interval facts are scoped to the branch the same way: whatever the
        // block establishes or kills is captured in `state` below, and the
        // entry facts return at block exit. Field facts (branch-local and
        // persistent) armed inside the branch die with it, and ones killed
        // inside (a writing call or store in the branch) stay dead: only entry
        // keys still alive return to their entry types.
        let ranges_at_entry = self.flow.range_flow.snapshot();
        let field_at_entry = self.flow.field_facts.clone();
        let persistent_at_entry = self.flow.persistent_field_facts.clone();
        for (key, value) in refine {
            self.assume_range_fact(&key, &value);
            let Some(ty) = value.ty else { continue };
            match key {
                // A binding fact overrides the visible binding for the branch
                // body; the incoming binding returns when the scope ends.
                FactKey::Binding(def_id) => {
                    saved.push((def_id, self.override_binding(def_id, ty)));
                }
                // A field fact is visible only inside the branch body: it is
                // inserted here and restored/removed at block exit, so it never
                // reaches the branch join or the implicit fallthrough.
                FactKey::Field { base, path } => {
                    self.flow.field_facts.insert((base, path), ty);
                }
                FactKey::EqualLengths { .. }
                | FactKey::LengthAtLeast { .. }
                | FactKey::MinLength { .. }
                | FactKey::EqualCounts { .. } => {}
            }
        }

        self.push_scope();
        self.push_assert_refinement_frame();
        for stmt in &mut block.statements {
            self.check_stmt(stmt);
        }
        let ty = if let Some(expr) = &mut block.expr {
            self.check_expr_with_expected(expr, expected)
        } else {
            self.vacuum_type()
        };
        let ty = self.normal_block_type(block, ty);
        let tail_range = block
            .expr
            .as_deref()
            .filter(|tail| self.is_integer_expr(tail))
            .map(|tail| self.range_of_expr(tail));
        let mut state = self.capture_flow_edge_state();
        state.mark_all_invalidated(assignment_targets_in_block(block));
        self.pop_assert_refinement_frame();
        self.pop_scope();
        self.flow.range_flow.restore(&ranges_at_entry);
        self.restore_field_facts_at_block_exit(&field_at_entry, &persistent_at_entry);

        for (def_id, original) in saved.into_iter().rev() {
            if let Some(original) = original {
                self.restore_binding(def_id, original);
            }
        }
        (ty, state, tail_range)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_if_expr_symbolic_range(
        &mut self,
        expr_id: radix_hir::HirId,
        incoming: &FlowEdgeState,
        eligible: bool,
        then_branch: (
            bool,
            Option<&HirExpression>,
            Option<super::flow_range::IntRange>,
            &FlowEdgeState,
        ),
        else_branch: (
            bool,
            Option<&HirExpression>,
            Option<super::flow_range::IntRange>,
            &FlowEdgeState,
        ),
        span: Span,
    ) {
        self.store_state.flow_symbolic_expr_ranges.remove(&expr_id);
        if !eligible {
            self.fact_warnings.remove_pending_when(expr_id);
            return;
        }
        let (then_diverges, then_expr, then_range, then_state) = then_branch;
        let (else_diverges, else_expr, else_range, else_state) = else_branch;
        let joined = match (then_diverges, else_diverges) {
            (false, false) => {
                if let (Some(tr), Some(er)) = (then_range.as_ref(), else_range.as_ref()) {
                    RangeSnapshot::hull_with_edges(
                        &[(tr, &then_state.ranges), (er, &else_state.ranges)],
                        &|def_id| self.declared_binding_lo(def_id),
                    )
                } else {
                    None
                }
            }
            (false, true) => then_range.clone(),
            (true, false) => else_range.clone(),
            (true, true) => None,
        };
        if !then_diverges && !else_diverges {
            let sanitized_for_warn = joined.clone().map(|j| {
                super::flow_range_produce::filter_range_subjects(j, |def_id| {
                    incoming.bindings.contains_key(&def_id)
                        || self.fn_scope.size_params.contains_def(def_id)
                        || self.const_values.consts.contains_key(&def_id)
                        || self
                            .resolver
                            .get_symbol(def_id)
                            .is_some_and(|sym| sym.kind == crate::SymbolKind::IndexParam)
                })
            });
            self.record_when_merge_fact_degradation(
                expr_id,
                then_expr,
                else_expr,
                then_range.as_ref(),
                else_range.as_ref(),
                sanitized_for_warn.as_ref(),
                span,
            );
        }
        let Some(joined) = joined else {
            return;
        };
        // WHY: a branch block may return or bind a block-local `let`; strip any
        // `DefId` not visible before the `if`/`when` so branch-local names never escape.
        let sanitized = super::flow_range_produce::filter_range_subjects(joined, |def_id| {
            incoming.bindings.contains_key(&def_id)
                || self.fn_scope.size_params.contains_def(def_id)
                || self.const_values.consts.contains_key(&def_id)
                || self
                    .resolver
                    .get_symbol(def_id)
                    .is_some_and(|sym| sym.kind == crate::SymbolKind::IndexParam)
        });
        if !sanitized.is_unbounded() {
            self.store_state
                .flow_symbolic_expr_ranges
                .insert(expr_id, sanitized);
        }
    }

    /// Check a loop body without a condition-derived entry refinement.
    ///
    /// Before the first iteration, drops binding facts for every bare binding
    /// syntactically assigned anywhere in the body. Calls and projected stores
    /// also invalidate mutable-source interval knowledge, except recognized
    /// read-only intrinsic calls. Untouched binding facts remain available;
    /// this is a syntactic entry policy, not fixed-point iteration.
    ///
    /// Checks the block without an expected type and discards its value.
    /// Restores the interval snapshot taken after entry invalidation, so bounds
    /// learned only inside the body do not reach the continuation. Lexical and
    /// assertion cleanup belongs to `check_block`; diagnostics are retained.
    pub fn check_loop_block(&mut self, block: &mut HirBlock) {
        let touched = assignment_targets_in_block(block);
        for def_id in touched {
            self.invalidate_flow_fact(def_id);
        }
        self.kill_ranges_for_loop_effects(block);
        // The loop can be left from the top, or from any `break`, so what the
        // body establishes does not hold after it: the continuation resumes
        // from the facts that survived the loop-entry kills.
        let at_entry = self.flow.range_flow.snapshot();
        self.check_block(block, None);
        self.flow.range_flow.restore(&at_entry);
    }

    /// Check a loop body with optional first-class `until` (`donec`) and `if` (`si`)
    /// head guards.
    ///
    /// Runs loop-entry flow invalidation across `until`, `filter`, and `block`
    /// before checking `until`, then seeds `¬until` into `flow_range` and type
    /// narrowing for `filter` and body entry, and `filter` into `flow_range` and
    /// type narrowing for body entry.
    pub fn check_loop_block_guarded(
        &mut self,
        guard_prelude_len: usize,
        guard: Option<&mut radix_hir::HirLoopGuard>,
        filter: Option<&mut HirExpression>,
        block: &mut HirBlock,
    ) {
        if guard.is_none() && filter.is_none() {
            self.check_loop_block(block);
            return;
        }
        let mut touched = assignment_targets_in_block(block);
        if let Some(guard) = guard.as_deref() {
            touched.extend(assignment_targets_in_expr(&guard.cond).targets);
        }
        if let Some(filter_expr) = filter.as_deref() {
            touched.extend(assignment_targets_in_expr(filter_expr).targets);
        }
        for def_id in touched {
            self.invalidate_flow_fact(def_id);
        }
        self.kill_ranges_for_loop_effects_guarded(
            guard.as_deref().map(|g| &*g.cond),
            filter.as_deref(),
            block,
        );
        // Facts armed before the loop do not survive re-entry: the body runs
        // again after its own effects, which the kill above already ended.
        let field_at_entry = self.flow.field_facts.clone();
        let persistent_at_entry = self.flow.persistent_field_facts.clone();
        // The frame captures the post-kill entry: loop kills decide what the
        // continuation resumes from, and the pop restores bindings and
        // intervals atomically after the body, guard, and filter are checked.
        let incoming = self.capture_flow_edge_state();
        self.remember_flow_bases(&incoming);
        let mut frame = self.capture_flow_frame();
        frame.set_ranges(self.flow.range_flow.snapshot());
        self.with_captured_flow_frame(frame, |tc| {
            let mut saved: Vec<(DefId, Option<BindingInfo>)> = Vec::new();

            tc.push_scope();
            tc.push_assert_refinement_frame();

            let prelude_end = guard_prelude_len.min(block.statements.len());
            for stmt in &mut block.statements[..prelude_end] {
                tc.check_stmt(stmt);
            }

            if let Some(guard) = guard {
                tc.check_condition(&mut guard.cond);
                let (true_facts, false_facts) = tc.condition_refinement(&guard.cond);
                let entry_facts = match guard.polarity {
                    radix_hir::HirLoopGuardPolarity::While => true_facts,
                    radix_hir::HirLoopGuardPolarity::Until => false_facts,
                };
                for (key, value) in entry_facts {
                    tc.assume_range_fact(&key, &value);
                    let Some(ty) = value.ty else { continue };
                    match key {
                        FactKey::Binding(def_id) => {
                            saved.push((def_id, tc.override_binding(def_id, ty)));
                        }
                        FactKey::Field { base, path } => {
                            tc.flow.field_facts.insert((base, path), ty);
                        }
                        FactKey::EqualLengths { .. }
                        | FactKey::LengthAtLeast { .. }
                        | FactKey::MinLength { .. }
                        | FactKey::EqualCounts { .. } => {}
                    }
                }
            }
            if let Some(filter_expr) = filter {
                tc.with_query_predicate_context(true, |tc| tc.check_condition(filter_expr));
                let (true_facts, _) = tc.condition_refinement(filter_expr);
                for (key, value) in true_facts {
                    tc.assume_range_fact(&key, &value);
                    let Some(ty) = value.ty else { continue };
                    match key {
                        FactKey::Binding(def_id) => {
                            saved.push((def_id, tc.override_binding(def_id, ty)));
                        }
                        FactKey::Field { base, path } => {
                            tc.flow.field_facts.insert((base, path), ty);
                        }
                        FactKey::EqualLengths { .. }
                        | FactKey::LengthAtLeast { .. }
                        | FactKey::MinLength { .. }
                        | FactKey::EqualCounts { .. } => {}
                    }
                }
            }

            for stmt in &mut block.statements[prelude_end..] {
                tc.check_stmt(stmt);
            }
            if let Some(expr) = &mut block.expr {
                tc.check_expr(expr);
            }

            tc.pop_assert_refinement_frame();
            for (def_id, original) in saved.into_iter().rev() {
                if let Some(original) = original {
                    tc.restore_binding(def_id, original);
                }
            }
            tc.pop_scope();
        });
        // Facts armed before the loop do not survive re-entry once the body
        // can write (the entry kill above already ended them), and a body
        // store into a root ends armed facts for the continuation too: only
        // entry keys still alive return to their entry types.
        self.restore_field_facts_at_block_exit(&field_at_entry, &persistent_at_entry);
    }

    /// Capture the visible edge state as pure join-ready data.
    ///
    /// Assignment marks start empty; the branch checker adds its store
    /// inventory after the body is checked. Scope ownership, field facts,
    /// assertion undo frames, and flow bases are not included: this is an
    /// edge observation, not a full checker rollback.
    fn capture_flow_edge_state(&self) -> FlowEdgeState {
        FlowEdgeState::capture(
            self.scopes.shadow().clone(),
            self.flow.range_flow.snapshot(),
        )
    }

    /// Capture the branch-edge entry frame (visible bindings and intervals).
    fn capture_flow_frame(&self) -> FlowEdgeFrame {
        FlowEdgeFrame::capture(
            self.scopes.shadow().clone(),
            self.flow.range_flow.snapshot(),
        )
    }

    /// Run `body` inside a freshly captured edge frame.
    ///
    /// The pop restores the captured bindings (shadow map and nearest owning
    /// scopes) and intervals in one step on every exit path, so a branch body
    /// cannot leak its facts into the following code.
    fn with_flow_frame<T>(&mut self, body: impl FnOnce(&mut Self) -> T) -> T {
        let frame = self.capture_flow_frame();
        self.with_captured_flow_frame(frame, body)
    }

    /// Run `body` inside the given (possibly range-patched) edge frame and
    /// restore the captured edge atomically afterward.
    fn with_captured_flow_frame<T>(
        &mut self,
        frame: FlowEdgeFrame,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let result = body(self);
        frame.restore_scopes(&mut self.scopes);
        self.flow.range_flow.restore(frame.ranges());
        result
    }

    /// Save a base for each visible binding that has no base recorded yet.
    ///
    /// Prefer the latest saved assertion override when one exists, otherwise
    /// use the incoming binding. Existing entries are never overwritten, so a
    /// later nested join cannot redefine the base used by store invalidation.
    fn remember_flow_bases(&mut self, state: &FlowEdgeState) {
        for (&def_id, &info) in &state.bindings {
            if self.flow.flow_bases.contains_key(&def_id) {
                continue;
            }
            let saved = self.saved_assert_refinement(def_id);
            self.flow.flow_bases.insert(def_id, saved.unwrap_or(info));
        }
    }

    /// Apply joined intervals and changed types for incoming bindings only.
    ///
    /// Types use alias-transparent member equality; unchanged bindings and
    /// branch-local definitions are skipped. Other `BindingInfo` properties
    /// alone do not trigger an update. The caller has restored incoming state
    /// before this overlay is installed in the current lexical scope.
    fn apply_flow_state(&mut self, incoming: &FlowEdgeState, joined: &FlowEdgeState) {
        self.flow.range_flow.restore(&joined.ranges);
        for (&def_id, &info) in &joined.bindings {
            let Some(before) = incoming.bindings.get(&def_id) else {
                continue;
            };
            if !self.member_type_equals(before.ty, info.ty) {
                self.set_current_binding(def_id, info);
            }
        }
    }

    /// Merge snapshots selected by the caller as normally continuing edges.
    ///
    /// No edges returns `incoming` unchanged. One edge supplies its state,
    /// except assigned bindings reset to recorded bases. With multiple edges,
    /// any assignment also resets that binding to its base (or incoming type).
    /// An unassigned binding is considered for narrowing only if every edge
    /// differs from its incoming type. Member sets are intersected: a singleton
    /// selects that member, otherwise identical edge types can be retained;
    /// all other cases keep the incoming type. No new intersection type is
    /// constructed. This policy is distinct from joining expression values.
    ///
    /// The per-binding decision runs in the pure [`join_binding_fact`] kernel
    /// and is matched exhaustively here; interval facts join independently by
    /// hull through `range_flow.join`, which also handles mutation versions.
    /// Field facts are absent from snapshots. Callers, not this helper, decide
    /// which edges diverge. Member expansion can intern types; this helper
    /// does not append diagnostics.
    fn join_flow_states(
        &mut self,
        incoming: &FlowEdgeState,
        states: &[&FlowEdgeState],
    ) -> FlowEdgeState {
        let Some(first) = states.first() else {
            return incoming.clone();
        };
        // Interval facts join by hull, independently of the type facts below.
        let edge_ranges: Vec<&RangeSnapshot> = states.iter().map(|state| &state.ranges).collect();
        let fn_scope = &self.fn_scope;
        let scopes = &self.scopes;
        let types: &super::TypeTable = self.types;
        let infer = &self.infer;
        let nominals = &self.nominals;
        let resolver = &self.resolver;
        let ranges = self.flow.range_flow.join_with_binding_floor(
            &incoming.ranges,
            &edge_ranges,
            |def_id| {
                super::flow_range_produce::declared_binding_lo_fields(
                    fn_scope, scopes, types, infer, nominals, resolver, def_id,
                )
            },
        );
        if states.len() == 1 {
            // One normal edge: its own state is the join. Only bindings it
            // assigned fall back to the declared base, since the refined fact
            // may predate the store.
            let mut joined = (*first).clone();
            joined.bindings =
                join_single_edge_bindings(joined.bindings, &joined.invalidated, |def_id| {
                    self.flow.flow_bases.get(def_id).copied()
                });
            joined.ranges = ranges;
            return joined;
        }
        let mut joined = incoming.clone();
        joined.ranges = ranges;
        for (&def_id, &before) in &incoming.bindings {
            let candidate_present = first.bindings.contains_key(&def_id);
            if !candidate_present {
                continue;
            }
            let any_assigned = states
                .iter()
                .any(|state| state.invalidated.contains(&def_id));
            // Kill invalidation is decided before the narrowing gate: a store
            // on any continuing edge re-points the binding even when another
            // edge retains the incoming type, so the gate must not skip the
            // kernel for an assigned binding. The kernel never reads member
            // sets on the kill path, so assigned bindings skip expansion.
            let reaches_narrowing = states.iter().all(|state| {
                state
                    .bindings
                    .get(&def_id)
                    .is_some_and(|info| !self.member_type_equals(before.ty, info.ty))
            });
            if !any_assigned && !reaches_narrowing {
                continue;
            }
            // Expand member sets in edge order; on the narrowing path every
            // edge carries a fact, so the prepared inputs are complete. The
            // kill path carries bare facts and empty member sets.
            let edges: Vec<JoinEdgeFact> = states
                .iter()
                .map(|state| {
                    let fact = state.bindings.get(&def_id).copied();
                    let members = if any_assigned {
                        Vec::new()
                    } else {
                        fact.map_or(Vec::new(), |info| self.flow_members(info.ty))
                    };
                    JoinEdgeFact { fact, members }
                })
                .collect();
            let base = self.flow.flow_bases.get(&def_id).copied();
            let outcome = join_binding_fact(
                before,
                &edges,
                base,
                any_assigned,
                |left, right| self.member_type_equals(left.ty, right.ty),
                |left, right| self.member_type_equals(*left, *right),
            );
            match outcome {
                BindingJoinOutcome::Keep | BindingJoinOutcome::ResetIncoming => {}
                BindingJoinOutcome::ResetBase(base) => {
                    joined.bindings.insert(def_id, base);
                }
                BindingJoinOutcome::Narrow(candidate, member) => {
                    let mut refined = candidate;
                    refined.ty = member;
                    joined.bindings.insert(def_id, refined);
                }
                BindingJoinOutcome::Agree(candidate) => {
                    joined.bindings.insert(def_id, candidate);
                }
            }
        }
        joined
    }

    /// Expand a flow type into union-like members, or its resolved singleton.
    ///
    /// Expansion includes options and enum variants and can intern variant
    /// types. An empty expansion remains empty; it is not replaced by the
    /// original type. The flow join selects members without constructing a meet.
    fn flow_members(&mut self, ty: TypeId) -> Vec<TypeId> {
        let resolved = self.resolve_inferred_type(ty);
        self.union_members_of(resolved)
            .unwrap_or_else(|| vec![resolved])
    }

    /// Capture an implicit fallthrough edge after applying its condition facts.
    ///
    /// No block is checked. Only binding types and binding-keyed intervals are
    /// applied; field keys do not enter the snapshot. The entry frame restores
    /// saved type overrides and the entry interval state atomically before
    /// returning the captured edge.
    fn state_with_refinement(&mut self, refine: Facts) -> FlowEdgeState {
        self.with_flow_frame(|tc| {
            for (key, value) in refine {
                tc.assume_range_fact(&key, &value);
                // Field facts are not carried on the implicit fallthrough edge:
                // only binding facts reach the edge state.
                let (FactKey::Binding(def_id), Some(ty)) = (key, value.ty) else {
                    continue;
                };
                tc.override_binding(def_id, ty);
            }
            tc.capture_flow_edge_state()
        })
    }

    /// Check the right operand of short-circuit `et` (`and`) or `aut` (`or`)
    /// under the left operand's taken (`assume_lhs_true == true`) or negated
    /// (`assume_lhs_true == false`) facts.
    ///
    /// `lhs` must already be checked at this flow point. Applies binding types,
    /// field-path narrowings, intervals, equal-length facts, and equal-count
    /// facts while `rhs` is checked without a type hint, then unwinds each
    /// assumption in reverse order. Kills performed inside `rhs` stay killed:
    /// bindings, field facts, and intervals are restored only when still equal
    /// to what this edge installed.
    pub(super) fn check_short_circuit_rhs_narrowed(
        &mut self,
        lhs: &HirExpression,
        rhs: &mut HirExpression,
        assume_lhs_true: bool,
    ) -> TypeId {
        let (then_facts, else_facts) = self.condition_refinement(lhs);
        let facts = if assume_lhs_true {
            then_facts
        } else {
            else_facts
        };
        let mut saved: Vec<(DefId, Option<BindingInfo>, TypeId)> = Vec::new();
        let mut field_saved: Vec<(DefId, Vec<Symbol>, Option<TypeId>, TypeId)> = Vec::new();
        let mut range_undo = Vec::new();
        let mut equal_length_undo = Vec::new();
        let mut length_at_least_undo = Vec::new();
        let mut equal_counts_undo = Vec::new();
        let mut min_length_undo = Vec::new();
        for (key, value) in facts {
            match key {
                FactKey::EqualLengths { left, right } => {
                    if let Some(pair) = self.flow.range_flow.assume_equal_length(left, right) {
                        equal_length_undo.push(pair);
                    }
                }
                FactKey::LengthAtLeast { source, floor } => {
                    if let Some(pair) = self.flow.range_flow.assume_length_at_least(source, floor) {
                        length_at_least_undo.push(pair);
                    }
                }
                FactKey::MinLength { source, min_len } => {
                    if let Some(undo) = self.flow.range_flow.assume_min_length(source, min_len) {
                        min_length_undo.push(undo);
                    }
                }
                FactKey::EqualCounts { left, right } => {
                    if let Some(pair) = self.flow.range_flow.assume_equal_counts(left, right) {
                        equal_counts_undo.push(pair);
                    }
                }
                FactKey::Binding(def_id) => {
                    if let Some(range) = &value.range {
                        let undo = self.flow.range_flow.assume(def_id, range);
                        range_undo.push((def_id, undo));
                    }
                    if let Some(ty) = value.ty {
                        saved.push((def_id, self.override_binding(def_id, ty), ty));
                    }
                }
                FactKey::Field { base, path } => {
                    if let Some(ty) = value.ty {
                        let prev = self.flow.field_facts.insert((base, path.clone()), ty);
                        field_saved.push((base, path, prev, ty));
                    }
                }
            }
        }
        let rhs_ty = self.check_expr(rhs);
        for (def_id, original, applied_ty) in saved.into_iter().rev() {
            if let Some(original) = original
                && self
                    .lookup_binding(def_id)
                    .is_some_and(|current| self.member_type_equals(current.ty, applied_ty))
            {
                self.restore_binding(def_id, original);
            }
        }
        for (base, path, prev, applied_ty) in field_saved.into_iter().rev() {
            let key = (base, path);
            if self.flow.field_facts.get(&key) != Some(&applied_ty) {
                continue;
            }
            if let Some(prev) = prev {
                self.flow.field_facts.insert(key, prev);
            } else {
                self.flow.field_facts.remove(&key);
            }
        }
        for pair in equal_length_undo.into_iter().rev() {
            self.flow.range_flow.retract_equal_length(pair);
        }
        for pair in length_at_least_undo.into_iter().rev() {
            self.flow.range_flow.retract_length_at_least(pair);
        }
        for pair in equal_counts_undo.into_iter().rev() {
            self.flow.range_flow.retract_equal_counts(&pair);
        }
        // The right operand may or may not have run, so a kill inside it
        // stays killed; only an interval it left untouched is taken back.
        for undo in min_length_undo.into_iter().rev() {
            self.flow.range_flow.retract_min_length(undo);
        }
        for (def_id, undo) in range_undo.into_iter().rev() {
            self.flow.range_flow.retract(def_id, undo);
        }
        rhs_ty
    }

    /// Find the most recent nonempty assertion undo entry for `def_id`.
    ///
    /// Searches inner frames and later overrides first. The saved value may
    /// itself be narrowed by an earlier assertion; it is not necessarily the
    /// declaration type. `None` means no frame holds a binding to restore.
    fn saved_assert_refinement(&self, def_id: DefId) -> Option<BindingInfo> {
        self.flow.assert_stack.saved_binding(def_id)
    }

    /// Invalidate a stored binding's intervals and restore its saved base type.
    ///
    /// Always removes its interval and dependent live-length bounds. If the
    /// binding is visible, restores `flow_bases`, the latest assertion undo
    /// entry, or the current binding, in that priority order, in every owning
    /// scope and the shadow map. Removes assertion undo entries and rooted
    /// field facts; later assertion-frame cleanup has no entry for this binding.
    /// A missing visible binding returns after interval invalidation.
    pub fn invalidate_flow_fact(&mut self, def_id: DefId) {
        // A store re-points the cell: its interval and every fact bounded by
        // its old live length are dead whether or not a type fact existed.
        self.flow.range_flow.drop_subject(def_id);
        self.invalidate_non_range_flow_fact(def_id);
    }

    fn invalidate_non_range_flow_fact(&mut self, def_id: DefId) {
        self.flow
            .assert_stack
            .retain_equal_lengths(|pair| pair.0.0 != def_id && pair.1.0 != def_id);
        self.flow
            .assert_stack
            .retain_length_at_least(|pair| pair.0.0 != def_id && pair.1.0 != def_id);
        self.flow
            .assert_stack
            .retain_min_lengths(|undo| undo.source() != def_id);
        let Some(current) = self.lookup_binding(def_id) else {
            return;
        };
        let original = self
            .flow
            .flow_bases
            .get(&def_id)
            .copied()
            .or_else(|| self.saved_assert_refinement(def_id))
            .unwrap_or(current);
        self.scopes.rewrite_owning_scopes(def_id, original);
        self.flow.assert_stack.invalidate_binding(def_id);
        // A store rooted at this binding re-points the whole place, so every
        // field fact rooted here is dropped too. Sibling-field facts go with
        // it: conservative over-invalidation, and sound.
        self.drop_field_facts_rooted_at(def_id);
    }

    /// Reinstall a binding type temporarily while checking a store's value.
    ///
    /// The assignment checker saves `info` before target invalidation because
    /// the value is evaluated before the store takes effect (`cur ← cur.next`
    /// can still read the narrowed cursor). Rewrites existing owning scopes
    /// and the shadow map, but does not restore intervals or field facts.
    /// The caller must invalidate the target again after checking the value.
    pub fn reinstate_flow_fact(&mut self, def_id: DefId, info: BindingInfo) {
        self.scopes.rewrite_owning_scopes(def_id, info);
    }

    /// Invalidate flow knowledge before an assignment target is typechecked.
    ///
    /// A bare path resets binding, field, and interval facts via
    /// `invalidate_flow_fact`. A field chain removes all field facts rooted at
    /// its base and kills mutable-source intervals, preserving the base type.
    /// Other projections kill mutable-source intervals only. This conservative
    /// alias handling does not validate writability or annotate the target;
    /// those operations remain the assignment checker's responsibility.
    pub fn invalidate_assignment_target(&mut self, target: &HirExpression) {
        // A bare-path store re-points the binding: its own fact and every
        // field fact rooted at it go. A field-chain store (`p.nomen ← v`)
        // drops every field fact rooted at the base (conservative across
        // sibling fields) but leaves the base's own fact: writing through a
        // narrowed `ref Node ∪ none cur` does not make `cur` none again.
        match field_path_key(target) {
            Some((base, path)) if path.is_empty() => self.invalidate_flow_fact(base),
            Some((base, _)) => {
                self.drop_field_facts_rooted_at(base);
                self.kill_mutable_source_ranges();
            }
            // An indexed or dereferenced place: a store through a projection
            // may reach any mutable source through an alias, and re-point what
            // a persistent field fact names.
            None => {
                self.kill_mutable_source_ranges();
                self.kill_persistent_field_facts();
            }
        }
    }

    /// Invalidate type facts for stores nested in an already-checked expression.
    ///
    /// The statement checker uses this after expression checking and assertion
    /// refinement. Bare stores reset their bindings; field-chain stores remove
    /// rooted field facts. Calls and projected stores already invalidate
    /// intervals at their checking sites, so the collected `kills_ranges` flag
    /// is deliberately not applied again here. Inc/dec statements use the
    /// direct assignment-target path rather than this expression traversal.
    pub fn invalidate_assignments_in_expr(&mut self, expr: &HirExpression) {
        let effects = assignment_targets_in_expr(expr);
        for def_id in effects.targets {
            self.invalidate_non_range_flow_fact(def_id);
        }
        // WHY: `check_assign` already invalidates/re-seeds bare integer targets and `check_if`
        // joins edge intervals cleanly. Only unjoined multi-arm/handler forms (`Match`,
        // `PolicyDispatch`, `Handled`) need post-hoc `range_flow` invalidation here.
        for def_id in unjoined_range_targets_in_expr(expr) {
            self.flow.range_flow.drop_subject(def_id);
        }
        for base in effects.field_roots {
            self.drop_field_facts_rooted_at(base);
        }
        // Calls and projected stores were already killed where they were
        // checked (`kills_ranges` serves the loop-entry scan only).
    }

    /// Kill mutable subjects' interval facts and mutable/list length dependencies.
    ///
    /// Called for potentially writing calls, intrinsics, and aliased stores.
    /// Immutable subjects can retain independent constant or fixed-axis bounds,
    /// but even an immutable list binding can name contents mutated through
    /// another alias. Live-length sources are classified separately for that
    /// reason. Missing bindings count as mutable, losing precision rather than
    /// preserving an unestablished proof. Type and field facts are not changed.
    pub fn kill_mutable_source_ranges(&mut self) {
        // A list bounding a fact may be the very object a `mut` name writes
        // (`let xs ← ys`, an unmarked parameter beside a `mut` one, a field or
        // element read), so every list source is killed, `let` or not. Only the
        // sources some fact names matter, so the type is read for those.
        let lists: Vec<DefId> = self
            .flow
            .range_flow
            .live_length_sources()
            .into_iter()
            .filter(|source| self.is_list_source(*source))
            .collect();
        let shadow = self.scopes.shadow();
        let size_params = self.fn_scope.size_params.defs();
        let resolver = &self.resolver;
        let const_texts = &self.const_values.const_text_lengths;
        self.flow.range_flow.kill_mutable_sources(
            |def_id| {
                !size_params.contains(&def_id)
                    && !const_texts.contains_key(&def_id)
                    && !resolver
                        .get_symbol(def_id)
                        .is_some_and(|sym| sym.kind == crate::SymbolKind::IndexParam)
                    && shadow.get(&def_id).is_none_or(|info| info.mutable)
            },
            |def_id| lists.contains(&def_id),
        );
    }

    /// Conservatively classify a live-length source as potentially list-backed.
    ///
    /// Despite the name, this is not a positive list-type test: every visible
    /// non-text type, and every missing binding, returns true. Text is exempt
    /// because its contents are not changed in place. Resolution and access
    /// marker peeling happen before the text-family predicate.
    fn is_list_source(&self, def_id: DefId) -> bool {
        if self.const_values.const_text_lengths.contains_key(&def_id) {
            return false;
        }
        let Some(binding) = self.lookup_binding(def_id) else {
            return true;
        };
        let peeled = self
            .types
            .peel_access_marker(self.resolve_inferred_type(binding.ty))
            .1;
        !self.is_text_family(peeled)
    }

    /// Loop-entry policy for interval facts: a body that can write a mutable
    /// source (any call or projected store) may do so before the next
    /// iteration reads a fact established before the loop, so those facts do
    /// not enter the loop. Bindings the body rebinds directly are dropped by
    /// the existing per-binding policy.
    fn kill_ranges_for_loop_effects(&mut self, block: &HirBlock) {
        self.kill_ranges_for_loop_effects_guarded(None, None, block);
    }

    fn kill_ranges_for_loop_effects_guarded(
        &mut self,
        guard_cond: Option<&HirExpression>,
        filter: Option<&HirExpression>,
        block: &HirBlock,
    ) {
        let read_only_call = |callee: &HirExpression, args: &[HirCallArg]| {
            self.is_read_only_surface_call(callee, args)
        };
        let read_only_method = |receiver: &HirExpression, name: Symbol, args: &[HirCallArg]| {
            // The body has not been checked yet, so method names are still reader surfaces.
            self.is_read_only_surface_method_call(receiver, name, args)
        };
        let mut collector =
            AssignmentTargetCollector::with_read_only(&read_only_call, &read_only_method);
        if let Some(guard_cond) = guard_cond {
            collector.visit_expr(guard_cond);
        }
        if let Some(filter) = filter {
            collector.visit_expr(filter);
        }
        collector.visit_block(block);
        let kills = collector.kills_ranges;
        let field_roots = collector.field_roots;
        for base in field_roots {
            self.drop_field_facts_rooted_at(base);
        }
        if kills {
            self.kill_persistent_field_facts();
            self.kill_mutable_source_ranges();
        }
    }

    /// Apply a fact's interval half and return the binding plus an undo record.
    ///
    /// Field keys and values without intervals yield `None` without mutation.
    /// The undo is for conditional `range_flow.retract`, not an unconditional
    /// rollback: it must not resurrect knowledge killed by intervening effects.
    fn assume_range_fact(
        &mut self,
        key: &FactKey,
        value: &FactValue,
    ) -> Option<(DefId, super::flow_range::RangeUndo)> {
        if let FactKey::EqualLengths { left, right } = key {
            self.flow.range_flow.assume_equal_length(*left, *right);
            return None;
        }
        if let FactKey::LengthAtLeast { source, floor } = key {
            self.flow.range_flow.assume_length_at_least(*source, *floor);
            return None;
        }
        if let FactKey::MinLength { source, min_len } = key {
            self.flow.range_flow.assume_min_length(*source, *min_len);
            return None;
        }
        if let FactKey::EqualCounts { left, right } = key {
            self.flow
                .range_flow
                .assume_equal_counts(left.clone(), right.clone());
            return None;
        }
        let (FactKey::Binding(def_id), Some(range)) = (key, &value.range) else {
            return None;
        };
        Some((*def_id, self.flow.range_flow.assume(*def_id, range)))
    }

    /// Install a persistent join result in the current statement's scope.
    ///
    /// Using the innermost scope, not the binding's declaration scope, keeps
    /// this continuation fact visible to following statements without making
    /// it survive the enclosing block's lexical cleanup.
    fn set_current_binding(&mut self, def_id: DefId, info: BindingInfo) {
        self.scopes.set_current(def_id, info);
    }

    /// Temporarily replace a visible binding's type, preserving its other facts.
    ///
    /// Returns the original `BindingInfo` for exact restoration, or `None`
    /// without mutation if the binding is absent. Writes the current scope and
    /// shadow map so nested blocks see the override. Callers must have an
    /// active lexical scope and undo multiple overrides in reverse order.
    fn override_binding(&mut self, def_id: DefId, ty: TypeId) -> Option<BindingInfo> {
        self.scopes
            .override_visible(def_id, |original| BindingInfo { ty, ..original })
    }

    /// Restore a saved binding in the current scope and nearest-binding map.
    ///
    /// Pair with `override_binding` in reverse order after nested scopes have
    /// closed; this does not search for the original owning scope.
    fn restore_binding(&mut self, def_id: DefId, original: BindingInfo) {
        self.scopes.set_current(def_id, original);
    }

    /// Open an empty assertion-undo frame for the block about to be checked.
    ///
    /// The block checker pairs this with `pop_assert_refinement_frame` before
    /// popping the same lexical scope. Binding-type overrides, intervals, and
    /// equal-length/equal-count assertions are saved for reverse unwinding; field facts are
    /// not installed by assertions. Opening a frame does not itself change any
    /// visible type or diagnose anything.
    pub fn push_assert_refinement_frame(&mut self) {
        self.flow.assert_stack.push_frame();
    }

    /// Close the innermost assertion frame and restore its saved bindings and intervals.
    ///
    /// Restoration is in reverse registration order so repeated assertions on
    /// one binding unwind correctly. Entries removed by assignment invalidation
    /// stay removed. With no open frame this is a no-op. Call before popping
    /// the lexical scope in which the overrides were installed; no diagnostics
    /// or HIR changes are undone.
    pub fn pop_assert_refinement_frame(&mut self) {
        if let Some(frame) = self.flow.assert_stack.pop_frame() {
            for (def_id, saved) in frame.bindings.into_iter().rev() {
                if let Some(original) = saved {
                    self.restore_binding(def_id, original);
                }
            }
            for pair in frame.equal_lengths.into_iter().rev() {
                self.flow.range_flow.retract_equal_length(pair);
            }
            for pair in frame.length_at_least.into_iter().rev() {
                self.flow.range_flow.retract_length_at_least(pair);
            }
            for undo in frame.min_lengths.into_iter().rev() {
                self.flow.range_flow.retract_min_length(undo);
            }
            for pair in frame.equal_counts.into_iter().rev() {
                self.flow.range_flow.retract_equal_counts(&pair);
            }
            for (def_id, undo) in frame.ranges.into_iter().rev() {
                self.flow.range_flow.retract(def_id, undo);
            }
        }
    }

    /// Whether `cond` contains no writing calls or stores that would
    /// invalidate field facts derived from it.
    fn condition_allows_field_facts(&self, cond: &HirExpression) -> bool {
        let read_only_call = |_callee: &HirExpression, _args: &[HirCallArg]| false;
        let read_only_method = |receiver: &HirExpression, name: Symbol, args: &[HirCallArg]| {
            self.is_read_only_intrinsic_call(receiver, name, args.len())
        };
        let mut effects =
            AssignmentTargetCollector::with_read_only(&read_only_call, &read_only_method);
        effects.visit_expr(cond);
        !effects.kills_ranges && effects.targets.is_empty() && effects.field_roots.is_empty()
    }

    /// Apply an already-checked assertion's taken facts to the rest of its block.
    ///
    /// A failed `adfirma` does not continue normally, so its taken-edge type,
    /// field-path, interval, and equal-length/equal-count facts guide subsequent
    /// statements. The statement checker invokes this after checking the
    /// expression and before nested-store invalidation. This helper does not
    /// check the condition again or test whether checking produced diagnostics.
    ///
    /// Non-assertion expressions and calls without an open assertion frame
    /// produce no override. Binding type, interval, and equal-length halves are
    /// saved for reverse restoration on block exit; field-path facts enter the
    /// block-scoped persistent field table when the condition itself contains no
    /// writing call or store, and are cleaned up at block exit or on invalidation.
    pub fn apply_assert_refinement(&mut self, expr: &HirExpression) {
        let HirExpressionKind::Assert(cond, _) = &expr.kind else {
            return;
        };
        let facts = self.condition_refinement(cond).0;
        if self.flow.assert_stack.is_empty() {
            return;
        }
        if self.condition_allows_field_facts(cond) {
            for (key, value) in &facts {
                if let (FactKey::Field { base, path }, Some(ty)) = (key, value.ty) {
                    self.install_persistent_field_fact(*base, path.clone(), ty);
                }
            }
        }
        self.apply_block_continuation_facts(facts);
    }

    /// Install binding-type, interval, equal-length, and equal-count facts for
    /// the rest of the innermost open block, registering each undo entry in the
    /// active assertion-refinement frame so block exit unwinds them cleanly.
    fn apply_block_continuation_facts(&mut self, facts: Facts) {
        if self.flow.assert_stack.is_empty() {
            return;
        }
        for (key, value) in facts {
            match &key {
                FactKey::EqualLengths { left, right } => {
                    if let Some(pair) = self.flow.range_flow.assume_equal_length(*left, *right) {
                        self.flow.assert_stack.record_equal_length_undo(pair);
                    }
                }
                FactKey::LengthAtLeast { source, floor } => {
                    if let Some(pair) = self.flow.range_flow.assume_length_at_least(*source, *floor)
                    {
                        self.flow.assert_stack.record_length_at_least_undo(pair);
                    }
                }
                FactKey::MinLength { source, min_len } => {
                    if let Some(undo) = self.flow.range_flow.assume_min_length(*source, *min_len) {
                        self.flow.assert_stack.record_min_length_undo(undo);
                    }
                }
                FactKey::EqualCounts { left, right } => {
                    if let Some(pair) = self
                        .flow
                        .range_flow
                        .assume_equal_counts(left.clone(), right.clone())
                    {
                        self.flow.assert_stack.record_equal_counts_undo(pair);
                    }
                }
                FactKey::Binding(def_id) => {
                    if let Some(range) = &value.range {
                        let undo = self.flow.range_flow.assume(*def_id, range);
                        self.flow.assert_stack.record_range_undo(*def_id, undo);
                    }
                }
                FactKey::Field { .. } => {}
            }
            let (FactKey::Binding(def_id), Some(ty)) = (key, value.ty) else {
                continue;
            };
            let saved = self.override_binding(def_id, ty);
            if let Some(original) = saved {
                self.flow.flow_bases.entry(def_id).or_insert(original);
            }
            self.flow.assert_stack.record_binding_undo(def_id, saved);
        }
    }

    pub(super) fn exit_analysis(&self) -> ExitAnalysis<'_> {
        ExitAnalysis::new(self.types).with_throw_sites(&self.failable_calls.throw_sites)
    }
}

/// Extract a syntactic binding root and root-to-leaf field-name path.
///
/// A bare path yields `Some((def_id, vec![]))`; a field chain yields its root
/// and ordered field symbols. Any other shape, including an index, non-null
/// wrapper, or non-binding root, yields `None`. No binding lookup or field
/// validation occurs: callers must interpret the IDs in the current analysis
/// and choose whether the empty path denotes a binding rather than a field.
pub(super) fn field_path_key(expr: &HirExpression) -> Option<(DefId, Vec<Symbol>)> {
    let mut names = Vec::new();
    let mut current = expr;
    loop {
        match &current.kind {
            HirExpressionKind::Field(object, name) => {
                names.push(*name);
                current = object;
            }
            HirExpressionKind::Path(def_id) => {
                names.reverse();
                return Some((*def_id, names));
            }
            // Only field chains rooted at a binding path name a flow-fact
            // subject; any other leaf ends the walk without a key.
            _ => return None,
        }
    }
}

/// Collect syntactic bare-binding stores anywhere below a block.
///
/// Used both for loop-entry invalidation and branch assignment markers. This
/// includes nested constructs regardless of reachability, but not field or
/// indexed writes. An empty set means no bare-binding target was found, not
/// that the body has no effects. No read-only-call probe is needed for this set.
fn assignment_targets_in_block(block: &HirBlock) -> FxHashSet<DefId> {
    let mut collector = AssignmentTargetCollector::default();
    collector.visit_block(block);
    collector.targets
}

/// Inventory stores and potential interval-killing effects below an expression.
///
/// The caller consumes binding targets and field roots after checking; actual
/// call-site checks already handled range kills. Without a read-only probe,
/// method calls are conservatively classified as potentially writing.
fn assignment_targets_in_expr(expr: &HirExpression) -> AssignmentTargetCollector<'_> {
    let mut collector = AssignmentTargetCollector::default();
    collector.visit_expr(expr);
    collector
}

/// Whether `expr` contains a syntactic assignment to bare binding `target`.
pub(super) fn expr_assigns_binding(expr: &HirExpression, target: DefId) -> bool {
    assignment_targets_in_expr(expr).targets.contains(&target)
}

/// A caller-supplied read-only exemption for a direct or indirect call's callee
/// and explicit arguments. Returning false means potentially writing.
type ReadOnlyFreeCall<'a> = dyn Fn(&HirExpression, &[HirCallArg]) -> bool + 'a;

/// A caller-supplied read-only exemption for a method call's receiver, name,
/// and explicit arguments. Returning false means potentially writing.
type ReadOnlyMethodCall<'a> = dyn Fn(&HirExpression, Symbol, &[HirCallArg]) -> bool + 'a;

/// One traversal's inventory of stores and effects: which bindings a block
/// or expression re-points, and whether it contains anything (a call, a
/// store through a projection, a copy or sink into a place) that may write a
/// mutable source. Loop entry and assignment invalidation read it to decide
/// which flow facts must die before they can go stale.
#[derive(Default)]
struct AssignmentTargetCollector<'a> {
    /// Bindings re-pointed by a bare-path store.
    targets: FxHashSet<DefId>,
    /// Bindings that root a field-chain store; only their field facts go.
    field_roots: FxHashSet<DefId>,
    /// A call, a store through a projection, or a copy/sink into a place was
    /// seen: any of them may write a mutable source, so interval facts about
    /// mutable sources are killed.
    kills_ranges: bool,
    /// Whether a call expression is proven pure and non-mutating.
    read_only_call: Option<&'a ReadOnlyFreeCall<'a>>,
    /// Whether a method call is a read-only intrinsic or proven pure/readonly
    /// method and so writes no list. Absent where only assignment targets are wanted.
    read_only_method: Option<&'a ReadOnlyMethodCall<'a>>,
}

impl<'a> AssignmentTargetCollector<'a> {
    fn with_read_only(
        read_only_call: &'a ReadOnlyFreeCall<'a>,
        read_only_method: &'a ReadOnlyMethodCall<'a>,
    ) -> Self {
        Self {
            targets: FxHashSet::default(),
            field_roots: FxHashSet::default(),
            kills_ranges: false,
            read_only_call: Some(read_only_call),
            read_only_method: Some(read_only_method),
        }
    }
}

impl HirVisitor for AssignmentTargetCollector<'_> {
    /// Include statement-only updates that expression walking cannot discover.
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        // `++`/`--` re-points its target like an assignment, but is a
        // statement form, so it is collected here rather than in
        // `visit_expr`.
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
            self.collect_target(&inc_dec.target);
        }
        walk_stmt(self, stmt);
    }

    /// Record local effects without pruning child expressions or nested bodies.
    ///
    /// Even a read-only intrinsic can have an effectful receiver or argument,
    /// so the ordinary walker always runs after classifying the outer form.
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // Assignments record their target place; the value expression is
            // still visited, since it may itself store or call.
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. } => {
                self.collect_target(target);
            }
            // A method call is an effect unless the registry or pure/readonly
            // summary proves it only reads: a writing method may mutate a list
            // the caller still holds.
            HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
                let read_only = self
                    .read_only_method
                    .is_some_and(|is_read_only| is_read_only(receiver, *name, args));
                if !read_only {
                    self.kills_ranges = true;
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                let read_only = self
                    .read_only_call
                    .is_some_and(|is_read_only| is_read_only(callee, args));
                if !read_only {
                    self.kills_ranges = true;
                }
            }
            HirExpressionKind::CopyInto { .. } | HirExpressionKind::SinkInto { .. } => {
                self.kills_ranges = true;
            }
            // Every other expression kind cannot mutate through an alias:
            // literals, paths, and pure operators kill no interval facts.
            _ => {}
        }
        walk_expr(self, expr);
    }
}

impl AssignmentTargetCollector<'_> {
    /// Separate cell replacement from field mutation and unknown alias writes.
    ///
    /// A field chain preserves its base type but invalidates all rooted field
    /// facts. Indexed or other unrecognized places lack a precise binding
    /// target and instead require the broad mutable-source interval kill.
    fn collect_target(&mut self, target: &HirExpression) {
        // A field-chain store (`p.nomen ← v`, `p.a.b ← v`) has its place
        // rooted at the base binding: only the field facts rooted there go.
        match field_path_key(target) {
            Some((base, path)) if path.is_empty() => {
                self.targets.insert(base);
            }
            Some((base, _)) => {
                self.field_roots.insert(base);
                self.kills_ranges = true;
            }
            None => self.kills_ranges = true,
        }
    }
}

fn unjoined_range_targets_in_expr(expr: &HirExpression) -> FxHashSet<DefId> {
    #[derive(Default)]
    struct UnjoinedCollector(FxHashSet<DefId>);

    impl HirVisitor for UnjoinedCollector {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Match { .. }
                | HirExpressionKind::PolicyDispatch { .. }
                | HirExpressionKind::Handled { .. }
                | HirExpressionKind::Trap(_)
                | HirExpressionKind::CallDefault { .. } => {
                    self.0.extend(assignment_targets_in_expr(expr).targets);
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut collector = UnjoinedCollector::default();
    collector.visit_expr(expr);
    collector.0
}

#[cfg(test)]
#[path = "control_error_slot_test.rs"]
mod error_slot_tests;

#[cfg(test)]
#[path = "cfa_join_driver_test.rs"]
mod cfa_join_driver_tests;
