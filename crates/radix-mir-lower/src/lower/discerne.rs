//! Lower analyzed pattern matches into literal switches and ordered decision chains.
//!
//! `expr.rs` dispatches HIR `Discerne` expressions here, including normalized `elige`.
//! Literal and negated-literal alternatives share switch targets; variant and type-test
//! arms use branches. Non-type-test matches must have a `vacuum` result. Type-test matches
//! can also write block results into a shared temp. General nested patterns are not lowered.
//!
//! Scrutinee/arm types and binding IDs must belong to the builder's analyzed module.
//! Variant probes require member types pre-interned by `lower.rs`, plus enum membership,
//! field order/types, parent definitions, and generic-parameter maps from `context.rs`.
//! Semantic analysis owns pattern legality, binding consistency, and exhaustiveness;
//! the coverage helper is reused here to identify dead fallthrough edges, not to diagnose.
//!
//! Subjects are evaluated once in source order. Tests precede payload reads, and normally
//! completing arms jump to a join; terminated arms need no extra edge. Cross-block results
//! and bindings use storage rather than block-local value IDs. `Some(Unit)` is a statement
//! result, not proof of an open join; `None` may indicate failure or no surviving arm path.
//!
//! Unsupported shapes and missing metadata generally append `MirError`s, but some absent
//! types/maps and failed children propagate `None` without another diagnostic. Partial CFG
//! and binding mutations are retained. No files are read, processes launched, or pattern
//! tests executed by the compiler. `lower.rs` rejects recorded errors and validates MIR
//! before handing it to interpreter, image, or native consumers.

use super::{
    DefId, FunctionBuilder, HirExpression, HirExpressionKind, HirExpressionLoweringVisitor, HirLiteral, HirMatchArm,
    HirPattern, HirStatementKind, LocalBinding, MirBlockId, MirConstant, MirError, MirGenericBindings, MirIntrinsic,
    MirLocalDecl, MirLocalId, MirOperand, MirPlace, MirProjection, MirSwitchCase, MirTerminatorKind, MirType,
    MirTypeCheckOp, Primitive, Span, Symbol, Type, TypeId, type_contains_param,
};

/// Recognize a block containing a direct return statement for result-slot selection.
///
/// This is a syntactic test, not a recursive control-flow or reachability analysis. Empty
/// blocks and returns nested only in child expressions do not satisfy it.
fn arm_body_returns(arm: &HirMatchArm) -> bool {
    matches!(
        &arm.body.kind,
        HirExpressionKind::Block(block)
            if block
                .statements
                .iter()
                .any(|statement| matches!(statement.kind, HirStatementKind::Return(_)))
    )
}

/// Whether a nonempty alternative list can become case constants for one switch target.
///
/// A mixed literal/variant list is not accepted by this classifier.
fn is_literal_alternatives(alternatives: &[HirPattern]) -> bool {
    !alternatives.is_empty()
        && alternatives
            .iter()
            .all(|alternative| matches!(alternative, HirPattern::Literal(_) | HirPattern::NegatedLiteral(_)))
}

/// Whether a nonempty alternative list consists of variants, optionally aliased once.
///
/// Payload legality and consistent binding identities across alternatives come from analysis;
/// this classifier only selects the shared-body variant path.
fn is_variant_alternatives(alternatives: &[HirPattern]) -> bool {
    !alternatives.is_empty()
        && alternatives.iter().all(|alternative| match alternative {
            HirPattern::Variant(_, _) => true,
            HirPattern::Alias(_, _, inner) => matches!(inner.as_ref(), HirPattern::Variant(_, _)),
            _ => false,
        })
}

/// Append binding IDs inside bindings, aliases, and variant payloads to `defs`.
///
/// Used on individual variant alternatives to discard stale local mappings before sharing
/// locals across their success edges. Other pattern forms are deliberately not traversed;
/// duplicates are harmless because callers remove the collected keys from a map.
fn collect_pattern_binding_defs(pattern: &HirPattern, defs: &mut Vec<DefId>) {
    match pattern {
        HirPattern::Binding(def_id, _) => defs.push(*def_id),
        HirPattern::Alias(def_id, _, inner) => {
            defs.push(*def_id);
            collect_pattern_binding_defs(inner, defs);
        }
        HirPattern::Variant(_, fields) => {
            for field in fields {
                collect_pattern_binding_defs(field, defs);
            }
        }
        _ => {}
    }
}

impl FunctionBuilder<'_> {
    /// Select switch, variant-chain, multi-subject, or type-test lowering for a match.
    ///
    /// Direct type-test patterns select the single-subject type-test path before the result
    /// type check. Other matches require `vacuum`: one subject first attempts a literal
    /// switch, while multiple subjects use ordered variant/wildcard probes. Subjects and
    /// bindings must already be analyzed; this does not repeat pattern legality checks.
    /// A unit operand can be returned even when every arm terminates and the join is sealed.
    ///
    /// # Errors
    ///
    /// Unsupported result/pattern shapes and multiple literal defaults record `MirError`s.
    /// Missing types and child failures can also return `None`. An empty literal match
    /// returns `None` without a diagnostic. No partial builder mutations are undone.
    pub(super) fn lower_discerne_expr(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirMatchArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if arms
            .iter()
            .flat_map(|arm| arm.patterns.iter())
            .any(|pattern| matches!(pattern, HirPattern::TypeTest { .. } | HirPattern::Family { .. }))
        {
            let [scrutinee] = scrutinees else {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "multi-subject type-test discerne before MIR lowering",
                ));
                return None;
            };
            return self.lower_type_test_discerne_expr(scrutinee, arms, expr);
        }
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) && !self.is_never(ty) {
            self.errors.push(MirError::not_yet(
                expr.span,
                "value-producing discerne before switch MIR lowering",
            ));
            return None;
        }
        let [scrutinee] = scrutinees else {
            return self.lower_multi_subject_discerne(scrutinees, arms, expr);
        };

        let value = self.lower_expr_value(scrutinee)?;
        let join_id = self.fresh_block(expr.span);
        let mut cases = Vec::new();
        let mut bodies = Vec::new();
        let mut default_id = join_id;
        let mut default_body = None;

        for arm in arms {
            let pattern = self.discerne_switch_arm_pattern(arm)?;
            match pattern {
                HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {
                    let scrutinee_ty = self.expr_ty(scrutinee).map(radix_mir::MirType::semantic_id);
                    let constant = self.literal_pattern_switch_constant(pattern, scrutinee_ty, arm.span)?;
                    let target = self.fresh_block(arm.span);
                    cases.push(MirSwitchCase { value: constant, target });
                    bodies.push((target, &arm.body, arm.span));
                }
                // `casu 1 aut 2`: every alternative is a case value of the same switch
                // target, so one arm body serves them all.
                HirPattern::Or(alternatives) if is_literal_alternatives(alternatives) => {
                    let scrutinee_ty = self.expr_ty(scrutinee).map(radix_mir::MirType::semantic_id);
                    let target = self.fresh_block(arm.span);
                    for alternative in alternatives {
                        let constant = self.literal_pattern_switch_constant(alternative, scrutinee_ty, arm.span)?;
                        cases.push(MirSwitchCase { value: constant, target });
                    }
                    bodies.push((target, &arm.body, arm.span));
                }
                HirPattern::Wildcard if default_body.is_none() => {
                    default_id = self.fresh_block(arm.span);
                    default_body = Some((&arm.body, arm.span));
                }
                HirPattern::Wildcard => {
                    self.errors.push(MirError::unsupported(
                        arm.span,
                        "multiple discerne defaults before switch MIR lowering",
                    ));
                    return None;
                }
                _ => {
                    // No switch terminator or arm body has been emitted yet. The fallback
                    // reuses the evaluated subject and reexamines the complete arm list.
                    return self.lower_unit_variant_discerne(&value, scrutinee, arms, expr);
                }
            }
        }

        // A discerne whose arms are all wildcards produces a switch with no
        // literal cases; MIR validation rejects empty switches. Fold it into a
        // direct jump to the default (the only arm body), skipping the switch.
        if cases.is_empty() {
            let (body, span) = default_body?;
            self.terminate_current(MirTerminatorKind::Goto(default_id), expr.span);
            self.switch_to(default_id);
            self.lower_expr_value(body);
            let reaches_join = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
            if reaches_join {
                self.switch_to(join_id);
                return Some(MirOperand::Constant(MirConstant::Unit));
            }
            self.seal_unreachable(join_id, expr.span);
            return None;
        }

        // A closed-set switch with no default (`casu verum` / `casu falsum`)
        // has no value that misses every case: its default edge is dead, so
        // it must not fall through to the join as a no-value return.
        let default_is_dead = default_body.is_none() && self.discerne_is_total(scrutinees, arms);
        if default_is_dead {
            default_id = self.fresh_block(expr.span);
            self.seal_unreachable(default_id, expr.span);
        }

        self.terminate_current(MirTerminatorKind::Switch { value, cases, default: default_id }, expr.span);

        let mut reaches_join = default_body.is_none() && !default_is_dead;

        for (target, body, span) in bodies {
            self.switch_to(target);
            self.lower_expr_value(body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        }

        if let Some((body, span)) = default_body {
            self.switch_to(default_id);
            self.lower_expr_value(body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        }

        if reaches_join {
            self.switch_to(join_id);
            Some(MirOperand::Constant(MirConstant::Unit))
        } else {
            self.seal_unreachable(join_id, expr.span);
            None
        }
    }

    /// Reuse semantic coverage to decide whether a missing default has a dead edge.
    ///
    /// `false` means coverage was not established by this helper, not that this module has
    /// diagnosed a non-exhaustive source match. Enum membership uses the collected context.
    fn discerne_is_total(&self, scrutinees: &[HirExpression], arms: &[HirMatchArm]) -> bool {
        radix_semantic_core::passes::exhaustive::discerne_definitely_covered(
            scrutinees,
            arms,
            self.types,
            &self.context.frozen.enums.enum_variants,
        )
    }

    /// Emit ordered single-subject type probes, optionally joining block values in a temp.
    ///
    /// Missing subject/result types return `None` directly. A `vacuum` result, or a direct
    /// return in every arm according to `arm_body_returns`, suppresses the destination;
    /// otherwise every accepted value arm must be a block. A wildcard/binding pattern or
    /// a type equal to the static subject type ends the chain as an unconditional arm.
    /// No default means sealing proven-total fallthrough or preserving an open join edge.
    /// Unsupported arm shapes record errors; nested lowering may fail after CFG mutation.
    fn lower_type_test_discerne_expr(
        &mut self,
        scrutinee: &HirExpression,
        arms: &[HirMatchArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let scrutinee_ty = scrutinee.ty?;
        let value = self.lower_expr_value(scrutinee)?;
        let scrutinee_place =
            self.materialize_operand_place(value.clone(), MirType::semantic(scrutinee_ty), scrutinee.span);
        let result_ty = expr.ty?;
        let all_arms_return = arms.iter().all(arm_body_returns);
        // A shared place can be read after any arm edge; a block-local value ID cannot.
        // Direct-return arms need no normal result slot, even if the enclosing match is typed.
        let result_mir_ty = MirType::semantic(result_ty);
        let destination = if all_arms_return || self.is_vacuum(result_mir_ty) || self.is_never(result_mir_ty) {
            None
        } else {
            Some(MirPlace::temp(self.push_temp(result_mir_ty, expr.span)))
        };
        let join_id = self.fresh_block(expr.span);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut reaches_join = false;
        let mut has_default = false;

        for arm in arms {
            let [pattern] = arm.patterns.as_slice() else {
                self.errors.push(MirError::not_yet(
                    arm.span,
                    "multi-pattern type-test discerne arm before MIR lowering",
                ));
                return None;
            };
            if let HirPattern::Variant(variant, _) = pattern {
                let variant = *variant;
                let then_id = self.fresh_block(arm.span);
                let else_id = self.fresh_block(arm.span);
                let condition = self.variant_probe_condition(variant, &value, arm.span)?;
                self.terminate_current(
                    MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                    arm.span,
                );
                self.switch_to(then_id);
                // The subject can be a union containing the variant's parent enum.
                // Narrow only on the successful tag edge before projecting its fields.
                let Some(parent) = self
                    .context
                    .frozen
                    .enums
                    .variant_parents
                    .get(&variant)
                    .copied()
                else {
                    self.errors
                        .push(MirError::missing_type(arm.span, "variant parent enum"));
                    return None;
                };
                let member = match self.normalized_type(scrutinee_ty) {
                    Type::Union(members) => {
                        let mut matches = members.iter().copied().filter(|member| {
                            let ty = self.normalized_type(*member);
                            let ty = if let Type::Applied(base, _) = ty {
                                self.normalized_type(*base)
                            } else {
                                ty
                            };
                            matches!(ty, Type::Enum(def) if *def == parent)
                        });
                        let first = matches.next();
                        if matches.next().is_some() { None } else { first }
                    }
                    _ => Some(scrutinee_ty),
                };
                let Some(member) = member else {
                    self.errors.push(MirError::unsupported(
                        arm.span,
                        "variant parent is not a unique subject union member",
                    ));
                    return None;
                };
                let member_ty = MirType::semantic(member);
                let narrowed = MirPlace::temp(self.push_temp(member_ty, arm.span));
                self.assign(
                    narrowed.clone(),
                    MirOperand::Place(scrutinee_place.clone()),
                    member_ty,
                    arm.span,
                );
                self.bind_variant_payload(pattern, &narrowed, member_ty, arm.span)?;
                self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
                self.switch_to(else_id);
                continue;
            }
            let (ty, binding) = match pattern {
                HirPattern::TypeTest { ty, binding, .. } => (*ty, binding),
                HirPattern::Family { resolved: Some(ty), binding, .. } => (*ty, binding),
                HirPattern::Family { resolved: None, .. } => {
                    self.errors
                        .push(MirError::unsupported(arm.span, "unresolved family pattern before MIR lowering"));
                    return None;
                }
                _ => {
                    if matches!(pattern, HirPattern::Wildcard | HirPattern::Binding(_, _)) {
                        has_default = true;
                        self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
                        reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
                        break;
                    }
                    self.errors
                        .push(MirError::unsupported(arm.span, "non-type-test pattern in type-test discerne"));
                    return None;
                }
            };

            // Type equality makes this arm unconditional; probing dynamically would add
            // a spurious miss edge for a case already established by the static type.
            if self.types.equals(ty, scrutinee_ty) {
                has_default = true;
                if let Some((def_id, name)) = binding {
                    self.bind_type_test_family(*def_id, *name, &scrutinee_place, scrutinee_ty, arm.span);
                }
                self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
                break;
            }

            let condition = self.runtime_call_value(
                MirIntrinsic::TypeCheck(MirTypeCheckOp { positive: true, ty: MirType::semantic(ty) }),
                vec![value.clone()],
                bool_ty,
                arm.span,
            );
            let then_id = self.fresh_block(arm.span);
            let else_id = self.fresh_block(arm.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                arm.span,
            );

            self.switch_to(then_id);
            if let Some((def_id, name)) = binding {
                self.bind_type_test_family(*def_id, *name, &scrutinee_place, ty, arm.span);
            }
            self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
            self.switch_to(else_id);
        }

        if !has_default {
            // Exhaustiveness diagnostics belong to semantic analysis. Proven-total matches
            // have a dead miss edge; otherwise preserve fallthrough without diagnosing here.
            if self.discerne_is_total(std::slice::from_ref(scrutinee), arms) {
                // Every member is matched by an arm above, so the last probe's
                // else edge is dead; it must not reach the join.
                if let Some(current) = self.storage.frontier.current() {
                    self.seal_unreachable(current, expr.span);
                }
            } else {
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);
            }
        }
        if reaches_join {
            self.switch_to(join_id);
            destination
                .map(MirOperand::Place)
                .or(Some(MirOperand::Constant(MirConstant::Unit)))
        } else {
            self.seal_unreachable(join_id, expr.span);
            None
        }
    }

    /// Bind a successful type-test subject to a fresh immutable local of `bound_ty`.
    ///
    /// The caller must already have established membership, statically or on the taken
    /// probe edge. This copies from the materialized subject; it does not perform a cast.
    fn bind_type_test_family(
        &mut self,
        def_id: DefId,
        name: Symbol,
        scrutinee_place: &MirPlace,
        bound_ty: TypeId,
        span: Span,
    ) {
        let binding_ty = MirType::semantic(bound_ty);
        let local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: local, name: Some(name), ty: binding_ty, mutable: false, span });
        self.bindings
            .insert(def_id, LocalBinding { local, ty: binding_ty });
        self.assign(
            MirPlace::local(local),
            MirOperand::Place(scrutinee_place.clone()),
            binding_ty,
            span,
        );
    }

    /// Lower a type-test arm for effects or into its shared value destination.
    ///
    /// `destination == None` discards the arm's operand. With a destination, the body must
    /// be a block whose completing paths supply `result_ty`; other body shapes are diagnosed.
    /// `None` propagates nested failure or divergence, not a rollback of arm construction.
    fn lower_type_test_arm_body(
        &mut self,
        arm: &HirMatchArm,
        destination: Option<MirPlace>,
        result_ty: TypeId,
    ) -> Option<()> {
        if let Some(destination) = destination {
            let HirExpressionKind::Block(block) = &arm.body.kind else {
                self.errors
                    .push(MirError::unsupported(arm.span, "type-test value arm is not a block"));
                return None;
            };
            self.lower_block_to_destination(block, destination, MirType::semantic(result_ty), arm.span)?;
        } else {
            // A diverging arm (e.g. `return` or `throw`) seals its frontier and
            // legitimately yields `None` from `lower_expr_value`. Only abort arm
            // lowering when an error occurred while the current block stays open.
            let lowered = self.lower_expr_value(&arm.body);
            if self.current_is_open() && lowered.is_none() {
                return None;
            }
        }
        Some(())
    }

    /// Emit single-subject variant tests and shallow payload bindings in arm order.
    ///
    /// Despite the name, payload-bearing variants are supported through field metadata.
    /// `value` is already evaluated; `scrutinee` supplies its type/span, not another evaluation.
    /// An optional wildcard ends the chain. Without one, the final miss is sealed unreachable,
    /// relying on upstream exhaustiveness. Returns unit at an open join, or `None` if no arm
    /// reaches it; missing metadata, unsupported patterns, and child failures can also fail.
    fn lower_unit_variant_discerne(
        &mut self,
        value: &MirOperand,
        scrutinee: &HirExpression,
        arms: &[HirMatchArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let scrutinee_ty = self.expr_ty(scrutinee)?;
        let scrutinee_place = self.materialize_operand_place(value.clone(), scrutinee_ty, scrutinee.span);
        let join_id = self.fresh_block(expr.span);
        let mut default_body = None;
        let mut reaches_join = false;

        for arm in arms {
            let pattern = self.discerne_switch_arm_pattern(arm)?;
            match pattern {
                HirPattern::Variant(variant, _) => {
                    self.lower_unit_variant_arm(
                        *variant,
                        pattern,
                        value,
                        &scrutinee_place,
                        scrutinee_ty,
                        join_id,
                        arm,
                        &mut reaches_join,
                    )?;
                }
                HirPattern::Alias(_, _, inner) if let HirPattern::Variant(variant, _) = inner.as_ref() => {
                    self.lower_unit_variant_arm(
                        *variant,
                        pattern,
                        value,
                        &scrutinee_place,
                        scrutinee_ty,
                        join_id,
                        arm,
                        &mut reaches_join,
                    )?;
                }
                HirPattern::Or(alternatives) if is_variant_alternatives(alternatives) => {
                    self.lower_variant_alternatives_arm(
                        alternatives,
                        value,
                        &scrutinee_place,
                        scrutinee_ty,
                        join_id,
                        arm,
                        &mut reaches_join,
                    )?;
                }
                HirPattern::Wildcard if default_body.is_none() => {
                    default_body = Some((&arm.body, arm.span));
                    break;
                }
                HirPattern::Wildcard => {
                    self.errors.push(MirError::unsupported(
                        arm.span,
                        "multiple discerne defaults before switch MIR lowering",
                    ));
                    return None;
                }
                _ => {
                    self.errors.push(MirError::not_yet(
                        arm.span,
                        "non-literal discerne pattern before switch MIR lowering",
                    ));
                    return None;
                }
            }
        }

        if let Some((body, span)) = default_body {
            self.lower_expr_value(body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        } else if let Some(current) = self.storage.frontier.current() {
            self.seal_unreachable(current, expr.span);
        }

        if reaches_join {
            self.switch_to(join_id);
            Some(MirOperand::Constant(MirConstant::Unit))
        } else {
            self.seal_unreachable(join_id, expr.span);
            None
        }
    }

    /// Lower a statement-like multi-subject match to a decision chain over variant tags.
    ///
    /// Subjects are evaluated once, left to right, and given places for payload access.
    /// Each arm must have one pattern per subject: variants, single aliases of variants,
    /// wildcards, or aliased wildcards. A failed column skips to the next arm; bindings
    /// are written only after every column succeeds. An all-wildcard arm ends the chain.
    /// With no default, only proven-total fallthrough is sealed unreachable.
    /// Returns unit at a surviving join, or `None` for no normal arm path or failed lowering;
    /// unsupported pattern/arity cases record errors. Empty input is not rejected here.
    fn lower_multi_subject_discerne(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirMatchArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mut subjects = Vec::with_capacity(scrutinees.len());
        for scrutinee in scrutinees {
            let ty = self.expr_ty(scrutinee)?;
            let value = self.lower_expr_value(scrutinee)?;
            let place = self.materialize_operand_place(value.clone(), ty, scrutinee.span);
            subjects.push((value, place, ty));
        }
        let join_id = self.fresh_block(expr.span);
        let mut default_body = None;
        let mut reaches_join = false;

        for arm in arms {
            if arm.patterns.len() != subjects.len() {
                self.errors.push(MirError::unsupported(
                    arm.span,
                    "multi-subject discerne arm pattern count differs from subject count",
                ));
                return None;
            }
            if arm
                .patterns
                .iter()
                .all(|pattern| matches!(pattern, HirPattern::Wildcard))
            {
                default_body = Some((&arm.body, arm.span));
                break;
            }
            let else_id = self.fresh_block(arm.span);
            let mut hits = Vec::new();
            for (pattern, (value, place, ty)) in arm.patterns.iter().zip(&subjects) {
                let variant_pattern = match pattern {
                    HirPattern::Alias(_, _, inner) => inner.as_ref(),
                    other => other,
                };
                match variant_pattern {
                    HirPattern::Wildcard => {
                        if matches!(pattern, HirPattern::Alias(..)) {
                            hits.push((pattern, place, *ty));
                        }
                    }
                    HirPattern::Variant(variant, _) => {
                        let then_id = self.fresh_block(arm.span);
                        let condition = self.variant_probe_condition(*variant, value, arm.span)?;
                        self.terminate_current(
                            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                            arm.span,
                        );
                        self.switch_to(then_id);
                        hits.push((pattern, place, *ty));
                    }
                    _ => {
                        self.errors.push(MirError::not_yet(
                            arm.span,
                            "non-variant pattern in multi-subject discerne before MIR lowering",
                        ));
                        return None;
                    }
                }
            }
            // Delay every payload read until the complete row matches. A successful
            // early column alone does not justify binding the selected arm's variables.
            for (pattern, place, ty) in hits {
                if let HirPattern::Alias(alias_def, alias_name, inner) = pattern
                    && matches!(inner.as_ref(), HirPattern::Wildcard)
                {
                    let alias = self.pattern_binding_local(*alias_def, *alias_name, ty, arm.span);
                    self.assign(MirPlace::local(alias), MirOperand::Place(place.clone()), ty, arm.span);
                } else {
                    self.bind_variant_payload(pattern, place, ty, arm.span)?;
                }
            }
            self.lower_expr_value(&arm.body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
            self.switch_to(else_id);
        }

        if let Some((body, span)) = default_body {
            self.lower_expr_value(body);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        } else if let Some(current) = self.storage.frontier.current() {
            if self.discerne_is_total(scrutinees, arms) {
                self.seal_unreachable(current, expr.span);
            } else {
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);
            }
        }

        if reaches_join {
            self.switch_to(join_id);
            Some(MirOperand::Constant(MirConstant::Unit))
        } else {
            self.seal_unreachable(join_id, expr.span);
            None
        }
    }

    /// Borrow the sole pattern of a single-subject arm without cloning its bindings.
    ///
    /// Zero or multiple patterns record an unsupported error and return `None`. This does
    /// not reject an `Or` pattern: its alternatives still occupy one subject column.
    fn discerne_switch_arm_pattern<'a>(&mut self, arm: &'a HirMatchArm) -> Option<&'a HirPattern> {
        let [pattern] = arm.patterns.as_slice() else {
            self.errors.push(MirError::not_yet(
                arm.span,
                "multi-pattern discerne arm before switch MIR lowering",
            ));
            return None;
        };
        Some(pattern)
    }

    /// Probe one variant's tag, bind its payload on success, then lower its arm body.
    ///
    /// `payload_pattern` is the whole variant pattern or an alias wrapping it. A normally
    /// completing body updates `reaches_join` and jumps to `join_id`; a return needs no edge.
    /// Leaves the miss block open for the next arm. Probe/binding failures return `None`.
    fn lower_unit_variant_arm(
        &mut self,
        variant: DefId,
        payload_pattern: &HirPattern,
        value: &MirOperand,
        scrutinee_place: &MirPlace,
        scrutinee_ty: MirType,
        join_id: MirBlockId,
        arm: &HirMatchArm,
        reaches_join: &mut bool,
    ) -> Option<()> {
        let then_id = self.fresh_block(arm.span);
        let else_id = self.fresh_block(arm.span);
        let condition = self.variant_probe_condition(variant, value, arm.span)?;
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
            arm.span,
        );

        self.switch_to(then_id);
        self.bind_variant_payload(payload_pattern, scrutinee_place, scrutinee_ty, arm.span)?;
        self.lower_expr_value(&arm.body);
        *reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);

        self.switch_to(else_id);
        Some(())
    }

    /// Probe variant alternatives in order and join their bindings at one shared arm body.
    ///
    /// Analysis must supply a nonempty list of variants and give corresponding bindings the
    /// same definition IDs and compatible types. Old mappings for those IDs are removed so
    /// the first hit allocates the shared locals. Each hit assigns them before jumping to the
    /// body; all misses leave an open block for the next arm. Errors return `None` without
    /// restoring partial binding state.
    fn lower_variant_alternatives_arm(
        &mut self,
        alternatives: &[HirPattern],
        value: &MirOperand,
        scrutinee_place: &MirPlace,
        scrutinee_ty: MirType,
        join_id: MirBlockId,
        arm: &HirMatchArm,
        reaches_join: &mut bool,
    ) -> Option<()> {
        let body_id = self.fresh_block(arm.span);
        let else_id = self.fresh_block(arm.span);
        let mut stale = Vec::new();
        for alternative in alternatives {
            collect_pattern_binding_defs(alternative, &mut stale);
        }
        for def_id in stale {
            self.bindings.remove(&def_id);
        }
        // Alternative edges enter the same body, so they must initialize the same slots,
        // not allocate independent locals that only one edge would have written.
        self.with_shared_pattern_bindings(true, |builder| {
            for (index, alternative) in alternatives.iter().enumerate() {
                let variant_pattern = match alternative {
                    HirPattern::Alias(_, _, inner) => inner.as_ref(),
                    other => other,
                };
                let HirPattern::Variant(variant, _) = variant_pattern else {
                    builder.errors.push(MirError::unsupported(
                        arm.span,
                        "variant alternative that is not a variant pattern",
                    ));
                    return None;
                };
                let hit_id = builder.fresh_block(arm.span);
                let miss_id = if index + 1 == alternatives.len() {
                    else_id
                } else {
                    builder.fresh_block(arm.span)
                };
                let condition = builder.variant_probe_condition(*variant, value, arm.span)?;
                builder.terminate_current(
                    MirTerminatorKind::Branch { condition, then_block: hit_id, else_block: miss_id },
                    arm.span,
                );
                builder.switch_to(hit_id);
                builder.bind_variant_payload(alternative, scrutinee_place, scrutinee_ty, arm.span)?;
                builder.terminate_current(MirTerminatorKind::Goto(body_id), arm.span);
                builder.switch_to(miss_id);
            }
            Some(())
        })?;

        self.switch_to(body_id);
        self.lower_expr_value(&arm.body);
        *reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);

        self.switch_to(else_id);
        Some(())
    }

    /// Branch condition for "the scrutinee is this variant".
    ///
    /// The probe is a tag test, not a value test: a positive runtime type
    /// check against the candidate's variant member type compares definition
    /// IDs only (`Value::EnumVariant(def, _)` against `Type::Struct(def)`), so
    /// recognition never reads the payload. Equality-based recognition would
    /// rebuild the candidate from the scrutinee's fields and compare whole
    /// values, and runner equality treats NaN as unequal to itself, so a NaN
    /// payload failed its own probe and lowering reached the sealed
    /// `Unreachable` fallthrough. Payload binding stays on the taken branch
    /// through `bind_variant_payload`; the member type itself is interned
    /// before body lowering by `ensure_discerne_variant_member_types`. A missing member type
    /// records a missing-type error and returns `None`; no replacement type is synthesized.
    fn variant_probe_condition(&mut self, variant: DefId, value: &MirOperand, span: Span) -> Option<MirOperand> {
        let Some(member_ty) = self.types.find_struct(variant) else {
            self.errors
                .push(MirError::missing_type(span, "variant member type"));
            return None;
        };
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        Some(self.runtime_call_value(
            MirIntrinsic::TypeCheck(MirTypeCheckOp { positive: true, ty: MirType::semantic(member_ty) }),
            vec![value.clone()],
            bool_ty,
            span,
        ))
    }

    /// Bind a recognized variant's fields, including any whole-value alias wrappers.
    ///
    /// `scrutinee` must hold the variant already selected by the tag test. Aliases copy the
    /// whole subject before field binding; other non-variant leaves are diagnosed. Failure
    /// retains any aliases/locals already allocated.
    fn bind_variant_payload(
        &mut self,
        pattern: &HirPattern,
        scrutinee: &MirPlace,
        scrutinee_ty: MirType,
        span: Span,
    ) -> Option<()> {
        match pattern {
            HirPattern::Variant(variant, fields) => {
                self.bind_variant_fields(*variant, fields, scrutinee, scrutinee_ty, span)
            }
            HirPattern::Alias(alias_def, alias_name, inner) => {
                let alias = self.pattern_binding_local(*alias_def, *alias_name, scrutinee_ty, span);
                self.assign(MirPlace::local(alias), MirOperand::Place(scrutinee.clone()), scrutinee_ty, span);
                self.bind_variant_payload(inner, scrutinee, scrutinee_ty, span)
            }
            _ => {
                self.errors
                    .push(MirError::unsupported(span, "non-variant discerne payload binding"));
                None
            }
        }
    }

    /// Bind shallow payload fields using declaration order, never payload equality.
    ///
    /// Requires field-name and field-type maps even for an empty field-pattern list. Empty
    /// means no payload bindings; otherwise arity must match. Bindings and field aliases
    /// copy one projected field, wildcards read nothing, and other nested forms are refused.
    /// Generic field types are instantiated against the subject's applied enum type.
    fn bind_variant_fields(
        &mut self,
        variant: DefId,
        fields: &[HirPattern],
        scrutinee: &MirPlace,
        scrutinee_ty: MirType,
        span: Span,
    ) -> Option<()> {
        let Some(field_names) = self.context.variant_fields.get(&variant).cloned() else {
            self.errors
                .push(MirError::unsupported(span, "variant payload pattern is missing field metadata"));
            return None;
        };
        let Some(field_tys) = self
            .context
            .frozen
            .enums
            .variant_field_tys
            .get(&variant)
            .cloned()
        else {
            self.errors
                .push(MirError::missing_type(span, "variant payload pattern fields"));
            return None;
        };
        // A bare arm (`casu Moveo ut totum`) names the variant and binds none
        // of its payload fields; the probe condition already routed on the
        // variant identity, so there is nothing to bind. Semantic analysis
        // admits this shape only under a whole-value alias.
        if fields.is_empty() {
            return Some(());
        }
        if fields.len() != field_names.len() {
            self.errors
                .push(MirError::unsupported(span, "variant payload pattern arity mismatch"));
            return None;
        }

        for (field, subpattern) in field_names.into_iter().zip(fields) {
            let field_ty = field_tys
                .get(&field)
                .copied()
                .and_then(|ty| self.instantiate_variant_field_ty(variant, ty, scrutinee_ty, span));
            match subpattern {
                HirPattern::Binding(def_id, name) | HirPattern::Alias(def_id, name, _) => {
                    self.bind_variant_field_payload(*def_id, *name, variant, field, scrutinee, field_ty, span)?;
                }
                HirPattern::Wildcard => {}
                _ => {
                    self.errors
                        .push(MirError::not_yet(span, "nested variant payload patterns before MIR lowering"));
                    return None;
                }
            }
        }
        Some(())
    }

    /// Resolve generic payload parameters using a matching applied parent enum, if present.
    ///
    /// Concrete fields pass through. A non-applied or mismatched subject also leaves the
    /// field type unchanged; this helper does not prove the subject belongs to the variant.
    /// Missing parent/parameter maps or size arguments return `None` without a diagnostic;
    /// unavailable substituted types record a validation error. No types are interned here.
    fn instantiate_variant_field_ty(
        &mut self,
        variant: DefId,
        field_ty: MirType,
        scrutinee_ty: MirType,
        span: Span,
    ) -> Option<MirType> {
        if !type_contains_param(self.types, field_ty.semantic_id()) {
            return Some(field_ty);
        }
        let parent = *self.context.frozen.enums.variant_parents.get(&variant)?;
        let params = self.context.frozen.enums.enum_type_params.get(&parent)?;
        let mut scrutinee_type_id = scrutinee_ty.semantic_id();
        while let Type::Alias(_, inner) = self.types.get(scrutinee_type_id) {
            scrutinee_type_id = *inner;
        }
        let Type::Applied(base, args) = self.types.get(scrutinee_type_id) else {
            return Some(field_ty);
        };
        let mut base_type_id = *base;
        while let Type::Alias(_, inner) = self.types.get(base_type_id) {
            base_type_id = *inner;
        }
        if !matches!(self.types.get(base_type_id), Type::Enum(def_id) if *def_id == parent)
            || params.len() != args.len()
        {
            return Some(field_ty);
        }
        let type_args = args
            .iter()
            .map(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(*id),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let bindings = params
            .iter()
            .copied()
            .zip(type_args.into_iter().map(MirType::semantic))
            .collect::<MirGenericBindings>();
        let index = self.existing_type_index();
        radix_mir::generic::instantiate_existing_generic_type_with_index(
            self.types,
            field_ty,
            &bindings,
            &radix_mir::generic::MirShapeBindings::default(),
            span,
            index,
        )
        .map_err(|error| {
            self.errors
                .push(MirError::validation(error.span, error.message));
        })
        .ok()
    }

    /// Choose a local for one analyzed pattern binding.
    ///
    /// In shared-alternative mode, an existing definition mapping reuses its local without
    /// rechecking the supplied type/name. Otherwise a fresh immutable local replaces that
    /// mapping. Semantic analysis must establish compatible alternative bindings.
    fn pattern_binding_local(&mut self, def_id: DefId, name: Symbol, ty: MirType, span: Span) -> MirLocalId {
        if self.scopes.pattern_binding_mode.is_shared()
            && let Some(existing) = self.bindings.get(&def_id)
        {
            return existing.local;
        }
        let local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: local, name: Some(name), ty, mutable: false, span });
        self.bindings.insert(def_id, LocalBinding { local, ty });
        local
    }

    /// Copy one selected variant field into its pattern-binding local.
    ///
    /// `ty == None` records a missing-type error and returns `None`. The caller must have
    /// established the variant tag before this `VariantField` projection can be read.
    fn bind_variant_field_payload(
        &mut self,
        def_id: DefId,
        name: Symbol,
        variant: DefId,
        field: Symbol,
        scrutinee: &MirPlace,
        ty: Option<MirType>,
        span: Span,
    ) -> Option<()> {
        let Some(ty) = ty else {
            self.errors
                .push(MirError::missing_type(span, "variant payload pattern field"));
            return None;
        };
        let local = self.pattern_binding_local(def_id, name, ty, span);
        let mut place = scrutinee.clone();
        place
            .projections
            .push(MirProjection::VariantField { variant, field });
        self.assign(MirPlace::local(local), MirOperand::Place(place), ty, span);
        Some(())
    }

    /// Form a case constant from one literal or negated-literal pattern.
    ///
    /// `scrutinee_ty` selects exact decimal scaling when available; `None` uses the ordinary
    /// literal carrier. Other pattern kinds, unsupported literals, or unrepresentable
    /// negations record errors and return `None`.
    fn literal_pattern_switch_constant(
        &mut self,
        pattern: &HirPattern,
        scrutinee_ty: Option<TypeId>,
        span: Span,
    ) -> Option<MirConstant> {
        let (HirPattern::Literal(literal) | HirPattern::NegatedLiteral(literal)) = pattern else {
            self.errors
                .push(MirError::unsupported(span, "literal alternative that is not a literal pattern"));
            return None;
        };
        let constant = self.literal_switch_constant(literal, scrutinee_ty, span)?;
        if matches!(pattern, HirPattern::NegatedLiteral(_)) {
            self.negated_switch_constant(constant, span)
        } else {
            Some(constant)
        }
    }

    /// Preserve the literal's switch carrier, using decimal source text when required.
    ///
    /// Upper-half `u64` magnitudes stay unsigned, and larger integer text stays exact.
    /// A decimal-typed integer or `FloatText` requires a representable scaled carrier;
    /// `FloatText` also requires the matching interner. Without a decimal type it uses its float payload.
    /// Byte, JSON, and regex patterns are unsupported and return `None` with an error.
    fn literal_switch_constant(
        &mut self,
        literal: &HirLiteral,
        scrutinee_ty: Option<TypeId>,
        span: Span,
    ) -> Option<MirConstant> {
        match literal {
            HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => {
                if let Some(width) = self.decimal_literal_width(scrutinee_ty) {
                    let Some(carrier) =
                        radix_codegen_shared::decimal::decimal_text_to_carrier(&value.to_string(), width)
                    else {
                        self.errors.push(MirError::unsupported(
                            span,
                            "decimal literal pattern carrier is outside the declared width",
                        ));
                        return None;
                    };
                    return Some(super::literal::decimal_constant(carrier, width));
                }
                match i64::try_from(*value) {
                    Ok(value) => Some(MirConstant::Int(value)),
                    // Switch patterns on unsigned scrutinees may legitimately reach
                    // the upper half of u64; carry them exactly as `UInt`.
                    Err(_) => Some(MirConstant::UInt(*value)),
                }
            }
            // Decimal patterns must use the same exact scaled carrier as their subject;
            // passing through binary floating point would change case equality.
            HirLiteral::FloatText { text, .. } if let Some(width) = self.decimal_literal_width(scrutinee_ty) => {
                let carrier = self.context.interner.and_then(|interner| {
                    radix_codegen_shared::decimal::decimal_text_to_carrier(interner.resolve(*text), width)
                });
                let Some(carrier) = carrier else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "decimal literal pattern carrier is outside the declared width",
                    ));
                    return None;
                };
                Some(super::literal::decimal_constant(carrier, width))
            }
            HirLiteral::Infinity => Some(MirConstant::Float(f64::INFINITY)),
            HirLiteral::NaN => Some(MirConstant::Float(f64::NAN)),
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => Some(MirConstant::Float(*value)),
            HirLiteral::String(symbol) => Some(MirConstant::String(*symbol)),
            HirLiteral::Ascii(symbol) => Some(MirConstant::Ascii(*symbol)),
            HirLiteral::Bool(value) => Some(MirConstant::Bool(*value)),
            HirLiteral::Nil => Some(MirConstant::Nil),
            // Unbounded-integer subjects retain patterns beyond the u64 carrier exactly.
            HirLiteral::BigInt(digits) => Some(super::inf_literal_constant(digits)),
            HirLiteral::Bytes(_) | HirLiteral::JsonValue(_) | HirLiteral::Regex(_, _) => {
                self.errors
                    .push(MirError::not_yet(span, "literal pattern before switch MIR lowering"));
                None
            }
        }
    }

    /// Negate a numeric switch constant without truncating the minimum signed magnitude.
    ///
    /// Integer magnitudes negate from their unsigned carrier so `i64::MIN` stays
    /// representable. Floats negate directly; arbitrary-precision integers are parsed and
    /// canonicalized exactly. Overflow, nonnumeric constants, or invalid integer text record
    /// an unsupported error and return `None`.
    fn negated_switch_constant(&mut self, constant: MirConstant, span: Span) -> Option<MirConstant> {
        let negated = match constant {
            MirConstant::Int(value) => value.checked_neg().map(MirConstant::Int),
            MirConstant::UInt(magnitude) => Some(
                0i64.checked_sub_unsigned(magnitude)
                    .map_or_else(|| super::inf_literal_constant(&format!("-{magnitude}")), MirConstant::Int),
            ),
            MirConstant::Float(value) => Some(MirConstant::Float(-value)),
            // `casu -N` on an `inf` subject: negate exactly and re-canonicalize.
            MirConstant::Magnus(digits) => handroll::Magnus::parse_decimal(&digits)
                .ok()
                .map(|value| super::inf_literal_constant(&(-value).to_string())),
            MirConstant::Decimal { carrier, bits, scale } => carrier
                .checked_neg()
                .map(|carrier| MirConstant::Decimal { carrier, bits, scale }),
            _ => None,
        };
        if negated.is_none() {
            self.errors.push(MirError::unsupported(
                span,
                "negated literal pattern outside the signed carrier",
            ));
        }
        negated
    }
}
