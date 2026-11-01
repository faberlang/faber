//! Discerne (`casu` / `elige`) pattern-match lowering: the literal
//! switch subset, type tests, unit-variant and multi-subject matches,
//! and the pattern-binding helpers they share.

use super::*;

fn arm_body_returns(arm: &HirCasuArm) -> bool {
    matches!(
        &arm.body.kind,
        HirExpressionKind::Block(block)
            if block
                .statements
                .iter()
                .any(|statement| matches!(statement.kind, HirStatementKind::Redde(_)))
    )
}

fn is_literal_alternatives(alternatives: &[HirPattern]) -> bool {
    !alternatives.is_empty()
        && alternatives
            .iter()
            .all(|alternative| matches!(alternative, HirPattern::Literal(_) | HirPattern::NegatedLiteral(_)))
}

/// Variant alternatives (`casu A aut B`): every alternative is a variant
/// pattern (optionally aliased), so one arm body serves them all.
fn is_variant_alternatives(alternatives: &[HirPattern]) -> bool {
    !alternatives.is_empty()
        && alternatives.iter().all(|alternative| match alternative {
            HirPattern::Variant(_, _) => true,
            HirPattern::Alias(_, _, inner) => matches!(inner.as_ref(), HirPattern::Variant(_, _)),
            _ => false,
        })
}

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
    /// Lower the literal `elige` subset into a MIR switch.
    ///
    /// HIR represents `elige` as `Discerne` with one scrutinee and literal
    /// patterns. Destructuring, enum variants, guards, multi-subject matching,
    /// and value-producing matches remain explicit later-phase work.
    pub(super) fn lower_discerne_expr(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirCasuArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if arms
            .iter()
            .flat_map(|arm| arm.patterns.iter())
            .any(|pattern| matches!(pattern, HirPattern::TypeTest { .. }))
        {
            let [scrutinee] = scrutinees else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "multi-subject type-test discerne before MIR lowering",
                ));
                return None;
            };
            return self.lower_type_test_discerne_expr(scrutinee, arms, expr);
        }
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors.push(MirError::unsupported(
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
            } else {
                self.seal_unreachable(join_id, expr.span);
            }
            return Some(MirOperand::Constant(MirConstant::Unit));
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
        } else {
            self.seal_unreachable(join_id, expr.span);
        }
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Whether semantic coverage proves every scrutinee value matches an arm,
    /// so a match with no default arm has no fallthrough edge.
    fn discerne_is_total(&self, scrutinees: &[HirExpression], arms: &[HirCasuArm]) -> bool {
        radix_semantic::passes::exhaustive::discerne_definitely_covered(
            scrutinees,
            arms,
            self.types,
            &self.context.enum_variants,
        )
    }

    fn lower_type_test_discerne_expr(
        &mut self,
        scrutinee: &HirExpression,
        arms: &[HirCasuArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let scrutinee_ty = scrutinee.ty?;
        let value = self.lower_expr_value(scrutinee)?;
        let scrutinee_place =
            self.materialize_operand_place(value.clone(), MirType::semantic(scrutinee_ty), scrutinee.span);
        let result_ty = expr.ty?;
        let all_arms_return = arms.iter().all(arm_body_returns);
        let destination = if all_arms_return || self.is_vacuum(MirType::semantic(result_ty)) {
            None
        } else {
            Some(MirPlace::temp(self.push_temp(MirType::semantic(result_ty), expr.span)))
        };
        let join_id = self.fresh_block(expr.span);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let mut reaches_join = false;
        let mut has_default = false;

        for arm in arms {
            let [pattern] = arm.patterns.as_slice() else {
                self.errors.push(MirError::unsupported(
                    arm.span,
                    "multi-pattern type-test discerne arm before MIR lowering",
                ));
                return None;
            };
            let HirPattern::TypeTest { ty, binding, .. } = pattern else {
                if matches!(pattern, HirPattern::Wildcard | HirPattern::Binding(_, _)) {
                    has_default = true;
                    self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
                    reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
                    break;
                }
                self.errors
                    .push(MirError::unsupported(arm.span, "non-type-test pattern in type-test discerne"));
                return None;
            };

            if self.types.equals(*ty, scrutinee_ty) {
                has_default = true;
                if let Some((def_id, name)) = binding {
                    self.bind_type_test_family(*def_id, *name, &scrutinee_place, scrutinee_ty, arm.span);
                }
                self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
                break;
            }

            let condition = self.runtime_call_value(
                MirIntrinsic::TypeCheck(MirTypeCheckOp { positive: true, ty: MirType::semantic(*ty) }),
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
                self.bind_type_test_family(*def_id, *name, &scrutinee_place, *ty, arm.span);
            }
            self.lower_type_test_arm_body(arm, destination.clone(), result_ty)?;
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);
            self.switch_to(else_id);
        }

        if !has_default {
            // Semantic exhaustiveness owns the missing-member diagnostic. Keep
            // the MIR CFG total for the runner by routing the statically
            // unreachable fallthrough to the join rather than emitting a
            // runner-unsupported `Unreachable` terminator.
            if self.discerne_is_total(std::slice::from_ref(scrutinee), arms) {
                // Every member is matched by an arm above, so the last probe's
                // else edge is dead; it must not reach the join.
                if let Some(current) = self.current {
                    self.seal_unreachable(current, expr.span);
                }
            } else {
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);
            }
        }
        if reaches_join {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, expr.span);
        }
        destination
            .map(MirOperand::Place)
            .or(Some(MirOperand::Constant(MirConstant::Unit)))
    }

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
        self.locals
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

    fn lower_type_test_arm_body(
        &mut self,
        arm: &HirCasuArm,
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
            self.lower_expr_value(&arm.body)?;
        }
        Some(())
    }

    fn lower_unit_variant_discerne(
        &mut self,
        value: &MirOperand,
        scrutinee: &HirExpression,
        arms: &[HirCasuArm],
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
                HirPattern::Variant(variant, fields) => {
                    self.lower_unit_variant_arm(
                        *variant,
                        fields,
                        pattern,
                        value,
                        &scrutinee_place,
                        scrutinee_ty,
                        join_id,
                        arm,
                        &mut reaches_join,
                    )?;
                }
                HirPattern::Alias(_, _, inner) if let HirPattern::Variant(variant, fields) = inner.as_ref() => {
                    self.lower_unit_variant_arm(
                        *variant,
                        fields,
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
                    self.errors.push(MirError::unsupported(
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
        } else if let Some(current) = self.current {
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

    /// Lower a multi-subject variant `discerne` (`match a and b { case X and Y }`)
    /// to a decision chain over the tuple of tags.
    ///
    /// Every subject is a closed set (semantic step M2), evaluated once and left
    /// in a place. Each arm probes its columns left to right: a miss falls to the
    /// next arm, a full hit binds the payloads and runs the body. Arm order and
    /// the all-wildcard default arm keep their source meaning.
    fn lower_multi_subject_discerne(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirCasuArm],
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
                    HirPattern::Variant(variant, fields) => {
                        let then_id = self.fresh_block(arm.span);
                        let condition = self.variant_probe_condition(*variant, fields, value, place, *ty, arm.span)?;
                        self.terminate_current(
                            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                            arm.span,
                        );
                        self.switch_to(then_id);
                        hits.push((pattern, place, *ty));
                    }
                    _ => {
                        self.errors.push(MirError::unsupported(
                            arm.span,
                            "non-variant pattern in multi-subject discerne before MIR lowering",
                        ));
                        return None;
                    }
                }
            }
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
        } else if let Some(current) = self.current {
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

    /// Shared prelude for the discerne switch loops: reject multi-pattern arms
    /// with their standing diagnostic, or yield the arm's single pattern.
    fn discerne_switch_arm_pattern<'a>(&mut self, arm: &'a HirCasuArm) -> Option<&'a HirPattern> {
        let [pattern] = arm.patterns.as_slice() else {
            self.errors.push(MirError::unsupported(
                arm.span,
                "multi-pattern discerne arm before switch MIR lowering",
            ));
            return None;
        };
        Some(pattern)
    }

    /// Lower one unit-variant arm: probe the scrutinee, branch on equality with
    /// the constructed variant, bind the payload, and route to the join block.
    ///
    /// `payload_pattern` is the whole arm pattern (a `Variant` or an `Alias`
    /// wrapping one) so an alias binding layers on before the variant payload.
    fn lower_unit_variant_arm(
        &mut self,
        variant: DefId,
        fields: &[HirPattern],
        payload_pattern: &HirPattern,
        value: &MirOperand,
        scrutinee_place: &MirPlace,
        scrutinee_ty: MirType,
        join_id: MirBlockId,
        arm: &HirCasuArm,
        reaches_join: &mut bool,
    ) -> Option<()> {
        let then_id = self.fresh_block(arm.span);
        let else_id = self.fresh_block(arm.span);
        let condition =
            self.variant_probe_condition(variant, fields, value, scrutinee_place, scrutinee_ty, arm.span)?;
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

    /// Lower an `aut` arm of unit-variant alternatives: each alternative
    /// probes the scrutinee in turn and a hit jumps to the one shared body.
    fn lower_variant_alternatives_arm(
        &mut self,
        alternatives: &[HirPattern],
        value: &MirOperand,
        scrutinee_place: &MirPlace,
        scrutinee_ty: MirType,
        join_id: MirBlockId,
        arm: &HirCasuArm,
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
        let previous_shared = std::mem::replace(&mut self.shared_pattern_bindings, true);
        for (index, alternative) in alternatives.iter().enumerate() {
            let variant_pattern = match alternative {
                HirPattern::Alias(_, _, inner) => inner.as_ref(),
                other => other,
            };
            let HirPattern::Variant(variant, fields) = variant_pattern else {
                self.errors.push(MirError::unsupported(
                    arm.span,
                    "variant alternative that is not a variant pattern",
                ));
                return None;
            };
            let hit_id = self.fresh_block(arm.span);
            let miss_id = if index + 1 == alternatives.len() {
                else_id
            } else {
                self.fresh_block(arm.span)
            };
            let condition =
                self.variant_probe_condition(*variant, fields, value, scrutinee_place, scrutinee_ty, arm.span)?;
            self.terminate_current(
                MirTerminatorKind::Branch { condition, then_block: hit_id, else_block: miss_id },
                arm.span,
            );
            self.switch_to(hit_id);
            self.bind_variant_payload(alternative, scrutinee_place, scrutinee_ty, arm.span)?;
            self.terminate_current(MirTerminatorKind::Goto(body_id), arm.span);
            self.switch_to(miss_id);
        }
        self.shared_pattern_bindings = previous_shared;

        self.switch_to(body_id);
        self.lower_expr_value(&arm.body);
        *reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), arm.span);

        self.switch_to(else_id);
        Some(())
    }

    /// Branch condition for "the scrutinee is this variant".
    fn variant_probe_condition(
        &mut self,
        variant: DefId,
        fields: &[HirPattern],
        value: &MirOperand,
        scrutinee_place: &MirPlace,
        scrutinee_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let fields = if fields.is_empty()
            && self
                .context
                .variant_fields
                .get(&variant)
                .is_none_or(Vec::is_empty)
        {
            // A unit variant probes as the empty ordered aggregate: its
            // payload map is empty, so equality is variant identity.
            MirAggregateFields::Ordered(Vec::new())
        } else {
            // A bare arm on a payload variant (`casu Moveo ut totum`) probes
            // by re-reading every declared field from the scrutinee — the
            // same aggregate a wildcard-destructuring arm builds. Runner
            // equality on `EnumVariant` compares the payload map too, so an
            // empty aggregate would never match a populated scrutinee.
            self.variant_pattern_probe_fields(variant, scrutinee_place, span)?
        };
        let variant = self.construct_temp(MirAggregateKind::EnumVariant(variant), fields, scrutinee_ty, span);
        Some(self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Eq, lhs: value.clone(), rhs: variant },
            bool_ty,
            span,
        ))
    }

    fn variant_pattern_probe_fields(
        &mut self,
        variant: DefId,
        scrutinee: &MirPlace,
        span: Span,
    ) -> Option<MirAggregateFields> {
        let Some(field_names) = self.context.variant_fields.get(&variant).cloned() else {
            self.errors
                .push(MirError::unsupported(span, "variant payload pattern is missing field metadata"));
            return None;
        };

        Some(MirAggregateFields::Named(
            field_names
                .into_iter()
                .map(|field| {
                    let mut place = scrutinee.clone();
                    place
                        .projections
                        .push(MirProjection::VariantField { variant, field });
                    MirNamedOperand { name: field, value: MirOperand::Place(place) }
                })
                .collect(),
        ))
    }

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
        let Some(field_tys) = self.context.variant_field_tys.get(&variant).cloned() else {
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
                    self.errors.push(MirError::unsupported(
                        span,
                        "nested variant payload patterns before MIR lowering",
                    ));
                    return None;
                }
            }
        }
        Some(())
    }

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
        let parent = *self.context.variant_parents.get(&variant)?;
        let params = self.context.enum_type_params.get(&parent)?;
        let Type::Applied(base, args) = self.types.get(scrutinee_ty.semantic_id()) else {
            return Some(field_ty);
        };
        if !matches!(self.types.get(*base), Type::Enum(def_id) if *def_id == parent) || params.len() != args.len() {
            return Some(field_ty);
        }
        let type_args = args
            .iter()
            .map(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(*id),
                radix_types::AppliedArg::Size(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let bindings = params
            .iter()
            .copied()
            .zip(type_args.into_iter().map(MirType::semantic))
            .collect::<MirGenericBindings>();
        instantiate_existing_generic_type(self.types, field_ty, &bindings, span)
            .map_err(|error| {
                self.errors
                    .push(MirError::validation(error.span, error.message));
            })
            .ok()
    }

    /// The local a pattern binding lives in: a fresh one, or (inside
    /// `casu A aut B`) the one the first alternative already declared.
    fn pattern_binding_local(&mut self, def_id: DefId, name: Symbol, ty: MirType, span: Span) -> MirLocalId {
        if self.shared_pattern_bindings
            && let Some(existing) = self.bindings.get(&def_id)
        {
            return existing.local;
        }
        let local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: local, name: Some(name), ty, mutable: false, span });
        self.bindings.insert(def_id, LocalBinding { local, ty });
        local
    }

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

    /// The switch constant for one literal or negated-literal pattern.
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

    fn literal_switch_constant(
        &mut self,
        literal: &HirLiteral,
        scrutinee_ty: Option<TypeId>,
        span: Span,
    ) -> Option<MirConstant> {
        match literal {
            HirLiteral::Int(value) => match i64::try_from(*value) {
                Ok(value) => Some(MirConstant::Int(value)),
                // Switch patterns on unsigned scrutinees may legitimately reach
                // the upper half of u64; carry them exactly as `UInt`.
                Err(_) => Some(MirConstant::UInt(*value)),
            },
            // decimal-widths D1 successor: a decimal-typed
            // text pattern carries the exact scaled carrier, so the case
            // compares against the same Int carrier the scrutinee stores.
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
                Some(MirConstant::Int(carrier))
            }
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => Some(MirConstant::Float(*value)),
            HirLiteral::String(symbol) => Some(MirConstant::String(*symbol)),
            HirLiteral::Ascii(symbol) => Some(MirConstant::Ascii(*symbol)),
            HirLiteral::Bool(value) => Some(MirConstant::Bool(*value)),
            HirLiteral::Nil => Some(MirConstant::Nil),
            // A case on an `inf` subject beyond `u64` (ruling 43).
            HirLiteral::BigInt(digits) => Some(super::inf_literal_constant(digits)),
            HirLiteral::Octeti(_) | HirLiteral::JsonValor(_) | HirLiteral::Regex(_, _) => {
                self.errors
                    .push(MirError::unsupported(span, "literal pattern before switch MIR lowering"));
                None
            }
        }
    }

    /// Negate a number switch constant for a `casu -N` pattern (D22.2).
    ///
    /// Integer magnitudes negate from their unsigned carrier so `i64::MIN`
    /// (whose magnitude arrives as `UInt`) stays representable.
    fn negated_switch_constant(&mut self, constant: MirConstant, span: Span) -> Option<MirConstant> {
        let negated = match constant {
            MirConstant::Int(value) => value.checked_neg().map(MirConstant::Int),
            MirConstant::UInt(magnitude) => 0i64.checked_sub_unsigned(magnitude).map(MirConstant::Int),
            MirConstant::Float(value) => Some(MirConstant::Float(-value)),
            // `casu -N` on an `inf` subject: negate exactly and re-canonicalize.
            MirConstant::Magnus(digits) => handroll::Magnus::parse_decimal(&digits)
                .ok()
                .map(|value| super::inf_literal_constant(&(-value).to_string())),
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
