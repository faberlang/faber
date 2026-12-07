//! C emission for scalar range and integer-tensor reductions.

use super::*;

impl Emitter<'_> {
    /// Emit range folds, optional first matches, and boolean count/all/any.
    /// Range extrema, sums and products also support floating terms.
    /// Other reduction shapes keep a named refusal.
    pub(crate) fn range_sum_reduction(
        &mut self,
        expression: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum,
            binding,
            raw_binding,
            prelude,
            filter,
            body,
            identity,
            mutable,
            ..
        } = &expression.kind
        else {
            return Err(not_yet("reduction outside the C range-sum subset"));
        };
        let range_led = matches!(source.kind, HirExpressionKind::Range { .. })
            || lockstep
                .iter()
                .any(|extra| matches!(extra.source.kind, HirExpressionKind::Range { .. }));
        if !range_led {
            if let Some(error) =
                crate::error::reduction_binder_conversion_refusal_if_carried(expression)
            {
                return Err(error);
            }
        }
        if range_led {
            let conversions = raw_binding.iter().map(|raw| (*raw, *binding)).chain(
                lockstep
                    .iter()
                    .filter_map(|extra| extra.raw_binding.map(|raw| (raw, Some(extra.binding)))),
            );
            let pairs = conversions.collect::<Vec<_>>();
            let valid = pairs.len() == prelude.len() && pairs.iter().zip(prelude).all(|((raw, bound), stmt)| {
                matches!((&stmt.kind, bound),
                    (radix_hir::HirStatementKind::Local(local), Some((id, _)))
                        if local.def_id == *id && raw.0 != *id && !local.is_await && !local.runtime_provided
                        && matches!(&local.init, Some(HirExpression {
                            kind: HirExpressionKind::Conversion { source, .. }, ..
                        }) if matches!(source.kind, HirExpressionKind::Path(id) if id == raw.0)))
            });
            if !valid {
                return Err(crate::error::reduction_binder_conversion_refusal());
            }
        }
        let float_tensor_source = !range_led && source.ty.is_some_and(|ty| {
            matches!(classify(self.type_view(), ty), Ok(Ty::Tensor(elem)) if matches!(elem.ty(), Ty::Float | Ty::Float32))
        });
        let float_tensor = float_tensor_source
            && lockstep.is_empty()
            && source.ty.is_some_and(
                |ty| match crate::tensor::tensor_shape_rank(self.types, ty) {
                    Some(1) => true,
                    Some(2) => *op == radix_hir::HirReductionOp::First,
                    _ => false,
                },
            );
        if float_tensor_source && lockstep.is_empty() && !float_tensor {
            return Err(not_yet("floating tensor reduction outside rank one"));
        }
        if float_tensor && !coordinates.is_empty() && !walk_coordinates.is_empty() {
            return Err(not_yet(
                "floating tensor reduction with multiple coordinate heads",
            ));
        }
        let integer_tensor = !range_led && lockstep.is_empty() && source.ty.is_some_and(|ty| {
            crate::tensor::tensor_shape_rank(self.types, ty).is_some_and(|rank| (1..=2).contains(&rank))
                && matches!(classify(self.type_view(), ty), Ok(Ty::Tensor(elem)) if elem.ty() == Ty::Int)
        });
        let indexed_tensor = float_tensor || integer_tensor;
        let walk_coordinates = if indexed_tensor && walk_coordinates.is_empty() {
            coordinates
        } else {
            walk_coordinates
        };
        if !walk_coordinates.is_empty()
            && indexed_tensor
            && source
                .ty
                .and_then(|ty| crate::tensor::tensor_shape_rank(self.types, ty))
                != Some(walk_coordinates.len())
        {
            return Err(not_yet("tensor reduction with incomplete coordinates"));
        }
        if !matches!(
            op,
            radix_hir::HirReductionOp::Sum
                | radix_hir::HirReductionOp::Product
                | radix_hir::HirReductionOp::Max
                | radix_hir::HirReductionOp::Min
                | radix_hir::HirReductionOp::Count
                | radix_hir::HirReductionOp::All
                | radix_hir::HirReductionOp::Any
                | radix_hir::HirReductionOp::First
        ) || (!coordinates.is_empty() && !(indexed_tensor && coordinates.len() <= 2))
            || (!lockstep.is_empty() && !range_led)
            || (walk_coordinates.len() > 1 && !(indexed_tensor && walk_coordinates.len() == 2))
            || (lockstep.is_empty() && !walk_coordinates.is_empty() && !indexed_tensor)
            || group.is_some()
            || filum.is_some()
            || identity.is_some()
        {
            return Err(not_yet("reduction outside the C range-sum subset"));
        }
        let (prefix, term) = match body.as_ref() {
            None => (&[][..], None),
            Some(body) if body.expr.is_some() => (body.statements.as_slice(), body.expr.as_deref()),
            Some(body) => match body.statements.split_last() {
                Some((statement, prefix)) => match &statement.kind {
                    radix_hir::HirStatementKind::Return(Some(term)) => (prefix, Some(term)),
                    _ => return Err(not_yet("range-sum term outside a single return")),
                },
                None => return Err(not_yet("range-sum term outside a single return")),
            },
        };
        // A nested return or loop jump cannot be emitted as an enclosing-function exit.
        use radix_hir::visit::HirVisitor;
        struct Exits(bool);
        impl HirVisitor for Exits {
            fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
                if matches!(
                    stmt.kind,
                    radix_hir::HirStatementKind::Return(_)
                        | radix_hir::HirStatementKind::ReturnThread(_)
                        | radix_hir::HirStatementKind::Break
                        | radix_hir::HirStatementKind::Continue
                        | radix_hir::HirStatementKind::ReduceNext(_)
                        | radix_hir::HirStatementKind::ReduceStop
                        | radix_hir::HirStatementKind::UnsupportedReduceStop
                ) {
                    self.0 = true;
                }
                radix_hir::visit::walk_stmt(self, stmt);
            }
        }
        let mut exits = Exits(false);
        for statement in prefix {
            exits.visit_stmt(statement);
        }
        if exits.0 {
            return Err(not_yet("range-sum term outside a single return"));
        }
        if !prefix.is_empty()
            && !indexed_tensor
            && !matches!(
                op,
                radix_hir::HirReductionOp::First
                    | radix_hir::HirReductionOp::Max
                    | radix_hir::HirReductionOp::Min
            )
        {
            return Err(not_yet("range-sum term outside a single return"));
        }

        if term.is_none() && (filter.is_some() || !prelude.is_empty()) {
            return Err(not_yet(
                "range reduction conversion or filter without a term body",
            ));
        }

        use radix_hir::HirReductionOp;
        if *op == HirReductionOp::First {
            // A floating tensor first returns the source element, not the
            // predicate value, and still evaluates every predicate.
            if float_tensor {
                let inner = match expression
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                {
                    Some(Ty::Opt(inner @ (Inner::Float | Inner::Float32))) => inner,
                    _ => {
                        return Err(not_yet(
                            "floating tensor first outside optional float result",
                        ));
                    }
                };
                let Some(binding) = *binding else {
                    return Err(not_yet("floating tensor first without a body"));
                };
                let Some(term) = term else {
                    return Err(not_yet("floating tensor first without a body"));
                };
                let c_type = if inner == Inner::Float32 {
                    "float"
                } else {
                    "double"
                };
                let n = self.temps;
                self.temps += 1;
                let seen = format!("faber_seen{n}");
                let first = format!("faber_first{n}");
                let candidate = format!("faber_candidate{n}");
                let predicate = format!("faber_predicate{n}");
                let mut text =
                    format!("(__extension__ ({{ bool {seen} = false; {c_type} {first} = 0; ");
                self.range_reduction_with_body(
                    &mut text, binding, source, lockstep, *raw_binding, prelude,
                    filter.as_deref(), walk_coordinates, *mutable,
                    |emitter, out| {
                        let local = emitter.locals.get(&binding.0)
                            .ok_or_else(|| not_yet("floating tensor first without an element binding"))?;
                        if local.ty != inner.ty() && !(local.ty == Ty::Float32 && inner == Inner::Float) {
                            return Err(not_yet("floating tensor first with mismatched element class"));
                        }
                        emitter.line(out, &format!("{c_type} {candidate} = {};", local.name));
                        for statement in prefix { emitter.statement(out, statement)?; }
                        let value = emitter.expr(term)?;
                        if value.value != Value::Truth {
                            return Err(unsupported("first tensor reduction term that is not boolean"));
                        }
                        emitter.line(out, &format!("bool {predicate} = {};", value.text));
                        emitter.line(out, &format!("if (!{seen} && {predicate}) {{ {first} = {candidate}; {seen} = true; }}"));
                        Ok(())
                    },
                )?;
                self.need_class(Ty::Opt(inner));
                text.push_str(&format!("((faber_opt_f64){{{seen}, {first}}}); }}))"));
                return Ok(Operand::new(text, Value::Opt(inner)).with_effect(true));
            }
            let Some(binding) = *binding else {
                if term.is_some() {
                    return Err(not_yet("range reduction without an element binding"));
                }
                if !matches!(
                    expression
                        .ty
                        .map(|ty| classify(self.type_view(), ty))
                        .transpose()?,
                    Some(Ty::Opt(Inner::Int))
                ) {
                    return Err(not_yet("range first outside optional integer result"));
                }
                let n = self.temps;
                self.temps += 1;
                let seen = format!("faber_seen{n}");
                let first = format!("faber_first{n}");
                let candidate = format!("faber_candidate{n}");
                let mut text =
                    format!("(__extension__ ({{ bool {seen} = false; int64_t {first} = 0; ");
                self.range_reduction_with_value(
                    &mut text,
                    source,
                    lockstep,
                    walk_coordinates,
                    *mutable,
                    |emitter, out, value| {
                        emitter.line(out, &format!("int64_t {candidate} = (int64_t)({value});"));
                        emitter.line(
                            out,
                            &format!("if (!{seen}) {{ {first} = {candidate}; {seen} = true; }}"),
                        );
                        Ok(())
                    },
                )?;
                self.need_class(Ty::Opt(Inner::Int));
                text.push_str(&format!("((faber_opt_i64){{{seen}, {first}}}); }}))"));
                return Ok(Operand::new(text, Value::Opt(Inner::Int)).with_effect(true));
            };
            let Some(term) = term else {
                return Err(not_yet("first range reduction without a body"));
            };
            if !matches!(
                expression
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?,
                Some(Ty::Opt(Inner::Int))
            ) {
                return Err(not_yet("range first outside optional integer result"));
            }
            let n = self.temps;
            self.temps += 1;
            let seen = format!("faber_seen{n}");
            let first = format!("faber_first{n}");
            let candidate = format!("faber_candidate{n}");
            let predicate = format!("faber_predicate{n}");
            let mut text = format!("(__extension__ ({{ bool {seen} = false; int64_t {first} = 0; ");
            self.range_reduction_with_body(
                &mut text,
                binding,
                source,
                lockstep,
                *raw_binding,
                prelude,
                filter.as_deref(),
                walk_coordinates,
                *mutable,
                |emitter, out| {
                    let local = emitter
                        .locals
                        .get(&raw_binding.unwrap_or(binding).0)
                        .ok_or_else(|| not_yet("range reduction without an element binding"))?;
                    if local.ty != Ty::Int {
                        return Err(not_yet("range first outside integer elements"));
                    }
                    emitter.line(out, &format!("int64_t {candidate} = {};", local.name));
                    for statement in prefix { emitter.statement(out, statement)?; }
                    let value = emitter.expr(term)?;
                    if value.value != Value::Truth {
                        return Err(unsupported(
                            "first range reduction term that is not boolean",
                        ));
                    }
                    emitter.line(out, &format!("bool {predicate} = {};", value.text));
                    emitter.line(
                        out,
                        &format!(
                            "if (!{seen} && {predicate}) {{ {first} = {candidate}; {seen} = true; }}"
                        ),
                    );
                    Ok(())
                },
            )?;
            self.need_class(Ty::Opt(Inner::Int));
            text.push_str(&format!("((faber_opt_i64){{{seen}, {first}}}); }}))"));
            return Ok(Operand::new(text, Value::Opt(Inner::Int)).with_effect(true));
        }
        if matches!(op, HirReductionOp::Max | HirReductionOp::Min) {
            let result = expression
                .ty
                .map(|ty| classify(self.type_view(), ty))
                .transpose()?;
            if let Some(
                class @ (Ty::Float | Ty::Float32 | Ty::Opt(Inner::Float) | Ty::Opt(Inner::Float32)),
            ) = result
            {
                let Some(term) = term else {
                    return Err(not_yet("floating range extremum without a body"));
                };
                let Some(binding) = *binding else {
                    return Err(not_yet("range reduction without an element binding"));
                };
                let (inner, optional) = match class {
                    Ty::Float => (Inner::Float, false),
                    Ty::Float32 => (Inner::Float32, false),
                    Ty::Opt(inner) => (inner, true),
                    _ => return Err(unsupported("floating range extremum result class")),
                };
                let c_type = if inner == Inner::Float32 {
                    "float"
                } else {
                    "double"
                };
                let n = self.temps;
                self.temps += 1;
                let best = format!("faber_best{n}");
                let seen = format!("faber_seen{n}");
                let candidate = format!("faber_candidate{n}");
                let cmp = if *op == HirReductionOp::Max { ">" } else { "<" };
                self.support.need(Helper::Float);
                let mut text =
                    format!("(__extension__ ({{ bool {seen} = false; {c_type} {best} = 0; ");
                self.range_reduction_with_body(&mut text, binding, source, lockstep, *raw_binding, prelude, filter.as_deref(), walk_coordinates, *mutable, |emitter, out| {
                    for statement in prefix { emitter.statement(out, statement)?; }
                    let value = emitter.expr(term)?;
                    if value.value != Value::from(inner.ty()) { return Err(unsupported("floating range extremum term that is not float")); }
                    emitter.line(out, &format!("{c_type} {candidate} = {};", value.text));
                    emitter.line(out, &format!("if (!{seen} || (!isnan({candidate}) && (isnan({best}) || {candidate} {cmp} {best}))) {{ {best} = {candidate}; {seen} = true; }}"));
                    Ok(())
                })?;
                if optional {
                    self.need_class(Ty::Opt(inner));
                    text.push_str(&format!("((faber_opt_f64){{{seen}, {best}}}); }}))"));
                    return Ok(Operand::new(text, Value::Opt(inner)).with_effect(true));
                }
                text.push_str(&format!("{best}; }}))"));
                return Ok(Operand::new(text, Value::from(inner.ty())).with_effect(true));
            }
            let (optional, wide) = match result {
                Some(Ty::Int) => (false, false),
                Some(Ty::WideInt) => (false, true),
                Some(Ty::Opt(Inner::Int)) => (true, false),
                // Narrow integer terms fit the i64 result carrier. U64 does not;
                // it needs a separate unsigned result path rather than narrowing.
                Some(Ty::Sized(width)) if width != crate::ty::IntWidth::U64 => (false, false),
                _ => return Err(not_yet("range extremum outside plain integer result")),
            };
            let n = self.temps;
            self.temps += 1;
            let best = format!("faber_best{n}");
            let seen = format!("faber_seen{n}");
            let candidate = format!("faber_candidate{n}");
            let cmp = if *op == HirReductionOp::Max { ">" } else { "<" };
            let mut text =
                format!("(__extension__ ({{ bool {seen} = false; faber_i128 {best} = 0; ");
            let update = |emitter: &mut Self, out: &mut String, value: &str| {
                emitter.line(
                    out,
                    &format!("faber_i128 {candidate} = (faber_i128)({value});"),
                );
                emitter.line(out, &format!("if (!{seen} || {candidate} {cmp} {best}) {{ {best} = {candidate}; {seen} = true; }}"));
            };
            if let Some(term) = term {
                let Some(binding) = *binding else {
                    return Err(not_yet("range reduction without an element binding"));
                };
                self.range_reduction_with_body(
                    &mut text,
                    binding,
                    source,
                    lockstep,
                    *raw_binding,
                    prelude,
                    filter.as_deref(),
                    walk_coordinates,
                    *mutable,
                    |emitter, out| {
                        for statement in prefix {
                            emitter.statement(out, statement)?;
                        }
                        let value = emitter.expr(term)?;
                        if !matches!(value.value, Value::Int | Value::Exact) {
                            return Err(unsupported(
                                "range extremum term that is not a finite integer",
                            ));
                        }
                        update(emitter, out, &value.text);
                        Ok(())
                    },
                )?;
            } else {
                if binding.is_some() {
                    return Err(not_yet("range reduction with incomplete body metadata"));
                }
                self.range_reduction_with_value(
                    &mut text,
                    source,
                    lockstep,
                    walk_coordinates,
                    *mutable,
                    |emitter, out, value| {
                        update(emitter, out, value);
                        Ok(())
                    },
                )?;
            }
            self.support.need(Helper::StoreI64);
            if optional {
                self.need_class(Ty::Opt(Inner::Int));
                text.push_str(&format!(
                    "((faber_opt_i64){{{seen}, faber_store_i64({best}, \"range extremum\")}}); }}))"
                ));
                return Ok(Operand::new(text, Value::Opt(Inner::Int)).with_effect(true));
            }
            if wide {
                text.push_str(&format!("{best}; }}))"));
                return Ok(Operand::new(text, Value::Exact).with_effect(true));
            }
            text.push_str(&format!(
                "faber_store_i64({best}, \"range extremum\"); }}))"
            ));
            return Ok(Operand::new(text, Value::Int).with_effect(true));
        }
        if matches!(
            op,
            HirReductionOp::Count | HirReductionOp::All | HirReductionOp::Any
        ) {
            if *op == HirReductionOp::Count && term.is_none() {
                if binding.is_some() {
                    return Err(not_yet("range reduction with incomplete body metadata"));
                }
                let accumulator = format!("faber_t{}", self.temps);
                self.temps += 1;
                let mut text = format!("(__extension__ ({{ faber_i128 {accumulator} = 0; ");
                self.range_reduction_with_value(
                    &mut text,
                    source,
                    lockstep,
                    walk_coordinates,
                    *mutable,
                    |emitter, out, _value| {
                        emitter.line(
                            out,
                            &format!("{accumulator} = faber_add({accumulator}, (faber_i128)1);"),
                        );
                        Ok(())
                    },
                )?;
                text.push_str(&accumulator);
                text.push_str("; }))");
                return Ok(Operand::new(text, Value::Exact).with_effect(true));
            }
            let Some(term) = term else {
                return Err(not_yet("boolean range reduction without a body"));
            };
            let Some(binding) = *binding else {
                return Err(not_yet("range reduction without an element binding"));
            };
            let accumulator = format!("faber_t{}", self.temps);
            self.temps += 1;
            let count = *op == HirReductionOp::Count;
            let (ty, initial, value_type) = if count {
                ("faber_i128", "0", Value::Exact)
            } else {
                (
                    "bool",
                    if *op == HirReductionOp::All {
                        "true"
                    } else {
                        "false"
                    },
                    Value::Truth,
                )
            };
            let mut text = format!("(__extension__ ({{ {ty} {accumulator} = {initial}; ");
            self.range_reduction_with_body(
                &mut text,
                binding,
                source,
                lockstep,
                *raw_binding,
                prelude,
                filter.as_deref(),
                walk_coordinates,
                *mutable,
                |emitter, out| {
                    for statement in prefix {
                        emitter.statement(out, statement)?;
                    }
                    let value = emitter.expr(term)?;
                    if value.value != Value::Truth {
                        return Err(unsupported(
                            "boolean range reduction term that is not boolean",
                        ));
                    }
                    let update = match op {
                        HirReductionOp::Count => format!(
                            "{accumulator} = faber_add({accumulator}, (faber_i128)({}));",
                            value.text
                        ),
                        // Evaluate the term first on every iteration, even after the
                        // result is known; logical operators avoid tautological
                        // bitwise-to-bool warnings for constant predicates.
                        HirReductionOp::All => {
                            format!("{accumulator} = ({}) && {accumulator};", value.text)
                        }
                        _ => format!("{accumulator} = ({}) || {accumulator};", value.text),
                    };
                    emitter.line(out, &update);
                    Ok(())
                },
            )?;
            text.push_str(&accumulator);
            text.push_str("; }))");
            return Ok(Operand::new(text, value_type).with_effect(true));
        }

        let result_class = if range_led || float_tensor {
            expression
                .ty
                .and_then(|ty| classify(self.type_view(), ty).ok())
        } else {
            None
        };
        if matches!(result_class, Some(Ty::Float32 | Ty::Float)) {
            let (c_type, value_type) = if result_class == Some(Ty::Float32) {
                ("float", Value::Float32)
            } else {
                ("double", Value::Float)
            };
            let (initial, operator) = if *op == HirReductionOp::Product {
                ("1.0", "*")
            } else {
                ("0.0", "+")
            };
            let accumulator = format!("faber_t{}", self.temps);
            self.temps += 1;
            let mut text = format!("(__extension__ ({{ {c_type} {accumulator} = {initial}; ");
            if let Some(term) = term {
                let Some(binding) = *binding else {
                    return Err(not_yet("range reduction without an element binding"));
                };
                self.range_reduction_with_body(
                    &mut text,
                    binding,
                    source,
                    lockstep,
                    *raw_binding,
                    prelude,
                    filter.as_deref(),
                    walk_coordinates,
                    *mutable,
                    |emitter, out| {
                        for statement in prefix {
                            emitter.statement(out, statement)?;
                        }
                        let value = emitter.expr(term)?;
                        if !matches!(value.value, Value::Float32 | Value::Float) {
                            return Err(unsupported(
                                "floating range reduction term that is not float",
                            ));
                        }
                        emitter.line(
                            out,
                            &format!(
                                "{accumulator} = ({c_type})({accumulator} {operator} ({}));",
                                value.text
                            ),
                        );
                        Ok(())
                    },
                )?;
            } else {
                if !float_tensor || binding.is_some() {
                    return Err(not_yet(
                        "floating reduction without a tensor body or source",
                    ));
                }
                self.range_reduction_with_value(
                    &mut text,
                    source,
                    lockstep,
                    walk_coordinates,
                    *mutable,
                    |emitter, out, value| {
                        emitter.line(
                            out,
                            &format!(
                                "{accumulator} = ({c_type})({accumulator} {operator} ({value}));"
                            ),
                        );
                        Ok(())
                    },
                )?;
            }
            text.push_str(&format!("{accumulator}; }}))"));
            return Ok(Operand::new(text, value_type).with_effect(true));
        }

        if *op == HirReductionOp::Product
            && self.modular_mode == ModularMode::Plain
            && lockstep.is_empty()
            && !*mutable
            && !self.current_is_static_body()
            && let (Some(term), Some(binding)) = (term, *binding)
            && self.proven_wide_range_product(source, binding.0, term)
        {
            self.support.need(Helper::BigInt);
            let accumulator = format!("faber_t{}", self.temps);
            self.temps += 1;
            let mut text = format!(
                "(__extension__ ({{ faber_magnus {accumulator} = faber_magnus_from_u64(faber_a, 1); "
            );
            self.range_reduction_with_body(
                &mut text,
                binding,
                source,
                lockstep,
                *raw_binding,
                prelude,
                filter.as_deref(),
                walk_coordinates,
                *mutable,
                |emitter, out| {
                    let previous = emitter.modular_mode;
                    emitter.modular_mode = ModularMode::ExactWide;
                    let value = emitter.expr(term);
                    emitter.modular_mode = previous;
                    let value = value?;
                    let value = emitter.magnus_value(&value);
                    emitter.line(
                        out,
                        &format!(
                            "{accumulator} = faber_magnus_mul(faber_a, {accumulator}, {value});"
                        ),
                    );
                    Ok(())
                },
            )?;
            text.push_str(&format!("{accumulator}; }}))"));
            return Ok(Operand::new(text, Value::BigInt).with_effect(true));
        }

        let (identity, helper) = if *op == radix_hir::HirReductionOp::Product {
            self.support.need(Helper::Mul);
            (1, "faber_mul")
        } else {
            (0, "faber_add")
        };
        let accumulator = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut text =
            format!("(__extension__ ({{ faber_i128 {accumulator} = INT64_C({identity}); ");
        if let Some(term) = term {
            let Some(binding) = *binding else {
                return Err(not_yet("range sum without an element binding"));
            };
            self.range_reduction_with_body(
                &mut text,
                binding,
                source,
                lockstep,
                *raw_binding,
                prelude,
                filter.as_deref(),
                walk_coordinates,
                *mutable,
                |emitter, out| {
                    for statement in prefix {
                        emitter.statement(out, statement)?;
                    }
                    let value = emitter.expr(term)?;
                    if !matches!(value.value, Value::Int | Value::Exact) {
                        return Err(unsupported("range-sum term that is not a finite integer"));
                    }
                    emitter.line(
                        out,
                        &format!(
                            "{accumulator} = {helper}({accumulator}, (faber_i128)({}));",
                            value.text
                        ),
                    );
                    Ok(())
                },
            )?;
        } else {
            self.range_reduction_with_value(
                &mut text,
                source,
                lockstep,
                walk_coordinates,
                *mutable,
                |emitter, out, value| {
                    emitter.line(
                        out,
                        &format!("{accumulator} = {helper}({accumulator}, (faber_i128)({value}));"),
                    );
                    Ok(())
                },
            )?;
        }
        text.push_str(&accumulator);
        text.push_str("; }))");
        Ok(Operand::new(text, Value::Exact).with_effect(true))
    }

    /// Select the arena carrier only when a constant implied range and every
    /// intermediate prove the product fits a signed 256-bit inferred carrier.
    fn proven_wide_range_product(
        &mut self,
        source: &HirExpression,
        binding: DefId,
        term: &HirExpression,
    ) -> bool {
        let HirExpressionKind::Range {
            end,
            step: None,
            implied_start: true,
            kind,
            ..
        } = &source.kind
        else {
            return false;
        };
        let Some((end, same)) = self.exact_i128_interval(end) else {
            return false;
        };
        if end != same || end < 0 {
            return false;
        }
        let inclusive = matches!(kind, radix_hir::HirRangeKind::Inclusive);
        let Some(count) = end.checked_add(i128::from(inclusive)) else {
            return false;
        };
        if !(2..=255).contains(&count) {
            return false;
        }
        let old = self.range_bounds.insert(binding, (0, count - 1));
        let interval = self.exact_i128_interval(term);
        // Only select the wide path when an unfiltered term can exceed the old cap.
        // A filter may omit that term, so its consumers must accept either result.
        let necessarily_wide = (0..count).any(|index| {
            self.range_bounds.insert(binding, (index, index));
            self.exact_i128_interval(term)
                .is_some_and(|(lo, hi)| lo > CAP_MAX || hi < CAP_MIN)
        });
        if let Some(bounds) = old {
            self.range_bounds.insert(binding, bounds);
        } else {
            self.range_bounds.remove(&binding);
        }
        let Some((lo, hi)) = interval else {
            return false;
        };
        if !necessarily_wide {
            return false;
        }
        if lo >= CAP_MIN && hi <= CAP_MAX {
            return false;
        }
        let magnitude = lo.unsigned_abs().max(hi.unsigned_abs());
        let bits = u128::BITS - magnitude.leading_zeros();
        let total = u128::from(bits) * count as u128;
        total > 128 && total <= 255
    }
}
