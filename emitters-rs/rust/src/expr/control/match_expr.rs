//! Match/`elige` expression lowering.
//!
//! Owns scrutinee emission, pattern dispatch, guard handling, and wildcard
//! fallback. Dispatches to `generate_pattern` for individual arm patterns.

use super::{
    CodeWriter, CodegenError, ExprEmitter, HirBlock, HirExpression, HirExpressionKind, HirLiteral,
    HirMatchArm, HirPattern, Primitive, RustCodegen, Type, TypeId, TypeTable,
    boxed_pattern_bindings, generate_literal, generate_pattern_with_scrutinee_type,
    generate_type_test_pattern, type_from_id, type_test_pattern_is_catchall,
};
use crate::type_shape::type_id_is_dynamic_value;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirCatch, HirStatementKind};

/// Lowering wraps `elige` `cape` as `Handled` around the whole `discerne`.
/// Peel that so the handler guards each arm body, not scrutinee evaluation.
pub(in crate::expr) fn try_generate_handled_match_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    body: &HirBlock,
    catch: &HirCatch,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let Some((scrutinees, arms)) = handled_match_payload(body) else {
        return Ok(false);
    };
    generate_match_expr_with_emitter(emitter, scrutinees, arms, result_ty, Some(catch), false)?;
    Ok(true)
}

fn handled_match_payload(body: &HirBlock) -> Option<(&[HirExpression], &[HirMatchArm])> {
    let body = super::super::handled_effective_body(body);
    let match_expr = match body.statements.as_slice() {
        [] => body.expr.as_deref()?,
        [stmt] if body.expr.is_none() => match &stmt.kind {
            HirStatementKind::Expr(expr) => expr,
            _ => return None,
        },
        _ => return None,
    };
    match &match_expr.kind {
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => Some((scrutinees, arms)),
        _ => None,
    }
}

/// How an arm body is written: as the stored value, or (n5c) as the exact
/// `(i128, u32)` decimal pair so a `discerne` operand of decimal arithmetic
/// rounds only at the store.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmBody {
    Stored,
    ExactDecimal,
}

pub(in crate::expr) fn generate_match_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    result_ty: Option<TypeId>,
    catch: Option<&HirCatch>,
    fn_tail: bool,
) -> Result<(), CodegenError> {
    write_match_expr(
        emitter,
        scrutinees,
        arms,
        result_ty,
        catch,
        ArmBody::Stored,
        fn_tail,
    )
}

/// Emit a `discerne` as a `match` whose arm bodies are exact decimal pairs.
pub(in crate::expr) fn generate_exact_decimal_match_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    write_match_expr(
        emitter,
        scrutinees,
        arms,
        result_ty,
        None,
        ArmBody::ExactDecimal,
        false,
    )
}

fn write_match_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    result_ty: Option<TypeId>,
    catch: Option<&HirCatch>,
    body_mode: ArmBody,
    fn_tail: bool,
) -> Result<(), CodegenError> {
    // A function-tail match whose every arm terminates: the arms that only
    // `redde` write the value, since the match already is the return.
    let value_arms = fn_tail
        && catch.is_none()
        && body_mode == ArmBody::Stored
        && arms.iter().all(|arm| arm_body_terminates(&arm.body));
    let borrow_scrutinee =
        match_reuses_enum_path(emitter.codegen, scrutinees, arms, catch, emitter.types);
    emitter.writer.write("match ");
    if borrow_scrutinee {
        emitter.writer.write("&");
    }
    generate_match_scrutinee_with_emitter(emitter, scrutinees)?;
    emitter.writer.writeln(" {");
    let mut discerne_result = Ok(());
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    let has_wildcard = arms.iter().any(|arm| {
        arm_has_wildcard_pattern(arm)
            || arm.patterns.iter().any(|pattern| {
                type_test_pattern_is_catchall(
                    pattern,
                    scrutinees.first().and_then(|scrutinee| scrutinee.ty),
                    types,
                )
            })
    });
    emitter.writer.indented(|writer| {
        let mut arm_emitter = ExprEmitter::new(codegen, types, writer, policy);
        for (arm_index, arm) in arms.iter().enumerate() {
            if discerne_result.is_err() {
                return;
            }
            let value_literal = dynamic_value_literal(scrutinees, arm, types);
            discerne_result = generate_arm_pattern(
                codegen,
                arm,
                arm_index,
                value_literal.is_some(),
                scrutinees,
                types,
                arm_emitter.writer,
            );
            if let Some(literal) = value_literal {
                arm_emitter.writer.write(" if ");
                arm_emitter
                    .writer
                    .write(&match_value_binding(codegen, arm_index));
                arm_emitter.writer.write(" == faber::Valor::from(");
                if discerne_result.is_ok() {
                    discerne_result = generate_literal(codegen, literal, arm_emitter.writer);
                }
                arm_emitter.writer.write(")");
            }
            arm_emitter.writer.write(" => ");
            if discerne_result.is_err() {
                return;
            }
            let mut borrowed_bindings = Vec::new();
            if borrow_scrutinee {
                for pattern in &arm.patterns {
                    collect_match_bindings(codegen, pattern, &mut borrowed_bindings);
                }
            }
            let mut boxed = Vec::new();
            for pattern in &arm.patterns {
                if discerne_result.is_ok() {
                    discerne_result = boxed_pattern_bindings(codegen, pattern, &mut boxed);
                }
            }
            if discerne_result.is_err() {
                return;
            }
            if borrowed_bindings.is_empty()
                && boxed.is_empty()
                && value_arms
                && let Some(value) = sole_redde_value(&arm.body)
            {
                discerne_result = crate::stmt::generate_return_value_expr(
                    codegen,
                    value,
                    types,
                    arm_emitter.writer,
                    policy,
                );
            } else if borrowed_bindings.is_empty()
                && boxed.is_empty()
                && catch.is_none()
                && body_mode == ArmBody::Stored
                && let Some(print) = sole_sink_statement(codegen, &arm.body)
            {
                // The arm is a single sink write: it is the arm expression, so no
                // block (it declares nothing that could shadow an arm binding).
                discerne_result = arm_emitter.expr(print);
            } else if borrowed_bindings.is_empty() && boxed.is_empty() {
                discerne_result =
                    generate_arm_body_with_cape(&mut arm_emitter, arm, catch, result_ty, body_mode);
            } else {
                // D12.2: recursive payload bindings arrive boxed; unbox them
                // so the body sees the field's Faber carrier.
                arm_emitter.writer.writeln("{");
                let mut body_result = Ok(());
                arm_emitter.writer.indented(|writer| {
                    // Matching by reference keeps the original enum available.
                    // Faber pattern bindings still denote owned values.
                    for name in &borrowed_bindings {
                        writer.writeln(&format!("let {name} = {name}.clone();"));
                    }
                    for (name, carrier) in &boxed {
                        writer.writeln(&match carrier {
                            crate::recursive_fields::BoxedField::Direct => {
                                format!("let {name} = *{name};")
                            }
                            crate::recursive_fields::BoxedField::Nullable => {
                                format!("let {name} = {name}.map(|__boxed| *__boxed);")
                            }
                        });
                    }
                    let mut body_emitter = ExprEmitter::new(codegen, types, writer, policy);
                    body_result = generate_arm_body_with_cape(
                        &mut body_emitter,
                        arm,
                        catch,
                        result_ty,
                        body_mode,
                    );
                    body_emitter.writer.newline();
                });
                arm_emitter.writer.write("}");
                discerne_result = body_result;
            }
            arm_emitter.writer.writeln(",");
        }
        let scrutinee_is_enum = match_scrutinee_is_enum(scrutinees, types);
        let imported_enum_scrutinee =
            scrutinee_is_enum && match_scrutinee_is_imported_enum(scrutinees, types, codegen);
        if !has_wildcard && (!scrutinee_is_enum || imported_enum_scrutinee) {
            // WHY: an imported enum's consumer-side variant remap can drop
            // variants the producer def still emits (payload fails remap), so
            // an arm set the checker proved exhaustive can still miss a
            // variant. The allow keeps the arm warning-free when the remap was
            // complete and the fallback is genuinely unreachable.
            let allow = if imported_enum_scrutinee {
                "#[allow(unreachable_patterns)] "
            } else {
                ""
            };
            // A reachable dropped-variant arm must trap, not fall through with
            // a unit that mismatches the match's value type (E0308).
            if imported_enum_scrutinee
                || value_arms
                || result_ty.is_some_and(|ty| !type_is_unit(ty, types))
            {
                arm_emitter
                    .writer
                    .writeln(&format!("{allow}_ => {{ unreachable!() }},"));
            } else {
                arm_emitter.writer.writeln(&format!("{allow}_ => {{}},"));
            }
        }
    });
    discerne_result?;
    emitter.writer.write("}");
    Ok(())
}

/// Whether an arm body never completes normally: a terminating block, or a
/// bare throw or panic.
fn arm_body_terminates(body: &HirExpression) -> bool {
    match &body.kind {
        HirExpressionKind::Block(block) => {
            radix_codegen_shared::terminates::block_always_terminates(block)
        }
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        _ => false,
    }
}

/// The value of an arm body that is exactly `{ redde value }`.
fn sole_redde_value(body: &HirExpression) -> Option<&HirExpression> {
    let HirExpressionKind::Block(block) = &body.kind else {
        return None;
    };
    if block.expr.is_some() || block.breakable.is_some() {
        return None;
    }
    match block.statements.as_slice() {
        [stmt] => match &stmt.kind {
            HirStatementKind::Return(Some(value)) => Some(value),
            _ => None,
        },
        _ => None,
    }
}

/// A sink write in a single-statement arm body: the one statement
/// whose block adds nothing, since it declares no name and a sink write is already a
/// unit expression. Breakable or `perge`-routed blocks keep their block.
fn sole_sink_statement<'a>(
    codegen: &RustCodegen<'_>,
    body: &'a HirExpression,
) -> Option<&'a HirExpression> {
    let HirExpressionKind::Block(block) = &body.kind else {
        return None;
    };
    if block.expr.is_some()
        || block.breakable.is_some()
        || codegen.perge_routes().wrapper(block).is_some()
    {
        return None;
    }
    match block.statements.as_slice() {
        [stmt] if codegen.perge_routes().open(stmt).is_none() => match &stmt.kind {
            HirStatementKind::Expr(expr)
                if matches!(expr.kind, HirExpressionKind::SinkInto { .. }) =>
            {
                Some(expr)
            }
            _ => None,
        },
        _ => None,
    }
}

fn generate_arm_body_with_cape(
    emitter: &mut ExprEmitter<'_, '_>,
    arm: &HirMatchArm,
    catch: Option<&HirCatch>,
    result_ty: Option<TypeId>,
    body_mode: ArmBody,
) -> Result<(), CodegenError> {
    if body_mode == ArmBody::ExactDecimal {
        return super::super::decimal::write_dec(emitter, &arm.body);
    }
    let Some(catch) = catch else {
        return if let Some(target_ty) = result_ty {
            emitter.expr_as_type(&arm.body, target_ty)
        } else {
            emitter.expr(&arm.body)
        };
    };
    generate_handled_arm_body_block_with_emitter(emitter, &arm.body, catch, result_ty)
}

fn generate_handled_arm_body_block_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    body: &HirExpression,
    catch: &HirCatch,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    let mut result = Ok(());

    emitter.writer.writeln("{");
    emitter.writer.indented(|writer| {
        let mut inner_emitter = ExprEmitter::new(codegen, types, writer, policy);
        result = if let HirExpressionKind::Block(block) = &body.kind {
            super::super::generate_handled_expr_with_emitter(
                &mut inner_emitter,
                result_ty,
                block,
                catch,
            )
        } else {
            let wrapped = HirBlock::simple(Vec::new(), Some(Box::new(body.clone())), body.span);
            super::super::generate_handled_expr_with_emitter(
                &mut inner_emitter,
                result_ty,
                &wrapped,
                catch,
            )
        };
        if result.is_ok() {
            inner_emitter.writer.newline();
        }
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

fn generate_match_scrutinee_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    scrutinees: &[HirExpression],
) -> Result<(), CodegenError> {
    if let [scrutinee] = scrutinees {
        // nn-uvf-codegen-fix: a null-check-narrowed binding keeps its
        // `Option<T>` storage, so a match on the narrowed value must unwrap
        // the scrutinee before the bare variant/literal arms bind.
        emitter.generate_narrowed_owned(scrutinee)?;
        if matches!(
            scrutinee.ty.map(|ty| type_from_id(ty, emitter.types)),
            Some(Type::Primitive(Primitive::String))
        ) {
            emitter.writer.write(".as_str()");
        }
        return Ok(());
    }

    emitter.writer.write("(");
    for (idx, scrutinee) in scrutinees.iter().enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }
        emitter.expr(scrutinee)?;
    }
    emitter.writer.write(")");
    Ok(())
}

/// A by-value Rust pattern can partially move an enum even when the Faber
/// subject is read again in the arm. Borrow that subject and own the bound
/// payloads instead. Leave ordinary consuming matches unchanged.
fn match_reuses_enum_path(
    codegen: &RustCodegen<'_>,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    catch: Option<&HirCatch>,
    types: &TypeTable,
) -> bool {
    let [scrutinee] = scrutinees else {
        return false;
    };
    let HirExpressionKind::Path(subject) = scrutinee.kind else {
        return false;
    };
    if !match_scrutinee_is_enum(scrutinees, types)
        || !arms
            .iter()
            .flat_map(|arm| &arm.patterns)
            .all(borrowable_pattern)
    {
        return false;
    }
    if codegen.binding_reused_or_in_loop(subject) {
        return true;
    }
    struct SubjectUse {
        subject: radix_hir::DefId,
        found: bool,
    }
    impl HirVisitor for SubjectUse {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Path(def) if def == self.subject) {
                self.found = true;
            } else if let HirExpressionKind::Assign(target, value) = &expr.kind {
                // Rebinding the whole subject does not read its old value.
                if !matches!(target.kind, HirExpressionKind::Path(_)) {
                    self.visit_expr(target);
                }
                self.visit_expr(value);
            } else if let HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } = &expr.kind
            {
                if !matches!(target.kind, HirExpressionKind::Path(_)) {
                    self.visit_expr(target);
                }
                self.visit_expr(source);
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
            } else if let HirExpressionKind::ShapedConversionAssign(assignment) = &expr.kind {
                if !matches!(assignment.target.kind, HirExpressionKind::Path(_)) {
                    self.visit_expr(&assignment.target);
                }
                self.visit_expr(&assignment.source);
                if let Some(recovery) = &assignment.recovery {
                    self.visit_expr(recovery);
                }
            } else if !self.found {
                walk_expr(self, expr);
            }
        }
    }
    let mut uses = SubjectUse {
        subject,
        found: false,
    };
    for arm in arms {
        uses.visit_expr(&arm.body);
    }
    if let Some(catch) = catch {
        uses.visit_cape(catch);
    }
    uses.found
}

fn borrowable_pattern(pattern: &HirPattern) -> bool {
    match pattern {
        HirPattern::Wildcard
        | HirPattern::Binding(..)
        | HirPattern::Literal(..)
        | HirPattern::NegatedLiteral(..) => true,
        HirPattern::Alias(_, _, inner) => borrowable_pattern(inner),
        HirPattern::Variant(_, fields) | HirPattern::Or(fields) => {
            fields.iter().all(borrowable_pattern)
        }
        HirPattern::TypeTest { .. } | HirPattern::Family { .. } => false,
    }
}

fn collect_match_bindings(
    codegen: &RustCodegen<'_>,
    pattern: &HirPattern,
    names: &mut Vec<String>,
) {
    match pattern {
        HirPattern::Binding(def, _) | HirPattern::Alias(def, _, _) => {
            let name = codegen.resolve_def(*def).to_owned();
            if !names.contains(&name) {
                names.push(name);
            }
            if let HirPattern::Alias(_, _, inner) = pattern {
                collect_match_bindings(codegen, inner, names);
            }
        }
        HirPattern::Variant(def, fields) => {
            for field in fields {
                // Variant field emission binds an alias directly, without
                // emitting its inner pattern.
                if let HirPattern::Alias(binding, _, _) = field
                    && codegen.variant_info(*def).is_some()
                {
                    let name = codegen.resolve_def(*binding).to_owned();
                    if !names.contains(&name) {
                        names.push(name);
                    }
                } else {
                    collect_match_bindings(codegen, field, names);
                }
            }
        }
        HirPattern::Or(fields) => {
            for field in fields {
                collect_match_bindings(codegen, field, names);
            }
        }
        _ => {}
    }
}

/// The binding a dynamic `valor` literal arm compares against its guard.
fn match_value_binding(codegen: &RustCodegen<'_>, arm_index: usize) -> String {
    codegen.temp_name('q', u32::try_from(arm_index).unwrap_or(u32::MAX))
}

fn generate_arm_pattern(
    codegen: &RustCodegen<'_>,
    arm: &HirMatchArm,
    arm_index: usize,
    bind_dynamic_value_literal: bool,
    scrutinees: &[HirExpression],
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let [pattern] = arm.patterns.as_slice() {
        let scrutinee_ty = scrutinees.first().and_then(|scrutinee| scrutinee.ty);
        if bind_dynamic_value_literal {
            writer.write(&match_value_binding(codegen, arm_index));
            return Ok(());
        }
        if matches!(pattern, HirPattern::TypeTest { .. }) {
            generate_type_test_pattern(codegen, pattern, scrutinee_ty, types, writer)?;
        } else {
            generate_pattern_with_scrutinee_type(codegen, pattern, scrutinee_ty, types, writer)?;
        }
        return Ok(());
    }

    writer.write("(");
    for (idx, pattern) in arm.patterns.iter().enumerate() {
        let scrutinee_ty = scrutinees.get(idx).and_then(|scrutinee| scrutinee.ty);
        if idx > 0 {
            writer.write(", ");
        }
        if matches!(pattern, HirPattern::TypeTest { .. }) {
            generate_type_test_pattern(codegen, pattern, scrutinee_ty, types, writer)?;
        } else {
            generate_pattern_with_scrutinee_type(codegen, pattern, scrutinee_ty, types, writer)?;
        }
    }
    writer.write(")");
    Ok(())
}

fn dynamic_value_literal<'a>(
    scrutinees: &[HirExpression],
    arm: &'a HirMatchArm,
    types: &TypeTable,
) -> Option<&'a HirLiteral> {
    let [scrutinee] = scrutinees else {
        return None;
    };
    if !scrutinee
        .ty
        .is_some_and(|ty| type_id_is_dynamic_value(ty, types))
    {
        return None;
    }
    let [HirPattern::Literal(literal)] = arm.patterns.as_slice() else {
        return None;
    };
    Some(literal)
}

fn arm_has_wildcard_pattern(arm: &HirMatchArm) -> bool {
    arm.patterns
        .iter()
        .any(|pattern| matches!(pattern, HirPattern::Wildcard))
}

fn match_scrutinee_is_enum(scrutinees: &[HirExpression], types: &TypeTable) -> bool {
    matches!(
        scrutinees,
        [scrutinee]
            if scrutinee.ty.is_some_and(|ty| type_is_enum_application_or_plain_enum(ty, types))
    )
}

/// True when the single scrutinee resolves to an enum def registered as an
/// imported nominal type — the shape whose variant metadata the consumer-side
/// remap may have shortened relative to the producer def.
fn match_scrutinee_is_imported_enum(
    scrutinees: &[HirExpression],
    types: &TypeTable,
    codegen: &RustCodegen<'_>,
) -> bool {
    let [scrutinee] = scrutinees else {
        return false;
    };
    let Some(ty) = scrutinee.ty else {
        return false;
    };
    let mut current = ty;
    loop {
        match type_from_id(current, types) {
            Type::Enum(def_id) => {
                return codegen.imported_namespace_type_path(def_id).is_some();
            }
            Type::Applied(base, _) => current = base,
            _ => return false,
        }
    }
}

fn type_is_unit(ty: TypeId, types: &TypeTable) -> bool {
    matches!(type_from_id(ty, types), Type::Primitive(Primitive::Void))
}

fn type_is_enum_application_or_plain_enum(ty: TypeId, types: &TypeTable) -> bool {
    match type_from_id(ty, types) {
        Type::Enum(_) => true,
        Type::Applied(base, _) => type_is_enum_application_or_plain_enum(base, types),
        // U2: a nominal union emits as its sealed wrapper enum; member arms
        // are the wrapper variants, so no wildcard fallback is synthesized.
        Type::Union(members) => crate::heritage::union_is_nominal(&members, types),
        _ => false,
    }
}
