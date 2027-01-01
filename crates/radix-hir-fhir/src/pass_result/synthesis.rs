//! Validation of bounded synthesized private helper functions for HIR pass outputs.

use std::collections::BTreeSet;

use handroll::FxHashSet;
use radix_hir::{HirExpressionKind, HirId, HirItem, HirItemKind, HirStatementKind, HirUnOp};
use radix_lexer::Span;
use radix_syntax::CallablePosture;
use radix_types::{CLOSURE_LIFT_DEF_ID_BASE, DefId, USER_DEF_ID_BASE};

use crate::artifact::{
    EligibilityReasonWire, EligibilityStatusWire, FunctionEligibilityWire, FunctionFactWire,
    HirArtifact,
};
use crate::callable_discipline::CallableDisciplineKeyWire;
use crate::validate::{collect_all_def_ids_for_pass, collect_all_hir_ids_for_pass};

use super::delta::{
    ScalarIntDomain, describe_scalar_int_domain, is_plain_int_literal, is_signed_scalar_int_domain,
    parse_signed_int_literal, resolve_scalar_int_domain, scalar_int_domains_match,
};
use super::{PassResultError, PassResultErrorKind, PassStageContext, SynthesizedPrivateHelper};

fn span_within(outer: Span, inner: Span) -> bool {
    outer.start <= outer.end
        && inner.start <= inner.end
        && outer.start <= inner.start
        && inner.end <= outer.end
}

fn minimal_synthesized_function_fact() -> FunctionFactWire {
    FunctionFactWire {
        has_direct_failure: false,
        may_fail: false,
        is_async: false,
        is_generator: false,
        requires_await: false,
        call_edges: Vec::new(),
        captures: Vec::new(),
        param_modes: Vec::new(),
        err_ty: None,
    }
}

fn minimal_synthesized_kernel_eligibility() -> FunctionEligibilityWire {
    FunctionEligibilityWire {
        status: EligibilityStatusWire::Unproven,
        reasons: vec![EligibilityReasonWire::MissingAnalysis],
        dependencies: Vec::new(),
    }
}

fn collect_existing_top_level_names(previous: &HirArtifact) -> FxHashSet<&str> {
    let resolve =
        |sym: radix_lexer::Symbol| previous.interner.get(sym.0 as usize).map(String::as_str);
    let mut names = FxHashSet::default();
    for item in &previous.hir.items {
        match &item.kind {
            HirItemKind::Function(f) => {
                if let Some(s) = resolve(f.name) {
                    names.insert(s);
                }
            }
            HirItemKind::Struct(s) => {
                if let Some(name) = resolve(s.name) {
                    names.insert(name);
                }
            }
            HirItemKind::Enum(e) => {
                if let Some(name) = resolve(e.name) {
                    names.insert(name);
                }
            }
            HirItemKind::Interface(i) => {
                if let Some(name) = resolve(i.name) {
                    names.insert(name);
                }
            }
            HirItemKind::TypeAlias(a) => {
                if let Some(name) = resolve(a.name) {
                    names.insert(name);
                }
            }
            HirItemKind::Schema(s) => {
                if let Some(name) = resolve(s.name) {
                    names.insert(name);
                }
            }
            HirItemKind::Constant(c) => {
                if let Some(name) = resolve(c.name) {
                    names.insert(name);
                }
            }
            HirItemKind::Space(s) => {
                if let Some(name) = resolve(s.name) {
                    names.insert(name);
                }
            }
            HirItemKind::Import(imp) => {
                for imported in &imp.items {
                    if let Some(name) = resolve(imported.alias.unwrap_or(imported.name)) {
                        names.insert(name);
                    }
                }
            }
        }
    }
    names
}

#[allow(clippy::result_large_err)]
pub(super) fn check_interner_append_only_prefix(
    previous: &HirArtifact,
    proposed: &HirArtifact,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    if proposed.interner.len() < previous.interner.len()
        || proposed.interner[..previous.interner.len()] != previous.interner[..]
    {
        return Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            "mutated_interner",
            source_path,
            None,
            stage,
            "pass mutated pre-existing symbol interner entries",
        ));
    }
    for appended in &proposed.interner[previous.interner.len()..] {
        if appended.is_empty() || appended.contains('\0') {
            return Err(PassResultError::new(
                PassResultErrorKind::RetainedFactMutation,
                "mutated_interner",
                source_path,
                None,
                stage,
                "pass appended empty or NUL-containing interner symbol",
            ));
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err, clippy::too_many_lines)]
pub(super) fn validate_synthesized_private_helpers(
    previous: &HirArtifact,
    proposed: &HirArtifact,
    stage: Option<&PassStageContext>,
) -> Result<Vec<SynthesizedPrivateHelper>, PassResultError> {
    let source_path = previous.source_identity.relative_path.as_str();
    let prev_def_ids = collect_all_def_ids_for_pass(previous);
    let prev_hir_ids = collect_all_hir_ids_for_pass(previous);
    let existing_top_level_names = collect_existing_top_level_names(previous);

    let mut seen_synth_defs = FxHashSet::default();
    let mut seen_synth_hir_ids = FxHashSet::default();
    let mut seen_synth_names = FxHashSet::default();
    let mut used_appended_symbols = BTreeSet::new();
    let mut synthesized = Vec::new();

    for item in &proposed.hir.items[previous.hir.items.len()..] {
        let helper = validate_single_synthesized_helper(
            previous,
            proposed,
            item,
            &prev_def_ids,
            &prev_hir_ids,
            &existing_top_level_names,
            &mut seen_synth_defs,
            &mut seen_synth_hir_ids,
            &mut seen_synth_names,
            &mut used_appended_symbols,
            source_path,
            stage,
        )?;
        synthesized.push(helper);
    }

    let expected_appended = proposed.interner.len() - previous.interner.len();
    if used_appended_symbols.len() != expected_appended {
        return Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            "mutated_interner",
            source_path,
            None,
            stage,
            "pass appended unused interner entries beyond synthesized helper names",
        ));
    }

    validate_synthesized_function_facts(previous, proposed, &seen_synth_defs, source_path, stage)?;
    validate_synthesized_callable_discipline(
        previous,
        proposed,
        &seen_synth_defs,
        source_path,
        stage,
    )?;

    Ok(synthesized)
}

#[allow(
    clippy::result_large_err,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn validate_single_synthesized_helper<'a>(
    previous: &HirArtifact,
    proposed: &'a HirArtifact,
    item: &HirItem,
    prev_def_ids: &FxHashSet<DefId>,
    prev_hir_ids: &FxHashSet<HirId>,
    existing_top_level_names: &FxHashSet<&str>,
    seen_synth_defs: &mut FxHashSet<DefId>,
    seen_synth_hir_ids: &mut FxHashSet<HirId>,
    seen_synth_names: &mut FxHashSet<&'a str>,
    used_appended_symbols: &mut BTreeSet<usize>,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<SynthesizedPrivateHelper, PassResultError> {
    let HirItemKind::Function(func) = &item.kind else {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "added_or_removed_item",
            source_path,
            Some(item.span),
            stage,
            "synthesized top-level item must be a function",
        ));
    };
    let Some(body) = &func.body else {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "added_or_removed_item",
            source_path,
            Some(item.span),
            stage,
            "pass added a bodyless declaration",
        ));
    };
    if !item.annotations.is_empty() {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "synthesized_helper_annotations",
            source_path,
            Some(item.span),
            stage,
            "synthesized private helper must not carry annotations, visibility exports, or authority attributes",
        ));
    }

    if item.def_id.0 < USER_DEF_ID_BASE || item.def_id.0 >= CLOSURE_LIFT_DEF_ID_BASE {
        return Err(PassResultError::new(
            PassResultErrorKind::ArtifactIntegrity,
            "invalid_synthesized_def_id",
            source_path,
            Some(item.span),
            stage,
            format!(
                "synthesized helper DefId({}) must lie in the local user/hir-synthetic range",
                item.def_id.0
            ),
        ));
    }
    if prev_def_ids.contains(&item.def_id) || !seen_synth_defs.insert(item.def_id) {
        return Err(PassResultError::new(
            PassResultErrorKind::ArtifactIntegrity,
            "reused_def_id",
            source_path,
            Some(item.span),
            stage,
            format!(
                "synthesized helper reuses existing DefId({})",
                item.def_id.0
            ),
        ));
    }
    check_fresh_hir_id(
        item.id,
        item.span,
        prev_hir_ids,
        seen_synth_hir_ids,
        source_path,
        stage,
    )?;

    let name_idx = func.name.0 as usize;
    let Some(name_str) = proposed.interner.get(name_idx).map(String::as_str) else {
        return Err(PassResultError::new(
            PassResultErrorKind::ArtifactIntegrity,
            "dangling_index",
            source_path,
            Some(item.span),
            stage,
            format!(
                "dangling Symbol({}) for synthesized helper name",
                func.name.0
            ),
        ));
    };
    if existing_top_level_names.contains(name_str) || !seen_synth_names.insert(name_str) {
        return Err(PassResultError::new(
            PassResultErrorKind::ArtifactIntegrity,
            "duplicate_function_name",
            source_path,
            Some(item.span),
            stage,
            format!("synthesized helper name `{name_str}` collides with an existing declaration"),
        ));
    }
    if name_idx < previous.interner.len() {
        return Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            "non_fresh_helper_name",
            source_path,
            Some(item.span),
            stage,
            format!(
                "synthesized helper name `{name_str}` must be freshly appended to interner rather than reusing index {name_idx}"
            ),
        ));
    }
    used_appended_symbols.insert(name_idx);

    if !func.type_params.is_empty() {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "synthesized_helper_generic",
            source_path,
            Some(item.span),
            stage,
            "synthesized private helper must be non-generic",
        ));
    }
    if !func.params.is_empty() || func.cli_args.is_some() {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "synthesized_helper_params",
            source_path,
            Some(item.span),
            stage,
            "synthesized private helper must be parameterless",
        ));
    }
    if func.err_ty.is_some() {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "synthesized_helper_failable",
            source_path,
            Some(item.span),
            stage,
            "synthesized private helper must not declare an alternate error exit",
        ));
    }
    if func.posture != CallablePosture::SyncFinite
        || func.is_async
        || func.is_generator
        || func.is_capturing
        || func.is_kernel
        || func.is_pure
        || func.is_readonly
        || func.is_static
        || func.is_arena
        || func.test.is_some()
        || func.field_walk_template
        || func.field_walk_instance
    {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "synthesized_helper_qualifiers",
            source_path,
            Some(item.span),
            stage,
            "synthesized private helper must be an ordinary synchronous non-kernel non-method function",
        ));
    }

    let Some(ret_ty) = func.ret_ty else {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "missing_return_type",
            source_path,
            Some(item.span),
            stage,
            "synthesized private helper must declare a scalar signed integer return type",
        ));
    };
    if (ret_ty.0 as usize) >= previous.types.type_count() {
        return Err(PassResultError::new(
            PassResultErrorKind::ArtifactIntegrity,
            "dangling_index",
            source_path,
            Some(item.span),
            stage,
            format!(
                "synthesized helper return TypeId({}) is outside immutable previous.types",
                ret_ty.0
            ),
        ));
    }
    let Some(domain) = resolve_scalar_int_domain(&previous.types, ret_ty) else {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "wrong_return_type",
            source_path,
            Some(item.span),
            stage,
            format!(
                "synthesized helper return TypeId({}) is not a plain scalar integer type",
                ret_ty.0
            ),
        ));
    };
    if !is_signed_scalar_int_domain(domain) {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "wrong_return_type",
            source_path,
            Some(item.span),
            stage,
            format!(
                "synthesized helper return type {} must be a signed scalar integer type",
                describe_scalar_int_domain(&previous.types, ret_ty, domain)
            ),
        ));
    }

    if body.discipline != Default::default()
        || body.breakable.is_some()
        || body.end.is_some()
        || body.expr.is_some()
        || body.statements.len() != 1
    {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "synthesized_helper_body",
            source_path,
            Some(body.span),
            stage,
            "synthesized private helper body must contain only a single direct return statement",
        ));
    }

    let stmt = &body.statements[0];
    check_fresh_hir_id(
        stmt.id,
        stmt.span,
        prev_hir_ids,
        seen_synth_hir_ids,
        source_path,
        stage,
    )?;
    let HirStatementKind::Return(Some(expr)) = &stmt.kind else {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "synthesized_helper_body",
            source_path,
            Some(stmt.span),
            stage,
            "synthesized private helper statement must be a direct value return",
        ));
    };
    check_fresh_hir_id(
        expr.id,
        expr.span,
        prev_hir_ids,
        seen_synth_hir_ids,
        source_path,
        stage,
    )?;

    let (lit, inner_opt) = match &expr.kind {
        HirExpressionKind::Literal(lit) => (lit, None),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            check_fresh_hir_id(
                inner.id,
                inner.span,
                prev_hir_ids,
                seen_synth_hir_ids,
                source_path,
                stage,
            )?;
            let HirExpressionKind::Literal(lit) = &inner.kind else {
                return Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "synthesized_helper_body",
                    source_path,
                    Some(inner.span),
                    stage,
                    "synthesized private helper return must be a direct signed integer literal",
                ));
            };
            (lit, Some(inner.as_ref()))
        }
        _ => {
            return Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "synthesized_helper_body",
                source_path,
                Some(expr.span),
                stage,
                "synthesized private helper return must be a direct signed integer literal",
            ));
        }
    };

    if !is_plain_int_literal(lit) {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "non_integer_literal",
            source_path,
            Some(expr.span),
            stage,
            "synthesized private helper return must be a plain decimal integer literal",
        ));
    }

    for lit_ty in [expr.ty, inner_opt.and_then(|inner| inner.ty)]
        .into_iter()
        .flatten()
    {
        check_literal_expr_type(
            previous,
            ret_ty,
            domain,
            lit_ty,
            expr.span,
            source_path,
            stage,
        )?;
    }

    let val = parse_signed_int_literal(lit, inner_opt.is_some(), expr.span, source_path, stage)?;
    if !domain.contains(&val) {
        return Err(PassResultError::new(
            PassResultErrorKind::IntegerLiteralOutOfRange,
            "out_of_range_integer_literal",
            source_path,
            Some(expr.span),
            stage,
            format!(
                "integer literal {} is out of range for return type {}",
                val.to_string_radix(handroll::Radix::Dec),
                describe_scalar_int_domain(&previous.types, ret_ty, domain)
            ),
        ));
    }

    validate_synthesized_spans(
        previous,
        item.span,
        body.span,
        stmt.span,
        expr.span,
        inner_opt.map(|inner| inner.span),
        source_path,
        stage,
    )?;

    Ok(SynthesizedPrivateHelper {
        def_id: item.def_id,
        item_id: item.id,
        name_symbol: func.name,
        name: name_str.to_owned(),
        ret_ty,
        return_value: val.to_string_radix(handroll::Radix::Dec),
        span: item.span,
    })
}

#[allow(clippy::result_large_err)]
fn check_fresh_hir_id(
    id: HirId,
    span: Span,
    prev_hir_ids: &FxHashSet<HirId>,
    seen_synth_hir_ids: &mut FxHashSet<HirId>,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    if prev_hir_ids.contains(&id) || !seen_synth_hir_ids.insert(id) {
        return Err(PassResultError::new(
            PassResultErrorKind::ArtifactIntegrity,
            "reused_hir_id",
            source_path,
            Some(span),
            stage,
            format!(
                "synthesized helper reuses existing or duplicate HirId({})",
                id.0
            ),
        ));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn check_literal_expr_type(
    previous: &HirArtifact,
    ret_ty: radix_types::TypeId,
    ret_domain: ScalarIntDomain,
    expr_ty: radix_types::TypeId,
    span: Span,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let Some(expr_domain) = resolve_scalar_int_domain(&previous.types, expr_ty) else {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "wrong_expr_type",
            source_path,
            Some(span),
            stage,
            format!(
                "return expression TypeId({}) is not a scalar integer type",
                expr_ty.0
            ),
        ));
    };
    if !scalar_int_domains_match(ret_domain, expr_domain) {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "mismatched_return_expr_type",
            source_path,
            Some(span),
            stage,
            format!(
                "return expression TypeId({}) does not match declared function return TypeId({})",
                expr_ty.0, ret_ty.0
            ),
        ));
    }
    Ok(())
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn validate_synthesized_spans(
    previous: &HirArtifact,
    item_span: Span,
    body_span: Span,
    stmt_span: Span,
    expr_span: Span,
    inner_span: Option<Span>,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let nested_ok = span_within(item_span, body_span)
        && span_within(body_span, stmt_span)
        && span_within(stmt_span, expr_span)
        && inner_span.is_none_or(|inner| span_within(expr_span, inner));
    if !nested_ok {
        return Err(PassResultError::new(
            PassResultErrorKind::SpanViolation,
            "fabricated_span",
            source_path,
            Some(item_span),
            stage,
            "synthesized helper child spans must nest inside the synthesized item span",
        ));
    }
    let derived_from_prev_decl = previous
        .hir
        .items
        .iter()
        .any(|decl| span_within(decl.span, item_span));
    if !derived_from_prev_decl {
        return Err(PassResultError::new(
            PassResultErrorKind::SpanViolation,
            "fabricated_span",
            source_path,
            Some(item_span),
            stage,
            "synthesized helper span must be derived within an existing declaration span",
        ));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_synthesized_function_facts(
    previous: &HirArtifact,
    proposed: &HirArtifact,
    synth_defs: &FxHashSet<DefId>,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let expected_minimal = minimal_synthesized_function_fact();
    let mut seen_defs = FxHashSet::default();
    let mut retained = Vec::with_capacity(previous.function_facts.entries.len());

    for (def_id, fact) in &proposed.function_facts.entries {
        if !seen_defs.insert(*def_id) {
            return Err(PassResultError::new(
                PassResultErrorKind::RetainedFactMutation,
                "mutated_function_facts",
                source_path,
                None,
                stage,
                format!("duplicate function_facts entry for DefId({})", def_id.0),
            ));
        }
        if synth_defs.contains(def_id) {
            if *fact != expected_minimal {
                return Err(PassResultError::new(
                    PassResultErrorKind::RetainedFactMutation,
                    "mutated_function_facts",
                    source_path,
                    None,
                    stage,
                    format!(
                        "synthesized helper DefId({}) carries non-minimal or authority-bearing function_facts",
                        def_id.0
                    ),
                ));
            }
        } else {
            retained.push((*def_id, fact.clone()));
        }
    }

    if retained != previous.function_facts.entries {
        return Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            "mutated_function_facts",
            source_path,
            None,
            stage,
            "pass mutated pre-existing function_facts entries",
        ));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_synthesized_callable_discipline(
    previous: &HirArtifact,
    proposed: &HirArtifact,
    synth_defs: &FxHashSet<DefId>,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let mut seen_synth = FxHashSet::default();
    let mut retained = Vec::with_capacity(previous.callable_discipline.len());

    for row in &proposed.callable_discipline {
        if let CallableDisciplineKeyWire::Function(def_id) = row.key
            && synth_defs.contains(&def_id)
        {
            if !seen_synth.insert(def_id)
                || row.authored_pure
                || row.authored_static
                || row.settled_pure
                || row.settled_static
            {
                return Err(PassResultError::new(
                    PassResultErrorKind::RetainedFactMutation,
                    "mutated_callable_discipline",
                    source_path,
                    None,
                    stage,
                    format!(
                        "synthesized helper DefId({}) carries fabricated or duplicate callable_discipline flags",
                        def_id.0
                    ),
                ));
            }
            continue;
        }
        retained.push(*row);
    }

    if retained != previous.callable_discipline {
        return Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            "mutated_callable_discipline",
            source_path,
            None,
            stage,
            "pass mutated pre-existing callable_discipline entries",
        ));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
pub(super) fn validate_synthesized_kernel_eligibility(
    previous: &HirArtifact,
    proposed: &HirArtifact,
    helpers: &[SynthesizedPrivateHelper],
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let synth_defs: FxHashSet<DefId> = helpers.iter().map(|helper| helper.def_id).collect();
    let expected_row = minimal_synthesized_kernel_eligibility();
    let mut seen_synth = FxHashSet::default();
    let mut retained = Vec::with_capacity(previous.kernel_eligibility.functions.len());

    for (def_id, row) in &proposed.kernel_eligibility.functions {
        if synth_defs.contains(def_id) {
            if !seen_synth.insert(*def_id) || *row != expected_row {
                return Err(PassResultError::new(
                    PassResultErrorKind::RetainedFactMutation,
                    "mutated_kernel_eligibility",
                    source_path,
                    None,
                    stage,
                    format!(
                        "synthesized helper DefId({}) must carry Unproven/MissingAnalysis kernel_eligibility with no dependencies",
                        def_id.0
                    ),
                ));
            }
        } else {
            retained.push((*def_id, row.clone()));
        }
    }

    if seen_synth.len() != synth_defs.len() || retained != previous.kernel_eligibility.functions {
        return Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            "mutated_kernel_eligibility",
            source_path,
            None,
            stage,
            "pass mutated pre-existing kernel_eligibility entries or omitted synthesized helper row",
        ));
    }
    Ok(())
}
