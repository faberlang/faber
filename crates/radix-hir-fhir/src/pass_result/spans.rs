//! Full-artifact span ordering (`start <= end`) checks.

use std::collections::BTreeMap;

use radix_hir::{
    HirAnnotation, HirArrayElement, HirBlock, HirCatch, HirExpression, HirExpressionKind,
    HirFunction, HirItem, HirItemKind, HirModule, HirNonNullKind, HirObjectKey,
    HirOptionalChainKind, HirPresentation, HirSpaceExpr, HirSpaceExprKind, HirStatement,
    HirStatementKind, HirTypeForm, HirTypeFormArg,
};
use radix_lexer::Span;

use crate::artifact::{
    HirArtifact, KernelRequirementFailureWire, ProviderCarriageEntryWire, ProviderUnitWire,
};

use super::{PassResultError, PassResultErrorKind, PassStageContext};

#[allow(clippy::result_large_err)]
fn check_span(
    span: Span,
    context: &'static str,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    if span.start > span.end {
        return Err(PassResultError::new(
            PassResultErrorKind::SpanViolation,
            "invalid_span",
            source_path,
            Some(span),
            stage,
            format!(
                "invalid span in {context}: start ({}) > end ({})",
                span.start, span.end
            ),
        ));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
pub(super) fn validate_all_spans(
    artifact: &HirArtifact,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    validate_hir_module_spans(&artifact.hir, source_path, stage)?;
    validate_presentation_spans(&artifact.presentation, source_path, stage)?;
    for row in &artifact.resolver.conversion_rows {
        check_span(row.span, "resolver conversion row", source_path, stage)?;
    }
    for call in &artifact.resolved_generic_calls {
        check_span(call.call_span, "resolved generic call", source_path, stage)?;
    }
    for row in &artifact.shape_obligations.calls {
        for rel in &row.relations {
            check_span(rel.span, "shape call relation", source_path, stage)?;
        }
    }
    for row in &artifact.shape_obligations.call_size_bindings {
        for b in &row.bindings {
            check_span(b.span, "shape call size binding", source_path, stage)?;
        }
    }
    for row in &artifact.shape_obligations.functions {
        for rel in &row.relations {
            check_span(rel.span, "shape function relation", source_path, stage)?;
        }
    }
    for row in &artifact.shape_obligations.stores {
        for rel in &row.relations {
            check_span(rel.span, "shape store relation", source_path, stage)?;
        }
    }
    for row in &artifact.shape_obligations.function_size_bindings {
        for b in &row.bindings {
            check_span(b.span, "shape function size binding", source_path, stage)?;
        }
    }
    for kernel in &artifact.kernel_requirements.kernels {
        for report in &kernel.target_reports {
            for width in &report.widths {
                check_span(width.span, "kernel width requirement", source_path, stage)?;
            }
            for cond in &report.extent_conditions {
                check_span(cond.span, "kernel extent condition", source_path, stage)?;
            }
            for store in &report.trapping_stores {
                check_span(store.span, "kernel trapping store", source_path, stage)?;
            }
            for failure in &report.failures {
                match failure {
                    KernelRequirementFailureWire::UnsupportedIntegerWidth { span, .. }
                    | KernelRequirementFailureWire::UnsupportedFloatWidth { span, .. }
                    | KernelRequirementFailureWire::IntermediateOutOfRange { span, .. }
                    | KernelRequirementFailureWire::StoreOutOfRange { span, .. }
                    | KernelRequirementFailureWire::UnsupportedIntegerRange { span }
                    | KernelRequirementFailureWire::DivideByZeroPossible { span }
                    | KernelRequirementFailureWire::NegativeShiftCountPossible { span }
                    | KernelRequirementFailureWire::TensorEdgePolicyDeferred { span }
                    | KernelRequirementFailureWire::CheckedStoreLoweringUnsupported {
                        span, ..
                    }
                    | KernelRequirementFailureWire::SaturatingLoweringDeferred { span, .. } => {
                        check_span(*span, "kernel requirement failure", source_path, stage)?;
                    }
                    KernelRequirementFailureWire::RecursiveCall
                    | KernelRequirementFailureWire::CalleeNotAdmitted { .. } => {}
                }
            }
        }
    }
    for (_, row) in &artifact.kernel_eligibility.functions {
        for reason in &row.reasons {
            match reason {
                crate::artifact::EligibilityReasonWire::Legality(diag) => {
                    check_span(
                        diag.span,
                        "kernel eligibility diagnostic",
                        source_path,
                        stage,
                    )?;
                }
                crate::artifact::EligibilityReasonWire::OutsideSupportedSubset(span)
                | crate::artifact::EligibilityReasonWire::UnknownCall(span) => {
                    check_span(*span, "kernel eligibility reason", source_path, stage)?;
                }
                _ => {}
            }
        }
    }
    validate_provider_spans(&artifact.provider_units, source_path, stage)?;
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_provider_spans(
    units: &BTreeMap<String, ProviderCarriageEntryWire>,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    for entry in units.values() {
        if let ProviderCarriageEntryWire::Unit(unit) = entry {
            validate_provider_unit_spans(unit, source_path, stage)?;
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_provider_unit_spans(
    unit: &ProviderUnitWire,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    validate_hir_module_spans(&unit.hir, source_path, stage)?;
    for row in &unit.resolver.conversion_rows {
        check_span(row.span, "provider conversion row", source_path, stage)?;
    }
    for call in &unit.resolved_generic_calls {
        check_span(call.call_span, "provider generic call", source_path, stage)?;
    }
    validate_provider_spans(&unit.nested, source_path, stage)
}

#[allow(clippy::result_large_err)]
fn validate_presentation_spans(
    presentation: &HirPresentation,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    for attachment in &presentation.trivia.attachments {
        for item in &attachment.leading {
            let span = match item {
                radix_hir::HirTrivia::CommentLine { span, .. }
                | radix_hir::HirTrivia::Newline { span } => *span,
            };
            check_span(span, "presentation trivia", source_path, stage)?;
        }
    }
    for end in &presentation.trivia.block_ends {
        check_span(end.span, "presentation block end", source_path, stage)?;
    }
    check_span(
        presentation.trivia.program_end.span,
        "presentation program end",
        source_path,
        stage,
    )?;
    if let Some(region) = &presentation.trivia.region {
        check_span(region.span, "presentation region", source_path, stage)?;
    }
    for authored in &presentation.authored_types {
        validate_type_form_spans(&authored.form, source_path, stage)?;
    }
    for hook in &presentation.test_hooks {
        check_span(hook.span, "presentation test hook", source_path, stage)?;
        validate_block_spans(&hook.body, source_path, stage)?;
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_type_form_spans(
    form: &HirTypeForm,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    for arg in &form.args {
        match arg {
            HirTypeFormArg::Type(child) => validate_type_form_spans(child, source_path, stage)?,
            HirTypeFormArg::Space(space) => validate_space_expr_spans(space, source_path, stage)?,
            HirTypeFormArg::Size(_)
            | HirTypeFormArg::Name(_)
            | HirTypeFormArg::Range(_)
            | HirTypeFormArg::Policy(_) => {}
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_hir_module_spans(
    hir: &HirModule,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    for item in &hir.items {
        validate_item_spans(item, source_path, stage)?;
    }
    if let Some(entry) = &hir.entry {
        validate_block_spans(entry, source_path, stage)?;
    }
    for ann in &hir.entry_annotations {
        validate_annotation_spans(ann, source_path, stage)?;
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_item_spans(
    item: &HirItem,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    check_span(item.span, "item", source_path, stage)?;
    for ann in &item.annotations {
        validate_annotation_spans(ann, source_path, stage)?;
    }
    match &item.kind {
        HirItemKind::Function(func) => validate_function_spans(func, source_path, stage)?,
        HirItemKind::Struct(strukt) => {
            for tp in &strukt.type_params {
                check_span(tp.span, "struct type param", source_path, stage)?;
            }
            for field in &strukt.fields {
                check_span(field.span, "struct field", source_path, stage)?;
                for ann in &field.annotations {
                    validate_annotation_spans(ann, source_path, stage)?;
                }
                if let Some(init) = &field.init {
                    validate_expr_spans(init, source_path, stage)?;
                }
            }
            for method in &strukt.methods {
                check_span(method.span, "struct method", source_path, stage)?;
                for ann in &method.annotations {
                    validate_annotation_spans(ann, source_path, stage)?;
                }
                validate_function_spans(&method.func, source_path, stage)?;
            }
        }
        HirItemKind::Enum(decl) => {
            for tp in &decl.type_params {
                check_span(tp.span, "enum type param", source_path, stage)?;
            }
            for field in &decl.commune_fields {
                check_span(field.span, "enum commune field", source_path, stage)?;
            }
            for variant in &decl.variants {
                check_span(variant.span, "enum variant", source_path, stage)?;
                for field in &variant.fields {
                    check_span(field.span, "enum variant field", source_path, stage)?;
                }
            }
        }
        HirItemKind::Interface(iface) => {
            for tp in &iface.type_params {
                check_span(tp.span, "interface type param", source_path, stage)?;
            }
            for size in &iface.sizes {
                check_span(size.span, "interface associated size", source_path, stage)?;
                for ann in &size.annotations {
                    validate_annotation_spans(ann, source_path, stage)?;
                }
            }
            for method in &iface.methods {
                check_span(method.span, "interface method", source_path, stage)?;
                for param in &method.params {
                    check_span(param.span, "interface method param", source_path, stage)?;
                    if let Some(default) = &param.default {
                        validate_expr_spans(default, source_path, stage)?;
                    }
                }
            }
        }
        HirItemKind::TypeAlias(alias) => {
            for tp in &alias.type_params {
                check_span(tp.span, "type alias param", source_path, stage)?;
            }
        }
        HirItemKind::Constant(constant) => {
            validate_expr_spans(&constant.value, source_path, stage)?;
            if let Some(authored) = constant
                .statica
                .as_ref()
                .and_then(|statica| statica.authored.as_deref())
            {
                validate_expr_spans(authored, source_path, stage)?;
            }
        }
        HirItemKind::Space(space) => {
            for tp in &space.type_params {
                check_span(tp.span, "space type param", source_path, stage)?;
            }
            for param in &space.value_params {
                check_span(param.span, "space value param", source_path, stage)?;
                if let Some(default) = &param.default {
                    validate_expr_spans(default, source_path, stage)?;
                }
            }
            if let Some(derived) = &space.derived {
                validate_space_expr_spans(derived, source_path, stage)?;
            }
            for axis in &space.axes {
                check_span(axis.span, "space axis", source_path, stage)?;
                for ann in &axis.annotations {
                    validate_annotation_spans(ann, source_path, stage)?;
                }
                validate_expr_spans(&axis.domain, source_path, stage)?;
            }
            for constraint in &space.constraints {
                check_span(constraint.span, "space constraint", source_path, stage)?;
                for ann in &constraint.annotations {
                    validate_annotation_spans(ann, source_path, stage)?;
                }
                validate_expr_spans(&constraint.predicate, source_path, stage)?;
            }
            for method in &space.methods {
                check_span(method.span, "space method", source_path, stage)?;
                for ann in &method.annotations {
                    validate_annotation_spans(ann, source_path, stage)?;
                }
                validate_expr_spans(&method.body, source_path, stage)?;
            }
        }
        HirItemKind::Schema(_) | HirItemKind::Import(_) => {}
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_function_spans(
    func: &HirFunction,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    for tp in &func.type_params {
        check_span(tp.span, "function type param", source_path, stage)?;
    }
    for param in &func.params {
        check_span(param.span, "function param", source_path, stage)?;
        if let Some(default) = &param.default {
            validate_expr_spans(default, source_path, stage)?;
        }
    }
    if let Some(cli_args) = &func.cli_args {
        check_span(cli_args.span, "function cli_args", source_path, stage)?;
        if let Some(default) = &cli_args.default {
            validate_expr_spans(default, source_path, stage)?;
        }
    }
    if let Some(body) = &func.body {
        validate_block_spans(body, source_path, stage)?;
    }
    if let Some(test) = &func.test {
        check_span(test.span, "function test metadata", source_path, stage)?;
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_annotation_spans(
    ann: &HirAnnotation,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    check_span(ann.span, "annotation", source_path, stage)?;
    for field in &ann.fields {
        check_span(field.span, "annotation field", source_path, stage)?;
        if let radix_hir::HirAnnotationValue::Expr(expr) = &field.value {
            validate_expr_spans(expr, source_path, stage)?;
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_space_expr_spans(
    space: &HirSpaceExpr,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    check_span(space.span, "space expr", source_path, stage)?;
    match &space.kind {
        HirSpaceExprKind::Named { .. } => {}
        HirSpaceExprKind::Paren(inner) | HirSpaceExprKind::Specialize { base: inner, .. } => {
            validate_space_expr_spans(inner, source_path, stage)?;
        }
        HirSpaceExprKind::Apply { base, args } => {
            validate_space_expr_spans(base, source_path, stage)?;
            for arg in args {
                validate_expr_spans(arg, source_path, stage)?;
            }
        }
        HirSpaceExprKind::Binder {
            binder_span,
            domain,
            body,
            ..
        } => {
            check_span(*binder_span, "space binder", source_path, stage)?;
            validate_space_expr_spans(domain, source_path, stage)?;
            validate_space_expr_spans(body, source_path, stage)?;
        }
        HirSpaceExprKind::Refine { base, constraints } => {
            validate_space_expr_spans(base, source_path, stage)?;
            for c in constraints {
                check_span(c.span, "space refinement constraint", source_path, stage)?;
                for ann in &c.annotations {
                    validate_annotation_spans(ann, source_path, stage)?;
                }
                validate_expr_spans(&c.predicate, source_path, stage)?;
            }
        }
        HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | HirSpaceExprKind::Binary { left, right, .. }
        | HirSpaceExprKind::Relation { left, right } => {
            validate_space_expr_spans(left, source_path, stage)?;
            validate_space_expr_spans(right, source_path, stage)?;
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_block_spans(
    block: &HirBlock,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    check_span(block.span, "block", source_path, stage)?;
    if let Some(end) = &block.end {
        check_span(end.span, "block end", source_path, stage)?;
    }
    for stmt in &block.statements {
        validate_stmt_spans(stmt, source_path, stage)?;
    }
    if let Some(expr) = &block.expr {
        validate_expr_spans(expr, source_path, stage)?;
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_stmt_spans(
    stmt: &HirStatement,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    check_span(stmt.span, "statement", source_path, stage)?;
    match &stmt.kind {
        HirStatementKind::Local(local) => {
            if let Some(site) = &local.await_store
                && let Some(inferred_from) = site.inferred_from
            {
                check_span(
                    inferred_from,
                    "await store inferred_from",
                    source_path,
                    stage,
                )?;
            }
            if let Some(init) = &local.init {
                validate_expr_spans(init, source_path, stage)?;
            }
        }
        HirStatementKind::Expr(expr)
        | HirStatementKind::Return(Some(expr))
        | HirStatementKind::ReturnThread(Some(expr))
        | HirStatementKind::ReduceNext(expr) => {
            validate_expr_spans(expr, source_path, stage)?;
        }
        HirStatementKind::IncDec(inc) => validate_expr_spans(&inc.target, source_path, stage)?,
        HirStatementKind::Guard(guard) => {
            for clause in &guard.clauses {
                check_span(clause.span, "guard clause", source_path, stage)?;
                validate_expr_spans(&clause.cond, source_path, stage)?;
                validate_block_spans(&clause.body, source_path, stage)?;
            }
        }
        HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::Pass
        | HirStatementKind::Return(None)
        | HirStatementKind::ReturnThread(None)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => {}
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_catch_spans(
    catch: &HirCatch,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    check_span(catch.span, "catch clause", source_path, stage)?;
    validate_block_spans(&catch.body, source_path, stage)
}

#[allow(clippy::result_large_err)]
fn validate_expr_spans(
    expr: &HirExpression,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    check_span(expr.span, "expression", source_path, stage)?;
    match &expr.kind {
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::ReadLine
        | HirExpressionKind::Embed(_)
        | HirExpressionKind::Error
        | HirExpressionKind::PolicyTest { .. } => {}
        HirExpressionKind::Binary(_, lhs, rhs)
        | HirExpressionKind::Assign(lhs, rhs)
        | HirExpressionKind::Index(lhs, rhs)
        | HirExpressionKind::CopyInto {
            target: lhs,
            value: rhs,
        }
        | HirExpressionKind::SinkInto {
            sink: lhs,
            item: rhs,
        } => {
            validate_expr_spans(lhs, source_path, stage)?;
            validate_expr_spans(rhs, source_path, stage)?;
        }
        HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::Field(inner, _)
        | HirExpressionKind::Comptime(inner)
        | HirExpressionKind::Panic(inner)
        | HirExpressionKind::Throw(inner)
        | HirExpressionKind::LegacySuspend(inner)
        | HirExpressionKind::ReturnAwait(inner)
        | HirExpressionKind::Await(inner)
        | HirExpressionKind::Yield(inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Deref(inner)
        | HirExpressionKind::TypeCheck { expr: inner, .. }
        | HirExpressionKind::Marked { expr: inner, .. }
        | HirExpressionKind::Format { value: inner, .. }
        | HirExpressionKind::Widen { operand: inner, .. } => {
            validate_expr_spans(inner, source_path, stage)?;
        }
        HirExpressionKind::Call(callee, _, args, _)
        | HirExpressionKind::MethodCall(callee, _, _, args, _) => {
            validate_expr_spans(callee, source_path, stage)?;
            for arg in args {
                check_span(arg.span, "call arg", source_path, stage)?;
                validate_expr_spans(&arg.expr, source_path, stage)?;
            }
        }
        HirExpressionKind::Gradient {
            call,
            selected_arguments,
        } => {
            validate_expr_spans(call, source_path, stage)?;
            for sel in selected_arguments {
                validate_expr_spans(sel, source_path, stage)?;
            }
        }
        HirExpressionKind::OptionalChain(base, chain) => {
            validate_expr_spans(base, source_path, stage)?;
            match chain {
                HirOptionalChainKind::Member(_) => {}
                HirOptionalChainKind::Index(idx) => validate_expr_spans(idx, source_path, stage)?,
                HirOptionalChainKind::Call(args) => {
                    for arg in args {
                        check_span(arg.span, "optional chain call arg", source_path, stage)?;
                        validate_expr_spans(&arg.expr, source_path, stage)?;
                    }
                }
            }
        }
        HirExpressionKind::NonNull(base, chain) => {
            validate_expr_spans(base, source_path, stage)?;
            match chain {
                HirNonNullKind::Value | HirNonNullKind::Member(_) => {}
                HirNonNullKind::Index(idx) => validate_expr_spans(idx, source_path, stage)?,
                HirNonNullKind::Call(args) => {
                    for arg in args {
                        check_span(arg.span, "non-null call arg", source_path, stage)?;
                        validate_expr_spans(&arg.expr, source_path, stage)?;
                    }
                }
            }
        }
        HirExpressionKind::Block(block) => {
            validate_block_spans(block, source_path, stage)?;
        }
        HirExpressionKind::Trap(block) => {
            validate_block_spans(block, source_path, stage)?;
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            validate_expr_spans(cond, source_path, stage)?;
            validate_block_spans(then_block, source_path, stage)?;
            if let Some(catch) = then_catch {
                validate_catch_spans(catch, source_path, stage)?;
            }
            if let Some(else_b) = else_block {
                validate_block_spans(else_b, source_path, stage)?;
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            for s in scrutinees {
                validate_expr_spans(s, source_path, stage)?;
            }
            for arm in arms {
                check_span(arm.span, "match arm", source_path, stage)?;
                validate_expr_spans(&arm.body, source_path, stage)?;
            }
        }
        HirExpressionKind::PolicyDispatch {
            param_span, arms, ..
        } => {
            check_span(*param_span, "policy dispatch param", source_path, stage)?;
            for arm in arms {
                check_span(arm.span, "policy dispatch arm", source_path, stage)?;
                validate_expr_spans(&arm.body, source_path, stage)?;
            }
        }
        HirExpressionKind::For {
            iter,
            guard,
            filter,
            body,
            ..
        } => {
            validate_expr_spans(iter, source_path, stage)?;
            if let Some(g) = guard {
                validate_expr_spans(&g.cond, source_path, stage)?;
            }
            if let Some(f) = filter {
                validate_expr_spans(f, source_path, stage)?;
            }
            validate_block_spans(body, source_path, stage)?;
        }
        HirExpressionKind::ForLockstep {
            sources,
            guard,
            filter,
            body,
            ..
        } => {
            for src in sources {
                validate_expr_spans(src, source_path, stage)?;
            }
            if let Some(g) = guard {
                validate_expr_spans(&g.cond, source_path, stage)?;
            }
            if let Some(f) = filter {
                validate_expr_spans(f, source_path, stage)?;
            }
            validate_block_spans(body, source_path, stage)?;
        }
        HirExpressionKind::ForFields {
            source,
            guard,
            filter,
            authored_body,
            steps,
            ..
        } => {
            validate_expr_spans(source, source_path, stage)?;
            if let Some(g) = guard {
                validate_expr_spans(&g.cond, source_path, stage)?;
            }
            if let Some(f) = filter {
                validate_expr_spans(f, source_path, stage)?;
            }
            validate_block_spans(authored_body, source_path, stage)?;
            for step in steps {
                validate_block_spans(&step.body, source_path, stage)?;
            }
        }
        HirExpressionKind::MapFields {
            source,
            additional,
            authored_body,
            steps,
            ..
        } => {
            validate_expr_spans(source, source_path, stage)?;
            for (src, _, _) in additional {
                validate_expr_spans(src, source_path, stage)?;
            }
            validate_block_spans(authored_body, source_path, stage)?;
            for step in steps {
                validate_block_spans(&step.body, source_path, stage)?;
            }
        }
        HirExpressionKind::ForRange { ranges, body, .. } => {
            for r in ranges {
                validate_expr_spans(r, source_path, stage)?;
            }
            validate_block_spans(body, source_path, stage)?;
        }
        HirExpressionKind::Range {
            start, end, step, ..
        } => {
            validate_expr_spans(start, source_path, stage)?;
            validate_expr_spans(end, source_path, stage)?;
            if let Some(s) = step {
                validate_expr_spans(s, source_path, stage)?;
            }
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        } => {
            validate_expr_spans(target, source_path, stage)?;
            validate_expr_spans(source, source_path, stage)?;
            if let Some(rec) = recovery {
                validate_expr_spans(rec, source_path, stage)?;
            }
        }
        HirExpressionKind::Array(elements) => {
            for elem in elements {
                match elem {
                    HirArrayElement::Expr(e) | HirArrayElement::Spread(e) => {
                        validate_expr_spans(e, source_path, stage)?;
                    }
                    HirArrayElement::Infer(span) => {
                        check_span(*span, "array infer element", source_path, stage)?;
                    }
                }
            }
        }
        HirExpressionKind::Struct(_, fields) => {
            for (_, val) in fields {
                validate_expr_spans(val, source_path, stage)?;
            }
        }
        HirExpressionKind::Tuple(elements, _) | HirExpressionKind::FormatCall(_, elements) => {
            for e in elements {
                validate_expr_spans(e, source_path, stage)?;
            }
        }
        HirExpressionKind::Assert(cond, msg) => {
            validate_expr_spans(cond, source_path, stage)?;
            if let Some(m) = msg {
                validate_expr_spans(m, source_path, stage)?;
            }
        }
        HirExpressionKind::Handled { body, catch } => {
            validate_block_spans(body, source_path, stage)?;
            validate_catch_spans(catch, source_path, stage)?;
        }
        HirExpressionKind::CallDefault { body, default, .. } => {
            validate_block_spans(body, source_path, stage)?;
            validate_expr_spans(default, source_path, stage)?;
        }
        HirExpressionKind::Closure(params, _, _, body) => {
            for p in params {
                check_span(p.span, "closure param", source_path, stage)?;
                if let Some(default) = &p.default {
                    validate_expr_spans(default, source_path, stage)?;
                }
            }
            validate_expr_spans(body, source_path, stage)?;
        }
        HirExpressionKind::Ascribe {
            source, entries, ..
        } => {
            validate_expr_spans(source, source_path, stage)?;
            if let Some(fields) = entries {
                for f in fields {
                    match &f.key {
                        HirObjectKey::Ident(_) | HirObjectKey::String(_) => {}
                        HirObjectKey::Computed(e) | HirObjectKey::Spread(e) => {
                            validate_expr_spans(e, source_path, stage)?;
                        }
                    }
                    if let Some(val) = &f.value {
                        validate_expr_spans(val, source_path, stage)?;
                    }
                }
            }
        }
        HirExpressionKind::Conversion {
            source,
            recovery,
            implicit,
            ..
        } => {
            validate_expr_spans(source, source_path, stage)?;
            if let Some(rec) = recovery {
                validate_expr_spans(rec, source_path, stage)?;
            }
            if let Some(site) = implicit
                && let Some(inferred_from) = site.inferred_from
            {
                check_span(
                    inferred_from,
                    "conversion inferred_from",
                    source_path,
                    stage,
                )?;
            }
        }
        HirExpressionKind::Route { opener, .. } => {
            if let Some(op) = opener {
                validate_expr_spans(op, source_path, stage)?;
            }
        }
        HirExpressionKind::Reduction {
            source,
            lockstep,
            group,
            filter,
            body,
            identity,
            prelude,
            ..
        } => {
            validate_expr_spans(source, source_path, stage)?;
            for extra in lockstep {
                validate_expr_spans(&extra.source, source_path, stage)?;
            }
            for stmt in prelude {
                validate_stmt_spans(stmt, source_path, stage)?;
            }
            if let Some(g) = group {
                validate_expr_spans(g, source_path, stage)?;
            }
            if let Some(f) = filter {
                validate_expr_spans(f, source_path, stage)?;
            }
            if let Some(b) = body {
                validate_block_spans(b, source_path, stage)?;
            }
            if let Some(id) = identity {
                validate_expr_spans(id, source_path, stage)?;
            }
        }
        HirExpressionKind::CarriedReduction { init, walk, .. } => {
            validate_expr_spans(init, source_path, stage)?;
            validate_expr_spans(walk, source_path, stage)?;
        }
        HirExpressionKind::CarriedReduce { init, nest, .. } => {
            validate_expr_spans(init, source_path, stage)?;
            validate_expr_spans(nest, source_path, stage)?;
        }
        HirExpressionKind::Scan {
            source,
            group,
            body,
            ..
        } => {
            validate_expr_spans(source, source_path, stage)?;
            if let Some(g) = group {
                validate_expr_spans(g, source_path, stage)?;
            }
            validate_block_spans(body, source_path, stage)?;
        }
        HirExpressionKind::Sort { source, body, .. } => {
            validate_expr_spans(source, source_path, stage)?;
            if let Some(b) = body {
                validate_block_spans(b, source_path, stage)?;
            }
        }
        HirExpressionKind::SortKeys {
            source,
            keys,
            range,
            ..
        } => {
            validate_expr_spans(source, source_path, stage)?;
            for key in keys {
                check_span(key.span, "sort key", source_path, stage)?;
            }
            if let Some(range) = range {
                check_span(range.span, "sort range", source_path, stage)?;
                validate_expr_spans(&range.expr, source_path, stage)?;
            }
        }
        HirExpressionKind::ShapedCompare(cmp) => {
            validate_expr_spans(cmp.operands.left(), source_path, stage)?;
            validate_expr_spans(cmp.operands.right(), source_path, stage)?;
        }
        HirExpressionKind::ShapedConversion(conv) => {
            check_span(
                conv.operator_span,
                "shaped conversion operator",
                source_path,
                stage,
            )?;
            check_span(conv.span, "shaped conversion", source_path, stage)?;
            validate_expr_spans(&conv.source, source_path, stage)?;
            if let Some(rec) = &conv.recovery {
                validate_expr_spans(rec, source_path, stage)?;
            }
        }
        HirExpressionKind::ShapedConversionAssign(assign) => {
            check_span(
                assign.operator_span,
                "shaped conversion assign operator",
                source_path,
                stage,
            )?;
            check_span(assign.span, "shaped conversion assign", source_path, stage)?;
            validate_expr_spans(&assign.target, source_path, stage)?;
            validate_expr_spans(&assign.source, source_path, stage)?;
            if let Some(rec) = &assign.recovery {
                validate_expr_spans(rec, source_path, stage)?;
            }
        }
        HirExpressionKind::PointConstruct { space, fields, .. } => {
            validate_space_expr_spans(space, source_path, stage)?;
            for f in fields {
                match &f.key {
                    HirObjectKey::Ident(_) | HirObjectKey::String(_) => {}
                    HirObjectKey::Computed(e) | HirObjectKey::Spread(e) => {
                        validate_expr_spans(e, source_path, stage)?;
                    }
                }
                if let Some(val) = &f.value {
                    validate_expr_spans(val, source_path, stage)?;
                }
            }
        }
        HirExpressionKind::SpaceSpecialize { space } => {
            validate_space_expr_spans(space, source_path, stage)?;
        }
    }
    Ok(())
}
