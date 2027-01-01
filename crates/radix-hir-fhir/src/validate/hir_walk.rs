use super::*;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};

fn point_type(
    mut ty: radix_types::TypeId,
    checks: &IntegrityChecks<'_>,
) -> Result<bool, HirArtifactError> {
    let mut applied = false;
    for _ in 0..checks.types.len() {
        checks.check_type(ty)?;
        match &checks.types[ty.0 as usize] {
            radix_types::Type::Alias(_, inner) | radix_types::Type::Ref(_, inner) => ty = *inner,
            radix_types::Type::Applied(base, _) => {
                applied = true;
                ty = *base;
            }
            radix_types::Type::Point(_) => return Ok(true),
            // A generic alias may substitute a point here; the wire does not prove otherwise.
            radix_types::Type::Param(_) if applied => return Ok(true),
            _ => return Ok(false),
        }
    }
    Err(HirArtifactError::MalformedSnapshot {
        kind: "types",
        detail: "cyclic closure type".to_owned(),
    })
}

fn underlying_type<'a>(
    mut ty: radix_types::TypeId,
    checks: &'a IntegrityChecks<'_>,
) -> Result<&'a radix_types::Type, HirArtifactError> {
    for _ in 0..checks.types.len() {
        checks.check_type(ty)?;
        match &checks.types[ty.0 as usize] {
            radix_types::Type::Alias(_, inner) | radix_types::Type::Ref(_, inner) => ty = *inner,
            other => return Ok(other),
        }
    }
    Err(HirArtifactError::MalformedSnapshot {
        kind: "types",
        detail: "cyclic closure type".to_owned(),
    })
}

fn struct_fields<'a>(
    def: radix_types::DefId,
    checks: &'a IntegrityChecks<'_>,
) -> Option<&'a [radix_hir::HirField]> {
    checks.hir.items.iter().find_map(|item| {
        if item.def_id == def
            && let HirItemKind::Struct(decl) = &item.kind
            && decl.type_params.is_empty()
        {
            Some(decl.fields.as_slice())
        } else {
            None
        }
    })
}

fn validate_call_points(
    callee: &radix_hir::HirExpression,
    args: &[radix_hir::HirCallArg],
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    let Some(ty) = callee.ty else { return Ok(()) };
    let radix_types::Type::Func(sig) = underlying_type(ty, checks)? else {
        return Ok(());
    };
    let named = if let HirExpressionKind::Path(def) = callee.kind {
        checks.hir.items.iter().find_map(|item| {
            if item.def_id == def
                && let HirItemKind::Function(func) = &item.kind
            {
                Some(func.params.as_slice())
            } else {
                None
            }
        })
    } else {
        None
    };
    for (index, arg) in args.iter().enumerate() {
        if arg.spread {
            continue;
        }
        let index = match arg.name {
            Some(name) => named.and_then(|params| params.iter().position(|p| p.name == name)),
            None => Some(index),
        };
        if let Some(param) = index.and_then(|index| sig.params.get(index)) {
            validate_point_value(Some(param.ty), &arg.expr, checks)?;
        }
    }
    Ok(())
}

fn closure_admission_error() -> HirArtifactError {
    HirArtifactError::MalformedSnapshot {
        kind: "closure admission",
        detail: "point-typed closure requires revalidated mapping admission".to_owned(),
    }
}

fn block_returns_closure(block: &radix_hir::HirBlock) -> bool {
    block.expr.as_deref().is_some_and(contains_closure)
}

fn contains_closure(expr: &radix_hir::HirExpression) -> bool {
    use HirExpressionKind as K;
    match &expr.kind {
        K::Closure(..) => true,
        K::Block(body) => block_returns_closure(body),
        K::Trap(body) => block_returns_closure(body),
        K::If {
            then_block,
            then_catch,
            else_block,
            ..
        } => {
            block_returns_closure(then_block)
                || then_catch
                    .as_ref()
                    .is_some_and(|catch| block_returns_closure(&catch.body))
                || else_block.as_ref().is_some_and(block_returns_closure)
        }
        K::Match { arms, .. } => arms.iter().any(|arm| contains_closure(&arm.body)),
        K::PolicyDispatch { arms, .. } => arms.iter().any(|arm| contains_closure(&arm.body)),
        K::Marked { expr, .. } | K::Ascribe { source: expr, .. } => contains_closure(expr),
        K::Handled { body, catch } => {
            block_returns_closure(body) || block_returns_closure(&catch.body)
        }
        K::CallDefault { body, default, .. } => {
            block_returns_closure(body) || contains_closure(default)
        }
        K::Binary(radix_hir::HirBinOp::Coalesce, lhs, rhs) => {
            contains_closure(lhs) || contains_closure(rhs)
        }
        _ => false,
    }
}

fn validate_point_value(
    ty: Option<radix_types::TypeId>,
    expr: &radix_hir::HirExpression,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    if let Some(ty) = ty
        && point_type(ty, checks)?
        && contains_closure(expr)
    {
        return Err(closure_admission_error());
    }
    Ok(())
}

fn validate_point_returns(
    ty: Option<radix_types::TypeId>,
    body: &radix_hir::HirBlock,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    let Some(ty) = ty else { return Ok(()) };
    if !point_type(ty, checks)? {
        return Ok(());
    }
    struct Returns(bool);
    impl HirVisitor for Returns {
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            if let HirStatementKind::Return(Some(expr)) = &stmt.kind
                && contains_closure(expr)
            {
                self.0 = true;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if !matches!(expr.kind, HirExpressionKind::Closure(..)) {
                walk_expr(self, expr);
            }
        }
    }
    let mut returns = Returns(body.expr.as_deref().is_some_and(contains_closure));
    walk_block(&mut returns, body);
    if returns.0 {
        return Err(closure_admission_error());
    }
    Ok(())
}

/// Check the type witness of a generic default when present.
///
/// `None` is no default; a `Magnitudo` default is a literal with no arena edge.
pub(super) fn validate_type_param_default(
    default: Option<&radix_types::SemanticGenericParamDefault>,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    match default {
        Some(radix_types::SemanticGenericParamDefault::Type(ty)) => checks.check_type(*ty)?,
        Some(radix_types::SemanticGenericParamDefault::Size(_))
        | Some(radix_types::SemanticGenericParamDefault::PolicyName(_))
        | Some(radix_types::SemanticGenericParamDefault::Policy(_))
        | None => {}
    }
    Ok(())
}

/// Check a HIR generic parameter's identity, name, constraint, and optional default.
///
/// Definition membership was collected from the owner; this does not prove
/// default compatibility or satisfaction of the declared constraint.
pub(super) fn validate_type_param(
    tp: &radix_hir::HirTypeParam,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_def(tp.def_id)?;
    checks.check_symbol(tp.name)?;
    if let Some(domain) = &tp.domain {
        match domain {
            radix_hir::HirTypeParamDomain::Named {
                enum_name, members, ..
            } => {
                checks.check_symbol(*enum_name)?;
                for member in members {
                    checks.check_symbol(*member)?;
                }
            }
            radix_hir::HirTypeParamDomain::Members(members) => {
                for member in members {
                    checks.check_symbol(*member)?;
                }
            }
        }
    }
    match &tp.constraint {
        radix_hir::HirTypeParamConstraint::Any => {}
        radix_hir::HirTypeParamConstraint::OneOf(tys) => {
            for ty in tys {
                checks.check_type(*ty)?;
            }
        }
        radix_hir::HirTypeParamConstraint::Implements(bounds) => {
            for bound in bounds {
                checks.check_def_with_kinds(
                    bound.contract,
                    &[ExternalDefKind::Interface],
                    "type param contract bound",
                )?;
                for ty in &bound.args {
                    checks.check_type(*ty)?;
                }
            }
        }
        radix_hir::HirTypeParamConstraint::Float
        | radix_hir::HirTypeParamConstraint::Signed
        | radix_hir::HirTypeParamConstraint::Unsigned
        | radix_hir::HirTypeParamConstraint::Bits
        | radix_hir::HirTypeParamConstraint::Word
        | radix_hir::HirTypeParamConstraint::Page
        | radix_hir::HirTypeParamConstraint::Decimal => {}
    }
    validate_type_param_default(tp.default.as_ref(), checks)
}

/// Check constraint references in type-arena and exported function signatures.
///
/// `Any` and empty constraint lists add no references. Contract membership and
/// type bounds do not establish that a bound is satisfied or names an interface.
pub(super) fn validate_generic_param_constraint(
    constraint: &radix_types::TypeParamConstraint,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    match constraint {
        radix_types::TypeParamConstraint::Any => {}
        radix_types::TypeParamConstraint::OneOf(tys) => {
            for ty in tys {
                checks.check_type(*ty)?;
            }
        }
        radix_types::TypeParamConstraint::Implements(bounds) => {
            for bound in bounds {
                checks.check_def_with_kinds(
                    bound.contract,
                    &[ExternalDefKind::Interface],
                    "generic param contract bound",
                )?;
                for ty in &bound.args {
                    checks.check_type(*ty)?;
                }
            }
        }
        radix_types::TypeParamConstraint::Float
        | radix_types::TypeParamConstraint::Signed
        | radix_types::TypeParamConstraint::Unsigned
        | radix_types::TypeParamConstraint::Bits
        | radix_types::TypeParamConstraint::Word
        | radix_types::TypeParamConstraint::Page
        | radix_types::TypeParamConstraint::Decimal => {}
    }
    Ok(())
}

pub(super) fn validate_generic_param_domain(
    param: &radix_types::GenericParamDescriptor,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    if let Some(domain) = &param.domain {
        for member in &domain.members {
            checks.check_symbol(*member)?;
        }
    }
    Ok(())
}

/// Validate optional deprecation symbols against the artifact's interner.
pub(super) fn validate_deprecation(
    deprecation: Option<&radix_hir::HirDeprecation>,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    if let Some(dep) = deprecation {
        if let Some(s) = dep.since {
            checks.check_symbol(s)?;
        }
        if let Some(s) = dep.note {
            checks.check_symbol(s)?;
        }
        if let Some(s) = dep.replace {
            checks.check_symbol(s)?;
        }
        if let Some(s) = dep.retired {
            checks.check_symbol(s)?;
        }
    }
    Ok(())
}

/// Validate all symbols and definition IDs in a module's deprecation table.
pub(super) fn validate_deprecation_table(
    table: &radix_hir::HirDeprecationTable,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    validate_deprecation(table.module.as_ref(), checks)?;
    for policy in &table.module_policies {
        for target in &policy.targets {
            checks.check_symbol(*target)?;
        }
    }
    for (def_id, dep) in &table.defs {
        checks.check_def(*def_id)?;
        validate_deprecation(Some(dep), checks)?;
    }
    for (owner_def, member, dep) in &table.members {
        checks.check_def(*owner_def)?;
        checks.check_symbol(*member)?;
        validate_deprecation(Some(dep), checks)?;
    }
    Ok(())
}

/// Validate each item's IDs and annotations before its variant-specific payload.
pub(super) fn validate_items(
    items: &[radix_hir::HirItem],
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    let mut seen_defs = FxHashSet::default();
    let mut seen_ids = FxHashSet::default();
    for item in items {
        checks.check_hir(item.id)?;
        checks.check_def(item.def_id)?;
        if !seen_defs.insert(item.def_id) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "hir",
                detail: format!("duplicate top-level item DefId({})", item.def_id.0),
            });
        }
        if !seen_ids.insert(item.id) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "hir",
                detail: format!("duplicate top-level item HirId({})", item.id.0),
            });
        }
        for ann in &item.annotations {
            validate_annotation(ann, checks)?;
        }
        validate_item_kind(&item.kind, checks)?;
    }
    Ok(())
}

/// Check callable types, names, defaults, optional body, and test-metadata symbols.
///
/// Missing return/error annotations or bodies are allowed; this is not a
/// declaration-completeness check or a requirement that every function be executable.
pub(super) fn validate_function(
    func: &radix_hir::HirFunction,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_symbol(func.name)?;
    for tp in &func.type_params {
        validate_type_param(tp, checks)?;
    }
    for param in &func.params {
        checks.check_def(param.def_id)?;
        checks.check_symbol(param.name)?;
        checks.check_type(param.ty)?;
        if let Some(ref init) = param.default {
            validate_point_value(Some(param.ty), init, checks)?;
            validate_expr(init, checks)?;
        }
    }
    if let Some(ref cli_args) = func.cli_args {
        checks.check_def(cli_args.def_id)?;
        checks.check_symbol(cli_args.name)?;
        checks.check_type(cli_args.ty)?;
        if let Some(ref init) = cli_args.default {
            validate_point_value(Some(cli_args.ty), init, checks)?;
            validate_expr(init, checks)?;
        }
    }
    if let Some(ty) = func.ret_ty {
        checks.check_type(ty)?;
    }
    if let Some(ty) = func.err_ty {
        checks.check_type(ty)?;
    }
    if let Some(ref body) = func.body {
        validate_point_returns(func.ret_ty, body, checks)?;
    }
    if !func.field_walk_template
        && let Some(ref body) = func.body
    {
        validate_block(body, checks)?;
    }
    if let Some(ref test_meta) = func.test {
        let len = func.body.as_ref().map_or(0, |body| body.statements.len());
        let valid = |range: &radix_hir::HirTestBodyBoundary| {
            range.start <= range.end && usize::try_from(range.end).is_ok_and(|end| end <= len)
        };
        if test_meta
            .case_body
            .as_ref()
            .is_some_and(|range| !valid(range))
            || test_meta.hook_bodies.iter().any(|(range, _)| !valid(range))
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "test body",
                detail: "invalid statement boundary".to_owned(),
            });
        }
        checks.check_symbol(test_meta.name)?;
        for sym in &test_meta.suite_path {
            checks.check_symbol(*sym)?;
        }
        for m in &test_meta.modifiers {
            match m {
                radix_hir::HirTestModifier::Skip(s)
                | radix_hir::HirTestModifier::Future(s)
                | radix_hir::HirTestModifier::Tag(s)
                | radix_hir::HirTestModifier::OnlyIn(s) => checks.check_symbol(*s)?,
                _ => {}
            }
        }
    }
    Ok(())
}

/// Dispatch declaration payload checks without resolving imports or evaluating constants.
///
/// Constants are checked through their current `value` only. The registries
/// also include `statica.authored`, but this validation walk does not inspect
/// that retained pre-folding subtree's symbol/type/reference payloads.
pub(super) fn validate_item_kind(
    kind: &HirItemKind,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    match kind {
        HirItemKind::Function(func) => {
            validate_function(func, checks)?;
        }
        HirItemKind::Struct(s) => {
            validate_struct_item(s, checks)?;
        }
        HirItemKind::Enum(e) => {
            validate_enum_item(e, checks)?;
        }
        HirItemKind::Interface(iface) => {
            validate_interface_item(iface, checks)?;
        }
        HirItemKind::TypeAlias(a) => {
            checks.check_symbol(a.name)?;
            for tp in &a.type_params {
                validate_type_param(tp, checks)?;
            }
            checks.check_type(a.ty)?;
        }
        HirItemKind::Schema(schema) => {
            checks.check_symbol(schema.name)?;
            for col in &schema.columns {
                checks.check_symbol(col.name)?;
                checks.check_symbol(col.source)?;
                checks.check_type(col.ty)?;
            }
        }
        HirItemKind::Constant(c) => {
            checks.check_symbol(c.name)?;
            if let Some(ty) = c.ty {
                checks.check_type(ty)?;
            }
            validate_point_value(c.ty, &c.value, checks)?;
            validate_expr(&c.value, checks)?;
        }
        HirItemKind::Import(imp) => {
            checks.check_symbol(imp.path)?;
            for item in &imp.items {
                checks.check_def(item.def_id)?;
                checks.check_symbol(item.name)?;
                if let Some(a) = item.alias {
                    checks.check_symbol(a)?;
                }
            }
        }
        HirItemKind::Space(space) => {
            checks.check_symbol(space.name)?;
            if space.witness_kinds.len() != space.type_params.len() {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "hir",
                    detail: "space witness kind count does not match type parameters".to_owned(),
                });
            }
            for (tp, witness) in space.type_params.iter().zip(&space.witness_kinds) {
                if witness.is_some() && tp.kind != radix_syntax::GenericParamKind::Type {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "space witness marker requires a type parameter".to_owned(),
                    });
                }
                validate_type_param(tp, checks)?;
            }
            for param in &space.value_params {
                checks.check_def(param.def_id)?;
                checks.check_symbol(param.name)?;
                checks.check_type(param.ty)?;
                if let Some(init) = &param.default {
                    validate_point_value(Some(param.ty), init, checks)?;
                    validate_expr(init, checks)?;
                }
            }
            if let Some(derived) = &space.derived {
                validate_space_expr(derived, checks)?;
            }
            for (idx, axis) in space.axes.iter().enumerate() {
                checks.check_def(axis.def_id)?;
                checks.check_symbol(axis.name)?;
                checks.check_type(axis.ty)?;
                if axis.order as usize != idx {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: format!(
                            "space axis order {} does not match declaration index {}",
                            axis.order, idx
                        ),
                    });
                }
                if space.axis_lookup.get(&axis.name) != Some(&axis.def_id) {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "space axis_lookup does not match declared axes".to_owned(),
                    });
                }
                for ann in &axis.annotations {
                    validate_annotation(ann, checks)?;
                }
                validate_expr(&axis.domain, checks)?;
            }
            if space.axis_lookup.len() != space.axes.len() {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "hir",
                    detail: "space axis_lookup count does not match declared axes".to_owned(),
                });
            }
            for constraint in &space.constraints {
                for ann in &constraint.annotations {
                    validate_annotation(ann, checks)?;
                }
                validate_expr(&constraint.predicate, checks)?;
            }
            for method in &space.methods {
                checks.check_def(method.def_id)?;
                checks.check_symbol(method.name)?;
                checks.check_type(method.ret_ty)?;
                for &dep in &method.axis_deps {
                    checks.check_def(dep)?;
                }
                if space.method_lookup.get(&method.name) != Some(&method.def_id) {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "space method_lookup does not match declared methods".to_owned(),
                    });
                }
                for ann in &method.annotations {
                    validate_annotation(ann, checks)?;
                }
                validate_expr(&method.body, checks)?;
            }
            if space.method_lookup.len() != space.methods.len() {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "hir",
                    detail: "space method_lookup count does not match declared methods".to_owned(),
                });
            }
        }
    }
    Ok(())
}

pub(super) fn validate_space_expr(
    space: &radix_hir::HirSpaceExpr,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_hir(space.id)?;
    match &space.kind {
        radix_hir::HirSpaceExprKind::Named { def_id, path } => {
            if path.is_empty() {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "hir",
                    detail: "space named reference path must not be empty".to_owned(),
                });
            }
            if let Some(def_id) = def_id {
                checks.check_def_with_kinds(
                    *def_id,
                    &[ExternalDefKind::Space],
                    "space reference",
                )?;
            }
            for sym in path {
                checks.check_symbol(*sym)?;
            }
        }
        radix_hir::HirSpaceExprKind::Paren(inner) => {
            validate_space_expr(inner, checks)?;
        }
        radix_hir::HirSpaceExprKind::Apply { base, args } => {
            validate_space_expr(base, checks)?;
            for arg in args {
                validate_expr(arg, checks)?;
            }
        }
        radix_hir::HirSpaceExprKind::Binder {
            binder_def_id,
            binder,
            domain,
            body,
            ..
        } => {
            checks.check_def(*binder_def_id)?;
            checks.check_symbol(*binder)?;
            validate_space_expr(domain, checks)?;
            validate_space_expr(body, checks)?;
        }
        radix_hir::HirSpaceExprKind::Specialize { base, args } => {
            validate_space_expr(base, checks)?;
            for arg in args {
                match arg {
                    radix_types::AppliedArg::Type(id) => checks.check_type(*id)?,
                    radix_types::AppliedArg::Size(id) => checks.check_index(*id)?,
                    radix_types::AppliedArg::Policy(
                        radix_types::GenericPolicyArg::Policy(sym)
                        | radix_types::GenericPolicyArg::Param(sym),
                    ) => checks.check_symbol(*sym)?,
                    radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "types",
                            detail: "unsolved policy hole in space specialization".to_owned(),
                        });
                    }
                }
            }
        }
        radix_hir::HirSpaceExprKind::Refine { base, constraints } => {
            validate_space_expr(base, checks)?;
            for constraint in constraints {
                for ann in &constraint.annotations {
                    validate_annotation(ann, checks)?;
                }
                validate_expr(&constraint.predicate, checks)?;
            }
        }
        radix_hir::HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | radix_hir::HirSpaceExprKind::Binary { left, right, .. }
        | radix_hir::HirSpaceExprKind::Relation { left, right } => {
            validate_space_expr(left, checks)?;
            validate_space_expr(right, checks)?;
        }
    }
    Ok(())
}

/// Check local fields, methods, and implemented-contract references in one context.
pub(super) fn validate_struct_item(
    item: &radix_hir::HirStruct,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_symbol(item.name)?;
    for tp in &item.type_params {
        validate_type_param(tp, checks)?;
    }
    for field in &item.fields {
        checks.check_def(field.def_id)?;
        checks.check_symbol(field.name)?;
        checks.check_type(field.ty)?;
        for ann in &field.annotations {
            validate_annotation(ann, checks)?;
        }
        if let Some(ref init) = field.init {
            validate_point_value(Some(field.ty), init, checks)?;
            validate_expr(init, checks)?;
        }
    }
    for method in &item.methods {
        checks.check_def(method.def_id)?;
        for ann in &method.annotations {
            validate_annotation(ann, checks)?;
        }
        validate_function(&method.func, checks)?;
    }
    for contract in &item.implements {
        checks.check_def_with_kinds(
            contract.contract,
            &[ExternalDefKind::Interface],
            "struct implements contract",
        )?;
        for arg in &contract.args {
            checks.check_type(*arg)?;
        }
    }
    Ok(())
}

/// Check enum variants and both shared and variant-specific field types/names.
pub(super) fn validate_enum_item(
    item: &radix_hir::HirEnum,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_symbol(item.name)?;
    for tp in &item.type_params {
        validate_type_param(tp, checks)?;
    }
    for field in &item.commune_fields {
        checks.check_symbol(field.name)?;
        checks.check_type(field.ty)?;
    }
    for variant in &item.variants {
        checks.check_def(variant.def_id)?;
        checks.check_symbol(variant.name)?;
        for field in &variant.fields {
            checks.check_symbol(field.name)?;
            checks.check_type(field.ty)?;
        }
    }
    Ok(())
}

/// Check required signatures and availability text, without validating implementations.
pub(super) fn validate_interface_item(
    item: &radix_hir::HirInterface,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_symbol(item.name)?;
    for tp in &item.type_params {
        validate_type_param(tp, checks)?;
    }
    for size in &item.sizes {
        checks.check_def(size.def_id)?;
        checks.check_symbol(size.name)?;
        for annotation in &size.annotations {
            validate_annotation(annotation, checks)?;
        }
    }
    for method in &item.methods {
        for a in &method.availability {
            let radix_hir::HirAvailability::NotYet { target, reason } = a;
            if let Some(t) = target {
                checks.check_symbol(*t)?;
            }
            if let Some(r) = reason {
                checks.check_symbol(*r)?;
            }
        }
        checks.check_symbol(method.name)?;
        for param in &method.params {
            checks.check_def(param.def_id)?;
            checks.check_symbol(param.name)?;
            checks.check_type(param.ty)?;
            if let Some(ref init) = param.default {
                validate_point_value(Some(param.ty), init, checks)?;
                validate_expr(init, checks)?;
            }
        }
        if let Some(ty) = method.ret_ty {
            checks.check_type(ty)?;
        }
        if let Some(ty) = method.err_ty {
            checks.check_type(ty)?;
        }
    }
    Ok(())
}

/// Check statements and the optional tail; absent local types/initializers are legal.
pub(super) fn validate_block(
    block: &radix_hir::HirBlock,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    for stmt in &block.statements {
        validate_stmt(stmt, checks)?;
    }
    if let Some(ref expr) = block.expr {
        validate_expr(expr, checks)?;
    }
    Ok(())
}

/// Check one statement's identity and its payload's references.
pub(super) fn validate_stmt(
    stmt: &radix_hir::HirStatement,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_hir(stmt.id)?;
    match &stmt.kind {
        HirStatementKind::Local(local) => {
            checks.check_def(local.def_id)?;
            checks.check_symbol(local.name)?;
            if let Some(site) = &local.await_store
                && let Some(slot) = site.slot
            {
                checks.check_symbol(slot)?;
            }
            if let Some(ty) = local.ty {
                checks.check_type(ty)?;
            }
            if let Some(ref init) = local.init {
                validate_point_value(local.ty, init, checks)?;
                validate_expr(init, checks)?;
            }
        }
        HirStatementKind::Expr(expr)
        | HirStatementKind::Return(Some(expr))
        | HirStatementKind::ReturnThread(Some(expr))
        | HirStatementKind::ReduceNext(expr) => {
            validate_expr(expr, checks)?;
        }
        HirStatementKind::IncDec(inc) => {
            validate_expr(&inc.target, checks)?;
        }
        HirStatementKind::Guard(cust) => {
            for clause in &cust.clauses {
                validate_expr(&clause.cond, checks)?;
                validate_block(&clause.body, checks)?;
            }
        }
        HirStatementKind::Break(target) | HirStatementKind::Continue(target) => {
            if let Some(target) = target {
                if target.coordinates.is_empty() {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "targeted jump control coordinates must be non-empty".to_owned(),
                    });
                }
                for (def_id, sym) in &target.coordinates {
                    checks.check_def(*def_id)?;
                    checks.check_symbol(*sym)?;
                }
                if let Some(target_id) = target.target_id {
                    let owner = match target_id {
                        radix_hir::ControlTargetId::Sequential(id, _)
                        | radix_hir::ControlTargetId::Lane(id)
                        | radix_hir::ControlTargetId::Breakable(id) => id,
                    };
                    checks.check_hir(owner)?;
                }
            }
        }
        HirStatementKind::Pass
        | HirStatementKind::Return(None)
        | HirStatementKind::ReturnThread(None)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => {}
    }
    Ok(())
}

/// Check the expression's identity, optional type, and references in the listed arms.
///
/// Optional fields are checked when present, not required to be populated.
/// Recovery expressions are accepted here; rejection before emission belongs
/// to semantic/consumer gates, not this representation-integrity walk. Literal
/// checks cover string, ASCII, octet, and regex symbols, but do not currently
/// inspect the exact-decimal `FloatText::text` symbol.
pub(super) fn validate_expr(
    expr: &radix_hir::HirExpression,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_hir(expr.id)?;
    if let Some(ty) = expr.ty {
        checks.check_type(ty)?;
    }
    match &expr.kind {
        HirExpressionKind::Reduction {
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            binding,
            filter,
            body,
            identity,
            prelude,
            raw_binding,
            ..
        } => {
            validate_expr(source, checks)?;
            for extra in lockstep {
                validate_expr(&extra.source, checks)?;
                checks.check_def(extra.binding.0)?;
                checks.check_symbol(extra.binding.1)?;
                if let Some((id, name)) = extra.raw_binding {
                    checks.check_def(id)?;
                    checks.check_symbol(name)?;
                }
            }
            for (id, name) in coordinates.iter().chain(walk_coordinates) {
                checks.check_def(*id)?;
                checks.check_symbol(*name)?;
            }
            if let Some((id, name)) = binding {
                checks.check_def(*id)?;
                checks.check_symbol(*name)?;
            }
            if let Some((id, name)) = raw_binding {
                checks.check_def(*id)?;
                checks.check_symbol(*name)?;
            }
            for stmt in prelude {
                validate_stmt(stmt, checks)?;
            }
            if let Some(group) = group {
                validate_expr(group, checks)?;
            }
            if let Some(filter) = filter {
                validate_expr(filter, checks)?;
            }
            if let Some(body) = body {
                validate_block(body, checks)?;
            }
            if let Some(identity) = identity {
                validate_expr(identity, checks)?;
            }
        }
        HirExpressionKind::CarriedReduction { init, carry, walk } => {
            validate_expr(init, checks)?;
            checks.check_def(carry.0)?;
            checks.check_symbol(carry.1)?;
            validate_expr(walk, checks)?;
        }
        HirExpressionKind::CarriedReduce {
            init,
            carry,
            state_ty,
            nest,
            ..
        } => {
            validate_expr(init, checks)?;
            checks.check_def(carry.0)?;
            checks.check_symbol(carry.1)?;
            if let Some(ty) = state_ty {
                checks.check_type(*ty)?;
            }
            validate_expr(nest, checks)?;
        }
        HirExpressionKind::Scan {
            source,
            coordinates,
            group,
            binding,
            body,
            ..
        } => {
            validate_expr(source, checks)?;
            for (id, name) in coordinates {
                checks.check_def(*id)?;
                checks.check_symbol(*name)?;
            }
            checks.check_def(binding.0)?;
            checks.check_symbol(binding.1)?;
            if let Some(group) = group {
                validate_expr(group, checks)?;
            }
            validate_block(body, checks)?;
        }
        HirExpressionKind::Sort {
            source,
            binding,
            body,
            ..
        } => {
            validate_expr(source, checks)?;
            if let Some((id, name)) = binding {
                checks.check_def(*id)?;
                checks.check_symbol(*name)?;
            }
            if let Some(body) = body {
                validate_block(body, checks)?;
            }
        }
        HirExpressionKind::SortKeys {
            source,
            keys,
            range,
            ..
        } => {
            validate_expr(source, checks)?;
            for key in keys {
                checks.check_symbol(key.name)?;
                if let Some(ty) = key.ty {
                    checks.check_type(ty)?;
                }
            }
            if let Some(range) = range {
                validate_expr(&range.expr, checks)?;
            }
        }
        HirExpressionKind::ShapedConversion(conversion) => {
            checks.check_type(conversion.target_element)?;
            for param in &conversion.params {
                checks.check_symbol(*param)?;
            }
            validate_expr(&conversion.source, checks)?;
            if let Some(recovery) = &conversion.recovery {
                validate_expr(recovery, checks)?;
            }
        }
        HirExpressionKind::ShapedConversionAssign(assignment) => {
            for param in &assignment.params {
                checks.check_symbol(*param)?;
            }
            validate_expr(&assignment.target, checks)?;
            validate_expr(&assignment.source, checks)?;
            if let Some(recovery) = &assignment.recovery {
                validate_expr(recovery, checks)?;
            }
        }
        HirExpressionKind::ShapedCompare(compare) => {
            checks.check_type(compare.ty.element)?;
            checks.check_index(compare.ty.shape)?;
            validate_expr(compare.operands.left(), checks)?;
            validate_expr(compare.operands.right(), checks)?;
        }
        HirExpressionKind::Path(def_id) => checks.check_def(*def_id)?,
        HirExpressionKind::Literal(lit) => match lit {
            radix_hir::HirLiteral::IntText { text, .. }
            | radix_hir::HirLiteral::FloatText { text, .. }
            | radix_hir::HirLiteral::String(text)
            | radix_hir::HirLiteral::Ascii(text)
            | radix_hir::HirLiteral::Bytes(text)
            | radix_hir::HirLiteral::Regex(text, None) => checks.check_symbol(*text)?,
            radix_hir::HirLiteral::Regex(s, Some(f)) => {
                checks.check_symbol(*s)?;
                checks.check_symbol(*f)?;
            }
            _ => {}
        },
        HirExpressionKind::Binary(_, lhs, rhs) => {
            validate_expr(lhs, checks)?;
            validate_expr(rhs, checks)?;
        }
        HirExpressionKind::Assign(lhs, rhs) => {
            validate_point_value(lhs.ty, rhs, checks)?;
            validate_expr(lhs, checks)?;
            validate_expr(rhs, checks)?;
        }
        HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::LegacySuspend(inner)
        | HirExpressionKind::ReturnAwait(inner)
        | HirExpressionKind::Await(inner)
        | HirExpressionKind::Yield(inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Deref(inner)
        | HirExpressionKind::Comptime(inner) => {
            validate_expr(inner, checks)?;
        }
        HirExpressionKind::Call(callee, type_args, args, resolved_def_id) => {
            if checks.external_defs.is_some()
                && let Some(def_id) = resolved_def_id
            {
                checks.check_def_with_kinds(
                    *def_id,
                    &[
                        ExternalDefKind::Function,
                        ExternalDefKind::Method,
                        ExternalDefKind::Variant,
                        ExternalDefKind::Struct,
                    ],
                    "call target",
                )?;
            }
            validate_call_points(callee, args, checks)?;
            validate_expr(callee, checks)?;
            for ty in type_args {
                checks.check_type(*ty)?;
            }
            for arg in args {
                if let Some(n) = arg.name {
                    checks.check_symbol(n)?;
                }
                validate_expr(&arg.expr, checks)?;
            }
        }
        HirExpressionKind::CopyInto { target, value } => {
            validate_expr(target, checks)?;
            validate_expr(value, checks)?;
        }
        HirExpressionKind::SinkInto { sink, item } => {
            validate_expr(sink, checks)?;
            validate_expr(item, checks)?;
        }
        HirExpressionKind::Gradient {
            call,
            selected_arguments,
        } => {
            validate_expr(call, checks)?;
            for selector in selected_arguments {
                validate_expr(selector, checks)?;
            }
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, resolved_def_id) => {
            if checks.external_defs.is_some()
                && let Some(def_id) = resolved_def_id
            {
                checks.check_def_with_kinds(
                    *def_id,
                    &[ExternalDefKind::Method],
                    "method call target",
                )?;
            }
            validate_expr(receiver, checks)?;
            checks.check_symbol(*method)?;
            for ty in type_args {
                checks.check_type(*ty)?;
            }
            for arg in args {
                if let Some(n) = arg.name {
                    checks.check_symbol(n)?;
                }
                validate_expr(&arg.expr, checks)?;
            }
        }
        HirExpressionKind::Field(target, field) => {
            validate_expr(target, checks)?;
            checks.check_symbol(*field)?;
        }
        HirExpressionKind::Index(target, index) => {
            validate_expr(target, checks)?;
            validate_expr(index, checks)?;
        }
        HirExpressionKind::OptionalChain(base, chain) => {
            validate_expr(base, checks)?;
            match chain {
                radix_hir::HirOptionalChainKind::Member(s) => checks.check_symbol(*s)?,
                radix_hir::HirOptionalChainKind::Index(e) => {
                    validate_expr(e, checks)?;
                }
                radix_hir::HirOptionalChainKind::Call(args) => {
                    for arg in args {
                        if let Some(n) = arg.name {
                            checks.check_symbol(n)?;
                        }
                        validate_expr(&arg.expr, checks)?;
                    }
                }
            }
        }
        HirExpressionKind::Marked { expr, .. } => validate_expr(expr, checks)?,
        HirExpressionKind::NonNull(base, chain) => {
            validate_expr(base, checks)?;
            match chain {
                radix_hir::HirNonNullKind::Value => {}
                radix_hir::HirNonNullKind::Member(s) => checks.check_symbol(*s)?,
                radix_hir::HirNonNullKind::Index(e) => {
                    validate_expr(e, checks)?;
                }
                radix_hir::HirNonNullKind::Call(args) => {
                    for arg in args {
                        if let Some(n) = arg.name {
                            checks.check_symbol(n)?;
                        }
                        validate_expr(&arg.expr, checks)?;
                    }
                }
            }
        }
        HirExpressionKind::Block(block) => {
            validate_block(block, checks)?;
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            validate_expr(cond, checks)?;
            validate_block(then_block, checks)?;
            if let Some(cape) = then_catch {
                checks.check_def(cape.binding_def_id)?;
                checks.check_symbol(cape.binding_name)?;
                if let Some(ty) = cape.binding_ty {
                    checks.check_type(ty)?;
                }
                validate_block(&cape.body, checks)?;
            }
            if let Some(else_block) = else_block {
                validate_block(else_block, checks)?;
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            for s in scrutinees {
                validate_expr(s, checks)?;
            }
            for arm in arms {
                for pat in &arm.patterns {
                    validate_pattern(pat, checks)?;
                }
                validate_expr(&arm.body, checks)?;
            }
        }
        HirExpressionKind::PolicyDispatch { param, arms, .. } => {
            checks.check_symbol(*param)?;
            for arm in arms {
                validate_policy_pattern(&arm.pattern, checks)?;
                validate_expr(&arm.body, checks)?;
            }
        }
        HirExpressionKind::PolicyTest { param, member, .. } => {
            checks.check_symbol(*param)?;
            checks.check_symbol(*member)?;
        }
        HirExpressionKind::For {
            coordinates,
            binding: def_id,
            binding_name: sym,
            iter: iterable,
            guard_prelude_len,
            guard,
            filter,
            body,
            ..
        } => {
            if *guard_prelude_len > body.statements.len() {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "hir",
                    detail: "for loop guard_prelude_len exceeds body statement count".to_owned(),
                });
            }
            for (coordinate_def_id, coordinate_name) in coordinates {
                checks.check_def(*coordinate_def_id)?;
                checks.check_symbol(*coordinate_name)?;
            }
            checks.check_def(*def_id)?;
            checks.check_symbol(*sym)?;
            validate_expr(iterable, checks)?;
            if let Some(guard) = guard {
                validate_expr(&guard.cond, checks)?;
            }
            if let Some(filter) = filter {
                validate_expr(filter, checks)?;
            }
            validate_block(body, checks)?;
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len,
            guard,
            filter,
            body,
            ..
        } => {
            if *guard_prelude_len > body.statements.len() {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "hir",
                    detail: "lockstep loop guard_prelude_len exceeds body statement count"
                        .to_owned(),
                });
            }
            if sources.len() < 2 || sources.len() != bindings.len() || coordinates.len() > 1 {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "hir",
                    detail: "lockstep walk requires at least two sources, one binder per source, and at most one coordinate".to_owned(),
                });
            }
            for (coordinate_def_id, coordinate_name) in coordinates {
                checks.check_def(*coordinate_def_id)?;
                checks.check_symbol(*coordinate_name)?;
            }
            for (binding_def_id, binding_name) in bindings {
                checks.check_def(*binding_def_id)?;
                checks.check_symbol(*binding_name)?;
            }
            for source in sources {
                validate_expr(source, checks)?;
            }
            if let Some(guard) = guard {
                validate_expr(&guard.cond, checks)?;
            }
            if let Some(filter) = filter {
                validate_expr(filter, checks)?;
            }
            validate_block(body, checks)?;
        }
        HirExpressionKind::ForFields {
            source,
            name_binding,
            name_binding_name,
            value_binding,
            value_binding_name,
            guard,
            filter,
            authored_body,
            steps,
        } => {
            checks.check_def(*name_binding)?;
            checks.check_symbol(*name_binding_name)?;
            checks.check_def(*value_binding)?;
            checks.check_symbol(*value_binding_name)?;
            validate_expr(source, checks)?;
            if let Some(guard) = guard {
                validate_expr(&guard.cond, checks)?;
            }
            if let Some(filter) = filter {
                validate_expr(filter, checks)?;
            }
            checks.with_unresolved_family_patterns(|| validate_block(authored_body, checks))?;
            for step in steps {
                checks.check_symbol(step.name)?;
                validate_block(&step.body, checks)?;
            }
        }
        HirExpressionKind::MapFields {
            source,
            binder,
            binder_name,
            additional,
            name_binding,
            coordinates,
            space_map,
            conversion,
            authored_body,
            steps,
        } => {
            for (source, def, name) in additional {
                checks.check_def(*def)?;
                checks.check_symbol(*name)?;
                validate_expr(source, checks)?;
            }
            if let Some((def, name)) = name_binding {
                checks.check_def(*def)?;
                checks.check_symbol(*name)?;
            }
            for (def, name) in coordinates {
                checks.check_def(*def)?;
                checks.check_symbol(*name)?;
            }
            checks.check_def(*binder)?;
            checks.check_symbol(*binder_name)?;
            if let Some(ty) = conversion {
                checks.check_type(*ty)?;
            }
            validate_expr(source, checks)?;
            if let Some(ty) = source.ty {
                let is_space = matches!(
                    checks.types.get(ty.0 as usize),
                    Some(radix_types::Type::Space(_))
                );
                if *space_map != is_space {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "space map marker must match its source type".to_owned(),
                    });
                }
            } else if *space_map {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "hir",
                    detail: "space map source must have a space type".to_owned(),
                });
            }
            if *space_map {
                validate_block(authored_body, checks)?;
            } else {
                checks.with_unresolved_family_patterns(|| validate_block(authored_body, checks))?;
            }
            for step in steps {
                checks.check_symbol(step.name)?;
                validate_block(&step.body, checks)?;
            }
        }
        // Product binders are declared by this expression rather than local
        // statements, but their names still belong to the same interner.
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            ..
        } => {
            for (binding_def_id, binding_name) in bindings {
                checks.check_def(*binding_def_id)?;
                checks.check_symbol(*binding_name)?;
            }
            for range in ranges {
                validate_expr(range, checks)?;
            }
            validate_block(body, checks)?;
        }
        HirExpressionKind::Range {
            start, end, step, ..
        } => {
            validate_expr(start, checks)?;
            validate_expr(end, checks)?;
            if let Some(s) = step {
                validate_expr(s, checks)?;
            }
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        } => {
            validate_expr(target, checks)?;
            validate_expr(source, checks)?;
            if let Some(recovery) = recovery {
                validate_expr(recovery, checks)?;
            }
        }
        HirExpressionKind::Array(elements) => {
            for elem in elements {
                match elem {
                    radix_hir::HirArrayElement::Expr(e) | radix_hir::HirArrayElement::Spread(e) => {
                        validate_expr(e, checks)?;
                    }
                    radix_hir::HirArrayElement::Infer(_) => {}
                }
            }
        }
        HirExpressionKind::Struct(def_id, fields) => {
            checks.check_def_with_kinds(*def_id, &[ExternalDefKind::Struct], "struct literal")?;
            for (sym, e) in fields {
                checks.check_symbol(*sym)?;
                if let Some(field) = struct_fields(*def_id, checks)
                    .and_then(|fields| fields.iter().find(|field| field.name == *sym))
                {
                    validate_point_value(Some(field.ty), e, checks)?;
                }
                validate_expr(e, checks)?;
            }
        }
        HirExpressionKind::Tuple(elements, type_args) => {
            let tuple = match expr.ty {
                Some(ty) => match underlying_type(ty, checks)? {
                    radix_types::Type::Tuple(types) => Some(types.as_slice()),
                    _ => None,
                },
                None => None,
            };
            for (index, e) in elements.iter().enumerate() {
                if let Some(ty) = tuple.and_then(|types| types.get(index)) {
                    validate_point_value(Some(*ty), e, checks)?;
                }
                validate_expr(e, checks)?;
            }
            if let Some(tas) = type_args {
                for ty in tas {
                    checks.check_type(*ty)?;
                }
            }
        }
        HirExpressionKind::FormatCall(template, args) => {
            checks.check_symbol(*template)?;
            for a in args {
                validate_expr(a, checks)?;
            }
        }
        HirExpressionKind::Assert(expr, msg) => {
            validate_expr(expr, checks)?;
            if let Some(m) = msg {
                validate_expr(m, checks)?;
            }
        }
        HirExpressionKind::Panic(expr) | HirExpressionKind::Throw(expr) => {
            validate_expr(expr, checks)?;
        }
        HirExpressionKind::Handled { body, catch } => {
            validate_block(body, checks)?;
            checks.check_def(catch.binding_def_id)?;
            checks.check_symbol(catch.binding_name)?;
            if let Some(ty) = catch.binding_ty {
                checks.check_type(ty)?;
            }
            validate_block(&catch.body, checks)?;
        }
        HirExpressionKind::Trap(body) => {
            validate_block(body, checks)?;
        }
        HirExpressionKind::CallDefault {
            body,
            default,
            err_ty,
        } => {
            validate_block(body, checks)?;
            validate_expr(default, checks)?;
            if let Some(ty) = err_ty {
                checks.check_type(*ty)?;
            }
        }
        HirExpressionKind::Closure(params, ret_ty, err_ty, body) => {
            // Serialized types and side tables are not a proof of totality or membership.
            // Until this reader can re-establish that proof, do not import point closures.
            validate_point_value(expr.ty, expr, checks)?;
            for param in params {
                checks.check_def(param.def_id)?;
                checks.check_symbol(param.name)?;
                checks.check_type(param.ty)?;
                if let Some(ref init) = param.default {
                    validate_point_value(Some(param.ty), init, checks)?;
                    validate_expr(init, checks)?;
                }
            }
            if let Some(ty) = ret_ty {
                checks.check_type(*ty)?;
            }
            if let Some(ty) = err_ty {
                checks.check_type(*ty)?;
            }
            validate_expr(body, checks)?;
        }
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => {
            validate_point_value(Some(*target), source, checks)?;
            validate_expr(source, checks)?;
            checks.check_type(*target)?;
            if let Some(entries) = entries {
                let fields = match underlying_type(*target, checks)? {
                    radix_types::Type::Struct(def) => struct_fields(*def, checks),
                    _ => None,
                };
                for entry in entries {
                    match &entry.key {
                        radix_hir::HirObjectKey::Ident(s) | radix_hir::HirObjectKey::String(s) => {
                            checks.check_symbol(*s)?
                        }
                        radix_hir::HirObjectKey::Computed(e)
                        | radix_hir::HirObjectKey::Spread(e) => {
                            validate_expr(e, checks)?;
                        }
                    }
                    if let Some(ref v) = entry.value {
                        if let (
                            Some(fields),
                            radix_hir::HirObjectKey::Ident(name)
                            | radix_hir::HirObjectKey::String(name),
                        ) = (fields, &entry.key)
                            && let Some(field) = fields.iter().find(|field| field.name == *name)
                        {
                            validate_point_value(Some(field.ty), v, checks)?;
                        }
                        validate_expr(v, checks)?;
                    }
                }
            }
        }
        HirExpressionKind::PointConstruct {
            space,
            target,
            fields,
        } => {
            validate_space_expr(space, checks)?;
            checks.check_type(*target)?;
            for entry in fields {
                match &entry.key {
                    radix_hir::HirObjectKey::Ident(s) | radix_hir::HirObjectKey::String(s) => {
                        checks.check_symbol(*s)?
                    }
                    radix_hir::HirObjectKey::Computed(e) | radix_hir::HirObjectKey::Spread(e) => {
                        validate_expr(e, checks)?;
                    }
                }
                if let Some(ref v) = entry.value {
                    validate_expr(v, checks)?;
                }
            }
        }
        HirExpressionKind::SpaceSpecialize { space } => {
            validate_space_expr(space, checks)?;
        }
        HirExpressionKind::Conversion {
            route,
            source,
            target,
            params,
            recovery,
            implicit,
        } => {
            match route {
                Some(radix_hir::HirConversionRoute::Function { def_id, .. }) => {
                    checks.check_def_with_kinds(
                        *def_id,
                        &[ExternalDefKind::Function, ExternalDefKind::Method],
                        "conversion function",
                    )?;
                }
                Some(radix_hir::HirConversionRoute::Enum { members, .. }) => {
                    for member in members {
                        checks.check_def_with_kinds(
                            member.variant,
                            &[ExternalDefKind::Variant],
                            "enum conversion variant",
                        )?;
                        checks.check_symbol(member.name)?;
                    }
                }
                None => {}
            }
            if let Some(site) = implicit
                && let Some(slot) = site.slot
            {
                checks.check_symbol(slot)?;
            }
            validate_expr(source, checks)?;
            let radix_hir::HirConversionTarget::Type(ty) = target;
            checks.check_type(*ty)?;
            for sym in params {
                checks.check_symbol(*sym)?;
            }
            if let Some(r) = recovery {
                validate_expr(r, checks)?;
            }
        }
        HirExpressionKind::Widen { operand, from, to } => {
            validate_expr(operand, checks)?;
            checks.check_type(*from)?;
            checks.check_type(*to)?;
        }
        HirExpressionKind::Route { route, opener } => {
            checks.check_symbol(*route)?;
            if let Some(o) = opener {
                validate_expr(o, checks)?;
            }
        }
        HirExpressionKind::TypeCheck { expr, ty, .. } => {
            validate_expr(expr, checks)?;
            checks.check_type(*ty)?;
        }
        HirExpressionKind::Format { value, spec } => {
            checks.check_symbol(*spec)?;
            validate_expr(value, checks)?;
        }
        HirExpressionKind::Embed(path) => {
            checks.check_symbol(*path)?;
        }
        HirExpressionKind::Empty | HirExpressionKind::ReadLine | HirExpressionKind::Error => {}
    }
    Ok(())
}

/// Recurse through binding/variant patterns and check selected IDs and literal symbols.
///
/// A type-test's optional binding is checked, but its tested type and candidate
/// variant are not. Literal checks use the same string/regex subset as the
/// expression walker and do not inspect `FloatText::text`. Pattern constructor
/// membership is not independent evidence of a declaration, because collection
/// accepts variant-pattern IDs into the registry.
pub(super) fn validate_policy_pattern(
    pat: &radix_hir::HirPolicyPattern,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    match pat {
        radix_hir::HirPolicyPattern::Member(symbol) => checks.check_symbol(*symbol),
        radix_hir::HirPolicyPattern::Wildcard => Ok(()),
        radix_hir::HirPolicyPattern::Or(alternatives) => {
            for alternative in alternatives {
                validate_policy_pattern(alternative, checks)?;
            }
            Ok(())
        }
    }
}

pub(super) fn validate_pattern(
    pat: &radix_hir::HirPattern,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    fn family_pattern_type_matches(
        types: &[radix_types::Type],
        ty: radix_types::TypeId,
        family: radix_hir::HirPatternFamily,
    ) -> bool {
        match &types[ty.0 as usize] {
            radix_types::Type::Record(_) => family == radix_hir::HirPatternFamily::Record,
            radix_types::Type::Tensor(_, _) => family == radix_hir::HirPatternFamily::Tensor,
            radix_types::Type::Alias(_, inner)
            | radix_types::Type::Ref(_, inner)
            | radix_types::Type::Applied(inner, _) => {
                family_pattern_type_matches(types, *inner, family)
            }
            _ => false,
        }
    }
    match pat {
        radix_hir::HirPattern::Binding(def_id, sym) => {
            checks.check_def(*def_id)?;
            checks.check_symbol(*sym)?;
        }
        radix_hir::HirPattern::Alias(def_id, sym, inner) => {
            checks.check_def(*def_id)?;
            checks.check_symbol(*sym)?;
            validate_pattern(inner, checks)?;
        }
        radix_hir::HirPattern::Variant(def_id, subpatterns) => {
            checks.check_variant_def(*def_id)?;
            checks.check_def_with_kinds(*def_id, &[ExternalDefKind::Variant], "variant pattern")?;
            for sp in subpatterns {
                validate_pattern(sp, checks)?;
            }
        }
        radix_hir::HirPattern::Literal(lit) | radix_hir::HirPattern::NegatedLiteral(lit) => {
            match lit {
                radix_hir::HirLiteral::IntText { text: s, .. }
                | radix_hir::HirLiteral::String(s)
                | radix_hir::HirLiteral::Ascii(s)
                | radix_hir::HirLiteral::Bytes(s)
                | radix_hir::HirLiteral::Regex(s, None) => checks.check_symbol(*s)?,
                radix_hir::HirLiteral::Regex(s, Some(f)) => {
                    checks.check_symbol(*s)?;
                    checks.check_symbol(*f)?;
                }
                _ => {}
            }
        }
        radix_hir::HirPattern::TypeTest {
            candidate, binding, ..
        } => {
            if let Some(def_id) = candidate {
                checks.check_variant_def(*def_id)?;
                checks.check_def_with_kinds(
                    *def_id,
                    &[ExternalDefKind::Variant],
                    "type-test pattern candidate",
                )?;
            }
            if let Some((def_id, sym)) = binding {
                checks.check_def(*def_id)?;
                checks.check_symbol(*sym)?;
            }
        }
        radix_hir::HirPattern::Family {
            family,
            resolved,
            binding,
        } => {
            if let Some(ty) = resolved {
                checks.check_type(*ty)?;
                if !family_pattern_type_matches(checks.types, *ty, *family) {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "family pattern",
                        detail: "resolved type does not belong to the recorded family".to_owned(),
                    });
                }
            } else if !checks.allow_unresolved_family_patterns.get() {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "family pattern",
                    detail: "family pattern has no resolved closed-set member".to_owned(),
                });
            }
            if let Some((def_id, sym)) = binding {
                checks.check_def(*def_id)?;
                checks.check_symbol(*sym)?;
            }
        }
        radix_hir::HirPattern::Or(patterns) => {
            for pattern in patterns {
                validate_pattern(pattern, checks)?;
            }
        }
        radix_hir::HirPattern::Wildcard => {}
    }
    Ok(())
}

/// Check annotation text, optional contract identity, and referenced field payloads.
///
/// Numeric/boolean constants and `Nihil` need no lookup; expression values
/// use the same HIR context as the annotation's owner.
pub(super) fn validate_annotation(
    ann: &radix_hir::HirAnnotation,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_symbol(ann.family)?;
    if let Some(def_id) = ann.contract_id {
        checks.check_def(def_id)?;
    }
    for field in &ann.fields {
        checks.check_symbol(field.name)?;
        match &field.value {
            radix_hir::HirAnnotationValue::Expr(e) => {
                validate_expr(e, checks)?;
            }
            radix_hir::HirAnnotationValue::Type(ty) => checks.check_type(*ty)?,
            radix_hir::HirAnnotationValue::Symbol(s) | radix_hir::HirAnnotationValue::String(s) => {
                checks.check_symbol(*s)?
            }
            _ => {}
        }
    }
    Ok(())
}
