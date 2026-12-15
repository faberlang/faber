//! Per-file `@ ad '<route>'` handler validation and portable route exports.
//!
//! `check` reads parsed top-level statements and their function/class/interface annotations,
//! accumulating placement, handler-shape, route-spelling, reservation, and duplicate diagnostics.
//! It does not recursively search statement bodies. Within the inspected declarations, accepted
//! handlers have a body, no generic parameters, at most one opener parameter, and neither kernel
//! nor external posture. Visibility is not a restriction: the route, rather than a normal item
//! export, exposes the handler. The semantic coordinator calls validation independently of the
//! lint switch; it is not merely an advisory annotation check.
//!
//! `route_exports` separately reads analyzed HIR plus its matching type table, interner, resolver,
//! and optional library identity. Callers must first establish legality and successful analysis;
//! collection snapshots opener/reply types into a route-keyed, sorted map for file interfaces.
//! Package-wide duplicates and host-route precedence belong to `radix-program`, not this pass.
//!
//! Validation returns all errors found within its traversal, even after earlier semantic errors.
//! Snapshot failure returns no partial map; collection does not repeat the AST checks. Neither
//! operation mutates its input, performs I/O, or resolves a route against a live host. Annotation
//! lowering in `lower::annotation` supplies the HIR route facts consumed by export collection.

use crate::file_interface::{
    FileInterfaceError, FileInterfaceResult, InterfaceLibraryIdentity, RouteExport,
    RouteHandlerKind, snapshot_interface_type_with_identity,
};
use crate::{Resolver, SemanticError, SemanticErrorKind, TypeTable};
use radix_hir::{HirItemKind, HirModule};
use radix_lexer::{Interner, Span};
use radix_syntax::{
    Annotation, AnnotationKind, ClassMemberKind, Expr, ExprKind, FuncDecl, Program, Stmt, StmtKind,
    Visitor, walk_expr, walk_stmt,
};
use radix_types::{Primitive, Type};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Exact builtin route names that user handlers may not claim, even outside `runtime`/`faber`.
///
/// These are in-process runtime services, not a list of host-provided routes. Runtime dispatch
/// and product route planning carry corresponding reservation checks.
pub const BUILTIN_AD_ROUTES: &[&str] =
    &["runtime:echo", "processus:exi", "faber:echo", "faber:exit"];

/// Case-sensitive prefix reserved with either a `:` or `/` separator.
///
/// Reservation applies to every name under this prefix, not just `BUILTIN_AD_ROUTES`.
pub const RESERVED_AD_ROUTE_PREFIX: &str = "runtime";

/// Reserved built-in route prefixes (`faber:` is the canonical built-in atom; `runtime:` is kept
/// during the transition).
pub const RESERVED_AD_ROUTE_PREFIXES: &[&str] = &["faber", "runtime"];

/// Legacy internal Norma leaf prefixes exempted from requiring a `[routes]` alias during
/// transition to `faber:*`. Other built-in leaf prefixes are recognized via
/// [`radix_target::Leaf::from_route`].
const LEGACY_INTERNAL_LEAF_PREFIXES: &[&str] = &["db", "file_reader", "seratura", "package_fs"];

/// Reserved `[routes]` alias names that cannot be overridden in `faber.toml` or file frontmatter.
pub const RESERVED_ROUTE_ALIAS_KEYS: &[&str] = &["faber", "runtime", "norma"];

fn scope_segments_valid(scope_without_at: &str) -> bool {
    let mut parts = scope_without_at.split('/');
    let (Some(owner), Some(pkg)) = (parts.next(), parts.next()) else {
        return false;
    };
    !owner.is_empty() && !pkg.is_empty() && parts.all(|p| !p.is_empty())
}

/// Whether `route` is a canonical scoped route (`@owner/pkg:name`, `@owner/pkg/sub:name`,
/// or slash-form `@owner/pkg/op...`).
#[must_use]
pub fn route_is_scoped(route: &str) -> bool {
    if !ad_route_shape_is_valid(route) {
        return false;
    }
    let Some(rest) = route.strip_prefix('@') else {
        return false;
    };
    if let Some((scope, name)) = rest.split_once(':') {
        !name.is_empty() && scope_segments_valid(scope)
    } else {
        let mut parts = rest.split('/');
        let (Some(owner), Some(pkg), Some(first_op)) = (parts.next(), parts.next(), parts.next())
        else {
            return false;
        };
        !owner.is_empty() && !pkg.is_empty() && !first_op.is_empty() && parts.all(|p| !p.is_empty())
    }
}

/// Whether `key` is a valid `[routes]` alias name (non-empty ASCII graphic, no separators
/// or `@`/quotes, and not a reserved built-in prefix).
#[must_use]
pub fn route_alias_key_is_valid(key: &str) -> bool {
    !key.is_empty()
        && !RESERVED_ROUTE_ALIAS_KEYS.contains(&key)
        && key
            .chars()
            .all(|c| c.is_ascii_graphic() && !matches!(c, ':' | '/' | '@' | '\'' | '"'))
}

/// Whether `target` is a valid canonical `[routes]` alias target (`@owner/pkg` or
/// `@owner/pkg/subpath`).
#[must_use]
pub fn route_alias_target_is_valid(target: &str) -> bool {
    let Some(rest) = target.strip_prefix('@') else {
        return false;
    };
    if !target
        .chars()
        .all(|c| c.is_ascii_graphic() && !matches!(c, ':' | '\'' | '"'))
    {
        return false;
    }
    scope_segments_valid(rest)
}

/// Whether `route` belongs to the built-in `faber:` atom or a legacy built-in runtime/leaf
/// prefix exempted from requiring a `@owner/pkg` scope or `[routes]` alias.
#[must_use]
pub fn route_is_builtin_namespace(route: &str) -> bool {
    if ad_route_is_reserved(route) || radix_target::Leaf::from_route(route).is_some() {
        return true;
    }
    route
        .split([':', '/'])
        .next()
        .is_some_and(|prefix| LEGACY_INTERNAL_LEAF_PREFIXES.contains(&prefix))
}

/// Resolve an authored route against `aliases` into its canonical wire string.
///
/// Built-in namespaces (`faber:*`, `runtime:*`, and transition built-in leaves) and already-scoped
/// `@owner/pkg:...` routes pass through unchanged. An aliased bare prefix (`ui:toggle` or
/// `ui/toggle` with `ui = "@org/app/ui"`) expands to `@org/app/ui:toggle`.
///
/// # Errors
/// Returns the undeclared bare prefix when `route` is neither built-in, scoped, nor aliased.
pub fn expand_route<'a>(
    route: &'a str,
    aliases: &BTreeMap<String, String>,
) -> Result<Cow<'a, str>, String> {
    if route_is_builtin_namespace(route) || route_is_scoped(route) {
        return Ok(Cow::Borrowed(route));
    }
    let Some(split) = route.find([':', '/']) else {
        return Err(route.to_owned());
    };
    let (prefix, suffix) = (&route[..split], &route[split + 1..]);
    if let Some(target) = aliases.get(prefix) {
        Ok(Cow::Owned(format!("{target}:{suffix}")))
    } else {
        Err(prefix.to_owned())
    }
}

/// Test route spelling without checking reservations or handler legality.
///
/// The first `:` or `/` must have nonempty text on both sides. Every character must be printable
/// non-whitespace ASCII other than either quote character. Additional separators are accepted
/// as part of the suffix; case is preserved and no normalization is performed. This is not URI
/// parsing: it accepts either separator form and does not decode escapes or identify a provider.
#[must_use]
pub fn ad_route_shape_is_valid(route: &str) -> bool {
    let Some(split) = route.find([':', '/']) else {
        return false;
    };
    let (prefix, name) = (&route[..split], &route[split + 1..]);
    !prefix.is_empty()
        && !name.is_empty()
        && route
            .chars()
            .all(|c| c.is_ascii_graphic() && c != '\'' && c != '"')
}

/// Test exact builtin names and reserved prefixes (`faber:` and `runtime:`), independently of
/// route-shape validity.
///
/// Comparisons are case-sensitive. Even a bare `faber` / `runtime` or an empty suffix under those
/// prefixes returns `true`; callers needing a well-formed route must also use
/// `ad_route_shape_is_valid`.
#[must_use]
pub fn ad_route_is_reserved(route: &str) -> bool {
    BUILTIN_AD_ROUTES.contains(&route)
        || route
            .split([':', '/'])
            .next()
            .is_some_and(|prefix| RESERVED_AD_ROUTE_PREFIXES.contains(&prefix))
}

/// Construct a placement/shape diagnostic with a central-registry diagnostic ID.
fn invalid(span: Span, id: radix_diagnostics::DiagnosticId) -> SemanticError {
    SemanticError::from_id(id, SemanticErrorKind::AnnotationInvalid, span)
}

/// Preserve annotation order and spans while selecting parsed route annotations.
fn ad_annotations(
    annotations: &[Annotation],
) -> impl Iterator<Item = (&Annotation, &radix_syntax::RouteAnnotation)> {
    annotations
        .iter()
        .filter_map(|annotation| match &annotation.kind {
            AnnotationKind::Route(ad) => Some((annotation, ad)),
            _ => None,
        })
}

/// Recognize the canonical annotation family in either named annotation representation.
fn annotation_named(annotation: &Annotation, interner: &Interner, family: &str) -> bool {
    match &annotation.kind {
        AnnotationKind::Statement(stmt) => interner.resolve(stmt.name.name) == family,
        AnnotationKind::Braced(braced) => interner.resolve(braced.name.name) == family,
        _ => false,
    }
}

/// Validate route handlers on the top-level statements of one parsed file.
///
/// `interner` must own the program's symbols. Class members and interface methods are inspected
/// for misplaced annotations, but nested statement bodies are not traversed. `Ok(())` means no
/// violations were found in that traversal; it is not a typecheck or a portable-signature proof.
/// The program is unchanged, and the temporary duplicate-route map is discarded.
///
/// # Errors
///
/// Returns accumulated `AnnotationInvalid` errors for placement, multiplicity, generic/kernel/
/// external/bodyless posture, arity, malformed spelling, or reservation, and `DefinitionDuplicate`
/// errors for repeated valid, unreserved routes. Diagnostics carry stable `issue` arguments.
/// Handler-shape errors can coexist with duplicate errors. Among first routes on top-level
/// functions, only malformed or reserved spellings are excluded from duplicate tracking.
/// An empty program succeeds.
///
/// # Panics
///
/// Panics if a symbol accessed during validation is out of bounds in `interner`. Symbols from
/// another interner that happen to be in range are not detected.
#[derive(Default)]
struct ServedRouteSlot {
    bodied: Option<String>,
    external: Option<String>,
}

pub fn check(
    program: &Program,
    interner: &Interner,
    route_aliases: &BTreeMap<String, String>,
) -> Result<(), Vec<SemanticError>> {
    let mut errors = Vec::new();
    // canonical route → first bodied/external handler names, for the in-file duplicate rule.
    let mut served: BTreeMap<String, ServedRouteSlot> = BTreeMap::new();
    for stmt in &program.statements {
        check_stmt(stmt, interner, route_aliases, &mut served, &mut errors);
    }
    struct RouteExprNamespaceChecker<'a> {
        interner: &'a Interner,
        route_aliases: &'a BTreeMap<String, String>,
        errors: &'a mut Vec<SemanticError>,
    }
    impl Visitor for RouteExprNamespaceChecker<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if let ExprKind::Route(ad_expr) = &expr.kind {
                let route = self.interner.resolve(ad_expr.path);
                if ad_route_shape_is_valid(route)
                    && let Err(prefix) = expand_route(route, self.route_aliases)
                {
                    self.errors.push(
                        invalid(
                            expr.span,
                            radix_diagnostics::DiagnosticId::RouteNamespaceRequired,
                        )
                        .with_arg("route", route)
                        .with_arg("prefix", prefix),
                    );
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut expr_checker = RouteExprNamespaceChecker {
        interner,
        route_aliases,
        errors: &mut errors,
    };
    for stmt in &program.statements {
        walk_stmt(&mut expr_checker, stmt);
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Inspect only the declaration and member annotation locations represented by this statement.
fn check_stmt(
    stmt: &Stmt,
    interner: &Interner,
    route_aliases: &BTreeMap<String, String>,
    served: &mut BTreeMap<String, ServedRouteSlot>,
    errors: &mut Vec<SemanticError>,
) {
    match &stmt.kind {
        StmtKind::Func(func) => check_handler(stmt, func, interner, route_aliases, served, errors),
        StmtKind::Class(class) => {
            reject_misplaced(&stmt.annotations, errors);
            for member in &class.members {
                reject_misplaced(&member.annotations, errors);
                if let ClassMemberKind::Method(method) = &member.kind {
                    reject_misplaced(&method.annotations, errors);
                }
            }
        }
        StmtKind::Interface(iface) => {
            reject_misplaced(&stmt.annotations, errors);
            for method in &iface.methods {
                reject_misplaced(&method.annotations, errors);
            }
        }
        _ => reject_misplaced(&stmt.annotations, errors),
    }
}

/// Report each route annotation at a location that cannot declare a top-level handler.
fn reject_misplaced(annotations: &[Annotation], errors: &mut Vec<SemanticError>) {
    for (annotation, _) in ad_annotations(annotations) {
        errors.push(invalid(
            annotation.span,
            radix_diagnostics::DiagnosticId::AnswerHandlerNotTopLevelFunction,
        ));
    }
}

/// Merge statement/function annotation locations, then validate the first declared route.
///
/// Extra route annotations each receive a multiplicity error; only the first route participates
/// in spelling and duplicate checks. Other handler errors do not stop route uniqueness tracking.
fn check_handler(
    stmt: &Stmt,
    func: &FuncDecl,
    interner: &Interner,
    route_aliases: &BTreeMap<String, String>,
    served: &mut BTreeMap<String, ServedRouteSlot>,
    errors: &mut Vec<SemanticError>,
) {
    // Both AST annotation locations are inspected because parsers/callers can populate either;
    // their merged order also determines which route owns the primary diagnostic span.
    let all = || stmt.annotations.iter().chain(func.annotations.iter());
    let ads: Vec<(&Annotation, &radix_syntax::RouteAnnotation)> = ad_annotations(&stmt.annotations)
        .chain(ad_annotations(&func.annotations))
        .collect();
    let Some(&(first, first_ad)) = ads.first() else {
        return;
    };
    let route_sym = first_ad.route;
    let span = first.span;
    for (extra, _) in ads.iter().skip(1) {
        errors.push(invalid(
            extra.span,
            radix_diagnostics::DiagnosticId::AnswerHandlerMultipleRoutes,
        ));
    }
    if !func.type_params.is_empty() {
        errors.push(invalid(
            span,
            radix_diagnostics::DiagnosticId::AnswerHandlerGeneric,
        ));
    }
    if all().any(|a| matches!(a.kind, AnnotationKind::Kernel(_))) {
        errors.push(invalid(
            span,
            radix_diagnostics::DiagnosticId::AnswerHandlerKernel,
        ));
    }
    if all().any(|a| annotation_named(a, interner, radix_lexer::KeywordId::Externa.canonical_key()))
    {
        errors.push(invalid(
            span,
            radix_diagnostics::DiagnosticId::AnswerHandlerExtern,
        ));
    } else if func.body.is_none() && !first_ad.external {
        errors.push(invalid(
            span,
            radix_diagnostics::DiagnosticId::AnswerHandlerBodyless,
        ));
    }
    if func.params.len() > 1 {
        errors.push(
            invalid(span, radix_diagnostics::DiagnosticId::AnswerHandlerArity)
                .with_arg("count", func.params.len().to_string()),
        );
    }

    // A route with no usable identity cannot participate in the duplicate table; other
    // handler-shape errors above still allow this first route to reserve its in-file name.
    let route = interner.resolve(route_sym);
    if !ad_route_shape_is_valid(route) {
        errors.push(
            invalid(span, radix_diagnostics::DiagnosticId::AnswerRouteShape)
                .with_arg("route", route),
        );
        return;
    }
    if ad_route_is_reserved(route) {
        errors.push(
            invalid(span, radix_diagnostics::DiagnosticId::AnswerRouteReserved)
                .with_arg("route", route),
        );
        return;
    }
    let canonical_route = match expand_route(route, route_aliases) {
        Ok(expanded) => expanded.into_owned(),
        Err(prefix) => {
            errors.push(
                invalid(
                    span,
                    radix_diagnostics::DiagnosticId::RouteNamespaceRequired,
                )
                .with_arg("route", route)
                .with_arg("prefix", prefix),
            );
            return;
        }
    };
    let handler = interner.resolve(func.name.name).to_owned();
    let slot = served.entry(canonical_route.clone()).or_default();
    let conflict = if first_ad.external {
        slot.external.as_ref()
    } else {
        slot.bodied.as_ref()
    };
    if let Some(first_handler) = conflict {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::AdRouteDuplicate,
                SemanticErrorKind::DefinitionDuplicate,
                span,
            )
            .with_arg("route", canonical_route)
            .with_arg("first", first_handler.clone())
            .with_arg("second", handler),
        );
        return;
    }
    if first_ad.external {
        slot.external = Some(handler);
    } else {
        slot.bodied = Some(handler);
    }
}

/// Snapshot routes served by the top-level functions of an analyzed module.
///
/// `hir`, `types`, `interner`, and `resolver` must come from the same successful analysis. The
/// caller must establish handler legality, including uniqueness, with `check`; this collector
/// does not revalidate it. Without that precondition, only the first route annotation and opener
/// are read, and a later function with the same route replaces the earlier map entry.
///
/// Returns an owned map sorted by exact route spelling, including private handlers. An empty
/// map means no top-level function had a route annotation. `opener: None` means no parameter;
/// `reply: None` means no return type or a directly stored `vacuum` return. Async/generator flags
/// select the handler kind, while presence of an error type sets `failable` without snapshotting
/// that error type. `identity` supplies the snapshotting module's nominal-identity fallback;
/// `None` leaves only identities recoverable from the resolver. Inputs are not mutated.
///
/// # Errors
///
/// Returns `crate::file_interface::FileInterfaceError` if an opener or reply type cannot be
/// represented portably. No partial route map is returned. The error channel's type is not
/// snapshotted, so `failable` alone does not establish its portable representation.
///
/// # Panics
///
/// Panics if an accessed type or symbol ID is out of bounds in its matching arena. Recursive
/// type snapshotting also assumes terminating type/index structures.
pub fn route_exports(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<BTreeMap<String, RouteExport>> {
    route_exports_with_context(hir, types, interner, resolver, identity)
        .map_err(|error| error.error)
}

/// A route snapshot failure and the exact HIR source that caused it.
#[derive(Debug)]
pub struct RouteExportError {
    pub error: FileInterfaceError,
    pub route: String,
    pub handler: String,
    pub parameter: Option<String>,
    pub ty: radix_types::TypeId,
    pub span: Span,
}

/// Collect routes while retaining the source context of a failed conversion.
pub fn route_exports_with_context(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    identity: Option<&InterfaceLibraryIdentity>,
) -> Result<BTreeMap<String, RouteExport>, RouteExportError> {
    let mut routes = BTreeMap::new();
    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let Some((annotation, route)) = item.annotations.iter().find_map(|annotation| {
            annotation
                .ad_route(interner)
                .map(|route| (annotation, route))
        }) else {
            continue;
        };
        let snapshot =
            |ty| snapshot_interface_type_with_identity(ty, types, interner, resolver, identity);
        let context = |error, ty, span, parameter| RouteExportError {
            error,
            route: interner.resolve(route).to_owned(),
            handler: interner.resolve(func.name).to_owned(),
            parameter,
            ty,
            span,
        };
        let opener = func
            .params
            .first()
            .map(|param| {
                snapshot(param.ty).map_err(|error| {
                    context(
                        error,
                        param.ty,
                        param.span,
                        Some(interner.resolve(param.name).to_owned()),
                    )
                })
            })
            .transpose()?;
        // Reply absence is based on the declared HIR slot, not inferred body output. Only a
        // directly stored vacuum is elided here; alias handling belongs to the snapshot helper.
        let reply = func
            .ret_ty
            .filter(|ty| !matches!(types.get(*ty), Type::Primitive(Primitive::Void)))
            .map(|ty| snapshot(ty).map_err(|error| context(error, ty, item.span, None)))
            .transpose()?;
        let error = func
            .err_ty
            .map(|ty| snapshot(ty).map_err(|error| context(error, ty, item.span, None)))
            .transpose()?;
        let kind = match (func.is_async, func.is_generator) {
            (false, false) => RouteHandlerKind::Sync,
            (true, false) => RouteHandlerKind::Async,
            (false, true) => RouteHandlerKind::Cursor,
            (true, true) => RouteHandlerKind::AsyncCursor,
        };
        let external = annotation.is_route_external(interner);
        let route = interner.resolve(route).to_owned();
        if external
            && routes
                .get(&route)
                .is_some_and(|existing: &RouteExport| !existing.external)
        {
            continue;
        }
        routes.insert(
            route.clone(),
            RouteExport {
                route,
                handler: interner.resolve(func.name).to_owned(),
                opener,
                reply,
                error,
                kind,
                failable: func.err_ty.is_some() || external,
                external,
                span: annotation.span,
            },
        );
    }
    Ok(routes)
}

#[cfg(test)]
#[path = "routes_test.rs"]
mod tests;
