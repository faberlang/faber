//! Assemble exact-route handler snapshots across the static package link set.
//!
//! Semantic `ad_routes` analysis owns handler legality and in-file duplicates; this module
//! expects its already-checked `RouteExport` maps. Package analysis in `analyze` supplies local
//! modules and the expanded library import closure, so importing a module contributes its
//! handlers regardless of symbol use. The builder does not discover dependencies, remap
//! function IDs, or dispatch calls.
//!
//! Exact route strings key the result; consistently normalized defining paths deduplicate whole
//! module contributions. Different paths serving one route yield `SEM005` / `ad_route_duplicate`,
//! and `finish` withholds the table on any conflict. Package labels are attribution, not identity.
//! `local_route_table` rebuilds snapshots for artifact consumers without a library resolver and
//! therefore cannot reconstruct library-served routes.
//!
//! Merging is in memory except for best-effort source reads on duplicates. Frontmatter offsets
//! translate body-relative annotation spans into diagnostic locations; missing text loses context,
//! not the error. Source text is reread, not an analyzed snapshot, so it must remain unchanged for
//! accurate locations. No files are written, handlers executed, or diagnostics printed here.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_module::diagnostics::{Diagnostic, DiagnosticPhase};
use radix_module::file_interface::RouteExport;
use radix_module::semantic::SemanticErrorKind;

/// Provenance of a defining module, independent of the handler's name or linked function ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteOrigin {
    /// Package that owns the defining module (`None` for an unnamed package).
    pub package: Option<String>,
    /// Defining source or library interface path, also the builder's deduplication key.
    ///
    /// Callers must normalize it consistently; the optional package label does not distinguish
    /// keys. The path need not exist for merging to succeed, and is not canonicalized by the
    /// builder.
    pub path: PathBuf,
}

impl RouteOrigin {
    /// Human-readable owner label; an absent source line retains package and file attribution.
    /// A supplied line is one-based and already includes the frontmatter prefix.
    fn display(&self, line: Option<usize>) -> String {
        let location = match line {
            Some(line) => format!("{}:{line}", self.path.display()),
            None => self.path.display().to_string(),
        };
        match &self.package {
            Some(package) => format!("`{package}` ({location})"),
            None => location,
        }
    }
}

/// One statically served route: portable handler facts plus the defining module's provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteEntry {
    /// Portable handler snapshot: handler name within its defining module, body-relative
    /// annotation span, opener/reply type snapshots, and calling shape. It contains no remapped
    /// linked function identity; consumers must locate the definition through `origin` rather
    /// than a bare name alone.
    pub export: RouteExport,
    /// Owner needed to locate the handler module and attribute cross-module duplicates.
    pub origin: RouteOrigin,
}

/// The static Faber handler table: exact route text to its unique handler.
///
/// No prefix matching, normalization, or runtime fallback is performed here. The default table is
/// empty; tables returned by the builder contain no conflicting module contributions. Entries
/// are owned snapshots, not live views of mutable module analyses. Rebuild the table when handler
/// facts change; querying it neither validates the handler nor proves a runtime can execute it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RouteTable {
    /// Route keys and snapshots in deterministic string order, hidden to preserve builder
    /// admission.
    entries: BTreeMap<String, RouteEntry>,
}

impl RouteTable {
    /// Borrow the exact handler for `route`, or `None` when the static table has no such key.
    /// Absence says nothing about whether a later runtime routing tier can answer.
    #[must_use]
    pub fn get(&self, route: &str) -> Option<&RouteEntry> {
        self.entries.get(route)
    }

    /// Whether the static table contains exactly `route`; does not test runtime capability.
    #[must_use]
    pub fn serves(&self, route: &str) -> bool {
        self.entries.contains_key(route)
    }

    /// Borrow every route and entry in lexicographic route-string order, not import order.
    /// An empty table yields no items; iteration has no source-file or runtime effects.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &RouteEntry)> {
        self.entries.iter()
    }

    /// Whether no static handler is registered; an empty table is a valid program fact.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of distinct static route strings, not modules or handler definitions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Accumulate module route sets, withholding the result if any routes conflict.
///
/// Start with `Default::default`, merge the static link set, then consume with `finish`. The first
/// path merged wins ownership internally, but a conflicting table is never returned as success.
/// Re-merging a path is ignored rather than treated as an update, even if its routes or package
/// label changed. Build a new builder to reflect changed analyses.
#[derive(Default)]
pub struct RouteTableBuilder {
    /// First owner of each route, returned only when no conflict diagnostics were collected.
    table: RouteTable,
    /// Modules already merged, so a library module reached from several
    /// importers contributes its routes once.
    merged: BTreeSet<PathBuf>,
    /// Conflicts retained in merge-call order, then lexicographic route order within each call.
    diagnostics: Vec<Diagnostic>,
}

impl RouteTableBuilder {
    /// Merge already-validated module routes, skipping a path seen before in its entirety.
    ///
    /// Keys must agree with each export's route text, and spans must be body-relative to
    /// `origin`. The first module retains each route; each later conflicting module adds a
    /// diagnostic. Calls can read the two source files for diagnostic context, but never write
    /// them. Duplicate errors are deferred to `finish`; even an empty contribution marks the
    /// path as merged. Neither export legality nor agreement between a map key and
    /// `export.route` is checked here: malformed caller-created snapshots violate this input
    /// contract. No source reads occur without conflict.
    pub fn merge_module(&mut self, origin: &RouteOrigin, routes: &BTreeMap<String, RouteExport>) {
        if !self.merged.insert(origin.path.clone()) {
            return;
        }
        for (route, export) in routes {
            if let Some(first) = self.table.entries.get(route) {
                if !first.export.external && !export.external {
                    self.diagnostics
                        .push(duplicate_route_diagnostic(first, origin, export));
                    continue;
                }
                if !same_route_signature(&first.export, export) {
                    self.diagnostics
                        .push(override_signature_mismatch_diagnostic(origin, export));
                    continue;
                }
                if first.export.external && !export.external {
                    self.table.entries.insert(
                        route.clone(),
                        RouteEntry {
                            export: export.clone(),
                            origin: origin.clone(),
                        },
                    );
                }
                continue;
            }
            self.table.entries.insert(
                route.clone(),
                RouteEntry {
                    export: export.clone(),
                    origin: origin.clone(),
                },
            );
        }
    }

    /// Consume the builder and return its complete table, including a valid empty table.
    ///
    /// On conflict, only the accumulated diagnostics are returned; no partial table escapes.
    ///
    /// # Errors
    /// Returns all collected duplicate-route diagnostics when different module paths serve one
    /// route. Each names the first retained owner and the later claimant; no partial table escapes.
    pub fn finish(self) -> Result<RouteTable, Vec<Diagnostic>> {
        if self.diagnostics.is_empty() {
            Ok(self.table)
        } else {
            Err(self.diagnostics)
        }
    }
}

/// Rebuild the table from analyzed package modules alone (FHIR rehydration,
/// where no library resolver exists). Library-served routes are absent from
/// this table; callers that have a resolver use package analysis instead.
///
/// Each `(path, analysis)` must supply a coherent module and a consistently normalized path. The
/// optional package name is copied into every origin only for attribution. No library discovery or
/// source loading is performed except best-effort reads for duplicate diagnostic context. Input
/// order determines ownership on conflict. Per-file legality and duplicates must already have been
/// checked; taking a new snapshot does not repeat semantic admission. Snapshots use no explicit
/// library identity, matching the local-module reconstruction path.
///
/// # Errors
/// Stops at the first `route_exports` snapshot failure with `PKG001` / `ad_route_snapshot_failed`.
/// Otherwise returns all cross-module duplicate diagnostics from the builder. No table is returned
/// on either failure, and the supplied analyses are not modified.
pub fn local_route_table<'a, I>(
    modules: I,
    package: Option<&String>,
) -> Result<RouteTable, Vec<Diagnostic>>
where
    I: IntoIterator<Item = (&'a Path, &'a radix_module::driver::AnalyzedModule)>,
{
    let mut builder = RouteTableBuilder::default();
    for (path, analysis) in modules {
        let routes = radix_module::semantic::passes::routes::route_exports(
            &analysis.hir,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            None,
        )
        .map_err(|err| {
            vec![
                crate::package_diagnostic_error(format!(
                    "`@ ad` route handler cannot be snapshotted: {err:?}"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "ad_route_snapshot_failed"),
            ]
        })?;
        let origin = RouteOrigin {
            package: package.cloned(),
            path: path.to_path_buf(),
        };
        builder.merge_module(&origin, &routes);
    }
    builder.finish()
}

/// Check literal calls only after the whole package route table is available.
pub(crate) fn unknown_call_diagnostics(
    nodes: &BTreeMap<crate::analyze::ModuleId, crate::analyze::AnalyzedProgramNode>,
    routes: &RouteTable,
    library_resolver: &crate::library::LibraryResolver,
    library_cache: &mut crate::library::LibraryInterfaceCache,
) -> Vec<Diagnostic> {
    use radix_module::hir::visit::{HirVisitor, walk_expr};
    use radix_module::hir::{HirExpression, HirExpressionKind};

    struct Calls<'a> {
        analysis: &'a radix_module::driver::AnalyzedModule,
        path: &'a Path,
        routes: &'a RouteTable,
        errors: Vec<Diagnostic>,
    }
    impl HirVisitor for Calls<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Route { route, .. } = &expr.kind {
                let name = self.analysis.interner.resolve(*route);
                if !self.routes.serves(name)
                    && !radix_module::semantic::passes::routes::ad_route_is_reserved(name)
                    && !faber_leaf::is_route(name)
                {
                    let diagnostic = Diagnostic::from_id_bridged_with_message(
                        radix_module::diagnostics::DiagnosticId::UnknownCallRoute,
                        format!("unknown call route `{name}`"),
                    )
                    .with_phase(DiagnosticPhase::Resolve)
                    .with_arg("route", name);
                    let file = self.path.display().to_string();
                    let diagnostic = match read_source(self.path) {
                        Some((raw, offset)) => match (
                            offset.checked_add(expr.span.start),
                            offset.checked_add(expr.span.end),
                        ) {
                            (Some(start), Some(end)) => diagnostic.with_source_context(
                                &file,
                                &raw,
                                radix_module::lexer::Span::new(start, end),
                            ),
                            _ => diagnostic.with_file(file),
                        },
                        None => diagnostic.with_file(file),
                    };
                    self.errors.push(diagnostic);
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut errors = Vec::new();
    for node in nodes.values() {
        let mut calls = Calls {
            analysis: &node.analysis,
            path: &node.path,
            routes,
            errors: Vec::new(),
        };
        calls.visit_program(&node.analysis.hir);
        errors.extend(calls.errors);
    }
    let mut visited = BTreeSet::new();
    for import in nodes
        .values()
        .flat_map(|node| node.expanded_library_imports.iter())
    {
        let path = &import.module.interface_path;
        if !visited.insert(path.clone()) {
            continue;
        }
        if let Ok(analysis) =
            crate::library::library_cached_analysis(import, library_resolver, library_cache)
        {
            let mut calls = Calls {
                analysis,
                path,
                routes,
                errors: Vec::new(),
            };
            calls.visit_program(&analysis.hir);
            errors.extend(calls.errors);
        }
    }
    errors
}

fn same_route_signature(a: &RouteExport, b: &RouteExport) -> bool {
    a.opener == b.opener && a.reply == b.reply && a.error == b.error && a.kind == b.kind
}

fn override_signature_mismatch_diagnostic(
    second_origin: &RouteOrigin,
    second: &RouteExport,
) -> Diagnostic {
    let second_source = read_source(&second_origin.path);
    let mut diagnostic = Diagnostic::from_id_bridged_with_message(
        radix_module::diagnostics::DiagnosticId::AnswerOverrideSignatureMismatch,
        format!(
            "handler for route `{}` does not match the declared external contract signature",
            second.route
        ),
    )
    .with_phase(DiagnosticPhase::Typecheck)
    .with_semantic_kind(SemanticErrorKind::TypeMismatch)
    .with_arg("route", second.route.clone());
    let file = second_origin.path.display().to_string();
    diagnostic = match &second_source {
        Some((raw, offset)) => match (
            offset.checked_add(second.span.start),
            offset.checked_add(second.span.end),
        ) {
            (Some(start), Some(end)) => diagnostic.with_source_context(
                &file,
                raw,
                radix_module::lexer::Span::new(start, end),
            ),
            _ => diagnostic.with_file(file),
        },
        None => diagnostic.with_file(file),
    };
    diagnostic
}

/// Attribute the error to the later handler while naming both owners. Source snapshots are
/// optional because artifact consumers may not have source files on disk. The second export's
/// route supplies diagnostic text; the builder requires it to agree with the conflicting map key.
fn duplicate_route_diagnostic(
    first: &RouteEntry,
    second_origin: &RouteOrigin,
    second: &RouteExport,
) -> Diagnostic {
    let first_line = source_line(&first.origin.path, first.export.span.start);
    let second_source = read_source(&second_origin.path);
    let second_line = second_source.as_ref().and_then(|(raw, offset)| {
        source_byte_offset(*offset, second.span.start).map(|byte| line_of(raw, byte))
    });
    let first_label = first.origin.display(first_line);
    let second_label = second_origin.display(second_line);
    let mut diagnostic = Diagnostic::from_id_bridged_with_message(
        radix_module::diagnostics::DiagnosticId::AdRouteDuplicate,
        format!(
            "route '{}' is served by both {first_label} and {second_label}",
            second.route
        ),
    )
    .with_phase(DiagnosticPhase::Resolve)
    .with_semantic_kind(SemanticErrorKind::DefinitionDuplicate)
    .with_arg("route", second.route.clone())
    .with_arg("first", first_label)
    .with_arg("second", second_label);
    let file = second_origin.path.display().to_string();
    diagnostic = match &second_source {
        Some((raw, offset)) => match (
            offset.checked_add(second.span.start),
            offset.checked_add(second.span.end),
        ) {
            (Some(start), Some(end)) => diagnostic.with_source_context(
                &file,
                raw,
                radix_module::lexer::Span::new(start, end),
            ),
            _ => diagnostic.with_file(file),
        },
        None => diagnostic.with_file(file),
    };
    diagnostic
}

/// Raw file text plus the byte offset of the peeled body (spans are
/// body-relative). An unreadable/non-UTF-8 file yields `None`; a peeling failure keeps the raw file
/// with offset zero so diagnostic rendering remains best effort rather than masking the duplicate.
fn read_source(path: &Path) -> Option<(String, u32)> {
    let raw = std::fs::read_to_string(path).ok()?;
    let offset = radix_module::driver::peel_raw_source(&path.display().to_string(), &raw)
        .ok()
        .map_or(0, |peeled| peeled.body_byte_offset);
    Some((raw, offset))
}

/// Add a body-relative span to the peeled-body offset without wrapping the source location.
fn source_byte_offset(peeled_body_start: u32, body_relative_offset: u32) -> Option<usize> {
    usize::try_from(peeled_body_start.checked_add(body_relative_offset)?).ok()
}

/// Convert a body-relative byte position to a one-based raw-source line when text is available.
fn source_line(path: &Path, body_offset: u32) -> Option<usize> {
    read_source(path).and_then(|(raw, offset)| {
        source_byte_offset(offset, body_offset).map(|byte| line_of(&raw, byte))
    })
}

/// Return a one-based line by counting newline bytes before a clamped byte position.
///
/// EOF and out-of-range positions use the final line; an empty source is line one. Byte slicing
/// avoids requiring a UTF-8 character boundary merely to locate a diagnostic's line.
fn line_of(raw: &str, byte: usize) -> usize {
    raw.as_bytes()[..byte.min(raw.len())]
        .split(|&b| b == b'\n')
        .count()
}

#[cfg(test)]
#[path = "route_table_test.rs"]
mod tests;
