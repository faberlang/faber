//! Merge analyzed module route exports into the program's static handler table.
//!
//! Semantic `ad_routes` analysis owns per-file legality and duplicates. This module receives its
//! `RouteExport` snapshots and rejects the same exact route from different module paths with
//! `SEM005` / `ad_route_duplicate`. Package analysis supplies local modules plus the expanded library
//! import closure, so merely importing a module links its handlers regardless of symbol use. This
//! module does not discover that closure or perform runtime routing.
//!
//! Each module's routes come from its `FileInterface::routes` facts
//! (per-file legality and in-file duplicates are `passes::ad_routes` work).
//! This module merges them and reports a route served by two different
//! modules — in one package or across packages — as `SEM005`
//! `ad_route_duplicate`, naming both definitions.
//!
//! Merging is in memory except for best-effort source reads when rendering duplicate diagnostics.
//! Missing source loses line/context information, not the duplicate error. `local_route_table`
//! rebuilds local snapshots for artifact loading; it does not restore library-served routes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_module::diagnostics::{Diagnostic, DiagnosticPhase};
use radix_module::file_interface::RouteExport;
use radix_module::semantic::SemanticErrorKind;

/// Where one route handler is defined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteOrigin {
    /// Package that owns the defining module (`None` for an unnamed package).
    pub package: Option<String>,
    /// Defining source or library interface path, also the builder's deduplication key.
    ///
    /// Callers must normalize it consistently; the optional package label does not distinguish keys.
    pub path: PathBuf,
}

impl RouteOrigin {
    /// Human-readable owner label; an absent source line retains package and file attribution.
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

/// One tier-1 route: its handler facts plus the defining module.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteEntry {
    /// Portable handler snapshot: defining-module name, body-relative annotation span, opener/reply
    /// type snapshots, and calling shape. It contains no remapped linked function identity.
    pub export: RouteExport,
    /// Owner needed to locate the handler module and attribute cross-module duplicates.
    pub origin: RouteOrigin,
}

/// The static Faber handler table: exact route text to its unique handler.
///
/// No prefix matching, normalization, or runtime fallback is performed here. The default table is
/// empty; nonempty tables returned by the builder contain no conflicting module contributions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RouteTable {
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
#[derive(Default)]
pub struct RouteTableBuilder {
    table: RouteTable,
    /// Modules already merged, so a library module reached from several
    /// importers contributes its routes once.
    merged: BTreeSet<PathBuf>,
    diagnostics: Vec<Diagnostic>,
}

impl RouteTableBuilder {
    /// Merge already-validated module routes, skipping a path seen before in its entirety.
    ///
    /// Keys must agree with each export's route text, and spans must be body-relative to `origin`.
    /// The first module retains each route; each later conflicting module adds a diagnostic. Calls
    /// can read the two source files for diagnostic context, but never write them. Duplicate errors
    /// are deferred to `finish`; even an empty contribution marks the path as merged.
    pub fn merge_module(&mut self, origin: &RouteOrigin, routes: &BTreeMap<String, RouteExport>) {
        if !self.merged.insert(origin.path.clone()) {
            return;
        }
        for (route, export) in routes {
            if let Some(first) = self.table.entries.get(route) {
                self.diagnostics
                    .push(duplicate_route_diagnostic(first, origin, export));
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
    /// Returns the duplicate-route diagnostics when two modules serve one route.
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
/// source loading is performed except best-effort reads for duplicate diagnostic context.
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
        let routes = radix_module::semantic::passes::ad_routes::route_exports(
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

/// Attribute the error to the later handler while naming both owners. Source snapshots are
/// optional because artifact consumers may not have source files on disk.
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
    let mut diagnostic = Diagnostic::error(format!(
        "route '{}' is served by both {first_label} and {second_label}",
        second.route
    ))
    .with_phase(DiagnosticPhase::Resolve)
    .with_code("SEM005")
    .with_semantic_kind(SemanticErrorKind::DefinitionDuplicate)
    .with_arg("issue", "ad_route_duplicate")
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

/// Count newline bytes through a clamped byte position; no UTF-8 character boundary is required.
fn line_of(raw: &str, byte: usize) -> usize {
    raw.as_bytes()[..byte.min(raw.len())]
        .split(|&b| b == b'\n')
        .count()
}

#[cfg(test)]
#[path = "route_table_test.rs"]
mod tests;
