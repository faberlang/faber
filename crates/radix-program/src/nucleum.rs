//! Collect package device metadata and attach MIR bodies for a separate nucleum sidecar.
//!
//! Analyzed package nodes supply coherent HIR, resolver/type/symbol arenas, and export names.
//! `radix_module::hir::package` owns the schema, local call scan, body encoding, and validation
//! routines. This layer merges records and writes `nucleum-fragments.bin`. The FHIR builder in
//! `fhir` owns its envelope and output directory.
//!
//! Collection checks body presence and cycles in the recorded same-module device graph, not
//! complete import-resolved acyclicity or canonical byte integrity. Module keys selected here are
//! basenames, with a display-path fallback; supplied metadata must use exactly those keys,
//! even if its producer normally uses package-relative paths. Basename uniqueness is not checked.
//!
//! Collection and lowering fail with diagnostics rather than emitting them. Attachment is not
//! transactional: earlier bodies can remain installed on failure. Only the sidecar writer does
//! file I/O; it overwrites the destination without creating directories, coordinating envelope
//! writes, or invoking a target toolchain. Export filtering is a query, not an admission gate.

use crate::analyze::{AnalyzedProgram, AnalyzedProgramNode};
use radix_module::diagnostics::{Diagnostic, DiagnosticPhase};
use radix_module::hir::package::{
    NucleumPackageError, NucleumProgramMetadata, collect_nucleum_metadata, encode_nucleum_metadata,
};
use std::path::{Path, PathBuf};

/// Fixed filename joined to the caller's artifact directory by `write_nucleum_sidecar`.
///
/// The file contains encoded nucleum metadata and attached bodies, not the FHIR package envelope.
pub const NUCLEUM_FRAGMENT_ARTIFACT_FILE: &str = "nucleum-fragments.bin";

/// Relative path key for a unit: its file name when present, otherwise the
/// full display path. The same key names the unit in fragment metadata and the
/// canonical MIR sidecar. No root stripping or path normalization occurs; distinct directories
/// containing the same filename produce the same key.
fn node_relative_path(node: &AnalyzedProgramNode) -> String {
    node.path.file_name().map_or_else(
        || node.path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Collect and validate nucleum metadata for an analyzed package.
///
/// Each node must contain matching HIR, resolver, type arena, and interner from analysis. Records
/// use the node's basename as their module key. Nodes are visited in map order and merged records
/// sort by module key then bare name, without deduplication or a basename-uniqueness check. Empty
/// packages return empty, current-version metadata. No bodies are lowered or files read here;
/// success does not establish that canonical MIR bytes have been attached.
///
/// Public device entries must report a HIR body or nonempty MIR bytes. The recorded same-module
/// call graph must be acyclic. Both checks run during node collection and after merging; complete
/// cross-module acyclicity is not verified by this scan.
///
/// # Errors
///
/// Returns the first collection or merged-validation failure as an analysis-phase `PKG001`
/// diagnostic, including the underlying issue and reason. Node failures name the node path;
/// merged failures name the package root. The analyzed program is not modified.
///
/// # Panics
/// Collection can panic if HIR types or symbols do not belong to the node's companion arenas.
pub fn metadata_for_program(
    program: &AnalyzedProgram,
) -> Result<NucleumProgramMetadata, Diagnostic> {
    let mut metadata = NucleumProgramMetadata::new();
    for node in program.nodes.values() {
        let relative = node_relative_path(node);
        metadata.merge(
            collect_nucleum_metadata(&node.analysis, &relative)
                .map_err(|error| nucleum_diagnostic(&node.path, &error))?,
        );
    }
    metadata
        .require_importable_device_bodies()
        .and_then(|()| metadata.require_acyclic())
        .map_err(|error| nucleum_diagnostic(&program.spec.package_root, &error))?;
    Ok(metadata)
}

/// Export names that remain in target symbol tables after composition.
///
/// Returns sorted, deduplicated export spellings after removing the metadata's private
/// non-launch device names. Filtering compares bare names, not module
/// identities. An empty vector means no names survived.
///
/// Metadata errors are discarded here: on collection failure no names are omitted.
/// Callers requiring validated metadata must call `metadata_for_program` first rather than treating
/// this convenience query as an admission check. The analyzed program is not changed. Ordinary
/// exports sharing a bare name with an omitted device item are filtered too; this is not a
/// module-qualified symbol-selection operation.
///
/// # Panics
/// Metadata collection can panic for incoherent analyzed arenas, as in `metadata_for_program`.
#[must_use]
pub fn target_symbol_exports(program: &AnalyzedProgram) -> Vec<String> {
    let omitted = metadata_for_program(program)
        .map(|metadata| metadata.omitted_target_symbol_names())
        .unwrap_or_default();
    let mut names = program
        .nodes
        .values()
        .flat_map(|node| node.export_names.iter().cloned())
        .filter(|name| !omitted.iter().any(|fragment| fragment == name))
        .collect::<Vec<_>>();
    names.sort();
    names.dedup();
    names
}

/// Encode metadata and overwrite the sidecar in `artifact_root`, returning its joined path.
///
/// The directory must already exist. Encoding serializes the supplied state without validating
/// bodies, compilation modes, versions, or acyclicity; callers must collect, validate, and attach
/// first. Even empty metadata is encoded and written. The write is neither a temporary-file rename
/// nor atomic with the FHIR envelope write, and does not remove an existing envelope on failure.
///
/// # Errors
///
/// Returns a one-element vector containing a package diagnostic on encoding or filesystem failure.
/// A failed write may have truncated the destination; no cleanup or retry occurs. These local
/// writer errors carry the message and `PKG001` code, without a structured issue or file label.
pub fn write_nucleum_sidecar(
    artifact_root: &Path,
    metadata: &NucleumProgramMetadata,
) -> Result<PathBuf, Vec<Diagnostic>> {
    let path = artifact_root.join(NUCLEUM_FRAGMENT_ARTIFACT_FILE);
    let bytes = encode_nucleum_metadata(metadata).map_err(|error| {
        vec![crate::package_diagnostic_error(format!(
            "could not encode nucleum fragment artifacts: {error}"
        ))]
    })?;
    std::fs::write(&path, bytes).map_err(|error| {
        vec![crate::package_diagnostic_error(format!(
            "could not write nucleum fragment artifacts: {error}"
        ))]
    })?;
    Ok(path)
}

/// Preserve structured metadata issues while attributing them to the package import boundary.
fn nucleum_diagnostic(path: &Path, error: &NucleumPackageError) -> Diagnostic {
    crate::package_diagnostic_error(error.to_string())
        .with_phase(DiagnosticPhase::Analysis)
        .with_file(path.display().to_string())
        .with_arg("issue", error.issue())
        .with_arg("reason", error.reason())
        .with_arg("site", "import")
}

#[cfg(test)]
#[path = "nucleum_test.rs"]
mod tests;
