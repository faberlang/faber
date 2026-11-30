//! Inspectable package artifact plans derived from an analyzed source graph.
//!
//! `analyze` owns source loading and coherent per-module analysis; this module
//! describes source, generated-file, runtime, and dependency identities without
//! emitting code. It also reads manifests and lockfiles for package identity and
//! Rust native-library selection. Paths are descriptive: no directories or files
//! are created, and no target toolchain is invoked.
//!
//! `plan_package` expects module segments and entry flags from
//! [`crate::analyze::AnalyzedProgram`].
//! It deduplicates nodes by ID and sorts nodes and edges for inspection, not for
//! build execution. Duplicate edges are retained. Source nodes are included even
//! when the target is refused. Edges may name packages absent from the node list;
//! this is not a validated, closed build DAG. A supported plan does not prove
//! that a backend feature is enabled or that `emit` has an assembly route.
//!
//! Unsupported targets retain source/dependency metadata and a rejection reason.
//! Advisory metadata lookups suppress read errors; `native_library_deps` instead
//! returns diagnostics for lock/version and selected-library validation failures.
//! [`crate::emit`], the separate target builders (including `c`), and package MIR
//! consumers own actual artifact assembly. Builders may validate collisions and
//! choose paths independently; these descriptive nodes are not build commands.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use serde::Serialize;

use crate::analyze::AnalyzedProgram;
use crate::discovery::{PackageSpec, sanitize_crate_name};
use crate::lockfile::{LockedPackage, lock_index, read_lock};
use crate::manifest::{FaberManifest, read_manifest};

/// Package name and optional version used to qualify module identities.
///
/// This is a planning/analysis key, not a content hash or globally unique store ID.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct PackageId {
    /// Manifest package name, or a directory-derived fallback when metadata is unavailable.
    /// A parseable manifest is sufficient; discovery's name validation is not rerun.
    pub name: String,
    /// Parsed manifest version, including its parser default; `None` for fallback identities.
    pub version: Option<String>,
}

/// Package-qualified source-module key shared by analysis and artifact planning.
///
/// Analysis derives segments from source paths or frontmatter groups in
/// `modules`, which applies the shared module-name sanitizer. This type itself
/// does not validate or sanitize supplied segments; they are not filesystem
/// paths or guaranteed identifiers for every target. Unit-local
/// HIR/type/symbol IDs remain in the unit's analysis.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct ModuleId {
    /// Package whose source root gives the segments their meaning.
    pub package: PackageId,
    /// Ordered derived module segments; empty denotes the source-root module.
    pub segments: Vec<String>,
}

impl ModuleId {
    /// Qualify the supplied segments with the current identity of `spec`.
    ///
    /// Reads the manifest through `package_id_from_spec`; unreadable metadata
    /// uses its directory-name fallback. Segments are retained without validation.
    #[must_use]
    pub fn for_spec(spec: &PackageSpec, segments: Vec<String>) -> Self {
        Self {
            package: package_id_from_spec(spec),
            segments,
        }
    }
}

/// Export within a module (function, type, etc.).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub(crate) struct ExportId {
    /// Module that declares the export.
    pub module: ModuleId,
    /// Export spelling within that module, not a backend-mangled symbol.
    pub name: String,
}

/// Binding identity for a native-target declaration.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub(crate) struct BindingId {
    /// Package that owns the native declaration.
    pub package: PackageId,
    /// Declaration key within that package's binding metadata.
    pub key: String,
}

/// Reason for a dependency edge, keeping declared packages distinct from imports.
///
/// These categories describe policy rather than imposing a traversal order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum DependencyKind {
    /// Manifest dependency or a link to a separately generated library package.
    PackageDependency,
    /// An analyzed library import or a generated artifact's source-unit dependency.
    SourceImport,
    /// Native-declaration dependency category, reserved by the model here.
    NativeBinding,
    /// Runtime-crate dependency category; runtime nodes currently need no such edge.
    RuntimeCrate,
}

/// Directed descriptive dependency: `from` requires `to`.
///
/// Endpoints use planner ID strings and may refer to external package identities
/// without corresponding artifact nodes. No endpoint or cycle validation is done.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DependencyEdge {
    /// Dependent artifact or package ID.
    pub from: String,
    /// Required artifact or external package ID.
    pub to: String,
    /// Why the dependency exists; not inferred from endpoint spellings.
    pub kind: DependencyKind,
}

/// Role of an artifact node in the descriptive plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum ArtifactKind {
    /// Original analyzed source file, shared by target-specific planning.
    SourceUnit,
    /// Generated sibling module or package-initialization file.
    GeneratedModule,
    /// Generated entry source or the native object containing the package entry.
    GeneratedEntry,
    /// Separately generated library crate for a native-binding dependency.
    GeneratedLibrary,
    /// Native wrapper artifact category, not currently produced here.
    NativeShim,
    /// Named runtime requirement; its path may be a symbolic crate name.
    RuntimeDependency,
    /// Target-toolchain dependency category, not currently produced here.
    TargetDependency,
    /// Descriptive-only artifact category, not currently produced here.
    PlanOnly,
}

/// One source, generated output, or symbolic dependency in a plan.
///
/// Planner insertion retains the first node for each ID. Distinct IDs are not
/// checked for path collisions; callers must not treat this model as validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ArtifactNode {
    /// Planner-local key used for deduplication and dependency references.
    pub id: String,
    /// Artifact role, which determines how to interpret its path.
    pub kind: ArtifactKind,
    /// Planner target label, or `None` for target-neutral source units.
    pub target: Option<&'static str>,
    /// Proposed output/source path, or a symbolic runtime name; need not exist.
    pub path: PathBuf,
    /// Required IDs, including external packages; empty means no recorded requirements.
    pub depends_on: Vec<String>,
}

/// Target-specific artifact description for diagnostics, tests, and tooling.
///
/// `plan_package` sorts nodes by ID and edges by endpoints and kind. That order
/// is deterministic for fixed input and filesystem metadata, not topological.
/// The serialized representation is an inspection surface, not a stable ABI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ArtifactPlan {
    /// Root identity reread from package metadata, not copied from node-map keys.
    pub package: PackageId,
    /// Canonical requested target spelling, independent of backend availability.
    pub target: &'static str,
    /// Whether this planner describes the target; does not promise an emission route.
    pub supported: bool,
    /// Planner refusal reason; `None` for supported plans, even without an entry.
    pub rejection: Option<String>,
    /// Unique-by-ID artifacts, including source units even on target rejection.
    pub nodes: Vec<ArtifactNode>,
    /// Recorded dependencies, which can reference packages outside `nodes`.
    /// Sorted by endpoints and kind, but not deduplicated or checked for cycles.
    pub edges: Vec<DependencyEdge>,
    /// First generated-entry ID in construction order, or `None` when none was
    /// planned. Uses node `is_entry` flags, not executable HIR or `package.entry`.
    pub entry_artifact: Option<String>,
    /// Dependency name → sanitized Cargo crate name for detected native-binding libraries.
    /// Empty also covers unavailable or invalid advisory manifest/lock metadata.
    pub linked_library_crates: BTreeMap<String, String>,
}

impl ArtifactPlan {
    /// Serialize the current plan as pretty JSON without reading or writing files.
    ///
    /// Preserves vector order; this does not sort a manually constructed plan or
    /// validate its graph. The inspection schema is not a persistence contract.
    ///
    /// # Errors
    /// Returns the serializer's message if JSON serialization fails.
    pub fn to_debug_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|err| err.to_string())
    }

    /// Test for an exact ID with kind `RuntimeDependency`, such as `rust:runtime:tokio`.
    ///
    /// This checks recorded requirements only, not whether the runtime is installed.
    #[must_use]
    pub fn has_runtime_dependency(&self, id: &str) -> bool {
        self.nodes
            .iter()
            .any(|node| node.kind == ArtifactKind::RuntimeDependency && node.id == id)
    }
}

/// Describe artifacts for one target without reanalyzing modules or generating code.
///
/// The caller supplies coherent analyzed units, module segments, and entry flags.
/// Manifest/lock metadata is reread on a best-effort basis; changes to those files
/// can change the plan even if `package` is unchanged. Returned nodes and edges
/// are sorted, and unsupported targets return `supported = false` with a reason
/// rather than an error. Admission is independent of assembly routes, but may depend
/// on features required to compute a target's artifact layout.
///
/// Uses every node, not only the closure of `package.roots`. Source identity
/// strings are derived from node segments and the freshly read package name;
/// node-map keys and diagnostics are not validated. Entry paths follow node
/// `is_entry` flags. Empty graphs may still be supported and carry runtime nodes.
/// The caller must perform compilation admission separately: even error-bearing
/// graphs can be described by this infallible inspection API.
#[must_use]
pub fn plan_package(package: &AnalyzedProgram, target: Target) -> ArtifactPlan {
    let package_id = package_id_from_spec(&package.spec);
    let target_label = target_name(target);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut seen_ids = BTreeSet::new();

    push_source_units(package, &package_id, &mut nodes, &mut edges, &mut seen_ids);
    push_package_dependency_edges(package, &package_id, &mut edges);

    let linked = linked_library_crate_map(&package.spec.package_root);
    let (supported, rejection, entry_artifact) = match target {
        Target::HirRust => {
            plan_rust_artifacts(
                package,
                &package_id,
                &linked,
                &mut nodes,
                &mut edges,
                &mut seen_ids,
            );
            (true, None, generated_entry_id(&nodes))
        }
        Target::HirGo => {
            plan_go_artifacts(package, &package_id, &mut nodes, &mut edges, &mut seen_ids);
            (true, None, generated_entry_id(&nodes))
        }
        Target::HirTypeScript => {
            plan_ts_artifacts(package, &package_id, &mut nodes, &mut edges, &mut seen_ids);
            (true, None, generated_entry_id(&nodes))
        }
        Target::HirSwift => {
            plan_swift_artifacts(package, &package_id, &mut nodes, &mut edges, &mut seen_ids);
            (true, None, generated_entry_id(&nodes))
        }
        Target::HirC => {
            plan_c_artifacts(package, &package_id, &mut nodes, &mut edges, &mut seen_ids);
            (true, None, generated_entry_id(&nodes))
        }
        #[cfg(feature = "hir-python")]
        Target::HirPython => {
            plan_python_artifacts(package, &package_id, &mut nodes, &mut edges, &mut seen_ids);
            (true, None, generated_entry_id(&nodes))
        }
        #[cfg(not(feature = "hir-python"))]
        Target::HirPython => (
            false,
            Some("package artifact planning requires the `hir-python` feature".to_owned()),
            None,
        ),
        Target::HirHaskell => {
            // A path layout alone cannot make sibling imports link. Reject
            // here because this target's import-identity support is missing.
            (
                false,
                Some("the haskell target has no package assembly: haskell codegen rejects imports by name (haskell_target_import_identity_missing), so sibling units cannot link".to_owned()),
                None,
            )
        }
        Target::HirFaber => (
            false,
            Some("package artifact planning does not emit Faber re-source packages yet".to_owned()),
            None,
        ),
        Target::MirWasm => {
            plan_wasm_artifacts(package, &package_id, &mut nodes, &mut edges, &mut seen_ids);
            (true, None, generated_entry_id(&nodes))
        }
        Target::MirClif => {
            plan_clif_artifacts(package, &package_id, &mut nodes, &mut edges, &mut seen_ids);
            (true, None, generated_entry_id(&nodes))
        }
        other => (
            false,
            Some(format!(
                "package artifact planning does not support target `{}`",
                target_name(other)
            )),
            None,
        ),
    };

    nodes.sort_by(|a, b| a.id.cmp(&b.id));
    edges.sort_by(|a, b| (&a.from, &a.to, a.kind as u8).cmp(&(&b.from, &b.to, b.kind as u8)));

    ArtifactPlan {
        package: package_id,
        target: target_label,
        supported,
        rejection,
        nodes,
        edges,
        entry_artifact,
        linked_library_crates: linked,
    }
}

/// Export names that remain in target symbol tables after composition.
///
/// Returns sorted, deduplicated spellings across modules, not qualified symbols.
/// On successful metadata collection, composition-only device spellings (all
/// fragments and private entries) are removed across all modules. Public entry
/// kernels and ordinary exports remain unless they share an omitted spelling.
/// Empty means no exports survived. Metadata failure keeps all exports rather
/// than reporting its diagnostic; use `nucleum::metadata_for_program` when that
/// failure must reject compilation. No source files are read or graph data changed.
#[cfg(feature = "hir-fhir")]
#[must_use]
pub fn target_symbol_exports(package: &AnalyzedProgram) -> Vec<String> {
    crate::nucleum::target_symbol_exports(package)
}

/// Convert planner rejection into a package diagnostic naming the target.
///
/// A successful result proves only planner support, not backend availability or
/// existence of an assembly route. No artifact files are written. Refusal carries
/// `PKG001`, `package_target_unsupported`, the target spelling, and package root;
/// it does not forward or apply policy to the graph's existing diagnostics.
pub(crate) fn plan_or_reject(
    package: &AnalyzedProgram,
    target: Target,
) -> Result<ArtifactPlan, Diagnostic> {
    let plan = plan_package(package, target);
    if !plan.supported {
        return Err(crate::package_diagnostic_error(
            plan.rejection
                .clone()
                .unwrap_or_else(|| "package target is unsupported".to_owned()),
        )
        .with_file(package.spec.package_root.display().to_string())
        .with_arg("issue", "package_target_unsupported")
        .with_arg("target", plan.target));
    }
    Ok(plan)
}

/// Read advisory dependency-name → generated Cargo-name mappings for Rust native libraries.
///
/// Only declared dependencies with lock records and readable library manifests
/// containing Rust binding metadata are included. Missing/invalid root manifests,
/// locks, or lock indexes yield an empty map; missing dependency metadata skips
/// that dependency. No versions or backend capabilities are certified here. Use
/// `native_library_deps` when lock/version failures must become diagnostics.
///
/// The key is the root manifest's dependency spelling, not the dependency's
/// `[library].provider` value. Values use `sanitize_crate_name`, not the lock's
/// recorded crate name. Different dependency names can sanitize alike; this
/// lookup neither diagnoses name collisions nor creates generated crates.
#[must_use]
pub fn linked_library_crate_map(app_root: &Path) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let Some(lock) = read_lock(app_root).ok().flatten() else {
        return map;
    };
    let Ok(lock_index) = lock_index(&app_root.join(crate::lockfile::LOCK_FILE), &lock) else {
        return map;
    };
    let Some(manifest) = package_manifest(app_root) else {
        return map;
    };
    for name in manifest.dependencies.keys() {
        let Some(locked) = lock_index.get(name) else {
            continue;
        };
        if library_needs_native_crate(app_root, locked) {
            map.insert(name.clone(), sanitize_crate_name(name));
        }
    }
    map
}

/// Select declared native-binding libraries for separate generated Rust crates.
///
/// Reads the application manifest, lockfile, and selected library manifests.
/// Tuples contain the dependency name, a cloned lock record with package and
/// interface roots resolved against `package_root`, and its library manifest.
/// Supply an absolute root to obtain absolute paths independent of process CWD.
/// Results follow manifest dependency-key order; no manifest or no dependencies
/// yields an empty vector. Missing/unreadable library metadata is skipped by the
/// initial native-binding predicate, rather than returned as a selection error.
/// The binding declaration only needs to be present (`Some`); this function
/// neither opens its file nor validates the binding schema or locked artifacts.
///
/// # Errors
/// Reports application manifest/lock errors, missing locks or dependency records,
/// version mismatches, and selected libraries that cannot be read or do not
/// declare library kind and Rust support. Per-dependency failures accumulate;
/// any failure discards the successful subset. No crates or files are emitted.
pub fn native_library_deps(
    package_root: &Path,
) -> Result<Vec<(String, LockedPackage, FaberManifest)>, Vec<Diagnostic>> {
    let manifest_path = package_root.join(crate::MANIFEST_FILE);
    if !manifest_path.is_file() {
        return Ok(Vec::new());
    }
    let manifest = match read_manifest(&manifest_path) {
        Ok(manifest) => manifest,
        Err(diag) => return Err(vec![*diag]),
    };
    if manifest.dependencies.is_empty() {
        return Ok(Vec::new());
    }
    let lock = match read_lock(package_root) {
        Ok(Some(lock)) => lock,
        Ok(None) => {
            return Err(vec![
                crate::package_diagnostic_error(format!(
                    "faber.toml declares dependencies but {} is missing",
                    package_root.join(crate::lockfile::LOCK_FILE).display()
                ))
                .with_arg("issue", "missing_faber_lock"),
            ]);
        }
        Err(diag) => return Err(vec![*diag]),
    };
    let lock_index = lock_index(&package_root.join(crate::lockfile::LOCK_FILE), &lock)?;
    let mut out = Vec::new();
    let mut diagnostics = Vec::new();
    for (name, version) in &manifest.dependencies {
        let Some(locked) = lock_index.get(name) else {
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "dependency `{name}` is missing from {}",
                    crate::lockfile::LOCK_FILE
                ))
                .with_arg("issue", "dependency_missing_from_lock")
                .with_arg("package", name.clone()),
            );
            continue;
        };
        if &locked.version != version {
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "dependency `{name}` version mismatch: faber.toml has `{version}`, lock has `{}`",
                    locked.version
                ))
                .with_arg("issue", "dependency_version_mismatch")
                .with_arg("package", name.clone()),
            );
            continue;
        }
        if !library_needs_native_crate(package_root, locked) {
            continue;
        }
        let lib_root = locked.package_root_path(package_root);
        let lib_manifest_path = lib_root.join(crate::MANIFEST_FILE);
        match read_manifest(&lib_manifest_path) {
            Ok(lib_manifest) => {
                if lib_manifest.build.kind != "lib" {
                    diagnostics.push(
                        crate::package_diagnostic_error(format!(
                            "dependency `{name}` package_root is not a library package"
                        ))
                        .with_file(lib_manifest_path.display().to_string())
                        .with_arg("issue", "dependency_not_library")
                        .with_arg("package", name.clone()),
                    );
                    continue;
                }
                if !lib_manifest.build.targets.iter().any(|t| t == "rust") {
                    diagnostics.push(
                        crate::package_diagnostic_error(format!(
                            "dependency `{name}` does not support target `rust`"
                        ))
                        .with_file(lib_manifest_path.display().to_string())
                        .with_arg("issue", "dependency_target_unsupported")
                        .with_arg("package", name.clone())
                        .with_arg("target", "rust"),
                    );
                    continue;
                }
                // Resolve against the application root once so downstream consumers do
                // not accidentally join relative lock paths onto the library root.
                // These become absolute only when `package_root` is absolute.
                let mut locked = locked.clone();
                locked.package_root = lib_root.display().to_string();
                locked.interface_root = locked
                    .interface_root_path_for(package_root)
                    .display()
                    .to_string();
                out.push((name.clone(), locked, lib_manifest));
            }
            Err(diag) => diagnostics.push(*diag),
        }
    }
    if diagnostics.is_empty() {
        Ok(out)
    } else {
        Err(diagnostics)
    }
}

/// Advisory predicate: a readable library manifest must contain Rust bindings.
/// Missing directories and unreadable manifests are treated as non-native.
/// Presence of the binding-path field is enough; its contents and target list
/// are checked elsewhere, not by this advisory classification.
fn library_needs_native_crate(app_package_root: &Path, locked: &LockedPackage) -> bool {
    let root = locked.package_root_path(app_package_root);
    if !root.is_dir() {
        return false;
    }
    let Ok(manifest) = read_manifest(&root.join(crate::MANIFEST_FILE)) else {
        return false;
    };
    if manifest.build.kind != "lib" {
        return false;
    }
    manifest
        .target
        .get("rust")
        .and_then(|t| t.bindings.as_ref())
        .is_some()
}

/// Read the package identity at `spec.package_root`, even for manifestless specs.
///
/// A readable manifest supplies its name/version. Any read or parse failure uses
/// the UTF-8 root directory name (or `"package"`) with no version. This is a live
/// filesystem lookup, not a cached or validated identity from discovery.
/// `manifest_backed` is not consulted: a newly created manifest can replace a
/// legacy spec's fallback identity. No source, lock, or dependency files are read.
#[must_use]
pub fn package_id_from_spec(spec: &PackageSpec) -> PackageId {
    let manifest = read_manifest(&spec.package_root.join(crate::MANIFEST_FILE)).ok();
    let name = manifest.as_ref().map_or_else(
        || {
            spec.package_root
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("package")
                .to_owned()
        },
        |manifest| manifest.package.name.clone(),
    );
    let version = manifest.map(|manifest| manifest.package.version);
    PackageId { name, version }
}

/// Best-effort manifest lookup for descriptive planning, suppressing diagnostics.
fn package_manifest(package_root: &Path) -> Option<FaberManifest> {
    read_manifest(&package_root.join(crate::MANIFEST_FILE)).ok()
}

/// Render an inspection key without version or target-specific name sanitization.
/// The structured `ModuleId` remains the analysis key; this string is not its codec.
fn module_key(module: &ModuleId) -> String {
    if module.segments.is_empty() {
        module.package.name.clone()
    } else {
        format!("{}/{}", module.package.name, module.segments.join("/"))
    }
}

/// Canonical public target spelling used in plan headers and rejection diagnostics.
pub(crate) fn target_name(target: Target) -> &'static str {
    target.as_str()
}

/// First generated-entry artifact id produced by a planning pass, if any.
fn generated_entry_id(nodes: &[ArtifactNode]) -> Option<String> {
    nodes
        .iter()
        .find(|node| node.kind == ArtifactKind::GeneratedEntry)
        .map(|node| node.id.clone())
}

/// Retain the first node for an ID; planners share `seen` across all artifact kinds.
fn push_unique_node(
    nodes: &mut Vec<ArtifactNode>,
    seen: &mut BTreeSet<String>,
    node: ArtifactNode,
) {
    if seen.insert(node.id.clone()) {
        nodes.push(node);
    }
}

/// Add neutral source nodes and recorded library-import package edges.
/// Local source traversal remains in the analyzed import graph, not these edges.
fn push_source_units(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    for unit in package.nodes.values() {
        let module = ModuleId {
            package: package_id.clone(),
            segments: unit.module_segments.clone(),
        };
        let id = format!("source:{}", module_key(&module));
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: id.clone(),
                kind: ArtifactKind::SourceUnit,
                target: None,
                path: unit.path.clone(),
                depends_on: Vec::new(),
            },
        );

        for import in &unit.expanded_library_imports {
            edges.push(DependencyEdge {
                from: id.clone(),
                to: format!("package:{}", import.module.package),
                kind: DependencyKind::SourceImport,
            });
        }
    }
}

/// Record declared dependencies separately from imports, even when unused in HIR.
/// An unreadable manifest leaves these advisory edges absent.
fn push_package_dependency_edges(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    edges: &mut Vec<DependencyEdge>,
) {
    let Some(manifest) = package_manifest(&package.spec.package_root) else {
        return;
    };
    for dep_name in manifest.dependencies.keys() {
        edges.push(DependencyEdge {
            from: format!("package:{}", package_id.name),
            to: format!("package:{dep_name}"),
            kind: DependencyKind::PackageDependency,
        });
    }
}

/// Describe nested Rust source paths, runtime requirements, and separate libraries.
/// Async runtime selection reads HIR facts, so it does not depend on emitted spelling.
fn plan_rust_artifacts(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    linked: &BTreeMap<String, String>,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    let gen_root = package
        .spec
        .package_root
        .join("target")
        .join("faber")
        .join("src");
    for unit in package.nodes.values() {
        let module = ModuleId {
            package: package_id.clone(),
            segments: unit.module_segments.clone(),
        };
        let source_id = format!("source:{}", module_key(&module));
        let gen_id = if unit.is_entry {
            format!("rust:entry:{}", package_id.name)
        } else {
            format!("rust:module:{}", module_key(&module))
        };
        let rel = if unit.is_entry {
            PathBuf::from("main.rs")
        } else if unit.module_segments.is_empty() {
            PathBuf::from("lib_unit.rs")
        } else {
            PathBuf::from(format!("{}.rs", unit.module_segments.join("/")))
        };
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: gen_id.clone(),
                kind: if unit.is_entry {
                    ArtifactKind::GeneratedEntry
                } else {
                    ArtifactKind::GeneratedModule
                },
                target: Some("rust"),
                path: gen_root.join(rel),
                depends_on: vec![source_id.clone()],
            },
        );
        edges.push(DependencyEdge {
            from: gen_id,
            to: source_id,
            kind: DependencyKind::SourceImport,
        });
    }

    push_rust_runtime_node(nodes, seen);

    // Tokio is selected from HIR async facts, not from generated `tokio::` or
    // `block_on` spellings that can change without changing runtime requirements.
    // This scan covers the entry and top-level function flags, not method bodies.
    let needs_tokio = package.nodes.values().any(|unit| {
        unit.analysis.hir.entry_is_async
            || unit.analysis.hir.items.iter().any(|item| {
                matches!(
                    &item.kind,
                    radix_module::hir::HirItemKind::Function(function) if function.is_async
                )
            })
    });
    if needs_tokio {
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: "rust:runtime:tokio".to_owned(),
                kind: ArtifactKind::RuntimeDependency,
                target: Some("rust"),
                path: PathBuf::from("tokio"),
                depends_on: Vec::new(),
            },
        );
    }

    for (provider, crate_name) in linked {
        let crate_path = package
            .spec
            .package_root
            .join("target")
            .join("faber")
            .join("deps")
            .join(crate_name);
        let lib_id = format!("rust:library:{provider}");
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: lib_id.clone(),
                kind: ArtifactKind::GeneratedLibrary,
                target: Some("rust"),
                path: crate_path,
                depends_on: vec![format!("package:{provider}")],
            },
        );
        edges.push(DependencyEdge {
            from: format!("rust:entry:{}", package_id.name),
            to: lib_id,
            kind: DependencyKind::PackageDependency,
        });
    }
}

/// Every Rust plan records the base runtime requirement, including empty graphs.
fn push_rust_runtime_node(nodes: &mut Vec<ArtifactNode>, seen: &mut BTreeSet<String>) {
    push_unique_node(
        nodes,
        seen,
        ArtifactNode {
            id: "rust:runtime:faber".to_owned(),
            kind: ArtifactKind::RuntimeDependency,
            target: Some("rust"),
            path: PathBuf::from("faber"),
            depends_on: Vec::new(),
        },
    );
}

/// Describe Go units in one output directory, flattening sibling segments with `_`.
/// IDs keep the unflattened identity; filename collision detection is not done here.
fn plan_go_artifacts(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    let gen_root = package
        .spec
        .package_root
        .join("target")
        .join("faber")
        .join("go");
    for unit in package.nodes.values() {
        let module = ModuleId {
            package: package_id.clone(),
            segments: unit.module_segments.clone(),
        };
        let source_id = format!("source:{}", module_key(&module));
        let gen_id = if unit.is_entry {
            format!("go:entry:{}", package_id.name)
        } else {
            format!("go:module:{}", module_key(&module))
        };
        let file = if unit.is_entry {
            PathBuf::from("main.go")
        } else if unit.module_segments.is_empty() {
            PathBuf::from("lib.go")
        } else {
            PathBuf::from(format!("{}.go", unit.module_segments.join("_")))
        };
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: gen_id.clone(),
                kind: if unit.is_entry {
                    ArtifactKind::GeneratedEntry
                } else {
                    ArtifactKind::GeneratedModule
                },
                target: Some("go"),
                path: gen_root.join(file),
                depends_on: vec![source_id.clone()],
            },
        );
        edges.push(DependencyEdge {
            from: gen_id,
            to: source_id,
            kind: DependencyKind::SourceImport,
        });
    }
}

/// Describe TypeScript unit paths with nested directories and a fixed entry name.
/// These inspection nodes do not require the product's emitter to return separate files.
fn plan_ts_artifacts(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    let gen_root = package
        .spec
        .package_root
        .join("target")
        .join("faber")
        .join("ts");
    for unit in package.nodes.values() {
        let module = ModuleId {
            package: package_id.clone(),
            segments: unit.module_segments.clone(),
        };
        let source_id = format!("source:{}", module_key(&module));
        let gen_id = if unit.is_entry {
            format!("ts:entry:{}", package_id.name)
        } else {
            format!("ts:module:{}", module_key(&module))
        };
        let file = if unit.is_entry {
            PathBuf::from("main.ts")
        } else if unit.module_segments.is_empty() {
            PathBuf::from("index.ts")
        } else {
            PathBuf::from(format!("{}.ts", unit.module_segments.join("/")))
        };
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: gen_id.clone(),
                kind: if unit.is_entry {
                    ArtifactKind::GeneratedEntry
                } else {
                    ArtifactKind::GeneratedModule
                },
                target: Some("ts"),
                path: gen_root.join(file),
                depends_on: vec![source_id.clone()],
            },
        );
        edges.push(DependencyEdge {
            from: gen_id,
            to: source_id,
            kind: DependencyKind::SourceImport,
        });
    }
}

/// Describe Swift units in one output directory, flattening sibling segments with `_`.
/// IDs keep the unflattened identity; filename collision detection is not done here.
fn plan_swift_artifacts(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    let gen_root = package
        .spec
        .package_root
        .join("target")
        .join("faber")
        .join("swift");
    for unit in package.nodes.values() {
        let module = ModuleId {
            package: package_id.clone(),
            segments: unit.module_segments.clone(),
        };
        let source_id = format!("source:{}", module_key(&module));
        let gen_id = if unit.is_entry {
            format!("swift:entry:{}", package_id.name)
        } else {
            format!("swift:module:{}", module_key(&module))
        };
        let file = if unit.is_entry {
            PathBuf::from("main.swift")
        } else if unit.module_segments.is_empty() {
            PathBuf::from("lib.swift")
        } else {
            PathBuf::from(format!("{}.swift", unit.module_segments.join("_")))
        };
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: gen_id.clone(),
                kind: if unit.is_entry {
                    ArtifactKind::GeneratedEntry
                } else {
                    ArtifactKind::GeneratedModule
                },
                target: Some("swift"),
                path: gen_root.join(file),
                depends_on: vec![source_id.clone()],
            },
        );
        edges.push(DependencyEdge {
            from: gen_id,
            to: source_id,
            kind: DependencyKind::SourceImport,
        });
    }
}

/// Describe one C translation unit per module under `target/faber/c`.
/// The separate `c` builder owns emission and filename collision checks; nested
/// sibling segments flatten with `_`. With analysis-sanitized segments this
/// matches its basenames, but arbitrary caller-supplied segments are not cleaned
/// here as they are by the builder's module-key helper.
fn plan_c_artifacts(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    let gen_root = package
        .spec
        .package_root
        .join("target")
        .join("faber")
        .join("c");
    for unit in package.nodes.values() {
        let module = ModuleId {
            package: package_id.clone(),
            segments: unit.module_segments.clone(),
        };
        let source_id = format!("source:{}", module_key(&module));
        let gen_id = if unit.is_entry {
            format!("c:entry:{}", package_id.name)
        } else {
            format!("c:module:{}", module_key(&module))
        };
        let file = if unit.is_entry {
            PathBuf::from("main.c")
        } else if unit.module_segments.is_empty() {
            PathBuf::from("lib.c")
        } else {
            PathBuf::from(format!("{}.c", unit.module_segments.join("_")))
        };
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: gen_id.clone(),
                kind: if unit.is_entry {
                    ArtifactKind::GeneratedEntry
                } else {
                    ArtifactKind::GeneratedModule
                },
                target: Some("c"),
                path: gen_root.join(file),
                depends_on: vec![source_id.clone()],
            },
        );
        edges.push(DependencyEdge {
            from: gen_id,
            to: source_id,
            kind: DependencyKind::SourceImport,
        });
    }
}

/// Describe nested Python units and deduplicated parent `__init__.py` artifacts.
/// These paths use source segments directly; the emitter owns identifier sanitization.
#[cfg(feature = "hir-python")]
fn plan_python_artifacts(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    let gen_root = package
        .spec
        .package_root
        .join("target")
        .join("faber")
        .join("python");
    for unit in package.nodes.values() {
        let module = ModuleId {
            package: package_id.clone(),
            segments: unit.module_segments.clone(),
        };
        let source_id = format!("source:{}", module_key(&module));
        let gen_id = if unit.is_entry {
            format!("python:entry:{}", package_id.name)
        } else {
            format!("python:module:{}", module_key(&module))
        };
        let file = if unit.is_entry {
            PathBuf::from("main.py")
        } else {
            PathBuf::from(radix_module::codegen::python::package_module_file(
                &unit.module_segments,
                &unit.path,
            ))
        };
        push_unique_node(
            nodes,
            seen,
            ArtifactNode {
                id: gen_id.clone(),
                kind: if unit.is_entry {
                    ArtifactKind::GeneratedEntry
                } else {
                    ArtifactKind::GeneratedModule
                },
                target: Some("python"),
                path: gen_root.join(&file),
                depends_on: vec![source_id.clone()],
            },
        );
        edges.push(DependencyEdge {
            from: gen_id,
            to: source_id,
            kind: DependencyKind::SourceImport,
        });
        if !unit.is_entry && unit.module_segments.len() > 1 {
            let mut package_dir = gen_root.clone();
            for segment in &unit.module_segments[..unit.module_segments.len() - 1] {
                package_dir.push(segment);
                let init_id = format!("python:init:{}", package_dir.display());
                push_unique_node(
                    nodes,
                    seen,
                    ArtifactNode {
                        id: init_id,
                        kind: ArtifactKind::GeneratedModule,
                        target: Some("python"),
                        path: package_dir.join("__init__.py"),
                        depends_on: Vec::new(),
                    },
                );
            }
        }
    }
}

/// Describe the Haskell layout independently of target admission.
/// This helper is exercised by layout tests; `plan_package` currently rejects
/// Haskell instead of using it because package import identities cannot link.
fn push_haskell_unit(
    package_root: &Path,
    package_id: &PackageId,
    segments: &[String],
    is_entry: bool,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    let module = ModuleId {
        package: package_id.clone(),
        segments: segments.to_vec(),
    };
    let source_id = format!("source:{}", module_key(&module));
    let gen_id = if is_entry {
        format!("haskell:entry:{}", package_id.name)
    } else if segments.is_empty() {
        format!("haskell:module:{}", package_id.name)
    } else {
        format!("haskell:module:{}:{}", package_id.name, segments.join("/"))
    };
    let gen_root = package_root.join("target").join("faber").join("haskell");
    let file = if is_entry {
        PathBuf::from("app/Main.hs")
    } else {
        haskell_module_rel_path(&package_id.name, segments)
    };
    push_unique_node(
        nodes,
        seen,
        ArtifactNode {
            id: gen_id.clone(),
            kind: if is_entry {
                ArtifactKind::GeneratedEntry
            } else {
                ArtifactKind::GeneratedModule
            },
            target: Some("haskell"),
            path: gen_root.join(file),
            depends_on: vec![source_id.clone()],
        },
    );
    edges.push(DependencyEdge {
        from: gen_id,
        to: source_id,
        kind: DependencyKind::SourceImport,
    });
}

/// Keep the entry's `Main` name distinct from nested source modules named `Main`.
/// An empty segment list uses the package name as the final file component.
fn haskell_module_rel_path(package_name: &str, segments: &[String]) -> PathBuf {
    let mut parts = vec![
        "src".to_owned(),
        "Faber".to_owned(),
        "Romanus".to_owned(),
        haskell_pascal_segment(package_name),
    ];
    if segments.is_empty() {
        let file = format!("{}.hs", parts.pop().unwrap_or_else(|| "Module".to_owned()));
        return PathBuf::from_iter(parts).join(file);
    }
    for (index, segment) in segments.iter().enumerate() {
        let piece = haskell_pascal_segment(segment);
        let piece = if piece == "Main" {
            "Main_".to_owned()
        } else {
            piece
        };
        if index + 1 == segments.len() {
            parts.push(format!("{piece}.hs"));
        } else {
            parts.push(piece);
        }
    }
    PathBuf::from_iter(parts)
}

/// Capitalize separator-delimited pieces, using `Module` for separator-only input.
/// This is a path-spelling helper, not full Haskell identifier validation.
fn haskell_pascal_segment(raw: &str) -> String {
    let pieces: Vec<String> = raw
        .split(['-', '_', '.', '/'])
        .filter(|piece| !piece.is_empty())
        .map(|piece| {
            let mut chars = piece.chars();
            match chars.next() {
                Some(first) => {
                    let mut out = String::new();
                    out.extend(first.to_uppercase());
                    out.extend(chars);
                    out
                }
                None => "Module".to_owned(),
            }
        })
        .collect();
    if pieces.is_empty() {
        "Module".to_owned()
    } else {
        pieces.concat()
    }
}

/// Describe one linked binary for the whole package.
/// The merged package MIR emits a single instantiable `.wasm`, so the plan
/// carries one generated node whose path mirrors the builder's
/// `<output_dir>/<product>.wasm` in the package-root conventional location.
fn plan_wasm_artifacts(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    // Wasm packages land as one linked binary under target/faber/wasm, with no
    // generated project: the entry binary is the whole artifact set.
    if !package.nodes.values().any(|unit| unit.is_entry) {
        return;
    }
    let source_ids: BTreeSet<_> = package
        .nodes
        .values()
        .map(|unit| {
            let module = ModuleId {
                package: package_id.clone(),
                segments: unit.module_segments.clone(),
            };
            format!("source:{}", module_key(&module))
        })
        .collect();
    let product = package
        .spec
        .package_root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| package_id.name.clone());
    let binary_id = format!("wasm:entry:{}", package_id.name);
    push_unique_node(
        nodes,
        seen,
        ArtifactNode {
            id: binary_id.clone(),
            kind: ArtifactKind::GeneratedEntry,
            target: Some("wasm"),
            path: package
                .spec
                .package_root
                .join("target")
                .join("faber")
                .join("wasm")
                .join(format!("{product}.wasm")),
            depends_on: source_ids.iter().cloned().collect(),
        },
    );
    for source_id in source_ids {
        edges.push(DependencyEdge {
            from: binary_id.clone(),
            to: source_id,
            kind: DependencyKind::SourceImport,
        });
    }
}

/// Describe one package object if an entry exists; no entry produces no object node.
/// The object represents merged package MIR, though this plan records only the
/// entry source as its direct dependency rather than enumerating the MIR closure.
fn plan_clif_artifacts(
    package: &AnalyzedProgram,
    package_id: &PackageId,
    nodes: &mut Vec<ArtifactNode>,
    edges: &mut Vec<DependencyEdge>,
    seen: &mut BTreeSet<String>,
) {
    // CLIF packages land as one native object under target/faber/clif, with no
    // generated project: the entry object is the whole artifact set.
    let Some(entry) = package.nodes.values().find(|unit| unit.is_entry) else {
        return;
    };
    let module = ModuleId {
        package: package_id.clone(),
        segments: entry.module_segments.clone(),
    };
    let source_id = format!("source:{}", module_key(&module));
    let object_id = format!("clif:entry:{}", package_id.name);
    push_unique_node(
        nodes,
        seen,
        ArtifactNode {
            id: object_id.clone(),
            kind: ArtifactKind::GeneratedEntry,
            target: Some("clif"),
            path: package
                .spec
                .package_root
                .join("target")
                .join("faber")
                .join("clif")
                .join(format!("{}.o", sanitize_crate_name(&package_id.name))),
            depends_on: vec![source_id.clone()],
        },
    );
    edges.push(DependencyEdge {
        from: object_id,
        to: source_id,
        kind: DependencyKind::SourceImport,
    });
}

#[cfg(test)]
#[path = "artifact_plan_test.rs"]
mod tests;
