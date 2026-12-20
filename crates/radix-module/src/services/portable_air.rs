//! Portable schema-1 AIR document emission and `--cache` refresh.
//!
//! Reuses the compiler-owned post-transform AIR graph (primals + stamped
//! companions) and encodes it through `radix-air-nodes` document APIs.

#[path = "standalone_air.rs"]
mod standalone_air;

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use handroll::FxHashMap;
use handroll::FxHashSet;
use radix_types::TypeId;
use radix_types::scaled_contraction::ScaledContraction;

use crate::air::sexp::{
    AirType, SCHEMA_VERSION, decode_document_validated, document_from_program, encode_document,
    project_types_with_names, validate_document,
};
use crate::air::{AirBinding, AirBlock, AirExpr, AirFunction, AirMatchArm, AirProgram, AirUnOp, AirValueId};
use crate::driver::{
    AnalyzedModule, Config, Session, SourceFile, SplitFrontmatter, body_after_air_splice,
    portable_hir_imported_interface_digests, prepare_air_for_analysis, source_load_diagnostic, splice_air_section,
    split_frontmatter,
};
use crate::semantic::Type;
use crate::services::inspect::{format_mir_frontend_diagnostics, format_optional_location, source_file};

/// Counts how many times a fresh, validated `+++ sexp air sha256:<hex>` section
/// was reused without re-running AIR lowering, companion synthesis, or encoding.
static AIR_SECTION_CACHE_HITS: AtomicUsize = AtomicUsize::new(0);

/// Return and reset the number of fresh `+++ sexp air` cache hits observed in this process.
#[must_use]
pub fn take_air_section_cache_hits() -> usize {
    AIR_SECTION_CACHE_HITS.swap(0, Ordering::Relaxed)
}

/// Canonical AIR document text plus retained analysis diagnostics.
#[derive(Debug, Clone)]
pub struct PortableAirOutput {
    /// Full dual document after splice, or a standalone `+++ sexp air` document.
    pub text: String,
    /// Soft diagnostics retained from analysis.
    pub diagnostics: Vec<crate::diagnostics::Diagnostic>,
}

/// Standalone AIR document output paired with cache freshness evidence.
#[derive(Debug, Clone)]
pub struct StandaloneAirEmission {
    /// Full standalone `+++ sexp air` document text.
    pub text: String,
    /// Inner canonical schema-N S-expression payload (validated by `air_validation::validate`).
    pub payload: String,
    /// AIR codec schema version used to encode [`Self::payload`].
    pub schema_version: u32,
    /// Sorted direct imported-interface digests proved by analysis; `None` when an import lies
    /// outside the portable contract and no complete digest list can be proven.
    pub imported_interface_digests: Option<Vec<String>>,
    /// Soft diagnostics retained from analysis.
    pub diagnostics: Vec<crate::diagnostics::Diagnostic>,
    /// True when the module passes strict standalone admission (`check_source` and at least one
    /// concrete function).
    pub strict_module_admitted: bool,
    /// True when the module passes standalone library admission (at least one concrete function).
    pub library_admitted: bool,
}

/// Ordered transform names applied by canonical portable AIR emission.
///
/// Keep in sync with the lowering, companion, type-projection, exact-tagging,
/// and document-validation steps in [`lower_and_encode_air`]; changing, adding,
/// removing, or reordering any entry invalidates stamped `+++ sexp air` caches.
pub const AIR_TRANSFORM_SEQUENCE: &[&str] = &[
    "lower_air_with_origins",
    "validate_primal_air",
    "synthesize_backward_companions",
    "validate_companion_air",
    "dense_type_id_remap",
    "project_air_types",
    "project_exact_values",
    "assemble_validate_sexp_document",
];

/// Semantic and transform inputs bound into `+++ sexp air sha256:<hex>`.
#[allow(clippy::struct_excessive_bools)] // WHY: each boolean is an independent AIR transform/semantic flag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortableAirProfile {
    /// AIR S-expression wire schema version.
    pub schema_version: u64,
    /// Whether AIR operator fusion is disabled (`--no-fuse`).
    pub no_fuse: bool,
    /// Whether kernel determinism constraints are active (`--deterministic`).
    pub deterministic_kernels: bool,
    /// Whether kernel tier overrides are denied (`--safe`).
    pub deny_kernel_tiers: bool,
    /// Ordered transform names applied to produce the canonical AIR graph.
    pub transform_sequence: &'static [&'static str],
}

impl Default for PortableAirProfile {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            no_fuse: false,
            deterministic_kernels: false,
            deny_kernel_tiers: false,
            transform_sequence: AIR_TRANSFORM_SEQUENCE,
        }
    }
}

impl PortableAirProfile {
    /// Construct a profile from the effective compiler driver [`Config`].
    #[must_use]
    pub fn for_config(config: &Config) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            no_fuse: config.no_fuse,
            deterministic_kernels: config.deterministic_kernels,
            deny_kernel_tiers: config.deny_kernel_tiers,
            transform_sequence: AIR_TRANSFORM_SEQUENCE,
        }
    }
}

/// Ordered transform names applied by standalone AIR projection.
///
/// Strict standalone modules include `standalone_source_boundary_check`; library standalone
/// projections omit the whole-module boundary check while keeping AIR-lane lowering and record
/// projection identical.
#[must_use]
pub const fn standalone_air_transform_sequence(library: bool) -> &'static [&'static str] {
    if library {
        &[
            "lower_air_with_origins",
            "validate_primal_air",
            "synthesize_backward_companions",
            "validate_companion_air",
            "standalone_record_to_tuple_projection",
            "dense_type_id_remap",
            "project_air_types",
            "assemble_validate_sexp_document",
        ]
    } else {
        &[
            "standalone_source_boundary_check",
            "lower_air_with_origins",
            "validate_primal_air",
            "synthesize_backward_companions",
            "validate_companion_air",
            "standalone_record_to_tuple_projection",
            "dense_type_id_remap",
            "project_air_types",
            "assemble_validate_sexp_document",
        ]
    }
}

/// Encoded AIR payload plus the freshness facts retained from analysis.
struct EncodedAirPayload {
    /// Canonical schema-1 document text.
    payload: String,
    /// Digests of every direct imported interface resolved in the analysis
    /// contract; `None` when an import lies outside the portable contract and
    /// no complete digest list can be proven.
    imported_interface_digests: Option<Vec<String>>,
    /// Soft diagnostics retained from analysis.
    diagnostics: Vec<crate::diagnostics::Diagnostic>,
    /// Whether the encoded document contains at least one concrete function.
    has_concrete_function: bool,
}

/// Freshness stamp for `+++ sexp air sha256:<hex>` under default transform flags.
#[must_use]
pub fn portable_air_freshness_stamp(body: &str, imported_interface_digests: &[String]) -> String {
    portable_air_freshness_stamp_for_profile(&PortableAirProfile::default(), body, imported_interface_digests)
}

/// Freshness stamp for `+++ sexp air sha256:<hex>` under an explicit [`PortableAirProfile`].
///
/// Covers the AIR wire schema version, transform/semantic flags (`no_fuse`,
/// `deterministic_kernels`, `deny_kernel_tiers`), ordered transform sequence,
/// authored body bytes, and sorted direct imported-interface digests. Domain-separated
/// from HIR and LIR stamps; every variable-length input is length-prefixed so distinct
/// sequences cannot collide by concatenation.
#[must_use]
pub fn portable_air_freshness_stamp_for_profile(
    profile: &PortableAirProfile,
    body: &str,
    imported_interface_digests: &[String],
) -> String {
    let mut digests = imported_interface_digests.to_vec();
    digests.sort_unstable();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"air.profile.v1\0");
    bytes.extend_from_slice(&profile.schema_version.to_be_bytes());
    bytes.push(u8::from(profile.no_fuse));
    bytes.push(u8::from(profile.deterministic_kernels));
    bytes.push(u8::from(profile.deny_kernel_tiers));
    bytes.extend_from_slice(&(profile.transform_sequence.len() as u64).to_be_bytes());
    for step in profile.transform_sequence {
        bytes.extend_from_slice(&(step.len() as u64).to_be_bytes());
        bytes.extend_from_slice(step.as_bytes());
    }
    bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
    bytes.extend_from_slice(body.as_bytes());
    bytes.extend_from_slice(&(digests.len() as u64).to_be_bytes());
    for digest in digests {
        bytes.extend_from_slice(&(digest.len() as u64).to_be_bytes());
        bytes.extend_from_slice(digest.as_bytes());
    }
    handroll::sha256_hex(&bytes)
}

/// Analyze source and emit a standalone `+++ sexp air` document.
///
/// # Errors
///
/// Returns human-readable lines for preparation, lowering, companion, type
/// projection, validation, or encode failures.
pub fn emit_portable_air_document(
    name: &str,
    raw_source: &str,
    config: Config,
) -> Result<PortableAirOutput, Vec<String>> {
    emit_document(name, raw_source, config, false, false)
}

/// Analyze source and emit a canonical schema-1 AIR document, retaining freshness
/// and standalone-admission evidence for profile-keyed caching.
///
/// # Errors
///
/// Returns human-readable lines for preparation, lowering, companion, type
/// projection, validation, or encode failures.
pub fn emit_portable_air_document_with_evidence(
    name: &str,
    raw_source: &str,
    config: Config,
) -> Result<StandaloneAirEmission, Vec<String>> {
    emit_document_with_evidence(name, raw_source, config, false, false)
}

/// Emit a closed AIR module for plugins requiring all functions and no host entry.
/// Structural records use tuples in ascending UTF-8 field-name order.
///
/// # Errors
/// Rejects host code, empty programs and values without a schema-1 representation.
pub fn emit_standalone_air_document(
    name: &str,
    raw_source: &str,
    config: Config,
) -> Result<PortableAirOutput, Vec<String>> {
    emit_document(name, raw_source, config, true, false)
}

/// Emit only AIR-lane functions as a standalone library.
///
/// # Errors
/// Returns diagnostics if analysis or AIR projection fails, or no concrete AIR function exists.
pub fn emit_standalone_air_library_document(
    name: &str,
    raw_source: &str,
    config: Config,
) -> Result<PortableAirOutput, Vec<String>> {
    emit_document(name, raw_source, config, true, true)
}

/// Emit a closed AIR module for plugins requiring all functions and no host entry,
/// retaining freshness evidence for profile-keyed caching.
///
/// # Errors
/// Rejects host code, empty programs and values without a schema-1 representation.
pub fn emit_standalone_air_document_with_evidence(
    name: &str,
    raw_source: &str,
    config: Config,
) -> Result<StandaloneAirEmission, Vec<String>> {
    emit_document_with_evidence(name, raw_source, config, true, false)
}

/// Emit only AIR-lane functions as a standalone library, retaining freshness evidence
/// for profile-keyed caching.
///
/// # Errors
/// Returns diagnostics if analysis or AIR projection fails, or no concrete AIR function exists.
pub fn emit_standalone_air_library_document_with_evidence(
    name: &str,
    raw_source: &str,
    config: Config,
) -> Result<StandaloneAirEmission, Vec<String>> {
    emit_document_with_evidence(name, raw_source, config, true, true)
}

fn emit_document(
    name: &str,
    raw_source: &str,
    config: Config,
    standalone: bool,
    library: bool,
) -> Result<PortableAirOutput, Vec<String>> {
    let emitted = emit_document_with_evidence(name, raw_source, config, standalone, library)?;
    Ok(PortableAirOutput { text: emitted.text, diagnostics: emitted.diagnostics })
}

fn format_standalone_air(payload: &str) -> String {
    let mut text = String::with_capacity(payload.len() + 16);
    text.push_str("+++ sexp air\n");
    text.push_str(payload);
    if !payload.ends_with('\n') {
        text.push('\n');
    }
    text
}

fn try_reuse_fresh_air_section<'a>(
    split: &'a SplitFrontmatter<'a>,
    profile: &PortableAirProfile,
    imported_interface_digests: Option<&[String]>,
) -> Option<(&'a str, bool)> {
    let section = split.air_section()?;
    let stamp = section.digest?;
    let digests = imported_interface_digests?;
    if stamp != portable_air_freshness_stamp_for_profile(profile, split.body, digests) {
        return None;
    }
    let mut interner = radix_lexer::Interner::new();
    let doc = decode_document_validated(section.content, &mut interner).ok()?;
    AIR_SECTION_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
    Some((section.content, !doc.program.functions.is_empty()))
}

fn emit_document_with_evidence(
    name: &str,
    raw_source: &str,
    config: Config,
    standalone: bool,
    library: bool,
) -> Result<StandaloneAirEmission, Vec<String>> {
    let analyzed = analyze_for_portable_air(name, raw_source, config, standalone, library)?;
    let strict_source_admitted = analyzed.strict_source_admitted;
    if !standalone
        && let Ok(split) = split_frontmatter(raw_source)
        && split.has_program
        && let Some((cached_payload, has_concrete_function)) =
            try_reuse_fresh_air_section(&split, &analyzed.profile, analyzed.imported_interface_digests.as_deref())
    {
        let mut payload = cached_payload.to_owned();
        if !payload.ends_with('\n') {
            payload.push('\n');
        }
        let text = format_standalone_air(&payload);
        let imported_interface_digests = analyzed.imported_interface_digests.map(|mut digests| {
            digests.sort_unstable();
            digests
        });
        return Ok(StandaloneAirEmission {
            text,
            payload,
            schema_version: crate::services::air_validation::SCHEMA,
            imported_interface_digests,
            diagnostics: analyzed.analysis.diagnostics,
            strict_module_admitted: strict_source_admitted && has_concrete_function,
            library_admitted: has_concrete_function,
        });
    }
    let encoded = lower_and_encode_air(analyzed, standalone)?;
    let mut payload = encoded.payload;
    if !payload.ends_with('\n') {
        payload.push('\n');
    }
    let text = format_standalone_air(&payload);
    let imported_interface_digests = encoded.imported_interface_digests.map(|mut digests| {
        digests.sort_unstable();
        digests
    });
    Ok(StandaloneAirEmission {
        text,
        payload,
        schema_version: crate::services::air_validation::SCHEMA,
        imported_interface_digests,
        diagnostics: encoded.diagnostics,
        strict_module_admitted: strict_source_admitted && encoded.has_concrete_function,
        library_admitted: encoded.has_concrete_function,
    })
}

/// Splice or append a stamped `+++ sexp air sha256:<hex>` section into `source`.
///
/// A fresh, valid `+++ sexp air sha256:<hex>` section matching the authored body,
/// direct imported-interface digests, and effective AIR transform profile is left
/// byte-identical without re-lowering. An absent, unstamped, stale, or invalid AIR
/// section is dropped and re-emitted with a fresh stamp.
///
/// # Errors
///
/// Returns human-readable lines when the file lacks authored source, analysis
/// fails, encoding fails, an import lies outside the portable contract, or
/// frontmatter splicing fails.
pub fn refresh_portable_air_cache(
    config: &Config,
    path: &Path,
    source: &str,
) -> Result<PortableAirOutput, Vec<String>> {
    let name = path.display().to_string();
    let split = split_frontmatter(source).map_err(|error| {
        let diagnostic =
            source_load_diagnostic(&name, &crate::driver::SourceLoadError::Frontmatter(name.clone(), error));
        vec![diagnostic.message]
    })?;
    if !split.has_program || split.body.trim().is_empty() {
        return Err(vec![format!(
            "error: `{name}` has no authored Faber source to refresh an AIR cache from"
        )]);
    }
    let analyzed = analyze_for_portable_air(&name, source, config.clone(), false, false)?;
    // Refuse when imports lie outside the portable contract: an incomplete digest
    // list cannot prove freshness, so stamping would keep passing after an
    // imported interface or the library home changes.
    let Some(digests) = analyzed.imported_interface_digests.as_deref() else {
        return Err(vec![format!(
            "error: `{name}` cannot compute a portable AIR freshness stamp for imports outside the portable contract"
        )]);
    };
    if try_reuse_fresh_air_section(&split, &analyzed.profile, Some(digests)).is_some() {
        return Ok(PortableAirOutput { text: source.to_owned(), diagnostics: analyzed.analysis.diagnostics });
    }
    let effective_body = body_after_air_splice(source, &split);
    let stamp = portable_air_freshness_stamp_for_profile(&analyzed.profile, &effective_body, digests);
    let encoded = lower_and_encode_air(analyzed, false)?;
    let text = splice_air_section(source, Some(&stamp), &encoded.payload).map_err(|error| {
        let diagnostic =
            source_load_diagnostic(&name, &crate::driver::SourceLoadError::Frontmatter(name.clone(), error));
        vec![diagnostic.message]
    })?;
    Ok(PortableAirOutput { text, diagnostics: encoded.diagnostics })
}

struct AnalyzedForAir {
    source_file: SourceFile,
    analysis: AnalyzedModule,
    profile: PortableAirProfile,
    imported_interface_digests: Option<Vec<String>>,
    strict_source_admitted: bool,
}

fn analyze_for_portable_air(
    name: &str,
    raw_source: &str,
    config: Config,
    standalone: bool,
    library: bool,
) -> Result<AnalyzedForAir, Vec<String>> {
    let source_file = source_file(name.to_owned(), raw_source.to_owned()).map_err(|error| vec![error])?;
    // Inspection keeps authored exact expressions. Standalone emission uses the
    // same materialized numeric types as executable lowering.
    // This session is local to portable emission and does not alter live MIR.
    let mut config = config.with_target(crate::codegen::Target::MirStepper);
    // Canonical AIR always retains authored exact expressions regardless of
    // consumer; downstream emitters (e.g. StableHLO) materialize at their own
    // boundary so `emit --target air` and `emit --target stablehlo` emit
    // byte-identical canonical AIR for fixed source and options.
    config.keep_authored_constants = true;
    let session = Session::new(config);
    let prepared = match crate::program::prepare_program_module_for_name(&source_file.name, raw_source, &session) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return Err(format_mir_frontend_diagnostics(&source_file, vec![*diagnostic]));
        }
    };

    let contract = prepared.contract.clone();
    let profile = PortableAirProfile::for_config(&prepared.session.config);
    let analysis = match crate::driver::analyze_source(
        &prepared.session,
        &source_file.name,
        raw_source,
        crate::driver::AnalyzeRequest { cli_program: None, contract },
    ) {
        Ok(analysis) => analysis,
        Err(diagnostics) => return Err(format_mir_frontend_diagnostics(&source_file, diagnostics)),
    };

    let strict_source_admitted = if standalone && !library {
        standalone_air::check_source(&analysis)
            .map_err(|diagnostics| format_mir_frontend_diagnostics(&source_file, diagnostics))?;
        true
    } else {
        standalone_air::check_source(&analysis).is_ok()
    };
    // Read freshness digests from the analyzed import graph before the AIR
    // transforms below mutate the analysis.
    let imported_interface_digests =
        portable_hir_imported_interface_digests(&analysis.hir, &analysis.interner, &prepared.contract);

    Ok(AnalyzedForAir { source_file, analysis, profile, imported_interface_digests, strict_source_admitted })
}

fn lower_and_encode_air(analyzed: AnalyzedForAir, standalone: bool) -> Result<EncodedAirPayload, Vec<String>> {
    let source_file = analyzed.source_file;
    let mut analysis = analyzed.analysis;
    let prepared_air = prepare_air_for_analysis(&mut analysis).map_err(|error| {
        vec![format!(
            "error: {}: {}",
            format_optional_location(&source_file, error.span),
            error.message
        )]
    })?;

    let mut program = prepared_air.merged_program();
    let companions = prepared_air.companion_links;
    let has_concrete_function = !program.functions.is_empty();
    if standalone && !has_concrete_function {
        return Err(vec!["error: standalone AIR requires a concrete function".to_owned()]);
    }
    let dense_ids = collect_dense_type_ids(&program, &analysis.types);
    remap_program_types(&mut program, &dense_ids)
        .map_err(|error| vec![format!("error: AIR type remap failed: {error}")])?;
    let mut air_types = project_types_with_names(&analysis.types, &dense_ids, &analysis.interner).map_err(|error| {
        let message = format!("AIR type projection failed: {error}");
        if standalone {
            let issue = crate::codegen::not_yet(message, "air_unsupported_type");
            let diagnostic = crate::diagnostics::Diagnostic::codegen_error(&issue.message).with_args(issue.args);
            format_mir_frontend_diagnostics(&source_file, vec![diagnostic])
        } else {
            vec![format!("error: {message}")]
        }
    })?;
    let exact_ty =
        TypeId(u32::try_from(air_types.len()).map_err(|_| vec!["error: AIR type table exceeds u32".to_string()])?);
    air_types.push(AirType::Exact);
    for function in &mut program.functions {
        project_exact_block(&mut function.body, &mut FxHashSet::default(), exact_ty);
    }
    let doc = document_from_program(program, air_types, companions)
        .map_err(|error| vec![format!("error: AIR document assembly failed: {error}")])?;
    validate_document(&doc).map_err(|error| vec![format!("error: AIR document validation failed: {error}")])?;
    let encoded = encode_document(&doc, &analysis.interner)
        .map_err(|error| vec![format!("error: AIR document encode failed: {error}")])?;
    Ok(EncodedAirPayload {
        payload: encoded.to_string_pretty(),
        imported_interface_digests: analyzed.imported_interface_digests,
        diagnostics: analysis.diagnostics,
        has_concrete_function,
    })
}

// Exactness belongs to values, not live TypeIds, which also represent machine floats.
fn project_exact_block(block: &mut AirBlock, visible: &mut FxHashSet<AirValueId>, exact_ty: TypeId) {
    for binding in &mut block.bindings {
        match &mut binding.expr {
            AirExpr::Block(inner) => project_exact_block(inner, &mut visible.clone(), exact_ty),
            AirExpr::If { then_block, else_block, .. } => {
                project_exact_block(then_block, &mut visible.clone(), exact_ty);
                if let Some(other) = else_block {
                    project_exact_block(other, &mut visible.clone(), exact_ty);
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    project_exact_block(&mut arm.body, &mut visible.clone(), exact_ty);
                }
            }
            _ => {}
        }
        let exact = match &binding.expr {
            AirExpr::Literal(literal) => literal.is_exact(),
            AirExpr::Unary { op: AirUnOp::Neg, operand } | AirExpr::Copy(operand) => visible.contains(operand),
            AirExpr::Binary { lhs, rhs, .. } => visible.contains(lhs) && visible.contains(rhs),
            _ => false,
        };
        if exact {
            binding.ty = exact_ty;
            visible.insert(binding.value);
        }
    }
}

fn collect_dense_type_ids(program: &AirProgram, types: &crate::semantic::TypeTable) -> Vec<TypeId> {
    let mut needed = FxHashSet::default();
    for function in &program.functions {
        collect_function_type_ids(function, &mut needed);
    }
    let mut stack: Vec<TypeId> = needed.iter().copied().collect();
    while let Some(id) = stack.pop() {
        match peel_type(types, id) {
            Type::Tensor(element, _)
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Sparse(element, _) => {
                if needed.insert(*element) {
                    stack.push(*element);
                }
            }
            Type::Tuple(members) => {
                for member in members {
                    if needed.insert(*member) {
                        stack.push(*member);
                    }
                }
            }
            Type::Record(fields) => {
                for member in fields.values() {
                    if needed.insert(*member) {
                        stack.push(*member);
                    }
                }
            }
            _ => {}
        }
    }
    let mut ordered = Vec::new();
    let mut placed = FxHashSet::default();
    while placed.len() < needed.len() {
        let mut progress = false;
        let mut candidates: Vec<TypeId> = needed
            .iter()
            .copied()
            .filter(|id| !placed.contains(id))
            .collect();
        candidates.sort_by_key(|id| id.0);
        for id in candidates {
            let ready = match peel_type(types, id) {
                Type::Tensor(element, _)
                | Type::Vector(element, _)
                | Type::Matrix(element, _)
                | Type::Sparse(element, _)
                    if needed.contains(element) =>
                {
                    placed.contains(element)
                }
                Type::Tuple(members) => members
                    .iter()
                    .filter(|member| needed.contains(member))
                    .all(|member| placed.contains(member)),
                Type::Record(fields) => fields
                    .values()
                    .filter(|member| needed.contains(member))
                    .all(|member| placed.contains(member)),
                _ => true,
            };
            if ready {
                ordered.push(id);
                placed.insert(id);
                progress = true;
            }
        }
        if !progress {
            let mut rest: Vec<_> = needed
                .iter()
                .copied()
                .filter(|id| !placed.contains(id))
                .collect();
            rest.sort_by_key(|id| id.0);
            ordered.extend(rest);
            break;
        }
    }
    ordered
}

fn collect_function_type_ids(function: &AirFunction, needed: &mut FxHashSet<TypeId>) {
    needed.insert(function.return_ty);
    for param in &function.params {
        needed.insert(param.ty);
    }
    collect_block_type_ids(&function.body, needed);
}

fn collect_block_type_ids(block: &AirBlock, needed: &mut FxHashSet<TypeId>) {
    for binding in &block.bindings {
        collect_binding_type_ids(binding, needed);
    }
}

fn collect_binding_type_ids(binding: &AirBinding, needed: &mut FxHashSet<TypeId>) {
    needed.insert(binding.ty);
    collect_expr_type_ids(&binding.expr, needed);
}

fn collect_expr_type_ids(expr: &AirExpr, needed: &mut FxHashSet<TypeId>) {
    match expr {
        AirExpr::Block(inner) => collect_block_type_ids(inner, needed),
        AirExpr::If { then_block, else_block, .. } => {
            collect_block_type_ids(then_block, needed);
            if let Some(else_block) = else_block.as_deref() {
                collect_block_type_ids(else_block, needed);
            }
        }
        AirExpr::Match { arms, .. } => {
            for arm in arms {
                collect_arm_type_ids(arm, needed);
            }
        }
        AirExpr::RoutedContraction { contract, .. } => {
            needed.extend(contract.argument_types().chain([contract.result]));
        }
        AirExpr::ScaledContraction { contract, .. } => {
            collect_scaled_type_ids(contract, needed);
        }
        _ => {}
    }
}

fn collect_arm_type_ids(arm: &AirMatchArm, needed: &mut FxHashSet<TypeId>) {
    collect_block_type_ids(&arm.body, needed);
}

fn collect_scaled_type_ids(contract: &ScaledContraction, needed: &mut FxHashSet<TypeId>) {
    needed.insert(contract.peer);
    needed.insert(contract.element);
    needed.insert(contract.operand.weights);
    needed.insert(contract.operand.scales);
    if let Some(biases) = contract.operand.biases {
        needed.insert(biases);
    }
}

fn remap_program_types(program: &mut AirProgram, dense: &[TypeId]) -> Result<(), String> {
    let mut map = FxHashMap::default();
    for (index, &id) in dense.iter().enumerate() {
        let dense_id = u32::try_from(index).map_err(|_| "dense AIR type table exceeds u32 index space".to_string())?;
        map.insert(id, TypeId(dense_id));
    }
    for function in &mut program.functions {
        remap_function_types(function, &map);
    }
    Ok(())
}

fn remap_function_types(function: &mut AirFunction, map: &FxHashMap<TypeId, TypeId>) {
    function.return_ty = rewrite_ty(function.return_ty, map);
    for param in &mut function.params {
        param.ty = rewrite_ty(param.ty, map);
    }
    remap_block_types(&mut function.body, map);
}

fn remap_block_types(block: &mut AirBlock, map: &FxHashMap<TypeId, TypeId>) {
    for binding in &mut block.bindings {
        binding.ty = rewrite_ty(binding.ty, map);
        remap_expr_types(&mut binding.expr, map);
    }
}

fn remap_expr_types(expr: &mut AirExpr, map: &FxHashMap<TypeId, TypeId>) {
    match expr {
        AirExpr::Block(inner) => remap_block_types(inner, map),
        AirExpr::If { then_block, else_block, .. } => {
            remap_block_types(then_block, map);
            if let Some(else_block) = else_block.as_mut() {
                remap_block_types(else_block, map);
            }
        }
        AirExpr::Match { arms, .. } => {
            for arm in arms {
                remap_block_types(&mut arm.body, map);
            }
        }
        AirExpr::RoutedContraction { contract, .. } => {
            for ty in [
                &mut contract.bank,
                &mut contract.ids,
                &mut contract.gates,
                &mut contract.x,
                &mut contract.result,
            ] {
                *ty = rewrite_ty(*ty, map);
            }
        }
        AirExpr::ScaledContraction { contract, .. } => {
            contract.peer = rewrite_ty(contract.peer, map);
            contract.element = rewrite_ty(contract.element, map);
            contract.operand.weights = rewrite_ty(contract.operand.weights, map);
            contract.operand.scales = rewrite_ty(contract.operand.scales, map);
            if let Some(biases) = contract.operand.biases.as_mut() {
                *biases = rewrite_ty(*biases, map);
            }
        }
        _ => {}
    }
}

fn peel_type(types: &crate::semantic::TypeTable, mut id: TypeId) -> &Type {
    loop {
        match types.get(id) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => id = *inner,
            other => return other,
        }
    }
}

fn rewrite_ty(id: TypeId, map: &FxHashMap<TypeId, TypeId>) -> TypeId {
    map.get(&id).copied().unwrap_or(id)
}

#[cfg(test)]
#[path = "portable_air_test.rs"]
mod tests;
