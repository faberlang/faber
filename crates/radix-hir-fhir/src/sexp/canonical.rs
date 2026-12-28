//! Canonical HIR `format 1` S-expression and BFAB v1 codecs.
//!
//! Implements the three-part versioning contract defined in
//! `docs/design/ir-versioning-and-capabilities.md`:
//!
//! 1. **Root envelope:** `(hir (format 1) (requires (<tag> ...)) ... [(meta ...)])`,
//!    distinct from legacy schema-169 `(artifact (header 169 <hash>) ...)`.
//! 2. **No `wire_shape_hash`:** external wire compatibility uses `format` major plus
//!    `program.requires ⊆ emitter.features`, never a reflected Rust struct hash.
//! 3. **Tagged optional & advisory fields:** non-default advisory properties (such as
//!    `(is-arena #true)`) travel inside sorted `(meta ...)` lists, omitted when empty,
//!    with duplicate tags rejected and unrecognized tags skipped under bounded
//!    structural limits.
//! 4. **Retired legacy slots omitted:** canonical library entries omit
//!    `rust_runtime_module`, `rust_runtime_methods`, `rust_runtime_type`, and
//!    `elide_rust_decl`; canonical kernel requirements carry target-neutral
//!    `(facts ...)` only and reject legacy `mir-amd`/`mir-metal` `(reports ...)` nodes.

use std::collections::{BTreeMap, BTreeSet};

use radix_codegen_shared::emitter_operation::{RequiredFeature, valid_feature_tag};
use radix_hir::{
    HirExpression, HirField, HirFunction, HirItem, HirItemKind, HirLocal, HirModule, HirParam,
    HirStatement, HirStatementKind, LibraryBinding, LibraryItem, LibraryRegistry,
    visit::{HirVisitor, walk_expr, walk_field, walk_function, walk_item, walk_local, walk_stmt},
};
use radix_lexer::{Interner, Span};
use radix_sexp::bfab::{
    BfabLimits, SexpSectionSpec, decode_sexp_item_at, decode_sexp_section_by_name,
    encode_sexp_container,
};
use radix_sexp::sexp::Sexp;
use radix_types::{Type, TypeTableSnapshot};

use super::envelope::{
    KernelNeutralFactsWire, cli_program, decode_conversion_policy_verdicts, decode_discipline,
    encode_conversion_policy_verdicts, encode_discipline, hir_id, kernel_eligibility,
    kernel_requirements, local_constant_facts, presentation, providers_with_mode, radix_lanes,
    read_cli_program, read_hir_id, read_kernel_eligibility, read_kernel_requirements,
    read_local_constant_facts, read_presentation, read_providers_with_mode, read_radix_lanes,
    read_resolved_uses, read_resolver_snapshot, read_source_identity, read_text, resolved_uses,
    resolver_snapshot, source_identity, text,
};
use super::hir_function::FunctionWireMode;
use super::hir_module::{decode_hir_module_with_mode, encode_hir_module_with_mode};
use super::{
    ModuleSideTables, authored_wide_int_from_text, children, decode_def_id, decode_deprecations,
    decode_display_tokens, decode_gpu_builtins, decode_provenance, decode_resolved_generic_calls,
    decode_shape_obligations, decode_tensor_edge_policies, decode_type_table, decode_u64,
    encode_def_id, encode_deprecations, encode_display_tokens, encode_gpu_builtins,
    encode_provenance, encode_resolved_generic_calls, encode_shape_obligations,
    encode_tensor_edge_policies, encode_type_table_with_provenance, encode_u64, index_tag, invalid,
    libraries, node, parse_text,
};
use crate::{HirArtifact, HirArtifactError, ProviderCarriageEntryWire, SCHEMA_VERSION};

/// Canonical HIR wire format major version (`(hir (format 1) (requires ...) ...)`).
pub const CANONICAL_FORMAT_VERSION: u32 = 1;

/// Semantic feature tag required whenever a document uses exact arbitrary-precision rationals.
pub const FEATURE_RATIONAL_V1: &str = "rational-v1";

/// Semantic feature tag required whenever a document uses targeted `break at [...]` or
/// `continue at [...]` control flow.
pub const FEATURE_TARGETED_BREAK_V1: &str = "targeted-break-v1";

/// Maximum nesting depth permitted when validating tagged advisory `(meta ...)` entries.
const MAX_META_DEPTH: usize = 64;

/// Maximum total S-expression nodes permitted across one `(meta ...)` extension list.
const MAX_META_NODES: usize = 65_536;

/// Number of required payload sections after `(format <u32>)` and `(requires (...))`.
const CANONICAL_SECTION_COUNT: usize = 29;

/// Parsed header of a Canonical HIR document (`format` major + `(requires (...))`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalHirHeader {
    /// Canonical format major version (`>= 1`).
    pub format: u32,
    /// Validated, strictly ascending, deduplicated required semantic feature tags.
    pub requires: Vec<String>,
}

/// Decoded Canonical HIR `format 1` document and its header metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalHirDocument {
    /// Negotiated canonical format major (`1`).
    pub format: u32,
    /// Validated, strictly ascending, deduplicated `(requires (...))` feature tags.
    pub requires: Vec<String>,
    /// Reconstructed unit snapshot. Retired legacy Rust-runtime slots default empty/false;
    /// `schema_version` and `shape_hash` carry in-memory compatibility defaults only and are
    /// never read from or written to the canonical wire.
    pub artifact: HirArtifact,
    /// Target-neutral kernel requirement facts decoded from `(facts ...)` nodes.
    pub kernel_facts: Vec<KernelNeutralFactsWire>,
}

/// Encode sorted, non-empty advisory `(meta ...)` entries.
///
/// Returns `None` when `entries` is empty so default advisory values are omitted from the wire.
/// Entries are sorted in strictly ascending raw UTF-8/ASCII byte order by tag.
pub(crate) fn encode_meta(entries: &mut Vec<(&'static str, Vec<Sexp>)>) -> Option<Sexp> {
    if entries.is_empty() {
        return None;
    }
    entries.sort_unstable_by(|(a, _), (b, _)| a.as_bytes().cmp(b.as_bytes()));
    let items = entries
        .drain(..)
        .map(|(tag, args)| node(tag, args))
        .collect::<Vec<_>>();
    Some(node("meta", items))
}

/// Validate one `(meta (<tag> ...) ...)` extension list and dispatch each entry.
///
/// Rejects malformed structure, non-symbol tags, duplicate tags within the same scope,
/// and entries exceeding bounded depth or node limits. Unrecognized tags are validated
/// structurally and skipped cleanly per the forward-compatibility rule.
///
/// # Errors
/// Returns [`HirArtifactError::MalformedSnapshot`] for structural, bound, or duplicate-tag
/// violations, or propagates any error returned by `on_tag` for recognized tags.
pub(crate) fn read_meta_tags(
    value: &Sexp,
    mut on_tag: impl FnMut(&str, &[Sexp]) -> Result<(), HirArtifactError>,
) -> Result<(), HirArtifactError> {
    let (tag, entries) = index_tag(value)?;
    if tag != "meta" {
        return Err(invalid("expected meta node"));
    }
    let mut remaining_nodes = MAX_META_NODES;
    let mut seen = BTreeSet::new();
    for entry in entries {
        validate_meta_bounds(entry, MAX_META_DEPTH, &mut remaining_nodes)?;
        let (entry_tag, entry_args) = index_tag(entry)?;
        if !seen.insert(entry_tag) {
            return Err(invalid("duplicate meta tag"));
        }
        on_tag(entry_tag, entry_args)?;
    }
    Ok(())
}

fn validate_meta_bounds(
    value: &Sexp,
    remaining_depth: usize,
    remaining_nodes: &mut usize,
) -> Result<(), HirArtifactError> {
    let Some(next_nodes) = remaining_nodes.checked_sub(1) else {
        return Err(invalid("meta extension exceeds node limit"));
    };
    *remaining_nodes = next_nodes;
    if let Sexp::List(items) = value {
        let Some(next_depth) = remaining_depth.checked_sub(1) else {
            return Err(invalid("meta extension exceeds depth limit"));
        };
        for item in items {
            validate_meta_bounds(item, next_depth, remaining_nodes)?;
        }
    }
    Ok(())
}

/// Compute the minimal, sorted, deduplicated `(requires (...))` feature set for `artifact`.
///
/// Inspects the root unit and every carried provider unit recursively. Plain programs return
/// an empty vector (encoded as `(requires ())`).
pub fn compute_required_features(artifact: &HirArtifact) -> Vec<RequiredFeature> {
    let mut found: BTreeMap<String, Option<Span>> = BTreeMap::new();
    collect_unit_required_features(&artifact.types, Some(&artifact.hir), true, &mut found);
    collect_provider_required_features(&artifact.provider_units, &mut found);
    found
        .into_iter()
        .map(|(tag, span)| {
            let mut req = RequiredFeature::new(tag);
            if let Some(span) = span {
                let file = (!artifact.source_identity.relative_path.is_empty())
                    .then_some(artifact.source_identity.relative_path.as_str());
                req = req.with_location(file, Some(span));
            }
            req
        })
        .collect()
}

/// Compute just the sorted, deduplicated required feature tag strings for `artifact`.
pub fn compute_required_feature_tags(artifact: &HirArtifact) -> Vec<String> {
    compute_required_features(artifact)
        .into_iter()
        .map(|req| req.tag)
        .collect()
}

fn record_feature(found: &mut BTreeMap<String, Option<Span>>, tag: &str, span: Option<Span>) {
    found
        .entry(tag.to_owned())
        .and_modify(|existing| {
            if existing.is_none() && span.is_some() {
                *existing = span;
            }
        })
        .or_insert(span);
}

fn collect_unit_required_features(
    types: &TypeTableSnapshot,
    hir: Option<&HirModule>,
    include_span: bool,
    found: &mut BTreeMap<String, Option<Span>>,
) {
    if types.types().iter().any(|ty| matches!(ty, Type::Rational)) {
        let span = if include_span {
            hir.and_then(|module| first_rational_span(module, types))
        } else {
            None
        };
        record_feature(found, FEATURE_RATIONAL_V1, span);
    }
    if let Some(module) = hir
        && let Some(span) = first_targeted_control_span(module)
    {
        record_feature(
            found,
            FEATURE_TARGETED_BREAK_V1,
            include_span.then_some(span),
        );
    }
}

fn collect_provider_required_features(
    providers: &BTreeMap<String, ProviderCarriageEntryWire>,
    found: &mut BTreeMap<String, Option<Span>>,
) {
    for entry in providers.values() {
        if let ProviderCarriageEntryWire::Unit(unit) = entry {
            collect_unit_required_features(&unit.types, Some(&unit.hir), false, found);
            collect_provider_required_features(&unit.nested, found);
        }
    }
}

fn type_is_rational(types: &TypeTableSnapshot, ty: radix_types::TypeId) -> bool {
    types
        .types()
        .get(ty.0 as usize)
        .is_some_and(|entry| matches!(entry, Type::Rational))
}

struct RationalSpanFinder<'a> {
    types: &'a TypeTableSnapshot,
    first: Option<Span>,
    current_span: Span,
}

impl RationalSpanFinder<'_> {
    fn check(&mut self, ty: radix_types::TypeId, span: Span) {
        if self.first.is_none() && type_is_rational(self.types, ty) {
            self.first = Some(span);
        }
    }

    fn check_opt(&mut self, ty: Option<radix_types::TypeId>, span: Span) {
        if let Some(ty) = ty {
            self.check(ty, span);
        }
    }
}

impl HirVisitor for RationalSpanFinder<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if self.first.is_some() {
            return;
        }
        let prev = self.current_span;
        self.current_span = item.span;
        match &item.kind {
            HirItemKind::Function(func) => {
                self.check_opt(func.ret_ty, item.span);
                self.check_opt(func.err_ty, item.span);
            }
            HirItemKind::Constant(constant) => self.check_opt(constant.ty, item.span),
            HirItemKind::TypeAlias(alias) => self.check(alias.ty, item.span),
            HirItemKind::Space(space) => {
                for axis in &space.axes {
                    self.check(axis.ty, axis.span);
                }
                for method in &space.methods {
                    self.check(method.ret_ty, method.span);
                }
            }
            HirItemKind::Struct(_)
            | HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Import(_) => {}
        }
        walk_item(self, item);
        self.current_span = prev;
    }

    fn visit_function(&mut self, function: &HirFunction) {
        if self.first.is_some() {
            return;
        }
        walk_function(self, function);
    }

    fn visit_param(&mut self, param: &HirParam) {
        if self.first.is_some() {
            return;
        }
        self.check(param.ty, param.span);
        self.visit_def(param.def_id, param.name);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    fn visit_field(&mut self, field: &HirField) {
        if self.first.is_some() {
            return;
        }
        self.check(field.ty, field.span);
        walk_field(self, field);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.first.is_some() {
            return;
        }
        let prev = self.current_span;
        self.current_span = stmt.span;
        walk_stmt(self, stmt);
        self.current_span = prev;
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if self.first.is_some() {
            return;
        }
        self.check_opt(local.ty, self.current_span);
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.first.is_some() {
            return;
        }
        self.check_opt(expr.ty, expr.span);
        walk_expr(self, expr);
    }
}

fn first_rational_span(module: &HirModule, types: &TypeTableSnapshot) -> Option<Span> {
    let mut finder = RationalSpanFinder {
        types,
        first: None,
        current_span: Span::default(),
    };
    finder.visit_program(module);
    finder.first
}

struct TargetedControlSpanFinder {
    first: Option<Span>,
}

impl HirVisitor for TargetedControlSpanFinder {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.first.is_some() {
            return;
        }
        if matches!(
            stmt.kind,
            HirStatementKind::Break(Some(_)) | HirStatementKind::Continue(Some(_))
        ) {
            self.first = Some(stmt.span);
            return;
        }
        walk_stmt(self, stmt);
    }
}

fn first_targeted_control_span(module: &HirModule) -> Option<Span> {
    let mut finder = TargetedControlSpanFinder { first: None };
    finder.visit_program(module);
    finder.first
}

fn encode_requires(tags: &[String]) -> Sexp {
    node(
        "requires",
        [Sexp::List(
            tags.iter().map(|tag| Sexp::Symbol(tag.clone())).collect(),
        )],
    )
}

fn decode_requires(value: &Sexp) -> Result<Vec<String>, HirArtifactError> {
    let args = children(value, "requires", 1)?;
    let Sexp::List(items) = &args[0] else {
        return Err(invalid("expected requires tag list"));
    };
    let mut tags = Vec::with_capacity(items.len());
    let mut prev: Option<&str> = None;
    for item in items {
        let Sexp::Symbol(tag) = item else {
            return Err(invalid("expected bare symbol in requires list"));
        };
        if !valid_feature_tag(tag) {
            return Err(invalid("invalid feature tag in requires list"));
        }
        if let Some(previous) = prev
            && previous.as_bytes() >= tag.as_bytes()
        {
            return Err(invalid(
                "requires tags must be strictly sorted and deduplicated",
            ));
        }
        prev = Some(tag.as_str());
        tags.push(tag.clone());
    }
    Ok(tags)
}

fn decode_format_node(value: &Sexp) -> Result<u32, HirArtifactError> {
    let args = children(value, "format", 1)?;
    let raw = decode_u64(&args[0])?;
    let format = u32::try_from(raw).map_err(|_| invalid("canonical format overflow"))?;
    if format == 0 {
        return Err(invalid("canonical format must be >= 1"));
    }
    Ok(format)
}

fn encode_canonical_libraries(value: &LibraryRegistry) -> Result<Sexp, HirArtifactError> {
    let mut bindings: Vec<_> = value.bindings.iter().collect();
    bindings.sort_unstable_by_key(|(key, _)| key.0);
    let bindings = bindings
        .into_iter()
        .map(|(key, binding)| {
            Ok(node(
                "binding",
                [
                    encode_def_id(*key)?,
                    encode_def_id(binding.local_def_id)?,
                    libraries::identity(&binding.identity),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    let mut items: Vec<_> = value.items.iter().collect();
    items.sort_unstable_by_key(|(key, _)| key.0);
    let items = items
        .into_iter()
        .map(|(key, item)| {
            Ok(node(
                "item",
                [
                    encode_def_id(*key)?,
                    encode_def_id(item.def_id)?,
                    libraries::identity(&item.identity),
                    libraries::text(&item.exported_name),
                    Sexp::Symbol(libraries::kind(&item.kind).into()),
                    Sexp::Bool(item.is_failable),
                    Sexp::Bool(item.is_async),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    let mut exports: Vec<_> = value.exports.iter().collect();
    exports.sort_unstable_by_key(|(key, _)| key.0);
    let exports = exports
        .into_iter()
        .map(|(key, names)| {
            let mut names: Vec<_> = names.iter().collect();
            names.sort_unstable();
            Ok(node(
                "export",
                [
                    encode_def_id(*key)?,
                    node("names", names.into_iter().map(|s| libraries::text(s))),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    let mut reexports: Vec<_> = value.reexports.iter().collect();
    reexports.sort_unstable_by(|((a, an), _), ((b, bn), _)| (a.0, an).cmp(&(b.0, bn)));
    let reexports = reexports
        .into_iter()
        .map(|((key, name), target)| {
            Ok(node(
                "reexport",
                [
                    encode_def_id(*key)?,
                    libraries::text(name),
                    libraries::text(target),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node(
        "libraries",
        [
            node("bindings", bindings),
            node("items", items),
            node("exports", exports),
            node("reexports", reexports),
        ],
    ))
}

fn decode_canonical_libraries(value: &Sexp) -> Result<LibraryRegistry, HirArtifactError> {
    let args = children(value, "libraries", 4)?;
    let mut result = LibraryRegistry::default();
    for row in libraries::rows(&args[0], "bindings")? {
        let a = children(row, "binding", 3)?;
        let binding = LibraryBinding {
            local_def_id: decode_def_id(&a[1])?,
            identity: libraries::read_identity(&a[2])?,
            rust_runtime_module: None,
            rust_runtime_methods: BTreeMap::new(),
        };
        if result
            .bindings
            .insert(decode_def_id(&a[0])?, binding)
            .is_some()
        {
            return Err(invalid("duplicate library binding"));
        }
    }
    for row in libraries::rows(&args[1], "items")? {
        let a = children(row, "item", 7)?;
        let item = LibraryItem {
            def_id: decode_def_id(&a[1])?,
            identity: libraries::read_identity(&a[2])?,
            exported_name: libraries::string(&a[3])?,
            kind: libraries::read_kind(&a[4])?,
            is_failable: libraries::boolean(&a[5])?,
            is_async: libraries::boolean(&a[6])?,
            rust_runtime_type: None,
            elide_rust_decl: false,
        };
        if result.items.insert(decode_def_id(&a[0])?, item).is_some() {
            return Err(invalid("duplicate library item"));
        }
    }
    for row in libraries::rows(&args[2], "exports")? {
        let a = children(row, "export", 2)?;
        let mut names = BTreeSet::new();
        for name in libraries::rows(&a[1], "names")? {
            if !names.insert(libraries::string(name)?) {
                return Err(invalid("duplicate library export"));
            }
        }
        if result
            .exports
            .insert(decode_def_id(&a[0])?, names.into_iter().collect())
            .is_some()
        {
            return Err(invalid("duplicate library exports key"));
        }
    }
    for row in libraries::rows(&args[3], "reexports")? {
        let a = children(row, "reexport", 3)?;
        if result
            .reexports
            .insert(
                (decode_def_id(&a[0])?, libraries::string(&a[1])?),
                libraries::string(&a[2])?,
            )
            .is_some()
        {
            return Err(invalid("duplicate library reexport"));
        }
    }
    Ok(result)
}

fn build_canonical_sexp(artifact: &HirArtifact) -> Result<Sexp, HirArtifactError> {
    let interner = Interner::from_string_table(artifact.interner.clone());
    let requires = compute_required_feature_tags(artifact);
    let mut sections = vec![
        node("format", [encode_u64(u64::from(CANONICAL_FORMAT_VERSION))]),
        encode_requires(&requires),
        source_identity(&artifact.source_identity),
        node("interner", artifact.interner.iter().map(|s| text(s))),
        encode_type_table_with_provenance(
            &artifact.types,
            &interner,
            artifact.authored_wide_int.map(|record| record.first),
        )?,
        encode_resolved_generic_calls(&artifact.resolved_generic_calls, &interner)?,
        encode_tensor_edge_policies(&artifact.tensor_edge_policies)?,
        encode_shape_obligations(&artifact.shape_obligations)?,
        encode_provenance(&artifact.capability_provenance)?,
        kernel_requirements(&artifact.kernel_requirements)?,
        node(
            "discard-exprs",
            artifact.discard_binding_exprs.iter().map(|id| hir_id(*id)),
        ),
        encode_hir_module_with_mode(&artifact.hir, &interner, FunctionWireMode::CanonicalV1)?,
        presentation(&artifact.presentation, &interner)?,
        artifact
            .cli_program
            .as_ref()
            .map_or(Ok(Sexp::Nil), |program| Ok(cli_program(program, &interner)))?,
        resolver_snapshot(&artifact.resolver, &interner)?,
        encode_canonical_libraries(&artifact.libraries)?,
        super::encode_function_facts(&artifact.function_facts)?,
        resolved_uses(&artifact.resolved_uses)?,
        radix_lanes(&artifact.radix_lanes, &interner)?,
        encode_gpu_builtins(&artifact.gpu_builtins)?,
        providers_with_mode(&artifact.provider_units, FunctionWireMode::CanonicalV1)?,
        super::encode_contract_roles(&artifact.contract_roles)?,
        kernel_eligibility(&artifact.kernel_eligibility)?,
        encode_display_tokens(&artifact.display_tokens),
        match artifact.conversation_constructor {
            None => Sexp::Nil,
            Some(def_id) => encode_def_id(def_id)?,
        },
        encode_deprecations(&artifact.deprecations, &interner)?,
        node("stamp", [encode_u64(artifact.analysis_stamp)]),
        node("portable-policy", [text(&artifact.portable_policy)]),
        encode_discipline(&artifact.callable_discipline, &interner)?,
        encode_conversion_policy_verdicts(&artifact.conversion_policy_verdicts),
        local_constant_facts(&artifact.local_constant_facts)?,
    ];
    let mut meta = Vec::new();
    if let Some(meta_node) = encode_meta(&mut meta) {
        sections.push(meta_node);
    }
    Ok(node("hir", sections))
}

fn read_canonical_header_from_root(root: &Sexp) -> Result<CanonicalHirHeader, HirArtifactError> {
    let (tag, args) = index_tag(root)?;
    if tag != "hir" || args.len() < 2 {
        return Err(invalid("expected canonical hir root header"));
    }
    let format = decode_format_node(&args[0])?;
    if format != CANONICAL_FORMAT_VERSION {
        return Err(HirArtifactError::UnsupportedSchemaVersion {
            found: format,
            expected: CANONICAL_FORMAT_VERSION,
        });
    }
    let requires = decode_requires(&args[1])?;
    Ok(CanonicalHirHeader { format, requires })
}

fn read_canonical_artifact(
    root: &Sexp,
    external_defs: Option<&crate::ExternalDefinitionMap>,
) -> Result<CanonicalHirDocument, HirArtifactError> {
    let header = read_canonical_header_from_root(root)?;
    let (tag, args) = index_tag(root)?;
    if tag != "hir" {
        return Err(invalid("expected canonical hir root"));
    }
    let required_len = 2 + CANONICAL_SECTION_COUNT;
    if !(required_len..=required_len + 1).contains(&args.len()) {
        return Err(invalid("unexpected canonical hir section count"));
    }
    if let Some(meta) = args.get(required_len) {
        read_meta_tags(meta, |_meta_tag, _meta_args| Ok(()))?;
    }
    let payload = &args[2..required_len];
    let source_identity = read_source_identity(&payload[0])?;
    let interner = {
        let (sec_tag, strings) = index_tag(&payload[1])?;
        if sec_tag != "interner" {
            return Err(invalid("expected interner node"));
        }
        strings
            .iter()
            .map(read_text)
            .collect::<Result<Vec<String>, _>>()?
    };
    let mut live_interner = Interner::from_string_table(interner.clone());
    let types = decode_type_table(&payload[2], &mut live_interner)?;
    let resolved_generic_calls = decode_resolved_generic_calls(&payload[3], &mut live_interner)?;
    let tensor_edge_policies = decode_tensor_edge_policies(&payload[4])?;
    let shape_obligations = decode_shape_obligations(&payload[5])?;
    let capability_provenance = decode_provenance(&payload[6])?;
    let (kernel_requirements, kernel_facts) = read_kernel_requirements(&payload[7])?;
    if kernel_requirements
        .kernels
        .iter()
        .any(|kernel| !kernel.target_reports.is_empty())
    {
        return Err(invalid(
            "canonical HIR format 1 rejects legacy per-target kernel reports",
        ));
    }
    let discard_binding_exprs = {
        let (sec_tag, rest) = index_tag(&payload[8])?;
        if sec_tag != "discard-exprs" {
            return Err(invalid("expected discard-exprs node"));
        }
        rest.iter()
            .map(read_hir_id)
            .collect::<Result<Vec<_>, _>>()?
    };
    let tables = ModuleSideTables {
        resolved_generic_calls: &resolved_generic_calls,
        tensor_edge_policies: Some(&tensor_edge_policies),
        shape_obligations: Some(&shape_obligations),
        capability_provenance: Some(&capability_provenance),
        kernel_requirements: Some(&kernel_requirements),
        discard_binding_exprs: &discard_binding_exprs,
    };
    let hir = decode_hir_module_with_mode(
        &payload[9],
        &mut live_interner,
        &types,
        &tables,
        FunctionWireMode::CanonicalV1,
    )?;
    let presentation = read_presentation(&payload[10], &mut live_interner, &types)?;
    let cli_program = if matches!(&payload[11], Sexp::Nil) {
        None
    } else {
        Some(read_cli_program(&payload[11], &mut live_interner)?)
    };
    let resolver = read_resolver_snapshot(&payload[12], &mut live_interner, &types)?;
    let libraries = decode_canonical_libraries(&payload[13])?;
    let function_facts = super::decode_function_facts(&payload[14])?;
    let resolved_uses = read_resolved_uses(&payload[15])?;
    let radix_lanes = read_radix_lanes(&payload[16], &mut live_interner)?;
    let gpu_builtins = decode_gpu_builtins(&payload[17])?;
    let provider_units = read_providers_with_mode(&payload[18], FunctionWireMode::CanonicalV1)?;
    let contract_roles = super::decode_contract_roles(&payload[19])?;
    let kernel_eligibility = read_kernel_eligibility(&payload[20])?;
    let display_tokens = decode_display_tokens(&payload[21])?;
    let conversation_constructor = if matches!(&payload[22], Sexp::Nil) {
        None
    } else {
        Some(decode_def_id(&payload[22])?)
    };
    let deprecations = decode_deprecations(&payload[23], &mut live_interner)?;
    let analysis_stamp = decode_u64(&children(&payload[24], "stamp", 1)?[0])?;
    let portable_policy = read_text(&children(&payload[25], "portable-policy", 1)?[0])?;
    let callable_discipline = decode_discipline(&payload[26], &mut live_interner)?;
    let conversion_policy_verdicts = decode_conversion_policy_verdicts(&payload[27])?;
    let local_constant_facts = read_local_constant_facts(&payload[28])?;

    let mut artifact = HirArtifact {
        schema_version: SCHEMA_VERSION,
        shape_hash: crate::wire_shape_hash(),
        source_identity,
        portable_policy,
        hir,
        presentation,
        cli_program,
        types: types.snapshot(),
        authored_wide_int: authored_wide_int_from_text(&types, &payload[2]),
        resolved_generic_calls,
        conversion_policy_verdicts,
        radix_lanes,
        interner,
        resolver,
        libraries,
        function_facts,
        callable_discipline,
        resolved_uses,
        analysis_stamp,
        gpu_builtins,
        capability_provenance,
        provider_units,
        local_constant_facts,
        shape_obligations,
        contract_roles,
        kernel_requirements,
        kernel_eligibility,
        tensor_edge_policies,
        display_tokens,
        conversation_constructor,
        discard_binding_exprs,
        deprecations,
    };
    let type_count = artifact.types.type_count();
    let interner_len = artifact.interner.len();
    crate::validate::validate_referential_integrity_with_kernel_facts(
        &artifact,
        type_count,
        interner_len,
        external_defs,
        &kernel_facts,
    )?;
    // A serialized step fact is not a proof; derive it again.
    crate::step_fact::normalize_range_step_facts(&mut artifact);
    Ok(CanonicalHirDocument {
        format: header.format,
        requires: header.requires,
        artifact,
        kernel_facts,
    })
}

/// Serialize one unit snapshot as pretty-printed Canonical HIR `format 1` S-expression text.
///
/// # Errors
/// Returns [`HirArtifactError::MalformedSnapshot`] when a component codec rejects a value.
pub fn encode_canonical_sexp(artifact: &HirArtifact) -> Result<String, HirArtifactError> {
    Ok(build_canonical_sexp(artifact)?.to_string_pretty())
}

/// Serialize one unit snapshot as single-line compact Canonical HIR `format 1` S-expression text.
///
/// # Errors
/// Returns [`HirArtifactError::MalformedSnapshot`] when a component codec rejects a value.
pub fn encode_canonical_sexp_compact(artifact: &HirArtifact) -> Result<String, HirArtifactError> {
    Ok(build_canonical_sexp(artifact)?.to_string_compact())
}

/// Parse only the `(hir (format <u32>) (requires (<tag> ...)) ...)` header from text.
///
/// # Errors
/// Rejects malformed text, non-canonical root heads, unsupported format majors, or invalid
/// `(requires (...))` lists.
pub fn decode_canonical_header_sexp(text: &str) -> Result<CanonicalHirHeader, HirArtifactError> {
    let document = parse_text(text)?;
    read_canonical_header_from_root(&document)
}

/// Decode one Canonical HIR `format 1` text document and run referential-integrity validation.
///
/// Does not check `wire_shape_hash`. Unknown advisory tags inside `(meta ...)` are skipped
/// cleanly within bounded structural limits; duplicate tags are rejected.
///
/// # Errors
/// Returns [`HirArtifactError`] for unsupported format majors, invalid `requires` lists,
/// malformed sections, legacy per-target kernel reports, or dangling references.
pub fn decode_canonical_sexp(text: &str) -> Result<CanonicalHirDocument, HirArtifactError> {
    let document = parse_text(text)?;
    read_canonical_artifact(&document, None)
}

/// Package-scoped counterpart to [`decode_canonical_sexp`].
///
/// # Errors
/// Returns [`HirArtifactError`] for invalid external definitions or any decode/integrity error.
pub fn decode_canonical_sexp_with_external_defs(
    text: &str,
    external_defs: &crate::ExternalDefinitionMap,
) -> Result<CanonicalHirDocument, HirArtifactError> {
    external_defs.validate()?;
    let document = parse_text(text)?;
    read_canonical_artifact(&document, Some(external_defs))
}

/// Serialize one unit snapshot as a BFAB v1 container carrying Canonical HIR `format 1`.
///
/// Sets `TOC[0].tier_schema_version = 1` and enables `SECTION_FLAG_ITEM_INDEX` so readers can
/// seek directly to `item_index[1]` (`(format 1)`) and `item_index[4]` (`(requires (...))`).
///
/// # Errors
/// Returns [`HirArtifactError::MalformedSnapshot`] when a component codec or BFAB framing fails.
pub fn encode_canonical_bfab(artifact: &HirArtifact) -> Result<Vec<u8>, HirArtifactError> {
    let sexp = build_canonical_sexp(artifact)?;
    encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: CANONICAL_FORMAT_VERSION,
        include_item_index: true,
        root: &sexp,
    }])
    .map_err(|error| HirArtifactError::MalformedSnapshot {
        kind: "bfab",
        detail: error.to_string(),
    })
}

/// Seek directly to `item_index[0]`, `item_index[1]`, and `item_index[4]` in a BFAB v1 container
/// to read the Canonical HIR `format` major and `(requires (...))` list without decoding the body.
///
/// # Errors
/// Returns [`HirArtifactError`] if container integrity fails, the `"hir"` section or `ITEM_INDEX`
/// is missing, or the header is not canonical `(hir (format <u32>) (requires (...)))`.
pub fn decode_canonical_header_bfab(bytes: &[u8]) -> Result<CanonicalHirHeader, HirArtifactError> {
    let limits = BfabLimits::default();
    let map_err = |error: radix_sexp::bfab::BfabError| HirArtifactError::MalformedSnapshot {
        kind: "bfab",
        detail: error.to_string(),
    };
    let head = decode_sexp_item_at(bytes, "hir", 0, &limits)
        .map_err(map_err)?
        .ok_or_else(|| invalid("missing hir section in BFAB container"))?;
    if !matches!(head, Sexp::Symbol(ref sym) if sym == "hir") {
        return Err(invalid("expected canonical hir root head in BFAB section"));
    }
    let format_node = decode_sexp_item_at(bytes, "hir", 1, &limits)
        .map_err(map_err)?
        .ok_or_else(|| invalid("missing format header in BFAB item index"))?;
    let format = decode_format_node(&format_node)?;
    if format != CANONICAL_FORMAT_VERSION {
        return Err(HirArtifactError::UnsupportedSchemaVersion {
            found: format,
            expected: CANONICAL_FORMAT_VERSION,
        });
    }
    let requires_node = decode_sexp_item_at(bytes, "hir", 4, &limits)
        .map_err(map_err)?
        .ok_or_else(|| invalid("missing requires header in BFAB item index"))?;
    let requires = decode_requires(&requires_node)?;
    Ok(CanonicalHirHeader { format, requires })
}

/// Decode one Canonical HIR `format 1` BFAB v1 container and run referential-integrity validation.
///
/// # Errors
/// Returns [`HirArtifactError`] if the container framing, `"hir"` section schema version,
/// canonical header, payload, or referential integrity is invalid.
pub fn decode_canonical_bfab(bytes: &[u8]) -> Result<CanonicalHirDocument, HirArtifactError> {
    decode_canonical_bfab_with_external_defs_opt(bytes, None)
}

/// Package-scoped counterpart to [`decode_canonical_bfab`].
///
/// # Errors
/// Returns [`HirArtifactError`] for invalid external definitions or any decode/integrity error.
pub fn decode_canonical_bfab_with_external_defs(
    bytes: &[u8],
    external_defs: &crate::ExternalDefinitionMap,
) -> Result<CanonicalHirDocument, HirArtifactError> {
    external_defs.validate()?;
    decode_canonical_bfab_with_external_defs_opt(bytes, Some(external_defs))
}

fn decode_canonical_bfab_with_external_defs_opt(
    bytes: &[u8],
    external_defs: Option<&crate::ExternalDefinitionMap>,
) -> Result<CanonicalHirDocument, HirArtifactError> {
    let limits = BfabLimits::default();
    let section = decode_sexp_section_by_name(bytes, "hir", &limits)
        .map_err(|error| HirArtifactError::MalformedSnapshot {
            kind: "bfab",
            detail: error.to_string(),
        })?
        .ok_or_else(|| invalid("missing hir section in BFAB container"))?;
    if section.entry.tier_schema_version != CANONICAL_FORMAT_VERSION {
        return Err(HirArtifactError::UnsupportedSchemaVersion {
            found: section.entry.tier_schema_version,
            expected: CANONICAL_FORMAT_VERSION,
        });
    }
    read_canonical_artifact(&section.root, external_defs)
}

/// Validate that a `read_canonical_artifact` helper exists for internal callers/tests.
#[cfg(test)]
pub(super) fn decode_canonical_root(root: &Sexp) -> Result<CanonicalHirDocument, HirArtifactError> {
    read_canonical_artifact(root, None)
}
