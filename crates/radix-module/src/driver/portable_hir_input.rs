//! Source-independent integrity and admission for a source-less HIR section.
//!
//! The marker text `+++ sexp hir sha256:<hex>` is one header with two digests.
//! Which function produced `<hex>` depends on the rest of the document:
//! - IR-only (no authored `+++ faber` program): [`portable_hir_payload_digest`],
//!   SHA-256 of the exact UTF-8 payload bytes, including whitespace and the
//!   final newline. Integrity only; not authentication and not freshness.
//! - Dual document (authored source plus a cached HIR section): [`portable_hir_freshness_stamp`],
//!   SHA-256 of the FHIR schema version, the length-prefixed authored body
//!   bytes, and the sorted length-prefixed direct-import interface digests.
//!   Freshness of source and imports; not a hash of the sexp payload.
//!
//! A bare `+++ sexp hir` marker (no `sha256:`) makes neither claim.

use super::{
    AnalyzeRequest, AnalyzedModule, ModuleImportContract, PackageKernelTemplateAdmissions, PeeledSource,
    ProviderUnitView, Session, SexpIrKind, collect_lane_policy_diagnostics, nucleum_orphan_diagnostics,
    qualify_for_target, section_warning_diagnostics,
};
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticConvert, DiagnosticId, DiagnosticPhase};

/// Compute an IR-only marker digest over the exact UTF-8 payload bytes.
///
/// Include all payload whitespace and its final newline, but not the marker or
/// a separator before a later section. This checks integrity, not source
/// freshness or authenticity; dual-source caches use a different stamp.
#[must_use]
pub fn portable_hir_payload_digest(payload: &str) -> String {
    handroll::sha256_hex(payload.as_bytes())
}

pub(super) use super::portable_import_digest::portable_hir_imported_interface_digests;

/// Compute the dual-document freshness stamp from the authored body and current
/// direct imported interface digests. The caller must resolve every direct import;
/// an incomplete list cannot prove freshness. Body bytes are kept verbatim (in
/// particular, UTF-8 literals are never rewritten). Digests are sorted and each
/// input is length-prefixed so different input sequences cannot collide by
/// concatenation. This is freshness, not payload authentication.
#[must_use]
pub fn portable_hir_freshness_stamp(body: &str, imported_interface_digests: &[String]) -> String {
    let mut digests = imported_interface_digests.to_vec();
    digests.sort_unstable();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&radix_hir_fhir::SCHEMA_VERSION.to_be_bytes());
    bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
    bytes.extend_from_slice(body.as_bytes());
    for digest in digests {
        bytes.extend_from_slice(&(digest.len() as u64).to_be_bytes());
        bytes.extend_from_slice(digest.as_bytes());
    }
    handroll::sha256_hex(&bytes)
}

/// Whether a dual document's marker `stamp` matches the freshness digest for
/// `body` and the direct imported interfaces resolved in `contract`.
pub(crate) fn portable_hir_freshness_matches(
    stamp: &str,
    body: &str,
    hir: &crate::hir::HirModule,
    interner: &crate::lexer::Interner,
    contract: &ModuleImportContract,
) -> bool {
    let Some(digests) = portable_hir_imported_interface_digests(hir, interner, contract) else {
        return false;
    };
    stamp == portable_hir_freshness_stamp(body, &digests)
}

/// Where imported provider units come from during loaded-artifact admission.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CarriageSource {
    /// IR-only artifact: providers arrive carried inside the artifact and must
    /// be validated for completeness, availability, and target qualification.
    Carried,
    /// Dual-mode cache hit: caller supplies fresh provider units for current
    /// resolved imports, so stale carried provider validation is skipped.
    CallerSupplied,
}

fn invalid(name: &str, detail: impl std::fmt::Display) -> Vec<Diagnostic> {
    vec![
        Diagnostic::from_id_bridged_with_message(
            DiagnosticId::InvalidFrontmatter,
            format!("invalid portable HIR: {detail}"),
        )
        .with_phase(DiagnosticPhase::Parse)
        .with_file(name.to_owned())
        .with_arg("issue", "invalid_portable_hir"),
    ]
}

/// Inspect or consume an IR-only `.fab` document without falling back to authored source.
///
/// # Errors
/// Returns compiler diagnostics if peeling, integrity checks, decoding, or neutral
/// admission fails, or if the document contains an authored program.
pub fn load_portable_hir_document(
    config: &super::Config,
    name: &str,
    source: &str,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    let peeled =
        super::peel_raw_source(name, source).map_err(|error| vec![super::source_load_diagnostic(name, &error)])?;
    if peeled.has_program || peeled.test.is_some() {
        return Err(invalid(name, "expected an IR-only document"));
    }
    let session = Session::new(config.clone().with_target(Target::HirFhir));
    load_ir_only(
        &session,
        name,
        &peeled,
        &AnalyzeRequest::default(),
        &PackageKernelTemplateAdmissions::default(),
    )
}

pub(super) fn load_ir_only(
    session: &Session,
    name: &str,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
    admissions: &PackageKernelTemplateAdmissions,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    if request.cli_program.is_some() {
        return Err(invalid(name, "a source-less unit cannot use a source CLI override"));
    }
    let section = peeled
        .ir_sections()
        .into_iter()
        .find(|section| section.kind == SexpIrKind::Hir)
        .ok_or_else(|| invalid(name, "missing HIR section"))?;
    if let Some(expected) = section.digest
        && portable_hir_payload_digest(section.content) != expected
    {
        return Err(invalid(name, "payload digest mismatch"));
    }
    let unit = crate::hir::artifact::load_hir_sexp(section.content).map_err(|error| invalid(name, error))?;
    admit_loaded(session, name, peeled, request, admissions, unit, CarriageSource::Carried)
}

/// Apply ordinary target admission to a previously validated package bundle unit.
///
/// The caller must establish source, reader, producer-policy and import freshness.
/// Carried providers are discarded in favor of the caller's current import closure.
///
/// # Errors
/// Returns diagnostics when source peeling or target admission fails.
pub fn admit_bundle_library_unit(
    session: &Session,
    name: &str,
    source: &str,
    request: &AnalyzeRequest,
    admissions: &PackageKernelTemplateAdmissions,
    mut unit: AnalyzedModule,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    let peeled =
        super::peel_raw_source(name, source).map_err(|error| vec![super::source_load_diagnostic(name, &error)])?;
    unit.provider_units = ProviderUnitView::default();
    unit.package_import_identities = None;
    admit_loaded(
        session,
        name,
        &peeled,
        request,
        admissions,
        unit,
        CarriageSource::CallerSupplied,
    )
}

/// Select a dual cache when both producer policy and freshness stamp match the
/// authored body and current resolved direct imports. Invalid, stale, or
/// unproven caches fall back to source; target admission failures do not.
pub(super) fn try_load_dual(
    session: &Session,
    name: &str,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
    admissions: &PackageKernelTemplateAdmissions,
) -> Option<Result<AnalyzedModule, Vec<Diagnostic>>> {
    if !admissions.exports.is_empty() {
        return None;
    }
    let unit = decode_dual(session, peeled, request)?;
    Some(admit_loaded(
        session,
        name,
        peeled,
        request,
        admissions,
        unit,
        CarriageSource::CallerSupplied,
    ))
}

pub(super) fn decode_dual(
    session: &Session,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
) -> Option<AnalyzedModule> {
    let (stamp, mut unit) = decode_dual_header(session, peeled, request)?;
    if unit
        .resolver
        .deprecated_io_console(&unit.interner)
        .is_some()
        != request
            .contract
            .file_interfaces
            .contains_key(crate::semantic::deprecated_io::CONSOLE)
    {
        return None;
    }
    if !portable_hir_freshness_matches(stamp, peeled.body, &unit.hir, &unit.interner, &request.contract) {
        return None;
    }
    // Dual hits use fresh provider units supplied by the caller for the current
    // resolved imports, never stale provider bodies carried inside the old cache.
    unit.provider_units = ProviderUnitView::default();
    Some(unit)
}

pub(super) fn decode_import_free_dual(
    session: &Session,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
) -> Option<AnalyzedModule> {
    let unit = decode_dual(session, peeled, request)?;
    if unit
        .hir
        .items
        .iter()
        .any(|item| matches!(&item.kind, crate::hir::HirItemKind::Import(_)))
    {
        return None;
    }
    Some(unit)
}

/// Decode a policy-certified dual HIR section and its marker stamp before
/// consumer parsing so preparation can resolve its direct imports and check
/// freshness without parsing the consumer body.
pub(crate) fn decode_dual_header_for_preparation(
    session: &Session,
    peeled: &PeeledSource<'_>,
) -> Option<(String, AnalyzedModule)> {
    let (stamp, unit) = decode_dual_header(session, peeled, &AnalyzeRequest::default())?;
    Some((stamp.to_owned(), unit))
}

fn decode_dual_header<'a>(
    session: &Session,
    peeled: &PeeledSource<'a>,
    request: &AnalyzeRequest,
) -> Option<(&'a str, AnalyzedModule)> {
    if !peeled.has_program {
        return None;
    }
    let policy = neutral_policy(session, peeled, request)?;
    let section = peeled
        .ir_sections()
        .into_iter()
        .find(|section| section.kind == SexpIrKind::Hir)?;
    let stamp = section.digest?;
    let artifact = radix_hir_fhir::decode_sexp(section.content).ok()?;
    if artifact.portable_policy != policy {
        return None;
    }
    let unit = crate::hir::artifact::load_hir_sexp(section.content).ok()?;
    Some((stamp, unit))
}

/// Return the canonical neutral producer policy string (`"neutral-v1:<reader-sha256>"`)
/// when `session`, `peeled`, and `request` satisfy the neutral dual-cache policy,
/// or `None` when any non-neutral option, frontmatter override, or request flag is active.
#[must_use]
pub fn portable_hir_neutral_policy(
    session: &Session,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
) -> Option<String> {
    neutral_policy(session, peeled, request)
}

// This predicate is applied both when recording producer provenance and when
// consuming it. The stamp alone says nothing about the producer's policy.
pub(super) fn neutral_policy(session: &Session, peeled: &PeeledSource<'_>, request: &AnalyzeRequest) -> Option<String> {
    macro_rules! bail {
        ($cond:expr) => {
            if $cond {
                return None;
            }
        };
    }
    bail!(session.config.target != Target::HirFhir);
    bail!(peeled.frontmatter.is_some());
    bail!(session.config.diagnostic_policy != super::DiagnosticPolicy::default());
    bail!(session.config.library_home.is_some());
    bail!(session.config.locale_pack_explicit);
    bail!(session.config.edition_explicit);
    bail!(session.config.edition != crate::diagnostics::Edition::DEFAULT);
    bail!(session.config.allow_bodyless_functions);
    bail!(session.config.identity_library_member_surfaces);
    bail!(session.config.import_path_templates.is_some());
    bail!(session.config.complexity_budget.is_some());
    bail!(session.config.kernel_complexity_budget.is_some());
    bail!(session.config.header_comment_budget.is_some());
    bail!(session.config.deny_kernel_tiers);
    bail!(session.config.deterministic_kernels);
    bail!(session.config.providers_none);
    bail!(session.config.defer_imported_praefixum);
    bail!(!session.config.preserve_imported_param_access_markers);
    bail!(session.config.cross_module_numeric_specialize != super::CrossModuleNumericSpecializePolicy::default());
    bail!(session.config.keep_authored_constants);
    bail!(session.config.device_mode != radix_types::DeviceMode::Explicit);
    bail!(session.config.has_explicit_target_bindings());
    bail!(!session.config.lint_annotation_bindings.is_empty());
    bail!(request.cli_program.is_some());
    bail!(request.contract.self_test_import.is_some());
    bail!(request.contract.is_test_section);
    // The actual merged reader rows, not merely a locale name or file path,
    // establish that producer and consumer lex and resolve the same vocabulary.
    match session.config.locale_pack.as_ref() {
        Some(reader) => reader_policy(reader),
        None => reader_policy(&super::default_code_pack(&session.config).ok()?),
    }
}

pub(super) fn reader_policy(reader: &crate::locale::LocalePack) -> Option<String> {
    let bytes = postcard::to_allocvec(&reader.to_image()).ok()?;
    Some(format!("neutral-v1:{}", handroll::sha256_hex(&bytes)))
}

// A neutral producer does not check target-specific availability. Inspect HIR
// references using the owning unit's type and symbol arenas; the serialized use
// index is not a proof that every reference was recorded.
fn local_availability_diagnostics(unit: &AnalyzedModule, target: Target, name: &str) -> Vec<Diagnostic> {
    local_availability_diagnostics_for_parts(&unit.hir, &unit.types, &unit.interner, target, name)
}

fn local_availability_diagnostics_for_parts(
    hir: &crate::hir::HirModule,
    types: &crate::semantic::TypeTable,
    interner: &crate::lexer::Interner,
    target: Target,
    name: &str,
) -> Vec<Diagnostic> {
    use crate::hir::visit::HirVisitor;
    type Gate = (DiagnosticId, &'static str, String, Option<String>);
    let applicable = |annotations: &[crate::hir::HirAnnotation]| {
        annotations.iter().find_map(|annotation| {
            let crate::hir::HirAvailability::NotYet { target: gate_target, reason } =
                crate::semantic::try_parse_nondum_annotation(annotation, interner)?;
            gate_target
                .is_none_or(|symbol| {
                    target
                        .availability_spellings()
                        .contains(&interner.resolve(symbol))
                })
                .then(|| reason.map(|s| interner.resolve(s).to_owned()))
        })
    };
    let mut functions = handroll::FxHashMap::default();
    let mut methods = handroll::FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            crate::hir::HirItemKind::Function(function) => {
                if let Some(reason) = applicable(&item.annotations) {
                    functions.insert(
                        item.def_id,
                        (
                            DiagnosticId::NondumFunctionForTarget,
                            "function",
                            interner.resolve(function.name).to_owned(),
                            reason,
                        ),
                    );
                }
            }
            crate::hir::HirItemKind::Struct(structure) => {
                for method in &structure.methods {
                    if let Some(reason) = applicable(&method.annotations) {
                        let qualified =
                            format!("{}.{}", interner.resolve(structure.name), interner.resolve(method.func.name));
                        methods.insert(
                            (item.def_id, method.func.name),
                            (DiagnosticId::NondumFunctionForTarget, "function", qualified, reason),
                        );
                    }
                }
            }
            crate::hir::HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    let gate = method.availability.iter().find_map(|gate| {
                        let crate::hir::HirAvailability::NotYet { target: gate_target, reason } = gate;
                        gate_target
                            .is_none_or(|symbol| {
                                target
                                    .availability_spellings()
                                    .contains(&interner.resolve(symbol))
                            })
                            .then(|| reason.map(|s| interner.resolve(s).to_owned()))
                    });
                    if let Some(reason) = gate {
                        methods.insert(
                            (item.def_id, method.name),
                            (
                                DiagnosticId::NondumMethodForTarget,
                                "method",
                                interner.resolve(method.name).to_owned(),
                                reason,
                            ),
                        );
                    }
                }
            }
            _ => {}
        }
    }
    if functions.is_empty() && methods.is_empty() {
        return Vec::new();
    }
    struct Uses<'a> {
        functions: handroll::FxHashMap<crate::hir::DefId, Gate>,
        methods: handroll::FxHashMap<(crate::hir::DefId, crate::lexer::Symbol), Gate>,
        types: &'a crate::semantic::TypeTable,
        name: &'a str,
        diagnostics: Vec<Diagnostic>,
    }
    impl Uses<'_> {
        fn method_gate(
            &self,
            ty: radix_types::TypeId,
            method: crate::lexer::Symbol,
            seen: &mut handroll::FxHashSet<radix_types::TypeId>,
        ) -> Option<Gate> {
            if !seen.insert(ty) {
                return None;
            }
            match self.types.get(ty) {
                radix_types::Type::Struct(owner) | radix_types::Type::Interface(owner) => {
                    self.methods.get(&(*owner, method)).cloned()
                }
                radix_types::Type::Ref(_, inner)
                | radix_types::Type::Alias(_, inner)
                | radix_types::Type::Applied(inner, _)
                | radix_types::Type::Option(inner) => self.method_gate(*inner, method, seen),
                radix_types::Type::Union(members) => members
                    .iter()
                    .find_map(|ty| self.method_gate(*ty, method, seen)),
                _ => None,
            }
        }
        fn report(&mut self, (id, arg, function, reason): Gate) {
            let mut diagnostic = Diagnostic::from_id_bridged_with_message(
                id,
                format!("function {function} is unavailable for this target"),
            )
            .with_phase(DiagnosticPhase::Typecheck)
            .with_file(self.name.to_owned())
            .with_arg(arg, function);
            if let Some(reason) = reason {
                diagnostic = diagnostic.with_arg("reason", reason);
            }
            self.diagnostics.push(diagnostic);
        }
    }
    impl HirVisitor for Uses<'_> {
        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            let gate = match &expr.kind {
                crate::hir::HirExpressionKind::Path(def) => self.functions.get(def).cloned(),
                crate::hir::HirExpressionKind::MethodCall(receiver, method, ..) => {
                    if receiver.ty.is_none() && self.methods.keys().any(|(_, name)| name == method) {
                        self.diagnostics.push(
                            Diagnostic::from_id_bridged_with_message(
                                DiagnosticId::CodegenUnsupportedNotYet,
                                "cannot prove target availability for an untyped portable method receiver".to_owned(),
                            )
                            .with_phase(DiagnosticPhase::Typecheck)
                            .with_file(self.name.to_owned())
                            .with_arg("issue", "portable_hir_method_availability_unproven"),
                        );
                    }
                    receiver
                        .ty
                        .and_then(|ty| self.method_gate(ty, *method, &mut handroll::FxHashSet::default()))
                }
                _ => None,
            };
            if let Some(gate) = gate {
                self.report(gate);
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut visitor = Uses { functions, methods, types, name, diagnostics: Vec::new() };
    visitor.visit_program(hir);
    visitor.diagnostics
}

fn check_carried_provider_completeness(
    hir: &crate::hir::HirModule,
    interner: &crate::lexer::Interner,
    providers: &ProviderUnitView,
    resolver: &crate::semantic::Resolver,
    name: &str,
) -> Result<(), Vec<Diagnostic>> {
    use crate::semantic::deprecated_io::CONSOLE;
    if resolver.deprecated_io_console(interner).is_some()
        && !matches!(providers.get(CONSOLE), Some(super::CarriedProviderUnit::Unit(_)))
    {
        return Err(invalid(name, "missing analyzed Norma console provider for deprecated I/O"));
    }
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        let import_path = interner.resolve(import.path);
        if providers.get(import_path).is_none() {
            let mut diags = invalid(name, format!("missing carried provider for import `{import_path}`"));
            diags[0] = diags[0]
                .clone()
                .with_arg("reason", "missing_carried_provider")
                .with_arg("import", import_path);
            return Err(diags);
        }
    }
    for (import_path, carried) in &providers.units {
        if let Some(provider) = carried.lock_unit() {
            check_carried_provider_completeness(
                &provider.hir,
                &provider.interner,
                &provider.nested,
                &provider.resolver,
                import_path,
            )?;
        }
    }
    Ok(())
}

fn provider_availability_diagnostics(
    hir: &crate::hir::HirModule,
    interner: &crate::lexer::Interner,
    providers: &ProviderUnitView,
    target: Target,
    name: &str,
) -> Vec<Diagnostic> {
    use crate::hir::visit::HirVisitor;
    type Gate = (String, Option<String>);
    let mut diagnostics = Vec::new();
    let mut namespace_gates: handroll::FxHashMap<(crate::hir::DefId, String), Gate> = handroll::FxHashMap::default();
    let mut selective_gates: handroll::FxHashMap<crate::hir::DefId, Gate> = handroll::FxHashMap::default();
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        let import_path = interner.resolve(import.path);
        let Some(provider) = providers
            .get(import_path)
            .and_then(super::CarriedProviderUnit::lock_unit)
        else {
            continue;
        };
        let mut provider_gates: handroll::FxHashMap<String, Option<String>> = handroll::FxHashMap::default();
        for pitem in &provider.hir.items {
            let crate::hir::HirItemKind::Function(function) = &pitem.kind else {
                continue;
            };
            let gate = pitem.annotations.iter().find_map(|annotation| {
                let crate::hir::HirAvailability::NotYet { target: gate_target, reason } =
                    crate::semantic::try_parse_nondum_annotation(annotation, &provider.interner)?;
                gate_target
                    .is_none_or(|symbol| {
                        target
                            .availability_spellings()
                            .contains(&provider.interner.resolve(symbol))
                    })
                    .then(|| reason.map(|s| provider.interner.resolve(s).to_owned()))
            });
            if let Some(reason) = gate {
                provider_gates.insert(provider.interner.resolve(function.name).to_owned(), reason);
            }
        }
        if !provider_gates.is_empty() {
            for import_item in &import.items {
                if import.selective {
                    let member = interner.resolve(import_item.name);
                    if let Some(reason) = provider_gates.get(member) {
                        selective_gates.insert(import_item.def_id, (member.to_owned(), reason.clone()));
                    }
                } else {
                    for (member, reason) in &provider_gates {
                        namespace_gates.insert((import_item.def_id, member.clone()), (member.clone(), reason.clone()));
                    }
                }
            }
        }
    }
    if !namespace_gates.is_empty() || !selective_gates.is_empty() {
        struct ImportedUses<'a> {
            namespace_gates: handroll::FxHashMap<(crate::hir::DefId, String), Gate>,
            selective_gates: handroll::FxHashMap<crate::hir::DefId, Gate>,
            interner: &'a crate::lexer::Interner,
            name: &'a str,
            diagnostics: &'a mut Vec<Diagnostic>,
        }
        impl ImportedUses<'_> {
            fn report(&mut self, function: &str, reason: Option<&str>) {
                let mut diagnostic = Diagnostic::from_id_bridged_with_message(
                    DiagnosticId::NondumFunctionForTarget,
                    format!("function {function} is unavailable for this target"),
                )
                .with_phase(DiagnosticPhase::Typecheck)
                .with_file(self.name.to_owned())
                .with_arg("function", function.to_owned());
                if let Some(reason) = reason {
                    diagnostic = diagnostic.with_arg("reason", reason.to_owned());
                }
                self.diagnostics.push(diagnostic);
            }
        }
        impl HirVisitor for ImportedUses<'_> {
            fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
                match &expr.kind {
                    crate::hir::HirExpressionKind::Path(def_id) => {
                        if let Some((function, reason)) = self.selective_gates.get(def_id).cloned() {
                            self.report(&function, reason.as_deref());
                        }
                    }
                    crate::hir::HirExpressionKind::MethodCall(receiver, method, ..)
                    | crate::hir::HirExpressionKind::Field(receiver, method) => {
                        if let crate::hir::HirExpressionKind::Path(def_id) = &receiver.kind {
                            let member = self.interner.resolve(*method).to_owned();
                            if let Some((function, reason)) = self.namespace_gates.get(&(*def_id, member)).cloned() {
                                self.report(&function, reason.as_deref());
                            }
                        }
                    }
                    _ => {}
                }
                crate::hir::visit::walk_expr(self, expr);
            }
        }
        let mut visitor =
            ImportedUses { namespace_gates, selective_gates, interner, name, diagnostics: &mut diagnostics };
        visitor.visit_program(hir);
    }
    for (import_path, carried) in &providers.units {
        if let Some(provider) = carried.lock_unit() {
            diagnostics.extend(local_availability_diagnostics_for_parts(
                &provider.hir,
                &provider.types,
                &provider.interner,
                target,
                import_path,
            ));
            diagnostics.extend(provider_availability_diagnostics(
                &provider.hir,
                &provider.interner,
                &provider.nested,
                target,
                import_path,
            ));
        }
    }
    diagnostics
}

// Recheck target-dependent conversation operations in the owning typed HIR.
fn resource_identity_diagnostics(
    hir: &crate::hir::HirModule,
    types: &crate::semantic::TypeTable,
    interner: &crate::lexer::Interner,
    resolver: &crate::semantic::Resolver,
    providers: &ProviderUnitView,
    name: &str,
) -> Vec<Diagnostic> {
    use crate::hir::visit::HirVisitor;
    struct Uses<'a> {
        types: &'a crate::semantic::TypeTable,
        interner: &'a crate::lexer::Interner,
        resolver: &'a crate::semantic::Resolver,
        name: &'a str,
        diagnostics: Vec<Diagnostic>,
    }
    // Legacy carried units omit the constructor identity. Refuse a possible
    // builtin conversation rather than admitting an unproven resource operation.
    fn possible_conversation(types: &crate::semantic::TypeTable, ty: radix_types::TypeId) -> bool {
        use radix_types::Type;
        match types.get(ty) {
            Type::Struct(def) => def.is_builtin(),
            Type::Applied(base, _) => matches!(types.get(*base), Type::Struct(def) if def.is_builtin()),
            _ => false,
        }
    }
    impl HirVisitor for Uses<'_> {
        fn visit_expr(&mut self, expr: &crate::hir::HirExpression) {
            if let crate::hir::HirExpressionKind::MethodCall(receiver, method, _, _, _) = &expr.kind
                && self.interner.resolve(*method) == "resource_id"
                && let Some(ty) = receiver.ty
                && self.resolver.builtin_sermo_def_id().map_or_else(
                    || possible_conversation(self.types, ty),
                    |def| crate::semantic::builtins::frame_types::sermo_shape(self.types, def, ty).is_some(),
                )
            {
                self.diagnostics.push(Diagnostic::from_semantic_error(
                    self.name,
                    "",
                    &crate::semantic::SemanticError::from_id(
                        DiagnosticId::StreamResourceTargetUnsupported,
                        crate::semantic::SemanticErrorKind::OperandTypesInvalid,
                        expr.span,
                    ),
                ));
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut uses = Uses { types, interner, resolver, name, diagnostics: Vec::new() };
    crate::hir::visit::walk_program(&mut uses, hir);
    for (import_path, carried) in &providers.units {
        if let Some(provider) = carried.lock_unit() {
            uses.diagnostics.extend(resource_identity_diagnostics(
                &provider.hir,
                &provider.types,
                &provider.interner,
                &provider.resolver,
                &provider.nested,
                import_path,
            ));
        }
    }
    uses.diagnostics
}

fn admit_loaded(
    session: &Session,
    name: &str,
    peeled: &PeeledSource<'_>,
    request: &AnalyzeRequest,
    admissions: &PackageKernelTemplateAdmissions,
    mut unit: AnalyzedModule,
    carriage: CarriageSource,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    if request.cli_program.is_some() {
        return Err(invalid(name, "a source-less unit cannot use a source CLI override"));
    }
    if carriage == CarriageSource::Carried {
        check_carried_provider_completeness(&unit.hir, &unit.interner, &unit.provider_units, &unit.resolver, name)?;
    }
    let mut diagnostics = section_warning_diagnostics(name, &peeled.warnings);
    diagnostics.extend(local_availability_diagnostics(&unit, session.config.target, name));
    if !session.config.target.supports_resource_identity() {
        diagnostics.extend(resource_identity_diagnostics(
            &unit.hir,
            &unit.types,
            &unit.interner,
            &unit.resolver,
            &unit.provider_units,
            name,
        ));
    }
    if carriage == CarriageSource::Carried && !unit.provider_units.is_empty() {
        diagnostics.extend(provider_availability_diagnostics(
            &unit.hir,
            &unit.interner,
            &unit.provider_units,
            session.config.target,
            name,
        ));
    }
    if super::check_peeled_faber_version(session, peeled, name, &mut diagnostics).is_err()
        || super::resolve_peeled_edition(session, peeled, name, &mut diagnostics).is_err()
        || super::resolve_peeled_lex_pack(session, peeled, &mut diagnostics).is_err()
    {
        return Err(diagnostics);
    }
    let omit = collect_lane_policy_diagnostics(
        &unit.radix_lanes,
        Some(&unit.hir),
        session.config.target,
        name,
        &mut diagnostics,
        unit.cli_program.as_ref(),
    );
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    if let Err(errors) = qualify_for_target(&mut unit, &session.config, name, "") {
        diagnostics.extend(errors);
        if diagnostics.iter().any(Diagnostic::is_error) {
            return Err(diagnostics);
        }
    }
    let is_rust_target = session.config.target == Target::HirRust;
    if carriage == CarriageSource::Carried
        && !unit.provider_units.is_empty()
        && let Err(errors) =
            super::qualify::qualify_provider_units_for_target(&unit.provider_units, &session.config, is_rust_target)
    {
        diagnostics.extend(errors);
        if diagnostics.iter().any(Diagnostic::is_error) {
            return Err(diagnostics);
        }
    }
    if !omit.is_empty() {
        unit.hir.items.retain(|item| !omit.contains(&item.def_id));
    }
    if is_rust_target && let Err(errors) = crate::semantic::qualify_rust_borrow(&unit.hir, &unit.resolver, &unit.types)
    {
        diagnostics.extend(
            errors
                .iter()
                .map(|error| Diagnostic::from_semantic_error(name, "", error)),
        );
    }
    diagnostics.extend(nucleum_orphan_diagnostics(&unit, name, "", admissions));
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    unit.diagnostics.extend(diagnostics);
    Ok(unit)
}
