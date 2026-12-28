//! External `faber-emit-<name>` plugin discovery, capabilities negotiation, and dispatch.
//!
//! A non-builtin `--target <name>` resolves to an executable named `faber-emit-<name>` found in
//! `~/.faber/emitters` and `PATH`. The executable answers
//! `capabilities` with a versioned JSON descriptor; the descriptor's `input_tiers` decide which
//! `+++ sexp hir|air|mir|lir|kir` sections this route prepares and bundles into one `.fab` document.
//!
//! Unsupported protocol majors, empty or unknown tier lists, missing or mismatched per-tier
//! schema versions, unsupported lowering profiles, absent binaries, and non-zero plugin exits
//! fail closed. Plugin stderr JSON refusal records are rendered through the ordinary
//! `error: ...` diagnostic stream before the exit status; a plugin failure never silently falls
//! back to a builtin target.

use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub(crate) use faber_cli::emitter_protocol::*;

use super::phase_counts;

fn exit_with(status: i32) -> ! {
    std::process::exit(phase_counts::finish_if_active(status))
}

pub(super) fn rational_failure(error: radix_codegen_shared::CodegenError) -> Failure {
    let diagnostic =
        radix::module::diagnostics::Diagnostic::codegen_error(&error.message).with_args(error.args);
    Failure::new(
        faber_cli::exit_status::DATA_ERROR,
        radix::module::diagnostics::render_plain(&diagnostic),
    )
}

fn reject_snapshot(snapshot: radix_types::TypeTableSnapshot, target: &str) -> Result<(), Failure> {
    phase_counts::record_rational_type_table_decode();
    let types = radix_types::TypeTable::from_snapshot(snapshot).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("invalid type arena: {error:?}"),
        )
    })?;
    radix_codegen_shared::reject_rational_route(&types, target, false).map_err(rational_failure)
}

fn reject_provider_rational(
    providers: &std::collections::BTreeMap<
        String,
        radix_hir_fhir::artifact::ProviderCarriageEntryWire,
    >,
    target: &str,
) -> Result<(), Failure> {
    for entry in providers.values() {
        if let radix_hir_fhir::artifact::ProviderCarriageEntryWire::Unit(unit) = entry {
            reject_snapshot(unit.types.clone(), target)?;
            reject_provider_rational(&unit.nested, target)?;
        }
    }
    Ok(())
}

#[cfg(feature = "hir-fhir")]
pub(super) fn reject_hir_artifact_rational(
    artifact: &radix_hir_fhir::HirArtifact,
    target: &str,
) -> Result<(), Failure> {
    phase_counts::record_hir_artifact_validation();
    radix_hir_fhir::validate_hir_artifact(artifact).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("invalid HIR document: {error:?}"),
        )
    })?;
    reject_snapshot(artifact.types.clone(), target)?;
    reject_provider_rational(&artifact.provider_units, target)?;
    Ok(())
}

fn check_preflight_rational(
    caps: &Capabilities,
    hir_negotiated: Option<NegotiatedTier>,
    hir_canonical: bool,
    has_non_hir_tier: bool,
    rational: Option<radix_codegen_shared::CodegenError>,
) -> Result<(), Failure> {
    let Some(error) = rational else {
        return Ok(());
    };
    if let Some(negotiated) = hir_negotiated
        && hir_canonical
    {
        let req = RequiredFeature::new(radix_hir_fhir::FEATURE_RATIONAL_V1);
        caps.check_tier_features(negotiated, &[req])
            .map_err(|diag| Failure::coded(&diag))?;
        if has_non_hir_tier && !caps.supports_rational {
            return Err(rational_failure(error));
        }
        return Ok(());
    }
    if !caps.supports_rational {
        return Err(rational_failure(error));
    }
    Ok(())
}

fn check_canonical_hir_document_features(
    caps: &Capabilities,
    negotiated: NegotiatedTier,
    text: &str,
) -> Result<(), Failure> {
    let split = radix::module::driver::split_frontmatter(text).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("invalid prepared document: {error:?}"),
        )
    })?;
    let section = split
        .hir_section()
        .ok_or_else(|| Failure::new(faber_cli::exit_status::DATA_ERROR, "missing HIR section"))?;
    let header =
        radix_hir_fhir::decode_canonical_header_sexp(section.content).map_err(|error| {
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                format!("invalid canonical HIR document header: {error}"),
            )
        })?;
    let reqs = header
        .requires
        .into_iter()
        .map(RequiredFeature::new)
        .collect::<Vec<_>>();
    caps.check_tier_features(negotiated, &reqs)
        .map_err(|diag| Failure::coded(&diag))
}

#[cfg(feature = "mir-clif")]
#[cfg_attr(not(feature = "lir"), expect(unused_variables))]
fn document_has_main_entry(document: &str) -> bool {
    #[cfg(feature = "lir")]
    {
        if let Ok(split) = radix::module::driver::split_frontmatter(document)
            && let Some(section) = split.lir_section()
            && let Ok(decoded) = radix_lir::sexp::decode_with_header(section.content)
        {
            return decoded
                .program
                .entries
                .iter()
                .any(|entry| entry.kind == radix_lir::EntryKind::Main);
        }
    }
    true
}

#[cfg_attr(not(feature = "lir"), expect(unused_variables))]
fn check_canonical_lir_document_features(
    caps: &Capabilities,
    negotiated: NegotiatedTier,
    text: &str,
) -> Result<(), Failure> {
    let split = radix::module::driver::split_frontmatter(text).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("invalid prepared document: {error:?}"),
        )
    })?;
    let section = split
        .lir_section()
        .ok_or_else(|| Failure::new(faber_cli::exit_status::DATA_ERROR, "missing LIR section"))?;
    #[cfg(feature = "lir")]
    {
        let header = radix_lir::sexp::decode_header(section.content).map_err(|error| {
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                format!("invalid canonical LIR document header: {error}"),
            )
        })?;
        if header.family != radix_lir::sexp::WireFamily::Canonical {
            return Err(Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                "expected canonical LIR `(format 1) (requires (...))` header",
            ));
        }
        let reqs = header
            .requires
            .into_iter()
            .map(RequiredFeature::new)
            .collect::<Vec<_>>();
        caps.check_tier_features(negotiated, &reqs)
            .map_err(|diag| Failure::coded(&diag))
    }
    #[cfg(not(feature = "lir"))]
    {
        Err(Failure::new(
            faber_cli::exit_status::UNAVAILABLE,
            "external lir tier preparation is unavailable",
        ))
    }
}

pub(super) fn reject_document_rational(
    tier: Tier,
    text: &str,
    target: &str,
) -> Result<(), Failure> {
    use radix_mir::visit::MirVisitor;
    let split = radix::module::driver::split_frontmatter(text).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("invalid prepared document: {error:?}"),
        )
    })?;
    match tier {
        Tier::Hir => {
            let section = split.hir_section().ok_or_else(|| {
                Failure::new(faber_cli::exit_status::DATA_ERROR, "missing HIR section")
            })?;
            phase_counts::record_hir_document_decode();
            let artifact = radix_hir_fhir::decode_sexp(section.content).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::DATA_ERROR,
                    format!("invalid HIR document: {error:?}"),
                )
            })?;
            reject_snapshot(artifact.types, target)?;
            reject_provider_rational(&artifact.provider_units, target)?;
        }
        Tier::Mir => {
            let section = split.mir_section().ok_or_else(|| {
                Failure::new(faber_cli::exit_status::DATA_ERROR, "missing MIR section")
            })?;
            struct RationalVisitor(bool);
            impl MirVisitor for RationalVisitor {
                fn visit_operand(&mut self, operand: &radix_mir::MirOperand) {
                    if matches!(
                        operand,
                        radix_mir::MirOperand::Constant(radix_mir::MirConstant::Rational { .. })
                    ) {
                        self.0 = true;
                    }
                    radix_mir::visit::walk_operand(self, operand);
                }
                fn visit_terminator(&mut self, term: &radix_mir::MirTerminator) {
                    if let radix_mir::MirTerminatorKind::Switch { cases, .. } = &term.kind {
                        self.0 |= cases.iter().any(|case| {
                            matches!(case.value, radix_mir::MirConstant::Rational { .. })
                        });
                    }
                    radix_mir::visit::walk_terminator(self, term);
                }
            }
            let mut visitor = RationalVisitor(false);
            phase_counts::record_mir_document_decode();
            if let Ok(validated) =
                radix_mir::sexp::serde_codec::decode_self_contained(section.content)
            {
                radix_codegen_shared::reject_rational_route(
                    &validated.validation().types,
                    target,
                    false,
                )
                .map_err(rational_failure)?;
                let layouts = &validated.validation().layouts;
                let mut index = 0;
                while let Some(layout) = layouts.layout(radix_mir::MirLayoutId(index)) {
                    use radix_mir::layout::{
                        MirDeviceViewElement, MirLayoutKind as K, MirScalarLayout as S,
                    };
                    visitor.0 |= match layout.kind {
                        K::Scalar(s) => s == S::Rational,
                        K::Aggregate(a) => a.element == Some(S::Rational),
                        K::DeviceVector(v) => v.element == S::Rational,
                        K::DeviceMatrix(m) => m.element == S::Rational,
                        K::Atomic(a) => a.element == S::Rational,
                        K::DeviceView(v) => match v.element {
                            MirDeviceViewElement::Scalar(s) => s == S::Rational,
                            MirDeviceViewElement::Vector(v) => v.element == S::Rational,
                            _ => false,
                        },
                        _ => false,
                    };
                    index += 1;
                }
                visitor.visit_program(validated.program());
            } else {
                // Schema 2 carries only the program; its decoder rejects unknown fields,
                // so malformed arena-bearing documents cannot bypass the arena checks.
                phase_counts::record_mir_document_decode();
                let program = radix_mir::sexp::serde_codec::decode_document(section.content)
                    .map_err(|error| {
                        Failure::new(
                            faber_cli::exit_status::DATA_ERROR,
                            format!("invalid MIR document: {error:?}"),
                        )
                    })?;
                visitor.visit_program(&program);
            }
            if visitor.0 {
                return Err(rational_failure(
                    radix_codegen_shared::rational_target_unsupported(target),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Discover all available emitters (development overrides, in-process registered emitters, and
/// disk plugins), keeping the highest-precedence provider per target name to match `discover()`.
pub(crate) fn discover_all() -> Vec<Discovered> {
    let mut found = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    if let Some(dev_dir) = development_links_dir() {
        for item in discover_all_in(&[dev_dir]) {
            if seen.insert(item.name.clone()) {
                found.push(item);
            }
        }
    }
    for name in faber_emitter_api::registered_targets() {
        if !allows_linked_target(name)
            || !valid_name(name)
            || is_builtin_target(name)
            || !seen.insert(name.to_owned())
        {
            continue;
        }
        found.push(Discovered {
            name: name.to_owned(),
            path: in_process_path(name),
        });
    }
    for item in discover_all_in(&search_dirs()) {
        if seen.insert(item.name.clone()) {
            found.push(item);
        }
    }
    found
}

fn discover_all_in(dirs: &[PathBuf]) -> Vec<Discovered> {
    let mut found = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !is_executable(&path) {
                continue;
            }
            let Some(file) = path.file_name().and_then(OsStr::to_str) else {
                continue;
            };
            let Some(name) = file.strip_prefix("faber-emit-") else {
                continue;
            };
            #[cfg(windows)]
            let name = name
                .get(..name.len().saturating_sub(4))
                .filter(|_| {
                    name.get(name.len().saturating_sub(4)..)
                        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".exe"))
                })
                .unwrap_or(name);
            if !valid_name(name) || is_builtin_target(name) || seen.contains(name) {
                continue;
            }
            // Use precisely the executable that dispatch would select, including Windows suffix
            // and directory precedence, regardless of directory enumeration order.
            let Ok(selected) = discover_in(name, dirs) else {
                continue;
            };
            seen.insert(name.to_owned());
            found.push(Discovered {
                name: name.to_owned(),
                path: selected,
            });
        }
    }
    found
}

/// One tier-preparation request handed to a [`PrepareTier`] hook.
#[derive(Clone, Copy)]
pub(crate) struct TierInput<'a> {
    /// File or package path, or `-` for the stdin document captured by the caller.
    pub input: &'a str,
    /// Source bytes captured from stdin when `input` is `-`.
    pub stdin: Option<&'a [u8]>,
    /// KIR target profile spelling; only ever set for the KIR tier.
    pub kir_profile: Option<&'a str>,
    /// Require a closed AIR module and lexical record tuples.
    pub standalone_air: bool,
    pub emit_library: bool,
    /// Whether host float arithmetic should be widened for HIR.
    pub host_float_widen: bool,
    /// Whether Canonical HIR `format 1` encoding was negotiated.
    pub hir_canonical: bool,
    /// Whether Canonical LIR `format 1` encoding was negotiated.
    pub lir_canonical: bool,
    pub mir_arena: bool,
    /// Optional explicit source locale forwarded to LIR preparation.
    pub locale: Option<&'a str>,
}

/// Hook that produces one tier's `+++ sexp <tier>` document.
///
/// Production uses this binary's builtin emit route; tests inject canned documents.
pub(crate) type PrepareTier<'a> = dyn Fn(Tier, &TierInput<'_>) -> Result<String, Failure> + 'a;

fn prepare_external_tier(
    target: &str,
    tier: Tier,
    request: &TierInput<'_>,
    library_home: Option<&Path>,
) -> Result<String, Failure> {
    #[cfg(feature = "lir")]
    if canonical_external_target(target) == "wasm32" && tier == Tier::Lir {
        let program = super::emit_lir::prepare_sealed_lir_program(
            request.input,
            request.stdin,
            library_home,
            request.locale,
            request.lir_canonical,
            true,
        )?;
        return Ok(if request.lir_canonical {
            radix_lir::sexp::format_section_canonical(&program)
        } else {
            radix_lir::sexp::format_section(&program)
        });
    }
    #[cfg(not(feature = "lir"))]
    let _ = target;
    spawn_prepare(tier, request, library_home)
}

/// Prepare one tier through this binary's builtin emit route.
fn spawn_prepare(
    tier: Tier,
    request: &TierInput<'_>,
    library_home: Option<&Path>,
) -> Result<String, Failure> {
    if request.emit_library && (tier != Tier::Air || !request.standalone_air) {
        return Err(Failure::new(
            faber_cli::exit_status::USAGE,
            "--library requires a standalone AIR tier",
        ));
    }
    let exe = std::env::current_exe()
        .map_err(|error| format!("cannot locate the faber executable: {error}"))?;
    let mut command = Command::new(exe);
    command.env_remove(phase_counts::ENV_VAR);
    command.args(["emit", "--target", tier.document_target()]);
    if tier == Tier::Air && request.standalone_air {
        command.arg("--internal-standalone-air");
        if request.emit_library {
            command.arg("--library");
        }
    }
    if tier == Tier::Hir && request.hir_canonical {
        command.arg("--internal-hir-canonical");
    } else if tier == Tier::Hir && request.host_float_widen {
        command.arg("--internal-hir-host-float-widen");
    }
    if tier == Tier::Lir && request.lir_canonical {
        command.arg("--internal-lir-canonical");
    }
    if let Some(locale) = request.locale {
        command.args(["--locale", locale]);
    }
    if tier == Tier::Mir && request.mir_arena {
        command.arg("--internal-mir-arena");
    }
    if tier == Tier::Kir {
        let Some(profile) = request.kir_profile else {
            return Err(format!(
                "the {} tier requires a `--kir-target` profile",
                tier.spelling()
            )
            .into());
        };
        command.args(["--kir-target", profile]);
    }
    if let Some(home) = library_home {
        command.arg("--library-home").arg(home);
    }
    command.arg(request.input);
    phase_counts::record_prepare_subprocess();
    let output = match request.stdin {
        Some(bytes) => {
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = command
                .spawn()
                .map_err(|error| format!("cannot prepare {} tier: {error}", tier.spelling()))?;
            let mut pipe = child
                .stdin
                .take()
                .ok_or_else(|| "tier stdin unavailable".to_owned())?;
            let bytes = bytes.to_vec();
            let writer = std::thread::spawn(move || pipe.write_all(&bytes));
            let output = child
                .wait_with_output()
                .map_err(|error| format!("cannot prepare {} tier: {error}", tier.spelling()))?;
            let written = writer
                .join()
                .map_err(|_| "tier stdin writer failed".to_owned())?;
            if output.status.success() {
                written.map_err(|error| {
                    format!("cannot feed the {} tier: {error}", tier.spelling())
                })?;
            }
            output
        }
        None => command
            .output()
            .map_err(|error| format!("cannot prepare {} tier: {error}", tier.spelling()))?,
    };
    // Preserve warnings and diagnostics even when preparation succeeds.
    std::io::stderr()
        .write_all(&output.stderr)
        .map_err(|error| format!("cannot write preparation diagnostics: {error}"))?;
    if !output.status.success() {
        let status = child_failure_status(output.status);
        return Err(Failure::new(
            status,
            format!(
                "preparing the {} tier failed ({})",
                tier.spelling(),
                output.status
            ),
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|_| Failure::from(format!("prepared {} tier is not UTF-8", tier.spelling())))
}

fn should_retain_preflight_package(
    canonical: &str,
    input: &str,
    stdin: Option<&[u8]>,
    package: bool,
) -> bool {
    package
        || (canonical == "sexp" && input != "-")
        || (input != "-"
            && stdin.is_none()
            && discover(canonical)
                .ok()
                .and_then(|path| in_process_emitter(&path))
                .is_some_and(|emitter| emitter.supports_sealed_ir()))
}

/// Prepare every requested tier, bundle them, invoke the plugin, and reproduce its refusal.
///
/// Plugin stderr is rendered even on success; a structured refusal or non-zero exit fails before
/// publishing stdout. Successful stdout is returned to the caller's sink.
pub(crate) fn emit(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    library_home: Option<&Path>,
    package: bool,
    emit_library: bool,
    cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) -> Result<(), Failure> {
    let canonical = canonical_external_target(target);
    let air_library = emit_library && canonical == "stablehlo" && !package;
    let retain_package = should_retain_preflight_package(canonical, input, stdin, package);
    let deferred_preflight = match cache_mode {
        Some(radix::program::ir_cache::CacheControlMode::Enabled)
            if super::ir_cache_driver::is_v1_route_candidate(
                canonical,
                package,
                emit_library,
                false,
                stdin.is_some(),
                false,
            ) =>
        {
            Some(radix::program::ir_cache::PackageRouteKind::Emit)
        }
        Some(radix::program::ir_cache::CacheControlMode::Bypass) => {
            phase_counts::record_ir_cache_miss("bypassed");
            None
        }
        _ => None,
    };
    let preflight = if deferred_preflight.is_some() {
        PreflightResult {
            rational: None,
            package: None,
        }
    } else {
        preflight_external_input(
            canonical,
            input,
            stdin,
            library_home,
            air_library,
            retain_package,
        )?
    };
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin,
            output,
            build_dir: None,
            cache: false,
            package,
            emit_library,
            asm: false,
            library_home,
            rational: preflight.rational,
            preflight_package: preflight.package,
            deferred_preflight,
            cache_mode,
            program_requires: &[],
            with_tests: false,
            locale: None,
            release: false,
            sealed_ir_eligible: true,
            destination: if output.is_some() {
                OutputDestination::SingleFile
            } else {
                OutputDestination::Stdout
            },
        },
        Tier::preparation_available,
        &|tier, request| prepare_external_tier(target, tier, request, library_home),
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_with_tests(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    out_dir: Option<&Path>,
    destination: OutputDestination,
    library_home: Option<&Path>,
    package: bool,
    emit_library: bool,
    asm: bool,
    with_tests: bool,
    locale: Option<&str>,
    cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) -> Result<(), Failure> {
    let canonical = canonical_external_target(target);
    let air_library = emit_library && canonical == "stablehlo" && !package;
    let retain_package = should_retain_preflight_package(canonical, input, stdin, package);
    let cache_mode = if asm { None } else { cache_mode };
    let deferred_preflight = match cache_mode {
        Some(radix::program::ir_cache::CacheControlMode::Enabled)
            if super::ir_cache_driver::is_v1_route_candidate(
                canonical,
                package,
                emit_library,
                false,
                stdin.is_some(),
                with_tests,
            ) =>
        {
            Some(radix::program::ir_cache::PackageRouteKind::Emit)
        }
        Some(radix::program::ir_cache::CacheControlMode::Bypass) => {
            phase_counts::record_ir_cache_miss("bypassed");
            None
        }
        Some(radix::program::ir_cache::CacheControlMode::Enabled) if with_tests => {
            phase_counts::record_ir_cache_miss("with_tests_bypassed");
            None
        }
        _ => None,
    };
    let preflight = if deferred_preflight.is_some() || with_tests {
        PreflightResult {
            rational: None,
            package: None,
        }
    } else {
        preflight_external_input_with_locale(
            canonical,
            input,
            stdin,
            library_home,
            air_library,
            retain_package,
            locale,
        )?
    };
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin,
            output,
            build_dir: out_dir,
            cache: false,
            package,
            emit_library,
            asm,
            library_home,
            rational: preflight.rational,
            preflight_package: preflight.package,
            deferred_preflight,
            cache_mode,
            program_requires: &[],
            with_tests: with_tests,
            locale,
            release: false,
            sealed_ir_eligible: true,
            destination,
        },
        Tier::preparation_available,
        &|tier, request| prepare_external_tier(target, tier, request, library_home),
    )
}

/// [`emit`] with injected tier preparation, so tests can drive the full discovery, handshake,
/// bundling, and invocation path independently of which builtin preparations are compiled.
#[cfg(test)]
pub(crate) fn emit_with(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    emit_with_mode_checked(
        target,
        input,
        stdin,
        output,
        None,
        false,
        None,
        None,
        |_| true,
        prepare,
    )
}

/// Refresh an external plugin's declared in-file `.fab` cache section in place.
pub(crate) fn emit_cache(
    target: &str,
    input: &str,
    library_home: Option<&Path>,
) -> Result<(), Failure> {
    let preflight = preflight_external_input(
        canonical_external_target(target),
        input,
        None,
        library_home,
        false,
        false,
    )?;
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin: None,
            output: None,
            build_dir: None,
            cache: true,
            package: false,
            emit_library: false,
            asm: false,
            library_home,
            rational: preflight.rational,
            preflight_package: None,
            deferred_preflight: None,
            cache_mode: None,
            program_requires: &[],
            with_tests: false,
            locale: None,
            release: false,
            sealed_ir_eligible: false,
            destination: OutputDestination::Stdout,
        },
        Tier::preparation_available,
        &|tier, request| spawn_prepare(tier, request, library_home),
    )
}

/// [`emit_cache`] with injected tier preparation for tests.
#[cfg(test)]
pub(crate) fn emit_cache_with(
    target: &str,
    input: &str,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin: None,
            output: None,
            build_dir: None,
            cache: true,
            package: false,
            emit_library: false,
            asm: false,
            library_home: None,
            rational: None,
            preflight_package: None,
            deferred_preflight: None,
            cache_mode: None,
            program_requires: &[],
            with_tests: false,
            locale: None,
            release: false,
            sealed_ir_eligible: false,
            destination: OutputDestination::Stdout,
        },
        |_| true,
        prepare,
    )
}

#[allow(clippy::struct_excessive_bools)] // WHY: each bool is an independent CLI request flag.
struct EmitRequest<'a> {
    target: &'a str,
    input: &'a str,
    stdin: Option<&'a [u8]>,
    output: Option<&'a Path>,
    build_dir: Option<&'a Path>,
    cache: bool,
    package: bool,
    emit_library: bool,
    asm: bool,
    library_home: Option<&'a Path>,
    rational: Option<radix_codegen_shared::CodegenError>,
    preflight_package: Option<super::emitter_package::AnalyzedPreflightPackage>,
    deferred_preflight: Option<radix::program::ir_cache::PackageRouteKind>,
    cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
    program_requires: &'a [(Tier, &'a [RequiredFeature])],
    with_tests: bool,
    locale: Option<&'a str>,
    release: bool,
    sealed_ir_eligible: bool,
    destination: OutputDestination,
}

struct PreparedCacheTarget {
    path: PathBuf,
    source: String,
    stamp: String,
    section: CacheSection,
}

fn prepare_cache_target(
    target: &str,
    input: &str,
    cache_section: Option<CacheSection>,
    library_home: Option<&Path>,
) -> Result<PreparedCacheTarget, Failure> {
    let Some(section) = cache_section else {
        return Err(Failure::new(
            faber_cli::exit_status::UNAVAILABLE,
            format!("plugin `{target}` does not support `--cache`"),
        ));
    };
    let path = PathBuf::from(input);
    let source = std::fs::read_to_string(&path).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::NO_INPUT,
            format!("cannot read `{}`: {error}", path.display()),
        )
    })?;
    let split = radix::module::driver::split_frontmatter(&source).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("{}: {error}", path.display()),
        )
    })?;
    if !split.has_program {
        return Err(Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            "`emit --cache` requires a `.fab` file with an authored program section",
        ));
    }
    let stamp = match section {
        CacheSection::LeanModel => {
            // Mirror portable HIR freshness: toml header + body + imported-interface digests.
            // Locale (and other emit-facing metadata) live in the toml header; import-interface
            // changes must invalidate the stamp even when the authored body is unchanged.
            let toml_header = split.frontmatter_text.unwrap_or("");
            let body = radix::module::driver::body_after_lean_model_splice(&source, &split);
            let digests = lean_model_import_digests(&path, library_home)?;
            radix::module::driver::portable_lean_freshness_stamp(toml_header, &body, &digests)
        }
    };
    Ok(PreparedCacheTarget {
        path,
        source,
        stamp,
        section,
    })
}

/// Resolve the direct imported-interface digests the Lean-model freshness stamp needs.
///
/// Uses the same package analysis path that produces `portable_hir_import_digests` for HIR
/// cache writing, under the portable `HirFhir` posture (backend qualification can otherwise
/// specialize or prune HIR before digests are taken). An incomplete digest list cannot prove
/// freshness, so `--cache` fails closed when analysis cannot establish digests for a unit that
/// depends on imports. Builds without `hir-fhir` refuse `--cache` rather than writing
/// header+body-only stamps.
fn lean_model_import_digests(
    path: &Path,
    library_home: Option<&Path>,
) -> Result<Vec<String>, Failure> {
    #[cfg(feature = "hir-fhir")]
    {
        // Match emitter_package::prepare: analyze in the portable, target-neutral posture.
        let mut config = faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir);
        if let Some(home) = library_home {
            config = config.with_library_home(faber_cli::package::absolutize_path(home));
        }
        // Forced source analysis installs the freshness contract so
        // `portable_hir_import_digests` is populated (automatic selection leaves it `None`).
        let package = phase_counts::measure_cache_target(|| {
            radix::program::analyze::analyze_package_forced_source(
                &config,
                path,
                &faber_cli::package::faber_analysis_seams(),
            )
        })
        .map_err(|diagnostics| {
            let rendered = diagnostics
                .iter()
                .map(radix::module::diagnostics::render_plain)
                .collect::<Vec<_>>()
                .join("\n");
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                format!(
                    "cannot resolve imported interfaces for Lean freshness stamp on `{}`: {rendered}",
                    path.display()
                ),
            )
        })?;
        let entry = package.entry.as_ref().ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                format!(
                    "cannot resolve imported interfaces for Lean freshness stamp on `{}`: missing entry unit",
                    path.display()
                ),
            )
        })?;
        let node = package.nodes.get(entry).ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                format!(
                    "cannot resolve imported interfaces for Lean freshness stamp on `{}`: missing entry analysis",
                    path.display()
                ),
            )
        })?;
        match &node.portable_hir_import_digests {
            Some(digests) => Ok(digests.clone()),
            None => {
                // Import-free units leave digests as Some([]); None means the freshness
                // contract could not be established (unproven imports).
                Err(Failure::new(
                    faber_cli::exit_status::DATA_ERROR,
                    format!(
                        "cannot prove Lean freshness for `{}`: imported-interface digests are incomplete",
                        path.display()
                    ),
                ))
            }
        }
    }
    #[cfg(not(feature = "hir-fhir"))]
    {
        Err(Failure::new(
            faber_cli::exit_status::UNAVAILABLE,
            format!(
                "cannot resolve imported interfaces for Lean freshness stamp on `{}`: hir-fhir support is required",
                path.display()
            ),
        ))
    }
}

fn write_cache_target(target: &PreparedCacheTarget, stdout: &[u8]) -> Result<(), Failure> {
    let payload = std::str::from_utf8(stdout).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("plugin `--cache` output is not valid UTF-8: {error}"),
        )
    })?;
    let spliced = match target.section {
        CacheSection::LeanModel => radix::module::driver::splice_lean_model_section(
            &target.source,
            Some(&target.stamp),
            payload,
        ),
    }
    .map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!(
                "cannot splice cached section into `{}`: {error}",
                target.path.display()
            ),
        )
    })?;
    std::fs::write(&target.path, spliced.as_bytes()).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot write `{}`: {error}", target.path.display()),
        )
    })?;
    phase_counts::record_persisted_write();
    Ok(())
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn emit_with_mode(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    build_dir: Option<&Path>,
    package: bool,
    library_home: Option<&Path>,
    tier_available: fn(Tier) -> bool,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    emit_with_mode_checked(
        target,
        input,
        stdin,
        output,
        build_dir,
        package,
        library_home,
        None,
        tier_available,
        prepare,
    )
}

/// [`emit`] with injected tier preparation and explicit per-tier `requires` feature tags.
#[cfg(all(test, feature = "private-tests"))]
pub(crate) fn emit_with_requirements(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    program_requires: &[(Tier, &[RequiredFeature])],
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin,
            output,
            build_dir: None,
            cache: false,
            package: false,
            emit_library: false,
            asm: false,
            library_home: None,
            rational: None,
            preflight_package: None,
            deferred_preflight: None,
            cache_mode: None,
            program_requires,
            with_tests: false,
            locale: None,
            release: false,
            sealed_ir_eligible: false,
            destination: if output.is_some() {
                OutputDestination::SingleFile
            } else {
                OutputDestination::Stdout
            },
        },
        |_| true,
        prepare,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn emit_with_mode_checked(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    output: Option<&Path>,
    build_dir: Option<&Path>,
    package: bool,
    library_home: Option<&Path>,
    rational: Option<radix_codegen_shared::CodegenError>,
    tier_available: fn(Tier) -> bool,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    emit_with_options(
        EmitRequest {
            target,
            input,
            stdin,
            output,
            build_dir,
            cache: false,
            package,
            emit_library: false,
            asm: false,
            library_home,
            rational,
            preflight_package: None,
            deferred_preflight: None,
            cache_mode: None,
            program_requires: &[],
            with_tests: false,
            locale: None,
            release: false,
            sealed_ir_eligible: false,
            destination: if build_dir.is_some() {
                OutputDestination::BundleDir
            } else if output.is_some() {
                OutputDestination::SingleFile
            } else {
                OutputDestination::Stdout
            },
        },
        tier_available,
        prepare,
    )
}

struct PreflightResult {
    rational: Option<radix_codegen_shared::CodegenError>,
    package: Option<super::emitter_package::AnalyzedPreflightPackage>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TestInputShape {
    is_package: bool,
    has_multiple_units: bool,
    entryless_library: bool,
    test_only: bool,
}

fn classify_test_input(
    input: &str,
    package: bool,
    emit_library: bool,
) -> Result<TestInputShape, Failure> {
    if input == "-" {
        return Err(Failure::new(
            faber_cli::exit_status::USAGE,
            "`--with-tests` requires a file or package path, not stdin",
        ));
    }
    let path = Path::new(input);
    if package {
        let entryless_library = if emit_library {
            true
        } else {
            match faber_cli::package::discover_package(path) {
                Ok(spec) if spec.manifest_backed && !spec.explicit_file_input => {
                    faber_cli::package::read_manifest(&spec.package_root.join("faber.toml"))
                        .is_ok_and(|manifest| {
                            manifest.build.kind == "lib" && manifest.paths.entry.is_none()
                        })
                }
                _ => false,
            }
        };
        return Ok(TestInputShape {
            is_package: true,
            has_multiple_units: true,
            entryless_library,
            test_only: false,
        });
    }
    if radix::program::source_files::is_proba_source_path(path) {
        return Ok(TestInputShape {
            is_package: false,
            has_multiple_units: false,
            entryless_library: emit_library,
            test_only: true,
        });
    }
    let source = std::fs::read_to_string(path).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::NO_INPUT,
            format!("cannot read `{}`: {error}", path.display()),
        )
    })?;
    let split = radix::module::driver::split_frontmatter(&source).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            format!("{}: {error}", path.display()),
        )
    })?;
    let test_only = split.is_test_only();
    let has_multiple_units = !test_only && split.test.is_some();
    Ok(TestInputShape {
        is_package: false,
        has_multiple_units,
        entryless_library: emit_library,
        test_only,
    })
}

fn preflight_external_input_for_tests(
    target: &str,
    input: &str,
    library_home: Option<&Path>,
    retain_package: bool,
) -> Result<PreflightResult, Failure> {
    let path = faber_cli::package::absolutize_path(Path::new(input));
    let config = super::emitter_package::package_analysis_config(&path, library_home);
    let config_key = retain_package.then(|| {
        super::emitter_package::PreflightPackageConfigKey::from_config_for_mode(
            &path,
            &config,
            super::emitter_package::LocaleLoaderKind::EmbeddedProduct,
            false,
            true,
        )
    });
    let (package, library_cache) = phase_counts::measure_preflight(|| {
        radix::program::analyze::analyze_package_for_tests_retaining_library_cache(
            &config,
            &path,
            None,
            &faber_cli::package::faber_analysis_seams(),
        )
    })
    .map_err(|diagnostics| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            diagnostics
                .iter()
                .map(radix::module::diagnostics::render_plain)
                .collect::<Vec<_>>()
                .join("\n"),
        )
    })?;
    let plugin = format!("faber-emit-{target}");
    let canonical = radix::module::codegen::Target::ALL
        .iter()
        .find(|candidate| candidate.external_emitter_plugin() == Some(plugin.as_str()))
        .map_or(target, |candidate| candidate.as_str());
    radix::program::analyze::preflight_external_emitter(&package, canonical, &plugin).map_err(
        |error| {
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                radix::module::diagnostics::render_plain(&error),
            )
        },
    )?;
    use radix::module::codegen::input::CodegenAnalysis;
    let rational = package
        .nodes
        .values()
        .find_map(|node| node.analysis.reject_rational_route(target, false).err());
    let reusable = config_key
        .filter(|_| {
            !super::emitter_package::internal_ablation_disabled(
                "FABER_INTERNAL_DISABLE_PREFLIGHT_REUSE",
            )
        })
        .map(|key| {
            super::emitter_package::AnalyzedPreflightPackage::new(key, package, library_cache)
        });
    Ok(PreflightResult {
        rational,
        package: reusable,
    })
}

fn manifest_allowlist_for(caps: &Capabilities) -> Vec<&str> {
    caps.test_emission
        .as_ref()
        .filter(|tests| tests.supported)
        .map(|tests| {
            tests
                .manifest_filenames
                .iter()
                .map(String::as_str)
                .collect()
        })
        .unwrap_or_default()
}

fn preflight_external_input(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    library_home: Option<&Path>,
    air_library: bool,
    retain_package: bool,
) -> Result<PreflightResult, Failure> {
    preflight_external_input_with_locale(
        target,
        input,
        stdin,
        library_home,
        air_library,
        retain_package,
        None,
    )
}

fn preflight_external_input_with_locale(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    library_home: Option<&Path>,
    air_library: bool,
    retain_package: bool,
    locale: Option<&str>,
) -> Result<PreflightResult, Failure> {
    preflight_external_input_with_policy_digest(
        target,
        input,
        stdin,
        library_home,
        air_library,
        retain_package,
        locale,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn preflight_external_input_with_policy_digest(
    target: &str,
    input: &str,
    stdin: Option<&[u8]>,
    library_home: Option<&Path>,
    air_library: bool,
    retain_package: bool,
    locale: Option<&str>,
    #[cfg_attr(not(feature = "hir-fhir"), allow(unused_variables))] template_policy_digest: Option<
        radix::program::ir_cache::Sha256Hex,
    >,
) -> Result<PreflightResult, Failure> {
    let staged = if let Some(bytes) = stdin {
        use std::io::Write as _;
        let mut file = tempfile::Builder::new()
            .suffix(".fab")
            .tempfile()
            .map_err(|e| Failure::new(faber_cli::exit_status::DATA_ERROR, e.to_string()))?;
        file.write_all(bytes)
            .map_err(|e| Failure::new(faber_cli::exit_status::DATA_ERROR, e.to_string()))?;
        Some(file)
    } else {
        None
    };
    let path = staged.as_ref().map_or_else(
        || faber_cli::package::absolutize_path(Path::new(input)),
        |file| file.path().to_path_buf(),
    );
    let reuse_eligible = retain_package && staged.is_none() && !air_library && locale.is_none();
    let config = if reuse_eligible {
        super::emitter_package::package_analysis_config(&path, library_home)
    } else {
        let mut config = faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir);
        if let Some(home) = library_home {
            config = config.with_library_home(faber_cli::package::absolutize_path(home));
        }
        if let Some(locale_name) = locale {
            let input_list = vec![input.to_owned()];
            match faber_cli::package::locale_pack_for_emit_with_diagnostic(
                &input_list,
                Some(locale_name),
            ) {
                Ok(Some(pack)) => config = config.with_resolved_locale_pack(pack),
                Ok(None) => {}
                Err(diagnostic) => {
                    return Err(Failure::new(
                        faber_cli::exit_status::DATA_ERROR,
                        radix::module::diagnostics::render_plain(&diagnostic),
                    ));
                }
            }
        }
        if staged.is_some() {
            let cwd = std::env::current_dir()
                .map_err(|e| Failure::new(faber_cli::exit_status::DATA_ERROR, e.to_string()))?;
            config.import_base_override = Some((path.clone(), cwd));
        }
        config
    };
    let config_key = reuse_eligible.then(|| {
        super::emitter_package::PreflightPackageConfigKey::from_config(
            &path,
            &config,
            super::emitter_package::LocaleLoaderKind::EmbeddedProduct,
            false,
        )
    });
    // Without a typed arena admission cannot be established; never invoke a plugin.
    #[cfg(feature = "hir-fhir")]
    let (package, library_cache, captured_skip, captured_comptime, captured_template_deps) =
        if reuse_eligible
            && let Some(pkg_id) = super::ir_cache_driver::package_instance_id_for_input(&path)
        {
            phase_counts::measure_preflight(|| {
                radix::program::analyze::analyze_package_capturing_skip_comptime_and_template_deps(
                    &config,
                    &path,
                    &faber_cli::package::faber_analysis_seams(),
                    &pkg_id,
                    template_policy_digest,
                )
            })
            .map_err(|diagnostics| {
                Failure::new(
                    faber_cli::exit_status::DATA_ERROR,
                    diagnostics
                        .iter()
                        .map(radix::module::diagnostics::render_plain)
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
            })?
        } else {
            let (pkg, cache) = phase_counts::measure_preflight(|| {
                radix::program::analyze::analyze_package_retaining_library_cache(
                    &config,
                    &path,
                    &faber_cli::package::faber_analysis_seams(),
                )
            })
            .map_err(|diagnostics| {
                Failure::new(
                    faber_cli::exit_status::DATA_ERROR,
                    diagnostics
                        .iter()
                        .map(radix::module::diagnostics::render_plain)
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
            })?;
            (pkg, cache, None, std::collections::BTreeMap::new(), None)
        };
    #[cfg(not(feature = "hir-fhir"))]
    let (package, library_cache) = phase_counts::measure_preflight(|| {
        radix::program::analyze::analyze_package_retaining_library_cache(
            &config,
            &path,
            &faber_cli::package::faber_analysis_seams(),
        )
    })
    .map_err(|diagnostics| {
        Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            diagnostics
                .iter()
                .map(radix::module::diagnostics::render_plain)
                .collect::<Vec<_>>()
                .join("\n"),
        )
    })?;
    // The standalone AIR library projection checks its dense exported type table.
    // Whole-package arena gates would also reject types used only by omitted host code.
    if air_library {
        return Ok(PreflightResult {
            rational: None,
            package: None,
        });
    }
    let plugin = format!("faber-emit-{target}");
    let canonical = radix::module::codegen::Target::ALL
        .iter()
        .find(|candidate| candidate.external_emitter_plugin() == Some(plugin.as_str()))
        .map_or(target, |candidate| candidate.as_str());
    radix::program::analyze::preflight_external_emitter(&package, canonical, &plugin).map_err(
        |error| {
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                radix::module::diagnostics::render_plain(&error),
            )
        },
    )?;
    use radix::module::codegen::input::CodegenAnalysis;
    let rational = package
        .nodes
        .values()
        .find_map(|node| node.analysis.reject_rational_route(target, false).err());
    let reusable = config_key
        .filter(|_| {
            !super::emitter_package::internal_ablation_disabled(
                "FABER_INTERNAL_DISABLE_PREFLIGHT_REUSE",
            )
        })
        .map(|key| {
            let preflight =
                super::emitter_package::AnalyzedPreflightPackage::new(key, package, library_cache);
            #[cfg(feature = "hir-fhir")]
            let preflight = preflight
                .with_frontend_skip_package(captured_skip)
                .with_comptime_reads(captured_comptime)
                .with_template_deps(captured_template_deps);
            preflight
        });
    Ok(PreflightResult {
        rational,
        package: reusable,
    })
}

fn emit_with_options(
    request: EmitRequest<'_>,
    tier_available: fn(Tier) -> bool,
    prepare: &PrepareTier<'_>,
) -> Result<(), Failure> {
    let artifact = emit_with_artifact(request, tier_available, prepare, false)?;
    if let Some(path) = artifact.path {
        writeln!(std::io::stdout(), "{}", path.display()).map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot write build output: {error}"),
            )
        })?;
    }
    Ok(())
}

#[cfg(feature = "hir-fhir")]
struct PendingOutputPublish {
    cache_root: PathBuf,
    output_key: super::ir_cache_output::EmittedOutputKey,
    wasm_rel_name: String,
}

struct EmitArtifact {
    path: Option<PathBuf>,
    #[cfg(feature = "hir-fhir")]
    browser_materialized: bool,
    #[cfg(feature = "hir-fhir")]
    pending_output_publish: Option<PendingOutputPublish>,
}

impl EmitArtifact {
    fn plain(path: Option<PathBuf>) -> Self {
        Self {
            path,
            #[cfg(feature = "hir-fhir")]
            browser_materialized: false,
            #[cfg(feature = "hir-fhir")]
            pending_output_publish: None,
        }
    }
}

fn is_host_linked_for_target(caps: &Capabilities, target: &str) -> bool {
    caps.is_host_linked_object_emitter()
        || (target == "llvm"
            && !caps.distinct_build_verb
            && caps.input_tiers.iter().any(|req| req.tier == Tier::Lir))
}

fn frontmatter_locale_from_source(source: &str) -> Option<String> {
    let split = radix::module::driver::split_frontmatter(source).ok()?;
    let text = split.frontmatter_text?;
    let parsed = radix::module::driver::parse_file_frontmatter(text).ok()?;
    parsed
        .locale()
        .map(str::trim)
        .filter(|locale| !locale.is_empty())
        .map(str::to_owned)
}

fn resolve_llvm_display_tokens(
    input: &str,
    stdin: Option<&[u8]>,
    cli_locale: Option<&str>,
) -> radix::module::runtime_contract::display_tokens::DisplayTokens {
    let path = Path::new(input);
    let load_pack = |locale_id: Option<&str>| {
        if input == "-" {
            let id = locale_id.unwrap_or("en");
            faber_cli::package::embedded_conversion_locale_pack(id).ok()
        } else if let Some(id) = locale_id {
            faber_cli::package::load_locale_pack_for_input(path, Some(id))
                .ok()
                .flatten()
                .or_else(|| faber_cli::package::embedded_conversion_locale_pack(id).ok())
        } else {
            faber_cli::package::load_locale_pack_for_input(path, None)
                .ok()
                .flatten()
                .or_else(|| faber_cli::package::embedded_conversion_locale_pack("en").ok())
        }
    };
    let effective_pack = if let Some(explicit) = cli_locale
        .map(str::trim)
        .filter(|locale| !locale.is_empty())
    {
        load_pack(Some(explicit))
    } else {
        // Priority: manifest [locale] locale > source frontmatter > default "en".
        let manifest_locale = if input != "-" {
            faber_cli::package::discover_package(path)
                .ok()
                .and_then(|spec| {
                    if !spec.manifest_backed {
                        return None;
                    }
                    faber_cli::package::read_manifest(&spec.package_root.join("faber.toml"))
                        .ok()
                        .and_then(|manifest| {
                            manifest
                                .locale
                                .locale
                                .as_deref()
                                .map(str::trim)
                                .filter(|locale| !locale.is_empty())
                                .map(str::to_owned)
                        })
                })
        } else {
            None
        };
        if let Some(id) = manifest_locale {
            load_pack(Some(&id))
        } else {
            let fm_locale = if input == "-" {
                stdin
                    .and_then(|bytes| std::str::from_utf8(bytes).ok())
                    .and_then(frontmatter_locale_from_source)
            } else if path.is_file() {
                std::fs::read_to_string(path)
                    .ok()
                    .and_then(|source| frontmatter_locale_from_source(&source))
            } else {
                faber_cli::package::discover_package(path)
                    .ok()
                    .and_then(|spec| std::fs::read_to_string(&spec.entry).ok())
                    .and_then(|source| frontmatter_locale_from_source(&source))
            };
            match fm_locale {
                Some(id) => load_pack(Some(&id)),
                None => load_pack(None),
            }
        }
    };
    effective_pack
        .as_ref()
        .map(radix::module::runtime_contract::display_tokens_from_pack)
        .unwrap_or_else(
            || radix::module::runtime_contract::display_tokens::DisplayTokens {
                true_: "true".to_owned(),
                false_: "false".to_owned(),
                none: "none".to_owned(),
                tuple: "tuple".to_owned(),
            },
        )
}

fn emit_with_artifact(
    request: EmitRequest<'_>,
    tier_available: fn(Tier) -> bool,
    prepare: &PrepareTier<'_>,
    runnable: bool,
) -> Result<EmitArtifact, Failure> {
    let EmitRequest {
        target,
        input,
        stdin,
        output,
        build_dir,
        cache,
        package,
        emit_library,
        asm,
        library_home,
        rational,
        preflight_package,
        deferred_preflight,
        cache_mode,
        program_requires,
        with_tests,
        locale,
        release,
        sealed_ir_eligible,
        destination,
    } = request;
    let target = canonical_external_target(target);
    if asm && (!matches!(target, "isa" | "llvm") || build_dir.is_some() || cache || with_tests) {
        return Err(Failure::new(
            faber_cli::exit_status::USAGE,
            "--asm requires ISA or LLVM emission to stdout or a file",
        ));
    }
    let llvm_config = (target == "llvm")
        .then(|| faber_cli::package::resolve_llvm_target_config(Path::new(input)));
    let path = discover(target)
        .map_err(|message| Failure::new(faber_cli::exit_status::UNAVAILABLE, message))?;
    phase_counts::record_plugin_capability_probe();
    let caps = capabilities(&path, target)?;
    let (test_shape, negotiated_test) = if with_tests {
        if !caps.supports_tests() {
            let negotiated = caps.check_test_emission(TestEmissionRequest {
                is_package: package,
                has_multiple_units: false,
                entryless_library: emit_library,
                test_only: false,
                requested_layout: None,
                destination,
            })?;
            (None, Some(negotiated))
        } else {
            let shape = classify_test_input(input, package, emit_library)?;
            let negotiated = caps.check_test_emission(TestEmissionRequest {
                is_package: shape.is_package,
                has_multiple_units: shape.has_multiple_units,
                entryless_library: shape.entryless_library,
                test_only: shape.test_only,
                requested_layout: None,
                destination,
            })?;
            (Some(shape), Some(negotiated))
        }
    } else {
        (None, None)
    };
    let allow_entryless_bundle = test_shape.is_some_and(|s| s.entryless_library || s.test_only);
    let dispatch_package = package
        || negotiated_test.is_some_and(|n| n.input_transport == InputTransport::PackageEnvelope);
    if emit_library
        && !(caps.supports_emit_library && build_dir.is_none())
        && !(caps.standalone_air && !package)
        && !(with_tests && test_shape.is_some_and(|s| s.entryless_library))
    {
        return Err(Failure::new(
            faber_cli::exit_status::USAGE,
            "--library is not supported for this target",
        ));
    }
    let llvm_host_linked_build =
        build_dir.is_some() && target == "llvm" && is_host_linked_for_target(&caps, target);
    let (extension, negotiated_tiers) = caps.check_dispatch_negotiated(
        dispatch_package,
        build_dir.is_some() && !llvm_host_linked_build,
        tier_available,
        HostTierSupport::current,
        program_requires,
    )?;
    let extension = if llvm_host_linked_build {
        Some(caps.build_extension().ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::CONFIG,
                "plugin build requires a safe output_extension",
            )
        })?)
    } else {
        extension
    };
    if runnable {
        caps.check_host_run(package, tier_available)?;
    }
    let host_isa_triple = if build_dir.is_some() && is_host_linked_for_target(&caps, target) {
        #[cfg(feature = "mir-clif")]
        {
            let triple_res = if target == "llvm" {
                faber_cli::package::host_llvm_target_triple()
            } else {
                faber_cli::package::host_isa_target_triple()
            };
            Some(triple_res.map_err(|diag| {
                Failure::new(
                    faber_cli::exit_status::UNAVAILABLE,
                    radix::module::diagnostics::render_plain(&diag),
                )
            })?)
        }
        #[cfg(not(feature = "mir-clif"))]
        {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "host-owned native linking requires the `mir-clif` feature",
            ));
        }
    } else {
        None
    };
    let (rational, mut preflight_package) = if with_tests {
        let pre = preflight_external_input_for_tests(
            target,
            input,
            library_home,
            dispatch_package && caps.input_tiers.iter().any(|r| r.tier != Tier::Kir),
        )?;
        (pre.rational, pre.package)
    } else {
        (rational, preflight_package)
    };
    let hir_negotiated = negotiated_tiers
        .iter()
        .find(|entry| entry.tier == Tier::Hir)
        .copied();
    let hir_canonical = matches!(
        hir_negotiated,
        Some(NegotiatedTier {
            family: WireFamily::Canonical,
            ..
        })
    );
    let lir_negotiated = negotiated_tiers
        .iter()
        .find(|entry| entry.tier == Tier::Lir)
        .copied();
    let lir_canonical = matches!(
        lir_negotiated,
        Some(NegotiatedTier {
            family: WireFamily::Canonical,
            ..
        })
    );
    let has_non_hir_tier = caps.input_tiers.iter().any(|req| req.tier != Tier::Hir);
    let hir_supports_rational = if hir_canonical {
        caps.input_tiers
            .iter()
            .find(|req| req.tier == Tier::Hir)
            .is_some_and(|req| req.supports_feature(radix_hir_fhir::FEATURE_RATIONAL_V1))
    } else {
        caps.supports_rational
    };
    // Only substitute the HIR tier's `rational-v1` feature flag for the package-wide
    // `supports_rational` flag on HIR-only canonical packages; multi-tier transitional
    // descriptors (e.g. canonical HIR + legacy MIR) must keep legacy rational gating
    // for every non-HIR tier.
    let package_supports_rational = if hir_canonical && !has_non_hir_tier {
        hir_supports_rational
    } else {
        caps.supports_rational
    };
    check_preflight_rational(
        &caps,
        hir_negotiated,
        hir_canonical,
        has_non_hir_tier,
        rational,
    )?;
    let cache_target = if cache {
        Some(prepare_cache_target(
            target,
            input,
            caps.cache_section,
            library_home,
        )?)
    } else {
        None
    };
    let mut build_stem: Option<String> = None;
    let build_output = if let Some((dir, extension)) = build_dir.zip(extension) {
        let input_path = Path::new(input);
        let package_spec = if package {
            Some(
                faber_cli::package::discover_package(input_path).map_err(|diagnostic| {
                    let status = if diagnostic.issue() == Some("package_path_missing") {
                        faber_cli::exit_status::NO_INPUT
                    } else {
                        faber_cli::exit_status::DATA_ERROR
                    };
                    Failure::new(
                        status,
                        radix::module::diagnostics::render_plain(&diagnostic),
                    )
                })?,
            )
        } else {
            None
        };
        let entryless_library = if let Some(spec) = &package_spec {
            if spec.manifest_backed && !spec.explicit_file_input {
                let manifest =
                    faber_cli::package::read_manifest(&spec.package_root.join("faber.toml"))
                        .map_err(|diagnostic| {
                            Failure::new(
                                faber_cli::exit_status::DATA_ERROR,
                                radix::module::diagnostics::render_plain(&diagnostic),
                            )
                        })?;
                manifest.build.kind == "lib" && manifest.paths.entry.is_none()
            } else {
                false
            }
        } else {
            false
        };
        if runnable && entryless_library {
            return Err(Failure::new(
                faber_cli::exit_status::USAGE,
                "entryless libraries cannot be run",
            ));
        }
        let extension = if entryless_library {
            match caps
                .library_output_extension
                .as_deref()
                .and_then(safe_extension)
                .filter(|extension| !extension.is_empty())
            {
                Some(lib_ext) => lib_ext,
                None if with_tests => extension,
                None => {
                    return Err(Failure::new(
                        faber_cli::exit_status::UNAVAILABLE,
                        "plugin does not support entryless library builds",
                    ));
                }
            }
        } else {
            extension
        };
        let stem = match &package_spec {
            Some(spec) => spec.package_root.file_name(),
            None => input_path.file_stem(),
        }
        .filter(|stem| !stem.is_empty())
        .ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::USAGE,
                "build requires a named input file",
            )
        })?;
        let mut output_name = stem.to_os_string();
        if host_isa_triple.is_some() {
            build_stem = Some(stem.to_string_lossy().into_owned());
        } else if !extension.is_empty() {
            output_name.push(".");
            output_name.push(extension);
        }
        let path = dir.join(output_name);
        check_build_collision(&path, input_path)?;
        if let Some(spec) = package_spec {
            check_build_collision(&path, &spec.entry)?;
            if spec.manifest_backed {
                check_build_collision(&path, &spec.package_root.join("faber.toml"))?;
            }
        }
        Some(path)
    } else {
        None
    };
    let output = build_output.as_deref().or(output);
    let prior_bundle_owner = build_dir.is_some_and(|dir| {
        caps.package_files_v1
            && caps.supports_tests()
            && dir.join(format!(".faber-{target}-modules.json")).exists()
    });
    let files = match negotiated_test {
        Some(negotiated) => negotiated.use_bundle_verb,
        None => build_dir.is_some() && caps.package_files_v1 && (package || prior_bundle_owner),
    };
    // Whole-program LIR packages lower all linked modules into one `+++ sexp lir` document
    // via the single-document tier-preparation path instead of per-module HIR/MIR transport.
    let linked_lir = caps.input_tiers.iter().any(|r| r.tier == Tier::Lir)
        && caps
            .input_tiers
            .iter()
            .all(|r| matches!(r.tier, Tier::Lir | Tier::Kir));
    if target == "wasm32" && (!linked_lir || files) {
        return Err(Failure::new(
            faber_cli::exit_status::UNAVAILABLE,
            "wasm32 requires whole-program LIR, optionally accompanied by KIR",
        ));
    }
    let whole_program_lir_package = dispatch_package && !files && linked_lir;
    // Racket path inputs can import Norma providers even without a manifest.
    // Preserve the source stem for builds while transporting the resolved graph.
    let per_module_package = (dispatch_package || files || (target == "sexp" && input != "-"))
        && !whole_program_lir_package
        && caps.input_tiers.iter().any(|r| r.tier != Tier::Kir);
    phase_counts::set_package_mode(per_module_package || whole_program_lir_package);
    let verb = radix_codegen_shared::emitter_operation::verb(
        build_dir.is_some(),
        caps.distinct_build_verb,
    );
    let verb = if files { "build-files" } else { verb };
    let browser_output = if per_module_package && target == "wasm" && build_output.is_some() {
        let spec = faber_cli::package::discover_package(Path::new(input))
            .map_err(|diag| Failure::unsupported(&diag))?;
        if spec.manifest_backed {
            let manifest = faber_cli::package::read_manifest(&spec.package_root.join("faber.toml"))
                .map_err(|diag| Failure::unsupported(&diag))?;
            build_dir
                .filter(|_| wasm_browser_enabled(&manifest))
                .map(|dir| dir.join("browser.mjs"))
        } else {
            None
        }
    } else {
        None
    };
    #[cfg(feature = "hir-fhir")]
    let output_cache_context =
        deferred_preflight
            .filter(|_| per_module_package)
            .and_then(|route| {
                let emitter_sha256 = super::ir_cache_output::compute_emitter_sha256(&path).ok()?;
                let entry_file_name = build_output
                    .as_deref()
                    .and_then(Path::file_name)
                    .and_then(OsStr::to_str)
                    .map(str::to_owned);
                let options = super::ir_cache_output::OutputTargetOptions {
                    target: target.to_owned(),
                    route,
                    verb: verb.to_owned(),
                    files_bundle: files,
                    runnable,
                    output_extension: extension.unwrap_or_default().to_owned(),
                    emit_library,
                    browser_glue: browser_output.is_some(),
                    entry_file_name,
                    experimental_bfab: super::experimental_bfab::enabled(),
                    with_tests,
                };
                Some((emitter_sha256, options))
            });
    enum PackageTransport {
        #[cfg_attr(not(any(feature = "hir-fhir", feature = "run")), allow(dead_code))]
        Cold(tempfile::TempDir),
        #[cfg(feature = "hir-fhir")]
        Pinned(super::ir_cache_transport::PinnedTransportView),
    }
    impl PackageTransport {
        fn dir(&self) -> &Path {
            match self {
                Self::Cold(temp) => temp.path(),
                #[cfg(feature = "hir-fhir")]
                Self::Pinned(view) => view.dir(),
            }
        }
    }
    #[cfg(feature = "hir-fhir")]
    let mut cold_cache_capture: Option<(
        radix::program::ir_cache::PackageRouteKind,
        super::ir_cache_driver::PreparedCacheCapture,
    )> = None;
    #[cfg(feature = "hir-fhir")]
    let mut l2_output_publish_target: Option<(
        radix::program::ir_cache::ExactPackageKey,
        PathBuf,
    )> = None;
    #[cfg(feature = "hir-fhir")]
    let sealed_hir_package_eligible = per_module_package
        && sealed_ir_eligible
        && !cache
        && !with_tests
        && deferred_preflight.is_none()
        && in_process_emitter(&path).is_some_and(|emitter| emitter.supports_sealed_ir())
        && caps.input_tiers.len() == 1
        && caps.input_tiers[0].tier == Tier::Hir;
    #[cfg(not(feature = "hir-fhir"))]
    let sealed_hir_package_eligible = false;
    #[cfg(any(feature = "hir-fhir", feature = "run"))]
    let package_transport = if per_module_package && !sealed_hir_package_eligible {
        #[cfg(feature = "hir-fhir")]
        let (exact_hit, deferred_frontend_skip, deferred_preflight_package, deferred_pre_snapshot) =
            if let Some(route) = deferred_preflight.filter(|_| !hir_canonical) {
                phase_counts::set_ir_cache_enabled(true);
                let output_lookup =
                    output_cache_context
                        .as_ref()
                        .map(|(emitter_sha256, options)| {
                            super::ir_cache_driver::OutputCacheLookup {
                                emitter_sha256,
                                options,
                            }
                        });
                match super::ir_cache_driver::try_serve_exact_hit_or_output(
                    &super::ir_cache_driver::ExactHitContext {
                        input,
                        target,
                        route,
                        package_mode: per_module_package,
                        caps: &caps,
                        library_home,
                        build_output: build_output.as_deref(),
                        browser_output: browser_output.as_deref(),
                    },
                    output_lookup.as_ref(),
                ) {
                    super::ir_cache_driver::ExactHitOrOutput::OutputHit {
                        verified,
                        rendered_diagnostics,
                    } => {
                        if let Some(dir) = build_dir {
                            let manifest_allowlist = manifest_allowlist_for(&caps);
                            let materialized =
                                super::ir_cache_output::materialize_build_output_with_options(
                                    &verified,
                                    dir,
                                    target,
                                    extension.unwrap_or_default(),
                                    super::emitter_files::PublishOptions {
                                        allowed_manifests: &manifest_allowlist,
                                        allow_entryless: allow_entryless_bundle,
                                    },
                                )?;
                            for line in &rendered_diagnostics {
                                eprintln!("{line}");
                            }
                            phase_counts::record_ir_cache_hit();
                            return Ok(EmitArtifact {
                                path: materialized,
                                browser_materialized: browser_output.is_some(),
                                pending_output_publish: None,
                            });
                        }
                        super::ir_cache_output::materialize_emit_output(&verified, output)?;
                        for line in &rendered_diagnostics {
                            eprintln!("{line}");
                        }
                        phase_counts::record_ir_cache_hit();
                        return Ok(EmitArtifact::plain(None));
                    }
                    super::ir_cache_driver::ExactHitOrOutput::TransportHit {
                        view,
                        exact_key,
                        package_root,
                        rendered_diagnostics,
                    } => {
                        for line in &rendered_diagnostics {
                            eprintln!("{line}");
                        }
                        phase_counts::record_ir_cache_hit();
                        l2_output_publish_target = Some((exact_key, package_root));
                        (Some(PackageTransport::Pinned(view)), None, None, None)
                    }
                    super::ir_cache_driver::ExactHitOrOutput::Collision(failure)
                    | super::ir_cache_driver::ExactHitOrOutput::DiagnosticFailure(failure) => {
                        return Err(failure);
                    }
                    super::ir_cache_driver::ExactHitOrOutput::Miss { reason } => {
                        phase_counts::record_ir_cache_miss(reason);
                        let pre = if caps.package_omit_local_providers
                            && super::ir_cache_driver::is_hir_only_capabilities(&caps)
                        {
                            super::ir_cache_driver::snapshot_pre_prepare(
                                input,
                                route,
                                &caps,
                                library_home,
                            )
                        } else {
                            None
                        };
                        let skip_attempt = if !super::experimental_bfab::enabled()
                            && caps.package_omit_local_providers
                            && super::ir_cache_driver::is_hir_only_capabilities(&caps)
                        {
                            super::ir_cache_driver::try_analyze_with_frontend_skip_after_exact_miss(
                                &super::ir_cache_driver::ExactHitContext {
                                    input,
                                    target,
                                    route,
                                    package_mode: per_module_package,
                                    caps: &caps,
                                    library_home,
                                    build_output: build_output.as_deref(),
                                    browser_output: browser_output.as_deref(),
                                },
                            )?
                        } else {
                            super::ir_cache_driver::FrontendSkipLookup::Fallback {
                                reason: "ineligible for frontend skip".to_owned(),
                            }
                        };
                        match skip_attempt {
                            super::ir_cache_driver::FrontendSkipLookup::Hit(pinned_skip) => {
                                for line in &pinned_skip.replayed_diagnostics {
                                    eprintln!("{line}");
                                }
                                (None, Some(pinned_skip), None, pre)
                            }
                            super::ir_cache_driver::FrontendSkipLookup::Fallback { reason } => {
                                phase_counts::record_ir_cache_frontend_skip_fallback(reason);
                                let policy_digest = pre
                                    .as_ref()
                                    .and_then(|snap| snap.initial_policy.compute_digest().ok());
                                let deferred = preflight_external_input_with_policy_digest(
                                    target,
                                    input,
                                    stdin,
                                    library_home,
                                    false,
                                    true,
                                    locale,
                                    policy_digest,
                                )?;
                                check_preflight_rational(
                                    &caps,
                                    hir_negotiated,
                                    hir_canonical,
                                    has_non_hir_tier,
                                    deferred.rational,
                                )?;
                                (None, None, deferred.package, pre)
                            }
                        }
                    }
                }
            } else {
                (None, None, None, None)
            };
        #[cfg(not(feature = "hir-fhir"))]
        let (exact_hit, deferred_preflight_package): (
            Option<PackageTransport>,
            Option<super::emitter_package::AnalyzedPreflightPackage>,
        ) = {
            if deferred_preflight.is_some() {
                let deferred =
                    preflight_external_input(target, input, stdin, library_home, false, true)?;
                if !caps.supports_rational
                    && let Some(error) = deferred.rational
                {
                    return Err(rational_failure(error));
                }
                (None, deferred.package)
            } else {
                (None, None)
            }
        };
        if let Some(hit) = exact_hit {
            Some(hit)
        } else {
            let effective_preflight_package =
                deferred_preflight_package.or_else(|| preflight_package.take());
            let requests = |tier| caps.input_tiers.iter().any(|request| request.tier == tier);
            let kir = if requests(Tier::Kir) {
                Some(prepare(
                    Tier::Kir,
                    &TierInput {
                        input,
                        stdin: None,
                        host_float_widen: false,
                        hir_canonical: false,
                        lir_canonical: false,
                        standalone_air: false,
                        emit_library: false,
                        mir_arena: false,
                        kir_profile: caps.kir_profile(),
                        locale: None,
                    },
                )?)
            } else {
                None
            };
            let carriage = if caps.package_omit_local_providers {
                super::emitter_package::PackageProviderCarriage::OmitLocalDocuments
            } else {
                super::emitter_package::PackageProviderCarriage::Full
            };
            let hir_only = requests(Tier::Hir) && !requests(Tier::Mir) && !requests(Tier::Kir);
            let bfab_version = if hir_only && super::experimental_bfab::enabled() {
                caps.negotiate_package_bfab_version()
            } else {
                None
            };
            let hir_layout = match (hir_canonical, bfab_version, caps.package_compact_hir) {
                (true, Some(PACKAGE_BFAB_V1), _) => {
                    super::emitter_package::PackageHirLayout::CanonicalBfabV1
                }
                (true, _, true) => super::emitter_package::PackageHirLayout::CanonicalCompact,
                (true, _, false) => super::emitter_package::PackageHirLayout::CanonicalPretty,
                (false, Some(PACKAGE_BFAB_V1), _) => {
                    super::emitter_package::PackageHirLayout::BfabV1
                }
                (false, _, true) => super::emitter_package::PackageHirLayout::Compact,
                (false, _, false) => super::emitter_package::PackageHirLayout::Pretty,
            };
            #[cfg(feature = "hir-fhir")]
            let mut pending_capture = deferred_preflight
                .filter(|_| {
                    !hir_canonical
                        && bfab_version.is_none()
                        && caps.package_omit_local_providers
                        && super::ir_cache_driver::is_hir_only_capabilities(&caps)
                })
                .map(|route| {
                    let mut capture =
                        super::ir_cache_driver::PreparedCacheCapture::empty_placeholder();
                    capture.policy_digest = deferred_pre_snapshot
                        .as_ref()
                        .and_then(|snap| snap.initial_policy.compute_digest().ok());
                    (route, deferred_pre_snapshot, capture)
                });
            #[cfg(feature = "hir-fhir")]
            let mut transport_reuse_session = deferred_preflight
                .filter(|_| !hir_canonical)
                .and_then(|route| {
                    super::ir_cache_driver::TransportReuseSession::open(
                        input,
                        route,
                        &caps,
                        library_home,
                    )
                });
            #[cfg(feature = "hir-fhir")]
            let temp = if with_tests {
                let (temp, _plan) = super::emitter_package::prepare_for_tests_with_preflight(
                    input,
                    library_home,
                    requests(Tier::Hir),
                    caps.host_float_widen,
                    requests(Tier::Mir),
                    kir,
                    build_output.as_deref(),
                    browser_output.as_deref(),
                    caps.library_output_extension.is_some() || allow_entryless_bundle,
                    target,
                    package_supports_rational,
                    carriage,
                    hir_layout,
                    effective_preflight_package,
                    super::emitter_package::TestEmissionPlanOptions::default(),
                )?;
                temp
            } else if let Some(pinned_skip) = deferred_frontend_skip {
                let temp = super::emitter_package::prepare_from_incremental_package(
                    &pinned_skip,
                    caps.host_float_widen,
                    caps.library_output_extension.is_some(),
                    target,
                    package_supports_rational,
                    hir_layout,
                    caps.package_module_digests,
                    pending_capture.as_mut().map(|(_, _, capture)| capture),
                    transport_reuse_session.as_mut(),
                )?;
                drop(pinned_skip);
                temp
            } else {
                super::emitter_package::prepare_with_options_and_preflight_and_cache(
                    input,
                    library_home,
                    requests(Tier::Hir),
                    caps.host_float_widen,
                    requests(Tier::Mir),
                    kir,
                    build_output.as_deref(),
                    browser_output.as_deref(),
                    caps.library_output_extension.is_some(),
                    target,
                    package_supports_rational,
                    carriage,
                    hir_layout,
                    effective_preflight_package,
                    pending_capture.as_mut().map(|(_, _, capture)| capture),
                    transport_reuse_session.as_mut(),
                )?
            };
            #[cfg(not(feature = "hir-fhir"))]
            let temp = if with_tests {
                let (temp, _plan) = super::emitter_package::prepare_for_tests_with_preflight(
                    input,
                    library_home,
                    requests(Tier::Hir),
                    caps.host_float_widen,
                    requests(Tier::Mir),
                    kir,
                    build_output.as_deref(),
                    browser_output.as_deref(),
                    caps.library_output_extension.is_some() || allow_entryless_bundle,
                    target,
                    package_supports_rational,
                    carriage,
                    hir_layout,
                    effective_preflight_package,
                    super::emitter_package::TestEmissionPlanOptions::default(),
                )?;
                temp
            } else {
                super::emitter_package::prepare_with_options_and_preflight_and_cache(
                    input,
                    library_home,
                    requests(Tier::Hir),
                    caps.host_float_widen,
                    requests(Tier::Mir),
                    kir,
                    build_output.as_deref(),
                    browser_output.as_deref(),
                    caps.library_output_extension.is_some(),
                    target,
                    package_supports_rational,
                    carriage,
                    hir_layout,
                    effective_preflight_package,
                )?
            };
            #[cfg(feature = "hir-fhir")]
            drop(transport_reuse_session);
            #[cfg(feature = "hir-fhir")]
            if let Some((route, pre, mut capture)) = pending_capture {
                super::ir_cache_driver::finalize_initial_snapshot(
                    &mut capture,
                    pre.as_ref(),
                    route,
                    &caps,
                );
                cold_cache_capture = Some((route, capture));
            }
            Some(PackageTransport::Cold(temp))
        }
    } else {
        if deferred_preflight.is_some() {
            let deferred =
                preflight_external_input(target, input, stdin, library_home, false, false)?;
            check_preflight_rational(
                &caps,
                hir_negotiated,
                hir_canonical,
                has_non_hir_tier,
                deferred.rational,
            )?;
        }
        None
    };
    #[cfg(not(any(feature = "hir-fhir", feature = "run")))]
    let package_transport: Option<PackageTransport> = {
        if deferred_preflight.is_some() {
            let deferred =
                preflight_external_input(target, input, stdin, library_home, false, false)?;
            check_preflight_rational(
                &caps,
                hir_negotiated,
                hir_canonical,
                has_non_hir_tier,
                deferred.rational,
            )?;
        }
        if per_module_package {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "package preparation is unavailable",
            ));
        }
        None
    };
    #[cfg(any(feature = "hir-fhir", feature = "lir"))]
    enum SealedPreparedIr {
        #[cfg(feature = "hir-fhir")]
        Hir(radix_hir_fhir::HirArtifact),
        #[cfg(feature = "hir-fhir")]
        HirPackage(
            Box<(
                radix_hir_fhir::emitter_package::EmitterPackage,
                Vec<radix_hir_fhir::HirArtifact>,
            )>,
        ),
        #[cfg(feature = "lir")]
        Lir(radix_lir::Program),
    }

    #[cfg(any(feature = "hir-fhir", feature = "lir"))]
    let sealed_ir: Option<SealedPreparedIr> = if sealed_hir_package_eligible {
        #[cfg(feature = "hir-fhir")]
        {
            let carriage = if caps.package_omit_local_providers {
                super::emitter_package::PackageProviderCarriage::OmitLocalDocuments
            } else {
                super::emitter_package::PackageProviderCarriage::Full
            };
            let prepared = super::emitter_package::prepare_sealed_hir_package(
                input,
                library_home,
                !hir_canonical && caps.host_float_widen,
                build_output.as_deref(),
                browser_output.as_deref(),
                caps.library_output_extension.is_some(),
                target,
                package_supports_rational,
                hir_canonical,
                carriage,
                preflight_package.take(),
            )?;
            Some(SealedPreparedIr::HirPackage(Box::new(prepared)))
        }
        #[cfg(not(feature = "hir-fhir"))]
        {
            None
        }
    } else if package_transport.is_none()
        && sealed_ir_eligible
        && !cache
        && in_process_emitter(&path).is_some_and(|emitter| emitter.supports_sealed_ir())
    {
        match caps.input_tiers.as_slice() {
            #[cfg(feature = "hir-fhir")]
            [single] if single.tier == Tier::Hir => {
                let host_float_widen = !hir_canonical && caps.host_float_widen;
                #[cfg(feature = "mir-clif")]
                let reused = if stdin.is_none() && input != "-" && locale.is_none() {
                    super::emitter_package::prepare_sealed_single_hir_from_preflight(
                        input,
                        library_home,
                        host_float_widen,
                        preflight_package.take(),
                    )?
                } else {
                    None
                };
                #[cfg(not(feature = "mir-clif"))]
                let reused: Option<radix_hir_fhir::HirArtifact> = None;
                let artifact = match reused {
                    Some(artifact) => artifact,
                    None => super::emit_hir::prepare_sealed_hir_artifact(
                        input,
                        stdin,
                        library_home,
                        host_float_widen,
                    )?,
                };
                if hir_canonical && let Some(negotiated) = hir_negotiated {
                    let reqs = radix_hir_fhir::compute_required_feature_tags(&artifact)
                        .into_iter()
                        .map(RequiredFeature::new)
                        .collect::<Vec<_>>();
                    caps.check_tier_features(negotiated, &reqs)
                        .map_err(|diag| Failure::coded(&diag))?;
                } else if !caps.supports_rational {
                    reject_hir_artifact_rational(&artifact, target)?;
                }
                Some(SealedPreparedIr::Hir(artifact))
            }
            #[cfg(feature = "lir")]
            [single] if single.tier == Tier::Lir => {
                let program = super::emit_lir::prepare_sealed_lir_program(
                    input,
                    stdin,
                    library_home,
                    locale,
                    lir_canonical,
                    target == "wasm32",
                )?;
                if lir_canonical && let Some(negotiated) = lir_negotiated {
                    let reqs = radix_lir::capability::required_feature_tags(&program)
                        .into_iter()
                        .map(RequiredFeature::new)
                        .collect::<Vec<_>>();
                    caps.check_tier_features(negotiated, &reqs)
                        .map_err(|diag| Failure::coded(&diag))?;
                }
                Some(SealedPreparedIr::Lir(program))
            }
            _ => None,
        }
    } else {
        None
    };

    #[cfg(any(feature = "hir-fhir", feature = "lir"))]
    let need_document = package_transport.is_none() && sealed_ir.is_none();
    #[cfg(not(any(feature = "hir-fhir", feature = "lir")))]
    let need_document = package_transport.is_none();

    let document = if need_document {
        let kir_profile = caps.kir_profile();
        let mut documents = Vec::with_capacity(caps.input_tiers.len());
        for request in &caps.input_tiers {
            let negotiated = negotiated_tiers
                .iter()
                .find(|entry| entry.tier == request.tier)
                .copied();
            let mir_arena = request.tier == Tier::Mir
                && matches!(
                    negotiated,
                    Some(NegotiatedTier {
                        family: WireFamily::Legacy,
                        version: PACKAGE_MIR_SCHEMA,
                        ..
                    })
                );
            let mir_legacy_standalone = request.tier == Tier::Mir
                && matches!(
                    negotiated,
                    Some(NegotiatedTier {
                        family: WireFamily::Legacy,
                        version: MIR_SCHEMA,
                        ..
                    })
                );
            let tier_input = TierInput {
                input,
                stdin,
                standalone_air: request.tier == Tier::Air && caps.standalone_air,
                emit_library: emit_library && request.tier == Tier::Air && caps.standalone_air,
                host_float_widen: request.tier == Tier::Hir
                    && !hir_canonical
                    && caps.host_float_widen,
                hir_canonical: request.tier == Tier::Hir && hir_canonical,
                lir_canonical: request.tier == Tier::Lir && lir_canonical,
                mir_arena,
                kir_profile: if request.tier == Tier::Kir {
                    kir_profile
                } else {
                    None
                },
                locale: if request.tier == Tier::Lir {
                    locale
                } else {
                    None
                },
            };
            let text = prepare(request.tier, &tier_input)?;
            if request.tier == Tier::Hir
                && hir_canonical
                && let Some(negotiated) = hir_negotiated
            {
                check_canonical_hir_document_features(&caps, negotiated, &text)?;
            } else if request.tier == Tier::Lir
                && lir_canonical
                && let Some(negotiated) = lir_negotiated
            {
                check_canonical_lir_document_features(&caps, negotiated, &text)?;
            } else if !caps.supports_rational {
                reject_document_rational(request.tier, &text, target)?;
                // Schema 2 omits type and layout arenas, so its type IDs cannot
                // establish absence of rational. Inspect a companion arena document
                // made from the same input before handing the legacy payload off.
                if mir_legacy_standalone {
                    let arena_input = TierInput {
                        mir_arena: true,
                        ..tier_input
                    };
                    let arena_text = prepare(Tier::Mir, &arena_input)?;
                    let split =
                        radix::module::driver::split_frontmatter(&arena_text).map_err(|error| {
                            Failure::new(
                                faber_cli::exit_status::DATA_ERROR,
                                format!("invalid prepared MIR document: {error:?}"),
                            )
                        })?;
                    let section = split.mir_section().ok_or_else(|| {
                        Failure::new(faber_cli::exit_status::DATA_ERROR, "missing MIR section")
                    })?;
                    phase_counts::record_mir_document_decode();
                    let arena =
                        radix_mir::sexp::serde_codec::decode_self_contained(section.content)
                            .map_err(|error| {
                                Failure::new(
                                    faber_cli::exit_status::DATA_ERROR,
                                    format!("invalid MIR arena document: {error:?}"),
                                )
                            })?;
                    reject_document_rational(Tier::Mir, &arena_text, target)?;
                    let legacy =
                        radix::module::driver::split_frontmatter(&text).map_err(|error| {
                            Failure::new(
                                faber_cli::exit_status::DATA_ERROR,
                                format!("invalid MIR document: {error:?}"),
                            )
                        })?;
                    let legacy = legacy.mir_section().ok_or_else(|| {
                        Failure::new(faber_cli::exit_status::DATA_ERROR, "missing MIR section")
                    })?;
                    phase_counts::record_mir_document_decode();
                    let program = radix_mir::sexp::serde_codec::decode_document(legacy.content)
                        .map_err(|error| {
                            Failure::new(
                                faber_cli::exit_status::DATA_ERROR,
                                format!("invalid MIR document: {error:?}"),
                            )
                        })?;
                    if &program != arena.program() {
                        return Err(Failure::new(
                            faber_cli::exit_status::DATA_ERROR,
                            "MIR arena does not match legacy program",
                        ));
                    }
                }
            }
            documents.push((request.tier, text));
        }
        phase_counts::record_bundle_build();
        bundle(&documents)?
    } else {
        String::new()
    };

    #[cfg(feature = "hir-fhir")]
    let wasm_fragment_session = deferred_preflight
        .filter(|_| {
            cache_mode == Some(radix::program::ir_cache::CacheControlMode::Enabled)
                && caps.package_module_digests
                && input != "-"
        })
        .and_then(|route| {
            let (emitter_sha256, _) = output_cache_context.as_ref()?;
            let input_path = faber_cli::package::absolutize_path(Path::new(input));
            let spec = faber_cli::package::discover_package(&input_path).ok()?;
            let cache_root = super::ir_cache_driver::cache_store_root(&spec.package_root);
            let budget = faber_cli::package::ir_cache_control::resolve_storage_budget_from_env();
            let protected_route = match route {
                radix::program::ir_cache::PackageRouteKind::Build => {
                    radix::program::ir_cache::V2HeadRoute::wasm_build()
                }
                radix::program::ir_cache::PackageRouteKind::Emit => {
                    radix::program::ir_cache::V2HeadRoute::wasm_emit()
                }
                radix::program::ir_cache::PackageRouteKind::Other => {
                    radix::program::ir_cache::V2HeadRoute::default_route()
                }
            };
            super::ir_cache_wasm_fragments::WasmFragmentSession::open(
                &cache_root,
                emitter_sha256.as_str(),
                budget,
                protected_route,
            )
            .map(|session| (emitter_sha256.clone(), session))
        });
    let llvm_cgu_count = llvm_config
        .as_ref()
        .and_then(|cfg| cfg.cgu_count)
        .unwrap_or(1);
    let llvm_thinlto_enabled = build_dir.is_some()
        && target == "llvm"
        && host_isa_triple.is_some()
        && (llvm_cgu_count > 1 || llvm_config.as_ref().and_then(|cfg| cfg.thinlto) == Some(true));
    let llvm_work_out_dir = if llvm_thinlto_enabled {
        Some(tempfile::tempdir().map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot create LLVM CGU bitcode staging directory: {error}"),
            )
        })?)
    } else {
        None
    };
    let llvm_fragment_session = if llvm_thinlto_enabled
        && cache_mode != Some(radix::program::ir_cache::CacheControlMode::Bypass)
        && input != "-"
    {
        (|| {
            let emitter_sha256 = super::ir_cache_llvm_fragments::compute_file_sha256(&path).ok()?;
            let input_path = faber_cli::package::absolutize_path(Path::new(input));
            let spec = faber_cli::package::discover_package(&input_path).ok()?;
            let cache_root = super::ir_cache_driver::cache_store_root(&spec.package_root);
            let budget = faber_cli::package::ir_cache_control::resolve_storage_budget_from_env();
            super::ir_cache_llvm_fragments::LlvmFragmentSession::open(
                &cache_root,
                &emitter_sha256,
                budget,
                radix::program::ir_cache::V2HeadRoute::llvm_build(),
            )
        })()
    } else {
        None
    };
    let llvm_thinlto_cache_dir = llvm_fragment_session
        .as_ref()
        .map(super::ir_cache_llvm_fragments::LlvmFragmentSession::thinlto_cache_dir);
    let llvm_effective_opt = if release {
        "O2".to_owned()
    } else {
        llvm_config
            .as_ref()
            .and_then(|cfg| cfg.opt.clone())
            .unwrap_or_else(|| "none".to_owned())
    };
    let llvm_home_env_val = if target == "llvm" {
        std::env::var_os("LLVM_HOME")
    } else {
        None
    };
    let llvm_home_set = llvm_home_env_val.is_some();
    let (exit_success, exit_code, status_display, stdout, stderr, write_result) =
        if let Some(emitter) = in_process_emitter(&path) {
            phase_counts::record_plugin_launch();
            let emitter_verb = match verb {
                "emit" => faber_emitter_api::EmitterVerb::Emit,
                "build" => faber_emitter_api::EmitterVerb::Build,
                "build-files" => faber_emitter_api::EmitterVerb::BuildFiles,
                other => {
                    return Err(Failure::new(
                        faber_cli::exit_status::USAGE,
                        format!("unsupported emitter verb `{other}`"),
                    ));
                }
            };
            let emitter_input = match &package_transport {
                Some(transport) => faber_emitter_api::EmitterInput::PackageDir(transport.dir()),
                None => {
                    #[cfg(any(feature = "hir-fhir", feature = "lir"))]
                    match &sealed_ir {
                        #[cfg(feature = "hir-fhir")]
                        Some(SealedPreparedIr::Hir(artifact)) => {
                            faber_emitter_api::EmitterInput::SealedIr(artifact)
                        }
                        #[cfg(feature = "hir-fhir")]
                        Some(SealedPreparedIr::HirPackage(package)) => {
                            faber_emitter_api::EmitterInput::SealedIr(&**package)
                        }
                        #[cfg(feature = "lir")]
                        Some(SealedPreparedIr::Lir(program)) => {
                            faber_emitter_api::EmitterInput::SealedIr(program)
                        }
                        None => faber_emitter_api::EmitterInput::Document(&document),
                    }
                    #[cfg(not(any(feature = "hir-fhir", feature = "lir")))]
                    faber_emitter_api::EmitterInput::Document(&document)
                }
            };
            #[cfg(feature = "hir-fhir")]
            let wasm_fragments = wasm_fragment_session.as_ref().map(|(_, session)| {
                faber_emitter_api::WasmFragmentOptions {
                    cache_dir: Some(session.read_dir().to_path_buf()),
                    stage_dir: Some(session.stage_dir().to_path_buf()),
                    max_stage_bytes: session.max_stage_bytes(),
                    stats_file: None,
                }
            });
            #[cfg(not(feature = "hir-fhir"))]
            let wasm_fragments = None;
            let emitter_options = faber_emitter_api::EmitterOptions {
                builtin_norma: target == "rust"
                    && verb == "build"
                    && crate::library::uses_builtin_norma(library_home, Path::new(input)),
                output_format: if asm {
                    faber_emitter_api::OutputFormat::Asm
                } else {
                    faber_emitter_api::OutputFormat::Default
                },
                library: emit_library && caps.supports_emit_library && build_dir.is_none(),
                with_tests: negotiated_test.is_some(),
                arch: host_isa_triple.clone(),
                opt: host_isa_triple.as_ref().map(|_| {
                    if release {
                        faber_emitter_api::OptMode::Basic
                    } else {
                        faber_emitter_api::OptMode::None
                    }
                }),
                wasm_fragments,
                ..faber_emitter_api::EmitterOptions::default()
            };
            let request = faber_emitter_api::EmitterRequest {
                verb: emitter_verb,
                input: emitter_input,
                options: emitter_options,
            };
            match emitter.execute(request) {
                Ok(payload) => (
                    true,
                    Some(0),
                    "exit status: 0".to_owned(),
                    payload.bytes,
                    Vec::new(),
                    Ok(()),
                ),
                Err(err) => {
                    let status = i32::from(err.status());
                    (
                        false,
                        Some(status),
                        format!("exit status: {status}"),
                        Vec::new(),
                        err.to_stderr_bytes(),
                        Ok(()),
                    )
                }
            }
        } else {
            let mut plugin_args: Vec<String> = vec![verb.to_owned()];
            if asm {
                if target == "llvm" {
                    plugin_args.push("--emit=asm".to_owned());
                } else {
                    plugin_args.push("--asm".to_owned());
                }
            }
            if target == "llvm" {
                if let Some(triple) = &host_isa_triple {
                    if let Some(work_dir) = &llvm_work_out_dir {
                        plugin_args.push("--emit=bc".to_owned());
                        plugin_args.push("--thinlto".to_owned());
                        plugin_args.push(format!("--cgu-count={llvm_cgu_count}"));
                        plugin_args.push("--out-dir".to_owned());
                        plugin_args.push(work_dir.path().to_string_lossy().into_owned());
                    } else {
                        plugin_args.push("--emit=o".to_owned());
                    }
                    plugin_args.push("--arch".to_owned());
                    plugin_args.push(triple.clone());
                    plugin_args.push("--opt".to_owned());
                    plugin_args.push(llvm_effective_opt.clone());
                    let tokens = resolve_llvm_display_tokens(input, stdin, locale);
                    plugin_args.push(format!("--token-true={}", tokens.true_));
                    plugin_args.push(format!("--token-false={}", tokens.false_));
                    plugin_args.push(format!("--token-none={}", tokens.none));
                    plugin_args.push(format!("--token-tuple={}", tokens.tuple));
                } else if let Some(cfg) = &llvm_config {
                    if let Some(arch) = &cfg.arch {
                        plugin_args.push("--arch".to_owned());
                        plugin_args.push(arch.clone());
                    }
                    if let Some(opt) = &cfg.opt {
                        plugin_args.push("--opt".to_owned());
                        plugin_args.push(opt.clone());
                    }
                }
                // LLVM_HOME (even empty "") takes precedence over manifest overrides (§4.2).
                if !llvm_home_set && let Some(cfg) = &llvm_config {
                    if let Some(llvm_dir) = &cfg.llvm_dir {
                        plugin_args.push("--llvm-dir".to_owned());
                        plugin_args.push(llvm_dir.clone());
                    }
                    if let Some(clang) = &cfg.clang {
                        plugin_args.push("--clang".to_owned());
                        plugin_args.push(clang.clone());
                    }
                }
            } else if let Some(triple) = &host_isa_triple {
                plugin_args.push("--arch".to_owned());
                plugin_args.push(triple.clone());
                plugin_args.push("--opt".to_owned());
                plugin_args.push(if release { "basic" } else { "none" }.to_owned());
            }
            if emit_library && caps.supports_emit_library && build_dir.is_none() {
                plugin_args.push("--library".to_owned());
            }
            if negotiated_test.is_some() {
                plugin_args.push("--with-tests".to_owned());
            }
            if let Some(transport) = &package_transport {
                plugin_args.push(transport.dir().to_string_lossy().into_owned());
            }
            let mut command = Command::new(&path);
            command.env_remove(phase_counts::ENV_VAR);
            #[cfg(feature = "hir-fhir")]
            if let Some((_, session)) = &wasm_fragment_session {
                command.env(
                    super::ir_cache_wasm_fragments::WASM_FRAGMENT_CACHE_DIR_ENV,
                    session.read_dir(),
                );
                command.env(
                    super::ir_cache_wasm_fragments::WASM_FRAGMENT_STAGE_DIR_ENV,
                    session.stage_dir(),
                );
                command.env(
                    super::ir_cache_wasm_fragments::WASM_FRAGMENT_MAX_STAGE_BYTES_ENV,
                    session.max_stage_bytes().to_string(),
                );
            } else {
                command.env_remove(super::ir_cache_wasm_fragments::WASM_FRAGMENT_CACHE_DIR_ENV);
                command.env_remove(super::ir_cache_wasm_fragments::WASM_FRAGMENT_STAGE_DIR_ENV);
                command
                    .env_remove(super::ir_cache_wasm_fragments::WASM_FRAGMENT_MAX_STAGE_BYTES_ENV);
                command.env_remove("FABER_WASM_FRAGMENT_STATS_FILE");
            }
            if let Some(session) = &llvm_fragment_session {
                command.env(
                    super::ir_cache_llvm_fragments::LLVM_FRAGMENT_CACHE_DIR_ENV,
                    session.read_dir(),
                );
                command.env(
                    super::ir_cache_llvm_fragments::LLVM_FRAGMENT_STAGE_DIR_ENV,
                    session.stage_dir(),
                );
                command.env(
                    super::ir_cache_llvm_fragments::LLVM_FRAGMENT_MAX_STAGE_BYTES_ENV,
                    session.max_stage_bytes().to_string(),
                );
                command.env(
                    super::ir_cache_llvm_fragments::LLVM_PRODUCER_ID_ENV,
                    session.emitter_sha256(),
                );
            } else {
                command.env_remove(super::ir_cache_llvm_fragments::LLVM_FRAGMENT_CACHE_DIR_ENV);
                command.env_remove(super::ir_cache_llvm_fragments::LLVM_FRAGMENT_STAGE_DIR_ENV);
                command
                    .env_remove(super::ir_cache_llvm_fragments::LLVM_FRAGMENT_MAX_STAGE_BYTES_ENV);
                command.env_remove(super::ir_cache_llvm_fragments::LLVM_PRODUCER_ID_ENV);
            }
            command.args(&plugin_args);
            phase_counts::record_plugin_launch();
            let mut child = command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|error| {
                    Failure::new(
                        faber_cli::exit_status::UNAVAILABLE,
                        format!("cannot run `{} {verb}`: {error}", path.display()),
                    )
                })?;
            let plugin_stdout = child.stdout.take();
            let plugin_stderr = child.stderr.take();
            // Drain both output pipes while writing, including when the plugin refuses early.
            let stdout_thread = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
                let mut buffer = Vec::new();
                if let Some(mut pipe) = plugin_stdout {
                    pipe.read_to_end(&mut buffer)?;
                }
                Ok(buffer)
            });
            let stderr_thread = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
                let mut buffer = Vec::new();
                if let Some(mut pipe) = plugin_stderr {
                    pipe.read_to_end(&mut buffer)?;
                }
                Ok(buffer)
            });
            let write_result = match child.stdin.take() {
                Some(mut pipe) => pipe.write_all(document.as_bytes()),
                None => Err(std::io::Error::other("plugin stdin unavailable")),
            };
            let result = child
                .wait()
                .map_err(|error| format!("cannot wait for `{}` {verb}: {error}", path.display()))?;
            let stdout = stdout_thread
                .join()
                .map_err(|_| "plugin stdout reader panicked".to_owned())?
                .map_err(|error| format!("cannot read plugin stdout: {error}"))?;
            let stderr = stderr_thread
                .join()
                .map_err(|_| "plugin stderr reader panicked".to_owned())?
                .map_err(|error| format!("cannot read plugin stderr: {error}"))?;
            (
                result.success(),
                result.code(),
                result.to_string(),
                stdout,
                stderr,
                write_result,
            )
        };
    if let Some(diagnostic) = unsupported_emission(target, exit_code, &stdout, &stderr) {
        return Err(Failure::unsupported(&diagnostic));
    }
    let refused = render_plugin_stderr(&stderr)
        .map_err(|error| format!("cannot write plugin diagnostics: {error}"))?;
    if !exit_success || refused {
        return Err(Failure::new(
            plugin_exit_failure_status(exit_code),
            format!(
                "`{} {verb}` failed with {status_display}{}",
                path.display(),
                if refused { " (plugin refusal)" } else { "" }
            ),
        ));
    }
    write_result.map_err(|error| format!("cannot write the plugin document: {error}"))?;
    #[cfg(feature = "hir-fhir")]
    if let Some((expected_emitter_sha256, session)) = wasm_fragment_session {
        if super::ir_cache_output::compute_emitter_sha256(&path)
            .ok()
            .as_ref()
            == Some(&expected_emitter_sha256)
        {
            drop(session.finish_and_publish());
        } else {
            drop(session);
        }
    }
    if let Some(session) = llvm_fragment_session {
        let current_sha = super::ir_cache_llvm_fragments::compute_file_sha256(&path).ok();
        drop(session.finish_and_publish(current_sha.as_deref()));
    }
    if let Some(dir) = build_dir.filter(|_| files) {
        let manifest_allowlist = manifest_allowlist_for(&caps);
        let published = super::emitter_files::publish_bundle(
            dir,
            target,
            extension.unwrap_or_default(),
            super::emitter_files::PublishOptions {
                allowed_manifests: &manifest_allowlist,
                allow_entryless: allow_entryless_bundle,
            },
            &stdout,
        )
        .map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot publish package: {error}"),
            )
        })?;
        #[cfg(feature = "hir-fhir")]
        {
            let published_ir = if let (
                Some(active_mode @ radix::program::ir_cache::CacheControlMode::Enabled),
                Some((route, capture)),
                Some(transport),
            ) = (
                cache_mode,
                cold_cache_capture.as_ref(),
                package_transport.as_ref(),
            ) {
                super::ir_cache_driver::publish_after_cold_prepare_with_key(
                    transport.dir(),
                    *route,
                    &caps,
                    capture,
                    active_mode,
                )
            } else {
                l2_output_publish_target
            };
            if let (Some((exact_key, package_root)), Some((emitter_sha256, options))) =
                (published_ir, output_cache_context)
                && super::ir_cache_output::compute_emitter_sha256(&path)
                    .ok()
                    .as_ref()
                    == Some(&emitter_sha256)
                && cache_mode.is_some_and(radix::program::ir_cache::CacheControlMode::allows_write)
                && let Ok(output_key) = super::ir_cache_output::EmittedOutputKey::compute(
                    exact_key.derivation_digest,
                    emitter_sha256,
                    options,
                )
            {
                drop(super::ir_cache_output::publish_emitted_output(
                    &super::ir_cache_driver::cache_store_root(&package_root),
                    &output_key,
                    &[],
                    Some(&stdout),
                    None,
                ));
            }
        }
        return Ok(EmitArtifact::plain(published));
    }
    if let Some(cache_target) = &cache_target {
        return write_cache_target(cache_target, &stdout).map(|()| EmitArtifact::plain(None));
    }
    if let (Some(dir), Some(triple), Some(stem)) =
        (build_dir, host_isa_triple.as_deref(), build_stem.as_deref())
    {
        #[cfg(feature = "mir-clif")]
        {
            let has_main_entry = {
                #[cfg(feature = "lir")]
                if let Some(SealedPreparedIr::Lir(program)) = &sealed_ir {
                    program
                        .entries
                        .iter()
                        .any(|entry| entry.kind == radix_lir::EntryKind::Main)
                } else {
                    document_has_main_entry(&document)
                }
                #[cfg(not(feature = "lir"))]
                document_has_main_entry(&document)
            };
            let linker_override = if target == "llvm" {
                super::experimental_bfab::llvm_linker(input)
            } else {
                super::experimental_bfab::isa_linker(input)
            };
            let executable = if let Some(work_dir) = &llvm_work_out_dir {
                let mut bitcodes = std::fs::read_dir(work_dir.path())
                    .map_err(|error| {
                        Failure::new(
                            faber_cli::exit_status::SOFTWARE,
                            format!(
                                "cannot read LLVM CGU bitcode directory `{}`: {error}",
                                work_dir.path().display()
                            ),
                        )
                    })?
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .filter(|p| p.is_file() && p.extension().and_then(OsStr::to_str) == Some("bc"))
                    .collect::<Vec<_>>();
                bitcodes.sort();
                let clang_override = if !llvm_home_set {
                    llvm_config
                        .as_ref()
                        .and_then(|cfg| cfg.clang.as_deref())
                        .map(PathBuf::from)
                } else {
                    None
                };
                let llvm_dir_override = if !llvm_home_set {
                    llvm_config
                        .as_ref()
                        .and_then(|cfg| cfg.llvm_dir.as_deref())
                        .map(PathBuf::from)
                } else {
                    llvm_home_env_val
                        .as_deref()
                        .filter(|v| !v.is_empty())
                        .map(|v| Path::new(v).join("bin"))
                };
                faber_cli::package::link_llvm_thinlto_executable(
                    &faber_cli::package::LlvmThinLtoLinkRequest {
                        bitcodes: &bitcodes,
                        out_dir: dir,
                        stem,
                        target_triple: triple,
                        opt_level: &llvm_effective_opt,
                        has_main_entry,
                        thinlto_cache_dir: llvm_thinlto_cache_dir.as_deref(),
                        clang_override: clang_override.as_deref(),
                        llvm_dir_override: llvm_dir_override.as_deref(),
                        linker_override: linker_override.as_deref(),
                        runtime_archive_override: None,
                    },
                )
            } else {
                faber_cli::package::link_isa_executable_with_entry_and_linker(
                    &stdout,
                    dir,
                    stem,
                    triple,
                    has_main_entry,
                    linker_override.as_deref(),
                )
            }
            .map_err(|diag| {
                let status = faber_cli::exit_status::status_for_diagnostic(&diag);
                Failure::new(status, radix::module::diagnostics::render_plain(&diag))
            })?;
            return Ok(EmitArtifact::plain(Some(executable)));
        }
        #[cfg(not(feature = "mir-clif"))]
        {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                format!(
                    "host-owned native linking for '{stem}' ({triple}) in '{}' requires the `mir-clif` feature",
                    dir.display()
                ),
            ));
        }
    }
    if let Some(output) = output {
        if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot create `{}`: {error}", parent.display()),
                )
            })?;
        }
        if build_output.is_some() {
            // Replace the destination instead of following a symlink or truncating a hard link.
            let parent = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let mut artifact = tempfile::NamedTempFile::new_in(parent).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!(
                        "cannot create build artifact in `{}`: {error}",
                        parent.display()
                    ),
                )
            })?;
            artifact.write_all(&stdout).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot write `{}`: {error}", output.display()),
                )
            })?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                artifact
                    .as_file()
                    .set_permissions(std::fs::Permissions::from_mode(0o700))
                    .map_err(|error| {
                        Failure::new(
                            faber_cli::exit_status::CANT_CREATE,
                            format!("cannot set permissions on `{}`: {error}", output.display()),
                        )
                    })?;
            }
            artifact.persist(output).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot publish `{}`: {error}", output.display()),
                )
            })?;
            phase_counts::record_persisted_write();
        } else {
            std::fs::write(output, &stdout).map_err(|error| {
                Failure::new(
                    faber_cli::exit_status::CANT_CREATE,
                    format!("cannot write `{}`: {error}", output.display()),
                )
            })?;
            phase_counts::record_persisted_write();
        }
    } else {
        std::io::stdout().write_all(&stdout).map_err(|error| {
            Failure::new(
                faber_cli::exit_status::CANT_CREATE,
                format!("cannot write plugin output: {error}"),
            )
        })?;
    }
    #[cfg(feature = "hir-fhir")]
    let pending_output_publish = {
        let published_ir = if let (
            Some(active_mode @ radix::program::ir_cache::CacheControlMode::Enabled),
            Some((route, capture)),
            Some(transport),
        ) = (
            cache_mode,
            cold_cache_capture.as_ref(),
            package_transport.as_ref(),
        ) {
            super::ir_cache_driver::publish_after_cold_prepare_with_key(
                transport.dir(),
                *route,
                &caps,
                capture,
                active_mode,
            )
        } else {
            l2_output_publish_target
        };
        if let (Some((exact_key, package_root)), Some((emitter_sha256, options))) =
            (published_ir, output_cache_context)
            && super::ir_cache_output::compute_emitter_sha256(&path)
                .ok()
                .as_ref()
                == Some(&emitter_sha256)
            && cache_mode.is_some_and(radix::program::ir_cache::CacheControlMode::allows_write)
            && let Ok(output_key) = super::ir_cache_output::EmittedOutputKey::compute(
                exact_key.derivation_digest,
                emitter_sha256,
                options,
            )
        {
            let cache_root = super::ir_cache_driver::cache_store_root(&package_root);
            if browser_output.is_some()
                && let Some(rel_name) = build_output
                    .as_deref()
                    .and_then(Path::file_name)
                    .and_then(OsStr::to_str)
            {
                Some(PendingOutputPublish {
                    cache_root,
                    output_key,
                    wasm_rel_name: rel_name.to_owned(),
                })
            } else {
                let (rel_path, unix_mode) = if let Some(build_path) = build_output.as_deref() {
                    let name = build_path
                        .file_name()
                        .and_then(OsStr::to_str)
                        .unwrap_or("artifact");
                    let mode = if cfg!(unix) { Some(0o700) } else { None };
                    (name, mode)
                } else {
                    ("output", None)
                };
                let entry = super::ir_cache_output::OutputFileInput {
                    rel_path,
                    bytes: &stdout,
                    unix_mode,
                };
                drop(super::ir_cache_output::publish_emitted_output(
                    &cache_root,
                    &output_key,
                    &[entry],
                    None,
                    Some(rel_path),
                ));
                None
            }
        } else {
            None
        }
    };
    Ok(EmitArtifact {
        path: build_output,
        #[cfg(feature = "hir-fhir")]
        browser_materialized: false,
        #[cfg(feature = "hir-fhir")]
        pending_output_publish,
    })
}

/// Reject a destination that refers to a source file. Hard links can safely be replaced
/// (the original source inode is not truncated), but an exact path or symlink alias cannot.
pub(super) fn check_build_collision(output: &Path, source: &Path) -> Result<(), Failure> {
    if output == source
        || std::fs::canonicalize(output).ok().is_some_and(|output| {
            std::fs::canonicalize(source).is_ok_and(|source| output == source)
        })
    {
        return Err(Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            "plugin output would overwrite the input",
        ));
    }
    Ok(())
}

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "canonical_hir_test.rs"]
mod canonical_hir_tests;

#[cfg(test)]
#[path = "emitter_plugin_library_test.rs"]
mod library_tests;

#[cfg(test)]
#[path = "emitter_plugin_test.rs"]
mod tests;

/// Whether a spelling names a builtin `--target` (canonical name or clap alias).
pub(crate) fn is_builtin_target(name: &str) -> bool {
    use clap::ValueEnum;
    crate::cli::FaberCliTarget::from_str(name, true).is_ok()
}

#[path = "emitter_plugin_validate.rs"]
mod validate;

use validate::refuse;

/// Handle `faber emit --target <external>` after ordinary clap parsing.
///
/// `EmitArgs.target` is a free spelling: when it names no builtin target this route owns the
/// request, including its failure exit. Options the external route cannot honor are refused
/// explicitly rather than silently dropped, so a plugin request never loses policy the user
/// asked for.
pub(crate) fn dispatch_emit(
    args: &crate::cli::EmitArgs,
    cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) -> ! {
    super::experimental_bfab::set(args.experimental_bfab);
    let target = &args.target;
    phase_counts::begin_from_env(
        if args.cache { "emit-cache" } else { "emit" },
        canonical_external_target(target),
    );
    validate::validate_emit_args(target, args);
    if args.asm && (args.cache || args.out_dir.is_some() || args.with_tests || args.emit_library) {
        refuse("`--asm` requires ISA emission to stdout or a file");
    }
    let input = args.input.first().map(String::as_str).unwrap_or("-");
    let package = args.routing.package
        || Path::new(input).is_dir()
        || Path::new(input)
            .file_name()
            .is_some_and(|name| name == "faber.toml");
    if package && input == "-" {
        refuse("external package emit requires a path, not stdin");
    }
    let destination =
        match resolve_output_destination(args.output.is_some(), args.out_dir.is_some()) {
            Ok(destination) => destination,
            Err(refusal) => {
                let failure = refusal.into_failure();
                failure.report();
                exit_with(failure.status);
            }
        };
    if args.emit_library && args.cache {
        refuse("`--library` cannot be combined with `--cache`");
    }
    if args.with_tests && args.cache {
        refuse("`--with-tests` cannot be combined with `--cache`");
    }
    if args.out_dir.is_some() && args.cache {
        refuse("`--out-dir` cannot be combined with `--cache`");
    }
    if args.with_tests && input == "-" {
        refuse("`--with-tests` requires a file or package path, not stdin");
    }
    if args.cache {
        if args.output.is_some() {
            refuse(
                "`emit --cache` rewrites the input file in place and cannot be combined with `-o` / `--output`",
            );
        }
        if input == "-" {
            refuse("`emit --cache` requires an authored file path, not stdin");
        }
        if package {
            refuse(
                "`emit --cache` requires a single `.fab` source file, not a directory or manifest",
            );
        }
        if let Err(failure) = emit_cache(target, input, args.library.library_home.as_deref()) {
            failure.report();
            exit_with(failure.status);
        }
        exit_with(0);
    }
    // A `-` input is captured once so every tier preparation sees the same document.
    let stdin_bytes = if input == "-" {
        let mut bytes = Vec::new();
        std::io::stdin()
            .read_to_end(&mut bytes)
            .map_err(|error| format!("cannot read stdin: {error}"))
            .unwrap_or_else(|message| {
                eprintln!("error: {message}");
                exit_with(faber_cli::exit_status::NO_INPUT)
            });
        Some(bytes)
    } else {
        None
    };
    if let Err(failure) = emit_with_tests(
        target,
        input,
        stdin_bytes.as_deref(),
        args.output.as_deref(),
        args.out_dir.as_deref(),
        destination,
        args.library.library_home.as_deref(),
        package,
        args.emit_library,
        args.asm,
        args.with_tests,
        args.source.locale.as_deref(),
        cache_mode,
    ) {
        failure.report();
        exit_with(failure.status);
    }
    // stdout is buffered; an explicit exit must not drop the plugin document tail.
    let flush = std::io::stdout().flush();
    if let Err(error) = flush {
        eprintln!("error: cannot write plugin output: {error}");
        exit_with(faber_cli::exit_status::CANT_CREATE);
    }
    exit_with(0);
}

/// Build a source file or package with an external emitter that advertises support.
pub(crate) fn dispatch_build(
    args: &crate::cli::BuildArgs,
    cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) -> ! {
    super::experimental_bfab::set(args.experimental_bfab);
    super::experimental_bfab::set_isa_linker(args.linker.as_deref());
    phase_counts::begin_from_env(
        "build",
        canonical_external_target(args.target.as_deref().unwrap_or("")),
    );
    let target = validate::validate_build_args(args);
    let package = args.routing.package
        || Path::new(&args.input).is_dir()
        || Path::new(&args.input)
            .file_name()
            .is_some_and(|name| name == "faber.toml");
    let dir = args.out_dir.as_deref().unwrap_or_else(|| Path::new("."));
    let default_dir;
    let dir = if target == "python" && args.out_dir.is_none() && package {
        default_dir = faber_cli::package::discover_package(Path::new(&args.input))
            .unwrap_or_else(|diag| {
                eprintln!("{}", radix::module::diagnostics::render_plain(&diag));
                exit_with(faber_cli::exit_status::DATA_ERROR)
            })
            .package_root
            .join("target/faber/python");
        &default_dir
    } else {
        dir
    };
    let result = external_build_with_options(
        target,
        &args.input,
        dir,
        package,
        args.library.library_home.as_deref(),
        false,
        args.with_tests,
        args.source.locale.as_deref(),
        args.release,
        cache_mode,
    );
    match result {
        Ok(Some(path)) => {
            if let Err(error) = writeln!(std::io::stdout(), "{}", path.display()) {
                eprintln!("error: cannot write build output: {error}");
                exit_with(faber_cli::exit_status::CANT_CREATE);
            }
        }
        Ok(None) => {}
        Err(failure) => {
            failure.report();
            exit_with(failure.status);
        }
    }
    if let Err(error) = std::io::stdout().flush() {
        eprintln!("error: cannot write build output: {error}");
        exit_with(faber_cli::exit_status::CANT_CREATE);
    }
    exit_with(0);
}

fn wasm_browser_enabled(manifest: &faber_cli::package::FaberManifest) -> bool {
    ["wasm-text", "wasm", "wasm32"]
        .into_iter()
        .find_map(|key| manifest.target.get(key)?.browser)
        .unwrap_or(false)
}

#[cfg(test)]
pub(super) fn external_build(
    target: &str,
    input: &str,
    dir: &Path,
    package: bool,
    library_home: Option<&Path>,
    runnable: bool,
    cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) -> Result<PathBuf, Failure> {
    external_build_with_options(
        target,
        input,
        dir,
        package,
        library_home,
        runnable,
        false,
        None,
        false,
        cache_mode,
    )?
    .ok_or_else(|| {
        Failure::new(
            faber_cli::exit_status::UNAVAILABLE,
            "external build did not publish an artifact",
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn external_build_with_options(
    target: &str,
    input: &str,
    dir: &Path,
    package: bool,
    library_home: Option<&Path>,
    runnable: bool,
    with_tests: bool,
    locale: Option<&str>,
    release: bool,
    cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) -> Result<Option<PathBuf>, Failure> {
    let canonical = canonical_external_target(target);
    let retain_package = should_retain_preflight_package(canonical, input, None, package);
    let deferred_preflight = match cache_mode {
        Some(radix::program::ir_cache::CacheControlMode::Enabled)
            if super::ir_cache_driver::is_v1_route_candidate(
                canonical, package, false, false, false, with_tests,
            ) =>
        {
            Some(radix::program::ir_cache::PackageRouteKind::Build)
        }
        Some(radix::program::ir_cache::CacheControlMode::Bypass) => {
            phase_counts::record_ir_cache_miss("bypassed");
            None
        }
        Some(radix::program::ir_cache::CacheControlMode::Enabled) if with_tests => {
            phase_counts::record_ir_cache_miss("with_tests_bypassed");
            None
        }
        _ => None,
    };
    let preflight = if deferred_preflight.is_some() || with_tests {
        PreflightResult {
            rational: None,
            package: None,
        }
    } else {
        preflight_external_input_with_locale(
            canonical,
            input,
            None,
            library_home,
            false,
            retain_package,
            locale,
        )?
    };
    let mut browser_source = None;
    let browser = if package && matches!(canonical, "wasm" | "wasm32") {
        let spec = faber_cli::package::discover_package(Path::new(input))
            .map_err(|diag| Failure::unsupported(&diag))?;
        if spec.manifest_backed {
            browser_source = Some((spec.entry.clone(), spec.package_root.join("faber.toml")));
            let manifest = faber_cli::package::read_manifest(&spec.package_root.join("faber.toml"))
                .map_err(|diag| Failure::unsupported(&diag))?;
            wasm_browser_enabled(&manifest)
        } else {
            false
        }
    } else {
        false
    };
    if browser {
        let path = dir.join("browser.mjs");
        check_build_collision(&path, Path::new(input))?;
        if let Some((entry, manifest)) = &browser_source {
            check_build_collision(&path, entry)?;
            check_build_collision(&path, manifest)?;
        }
    }
    let emitted = emit_with_artifact(
        EmitRequest {
            target,
            input,
            stdin: None,
            output: None,
            build_dir: Some(dir),
            cache: false,
            package,
            emit_library: false,
            asm: false,
            library_home,
            rational: preflight.rational,
            preflight_package: preflight.package,
            deferred_preflight,
            cache_mode,
            program_requires: &[],
            with_tests,
            locale,
            release,
            sealed_ir_eligible: true,
            destination: OutputDestination::BundleDir,
        },
        Tier::preparation_available,
        &|tier, request| prepare_external_tier(target, tier, request, library_home),
        runnable,
    )?;
    if canonical == "wasm" {
        if let Some(emitter) = in_process_emitter(&in_process_path(canonical)) {
            for &(name, _) in emitter.runtime_assets() {
                if browser && name == "browser.mjs" {
                    continue;
                }
                let path = dir.join(name);
                check_build_collision(&path, Path::new(input))?;
                if let Some((entry, manifest)) = &browser_source {
                    check_build_collision(&path, entry)?;
                    check_build_collision(&path, manifest)?;
                }
                if emitted.path.as_ref() == Some(&path) {
                    return Err(Failure::new(
                        faber_cli::exit_status::CANT_CREATE,
                        "runtime asset would overwrite build artifact",
                    ));
                }
            }
            faber_emitter_protocol::write_runtime_assets(canonical, dir, browser).map_err(
                |error| {
                    Failure::new(
                        faber_cli::exit_status::CANT_CREATE,
                        format!("cannot write runtime assets: {error}"),
                    )
                },
            )?;
        }
    }
    if !browser {
        return Ok(emitted.path);
    }
    let artifact = emitted.path.ok_or_else(|| {
        Failure::new(
            faber_cli::exit_status::UNAVAILABLE,
            "external build did not publish an artifact",
        )
    })?;
    #[cfg(feature = "hir-fhir")]
    if emitted.browser_materialized {
        return Ok(Some(artifact));
    }
    let bytes = std::fs::read(&artifact).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::NO_INPUT,
            format!("cannot read {}: {error}", artifact.display()),
        )
    })?;
    let name = artifact
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                "wasm artifact needs a UTF-8 basename",
            )
        })?;
    let glue = radix::program::wasm_glue::generate_browser_glue(&bytes, name)
        .map_err(|diag| Failure::coded(&diag))?;
    let path = artifact.with_file_name("browser.mjs");
    if path == artifact {
        return Err(Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            "browser glue would overwrite wasm artifact",
        ));
    }
    let mut file = tempfile::NamedTempFile::new_in(dir).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot create browser glue: {error}"),
        )
    })?;
    file.write_all(glue.as_bytes()).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot write {}: {error}", path.display()),
        )
    })?;
    file.persist(&path).map_err(|error| {
        Failure::new(
            faber_cli::exit_status::CANT_CREATE,
            format!("cannot publish {}: {error}", path.display()),
        )
    })?;
    phase_counts::record_persisted_write();
    #[cfg(feature = "hir-fhir")]
    if let Some(pending) = emitted.pending_output_publish {
        let wasm_mode = if cfg!(unix) { Some(0o700) } else { None };
        let files = [
            super::ir_cache_output::OutputFileInput {
                rel_path: &pending.wasm_rel_name,
                bytes: &bytes,
                unix_mode: wasm_mode,
            },
            super::ir_cache_output::OutputFileInput {
                rel_path: "browser.mjs",
                bytes: glue.as_bytes(),
                unix_mode: None,
            },
        ];
        drop(super::ir_cache_output::publish_emitted_output(
            &pending.cache_root,
            &pending.output_key,
            &files,
            None,
            Some("browser.mjs"),
        ));
    }
    Ok(Some(path))
}

fn python_interpreter() -> PathBuf {
    let requirement = faber_cli::package::target_recipe::interpreter_requirement("python")
        .unwrap_or_else(|| refuse("missing Python interpreter contract"));
    faber_cli::package::python_version::check_interpreter_requirement(&requirement).unwrap_or_else(
        |diag| {
            eprintln!("{}", radix::module::diagnostics::render_plain(&diag));
            exit_with(faber_cli::exit_status::DATA_ERROR)
        },
    )
}

pub(crate) fn dispatch_external_run(
    target: &str,
    args: &crate::cli::RunArgs,
    input: &Path,
    ir_cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) -> ! {
    phase_counts::begin_from_env("run", canonical_external_target(target));
    let label = match target {
        "go" => "Go",
        "python" => "Python",
        "isa" => "ISA",
        _ => "Swift",
    };
    let diagnostics = &args.diagnostics;
    let kernel = &args.kernel;
    if args.routing.no_package
        || (canonical_external_target(target) != "isa" && args.source.locale.is_some())
        || args.threads.is_some()
        || args.device.is_some()
        || args.partitions.is_some()
        || args.stream_chunk_bytes.is_some()
        || args.requests_run_stats()
        || args.shuffle_seed.is_some()
        || args.debug
        || args.cluster.is_some()
        || args.token_file.is_some()
        || args.local_partitions.is_some()
        || args.join_timeout_ms.is_some()
        || args.partition_budget_bytes.is_some()
        || args.worker_port.is_some()
        || args.advertise_addr.is_some()
        || args.cluster_device.is_some()
        || args.cluster_mesh.is_some()
        || diagnostics.no_diagnostics
        || diagnostics.diagnostics_locale.is_some()
        || diagnostics.deny_warnings
        || diagnostics.deny_deprecated
        || !diagnostics.allow.is_empty()
        || !diagnostics.warn.is_empty()
        || !diagnostics.deny.is_empty()
        || kernel.safe
        || kernel.deterministic
        || kernel.providers.is_some()
        || kernel.device_mode != crate::cli::DeviceMode::Explicit
    {
        refuse(&format!(
            "external {label} run cannot honor the requested routing, worker, locale, diagnostic or kernel options"
        ));
    }
    let manifest_policy = faber_cli::package::resolve_diagnostic_policy(
        &radix::module::driver::DiagnosticPolicy::default(),
        input,
    )
    .unwrap_or_else(|diagnostic| {
        eprintln!(
            "error: {}",
            radix::module::diagnostics::render_plain(&diagnostic)
        );
        exit_with(faber_cli::exit_status::DATA_ERROR)
    });
    let manifest_threads = faber_cli::package::resolve_emitted_host_threads(None, input)
        .unwrap_or_else(|diagnostic| {
            eprintln!(
                "error: {}",
                radix::module::diagnostics::render_plain(&diagnostic)
            );
            exit_with(faber_cli::exit_status::DATA_ERROR)
        });
    if manifest_policy.deny_warnings
        || manifest_policy.deny_deprecated
        || !manifest_policy.rules.is_empty()
        || manifest_policy.cap.is_some()
        || manifest_threads.is_some()
        || faber_cli::package::resolve_safe_kernels(false, input)
        || faber_cli::package::resolve_deterministic_kernels(false, input)
        || faber_cli::package::resolve_providers(None, input)
            != faber_cli::package::ProvidersChoice::Auto
    {
        refuse(&format!(
            "external {label} run cannot honor the requested manifest worker, diagnostic or kernel policy"
        ));
    }
    #[cfg(feature = "run")]
    if faber_cli::package::resolve_manifest_device_selection(input)
        .unwrap_or_else(|diagnostic| {
            eprintln!(
                "error: {}",
                radix::module::diagnostics::render_plain(&diagnostic)
            );
            exit_with(faber_cli::exit_status::DATA_ERROR)
        })
        .is_some()
    {
        refuse(&format!(
            "external {label} run cannot honor manifest device selection"
        ));
    }
    #[cfg(feature = "run")]
    if faber_cli::package::resolve_stream_chunk_bytes(None, input)
        .unwrap_or_else(|diagnostic| {
            eprintln!(
                "error: {}",
                radix::module::diagnostics::render_plain(&diagnostic)
            );
            exit_with(faber_cli::exit_status::DATA_ERROR)
        })
        .is_some()
    {
        refuse(&format!(
            "external {label} run cannot honor manifest stream chunk policy"
        ));
    }
    let Some(input_str) = input.to_str() else {
        refuse(&format!("external {label} run requires a UTF-8 input path"));
    };
    let package = args.routing.package
        || faber_cli::package::is_manifest_backed_or_directory_package_input(input);
    let scratch = tempfile::tempdir().unwrap_or_else(|error| {
        eprintln!("error: cannot create run directory: {error}");
        exit_with(faber_cli::exit_status::CANT_CREATE)
    });
    let interpreter = (target == "python").then(python_interpreter);
    let artifact = external_build_with_options(
        target,
        input_str,
        scratch.path(),
        package,
        args.library.library_home.as_deref(),
        true,
        false,
        args.source.locale.as_deref(),
        false,
        ir_cache_mode,
    )
    .and_then(|opt| {
        opt.ok_or_else(|| {
            Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "external build did not publish an artifact",
            )
        })
    });
    let artifact = match artifact {
        Ok(artifact) => artifact,
        Err(failure) => {
            failure.report();
            drop(scratch);
            exit_with(failure.status)
        }
    };
    let status = match interpreter {
        Some(path) => Command::new(path).arg(artifact).args(&args.args).status(),
        None => Command::new(artifact).args(&args.args).status(),
    };
    drop(scratch);
    match status {
        Ok(status) => exit_with(faber_cli::package::exit_code_of(status)),
        Err(error) => {
            eprintln!("error: cannot launch {label} artifact: {error}");
            exit_with(faber_cli::exit_status::UNAVAILABLE)
        }
    }
}
