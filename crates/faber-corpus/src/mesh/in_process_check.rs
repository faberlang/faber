//! Zero-subprocess, microsecond-latency check-tier verifiers for the 13 in-process targets.
//!
//! Resolves `mir`, `fhir`/`hir`, `lir`, `kir`, `air`, `roundtrip`/`faber`, `clif-jit`, `clif`,
//! `isa`, `wasm`/`wasm32`, `basic`, and `evm` directly inside Stage 1 during `Tier::Check`.

#[path = "in_process_check_binary.rs"]
pub(super) mod binary;
#[cfg(test)]
#[path = "in_process_check_test.rs"]
mod in_process_check_test;
#[path = "in_process_check_object.rs"]
pub(super) mod object_check;

use super::super::RefusalClass;
use super::compile_stage::{
    elapsed_ms, outcome_fail, outcome_from_emit_err, outcome_ok, panic_payload_message,
    render_case_diagnostics,
};
use super::protocol::{PreJudgedOutcome, Tier};
use radix::module::driver::Config;
use std::path::Path;
use std::time::Instant;

/// All targets verified in memory during Stage 1 when `tier == Tier::Check`.
pub(super) const IN_PROCESS_CHECK_TARGETS: &[&str] = &[
    "mir",
    "fhir",
    "hir",
    "lir",
    "kir",
    "air",
    "roundtrip",
    "faber",
    "clif-jit",
    "clif",
    "isa",
    "wasm",
    "wasm32",
    "basic",
    "evm",
];

#[must_use]
pub(super) fn is_in_process_check_target(target: &str) -> bool {
    IN_PROCESS_CHECK_TARGETS.contains(&target)
}

#[must_use]
pub(super) fn is_artifact_check_target(target: &str) -> bool {
    matches!(target, "wasm" | "wasm32" | "isa" | "basic" | "evm")
}

/// Convert a check-tier verification `Result` into a [`PreJudgedOutcome`].
#[must_use]
pub(super) fn check_outcome(
    target: &str,
    phase: &str,
    result: Result<(), String>,
    timing_ms: u64,
) -> PreJudgedOutcome {
    match result {
        Ok(()) => outcome_ok(target, phase, timing_ms),
        Err(msg) => outcome_fail(target, phase, None, msg, timing_ms),
    }
}

/// Report a compile-time-feature-gated target as cleanly refused (`never`).
#[must_use]
pub(super) fn unavailable_outcome(
    target: &str,
    phase: &str,
    reason: String,
    timing_ms: u64,
) -> PreJudgedOutcome {
    outcome_fail(target, phase, Some(RefusalClass::Never), reason, timing_ms)
}

/// Validate an emitted `isa` object artifact, requiring code and entry only when functions exist.
pub(super) fn verify_isa_artifact(bytes: &[u8], has_functions: bool) -> Result<(), String> {
    object_check::verify_object_bytes(bytes, has_functions)
}

/// Validate an emitted binary/text artifact for `wasm`, `wasm32`, `isa`, `basic`, or `evm`.
pub(super) fn verify_emitted_artifact(target: &str, bytes: &[u8]) -> Result<(), String> {
    match target {
        "wasm" | "wasm32" => binary::verify_wasm_bytes(bytes),
        "isa" => object_check::verify_object_bytes(bytes, true),
        "basic" => {
            let text = std::str::from_utf8(bytes)
                .map_err(|e| format!("BASIC output is not valid UTF-8: {e}"))?;
            binary::verify_basic_v2(text)
        }
        "evm" => binary::verify_evm_shanghai(bytes),
        other => Err(format!("no in-process artifact verifier for `{other}`")),
    }
}

/// Validate `ValidatedMir` via schema-5 `encode_arena_document` / `decode_self_contained` round-trip.
pub(super) fn verify_mir_validated(validated: &radix_mir::ValidatedMir<'_>) -> Result<(), String> {
    let encoded = radix_mir::sexp::serde_codec::encode_arena_document(
        validated.program(),
        validated.validation(),
    )
    .map_err(|e| format!("MIR schema-5 encode failed: {e}"))?;
    verify_mir_schema5_text(&encoded)
}

/// Decode and validate a schema-5 self-contained MIR S-expression document.
pub(super) fn verify_mir_schema5_text(encoded: &str) -> Result<(), String> {
    radix_mir::sexp::serde_codec::decode_self_contained(encoded)
        .map(drop)
        .map_err(|e| format!("MIR schema-5 decode/validate failed: {e}"))
}

/// Validate an in-memory `HirArtifact` and verify canonical S-expression round-trip.
pub(super) fn verify_hir_artifact(artifact: &radix_hir_fhir::HirArtifact) -> Result<(), String> {
    radix_hir_fhir::validate_hir_artifact(artifact)
        .map_err(|e| format!("HIR artifact validation failed: {e}"))?;
    let encoded = radix_hir_fhir::encode_canonical_sexp(artifact)
        .map_err(|e| format!("HIR canonical sexp encode failed: {e}"))?;
    radix_hir_fhir::decode_canonical_sexp(&encoded)
        .map(drop)
        .map_err(|e| format!("HIR canonical sexp decode failed: {e}"))
}

/// Validate a lowered LIR program and verify canonical S-expression encoding.
#[cfg(feature = "lir")]
pub(super) fn verify_lir_program(program: &radix_lir::Program) -> Result<(), String> {
    radix_lir::validate(program).map_err(|errs| {
        let msgs: Vec<String> = errs.iter().map(ToString::to_string).collect();
        format!("LIR validation failed: {}", msgs.join("; "))
    })?;
    let sexp = radix_lir::sexp::encode_canonical(program);
    let rendered = sexp.to_string_pretty();
    if rendered.trim().is_empty() {
        return Err("LIR canonical sexp encoded empty output".to_owned());
    }
    Ok(())
}

/// Validate every lowered `(Program, Target)` KIR pair.
#[cfg(feature = "kir")]
pub(super) fn verify_kir_programs(
    programs: &[(radix_kir::Program, radix_kir::Target)],
) -> Result<(), String> {
    if programs.is_empty() {
        return Err("KIR verification received no lowered programs".to_owned());
    }
    for (program, target) in programs {
        radix_kir::validate(program, target).map_err(|errs| {
            let msgs: Vec<String> = errs.iter().map(ToString::to_string).collect();
            format!("KIR validation failed: {}", msgs.join("; "))
        })?;
    }
    Ok(())
}

/// Validate a prepared AIR document via `radix::services::air_validation`.
pub(super) fn verify_air_document(text: &str) -> Result<(), String> {
    radix::services::air_validation::validate(text)
}

/// Run in-process AIR emission and validation for a single source file.
#[must_use]
pub(super) fn check_air_from_source(source_path: &Path, cfg: &Config) -> PreJudgedOutcome {
    let t0 = Instant::now();
    if !radix::services::air_validation::AVAILABLE {
        return unavailable_outcome(
            "air",
            "check",
            "air verifier unavailable: built without `device` feature".to_owned(),
            elapsed_ms(t0),
        );
    }
    #[cfg(feature = "device")]
    {
        let source = match std::fs::read_to_string(source_path) {
            Ok(s) => s,
            Err(e) => {
                return outcome_fail(
                    "air",
                    "check",
                    None,
                    format!("cannot read AIR source: {e}"),
                    elapsed_ms(t0),
                );
            }
        };
        let name = source_path.display().to_string();
        match radix::services::emit_portable_air_document_with_evidence(&name, &source, cfg.clone())
        {
            Ok(out) => check_outcome(
                "air",
                "check",
                verify_air_document(&out.payload),
                elapsed_ms(t0),
            ),
            Err(errs) => outcome_from_emit_err("air", "air", &errs.join("\n"), elapsed_ms(t0)),
        }
    }
    #[cfg(not(feature = "device"))]
    {
        drop((source_path, cfg));
        unavailable_outcome(
            "air",
            "check",
            "air verifier unavailable: built without `device` feature".to_owned(),
            elapsed_ms(t0),
        )
    }
}

/// Re-emit, re-parse, and re-typecheck Faber source in memory via `radix-hir-faber`.
#[must_use]
pub(super) fn check_roundtrip_source(
    target: &str,
    source_path: &Path,
    cfg: &Config,
) -> PreJudgedOutcome {
    let t0 = Instant::now();
    #[cfg(feature = "hir-faber")]
    {
        use radix::module::driver::{Session, reemit_faber};

        let source = match std::fs::read_to_string(source_path) {
            Ok(s) => s,
            Err(e) => {
                return outcome_fail(
                    target,
                    "check",
                    None,
                    format!("cannot read source: {e}"),
                    elapsed_ms(t0),
                );
            }
        };
        if source.trim().is_empty() {
            return outcome_fail(
                target,
                "check",
                None,
                "source file was unexpectedly empty".to_owned(),
                elapsed_ms(t0),
            );
        }
        let emit_pack = cfg
            .locale_pack
            .clone()
            .unwrap_or_else(radix::module::locale::latin_locale_pack);
        let first_session = Session::new(cfg.clone());
        let second_session = Session::new(cfg.clone().with_resolved_locale_pack(emit_pack.clone()));
        let name = source_path.display().to_string();
        let first = reemit_faber(&first_session, &emit_pack, &name, &source);
        if first
            .diagnostics
            .iter()
            .any(radix::module::diagnostics::Diagnostic::is_error)
        {
            return outcome_from_emit_err(
                target,
                "check",
                &render_case_diagnostics(&first.diagnostics, cfg),
                elapsed_ms(t0),
            );
        }
        let Some(first_out) = first.output.as_ref() else {
            return outcome_from_emit_err(
                target,
                "check",
                &render_case_diagnostics(&first.diagnostics, cfg),
                elapsed_ms(t0),
            );
        };
        let second = reemit_faber(&second_session, &emit_pack, &name, &first_out.code);
        if second
            .diagnostics
            .iter()
            .any(radix::module::diagnostics::Diagnostic::is_error)
        {
            return outcome_from_emit_err(
                target,
                "check",
                &render_case_diagnostics(&second.diagnostics, cfg),
                elapsed_ms(t0),
            );
        }
        let Some(second_out) = second.output.as_ref() else {
            return outcome_from_emit_err(
                target,
                "check",
                &render_case_diagnostics(&second.diagnostics, cfg),
                elapsed_ms(t0),
            );
        };
        if first_out.code != second_out.code {
            return outcome_fail(
                target,
                "check",
                None,
                "faber emit did not stabilize after one round-trip".to_owned(),
                elapsed_ms(t0),
            );
        }
        outcome_ok(target, "check", elapsed_ms(t0))
    }
    #[cfg(not(feature = "hir-faber"))]
    {
        drop((source_path, cfg));
        unavailable_outcome(
            target,
            "check",
            format!("{target} verifier unavailable: built without `hir-faber` feature"),
            elapsed_ms(t0),
        )
    }
}

/// Dispatch Stage-1 in-process check-tier verification for HIR-tier special targets.
///
/// Returns `Some(outcome)` when `tier == Tier::Check` handled the target in memory.
#[must_use]
pub(super) fn check_special_hir_target(
    name: &str,
    tier: Tier,
    canonical_entry: &Path,
    entry_unit: &radix::module::driver::AnalyzedModule,
    cfg: &Config,
) -> Option<PreJudgedOutcome> {
    if tier != Tier::Check {
        return None;
    }
    let t0 = Instant::now();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match name {
        "hir" | "fhir" => {
            #[cfg(feature = "hir-fhir")]
            {
                let entry_str = canonical_entry.display().to_string();
                let res = radix::services::prepare_portable_hir_package_artifact(
                    &entry_str, entry_unit, cfg, false,
                )
                .map_err(|d| render_case_diagnostics(&d, cfg))
                .and_then(|art| verify_hir_artifact(&art));
                Some(match res {
                    Ok(()) => outcome_ok(name, "check", elapsed_ms(t0)),
                    Err(msg) => outcome_from_emit_err(name, "check", &msg, elapsed_ms(t0)),
                })
            }
            #[cfg(not(feature = "hir-fhir"))]
            {
                drop((canonical_entry, entry_unit, cfg));
                Some(unavailable_outcome(
                    name,
                    "check",
                    format!("{name} verifier unavailable: built without `hir-fhir` feature"),
                    elapsed_ms(t0),
                ))
            }
        }
        "roundtrip" | "faber" => Some(check_roundtrip_source(name, canonical_entry, cfg)),
        "air" => Some(check_air_from_source(canonical_entry, cfg)),
        _ => None,
    }));
    match res {
        Ok(outcome) => outcome,
        Err(payload) => Some(outcome_fail(
            name,
            "check",
            None,
            format!("emitter panicked: {}", panic_payload_message(payload)),
            elapsed_ms(t0),
        )),
    }
}

/// Dispatch Stage-1 check-tier verification for `mir`, `clif-jit`, `clif`, and `interpreter`.
#[must_use]
pub(super) fn check_mir_target(
    target: &str,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
) -> PreJudgedOutcome {
    let t0 = Instant::now();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match target {
        "mir" => check_outcome(
            target,
            "check",
            verify_mir_validated(&lowered.validated),
            elapsed_ms(t0),
        ),
        "clif-jit" => verify_clif_jit(lowered, t0),
        "clif" => verify_clif_object(lowered, t0),
        _ => outcome_ok(target, "check", elapsed_ms(t0)),
    }));
    match res {
        Ok(outcome) => outcome,
        Err(payload) => outcome_fail(
            target,
            "check",
            None,
            format!("emitter panicked: {}", panic_payload_message(payload)),
            elapsed_ms(t0),
        ),
    }
}

#[cfg(feature = "mir-clif")]
fn format_clif_error(err: &radix_mir_clif::ClifError) -> String {
    if err.message.contains("clif target declines:") {
        format!("error[E1765] codegen: {}", err.message)
    } else {
        err.message.clone()
    }
}

/// Cranelift IR verification + JIT emission **without** executing the entry point.
#[must_use]
pub(super) fn verify_clif_jit(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    started: Instant,
) -> PreJudgedOutcome {
    #[cfg(feature = "mir-clif")]
    {
        let validated = &lowered.validated;
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .unwrap_or(&lowered.interner);
        faber_cli_core::package::register_clif_runtime();
        let mut symbols = faber_cli_core::package::clif_runtime_symbols();
        #[cfg(all(feature = "run", feature = "device-runtime"))]
        let jit_res = {
            let has_kernels =
                faber_cli_core::package::host_bridge::has_reachable_kernels(validated, lowered);
            let has_tensors = faber_cli_core::package::host_bridge::has_host_tensors(validated);
            if has_kernels {
                let mut route = radix_mir_clif::capability::DeviceRoute::default();
                for func in &validated.program().functions {
                    if func.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute) {
                        route.dispatch_targets.insert(func.id);
                    }
                }
                symbols.extend(faber_cli_core::device_cli::clif_device::bridge_symbols());
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &route)
            } else if has_tensors {
                symbols.extend(faber_cli_core::package::host_bridge::host_tensor_bridge_symbols());
                radix_mir_clif::emit_jit_with_device(
                    validated,
                    interner,
                    &symbols,
                    &radix_mir_clif::capability::DeviceRoute::default(),
                )
            } else {
                radix_mir_clif::emit_jit(validated, interner, &symbols)
            }
        };
        #[cfg(not(all(feature = "run", feature = "device-runtime")))]
        let jit_res = radix_mir_clif::emit_jit(validated, interner, &symbols);

        match jit_res {
            Ok(program) => {
                // Intentionally drop without calling `program.incipit()`.
                drop(program);
                outcome_ok("clif-jit", "check", elapsed_ms(started))
            }
            Err(err) => outcome_from_emit_err(
                "clif-jit",
                "jit",
                &format_clif_error(&err),
                elapsed_ms(started),
            ),
        }
    }
    #[cfg(not(feature = "mir-clif"))]
    {
        drop(lowered);
        unavailable_outcome(
            "clif-jit",
            "jit",
            "clif-jit verifier unavailable: built without `mir-clif` feature".to_owned(),
            elapsed_ms(started),
        )
    }
}

/// Cranelift object `.o` emission + native structural object verification.
#[must_use]
pub(super) fn verify_clif_object(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    started: Instant,
) -> PreJudgedOutcome {
    #[cfg(feature = "mir-clif")]
    {
        let validated = &lowered.validated;
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .unwrap_or(&lowered.interner);
        #[cfg(all(feature = "run", feature = "device-runtime"))]
        let obj_res = if faber_cli_core::package::host_bridge::has_host_tensors(validated) {
            radix_mir_clif::emit_object_with_device(
                validated,
                interner,
                &radix_mir_clif::capability::DeviceRoute::default(),
            )
        } else {
            radix_mir_clif::emit_object(validated, interner)
        };
        #[cfg(not(all(feature = "run", feature = "device-runtime")))]
        let obj_res = radix_mir_clif::emit_object(validated, interner);

        match obj_res {
            Ok(obj) => check_outcome(
                "clif",
                "check",
                object_check::verify_object_bytes(&obj.bytes, false),
                elapsed_ms(started),
            ),
            Err(err) => outcome_from_emit_err(
                "clif",
                "emit",
                &format_clif_error(&err),
                elapsed_ms(started),
            ),
        }
    }
    #[cfg(not(feature = "mir-clif"))]
    {
        drop(lowered);
        unavailable_outcome(
            "clif",
            "emit",
            "clif verifier unavailable: built without `mir-clif` feature".to_owned(),
            elapsed_ms(started),
        )
    }
}
