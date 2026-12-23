//! Print already-lowered AMDGCN programs through the installed AMD plugin.
use radix_kir::printer::{Artifact, PrintError, Printed, PrintedStage, RefusalClass};
use radix_kir::{DispatchRecord, Program, Target};
use serde::Deserialize;
use std::path::Path;

#[allow(dead_code, unused_imports)]
mod protocol {
    use std::io::Write;
    use std::path::Path;
    use std::process::{Command, Stdio};

    pub(crate) use faber_emitter_protocol::{Tier, capabilities, discover, parse_refusals};

    pub(super) enum Mode<'a> {
        LlvmJson,
        DirectJson,
        HsacoJson { device_libs: Option<&'a Path> },
    }

    #[derive(Debug)]
    pub(super) struct StructuredRefusal {
        pub(super) category: String,
        pub(super) issue: Option<String>,
        pub(super) shape: Option<String>,
        pub(super) message: String,
    }

    #[derive(Debug)]
    pub(super) enum InvokeError {
        Refusal(StructuredRefusal),
        MissingPlugin(String),
        Other(String),
    }

    fn has_malformed_refusal(stderr: &str) -> bool {
        stderr.lines().any(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return false;
            }
            let (parsed, _) = parse_refusals(trimmed);
            if !parsed.is_empty() {
                return false;
            }
            serde_json::from_str::<serde_json::Value>(trimmed)
                .ok()
                .is_some_and(|value| match value.get("kind") {
                    Some(kind) => match kind.as_str() {
                        Some(kind) => {
                            kind.is_empty() || matches!(kind, "refusal" | "target_refusal")
                        }
                        None => value.get("category").is_some() && value.get("message").is_some(),
                    },
                    None => value.get("category").is_some() && value.get("message").is_some(),
                })
        })
    }

    pub fn invoke(
        profile: &str,
        document: String,
        mode: Mode<'_>,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
    ) -> Result<String, InvokeError> {
        #[cfg(feature = "test-device")]
        if super::replay::active() {
            return invoke_at_payload(
                &super::replay::path(),
                profile,
                Payload::Document(document),
                mode,
                batch_size,
                metrics,
            );
        }
        let path = resolve_amd_path(metrics)?;
        invoke_at_payload(
            &path,
            profile,
            Payload::Document(document),
            mode,
            batch_size,
            metrics,
        )
    }

    pub(super) fn invoke_programs(
        profile: &str,
        programs: &[(radix_kir::Program, radix_kir::Target)],
        mode: Mode<'_>,
        metrics: &mut crate::receipt::KirEmitterMetrics,
    ) -> Result<String, InvokeError> {
        #[cfg(feature = "test-device")]
        if super::replay::active() {
            let document = encode_amd_document(programs, metrics)?;
            return invoke_at_payload(
                &super::replay::path(),
                profile,
                Payload::Document(document),
                mode,
                programs.len(),
                metrics,
            );
        }
        let path = resolve_amd_path(metrics)?;
        if faber_emitter_protocol::in_process_emitter(&path).is_some_and(
            faber_emitter_protocol::faber_emitter_api::InProcessEmitter::supports_sealed_ir,
        ) {
            let owned = programs.to_vec();
            return invoke_at_payload(
                &path,
                profile,
                Payload::Sealed(&owned),
                mode,
                programs.len(),
                metrics,
            );
        }
        let document = encode_amd_document(programs, metrics)?;
        invoke_at_payload(
            &path,
            profile,
            Payload::Document(document),
            mode,
            programs.len(),
            metrics,
        )
    }

    fn resolve_amd_path(
        metrics: &mut crate::receipt::KirEmitterMetrics,
    ) -> Result<std::path::PathBuf, InvokeError> {
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.discovery_capability_ns);
        discover("amd").map_err(InvokeError::MissingPlugin)
    }

    fn encode_amd_document(
        programs: &[(radix_kir::Program, radix_kir::Target)],
        metrics: &mut crate::receipt::KirEmitterMetrics,
    ) -> Result<String, InvokeError> {
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.input_serialize_ns);
        let doc = if programs.len() == 1 {
            radix_kir::program_codec::encode_program(&programs[0].0, &programs[0].1)
        } else {
            radix_kir::program_codec::encode_programs(programs)
        }
        .map_err(|error| InvokeError::Other(error.to_string()))?;
        Ok(format!("+++ sexp kir\n{doc}\n"))
    }

    enum Payload<'a> {
        Document(String),
        Sealed(&'a Vec<(radix_kir::Program, radix_kir::Target)>),
    }

    pub fn invoke_at(
        path: &Path,
        profile: &str,
        document: String,
        mode: Mode<'_>,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
    ) -> Result<String, InvokeError> {
        invoke_at_payload(
            path,
            profile,
            Payload::Document(document),
            mode,
            batch_size,
            metrics,
        )
    }

    fn invoke_at_payload(
        path: &Path,
        profile: &str,
        payload: Payload<'_>,
        mode: Mode<'_>,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
    ) -> Result<String, InvokeError> {
        {
            let _timer = crate::receipt::PhaseTimer::start(&mut metrics.discovery_capability_ns);
            metrics.capability_processes = metrics.capability_processes.saturating_add(1);
            let caps = capabilities(path, "amd").map_err(|e| InvokeError::Other(e.to_string()))?;
            if caps.input_tiers.len() != 1
                || caps.input_tiers[0].tier != Tier::Kir
                || caps.kir_profile() != Some(profile)
            {
                return Err(InvokeError::Other(format!(
                    "AMD emitter requires an incompatible KIR tier or profile for {profile}"
                )));
            }
        }
        metrics.emit_processes = metrics.emit_processes.saturating_add(1);
        metrics.record_batch_size(batch_size);
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.child_invoke_ns);
        if let Some(emitter) = faber_emitter_protocol::in_process_emitter(path) {
            let api_mode = match mode {
                Mode::LlvmJson => faber_emitter_protocol::faber_emitter_api::AmdOutputMode::Llvm,
                Mode::DirectJson => {
                    faber_emitter_protocol::faber_emitter_api::AmdOutputMode::Direct
                }
                Mode::HsacoJson { .. } => {
                    faber_emitter_protocol::faber_emitter_api::AmdOutputMode::Hsaco
                }
            };
            let amd_device_libs = match mode {
                Mode::HsacoJson { device_libs } => device_libs.map(Path::to_path_buf),
                Mode::LlvmJson | Mode::DirectJson => None,
            };
            let options = faber_emitter_protocol::faber_emitter_api::EmitterOptions {
                output_format: faber_emitter_protocol::faber_emitter_api::OutputFormat::Json,
                amd_mode: Some(api_mode),
                amd_device_libs,
                ..faber_emitter_protocol::faber_emitter_api::EmitterOptions::default()
            };
            let request = match &payload {
                Payload::Document(document) => {
                    faber_emitter_protocol::faber_emitter_api::EmitterRequest::emit_document(
                        document,
                    )
                }
                Payload::Sealed(programs) => {
                    faber_emitter_protocol::faber_emitter_api::EmitterRequest::emit_sealed_ir(
                        *programs,
                    )
                }
            }
            .with_options(options);
            return match emitter.execute(request) {
                Ok(payload) => {
                    String::from_utf8(payload.bytes).map_err(|e| InvokeError::Other(e.to_string()))
                }
                Err(faber_emitter_protocol::faber_emitter_api::EmitterError::Refusal(r)) => {
                    Err(InvokeError::Refusal(StructuredRefusal {
                        category: r.category,
                        issue: Some(r.issue),
                        shape: (!r.shape.is_empty()).then_some(r.shape),
                        message: r.message,
                    }))
                }
                Err(err) => {
                    let stderr = err.to_stderr_bytes();
                    let stderr_text = String::from_utf8_lossy(&stderr);
                    let (refusals, _) = parse_refusals(&stderr_text);
                    if let Some(refusal) = refusals.into_iter().next() {
                        return Err(InvokeError::Refusal(StructuredRefusal {
                            category: refusal.category,
                            issue: refusal.issue.as_str().map(str::to_owned),
                            shape: refusal.shape,
                            message: refusal.message,
                        }));
                    }
                    Err(InvokeError::Other(format!(
                        "AMD emitter refused KIR (exit status: {}): {stderr_text}",
                        err.status()
                    )))
                }
            };
        }
        let Payload::Document(document) = payload else {
            return Err(InvokeError::Other(
                "external AMD emitter requires text KIR document".to_owned(),
            ));
        };
        let mut args = vec!["emit".to_owned()];
        match mode {
            Mode::LlvmJson => {
                args.push("--json".to_owned());
            }
            Mode::DirectJson => {
                args.push("--direct".to_owned());
                args.push("--json".to_owned());
            }
            Mode::HsacoJson { device_libs } => {
                args.push("--hsaco".to_owned());
                args.push("--json".to_owned());
                if let Some(libs) = device_libs {
                    args.push("--amd-device-libs".to_owned());
                    args.push(libs.to_string_lossy().into_owned());
                }
            }
        }
        let (success, status_label, stdout, stderr, written) = {
            let mut cmd = Command::new(path);
            cmd.args(&args);
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| InvokeError::Other(e.to_string()))?;
            let mut pipe = child
                .stdin
                .take()
                .ok_or_else(|| InvokeError::Other("AMD emitter stdin unavailable".to_owned()))?;
            let writer = std::thread::spawn(move || pipe.write_all(document.as_bytes()));
            let output = child.wait_with_output();
            let written = writer
                .join()
                .map_err(|_| InvokeError::Other("AMD emitter stdin writer panicked".to_owned()))?;
            let output = output.map_err(|e| InvokeError::Other(e.to_string()))?;
            (
                output.status.success(),
                output.status.to_string(),
                output.stdout,
                output.stderr,
                written,
            )
        };
        let stderr_text = String::from_utf8_lossy(&stderr);
        let (refusals, _) = parse_refusals(&stderr_text);
        if let Some(refusal) = refusals.into_iter().next() {
            return Err(InvokeError::Refusal(StructuredRefusal {
                category: refusal.category,
                issue: refusal.issue.as_str().map(str::to_owned),
                shape: refusal.shape,
                message: refusal.message,
            }));
        }
        if has_malformed_refusal(&stderr_text) || !success {
            return Err(InvokeError::Other(format!(
                "AMD emitter refused KIR ({status_label}): {stderr_text}"
            )));
        }
        written.map_err(|e| InvokeError::Other(e.to_string()))?;
        String::from_utf8(stdout).map_err(|e| InvokeError::Other(e.to_string()))
    }
}

#[allow(dead_code)]
pub fn installed() -> bool {
    #[cfg(feature = "test-device")]
    if replay::active() {
        return true;
    }
    protocol::discover("amd").is_ok()
}

#[derive(Deserialize)]
struct LlvmResponse {
    llvm_ir: String,
    dispatch: DispatchRecord,
}

#[derive(Deserialize)]
struct HsacoResponse {
    hsaco: Vec<u8>,
    dispatch: DispatchRecord,
}

fn refusal_to_print_error(
    program: &Program,
    target: &Target,
    error: protocol::InvokeError,
) -> PrintError {
    match error {
        protocol::InvokeError::MissingPlugin(message) => PrintError::not_yet(message, "amd"),
        protocol::InvokeError::Other(message) => PrintError::internal(message, "amd"),
        protocol::InvokeError::Refusal(refusal) => match refusal.category.as_str() {
            "not_yet" => {
                let feature = refusal
                    .shape
                    .filter(|shape| !shape.is_empty())
                    .unwrap_or(refusal.message);
                let issue = refusal.issue.unwrap_or_else(|| "amd_not_yet".to_owned());
                PrintError::NotImplemented {
                    feature,
                    printer: "amd",
                    issue,
                    class: RefusalClass::NotYet,
                }
            }
            "unsupported" => {
                if refusal.issue.as_deref() == Some("amd_capability_refused") {
                    let missing = radix_kir::capability::report(program, target);
                    if !missing.is_supported() {
                        return PrintError::Refused { missing };
                    }
                }
                let feature = refusal
                    .shape
                    .filter(|shape| !shape.is_empty())
                    .unwrap_or(refusal.message);
                let issue = refusal
                    .issue
                    .unwrap_or_else(|| "amd_unsupported".to_owned());
                PrintError::NotImplemented {
                    feature,
                    printer: "amd",
                    issue,
                    class: RefusalClass::Impossible,
                }
            }
            "toolchain" => PrintError::internal(format!("code object: {}", refusal.message), "amd"),
            _ => {
                let feature = if refusal.message.is_empty() {
                    refusal
                        .shape
                        .unwrap_or_else(|| "AMD emitter failure".to_owned())
                } else {
                    refusal.message
                };
                let issue = refusal
                    .issue
                    .unwrap_or_else(|| "amd_unsupported".to_owned());
                PrintError::NotImplemented {
                    feature,
                    printer: "amd",
                    issue,
                    class: RefusalClass::Internal,
                }
            }
        },
    }
}

fn validate_llvm_entries(dispatch: &DispatchRecord, llvm_ir: &str) -> Result<(), String> {
    use std::collections::BTreeSet;
    let mut expected = BTreeSet::new();
    for stage in &dispatch.stages {
        if !expected.insert(stage.entry.as_str()) {
            return Err(format!("duplicate AMD dispatch entry `{}`", stage.entry));
        }
    }
    let mut actual = BTreeSet::new();
    for raw_line in llvm_ir.lines() {
        let line = raw_line.split(';').next().unwrap_or("").trim();
        let Some(rest) = line.strip_prefix("define amdgpu_kernel void @") else {
            continue;
        };
        let Some((symbol, _)) = rest.split_once('(') else {
            return Err("malformed AMD kernel definition header".to_owned());
        };
        let symbol = symbol.trim().trim_matches('"');
        if symbol.is_empty() || !actual.insert(symbol) {
            return Err(format!("duplicate or empty AMD kernel entry `{symbol}`"));
        }
    }
    if actual != expected {
        return Err(format!(
            "AMD emitter entries disagree with dispatch stages: expected {expected:?}, received {actual:?}"
        ));
    }
    Ok(())
}

fn validate_hsaco_entries(dispatch: &DispatchRecord, hsaco: &[u8]) -> Result<(), String> {
    use std::collections::BTreeSet;
    if !hsaco.starts_with(b"\x7fELF") {
        return Err("AMD HSACO artifact does not start with ELF magic".to_owned());
    }
    let mut seen = BTreeSet::new();
    for stage in &dispatch.stages {
        if !seen.insert(stage.entry.as_str()) {
            return Err(format!("duplicate AMD dispatch entry `{}`", stage.entry));
        }
        let needle = stage.entry.as_bytes();
        if needle.is_empty() || !hsaco.windows(needle.len()).any(|window| window == needle) {
            return Err(format!(
                "AMD HSACO artifact does not name dispatch entry `{}`",
                stage.entry
            ));
        }
    }
    Ok(())
}

fn build_printed(
    program: &Program,
    artifact: Artifact,
    dispatch: &DispatchRecord,
) -> Result<Printed, PrintError> {
    let printed = Printed {
        artifact,
        stages: dispatch
            .stages
            .iter()
            .map(|stage| PrintedStage {
                entry: stage.entry.clone(),
                launch: stage.launch.clone(),
                bindings: stage.bindings.clone(),
            })
            .collect(),
        extent_map: dispatch.extent_map.clone(),
        scratch: dispatch.scratch.clone(),
    };
    let checked = DispatchRecord::new(program, &printed)
        .map_err(|error| PrintError::internal(error.to_string(), "amd"))?;
    if checked != *dispatch {
        return Err(PrintError::internal(
            "AMD emitter dispatch record differs from lowered KIR",
            "amd",
        ));
    }
    Ok(printed)
}

#[allow(dead_code)]
pub fn print_llvm(program: &Program, target: &Target) -> Result<Printed, PrintError> {
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    print_llvm_with_metrics(program, target, &mut metrics)
}

#[allow(dead_code)]
pub fn print_llvm_with_metrics(
    program: &Program,
    target: &Target,
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<Printed, PrintError> {
    radix_kir::printer::admit(program, target, target.kind, "amd")?;
    let single = [(program.clone(), target.clone())];
    let text = protocol::invoke_programs(&target.id.0, &single, protocol::Mode::LlvmJson, metrics)
        .map_err(|error| refusal_to_print_error(program, target, error))?;
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.response_parse_validate_ns);
    let [reply]: [LlvmResponse; 1] = serde_json::from_str(&text).map_err(|error| {
        PrintError::internal(
            format!("invalid AMD emitter LLVM dispatch response: {error}"),
            "amd",
        )
    })?;
    validate_llvm_entries(&reply.dispatch, &reply.llvm_ir)
        .map_err(|error| PrintError::internal(error, "amd"))?;
    build_printed(program, Artifact::Text(reply.llvm_ir), &reply.dispatch)
}

fn print_binary_with_metrics(
    program: &Program,
    target: &Target,
    mode: protocol::Mode<'_>,
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<Printed, PrintError> {
    radix_kir::printer::admit(program, target, target.kind, "amd")?;
    let single = [(program.clone(), target.clone())];
    let text = protocol::invoke_programs(&target.id.0, &single, mode, metrics)
        .map_err(|error| refusal_to_print_error(program, target, error))?;
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.response_parse_validate_ns);
    let [reply]: [HsacoResponse; 1] = serde_json::from_str(&text).map_err(|error| {
        PrintError::internal(
            format!("invalid AMD emitter HSACO dispatch response: {error}"),
            "amd",
        )
    })?;
    validate_hsaco_entries(&reply.dispatch, &reply.hsaco)
        .map_err(|error| PrintError::internal(error, "amd"))?;
    build_printed(program, Artifact::Bytes(reply.hsaco), &reply.dispatch)
}

#[allow(dead_code)]
pub fn print_direct(program: &Program, target: &Target) -> Result<Printed, PrintError> {
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    print_direct_with_metrics(program, target, &mut metrics)
}

#[allow(dead_code)]
pub fn print_direct_with_metrics(
    program: &Program,
    target: &Target,
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<Printed, PrintError> {
    print_binary_with_metrics(program, target, protocol::Mode::DirectJson, metrics)
}

#[allow(dead_code)]
pub fn print_hsaco(
    program: &Program,
    target: &Target,
    device_libs: Option<&Path>,
) -> Result<Printed, PrintError> {
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    print_hsaco_with_metrics(program, target, device_libs, &mut metrics)
}

#[allow(dead_code)]
pub fn print_hsaco_with_metrics(
    program: &Program,
    target: &Target,
    device_libs: Option<&Path>,
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<Printed, PrintError> {
    print_binary_with_metrics(
        program,
        target,
        protocol::Mode::HsacoJson { device_libs },
        metrics,
    )
}

/// Test-only replay selector for recorded standalone AMD emitter replies.
#[cfg(feature = "test-device")]
pub mod replay {
    use std::cell::Cell;
    use std::path::{Path, PathBuf};

    thread_local! { static REPLAY: Cell<bool> = const { Cell::new(false) }; }

    pub fn active() -> bool {
        REPLAY.get()
    }

    pub fn path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/amd-emitter/faber-emit-amd")
    }

    pub struct Guard(bool);

    pub fn enter() -> Guard {
        Guard(REPLAY.replace(true))
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            REPLAY.set(self.0);
        }
    }
}

#[cfg(test)]
#[path = "device_kernels_amd_replay_test.rs"]
mod replay_tests;
