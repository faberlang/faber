//! Print already-lowered Metal programs through the installed Metal plugin.
use radix_kir::printer::{Artifact, PrintError, Printed, PrintedStage, RefusalClass};
use radix_kir::{DispatchRecord, Program, Target, TargetKind};
use serde::Deserialize;
use std::collections::BTreeSet;

#[allow(dead_code, unused_imports)]
mod protocol {
    use std::io::Write;
    use std::path::Path;
    use std::process::{Command, Stdio};

    pub(crate) use faber_emitter_protocol::{Tier, capabilities, discover, parse_refusals};

    pub(super) enum Mode<'a> {
        ProgramJson { taken: &'a [String] },
        ModuleJson,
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
        mut session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<String, InvokeError> {
        #[cfg(feature = "test-device")]
        if super::replay::active() {
            return invoke_at_inner(
                &super::replay::path(),
                true,
                profile,
                Payload::Document(document),
                mode,
                batch_size,
                metrics,
                session,
            );
        }
        let path = resolve_metal_path(metrics, session.as_deref_mut())?;
        invoke_at_inner(
            &path,
            false,
            profile,
            Payload::Document(document),
            mode,
            batch_size,
            metrics,
            session,
        )
    }

    pub(super) fn invoke_programs(
        profile: &str,
        programs: &[(radix_kir::Program, radix_kir::Target)],
        mode: Mode<'_>,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        mut session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<String, InvokeError> {
        #[cfg(feature = "test-device")]
        if super::replay::active() {
            let document = encode_metal_document(programs, metrics)?;
            return invoke_at_inner(
                &super::replay::path(),
                true,
                profile,
                Payload::Document(document),
                mode,
                programs.len(),
                metrics,
                session,
            );
        }
        let path = resolve_metal_path(metrics, session.as_deref_mut())?;
        if faber_emitter_protocol::in_process_emitter(&path).is_some_and(
            faber_emitter_protocol::faber_emitter_api::InProcessEmitter::supports_sealed_ir,
        ) {
            let owned = programs.to_vec();
            return invoke_at_inner(
                &path,
                false,
                profile,
                Payload::Sealed(&owned),
                mode,
                programs.len(),
                metrics,
                session,
            );
        }
        let document = encode_metal_document(programs, metrics)?;
        invoke_at_inner(
            &path,
            false,
            profile,
            Payload::Document(document),
            mode,
            programs.len(),
            metrics,
            session,
        )
    }

    fn resolve_metal_path(
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<std::path::PathBuf, InvokeError> {
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.discovery_capability_ns);
        match discover("metal") {
            Ok(path) => Ok(path),
            Err(error) => {
                if let Some(session) = session {
                    session.invalidate(crate::emitter_session::EmitterBackend::Metal);
                }
                Err(InvokeError::MissingPlugin(error))
            }
        }
    }

    fn encode_metal_document(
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
        invoke_at_inner(
            path,
            false,
            profile,
            Payload::Document(document),
            mode,
            batch_size,
            metrics,
            None,
        )
    }

    pub fn invoke_at_with_session(
        path: &Path,
        profile: &str,
        document: String,
        mode: Mode<'_>,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: &mut crate::emitter_session::EmitterSession,
    ) -> Result<String, InvokeError> {
        invoke_at_inner(
            path,
            false,
            profile,
            Payload::Document(document),
            mode,
            batch_size,
            metrics,
            Some(session),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_at_inner(
        path: &Path,
        replay: bool,
        profile: &str,
        payload: Payload<'_>,
        mode: Mode<'_>,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<String, InvokeError> {
        crate::emitter_session::ensure_capabilities(
            session,
            crate::emitter_session::EmitterBackend::Metal,
            path,
            replay,
            profile,
            metrics,
            || {
                let caps =
                    capabilities(path, "metal").map_err(|e| InvokeError::Other(e.to_string()))?;
                if caps.input_tiers.len() != 1
                    || caps.input_tiers[0].tier != Tier::Kir
                    || caps.kir_profile() != Some("metal")
                    || !matches!(profile, "metal" | "metal4")
                {
                    return Err(InvokeError::Other(format!(
                        "Metal emitter requires an incompatible KIR tier or profile for {profile}"
                    )));
                }
                Ok(())
            },
        )?;
        metrics.emit_processes = metrics.emit_processes.saturating_add(1);
        metrics.record_batch_size(batch_size);
        if let Payload::Document(ref document) = payload {
            metrics.record_request_bytes(batch_size, document.len());
        }
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.child_invoke_ns);
        if let Some(emitter) = faber_emitter_protocol::in_process_emitter(path) {
            let options = match mode {
                Mode::ProgramJson { taken } => {
                    faber_emitter_protocol::faber_emitter_api::EmitterOptions {
                        output_format:
                            faber_emitter_protocol::faber_emitter_api::OutputFormat::Json,
                        taken: taken.to_vec(),
                        ..faber_emitter_protocol::faber_emitter_api::EmitterOptions::default()
                    }
                }
                Mode::ModuleJson => faber_emitter_protocol::faber_emitter_api::EmitterOptions {
                    output_format:
                        faber_emitter_protocol::faber_emitter_api::OutputFormat::ModuleJson,
                    ..faber_emitter_protocol::faber_emitter_api::EmitterOptions::default()
                },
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
                        "Metal emitter refused KIR (exit status: {}): {stderr_text}",
                        err.status()
                    )))
                }
            };
        }
        let Payload::Document(document) = payload else {
            return Err(InvokeError::Other(
                "external Metal emitter requires text KIR document".to_owned(),
            ));
        };
        let mut args = vec!["emit".to_owned()];
        match mode {
            Mode::ProgramJson { taken } => {
                args.push("--json".to_owned());
                for entry in taken {
                    args.push("--taken".to_owned());
                    args.push(entry.clone());
                }
            }
            Mode::ModuleJson => {
                args.push("--module".to_owned());
                args.push("--json".to_owned());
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
                .ok_or_else(|| InvokeError::Other("Metal emitter stdin unavailable".to_owned()))?;
            let writer = std::thread::spawn(move || pipe.write_all(document.as_bytes()));
            let output = child.wait_with_output();
            let written = writer.join().map_err(|_| {
                InvokeError::Other("Metal emitter stdin writer panicked".to_owned())
            })?;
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
                "Metal emitter refused KIR ({status_label}): {stderr_text}"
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
    protocol::discover("metal").is_ok()
}

#[derive(Deserialize)]
struct ProgramResponse {
    msl: String,
    dispatch: DispatchRecord,
}

#[derive(Deserialize)]
struct ModuleProgramResponse {
    isolated_msl: String,
    dispatch: DispatchRecord,
    entries: Vec<String>,
}

#[derive(Deserialize)]
struct ModuleResponse {
    msl: String,
    entries: Vec<String>,
    programs: Vec<ModuleProgramResponse>,
}

#[allow(dead_code)]
pub struct EmittedMetalProgram {
    pub isolated_msl: String,
    pub dispatch: DispatchRecord,
    pub entries: Vec<String>,
}

#[allow(dead_code)]
pub struct EmittedMetalModule {
    pub msl: String,
    pub entries: Vec<String>,
    pub programs: Vec<EmittedMetalProgram>,
}

fn refusal_to_print_error(
    program: &Program,
    target: &Target,
    error: protocol::InvokeError,
) -> PrintError {
    match error {
        protocol::InvokeError::MissingPlugin(message) => PrintError::not_yet(message, "metal"),
        protocol::InvokeError::Other(message) => PrintError::internal(message, "metal"),
        protocol::InvokeError::Refusal(refusal) => match refusal.category.as_str() {
            "not_yet" => {
                let feature = refusal
                    .shape
                    .filter(|shape| !shape.is_empty())
                    .unwrap_or(refusal.message);
                let issue = refusal.issue.unwrap_or_else(|| "metal_not_yet".to_owned());
                PrintError::NotImplemented {
                    feature,
                    printer: "metal",
                    issue,
                    class: RefusalClass::NotYet,
                }
            }
            "unsupported" => {
                if refusal.issue.as_deref() == Some("msl_capability_refused") {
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
                    .unwrap_or_else(|| "metal_unsupported".to_owned());
                PrintError::NotImplemented {
                    feature,
                    printer: "metal",
                    issue,
                    class: RefusalClass::Impossible,
                }
            }
            _ => {
                let feature = if refusal.message.is_empty() {
                    refusal
                        .shape
                        .unwrap_or_else(|| "Metal emitter failure".to_owned())
                } else {
                    refusal.message
                };
                let issue = refusal
                    .issue
                    .unwrap_or_else(|| "metal_unsupported".to_owned());
                PrintError::NotImplemented {
                    feature,
                    printer: "metal",
                    issue,
                    class: RefusalClass::Internal,
                }
            }
        },
    }
}

fn scan_msl_entries(msl: &str) -> Result<BTreeSet<String>, String> {
    let mut actual = BTreeSet::new();
    let mut input = msl;
    // State machine over non-comment, non-string tokens:
    // 0 = idle, 1 = saw `kernel`, 2 = saw `kernel void`, 3 = saw `kernel void <ident>`
    let mut state = 0u8;
    let mut candidate = String::new();
    while !input.is_empty() {
        if let Some(line) = input.strip_prefix("//") {
            input = line.split_once('\n').map_or("", |(_, rest)| rest);
        } else if let Some(block) = input.strip_prefix("/*") {
            input = block
                .split_once("*/")
                .ok_or("unterminated Metal block comment")?
                .1;
        } else if let Some(string) = input.strip_prefix('"') {
            let mut escaped = false;
            let end = string
                .char_indices()
                .find(|(_, c)| {
                    let closes = *c == '"' && !escaped;
                    escaped = *c == '\\' && !escaped;
                    closes
                })
                .ok_or("unterminated Metal string literal")?
                .0;
            input = &string[end + 1..];
            state = 0;
        } else if let Some(ch) = input.chars().next() {
            if ch.is_whitespace() {
                input = &input[ch.len_utf8()..];
            } else if ch.is_ascii_alphabetic() || ch == '_' {
                let end = input
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(input.len());
                let (token, rest) = input.split_at(end);
                match state {
                    0 if token == "kernel" => state = 1,
                    1 if token == "void" => state = 2,
                    2 => {
                        candidate.clear();
                        candidate.push_str(token);
                        state = 3;
                    }
                    _ => state = u8::from(token == "kernel"),
                }
                input = rest;
            } else {
                if state == 3 && ch == '(' && !actual.insert(candidate.clone()) {
                    return Err(format!("duplicate Metal kernel entry `{candidate}`"));
                }
                state = 0;
                input = &input[ch.len_utf8()..];
            }
        }
    }
    Ok(actual)
}

fn validate_msl_entries(expected: &BTreeSet<&str>, msl: &str) -> Result<(), String> {
    let actual = scan_msl_entries(msl)?;
    let expected_owned: BTreeSet<String> = expected.iter().map(|s| (*s).to_owned()).collect();
    if actual != expected_owned {
        return Err(format!(
            "Metal emitter entries disagree with dispatch stages: expected {expected_owned:?}, received {actual:?}"
        ));
    }
    Ok(())
}

fn validate_dispatch_entries(dispatch: &DispatchRecord, msl: &str) -> Result<(), String> {
    let mut expected = BTreeSet::new();
    for stage in &dispatch.stages {
        if !expected.insert(stage.entry.as_str()) {
            return Err(format!("duplicate Metal dispatch entry `{}`", stage.entry));
        }
    }
    validate_msl_entries(&expected, msl)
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
        .map_err(|error| PrintError::internal(error.to_string(), "metal"))?;
    if checked != *dispatch {
        return Err(PrintError::internal(
            "Metal emitter dispatch record differs from lowered KIR",
            "metal",
        ));
    }
    Ok(printed)
}

/// Print one Metal KIR program with no prior reserved entries.
#[allow(dead_code)]
pub fn print(program: &Program, target: &Target) -> Result<Printed, PrintError> {
    print_with_taken(program, target, &[])
}

/// Print one Metal KIR program with metrics accumulation.
#[allow(dead_code)]
pub fn print_with_metrics(
    program: &Program,
    target: &Target,
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<Printed, PrintError> {
    print_with_taken_metrics(program, target, &[], metrics)
}

/// Print one Metal KIR program, disambiguating stage entries against `taken`.
#[allow(dead_code)]
pub fn print_with_taken(
    program: &Program,
    target: &Target,
    taken: &[String],
) -> Result<Printed, PrintError> {
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    print_with_taken_metrics(program, target, taken, &mut metrics)
}

/// Print one Metal KIR program, disambiguating stage entries against `taken`,
/// and accumulate disjoint emitter timings and process counts into `metrics`.
#[allow(dead_code)]
pub fn print_with_taken_metrics(
    program: &Program,
    target: &Target,
    taken: &[String],
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<Printed, PrintError> {
    print_with_taken_inner(program, target, taken, metrics, None)
}

#[allow(dead_code)]
pub(crate) fn print_with_taken_session(
    program: &Program,
    target: &Target,
    taken: &[String],
    metrics: &mut crate::receipt::KirEmitterMetrics,
    session: &mut crate::emitter_session::EmitterSession,
) -> Result<Printed, PrintError> {
    print_with_taken_inner(program, target, taken, metrics, Some(session))
}

fn print_with_taken_inner(
    program: &Program,
    target: &Target,
    taken: &[String],
    metrics: &mut crate::receipt::KirEmitterMetrics,
    session: Option<&mut crate::emitter_session::EmitterSession>,
) -> Result<Printed, PrintError> {
    radix_kir::printer::admit(program, target, TargetKind::Metal, "metal")?;
    let single = [(program.clone(), target.clone())];
    let text = protocol::invoke_programs(
        &target.id.0,
        &single,
        protocol::Mode::ProgramJson { taken },
        metrics,
        session,
    )
    .map_err(|error| refusal_to_print_error(program, target, error))?;
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.response_parse_validate_ns);
    let [reply]: [ProgramResponse; 1] = serde_json::from_str(&text).map_err(|error| {
        PrintError::internal(
            format!("invalid Metal emitter dispatch response: {error}"),
            "metal",
        )
    })?;
    validate_dispatch_entries(&reply.dispatch, &reply.msl)
        .map_err(|error| PrintError::internal(error, "metal"))?;
    build_printed(program, Artifact::Text(reply.msl), &reply.dispatch)
}

/// Emit a batched Metal library holding all `items` in one combined MSL source
/// plus per-program dispatch records and isolated per-program libraries.
#[allow(dead_code)]
pub fn emit_module(items: &[(Program, Target)]) -> Result<EmittedMetalModule, PrintError> {
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    emit_module_with_metrics(items, &mut metrics)
}

/// Emit a batched Metal library and accumulate disjoint emitter timings and
/// process counts into `metrics`.
#[allow(dead_code)]
pub fn emit_module_with_metrics(
    items: &[(Program, Target)],
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<EmittedMetalModule, PrintError> {
    emit_module_inner(items, metrics, None)
}

#[allow(dead_code)]
pub(crate) fn emit_module_with_session(
    items: &[(Program, Target)],
    metrics: &mut crate::receipt::KirEmitterMetrics,
    session: &mut crate::emitter_session::EmitterSession,
) -> Result<EmittedMetalModule, PrintError> {
    emit_module_inner(items, metrics, Some(session))
}

fn emit_module_inner(
    items: &[(Program, Target)],
    metrics: &mut crate::receipt::KirEmitterMetrics,
    session: Option<&mut crate::emitter_session::EmitterSession>,
) -> Result<EmittedMetalModule, PrintError> {
    let Some((first_program, first_target)) = items.first() else {
        return Err(PrintError::internal(
            "Metal module batch requires at least one program",
            "metal",
        ));
    };
    for (program, target) in items {
        radix_kir::printer::admit(program, target, TargetKind::Metal, "metal")?;
        if target != first_target {
            return Err(PrintError::internal(
                format!(
                    "Metal module batch mixes incompatible targets `{}` and `{}`",
                    first_target.id, target.id
                ),
                "metal",
            ));
        }
    }
    let text = protocol::invoke_programs(
        &first_target.id.0,
        items,
        protocol::Mode::ModuleJson,
        metrics,
        session,
    )
    .map_err(|error| refusal_to_print_error(first_program, first_target, error))?;
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.response_parse_validate_ns);
    let reply: ModuleResponse = serde_json::from_str(&text).map_err(|error| {
        PrintError::internal(
            format!("invalid Metal emitter module response: {error}"),
            "metal",
        )
    })?;
    if reply.programs.len() != items.len() {
        return Err(PrintError::internal(
            format!(
                "Metal emitter module response returned {} programs, expected {}",
                reply.programs.len(),
                items.len()
            ),
            "metal",
        ));
    }
    let mut expected_all = BTreeSet::new();
    let mut expected_order = Vec::new();
    let mut programs = Vec::with_capacity(items.len());
    for ((program, _), item) in items.iter().zip(reply.programs) {
        if item.entries.is_empty() {
            return Err(PrintError::internal(
                "Metal emitter module item returned no entries",
                "metal",
            ));
        }
        if item.isolated_msl.trim().is_empty() {
            return Err(PrintError::internal(
                "Metal emitter module item is missing isolated MSL",
                "metal",
            ));
        }
        validate_dispatch_entries(&item.dispatch, &item.isolated_msl)
            .map_err(|error| PrintError::internal(error, "metal"))?;
        let dispatch_entries: Vec<String> = item
            .dispatch
            .stages
            .iter()
            .map(|stage| stage.entry.clone())
            .collect();
        if item.entries != dispatch_entries {
            return Err(PrintError::internal(
                "Metal emitter module item entries disagree with dispatch stages",
                "metal",
            ));
        }
        build_printed(
            program,
            Artifact::Text(item.isolated_msl.clone()),
            &item.dispatch,
        )?;
        for entry in &item.entries {
            if !expected_all.insert(entry.clone()) {
                return Err(PrintError::internal(
                    format!("duplicate Metal module entry `{entry}`"),
                    "metal",
                ));
            }
            expected_order.push(entry.clone());
        }
        programs.push(EmittedMetalProgram {
            isolated_msl: item.isolated_msl,
            dispatch: item.dispatch,
            entries: item.entries,
        });
    }
    let expected_refs: BTreeSet<&str> = expected_all.iter().map(String::as_str).collect();
    validate_msl_entries(&expected_refs, &reply.msl)
        .map_err(|error| PrintError::internal(error, "metal"))?;
    let reply_entry_set: BTreeSet<String> = reply.entries.iter().cloned().collect();
    if reply.entries.len() != reply_entry_set.len() || reply_entry_set != expected_all {
        return Err(PrintError::internal(
            "Metal emitter module entry list disagrees with program stages",
            "metal",
        ));
    }
    if reply.entries != expected_order {
        return Err(PrintError::internal(
            "Metal emitter module entry order disagrees with program stages",
            "metal",
        ));
    }
    Ok(EmittedMetalModule {
        msl: reply.msl,
        entries: reply.entries,
        programs,
    })
}

/// Test-only replay selector for recorded standalone Metal emitter replies.
#[cfg(feature = "test-device")]
pub mod replay {
    use std::cell::Cell;
    use std::path::{Path, PathBuf};

    thread_local! {
        static REPLAY: Cell<bool> = const { Cell::new(false) };
        #[cfg(test)]
        static REPLAY_PATH: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
    }

    pub fn active() -> bool {
        REPLAY.get()
    }

    pub fn path() -> PathBuf {
        #[cfg(test)]
        if let Some(override_path) = REPLAY_PATH.with(|slot| slot.borrow().clone()) {
            return override_path;
        }
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/metal-emitter/faber-emit-metal")
    }

    pub struct Guard {
        previous_active: bool,
        #[cfg(test)]
        previous_path: Option<PathBuf>,
    }

    pub fn enter() -> Guard {
        Guard {
            previous_active: REPLAY.replace(true),
            #[cfg(test)]
            previous_path: REPLAY_PATH.with(|slot| slot.borrow_mut().take()),
        }
    }

    #[cfg(test)]
    pub(crate) fn enter_path(override_path: PathBuf) -> Guard {
        Guard {
            previous_active: REPLAY.replace(true),
            previous_path: REPLAY_PATH.with(|slot| slot.borrow_mut().replace(override_path)),
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            REPLAY.set(self.previous_active);
            #[cfg(test)]
            REPLAY_PATH.with(|slot| {
                *slot.borrow_mut() = self.previous_path.take();
            });
        }
    }
}

#[cfg(test)]
#[path = "device_kernels_metal_replay_test.rs"]
mod replay_tests;
