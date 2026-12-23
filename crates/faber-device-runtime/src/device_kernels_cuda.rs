//! Print already-lowered NVPTX programs through the installed CUDA plugin.
use radix_kir::{Artifact, DispatchRecord, Printed, PrintedStage, Program, Target};
use serde::Deserialize;

#[allow(dead_code, unused_imports)]
mod protocol {
    use std::io::Write;
    use std::path::Path;
    use std::process::{Command, Stdio};

    pub(crate) use faber_emitter_protocol::{
        Tier, capabilities, discover, parse_refusals, render_plugin_stderr,
    };

    pub(crate) enum RawInvokeError {
        Capability(String),
        Refused { message: String, stderr: String },
        InvalidResponse(String),
    }

    pub fn invoke(
        profile: &str,
        document: String,
        json: bool,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<String, String> {
        invoke_raw(profile, document, json, batch_size, metrics, session)
            .map_err(RawInvokeError::into_message)
    }

    impl RawInvokeError {
        pub(crate) fn into_message(self) -> String {
            match self {
                Self::Capability(msg)
                | Self::Refused { message: msg, .. }
                | Self::InvalidResponse(msg) => msg,
            }
        }
    }

    pub(crate) fn invoke_raw(
        profile: &str,
        document: String,
        json: bool,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        mut session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<String, RawInvokeError> {
        #[cfg(feature = "test-device")]
        if super::replay::active() {
            return invoke_at_inner(
                &super::replay::path(),
                true,
                profile,
                Payload::Document(document),
                json,
                batch_size,
                metrics,
                session,
            );
        }
        let path = resolve_cuda_path(metrics, session.as_deref_mut())?;
        invoke_at_inner(
            &path,
            false,
            profile,
            Payload::Document(document),
            json,
            batch_size,
            metrics,
            session,
        )
    }

    pub(super) fn try_invoke_sealed_programs(
        profile: &str,
        programs: &[(radix_kir::Program, radix_kir::Target)],
        json: bool,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        mut session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Option<Result<String, RawInvokeError>> {
        #[cfg(feature = "test-device")]
        if super::replay::active() {
            return None;
        }
        let path = match resolve_cuda_path(metrics, session.as_deref_mut()) {
            Ok(path) => path,
            Err(err) => return Some(Err(err)),
        };
        if !faber_emitter_protocol::in_process_emitter(&path).is_some_and(
            faber_emitter_protocol::faber_emitter_api::InProcessEmitter::supports_sealed_ir,
        ) {
            return None;
        }
        let owned = programs.to_vec();
        Some(invoke_at_inner(
            &path,
            false,
            profile,
            Payload::Sealed(&owned),
            json,
            programs.len(),
            metrics,
            session,
        ))
    }

    fn resolve_cuda_path(
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<std::path::PathBuf, RawInvokeError> {
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.discovery_capability_ns);
        match discover("cuda") {
            Ok(path) => Ok(path),
            Err(error) => {
                if let Some(session) = session {
                    session.invalidate(crate::emitter_session::EmitterBackend::Cuda);
                }
                Err(RawInvokeError::Capability(error))
            }
        }
    }

    enum Payload<'a> {
        Document(String),
        Sealed(&'a Vec<(radix_kir::Program, radix_kir::Target)>),
    }

    pub fn invoke_at(
        path: &Path,
        profile: &str,
        document: String,
        json: bool,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
    ) -> Result<String, String> {
        invoke_at_inner(
            path,
            false,
            profile,
            Payload::Document(document),
            json,
            batch_size,
            metrics,
            None,
        )
        .map_err(RawInvokeError::into_message)
    }

    pub fn invoke_at_with_session(
        path: &Path,
        profile: &str,
        document: String,
        json: bool,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: &mut crate::emitter_session::EmitterSession,
    ) -> Result<String, String> {
        invoke_at_inner(
            path,
            false,
            profile,
            Payload::Document(document),
            json,
            batch_size,
            metrics,
            Some(session),
        )
        .map_err(RawInvokeError::into_message)
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_at_inner(
        path: &Path,
        replay: bool,
        profile: &str,
        payload: Payload<'_>,
        json: bool,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<String, RawInvokeError> {
        crate::emitter_session::ensure_capabilities(
            session,
            crate::emitter_session::EmitterBackend::Cuda,
            path,
            replay,
            profile,
            metrics,
            || {
                let caps = capabilities(path, "cuda")
                    .map_err(|e| RawInvokeError::Capability(e.to_string()))?;
                if caps.input_tiers.len() != 1
                    || caps.input_tiers[0].tier != Tier::Kir
                    || caps.kir_profile() != Some(profile)
                {
                    return Err(RawInvokeError::Capability(format!(
                        "CUDA emitter requires an incompatible KIR tier or profile for {profile}"
                    )));
                }
                Ok(())
            },
        )?;
        metrics.emit_processes = metrics.emit_processes.saturating_add(1);
        metrics.record_batch_size(batch_size);
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.child_invoke_ns);
        let (success, status_label, stdout, stderr, written) =
            if let Some(emitter) = faber_emitter_protocol::in_process_emitter(path) {
                let options = faber_emitter_protocol::faber_emitter_api::EmitterOptions {
                    output_format: if json {
                        faber_emitter_protocol::faber_emitter_api::OutputFormat::Json
                    } else {
                        faber_emitter_protocol::faber_emitter_api::OutputFormat::Default
                    },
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
                match emitter.execute(request) {
                    Ok(payload) => (
                        true,
                        "exit status: 0".to_owned(),
                        payload.bytes,
                        Vec::new(),
                        Ok(()),
                    ),
                    Err(err) => (
                        false,
                        format!("exit status: {}", err.status()),
                        Vec::new(),
                        err.to_stderr_bytes(),
                        Ok(()),
                    ),
                }
            } else {
                let Payload::Document(document) = payload else {
                    return Err(RawInvokeError::Capability(
                        "external CUDA emitter requires text KIR document".into(),
                    ));
                };
                let mut args = vec!["emit".to_owned()];
                if json {
                    args.push("--json".to_owned());
                }
                let mut cmd = Command::new(path);
                cmd.args(&args);
                let mut child = cmd
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| RawInvokeError::Capability(e.to_string()))?;
                let mut pipe = child.stdin.take().ok_or_else(|| {
                    RawInvokeError::Capability("CUDA emitter stdin unavailable".into())
                })?;
                let writer = std::thread::spawn(move || pipe.write_all(document.as_bytes()));
                let output = child.wait_with_output();
                let written = writer.join().map_err(|_| {
                    RawInvokeError::Capability("CUDA emitter stdin writer panicked".into())
                })?;
                let output = output.map_err(|e| RawInvokeError::Capability(e.to_string()))?;
                (
                    output.status.success(),
                    output.status.to_string(),
                    output.stdout,
                    output.stderr,
                    written,
                )
            };
        let refused = render_plugin_stderr(&stderr)
            .map_err(|e| RawInvokeError::InvalidResponse(e.to_string()))?;
        if refused || !success {
            let stderr = String::from_utf8_lossy(&stderr).into_owned();
            let message = format!("CUDA emitter refused KIR ({status_label}): {stderr}");
            return Err(RawInvokeError::Refused { message, stderr });
        }
        written.map_err(|e| RawInvokeError::Capability(e.to_string()))?;
        String::from_utf8(stdout).map_err(|e| RawInvokeError::InvalidResponse(e.to_string()))
    }
}

pub fn installed() -> bool {
    #[cfg(feature = "test-device")]
    if replay::active() {
        return true;
    }
    protocol::discover("cuda").is_ok()
}

pub fn module(programs: &[Program], target: &Target) -> Result<String, String> {
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    module_with_metrics(programs, target, &mut metrics)
}

pub fn module_with_metrics(
    programs: &[Program],
    target: &Target,
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<String, String> {
    let items = programs
        .iter()
        .map(|p| (p.clone(), target.clone()))
        .collect::<Vec<_>>();
    if let Some(result) =
        protocol::try_invoke_sealed_programs(&target.id.0, &items, false, metrics, None)
    {
        return result.map_err(protocol::RawInvokeError::into_message);
    }
    let document = {
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.input_serialize_ns);
        let doc = radix_kir::program_codec::encode_programs(&items).map_err(|e| e.to_string())?;
        format!("+++ sexp kir\n{doc}\n")
    };
    let text = protocol::invoke(&target.id.0, document, false, programs.len(), metrics, None)?;
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.response_parse_validate_ns);
    validate_module_entries(
        programs
            .iter()
            .flat_map(|program| program.stages.iter().map(|stage| stage.name())),
        &text,
    )?;
    Ok(text)
}

/// Scan declared `.entry` symbols in PTX text, ignoring comments and string
/// literals, and fail closed on unterminated tokens or duplicate declarations.
fn scan_ptx_entries(text: &str) -> Result<std::collections::BTreeSet<String>, String> {
    let mut actual = std::collections::BTreeSet::new();
    let mut input = text;
    let mut entry_next = false;
    while !input.is_empty() {
        if let Some(line) = input.strip_prefix("//") {
            input = line.split_once('\n').map_or("", |(_, rest)| rest);
        } else if let Some(block) = input.strip_prefix("/*") {
            input = block
                .split_once("*/")
                .ok_or("unterminated CUDA module comment")?
                .1;
        } else if let Some(string) = input.strip_prefix('"') {
            // Debug file names and pragma strings can contain PTX keywords.
            let mut escaped = false;
            let end = string
                .char_indices()
                .find(|(_, c)| {
                    let closes = *c == '"' && !escaped;
                    escaped = *c == '\\' && !escaped;
                    closes
                })
                .ok_or("unterminated CUDA module string")?
                .0;
            input = &string[end + 1..];
        } else {
            let end = input
                .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$')))
                .unwrap_or(input.len());
            if end == 0 {
                input = &input[input.chars().next().map_or(0, char::len_utf8)..];
                continue;
            }
            let (token, rest) = input.split_at(end);
            if entry_next && !actual.insert(token.to_owned()) {
                return Err(format!("duplicate CUDA module entry {token}"));
            }
            entry_next = token == ".entry";
            input = rest;
        }
    }
    if entry_next {
        return Err("missing CUDA module entry name".into());
    }
    Ok(actual)
}

/// The NVPTX printer prefixes sanitized stage names and numbers collisions in module order.
fn validate_module_entries<'a>(
    stages: impl Iterator<Item = &'a str>,
    text: &str,
) -> Result<(), String> {
    use std::collections::BTreeSet;
    let mut expected = BTreeSet::new();
    for stage in stages {
        let name: String = stage
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let base = format!("kir_{name}");
        let mut symbol = base.clone();
        let mut suffix = 1;
        while !expected.insert(symbol) {
            suffix += 1;
            symbol = format!("{base}_{suffix}");
        }
    }
    let actual = scan_ptx_entries(text)?;
    if actual != expected {
        return Err(format!(
            "CUDA module entries disagree with lowered stages: expected {expected:?}, received {actual:?}"
        ));
    }
    Ok(())
}

/// Wire limits mirrored from `emitters/cuda/src/document.fab` (`default_kir_limits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchLimits {
    pub(crate) max_bytes: usize,
    pub(crate) max_nodes: usize,
    pub(crate) max_children: usize,
}

impl Default for BatchLimits {
    fn default() -> Self {
        Self {
            // `document.fab` checks `bytes <= 67_108_864`, `nodes < 2_097_152`,
            // and `children < 4_194_304` across the `+++ sexp kir` payload.
            max_bytes: 67_108_864,
            max_nodes: 2_097_151,
            max_children: 4_194_303,
        }
    }
}

/// Failure classification for batched CUDA emission so callers can distinguish
/// split/isolation cases from fail-closed protocol or capability errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BatchError {
    Capability(String),
    Codec(String),
    LimitExceeded(String),
    Refused { message: String, stderr: String },
    InvalidResponse(String),
}

impl From<protocol::RawInvokeError> for BatchError {
    fn from(error: protocol::RawInvokeError) -> Self {
        match error {
            protocol::RawInvokeError::Capability(msg) => Self::Capability(msg),
            protocol::RawInvokeError::Refused { message, stderr } => {
                Self::Refused { message, stderr }
            }
            protocol::RawInvokeError::InvalidResponse(msg) => Self::InvalidResponse(msg),
        }
    }
}

/// Count S-expression `(nodes, children)` for canonical output produced by
/// `radix_kir::program_codec` (JSON-escaped strings, no comments).
fn sexp_counts(text: &str) -> (usize, usize) {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut depth = 0usize;
    let mut nodes = 0usize;
    let mut children = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if b == b'(' {
            if depth > 0 {
                children = children.saturating_add(1);
            }
            nodes = nodes.saturating_add(1);
            depth = depth.saturating_add(1);
            i += 1;
        } else if b == b')' {
            depth = depth.saturating_sub(1);
            i += 1;
        } else if b == b'"' {
            if depth > 0 {
                children = children.saturating_add(1);
            }
            nodes = nodes.saturating_add(1);
            i += 1;
            let mut escaped = false;
            while i < bytes.len() {
                let c = bytes[i];
                i += 1;
                if escaped {
                    escaped = false;
                } else if c == b'\\' {
                    escaped = true;
                } else if c == b'"' {
                    break;
                }
            }
        } else {
            if depth > 0 {
                children = children.saturating_add(1);
            }
            nodes = nodes.saturating_add(1);
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'('
                && bytes[i] != b')'
            {
                i += 1;
            }
        }
    }
    (nodes, children)
}

/// Return the unique index in `programs` named by a single structured refusal
/// formatted as ``program `<name>` `` on `stderr`, or `None` when absent or ambiguous.
pub(crate) fn attributed_program_index(
    stderr: &str,
    programs: &[(Program, Target)],
) -> Option<usize> {
    let (refusals, _) = protocol::parse_refusals(stderr);
    let [refusal] = refusals.as_slice() else {
        return None;
    };
    let rest = refusal.message.strip_prefix("program `")?;
    let name = rest.split_once('`')?.0;
    let mut matched = None;
    for (idx, (program, _)) in programs.iter().enumerate() {
        if program.name == name {
            if matched.is_some() {
                return None;
            }
            matched = Some(idx);
        }
    }
    matched
}

#[derive(Deserialize)]
struct Response {
    name: String,
    target_id: String,
    ptx: String,
    dispatch: DispatchRecord,
    entries: Vec<String>,
}

fn validate_response(
    program: &Program,
    target: &Target,
    reply: Response,
) -> Result<(DispatchRecord, Printed), String> {
    if reply.name != program.name {
        return Err(format!(
            "CUDA emitter response program `{}` differs from requested `{}`",
            reply.name, program.name
        ));
    }
    if reply.target_id != target.id.0 {
        return Err(format!(
            "CUDA emitter response target `{}` differs from requested `{}`",
            reply.target_id, target.id
        ));
    }
    if reply.dispatch.program != program.name {
        return Err(format!(
            "CUDA emitter dispatch program `{}` differs from requested `{}`",
            reply.dispatch.program, program.name
        ));
    }
    if reply.dispatch.target != target.id {
        return Err(format!(
            "CUDA emitter dispatch target `{}` differs from requested `{}`",
            reply.dispatch.target, target.id
        ));
    }
    // Check declared `.entry` symbols lexically so duplicates or comments
    // cannot slip past `ptx_entry_signatures`'s map insertion.
    let scanned = scan_ptx_entries(&reply.ptx)?;
    let mut dispatch_entries = std::collections::BTreeSet::new();
    let mut stage_entries = Vec::with_capacity(reply.dispatch.stages.len());
    for stage in &reply.dispatch.stages {
        if !dispatch_entries.insert(stage.entry.clone()) {
            return Err(format!("duplicate CUDA dispatch entry `{}`", stage.entry));
        }
        stage_entries.push(stage.entry.clone());
    }
    if reply.entries != stage_entries {
        return Err("CUDA emitter response entries disagree with dispatch stages".into());
    }
    if scanned.len() != reply.dispatch.stages.len() || !dispatch_entries.iter().eq(scanned.iter()) {
        return Err("CUDA emitter entries disagree with dispatch stages".into());
    }
    let entries = radix_device_cuda::ptx_entry_signatures(&reply.ptx);
    if entries.len() != scanned.len() || !entries.keys().eq(scanned.iter()) {
        return Err("CUDA emitter entry signatures disagree with declared PTX entries".into());
    }
    for stage in &reply.dispatch.stages {
        let sizes = &entries[&stage.entry].param_sizes;
        if stage.bindings.len() != sizes.len() {
            return Err(format!(
                "CUDA entry {} has a different parameter count from its bindings",
                stage.entry
            ));
        }
        for (slot, (binding, width)) in stage.bindings.iter().zip(sizes).enumerate() {
            let expected = match &binding.source {
                radix_kir::BindingSource::Param(radix_kir::param::BoundParam::Scalar {
                    record,
                    ..
                }) => record.size,
                radix_kir::BindingSource::Constants(block) => block.size,
                _ => 8, // Device pointers occupy one PTX u64 parameter.
            };
            if binding.slot as usize != slot || expected != *width {
                return Err(format!(
                    "CUDA entry {} has an incompatible parameter at slot {slot}",
                    stage.entry
                ));
            }
        }
    }
    let printed = Printed {
        artifact: Artifact::Text(reply.ptx),
        stages: reply
            .dispatch
            .stages
            .iter()
            .map(|s| PrintedStage {
                entry: s.entry.clone(),
                launch: s.launch.clone(),
                bindings: s.bindings.clone(),
            })
            .collect(),
        extent_map: reply.dispatch.extent_map.clone(),
        scratch: reply.dispatch.scratch.clone(),
    };
    let record = DispatchRecord::new(program, &printed).map_err(|e| e.to_string())?;
    if record != reply.dispatch {
        return Err("CUDA emitter dispatch record differs from lowered KIR".into());
    }
    Ok((record, printed))
}

/// Emit one or more compatible CUDA programs via `emit --json` and validate
/// every response element before returning any artifact or dispatch record.
pub(crate) fn print_batch_with_session(
    programs: &[(Program, Target)],
    limits: BatchLimits,
    metrics: &mut crate::receipt::KirEmitterMetrics,
    session: &mut crate::emitter_session::EmitterSession,
) -> Result<Vec<(DispatchRecord, Printed)>, BatchError> {
    let Some((_, first_target)) = programs.first() else {
        return Err(BatchError::Codec("CUDA emit batch is empty".into()));
    };
    if programs
        .iter()
        .any(|(_, target)| target.id != first_target.id)
    {
        return Err(BatchError::Codec(
            "CUDA emit batch mixes incompatible target ids".into(),
        ));
    }
    let text = if let Some(result) = protocol::try_invoke_sealed_programs(
        &first_target.id.0,
        programs,
        true,
        metrics,
        Some(session),
    ) {
        result?
    } else {
        let document = {
            let _timer = crate::receipt::PhaseTimer::start(&mut metrics.input_serialize_ns);
            let doc = if programs.len() == 1 {
                radix_kir::program_codec::encode_program(&programs[0].0, &programs[0].1)
            } else {
                radix_kir::program_codec::encode_programs(programs)
            }
            .map_err(|e| BatchError::Codec(e.to_string()))?;
            let framed = format!("+++ sexp kir\n{doc}\n");
            let (nodes, children) = sexp_counts(&doc);
            if framed.len() > limits.max_bytes
                || nodes > limits.max_nodes
                || children > limits.max_children
            {
                return Err(BatchError::LimitExceeded(format!(
                    "CUDA emit batch exceeds wire limits (bytes={}/{}, nodes={}/{}, children={}/{})",
                    framed.len(),
                    limits.max_bytes,
                    nodes,
                    limits.max_nodes,
                    children,
                    limits.max_children
                )));
            }
            framed
        };
        protocol::invoke_raw(
            &first_target.id.0,
            document,
            true,
            programs.len(),
            metrics,
            Some(session),
        )?
    };
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.response_parse_validate_ns);
    let replies: Vec<Response> = serde_json::from_str(&text).map_err(|e| {
        BatchError::InvalidResponse(format!("invalid CUDA emitter dispatch response: {e}"))
    })?;
    if replies.len() != programs.len() {
        return Err(BatchError::InvalidResponse(format!(
            "CUDA emitter returned {} responses for {} requested programs",
            replies.len(),
            programs.len()
        )));
    }
    let mut validated = Vec::with_capacity(replies.len());
    for ((program, target), reply) in programs.iter().zip(replies) {
        validated
            .push(validate_response(program, target, reply).map_err(BatchError::InvalidResponse)?);
    }
    Ok(validated)
}

pub fn print(program: &Program, target: &Target) -> Result<Printed, String> {
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    print_with_metrics(program, target, &mut metrics)
}

pub fn print_with_metrics(
    program: &Program,
    target: &Target,
    metrics: &mut crate::receipt::KirEmitterMetrics,
) -> Result<Printed, String> {
    print_inner(program, target, metrics, None)
}

pub(crate) fn print_with_session(
    program: &Program,
    target: &Target,
    metrics: &mut crate::receipt::KirEmitterMetrics,
    session: &mut crate::emitter_session::EmitterSession,
) -> Result<Printed, String> {
    print_inner(program, target, metrics, Some(session))
}

fn print_inner(
    program: &Program,
    target: &Target,
    metrics: &mut crate::receipt::KirEmitterMetrics,
    mut session: Option<&mut crate::emitter_session::EmitterSession>,
) -> Result<Printed, String> {
    let single = [(program.clone(), target.clone())];
    let text = if let Some(result) = protocol::try_invoke_sealed_programs(
        &target.id.0,
        &single,
        true,
        metrics,
        session.as_deref_mut(),
    ) {
        result.map_err(protocol::RawInvokeError::into_message)?
    } else {
        let document = {
            let _timer = crate::receipt::PhaseTimer::start(&mut metrics.input_serialize_ns);
            let doc = radix_kir::program_codec::encode_program(program, target)
                .map_err(|e| e.to_string())?;
            format!("+++ sexp kir\n{doc}\n")
        };
        protocol::invoke(&target.id.0, document, true, 1, metrics, session)?
    };
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.response_parse_validate_ns);
    let [reply]: [Response; 1] = serde_json::from_str(&text)
        .map_err(|e| format!("invalid CUDA emitter dispatch response: {e}"))?;
    let (_, printed) = validate_response(program, target, reply)?;
    Ok(printed)
}

/// Test-only replay selector for recorded standalone CUDA emitter replies.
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
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cuda-emitter/faber-emit-cuda")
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
#[path = "device_kernels_cuda_replay_test.rs"]
mod replay_tests;
