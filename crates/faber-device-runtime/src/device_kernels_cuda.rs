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

    pub fn invoke(
        profile: &str,
        document: String,
        json: bool,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<String, String> {
        #[cfg(feature = "test-device")]
        if super::replay::active() {
            return invoke_at_inner(
                &super::replay::path(),
                true,
                profile,
                document,
                json,
                batch_size,
                metrics,
                session,
            );
        }
        let path = {
            let _timer = crate::receipt::PhaseTimer::start(&mut metrics.discovery_capability_ns);
            match discover("cuda") {
                Ok(path) => path,
                Err(error) => {
                    if let Some(session) = session {
                        session.invalidate(crate::emitter_session::EmitterBackend::Cuda);
                    }
                    return Err(error);
                }
            }
        };
        invoke_at_inner(
            &path, false, profile, document, json, batch_size, metrics, session,
        )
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
            path, false, profile, document, json, batch_size, metrics, None,
        )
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
            document,
            json,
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
        document: String,
        json: bool,
        batch_size: usize,
        metrics: &mut crate::receipt::KirEmitterMetrics,
        session: Option<&mut crate::emitter_session::EmitterSession>,
    ) -> Result<String, String> {
        crate::emitter_session::ensure_capabilities(
            session,
            crate::emitter_session::EmitterBackend::Cuda,
            path,
            replay,
            profile,
            metrics,
            || {
                let caps = capabilities(path, "cuda").map_err(|e| e.to_string())?;
                if caps.input_tiers.len() != 1
                    || caps.input_tiers[0].tier != Tier::Kir
                    || caps.kir_profile() != Some(profile)
                {
                    return Err(format!(
                        "CUDA emitter requires an incompatible KIR tier or profile for {profile}"
                    ));
                }
                Ok(())
            },
        )?;
        metrics.emit_processes = metrics.emit_processes.saturating_add(1);
        metrics.record_batch_size(batch_size);
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.child_invoke_ns);
        let mut cmd = Command::new(path);
        cmd.arg("emit");
        if json {
            cmd.arg("--json");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut pipe = child.stdin.take().ok_or("CUDA emitter stdin unavailable")?;
        let writer = std::thread::spawn(move || pipe.write_all(document.as_bytes()));
        let output = child.wait_with_output();
        let written = writer
            .join()
            .map_err(|_| "CUDA emitter stdin writer panicked")?;
        let output = output.map_err(|e| e.to_string())?;
        let refused = render_plugin_stderr(&output.stderr).map_err(|e| e.to_string())?;
        if refused || !output.status.success() {
            return Err(format!(
                "CUDA emitter refused KIR ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        written.map_err(|e| e.to_string())?;
        String::from_utf8(output.stdout).map_err(|e| e.to_string())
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
    let document = {
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.input_serialize_ns);
        let items = programs
            .iter()
            .map(|p| (p.clone(), target.clone()))
            .collect::<Vec<_>>();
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
    let mut actual = BTreeSet::new();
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
    if actual != expected {
        return Err(format!(
            "CUDA module entries disagree with lowered stages: expected {expected:?}, received {actual:?}"
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
struct Response {
    ptx: String,
    dispatch: DispatchRecord,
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
    session: Option<&mut crate::emitter_session::EmitterSession>,
) -> Result<Printed, String> {
    let document = {
        let _timer = crate::receipt::PhaseTimer::start(&mut metrics.input_serialize_ns);
        let doc =
            radix_kir::program_codec::encode_program(program, target).map_err(|e| e.to_string())?;
        format!("+++ sexp kir\n{doc}\n")
    };
    let text = protocol::invoke(&target.id.0, document, true, 1, metrics, session)?;
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.response_parse_validate_ns);
    let [reply]: [Response; 1] = serde_json::from_str(&text)
        .map_err(|e| format!("invalid CUDA emitter dispatch response: {e}"))?;
    let entries = radix_device_cuda::ptx_entry_signatures(&reply.ptx);
    let names: std::collections::BTreeSet<_> =
        reply.dispatch.stages.iter().map(|s| &s.entry).collect();
    if entries.len() != reply.dispatch.stages.len() || !names.into_iter().eq(entries.keys()) {
        return Err("CUDA emitter entries disagree with dispatch stages".into());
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
    if DispatchRecord::new(program, &printed).map_err(|e| e.to_string())? != reply.dispatch {
        return Err("CUDA emitter dispatch record differs from lowered KIR".into());
    }
    Ok(printed)
}

/// Test-only replay selector for recorded standalone CUDA emitter replies.
#[cfg(feature = "test-device")]
pub mod replay {
    use std::cell::Cell;
    use std::path::{Path, PathBuf};

    thread_local! { static REPLAY: Cell<bool> = const { Cell::new(false) }; }

    pub fn active() -> bool {
        REPLAY.get()
    }

    pub fn path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cuda-emitter/faber-emit-cuda")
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
#[path = "device_kernels_cuda_replay_test.rs"]
mod replay_tests;
