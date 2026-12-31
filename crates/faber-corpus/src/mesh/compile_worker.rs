//! Fork-safe single-threaded resident compiler worker over synchronous `FCH1`.
//!
//! Serves `CompileCaseRequest` frames on `corpus:compile/<worker_id>` one at a time via
//! [`compile_stage::compile_case`], keeping `stdlib_bundle`, `FRONTMATTER_ROOT_PACKS`, and the
//! linked CLIF runtime warm across thousands of cases without ever spawning background threads.
//! This strictly preserves `is_single_threaded() == true` for `praefixum_isolate`'s `fork()`.

#[cfg(test)]
#[path = "compile_worker_test.rs"]
mod compile_worker_test;
#[path = "compile_worker_wire.rs"]
mod wire;

use self::wire::strip_unix_scheme;
#[cfg(unix)]
use self::wire::{SyncMeshClient, arg_to_value, value_to_reply};
#[cfg(unix)]
use super::super::manifest;
#[cfg(unix)]
use super::compile_stage::{self, CompileStageConfig};
use super::protocol::{self, MAX_WIRE_PAYLOAD_BYTES};
#[cfg(unix)]
use super::protocol::{CompileCaseRequest, PROTOCOL_VERSION, RegisterRequest, WorkerKind};
#[cfg(unix)]
use faber_leaf::faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, decode_value};
use std::ffi::OsString;
use std::path::PathBuf;

/// Desired stack ceiling matching `external.rs::CASE_STACK_BYTES` (64 MiB).
#[cfg(unix)]
const DESIRED_STACK_BYTES: libc::rlim_t = 64 * 1024 * 1024;

/// Parsed configuration for `--internal-corpus-compile-worker`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompileWorkerConfig {
    pub(crate) connect: PathBuf,
    pub(crate) worker_id: String,
    pub(crate) node_id: u16,
    pub(crate) coord_node_id: u16,
    pub(crate) library_home: Option<PathBuf>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) max_inflight_bytes: u64,
}

impl CompileWorkerConfig {
    /// Validate invariants shared by CLI parsing and direct test entrypoints.
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.connect.as_os_str().is_empty() {
            return Err("--connect must not be empty".to_owned());
        }
        protocol::validate_worker_id(&self.worker_id).map_err(|err| err.to_string())?;
        if self.node_id == self.coord_node_id {
            return Err("--node-id must differ from --coord-node-id".to_owned());
        }
        if self.max_inflight_bytes == 0 {
            return Err("--max-inflight-bytes must be greater than zero".to_owned());
        }
        Ok(())
    }

    #[cfg(unix)]
    fn stage_config(&self) -> CompileStageConfig {
        let mut cfg = CompileStageConfig::new("cpu");
        cfg.library_home.clone_from(&self.library_home);
        cfg.cache_dir.clone_from(&self.cache_dir);
        cfg
    }

    #[cfg(unix)]
    fn register_request(&self) -> RegisterRequest {
        RegisterRequest {
            protocol_version: PROTOCOL_VERSION,
            worker_id: self.worker_id.clone(),
            node_id: self.node_id.to_string(),
            route: protocol::compile_worker_route(&self.worker_id),
            kind: WorkerKind::Compile,
            slots: 1,
            max_inflight_bytes: self.max_inflight_bytes,
            capabilities: Vec::new(),
        }
    }
}

/// Parse arguments following `--internal-corpus-compile-worker`.
///
/// # Errors
///
/// Returns a descriptive error for unknown flags, duplicate flags, missing values,
/// invalid integers, or missing required options.
pub(crate) fn parse_args(args: &[OsString]) -> Result<CompileWorkerConfig, String> {
    let mut connect: Option<PathBuf> = None;
    let mut worker_id: Option<String> = None;
    let mut node_id: Option<u16> = None;
    let mut coord_node_id: Option<u16> = None;
    let mut library_home: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut max_inflight_bytes: Option<u64> = None;

    let mut idx = 0;
    while idx < args.len() {
        let flag = args[idx]
            .to_str()
            .ok_or_else(|| "compile worker argument is not valid UTF-8".to_owned())?;
        let raw_val = args
            .get(idx + 1)
            .ok_or_else(|| format!("missing value for `{flag}`"))?;
        idx += 2;
        match flag {
            "--connect" => {
                let text = raw_val
                    .to_str()
                    .ok_or_else(|| "--connect value is not valid UTF-8".to_owned())?;
                set_once(
                    &mut connect,
                    PathBuf::from(strip_unix_scheme(text)),
                    "--connect",
                )?;
            }
            "--worker-id" => {
                let text = raw_val
                    .to_str()
                    .ok_or_else(|| "--worker-id value is not valid UTF-8".to_owned())?;
                set_once(&mut worker_id, text.to_owned(), "--worker-id")?;
            }
            "--node-id" => set_once(&mut node_id, parse_u16(raw_val, "--node-id")?, "--node-id")?,
            "--coord-node-id" => set_once(
                &mut coord_node_id,
                parse_u16(raw_val, "--coord-node-id")?,
                "--coord-node-id",
            )?,
            "--library-home" => {
                set_once(&mut library_home, PathBuf::from(raw_val), "--library-home")?;
            }
            "--cache-dir" => set_once(&mut cache_dir, PathBuf::from(raw_val), "--cache-dir")?,
            "--max-inflight-bytes" => set_once(
                &mut max_inflight_bytes,
                parse_u64(raw_val, "--max-inflight-bytes")?,
                "--max-inflight-bytes",
            )?,
            other => return Err(format!("unrecognized argument `{other}`")),
        }
    }

    let cfg = CompileWorkerConfig {
        connect: connect.ok_or_else(|| "missing required `--connect`".to_owned())?,
        worker_id: worker_id.ok_or_else(|| "missing required `--worker-id`".to_owned())?,
        node_id: node_id.ok_or_else(|| "missing required `--node-id`".to_owned())?,
        coord_node_id: coord_node_id
            .ok_or_else(|| "missing required `--coord-node-id`".to_owned())?,
        library_home,
        cache_dir,
        max_inflight_bytes: max_inflight_bytes.unwrap_or(MAX_WIRE_PAYLOAD_BYTES as u64),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Entrypoint invoked from `faber_cli_core::run_cli_with_args_filtered` for
/// `--internal-corpus-compile-worker`.
///
/// # Errors
///
/// Returns an error when arguments are invalid, the host is unsupported, the process is not
/// single-threaded, the `FCH1` handshake/registration fails, or the socket encounters an error.
pub(crate) fn run_from_args(args: &[OsString]) -> Result<(), String> {
    let cfg = parse_args(args)?;
    run_worker(&cfg)
}

#[cfg(unix)]
fn run_worker(cfg: &CompileWorkerConfig) -> Result<(), String> {
    raise_stack_limit();
    if !is_single_threaded() {
        return Err("compile worker must start single-threaded for fork safety".to_owned());
    }
    init_runtime();
    run_client_loop(cfg, true).map(|_| ())
}

#[cfg(not(unix))]
fn run_worker(_cfg: &CompileWorkerConfig) -> Result<(), String> {
    Err("compile worker requires Unix".to_owned())
}

/// Initialize the embedded Norma bundle and CLIF runtime once per resident worker process.
#[cfg(unix)]
pub(super) fn init_runtime() {
    faber_package::library::install_stdlib_bundle();
    #[cfg(feature = "mir-clif")]
    faber_package::package::register_clif_runtime();
}

/// Raise the current process's soft `RLIMIT_STACK` up to 64 MiB (capped by `rlim_max`) without
/// spawning any extra thread.
#[cfg(unix)]
fn raise_stack_limit() {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `getrlimit` reads the calling process stack limit into a valid `rlimit`.
    if unsafe { libc::getrlimit(libc::RLIMIT_STACK, &mut limit) } != 0 {
        return;
    }
    let target = if limit.rlim_max == libc::RLIM_INFINITY {
        DESIRED_STACK_BYTES
    } else {
        DESIRED_STACK_BYTES.min(limit.rlim_max)
    };
    if limit.rlim_cur < target {
        limit.rlim_cur = target;
        // SAFETY: raises soft stack limit up to `rlim_max`; creates no threads.
        drop(unsafe { libc::setrlimit(libc::RLIMIT_STACK, &limit) });
    }
}

/// Return `true` only when the current process has exactly one live OS thread.
#[cfg(unix)]
pub(super) fn is_single_threaded() -> bool {
    super::super::unified_targets::is_single_threaded()
}

/// Connect over synchronous `FCH1`, register `corpus:compile/<worker_id>`, and serve
/// `CompileCaseRequest` frames sequentially until clean EOF. Returns requests served.
#[cfg(unix)]
pub(super) fn run_client_loop(
    cfg: &CompileWorkerConfig,
    enforce_single_thread: bool,
) -> Result<u64, String> {
    cfg.validate()?;
    let route = protocol::compile_worker_route(&cfg.worker_id);
    let mut client =
        SyncMeshClient::connect(&cfg.connect, cfg.node_id, cfg.coord_node_id, route.clone())?;
    client.handshake()?;
    client.register(&cfg.register_request())?;

    let stage_cfg = cfg.stage_config();
    let mut served: u64 = 0;

    while let Some(frame) = client.next_frame()? {
        if frame.kind != FrameKind::Open {
            client.handle_control_frame(&frame)?;
            continue;
        }
        let conv_id = frame.conv_id;
        let hops = frame.hops;
        if client.take_cancelled(conv_id) {
            continue;
        }
        if frame.route != route {
            client.reply_error(conv_id, hops, &format!("unknown route `{}`", frame.route))?;
            continue;
        }
        if (frame.flags & FLAG_END_STREAM) == 0 {
            client.reply_error(conv_id, hops, "streaming_request_unsupported")?;
            continue;
        }
        if enforce_single_thread && !is_single_threaded() {
            client.reply_error(conv_id, hops, "compile_worker_not_single_threaded")?;
            return Err("compile worker lost single-threaded invariant".to_owned());
        }
        let req = match decode_compile_request(&frame.payload) {
            Ok(req) => req,
            Err(err) => {
                client.reply_error(conv_id, hops, &err)?;
                continue;
            }
        };
        match execute_compile_request(&req, &stage_cfg) {
            Ok(value) => {
                client.reply_item(conv_id, hops, &value)?;
                served = served.saturating_add(1);
            }
            Err(err) => client.reply_error(conv_id, hops, &err)?,
        }
    }
    Ok(served)
}

#[cfg(unix)]
fn decode_compile_request(payload: &[u8]) -> Result<CompileCaseRequest, String> {
    let val = decode_value(payload).map_err(|err| format!("decode CompileCaseRequest: {err}"))?;
    CompileCaseRequest::decode_reply(&value_to_reply(val))
        .map_err(|err| format!("invalid CompileCaseRequest: {err}"))
}

#[cfg(unix)]
fn execute_compile_request(
    req: &CompileCaseRequest,
    stage_cfg: &CompileStageConfig,
) -> Result<faber_leaf::faber_channel_wire::protocol::Value, String> {
    let target_refs: Vec<&str> = req.targets.iter().map(String::as_str).collect();
    let set = manifest::load_single_manifest(std::path::Path::new(&req.input_path), &target_refs)
        .map_err(|err| format!("load manifest `{}`: {err}", req.input_path))?;
    let entry = set
        .cases
        .first()
        .ok_or_else(|| format!("no manifest case resolved for `{}`", req.input_path))?;
    let compiled = compile_stage::compile_case(req, entry, stage_cfg);
    let arg = compiled
        .response
        .encode_arg()
        .map_err(|err| format!("encode CompileCaseResponse: {err}"))?;
    Ok(arg_to_value(&arg))
}

fn set_once<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("duplicate `{flag}` argument"));
    }
    *slot = Some(value);
    Ok(())
}

fn parse_u16(raw: &OsString, flag: &str) -> Result<u16, String> {
    raw.to_str()
        .ok_or_else(|| format!("{flag} value is not valid UTF-8"))?
        .parse::<u16>()
        .map_err(|err| format!("invalid u16 for `{flag}`: {err}"))
}

fn parse_u64(raw: &OsString, flag: &str) -> Result<u64, String> {
    raw.to_str()
        .ok_or_else(|| format!("{flag} value is not valid UTF-8"))?
        .parse::<u64>()
        .map_err(|err| format!("invalid u64 for `{flag}`: {err}"))
}
