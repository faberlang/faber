//! Explicit CPU cluster placement at the package execution boundary.
//!
//! This module loads topology/worker files, admits private stores, and hands an opened
//! logical CPU device to the package MIR execution route. It neither analyzes source nor
//! chooses a different device class when placement fails. `client` and `config` own file
//! contracts; `open` assembles partitions; `runtime` adapts compiler-owned access facts;
//! `worker` owns prepared-entry execution, also used in-process through `local`.
//!
//! Package execution checks topology shape before opening endpoints or preparing MIR.
//! Configuration and admission errors become diagnostics; later failures can retain partial
//! run measurements. Worker startup instead returns strings for the command layer to render.
//! Depending on topology, opening can create TLS connections, private native stores, or
//! worker subprocesses. The opened runtime owns their cleanup.

// The interpreted lane path of the CPU engine is retired (the native executor is the only
// launch path), and the cluster client ran the host program on the interpreter; their scaffolding
// is unreachable until it is deleted.
#![allow(dead_code)]

/// Coordinator topology loading, process guards, and authenticated protocol clients.
pub(crate) mod client;
/// Per-worker membership, credential paths, and admission budgets.
pub(crate) mod config;
/// In-process worker effects with protocol-compatible receipt observation.
pub(crate) mod local;
pub(crate) mod open;
mod partition_table;
/// Multiplexed coordinator GPU remote-partition adapter and cross-node transfer fabric.
pub(crate) mod remote;
/// Device runtime adapter coordinating private stores from compiler-proven access facts.
pub(crate) mod runtime;
/// Native prepared-artifact dispatch, worker state, and network service.
pub(crate) mod worker;

/// Run the worker service described by a JSON or TOML configuration file.
///
/// Relative credential paths are joined to the file's directory. This is a blocking service:
/// it initializes private CPU runtimes, reads TLS material, binds the configured endpoint,
/// and serves authenticated channels until coordinator shutdown or a fatal service error.
/// Readiness and service errors are written to stderr by the worker. It does not compile
/// package source; prepared worker artifacts arrive over the service protocol.
///
/// # Errors
/// Returns configuration read/parse/validation, executable-digest, runtime initialization,
/// TLS, listener, or propagated service errors as strings. Individual rejected channels can
/// be logged and refused without terminating the listener.
pub fn run_worker_file(path: &std::path::Path) -> Result<(), String> {
    worker::run_worker(&config::ClusterWorkerConfig::read(path)?)
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Run a package with explicit private CPU worker placement, without device-class fallback.
///
/// `compiler` supplies package analysis/execution policy, `input` locates the package source,
/// and `path` locates the cluster topology. Supplied partition/thread counts must equal the
/// topology's aggregate counts; `None` accepts the declared count. The caller's `host` handles
/// program effects. `collect_stats` controls measurement collection on the package route.
///
/// Admission precedes package MIR preparation. Success carries the device receipt and run
/// measurements, not a promise that source is accepted by every other execution target.
/// The route can start worker processes or open network connections and emits its admission
/// receipt to stderr. The session owns cleanup on both success and failure.
///
/// # Errors
/// Returns configuration diagnostics for invalid topology or shape disagreement, host
/// diagnostics for admission failure, and package analysis/lowering/execution diagnostics
/// thereafter. Execution failures may carry measurements from the portion that ran.
pub fn run_package<H: radix_mir_values::Host + ?Sized>(
    compiler: &radix::module::driver::Config,
    input: &std::path::Path,
    path: &std::path::Path,
    partitions: Option<u32>,
    threads: Option<u32>,
    host: &mut H,
    collect_stats: bool,
) -> Result<super::mir::DeviceSessionRun, super::mir::DeviceSessionFailure> {
    let error = |detail: String| {
        super::mir::DeviceSessionFailure::from(vec![
            super::mir::mir_issue_diag(input, "cluster_configuration_invalid", detail.clone())
                .with_arg("detail", detail),
        ])
    };
    let config = client::ClusterConfig::read(path).map_err(&error)?;
    let (count, workers) = config.shape().map_err(&error)?;
    if partitions.is_some_and(|n| n != count) || threads.is_some_and(|n| n != workers) {
        return Err(error(
            "requested partition/thread count differs from topology".into(),
        ));
    }
    let started = std::time::Instant::now();
    let (opened, receipt) = open::open(config).map_err(|error| {
        super::mir::DeviceSessionFailure::from(vec![super::host_factory::host_error_diagnostic(
            &error,
        )])
    })?;
    super::mir::run_package_on_opened_cluster(
        compiler,
        input,
        opened,
        receipt,
        started,
        host,
        collect_stats,
    )
}
