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

/// Ephemeral mTLS rendezvous bootstrap (`--cluster env` and `faber worker --join`).
pub(crate) mod bootstrap;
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

/// Validated cluster topology carried from CLI route checks to `clif-jit` session admission.
#[derive(Debug, Clone)]
pub struct ClusterTopology {
    pub(crate) config: client::ClusterConfig,
}

std::thread_local! {
    static STAGED_TOPOLOGY: std::cell::RefCell<Option<ClusterTopology>> =
        const { std::cell::RefCell::new(None) };
}

impl ClusterTopology {
    /// Read and validate a cluster topology file (JSON or TOML).
    ///
    /// # Errors
    /// Returns file, parse, membership, or shape validation errors as strings.
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        Ok(Self {
            config: client::ClusterConfig::read(path)?,
        })
    }

    /// Parse `--cluster env` rendezvous environment variables, run ephemeral mTLS bootstrap
    /// with `NUM_NODES - 1` remote workers, start Node 0's co-located worker, and return the
    /// synthesized validated topology.
    ///
    /// # Errors
    /// Returns env-contract, authentication, timeout, device-probe, or topology errors.
    pub fn from_env(options: &bootstrap::EnvBootstrapOptions) -> Result<Self, String> {
        let spec = bootstrap::EnvRendezvousSpec::from_env(options)?;
        Ok(Self {
            config: spec.bootstrap()?,
        })
    }

    /// Validate `--cluster env` environment variables without binding sockets or waiting for peers.
    ///
    /// # Errors
    /// Returns env-contract, token, or device conflict errors.
    pub fn validate_env(options: &bootstrap::EnvBootstrapOptions) -> Result<bool, String> {
        let spec = bootstrap::EnvRendezvousSpec::from_env(options)?;
        Ok(spec.device.is_gpu())
    }

    /// Stage an already-bootstrapped topology on the current thread so the JIT route consumes it
    /// once without re-running file reads or network rendezvous.
    pub fn stage(self) {
        STAGED_TOPOLOGY.with(|slot| {
            *slot.borrow_mut() = Some(self);
        });
    }

    /// Take any topology staged on the current thread.
    #[must_use]
    pub fn take_staged() -> Option<Self> {
        STAGED_TOPOLOGY.with(|slot| slot.borrow_mut().take())
    }

    /// Whether this cluster hosts GPU worker partitions (`Cuda`, `FakeCuda`, or `Metal`).
    #[must_use]
    pub fn is_gpu(&self) -> bool {
        self.config
            .workers
            .first()
            .is_some_and(|worker| worker.device.is_gpu())
    }

    /// Whether this cluster hosts CUDA-class GPU partitions (`Cuda` or `FakeCuda`).
    #[must_use]
    pub fn is_cuda(&self) -> bool {
        self.config.workers.first().is_some_and(|worker| {
            matches!(
                worker.device,
                config::WorkerDeviceKind::Cuda | config::WorkerDeviceKind::FakeCuda
            )
        })
    }

    /// Whether this cluster hosts Apple Metal GPU partitions.
    #[must_use]
    pub fn is_metal(&self) -> bool {
        self.config
            .workers
            .first()
            .is_some_and(|worker| worker.device == config::WorkerDeviceKind::Metal)
    }

    /// Class-accurate kernel-engine tag reported in `--stats` / `--stats-file`.
    #[must_use]
    pub fn engine_tag(&self) -> &'static str {
        if self.is_cuda() {
            "cuda-cluster"
        } else if self.is_metal() {
            "metal-cluster"
        } else {
            "cpu-cluster"
        }
    }

    /// Number of configured worker endpoints in this topology.
    #[must_use]
    pub fn worker_count(&self) -> u32 {
        u32::try_from(self.config.workers.len()).unwrap_or(u32::MAX)
    }

    /// Aggregate declared global partition count across all workers.
    ///
    /// # Errors
    /// Returns an error if the partition count overflows `u32`.
    pub fn partition_count(&self) -> Result<u32, String> {
        self.config.shape().map(|(partitions, _)| partitions)
    }

    /// Open and admit this validated cluster topology into a `SpanningRuntime`-backed `OpenedDevice`.
    ///
    /// # Errors
    /// Returns host errors for topology admission, worker TLS/handshake, or runtime setup failures.
    pub fn open(
        self,
    ) -> radix_device_core::HostResult<(radix_device_core::registry::OpenedDevice, String)> {
        open::open(self.config)
    }
}

/// Optional device-runtime extensions carried by `KernelRouting` into the `clif-jit` bridge.
#[derive(Default)]
pub struct KernelDeviceRouting {
    /// Sink for a device receipt after a JIT-host program finishes dispatching.
    pub stats_reporter: Option<
        std::rc::Rc<
            dyn Fn(
                crate::package::mir::DeviceRunReceipt,
                Option<radix_mir_values::RunnerStats>,
                i32,
            ),
        >,
    >,
    /// Validated GPU cluster topology to open instead of local device selection.
    pub cluster: Option<ClusterTopology>,
}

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

/// Join a Node 0 ephemeral rendezvous coordinator (`--join <host:port>`), receive signed
/// mTLS credentials in memory, and serve authenticated cluster work until coordinator shutdown.
///
/// # Errors
/// Returns bootstrap token, device-probe, connection, authentication, rejection, or worker
/// service errors as strings.
pub fn run_worker_join(options: &bootstrap::WorkerJoinOptions) -> Result<(), String> {
    bootstrap::run_worker_join(options)
}

pub use bootstrap::{EnvBootstrapOptions, WorkerJoinOptions};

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
