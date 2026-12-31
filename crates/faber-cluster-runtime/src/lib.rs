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
pub mod bootstrap;
/// Coordinator topology loading, process guards, and authenticated protocol clients.
pub mod client;
/// Per-worker membership, credential paths, and admission budgets.
pub mod config;
/// Generic recursive sub-cluster controller daemon (`faber controller`) and hierarchical bootstrap.
pub mod controller;
mod controller_server;
/// In-process worker effects with protocol-compatible receipt observation.
pub mod local;
pub mod open;
mod partition_table;
/// Multiplexed coordinator GPU remote-partition adapter and cross-node transfer fabric.
pub mod remote;
/// Device runtime adapter coordinating private stores from compiler-proven access facts.
pub mod runtime;
/// Recursive sub-cluster client adapter (`RemoteSubCluster`) and nested mesh opener.
pub mod subcluster;
/// Native prepared-artifact dispatch, worker state, and network service.
pub mod worker;

/// Validated cluster topology carried from CLI route checks to `clif-jit` session admission.
#[derive(Debug, Clone)]
pub struct ClusterTopology {
    pub config: client::ClusterConfig,
    /// Present when opened as a recursive N-dimensional sub-cluster mesh (`--cluster-mesh`).
    pub mesh: Option<subcluster::SubClusterMeshConfig>,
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
            mesh: None,
        })
    }

    /// Parse `--cluster env` rendezvous environment variables, run ephemeral mTLS bootstrap
    /// with `NUM_NODES - 1` remote workers (or `D_0` recursive controllers when `--cluster-mesh`
    /// has rank >= 3), and return the synthesized validated topology.
    ///
    /// # Errors
    /// Returns env-contract, authentication, timeout, device-probe, or topology errors.
    pub fn from_env(options: &bootstrap::EnvBootstrapOptions) -> Result<Self, String> {
        if let Some(mesh_spec) = options
            .cluster_mesh
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let parsed =
                radix_device_core::mesh::DeviceMesh::parse(mesh_spec).map_err(|err| err.message)?;
            if parsed.rank() >= 3 {
                let sub = controller::bootstrap_mesh_root(options, mesh_spec)?;
                return Ok(Self {
                    config: sub.cluster.clone(),
                    mesh: Some(sub),
                });
            }
        }
        let spec = bootstrap::EnvRendezvousSpec::from_env(options)?;
        Ok(Self {
            config: spec.bootstrap()?,
            mesh: None,
        })
    }

    /// Validate `--cluster env` environment variables without binding sockets or waiting for peers.
    ///
    /// # Errors
    /// Returns env-contract, token, or device conflict errors.
    pub fn validate_env(options: &bootstrap::EnvBootstrapOptions) -> Result<bool, String> {
        if let Some(mesh_spec) = options
            .cluster_mesh
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let parsed =
                radix_device_core::mesh::DeviceMesh::parse(mesh_spec).map_err(|err| err.message)?;
            if parsed.rank() >= 3 {
                return controller::validate_mesh_root_env(options, mesh_spec);
            }
        }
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

    /// Aggregate declared global partition count across all workers (or leaf partitions in a mesh).
    ///
    /// # Errors
    /// Returns an error if the partition count overflows `u32`.
    pub fn partition_count(&self) -> Result<u32, String> {
        if let Some(sub) = &self.mesh {
            return u32::try_from(sub.mesh.total_partitions())
                .map_err(|_| "mesh total partitions overflow u32".to_owned());
        }
        self.config.shape().map(|(partitions, _)| partitions)
    }

    /// Open and admit this validated cluster topology into a `SpanningRuntime`-backed `OpenedDevice`.
    ///
    /// # Errors
    /// Returns host errors for topology admission, worker TLS/handshake, or runtime setup failures.
    pub fn open(
        self,
    ) -> radix_device_core::HostResult<(radix_device_core::registry::OpenedDevice, String)> {
        if let Some(sub) = self.mesh {
            return subcluster::open_subcluster_mesh(sub);
        }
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
                faber_device_runtime::receipt::DeviceRunReceipt,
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

/// Run a recursive sub-cluster controller daemon (`faber controller ...`).
///
/// # Errors
/// Returns configuration, rendezvous, device-open, authentication, or service errors as strings.
pub fn run_controller(options: &controller::ControllerJoinOptions) -> Result<(), String> {
    controller::run_controller(options)
}

pub use bootstrap::{EnvBootstrapOptions, WorkerJoinOptions};
pub use controller::ControllerJoinOptions;
pub use radix_device_cluster;

/// Open a validated cluster topology (GPU or CPU) into an `AdmittedDeviceSession` without
/// printing its discovery receipt.
///
/// # Errors
/// Returns host admission or diagnostic errors if opening the cluster fails.
pub fn open_cluster_session(
    input: &std::path::Path,
    config: client::ClusterConfig,
) -> Result<faber_device_runtime::session::AdmittedDeviceSession, Vec<radix_diagnostics::Diagnostic>>
{
    let admit_start = std::time::Instant::now();
    let (opened, receipt) = open::open(config).map_err(|error| {
        vec![faber_device_runtime::host_factory::host_error_diagnostic(
            &error,
        )]
    })?;
    faber_device_runtime::session::AdmittedDeviceSession::admit_opened(
        input,
        opened,
        receipt,
        admit_start,
    )
}

/// Open a validated cluster topology (flat or recursive mesh) into an `AdmittedDeviceSession`
/// without printing its discovery receipt.
///
/// # Errors
/// Returns host admission or diagnostic errors if opening the cluster fails.
pub fn open_cluster_topology_session(
    input: &std::path::Path,
    topology: ClusterTopology,
) -> Result<faber_device_runtime::session::AdmittedDeviceSession, Vec<radix_diagnostics::Diagnostic>>
{
    let admit_start = std::time::Instant::now();
    let (opened, receipt) = topology.open().map_err(|error| {
        vec![faber_device_runtime::host_factory::host_error_diagnostic(
            &error,
        )]
    })?;
    faber_device_runtime::session::AdmittedDeviceSession::admit_opened(
        input,
        opened,
        receipt,
        admit_start,
    )
}
