//! Worker configuration, credential loading, and admission capability construction.
//!
//! Files describe one worker's job/session identity, membership, private CPU partitions,
//! and budgets. `read` joins relative credential paths to the configuration's directory;
//! `validate` checks topology syntax and bounded, nonzero budgets without opening sockets
//! or reading credentials. It does not establish agreement with other workers: the
//! coordinator's `ClusterConfig::read` performs the cross-worker checks it requires.
//!
//! Credential and TLS constructors read DER files and return string errors rather than
//! compiler diagnostics. `worker` uses these inputs to bind a listener; `client` uses them
//! to authenticate coordinator connections. Admission advertises CPU resources and the
//! current protocol/ABI, not remote hardware discovered on the network.

use radix_device_cluster::{
    ARTIFACT_ABI, Admission, ChannelRole, Credentials, DeviceClass, Digest,
    FEATURE_AXIS_COLLECTIVE, FEATURE_GPU_ASYNC, FEATURE_PEER_FANOUT, Identity, Incarnation, JobId,
    Limits, MAX_COLLECTION_ITEMS, PROTOCOL_VERSION, PartitionDescriptor, SessionId,
    TlsClientConfig, TlsServerConfig, WorkerId,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Execution backend hosted by a cluster worker process.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkerDeviceKind {
    /// Private CPU partition runtimes (`radix-device-cpu`).
    #[default]
    Cpu,
    /// Real NVIDIA CUDA GPU partitions (`CudaRuntime<SystemCudaDriver>`).
    Cuda,
    /// Apple Metal GPU partitions (`MetalRuntime`, macOS only).
    Metal,
    /// In-memory CUDA simulation (`CudaRuntime<FakeCudaDriver>`) for CI and local multi-process tests.
    FakeCuda,
}

impl WorkerDeviceKind {
    /// Wire-level device class reported during protocol admission.
    #[must_use]
    pub const fn wire_device_class(self) -> DeviceClass {
        match self {
            Self::Cpu => DeviceClass::Cpu,
            Self::Cuda | Self::FakeCuda => DeviceClass::Cuda,
            Self::Metal => DeviceClass::Metal,
        }
    }

    /// Whether this worker hosts asynchronous GPU device runtimes.
    #[must_use]
    pub const fn is_gpu(self) -> bool {
        !matches!(self, Self::Cpu)
    }

    /// Canonical kebab-case CLI/config spelling for this device kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::FakeCuda => "fake-cuda",
        }
    }

    /// Parse a CLI or environment worker device spelling.
    ///
    /// # Errors
    /// Returns a human-readable error for unrecognized spellings.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            "fake-cuda" => Ok(Self::FakeCuda),
            other => Err(format!(
                "unsupported cluster worker device `{other}` (expected `cuda`, `metal`, `cpu`, or `fake-cuda`)"
            )),
        }
    }
}

/// Paths to the single leaf certificate, private key, and trust root used for mutual TLS.
///
/// Deserialization rejects unknown fields; loading the files is deferred to `credentials`.
/// Ephemeral bootstrap (`--cluster env` / `worker --join`) populates `inline` in memory so
/// ephemeral private keys never touch disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentityFiles {
    /// Path to the leaf certificate in DER form; its raw bytes are also used for membership
    /// hashing.
    pub certificate: PathBuf,
    /// Path to the matching private key in DER form.
    pub key: PathBuf,
    /// Path to one DER trust-root certificate.
    pub ca: PathBuf,
    /// Optional in-memory DER credentials synthesized by ephemeral bootstrap (never serialized).
    #[serde(skip)]
    pub inline: Option<Credentials>,
}

/// Declared resources for one globally numbered private worker partition.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartitionConfig {
    /// Global partition number; the coordinator requires the union of IDs to be dense from zero.
    pub id: u32,
    /// CPU worker-thread count; required nonzero for CPU workers and optional (default 0) for GPU workers.
    #[serde(default)]
    pub threads: u32,
    /// Nonzero private allocation budget in bytes; per-worker totals must fit `u64`.
    pub budget_bytes: u64,
    /// Optional explicit physical GPU ordinal for GPU workers (defaults to local partition index).
    #[serde(default)]
    pub device_ordinal: Option<u32>,
}

/// Explicit certificate-bound identity of a coordinator or worker in this job.
///
/// Within a worker configuration, worker IDs and certificate digests must each be unique.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemberConfig {
    /// Membership identity; zero denotes the coordinator in member entries, not a worker.
    pub worker: WorkerId,
    /// Incarnation distinguishing this member from earlier uses of the same worker ID.
    pub incarnation: Incarnation,
    /// Socket address for a worker; the coordinator entry is not required to have an address.
    pub endpoint: String,
    /// SHA-256 of the member's DER leaf certificate, used to bind transport trust to membership.
    pub certificate_sha256: Digest,
    /// Optional TLS SNI hostname or IP override; defaults to the endpoint host/IP.
    #[serde(default)]
    pub server_name: Option<String>,
}

impl MemberConfig {
    /// Resolve the TLS server name (DNS or IP SAN) to verify when connecting to this member.
    #[must_use]
    pub fn tls_server_name(&self) -> String {
        if let Some(name) = &self.server_name
            && !name.is_empty()
        {
            return name.clone();
        }
        self.endpoint
            .parse::<std::net::SocketAddr>()
            .map_or_else(|_| "localhost".to_owned(), |addr| addr.ip().to_string())
    }
}

/// Serializable declaration consumed by a worker and by its coordinator-side client.
///
/// Call `validate` after constructing this directly; serde alone does not check resource or
/// membership invariants. The worker-file and cluster-file readers both validate it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterWorkerConfig {
    /// Job namespace carried in every protocol envelope.
    pub job: JobId,
    /// Session namespace within the job; all configured workers must agree at coordinator load.
    pub session: SessionId,
    /// Membership identity; zero denotes the coordinator in member entries, not a worker.
    pub worker: WorkerId,
    /// Incarnation distinguishing this member from earlier uses of the same worker ID.
    pub incarnation: Incarnation,
    /// Listening socket address; non-loopback addresses require `allow_non_loopback`.
    pub endpoint: String,
    /// Device backend hosted by this worker (defaults to `cpu`).
    #[serde(default)]
    pub device: WorkerDeviceKind,
    /// Nonempty private partitions assigned to this worker; IDs must not repeat locally.
    pub partitions: Vec<PartitionConfig>,
    /// Worker TLS material; only these credential paths are resolved relative to a config file.
    pub identity: IdentityFiles,
    /// Bounded membership list containing coordinator ID zero and an exact self entry.
    pub members: Vec<MemberConfig>,
    /// Opt in to a non-loopback listening address; defaults to false. This does not disable TLS.
    #[serde(default)]
    pub allow_non_loopback: bool,
    /// Operation/socket timeout in milliseconds, defaulting to 30,000; valid range is 1..=300,000.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

/// Default per-operation timeout, separate from the client's shorter startup readiness budget.
fn default_timeout_ms() -> u64 {
    30_000
}

impl IdentityFiles {
    /// Construct an in-memory identity carrying ephemeral DER credentials (zero disk files).
    #[must_use]
    pub fn from_credentials(credentials: Credentials) -> Self {
        Self {
            certificate: PathBuf::new(),
            key: PathBuf::new(),
            ca: PathBuf::new(),
            inline: Some(credentials),
        }
    }

    /// Compute the SHA-256 digest of the leaf certificate (from memory or disk).
    ///
    /// # Errors
    /// Returns an error if no leaf certificate is present or the file cannot be read.
    pub fn leaf_certificate_digest(&self) -> Result<Digest, String> {
        if let Some(inline) = &self.inline {
            let leaf = inline
                .certificate_chain
                .first()
                .ok_or_else(|| "in-memory identity has empty certificate chain".to_owned())?;
            return Ok(Digest::of(leaf));
        }
        let bytes = std::fs::read(&self.certificate)
            .map_err(|error| format!("leaf certificate: {error}"))?;
        Ok(Digest::of(&bytes))
    }

    /// Read the configured DER material into owned TLS credentials.
    ///
    /// # Errors
    /// Returns a role-labelled file-read error. Parsing and certificate/key compatibility checks
    /// are deferred to the TLS configuration constructors.
    pub fn credentials(&self) -> Result<Credentials, String> {
        if let Some(inline) = &self.inline {
            return Ok(inline.clone());
        }
        Ok(Credentials {
            certificate_chain: vec![
                std::fs::read(&self.certificate)
                    .map_err(|error| format!("worker certificate: {error}"))?,
            ],
            private_key_der: std::fs::read(&self.key)
                .map_err(|error| format!("worker private key: {error}"))?,
            trust_roots: vec![
                std::fs::read(&self.ca).map_err(|error| format!("worker trust root: {error}"))?,
            ],
        })
    }

    /// Join relative credential paths to `base`; this does not canonicalize or read the files.
    fn resolve(&mut self, base: &Path) {
        if self.inline.is_some() {
            return;
        }
        for path in [&mut self.certificate, &mut self.key, &mut self.ca] {
            if path.is_relative() {
                *path = base.join(&*path);
            }
        }
    }
}

/// Return the running executable's SHA-256 identity for build compatibility during admission.
///
/// Cached once per process without coupling cluster admission to the CPU lane engine.
///
/// # Errors
/// Propagates executable-location or file-read failures from that cached computation.
pub fn executable_digest() -> Result<Digest, String> {
    static IDENTITY: OnceLock<Result<[u8; 32], String>> = OnceLock::new();
    IDENTITY
        .get_or_init(|| {
            let path = std::env::current_exe().map_err(|error| error.to_string())?;
            Digest::of_file(&path)
                .map(|digest| digest.0)
                .map_err(|error| error.to_string())
        })
        .clone()
        .map(Digest)
}

impl ClusterWorkerConfig {
    /// Load and validate a worker file, joining relative credential paths to its parent.
    ///
    /// An exact `json` extension selects JSON; every other extension selects TOML.
    ///
    /// # Errors
    /// Returns file, parse, or `validate` errors. Credential existence is not checked here.
    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes =
            std::fs::read_to_string(path).map_err(|error| format!("worker config: {error}"))?;
        let mut config: Self = if path.extension().is_some_and(|ext| ext == "json") {
            serde_json::from_str(&bytes).map_err(|error| format!("worker config: {error}"))?
        } else {
            toml::from_str(&bytes).map_err(|error| format!("worker config: {error}"))?
        };
        config
            .identity
            .resolve(path.parent().unwrap_or_else(|| Path::new(".")));
        config.validate()?;
        Ok(config)
    }

    /// Check one worker's address, budgets, identity, and membership before creating runtime state.
    ///
    /// Worker ID zero is reserved for the coordinator. Partition IDs must be unique, counts must
    /// fit protocol collection limits, and total thread and byte budgets must not overflow.
    /// Membership must contain ID zero and a self entry with matching incarnation and endpoint.
    /// This does not compare entire membership lists across workers or read certificates.
    ///
    /// # Errors
    /// Returns a string for malformed addresses, disallowed non-loopback listening, invalid
    /// timeouts, empty/duplicate partitions, invalid budgets, or missing/duplicate members.
    pub fn validate(&self) -> Result<(), String> {
        let endpoint: std::net::SocketAddr = self
            .endpoint
            .parse()
            .map_err(|_| "worker endpoint must be a socket address")?;
        if self.worker.0 == 0
            || self.partitions.is_empty()
            || self.partitions.len() > MAX_COLLECTION_ITEMS
            || self.members.len() > MAX_COLLECTION_ITEMS
            || self.timeout_ms == 0
            || self.timeout_ms > 300_000
            || (!endpoint.ip().is_loopback() && !self.allow_non_loopback)
        {
            return Err("invalid worker identity, endpoint, timeout or partition count".to_owned());
        }
        let mut ids = BTreeSet::new();
        let mut threads = 0u32;
        let mut bytes = 0u64;
        for partition in &self.partitions {
            let invalid_threads = !self.device.is_gpu() && partition.threads == 0;
            if invalid_threads || partition.budget_bytes == 0 || !ids.insert(partition.id) {
                return Err("invalid worker partition budget or duplicate id".to_owned());
            }
            threads = threads
                .checked_add(partition.threads)
                .ok_or("worker thread budgets overflow")?;
            bytes = bytes
                .checked_add(partition.budget_bytes)
                .ok_or("worker memory budgets overflow")?;
        }
        let mut workers = BTreeSet::new();
        let mut certificates = BTreeSet::new();
        for member in &self.members {
            if !workers.insert(member.worker)
                || !certificates.insert(member.certificate_sha256)
                || (member.worker.0 != 0
                    && member.endpoint.parse::<std::net::SocketAddr>().is_err())
            {
                return Err("invalid or duplicate worker membership".to_owned());
            }
        }
        if !workers.contains(&WorkerId(0))
            || !self.members.iter().any(|member| {
                member.worker == self.worker
                    && member.incarnation == self.incarnation
                    && member.endpoint == self.endpoint
            })
        {
            return Err("worker membership omits coordinator or self".to_owned());
        }
        Ok(())
    }

    /// Return this worker's identity using its configured incarnation and worker channel role.
    pub fn identity(&self) -> Identity {
        self.member_identity(self.worker, self.incarnation)
    }

    /// Build an identity from supplied IDs, assigning the coordinator role only to ID zero.
    ///
    /// This is a role constructor, not a membership lookup; it does not validate the supplied IDs.
    pub fn member_identity(&self, worker: WorkerId, incarnation: Incarnation) -> Identity {
        Identity {
            worker,
            incarnation,
            role: if worker.0 == 0 {
                ChannelRole::Coordinator
            } else {
                ChannelRole::Worker
            },
        }
    }

    /// Advertise this configuration's aggregate budgets under the supplied identity and build.
    ///
    /// For GPU worker roles where hardware descriptors have not yet been discovered
    /// (such as coordinator-side authorization templates), populates valid baseline
    /// descriptors from the configured partitions. Workers sending `Admitted` call
    /// [`Self::admission_with_descriptors`] with real discovered hardware descriptors.
    ///
    /// # Errors
    /// Returns an error if thread/byte totals or the partition count overflow their wire fields.
    /// This does not replace `validate` or verify that `identity` is a configured member.
    pub fn admission(&self, identity: Identity, build: Digest) -> Result<Admission, String> {
        let descriptors = if self.device.is_gpu() && identity.role == ChannelRole::Worker {
            self.partitions
                .iter()
                .map(|partition| PartitionDescriptor {
                    id: partition.id,
                    memory_bytes: partition.budget_bytes,
                    compute_major: 0,
                    compute_minor: 0,
                    sm_count: 0,
                    max_threads_per_workgroup: 1,
                    shared_memory_min_bytes: 0,
                    shared_memory_max_bytes: 0,
                    collective_width: 1,
                    unified_memory: false,
                    supports_fp16: false,
                    supports_bf16: false,
                    supports_fp64: false,
                })
                .collect()
        } else {
            Vec::new()
        };
        self.admission_with_descriptors(identity, build, descriptors)
    }

    /// Advertise this configuration's budgets along with discovered per-partition
    /// hardware descriptors.
    ///
    /// # Errors
    /// Returns an error if thread/byte totals or the partition count overflow their wire fields.
    pub fn admission_with_descriptors(
        &self,
        identity: Identity,
        build: Digest,
        partition_descriptors: Vec<PartitionDescriptor>,
    ) -> Result<Admission, String> {
        let memory_bytes = self
            .partitions
            .iter()
            .try_fold(0u64, |sum, partition| {
                sum.checked_add(partition.budget_bytes)
            })
            .ok_or_else(|| "worker budgets overflow".to_owned())?;
        let threads = self
            .partitions
            .iter()
            .try_fold(0u32, |sum, partition| sum.checked_add(partition.threads))
            .ok_or_else(|| "worker thread budgets overflow".to_owned())?;
        let features = if self.device.is_gpu() {
            FEATURE_GPU_ASYNC | FEATURE_PEER_FANOUT | FEATURE_AXIS_COLLECTIVE
        } else {
            0
        };
        Ok(Admission {
            protocol: PROTOCOL_VERSION,
            artifact_abi: ARTIFACT_ABI,
            build,
            identity,
            device: self.device.wire_device_class(),
            partitions: u32::try_from(self.partitions.len())
                .map_err(|_| "worker partition count overflows")?,
            memory_bytes,
            threads,
            features,
            limits: Limits::default(),
            partition_descriptors,
            non_peer_pairs: Vec::new(),
        })
    }

    /// Load server credentials and trust the certificate digests of all members except self.
    ///
    /// # Errors
    /// Returns credential-read or TLS-construction errors; this does not bind a listener.
    pub fn server_tls(&self) -> Result<TlsServerConfig, String> {
        TlsServerConfig::new(
            self.identity.credentials()?,
            self.members
                .iter()
                .filter(|member| member.worker != self.worker)
                .map(|member| member.certificate_sha256),
        )
        .map_err(|error| format!("worker TLS configuration: {error:?}"))
    }

    /// Load client credentials and allow peer certificates belonging to members other than self.
    ///
    /// # Errors
    /// Returns credential-read or TLS-construction errors; this does not open a connection.
    pub fn client_tls(&self) -> Result<TlsClientConfig, String> {
        TlsClientConfig::new(
            self.identity.credentials()?,
            self.members
                .iter()
                .filter(|member| member.worker != self.worker)
                .map(|member| member.certificate_sha256),
        )
        .map_err(|error| format!("worker TLS configuration: {error:?}"))
    }
}
