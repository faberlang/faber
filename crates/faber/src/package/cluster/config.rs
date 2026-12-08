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
    ARTIFACT_ABI, Admission, ChannelRole, DeviceClass, Digest, Identity, Incarnation, JobId,
    Limits, PROTOCOL_VERSION, SessionId, WorkerId,
};
use radix_device_cluster::{Credentials, TlsClientConfig, TlsServerConfig};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Paths to the single leaf certificate, private key, and trust root used for mutual TLS.
///
/// Deserialization rejects unknown fields; loading the files is deferred to `credentials`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct IdentityFiles {
    /// Path to the leaf certificate in DER form; its raw bytes are also used for membership
    /// hashing.
    pub certificate: PathBuf,
    /// Path to the matching private key in DER form.
    pub key: PathBuf,
    /// Path to one DER trust-root certificate.
    pub ca: PathBuf,
}

/// Declared resources for one globally numbered private CPU partition.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PartitionConfig {
    /// Global partition number; the coordinator requires the union of IDs to be dense from zero.
    pub id: u32,
    /// Nonzero CPU worker-thread count; validation also checks that per-worker totals fit `u32`.
    pub threads: u32,
    /// Nonzero private allocation budget in bytes; per-worker totals must fit `u64`.
    pub budget_bytes: u64,
}

/// Explicit certificate-bound identity of a coordinator or worker in this job.
///
/// Within a worker configuration, worker IDs and certificate digests must each be unique.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MemberConfig {
    /// Membership identity; zero denotes the coordinator in member entries, not a worker.
    pub worker: WorkerId,
    /// Incarnation distinguishing this member from earlier uses of the same worker ID.
    pub incarnation: Incarnation,
    /// Socket address for a worker; the coordinator entry is not required to have an address.
    pub endpoint: String,
    /// SHA-256 of the member's DER leaf certificate, used to bind transport trust to membership.
    pub certificate_sha256: Digest,
}

/// Serializable declaration consumed by a worker and by its coordinator-side client.
///
/// Call `validate` after constructing this directly; serde alone does not check resource or
/// membership invariants. The worker-file and cluster-file readers both validate it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ClusterWorkerConfig {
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
    /// Read the configured DER material into owned TLS credentials.
    ///
    /// # Errors
    /// Returns a role-labelled file-read error. Parsing and certificate/key compatibility checks
    /// are deferred to the TLS configuration constructors.
    pub fn credentials(&self) -> Result<Credentials, String> {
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
        for path in [&mut self.certificate, &mut self.key, &mut self.ca] {
            if path.is_relative() {
                *path = base.join(&*path);
            }
        }
    }
}

/// Return the running executable's SHA-256 identity for build compatibility during admission.
///
/// The CPU image provider caches the first result, including failure, for this process.
///
/// # Errors
/// Propagates executable-location or file-read failures from that cached computation.
pub(crate) fn executable_digest() -> Result<Digest, String> {
    Ok(Digest(
        crate::package::device::cpu_engine::executable_digest()?,
    ))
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
            || self.partitions.len() > radix_device_cluster::MAX_COLLECTION_ITEMS
            || self.members.len() > radix_device_cluster::MAX_COLLECTION_ITEMS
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
            if partition.threads == 0 || partition.budget_bytes == 0 || !ids.insert(partition.id) {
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

    /// Advertise this configuration's aggregate CPU budgets under the supplied identity and build.
    ///
    /// The caller supplies the role appropriate to its channel. Protocol/ABI versions, default
    /// transport limits, and zero optional feature bits come from the current implementation.
    ///
    /// # Errors
    /// Returns an error if thread/byte totals or the partition count overflow their wire fields.
    /// This does not replace `validate` or verify that `identity` is a configured member.
    pub fn admission(&self, identity: Identity, build: Digest) -> Result<Admission, String> {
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
        Ok(Admission {
            protocol: PROTOCOL_VERSION,
            artifact_abi: ARTIFACT_ABI,
            build,
            identity,
            device: DeviceClass::Cpu,
            partitions: u32::try_from(self.partitions.len())
                .map_err(|_| "worker partition count overflows")?,
            memory_bytes,
            threads,
            features: 0,
            limits: Limits::default(),
            partition_descriptors: Vec::new(),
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
