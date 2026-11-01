//! Explicit job membership and private runtime budgets for native workers.

use radix_device_cluster::{
    ARTIFACT_ABI, Admission, ChannelRole, DeviceClass, Digest, Identity, Incarnation, JobId,
    Limits, PROTOCOL_VERSION, SessionId, WorkerId,
};
use radix_device_cluster::{Credentials, TlsClientConfig, TlsServerConfig};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct IdentityFiles {
    /// DER leaf certificate, DER private key, and DER trust root.
    pub certificate: PathBuf,
    pub key: PathBuf,
    pub ca: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PartitionConfig {
    pub id: u32,
    pub threads: u32,
    pub budget_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MemberConfig {
    pub worker: WorkerId,
    pub incarnation: Incarnation,
    /// Empty only for the coordinator, which accepts no incoming data.
    pub endpoint: String,
    pub certificate_sha256: Digest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ClusterWorkerConfig {
    pub job: JobId,
    pub session: SessionId,
    pub worker: WorkerId,
    pub incarnation: Incarnation,
    pub endpoint: String,
    pub partitions: Vec<PartitionConfig>,
    pub identity: IdentityFiles,
    pub members: Vec<MemberConfig>,
    #[serde(default)]
    pub allow_non_loopback: bool,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

fn default_timeout_ms() -> u64 {
    30_000
}

impl IdentityFiles {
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

    fn resolve(&mut self, base: &Path) {
        for path in [&mut self.certificate, &mut self.key, &mut self.ca] {
            if path.is_relative() {
                *path = base.join(&*path);
            }
        }
    }
}

pub(crate) fn executable_digest() -> Result<Digest, String> {
    Ok(Digest(
        crate::package::device::cpu_engine::executable_digest()?,
    ))
}

impl ClusterWorkerConfig {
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

    pub fn identity(&self) -> Identity {
        self.member_identity(self.worker, self.incarnation)
    }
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
        })
    }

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
