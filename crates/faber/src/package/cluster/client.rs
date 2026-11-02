//! Product client for prepared worker effects. Ownership decisions live in core.

use super::config::{ClusterWorkerConfig, IdentityFiles, executable_digest};
use radix_device_cluster as wire;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use wire::transport::PeerAuthorization;
use wire::{Channel, CompletionId, Envelope, Message, RequestId};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ClusterConfig {
    pub coordinator: IdentityFiles,
    pub workers: Vec<ClusterWorkerConfig>,
    #[serde(default)]
    pub spawn_local: bool,
    /// Private stores in this process use the same ownership scheduler.
    #[serde(default)]
    pub local: bool,
}

impl ClusterConfig {
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let mut value: Self = if path.extension().is_some_and(|e| e == "json") {
            serde_json::from_str(&text).map_err(|e| e.to_string())?
        } else {
            toml::from_str(&text).map_err(|e| e.to_string())?
        };
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        let resolve = |files: &mut IdentityFiles| {
            for p in [&mut files.certificate, &mut files.key, &mut files.ca] {
                if p.is_relative() {
                    *p = base.join(&*p);
                }
            }
        };
        resolve(&mut value.coordinator);
        for worker in &mut value.workers {
            resolve(&mut worker.identity);
            worker.validate()?;
        }
        if value.workers.is_empty() {
            return Err("cluster has no workers".into());
        }
        let mut workers = std::collections::BTreeSet::new();
        let mut partitions = std::collections::BTreeSet::new();
        let job = value.workers[0].job;
        let session = value.workers[0].session;
        let coordinator = wire::Digest::of(
            &std::fs::read(&value.coordinator.certificate).map_err(|e| e.to_string())?,
        );
        for worker in &value.workers {
            if !workers.insert(worker.worker)
                || worker.job != job
                || worker.session != session
                || !worker
                    .members
                    .iter()
                    .any(|m| m.worker.0 == 0 && m.certificate_sha256 == coordinator)
            {
                return Err("cluster membership/job/coordinator differs between workers".into());
            }
            for p in &worker.partitions {
                if !partitions.insert(p.id) {
                    return Err("duplicate global partition id".into());
                }
            }
        }
        if partitions
            .iter()
            .copied()
            .ne(0..u32::try_from(partitions.len()).map_err(|_| "too many partitions")?)
        {
            return Err("cluster partition ids must be dense from zero".into());
        }
        value.workers.sort_by_key(|w| w.worker);
        Ok(value)
    }

    pub fn shape(&self) -> Result<(u32, u32), String> {
        self.workers
            .iter()
            .flat_map(|w| &w.partitions)
            .try_fold((0u32, 0u32), |(p, t), x| {
                Ok((
                    p.checked_add(1).ok_or("partition count overflow")?,
                    t.checked_add(x.threads).ok_or("thread count overflow")?,
                ))
            })
    }
}

pub(crate) struct WorkerProcess {
    child: Child,
    _directory: tempfile::TempDir,
}

fn prepare_worker_files(
    worker: u64,
    config: &[u8],
) -> Result<(tempfile::TempDir, PathBuf, std::fs::File), String> {
    let prefix = format!("faber-cluster-{}-{worker}-", std::process::id());
    let directory = tempfile::Builder::new()
        .prefix(&prefix)
        .tempdir()
        .map_err(|e| e.to_string())?;
    let path = directory.path().join("worker.json");
    std::fs::write(&path, config).map_err(|e| e.to_string())?;
    let log =
        std::fs::File::create(directory.path().join("worker.log")).map_err(|e| e.to_string())?;
    Ok((directory, path, log))
}

impl WorkerProcess {
    pub fn spawn(config: &ClusterWorkerConfig) -> Result<Self, String> {
        let bytes = serde_json::to_vec(config).map_err(|e| e.to_string())?;
        let (directory, path, log) = prepare_worker_files(config.worker.0, &bytes)?;
        let child = Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
            .arg("worker")
            .arg("--config")
            .arg(&path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log)
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            child,
            _directory: directory,
        })
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            self.child.kill().ok();
            self.child.wait().ok();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::prepare_worker_files;
    use std::fs;
    use std::os::unix::fs::symlink;

    #[test]
    fn worker_files_do_not_follow_symlinks_in_predictable_legacy_directory() {
        let targets = tempfile::tempdir().unwrap();
        let config_target = targets.path().join("protected-config");
        let log_target = targets.path().join("protected-log");
        fs::write(&config_target, b"keep config").unwrap();
        fs::write(&log_target, b"keep log").unwrap();

        let mut worker = u64::MAX;
        let legacy = loop {
            let candidate =
                std::env::temp_dir().join(format!("faber-cluster-{}-{worker}", std::process::id()));
            match fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    worker = worker.checked_sub(1).expect("available worker id");
                }
                Err(error) => panic!("create legacy test directory: {error}"),
            }
        };
        symlink(&config_target, legacy.join("worker.json")).unwrap();
        symlink(&log_target, legacy.join("worker.log")).unwrap();

        let (directory, path, log) = prepare_worker_files(worker, b"worker configuration").unwrap();
        drop(log);
        assert_ne!(path.parent(), Some(legacy.as_path()));
        assert_eq!(fs::read(&path).unwrap(), b"worker configuration");
        assert_eq!(fs::read(&config_target).unwrap(), b"keep config");
        assert_eq!(fs::read(&log_target).unwrap(), b"keep log");

        drop(directory);
        fs::remove_dir_all(legacy).unwrap();
    }
}

pub(crate) struct WorkerClient {
    pub config: ClusterWorkerConfig,
    channel: Channel,
    request: u64,
    coordinator: IdentityFiles,
    data_channels: Vec<(Option<CompletionId>, Box<WorkerClient>)>,
}

impl WorkerClient {
    pub fn connect(
        config: ClusterWorkerConfig,
        coordinator: &IdentityFiles,
    ) -> Result<Self, String> {
        let endpoint = config
            .endpoint
            .parse()
            .map_err(|_| "invalid worker endpoint")?;
        let own = config
            .members
            .iter()
            .find(|m| m.worker.0 == 0)
            .ok_or("coordinator missing")?;
        let peer = config
            .members
            .iter()
            .find(|m| m.worker == config.worker)
            .ok_or("worker missing")?;
        let tls = wire::TlsClientConfig::new(coordinator.credentials()?, [peer.certificate_sha256])
            .map_err(|e| format!("cluster TLS: {e:?}"))?;
        let started = Instant::now();
        let startup_budget = Duration::from_secs(5);
        let mut channel = loop {
            let remaining = startup_budget
                .checked_sub(started.elapsed())
                .filter(|remaining| !remaining.is_zero())
                .ok_or_else(|| format!("worker {} readiness deadline expired", config.worker.0))?;
            let timeout = remaining.min(Duration::from_millis(config.timeout_ms));
            match Channel::connect(
                endpoint,
                "localhost",
                &tls,
                wire::Limits::default(),
                timeout,
            ) {
                Ok(channel) => break channel,
                Err(wire::transport::TransportError::Io(error))
                    if error.kind() == std::io::ErrorKind::ConnectionRefused
                        && started.elapsed() < startup_budget =>
                {
                    std::thread::sleep(
                        Duration::from_millis(20)
                            .min(startup_budget.saturating_sub(started.elapsed())),
                    );
                }
                Err(error) => return Err(format!("worker {} connect: {error:?}", config.worker.0)),
            }
        };
        channel
            .set_timeout(Duration::from_millis(config.timeout_ms))
            .map_err(|e| format!("worker timeout: {e:?}"))?;
        let build = executable_digest()?;
        let available = config.admission(config.identity(), build)?;
        channel
            .authorize(PeerAuthorization {
                job: config.job,
                session: config.session,
                identity: config.identity(),
                certificate: peer.certificate_sha256,
                capabilities: available,
            })
            .map_err(|e| format!("worker authorization: {e:?}"))?;
        let identity = config.member_identity(own.worker, own.incarnation);
        let admission = config.admission(identity, build)?;
        let mut client = Self {
            config,
            channel,
            request: 0,
            coordinator: coordinator.clone(),
            data_channels: Vec::new(),
        };
        client.send(Message::Admit(admission))?;
        match client.receive()? {
            Message::Admitted(_) => Ok(client),
            other => Err(format!("worker did not admit: {other:?}")),
        }
    }

    fn send(&mut self, message: Message) -> Result<RequestId, String> {
        self.request = self.request.checked_add(1).ok_or("request id overflow")?;
        let request = RequestId(self.request);
        self.channel
            .send(&Envelope {
                job: self.config.job,
                session: self.config.session,
                request,
                message,
            })
            .map_err(|e| format!("worker {} send: {e:?}", self.config.worker.0))?;
        Ok(request)
    }

    fn receive(&mut self) -> Result<Message, String> {
        let envelope = self
            .channel
            .receive()
            .map_err(|e| format!("worker {} receive: {e:?}", self.config.worker.0))?;
        if let Message::Fault {
            code,
            logical_call,
            lane,
        } = envelope.message
        {
            return Err(format!(
                "worker {} fault {code:?} call {logical_call:?} lane {lane:?}",
                self.config.worker.0
            ));
        }
        Ok(envelope.message)
    }

    pub fn prepare(&mut self, id: wire::ArtifactId, bytes: &[u8]) -> Result<(), String> {
        self.send(Message::Prepare(wire::ArtifactSpec {
            id,
            abi: wire::ARTIFACT_ABI,
            bytes: bytes.len() as u64,
            digest: wire::Digest::of(bytes),
        }))?;
        if !matches!(self.receive()?, Message::Accepted { .. }) {
            return Err("artifact prepare not accepted".into());
        }
        for (chunk, data) in bytes.chunks(wire::MAX_CHUNK_BYTES).enumerate() {
            self.send(Message::ArtifactChunk {
                artifact: id,
                offset: (chunk * wire::MAX_CHUNK_BYTES) as u64,
                data: data.to_vec(),
            })?;
        }
        if !matches!(self.receive()?,Message::Prepared{artifact} if artifact==id) {
            return Err("artifact not prepared".into());
        }
        Ok(())
    }

    pub fn allocate(
        &mut self,
        partition: u32,
        handle: wire::RemoteHandle,
        bytes: u64,
    ) -> Result<(), String> {
        self.send(Message::Allocate {
            partition,
            handle,
            bytes,
            alignment: 16,
        })?;
        match self.receive()? {
            Message::Allocated { handle: h } if h == handle => Ok(()),
            _ => Err("allocation not acknowledged".into()),
        }
    }

    pub fn write(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        version: u64,
        data: &[u8],
    ) -> Result<(), String> {
        for (chunk, bytes) in data.chunks(wire::MAX_CHUNK_BYTES).enumerate() {
            self.send(Message::Write {
                handle,
                offset: offset + (chunk * wire::MAX_CHUNK_BYTES) as u64,
                version: wire::Version(version),
                data: bytes.to_vec(),
            })?;
            if !matches!(self.receive()?, Message::Completed { .. }) {
                return Err("write not acknowledged".into());
            }
        }
        Ok(())
    }

    pub fn read(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        bytes: u64,
        version: u64,
        after: u64,
    ) -> Result<Vec<u8>, String> {
        self.send(Message::Read {
            handle,
            offset,
            bytes,
            version: wire::Version(version),
            after: CompletionId(after),
        })?;
        let mut result = Vec::new();
        loop {
            match self.receive()? {
                Message::ReadChunk {
                    handle: h,
                    offset: at,
                    version: v,
                    data,
                    last,
                } if h == handle && at == offset + result.len() as u64 && v.0 == version => {
                    if result.len() as u64 + data.len() as u64 > bytes {
                        return Err("worker read exceeded request".into());
                    }
                    result.extend(data);
                    if last {
                        break;
                    }
                }
                _ => return Err("unexpected read response".into()),
            }
        }
        if result.len() as u64 != bytes {
            return Err("worker read incomplete".into());
        }
        Ok(result)
    }

    pub fn submit(&mut self, launches: Vec<wire::Launch>) -> Result<(), String> {
        self.send(Message::SubmitBatch { launches })?;
        if matches!(self.receive()?, Message::Accepted { .. }) {
            Ok(())
        } else {
            Err("batch not accepted".into())
        }
    }
    pub fn complete(&mut self, ids: &[CompletionId]) -> Result<(), String> {
        for id in ids {
            if !matches!(self.receive()?,Message::Completed{completion} if completion==*id) {
                return Err("wrong launch completion".into());
            }
        }
        Ok(())
    }
    pub fn transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        let completion = transfer.completion;
        self.send(Message::Transfer(transfer))?;
        if matches!(self.receive()?,Message::Completed{completion:id} if id==completion) {
            Ok(())
        } else {
            Err("transfer incomplete".into())
        }
    }
    pub fn reduce(
        &mut self,
        handle: wire::RemoteHandle,
        offset_bytes: u64,
        elements: u32,
        version: u64,
        after: u64,
        completion: u64,
    ) -> Result<i64, String> {
        self.send(Message::ReduceI32 {
            handle,
            offset_bytes,
            elements,
            version: wire::Version(version),
            after: CompletionId(after),
            completion: CompletionId(completion),
        })?;
        match self.receive()? {
            Message::ReducedI64 {
                completion: id,
                value,
            } if id.0 == completion => Ok(value),
            _ => Err("reduction incomplete".into()),
        }
    }
    pub fn release(&mut self, handle: wire::RemoteHandle) -> Result<(), String> {
        self.send(Message::Release { handle })?;
        if matches!(self.receive()?,Message::Released{handle:h} if h==handle) {
            Ok(())
        } else {
            Err("release incomplete".into())
        }
    }
    pub fn close(&mut self) -> Result<(), String> {
        self.send(Message::Close)?;
        if matches!(self.receive()?, Message::Closed) {
            Ok(())
        } else {
            Err("close incomplete".into())
        }
    }

    pub fn inspect(&mut self) -> Result<wire::WorkerStats, String> {
        self.send(Message::Inspect)?;
        match self.receive()? {
            Message::Stats(stats)
                if stats.worker == self.config.worker
                    && stats.incarnation == self.config.incarnation =>
            {
                Ok(stats)
            }
            _ => Err("worker inspection returned an unexpected identity or message".into()),
        }
    }
}

impl WorkerClient {
    /// One reusable authenticated data channel per concurrent halo snapshot.
    pub fn begin_transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        let completion = transfer.completion;
        let index = if let Some(index) = self
            .data_channels
            .iter()
            .position(|(pending, _)| pending.is_none())
        {
            index
        } else {
            let channel = Self::connect(self.config.clone(), &self.coordinator)?;
            self.data_channels.push((None, Box::new(channel)));
            self.data_channels.len() - 1
        };
        let (pending, channel) = &mut self.data_channels[index];
        let request = channel.send(Message::BeginTransfer(transfer))?;
        if !matches!(channel.receive()?, Message::Accepted { request: received } if received == request)
        {
            return Err("halo snapshot was not accepted".to_owned());
        }
        *pending = Some(completion);
        Ok(())
    }

    pub fn finish_transfers(&mut self, completions: &[CompletionId]) -> Result<(), String> {
        for completion in completions {
            let (pending, channel) = self
                .data_channels
                .iter_mut()
                .find(|(pending, _)| pending.as_ref() == Some(completion))
                .ok_or_else(|| "halo completion has no data channel".to_owned())?;
            if !matches!(channel.receive()?, Message::Completed { completion: received } if received == *completion)
            {
                return Err("halo transfer did not complete".to_owned());
            }
            *pending = None;
        }
        Ok(())
    }
}

impl WorkerClient {
    pub fn retire_completed(&mut self, through: CompletionId) -> Result<(), String> {
        self.send(Message::RetireCompleted { through })?;
        if matches!(self.receive()?, Message::Retired { through: acknowledged } if acknowledged == through)
        {
            Ok(())
        } else {
            Err("worker did not acknowledge the quiescent retirement barrier".to_owned())
        }
    }
}

impl WorkerClient {
    /// Stop a failed job without waiting on any remote acknowledgement.
    pub fn abort(&mut self) {
        self.channel.abort();
        for (_, channel) in &mut self.data_channels {
            channel.abort();
        }
    }
}
