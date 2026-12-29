//! Coordinator-side topology loading and authenticated worker protocol effects.
//!
//! `ClusterConfig::read` validates each worker, checks shared job/session and coordinator
//! membership, and orders workers by ID. `WorkerClient` consumes that configuration and
//! prepared artifact bytes; it sends envelopes and checks operation-specific receipts.
//! Ownership, lane splitting, and buffer version policy belong to `runtime`, not this layer.
//!
//! Each client serializes control requests on one TLS channel. Halo snapshots can use
//! additional authenticated channels so a pending transfer does not block control traffic.
//! Most effects wait for their receipts; `submit`/`complete` and
//! `begin_transfer`/`finish_transfers` deliberately split acceptance from completion.
//! Errors are strings for the runtime to translate; requests are not retried after effects
//! may have begun. Optional local worker processes are owned by `WorkerProcess` and killed
//! and reaped on drop; externally managed workers are not process-owned here.

use super::config::{ClusterWorkerConfig, IdentityFiles, executable_digest};
use radix_device_cluster as wire;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use wire::transport::PeerAuthorization;
use wire::{Channel, CompletionId, Envelope, Message, RequestId};

/// Shutdown guard owning Node 0's co-located in-process worker thread created by `--cluster env`.
pub struct ColocatedWorkerGuard {
    stop: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<Result<(), String>>>>,
}

impl ColocatedWorkerGuard {
    /// Wrap a spawned co-located worker thread and its cooperative stop flag.
    #[must_use]
    pub fn new(stop: Arc<AtomicBool>, handle: JoinHandle<Result<(), String>>) -> Self {
        Self {
            stop,
            handle: Mutex::new(Some(handle)),
        }
    }
}

impl std::fmt::Debug for ColocatedWorkerGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ColocatedWorkerGuard")
    }
}

impl Drop for ColocatedWorkerGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let handle = self
            .handle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(handle) = handle {
            drop(handle.join());
        }
    }
}

/// Explicit coordinator topology; no worker discovery or automatic device substitution.
///
/// Unknown fields are rejected. Direct construction must uphold the invariants established
/// by `read`, especially nonempty workers and dense global partition IDs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterConfig {
    /// TLS material used by coordinator connections; membership binds its certificate to ID zero.
    pub coordinator: IdentityFiles,
    /// Worker declarations, sorted by worker ID by `read`; vector positions index runtime
    /// endpoints.
    pub workers: Vec<ClusterWorkerConfig>,
    /// Spawn a worker subprocess per declaration when not using in-process stores; defaults to
    /// false.
    #[serde(default)]
    pub spawn_local: bool,
    /// Use private stores in this process instead of sockets/subprocesses; defaults to false.
    ///
    /// This takes precedence over `spawn_local` but keeps the same ownership scheduler.
    #[serde(default)]
    pub local: bool,
    /// Optional co-located Node 0 worker thread synthesized by `--cluster env` (never serialized).
    #[serde(skip)]
    pub colocated_worker: Option<Arc<ColocatedWorkerGuard>>,
}

impl ClusterConfig {
    /// Validate an in-memory or file-loaded coordinator topology and sort workers by worker ID.
    ///
    /// # Errors
    /// Returns worker-validation failures or inconsistent job/session, coordinator certificate
    /// membership, and partition declarations.
    pub fn validate_and_sort(&mut self) -> Result<(), String> {
        for worker in &self.workers {
            worker.validate()?;
        }
        if self.workers.is_empty() {
            return Err("cluster has no workers".into());
        }
        let mut workers = std::collections::BTreeSet::new();
        let mut partitions = std::collections::BTreeSet::new();
        let job = self.workers[0].job;
        let session = self.workers[0].session;
        let device = self.workers[0].device;
        let coordinator = self.coordinator.leaf_certificate_digest()?;
        for worker in &self.workers {
            if !workers.insert(worker.worker)
                || worker.job != job
                || worker.session != session
                || worker.device != device
                || !worker
                    .members
                    .iter()
                    .any(|m| m.worker.0 == 0 && m.certificate_sha256 == coordinator)
            {
                return Err(
                    "cluster membership/job/device/coordinator differs between workers".into(),
                );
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
        self.workers.sort_by_key(|w| w.worker);
        Ok(())
    }

    /// Read JSON for an exact `json` extension, otherwise TOML, and validate coordinator topology.
    ///
    /// Credential paths are joined to the file's parent, not canonicalized. The coordinator leaf
    /// certificate is read to check its digest in every worker's coordinator member entry. Each
    /// worker is validated, worker IDs must be unique, and global partition IDs must be dense
    /// from zero with no duplicates. Entire membership lists are not compared for equality.
    ///
    /// # Errors
    /// Returns file/parse errors, worker-validation failures, or inconsistent job/session,
    /// coordinator certificate membership, and partition declarations. No workers are started.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let mut value: Self = if path.extension().is_some_and(|e| e == "json") {
            serde_json::from_str(&text).map_err(|e| e.to_string())?
        } else {
            toml::from_str(&text).map_err(|e| e.to_string())?
        };
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        let resolve = |files: &mut IdentityFiles| {
            if files.inline.is_some() {
                return;
            }
            for p in [&mut files.certificate, &mut files.key, &mut files.ca] {
                if p.is_relative() {
                    *p = base.join(&*p);
                }
            }
        };
        resolve(&mut value.coordinator);
        for worker in &mut value.workers {
            resolve(&mut worker.identity);
        }
        value.validate_and_sort()?;
        Ok(value)
    }

    /// Return total declared partition and CPU-thread counts, not discovered runtime resources.
    ///
    /// An empty declaration yields `(0, 0)`; callers requiring a usable topology must also
    /// validate.
    ///
    /// # Errors
    /// Returns an error when either `u32` total overflows.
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

/// Live child process plus temporary directory guarded by [`WorkerProcess`].
struct WorkerProcessInner {
    child: Child,
    _directory: tempfile::TempDir,
}

impl Drop for WorkerProcessInner {
    /// Reap owned children before the temporary directory (including its stderr log) is removed.
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            drop(self.child.kill());
            drop(self.child.wait());
        }
    }
}

type SharedWorkerProcess = std::sync::Arc<std::sync::Mutex<Option<WorkerProcessInner>>>;

static ACTIVE_WORKERS: std::sync::Mutex<
    Vec<std::sync::Weak<std::sync::Mutex<Option<WorkerProcessInner>>>>,
> = std::sync::Mutex::new(Vec::new());
static ATEXIT_REGISTERED: std::sync::Once = std::sync::Once::new();

extern "C" fn reap_spawned_workers_on_exit() {
    let entries = match ACTIVE_WORKERS.try_lock() {
        Ok(mut guard) => std::mem::take(&mut *guard),
        Err(_) => return,
    };
    for weak in entries {
        if let Some(shared) = weak.upgrade() {
            let taken = shared.try_lock().ok().and_then(|mut slot| slot.take());
            drop(taken);
        }
    }
}

fn register_worker_process(shared: &SharedWorkerProcess) {
    ATEXIT_REGISTERED.call_once(|| {
        unsafe extern "C" {
            fn atexit(cb: extern "C" fn()) -> std::ffi::c_int;
        }
        // SAFETY: `reap_spawned_workers_on_exit` is a plain `extern "C" fn()` that uses only
        // non-blocking `try_lock` on process-wide state and never unwinds.
        let _registered = unsafe { atexit(reap_spawned_workers_on_exit) };
    });
    if let Ok(mut guard) = ACTIVE_WORKERS.lock() {
        guard.retain(|entry| entry.strong_count() > 0);
        guard.push(std::sync::Arc::downgrade(shared));
    }
}

/// Ownership guard for one spawned worker and its serialized temporary configuration.
///
/// Drop best-effort kills and reaps a still-running child, then removes its temporary directory
/// and the serialized configuration and stderr log it contains. Also registers an `atexit` hook
/// so non-returning exits (such as host runtime traps inside `clif-jit`) still reap children and
/// remove temporary directories before process termination.
pub struct WorkerProcess {
    inner: SharedWorkerProcess,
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
    /// Serialize a worker configuration and start this executable's `worker --config` command.
    ///
    /// Standard input/output are discarded; stderr goes to `worker.log` in a process/worker-named
    /// temporary directory. This returns after spawning, not after readiness or admission.
    /// Credential paths are serialized unchanged; they must be suitable for the worker's
    /// temporary configuration location when it resolves relative paths.
    ///
    /// # Errors
    /// Returns serialization, temporary-file, executable-location, or process-spawn errors. Files
    /// created before a failed spawn are not rolled back by this function.
    pub fn spawn(config: &ClusterWorkerConfig) -> Result<Self, String> {
        let bytes = serde_json::to_vec(config).map_err(|e| e.to_string())?;
        let (directory, path, log) = prepare_worker_files(config.worker.0, &bytes)?;
        let child = faber_emitter_protocol::cli_reentry::cli_reentry()
            .map(|invocation| invocation.command())
            .map_err(|e| e.to_string())?
            .arg("worker")
            .arg("--config")
            .arg(&path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log)
            .spawn()
            .map_err(|e| e.to_string())?;
        let inner = std::sync::Arc::new(std::sync::Mutex::new(Some(WorkerProcessInner {
            child,
            _directory: directory,
        })));
        register_worker_process(&inner);
        Ok(Self { inner })
    }
}

impl Drop for WorkerProcess {
    /// Reap owned children before the temporary directory (including its stderr log) is removed.
    fn drop(&mut self) {
        let taken = self.inner.lock().ok().and_then(|mut slot| slot.take());
        drop(taken);
        if let Ok(mut guard) = ACTIVE_WORKERS.lock() {
            guard.retain(|entry| entry.strong_count() > 0);
        }
    }
}

#[cfg(test)]
#[path = "client_test.rs"]
mod tests;

/// Return an idle slot without treating a pending transfer as reusable.
fn idle_data_channel<C>(channels: &[(Option<CompletionId>, C)]) -> Option<usize> {
    channels.iter().position(|(pending, _)| pending.is_none())
}

/// Abort and remove one channel whose protocol stream can no longer be trusted.
fn discard_data_channel<C>(
    channels: &mut Vec<(Option<CompletionId>, C)>,
    index: usize,
    abort: impl FnOnce(&mut C),
) {
    let (_, mut channel) = channels.remove(index);
    abort(&mut channel);
}

/// Observe a completion and reclaim the channel only after its exact receipt is seen.
/// Failed observations abort and remove the desynchronized slot.
fn observe_data_transfer<C>(
    channels: &mut Vec<(Option<CompletionId>, C)>,
    completion: CompletionId,
    receive: impl FnOnce(&mut C) -> Result<CompletionId, String>,
    abort: impl FnOnce(&mut C),
) -> Result<(), String> {
    let index = channels
        .iter()
        .position(|(pending, _)| pending.as_ref() == Some(&completion))
        .ok_or_else(|| "halo completion has no data channel".to_owned())?;
    let result = match receive(&mut channels[index].1) {
        Ok(received) if received == completion => {
            channels[index].0 = None;
            Ok(())
        }
        Ok(_) => Err("halo transfer did not complete".to_owned()),
        Err(error) => Err(error),
    };
    if result.is_err() {
        discard_data_channel(channels, index, abort);
    }
    result
}

/// Abort and remove every bound channel while preserving idle reusable channels.
fn abandon_bound_channels<C>(
    channels: &mut Vec<(Option<CompletionId>, C)>,
    mut abort: impl FnMut(&mut C),
) {
    channels.retain_mut(|(pending, channel)| {
        if pending.is_some() {
            abort(channel);
            false
        } else {
            true
        }
    });
}

/// One admitted worker control channel plus reusable channels for pending halo snapshots.
///
/// Callers must preserve request/receipt ordering and use completion IDs from their runtime.
/// A returned protocol error may follow partial remote effects; it is not a rollback receipt.
pub struct WorkerClient {
    /// Worker declaration used for envelope namespaces, identity checks, and auxiliary connections.
    ///
    /// Keep it consistent with the admitted channel; mutating it does not renegotiate admission.
    pub config: ClusterWorkerConfig,
    channel: Channel,
    request: u64,
    coordinator: IdentityFiles,
    // `None` is an idle channel, not an unobserved or failed transfer.
    data_channels: Vec<(Option<CompletionId>, Box<WorkerClient>)>,
}

impl WorkerClient {
    /// Connect with coordinator credentials, authorize the configured peer, and exchange admission.
    ///
    /// Connection refusal is retried within a five-second startup budget. Other connection errors
    /// fail immediately. Established operations use the configured timeout; TLS uses `localhost`
    /// as server name and the worker member's certificate digest as the allowed peer.
    ///
    /// # Errors
    /// Returns malformed endpoint/membership, credential/build digest, timeout, transport, or
    /// admission errors. Callers should supply a validated worker configuration.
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
        // Retry only startup connection refusal, before admission or any effect can occur.
        // Replaying an established request after a timeout could duplicate worker effects.
        let server_name = peer.tls_server_name();
        let mut channel = loop {
            let remaining = startup_budget
                .checked_sub(started.elapsed())
                .filter(|remaining| !remaining.is_zero())
                .ok_or_else(|| format!("worker {} readiness deadline expired", config.worker.0))?;
            let timeout = remaining.min(Duration::from_millis(config.timeout_ms));
            match Channel::connect(
                endpoint,
                &server_name,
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

    /// Allocate a monotonically increasing channel-local request ID before sending the envelope.
    ///
    /// A send failure still consumes the ID; effects are never replayed automatically.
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

    /// Read one message, translating worker faults to strings with their call/lane context.
    ///
    /// Operation methods perform their own response-shape checks; this is not a response queue.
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

    /// Upload artifact bytes in bounded chunks and require a matching prepared-artifact receipt.
    ///
    /// # Errors
    /// Returns send/receive errors, rejected preparation, or a missing/mismatched final receipt.
    /// Partial uploads are not undone here; artifact validity is checked by the worker.
    pub fn prepare(&mut self, id: wire::ArtifactId, bytes: &[u8]) -> Result<(), String> {
        self.send(Message::Prepare(wire::ArtifactSpec {
            id,
            abi: wire::ARTIFACT_ABI,
            kind: wire::ArtifactKind::CpuImage,
            bytes: bytes.len() as u64,
            digest: wire::Digest::of(bytes),
            entries: Vec::new(),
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

    /// Allocate `bytes` in the named global partition with 16-byte alignment and a caller-owned
    /// handle.
    ///
    /// # Errors
    /// Returns transport/worker errors or an acknowledgement for a different handle. The worker
    /// checks handle identity, allocation limits, and partition availability.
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

    /// Publish bytes at a remote byte offset and version, acknowledging each bounded chunk.
    ///
    /// An empty slice sends nothing. The caller must provide a valid extent/version and must not
    /// overflow offset arithmetic when chunking a large write.
    ///
    /// # Errors
    /// Returns transport/worker errors or a non-completion receipt; earlier chunks may be written.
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
                last: true,
                ack: true,
            })?;
            if !matches!(self.receive()?, Message::Completed { .. }) {
                return Err("write not acknowledged".into());
            }
        }
        Ok(())
    }

    /// Read exactly `bytes` at `offset` and `version`, after the supplied producer completion.
    ///
    /// `after == 0` denotes already-ready state. The caller supplies a valid, non-overflowing
    /// extent and must request a nonempty range: this loop expects a final read chunk.
    ///
    /// # Errors
    /// Returns transport/worker errors, noncontiguous or mismatched chunks, excess bytes, or a
    /// final chunk that leaves the requested range incomplete.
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

    /// Submit an ordered launch batch and wait only for acceptance, not execution completion.
    ///
    /// # Errors
    /// Returns transport/worker errors or a non-acceptance receipt. Use `complete` before sending
    /// control requests whose replies would be confused with outstanding launch completions.
    pub fn submit(&mut self, launches: Vec<wire::Launch>) -> Result<(), String> {
        self.send(Message::SubmitBatch { launches })?;
        if matches!(self.receive()?, Message::Accepted { .. }) {
            Ok(())
        } else {
            Err("batch not accepted".into())
        }
    }

    /// Observe one completion for each expected ID in order; an empty list consumes no messages.
    ///
    /// # Errors
    /// Returns transport/worker errors or the first absent, unexpected, or out-of-order completion.
    pub fn complete(&mut self, ids: &[CompletionId]) -> Result<(), String> {
        for id in ids {
            if !matches!(self.receive()?,Message::Completed{completion} if completion==*id) {
                return Err("wrong launch completion".into());
            }
        }
        Ok(())
    }

    /// Request a source-side peer/store copy and wait for its exact transfer completion.
    ///
    /// The caller supplies version, producer/consumer dependencies, and a fresh completion ID.
    ///
    /// # Errors
    /// Returns transport/worker errors or an unexpected completion receipt.
    pub fn transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        let completion = transfer.completion;
        self.send(Message::Transfer(transfer))?;
        if matches!(self.receive()?,Message::Completed{completion:id} if id==completion) {
            Ok(())
        } else {
            Err("transfer incomplete".into())
        }
    }

    /// Request a signed-i32 range reduction and return the worker's i64 partial sum.
    ///
    /// Offsets are bytes, `elements` counts four-byte little-endian cells, and `after == 0` means
    /// ready. `completion` must be fresh in the worker dependency namespace.
    ///
    /// # Errors
    /// Returns transport/worker errors or a reduction receipt with a different completion ID.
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

    /// Release a remote allocation and require its handle-specific acknowledgement.
    ///
    /// # Errors
    /// Returns transport/worker errors or a missing/mismatched release receipt.
    pub fn release(&mut self, handle: wire::RemoteHandle) -> Result<(), String> {
        self.send(Message::Release { handle })?;
        if matches!(self.receive()?,Message::Released{handle:h} if h==handle) {
            Ok(())
        } else {
            Err("release incomplete".into())
        }
    }

    /// Request orderly job closure on the coordinator channel and wait for acknowledgement.
    ///
    /// # Errors
    /// Returns transport/worker errors or a non-closure receipt. This does not reap subprocesses.
    pub fn close(&mut self) -> Result<(), String> {
        self.send(Message::Close)?;
        if matches!(self.receive()?, Message::Closed) {
            Ok(())
        } else {
            Err("close incomplete".into())
        }
    }

    /// Fetch a worker statistics receipt matching the configured worker ID and incarnation.
    ///
    /// # Errors
    /// Returns transport/worker errors or an unexpected message/identity; no aggregate is built
    /// here.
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
    /// Accept a halo snapshot on an idle auxiliary channel, opening one if necessary.
    ///
    /// One pending completion occupies each authenticated channel. Acceptance must echo the
    /// request ID; the channel is reusable only after `finish_transfers` observes completion.
    ///
    /// # Errors
    /// Returns connection, transport, worker, or acceptance-correlation errors.
    pub fn begin_transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        let completion = transfer.completion;
        let index = if let Some(index) = idle_data_channel(&self.data_channels) {
            index
        } else {
            let channel = Self::connect(self.config.clone(), &self.coordinator)?;
            self.data_channels.push((None, Box::new(channel)));
            self.data_channels.len() - 1
        };
        let result = {
            let (pending, channel) = &mut self.data_channels[index];
            (|| {
                let request = channel.send(Message::BeginTransfer(transfer))?;
                if !matches!(channel.receive()?, Message::Accepted { request: received } if received == request)
                {
                    return Err("halo snapshot was not accepted".to_owned());
                }
                *pending = Some(completion);
                Ok(())
            })()
        };
        if result.is_err() {
            discard_data_channel(&mut self.data_channels, index, |channel| channel.abort());
        }
        result
    }

    /// Observe the named pending snapshots and release their channels for reuse.
    ///
    /// An empty list is a no-op; channels for earlier successful completions remain reusable
    /// if observation of a later one fails.
    ///
    /// # Errors
    /// Returns an error for an unknown completion, transport/worker failure, or mismatched receipt.
    pub fn finish_transfers(&mut self, completions: &[CompletionId]) -> Result<(), String> {
        for completion in completions {
            observe_data_transfer(
                &mut self.data_channels,
                *completion,
                |channel| match channel.receive()? {
                    Message::Completed { completion } => Ok(completion),
                    _ => Err("halo transfer did not complete".to_owned()),
                },
                |channel| channel.abort(),
            )?;
        }
        Ok(())
    }

    /// Abort and drop every pending auxiliary channel, preserving idle channels.
    ///
    /// This is used when a halo group is abandoned before every completion can be observed.
    pub fn abandon_transfers(&mut self) {
        abandon_bound_channels(&mut self.data_channels, |channel| channel.abort());
    }
}

impl WorkerClient {
    /// Ask the worker to retire dependency IDs through an acknowledged quiescent frontier.
    ///
    /// The caller must first observe all launches/transfers and stop referring to retired IDs.
    ///
    /// # Errors
    /// Returns transport/worker errors or an acknowledgement with a different frontier.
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
    /// Abort control and auxiliary sockets without waiting for remote acknowledgement.
    ///
    /// Does not send an orderly close or manage subprocesses; failure cleanup owns those.
    pub fn abort(&mut self) {
        self.channel.abort();
        for (_, channel) in &mut self.data_channels {
            channel.abort();
        }
    }
}

#[cfg(test)]
#[path = "client_transfer_test.rs"]
mod transfer_pool_tests;
