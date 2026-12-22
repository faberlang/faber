//! Session-scoped cache for verified external KIR emitter capability bindings.
//!
//! No process-global or on-disk cache is kept here: each `ModuleSink` owns one
//! [`EmitterSession`], so reuse ends with the preparation session and standalone
//! invocations continue to validate on every call.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use faber_emitter_protocol::{KIR_SCHEMA, Tier};

/// External KIR emitter backend whose capability binding is scoped separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EmitterBackend {
    Cuda,
    Metal,
}

/// Resolved executable identity captured from canonical path and file metadata.
///
/// WHY: Atomic replacement changes inode/dev, in-place overwrite changes size or
/// timestamps (`mtime`/`ctime_nsec`), permission edits change `mode`, and symlink
/// retargeting changes `canonical_path`. Comparing all of these detects replacement
/// without hashing multi-megabyte plugin binaries on every program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EmitterIdentity {
    canonical_path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
    #[cfg(unix)]
    mode: u32,
}

impl EmitterIdentity {
    /// Inspect `path` and return its canonical identity, or `None` if it cannot be resolved.
    pub(crate) fn inspect(path: &Path) -> Option<Self> {
        let exe_fallback;
        let target_path = if faber_emitter_protocol::in_process_emitter(path).is_some() {
            exe_fallback = std::env::current_exe().ok()?;
            exe_fallback.as_path()
        } else {
            path
        };
        let canonical_path = std::fs::canonicalize(target_path).ok()?;
        let meta = std::fs::metadata(&canonical_path).ok()?;
        #[cfg(unix)]
        let (dev, ino, ctime, ctime_nsec, mode) = {
            use std::os::unix::fs::MetadataExt;
            (
                meta.dev(),
                meta.ino(),
                meta.ctime(),
                meta.ctime_nsec(),
                meta.mode(),
            )
        };
        Some(Self {
            canonical_path,
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            dev,
            #[cfg(unix)]
            ino,
            #[cfg(unix)]
            ctime,
            #[cfg(unix)]
            ctime_nsec,
            #[cfg(unix)]
            mode,
        })
    }
}

/// Scope key for a single verified emitter capability binding.
#[derive(Clone, Debug, PartialEq, Eq)]
struct VerifiedBinding {
    replay: bool,
    identity: EmitterIdentity,
    tier: Tier,
    schema: u32,
    profile: String,
}

impl VerifiedBinding {
    fn matches(
        &self,
        replay: bool,
        identity: &EmitterIdentity,
        tier: Tier,
        schema: u32,
        profile: &str,
    ) -> bool {
        self.replay == replay
            && self.tier == tier
            && self.schema == schema
            && self.profile == profile
            && self.identity == *identity
    }
}

/// Session-scoped capability verification state for CUDA and Metal KIR emitters.
///
/// Holds at most one verified binding per backend so switching target profiles or
/// replacing the executable invalidates the prior binding explicitly.
#[derive(Clone, Debug, Default)]
pub(crate) struct EmitterSession {
    cuda: Option<VerifiedBinding>,
    metal: Option<VerifiedBinding>,
}

impl EmitterSession {
    fn slot(&self, backend: EmitterBackend) -> &Option<VerifiedBinding> {
        match backend {
            EmitterBackend::Cuda => &self.cuda,
            EmitterBackend::Metal => &self.metal,
        }
    }

    fn slot_mut(&mut self, backend: EmitterBackend) -> &mut Option<VerifiedBinding> {
        match backend {
            EmitterBackend::Cuda => &mut self.cuda,
            EmitterBackend::Metal => &mut self.metal,
        }
    }

    pub(crate) fn is_verified(
        &self,
        backend: EmitterBackend,
        replay: bool,
        identity: &EmitterIdentity,
        tier: Tier,
        schema: u32,
        profile: &str,
    ) -> bool {
        self.slot(backend)
            .as_ref()
            .is_some_and(|binding| binding.matches(replay, identity, tier, schema, profile))
    }

    pub(crate) fn record_verified(
        &mut self,
        backend: EmitterBackend,
        replay: bool,
        identity: EmitterIdentity,
        tier: Tier,
        schema: u32,
        profile: &str,
    ) {
        *self.slot_mut(backend) = Some(VerifiedBinding {
            replay,
            identity,
            tier,
            schema,
            profile: profile.to_owned(),
        });
    }

    pub(crate) fn invalidate(&mut self, backend: EmitterBackend) {
        *self.slot_mut(backend) = None;
    }
}

/// Validate `path`'s capabilities once per compatible session binding.
///
/// Reuses a verified binding only when backend, replay selection, resolved
/// executable identity, IR tier, schema version, and target profile all match.
/// Any miss invalidates the backend's previous binding before calling `validate`,
/// and a failed validation leaves the slot empty so stale state is never reused.
pub(crate) fn ensure_capabilities<E>(
    mut session: Option<&mut EmitterSession>,
    backend: EmitterBackend,
    path: &Path,
    replay: bool,
    profile: &str,
    metrics: &mut crate::receipt::KirEmitterMetrics,
    validate: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    let _timer = crate::receipt::PhaseTimer::start(&mut metrics.discovery_capability_ns);
    let tier = Tier::Kir;
    let schema = KIR_SCHEMA;
    let identity = EmitterIdentity::inspect(path);
    if let (Some(session), Some(identity)) = (session.as_deref(), identity.as_ref())
        && session.is_verified(backend, replay, identity, tier, schema, profile)
    {
        return Ok(());
    }
    if let Some(session) = session.as_deref_mut() {
        session.invalidate(backend);
    }
    metrics.capability_processes = metrics.capability_processes.saturating_add(1);
    validate()?;
    if let (Some(session), Some(identity)) = (session, identity) {
        session.record_verified(backend, replay, identity, tier, schema, profile);
    }
    Ok(())
}

#[cfg(test)]
#[path = "emitter_session_test.rs"]
mod tests;
