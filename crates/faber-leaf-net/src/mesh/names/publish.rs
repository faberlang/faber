//! Local machine name publication state machine for `faber:mesh`.
//!
//! Manages host-provisioned [`NameTrust`] configuration, atomic validation of
//! local [`MachineNames`] before state mutation, single-seal caching per
//! `(origin, incarnation, seq)`, 60-second renewal / 120-second record TTL
//! scheduling, and authenticated withdrawal tombstones.
//!
//! Naming is disabled by default, performs no network I/O, never reads system
//! clocks directly (callers inject `now_wall_ms` and `now_mono`), and never
//! exposes plaintext labels, signing seeds, or directory keys in errors.

use super::auth::{AuthError, EnclosingLsa, NameTrust, NameTrustConfig};
use super::{MachineNames, NameError, NameIndex, NameRecord};
use std::fmt;
use std::time::{Duration, Instant};

/// Validity window (120 seconds) sealed into each local machine name record.
pub const NAME_RECORD_TTL_MS: u64 = 120_000;

/// Renewal cadence (60 seconds) armed after sealing an active name record.
pub const NAME_RENEW_INTERVAL_MS: u64 = 60_000;

/// Structured error returned by [`LocalNameState`] configuration and publication updates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NamePublishError {
    /// Local naming trust has not been configured on this node.
    NotConfigured,
    /// `config.local_origin` did not match the local mesh node ID.
    OriginMismatch,
    /// Trust configuration failed validation (message is static and redacted).
    InvalidConfig(&'static str),
    /// Machine primary label or alias list violated naming rules.
    InvalidNames(NameError),
    /// Sealing a name record or withdrawal failed (tag is static and redacted).
    SealFailed(&'static str),
}

impl fmt::Display for NamePublishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotConfigured => f.write_str("local machine naming is not configured"),
            Self::OriginMismatch => {
                f.write_str("name trust local_origin does not match local mesh node id")
            }
            Self::InvalidConfig(reason) => {
                write!(f, "invalid local name trust configuration: {reason}")
            }
            Self::InvalidNames(err) => write!(f, "invalid local machine names: {err}"),
            Self::SealFailed(tag) => write!(f, "failed to seal local name claim: {tag}"),
        }
    }
}

impl std::error::Error for NamePublishError {}

impl From<NameError> for NamePublishError {
    fn from(err: NameError) -> Self {
        Self::InvalidNames(err)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LocalPublication {
    None,
    Active(MachineNames),
    Withdrawn,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SealedCache {
    incarnation: u64,
    seq: u64,
    expires_at: u64,
    bytes: Vec<u8>,
}

const fn map_config_error(err: &AuthError) -> NamePublishError {
    match err {
        AuthError::InvalidConfig(reason) => NamePublishError::InvalidConfig(reason),
        AuthError::RngUnavailable => {
            NamePublishError::InvalidConfig("system random source unavailable")
        }
        _ => NamePublishError::InvalidConfig("invalid name trust configuration"),
    }
}

const fn seal_error_tag(err: &AuthError) -> &'static str {
    match err {
        AuthError::NonceExhausted => "nonce_exhausted",
        AuthError::RecordTooLarge => "record_too_large",
        AuthError::InvalidNames(_) => "invalid_names",
        AuthError::InvalidConfig(_) => "invalid_config",
        AuthError::RngUnavailable => "rng_unavailable",
        _ => "seal_failed",
    }
}

/// Per-node local machine name publication state machine.
pub struct LocalNameState {
    trust: Option<NameTrust>,
    index: NameIndex,
    publication: LocalPublication,
    sealed_cache: Option<SealedCache>,
    renewal_due: Option<Instant>,
    last_seal_error: Option<&'static str>,
    #[cfg(test)]
    force_seal_error: Option<AuthError>,
}

impl Default for LocalNameState {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalNameState {
    /// Construct a disabled [`LocalNameState`] with no trust, names, or renewal timer.
    pub fn new() -> Self {
        Self {
            trust: None,
            index: NameIndex::new(),
            publication: LocalPublication::None,
            sealed_cache: None,
            renewal_due: None,
            last_seal_error: None,
            #[cfg(test)]
            force_seal_error: None,
        }
    }

    /// Whether a local [`NameTrust`] configuration is currently installed.
    pub const fn is_enabled(&self) -> bool {
        self.trust.is_some()
    }

    /// Whether the local node currently has an active name publication.
    pub const fn is_active(&self) -> bool {
        matches!(self.publication, LocalPublication::Active(_))
    }

    /// Currently published local [`MachineNames`], if active.
    pub const fn active_names(&self) -> Option<&MachineNames> {
        match &self.publication {
            LocalPublication::Active(names) => Some(names),
            LocalPublication::None | LocalPublication::Withdrawn => None,
        }
    }

    /// Whether the local publication state is currently an explicit withdrawal.
    pub const fn is_withdrawn(&self) -> bool {
        matches!(self.publication, LocalPublication::Withdrawn)
    }

    /// Next monotonic renewal deadline, if an active name record is scheduled for renewal.
    pub const fn renewal_due(&self) -> Option<Instant> {
        self.renewal_due
    }

    /// Static redacted error category from the most recent failed seal attempt, if any.
    pub const fn last_seal_error(&self) -> Option<&'static str> {
        self.last_seal_error
    }

    /// Cached expiry timestamp (wall-clock ms) of the currently sealed record, if any.
    pub fn cached_expires_at(&self) -> Option<u64> {
        self.sealed_cache.as_ref().map(|cache| cache.expires_at)
    }

    /// Borrow the installed [`NameTrust`], if configured.
    pub const fn trust(&self) -> Option<&NameTrust> {
        self.trust.as_ref()
    }

    /// Mutably borrow the installed [`NameTrust`], if configured.
    pub const fn trust_mut(&mut self) -> Option<&mut NameTrust> {
        self.trust.as_mut()
    }

    /// Borrow the node's private [`NameIndex`].
    pub const fn index(&self) -> &NameIndex {
        &self.index
    }

    /// Mutably borrow the node's private [`NameIndex`].
    pub const fn index_mut(&mut self) -> &mut NameIndex {
        &mut self.index
    }

    /// Verify a remote LSA's sealed name claim and atomically apply it to the local index.
    ///
    /// Leaves the index untouched when naming is disabled or verification fails.
    ///
    /// # Errors
    ///
    /// Returns [`AuthError::UnknownOrigin`] if local trust is not configured,
    /// or any [`AuthError`] returned by [`NameTrust::verify_and_apply`].
    pub fn verify_and_apply_remote(
        &mut self,
        enclosing: EnclosingLsa,
        wire: &[u8],
        now_wall_ms: u64,
    ) -> Result<(), AuthError> {
        let Some(trust) = self.trust.as_ref() else {
            return Err(AuthError::UnknownOrigin);
        };
        trust
            .verify_and_apply(&mut self.index, enclosing, wire, now_wall_ms)
            .map(|_| ())
    }

    /// Prune expired records and retain only active records whose origin still
    /// holds a pinned signing key and satisfies `keep(origin, record)`.
    pub fn reconcile_active(
        &mut self,
        now_wall_ms: u64,
        mut keep: impl FnMut(u16, &NameRecord) -> bool,
    ) {
        let Some(trust) = self.trust.as_ref() else {
            return;
        };
        self.index.prune(now_wall_ms);
        self.index
            .retain_origins(|origin, record| trust.has_pin(origin) && keep(origin, record));
    }

    /// Validate and install `config` for `my_id` without mutating state on failure.
    ///
    /// Returns `Ok(true)` when an existing `Active` or `Withdrawn` publication
    /// must be re-sealed under the new trust/epoch.
    ///
    /// # Errors
    ///
    /// Returns [`NamePublishError::OriginMismatch`] if `config.local_origin != my_id`,
    /// or [`NamePublishError::InvalidConfig`] if [`NameTrust::new`] rejects `config`.
    pub fn configure(
        &mut self,
        my_id: u16,
        config: NameTrustConfig,
    ) -> Result<bool, NamePublishError> {
        if config.local_origin != my_id {
            return Err(NamePublishError::OriginMismatch);
        }
        let trust = NameTrust::new(config).map_err(|err| map_config_error(&err))?;
        self.trust = Some(trust);
        self.index.clear();
        self.sealed_cache = None;
        self.renewal_due = None;
        self.last_seal_error = None;
        #[cfg(test)]
        {
            self.force_seal_error = None;
        }
        Ok(!matches!(self.publication, LocalPublication::None))
    }

    /// Validate and stage a new local primary name and alias list atomically.
    ///
    /// Leaves existing publication, cached bytes, local index, and renewal timer
    /// untouched if naming is unconfigured or label validation fails.
    ///
    /// # Errors
    ///
    /// Returns [`NamePublishError::NotConfigured`] if trust is not configured,
    /// or [`NamePublishError::InvalidNames`] if `primary` or `aliases` fail
    /// [`MachineNames::new`] validation.
    pub fn set(
        &mut self,
        primary: &str,
        aliases: &[String],
    ) -> Result<MachineNames, NamePublishError> {
        if self.trust.is_none() {
            return Err(NamePublishError::NotConfigured);
        }
        let names = MachineNames::new(primary, aliases)?;
        self.publication = LocalPublication::Active(names.clone());
        self.sealed_cache = None;
        self.last_seal_error = None;
        Ok(names)
    }

    /// Transition an active publication into an authenticated withdrawal state.
    ///
    /// Returns `Ok(true)` if an active publication moved to withdrawn (caller should
    /// originate an LSA to publish the withdrawal tombstone), or `Ok(false)` if
    /// already `None` or `Withdrawn`.
    ///
    /// # Errors
    ///
    /// Returns [`NamePublishError::NotConfigured`] if trust is not configured.
    pub fn clear(&mut self) -> Result<bool, NamePublishError> {
        if self.trust.is_none() {
            return Err(NamePublishError::NotConfigured);
        }
        match self.publication {
            LocalPublication::Active(_) => {
                self.publication = LocalPublication::Withdrawn;
                self.sealed_cache = None;
                self.renewal_due = None;
                self.last_seal_error = None;
                Ok(true)
            }
            LocalPublication::None | LocalPublication::Withdrawn => Ok(false),
        }
    }

    /// Disable local naming, tearing down trust, active/withdrawn publication,
    /// cached envelope, renewal deadline, and local name index.
    ///
    /// Returns `true` if naming had been enabled or held state prior to teardown.
    pub fn disable(&mut self) -> bool {
        let was_enabled = self.trust.is_some()
            || !matches!(self.publication, LocalPublication::None)
            || self.sealed_cache.is_some()
            || self.renewal_due.is_some()
            || self.index.active_len() > 0;
        self.trust = None;
        self.publication = LocalPublication::None;
        self.sealed_cache = None;
        self.renewal_due = None;
        self.last_seal_error = None;
        #[cfg(test)]
        {
            self.force_seal_error = None;
        }
        self.index.clear();
        was_enabled
    }

    /// Seal (at most once per `(origin, incarnation, seq)`) the current active
    /// name record or withdrawal tombstone for inclusion in an originated LSA.
    ///
    /// Returns `None` when naming is disabled, nothing is published, or sealing
    /// fails (recording a redacted static tag in [`Self::last_seal_error`] so
    /// ordinary LSA routing continues unaffected).
    pub fn seal_for_lsa(
        &mut self,
        origin: u16,
        incarnation: u64,
        seq: u64,
        now_wall_ms: u64,
        now_mono: Instant,
    ) -> Option<Vec<u8>> {
        let trust = self.trust.as_mut()?;
        if matches!(self.publication, LocalPublication::None) {
            return None;
        }
        if trust.local_origin() != origin {
            self.last_seal_error = Some("origin_mismatch");
            self.sealed_cache = None;
            self.renewal_due = None;
            return None;
        }
        if let Some(cached) = &self.sealed_cache
            && cached.incarnation == incarnation
            && cached.seq == seq
        {
            return Some(cached.bytes.clone());
        }

        let expires_at = now_wall_ms.saturating_add(NAME_RECORD_TTL_MS);

        #[cfg(test)]
        if let Some(err) = self.force_seal_error.as_ref() {
            self.last_seal_error = Some(seal_error_tag(err));
            self.sealed_cache = None;
            self.renewal_due = None;
            return None;
        }

        match &self.publication {
            LocalPublication::None => None,
            LocalPublication::Active(names) => {
                match trust.seal_record(incarnation, seq, expires_at, names) {
                    Ok(bytes) => {
                        self.sealed_cache = Some(SealedCache {
                            incarnation,
                            seq,
                            expires_at,
                            bytes: bytes.clone(),
                        });
                        self.index.upsert_names(
                            origin,
                            incarnation,
                            seq,
                            expires_at,
                            now_wall_ms,
                            names.clone(),
                        );
                        self.renewal_due =
                            Some(now_mono + Duration::from_millis(NAME_RENEW_INTERVAL_MS));
                        self.last_seal_error = None;
                        Some(bytes)
                    }
                    Err(err) => {
                        self.last_seal_error = Some(seal_error_tag(&err));
                        self.sealed_cache = None;
                        self.renewal_due = None;
                        None
                    }
                }
            }
            LocalPublication::Withdrawn => {
                match trust.seal_withdrawal(incarnation, seq, expires_at) {
                    Ok(bytes) => {
                        self.sealed_cache = Some(SealedCache {
                            incarnation,
                            seq,
                            expires_at,
                            bytes: bytes.clone(),
                        });
                        self.index.withdraw(origin, incarnation, seq);
                        self.renewal_due = None;
                        self.last_seal_error = None;
                        Some(bytes)
                    }
                    Err(err) => {
                        self.last_seal_error = Some(seal_error_tag(&err));
                        self.sealed_cache = None;
                        self.renewal_due = None;
                        None
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn set_forced_seal_error_for_test(&mut self, err: Option<AuthError>) {
        self.force_seal_error = err;
    }

    #[cfg(test)]
    pub(crate) fn sealed_cache_version_for_test(&self) -> Option<(u64, u64, u64)> {
        self.sealed_cache
            .as_ref()
            .map(|c| (c.incarnation, c.seq, c.expires_at))
    }
}

#[cfg(test)]
#[path = "publish_test.rs"]
mod tests;
