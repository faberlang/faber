//! Per-node private machine name table (`MachineNames`, `NameIndex`) for `faber:mesh`.
//!
//! Maps short ASCII DNS host labels (primary names and aliases) to `u16` mesh
//! origins with monotonic `(incarnation, seq)` versioning, explicit expiry
//! timestamps, and deterministic multi-owner conflict reporting. Labels are
//! pure machine identifiers and carry no service, transport, or address
//! semantics.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub mod auth;
pub mod delivery;
pub mod publish;
pub mod resolve;

/// Maximum byte length of a normalized machine label (after stripping an optional trailing `.`).
pub const MAX_LABEL_LEN: usize = 63;

/// Maximum number of raw alias entries accepted by [`MachineNames::new`] before deduplication.
pub const MAX_ALIASES: usize = 16;

/// Error returned when a machine label or alias list violates naming rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NameError {
    /// Label is empty (including bare `"."`).
    EmptyLabel,
    /// Label exceeds [`MAX_LABEL_LEN`] bytes after stripping a single optional trailing dot.
    LabelTooLong {
        /// Byte length of the stripped label.
        len: usize,
    },
    /// Label contains an internal dot (such as `"a.b"`, `"foo.local"`, or `"a.."`).
    EmbeddedDot,
    /// Label starts or ends with `'-'`.
    InvalidHyphen,
    /// Label contains a byte outside ASCII letters, ASCII digits, and `'-'`.
    InvalidCharacter,
    /// Raw alias slice exceeds [`MAX_ALIASES`] entries prior to deduplication.
    TooManyAliases {
        /// Number of raw alias entries provided.
        count: usize,
    },
}

impl fmt::Display for NameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyLabel => f.write_str("machine label must not be empty"),
            Self::LabelTooLong { len } => {
                write!(
                    f,
                    "machine label length {len} exceeds maximum {MAX_LABEL_LEN} bytes"
                )
            }
            Self::EmbeddedDot => f.write_str("machine label must not contain embedded dots"),
            Self::InvalidHyphen => {
                f.write_str("machine label must begin and end with an ASCII alphanumeric byte")
            }
            Self::InvalidCharacter => {
                f.write_str("machine label may only contain ASCII letters, digits, and '-'")
            }
            Self::TooManyAliases { count } => {
                write!(f, "alias count {count} exceeds maximum {MAX_ALIASES}")
            }
        }
    }
}

impl std::error::Error for NameError {}

/// Validate and normalize a single machine host label.
///
/// Accepts short ASCII DNS host labels of `1..=63` bytes after stripping at most
/// one trailing root dot `.`. Labels must begin and end with an ASCII
/// alphanumeric byte, contain only ASCII letters, digits, and `-`, and are
/// folded to ASCII lowercase.
///
/// # Errors
///
/// Returns [`NameError`] if `raw` is empty, bare `"."`, exceeds
/// [`MAX_LABEL_LEN`], contains dots after stripping a single trailing `.`,
/// contains non-alphanumeric/non-hyphen characters, or begins/ends with `'-'`.
pub fn normalize_label(raw: &str) -> Result<String, NameError> {
    let stripped = raw.strip_suffix('.').unwrap_or(raw);
    if stripped.is_empty() {
        return Err(NameError::EmptyLabel);
    }
    if stripped.len() > MAX_LABEL_LEN {
        return Err(NameError::LabelTooLong {
            len: stripped.len(),
        });
    }

    let bytes = stripped.as_bytes();
    for &b in bytes {
        if b == b'.' {
            return Err(NameError::EmbeddedDot);
        }
        if !(b.is_ascii_alphanumeric() || b == b'-') {
            return Err(NameError::InvalidCharacter);
        }
    }

    if bytes.first() == Some(&b'-') || bytes.last() == Some(&b'-') {
        return Err(NameError::InvalidHyphen);
    }

    Ok(stripped.to_ascii_lowercase())
}

/// Normalized primary name and deduplicated alias set for a single machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineNames {
    primary: String,
    aliases: Vec<String>,
}

impl MachineNames {
    /// Validate and normalize `primary` and up to [`MAX_ALIASES`] raw `aliases`.
    ///
    /// Raw `aliases.len()` is bounded at [`MAX_ALIASES`] before deduplication.
    /// Normalized aliases equal to `primary` are excluded; remaining aliases
    /// are sorted lexicographically and deduplicated.
    ///
    /// # Errors
    ///
    /// Returns [`NameError`] if `aliases.len() > MAX_ALIASES` or if `primary` or
    /// any alias fails [`normalize_label`].
    pub fn new<S: AsRef<str>>(primary: &str, aliases: &[S]) -> Result<Self, NameError> {
        if aliases.len() > MAX_ALIASES {
            return Err(NameError::TooManyAliases {
                count: aliases.len(),
            });
        }

        let primary = normalize_label(primary)?;
        let mut normalized_aliases = Vec::with_capacity(aliases.len());
        for raw in aliases {
            let alias = normalize_label(raw.as_ref())?;
            if alias != primary {
                normalized_aliases.push(alias);
            }
        }
        normalized_aliases.sort();
        normalized_aliases.dedup();

        Ok(Self {
            primary,
            aliases: normalized_aliases,
        })
    }

    /// Construct a `MachineNames` record with only a primary label and no aliases.
    ///
    /// # Errors
    ///
    /// Returns [`NameError`] if `primary` fails [`normalize_label`].
    pub fn single(primary: &str) -> Result<Self, NameError> {
        let primary = normalize_label(primary)?;
        Ok(Self {
            primary,
            aliases: Vec::new(),
        })
    }

    /// Normalized primary machine label.
    pub fn primary(&self) -> &str {
        &self.primary
    }

    /// Sorted, deduplicated normalized alias labels (never containing `primary`).
    pub fn aliases(&self) -> &[String] {
        &self.aliases
    }

    /// Iterate over all unique lookup keys (`primary` followed by `aliases`).
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.primary.as_str()).chain(self.aliases.iter().map(String::as_str))
    }
}

/// Monotonic `(incarnation, seq)` version pair for an origin's name record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NameVersion {
    /// Origin boot or session incarnation counter.
    pub incarnation: u64,
    /// Monotonic sequence number within an incarnation.
    pub seq: u64,
}

impl NameVersion {
    /// Create a [`NameVersion`] from `(incarnation, seq)`.
    pub const fn new(incarnation: u64, seq: u64) -> Self {
        Self { incarnation, seq }
    }
}

/// Active machine name record bound to a `u16` mesh origin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameRecord {
    /// Owning mesh node origin identifier (`0..=65535`).
    pub origin: u16,
    /// Origin incarnation counter.
    pub incarnation: u64,
    /// Origin sequence counter.
    pub seq: u64,
    /// Caller-supplied expiration tick/timestamp; expired when `now >= expires_at`.
    pub expires_at: u64,
    /// Validated primary and alias names owned by this origin.
    pub names: MachineNames,
}

/// Outcome of resolving a label against [`NameIndex::lookup`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NameLookup {
    /// Exactly one unexpired, reachable origin owns the normalized label.
    Found(NameRecord),
    /// No unexpired, reachable origin owns the normalized label.
    Missing,
    /// Two or more unexpired, reachable origins claim the normalized label (sorted ascending).
    Conflict(Vec<u16>),
    /// The queried label is syntactically invalid.
    Invalid(NameError),
}

/// Outcome of applying a machine name registration or update to [`NameIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NameUpdate {
    /// New active record inserted for an origin without a prior active record.
    Inserted,
    /// Existing active record replaced by a newer `(incarnation, seq)`.
    Replaced,
    /// Active identical record already exists at the same `(incarnation, seq)` (no-op).
    Unchanged,
    /// Newer `(incarnation, seq)` arrived already expired (`expires_at <= now`); any prior active record was removed and latest version advanced.
    Expired,
    /// Update rejected without mutating because `(incarnation, seq)` is stale (older than latest, or replaying a withdrawn/expired/pruned version).
    Stale,
    /// Update rejected without mutating because `(incarnation, seq)` matches latest active version with different names or `expires_at`.
    ConflictingVersion,
}

impl NameUpdate {
    /// Whether this update was accepted (either mutating state or idempotent no-op).
    pub const fn is_accepted(self) -> bool {
        matches!(
            self,
            Self::Inserted | Self::Replaced | Self::Unchanged | Self::Expired
        )
    }
}

/// Outcome of applying a withdrawal to [`NameIndex::withdraw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NameWithdraw {
    /// Withdrawal accepted; active record (if any) removed and `(incarnation, seq)` marked withdrawn.
    Withdrawn,
    /// Withdrawal rejected without mutating because `(incarnation, seq) <= latest`.
    Stale,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OriginVersionState {
    version: NameVersion,
    withdrawn: bool,
}

/// Per-node private machine name table mapping normalized labels to `u16` origins.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NameIndex {
    records: BTreeMap<u16, NameRecord>,
    key_owners: BTreeMap<String, BTreeSet<u16>>,
    latest: BTreeMap<u16, OriginVersionState>,
}

impl NameIndex {
    /// Create an empty [`NameIndex`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate `primary` and `aliases` first, then insert or update `origin`.
    ///
    /// If validation fails, no existing record, keys, or latest version state
    /// are modified.
    ///
    /// # Errors
    ///
    /// Returns [`NameError`] if `primary` or `aliases` fail validation.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert<S: AsRef<str>>(
        &mut self,
        origin: u16,
        incarnation: u64,
        seq: u64,
        expires_at: u64,
        now: u64,
        primary: &str,
        aliases: &[S],
    ) -> Result<NameUpdate, NameError> {
        let names = MachineNames::new(primary, aliases)?;
        Ok(self.upsert_names(origin, incarnation, seq, expires_at, now, names))
    }

    /// Insert or update `origin` with pre-validated [`MachineNames`].
    pub fn upsert_names(
        &mut self,
        origin: u16,
        incarnation: u64,
        seq: u64,
        expires_at: u64,
        now: u64,
        names: MachineNames,
    ) -> NameUpdate {
        let incoming = NameVersion::new(incarnation, seq);
        if let Some(state) = self.latest.get(&origin).copied() {
            if incoming < state.version {
                return NameUpdate::Stale;
            }
            if incoming == state.version {
                if state.withdrawn {
                    return NameUpdate::Stale;
                }
                if let Some(existing) = self.records.get(&origin) {
                    if existing.names == names && existing.expires_at == expires_at {
                        return if existing.expires_at > now {
                            NameUpdate::Unchanged
                        } else {
                            NameUpdate::Stale
                        };
                    }
                    return NameUpdate::ConflictingVersion;
                }
                return NameUpdate::Stale;
            }
        }

        self.latest.insert(
            origin,
            OriginVersionState {
                version: incoming,
                withdrawn: false,
            },
        );
        let had_active = self.records.contains_key(&origin);
        self.remove_active_record(origin);

        if expires_at <= now {
            return NameUpdate::Expired;
        }

        for key in names.keys() {
            self.key_owners
                .entry(key.to_owned())
                .or_default()
                .insert(origin);
        }
        self.records.insert(
            origin,
            NameRecord {
                origin,
                incarnation,
                seq,
                expires_at,
                names,
            },
        );

        if had_active {
            NameUpdate::Replaced
        } else {
            NameUpdate::Inserted
        }
    }

    /// Withdraw `origin`'s active record at `(incarnation, seq)`.
    ///
    /// Requires `(incarnation, seq) > latest` when a version has already been
    /// recorded for `origin`. Retains `(incarnation, seq)` as withdrawn so
    /// replays at the same or older version are rejected.
    pub fn withdraw(&mut self, origin: u16, incarnation: u64, seq: u64) -> NameWithdraw {
        let incoming = NameVersion::new(incarnation, seq);
        if let Some(state) = self.latest.get(&origin).copied()
            && incoming <= state.version
        {
            return NameWithdraw::Stale;
        }

        self.remove_active_record(origin);
        self.latest.insert(
            origin,
            OriginVersionState {
                version: incoming,
                withdrawn: true,
            },
        );
        NameWithdraw::Withdrawn
    }

    /// Remove all active records with `expires_at <= now` and their keys.
    ///
    /// Retains the latest version recorded per origin so stale replays are
    /// still rejected after pruning. Returns the number of pruned records.
    pub fn prune(&mut self, now: u64) -> usize {
        self.retain_origins(|_, record| record.expires_at > now)
    }

    /// Remove any active record and key mappings for `origin` while preserving
    /// its `latest` version history so stale replays remain rejected.
    pub fn evict_origin(&mut self, origin: u16) -> bool {
        if !self.records.contains_key(&origin) {
            return false;
        }
        self.remove_active_record(origin);
        true
    }

    /// Retain only active records for which `keep(origin, record)` returns `true`.
    ///
    /// Removes failing active records and their keys while preserving `latest`
    /// version history for all origins. Returns the number of removed records.
    pub fn retain_origins(&mut self, mut keep: impl FnMut(u16, &NameRecord) -> bool) -> usize {
        let evicted: Vec<u16> = self
            .records
            .iter()
            .filter_map(|(&origin, record)| (!keep(origin, record)).then_some(origin))
            .collect();
        let count = evicted.len();
        for origin in evicted {
            self.remove_active_record(origin);
        }
        count
    }

    /// Resolve `label` among unexpired (`expires_at > now`) and reachable origins.
    pub fn lookup(&self, label: &str, now: u64, is_reachable: impl Fn(u16) -> bool) -> NameLookup {
        let key = match normalize_label(label) {
            Ok(k) => k,
            Err(err) => return NameLookup::Invalid(err),
        };

        let Some(owners) = self.key_owners.get(&key) else {
            return NameLookup::Missing;
        };

        let live: Vec<&NameRecord> = owners
            .iter()
            .filter_map(|origin| {
                let record = self.records.get(origin)?;
                (record.expires_at > now && is_reachable(*origin)).then_some(record)
            })
            .collect();

        match live.as_slice() {
            [] => NameLookup::Missing,
            [single] => NameLookup::Found((*single).clone()),
            many => NameLookup::Conflict(many.iter().map(|record| record.origin).collect()),
        }
    }

    /// Return the currently stored record for `origin`, if any.
    pub fn get(&self, origin: u16) -> Option<&NameRecord> {
        self.records.get(&origin)
    }

    /// Number of active records currently stored in the table.
    pub fn active_len(&self) -> usize {
        self.records.len()
    }

    /// Latest `(incarnation, seq)` version observed for `origin`, if any.
    pub fn latest_version(&self, origin: u16) -> Option<NameVersion> {
        self.latest.get(&origin).map(|state| state.version)
    }

    /// Whether `origin`'s latest recorded version is a withdrawal.
    pub fn is_withdrawn(&self, origin: u16) -> bool {
        self.latest
            .get(&origin)
            .is_some_and(|state| state.withdrawn)
    }

    /// Remove all active records, key ownership entries, and version history.
    pub fn clear(&mut self) {
        self.records.clear();
        self.key_owners.clear();
        self.latest.clear();
    }

    fn remove_active_record(&mut self, origin: u16) {
        let Some(old) = self.records.remove(&origin) else {
            return;
        };
        for key in old.names.keys() {
            if let Some(owners) = self.key_owners.get_mut(key) {
                owners.remove(&origin);
                if owners.is_empty() {
                    self.key_owners.remove(key);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "names_test.rs"]
mod tests;
