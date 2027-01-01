//! Private, verified, and reachability-gated machine name resolution for `faber:mesh`.
//!
//! Resolution reads exclusively from the node's locally verified [`super::NameIndex`],
//! reconciled against its [`super::auth::NameTrust`] pins, current incarnation state,
//! wall-clock expiry, and symmetric BFS reachability. It never invokes DNS, mDNS,
//! `getaddrinfo`, LAN discovery, or endpoint resolution, and never infers trust or
//! reachability from `Hello` frames.

use super::{NameError, NameLookup};
use std::fmt;

#[cfg(unix)]
use super::auth::EnclosingLsa;
#[cfg(unix)]
use crate::mesh::node::{NodeState, current_wall_ms};
#[cfg(unix)]
use crate::mesh::router::{BFS_NO_FIRST_HOP, BFS_UNVISITED};
#[cfg(unix)]
use std::time::Instant;

/// Verified, unexpired, and reachable machine identity returned by private resolution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedMachine {
    /// Owning mesh node origin identifier.
    pub node_id: u16,
    /// Verified incarnation counter of the owning node.
    pub incarnation: u64,
    /// Normalized primary machine label.
    pub primary: String,
    /// Normalized, sorted, deduplicated alias labels.
    pub aliases: Vec<String>,
}

/// Structured error returned by private machine name resolution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolveError {
    /// Query label failed syntax validation.
    Invalid(NameError),
    /// Private naming is disabled / not configured on this node.
    Denied,
    /// No verified, unexpired, reachable machine owns this label.
    Missing,
    /// Multiple verified, unexpired, reachable machines claim this label (sorted node IDs).
    Ambiguous(Vec<u16>),
}

impl fmt::Display for ResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(err) => write!(f, "invalid machine name query: {err}"),
            Self::Denied => f.write_str("private machine naming is not configured"),
            Self::Missing => f.write_str("machine name not found or unreachable"),
            Self::Ambiguous(owners) => {
                f.write_str("machine name is claimed by multiple reachable origins: ")?;
                for (idx, origin) in owners.iter().enumerate() {
                    if idx > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{origin}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for ResolveError {}

impl From<NameError> for ResolveError {
    fn from(err: NameError) -> Self {
        Self::Invalid(err)
    }
}

/// Convert a [`NameLookup`] result into a [`Result<ResolvedMachine, ResolveError>`].
pub fn resolve_lookup(lookup: NameLookup) -> Result<ResolvedMachine, ResolveError> {
    match lookup {
        NameLookup::Found(record) => Ok(ResolvedMachine {
            node_id: record.origin,
            incarnation: record.incarnation,
            primary: record.names.primary().to_owned(),
            aliases: record.names.aliases().to_vec(),
        }),
        NameLookup::Missing => Err(ResolveError::Missing),
        NameLookup::Invalid(err) => Err(ResolveError::Invalid(err)),
        NameLookup::Conflict(owners) => Err(ResolveError::Ambiguous(owners)),
    }
}

#[cfg(unix)]
impl NodeState {
    /// Whether `origin` is reachable along a symmetric BFS path from `self.my_id`.
    ///
    /// Returns `true` for `self.my_id` and for remote origins present in the
    /// latest BFS shortest-path buffers with a valid hop distance and first hop.
    /// Never infers reachability from `Hello` or `peer_to_conn` alone.
    pub(in crate::mesh) fn is_origin_reachable(&self, origin: u16) -> bool {
        if origin == self.my_id {
            return true;
        }
        let idx = usize::from(origin);
        idx < self.bfs_dist.len()
            && self.bfs_dist[idx] != BFS_UNVISITED
            && self.bfs_fh[idx] != BFS_NO_FIRST_HOP
    }

    /// Reconcile the private name index against trust pins, incarnations,
    /// wall-clock expiry, and retained opaque LSDB records at `now_wall_ms`.
    ///
    /// Active records are kept across temporary network partitions as long as
    /// they remain pinned, unexpired, and at the current incarnation; live
    /// reachability is gated at lookup time.
    pub(in crate::mesh) fn reconcile_names_at(&mut self, now_wall_ms: u64) {
        if !self.names.is_enabled() {
            return;
        }

        let my_id = self.my_id;
        let my_incarnation = self.my_incarnation;
        let lsdb = &self.lsdb;
        self.names.reconcile_active(now_wall_ms, |origin, record| {
            if origin == my_id {
                record.incarnation == my_incarnation
            } else {
                lsdb.get(&origin)
                    .is_some_and(|entry| entry.incarnation == record.incarnation)
            }
        });

        for (&origin, entry) in &self.lsdb {
            if origin == my_id {
                continue;
            }
            let Some(wire) = entry.names_record.as_deref() else {
                continue;
            };
            drop(self.names.verify_and_apply_remote(
                EnclosingLsa {
                    origin,
                    incarnation: entry.incarnation,
                    seq: entry.seq,
                },
                wire,
                now_wall_ms,
            ));
        }
    }

    /// Resolve a private machine label using the current monotonic and wall clocks.
    pub(in crate::mesh) fn resolve_name(
        &mut self,
        name: &str,
    ) -> Result<ResolvedMachine, ResolveError> {
        self.resolve_name_at(name, Instant::now(), current_wall_ms())
    }

    /// Resolve a private machine label against the verified, reachable index at
    /// explicit injected timestamps `(now_mono, now_wall_ms)`.
    pub(in crate::mesh) fn resolve_name_at(
        &mut self,
        name: &str,
        now_mono: Instant,
        now_wall_ms: u64,
    ) -> Result<ResolvedMachine, ResolveError> {
        if !self.names.is_enabled() {
            return Err(ResolveError::Denied);
        }
        self.flush_ls_updates_at(true, now_mono, now_wall_ms);
        self.reconcile_names_at(now_wall_ms);

        let my_id = self.my_id;
        let my_incarnation = self.my_incarnation;
        let lsdb = &self.lsdb;
        let Some(trust) = self.names.trust() else {
            return Err(ResolveError::Denied);
        };
        let lookup = self.names.index().lookup(name, now_wall_ms, |origin| {
            if !trust.has_pin(origin) || !self.is_origin_reachable(origin) {
                return false;
            }
            let expected_incarnation = if origin == my_id {
                my_incarnation
            } else {
                let Some(entry) = lsdb.get(&origin) else {
                    return false;
                };
                entry.incarnation
            };
            self.names
                .index()
                .get(origin)
                .is_some_and(|record| record.incarnation == expected_incarnation)
        });
        resolve_lookup(lookup)
    }
}

#[cfg(test)]
#[path = "resolve_test.rs"]
mod tests;
