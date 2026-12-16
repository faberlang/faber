//! Explicit lifecycle state machine for spanned modules and their cache index.
//!
//! Each logical spanned module is either:
//! - [`SpanModuleEntry::Live`]: every partition holds a live child module, and
//!   the entry may be indexed in the cache.
//! - [`SpanModuleEntry::Releasing`]: release has begun; the entry is evicted
//!   from the cache immediately and never returned to callers, even while some
//!   partitions still hold child modules awaiting retry or teardown.
//!
//! Keeping both `entries` and `cache` inside one state machine prevents a
//! partial release failure from leaving a partially-released zombie module in
//! the cache.

use std::collections::BTreeMap;

/// Lifecycle state of one spanned module across N partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SpanModuleEntry<K, M> {
    /// Every partition holds a live child module; may be indexed in `cache`.
    Live { key: Option<K>, children: Vec<M> },
    /// Release has begun; never cached and never launchable, retained only
    /// until every remaining child handle has been released.
    Releasing { children: Vec<Option<M>> },
}

/// State machine owning both spanned module handles and the module cache index.
#[derive(Debug, Clone)]
pub(crate) struct SpanModuleTable<K, M> {
    entries: BTreeMap<u64, SpanModuleEntry<K, M>>,
    cache: BTreeMap<K, u64>,
}

impl<K: Ord + Clone, M: Copy + Eq> Default for SpanModuleTable<K, M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord + Clone, M: Copy + Eq> SpanModuleTable<K, M> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            cache: BTreeMap::new(),
        }
    }

    /// Look up a cached logical module id. Only `Live` modules are ever
    /// returned.
    #[must_use]
    pub(crate) fn lookup_cached(&self, key: &K) -> Option<u64> {
        let id = *self.cache.get(key)?;
        match self.entries.get(&id) {
            Some(SpanModuleEntry::Live { .. }) => Some(id),
            _ => None,
        }
    }

    /// Register a newly compiled `Live` module under `id` and `key`.
    pub(crate) fn insert_live(&mut self, id: u64, key: K, children: Vec<M>) {
        if let Some(previous_id) = self.cache.insert(key.clone(), id)
            && previous_id != id
            && let Some(SpanModuleEntry::Live {
                key: previous_key, ..
            }) = self.entries.get_mut(&previous_id)
        {
            *previous_key = None;
        }
        self.entries.insert(
            id,
            SpanModuleEntry::Live {
                key: Some(key),
                children,
            },
        );
    }

    /// Return `child`'s module handle if and only if logical module `id` is
    /// `Live`. A `Releasing` module cannot be launched.
    #[must_use]
    pub(crate) fn child_live(&self, id: u64, child: usize) -> Option<M> {
        match self.entries.get(&id) {
            Some(SpanModuleEntry::Live { children, .. }) => children.get(child).copied(),
            _ => None,
        }
    }

    /// Transition `id` into `Releasing` (if `Live`), immediately evicting it
    /// from the cache, and return the `(child, handle)` pairs that still need
    /// to be released.
    ///
    /// Returns `None` if `id` is unknown or already fully released.
    pub(crate) fn begin_release(&mut self, id: u64) -> Option<Vec<(usize, M)>> {
        let entry = self.entries.get_mut(&id)?;
        match entry {
            SpanModuleEntry::Live { key, children } => {
                if let Some(cache_key) = key.take()
                    && self.cache.get(&cache_key) == Some(&id)
                {
                    self.cache.remove(&cache_key);
                }
                let pending: Vec<(usize, M)> = children.iter().copied().enumerate().collect();
                let slots: Vec<Option<M>> = children.iter().copied().map(Some).collect();
                *entry = SpanModuleEntry::Releasing { children: slots };
                if pending.is_empty() {
                    self.entries.remove(&id);
                }
                Some(pending)
            }
            SpanModuleEntry::Releasing { children } => {
                let pending: Vec<(usize, M)> = children
                    .iter()
                    .enumerate()
                    .filter_map(|(child, handle)| handle.map(|m| (child, m)))
                    .collect();
                Some(pending)
            }
        }
    }

    /// Record that `child`'s handle for `id` has been released (or is no
    /// longer owned by `child`). Removes the entry once no child still holds a
    /// handle.
    pub(crate) fn mark_child_released(&mut self, id: u64, child: usize) {
        let mut remove_entry = false;
        if let Some(SpanModuleEntry::Releasing { children }) = self.entries.get_mut(&id) {
            if let Some(slot) = children.get_mut(child) {
                *slot = None;
            }
            remove_entry = children.iter().all(Option::is_none);
        }
        if remove_entry {
            self.entries.remove(&id);
        }
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, id: u64) -> bool {
        self.entries.contains_key(&id)
    }

    #[cfg(test)]
    pub(crate) fn is_cached_id(&self, id: u64) -> bool {
        self.cache.values().any(|cached| *cached == id)
    }

    #[cfg(test)]
    pub(crate) fn slot_presence(&self, id: u64) -> Option<Vec<bool>> {
        match self.entries.get(&id)? {
            SpanModuleEntry::Live { children, .. } => Some(vec![true; children.len()]),
            SpanModuleEntry::Releasing { children } => {
                Some(children.iter().map(Option::is_some).collect())
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn entries(&self) -> &BTreeMap<u64, SpanModuleEntry<K, M>> {
        &self.entries
    }

    #[cfg(test)]
    pub(crate) fn cache(&self) -> &BTreeMap<K, u64> {
        &self.cache
    }
}
