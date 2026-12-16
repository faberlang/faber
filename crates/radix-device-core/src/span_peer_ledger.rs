//! Pure ownership and dependency bookkeeping for peer transfer events.
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PeerLedger<E> {
    produced: BTreeMap<usize, E>,
    fed: BTreeMap<usize, BTreeSet<usize>>,
}

impl<E: Copy> PeerLedger<E> {
    pub(super) fn new() -> Self {
        Self {
            produced: BTreeMap::new(),
            fed: BTreeMap::new(),
        }
    }

    pub(super) fn contains_producer(&self, from: usize) -> bool {
        self.produced.contains_key(&from)
    }

    pub(super) fn record_producer(&mut self, from: usize, event: E) {
        self.produced.entry(from).or_insert(event);
    }

    pub(super) fn producer(&self, from: usize) -> E {
        self.produced[&from]
    }

    /// Record before invoking the driver: an error may still enqueue a copy.
    pub(super) fn attempt_copy(&mut self, from: usize, to: usize) {
        self.fed.entry(to).or_default().insert(from);
    }

    pub(super) fn take_dependencies(&mut self) -> BTreeMap<usize, BTreeSet<usize>> {
        std::mem::take(&mut self.fed)
    }

    pub(super) fn take_producers(&mut self) -> BTreeMap<usize, E> {
        std::mem::take(&mut self.produced)
    }
}

/// Probe results remain private until all ordered pairs have been inspected.
/// A missing endpoint leaves the pair on the fallback transport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LinkProbe<E, C> {
    endpoints: Vec<Option<E>>,
    links: Vec<Vec<C>>,
    cursor: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LinkProbeNext<E, C> {
    Request {
        from: usize,
        to: usize,
        source: E,
        pending: PendingLinkProbe<E, C>,
    },
    Complete(Vec<Vec<C>>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingLinkProbe<E, C>(LinkProbe<E, C>, usize, usize);

impl<E: Copy, C: Clone> LinkProbe<E, C> {
    pub(super) fn new(endpoints: Vec<Option<E>>, fallback: C) -> Self {
        let count = endpoints.len();
        Self {
            endpoints,
            links: vec![vec![fallback; count]; count],
            cursor: 0,
        }
    }

    pub(super) fn next(mut self) -> LinkProbeNext<E, C> {
        let count = self.endpoints.len();
        while self.cursor < count * count {
            let from = self.cursor / count;
            let to = self.cursor % count;
            self.cursor += 1;
            if from != to
                && let (Some(source), Some(_)) = (self.endpoints[from], self.endpoints[to])
            {
                return LinkProbeNext::Request {
                    from,
                    to,
                    source,
                    pending: PendingLinkProbe(self, from, to),
                };
            }
        }
        LinkProbeNext::Complete(self.links)
    }
}

impl<E, C> PendingLinkProbe<E, C> {
    pub(super) fn resolved(mut self, class: C) -> LinkProbe<E, C> {
        self.0.links[self.1][self.2] = class;
        self.0
    }
}

/// Host copies are grouped by range so each range is read at most once.
/// Peer copies preserve range/destination order and run after the host groups.
/// This plan contains no backend handles or driver operations.
pub(super) struct RangeMovePlan<'a, R, C> {
    pub(super) host: Vec<(&'a R, Vec<usize>)>,
    pub(super) peer: Vec<(usize, usize, &'a R, C)>,
}

impl<'a, R, C> RangeMovePlan<'a, R, C> {
    pub(super) fn new(
        ranges: &[&'a R],
        count: usize,
        source: impl Fn(&R) -> usize,
        class: impl Fn(usize, usize) -> C,
        is_peer: impl Fn(&C) -> bool,
    ) -> Self {
        let mut host = Vec::new();
        let mut peer = Vec::new();
        for &range in ranges {
            let from = source(range);
            let mut destinations = Vec::new();
            for to in (0..count).filter(|&to| to != from) {
                let link = class(from, to);
                if is_peer(&link) {
                    peer.push((from, to, range, link));
                } else {
                    destinations.push(to);
                }
            }
            if !destinations.is_empty() {
                host.push((range, destinations));
            }
        }
        Self { host, peer }
    }
}

/// Ordered cleanup of peer dependencies and event ownership. A failed record
/// or wait requires a destination sync before its event can be released.
#[derive(Debug)]
pub(super) struct PeerCleanup<E> {
    destinations: std::collections::btree_map::IntoIter<usize, BTreeSet<usize>>,
    producers: std::collections::btree_map::IntoIter<usize, E>,
    phase: CleanupPhase<E>,
}

#[derive(Debug)]
enum CleanupPhase<E> {
    Destination,
    Wait {
        to: usize,
        event: E,
        sources: std::collections::btree_set::IntoIter<usize>,
        failed: bool,
    },
    Sync {
        to: usize,
        event: Option<E>,
    },
    Release {
        to: usize,
        event: E,
    },
    Producers,
}

pub(super) enum CleanupNext<E> {
    Record {
        to: usize,
        pending: PendingCleanupRecord<E>,
    },
    Wait {
        from: usize,
        event: E,
        pending: PendingCleanupWait<E>,
    },
    Sync {
        to: usize,
        pending: PendingCleanupSync<E>,
    },
    Release {
        child: usize,
        event: E,
        pending: PendingCleanupRelease<E>,
    },
    Complete,
}

pub(super) struct PendingCleanupRecord<E> {
    frame: PeerCleanup<E>,
    to: usize,
    sources: BTreeSet<usize>,
}
pub(super) struct PendingCleanupWait<E> {
    frame: PeerCleanup<E>,
    to: usize,
    event: E,
    sources: std::collections::btree_set::IntoIter<usize>,
    failed: bool,
}
pub(super) struct PendingCleanupSync<E> {
    frame: PeerCleanup<E>,
    to: usize,
    event: Option<E>,
}
pub(super) struct PendingCleanupRelease<E>(PeerCleanup<E>);

impl<E: Copy> PeerCleanup<E> {
    pub(super) fn new(
        destinations: BTreeMap<usize, BTreeSet<usize>>,
        producers: BTreeMap<usize, E>,
    ) -> Self {
        Self {
            destinations: destinations.into_iter(),
            producers: producers.into_iter(),
            phase: CleanupPhase::Destination,
        }
    }

    pub(super) fn next(mut self) -> CleanupNext<E> {
        loop {
            match std::mem::replace(&mut self.phase, CleanupPhase::Destination) {
                CleanupPhase::Destination => match self.destinations.next() {
                    Some((to, sources)) => {
                        return CleanupNext::Record {
                            to,
                            pending: PendingCleanupRecord {
                                frame: self,
                                to,
                                sources,
                            },
                        };
                    }
                    None => self.phase = CleanupPhase::Producers,
                },
                CleanupPhase::Wait {
                    to,
                    event,
                    mut sources,
                    failed,
                } => match sources.next() {
                    Some(from) => {
                        return CleanupNext::Wait {
                            from,
                            event,
                            pending: PendingCleanupWait {
                                frame: self,
                                to,
                                event,
                                sources,
                                failed,
                            },
                        };
                    }
                    None if failed => {
                        self.phase = CleanupPhase::Sync {
                            to,
                            event: Some(event),
                        }
                    }
                    None => self.phase = CleanupPhase::Release { to, event },
                },
                CleanupPhase::Sync { to, event } => {
                    return CleanupNext::Sync {
                        to,
                        pending: PendingCleanupSync {
                            frame: self,
                            to,
                            event,
                        },
                    };
                }
                CleanupPhase::Release { to, event } => {
                    return CleanupNext::Release {
                        child: to,
                        event,
                        pending: PendingCleanupRelease(self),
                    };
                }
                CleanupPhase::Producers => match self.producers.next() {
                    Some((child, event)) => {
                        self.phase = CleanupPhase::Producers;
                        return CleanupNext::Release {
                            child,
                            event,
                            pending: PendingCleanupRelease(self),
                        };
                    }
                    None => return CleanupNext::Complete,
                },
            }
        }
    }
}

impl<E> PendingCleanupRecord<E> {
    pub(super) fn recorded(mut self, event: Option<E>) -> PeerCleanup<E> {
        self.frame.phase = match event {
            Some(event) => CleanupPhase::Wait {
                to: self.to,
                event,
                sources: self.sources.into_iter(),
                failed: false,
            },
            None => CleanupPhase::Sync {
                to: self.to,
                event: None,
            },
        };
        self.frame
    }
}

impl<E> PendingCleanupWait<E> {
    pub(super) fn waited(mut self, success: bool) -> PeerCleanup<E> {
        self.frame.phase = CleanupPhase::Wait {
            to: self.to,
            event: self.event,
            sources: self.sources,
            failed: self.failed || !success,
        };
        self.frame
    }
}

impl<E> PendingCleanupSync<E> {
    pub(super) fn synced(mut self) -> PeerCleanup<E> {
        self.frame.phase = match self.event {
            Some(event) => CleanupPhase::Release { to: self.to, event },
            None => CleanupPhase::Destination,
        };
        self.frame
    }
}

impl<E> PendingCleanupRelease<E> {
    pub(super) fn released(self) -> PeerCleanup<E> {
        self.0
    }
}
