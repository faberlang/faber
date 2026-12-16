//! Bounded model check of the pool's generation handoff ([`Handoff`]) against
//! [`WorkerPool::run_chunks`]'s callers and workers.
//!
//! Under small bounds (`CHUNKS = 3`, `WORKERS = 2`, `ROUNDS = 2`,
//! `MAX_STEPS = 32`) this explores every interleaving of two published
//! launches: a worker observes a generation, claims chunk indexes, releases its
//! share of the captured work and retires; the caller publishes and then
//! collects. The last share released drops the capture on its worker, and that
//! release may fault: the worker announces its exit before it retires, and a
//! launch never selects a worker that already announced its exit. Every
//! reachable state is checked for:
//!
//! - every chunk index runs at most once per generation, and a collected
//!   generation ran every index exactly once;
//! - the caller collects only after every worker released the job, so the
//!   erased job reference cannot outlive its dispatch;
//! - a worker whose observed generation is stale runs no chunk of the new job:
//!   every run records the generation it observed and the generation the job
//!   pointer belonged to, and they must be the same;
//! - a launch selects no worker that was already exiting when it was
//!   published, and every share of a collected launch was released by a
//!   selected worker, so no share is left for the caller to drop.

use super::Handoff;
use std::collections::{BTreeMap, HashSet, VecDeque};

const CHUNKS: u64 = 3;
const WORKERS: usize = 2;
const ROUNDS: u64 = 2;
const MAX_STEPS: usize = 32;

/// One worker's local handoff state.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Worker {
    /// The generation this worker observed (its `seen`).
    seen: u64,
    /// The generation whose share it still holds, if any.
    share: Option<u64>,
    /// The generations it retired from.
    retired: Vec<u64>,
    /// The generation whose last share release faulted on this worker, if
    /// any: the capture panicked on drop, so the worker observes, claims and
    /// holds nothing after that release, and only its retirement remains.
    exited_from: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Model {
    handoff: Handoff,
    workers: Vec<Worker>,
    /// Every published launch: its generation and the workers selected for
    /// it, which are the workers that had not announced their exit.
    dispatches: Vec<(u64, Vec<usize>)>,
    /// Every chunk run: (observed generation, published generation, index).
    runs: Vec<(u64, u64, u64)>,
    /// Generations the caller collected.
    collected: Vec<u64>,
}

impl Model {
    fn new() -> Self {
        Self {
            handoff: Handoff::idle(),
            workers: vec![
                Worker {
                    seen: 0,
                    share: None,
                    retired: Vec::new(),
                    exited_from: None,
                };
                WORKERS
            ],
            dispatches: Vec::new(),
            runs: Vec::new(),
            collected: Vec::new(),
        }
    }

    fn published(&self) -> Option<u64> {
        match &self.handoff {
            Handoff::Dispatching(published) => Some(published.generation),
            Handoff::Idle { .. } => None,
        }
    }

    fn successors(&self) -> Vec<Self> {
        let mut out = Vec::new();
        let published = self.published();
        // The caller publishes another launch, selecting every worker that
        // has not announced its exit: an exiting worker never claims a share,
        // so selecting one would leave that share for the caller to drop.
        if self.collected.len() < ROUNDS as usize {
            let selected: Vec<usize> = (0..self.workers.len())
                .filter(|worker| self.workers[*worker].exited_from.is_none())
                .collect();
            if !selected.is_empty()
                && let Some((handoff, generation)) =
                    self.handoff.publish(CHUNKS, selected.len() as u64)
            {
                let mut next = self.clone();
                next.handoff = handoff;
                next.dispatches.push((generation, selected));
                out.push(next);
            }
        }
        for worker in 0..self.workers.len() {
            // A worker whose last share release faulted only retires: the
            // capture it held panicked on drop, so the worker observes and
            // claims nothing further.
            if self.workers[worker].exited_from.is_none() {
                // The worker observes the published generation and claims a
                // share. A worker observes a launch only when it holds no
                // share: it releases and retires a dispatch before it waits
                // for the next one.
                if let Some(generation) = published
                    && self.workers[worker].seen != generation
                    && self.workers[worker].share.is_none()
                {
                    let mut next = self.clone();
                    next.workers[worker].seen = generation;
                    next.workers[worker].share = Some(generation);
                    out.push(next);
                }
                let observed = self.workers[worker].seen;
                // The worker claims the next chunk index of what it observed.
                let mut next = self.clone();
                if let Some(index) = next.handoff.claim(observed)
                    && let Some(generation) = published
                {
                    next.runs.push((observed, generation, index));
                    out.push(next);
                }
                // The worker releases its share of the captured work. The
                // last release drops the capture on that worker: it may
                // fault, and the worker then announces its exit before it
                // retires.
                if self.workers[worker].share == Some(observed) {
                    let last =
                        matches!(&self.handoff, Handoff::Dispatching(state) if state.holding == 1);
                    let mut next = self.clone();
                    if next.handoff.release(observed) {
                        next.workers[worker].share = None;
                        out.push(next.clone());
                        if last {
                            next.workers[worker].exited_from = Some(observed);
                            out.push(next);
                        }
                    }
                }
            }
            let observed = self.workers[worker].seen;
            // The worker retires once it holds no share.
            if self.workers[worker].share.is_none()
                && !self.workers[worker].retired.contains(&observed)
                && published == Some(observed)
            {
                let mut next = self.clone();
                if next.handoff.retire(observed).is_some() {
                    next.workers[worker].retired.push(observed);
                    out.push(next);
                }
            }
        }
        // The caller collects the dispatch (clearing the job pointer).
        if published.is_some() {
            let mut next = self.clone();
            if let Some(generation) = next.handoff.collect() {
                next.collected.push(generation);
                out.push(next);
            }
        }
        out
    }
}

fn check_invariants(model: &Model) {
    let mut runs: BTreeMap<(u64, u64), u32> = BTreeMap::new();
    for (observed, published, index) in &model.runs {
        assert_eq!(
            observed, published,
            "a worker that observed generation {observed} ran the job of {published}"
        );
        assert!(*index < CHUNKS, "index {index} is outside the dispatch");
        let count = runs.entry((*observed, *index)).or_default();
        *count += 1;
        assert_eq!(
            *count, 1,
            "chunk {index} ran twice in generation {observed}"
        );
    }
    for generation in &model.collected {
        let selected = model
            .dispatches
            .iter()
            .find(|(published, _)| published == generation)
            .map(|(_, selected)| selected)
            .expect("a collected generation was published");
        for worker in selected {
            let local = &model.workers[*worker];
            assert_ne!(
                local.share,
                Some(*generation),
                "worker {worker} still held the job of generation {generation}"
            );
            assert!(
                local.retired.contains(generation),
                "worker {worker} had not retired from generation {generation}"
            );
        }
        for index in 0..CHUNKS {
            assert_eq!(
                runs.get(&(*generation, index)),
                Some(&1),
                "generation {generation} did not run chunk {index} exactly once"
            );
        }
    }
    // A launch selects no worker that had already exited when it was
    // published: a worker that faulted in an earlier generation is never
    // selected for a later one, and one that faulted during the launch itself
    // was live when it was selected.
    for (generation, selected) in &model.dispatches {
        for worker in selected {
            let local = &model.workers[*worker];
            if let Some(exited) = local.exited_from {
                assert!(
                    exited >= *generation,
                    "worker {worker} was selected for generation {generation} after exiting from generation {exited}"
                );
            }
        }
    }
    // An exited worker holds no share: it released the faulting capture
    // before it exited, so no later launch leaves it a share to drop.
    for (worker, local) in model.workers.iter().enumerate() {
        assert!(
            local.exited_from.is_none() || local.share.is_none(),
            "worker {worker} exited from {:?} and still holds a share",
            local.exited_from
        );
    }
    // A collected generation is never the published one: the caller cleared
    // the job pointer before another dispatch can start.
    if let Some(published) = model.published() {
        assert!(
            !model.collected.contains(&published),
            "generation {published} is both published and collected"
        );
    }
}

#[test]
fn handoff_runs_every_index_once_and_retires_the_job_before_collecting() {
    let mut queue = VecDeque::from([(Model::new(), 0usize)]);
    let mut seen = HashSet::from([Model::new()]);
    let mut completed = 0usize;
    while let Some((model, steps)) = queue.pop_front() {
        check_invariants(&model);
        if model.collected.len() as u64 == ROUNDS && model.published().is_none() {
            completed += 1;
        }
        if steps == MAX_STEPS {
            continue;
        }
        for next in model.successors() {
            if seen.insert(next.clone()) {
                queue.push_back((next, steps + 1));
            }
        }
    }
    assert!(
        completed > 0,
        "the search reached no completed round: {} states explored",
        seen.len()
    );
    assert!(
        seen.len() > ROUNDS as usize * 10,
        "the search explored only {} states",
        seen.len()
    );
}
