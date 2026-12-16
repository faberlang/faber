//! Bind declared CPU partitions to private worker stores before any module effects.
//!
//! The unopened runtime and a partition slice enter; successful admission installs the
//! partition list, job placement, endpoints, and span statistics together. Slice order must
//! match dense global partition numbering. This layer checks class, thread counts, and
//! sufficient byte budgets; it does not measure remote hardware or negotiate new budgets.
//!
//! `open` constructs the partition slice. This module then creates in-process stores or
//! optionally spawned TLS workers in configuration order. Failures return internal host
//! errors and can leave partially opened endpoints owned by the runtime for drop cleanup;
//! admission is not a transactional retry API. Buffer and launch effects require the
//! installed placement and live partition list.

use super::{
    ClusterRuntime, DeviceClass, Endpoint, HostResult, LocalClient, SpanStats, VirtualDevice,
    WorkerClient, WorkerProcess, failure, plan,
};

impl ClusterRuntime {
    /// Admit exactly the configured partition/thread shape, opening all worker endpoints.
    ///
    /// `partitions[index]` must represent configured global partition `index`; each partition
    /// must be CPU, have the declared worker-thread count, and allow at least its declared byte
    /// budget. Successful endpoint order matches `config.workers`. In-process stores take
    /// precedence over subprocess spawning. This method does not repeat config-file validation.
    ///
    /// # Errors
    /// Returns an error if already open, counts/budgets/classes disagree, placement construction
    /// fails, or a worker cannot initialize/connect. Partitions/placement publish only on success,
    /// but endpoint/process vectors may already contain resources after an error.
    pub(super) fn admit(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        if !self.partitions.is_empty() {
            return Err(failure("job is already open"));
        }
        let (count, threads) = self.config.shape().map_err(failure)?;
        let actual_threads: u64 = partitions
            .iter()
            .map(|partition| {
                partition
                    .workers()
                    .map_or(0, |workers| u64::from(workers.get()))
            })
            .sum();
        if partitions.len() != usize::try_from(count).map_err(failure)?
            || actual_threads != u64::from(threads)
        {
            return Err(failure(
                "admitted partition/thread counts differ from cluster configuration",
            ));
        }
        let mut placements = Vec::new();
        for (index, partition) in partitions.iter().enumerate() {
            let logical = u32::try_from(index).map_err(failure)?;
            let worker_index = self.endpoint_for_partition(logical)?;
            let worker = &self.config.workers[worker_index];
            let entry = worker
                .partitions
                .iter()
                .find(|entry| entry.id == logical)
                .ok_or_else(|| failure("partition config is absent"))?;
            if partition.class() != DeviceClass::Cpu
                || partition.workers().map(std::num::NonZeroU32::get) != Some(entry.threads)
                || entry.budget_bytes > partition.budget().bytes()
            {
                return Err(failure(
                    "partition budget, class or thread count differs from admitted configuration",
                ));
            }
            let identity = plan::WorkerIdentity::new(
                plan::WorkerId::new(worker.worker.0),
                plan::WorkerIncarnation::new(worker.incarnation.0),
            );
            placements.push(plan::PartitionPlacement::new(
                partition.partition_id(),
                identity,
                plan::StoreId::new(u64::from(logical)),
            ));
        }
        let placement = plan::ClusterPlacement::new(
            plan::JobId::new(
                self.config
                    .workers
                    .first()
                    .ok_or_else(|| failure("no workers"))?
                    .job
                    .0,
            ),
            placements,
        )?;
        let mut endpoints = Vec::with_capacity(self.config.workers.len());
        let mut processes = Vec::new();
        let open_result: HostResult<()> = (|| {
            for worker in &self.config.workers {
                if self.config.local {
                    endpoints.push(Endpoint::Local(Box::new(
                        LocalClient::new(worker.clone()).map_err(failure)?,
                    )));
                } else {
                    if self.config.spawn_local {
                        processes.push(WorkerProcess::spawn(worker).map_err(failure)?);
                    }
                    endpoints.push(Endpoint::Remote(Box::new(
                        WorkerClient::connect(worker.clone(), &self.config.coordinator)
                            .map_err(failure)?,
                    )));
                }
            }
            Ok(())
        })();
        if let Err(error) = open_result {
            // Cleanup errors go to stderr and do not replace the admission error.
            for mut endpoint in endpoints {
                if let Err(close_error) = endpoint.close() {
                    eprintln!("cluster cleanup: {close_error}");
                }
            }
            drop(processes);
            return Err(error);
        }
        // An active runtime must never expose placement, endpoints, or processes
        // before every worker is reachable.
        self.endpoints = endpoints;
        self.processes = processes;
        self.partitions = partitions.to_vec();
        self.placement = Some(placement);
        self.stats.span = Some(SpanStats {
            partitions: u64::from(count),
            ..SpanStats::default()
        });
        Ok(())
    }
}
