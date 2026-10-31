//! Admit the configured private stores against the selected CPU partitions.

use super::{
    ClusterRuntime, DeviceClass, Endpoint, HostResult, LocalClient, SpanStats, VirtualDevice,
    WorkerClient, WorkerProcess, failure, plan,
};

impl ClusterRuntime {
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
        for worker in &self.config.workers {
            if self.config.local {
                self.endpoints.push(Endpoint::Local(Box::new(
                    LocalClient::new(worker.clone()).map_err(failure)?,
                )));
            } else {
                if self.config.spawn_local {
                    self.processes
                        .push(WorkerProcess::spawn(worker).map_err(failure)?);
                }
                self.endpoints.push(Endpoint::Remote(Box::new(
                    WorkerClient::connect(worker.clone(), &self.config.coordinator)
                        .map_err(failure)?,
                )));
            }
        }
        self.partitions = partitions.to_vec();
        self.placement = Some(placement);
        self.stats.span = Some(SpanStats {
            partitions: u64::from(count),
            ..SpanStats::default()
        });
        Ok(())
    }
}
