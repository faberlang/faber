//! Private local endpoints use the native worker's prepared-entry dispatcher.

use super::{config::ClusterWorkerConfig, worker::LocalWorker};
use radix_device_cluster as wire;
use std::collections::VecDeque;
use wire::{CompletionId, Message};

pub(crate) struct LocalClient {
    worker: LocalWorker,
    completions: VecDeque<CompletionId>,
    transfers: VecDeque<CompletionId>,
}

impl LocalClient {
    pub fn new(config: ClusterWorkerConfig) -> Result<Self, String> {
        Ok(Self {
            worker: LocalWorker::new(config)?,
            completions: VecDeque::new(),
            transfers: VecDeque::new(),
        })
    }
    pub fn abort(&mut self) {
        self.worker.abort();
        self.completions.clear();
        self.transfers.clear();
    }

    pub fn prepare(&mut self, id: wire::ArtifactId, bytes: &[u8]) -> Result<(), String> {
        let response = self.worker.request(Message::Prepare(wire::ArtifactSpec {
            id,
            abi: wire::ARTIFACT_ABI,
            bytes: bytes.len() as u64,
            digest: wire::Digest::of(bytes),
        }))?;
        if !matches!(response.as_slice(), [Message::Accepted { .. }]) {
            return Err("local prepare was not accepted".to_owned());
        }
        let mut prepared = false;
        for (index, chunk) in bytes.chunks(wire::MAX_CHUNK_BYTES).enumerate() {
            let response = self.worker.request(Message::ArtifactChunk {
                artifact: id,
                offset: (index * wire::MAX_CHUNK_BYTES) as u64,
                data: chunk.to_vec(),
            })?;
            match response.as_slice() {
                [] => {}
                [Message::Prepared { artifact }] if *artifact == id => prepared = true,
                _ => return Err("local artifact has an unexpected preparation receipt".to_owned()),
            }
        }
        if !prepared {
            return Err("local artifact was not prepared".to_owned());
        }
        Ok(())
    }

    pub fn allocate(
        &mut self,
        partition: u32,
        handle: wire::RemoteHandle,
        bytes: u64,
    ) -> Result<(), String> {
        let response = self.worker.request(Message::Allocate {
            partition,
            handle,
            bytes,
            alignment: 16,
        })?;
        match response.as_slice() {
            [Message::Allocated { handle: returned }] if *returned == handle => Ok(()),
            _ => Err("local allocation was not acknowledged".to_owned()),
        }
    }

    pub fn write(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        version: u64,
        data: &[u8],
    ) -> Result<(), String> {
        for (index, chunk) in data.chunks(wire::MAX_CHUNK_BYTES).enumerate() {
            let at = offset
                .checked_add((index * wire::MAX_CHUNK_BYTES) as u64)
                .ok_or("local write offset overflow")?;
            let response = self.worker.request(Message::Write {
                handle,
                offset: at,
                version: wire::Version(version),
                data: chunk.to_vec(),
            })?;
            if !matches!(response.as_slice(), [Message::Completed { .. }]) {
                return Err("local write was not acknowledged".to_owned());
            }
        }
        Ok(())
    }

    pub fn read(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        bytes: u64,
        version: u64,
        after: u64,
    ) -> Result<Vec<u8>, String> {
        let response = self.worker.request(Message::Read {
            handle,
            offset,
            bytes,
            version: wire::Version(version),
            after: CompletionId(after),
        })?;
        let mut result = Vec::new();
        let mut finished = false;
        for message in response {
            match message {
                Message::ReadChunk {
                    handle: returned,
                    offset: at,
                    version: actual,
                    data,
                    last,
                } if !finished
                    && returned == handle
                    && at == offset + result.len() as u64
                    && actual.0 == version =>
                {
                    if result.len() as u64 + data.len() as u64 > bytes {
                        return Err("local read exceeded its requested extent".to_owned());
                    }
                    result.extend(data);
                    finished = last;
                }
                _ => return Err("local read has an unexpected receipt".to_owned()),
            }
        }
        if !finished || result.len() as u64 != bytes {
            return Err("local read was incomplete".to_owned());
        }
        Ok(result)
    }

    pub fn submit(&mut self, launches: Vec<wire::Launch>) -> Result<(), String> {
        if self.completions.len().saturating_add(launches.len())
            > wire::Limits::default().max_inflight_commands as usize
        {
            return Err("local completion queue is full".to_owned());
        }
        let response = self.worker.request(Message::SubmitBatch { launches })?;
        let mut responses = response.into_iter();
        if !matches!(responses.next(), Some(Message::Accepted { .. })) {
            return Err("local batch was not accepted".to_owned());
        }
        for message in responses {
            match message {
                Message::Completed { completion } => self.completions.push_back(completion),
                _ => return Err("local launch has an unexpected receipt".to_owned()),
            }
        }
        Ok(())
    }

    pub fn complete(&mut self, ids: &[CompletionId]) -> Result<(), String> {
        for id in ids {
            if self.completions.pop_front() != Some(*id) {
                return Err("local completion was absent or out of order".to_owned());
            }
        }
        Ok(())
    }

    pub fn transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        let completion = transfer.completion;
        let response = self.worker.request(Message::Transfer(transfer))?;
        match response.as_slice() {
            [Message::Completed { completion: actual }] if *actual == completion => Ok(()),
            _ => Err("local transfer was incomplete".to_owned()),
        }
    }

    pub fn begin_transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        if self.transfers.len() >= wire::Limits::default().max_inflight_commands as usize {
            return Err("local transfer receipt queue full".to_owned());
        }
        let completion = transfer.completion;
        let messages = self.worker.request(Message::BeginTransfer(transfer))?;
        if !matches!(messages.as_slice(),[Message::Accepted{..},Message::Completed{completion:actual}] if *actual==completion)
        {
            return Err("local transfer snapshot was not accepted".to_owned());
        }
        self.transfers.push_back(completion);
        Ok(())
    }

    pub fn finish_transfers(&mut self, ids: &[CompletionId]) -> Result<(), String> {
        for id in ids {
            if self.transfers.pop_front() != Some(*id) {
                return Err("local transfer completion was absent or out of order".to_owned());
            }
        }
        Ok(())
    }

    pub fn reduce(
        &mut self,
        handle: wire::RemoteHandle,
        offset_bytes: u64,
        elements: u32,
        version: u64,
        after: u64,
        completion: u64,
    ) -> Result<i64, String> {
        let response = self.worker.request(Message::ReduceI32 {
            handle,
            offset_bytes,
            elements,
            version: wire::Version(version),
            after: CompletionId(after),
            completion: CompletionId(completion),
        })?;
        match response.as_slice() {
            [
                Message::ReducedI64 {
                    completion: actual,
                    value,
                },
            ] if actual.0 == completion => Ok(*value),
            _ => Err("local reduction was incomplete".to_owned()),
        }
    }

    pub fn release(&mut self, handle: wire::RemoteHandle) -> Result<(), String> {
        let response = self.worker.request(Message::Release { handle })?;
        match response.as_slice() {
            [Message::Released { handle: actual }] if *actual == handle => Ok(()),
            _ => Err("local release was incomplete".to_owned()),
        }
    }

    pub fn retire_completed(&mut self, through: CompletionId) -> Result<(), String> {
        if !self.completions.is_empty() || !self.transfers.is_empty() {
            return Err(
                "local retirement requires observed launch and transfer completions".to_owned(),
            );
        }
        let response = self.worker.request(Message::RetireCompleted { through })?;
        if matches!(response.as_slice(),[Message::Retired{through:actual}] if *actual==through) {
            Ok(())
        } else {
            Err("local completion retirement was not acknowledged".to_owned())
        }
    }

    pub fn inspect(&mut self) -> Result<wire::WorkerStats, String> {
        let response = self.worker.request(Message::Inspect)?;
        match response.into_iter().next() {
            Some(Message::Stats(stats)) => Ok(stats),
            _ => Err("local inspection was incomplete".to_owned()),
        }
    }

    pub fn close(&mut self) -> Result<(), String> {
        let response = self.worker.request(Message::Close)?;
        self.completions.clear();
        self.transfers.clear();
        if matches!(response.as_slice(), [Message::Closed]) {
            Ok(())
        } else {
            Err("local close was incomplete".to_owned())
        }
    }
}

#[cfg(test)]
#[path = "local_test.rs"]
mod tests;
