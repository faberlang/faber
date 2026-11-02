use super::{LocalClient, WorkerClient, wire};

pub(super) enum Endpoint {
    Remote(Box<WorkerClient>),
    Local(Box<LocalClient>),
}
macro_rules! route {
    ($self:expr, $method:ident($($argument:expr),* $(,)?)) => {
        match $self { Endpoint::Remote(client) => client.$method($($argument),*), Endpoint::Local(client) => client.$method($($argument),*) }
    };
}
impl Endpoint {
    pub(super) fn prepare(&mut self, id: wire::ArtifactId, bytes: &[u8]) -> Result<(), String> {
        route!(self, prepare(id, bytes))
    }
    pub(super) fn allocate(
        &mut self,
        partition: u32,
        handle: wire::RemoteHandle,
        bytes: u64,
    ) -> Result<(), String> {
        route!(self, allocate(partition, handle, bytes))
    }
    pub(super) fn write(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        version: u64,
        data: &[u8],
    ) -> Result<(), String> {
        route!(self, write(handle, offset, version, data))
    }
    pub(super) fn read(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        bytes: u64,
        version: u64,
        after: u64,
    ) -> Result<Vec<u8>, String> {
        route!(self, read(handle, offset, bytes, version, after))
    }
    pub(super) fn submit(&mut self, launches: Vec<wire::Launch>) -> Result<(), String> {
        route!(self, submit(launches))
    }
    pub(super) fn complete(&mut self, ids: &[wire::CompletionId]) -> Result<(), String> {
        route!(self, complete(ids))
    }
    pub(super) fn transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        route!(self, transfer(transfer))
    }
    pub(super) fn reduce(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        elements: u32,
        version: u64,
        after: u64,
        completion: u64,
    ) -> Result<i64, String> {
        route!(
            self,
            reduce(handle, offset, elements, version, after, completion)
        )
    }
    pub(super) fn release(&mut self, handle: wire::RemoteHandle) -> Result<(), String> {
        route!(self, release(handle))
    }
    pub(super) fn close(&mut self) -> Result<(), String> {
        route!(self, close())
    }
    pub(super) fn inspect(&mut self) -> Result<wire::WorkerStats, String> {
        route!(self, inspect())
    }
}

impl Endpoint {
    pub(super) fn begin_transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        route!(self, begin_transfer(transfer))
    }
    pub(super) fn finish_transfers(&mut self, ids: &[wire::CompletionId]) -> Result<(), String> {
        route!(self, finish_transfers(ids))
    }
}

impl Endpoint {
    pub(super) fn retire_completed(&mut self, through: wire::CompletionId) -> Result<(), String> {
        route!(self, retire_completed(through))
    }
}

impl Endpoint {
    pub(super) fn abort(&mut self) {
        route!(self, abort());
    }
}
