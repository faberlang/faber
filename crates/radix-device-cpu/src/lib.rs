//! Radix CPU device: a [`radix_device_core::runtime::DeviceRuntime`] over
//! plain byte buffers.
//!
//! The skeleton proves the device shape with a closure engine, before any
//! kernel exists:
//!
//! - **discovery** — one CPU entry; the worker capacity is
//!   `std::thread::available_parallelism`, the identity model is the host
//!   name (the core count is partition budget, never identity);
//! - **buffers** — `alloc` / `write` / `read` / `release` over byte vectors
//!   under the partition's one byte budget; an over-budget allocation is the
//!   **recoverable** out-of-memory error and the runtime stays usable;
//! - **launches** — a FIFO queue. A launch is encoded, never run, until a
//!   sync point (`sync`, `read`, `write`, `release`); the queue then runs in
//!   order, one launch at a time;
//! - **workers** — one persistent N-thread pool (N is the global worker
//!   budget passed to [`CpuRuntime::new`]) executes the *chunks* of a launch
//!   across every partition. A chunk is a contiguous range of workgroups
//!   (linear order, x fastest); the launch uses at most `4 * N` chunks when
//!   every active partition can still receive one. Each chunk records its
//!   writes and writes are applied in chunk order after the launch, so a
//!   launch whose workgroups write disjoint bytes gives the same result at
//!   any worker count. A chunk that stops at a recoverable fault site ends
//!   that order: its own writes land and no later chunk's do, so a recovered
//!   launch also gives the same result at any worker count. Two different
//!   chunks writing overlapping bytes of one buffer fail the launch (lanes
//!   are independent).
//! - **lane chunks** — a kernel that runs any lane interval
//!   ([`engine::KernelEngine::lane_granular`]) is cut below its workgroups
//!   once a lane of its entry has been priced, into at most `16 * N` chunks that
//!   each run long enough to hide their own overhead ([`LaneSplitPolicy`]); a
//!   cheap launch keeps its workgroup chunks, and the result never depends
//!   on the cut.
//!
//! Every fault is attributed to the [`radix_device_core::runtime::LaunchId`]
//! of the launch that raised it and is delivered at the next `sync` or `read`.
//!
//! Seams left open on purpose: the kernel engine ([`engine::KernelEngine`];
//! the FMIR engine is a later unit). The worker priority class
//! ([`pool::WorkerPriority`]) is settled: `Reduced` is the CPU device default
//! and [`pool::WorkerPool`] applies it through libc on each worker thread
//! (Utility `QoS` on macOS, `nice + 10` on Linux).

pub mod engine;
pub mod native;
mod overlap;
pub mod pool;
pub mod runtime;

pub use engine::{
    ClosureEngine, Kernel, KernelEngine, KernelResult, LaunchContext, chunk_workgroups,
};
pub use native::{
    ChunkCall, ChunkStatus, GatherRows, GatherSite, NativeSignature, PackedArg, WriteExtents,
    changed_element_ranges, run_native_chunk, run_native_chunk_within,
};
pub use pool::{WorkerPool, WorkerPriority};
pub use runtime::{CpuRuntime, LaneSplitPolicy};

#[cfg(test)]
#[path = "runtime_test.rs"]
mod tests;

#[cfg(test)]
#[path = "mesh_test.rs"]
mod mesh_tests;
