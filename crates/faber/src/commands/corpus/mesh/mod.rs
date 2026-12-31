//! FCH1 mesh-reactor corpus runner foundations: wire protocol, routing, and oracle judge.
//!
//! Because `faber-leaf/src/mesh/router.rs` uses deterministic single-winner anycast
//! `(hops, origin_id)` with no ECMP, workers advertise worker-unique routes
//! (`corpus:w/<worker_id>` and `corpus:compile/<worker_id>`) and register capabilities
//! on `corpus:coord/register`.

#[allow(dead_code)]
pub(super) mod cache;
pub(super) mod check_apple;
pub(super) mod check_extended;
#[allow(dead_code)]
pub(super) mod check_extended_session;
pub(super) mod check_gpu_ir;
#[allow(dead_code)]
pub(super) mod check_gpu_ir_pool;
pub(super) mod check_rust;
#[allow(dead_code)]
pub(super) mod compile_stage;
pub(crate) mod compile_worker;
pub(super) mod coordinator;
pub(super) mod coordinator_cli;
pub(super) mod coordinator_spawn;
#[allow(dead_code)]
pub(super) mod in_process_check;
pub(super) mod jsonl_stream;
pub(super) mod judge;
pub(super) mod protocol;
pub(super) mod run_exec;
pub(super) mod run_exec_pool;
pub(super) mod run_exec_stage;
pub(super) mod scheduler;
pub(super) mod target_worker;
pub(super) mod target_worker_pool;
