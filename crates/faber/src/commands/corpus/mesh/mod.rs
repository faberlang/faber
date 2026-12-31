//! FCH1 mesh-reactor corpus runner foundations: wire protocol, routing, and oracle judge.
//!
//! Because `faber-leaf/src/mesh/router.rs` uses deterministic single-winner anycast
//! `(hops, origin_id)` with no ECMP, workers advertise worker-unique routes
//! (`corpus:w/<worker_id>` and `corpus:compile/<worker_id>`) and register capabilities
//! on `corpus:coord/register`.

#[allow(dead_code)]
pub(super) mod cache;
#[allow(dead_code)]
#[allow(dead_code)]
pub(super) mod check_apple;
#[allow(dead_code)]
pub(super) mod check_extended;
#[allow(dead_code)]
pub(super) mod check_extended_session;
#[allow(dead_code)]
pub(super) mod check_gpu_ir;
#[allow(dead_code)]
pub(super) mod check_gpu_ir_pool;
#[allow(dead_code)]
pub(super) mod check_rust;
#[allow(dead_code)]
pub(super) mod compile_stage;
#[allow(dead_code)]
pub(crate) mod compile_worker;
#[allow(dead_code)]
pub(super) mod in_process_check;
#[allow(dead_code)]
pub(super) mod jsonl_stream;
#[allow(dead_code)]
pub(super) mod judge;
#[allow(dead_code)]
pub(super) mod protocol;
#[allow(dead_code)]
pub(super) mod scheduler;
#[allow(dead_code)]
pub(super) mod target_worker;
#[allow(dead_code)]
pub(super) mod target_worker_pool;
