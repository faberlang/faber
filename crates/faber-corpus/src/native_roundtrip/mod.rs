//! Native-frontend roundtrip harness modules.
//!
//! Provides deterministic corpus inventory (`inventory`), same-locale Rust HIR re-emission
//! reference capture (`reference`), document reconstruction plus frozen canonical normalization
//! (`normalize`), structured outcome classification (`outcome`), reproducible baseline
//! persistence plus integrity verification (`snapshot`), and the versioned batch request / raw
//! candidate response protocol (`protocol`).

pub mod compare;
pub mod controls;
pub mod coverage;
pub mod inventory;
pub mod normalize;
pub mod outcome;
pub mod protocol;
pub mod reference;
pub mod shard;
pub mod snapshot;
