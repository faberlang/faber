//! Native-frontend roundtrip harness modules.
//!
//! Provides deterministic corpus inventory (`inventory`), same-locale Rust HIR re-emission
//! reference capture (`reference`), document reconstruction plus frozen canonical normalization
//! (`normalize`), and structured outcome classification (`outcome`).

pub mod inventory;
pub mod normalize;
pub mod outcome;
pub mod reference;
