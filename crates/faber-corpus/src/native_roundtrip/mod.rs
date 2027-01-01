//! Native-frontend roundtrip harness modules.
//!
//! Currently provides deterministic corpus inventory (`inventory`), same-locale Rust HIR
//! re-emission reference capture (`reference`), and structured outcome classification (`outcome`).

pub mod inventory;
pub mod outcome;
pub mod reference;
