//! Native-frontend roundtrip harness modules.
//!
//! Currently provides deterministic corpus inventory (`inventory`), same-locale Rust HIR
//! re-emission reference capture (`reference`), and document reconstruction plus frozen canonical
//! normalization (`normalize`).

pub mod inventory;
pub mod normalize;
pub mod reference;
