//! Native-frontend roundtrip harness modules.
//!
//! Currently provides deterministic corpus inventory and filesystem/discovery reconciliation
//! (`inventory`). Subsequent stages add reference capture, baseline checks, and verification.

pub mod inventory;
