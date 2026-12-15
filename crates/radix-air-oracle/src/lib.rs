//! Test-side device-path oracle: the independent semantic oracle and the
//! actual-program equivalence gate.
//!
//! Package `radix-air-oracle` owns the two mir-consuming oracle modules the
//! production AIR crate used to compile (`device_program_oracle`,
//! `origin_preservation`, defect-audit P0-1 / design note). Its dependency set is
//! `{radix-air-nodes, radix-hir, radix-mir, radix-types}` with **no edge to
//! `radix-air`**: the AIR→MIR bridge (`to_mir_program` / `to_mir_bridge`)
//! lives in `radix-air`, so re-entering the production path from here is an
//! unresolvable-name compile error — the retired substring guard
//! (`oracle_never_reenters_the_production_path`) is now enforced by the crate
//! graph instead.
//!
//! The oracle derives expected facts from the AIR AST through
//! `radix-air-nodes` (the mir-free leaf); `radix-air` consumes this crate as
//! a dev-dependency only, so `origin_preservation_test.rs` keeps proving the
//! gate while production builds stop compiling these ~1.2k test-only lines.
//!
//! `radix_air_nodes::{nodes, independent_reference}` are re-exported for
//! path stability, so the moved modules' `crate::nodes` /
//! `crate::independent_reference` imports resolve unchanged.

pub use radix_air_nodes::{independent_reference, nodes};

pub mod device_program_oracle;
pub mod origin_preservation;
