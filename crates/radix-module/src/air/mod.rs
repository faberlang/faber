//! Analyzed HIR to AIR lowering and the feature-gated AIR API facade.
//!
//! [`lower_program`] reads checked HIR and its matching type, symbol, and function-lane tables.
//! It selects concrete AIR functions and builds a let-binding value graph, returning structured
//! rejections rather than partial output. It neither decides lane membership nor repeats
//! semantic admission. The semantic AIR passes must have specialized and unrolled executable
//! bodies before this boundary; raw HIR inspection is not sufficient input.
//!
//! The re-exports supply the AIR nodes, structural validation, reverse differentiation, fusion,
//! and AIR-to-MIR bridge. These implementations are separate from the HIR translator. Successful
//! construction is not a validation token or a promise of derivative/backend support: the driver
//! validates AIR, bridges it to MIR, and validates replacements in the destination MIR context.
//!
//! This facade exists only with the `device` Cargo feature. Lowering allocates data without I/O,
//! process execution, or mutation of analyzed inputs. See `lower_test.rs` for translation and
//! rejection checks and `to_mir_test.rs` for the subsequent bridge boundary.

mod lower;

#[cfg(test)]
#[path = "to_mir_test.rs"]
mod to_mir_tests;

/// Build the concrete AIR graph or return lowering rejections; semantic admission is upstream.
pub use lower::{
    AirLowerError, ImportedAirFunction, lower_program, lower_program_with_imports, lower_program_with_origins,
    lower_program_with_origins_and_imports,
};
/// AIR value-graph definitions, structural validation, and reverse-AD/fusion transforms.
///
/// Their contracts belong to the re-exported items, not to HIR lowering.
pub use radix_air::*;
/// AIR-to-MIR translation and its structural proof support.
///
/// Bridging can reject an AIR graph that was successfully constructed and structurally validated.
pub use radix_air_bridge::*;
