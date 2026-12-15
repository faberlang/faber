//! Target-neutral device programs assembled from validated MIR and carried device metadata.
//!
//! This module owns the kernel, buffer, launch, and result schema, its typed constructor, and
//! consistency checks. It does not lower source expressions, perform differentiation, emit kernel
//! source, or submit device work. Algorithmic recipes belong to [`crate::kernel_plan`]; their
//! derivation and host-facing launch descriptors belong to [`crate::device_program_plans`].
//!
//! [`build_device_program`] borrows validated MIR, its interner, companion relations, device
//! metadata, and optional training facts from the same program. It derives a [`DeviceProgram`]
//! and a matching [`crate::device_semantics::DeviceSemantics`] sidecar.
//! Buffer and launch IDs are local to the constructed program; MIR function and type handles
//! still require the matching MIR and type/layout tables. Content versions describe buffer
//! shape snapshots, not logical write generations: those live in the semantic sidecar.
//!
//! [`DeviceProgram::validate`] checks repeated identity/version facts, resource roles, launch
//! references, and declared result writers. [`DeviceProgram::validate_with_semantics`] additionally
//! couples results, dependencies, generations, initialization declarations, output coverage, and
//! prepared regions to the sidecar. Neither check proves target support, device-effect legality,
//! or runtime argument validity. Public record construction is unchecked; callers must validate
//! assembled or modified records before relying on these contracts. A constructor selection with
//! no device functions returns empty records without validation, not an executable device payload.
//!
//! Failures are returned as [`DeviceProgramBuildError`] or [`DeviceProgramError`] values rather
//! than emitted diagnostics or partial successful output. These operations allocate host-side
//! analysis data only: they perform no file I/O, tool invocation, or device allocation.
//!
//! # Source map
//!
//! - `types.rs` defines the inert records and ABI adapters; `program.rs` defines their checks.
//! - `constructor.rs` composes typed MIR facts, using `host_wiring.rs` and `loop_carry.rs` to
//!   preserve host-value connectivity and distinguish within-step dependencies from loop carries.
//! - `registry.rs` exposes buffer/version access rows; candidate writer/reader pairs are not by
//!   themselves a schedule or the carried dependency graph.
//! - [`launch_geometry`] derives call-site geometry for supported runtime-shaped plans; static
//!   geometry is carried on [`KernelUnit`]. Consumers still apply their own capability checks.

mod constant_args;
mod constructor;
mod constructor_record;
mod error;
mod helpers;
mod host_wiring;
/// Runtime-shape geometry and companion entry naming for supported kernel plans.
pub mod launch_geometry;
/// Projection-sensitive aggregate value tracing for training adapters.
pub mod leaf_trace;
mod loop_carry;
mod program;
mod registry;
pub(crate) mod resident_step;
pub use resident_step::{
    DeviceResidentBound, with_resident_carried_facts, with_scoped_resident_carried_facts,
};
/// Typed package training facts, including carried-record recognition.
pub mod training_facts;
mod types;

/// Constant-argument specialization of scalar kernel parameters.
pub use constant_args::{apply_constant_arguments, constant_argument_specializations};
#[cfg(test)]
#[path = "constant_args_test.rs"]
mod constant_args_test;
pub(crate) use constructor::format_kernel_label;
/// Typed MIR materialization and the metadata supplied to its construction boundary.
pub use constructor::*;
/// Structured failures from schema and semantic consistency checks.
pub use error::*;
/// Derived buffer/version access records and candidate producer-consumer pairs.
pub use registry::*;
/// Shared device-program records, identity types, and ABI-to-schema adapters.
pub use types::*;

#[cfg(test)]
#[path = "constructor_test.rs"]
mod constructor_tests;

#[cfg(test)]
#[path = "device_program_test.rs"]
mod tests;

#[cfg(test)]
#[path = "pointwise_fusion_program_test.rs"]
mod pointwise_fusion_program_test;

#[cfg(test)]
#[path = "companion_transpose_native_test.rs"]
mod companion_transpose_native_test;
