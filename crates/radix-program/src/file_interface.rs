//! Analyzed export extraction is shared with the single-module import preparer.

pub use radix_module::program::interface_snapshot::*;
use radix_module::{driver::AnalyzedModule, file_interface::FileInterface};

/// Attach live source-provider evidence to an interface extracted from this link candidate.
pub(crate) fn attach_device_source_bodies(
    interface: &mut FileInterface,
    producer: &AnalyzedModule,
) {
    interface.device_source_bodies =
        radix_module::file_interface::DeviceSourceBodies::from_producer(
            interface,
            &producer.hir,
            &producer.types,
            &producer.resolver,
            &producer.interner,
            &producer.kernel_eligibility,
        );
}

#[cfg(test)]
use radix_module::file_interface::{InterfaceEligibilityContract, InterfaceEligibilityProof};

#[cfg(test)]
#[path = "file_interface_test.rs"]
mod tests;

#[cfg(test)]
#[path = "file_interface_s0r1_test.rs"]
mod file_interface_s0r1_test;

#[cfg(test)]
#[path = "file_interface_const_test.rs"]
mod file_interface_const_test;

#[cfg(test)]
#[path = "file_interface_map_test.rs"]
mod file_interface_map_test;
