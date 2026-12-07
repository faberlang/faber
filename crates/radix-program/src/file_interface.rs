//! Analyzed export extraction is shared with the single-module import preparer.

pub use radix_module::program::interface_snapshot::*;

#[cfg(test)]
use radix_module::file_interface::{
    FileInterface, InterfaceEligibilityContract, InterfaceEligibilityProof,
};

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
