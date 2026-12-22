//! Private AMD wavefront register IR.

pub mod ir;
pub mod legalize;
mod liveness;
pub mod reg;
pub mod regalloc;
pub mod sexp;
pub mod target;
pub mod verify;
pub mod verify_phys;

mod units;

#[cfg(test)]
mod ir_test;

#[cfg(test)]
mod cfg_test;

#[cfg(test)]
mod extra_test;

#[cfg(test)]
mod constraints_test;

#[cfg(test)]
mod regalloc_test;

#[cfg(test)]
mod legalize_test;

#[cfg(test)]
mod verify_phys_test;
