//! Admission and stage binding for the private AMD lowering pipeline.

pub mod binding;
mod control;

#[cfg(test)]
#[path = "binding_test.rs"]
mod binding_test;
#[cfg(test)]
#[path = "control_test.rs"]
mod control_test;
pub mod lower;
#[cfg(test)]
#[path = "lower_test.rs"]
mod lower_test;
