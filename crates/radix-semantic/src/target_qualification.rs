//! Compatibility import path for target qualification of an analyzed application.
//!
//! `analyzed_application` owns the records and classifier. Qualification borrows a coherent
//! snapshot, a target identity, and caller-supplied borrow diagnostics; it returns status,
//! deduplicated gap slugs, notes, and the base snapshot stamp without mutating the snapshot.
//! Unsupported coverage is represented in the result, not by emitting partial target code.
//! This re-export adds no checks or effects: a supported classification is not a promise
//! that the backend is compiled in, that emission succeeds, or that a product route exists.

#[allow(unused_imports)] // public re-export surface for G5 consumers
/// Canonical qualification status, report, and classifier from `analyzed_application`.
///
/// See `crate::analyzed_application::qualify_for_target` for the classification boundary;
/// this path does not define a second policy or run target tools.
pub use super::analyzed_application::{
    QualificationStatus, TargetQualification, qualify_for_target,
};
