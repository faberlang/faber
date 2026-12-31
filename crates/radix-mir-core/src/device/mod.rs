//! Shared device identity, companion relations, composition survivor checks, and
//! structural result-aggregation slot recognition.
//!
//! The conservative `ValidatedMir`-based lowerability gate (`safe`) lives in `radix-mir::device`.

mod companion;
mod fragments;
mod result_aggregation;
mod roles;

pub use companion::*;
pub use fragments::{
    FragmentSurvivor, FragmentSurvivorKind, NUCLEUM_FRAGMENT_SURVIVED,
    first_surviving_fragment_call, reject_nucleum_fragment_survivors, surviving_nucleum_fragments,
};
pub use result_aggregation::*;
pub use roles::*;
