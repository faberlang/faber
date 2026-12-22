//! Map semantic `instans<N>` types to runtime `faber::InstansPraecisio` tokens.
//!
//! WHY: conversion and genus `valor` extraction must agree on the precision
//! variant passed into `Instans::try_from_valor` / `from_nanos`.

use radix_types::instant_precision::InstansPrecision as SemanticInstantPrecision;
use radix_types::{Primitive, Type};

const INSTANT_SECOND: &str = "faber::InstansPraecisio::Secunda";
const INSTANT_MILLISECOND: &str = "faber::InstansPraecisio::Millisecunda";
const INSTANT_MICROSECOND: &str = "faber::InstansPraecisio::Microsecunda";
const INSTANT_NANOSECOND: &str = "faber::InstansPraecisio::Nanosecunda";

/// Resolved semantic instans type → Rust runtime precision enum path.
pub(in crate::expr) fn runtime_instant_precision(target_ty: &Type) -> Option<&'static str> {
    match target_ty {
        Type::Primitive(Primitive::Instant) => Some(INSTANT_SECOND),
        Type::SizedInstant(SemanticInstantPrecision::Millis) => Some(INSTANT_MILLISECOND),
        Type::SizedInstant(SemanticInstantPrecision::Micros) => Some(INSTANT_MICROSECOND),
        Type::SizedInstant(SemanticInstantPrecision::Nanos) => Some(INSTANT_NANOSECOND),
        _ => None,
    }
}
