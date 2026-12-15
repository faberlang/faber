//! Registry of compiler-managed fault codes (`ERRnnn`).
//!
//! A fault code is a stable, locale-independent identity for a compiler-managed
//! fault variant. Programs match on the variant (or on the union), never on the
//! number, and the code is the same in every locale while the variant word is
//! translated. The number exists for surfaces that cannot carry a name: exit
//! classes, wire records, and cross-process reporting.
//!
//! KEEP IN SYNC: `runtime/c/faber.h` repeats `FAULT_CODES` as a static table
//! (verified by `c_runtime_carries_every_registered_fault_code`).

/// One registered fault variant and the code that identifies it forever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultCode {
    /// Stable `ERRnnn` code, unique across the whole registry.
    pub code: &'static str,
    /// Fault union the variant belongs to (for example `IoFault`).
    pub family: &'static str,
    /// Declared variant name inside the family.
    pub variant: &'static str,
}

/// The flat registry of compiler-managed fault codes.
///
/// Allocation rule: codes are handed out in creation order from one flat space
/// of `ERRnnn` numbers; the number carries no meaning and is never derived from
/// errno or any platform/target number. A number is fixed once it is published:
/// never edit it and never reuse it, even if the variant is removed — a stored
/// or printed code must keep naming the fault it named when it was issued.
/// Removed variants move their code to [`RETIRED_CODES`].
///
// One row per code; without this rustfmt expands each entry to five lines.
#[rustfmt::skip]
pub const FAULT_CODES: &[FaultCode] = &[
    FaultCode { code: "ERR001", family: "IoFault", variant: "NotFound" },
    FaultCode { code: "ERR002", family: "IoFault", variant: "Permission" },
    FaultCode { code: "ERR003", family: "IoFault", variant: "NotADirectory" },
    FaultCode { code: "ERR004", family: "IoFault", variant: "IsADirectory" },
    FaultCode { code: "ERR005", family: "IoFault", variant: "InvalidArgument" },
    FaultCode { code: "ERR006", family: "IoFault", variant: "AlreadyExists" },
    FaultCode { code: "ERR007", family: "IoFault", variant: "TimedOut" },
    FaultCode { code: "ERR008", family: "IoFault", variant: "ConnectionRefused" },
    FaultCode { code: "ERR009", family: "IoFault", variant: "ConnectionReset" },
    FaultCode { code: "ERR010", family: "IoFault", variant: "AddrInUse" },
    FaultCode { code: "ERR011", family: "IoFault", variant: "Io" },
    FaultCode { code: "ERR012", family: "IoFault", variant: "Closed" },
    FaultCode { code: "ERR013", family: "IoFault", variant: "Unset" },
    FaultCode { code: "ERR014", family: "IoFault", variant: "Unavailable" },
    FaultCode { code: "ERR015", family: "IoFault", variant: "Cancelled" },
    FaultCode { code: "ERR016", family: "ConversioFault", variant: "Failed" },
    FaultCode { code: "ERR017", family: "ConversioFault", variant: "OutOfRange" },
    FaultCode { code: "ERR018", family: "IndexFault", variant: "NegativeIndex" },
    FaultCode { code: "ERR019", family: "IndexFault", variant: "ListIndexOutOfBounds" },
    FaultCode { code: "ERR020", family: "IndexFault", variant: "ListWindowOutOfBounds" },
    FaultCode { code: "ERR021", family: "IndexFault", variant: "TextIndexOutOfBounds" },
    FaultCode { code: "ERR022", family: "IndexFault", variant: "TextWindowOutOfBounds" },
    FaultCode { code: "ERR023", family: "IndexFault", variant: "BytesIndexOutOfBounds" },
    FaultCode { code: "ERR024", family: "IndexFault", variant: "TensorStoreOutOfBounds" },
    FaultCode { code: "ERR025", family: "MapFault", variant: "MissingKey" },
    FaultCode { code: "ERR026", family: "MapFault", variant: "ChangedDuringIteration" },
    FaultCode { code: "ERR027", family: "MapFault", variant: "PushAtCapacity" },
    FaultCode { code: "ERR028", family: "RangeFault", variant: "RangeStep" },
    FaultCode { code: "ERR029", family: "RangeFault", variant: "IntervalStep" },
    FaultCode { code: "ERR030", family: "RangeFault", variant: "IntervalBoundsMonotonic" },
    FaultCode { code: "ERR031", family: "RangeFault", variant: "IntervalClampEmpty" },
    FaultCode { code: "ERR032", family: "ArithmeticaFault", variant: "DivideByZero" },
    FaultCode { code: "ERR033", family: "ArithmeticaFault", variant: "Overflow" },
    FaultCode { code: "ERR034", family: "ArithmeticaFault", variant: "ModulusDivideByZero" },
    FaultCode { code: "ERR035", family: "ArithmeticaFault", variant: "NegativeShiftCount" },
    FaultCode { code: "ERR036", family: "ArithmeticaFault", variant: "ShiftCountTooLarge" },
    FaultCode { code: "ERR037", family: "ArithmeticaFault", variant: "NegativeExponent" },
];

/// Codes whose variant was removed. A retired code is never handed out again,
/// so an old number can never start naming a different fault.
pub const RETIRED_CODES: &[&str] = &[];

/// The five built-in fault families declared in `runtime/faults.fab`.
///
/// `IoFault` is registered in [`FAULT_CODES`] but is a Norma declaration, not
/// one of the implicit-prelude families, so it is deliberately absent here.
pub const BUILTIN_FAMILIES: &[&str] = &[
    "ConversioFault",
    "IndexFault",
    "MapFault",
    "RangeFault",
    "ArithmeticaFault",
];

/// Whether `family` names one of the five built-in fault unions.
#[must_use]
pub fn is_builtin_family(family: &str) -> bool {
    BUILTIN_FAMILIES.contains(&family)
}

/// The code registered for an exact `(family, variant)` pair, `None` otherwise.
///
/// The lookup is by exact pair: a variant name alone, or a family spelled
/// differently, finds nothing. Callers keep an unregistered name as plain
/// display text rather than failing (see the runner's
/// `fault_code_for_display_name`).
#[must_use]
pub fn fault_code(family: &str, variant: &str) -> Option<&'static str> {
    FAULT_CODES
        .iter()
        .find(|entry| entry.family == family && entry.variant == variant)
        .map(|entry| entry.code)
}

#[cfg(test)]
#[path = "fault_codes_test.rs"]
mod tests;
