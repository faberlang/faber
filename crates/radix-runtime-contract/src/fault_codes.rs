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
/// The built-in failure families proposed in
/// `docs/design/built-in-error-codes.md` are deliberately **not** registered:
/// the note is awaiting operator approval, and a number is fixed once it
/// reaches main. Their variants are declared in `runtime/faults.fab` and
/// named by `Trap::fault_identity`; their rows are issued from this space,
/// in creation order after the last row, only when that approval lands.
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
];

/// Codes whose variant was removed. A retired code is never handed out again,
/// so an old number can never start naming a different fault.
pub const RETIRED_CODES: &[&str] = &[];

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
