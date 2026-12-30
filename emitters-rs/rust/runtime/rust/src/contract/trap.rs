//! Faber runtime package copy of the Radix-owned trap contract: the one
//! stderr line and the one sysexits exit class of a Faber-raised failure.
//!
//! Authority: `radix-runtime-contract` `trap` (`TRAP_LINE_PREFIX`,
//! `ABORT_LINE_PREFIX`, `TRAP_TABLE`). The runtime package is a standalone
//! public crate, so the two line prefixes and the two classes generated Rust
//! raises are committed here as faithful copies of the authority values.
//!
//! KEEP IN SYNC: `radix/crates/radix-runtime-contract/src/trap.rs`
//! (`TRAP_LINE_PREFIX`, `ABORT_LINE_PREFIX`, and the `TRAP_TABLE` rows for
//! `TrapKind::Conversion` and `TrapKind::ProgramLogic`) and
//! `radix/crates/radix-runtime-contract/src/fault_codes.rs` (`FAULT_CODES`,
//! with `io_fault_kind` and the `TRAP_TABLE` class of each variant) for
//! [`abort_exit_class`].

/// Prefix of the one stderr line of a Faber-raised failure.
pub const TRAP_LINE_PREFIX: &str = "error: ";

/// The stderr line (without the newline) of a failure whose registered fault
/// code is known: `error[ERRnnn]: <text>`. A failure with no registered code
/// prints the plain [`TRAP_LINE_PREFIX`] line instead.
#[must_use]
pub fn trap_line_with_code(code: &str, text: &str) -> String {
    let word = TRAP_LINE_PREFIX.trim_end_matches(": ");
    format!("{word}[{code}]: {text}")
}

/// The built-in fault codes this runtime package can raise, copied from
/// `radix/crates/radix-runtime-contract/src/fault_codes.rs` (`FAULT_CODES`).
/// KEEP IN SYNC with that registry; the standalone package cannot depend on
/// it.
pub const FAULT_CODES: &[(&str, &str, &str)] = &[
    ("ERR001", "IoFault", "NotFound"),
    ("ERR002", "IoFault", "Permission"),
    ("ERR003", "IoFault", "NotADirectory"),
    ("ERR004", "IoFault", "IsADirectory"),
    ("ERR005", "IoFault", "InvalidArgument"),
    ("ERR006", "IoFault", "AlreadyExists"),
    ("ERR007", "IoFault", "TimedOut"),
    ("ERR008", "IoFault", "ConnectionRefused"),
    ("ERR009", "IoFault", "ConnectionReset"),
    ("ERR010", "IoFault", "AddrInUse"),
    ("ERR011", "IoFault", "Io"),
    ("ERR012", "IoFault", "Closed"),
    ("ERR013", "IoFault", "Unset"),
    ("ERR014", "IoFault", "Unavailable"),
    ("ERR015", "IoFault", "Cancelled"),
    ("ERR016", "ConversioFault", "Failed"),
    ("ERR017", "ConversioFault", "OutOfRange"),
    ("ERR018", "IndexFault", "NegativeIndex"),
    ("ERR019", "IndexFault", "ListIndexOutOfBounds"),
    ("ERR020", "IndexFault", "ListWindowOutOfBounds"),
    ("ERR021", "IndexFault", "TextIndexOutOfBounds"),
    ("ERR022", "IndexFault", "TextWindowOutOfBounds"),
    ("ERR023", "IndexFault", "BytesIndexOutOfBounds"),
    ("ERR024", "IndexFault", "TensorStoreOutOfBounds"),
    ("ERR025", "MapFault", "MissingKey"),
    ("ERR026", "MapFault", "ChangedDuringIteration"),
    ("ERR027", "MapFault", "PushAtCapacity"),
    ("ERR028", "RangeFault", "RangeStep"),
    ("ERR029", "RangeFault", "IntervalStep"),
    ("ERR030", "RangeFault", "IntervalBoundsMonotonic"),
    ("ERR031", "RangeFault", "IntervalClampEmpty"),
    ("ERR032", "ArithmeticaFault", "DivideByZero"),
    ("ERR033", "ArithmeticaFault", "Overflow"),
    ("ERR034", "ArithmeticaFault", "ModulusDivideByZero"),
    ("ERR035", "ArithmeticaFault", "NegativeShiftCount"),
    ("ERR036", "ArithmeticaFault", "ShiftCountTooLarge"),
    ("ERR037", "ArithmeticaFault", "NegativeExponent"),
];

/// The code registered for an exact `(family, variant)` pair.
#[must_use]
pub fn fault_code(family: &str, variant: &str) -> Option<&'static str> {
    FAULT_CODES
        .iter()
        .find(|(_, registered_family, registered_variant)| {
            *registered_family == family && *registered_variant == variant
        })
        .map(|(code, _, _)| *code)
}

/// Prefix of the one stderr line of an explicit program abort (`mori`).
/// The `ArithmeticaFault` variants whose contract sentence is exactly `text`,
/// first variant first. KEEP IN SYNC with the authority `Trap` texts: a raise
/// site hands the runtime the shared sentence (`integer overflow`, `integer
/// division failed`, ...), and the sentence is that fault.
pub fn arithmetic_fault_variant(text: &str) -> Option<&'static str> {
    const SENTENCES: &[(&str, &[&str])] = &[
        ("integer division failed", &["DivideByZero"]),
        ("integer overflow", &["Overflow", "ShiftCountTooLarge"]),
        ("modular division failed", &["ModulusDivideByZero"]),
        ("negative shift count", &["NegativeShiftCount"]),
        (
            "integer power failed: negative exponent",
            &["NegativeExponent"],
        ),
    ];
    SENTENCES
        .iter()
        .find(|(sentence, _)| *sentence == text)
        .and_then(|(_, variants)| variants.first().copied())
}

pub const ABORT_LINE_PREFIX: &str = "abort: ";

/// Exit class of a value that could not be converted (`EX_DATAERR`).
pub const EXIT_CONVERSION: i32 = 65;

/// Exit class of a program that broke its own contract, and of every failure
/// that fits no other row (`EX_SOFTWARE`).
pub const EXIT_PROGRAM_LOGIC: i32 = 70;

/// The message used when a non-null assertion unwraps `nihil`.
pub const UNWRAP_OF_NIHIL: &str = "unwrap of none";

/// The fallback message of an assertion with no custom payload.
pub const ASSERTION_FAILED: &str = "assertion failed";

/// A byte list whose length does not fill the tensor it is converted to.
pub const BYTES_TENSOR_LENGTH_MISMATCH: &str = "list<b8> tensor length mismatch";

/// Exit class of each registered `IoFault` code (`ERRnnn`): the `sysexits`
/// class of the variant the code names.
const FAULT_CODE_CLASSES: &[(&str, i32)] = &[
    ("ERR001", 66), // NotFound: EX_NOINPUT
    ("ERR002", 77), // Permission: EX_NOPERM
    ("ERR003", 74), // NotADirectory: EX_IOERR
    ("ERR004", 74), // IsADirectory: EX_IOERR
    ("ERR005", 70), // InvalidArgument: EX_SOFTWARE
    ("ERR006", 73), // AlreadyExists: EX_CANTCREAT
    ("ERR007", 75), // TimedOut: EX_TEMPFAIL
    ("ERR008", 69), // ConnectionRefused: EX_UNAVAILABLE
    ("ERR009", 74), // ConnectionReset: EX_IOERR
    ("ERR010", 73), // AddrInUse: EX_CANTCREAT
    ("ERR011", 74), // Io: EX_IOERR
    ("ERR012", 74), // Closed: EX_IOERR
    ("ERR013", 70), // Unset: EX_SOFTWARE
    ("ERR014", 69), // Unavailable: EX_UNAVAILABLE
    ("ERR015", 75), // Cancelled: EX_TEMPFAIL
];

/// Exit class of an explicit program abort from its reason text: an abort
/// whose reason opens with a registered fault code (`ERR001 ...`, an unhandled
/// compiler-managed fault) takes that fault's class; any other reason is the
/// program's own abort and takes [`EXIT_PROGRAM_LOGIC`].
#[must_use]
pub fn abort_exit_class(reason: &str) -> i32 {
    reason
        .split_once(char::is_whitespace)
        .and_then(|(code, _)| {
            FAULT_CODE_CLASSES
                .iter()
                .find(|(registered, _)| *registered == code)
        })
        .map_or(EXIT_PROGRAM_LOGIC, |(_, class)| *class)
}
