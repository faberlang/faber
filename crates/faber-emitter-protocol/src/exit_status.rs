//! POSIX `sysexits.h`-style exit-status constants used by the emitter plugin protocol.

/// Bad command-line arguments (`EX_USAGE`).
pub const USAGE: i32 = 64;

/// Source/compile error or target/KIR/device capability refusal (`EX_DATAERR`).
pub const DATA_ERROR: i32 = 65;

/// An input file or path is missing or unreadable (`EX_NOINPUT`).
pub const NO_INPUT: i32 = 66;

/// A feature, runner/engine, target, or plugin unavailable in this build or environment (`EX_UNAVAILABLE`).
pub const UNAVAILABLE: i32 = 69;

/// An internal serialization, render, or compiler consistency failure (`EX_SOFTWARE`).
pub const SOFTWARE: i32 = 70;

/// An output file or directory cannot be written (`EX_CANTCREAT`).
pub const CANT_CREATE: i32 = 73;

/// A bad configuration or manifest (`EX_CONFIG`).
pub const CONFIG: i32 = 78;
