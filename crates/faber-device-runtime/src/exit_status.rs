//! POSIX `sysexits.h`-compatible exit-status constants and diagnostic class tags
//! shared with `faber` and the included external-emitter protocol module.

/// A failure with no known class.
pub const FAILURE: i32 = 1;

/// Bad command-line arguments (`EX_USAGE`).
pub const USAGE: i32 = 64;

/// Source/compile error or target/KIR/device capability refusal (`EX_DATAERR`).
pub const DATA_ERROR: i32 = 65;

/// An input file or path is missing or unreadable, or stdin cannot be read (`EX_NOINPUT`).
pub const NO_INPUT: i32 = 66;

/// A feature, runner/engine, target, or device runtime unavailable in this build or environment (`EX_UNAVAILABLE`).
pub const UNAVAILABLE: i32 = 69;

/// An internal serialization, render, or compiler consistency failure, or a program runtime trap (`EX_SOFTWARE`).
pub const SOFTWARE: i32 = 70;

/// An output file or directory cannot be written (`EX_CANTCREAT`).
pub const CANT_CREATE: i32 = 73;

/// A bad `faber.toml` manifest key, invalid frontmatter locale, or locale pack that fails to load (`EX_CONFIG`).
pub const CONFIG: i32 = 78;

/// Diagnostic argument name carrying one of this module's `CLASS_*` string values.
pub const CLASS_ARG: &str = "exit_class";

/// [`CLASS_ARG`] value for a source, compile, or target/KIR/device capability refusal.
pub const CLASS_DATA_ERROR: &str = "data_error";

/// [`CLASS_ARG`] value for a feature or target this binary was not built with.
pub const CLASS_UNAVAILABLE: &str = "unavailable";

/// Fault/refusal code identifying the retired interpreted CPU lane path.
pub const LANE_INTERPRETER_CODE: &str = "ENGINE002";
