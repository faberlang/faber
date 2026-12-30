//! In-process wrapper for the generated `native/agent` library (spike).
#![allow(
    unused_variables,
    unused_mut,
    unused_imports,
    unused_assignments,
    unused_parens,
    unused_path_statements,
    dropping_copy_types,
    dead_code,
    clippy::all,
    clippy::pedantic
)]

include!(concat!(env!("OUT_DIR"), "/generated.rs"));

/// Whether generated agent sources were present at build time.
pub const fn is_available() -> bool {
    cfg!(faber_generated_agent)
}
