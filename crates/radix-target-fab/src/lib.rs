//! Stage-0 build wrapper for the Faber-authored `native/radix-target` crate.

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    unused_variables,
    unused_mut,
    unused_imports,
    unused_assignments,
    unused_parens,
    unused_braces,
    unused_must_use,
    unreachable_code,
    unreachable_patterns,
    path_statements,
    dropping_copy_types,
    clippy::all,
    clippy::pedantic
)]

include!(concat!(env!("OUT_DIR"), "/generated.rs"));
