//! The Rust spelling of a `faber` runtime-crate item, derived by the one rule in
//! `runtime_api`; no emitter types a helper name.

use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::{self, RuntimeItem};
use radix_codegen_shared::unsupported::Target;

/// The spelling of `item` (`faber::Gen`, `faber::r#gen::block_on`), or a
/// [`CodegenError`] for a row with no Rust spelling (a table defect, never a
/// user program).
pub(crate) fn runtime_item(item: &RuntimeItem) -> Result<String, CodegenError> {
    runtime_api::spell(Target::HirRust, item).map_err(|error| CodegenError {
        message: format!(
            "runtime item `{}.{}` has no Rust spelling: {error:?}",
            item.ns.as_str(),
            item.name
        ),
        args: Vec::new(),
    })
}

/// The spelling of `item` where the caller builds text and cannot return an
/// error: a row with no Rust spelling becomes a `compile_error!` in the
/// generated crate, so it stays loud.
pub(crate) fn runtime_helper(item: &RuntimeItem) -> String {
    runtime_api::spell(Target::HirRust, item).unwrap_or_else(|error| {
        format!(
            "compile_error!(\"runtime helper `{}.{}` has no Rust spelling: {error:?}\")",
            item.ns.as_str(),
            item.name
        )
    })
}
