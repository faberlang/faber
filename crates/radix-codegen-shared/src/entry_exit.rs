//! Entry-tail classification shared by source emitters.
//!
//! Given an entry block and its matching type arena, return a borrowed tail only
//! when its type ID is exactly the arena's primitive `numerus` ID. No aliases or
//! access markers are peeled and no exit annotation is consulted. A missing tail,
//! missing type, or any other type yields `None`, without diagnostics or effects.
//! The caller emits the body and decides how to deliver a process status; this
//! module neither evaluates the expression nor terminates the compiler process.

use radix_hir::{HirBlock, HirExpression};
use radix_types::{Primitive, TypeTable};

/// Stable refusal text for a runnable unit with no entry, `error:` prefix and
/// exit status 70 matching the runner's startup contract.
///
/// Mirrors `radix_mir::names::NO_ENTRY_FUNCTION`; the HIR leaf emitters cannot
/// depend on `radix-mir`, so the spelling lives here for them to share with the
/// C emitter and the corpus harness's library-shaped probe.
pub const NO_ENTRY_FUNCTION: &str = "no entry function in MIR program";

/// Borrow the entry tail if its type is exactly primitive `numerus` in `types`.
///
/// The block and arena must come from the same analysis. `None` means no tail
/// passes this exact-ID test, not necessarily that the source omitted an exit.
#[must_use]
pub fn entry_exit_expr<'a>(entry: &'a HirBlock, types: &TypeTable) -> Option<&'a HirExpression> {
    entry
        .expr
        .as_deref()
        .filter(|expr| expr.ty == Some(types.primitive(Primitive::Numerus)))
}
