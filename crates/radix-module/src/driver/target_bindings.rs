//! Caller-supplied route maps for target-bound emission.

use std::collections::BTreeMap;

/// Route-to-spelling maps handed to the compiler for one target.
///
/// `functions` keys a bound function call by `<import specifier>.<name>`
/// (for example `provider:module.name`); `types` keys a bound type by the same
/// route shape. `annotations` maps imported contract routes to target-specific
/// attributes. Default construction leaves all maps empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TargetBindings {
    /// Function route to target callee spelling; copied verbatim for matched provider calls.
    pub functions: BTreeMap<String, String>,
    /// Exported nominal-type route to target spelling; unresolved routes are ignored.
    pub types: BTreeMap<String, String>,
    /// Imported annotation-contract route to target attribute spelling.
    pub annotations: BTreeMap<String, String>,
}

impl TargetBindings {
    /// True only when all three route maps are empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty() && self.types.is_empty() && self.annotations.is_empty()
    }
}
