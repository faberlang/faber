//! The `¶` renderers live in the `faber` crate; the module only detects use.

use super::*;
use radix_hir::HirModule;

fn empty_module() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn module_without_format_needs_no_runtime() {
    assert!(!hir_needs_format_helpers(&empty_module()));
}
