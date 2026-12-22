use super::resolve_handle_slot;

#[test]
fn raw_mode_cleanup_precedes_trap_exit() {
    let source = "func main() {\n    // @@trap_handle@@\n    rt.SermoOpen(route)\n}\n";
    let resolved = resolve_handle_slot(source);
    let trap = resolved
        .find("defer rt.TrapHandle()")
        .unwrap_or(resolved.len());
    let restore = resolved
        .find("defer rt.RestoreTTYMode()")
        .unwrap_or(resolved.len());
    assert!(resolved.contains("defer rt.TrapHandle()"));
    assert!(resolved.contains("defer rt.RestoreTTYMode()"));
    assert!(
        trap < restore,
        "defers must unwind with cleanup before TrapHandle:\n{resolved}"
    );
}

#[test]
fn programs_without_runtime_drop_both_runtime_defers() {
    let source = "func main() {\n    // @@trap_handle@@\n}\n";
    let resolved = resolve_handle_slot(source);
    assert!(!resolved.contains("RestoreTTYMode"), "{resolved}");
}
