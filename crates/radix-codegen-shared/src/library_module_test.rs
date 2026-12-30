use super::{
    is_stdlib_module, library_module_dash_name, library_specifier_to_relative,
    strip_stdlib_module_prefix,
};

#[test]
fn library_specifiers_dash_join_provider_and_module_path() {
    assert_eq!(
        library_module_dash_name("tela:dom").as_deref(),
        Some("tela-dom")
    );
    assert_eq!(
        library_module_dash_name("triga:graph/object").as_deref(),
        Some("triga-graph-object")
    );
    assert_eq!(
        library_specifier_to_relative("triga:graph/object").as_deref(),
        Some("./triga-graph-object.js")
    );
}

#[test]
fn non_library_specifiers_have_no_emitted_stem() {
    for spec in [
        "./local",
        "norma:math",
        ":dom",
        "tela:",
        "tela:a:b",
        "kernel:*",
    ] {
        assert_eq!(library_module_dash_name(spec), None, "{spec}");
        assert_eq!(library_specifier_to_relative(spec), None, "{spec}");
    }
}

#[test]
fn stdlib_prefix_normalizes_only_norma_and_faber() {
    assert_eq!(strip_stdlib_module_prefix("norma:console"), Some("console"));
    assert_eq!(strip_stdlib_module_prefix("faber:console"), Some("console"));
    assert_eq!(strip_stdlib_module_prefix("norma:fs/path"), Some("fs/path"));
    assert_eq!(strip_stdlib_module_prefix("faber:fs/path"), Some("fs/path"));
    assert!(is_stdlib_module("norma:console", "console"));
    assert!(is_stdlib_module("faber:console", "console"));

    // Nested and lookalike module names must not match `console`.
    for spec in [
        "norma:console/sub",
        "faber:console/sub",
        "norma:console2",
        "faber:console2",
        "norma:console:extra",
        "faber:console:extra",
        "my-norma:console",
        "other:console",
        "norma/console",
        "NORMA:console",
        "FABER:console",
        "norma:",
        "faber:",
    ] {
        assert!(!is_stdlib_module(spec, "console"), "{spec}");
    }

    for rejected in [
        "norma:",
        "faber:",
        "norma:console:extra",
        "faber:console:extra",
        "my-norma:console",
        "other:console",
        "norma/console",
        "NORMA:console",
        "FABER:console",
    ] {
        assert_eq!(strip_stdlib_module_prefix(rejected), None, "{rejected}");
    }
}
