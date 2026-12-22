//! The prefix contract for Python target names: parameters and locals always
//! carry `p_`/`l_` before the original name, so their spelling can never be a
//! reserved word; non-bindings keep the old reserved escape.

use radix_codegen_shared::names::BindingKind;

use crate::names::binding_target_name;

#[test]
fn binding_target_name_prefixes_params_and_locals() {
    assert_eq!(
        binding_target_name(Some(BindingKind::Param), "float"),
        "p_float"
    );
    assert_eq!(
        binding_target_name(Some(BindingKind::Local), "class"),
        "l_class"
    );
    assert_eq!(
        binding_target_name(Some(BindingKind::Local), "print"),
        "l_print"
    );
    assert_eq!(
        binding_target_name(Some(BindingKind::Param), "a-b"),
        "p_a_b"
    );
    assert_eq!(binding_target_name(None, "class"), "class_");
}

/// The module spelling is the one identity filenames and imports share: a
/// reserved-word or hostile segment sanitizes the same way on both sides, so
/// `class.fab` can never emit `class.py` beside `import class`.
#[test]
fn python_module_spelling_sanitizes_every_segment() {
    use crate::names::python_module_spelling;

    let segments = ["sub".to_owned(), "thing".to_owned()];
    assert_eq!(python_module_spelling(&segments), "sub.thing");
    let hostile = ["class".to_owned(), "my-mod".to_owned(), "2fast".to_owned()];
    assert_eq!(python_module_spelling(&hostile), "class_.my_mod.n_2fast");
    assert_eq!(python_module_spelling(&[]), "");
}

/// A sibling module whose top-level name is a Python standard-library module
/// takes the reserved prefix, so the emitted import cannot resolve to the host
/// module instead of the staged file.
#[test]
fn python_module_spelling_escapes_standard_library_shadows() {
    use crate::names::python_module_spelling;

    assert_eq!(python_module_spelling(&["io".to_owned()]), "_faber_io");
    assert_eq!(python_module_spelling(&["json".to_owned()]), "_faber_json");
    let nested = ["sub".to_owned(), "io".to_owned()];
    assert_eq!(python_module_spelling(&nested), "sub.io");
    let nested_root = ["io".to_owned(), "sub".to_owned()];
    assert_eq!(python_module_spelling(&nested_root), "_faber_io.sub");
}

/// The escape is collision-free: a source module cannot claim a generated
/// spelling, because a first segment that already carries the reserved prefix
/// escapes again. `./io` and `./_faber_io` therefore stage as two distinct
/// modules instead of both spelling `_faber_io`.
#[test]
fn python_module_spelling_escapes_is_collision_free() {
    use crate::names::python_module_spelling;

    assert_eq!(python_module_spelling(&["io".to_owned()]), "_faber_io");
    assert_eq!(
        python_module_spelling(&["_faber_io".to_owned()]),
        "_faber__faber_io"
    );
    assert_eq!(
        python_module_spelling(&["_faber_thing".to_owned()]),
        "_faber__faber_thing"
    );
    // A name that merely starts like the prefix but does not carry it stays.
    assert_eq!(
        python_module_spelling(&["_faberish".to_owned()]),
        "_faberish"
    );
}
