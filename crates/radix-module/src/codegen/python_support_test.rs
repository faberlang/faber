#[cfg(not(feature = "hir-python"))]
#[test]
fn python_helpers_are_unavailable_without_emitter() {
    assert!(super::helpers().is_none());
}

#[cfg(feature = "hir-python")]
#[test]
fn python_helpers_use_emitter_assembly_rules() {
    let helpers = super::helpers().expect("Python emitter enabled");
    assert_eq!((helpers.module_spelling)(&["io".into()]), "_faber_io");
    assert_eq!(helpers.shared_error_file, "_faber_error.py");
    assert!((helpers.shared_error_source)().contains("class FaberError"));
    let mut entry = (helpers.shared_error_source)();
    let mut siblings = vec![(helpers.shared_error_source)()];
    assert!((helpers.share_local_errors)(&mut entry, &mut siblings));
    assert!(entry.contains("from _faber_error import FaberError"));
    assert!(siblings[0].contains("from _faber_error import FaberError"));
}
