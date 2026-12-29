use super::*;
use std::process::Command;

#[test]
fn resident_isa_reuses_valid_image_and_rejects_invalid_input() {
    let temp = tempfile::tempdir().expect("fixture directory");
    let source = temp.path().join("entry.s");
    let object = temp.path().join("entry.o");
    std::fs::write(
        &source,
        ".text\n.globl ___faber_program_entry_v1\n___faber_program_entry_v1:\n mov w0, #42\n ret\n",
    )
    .expect("fixture source");
    let status = Command::new("clang")
        .args(["-c", "-o"])
        .arg(&object)
        .arg(&source)
        .status()
        .expect("clang");
    assert!(status.success());
    let bytes = std::fs::read(object).expect("object");
    ENABLED.with(|enabled| enabled.set(true));
    let before = LOADS.with(std::cell::Cell::get);
    let first = prepare(&bytes).expect("first image");
    let second = prepare(&bytes).expect("cached image");
    assert_eq!(LOADS.with(std::cell::Cell::get), before + 1);
    assert_eq!(first as usize, second as usize);
    // SAFETY: this fixture returns a constant without accessing its argument.
    assert_eq!(unsafe { second(std::ptr::null()) }, 42);
    assert!(prepare(b"invalid object").is_none());
    CACHE.with(|cache| assert!(cache.borrow().is_none()));
    ENABLED.with(|enabled| enabled.set(false));
}
