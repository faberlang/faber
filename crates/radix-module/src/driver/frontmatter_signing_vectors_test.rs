//! Unsigned signing controls remain ordinary source documents.

use super::split_frontmatter;

#[test]
fn unsigned_signing_controls_preserve_source() {
    for bytes in [
        include_bytes!("../../../../signing/vectors/unsigned-optional.fab.bin").as_slice(),
        include_bytes!("../../../../signing/vectors/unsigned-required.fab.bin").as_slice(),
    ] {
        let source = std::str::from_utf8(bytes).unwrap();
        let split = split_frontmatter(source).unwrap();
        assert_eq!(split.body.as_bytes(), bytes);
        assert!(split.has_program);
        assert!(split.sections.is_empty());
    }
}
