//! Compiler framing oracle for the fixtures exercised by Norma's document caller.
use super::split_frontmatter;

#[test]
fn document_fixture_ranges() {
    let hash = "a".repeat(64);
    let source = format!("+++ sexp hir\r\n(hir λ)\r\n\r\n+++ sexp mir sha256:{hash}\r\n(mir)");
    let split = split_frontmatter(&source).unwrap();
    assert_eq!(split.ir_sections().len(), 2);
    assert_eq!(
        (split.ir_sections()[0].byte_offset, split.ir_sections()[0].content),
        (14, "(hir λ)\r\n")
    );
    assert_eq!(split.ir_sections()[1].byte_offset as usize, source.len() - 5);
    assert_eq!(split.ir_sections()[1].content, "(mir)");
    assert_eq!(split.ir_sections()[1].digest, Some(hash.as_str()));
    for tier in ["kir", "air", "lir"] {
        let input = format!("+++ sexp {tier}\n({})", &tier[..1]);
        let split = split_frontmatter(&input).unwrap();
        assert_eq!(
            (split.ir_sections()[0].byte_offset, split.ir_sections()[0].content.len()),
            (13, 3)
        );
    }
    let literal = "+++ faber\nlet string x ← «nested «\n+++ sexp hir\n»»\n\n+++ sexp mir\n(m)";
    let split = split_frontmatter(literal).unwrap();
    assert_eq!(split.ir_sections().len(), 1);
    assert_eq!(split.ir_sections()[0].content, "(m)");
    let backtick = "+++ faber\nlet string x ← `a\\`\n+++ sexp hir\nend` # «\n\n+++ sexp mir\n(m)";
    let split = split_frontmatter(backtick).unwrap();
    assert_eq!(split.ir_sections().len(), 1);
    assert_eq!(split.ir_sections()[0].content, "(m)");
    let ir_mark = "+++ sexp hir\n(h)\n+++ sexp mir\n«\n+++ sexp lir\n(l)";
    let split = split_frontmatter(ir_mark).unwrap();
    assert_eq!(split.ir_sections().len(), 3);
    assert_eq!(split.ir_sections()[2].content, "(l)");
    for invalid in [
        "+++ sexp hir\n(x)\n+++ sexp mir\n(m)\n+++ sexp hir\n(x)",
        "+++ sexp hir\n   \n+++ sexp mir\n(m)",
        "+++ sexp mir sha256:BAD\n(m)",
    ] {
        assert!(split_frontmatter(invalid).is_err(), "{invalid}");
    }
}
