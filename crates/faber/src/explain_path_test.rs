use crate::explain_path::{
    ExplainPathError, collect_path_explanations, render_path_json, render_path_plain,
};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "faber_explain_path_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn single_file_extracts_latex_explain_and_omits_files_without_one() {
    let temp = TempDir::new("single");
    let with_explain = temp.path.join("math.fab");
    fs::write(
        &with_explain,
        "+++ toml\nlocale = \"en\"\n\n+++ latex explain\nFor $v \\in \\mathbb{Z}$, $\\mathrm{sat}(v) = \\min(\\max(v, L), U)$.\n\n+++ faber\nmain {}\n",
    )
    .expect("write with_explain");

    let without_explain = temp.path.join("plain.fab");
    fs::write(&without_explain, "+++ faber\nmain {}\n").expect("write without_explain");

    let extracted = collect_path_explanations(&[with_explain.clone()]).expect("extract single");
    assert_eq!(extracted.len(), 1);
    assert_eq!(
        extracted[0].latex,
        "For $v \\in \\mathbb{Z}$, $\\mathrm{sat}(v) = \\min(\\max(v, L), U)$."
    );

    let plain = render_path_plain(&extracted);
    assert!(plain.contains("=== "));
    assert!(plain.contains("math.fab ==="));
    assert!(plain.contains("\\mathrm{sat}(v)"));

    let json = render_path_json(&extracted).expect("render json");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert_eq!(parsed.as_array().expect("array").len(), 1);
    assert_eq!(parsed[0]["latex"], extracted[0].latex);

    let empty = collect_path_explanations(&[without_explain]).expect("extract without explain");
    assert!(empty.is_empty());
}

#[test]
fn directory_walk_collects_sorted_files_and_skips_rejects_and_ignored_dirs() {
    let temp = TempDir::new("dir");
    let sub = temp.path.join("sub");
    let ignored = temp.path.join("target");
    fs::create_dir_all(&sub).expect("mkdir sub");
    fs::create_dir_all(&ignored).expect("mkdir target");

    fs::write(
        temp.path.join("b.fab"),
        "+++ latex explain\nSecond file.\n\n+++ faber\nmain {}\n",
    )
    .expect("write b");
    fs::write(
        sub.join("a.fab"),
        "+++ latex explain\nFirst nested file.\n\n+++ faber\nmain {}\n",
    )
    .expect("write sub/a");
    // File without explain section is skipped.
    fs::write(temp.path.join("no_explain.fab"), "main {}\n").expect("write no_explain");
    // Intentional malformed-marker fixture without `+++ latex explain` does not abort bulk walk.
    fs::write(
        temp.path.join("reject_bad_marker.fab"),
        "+++ unknown bogus\nmain {}\n",
    )
    .expect("write reject");
    // Ignored build directory is skipped even when it carries `+++ latex explain`.
    fs::write(
        ignored.join("generated.fab"),
        "+++ latex explain\nIgnored.\n\n+++ faber\nmain {}\n",
    )
    .expect("write ignored");

    let extracted = collect_path_explanations(&[temp.path.clone()]).expect("walk directory");
    assert_eq!(extracted.len(), 2);
    assert!(extracted[0].path.ends_with("/b.fab"));
    assert_eq!(extracted[0].latex, "Second file.");
    assert!(extracted[1].path.ends_with("/sub/a.fab"));
    assert_eq!(extracted[1].latex, "First nested file.");
}

#[test]
fn missing_path_and_invalid_explicit_file_return_typed_errors() {
    let temp = TempDir::new("err");
    let missing = temp.path.join("nope.fab");
    assert!(matches!(
        collect_path_explanations(&[missing]),
        Err(ExplainPathError::NotFound(_))
    ));

    let broken = temp.path.join("broken.fab");
    fs::write(&broken, "+++ latex notes\nbad\n\n+++ faber\nmain {}\n").expect("write broken");
    assert!(matches!(
        collect_path_explanations(&[broken]),
        Err(ExplainPathError::InvalidFrontmatter { .. })
    ));
}
