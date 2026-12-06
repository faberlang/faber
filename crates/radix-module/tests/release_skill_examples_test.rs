//! Check release skill examples through the common semantic checking service.

use std::path::Path;

#[test]
fn release_skill_examples_check() {
    let release = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../skills/release");
    let root = std::env::temp_dir().join(format!("skill-semantic-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("temporary directory");
    let mut count = 0;
    for entry in std::fs::read_dir(release).expect("release skills") {
        let path = entry.expect("entry").path().join("SKILL.md");
        if !path.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("skill");
        for segment in text.split("```fab\n").skip(1) {
            let source = segment.split_once("\n```").expect("closing fence").0;
            let source = format!("{source}\n");
            let file = root.join(format!("example-{count}.fab"));
            std::fs::write(&file, &source).expect("example");
            let result = radix_module::services::check_diagnostics_for_source(
                file.to_str().expect("UTF-8 path"),
                &source,
                false,
            );
            assert!(result.success, "{}: {:?}", path.display(), result.diagnostics);
            count += 1;
        }
    }
    std::fs::remove_dir_all(root).expect("cleanup");
    assert!(count >= 8, "expected release examples");
}
