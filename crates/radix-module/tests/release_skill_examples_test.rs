//! Check release skill examples through the common semantic checking service.

use std::path::{Path, PathBuf};

fn markdown_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("release directory") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            markdown_files(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "md") {
            files.push(path);
        }
    }
}

// Track all fences, including non-Faber ones, so their contents cannot be
// mistaken for examples. Match the Markdown fence forms accepted by the CLI test.
fn examples(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut open: Option<(char, usize, bool, String)> = None;
    for line in text.lines() {
        let trimmed = line.trim_start_matches(' ');
        let indent = line.len() - trimmed.len();
        let marker = trimmed.chars().next().filter(|c| *c == '`' || *c == '~');
        let fence = marker.map(|c| (c, trimmed.chars().take_while(|ch| *ch == c).count()));
        if let Some((ch, len, fab, source)) = &mut open {
            if indent <= 3
                && fence.is_some_and(|(c, n)| c == *ch && n >= *len)
                && trimmed[*len..].trim_matches(*ch).trim().is_empty()
            {
                if *fab {
                    blocks.push(std::mem::take(source));
                }
                open = None;
            } else if *fab {
                source.push_str(line);
                source.push('\n');
            }
        } else if indent <= 3 {
            if let Some((ch, len)) = fence.filter(|(_, n)| *n >= 3) {
                let info = trimmed[len..].trim();
                let fab = info
                    .split_whitespace()
                    .next()
                    .is_some_and(|s| s.starts_with("fab"));
                if fab {
                    assert_eq!(info, "fab", "release examples must be complete, passing fab blocks");
                }
                open = Some((ch, len, fab, String::new()));
            }
        }
    }
    assert!(open.is_none(), "unclosed Markdown fence");
    blocks
}

#[test]
fn release_skill_fence_extraction() {
    let text = "```text\n```fab\nignored\n```\n~~~fab\nmain {}\n~~~~\n  ````fab\nmain { print 1 }\n  ````\n";
    assert_eq!(examples(text), ["main {}\n", "main { print 1 }\n"]);
}

#[test]
#[should_panic(expected = "release examples must be complete")]
fn release_skill_fence_rejects_fragments() {
    examples("```fab fragment\nmain {}\n```\n");
}

#[test]
fn release_skill_examples_check() {
    let release = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../skills/release");
    let root = std::env::temp_dir().join(format!("skill-semantic-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("temporary directory");
    let mut files = Vec::new();
    markdown_files(&release, &mut files);
    let mut count = 0;
    for path in files {
        let text = std::fs::read_to_string(&path).expect("skill");
        for source in examples(&text) {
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
