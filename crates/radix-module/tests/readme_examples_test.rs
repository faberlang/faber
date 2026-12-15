//! Check the public README examples through the common semantic checking service.
//!
//! `scripta/check-readme-examples` runs the same blocks through `faber check` in the public
//! CI; this test keeps them checked in the development tree, where no lane runs `faber`.

use std::path::{Path, PathBuf};

// Track all fences, including non-Faber ones, so their contents cannot be
// mistaken for examples. Match the fence forms accepted by `scripta/check-readme-examples`.
fn examples(text: &str) -> Vec<(usize, String)> {
    let mut blocks = Vec::new();
    let mut open: Option<(char, usize, bool, String, usize)> = None;
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim_start_matches([' ', '\t']);
        let indent = line.len() - trimmed.len();
        let marker = trimmed.chars().next().filter(|c| *c == '`' || *c == '~');
        let fence = marker.map(|c| (c, trimmed.chars().take_while(|ch| *ch == c).count()));
        if let Some((ch, len, fab, source, start)) = &mut open {
            if indent <= 3
                && fence.is_some_and(|(c, n)| c == *ch && n >= *len)
                && trimmed[*len..].trim_matches(*ch).trim().is_empty()
            {
                if *fab {
                    blocks.push((*start, std::mem::take(source)));
                }
                open = None;
            } else if *fab {
                source.push_str(line);
                source.push('\n');
            }
        } else if indent <= 3 {
            if let Some((ch, len)) = fence.filter(|(_, n)| *n >= 3) {
                let info = trimmed[len..].trim();
                let fab = info.split_whitespace().next().is_some_and(|s| s == "fab");
                if fab {
                    assert_eq!(info, "fab", "README examples must be complete, passing fab blocks");
                }
                open = Some((ch, len, fab, String::new(), index + 1));
            }
        }
    }
    assert!(open.is_none(), "unclosed Markdown fence");
    blocks
}

#[test]
fn readme_fence_extraction() {
    let text = "```text\n```fab\nignored\n```\n~~~fab\nmain {}\n~~~~\n  ````fab\nmain { print 1 }\n  ````\n";
    assert_eq!(
        examples(text),
        [(5, "main {}\n".to_owned()), (8, "main { print 1 }\n".to_owned())]
    );
}

#[test]
#[should_panic(expected = "README examples must be complete")]
fn readme_fence_rejects_fragments() {
    examples("```fab fragment\nmain {}\n```\n");
}

#[test]
fn readme_examples_check() {
    let readme = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packaging/public/README.md");
    let text = std::fs::read_to_string(&readme).expect("public README");
    let root = std::env::temp_dir().join(format!("readme-semantic-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("temporary directory");
    let blocks = examples(&text);
    let mut failures = Vec::new();
    for (line, source) in &blocks {
        let file: PathBuf = root.join(format!("block-{line}.fab"));
        std::fs::write(&file, source).expect("example");
        let result =
            radix_module::services::check_diagnostics_for_source(file.to_str().expect("UTF-8 path"), source, false);
        if !result.success {
            failures.push(format!(
                "{}:{line}:\n{}",
                readme.display(),
                result
                    .diagnostics
                    .iter()
                    .map(|diagnostic| radix_module::diagnostics::render_plain(diagnostic))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
    }
    std::fs::remove_dir_all(&root).expect("cleanup");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(blocks.len() >= 7, "expected the README tour examples");
}
