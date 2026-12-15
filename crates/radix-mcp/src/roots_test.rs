use crate::roots::WorkspaceRoots;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "radix-mcp-roots-{tag}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn roots_allow_confined_files_and_reject_traversal_and_escapes() {
    let parent = fresh_temp_dir("confinement");
    let root_dir = parent.join("workspace");
    let outside_dir = parent.join("outside");
    fs::create_dir_all(root_dir.join("src")).expect("create src");
    fs::create_dir_all(&outside_dir).expect("create outside");

    let inside_file = root_dir.join("src/main.fab");
    let outside_file = outside_dir.join("secret.fab");
    fs::write(&inside_file, "main {}\n").expect("write inside");
    fs::write(&outside_file, "main {}\n").expect("write outside");

    let roots = WorkspaceRoots::new([&root_dir]).expect("build roots");

    // Relative and absolute confined paths succeed.
    let (resolved, content) = roots
        .read_utf8_file("src/main.fab")
        .expect("read confined relative file");
    assert_eq!(content, "main {}\n");
    assert_eq!(roots.display_relative(&resolved), "src/main.fab");

    // Traversal outside the root fails.
    assert!(roots.resolve_file("../outside/secret.fab").is_err());
    assert!(
        roots
            .resolve_file(outside_file.to_str().expect("utf8 path"))
            .is_err()
    );

    // Directory path (not a regular file) fails.
    assert!(roots.resolve_file("src").is_err());

    // Symlink escaping the root fails on Unix.
    #[cfg(unix)]
    {
        let escape_link = root_dir.join("src/escape.fab");
        std::os::unix::fs::symlink(&outside_file, &escape_link).expect("create symlink");
        assert!(roots.resolve_file("src/escape.fab").is_err());
    }

    let _ = fs::remove_dir_all(&parent);
}
