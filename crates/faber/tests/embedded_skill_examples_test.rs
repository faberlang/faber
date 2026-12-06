//! Check the actual writing guide and its examples with the binary that embeds it.

use std::path::Path;
use std::process::Command;

#[test]
fn embedded_writing_skill_examples_check_with_same_binary() {
    let binary = env!("CARGO_BIN_EXE_faber");
    let read = Command::new(binary)
        .args(["skill", "read", "faber"])
        .output()
        .expect("read embedded guide");
    assert!(read.status.success());
    let text = std::str::from_utf8(&read.stdout).expect("utf8 guide");
    let first = text
        .split_once("```fab\n")
        .expect("example")
        .1
        .split_once("\n```")
        .expect("closing fence")
        .0;
    assert_eq!(
        first.trim_end(),
        include_str!("../../../skills/release/faber/hello.fab").trim_end()
    );
    let root = std::env::temp_dir().join(format!("faber-skill-fences-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("temporary directory");
    let release = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../skills/release");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripta/check-skill-examples");
    fn markdown_files(dir: &Path, files: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("release directory") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                markdown_files(&path, files);
            } else if path.extension().is_some_and(|ext| ext == "md") {
                files.push(path);
            }
        }
    }
    let mut files = Vec::new();
    markdown_files(&release, &mut files);
    for (index, path) in files.iter().enumerate() {
        let relative = path.strip_prefix(&release).expect("relative path");
        let mut components = relative.components();
        let skill = components
            .next()
            .expect("skill directory")
            .as_os_str()
            .to_str()
            .unwrap();
        let file = components.as_path().to_str().unwrap();
        let mut command = Command::new(binary);
        command.args(["skill", "read", skill]);
        if file != "SKILL.md" {
            command.arg(file);
        }
        let read = command.output().expect("read");
        assert!(read.status.success(), "{}", path.display());
        assert_eq!(
            read.stdout,
            std::fs::read(path).expect("source"),
            "{}",
            path.display()
        );
        let guide = root.join(format!("{index}.md"));
        std::fs::write(&guide, read.stdout).expect("write embedded guide");
        let output = Command::new("python3")
            .arg(&script)
            .arg("--faber")
            .arg(binary)
            .arg(&guide)
            .output()
            .expect("check examples");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{}: {}\n{}",
            path.display(),
            stdout,
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !stdout.contains("SKIP"),
            "{}: fragments must not bypass checking",
            path.display()
        );
        assert!(
            !stdout.contains("rejected with"),
            "{}: all examples must pass",
            path.display()
        );
    }
    std::fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn release_skill_cli_installs_only_user_guides() {
    let binary = env!("CARGO_BIN_EXE_faber");
    let list = Command::new(binary)
        .args(["skill", "list"])
        .output()
        .expect("list");
    assert!(list.status.success());
    let menu = String::from_utf8_lossy(&list.stdout);
    let names = [
        "faber",
        "canonical-faber",
        "faber-collections",
        "faber-errors",
        "faber-kernels",
        "faber-norma",
        "faber-packages",
        "faber-types",
    ];
    assert_eq!(
        menu.lines()
            .map(|line| line.split_whitespace().next().unwrap())
            .collect::<Vec<_>>(),
        names
    );
    for name in names {
        assert!(
            menu.lines()
                .any(|line| line.split_whitespace().next() == Some(name)
                    && line.split_whitespace().count() > 1),
            "missing description for {name}"
        );
    }
    let root = std::env::temp_dir().join(format!("faber-skill-cli-{}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).expect("cleanup");
    }
    for (name, dest) in [
        ("all", root.join("all")),
        ("canonical-faber", root.join("canonical")),
    ] {
        let output = Command::new(binary)
            .args(["skill", "install", name, "--dest"])
            .arg(&dest)
            .output()
            .expect("install");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(dest.join("faber/SKILL.md").is_file());
        assert!(dest.join("canonical-faber/SKILL.md").is_file());
        if name == "all" {
            for skill in names {
                assert!(dest.join(skill).join("SKILL.md").is_file(), "{skill}");
            }
        }
        assert!(!dest.join("faberlang").exists());
        assert!(!dest.join("parallel").exists());
        let canonical =
            std::fs::read_to_string(dest.join("canonical-faber/SKILL.md")).expect("canonical");
        assert!(canonical.contains("../faber/SKILL.md"));
        assert!(dest.join("canonical-faber/../faber/SKILL.md").is_file());
    }
    for name in ["faberlang", "parallel"] {
        let output = Command::new(binary)
            .args(["skill", "read", name])
            .output()
            .expect("read");
        assert!(!output.status.success());
    }
    std::fs::remove_dir_all(root).expect("cleanup");
}
