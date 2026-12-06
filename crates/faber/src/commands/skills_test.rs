use super::*;

#[test]
fn embedded_skills_install_complete_and_refuse_existing() {
    let root = std::env::temp_dir().join(format!("faber-skills-test-{}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).expect("cleanup stale test directory");
    }
    install("all", &root).expect("install skills");
    for (name, dir) in skills() {
        for (path, bytes, _) in files_for(dir) {
            assert_eq!(
                std::fs::read(root.join(name).join(path)).expect("installed file"),
                bytes
            );
        }
    }
    assert!(root.join("canonical-faber/SKILL.md").is_file());
    assert!(!root.join("faber/canonical-faber").exists());
    assert!(!root.join("faberlang").exists());
    assert!(!root.join("parallel").exists());
    assert!(skill_dir("faberlang").is_err());
    assert!(skill_dir("parallel").is_err());
    assert!(
        EMBEDDED_SKILLS
            .iter()
            .all(|(path, _, _)| !path.starts_with("faberlang/") && !path.starts_with("parallel/"))
    );
    assert!(install("all", &root).is_err());
    assert!(install("missing", &root).is_err());
    std::fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn skill_cli_parses_singular_and_plural() {
    use clap::Parser;
    for spelling in ["skill", "skills"] {
        for args in [
            vec!["list"],
            vec!["read", "faber"],
            vec!["install", "all", "--dest", ".agents/skills"],
        ] {
            let command = std::iter::once("faber")
                .chain(std::iter::once(spelling))
                .chain(args)
                .collect::<Vec<_>>();
            assert!(matches!(
                crate::cli::Cli::try_parse_from(command)
                    .expect("parse")
                    .command,
                Some(crate::cli::Command::Skill(_))
            ));
        }
    }
}

#[test]
fn skill_cli_outputs_embedded_content_and_errors() {
    use std::process::Command;
    let binary = crate::commands::format_test::faber_binary();
    let list = Command::new(&binary)
        .args(["skills", "list"])
        .output()
        .expect("list");
    assert!(list.status.success());
    let names = String::from_utf8(list.stdout).expect("utf8");
    assert_eq!(
        names.lines().collect::<Vec<_>>(),
        ["canonical-faber", "faber"]
    );
    let read = Command::new(&binary)
        .args(["skill", "read", "faber"])
        .output()
        .expect("read");
    assert!(read.status.success());
    let expected = files_for(skill_dir("faber").expect("skill"))
        .find(|(path, _, _)| *path == "SKILL.md")
        .expect("resource")
        .1;
    assert_eq!(read.stdout, expected);
    let missing = Command::new(&binary)
        .args(["skill", "read", "missing"])
        .output()
        .expect("missing");
    assert!(!missing.status.success());
}

#[test]
fn canonical_install_includes_only_user_dependencies() {
    let root = std::env::temp_dir().join(format!("faber-canonical-test-{}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).expect("cleanup stale test directory");
    }
    install("canonical-faber", &root).expect("install canonical");
    assert!(root.join("faber/SKILL.md").is_file());
    assert!(root.join("canonical-faber/SKILL.md").is_file());
    assert!(!root.join("faberlang").exists());
    assert!(!root.join("parallel").exists());
    std::fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn canonical_install_refuses_dependency_conflict_before_writing() {
    let root =
        std::env::temp_dir().join(format!("faber-canonical-conflict-{}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).expect("cleanup stale test directory");
    }
    std::fs::create_dir_all(root.join("faber")).expect("existing dependency");
    assert!(install("canonical-faber", &root).is_err());
    assert!(!root.join("canonical-faber").exists());
    std::fs::remove_dir_all(root).expect("cleanup");
}
