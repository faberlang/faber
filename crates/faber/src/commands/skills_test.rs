use super::*;

/// A single `SKILL.md` stays small enough for a small-context model to read.
const MAX_SKILL_MD_BYTES: usize = 16 * 1024;
/// One skill's whole embedded bundle stays within the same small-model budget.
const MAX_SKILL_TOTAL_BYTES: usize = 64 * 1024;

#[test]
fn embedded_skills_install_complete_and_refuse_existing() {
    let root = std::env::temp_dir().join(format!("faber-skills-test-{}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).expect("cleanup stale test directory");
    }
    install("all", &root).expect("install skills");
    for skill in skills() {
        for (path, bytes, _) in files_for(skill.dir) {
            assert_eq!(
                std::fs::read(root.join(&skill.name).join(path)).expect("installed file"),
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
            vec!["list", "--json"],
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
fn frontmatter_field_reads_quoted_and_bare_values() {
    let source = "---\nname: faber\ndescription: \"Write: check, and run.\"\n---\n# Body\n";
    assert_eq!(frontmatter_field(source, "name").as_deref(), Some("faber"));
    assert_eq!(
        frontmatter_field(source, "description").as_deref(),
        Some("Write: check, and run.")
    );
    let single = "---\nname: 'canonical-faber'\n---\n";
    assert_eq!(
        frontmatter_field(single, "name").as_deref(),
        Some("canonical-faber")
    );
    assert_eq!(frontmatter_field(single, "description"), None);
    assert_eq!(
        frontmatter_field("# no frontmatter\nname: faber\n", "name"),
        None
    );
    assert_eq!(frontmatter_field("---\nname: faber\n", "name"), None);
}

#[test]
fn frontmatter_decodes_yaml_values() {
    let source =
        "---\nname: 'it''s faber' # comment\ndescription: \"First\\nsecond\" # comment\n---\n";
    assert_eq!(
        frontmatter_field(source, "name").as_deref(),
        Some("it's faber")
    );
    assert_eq!(
        frontmatter_field(source, "description").as_deref(),
        Some("First\nsecond")
    );
    let folded = "---\nname: faber\ndescription: >-\n  First\n  second\n---\n";
    assert_eq!(
        frontmatter_field(folded, "description").as_deref(),
        Some("First second")
    );
    assert_eq!(frontmatter_field("---\nname: [broken\n---\n", "name"), None);
}

fn valid_source_metadata(source: &str) -> bool {
    let name = frontmatter_field(source, "name");
    let description = frontmatter_field(source, "description");
    name.as_deref().is_some_and(|name| !name.trim().is_empty())
        && description.as_deref().is_some_and(|description| {
            !description.is_empty()
                && description.trim() == description
                && !description.contains(['\n', '\r'])
        })
}

#[test]
fn source_metadata_rejects_missing_names_and_multiline_descriptions() {
    for source in [
        "---\ndescription: useful\n---\n",
        "---\nname: ''\ndescription: useful\n---\n",
        "---\nname: '  '\ndescription: useful\n---\n",
        "---\nname: faber\ndescription: |\n  first\n  second\n---\n",
        "---\nname: faber\ndescription: \"first\\nsecond\"\n---\n",
    ] {
        assert!(!valid_source_metadata(source), "accepted {source:?}");
    }
    assert!(valid_source_metadata(
        "---\nname: faber\ndescription: >-\n  useful\n  skill\n---\n"
    ));
}

#[test]
fn embedded_skills_sorted_with_faber_first() {
    let names: Vec<_> = skills().into_iter().map(|skill| skill.name).collect();
    assert_eq!(names.first().map(String::as_str), Some("faber"));
    let mut rest = names[1..].to_vec();
    rest.sort();
    assert_eq!(&names[1..], rest.as_slice());
    assert!(names.contains(&"canonical-faber".to_string()));
    assert!(skill_dir("faber").is_ok());
    assert!(skill_dir("canonical-faber").is_ok());
}

#[test]
fn embedded_skills_carry_valid_frontmatter_within_budget() {
    for skill in skills() {
        assert!(!skill.name.is_empty(), "{} has an empty name", skill.dir);
        assert_eq!(
            skill_dir(&skill.name).expect("listed name resolves"),
            skill.dir,
            "{} is not reachable by its listed name",
            skill.name
        );
        assert!(
            !skill.description.is_empty(),
            "{} has no description",
            skill.name
        );
        assert!(
            !skill.description.contains('\n'),
            "{} has a multi-line description",
            skill.name
        );
        assert_eq!(
            skill.description.trim(),
            skill.description,
            "{} has an untrimmed description",
            skill.name
        );
        let source = files_for(skill.dir)
            .find_map(|(path, bytes, _)| (path == "SKILL.md").then_some(bytes))
            .expect("SKILL.md");
        assert!(
            valid_source_metadata(std::str::from_utf8(source).expect("UTF-8 SKILL.md")),
            "{} has invalid source frontmatter",
            skill.dir
        );
        assert!(
            source.len() <= MAX_SKILL_MD_BYTES,
            "{} SKILL.md is {} bytes, over {MAX_SKILL_MD_BYTES}",
            skill.name,
            source.len()
        );
        assert!(
            skill.bytes <= MAX_SKILL_TOTAL_BYTES,
            "{} bundles {} bytes, over {MAX_SKILL_TOTAL_BYTES}",
            skill.name,
            skill.bytes
        );
        assert!(skill.files.contains(&"SKILL.md"), "{} files", skill.name);
    }
}

#[test]
fn skill_menu_and_hints_use_embedded_metadata() {
    let skills = skills();
    let table = render_list(&skills, false).expect("table");
    for (line, skill) in table.lines().zip(&skills) {
        assert!(line.starts_with(&skill.name));
        assert!(line.ends_with(&skill.description));
    }
    assert_eq!(table.lines().count(), skills.len());
    let json: serde_json::Value =
        serde_json::from_str(&render_list(&skills, true).expect("json")).expect("parse");
    for (entry, skill) in json.as_array().expect("array").iter().zip(&skills) {
        assert_eq!(entry["name"], skill.name);
        assert_eq!(entry["description"], skill.description);
        assert_eq!(entry["files"], serde_json::json!(skill.files));
        assert_eq!(entry["bytes"], skill.bytes);
    }
    let hint = skill_dir("missing").expect_err("missing skill");
    assert!(hint.contains("available skills:"));
    for skill in &skills {
        assert!(hint.contains(&skill.name));
    }
}

#[test]
fn skill_cli_outputs_table_json_and_metadata() {
    use std::process::Command;
    let binary = crate::commands::format_test::faber_binary();
    let skills = skills();
    let list = Command::new(&binary)
        .args(["skills", "list"])
        .output()
        .expect("list");
    assert!(list.status.success());
    let table = String::from_utf8(list.stdout).expect("utf8");
    let rows: Vec<_> = table.lines().collect();
    assert_eq!(rows.len(), skills.len());
    // The table is the registry, in registry order, with each skill's metadata.
    let width = skills
        .iter()
        .map(|skill| skill.name.len())
        .max()
        .unwrap_or(0);
    let expected: Vec<String> = skills
        .iter()
        .map(|skill| {
            if skill.description.is_empty() {
                skill.name.clone()
            } else {
                format!("{:width$}  {}", skill.name, skill.description)
            }
        })
        .collect();
    assert_eq!(
        rows,
        expected.iter().map(String::as_str).collect::<Vec<_>>()
    );
    let json = Command::new(&binary)
        .args(["skills", "list", "--json"])
        .output()
        .expect("json");
    assert!(json.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&json.stdout).expect("valid json");
    let entries = parsed.as_array().expect("array");
    assert_eq!(entries.len(), skills.len());
    for (entry, skill) in entries.iter().zip(&skills) {
        assert_eq!(entry["name"], skill.name);
        assert_eq!(entry["description"], skill.description);
        assert_eq!(entry["files"], serde_json::json!(skill.files));
        assert_eq!(entry["bytes"].as_u64().expect("bytes"), skill.bytes as u64);
        let embedded_bytes: usize = files_for(skill.dir).map(|(_, bytes, _)| bytes.len()).sum();
        assert_eq!(
            entry["bytes"].as_u64().expect("bytes"),
            embedded_bytes as u64
        );
        assert_eq!(
            entry["files"].as_array().expect("files").len(),
            files_for(skill_dir(&skill.name).expect("skill")).count()
        );
    }
}

#[test]
fn skill_read_resolves_bundled_files_and_hints_on_miss() {
    use std::process::Command;
    let binary = crate::commands::format_test::faber_binary();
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

    let hello = Command::new(&binary)
        .args(["skill", "read", "faber", "hello"])
        .output()
        .expect("stem read");
    assert!(hello.status.success());
    let expected = files_for(skill_dir("faber").expect("skill"))
        .find(|(path, _, _)| *path == "hello.fab")
        .expect("resource")
        .1;
    assert_eq!(hello.stdout, expected);

    let missing_skill = Command::new(&binary)
        .args(["skill", "read", "missing"])
        .output()
        .expect("missing");
    assert!(!missing_skill.status.success());
    let stderr = String::from_utf8(missing_skill.stderr).expect("utf8");
    assert!(stderr.contains("unknown skill: missing"), "{stderr}");
    assert!(stderr.contains("available skills:"), "{stderr}");
    assert!(stderr.contains("faber"), "{stderr}");
    assert!(stderr.contains("canonical-faber"), "{stderr}");

    let missing_file = Command::new(&binary)
        .args(["skill", "read", "faber", "nope"])
        .output()
        .expect("missing file");
    assert!(!missing_file.status.success());
    let stderr = String::from_utf8(missing_file.stderr).expect("utf8");
    assert!(
        stderr.contains("unknown file in skill faber: nope"),
        "{stderr}"
    );
    assert!(stderr.contains("available files:"), "{stderr}");
    assert!(stderr.contains("SKILL.md"), "{stderr}");
    assert!(stderr.contains("hello.fab"), "{stderr}");
}

#[test]
fn resolve_file_prefers_exact_path_then_name_then_stem() {
    let dir = skill_dir("faber").expect("skill");
    let hello = files_for(dir)
        .find(|(path, _, _)| *path == "hello.fab")
        .expect("resource")
        .1;
    assert_eq!(resolve_file(dir, "hello.fab").expect("exact"), hello);
    assert_eq!(resolve_file(dir, "hello").expect("stem"), hello);
    assert!(resolve_file(dir, "SKILL.md").is_ok());
    assert!(resolve_file(dir, "nope").is_err());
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
