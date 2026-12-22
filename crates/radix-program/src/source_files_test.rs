use super::{
    MAX_PACKAGE_SOURCE_BYTES, MAX_PACKAGE_SOURCE_FILES, is_package_source_path,
    is_proba_source_path, package_source_files,
};
use radix_module::diagnostics::DiagnosticId;
use std::fs;
use std::path::PathBuf;

fn temp_root(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "faber-source-files-{label}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("mkdir");
    path
}

#[test]
fn package_source_files_production_skips_proba() {
    let root = temp_root("prod");
    fs::write(
        root.join("lib.fab"),
        "functio id() → signatus { redde 1 }\n",
    )
    .unwrap();
    fs::write(
        root.join("lib.proba"),
        "probandum \"lib\" { proba \"ok\" { adfirma 1 ≡ 1 } }\n",
    )
    .unwrap();

    let files = package_source_files(&root, false).expect("discover");
    assert_eq!(files.len(), 1);
    assert!(files[0].ends_with("lib.fab"));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn package_source_files_test_includes_proba() {
    let root = temp_root("test");
    fs::write(
        root.join("lib.fab"),
        "functio id() → signatus { redde 1 }\n",
    )
    .unwrap();
    fs::write(
        root.join("lib.proba"),
        "probandum \"lib\" { proba \"ok\" { adfirma 1 ≡ 1 } }\n",
    )
    .unwrap();
    fs::create_dir_all(root.join("nested")).unwrap();
    fs::write(
        root.join("nested/extra.proba"),
        "probandum \"nested\" { proba \"ok\" { adfirma 2 ≡ 2 } }\n",
    )
    .unwrap();

    let files = package_source_files(&root, true).expect("discover");
    let names: Vec<_> = files
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(names.contains(&"lib.fab".to_owned()));
    assert!(names.contains(&"lib.proba".to_owned()));
    assert!(names.contains(&"extra.proba".to_owned()));
    assert_eq!(files.len(), 3);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn package_source_files_rejects_excess_file_count() {
    let root = temp_root("file-cap");
    for index in 0..=MAX_PACKAGE_SOURCE_FILES {
        fs::write(root.join(format!("module-{index}.fab")), "").expect("write source");
    }

    let diagnostics = package_source_files(&root, false).expect_err("file cap must fail closed");
    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
            && diagnostic.issue() == Some("package_source_file_limit")
    }));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn package_source_files_rejects_excess_total_bytes() {
    let root = temp_root("byte-cap");
    let path = root.join("oversized.fab");
    let file = fs::File::create(&path).expect("create oversized source");
    file.set_len(MAX_PACKAGE_SOURCE_BYTES + 1)
        .expect("sparsely size oversized source");
    drop(file);

    let diagnostics = package_source_files(&root, false).expect_err("byte cap must fail closed");
    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
            && diagnostic.issue() == Some("package_source_byte_limit")
    }));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn is_package_source_path_respects_proba_flag() {
    let fab = PathBuf::from("x.fab");
    let proba = PathBuf::from("x.proba");
    let rs = PathBuf::from("x.rs");
    assert!(is_package_source_path(&fab, false));
    assert!(is_package_source_path(&fab, true));
    assert!(!is_package_source_path(&proba, false));
    assert!(is_package_source_path(&proba, true));
    assert!(!is_package_source_path(&rs, true));
    assert!(is_proba_source_path(&proba));
    assert!(!is_proba_source_path(&fab));
}

#[test]
fn resolve_source_edition_precedence_and_validation() {
    use radix_module::diagnostics::Edition;
    use radix_module::driver::{Config, parse_file_frontmatter};
    use std::path::Path;

    let manifest_hyginus: crate::manifest::FaberManifest =
        toml::from_str("[package]\nname = \"demo\"\nedition = \"hyginus\"\n")
            .expect("manifest parses");
    let fm_balbus = parse_file_frontmatter("edition = \"balbus\"").expect("frontmatter parses");
    let fm_bad = parse_file_frontmatter("edition = \"2026\"").expect("frontmatter parses");
    let fm_int = parse_file_frontmatter("edition = 2026").expect("frontmatter parses");
    let path = Path::new("src/main.fab");

    // 1. Default config, no manifest, no frontmatter -> Edition::DEFAULT (Balbus).
    let mut diags = Vec::new();
    assert_eq!(
        super::resolve_source_edition(path, &Config::default(), None, None, &mut diags),
        Ok(Edition::Balbus)
    );
    assert!(diags.is_empty());

    // 2. Manifest overrides default.
    assert_eq!(
        super::resolve_source_edition(
            path,
            &Config::default(),
            Some(&manifest_hyginus),
            None,
            &mut diags
        ),
        Ok(Edition::Hyginus)
    );
    assert!(diags.is_empty());

    // 3. Frontmatter overrides manifest.
    assert_eq!(
        super::resolve_source_edition(
            path,
            &Config::default(),
            Some(&manifest_hyginus),
            Some(&fm_balbus),
            &mut diags
        ),
        Ok(Edition::Balbus)
    );
    assert!(diags.is_empty());

    // 4. Explicit CLI config overrides frontmatter and manifest.
    let cli_hyginus = Config::default().with_explicit_edition(Edition::Hyginus);
    assert_eq!(
        super::resolve_source_edition(
            path,
            &cli_hyginus,
            Some(&manifest_hyginus),
            Some(&fm_balbus),
            &mut diags
        ),
        Ok(Edition::Hyginus)
    );
    assert!(diags.is_empty());

    // 5. Unknown frontmatter string emits PKG001 package_edition_unsupported.
    let mut bad_diags = Vec::new();
    assert!(
        super::resolve_source_edition(
            path,
            &Config::default(),
            Some(&manifest_hyginus),
            Some(&fm_bad),
            &mut bad_diags
        )
        .is_err()
    );
    let diag = bad_diags.first().expect("PKG001 diagnostic");
    assert_eq!(
        diag.diagnostic_id,
        Some(DiagnosticId::PackageEditionUnsupported)
    );

    // 6. Non-string frontmatter edition emits PKG001 package_edition_unsupported.
    let mut int_diags = Vec::new();
    assert!(
        super::resolve_source_edition(
            path,
            &Config::default(),
            Some(&manifest_hyginus),
            Some(&fm_int),
            &mut int_diags
        )
        .is_err()
    );
    let diag = int_diags.first().expect("PKG001 diagnostic");
    assert_eq!(
        diag.diagnostic_id,
        Some(DiagnosticId::PackageEditionUnsupported)
    );

    // 7. Invalid frontmatter edition still fails even when explicit CLI edition is set.
    let mut explicit_bad_diags = Vec::new();
    assert!(
        super::resolve_source_edition(
            path,
            &cli_hyginus,
            Some(&manifest_hyginus),
            Some(&fm_bad),
            &mut explicit_bad_diags
        )
        .is_err()
    );
    let diag = explicit_bad_diags.first().expect("PKG001 diagnostic");
    assert_eq!(
        diag.diagnostic_id,
        Some(DiagnosticId::PackageEditionUnsupported)
    );
}
