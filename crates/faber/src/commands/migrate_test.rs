use clap::Parser;
use radix::diagnostics::{Edition, MIGRATION_NORMALIZE_KERNEL_HEADS, MIGRATION_RADIX_TO_FABER};
use radix::services::MigrationSelection;

use super::{format_migration_list, migrate_document, resolve_migration_selection};

#[test]
fn cli_migrate_parses_default_list_id_to_edition_write_and_stdout() {
    let default = crate::cli::Cli::try_parse_from(["faber", "migrate", "a.fab"])
        .expect("default migrate parses");
    let Some(crate::cli::Command::Migrate(args)) = default.command else {
        panic!("expected Migrate command");
    };
    assert!(!args.list && !args.check && !args.write && !args.stdout);
    assert!(args.id.is_none() && args.to_edition.is_none());

    let list = crate::cli::Cli::try_parse_from(["faber", "migrate", "--list"])
        .expect("--list parses without paths");
    let Some(crate::cli::Command::Migrate(list_args)) = list.command else {
        panic!("expected Migrate command");
    };
    assert!(list_args.list);

    let by_id = crate::cli::Cli::try_parse_from([
        "faber",
        "migrate",
        "--id",
        "radix-to-faber",
        "--write",
        "a.fab",
    ])
    .expect("--id --write parses");
    let Some(crate::cli::Command::Migrate(id_args)) = by_id.command else {
        panic!("expected Migrate command");
    };
    assert_eq!(id_args.id.as_deref(), Some("radix-to-faber"));
    assert!(id_args.write);

    let to_ed = crate::cli::Cli::try_parse_from([
        "faber",
        "migrate",
        "--to-edition",
        "hyginus",
        "--stdout",
        "a.fab",
    ])
    .expect("--to-edition --stdout parses");
    let Some(crate::cli::Command::Migrate(ed_args)) = to_ed.command else {
        panic!("expected Migrate command");
    };
    assert_eq!(ed_args.to_edition.as_deref(), Some("hyginus"));
    assert!(ed_args.stdout);

    // Mutually exclusive flags must be rejected by clap.
    assert!(
        crate::cli::Cli::try_parse_from(["faber", "migrate", "--write", "--check", "a.fab"])
            .is_err()
    );
    assert!(
        crate::cli::Cli::try_parse_from([
            "faber",
            "migrate",
            "--id",
            "radix-to-faber",
            "--to-edition",
            "hyginus",
            "a.fab",
        ])
        .is_err()
    );
    assert!(
        crate::cli::Cli::try_parse_from(["faber", "migrate", "--list", "--write", "a.fab"])
            .is_err()
    );
}

#[test]
fn resolve_migration_selection_and_list_output_cover_all_registered_passes() {
    assert_eq!(
        resolve_migration_selection(None, None).expect("default"),
        MigrationSelection::AllTextEdits
    );
    assert_eq!(
        resolve_migration_selection(Some("radix-to-faber"), None).expect("radix-to-faber"),
        MigrationSelection::Single(MIGRATION_RADIX_TO_FABER)
    );
    assert_eq!(
        resolve_migration_selection(Some("normalize-kernel-heads"), None)
            .expect("normalize-kernel-heads"),
        MigrationSelection::Single(MIGRATION_NORMALIZE_KERNEL_HEADS)
    );
    assert_eq!(
        resolve_migration_selection(None, Some("hyginus")).expect("hyginus"),
        MigrationSelection::ToEdition(Edition::Hyginus)
    );
    assert!(resolve_migration_selection(Some("unknown-pass"), None).is_err());
    assert!(resolve_migration_selection(None, Some("2099")).is_err());

    let listed = format_migration_list();
    assert!(listed.contains("diagnostic-fixes"));
    assert!(listed.contains("radix-to-faber"));
    assert!(listed.contains("deprecated-spellings"));
    assert!(listed.contains("retired-glyphs"));
    assert!(listed.contains("normalize-kernel-heads"));
    assert!(listed.contains("text-edit"));
    assert!(listed.contains("hir-normalize"));
}

#[test]
fn migrate_document_handles_multi_section_file_and_refuses_unmigratable_hyginus_sunset() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("sample.fab");
    let source = "#!/usr/bin/env fsh\n\
+++ toml\n\
locale = \"en\"\n\
\n\
+++ faber\n\
@ radix lane \"mir\"\n\
fn neq(signed a, signed b) → bool {\n\
    return a ≠ b\n\
}\n\
\n\
+++ faber test\n\
test \"neq\" {\n\
    assert 1 ≠ 2\n\
}\n";
    std::fs::write(&file, source).expect("write sample");

    let migrated = migrate_document(
        &file,
        source,
        MigrationSelection::ToEdition(Edition::Hyginus),
    )
    .expect("migrates cleanly to hyginus");
    assert_eq!(migrated.edits_applied, 3);
    assert!(migrated.source.contains("@ faber lane \"mir\""));
    assert!(migrated.source.contains("return a ≢ b"));
    assert!(migrated.source.contains("assert 1 ≢ 2"));

    // Idempotent second run.
    let second = migrate_document(
        &file,
        &migrated.source,
        MigrationSelection::ToEdition(Edition::Hyginus),
    )
    .expect("second pass is a no-op");
    assert_eq!(second.edits_applied, 0);
    assert_eq!(second.source, migrated.source);

    // Unmigratable 1.x output statement is refused under `--to-edition hyginus`.
    let sunset = dir.path().join("sunset.fab");
    let sunset_src = "main {\n    print \"hi\"\n}\n";
    std::fs::write(&sunset, sunset_src).expect("write sunset");
    assert!(
        migrate_document(
            &sunset,
            sunset_src,
            MigrationSelection::ToEdition(Edition::Hyginus)
        )
        .is_err()
    );
}
