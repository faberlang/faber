use super::*;
use crate::driver::Config;
use crate::locale::LocalePack;
use radix_diagnostics::{
    Edition, MIGRATION_NORMALIZE_KERNEL_HEADS, MIGRATION_RADIX_TO_FABER, MIGRATION_RETIRED_GLYPHS,
    MigrationId, Span, TextEdit,
};

fn en_session(edition: Edition) -> Session {
    let pack = LocalePack::from_toml_str(include_str!("../../../../locale/en/pack.toml"))
        .expect("en pack parses");
    Session::new(Config::new().with_locale_pack(pack).with_edition(edition))
}

fn la_session(edition: Edition) -> Session {
    let pack = LocalePack::from_toml_str(include_str!("../../../../locale/la/pack.toml"))
        .expect("la pack parses");
    Session::new(Config::new().with_locale_pack(pack).with_edition(edition))
}

#[test]
fn splice_text_edits_refuses_overlapping_and_conflicting_edits_and_deduplicates_identical() {
    let src = "let signed x ← a ≠ b\n";
    let neq_start = src.find('≠').expect("neq glyph") as u32;
    let neq_end = neq_start + '≠'.len_utf8() as u32;
    let dup = TextEdit {
        span: Span::new(neq_start, neq_end),
        replacement: "≢".to_owned(),
    };
    let (spliced, count) = splice_text_edits(src, &[dup.clone(), dup]).expect("duplicate ok");
    assert_eq!(count, 1);
    assert_eq!(spliced, "let signed x ← a ≢ b\n");

    let overlap_a = TextEdit {
        span: Span::new(0, 7),
        replacement: "var int".to_owned(),
    };
    let overlap_b = TextEdit {
        span: Span::new(4, 9),
        replacement: "signed y".to_owned(),
    };
    let err = splice_text_edits(src, &[overlap_a, overlap_b]).expect_err("overlap must refuse");
    assert!(err.contains("overlapping"), "unexpected error: {err}");

    let conflict_a = TextEdit {
        span: Span::new(4, 7),
        replacement: "num".to_owned(),
    };
    let conflict_b = TextEdit {
        span: Span::new(4, 7),
        replacement: "int".to_owned(),
    };
    assert!(splice_text_edits(src, &[conflict_a, conflict_b]).is_err());
}

#[test]
fn migrate_multi_section_file_preserves_shebang_frontmatter_and_stream_fixtures_and_is_idempotent()
{
    let source = "#!/usr/bin/env fsh\n\
+++ toml\n\
locale = \"en\"\n\
\n\
+++ faber\n\
# leading comment stays byte-identical\n\
@ radix lane \"mir\"\n\
@ public\n\
fn differs(signed a, signed b) → bool {\n\
    return a ≠ b\n\
}\n\
\n\
+++ faber test\n\
test \"differs\" {\n\
    assert differs(1, 2)\n\
    assert 1 ≠ 2\n\
}\n\
\n\
+++ text stdout\n\
untouched fixture line\n";
    let session = en_session(Edition::Balbus);
    let first = migrate_source(
        &session,
        "multi.fab",
        source,
        MigrateOptions {
            selection: MigrationSelection::AllTextEdits,
            ..MigrateOptions::default()
        },
    )
    .expect("multi-section migration succeeds");

    assert_eq!(first.edits_applied, 3);
    assert!(
        first
            .source
            .starts_with("#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n")
    );
    assert!(
        first
            .source
            .contains("# leading comment stays byte-identical\n@ faber lane \"mir\"\n")
    );
    assert!(first.source.contains("return a ≢ b\n"));
    assert!(first.source.contains("assert 1 ≢ 2\n"));
    assert!(
        first
            .source
            .ends_with("+++ text stdout\nuntouched fixture line\n")
    );

    // Fixed-point idempotency: running a second time produces zero edits and identical bytes.
    let second = migrate_source(
        &session,
        "multi.fab",
        &first.source,
        MigrateOptions::default(),
    )
    .expect("second pass succeeds");
    assert_eq!(second.edits_applied, 0);
    assert_eq!(second.source, first.source);
}

#[test]
fn single_id_migration_scopes_edits_to_selected_pass() {
    let source =
        "@ radix lane \"mir\"\nfn differs(signed a, signed b) → bool {\n    return a ≠ b\n}\n";
    let session = en_session(Edition::Balbus);

    let radix_only = migrate_source(
        &session,
        "scoped.fab",
        source,
        MigrateOptions {
            selection: MigrationSelection::Single(MIGRATION_RADIX_TO_FABER),
            ..MigrateOptions::default()
        },
    );
    assert!(radix_only.is_err());

    let glyph_only = migrate_source(
        &session,
        "scoped.fab",
        source,
        MigrateOptions {
            selection: MigrationSelection::Single(MIGRATION_RETIRED_GLYPHS),
            ..MigrateOptions::default()
        },
    )
    .expect("retired-glyphs migration succeeds while leaving @ radix intact in balbus");
    assert_eq!(glyph_only.edits_applied, 1);
    assert!(glyph_only.source.contains("@ radix lane \"mir\""));
    assert!(glyph_only.source.contains("return a ≢ b"));
}

#[test]
fn to_edition_hyginus_migrates_radix_and_refuses_unmigratable_1x_forms_in_program_and_test() {
    let migratable = "@ radix lane \"mir\"\n@ publica\nfunctio add(signatus a, signatus b) → signatus {\n    redde a + b\n}\n\n+++ faber test\nproba \"add\" {\n    adfirma add(1, 2) ≡ 3\n}\n";
    let session = la_session(Edition::Balbus);
    let result = migrate_source(
        &session,
        "ok.fab",
        migratable,
        MigrateOptions {
            selection: MigrationSelection::ToEdition(Edition::Hyginus),
            ..MigrateOptions::default()
        },
    )
    .expect("migrates cleanly to hyginus across program and test sections");
    assert_eq!(result.edits_applied, 1);
    assert!(result.source.contains("@ faber lane \"mir\""));

    // Output statement `scribe "salve"` is hard-removed in `hyginus`.
    let unmigratable_body = "incipit {\n    scribe \"salve\"\n}\n";
    let err = migrate_source(
        &session,
        "sunset.fab",
        unmigratable_body,
        MigrateOptions {
            selection: MigrationSelection::ToEdition(Edition::Hyginus),
            ..MigrateOptions::default()
        },
    )
    .expect_err("unmigratable 1.x output statement must be refused under --to-edition hyginus");
    assert!(err.contains("hyginus"), "unexpected error: {err}");

    // Semantic-lowering sunset error inside `+++ faber test` (legacy import tail) must also
    // be refused by `--to-edition hyginus`.
    let unmigratable_test = concat!(
        "+++ faber\n",
        "@ publica\n",
        "functio add(signatus a, signatus b) → signatus {\n",
        "    redde a + b\n",
        "}\n",
        "\n",
        "+++ faber test\n",
        "importa ex \"norma:text\" chorda\n",
        "proba \"add\" {\n",
        "    adfirma add(1, 2) ≡ 3\n",
        "}\n",
    );
    let test_err = migrate_source(
        &session,
        "sunset_test.fab",
        unmigratable_test,
        MigrateOptions {
            selection: MigrationSelection::ToEdition(Edition::Hyginus),
            ..MigrateOptions::default()
        },
    )
    .expect_err(
        "semantic sunset error in +++ faber test must be refused under --to-edition hyginus",
    );
    assert!(test_err.contains("hyginus"), "unexpected error: {test_err}");
}

#[test]
fn unknown_migration_id_is_rejected() {
    let session = en_session(Edition::Balbus);
    let err = migrate_source(
        &session,
        "x.fab",
        "fn f() → signed { return 1 }\n",
        MigrateOptions {
            selection: MigrationSelection::Single(MigrationId("does-not-exist")),
            ..MigrateOptions::default()
        },
    )
    .expect_err("unknown id must fail");
    assert!(err.contains("unknown migration"));
}

#[cfg(feature = "hir-faber")]
#[test]
fn tier2_normalize_kernel_heads_rewrites_program_and_test_sections_and_is_idempotent() {
    let source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "@ kernel\n",
        "@ public\n",
        "fn scale(tensor<f32, 4> x) → tensor<f32, 4> {\n",
        "    return x\n",
        "}\n",
        "\n",
        "+++ faber test\n",
        "# Keep authored mentions of ./__faber_migrate_self intact\n",
        "@ kernel\n",
        "fn helper(tensor<f32, 4> y) → tensor<f32, 4> {\n",
        "    return y\n",
        "}\n",
        "\n",
        "test \"ok\" {\n",
        "    let string marker ← \"./__faber_migrate_self\"\n",
        "    assert marker ≡ \"./__faber_migrate_self\"\n",
        "}\n",
        "\n",
        "+++ text stdout\n",
        "ok\n",
    );
    let session = en_session(Edition::Balbus);
    let first = migrate_source(
        &session,
        "kernel.fab",
        source,
        MigrateOptions {
            selection: MigrationSelection::Single(MIGRATION_NORMALIZE_KERNEL_HEADS),
            ..MigrateOptions::default()
        },
    )
    .expect("tier 2 kernel head normalization succeeds across program and test sections");

    assert_eq!(first.edits_applied, 1);
    assert_eq!(
        first.applied_migrations,
        vec![MIGRATION_NORMALIZE_KERNEL_HEADS]
    );
    assert!(
        first
            .source
            .starts_with("+++ toml\nlocale = \"en\"\n\n+++ faber\n")
    );
    assert!(first.source.contains("kernel scale("));
    assert!(first.source.contains("kernel helper("));
    assert!(!first.source.contains("@ kernel"));
    assert!(
        first
            .source
            .contains("# Keep authored mentions of ./__faber_migrate_self intact")
    );
    assert!(
        first
            .source
            .contains("let string marker ← \"./__faber_migrate_self\"")
    );
    assert!(!first.source.contains("__faber_migrate_self_1"));
    assert!(first.source.ends_with("+++ text stdout\nok\n"));

    // Idempotent second run: no further edits.
    let second = migrate_source(
        &session,
        "kernel.fab",
        &first.source,
        MigrateOptions {
            selection: MigrationSelection::Single(MIGRATION_NORMALIZE_KERNEL_HEADS),
            ..MigrateOptions::default()
        },
    )
    .expect("second pass is a no-op");
    assert_eq!(second.edits_applied, 0);
    assert_eq!(second.source, first.source);
}

#[test]
fn norma_to_faber_is_opt_in_and_preserves_non_imports() {
    let session = en_session(Edition::Hyginus);
    let source = "import from \"norma:console\"\nimport from \"norma:http/client\" client\n# norma:comment\nlet string s ← \"norma:string\"\nlet string b ← «norma:block»\n";
    let options = MigrateOptions {
        selection: MigrationSelection::Single(radix_diagnostics::MIGRATION_NORMA_TO_FABER),
        ..MigrateOptions::default()
    };
    let result = migrate_source(&session, "test.fab", source, options).unwrap();
    assert_eq!(
        result.source,
        source
            .replacen("norma:console", "faber:console", 1)
            .replacen("norma:http/client", "faber:http/client", 1)
    );
    assert_eq!(result.edits_applied, 2);
    assert_eq!(
        migrate_source(&session, "test.fab", &result.source, options)
            .unwrap()
            .edits_applied,
        0
    );
    assert!(
        !migrations_for_edition(Edition::Hyginus)
            .iter()
            .any(|e| e.id == radix_diagnostics::MIGRATION_NORMA_TO_FABER)
    );
    assert_eq!(
        migrate_source(&session, "test.fab", source, MigrateOptions::default())
            .unwrap()
            .source,
        source
    );
    let latin = "importa ex \"norma:console\"\n";
    let result = migrate_source(&la_session(Edition::Hyginus), "test.fab", latin, options).unwrap();
    assert_eq!(result.source, "importa ex \"faber:console\"\n");
}
