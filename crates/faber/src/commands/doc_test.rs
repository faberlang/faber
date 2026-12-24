use super::{
    DocFile, DocItem, document_program, render_json, render_text, unknown_norma_module_hint,
};

#[test]
fn unknown_norma_module_hint_guides_builtin_types_and_args() {
    for builtin in ["norma:string", "norma:map", "norma:list", "norma:set"] {
        let hint = unknown_norma_module_hint(std::path::Path::new(builtin))
            .unwrap_or_else(|| panic!("expected hint for {builtin}"));
        assert!(hint.contains("faber explain"), "{builtin}: {hint}");
        assert!(hint.contains("faber-collections"), "{builtin}: {hint}");
    }
    let collections = unknown_norma_module_hint(std::path::Path::new("norma:collections"))
        .expect("collections hint");
    assert!(collections.contains("faber-collections"), "{collections}");

    let args = unknown_norma_module_hint(std::path::Path::new("norma:args")).expect("args hint");
    assert!(args.contains("main args args"), "{args}");
    assert!(args.contains("norma:process"), "{args}");

    assert!(unknown_norma_module_hint(std::path::Path::new("norma:totally_unknown")).is_none());
}

/// Parse a Latin-surface body and document it (no frontmatter, no package).
fn doc_for(source: &str) -> DocFile {
    let lexed = radix::module::lexer::lex_with_locale_pack(
        source,
        &radix::module::locale::latin_locale_pack(),
    );
    assert!(lexed.success(), "lex failed: {:?}", lexed.errors);
    let parsed = radix::module::parser::parse(lexed);
    assert!(parsed.success(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.expect("program");
    document_program("probe.fab", None, &program, &parsed.interner, source)
}

fn item<'a>(file: &'a DocFile, name: &str) -> &'a DocItem {
    file.items
        .iter()
        .find(|item| item.name == name)
        .unwrap_or_else(|| panic!("no documented item `{name}` in {:?}", file.items))
}

#[test]
fn comment_block_directly_above_is_the_doc() {
    let file = doc_for(
        "# Adds one.\n# Second line.\n@ publica\nfunctio adde(signatus a) → signatus {\n    redde a + 1\n}\n",
    );
    let adde = item(&file, "adde");
    assert_eq!(adde.doc.as_deref(), Some("Adds one.\nSecond line."));
    assert_eq!(adde.summary.as_deref(), Some("Adds one."));
    assert_eq!(adde.signature, "functio adde(signatus a) → signatus");
    assert_eq!(adde.annotations, vec!["@ publica".to_owned()]);
}

#[test]
fn comment_block_followed_by_blank_line_is_a_note() {
    let file = doc_for(
        "# ==== SECTION ====\n\n@ publica\nfunctio adde(signatus a) → signatus {\n    redde a + 1\n}\n",
    );
    assert_eq!(item(&file, "adde").doc, None);
}

#[test]
fn only_the_block_nearest_the_declaration_is_the_doc() {
    let file = doc_for(
        "# A note.\n\n# The doc.\n@ publica\nfunctio adde(signatus a) → signatus {\n    redde a + 1\n}\n",
    );
    assert_eq!(item(&file, "adde").doc.as_deref(), Some("The doc."));
}

#[test]
fn private_declarations_are_never_extracted() {
    let file = doc_for(
        "# Hidden.\nfunctio occulta() → signatus {\n    redde 1\n}\n\n# Also hidden.\n@ privata\nfunctio privata_f() → signatus {\n    redde 2\n}\n\n# Package reach.\n@ interna\nfunctio intra() → signatus {\n    redde 3\n}\n",
    );
    let names: Vec<&str> = file.items.iter().map(|item| item.name.as_str()).collect();
    assert_eq!(names, vec!["intra"]);
    assert_eq!(item(&file, "intra").visibility, "interna");
}

#[test]
fn statement_comments_inside_bodies_are_never_extracted() {
    let file = doc_for(
        "# Doc.\n@ publica\nfunctio f() → signatus {\n    # TODO: inner note\n    redde 1\n}\n",
    );
    let rendered = render_text(std::slice::from_ref(&file));
    assert!(!rendered.contains("TODO"), "{rendered}");
}

#[test]
fn class_members_render_under_their_type_unless_private() {
    let file = doc_for(
        "# A point.\n@ publica\ngenus Punctum {\n    # Horizontal.\n    sit signatus x\n    @ privata\n    sit signatus secretum\n    @ interna\n    sit signatus intra\n\n    # Length from origin.\n    functio longitudo() → signatus {\n        redde ego.x\n    }\n}\n",
    );
    let punctum = item(&file, "Punctum");
    assert_eq!(punctum.kind, "genus");
    assert_eq!(punctum.doc.as_deref(), Some("A point."));
    let members: Vec<(&str, &str, &str)> = punctum
        .members
        .iter()
        .map(|member| (member.kind, member.name.as_str(), member.visibility))
        .collect();
    assert_eq!(
        members,
        vec![
            ("field", "x", "publica"),
            ("field", "intra", "interna"),
            ("method", "longitudo", "publica"),
        ]
    );
    assert_eq!(punctum.members[0].doc.as_deref(), Some("Horizontal."));
    assert_eq!(punctum.members[0].signature, "sit signatus x");
    assert_eq!(
        punctum.members[2].signature,
        "functio longitudo() → signatus"
    );
    assert_eq!(
        punctum.members[2].doc.as_deref(),
        Some("Length from origin.")
    );
}

#[test]
fn module_doc_anchors_on_regio() {
    let file = doc_for(
        "# Geometry helpers.\nregio geometria\n\n@ publica\nfunctio f() → signatus {\n    redde 1\n}\n",
    );
    let module = file.module.as_ref().expect("module");
    assert_eq!(module.name, "geometria");
    assert_eq!(module.doc.as_deref(), Some("Geometry helpers."));
}

#[test]
fn file_without_regio_has_no_module_doc() {
    let file = doc_for("# Leading block.\n\n@ publica\nfunctio f() → signatus {\n    redde 1\n}\n");
    assert!(file.module.is_none());
}

#[test]
fn summary_is_the_first_sentence() {
    let file = doc_for(
        "# Adds one. Never overflows.\n@ publica\nfunctio adde(signatus a) → signatus {\n    redde a + 1\n}\n",
    );
    assert_eq!(item(&file, "adde").summary.as_deref(), Some("Adds one."));
}

#[test]
fn json_shape_is_pinned() {
    let file = doc_for(
        "# Geo.\nregio geo\n\n# Adds one.\n@ publica\nfunctio adde(signatus a) → signatus {\n    redde a + 1\n}\n",
    );
    let json = render_json(&[file]).expect("json");
    assert_eq!(
        json,
        concat!(
            r#"{"schema_version":2,"files":[{"path":"probe.fab","locale":null,"#,
            r#""module":{"name":"geo","doc":"Geo.","deprecated":null},"#,
            r#""items":[{"kind":"function","name":"adde","visibility":"publica","#,
            r#""annotations":["@ publica"],"signature":"functio adde(signatus a) → signatus","#,
            r#""doc":"Adds one.","summary":"Adds one.","deprecated":null,"members":[]}]}]}"#,
            "\n"
        )
    );
}

#[test]
fn doc_surfaces_deprecated_module_item_and_members_in_text_and_json() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("legacy.fab");
    std::fs::write(
        &path,
        concat!(
            "+++\nlocale = \"en\"\n+++\n\n",
            "# Legacy math module.\n",
            "@ faber deprecated \"1.28\" \"use math2\"\n",
            "module legacy\n\n",
            "# Old sum.\n",
            "@ public\n",
            "@ faber deprecated { since = \"1.28\", note = \"use sum_v2\", replace = \"sum_v2\", retired = \"hyginus\" }\n",
            "fn old_sum(signed a, signed b) → signed {\n",
            "    return a + b\n",
            "}\n\n",
            "@ public\n",
            "class Point {\n",
            "    @ public\n",
            "    @ faber deprecated \"use x_coord\"\n",
            "    let signed x\n",
            "}\n\n",
            "@ public\n",
            "enum Mode {\n",
            "    @ faber deprecated\n",
            "    Fast,\n",
            "    Safe\n",
            "}\n",
        ),
    )
    .expect("write");
    let files = super::document_input(&path).expect("doc");
    assert_eq!(files.len(), 1);
    let file = &files[0];

    let module = file.module.as_ref().expect("module");
    assert_eq!(module.doc.as_deref(), Some("Legacy math module."));
    let mod_dep = module.deprecated.as_ref().expect("module deprecated");
    assert_eq!(mod_dep.since.as_deref(), Some("1.28"));
    assert_eq!(mod_dep.note.as_deref(), Some("use math2"));

    let old_sum = item(file, "old_sum");
    let fn_dep = old_sum.deprecated.as_ref().expect("fn deprecated");
    assert_eq!(fn_dep.since.as_deref(), Some("1.28"));
    assert_eq!(fn_dep.note.as_deref(), Some("use sum_v2"));
    assert_eq!(fn_dep.replace.as_deref(), Some("sum_v2"));
    assert_eq!(fn_dep.retired.as_deref(), Some("hyginus"));

    let point = item(file, "Point");
    assert_eq!(point.members.len(), 1);
    assert_eq!(
        point.members[0]
            .deprecated
            .as_ref()
            .and_then(|d| d.note.as_deref()),
        Some("use x_coord")
    );

    let mode = item(file, "Mode");
    assert_eq!(mode.members.len(), 2);
    assert!(mode.members[0].deprecated.is_some());
    assert!(mode.members[1].deprecated.is_none());

    let text = render_text(&files);
    assert!(
        text.contains("[deprecated since 1.28: use math2]"),
        "expected module deprecation in text:\n{text}"
    );
    assert!(
        text.contains(
            "[deprecated since 1.28: use sum_v2; replace with sum_v2; retired in hyginus]"
        ),
        "expected item deprecation in text:\n{text}"
    );
    assert!(
        text.contains("      [deprecated: use x_coord]"),
        "expected field deprecation in text:\n{text}"
    );
    assert!(
        text.contains("      [deprecated]\n"),
        "expected bare variant deprecation in text:\n{text}"
    );

    let json = render_json(&files).expect("json");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert_eq!(parsed["schema_version"], 2);
    assert_eq!(parsed["files"][0]["module"]["deprecated"]["since"], "1.28");
    assert_eq!(
        parsed["files"][0]["items"][0]["deprecated"]["retired"],
        "hyginus"
    );
}

#[test]
fn english_file_renders_in_its_own_locale() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("geo.fab");
    std::fs::write(
        &path,
        "+++\nlocale = \"en\"\n+++\n\n# Geometry.\nmodule geometry\n\n# Adds one.\n@ public\nfn add(signed a) → signed {\n    return a + 1\n}\n",
    )
    .expect("write");
    let files = super::document_input(&path).expect("doc");
    assert_eq!(files.len(), 1);
    let file = &files[0];
    assert_eq!(file.locale.as_deref(), Some("en"));
    assert_eq!(
        file.module.as_ref().map(|m| m.name.as_str()),
        Some("geometry")
    );
    let add = item(file, "add");
    assert_eq!(add.signature, "fn add(signed a) → signed");
    assert_eq!(add.annotations, vec!["@ public".to_owned()]);
}

#[test]
fn text_render_lists_signature_and_doc() {
    let file = doc_for(
        "# Adds one.\n@ publica\nfunctio adde(signatus a) → signatus {\n    redde a + 1\n}\n",
    );
    let text = render_text(&[file]);
    assert!(
        text.contains("@ publica\nfunctio adde(signatus a) → signatus\n    Adds one.\n"),
        "{text}"
    );
}

#[test]
fn norma_process_capture_documents_its_result_fields() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/norma/src/process.fab");
    let files = super::document_input(&path).expect("document norma:process");
    let file = files.first().expect("one documented file");
    let capture = item(file, "capture");
    let doc = capture.doc.as_deref().expect("capture carries a doc block");

    // `faber doc` must expose the returned map's field names and types, so
    // callers do not have to print a runtime value to discover them.
    for field in [
        "`status` (signed)",
        "`stdout` (string)",
        "`stderr` (string)",
    ] {
        assert!(doc.contains(field), "capture doc must name {field}: {doc}");
    }
    // Binary output does not survive the text decode; the doc says so and
    // names the workaround.
    assert!(
        doc.contains("U+FFFD"),
        "capture doc must state the text decode: {doc}"
    );
    assert!(
        doc.contains("base64"),
        "capture doc must state the binary workaround: {doc}"
    );
}

/// Select the virtual home explicitly so tests do not probe the process-wide home.
fn embedded_home_config() -> radix::module::driver::Config {
    faber_cli::library::install_stdlib_bundle();
    let home = std::path::Path::new(radix::module::driver::EMBEDDED_NORMA_ROOT)
        .ancestors()
        .nth(2)
        .expect("provider parent");
    radix::module::driver::Config::default().with_library_home(home.to_path_buf())
}

fn doc_files_with_config(
    input: &std::path::Path,
    config: &radix::module::driver::Config,
) -> Result<Vec<DocFile>, Vec<radix::module::diagnostics::Diagnostic>> {
    super::document_input_with_config(input, config).map(|(files, _)| files)
}

#[test]
fn documents_embedded_norma_module_specifier() {
    let files = doc_files_with_config(
        std::path::Path::new("norma:process"),
        &embedded_home_config(),
    )
    .expect("document norma:process");
    assert_eq!(files.len(), 1);
    let file = &files[0];
    assert_eq!(file.path, "norma:process");
    assert_eq!(file.locale.as_deref(), Some("en"));
    let names: Vec<&str> = file.items.iter().map(|item| item.name.as_str()).collect();
    for expected in ["spawn", "wait", "exec", "read_env"] {
        assert!(
            names.contains(&expected),
            "missing `{expected}` in {names:?}"
        );
    }
}

#[test]
fn documents_norma_module_json_input_with_json_output() {
    let files = doc_files_with_config(std::path::Path::new("norma:json"), &embedded_home_config())
        .expect("document norma:json");
    let json = render_json(&files).expect("render norma:json JSON");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
    assert_eq!(parsed["schema_version"], 2);
    assert_eq!(parsed["files"][0]["path"], "norma:json");
    let names: Vec<&str> = files[0]
        .items
        .iter()
        .map(|item| item.name.as_str())
        .collect();
    for expected in ["stringify", "parse", "try_parse"] {
        assert!(
            names.contains(&expected),
            "missing `{expected}` in {names:?}"
        );
    }
}

#[test]
fn documents_nested_norma_module_specifier() {
    let files = doc_files_with_config(
        std::path::Path::new("norma:json/solve"),
        &embedded_home_config(),
    )
    .expect("document norma:json/solve");
    assert_eq!(files[0].path, "norma:json/solve");
    assert!(files[0].items.iter().any(|item| item.name == "parse"));
}

#[test]
fn configured_library_home_overrides_embedded_norma_module() {
    let home = tempfile::tempdir().expect("library home");
    let source = home.path().join("norma/src/process.fab");
    std::fs::create_dir_all(source.parent().expect("source root")).expect("create source root");
    std::fs::write(
        &source,
        "+++\nlocale = \"en\"\n+++\n\n# Override module.\n@ public\nfn from_override() → signed {\n    return 7\n}\n",
    )
    .expect("write override module");
    let config =
        radix::module::driver::Config::default().with_library_home(home.path().to_path_buf());
    let files = doc_files_with_config(std::path::Path::new("norma:process"), &config)
        .expect("document overridden norma:process");
    assert_eq!(files[0].path, "norma:process");
    let names: Vec<&str> = files[0]
        .items
        .iter()
        .map(|item| item.name.as_str())
        .collect();
    assert_eq!(names, vec!["from_override"]);
}

#[test]
fn missing_norma_module_reports_library_diagnostic() {
    let diagnostics = doc_files_with_config(
        std::path::Path::new("norma:not_a_module"),
        &embedded_home_config(),
    )
    .expect_err("unknown Norma module must be refused");
    assert!(
        diagnostics[0]
            .args
            .iter()
            .any(|arg| arg.name == "available_modules" && arg.value.contains("norma:fs"))
    );
    assert_eq!(
        diagnostics[0].diagnostic_id(),
        Some(radix::module::diagnostics::DiagnosticId::UnknownLibraryModule),
        "{:?}",
        diagnostics[0]
    );
}

#[test]
fn norma_index_lists_resolved_modules_and_json_summaries() {
    let config = embedded_home_config();
    assert!(super::is_norma_index(std::path::Path::new("norma")));
    assert!(super::is_norma_index(std::path::Path::new("norma:")));
    let entries = super::norma_index(&config).expect("Norma index");
    let names: Vec<_> = entries.iter().map(|entry| entry.name.as_str()).collect();
    assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
    for name in [
        "norma:console",
        "norma:csv",
        "norma:fs",
        "norma:json",
        "norma:process",
        "norma:json/solve",
    ] {
        assert!(names.contains(&name), "missing {name}");
    }
    let fs = entries
        .iter()
        .find(|entry| entry.name == "norma:fs")
        .unwrap();
    assert!(fs.summary.as_deref().unwrap().contains("File System"));
    let text = super::render_norma_index(&entries);
    assert!(text.contains("norma:fs — fs.fab - File System"));
    let json: serde_json::Value =
        serde_json::from_str(&super::render_norma_index_json(&entries).unwrap()).unwrap();
    assert!(
        json["modules"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["name"] == "norma:fs"
                && entry["summary"].as_str().unwrap().contains("File System"))
    );
    let files = doc_files_with_config(std::path::Path::new("norma:fs"), &config).unwrap();
    assert_eq!(files[0].path, "norma:fs");
    assert!(!files[0].items.is_empty());
}

#[test]
fn norma_index_respects_provider_override() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join("norma/src");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("custom.fab"), "# Custom module.\n").unwrap();
    let config =
        radix::module::driver::Config::default().with_library_home(home.path().to_path_buf());
    let entries = super::norma_index(&config).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "norma:custom");
    assert_eq!(entries[0].summary.as_deref(), Some("Custom module."));
    let diagnostic =
        doc_files_with_config(std::path::Path::new("norma:missing"), &config).unwrap_err();
    let modules = diagnostic[0]
        .args
        .iter()
        .find(|arg| arg.name == "available_modules")
        .unwrap();
    assert_eq!(modules.value, "norma:custom");
}

#[test]
fn norma_index_prefers_region_documentation_over_file_header() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join("norma/src");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        root.join("custom.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n# File header.\n\n# Actual module documentation. More detail.\nmodule custom\n",
    )
    .unwrap();
    let config =
        radix::module::driver::Config::default().with_library_home(home.path().to_path_buf());
    let entries = super::norma_index(&config).unwrap();
    assert_eq!(
        entries[0].summary.as_deref(),
        Some("Actual module documentation.")
    );
}

#[cfg(unix)] // Colons cannot occur in Windows file names.
#[test]
fn norma_index_uses_resolved_module_when_specifier_is_a_local_file() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join("norma/src");
    std::fs::create_dir_all(&root).unwrap();
    let local = tempfile::Builder::new()
        .prefix("norma:collision_")
        .tempfile_in(".")
        .unwrap();
    let name = local
        .path()
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .strip_prefix("norma:")
        .unwrap();
    std::fs::write(
        root.join(format!("{name}.fab")),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n# Resolved documentation.\nmodule custom\n",
    )
    .unwrap();
    std::fs::write(
        local.path(),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n# Unrelated documentation.\nmodule custom\n",
    )
    .unwrap();
    let config =
        radix::module::driver::Config::default().with_library_home(home.path().to_path_buf());
    let entries = super::norma_index(&config).unwrap();
    assert_eq!(
        entries[0].summary.as_deref(),
        Some("Resolved documentation.")
    );
}

#[test]
fn documents_embedded_norma_and_faber_latex_explain_in_text_and_json() {
    let config = embedded_home_config();
    for specifier in [
        "norma:isa",
        "faber:isa",
        "norma:isa/call_abi",
        "faber:isa/call_abi",
    ] {
        let files = doc_files_with_config(std::path::Path::new(specifier), &config)
            .unwrap_or_else(|errs| panic!("document {specifier}: {errs:?}"));
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, specifier);
        let latex = files[0]
            .explain_latex
            .as_deref()
            .unwrap_or_else(|| panic!("expected explain_latex for {specifier}"));
        assert!(
            latex.contains("\\subsection*{Overview}"),
            "{specifier}: {latex}"
        );

        let text = render_text(&files);
        assert!(text.contains(&format!("== {specifier} ==")), "{text}");
        assert!(text.contains("Overview"), "{text}");

        let json = render_json(&files).expect("render json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(parsed["files"][0]["path"], specifier);
        assert_eq!(parsed["files"][0]["explain_latex"], latex);
    }
}

#[test]
fn standalone_file_latex_explain_surfaces_in_doc_text_and_json() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("sample.fab");
    std::fs::write(
        &path,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n",
            "+++ latex explain\n",
            "\\subsection*{Overview}\n",
            "\\texttt{sample} adds one to a \\texttt{signed} value.\n\n",
            "+++ faber\n",
            "@ public\n",
            "fn inc(signed x) → signed {\n",
            "    return x + 1\n",
            "}\n",
        ),
    )
    .expect("write");
    let files = super::document_input(&path).expect("doc");
    assert_eq!(files.len(), 1);
    let text = render_text(&files);
    assert!(text.contains("Overview"), "{text}");
    assert!(
        text.contains("sample adds one to a signed value."),
        "{text}"
    );
    let json = render_json(&files).expect("json");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert!(
        parsed["files"][0]["explain_latex"]
            .as_str()
            .is_some_and(|s| s.contains("\\texttt{sample}")),
        "{json}"
    );
}
