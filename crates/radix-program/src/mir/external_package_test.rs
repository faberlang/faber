//! Round-trip independently validated MIR from the real package lowering pipeline.

use crate::analyze::analyze_package_retaining_library_cache;
use crate::mir::{ExternalMirPackage, prepare_external_mir_package};
use crate::test_support::test_analysis_seams;
use radix_mir::sexp::serde_codec::decode_self_contained;
use radix_mir::{MirFunctionId, ValidatedMir};
use radix_module::{codegen::Target, driver::Config};
use std::path::Path;

fn prepare(root: &Path, home: &Path, omit_guard: bool) -> ExternalMirPackage {
    let config = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(home.to_owned());
    let (package, cache) =
        analyze_package_retaining_library_cache(&config, root, &test_analysis_seams())
            .unwrap_or_else(|diagnostics| panic!("analysis: {diagnostics:#?}"));
    prepare_external_mir_package(package, &config, cache, omit_guard)
        .unwrap_or_else(|diagnostics| panic!("MIR preparation: {diagnostics:#?}"))
}

fn write(root: &Path, file: &str, text: &str) {
    std::fs::write(
        root.join(file),
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{text}\n"),
    )
    .unwrap();
}

fn function_names(mir: &ValidatedMir<'_>) -> Vec<String> {
    let symbols = mir
        .validation()
        .interner
        .as_interner()
        .expect("embedded interner");
    mir.program()
        .functions
        .iter()
        .filter_map(|function| function.name.map(|name| symbols.resolve(name).to_owned()))
        .collect()
}

#[test]
fn external_mir_package_round_trips_siblings_and_provider_closure() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("vendor");
    let root = temp.path().join("consumer");
    let provider = home.join("mirfixture");
    std::fs::create_dir_all(provider.join("src")).unwrap();
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"consumer\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(provider.join("faber.toml"), "[package]\nname = \"mirfixture\"\nversion = \"0.1.0\"\n[library]\nprovider = \"mirfixture\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n").unwrap();
    write(
        &provider,
        "src/math.fab",
        r#"
import from "mirfixture:detail" detail
fn hidden(int n) → int { return detail.finish(n) }
@ public
fn increment(int n) → int {
    for range 0 … n let i { print i }
    return hidden(n)
}
"#,
    );
    write(
        &provider,
        "src/detail.fab",
        "@ public\nfn finish(int n) → int { return n + 1 }",
    );
    write(
        &root,
        "local.fab",
        r#"
@ public
class LocalRecord { let string label }
@ public
fn count(LocalRecord record, int limit) → int {
    print "sibling-only"
    for range 0 … limit let i { print record.label }
    return 4
}
"#,
    );
    write(
        &root,
        "main.fab",
        r#"
import from "./local" local
import from "mirfixture:math" calc
class EntryRecord { let int value }
main {
    let local.LocalRecord input ← local.LocalRecord { label = "caller-only" }
    let EntryRecord record ← EntryRecord { value = local.count(input, 4) }
    for range 0 … record.value let i { print calc.increment(record.value) }
}
"#,
    );

    for omit_guard in [false, true] {
        let package = prepare(&root, &home, omit_guard);
        assert_eq!(package.modules.len(), 2);
        let mirfixture_providers: Vec<_> = package
            .providers
            .values()
            .filter(|provider| provider.provider == "mirfixture")
            .collect();
        assert_eq!(mirfixture_providers.len(), 2);
        assert!(
            package
                .providers
                .values()
                .all(|provider| provider.provider == "mirfixture" || provider.provider == "norma"),
            "unexpected providers: {:?}",
            package
                .providers
                .values()
                .map(|p| format!("{}:{}", p.provider, p.segments.join("/")))
                .collect::<Vec<_>>()
        );
        let main = &package.modules[&root.join("main.fab")];
        let local_path = root.join("local.fab");
        let local = &package.modules[&local_path];
        let math_path = provider.join("src/math.fab");
        let math = &package.providers[&math_path];
        let detail_path = provider.join("src/detail.fab");
        let detail = &package.providers[&detail_path];
        assert_eq!(math.provider, "mirfixture");
        assert_eq!(math.segments, ["math"]);
        assert_eq!(detail.segments, ["detail"]);

        let main_mir = decode_self_contained(&main.text).unwrap();
        let local_mir = decode_self_contained(&local.text).unwrap();
        let math_mir = decode_self_contained(&math.unit.text).unwrap();
        let detail_mir = decode_self_contained(&detail.unit.text).unwrap();
        let main_arena = main_mir.validation().interner.as_interner().unwrap();
        let local_arena = local_mir.validation().interner.as_interner().unwrap();
        assert!(main_arena.lookup("EntryRecord").is_some());
        assert!(local_arena.lookup("EntryRecord").is_none());
        assert!(local_arena.lookup("sibling-only").is_some());
        assert!(main_arena.lookup("sibling-only").is_none());
        assert_ne!(
            main_mir.validation().types.snapshot(),
            local_mir.validation().types.snapshot()
        );
        assert_ne!(
            main_mir.validation().layouts,
            local_mir.validation().layouts
        );

        let (&imported, declaration) = main
            .nominals
            .iter()
            .find(|(_, link)| link.path == local_path)
            .unwrap();
        let fields = |mir: &ValidatedMir<'_>, id| {
            let symbols = mir.validation().interner.as_interner().unwrap();
            mir.validation().struct_fields[&radix_types::DefId(id)]
                .keys()
                .map(|name| symbols.resolve(*name).to_owned())
                .collect::<Vec<_>>()
        };
        assert_ne!(imported, declaration.definition);
        assert_eq!(fields(&main_mir, imported), ["label"]);
        assert_eq!(fields(&local_mir, declaration.definition), ["label"]);

        let main_non_console_links: Vec<_> = main
            .links
            .values()
            .filter(|link| !link.path.ends_with("console.fab"))
            .collect();
        let math_non_console_links: Vec<_> = math
            .unit
            .links
            .values()
            .filter(|link| !link.path.ends_with("console.fab"))
            .collect();
        assert_eq!(main_non_console_links.len(), 2);
        assert_eq!(math_non_console_links.len(), 1);
        let main_refs: Vec<_> = main_mir
            .program()
            .functions
            .iter()
            .flat_map(|f| super::scan_mir_function_body_references(f).definitions)
            .collect();
        for (caller, owner, path, name) in [
            (main, &local_mir, &local_path, "count"),
            (main, &math_mir, &math_path, "increment"),
            (&math.unit, &detail_mir, &detail_path, "finish"),
        ] {
            let (&definition, link) = caller
                .links
                .iter()
                .find(|(_, link)| &link.path == path)
                .unwrap();
            if std::ptr::eq(caller, main) {
                assert!(main_refs.iter().any(|id| id.0 == definition));
            }
            let body = owner.function_by_id(MirFunctionId(link.function)).unwrap();
            assert_eq!(body.source.unwrap().0, link.definition);
            assert_eq!(
                owner
                    .validation()
                    .interner
                    .as_interner()
                    .unwrap()
                    .resolve(body.name.unwrap()),
                name
            );
            assert!(!body.blocks.is_empty());
        }
        assert!(function_names(&math_mir).contains(&"hidden".to_owned()));
        assert!(!function_names(&main_mir).contains(&"hidden".to_owned()));
        for unit in [&main_mir, &local_mir, &math_mir] {
            let dump = radix_mir::dump::dump_program(unit.program());
            assert_eq!(dump.contains("9223372036854775807"), !omit_guard, "{dump}");
        }
    }
}

#[test]
fn external_mir_package_round_trips_the_mixed_tier_kernel_fixture() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/kernel-imported-generic");
    let package = prepare(&root, &root, false);
    assert_eq!(package.modules.len(), 2);
    let root = crate::paths::normalize_path(&root);
    let entry = &package.modules[&root.join("main.fab")];
    let callee = &package.modules[&root.join("lib.fab")];
    let main_mir = decode_self_contained(&entry.text).unwrap();
    let callee_mir = decode_self_contained(&callee.text).unwrap();
    let lib_links: Vec<_> = entry
        .links
        .iter()
        .filter(|(_, link)| link.path == root.join("lib.fab"))
        .collect();
    assert_eq!(lib_links.len(), 1);
    assert!(
        entry
            .links
            .values()
            .all(|link| link.path == root.join("lib.fab") || link.path.ends_with("console.fab")),
        "unexpected links: {:?}",
        entry
            .links
            .values()
            .map(|l| l.path.display().to_string())
            .collect::<Vec<_>>()
    );
    let (&definition, link) = lib_links[0];
    assert_eq!(link.path, root.join("lib.fab"));
    assert!(
        main_mir
            .program()
            .functions
            .iter()
            .flat_map(|f| super::scan_mir_function_body_references(f).definitions)
            .any(|id| id.0 == definition)
    );
    let body = callee_mir
        .function_by_id(MirFunctionId(link.function))
        .unwrap();
    assert_eq!(body.source.unwrap().0, link.definition);
    // Canonical device/lane-form lowering adds the `u32` lane/grid parameter beyond the 3 source params.
    assert_eq!(body.params.len(), 4);
    let callee_dump = radix_mir::dump::dump_program(callee_mir.program());
    assert!(
        !callee_dump.contains("tensor_get") && !callee_dump.contains("tensor_set"),
        "canonical kernel MIR must use lane form:\n{callee_dump}"
    );
}

#[test]
fn external_mir_package_links_siblings_that_supply_constants() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/module-literal-text");
    let package = prepare(&root, &root, false);
    let root = crate::paths::normalize_path(&root);
    let entry = &package.modules[&root.join("main.fab")];
    let words = &package.modules[&root.join("words.fab")];
    let entry_mir = decode_self_contained(&entry.text).unwrap();
    let words_mir = decode_self_contained(&words.text).unwrap();
    let symbols = entry_mir.validation().interner.as_interner().unwrap();
    assert!(symbols.lookup("const ½ x² …").is_some());
    assert!(symbols.lookup("literal ﬁ x² …").is_none());
    let words_links: Vec<_> = entry
        .links
        .values()
        .filter(|link| link.path == root.join("words.fab"))
        .collect();
    assert_eq!(words_links.len(), 2);
    assert!(
        entry
            .links
            .values()
            .all(|link| link.path == root.join("words.fab") || link.path.ends_with("console.fab")),
        "unexpected links: {:?}",
        entry
            .links
            .values()
            .map(|l| l.path.display().to_string())
            .collect::<Vec<_>>()
    );
    for link in words_links {
        assert_eq!(link.path, root.join("words.fab"));
        let function = words_mir
            .function_by_id(MirFunctionId(link.function))
            .unwrap();
        assert_eq!(function.source.unwrap().0, link.definition);
    }
}

#[test]
fn external_mir_package_keeps_cli_placeholders_without_interpreter_gates() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"cli\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    for source in [
        r#"
@ cli { name = "tool" }
@ option { binding = count, long = "count", type = int, coalesce = 2 }
main args args { print args.count }
"#,
        r#"
@ cli "tool"
main args args exit 2 {}
@ command "greet"
fn greet() args args { print "hi" }
"#,
    ] {
        write(root, "main.fab", source);
        let package = prepare(root, root, false);
        let mir = decode_self_contained(&package.modules[&root.join("main.fab")].text).unwrap();
        assert!(!mir.program().functions.is_empty());
    }
}

#[test]
fn mounted_cli_symbols_belong_to_entry_hir() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"cli\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    write(
        root,
        "main.fab",
        r#"
import from "./jobs"
@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    );
    write(
        root,
        "jobs.fab",
        r#"
@ command "run"
@ option name long "name" type string coalesce "worker"
fn run() args args { print args.name }
"#,
    );
    let config = Config::default().with_target(Target::HirFhir);
    let (package, _) =
        analyze_package_retaining_library_cache(&config, root, &test_analysis_seams())
            .unwrap_or_else(|diagnostics| panic!("analysis: {diagnostics:#?}"));
    let entry = &package.entry_node().unwrap().analysis;
    let artifact = radix_module::hir::serialize::from_analyzed(entry, "", "main.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    let artifact = radix_hir_fhir::decode_sexp(&text).unwrap();
    let cli = artifact.cli_program.as_ref().unwrap();
    let command = &cli.commands[0];
    assert_eq!(
        command.module_path.as_deref(),
        Some(["jobs".to_owned()].as_slice())
    );
    assert_eq!(
        artifact.interner[command.function_symbol.0 as usize],
        command.function
    );
    let option = &command.options[0];
    assert_eq!(
        artifact.interner[option.binding_symbol.0 as usize],
        option.binding
    );
}

#[test]
fn canonical_mir_matches_across_single_unit_merged_external_and_precompile() {
    use radix_mir::dump::dump_program;
    use radix_mir::sexp::serde_codec::encode_arena_document;
    use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::driver::{Session, analyze_source, split_frontmatter};
    use radix_module::services::mir_output_for_source_with_arena;
    use radix_types::KernelLowering;

    let plain_source = r#"+++ toml
locale = "en"

+++ faber
@ public
fn double_it(int x) → int {
    return x + x
}

main {
    let int y ← double_it(21)
    let int z ← y + 0
}
"#;
    let kernel_source = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn scale(tf32[8] a, mut tf32[8] out) → void {
    for from a at [i] thread lane let value {
        out[i] ← value * 2.0
    }
}

main {
    let tf32[8] a ← tf32[8] {}.fill(1.5)
    mut tf32[8] out ← tf32[8] {}
    scale(a, mut out)
}
"#;

    for (label, source, is_kernel) in [
        ("plain-host", plain_source, false),
        ("kernel", kernel_source, true),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        std::fs::write(
            root.join("faber.toml"),
            "[package]\nname = \"parity\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
        )
        .unwrap();
        let entry = root.join("main.fab");
        std::fs::write(&entry, source).unwrap();

        // 1. Single-unit inspection (`mir_output_for_source_with_arena`).
        let inspect_text = mir_output_for_source_with_arena(
            "main.fab",
            source,
            Config::default().with_dev_locale_root(),
            false,
            true,
        )
        .unwrap_or_else(|errors| panic!("{label} inspect: {errors:?}"));
        let inspect_section = split_frontmatter(&inspect_text)
            .unwrap()
            .mir_section()
            .unwrap()
            .content
            .to_owned();
        let inspect_mir = decode_self_contained(&inspect_section).unwrap();
        let inspect_dump = dump_program(inspect_mir.program());

        // 2. External package preparation (`prepare_external_mir_package`).
        let external = prepare(root, root, false);
        let normalized_entry = crate::paths::normalize_path(&entry);
        let external_mir =
            decode_self_contained(&external.modules[&normalized_entry].text).unwrap();
        let external_dump = dump_program(external_mir.program());

        // 3. Merged package lowering (`with_interpreted_lowered_package_mir`).
        // The merged driver additionally runs `canonicalize_direct_definition_callees`, rewriting
        // unique `call def#N` edges to direct `call fM` edges; normalize both sides for comparison.
        let merged_dump = crate::mir::with_interpreted_lowered_package_mir(
            &Config::default(),
            &entry,
            &crate::test_support::test_mir_seams(),
            |lowered| dump_program(lowered.validated.program()),
        )
        .unwrap_or_else(|diagnostics| panic!("{label} merged: {diagnostics:#?}"));
        let inspect_canonical_dump = {
            let mut program = inspect_mir.program().clone();
            let mut unique_defs = std::collections::HashMap::new();
            for function in &program.functions {
                if let Some(def) = function.source {
                    unique_defs.insert(def, function.id);
                }
            }
            for function in &mut program.functions {
                for block in &mut function.blocks {
                    for statement in &mut block.statements {
                        if let radix_mir::MirStatementKind::Call { callee, .. } =
                            &mut statement.kind
                            && let radix_mir::MirCallee::Definition {
                                source: def,
                                type_args: _,
                            } = *callee
                            && let Some(&id) = unique_defs.get(&def)
                        {
                            *callee = radix_mir::MirCallee::Function(id);
                        }
                    }
                }
            }
            dump_program(&program)
        };

        // 4. Direct canonical lowering (same call as `norma_precompile`).
        let session = Session::new(Config::default().with_dev_locale_root());
        let analysis = analyze_source(&session, "main.fab", source, Default::default())
            .unwrap_or_else(|diagnostics| panic!("{label} analyze: {diagnostics:#?}"));
        let precompile_lowered =
            lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::canonical())
                .unwrap_or_else(|errors| panic!("{label} precompile: {errors:?}"));
        let precompile_text = encode_arena_document(
            precompile_lowered.validated.program(),
            precompile_lowered.validated.validation(),
        )
        .unwrap();
        let precompile_dump = dump_program(precompile_lowered.validated.program());

        assert_eq!(
            external_dump, inspect_dump,
            "{label}: external package MIR must match single-unit inspect MIR"
        );
        assert_eq!(
            merged_dump, inspect_canonical_dump,
            "{label}: merged package MIR must match single-unit inspect MIR"
        );
        assert_eq!(
            precompile_dump, inspect_dump,
            "{label}: precompile canonical MIR must match single-unit inspect MIR"
        );
        assert_eq!(
            precompile_text.trim(),
            inspect_section.trim(),
            "{label}: precompile encoded arena MIR must match single-unit inspect arena MIR"
        );

        if is_kernel {
            assert!(
                !external_dump.contains("tensor_get") && !external_dump.contains("tensor_set"),
                "canonical kernel MIR in external package must use lane form:\n{external_dump}"
            );
        } else {
            let host_lowered = lower_analyzed_unit(
                analysis.application_view(),
                MirLoweringOptions {
                    kernel_lowering: KernelLowering::Host,
                    infer_kernel_helpers: true,
                    ..MirLoweringOptions::default()
                },
            )
            .unwrap();
            let host_text = encode_arena_document(
                host_lowered.validated.program(),
                host_lowered.validated.validation(),
            )
            .unwrap();
            assert_eq!(
                precompile_text, host_text,
                "plain-host canonical MIR must be byte-identical under Device and Host lowering"
            );
        }
    }
}

#[test]
fn mir_output_for_source_uses_canonical_kernel_posture() {
    use radix_mir::dump::dump_program;
    use radix_module::driver::{DeviceMode, split_frontmatter};
    use radix_module::services::mir_output_for_source_with_arena;

    let source = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn scale(tf32[8] a, mut tf32[8] out) → void {
    for from a at [i] thread lane let value {
        out[i] ← value * 2.0
    }
}

main {
    let tf32[8] a ← tf32[8] {}.fill(1.5)
    mut tf32[8] out ← tf32[8] {}
    scale(a, mut out)
}
"#;
    let explicit = mir_output_for_source_with_arena(
        "main.fab",
        source,
        Config::default()
            .with_dev_locale_root()
            .with_device_mode(DeviceMode::Explicit),
        false,
        true,
    )
    .expect("explicit mode MIR");
    let eligible = mir_output_for_source_with_arena(
        "main.fab",
        source,
        Config::default()
            .with_dev_locale_root()
            .with_device_mode(DeviceMode::Eligible),
        false,
        true,
    )
    .expect("eligible mode MIR");
    let host_config = mir_output_for_source_with_arena(
        "main.fab",
        source,
        Config::default().with_dev_locale_root().with_host_kernels(),
        false,
        true,
    )
    .expect("host config MIR");
    assert_eq!(explicit, eligible);
    assert_eq!(explicit, host_config);

    let split = split_frontmatter(&explicit).unwrap();
    let mir = decode_self_contained(split.mir_section().unwrap().content).unwrap();
    let dump = dump_program(mir.program());
    assert!(
        !dump.contains("tensor_get") && !dump.contains("tensor_set"),
        "canonical single-unit MIR must use lane form:\n{dump}"
    );
}
