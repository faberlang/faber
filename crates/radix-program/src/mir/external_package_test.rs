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
    for range 0 ‥ 4 let i { print i }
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
fn count(LocalRecord record) → int {
    print "sibling-only"
    for range 0 ‥ 4 let i { print record.label }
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
    let EntryRecord record ← EntryRecord { value = local.count(input) }
    for range 0 ‥ 4 let i { print calc.increment(record.value) }
}
"#,
    );

    for omit_guard in [false, true] {
        let package = prepare(&root, &home, omit_guard);
        assert_eq!(package.modules.len(), 2);
        assert_eq!(package.providers.len(), 2);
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

        assert_eq!(main.links.len(), 2);
        assert_eq!(math.unit.links.len(), 1);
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
    assert_eq!(entry.links.len(), 1);
    let (&definition, link) = entry.links.first_key_value().unwrap();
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
    assert_eq!(body.params.len(), 3);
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
    assert_eq!(entry.links.len(), 2);
    for link in entry.links.values() {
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
