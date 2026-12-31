use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{
    AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source, peel_raw_source,
};
use radix_module::file_interface::{DeviceSourceBodies, FileInterface};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

use super::{
    ModuleRouteFacts, PackageCheckFallbackReason, PackageCheckSummary, RouteDefinitionFact,
    RouteHandlerVisibility, RouteModuleOrigin, RouteSpan, RouteUseSiteFact,
    SummaryPackageCheckOutcome, check_package_routes_from_summaries,
};
use crate::analyze::{AnalyzedProgram, analyze_package, analyze_package_retaining_library_cache};
use crate::file_interface::{ExportIdentityContext, extract_file_interface_with_identity};
use crate::ir_cache::{
    DeclarationSummary, ImportContractEligibility, LiveProviderRequirement, LogicalModuleId,
    MetadataPresence, PackageInstanceId, ResolvedImportContract, SummaryRouteExport,
    SummaryRouteHandlerKind, UnsupportedSeamReason,
};
use crate::library::LibraryInterfaceCache;
use crate::paths::normalize_path;
use crate::test_support::{test_analysis_seams, test_temp_dir};

const SERVE_ORDERS: &str = "+++\nlocale = \"en\"\n[routes]\norders = \"@demo/orders\"\n+++\n\n@ answer 'orders:list'\nfn list_orders(signed limit) → signed {\n    return limit\n}\n\n@ public\nfn marker() → signed {\n    return 1\n}\n";

const SERVE_ORDERS_NO_HANDLER: &str = "+++\nlocale = \"en\"\n[routes]\norders = \"@demo/orders\"\n+++\n\n@ public\nfn marker() → signed {\n    return 1\n}\n";

const SERVE_ORDERS_PRIVATE_HANDLER: &str = "+++\nlocale = \"en\"\n[routes]\norders = \"@demo/orders\"\n+++\n\n@ answer 'orders:list'\nfn hidden_orders(signed limit) → signed {\n    return limit\n}\n\n@ public\nfn marker() → signed {\n    return 1\n}\n";

fn write_two_packages(dir: &Path, modules: &[(&str, &str)], main_source: &str) {
    let library = dir.join("libhome").join("shop");
    fs::create_dir_all(library.join("src")).expect("create library src");
    fs::write(
        library.join("faber.toml"),
        "[package]\nname = \"shop\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"shop\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write library manifest");
    for (name, body) in modules {
        fs::write(library.join("src").join(format!("{name}.fab")), body)
            .expect("write library module");
    }
    let package = dir.join("app");
    fs::create_dir_all(package.join("src")).expect("create package src");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[dependencies]\nshop = \"1.0.0\"\n\n[routes]\norders = \"@demo/orders\"\nclock = \"@demo/clock\"\nx = \"@demo/x\"\nmissing = \"@demo/missing\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write package manifest");
    let lib = library.display();
    fs::write(
        package.join("faber.lock"),
        format!(
            "[[package]]\nname = \"shop\"\nversion = \"1.0.0\"\nsource = \"path:{lib}\"\npackage_root = \"{lib}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{lib}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
        ),
    )
    .expect("write lock");
    fs::write(package.join("src").join("main.fab"), main_source).expect("write main");
}

fn app_package() -> PackageInstanceId {
    PackageInstanceId::new("app", "1.0.0", "root").expect("valid app package")
}

fn shop_package() -> PackageInstanceId {
    PackageInstanceId::new("shop", "1.0.0", "library:shop").expect("valid shop package")
}

fn english_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale")
}

fn route_aliases() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("orders".to_owned(), "@demo/orders".to_owned()),
        ("clock".to_owned(), "@demo/clock".to_owned()),
        ("x".to_owned(), "@demo/x".to_owned()),
        ("missing".to_owned(), "@demo/missing".to_owned()),
    ])
}

fn analyze_pkg(dir: &Path) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let config = Config::default().with_library_home(dir.join("libhome"));
    analyze_package(&config, &dir.join("app"), &test_analysis_seams())
}

fn analyze_pkg_with_cache(
    dir: &Path,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    let config = Config::default().with_library_home(dir.join("libhome"));
    analyze_package_retaining_library_cache(&config, &dir.join("app"), &test_analysis_seams())
}

/// Analyze one real Faber module on disk in isolation (without whole-package HIR arenas),
/// returning its `ModuleRouteFacts` and `DeclarationSummary`.
fn summarize_single_module(
    path: &Path,
    package: &PackageInstanceId,
    origin_kind: RouteModuleOrigin,
    module_segments: Vec<String>,
    expanded_library_paths: Vec<String>,
    file_interfaces: BTreeMap<String, FileInterface>,
) -> (ModuleRouteFacts, DeclarationSummary, FileInterface) {
    let norm_path = normalize_path(path);
    let raw = fs::read_to_string(&norm_path).expect("read module source");
    let peeled = peel_raw_source(&norm_path.display().to_string(), &raw).expect("peel frontmatter");
    let mut aliases = route_aliases();
    if let Some(Ok(file_routes)) = peeled
        .frontmatter
        .as_ref()
        .and_then(radix_module::driver::FileFrontmatter::routes_result)
    {
        aliases.extend(file_routes);
    }
    let config = Config::default()
        .with_resolved_locale_pack(english_pack())
        .with_route_aliases(aliases);
    let session = Session::new(config);
    let analysis = analyze_source(
        &session,
        &norm_path.display().to_string(),
        peeled.body,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces,
                ..ModuleImportContract::default()
            },
        },
    )
    .unwrap_or_else(|diags| panic!("failed to analyze {}: {diags:?}", norm_path.display()));

    let pack = english_pack();
    let lexed = radix_module::lexer::lex_with_options(
        peeled.body,
        Some(&pack as &dyn radix_module::lexer::KeywordPack),
        radix_module::lexer::LexOptions {
            edition: session.config.edition,
        },
    );
    let parsed = radix_module::parser::parse_with_options(
        lexed,
        radix_module::parser::ParseOptions {
            allow_bodyless_functions: session.config.allow_bodyless_functions,
            edition: session.config.edition,
        },
    );
    let export_names = parsed
        .program
        .as_ref()
        .map(|program| {
            radix_module::program::program_export_surface(program, &parsed.interner)
                .into_keys()
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let identity = ExportIdentityContext {
        provider: match origin_kind {
            RouteModuleOrigin::Local => "package".to_owned(),
            RouteModuleOrigin::Library => "library".to_owned(),
        },
        package: Some(package.name.clone()),
        module_path: module_segments.clone(),
    };
    let file_interface = extract_file_interface_with_identity(
        &analysis,
        &export_names,
        &norm_path.display().to_string(),
        Some(&identity),
    )
    .expect("extract file interface");
    let file_name = norm_path
        .file_name()
        .expect("file name")
        .to_string_lossy()
        .into_owned();
    let module_id =
        LogicalModuleId::from_raw_path(package.clone(), &format!("src/{file_name}")).expect("id");
    let facts = ModuleRouteFacts::from_analyzed_module(
        module_id.clone(),
        origin_kind,
        Some(package.name.clone()),
        &norm_path,
        module_segments,
        expanded_library_paths,
        &analysis,
        &file_interface,
        &export_names,
        None,
    );
    let summary = DeclarationSummary::from_file_interface(module_id, &file_interface)
        .expect("build declaration summary");
    (facts, summary, file_interface)
}

fn find_diag(diagnostics: &[Diagnostic], id: DiagnosticId) -> &Diagnostic {
    diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(id))
        .unwrap_or_else(|| panic!("expected {id:?}, got {diagnostics:?}"))
}

fn diag_arg<'a>(diagnostic: &'a Diagnostic, name: &str) -> &'a str {
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map_or_else(
            || panic!("missing arg `{name}` on {:?}", diagnostic.args),
            |arg| arg.value.as_str(),
        )
}

fn assert_diagnostics_match_exactly(actual: &Diagnostic, expected: &Diagnostic) {
    assert_eq!(actual.diagnostic_id, expected.diagnostic_id);
    assert_eq!(actual.code, expected.code);
    assert_eq!(actual.phase, expected.phase);
    assert_eq!(actual.semantic_kind(), expected.semantic_kind());
    assert_eq!(
        radix_module::diagnostics::render_plain(actual),
        radix_module::diagnostics::render_plain(expected)
    );
    assert_eq!(actual.file, expected.file);
    assert_eq!(actual.span, expected.span);
    assert_eq!(actual.line, expected.line);
    assert_eq!(actual.args, expected.args);
    assert_eq!(actual.source_line, expected.source_line);
}

fn write_local_lib_package(dir: &Path, modules: &[(&str, &str)]) {
    let package = dir.join("app");
    fs::create_dir_all(package.join("src")).expect("create package src");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"app\"\n\n[paths]\nsource = \"src\"\n\n[routes]\norders = \"@demo/orders\"\nclock = \"@demo/clock\"\nx = \"@demo/x\"\nmissing = \"@demo/missing\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write lib package manifest");
    for (name, body) in modules {
        fs::write(package.join("src").join(format!("{name}.fab")), body).expect("write lib module");
    }
}

#[test]
fn private_duplicate_route_in_unimported_local_module_matches_clean_build() {
    let dir = test_temp_dir("pkg-checks-private-dup-local");
    let main_src = "+++\nlocale = \"en\"\n+++\n\n@ answer 'orders:list'\nfn main_orders(signed limit) → signed {\n    return limit\n}\n\n@ public\nfn run() → signed {\n    let signed n ← call 'orders:list' (1) ↦ signed\n    return n\n}\n";
    let unimported_src = "+++\nlocale = \"en\"\n+++\n\n@ answer 'orders:list'\nfn private_orders(signed limit) → signed {\n    return limit\n}\n";
    write_local_lib_package(
        &dir,
        &[("main", main_src), ("zz_unimported", unimported_src)],
    );
    let main_path = dir.join("app").join("src").join("main.fab");
    let extra_path = dir.join("app").join("src").join("zz_unimported.fab");

    let fresh_diags = match analyze_pkg(&dir) {
        Err(diags) => diags,
        Ok(program) => panic!(
            "private duplicate route in unimported module must fail clean analysis; nodes={:?}, routes={:?}",
            program.nodes.keys().collect::<Vec<_>>(),
            program
                .routes
                .iter()
                .map(|(k, v)| (k.clone(), v.origin.path.display().to_string()))
                .collect::<Vec<_>>()
        ),
    };
    let fresh_dup = find_diag(&fresh_diags, DiagnosticId::AdRouteDuplicate);

    let app = app_package();
    let (main_facts, main_summary, _) = summarize_single_module(
        &main_path,
        &app,
        RouteModuleOrigin::Local,
        vec!["main".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );
    let (extra_facts, extra_summary, _) = summarize_single_module(
        &extra_path,
        &app,
        RouteModuleOrigin::Local,
        vec!["zz_unimported".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );

    let extra_def = extra_facts
        .definitions
        .as_known()
        .expect("extra defs")
        .get("@demo/orders:list")
        .expect("private route captured");
    assert_eq!(extra_def.visibility, RouteHandlerVisibility::Private);

    let summary_bundle = PackageCheckSummary {
        // Deliberately insert out of order to verify deterministic ModuleId-equivalent ordering.
        local_modules: vec![extra_facts, main_facts],
        library_modules: Vec::new(),
        import_contracts: Vec::new(),
        declaration_summaries: vec![main_summary, extra_summary],
    };
    let json = summary_bundle.to_canonical_json().expect("serialize");
    let reloaded = PackageCheckSummary::from_canonical_json(&json).expect("deserialize");

    let SummaryPackageCheckOutcome::Checked(result) =
        check_package_routes_from_summaries(&reloaded)
    else {
        panic!("expected Checked outcome");
    };
    assert!(
        result.route_table.is_empty(),
        "conflicting table must be withheld"
    );
    let cached_dup = find_diag(&result.diagnostics, DiagnosticId::AdRouteDuplicate);
    assert_diagnostics_match_exactly(cached_dup, fresh_dup);
    assert_eq!(diag_arg(cached_dup, "route"), "@demo/orders:list");
    assert!(diag_arg(cached_dup, "first").contains("main.fab"));
    assert!(diag_arg(cached_dup, "second").contains("zz_unimported.fab"));
}

#[test]
fn private_duplicate_route_across_packages_matches_clean_build() {
    let dir = test_temp_dir("pkg-checks-private-dup-lib");
    let main_src = "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\n@ answer 'orders:list'\nfn mine(signed limit) → signed {\n    return limit\n}\n\nmain {\n    let signed _m ← serve.marker()\n}\n";
    write_two_packages(&dir, &[("serve", SERVE_ORDERS_PRIVATE_HANDLER)], main_src);

    let Err(fresh_diags) = analyze_pkg(&dir) else {
        panic!("private library duplicate route must fail clean analysis");
    };
    let fresh_dup = find_diag(&fresh_diags, DiagnosticId::AdRouteDuplicate);

    let serve_path = normalize_path(
        &dir.join("libhome")
            .join("shop")
            .join("src")
            .join("serve.fab"),
    );
    let main_path = normalize_path(&dir.join("app").join("src").join("main.fab"));
    let (serve_facts, serve_summary, serve_iface) = summarize_single_module(
        &serve_path,
        &shop_package(),
        RouteModuleOrigin::Library,
        vec!["serve".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );
    assert_eq!(
        serve_facts
            .definitions
            .as_known()
            .expect("lib defs")
            .get("@demo/orders:list")
            .expect("private lib route")
            .visibility,
        RouteHandlerVisibility::Private
    );
    let (main_facts, main_summary, _) = summarize_single_module(
        &main_path,
        &app_package(),
        RouteModuleOrigin::Local,
        vec!["main".to_owned()],
        vec![serve_path.display().to_string()],
        BTreeMap::from([("serve".to_owned(), serve_iface)]),
    );

    let bundle = PackageCheckSummary {
        local_modules: vec![main_facts],
        library_modules: vec![serve_facts],
        import_contracts: Vec::new(),
        declaration_summaries: vec![main_summary, serve_summary],
    };
    let SummaryPackageCheckOutcome::Checked(result) = check_package_routes_from_summaries(&bundle)
    else {
        panic!("expected Checked outcome");
    };
    let cached_dup = find_diag(&result.diagnostics, DiagnosticId::AdRouteDuplicate);
    assert_diagnostics_match_exactly(cached_dup, fresh_dup);
}

#[test]
fn removing_library_route_handler_matches_clean_unknown_call_diagnostic() {
    let dir = test_temp_dir("pkg-checks-remove-lib-route");
    let main_src = "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\nmain {\n    let signed _m ← serve.marker()\n    let signed _n ← call 'orders:list' (3) ↦ signed\n}\n";
    write_two_packages(&dir, &[("serve", SERVE_ORDERS)], main_src);

    // Baseline clean package passes and captures valid summary bundle.
    let (baseline_program, mut lib_cache) =
        analyze_pkg_with_cache(&dir).expect("baseline clean analysis succeeds");
    let mut bundle = PackageCheckSummary::from_analyzed_program(
        &baseline_program,
        &app_package(),
        &mut lib_cache,
    );
    let baseline_checked = match check_package_routes_from_summaries(&bundle) {
        SummaryPackageCheckOutcome::Checked(checked) => checked,
        SummaryPackageCheckOutcome::FallbackRequired(reasons) => {
            panic!("baseline summary check must succeed, got fallback: {reasons:?}");
        }
    };
    assert!(baseline_checked.diagnostics.is_empty());
    assert!(baseline_checked.route_table.serves("@demo/orders:list"));

    // Round-trip cached caller facts through JSON, then remove the library route handler on disk.
    let cached_bundle_json = bundle.to_canonical_json().expect("serialize baseline");
    bundle = PackageCheckSummary::from_canonical_json(&cached_bundle_json).expect("reload");

    let serve_path = normalize_path(
        &dir.join("libhome")
            .join("shop")
            .join("src")
            .join("serve.fab"),
    );
    fs::write(&serve_path, SERVE_ORDERS_NO_HANDLER).expect("remove route handler");

    let Err(fresh_diags) = analyze_pkg(&dir) else {
        panic!("removing library route handler must fail clean analysis");
    };
    let fresh_unknown = find_diag(&fresh_diags, DiagnosticId::UnknownCallRoute);

    // Re-summarize ONLY the modified library module while reusing cached caller facts.
    let (updated_serve_facts, _, _) = summarize_single_module(
        &serve_path,
        &shop_package(),
        RouteModuleOrigin::Library,
        vec!["serve".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );
    bundle.library_modules = vec![updated_serve_facts];

    let SummaryPackageCheckOutcome::Checked(result) = check_package_routes_from_summaries(&bundle)
    else {
        panic!("expected Checked outcome after library update");
    };
    let cached_unknown = find_diag(&result.diagnostics, DiagnosticId::UnknownCallRoute);
    assert_diagnostics_match_exactly(cached_unknown, fresh_unknown);
    assert_eq!(diag_arg(cached_unknown, "route"), "@demo/orders:list");
}

#[test]
fn shifting_source_lines_updates_span_to_match_clean_build_while_summary_digest_stays_stable() {
    let dir = test_temp_dir("pkg-checks-shifted-lines");
    let main_v1 = "+++\nlocale = \"en\"\n+++\n\n@ answer 'orders:list'\nfn main_orders(signed limit) → signed {\n    return limit\n}\n\n@ public\nfn run() → signed {\n    let signed n ← call 'orders:list' (1) ↦ signed\n    return n\n}\n";
    let extra_v1 = "+++\nlocale = \"en\"\n+++\n\n@ answer 'orders:list'\nfn private_orders(signed limit) → signed {\n    return limit\n}\n";
    let main_v2 = "+++\nlocale = \"en\"\n+++\n\n\n\n\n@ answer 'orders:list'\nfn main_orders(signed limit) → signed {\n    return limit\n}\n\n@ public\nfn run() → signed {\n    let signed n ← call 'orders:list' (1) ↦ signed\n    return n\n}\n";
    let extra_v2 = "+++\nlocale = \"en\"\n+++\n\n\n\n\n\n@ answer 'orders:list'\nfn private_orders(signed limit) → signed {\n    return limit\n}\n";

    write_local_lib_package(&dir, &[("main", main_v1), ("zz_extra", extra_v1)]);
    let main_path = dir.join("app").join("src").join("main.fab");
    let extra_path = dir.join("app").join("src").join("zz_extra.fab");

    let app = app_package();
    let (main_facts_v1, main_summary_v1, _) = summarize_single_module(
        &main_path,
        &app,
        RouteModuleOrigin::Local,
        vec!["main".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );
    let (extra_facts_v1, extra_summary_v1, _) = summarize_single_module(
        &extra_path,
        &app,
        RouteModuleOrigin::Local,
        vec!["zz_extra".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );
    let v1_outcome = check_package_routes_from_summaries(&PackageCheckSummary {
        local_modules: vec![main_facts_v1, extra_facts_v1],
        library_modules: Vec::new(),
        import_contracts: Vec::new(),
        declaration_summaries: vec![main_summary_v1.clone(), extra_summary_v1.clone()],
    });
    let v1_diag = find_diag(
        &v1_outcome.into_checked().expect("v1 checked").diagnostics,
        DiagnosticId::AdRouteDuplicate,
    )
    .clone();

    // Shift lines in both files without changing route names or signatures.
    fs::write(&main_path, main_v2).expect("write v2 main");
    fs::write(&extra_path, extra_v2).expect("write v2 extra");
    let Err(fresh_diags) = analyze_pkg(&dir) else {
        panic!("shifted duplicate must fail clean analysis");
    };
    let fresh_v2 = find_diag(&fresh_diags, DiagnosticId::AdRouteDuplicate);

    let (main_facts_v2, main_summary_v2, _) = summarize_single_module(
        &main_path,
        &app,
        RouteModuleOrigin::Local,
        vec!["main".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );
    let (extra_facts_v2, extra_summary_v2, _) = summarize_single_module(
        &extra_path,
        &app,
        RouteModuleOrigin::Local,
        vec!["zz_extra".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );

    // DeclarationSummary intentionally omits spans, so its digest stays stable across line shifts.
    assert_eq!(
        main_summary_v1.digest().expect("v1 digest"),
        main_summary_v2.digest().expect("v2 digest")
    );
    assert_eq!(
        extra_summary_v1.digest().expect("v1 digest"),
        extra_summary_v2.digest().expect("v2 digest")
    );

    // Reloaded summary + fresh span provenance produces the exact shifted line and args.
    let reloaded_main_summary = DeclarationSummary::from_canonical_json(
        &main_summary_v1.to_canonical_json().expect("json"),
    )
    .expect("reload main summary");
    let main_spans = main_facts_v2
        .definitions
        .as_known()
        .expect("defs")
        .iter()
        .map(|(k, v)| (k.clone(), v.span.as_known().copied().expect("span")))
        .collect();
    let mixed_main_facts = ModuleRouteFacts::from_declaration_summary(
        &reloaded_main_summary,
        RouteModuleOrigin::Local,
        Some("app".to_owned()),
        &main_path,
        vec!["main".to_owned()],
        None,
    )
    .with_route_provenance(
        &main_spans,
        main_facts_v2.use_sites.as_known().cloned().expect("uses"),
    );

    let v2_outcome = check_package_routes_from_summaries(&PackageCheckSummary {
        local_modules: vec![mixed_main_facts, extra_facts_v2],
        library_modules: Vec::new(),
        import_contracts: Vec::new(),
        declaration_summaries: vec![reloaded_main_summary, extra_summary_v2],
    });
    let cached_v2 = find_diag(
        &v2_outcome.into_checked().expect("v2 checked").diagnostics,
        DiagnosticId::AdRouteDuplicate,
    )
    .clone();

    assert_ne!(cached_v2.line, v1_diag.line, "shifted line must update");
    assert_diagnostics_match_exactly(&cached_v2, fresh_v2);
}

#[test]
fn duplicate_route_suppresses_unknown_call_diagnostics_like_clean_build() {
    let dir = test_temp_dir("pkg-checks-dup-suppresses-unknown");
    let main_src = "+++\nlocale = \"en\"\n+++\n\n@ answer 'orders:list'\nfn a(signed limit) → signed { return limit }\n\n@ public\nfn run() {\n    let _ ? ← call 'missing:nope' (1)\n}\n";
    let other_src = "+++\nlocale = \"en\"\n+++\n\n@ answer 'orders:list'\nfn b(signed limit) → signed { return limit }\n";
    write_local_lib_package(&dir, &[("main", main_src), ("other", other_src)]);
    let main_path = dir.join("app").join("src").join("main.fab");
    let other_path = dir.join("app").join("src").join("other.fab");

    let Err(fresh_diags) = analyze_pkg(&dir) else {
        panic!("expected failure");
    };
    let app = app_package();
    let (main_facts, _, _) = summarize_single_module(
        &main_path,
        &app,
        RouteModuleOrigin::Local,
        vec!["main".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );
    let (other_facts, _, _) = summarize_single_module(
        &other_path,
        &app,
        RouteModuleOrigin::Local,
        vec!["other".to_owned()],
        Vec::new(),
        BTreeMap::new(),
    );

    let SummaryPackageCheckOutcome::Checked(result) =
        check_package_routes_from_summaries(&PackageCheckSummary {
            local_modules: vec![main_facts, other_facts],
            library_modules: Vec::new(),
            import_contracts: Vec::new(),
            declaration_summaries: Vec::new(),
        })
    else {
        panic!("expected Checked");
    };
    assert_eq!(result.diagnostics.len(), 1);
    assert_eq!(
        result.diagnostics[0].diagnostic_id,
        Some(DiagnosticId::AdRouteDuplicate)
    );
    assert_diagnostics_match_exactly(
        &result.diagnostics[0],
        find_diag(&fresh_diags, DiagnosticId::AdRouteDuplicate),
    );
    assert!(
        fresh_diags
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::UnknownCallRoute))
    );
}

#[test]
fn cli_mount_package_returns_fallback_required() {
    let dir = test_temp_dir("pkg-checks-cli-fallback");
    let jobs_src = "+++\nlocale = \"en\"\n+++\n\n@ command { name = \"run\" }\nfn run() args args → void {\n    print \"running\"\n}\n";
    let main_src = "+++\nlocale = \"en\"\n+++\n\nimport from \"./jobs\"\n\n@ cli { name = \"tool\" }\n@ commands \"jobs\" ex jobs\nmain args args {\n}\n";
    write_two_packages(&dir, &[], main_src);
    fs::write(dir.join("app").join("src").join("jobs.fab"), jobs_src).expect("write jobs");

    let (program, mut lib_cache) = analyze_pkg_with_cache(&dir).expect("cli package analyzes");
    let bundle =
        PackageCheckSummary::from_analyzed_program(&program, &app_package(), &mut lib_cache);
    let outcome = check_package_routes_from_summaries(&bundle);
    assert!(outcome.is_fallback());
    assert!(
        outcome.fallback_reasons().iter().any(|reason| {
            matches!(reason, PackageCheckFallbackReason::CliMountMetadata { .. })
        })
    );
}

#[test]
fn test_root_package_returns_fallback_required() {
    let dir = test_temp_dir("pkg-checks-test-root-fallback");
    let main_src = "+++\nlocale = \"en\"\n+++\n\n@ public\nfn helper() → signed { return 1 }\n\ntest \"basic\" {\n    assert helper() ≡ 1\n}\n\nmain {\n    print helper()\n}\n";
    write_two_packages(&dir, &[], main_src);

    let (program, mut lib_cache) = analyze_pkg_with_cache(&dir).expect("test package analyzes");
    let bundle =
        PackageCheckSummary::from_analyzed_program(&program, &app_package(), &mut lib_cache);
    let outcome = check_package_routes_from_summaries(&bundle);
    assert!(outcome.is_fallback());
    assert!(
        outcome.fallback_reasons().iter().any(|reason| {
            matches!(reason, PackageCheckFallbackReason::TestRootMetadata { .. })
        })
    );
}

#[test]
fn kernel_and_device_metadata_returns_fallback_required() {
    let kernel_source = "@ publica\n@ nucleum\nfunctio scale(f32 x) → f32 {\n    redde x\n}\n\n@ publica\nfunctio helper(f32 x) purus generis → f32 {\n    redde x\n}\n";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(radix_module::codegen::Target::HirRust),
    );
    let analysis = analyze_source(
        &session,
        "src/kernel.fab",
        kernel_source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract::default(),
        },
    )
    .expect("kernel analysis succeeds");
    let app = app_package();
    let module_id = LogicalModuleId::new(app, "src/kernel.fab").expect("module id");
    let ctx = ExportIdentityContext {
        provider: "package".to_owned(),
        package: Some("app".to_owned()),
        module_path: vec!["kernel".to_owned()],
    };
    let mut interface = extract_file_interface_with_identity(
        &analysis,
        &["scale".to_owned(), "helper".to_owned()],
        "src/kernel.fab",
        Some(&ctx),
    )
    .expect("extract kernel interface");
    interface.device_source_bodies = DeviceSourceBodies::from_producer(
        &interface,
        &analysis.hir,
        &analysis.types,
        &analysis.resolver,
        &analysis.interner,
        &analysis.kernel_eligibility,
    );
    assert!(interface.device_source_bodies.is_some());
    let summary =
        DeclarationSummary::from_file_interface(module_id.clone(), &interface).expect("summary");
    let facts = ModuleRouteFacts::from_declaration_summary(
        &summary,
        RouteModuleOrigin::Local,
        Some("app".to_owned()),
        Path::new("/tmp/app/src/kernel.fab"),
        vec!["kernel".to_owned()],
        None,
    )
    .with_route_provenance(&BTreeMap::new(), Vec::new());

    let outcome = check_package_routes_from_summaries(&PackageCheckSummary {
        local_modules: vec![facts],
        library_modules: Vec::new(),
        import_contracts: Vec::new(),
        declaration_summaries: vec![summary],
    });
    assert!(outcome.is_fallback());
    assert!(outcome.fallback_reasons().iter().any(|reason| {
        matches!(
            reason,
            PackageCheckFallbackReason::KernelOrDeviceMetadata { .. }
        )
    }));

    // Explicit KernelBody live-provider requirement also fails closed.
    let mut kernel_facts = ModuleRouteFacts {
        module: module_id,
        origin_kind: RouteModuleOrigin::Local,
        package_name: Some("app".to_owned()),
        source_path: "/tmp/app/src/kernel.fab".to_owned(),
        module_segments: vec!["kernel".to_owned()],
        expanded_library_paths: Vec::new(),
        definitions: MetadataPresence::Known(BTreeMap::new()),
        use_sites: MetadataPresence::Known(Vec::new()),
        unsupported: super::ModuleUnsupportedFlags {
            kernel_requirements: vec![LiveProviderRequirement::KernelBody {
                export_name: "matmul".to_owned(),
                channel: crate::ir_cache::SummaryBodyChannelState::Missing,
            }],
            ..super::ModuleUnsupportedFlags::default()
        },
    };
    kernel_facts.unsupported.has_nucleum_items = false;
    let outcome = check_package_routes_from_summaries(&PackageCheckSummary {
        local_modules: vec![kernel_facts],
        library_modules: Vec::new(),
        import_contracts: Vec::new(),
        declaration_summaries: Vec::new(),
    });
    assert!(outcome.fallback_reasons().iter().any(|reason| {
        matches!(
            reason,
            PackageCheckFallbackReason::KernelOrDeviceMetadata { .. }
        )
    }));
}

#[test]
fn summary_only_unavailable_missing_drift_and_unsupported_contracts_fail_closed() {
    let app = app_package();
    let module_id = LogicalModuleId::new(app.clone(), "src/main.fab").expect("module id");
    let route_export = SummaryRouteExport {
        route: "@demo/orders:list".to_owned(),
        handler: "list".to_owned(),
        opener: None,
        reply: None,
        error: None,
        kind: SummaryRouteHandlerKind::Sync,
        failable: false,
        external: false,
    };

    // 1. DeclarationSummary alone omits span and use sites -> fails closed.
    let mut iface = FileInterface::new();
    iface.routes.insert(
        "@demo/orders:list".to_owned(),
        radix_module::file_interface::RouteExport {
            route: "@demo/orders:list".to_owned(),
            handler: "list".to_owned(),
            opener: None,
            reply: None,
            error: None,
            kind: radix_module::file_interface::RouteHandlerKind::Sync,
            failable: false,
            external: false,
            span: radix_module::lexer::Span::new(0, 10),
        },
    );
    let summary = DeclarationSummary::from_file_interface(module_id.clone(), &iface).expect("sum");
    let summary_only = ModuleRouteFacts::from_declaration_summary(
        &summary,
        RouteModuleOrigin::Local,
        Some("app".to_owned()),
        Path::new("/tmp/app/src/main.fab"),
        vec!["main".to_owned()],
        None,
    );
    let outcome = check_package_routes_from_summaries(&PackageCheckSummary {
        local_modules: vec![summary_only],
        library_modules: Vec::new(),
        import_contracts: Vec::new(),
        declaration_summaries: Vec::new(),
    });
    assert!(
        outcome
            .fallback_reasons()
            .iter()
            .any(|r| matches!(r, PackageCheckFallbackReason::UnavailableRouteSpan { .. }))
    );
    assert!(outcome.fallback_reasons().iter().any(|r| matches!(
        r,
        PackageCheckFallbackReason::UnavailableRouteUseSites { .. }
    )));

    // 2. Unavailable definitions -> fails closed.
    let unavailable_defs = ModuleRouteFacts {
        module: module_id.clone(),
        origin_kind: RouteModuleOrigin::Local,
        package_name: Some("app".to_owned()),
        source_path: "/tmp/app/src/main.fab".to_owned(),
        module_segments: vec!["main".to_owned()],
        expanded_library_paths: Vec::new(),
        definitions: MetadataPresence::Unavailable,
        use_sites: MetadataPresence::Known(Vec::new()),
        unsupported: super::ModuleUnsupportedFlags::default(),
    };
    let outcome = check_package_routes_from_summaries(&PackageCheckSummary {
        local_modules: vec![unavailable_defs],
        library_modules: Vec::new(),
        import_contracts: Vec::new(),
        declaration_summaries: Vec::new(),
    });
    assert!(outcome.fallback_reasons().iter().any(|r| matches!(
        r,
        PackageCheckFallbackReason::UnavailableRouteDefinitions { .. }
    )));

    // 3. Missing library route facts + summary drift + invalid key mismatch.
    let bad_facts = ModuleRouteFacts {
        module: module_id.clone(),
        origin_kind: RouteModuleOrigin::Local,
        package_name: Some("app".to_owned()),
        source_path: "/tmp/app/src/main.fab".to_owned(),
        module_segments: vec!["main".to_owned()],
        expanded_library_paths: vec!["/tmp/libhome/shop/src/serve.fab".to_owned()],
        definitions: MetadataPresence::Known(BTreeMap::from([(
            "@demo/wrong:key".to_owned(),
            RouteDefinitionFact {
                export: route_export,
                visibility: RouteHandlerVisibility::Private,
                span: MetadataPresence::Known(RouteSpan::new(1, 5)),
            },
        )])),
        use_sites: MetadataPresence::Known(vec![RouteUseSiteFact {
            route: "@demo/orders:list".to_owned(),
            span: RouteSpan::new(1, 5),
        }]),
        unsupported: super::ModuleUnsupportedFlags::default(),
    };
    let outcome = check_package_routes_from_summaries(&PackageCheckSummary {
        local_modules: vec![bad_facts],
        library_modules: Vec::new(),
        import_contracts: Vec::new(),
        declaration_summaries: vec![summary],
    });
    assert!(outcome.fallback_reasons().iter().any(|r| matches!(
        r,
        PackageCheckFallbackReason::MissingLibraryRouteFacts { .. }
    )));
    assert!(
        outcome
            .fallback_reasons()
            .iter()
            .any(|r| matches!(r, PackageCheckFallbackReason::SummaryRouteDrift { .. }))
    );
    assert!(
        outcome
            .fallback_reasons()
            .iter()
            .any(|r| matches!(r, PackageCheckFallbackReason::InvalidModuleFacts { .. }))
    );

    // 4. Unsupported import contract + test-section contract -> fails closed.
    let unsupported_contract = ResolvedImportContract {
        schema_version: crate::ir_cache::IMPORT_CONTRACT_SCHEMA_VERSION,
        importer: module_id.clone(),
        eligibility: ImportContractEligibility::Unsupported {
            reasons: vec![UnsupportedSeamReason::CustomFrontmatterRoutes { count: 1 }],
        },
        is_test_section: true,
        namespace_bindings: BTreeMap::new(),
        selective_imports: Vec::new(),
        file_interface_slots: BTreeMap::new(),
        default_import_names: BTreeMap::new(),
        reexported_bindings: std::collections::BTreeSet::new(),
        template_mounts: BTreeMap::new(),
        implicit_console: None,
        test_self_import: None,
        shadow_probe_slots: BTreeMap::new(),
        digest: crate::ir_cache::Sha256Hex::of_bytes(b"test"),
    };
    let ok_facts = ModuleRouteFacts {
        module: module_id,
        origin_kind: RouteModuleOrigin::Local,
        package_name: Some("app".to_owned()),
        source_path: "/tmp/app/src/main.fab".to_owned(),
        module_segments: vec!["main".to_owned()],
        expanded_library_paths: Vec::new(),
        definitions: MetadataPresence::Known(BTreeMap::new()),
        use_sites: MetadataPresence::Known(Vec::new()),
        unsupported: super::ModuleUnsupportedFlags::default(),
    };
    let outcome = check_package_routes_from_summaries(&PackageCheckSummary {
        local_modules: vec![ok_facts],
        library_modules: Vec::new(),
        import_contracts: vec![unsupported_contract],
        declaration_summaries: Vec::new(),
    });
    assert!(outcome.fallback_reasons().iter().any(|r| matches!(
        r,
        PackageCheckFallbackReason::UnsupportedImportContract { .. }
    )));
    assert!(
        outcome
            .fallback_reasons()
            .iter()
            .any(|r| matches!(r, PackageCheckFallbackReason::TestRootMetadata { .. }))
    );
}
