//! Package-level qualification tests for host-vs-device float helper specialization.

use std::path::Path;

use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;
use radix_module::hir::visit::{HirVisitor, walk_expr};
use radix_module::hir::{HirExpression, HirExpressionKind, HirItemKind};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};
use radix_types::NumericWidth;

use crate::analyze::{AnalysisSeams, analyze_package};
use crate::discovery::PackageSpec;
use crate::library::LibraryResolver;
use crate::qualify::qualify_program;

fn test_seams() -> AnalysisSeams {
    fn locale_loader(
        _input: &Path,
        _locale: Option<&str>,
    ) -> Result<Option<LocalePack>, Box<Diagnostic>> {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en"))
            .expect("load English locale pack");
        Ok(Some(pack))
    }
    fn accept_manifest(_spec: &PackageSpec) -> Result<(), Box<Diagnostic>> {
        Ok(())
    }
    fn empty_resolver(
        _config: &Config,
        _package_root: &Path,
    ) -> Result<LibraryResolver, Vec<Diagnostic>> {
        Ok(LibraryResolver::with_optional_home(None))
    }
    AnalysisSeams {
        locale_loader,
        manifest_validator: accept_manifest,
        resolver_for_package: empty_resolver,
    }
}

fn binary_widths(analysis: &radix_module::driver::AnalyzedModule, name: &str) -> Vec<NumericWidth> {
    struct Widths<'a> {
        types: &'a radix_module::semantic::TypeTable,
        out: Vec<NumericWidth>,
    }
    impl HirVisitor for Widths<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Binary(..))
                && let Some(width) = expr
                    .ty
                    .and_then(|ty| radix_types::effective_width(self.types, ty))
            {
                self.out.push(width);
            }
            walk_expr(self, expr);
        }
    }
    let func = analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if analysis.interner.resolve(f.name) == name => {
                Some(f.as_ref())
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing function `{name}`"));
    let mut visitor = Widths {
        types: &analysis.types,
        out: Vec::new(),
    };
    visitor.visit_function(func);
    visitor.out
}

#[test]
fn multi_module_package_specializes_exported_dual_helper_for_host_and_kernel() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"dual_pkg\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    std::fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
    std::fs::write(
        dir.path().join("src/lib.fab"),
        r#"@ public
fn shared(f32 hi) → f32 ∴ (hi * hi) / hi
fn kernel_only(f32 hi) → f32 ∴ (hi * hi) / hi
@ public
kernel k(tf32[1] xs, mut tf32[1] o) → void {
    for from xs at [i] thread lane let x { o[[i]] ← shared(x) + kernel_only(x) }
}
"#,
    )
    .expect("write lib.fab");
    std::fs::write(
        dir.path().join("src/main.fab"),
        r#"import from "./lib" lib
main {
    let f32 hi ← 1.0e20
    let f32 ? ← lib.shared(hi)
    let tf32[1] xs ↤ [hi]
    mut tf32[1] o ← tf32[1] {}
    lib.k(xs, mut o)
}
"#,
    )
    .expect("write main.fab");

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack");
    let neutral = Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack(pack.clone());
    let mut program = analyze_package(&neutral, &dir.path().join("src/main.fab"), &test_seams())
        .expect("analyze package");
    assert!(
        program.diagnostics.iter().all(|d| !d.is_error()),
        "package diagnostics: {:?}",
        program.diagnostics
    );

    let clif = Config::default()
        .with_target(Target::MirClif)
        .with_locale_pack(pack);
    qualify_program(&mut program, &clif).expect("qualify package");

    let lib_path = dir
        .path()
        .join("src/lib.fab")
        .canonicalize()
        .expect("lib path");
    let (_, lib_node) = program
        .nodes
        .iter()
        .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&lib_path))
        .expect("lib module node");
    let lib = &lib_node.analysis;

    assert_eq!(
        binary_widths(lib, "shared"),
        vec![NumericWidth::F64, NumericWidth::F64],
        "exported host helper in provider module must widen to f64"
    );
    assert_eq!(
        binary_widths(lib, "shared__device"),
        vec![NumericWidth::F32, NumericWidth::F32],
        "device specialization in provider module must keep per-op f32 rounding"
    );
    assert_eq!(
        binary_widths(lib, "kernel_only"),
        vec![NumericWidth::F32, NumericWidth::F32],
        "private kernel-only helper in provider module must keep per-op f32 rounding"
    );
    assert!(
        !lib.hir.items.iter().any(|item| matches!(
            &item.kind,
            HirItemKind::Function(f) if lib.interner.resolve(f.name) == "kernel_only__device"
        )),
        "private kernel-only helper must not be cloned"
    );
}

fn collect_imported_calls(
    analysis: &radix_module::driver::AnalyzedModule,
) -> (Vec<String>, Vec<String>) {
    use radix_module::hir::visit::walk_block;
    struct Scan<'a> {
        active: bool,
        interner: &'a radix_module::lexer::Interner,
        selective_names: handroll::FxHashMap<radix_module::hir::DefId, String>,
        host_calls: Vec<String>,
        device_calls: Vec<String>,
    }
    impl HirVisitor for Scan<'_> {
        fn visit_block(&mut self, block: &radix_module::hir::HirBlock) {
            let before = self.active;
            if block
                .breakable
                .is_some_and(radix_module::hir::HirBreakableKind::is_eligibility_region)
            {
                self.active = true;
            }
            walk_block(self, block);
            self.active = before;
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Block(block) | HirExpressionKind::Loop(block)
                    if block.breakable.is_some_and(
                        radix_module::hir::HirBreakableKind::is_eligibility_region,
                    ) =>
                {
                    let before = self.active;
                    self.active = true;
                    self.visit_block(block);
                    self.active = before;
                    return;
                }
                HirExpressionKind::MethodCall(_, member, _, _, _) => {
                    let name = self.interner.resolve(*member).to_owned();
                    if self.active {
                        self.device_calls.push(name);
                    } else {
                        self.host_calls.push(name);
                    }
                }
                HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
                    HirExpressionKind::Field(_, member) => {
                        let name = self.interner.resolve(*member).to_owned();
                        if self.active {
                            self.device_calls.push(name);
                        } else {
                            self.host_calls.push(name);
                        }
                    }
                    HirExpressionKind::Path(def_id) => {
                        if let Some(name) = self.selective_names.get(def_id) {
                            if self.active {
                                self.device_calls.push(name.clone());
                            } else {
                                self.host_calls.push(name.clone());
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut selective_names = handroll::FxHashMap::default();
    for item in &analysis.hir.items {
        if let HirItemKind::Import(import) = &item.kind
            && import.selective
        {
            for entry in &import.items {
                selective_names.insert(
                    entry.def_id,
                    analysis.interner.resolve(entry.name).to_owned(),
                );
            }
        }
    }
    let mut scan = Scan {
        active: false,
        interner: &analysis.interner,
        selective_names,
        host_calls: Vec::new(),
        device_calls: Vec::new(),
    };
    if let Some(entry) = &analysis.hir.entry {
        scan.visit_block(entry);
    }
    (scan.host_calls, scan.device_calls)
}

#[test]
fn imported_helper_called_from_both_host_and_eligible_region_specializes_and_lowers_to_mir() {
    for (label, main_source) in [
        (
            "namespace import",
            r#"import from "./lib" lib
main {
    let f32 hi ← 1.0e20
    let f32 ? ← lib.shared(hi)
    do eligible {
        let f32 ? ← lib.shared(hi)
        let f32 ? ← lib.dev_only(hi)
    }
}
"#,
        ),
        (
            "selective import",
            r#"import from "./lib" let { shared, dev_only }
main {
    let f32 hi ← 1.0e20
    let f32 ? ← shared(hi)
    do eligible {
        let f32 ? ← shared(hi)
        let f32 ? ← dev_only(hi)
    }
}
"#,
        ),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("faber.toml"),
            "[package]\nname = \"cross_dual\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n[locale]\nlocale = \"en\"\n",
        )
        .expect("write manifest");
        std::fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
        std::fs::write(
            dir.path().join("src/lib.fab"),
            r#"@ public
fn shared(f32 hi) → f32 ∴ (hi * hi) / hi
@ public
fn dev_only(f32 hi) → f32 ∴ (hi * hi) / hi
"#,
        )
        .expect("write lib.fab");
        std::fs::write(dir.path().join("src/main.fab"), main_source).expect("write main.fab");

        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack");
        let neutral = Config::default()
            .with_target(Target::HirFhir)
            .with_locale_pack(pack.clone());
        let mut qualified =
            analyze_package(&neutral, &dir.path().join("src/main.fab"), &test_seams())
                .expect("analyze package");
        assert!(
            qualified.diagnostics.iter().all(|d| !d.is_error()),
            "{label}: package diagnostics: {:?}",
            qualified.diagnostics
        );

        let clif = Config::default()
            .with_target(Target::MirClif)
            .with_locale_pack(pack);
        qualify_program(&mut qualified, &clif).expect("qualify package");

        let lib_path = dir.path().join("src/lib.fab").canonicalize().expect("lib");
        let main_path = dir
            .path()
            .join("src/main.fab")
            .canonicalize()
            .expect("main");
        let (_, lib_node) = qualified
            .nodes
            .iter()
            .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&lib_path))
            .expect("lib node");
        let (_, main_node) = qualified
            .nodes
            .iter()
            .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&main_path))
            .expect("main node");

        assert_eq!(
            binary_widths(&lib_node.analysis, "shared"),
            vec![NumericWidth::F64, NumericWidth::F64],
            "{label}: exported host `shared` must widen to f64"
        );
        assert_eq!(
            binary_widths(&lib_node.analysis, "shared__device"),
            vec![NumericWidth::F32, NumericWidth::F32],
            "{label}: exported device `shared__device` must keep per-op f32"
        );
        assert!(
            lib_node
                .file_interface
                .exports
                .contains_key("shared__device"),
            "{label}: provider file_interface must export shared__device"
        );
        assert_eq!(
            binary_widths(&lib_node.analysis, "dev_only"),
            vec![NumericWidth::F32, NumericWidth::F32],
            "{label}: device-only imported helper must keep per-op f32 without cloning"
        );
        assert!(
            !lib_node.analysis.hir.items.iter().any(|item| matches!(
                &item.kind,
                HirItemKind::Function(f) if lib_node.analysis.interner.resolve(f.name) == "dev_only__device"
            )),
            "{label}: device-only imported helper must not be cloned"
        );

        let (host_calls, device_calls) = collect_imported_calls(&main_node.analysis);
        assert_eq!(
            host_calls,
            vec!["shared".to_owned()],
            "{label}: host main must call widened `shared`"
        );
        assert_eq!(
            device_calls,
            vec!["shared__device".to_owned(), "dev_only".to_owned()],
            "{label}: device region must call `shared__device` and `dev_only`"
        );

        // Re-qualification must be idempotent.
        let lib_before = lib_node.analysis.hir.clone();
        let main_before = main_node.analysis.hir.clone();
        qualify_program(&mut qualified, &clif).expect("requalify package");
        let (_, lib_after) = qualified
            .nodes
            .iter()
            .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&lib_path))
            .expect("lib node");
        let (_, main_after) = qualified
            .nodes
            .iter()
            .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&main_path))
            .expect("main node");
        assert_eq!(
            lib_after.analysis.hir, lib_before,
            "{label}: lib idempotent"
        );
        assert_eq!(
            main_after.analysis.hir, main_before,
            "{label}: main idempotent"
        );

        // Full linked MIR lowering and validation must succeed.
        #[cfg(feature = "package-mir")]
        crate::mir::with_check_lowered_package_mir(
            &clif,
            &dir.path().join("src/main.fab"),
            &crate::test_support::test_mir_seams(),
            |lowered| {
                let names: Vec<String> = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .filter_map(|f| f.name.map(|n| lowered.interner.resolve(n).to_owned()))
                    .collect();
                assert!(
                    names.iter().any(|n| n == "shared")
                        && names.iter().any(|n| n == "shared__device"),
                    "{label}: linked MIR must carry both shared and shared__device: {names:?}"
                );
            },
        )
        .unwrap_or_else(|errors| panic!("{label}: linked MIR lowering failed: {errors:?}"));
    }
}

#[test]
fn multi_hop_cross_module_dual_helper_chain_specializes_relay_and_leaf() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"hop_dual\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    std::fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
    std::fs::write(
        dir.path().join("src/leaf.fab"),
        "@ public\nfn shared(f32 hi) → f32 ∴ (hi * hi) / hi\n",
    )
    .expect("write leaf.fab");
    std::fs::write(
        dir.path().join("src/mid.fab"),
        "import from \"./leaf\" leaf\n@ public\nfn relay(f32 hi) → f32 ∴ leaf.shared(hi)\n",
    )
    .expect("write mid.fab");
    std::fs::write(
        dir.path().join("src/main.fab"),
        r#"import from "./mid" mid
main {
    let f32 hi ← 1.0e20
    let f32 ? ← mid.relay(hi)
    do eligible {
        let f32 ? ← mid.relay(hi)
    }
}
"#,
    )
    .expect("write main.fab");

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack");
    let neutral = Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack(pack.clone());
    let mut qualified = analyze_package(&neutral, &dir.path().join("src/main.fab"), &test_seams())
        .expect("analyze package");
    let clif = Config::default()
        .with_target(Target::MirClif)
        .with_locale_pack(pack);
    qualify_program(&mut qualified, &clif).expect("qualify package");

    let leaf_path = dir
        .path()
        .join("src/leaf.fab")
        .canonicalize()
        .expect("leaf");
    let mid_path = dir.path().join("src/mid.fab").canonicalize().expect("mid");
    let main_path = dir
        .path()
        .join("src/main.fab")
        .canonicalize()
        .expect("main");

    let (_, leaf_node) = qualified
        .nodes
        .iter()
        .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&leaf_path))
        .expect("leaf node");
    let (_, mid_node) = qualified
        .nodes
        .iter()
        .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&mid_path))
        .expect("mid node");
    let (_, main_node) = qualified
        .nodes
        .iter()
        .find(|(_, node)| node.path.canonicalize().ok().as_ref() == Some(&main_path))
        .expect("main node");

    assert_eq!(
        binary_widths(&leaf_node.analysis, "shared"),
        vec![NumericWidth::F64, NumericWidth::F64]
    );
    assert_eq!(
        binary_widths(&leaf_node.analysis, "shared__device"),
        vec![NumericWidth::F32, NumericWidth::F32]
    );
    let method_calls_in_fn = |analysis: &radix_module::driver::AnalyzedModule, fn_name: &str| {
        struct Calls<'a> {
            interner: &'a radix_module::lexer::Interner,
            out: Vec<String>,
        }
        impl HirVisitor for Calls<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                match &expr.kind {
                    HirExpressionKind::MethodCall(_, member, _, _, _) => {
                        self.out.push(self.interner.resolve(*member).to_owned());
                    }
                    HirExpressionKind::Call(callee, _, _, _) => {
                        if let HirExpressionKind::Field(_, member) = &callee.kind {
                            self.out.push(self.interner.resolve(*member).to_owned());
                        }
                    }
                    _ => {}
                }
                walk_expr(self, expr);
            }
        }
        let func = analysis
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if analysis.interner.resolve(f.name) == fn_name => {
                    Some(f.as_ref())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing function {fn_name}"));
        let mut scan = Calls {
            interner: &analysis.interner,
            out: Vec::new(),
        };
        scan.visit_function(func);
        scan.out
    };
    assert_eq!(
        method_calls_in_fn(&mid_node.analysis, "relay"),
        vec!["shared".to_owned()],
        "host relay must keep calling widened leaf.shared"
    );
    assert_eq!(
        method_calls_in_fn(&mid_node.analysis, "relay__device"),
        vec!["shared__device".to_owned()],
        "device relay__device must call leaf.shared__device"
    );
    let (host_calls, device_calls) = collect_imported_calls(&main_node.analysis);
    assert_eq!(host_calls, vec!["relay".to_owned()]);
    assert_eq!(device_calls, vec!["relay__device".to_owned()]);

    #[cfg(feature = "package-mir")]
    crate::mir::with_check_lowered_package_mir(
        &clif,
        &dir.path().join("src/main.fab"),
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let names: Vec<String> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|f| f.name.map(|n| lowered.interner.resolve(n).to_owned()))
                .collect();
            for expected in ["shared", "shared__device", "relay", "relay__device"] {
                assert!(
                    names.iter().any(|n| n == expected),
                    "linked MIR missing {expected}: {names:?}"
                );
            }
        },
    )
    .unwrap_or_else(|errors| panic!("multi-hop linked MIR lowering failed: {errors:?}"));
}
