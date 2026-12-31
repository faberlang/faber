//! ST2-2.2 clone seam: a cloned import closure links through the test-link
//! machinery and runs an imported call, without touching the original program.

use super::*;

#[test]
fn cloned_closure_links_and_runs_imported_call() {
    const CHILD: &str = "RADIX_PRAEFIXUM_CLONE_LINK_CHILD";
    const START: &str = "RADIX_PRAEFIXUM_CLONE_START\n";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::praefixum_clone_link_tests::cloned_closure_links_and_runs_imported_call",
                "--nocapture",
                "--quiet",
            ])
            .env(CHILD, "1")
            .output()
            .expect("spawn child test");
        assert!(
            output.status.success(),
            "child failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let lines: Vec<String> = stdout
            .split_once(START)
            .unwrap_or_else(|| panic!("missing marker:\n{stdout}"))
            .1
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(lines, vec!["12".to_owned()]);
        return;
    }
    let dir = crate::test_support::test_temp_dir("clone-link");
    let dir = dir.as_ref();
    fs::write(
        dir.join("consts.fab"),
        "@ public\nconst signed BASE = 5\n\n@ public\nfn seven() → signed { return 7 }\n",
    )
    .unwrap();
    fs::write(
        dir.join("main.fab"),
        "import from \"./consts\" consts\n\nfn pre() {\n    print consts.seven() + consts.BASE\n}\n\nmain {\n    print 0\n}\n",
    )
    .unwrap();
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default()
        .with_target((seams.executed_lane_target)(&Config::default(), dir).unwrap());
    let package = crate::analyze::analyze_package(&config, dir, &seams.analysis).unwrap();
    let (entry_id, entry_node) = package.node_by_path(&dir.join("main.fab")).unwrap();
    let (entry_id, entry_path) = (entry_id.clone(), entry_node.path.clone());
    let pre = entry_node
        .analysis
        .hir
        .items
        .iter()
        .find(|item| {
            matches!(&item.kind, HirItemKind::Function(f)
                if entry_node.analysis.interner.resolve(f.name) == "pre")
        })
        .map(|item| item.def_id)
        .unwrap();
    let closure = package.imports.local_closure(std::iter::once(&entry_id));
    let mut nodes: BTreeMap<ModuleId, AnalyzedProgramNode> = package
        .nodes
        .iter()
        .filter(|(id, _)| closure.contains(*id))
        .map(|(id, node)| (id.clone(), node.clone()))
        .collect();
    let synthetic = radix_module::hir::DefId(0x3FFF_FF00);
    let node = nodes.get_mut(&entry_id).unwrap();
    let mut item = node
        .analysis
        .hir
        .items
        .iter()
        .find(|i| i.def_id == pre)
        .unwrap()
        .clone();
    item.def_id = synthetic;
    item.id = radix_module::hir::HirId(9_999_999);
    node.analysis.hir.items.push(item);
    let eval = AnalyzedProgram {
        spec: package.spec.clone(),
        entry: Some(entry_id.clone()),
        roots: vec![entry_id],
        nodes,
        imports: package.imports.clone(),
        entry_frontmatter: None,
        diagnostics: Vec::new(),
        library_resolver: package.library_resolver.clone(),
        routes: Default::default(),
        device_mode: package.device_mode,
        keep_authored_constants: package.keep_authored_constants,
        locale_pack: package.locale_pack.clone(),
        carried_links: None,
    };
    let scope = TestPackageScope {
        remap_anchor: entry_path.clone(),
        functions: vec![(entry_path.clone(), synthetic)],
    };
    with_linked_test_package_lowered_mir(eval, &scope, &config, &seams, |lowered, ids| {
        let fn_id = ids[&(entry_path.clone(), synthetic)];
        // The analyzed program was not touched.
        let (_, original) = package.node_by_path(&dir.join("main.fab")).unwrap();
        assert!(
            original
                .analysis
                .hir
                .items
                .iter()
                .all(|item| item.def_id != synthetic)
        );
        faber_cli::package::register_clif_runtime();
        let runtime = radix_module::installed_clif_runtime().expect("linked CLIF runtime");
        let host_ops = radix_module::installed_clif_host_ops().expect("linked CLIF host ops");
        let program = radix_mir_clif::emit_jit_function(
            &lowered.validated,
            &lowered.interner,
            &runtime.symbols(),
            None,
            fn_id,
        )
        .expect("emit cloned closure JIT function");
        print!("{START}");
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let mut status = 0;
        // SAFETY: runtime and host_ops come from the same linked CLIF runtime.
        unsafe {
            (host_ops.run_with_arena)(Vec::new(), &mut |arena| {
                status = (program.incipit())(arena.cast_mut());
            });
        }
        let _ = std::io::Write::flush(&mut std::io::stdout());
        std::process::exit(status);
    })
    .unwrap();
}
