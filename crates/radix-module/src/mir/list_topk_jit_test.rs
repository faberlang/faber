//! Source-to-JIT regression for stable list top-k.
//! The isolated fixture derives its top-k cases from list-topk-argsort-en,
//! removing argsort so that its unrelated CLIF support is not required.

#[test]
fn list_topk_corpus_runs_on_clif_jit() {
    let fixture = include_str!("../../../../corpus/behavior/list-topk-jit-en/main.fab");
    let body = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    let body = body
        .lines()
        .filter(|line| !line.contains("norma:console") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    let pairs = [
        "values, positions",
        "small, small_positions",
        "all, all_positions",
        "asc_all, asc_all_positions",
        "none_values, none_positions",
        "asc_none, asc_none_positions",
        "empty_values, empty_positions",
        "xs, positions",
    ];
    faber_cli::package::register_clif_runtime();
    let host = crate::installed_clif_host_ops().unwrap();
    let runtime = crate::installed_clif_runtime().unwrap().symbols();
    let xs = [30_i64, 10, 20, 10];
    for (case, pair) in pairs.iter().enumerate() {
        let body = body
            .replace("main {", "fn probe() → tuple<list<signed>, list<signed>> {")
            .replace("\n}", &format!("\n    return [{pair}]\n}}\nmain {{}}"));
        let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
        let session = crate::Session::new(
            crate::Config::default()
                .with_target(crate::Target::MirClif)
                .with_dev_locale_root(),
        );
        let unit =
            crate::driver::analyze_source(&session, "topk.fab", &source, crate::driver::AnalyzeRequest::default())
                .expect("analysis");
        let lowered =
            crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
                .expect("MIR lowering");
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| {
                f.name
                    .is_some_and(|name| lowered.interner.resolve(name) == "probe")
            })
            .unwrap();
        let image = radix_mir_clif::emit_jit_value(&lowered.validated, &lowered.interner, &runtime, function.id)
            .expect("JIT must not decline");
        let mut actual = Vec::new();
        // SAFETY: the image and readers share the registered runtime and arena.
        unsafe {
            (host.run_with_arena)(Vec::new(), &mut |arena| {
                let mut cell = [0_i64; 2];
                assert_eq!((image.value_entry())(arena, cell.as_mut_ptr()), 0);
                let tuple = (host.list_cells)(cell[1] as *const _);
                actual = tuple
                    .into_iter()
                    .map(|(_, bits)| {
                        (host.list_cells)(bits as *const _)
                            .into_iter()
                            .map(|(_, bits)| bits)
                            .collect::<Vec<_>>()
                    })
                    .collect();
            });
        }
        let mut order: Vec<usize> = if case == 6 { vec![] } else { (0..xs.len()).collect() };
        order.sort_by(|&a, &b| {
            if [1, 3, 5].contains(&case) {
                xs[a].cmp(&xs[b])
            } else {
                xs[b].cmp(&xs[a])
            }
        });
        order.truncate([2, 2, 9, 9, 0, 0, 3, 2][case].min(order.len()));
        let values = if case == 7 {
            xs.to_vec()
        } else {
            order.iter().map(|&i| xs[i]).collect::<Vec<_>>()
        };
        let indices = order.iter().map(|&i| i as i64).collect::<Vec<_>>();
        assert_eq!(actual, vec![values, indices], "case {case}");
    }
}

#[test]
fn list_topk_negative_count_traps_on_clif_jit() {
    const CHILD: &str = "RADIX_TOPK_NEGATIVE_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let fixture = include_str!("../../../../corpus/behavior/list-topk-negative-count-en/main.fab");
        let body = fixture.split_once("+++ faber\n").unwrap().1;
        let body = body
            .lines()
            .filter(|line| !line.contains("norma:console") && !line.contains("console.out"))
            .collect::<Vec<_>>()
            .join("\n");
        let body = body
            .replace("main {", "fn probe() → tuple<list<signed>, list<signed>> {")
            .replace("\n}", "\n    return [values, indices]\n}\nmain {}");
        let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
        faber_cli::package::register_clif_runtime();
        let host = crate::installed_clif_host_ops().unwrap();
        let runtime = crate::installed_clif_runtime().unwrap().symbols();
        let session = crate::Session::new(
            crate::Config::default()
                .with_target(crate::Target::MirClif)
                .with_dev_locale_root(),
        );
        let unit =
            crate::driver::analyze_source(&session, "negative.fab", &source, crate::driver::AnalyzeRequest::default())
                .expect("analysis");
        let lowered =
            crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
                .expect("MIR lowering");
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| {
                f.name
                    .is_some_and(|name| lowered.interner.resolve(name) == "probe")
            })
            .unwrap();
        let image =
            radix_mir_clif::emit_jit_value(&lowered.validated, &lowered.interner, &runtime, function.id).expect("JIT");
        // SAFETY: the image and arena share the linked runtime.
        unsafe {
            (host.run_with_arena)(Vec::new(), &mut |arena| {
                let mut cell = [0_i64; 2];
                (image.value_entry())(arena, cell.as_mut_ptr());
            });
        }
        panic!("negative topk returned");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::list_topk_jit_test::list_topk_negative_count_traps_on_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("topk count must be non-negative"),
        "{:?}",
        output
    );
}
