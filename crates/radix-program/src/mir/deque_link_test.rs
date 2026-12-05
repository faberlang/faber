//! Exercise Norma's generic deque through package linking and CPU JIT execution.
use super::*;

fn run_deque(body: &str, expected: &[&str]) {
    let dir = crate::test_support::test_temp_dir("norma-deque-link");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(dir.join("faber.toml"), "[package]\nname = \"deque-link\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n").unwrap();
    let entry = src.join("main.fab");
    fs::write(&entry, format!("+++\nlocale = \"en\"\n+++\nimport from \"norma:deque\" let deque\nmain {{\n{body}\n}}\n")).unwrap();
    let config = Config::default()
        .with_target(radix_module::codegen::Target::MirClif)
        .with_library_home(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib"));
    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let main_id = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.name.is_none()
                        && f.source.is_none()
                        && f.shader_stage.is_none()
                        && f.params.is_empty()
                })
                .unwrap()
                .id;
            let session = faber_cli::package::CaseDeviceSession::Cpu {
                input: dir.as_ref(),
                lowered,
                workers: None,
                deterministic_kernels: false,
                providers_none: false,
                partitions: std::num::NonZeroU32::MIN,
            };
            let mut executor = faber_cli::package::JitCaseExecutor::new(
                |_| Some(main_id),
                |entry| {
                    faber_cli::package::run_test_case(
                        &lowered.validated,
                        &lowered.interner,
                        entry,
                        &session,
                    )
                },
            );
            let case = proba::TestCase {
                def_id: radix_module::hir::DefId(0),
                name: "deque".to_owned(),
                suite_path: String::new(),
                span: radix_module::lexer::Span::default(),
                modifiers: Vec::new(),
            };
            let attempt = proba::CaseExecutor::run_attempt(
                &mut executor,
                &case,
                Some(std::time::Duration::from_secs(120)),
            );
            assert!(
                matches!(attempt.verdict, proba::AttemptVerdict::Completed),
                "{attempt:?}"
            );
            assert_eq!(attempt.stdout, expected);
        },
    )
    .expect("deque links");
}

#[test]
fn package_mir_norma_deque_links_and_executes() {
    run_deque(
        r#"
    mut deque.Deque<int> d ← deque.from_list<int>([1, 2])
    d.prepend(0)
    print d.to_list().length()
    print d.first()
    print d.last()
    mut deque.Deque<int> e ← deque.empty<int>()
    print e.to_list().length()
    print e.first()
    print d.pop_front()
    print d.pop_back()
    print d.pop_back()
    print d.pop_back()
"#,
        &["3", "0", "2", "0", "none", "0", "2", "1", "none"],
    );
}

#[test]
fn package_mir_norma_deque_string_rebalances() {
    run_deque(
        r#"
    mut deque.Deque<string> d ← deque.from_list<string>(["a", "b"])
    print d.pop_front()
    d.prepend("z")
    d.prepend("y")
    print d.to_list().first()
    print d.to_list().last()
    print d.pop_back()
    print d.pop_back()
    print d.pop_front()
    print d.pop_front()
"#,
        &["a", "y", "b", "b", "z", "y", "none"],
    );
}
