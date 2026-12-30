use super::{CliPlanningMode, MirConstant, MirOperand, MirRuntimeRecordValue};

#[test]
fn refined_point_import_requires_a_checked_span_mapping() {
    use radix_types::{SpaceAxisValue, SpacePredicateExpr, SpaceRef, Type, TypeTable};
    use std::collections::HashMap;
    let mut source = TypeTable::new();
    let point = source.point(SpaceRef::Refine {
        base: Box::new(SpaceRef::Named(radix_types::DefId(4100))),
        span: (7, 9),
    });
    let mut target = TypeTable::new();
    let foreign = SpacePredicateExpr::Value(SpaceAxisValue::Int(99));
    target.register_space_refinement((7, 9), foreign.clone());
    let nominal_map = HashMap::new();
    let def_remap = HashMap::new();
    let param_symbols = HashMap::new();
    let record_field_symbols = HashMap::new();
    let names = HashMap::new();
    let shared = HashMap::new();
    let flag = std::cell::Cell::new(false);
    let nominal = super::NominalImportContext {
        nominal_map: &nominal_map,
        def_remap: &def_remap,
        source_names: &names,
        shared_nominals: &shared,
        param_symbols: &param_symbols,
        record_field_symbols: &record_field_symbols,
        space_refinement_spans: None,
        unmapped_space_refinement: &flag,
    };
    let refused = super::import_semantic_type_with_nominal(
        &source,
        &mut target,
        point,
        &mut HashMap::new(),
        Some(&nominal),
    );
    assert!(
        flag.get(),
        "an unmapped source span must be refused by the caller"
    );
    assert!(matches!(target.get(refused), Type::Error));
    assert_eq!(target.space_refinement((7, 9)), Some(&foreign));

    flag.set(false);
    let spans = HashMap::from([((7, 9), (10, 12))]);
    let nominal = super::NominalImportContext {
        space_refinement_spans: Some(&spans),
        ..nominal
    };
    let imported = super::import_semantic_type_with_nominal(
        &source,
        &mut target,
        point,
        &mut HashMap::new(),
        Some(&nominal),
    );
    assert!(!flag.get());
    assert!(matches!(
        target.get(imported),
        Type::Point(SpaceRef::Refine { span: (10, 12), .. })
    ));
}

#[test]
fn generic_applied_arg_preserves_index_kind() {
    let mut types = radix_types::TypeTable::new();
    let base = types.intern(radix_types::Type::Param(radix_module::lexer::Symbol(10)));
    let size = types.intern_index(radix_types::IndexExpr::Literal(3));
    let applied = types.intern(radix_types::Type::Applied(
        base,
        vec![radix_types::AppliedArg::Size(size)],
    ));
    assert!(matches!(
        types.get(applied),
        radix_types::Type::Applied(_, args)
            if matches!(args.as_slice(), [radix_types::AppliedArg::Size(id)] if *id == size)
    ));
}

#[test]
fn import_semantic_type_preserves_nested_compound_shape() {
    let mut source = radix_types::TypeTable::new();
    let number = source.primitive(radix_types::Primitive::Int);
    let array = source.array(number);
    let tuple = source.tuple(vec![array, number]);
    let input = source.intervallum(tuple);

    let mut target = radix_types::TypeTable::new();
    let mut imported = std::collections::HashMap::new();
    let output =
        super::import_semantic_type_with_nominal(&source, &mut target, input, &mut imported, None);

    let number_target = target.primitive(radix_types::Primitive::Int);
    let array_target = target.ensure_array(number_target);
    let tuple_target = target.tuple(vec![array_target, number_target]);
    let intervallum_target = target.intervallum(tuple_target);
    assert_eq!(output, intervallum_target);

    // The second import of the same source id short-circuits through the cache.
    let again =
        super::import_semantic_type_with_nominal(&source, &mut target, input, &mut imported, None);
    assert_eq!(output, again);
}

// ── `--` ends option parsing (A-169) ───────────────────────────────────────
//
// The generated Rust parser and the retired LLVM host runtime both treated a bare
// `--` as end-of-options: it is dropped and everything after it is a
// positional. `faber run . -- ...` strips the first `--` itself, so the
// planner sees the second one.

fn run_cli_package(
    tag: &str,
    files: &[(&str, &str)],
    argumenta: &[&str],
) -> Result<Vec<String>, Vec<radix_module::diagnostics::Diagnostic>> {
    use crate::mir::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};

    let dir = crate::test_support::test_temp_dir(tag);
    for (name, source) in files {
        std::fs::write(dir.join(name), source).expect("write package file");
    }
    let args: Vec<String> = argumenta
        .iter()
        .map(|argument| (*argument).to_owned())
        .collect();
    let mut host = radix_mir_values::BufferHost::with_argumenta(args.clone());
    // Prepare first in-process so CLI/analysis errors return structured diagnostics directly.
    crate::mir::with_interpreted_bound_package_mir(
        &radix_module::driver::Config::default(),
        &dir,
        &mut host,
        &crate::test_support::test_mir_seams(),
        |_, _, _, _| Ok(()),
    )?;
    let out = run_package_clif_jit(&ClifPackageRequest::entry(dir.as_ref()).with_args(args));
    Ok(out.assert_ok().to_vec())
}

/// Diagnostic identity for failure context: diagnostic id, issue and named args.
fn diagnostic_identities(
    diagnostics: &[radix_module::diagnostics::Diagnostic],
) -> Vec<(
    Option<radix_module::diagnostics::DiagnosticId>,
    Option<&str>,
    Vec<(&'static str, &str)>,
)> {
    diagnostics
        .iter()
        .map(|diag| {
            let args = diag
                .args
                .iter()
                .map(|arg| (arg.name, arg.value.as_str()))
                .collect();
            (diag.diagnostic_id, diag.issue(), args)
        })
        .collect()
}

const OPTION_AND_OPERAND_MAIN: &str = r#"
@ cli "tool"
@ option verbose short "v" long "verbose" type bool
@ operand string name
main args args {
  print args.verbose
  print args.name
}
"#;

const OPERAND_ONLY_MAIN: &str = r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#;

#[test]
fn package_mir_cli_double_dash_ends_options_for_root_operand() {
    for (argumenta, expected) in [
        (vec!["--", "bob"], vec!["false", "bob"]),
        (vec!["--", "-x"], vec!["false", "-x"]),
        (vec!["-v", "--", "--verbose"], vec!["true", "--verbose"]),
    ] {
        let lines = run_cli_package(
            "cli-double-dash-root",
            &[("main.fab", OPTION_AND_OPERAND_MAIN)],
            &argumenta,
        )
        .unwrap_or_else(|diagnostics| {
            panic!(
                "`--` must end option parsing for {argumenta:?}, got {:?}",
                diagnostic_identities(&diagnostics)
            )
        });
        assert_eq!(lines, expected, "arguments {argumenta:?}");
    }
}

#[test]
fn package_mir_cli_double_dash_is_dropped_when_no_options_are_declared() {
    let lines = run_cli_package(
        "cli-double-dash-no-options",
        &[("main.fab", OPERAND_ONLY_MAIN)],
        &["--", "bob"],
    )
    .unwrap_or_else(|diagnostics| panic!("operand-only package must run, got {diagnostics:?}"));
    assert_eq!(lines, vec!["bob".to_owned()]);
}

#[test]
fn package_mir_cli_double_dash_ends_global_options_before_a_command() {
    let main = r#"
import from "./jobs" * as jobs

@ cli "tool"
@ option verbose long "verbose" type bool global
@ commands "jobs" ex jobs
main args args {}
"#;
    let jobs = r#"
@ command "run"
@ operand string name
fn run() args args {
  print args.name
}
"#;
    let lines = run_cli_package(
        "cli-double-dash-command",
        &[("main.fab", main), ("jobs.fab", jobs)],
        &["--verbose", "--", "jobs", "run", "Ian"],
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "`--` must end global option parsing, got {:?}",
            diagnostic_identities(&diagnostics)
        )
    });
    assert_eq!(lines, vec!["Ian".to_owned()]);
}

#[test]
fn package_mir_cli_double_dash_passes_dash_operand_to_a_mounted_command() {
    let main = r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#;
    let jobs = r#"
@ command "run"
@ operand string name
fn run() args args {
  print args.name
}
"#;
    let lines = run_cli_package(
        "cli-double-dash-command-operand",
        &[("main.fab", main), ("jobs.fab", jobs)],
        &["jobs", "run", "--", "-x"],
    )
    .unwrap_or_else(|diagnostics| panic!("mounted command must run, got {diagnostics:?}"));
    assert_eq!(lines, vec!["-x".to_owned()]);
}

/// Mounted command modules that construct imported library class constants
/// (`norma:console`'s `ConsoleOut {}`) must keep Construct DefIds aligned with
/// remapped aggregate types after the CLI record TypeId rewrite (need prior work
/// product `cli-mounted-*` E0470 wall).
#[test]
fn package_mir_cli_mounted_command_may_construct_imported_console_const() {
    let dir = crate::test_support::test_temp_dir("cli-mounted-console-const");
    std::fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write main");
    std::fs::write(
        dir.join("jobs.fab"),
        r#"
import from "norma:console"

@ command "run"
@ operand string name
fn run() args args {
  console.out ⇇ "§\n"(args.name)
}
"#,
    )
    .expect("write jobs");
    let lib_home = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let out = crate::mir::clif_harness_test::run_package_clif_jit(
        &crate::mir::clif_harness_test::ClifPackageRequest::entry(dir.as_ref())
            .with_library_home(lib_home)
            .with_args(vec!["jobs".to_owned(), "run".to_owned(), "Ian".to_owned()]),
    );
    assert_eq!(out.assert_ok(), &["Ian"]);
}

// ── byte CLI values ────────────────────────────────
//
// A `list<b8>` (the Latin spelling is `lista<b8>`) option or rest operand arrives
// on the package-MIR runner as the argument's UTF-8 byte list, not as text:
// the option field is `lista<b8>` and the rest field is a row list of those.
// The Rust emitter side of the same need is pinned in
// `radix-hir-rust::cli`.

const OCTETI_OPTION_MAIN: &str = r#"
@ cli "tool"
@ option payload long "payload" type list<b8>
main args args {
  let list<b8> payload ← args.payload coalesce |21|
  print payload.length()
}
"#;

#[test]
fn package_mir_cli_bytes_option_value_is_the_arguments_utf8_bytes() {
    let lines = run_cli_package(
        "cli-octeti-option",
        &[("main.fab", OCTETI_OPTION_MAIN)],
        &["--payload", "Az"],
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "octeti option must parse on the runner, got {:?}",
            diagnostic_identities(&diagnostics)
        )
    });
    assert_eq!(lines, vec!["2".to_owned()]);

    let lines = run_cli_package(
        "cli-octeti-option-default",
        &[("main.fab", OCTETI_OPTION_MAIN)],
        &[],
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "an omitted octeti option must take its default, got {:?}",
            diagnostic_identities(&diagnostics)
        )
    });
    assert_eq!(lines, vec!["1".to_owned()]);
}

const OCTETI_REST_OPERAND_MAIN: &str = r#"
@ cli "tool"
@ operand rest list<b8> data
main args args {
  print args.data.length()
  print args.data[0].length()
  print args.data[1].length()
}
"#;

#[test]
fn package_mir_cli_bytes_rest_operand_value_is_rows_of_utf8_bytes() {
    let lines = run_cli_package(
        "cli-octeti-rest",
        &[("main.fab", OCTETI_REST_OPERAND_MAIN)],
        &["Az", "Q"],
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "octeti rest operand must parse on the runner, got {:?}",
            diagnostic_identities(&diagnostics)
        )
    });
    assert_eq!(lines, vec!["2".to_owned(), "2".to_owned(), "1".to_owned()]);
}

#[test]
fn package_mir_cli_entry_and_command_may_share_a_binding_name() {
    let main = r#"
@ cli "tool"
@ option verbose long "verbose" type bool global
main args args {}

@ command "greet"
@ operand string name
fn greet() args args {
  print args.name
}
"#;
    let lines = run_cli_package(
        "cli-shared-binding-name",
        &[("main.fab", main)],
        &["greet", "Ian"],
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "entry and command records must each take their own fields, got {:?}",
            diagnostic_identities(&diagnostics)
        )
    });
    assert_eq!(lines, vec!["Ian".to_owned()]);
}

#[test]
fn package_mir_cli_entry_and_command_sharing_a_binding_name_keep_their_own_fields() {
    let main = r#"
@ cli "tool"
@ option verbose long "verbose" type bool global
main args args {
}

@ command "greet"
@ operand string nomen
fn greet() args args {
  print args.verbose
  print args.nomen
}
"#;
    let lines = run_cli_package(
        "cli-shared-args-binding",
        &[("main.fab", main)],
        &["--verbose", "greet", "Ian"],
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "entry and command sharing the `args` binding must keep their own record fields, got {:?}",
            diagnostic_identities(&diagnostics)
        )
    });
    assert_eq!(lines, vec!["true".to_owned(), "Ian".to_owned()]);
}

// ── dynamic CLI exit expressions ───────────────────────────
//
// Ruling Q-T8: `package_mir_cli_surface_unsupported` never fires for an exit
// expression on the runner. The entry tail lowered by the MIR entry pass
// evaluates the expression, so `exit code() + 1` reaches `Host::exit` with the
// evaluated value instead of planning refusing the surface.

const DYNAMIC_EXIT_EXPRESSION_MAIN: &str = r#"
fn code() → signed {
  return 5
}

@ cli "x"
main args a exit code() + 1 {
  print "cli"
}
"#;

#[test]
fn package_mir_cli_dynamic_exit_expression_runs() {
    let dir = crate::test_support::test_temp_dir("cli-dynamic-exit-expression");
    std::fs::write(dir.join("main.fab"), DYNAMIC_EXIT_EXPRESSION_MAIN).expect("write package file");
    let out = crate::mir::clif_harness_test::run_package_clif_jit(
        &crate::mir::clif_harness_test::ClifPackageRequest::entry(dir.as_ref()),
    );
    assert!(!out.prepare_failed, "compile failed: {}", out.stderr);
    assert_eq!(
        out.exit_code,
        Some(6),
        "a dynamic CLI exit expression must exit with 6, stderr:\n{}",
        out.stderr
    );
    assert_eq!(out.stdout_lines, vec!["cli".to_owned()]);
}

// ── `faber check --lower` plans a single-command root without argumenta ────
//
// The argv only exists at run time, so check planning must not require it: a
// required operand takes a typed placeholder and a rest operand an empty list.

#[test]
fn check_mode_plans_a_required_operand_without_argumenta() {
    let dir = crate::test_support::test_temp_dir("cli-check-mode-required-operand");
    std::fs::write(
        dir.join("main.fab"),
        r#"
@ cli "operandus-smoke"
@ operand string input description "Input path"
@ operand rest string files description "Extra files"
main args args {
}
"#,
    )
    .expect("write package file");
    let mut package = crate::analyze::analyze_package(
        &radix_module::driver::Config::default(),
        &dir,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze package");
    let plan = super::plan_cli_package(&mut package, &[], CliPlanningMode::Check).unwrap_or_else(
        |diagnostics| {
            panic!(
                "check planning must not require argumenta, got {:?}",
                diagnostic_identities(&diagnostics)
            )
        },
    );
    assert!(plan.uses_cli_runtime);
    let (path, records) = plan
        .entry_records
        .iter()
        .next()
        .expect("the entry root must plan one argument record");
    let fields = records
        .values()
        .next()
        .expect("the entry record type must hold its fields");
    let unit = package
        .nodes
        .values()
        .find(|node| &node.path == path)
        .expect("entry unit");
    let field = |name: &str| {
        fields
            .iter()
            .find(|field| unit.analysis.interner.resolve(field.name) == name)
            .unwrap_or_else(|| panic!("missing `{name}` field"))
    };
    assert!(
        matches!(
            &field("input").value,
            MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::String(_)))
        ),
        "a required text operand plans a typed placeholder, got {:?}",
        field("input").value
    );
    let MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::String(text))) =
        &field("input").value
    else {
        panic!("text placeholder")
    };
    assert_eq!(unit.analysis.interner.resolve(*text), "");
    assert!(
        matches!(
            &field("files").value,
            MirRuntimeRecordValue::Array { items, .. } if items.is_empty()
        ),
        "a rest operand plans an empty array, got {:?}",
        field("files").value
    );
}

#[test]
fn parsed_cli_plans_concrete_text_and_rejects_missing_operand() {
    let dir = crate::test_support::test_temp_dir("cli-parsed-concrete-text");
    std::fs::write(
        dir.join("main.fab"),
        r#"
@ cli "tool"
@ operand string input
main args args {}
"#,
    )
    .expect("write package file");
    let analyze = || {
        crate::analyze::analyze_package(
            &radix_module::driver::Config::default(),
            &dir,
            &crate::test_support::test_analysis_seams(),
        )
        .expect("analyze package")
    };
    let mut package = analyze();
    let plan = super::plan_cli_package(&mut package, &["Ada".to_owned()], CliPlanningMode::Parsed)
        .expect("parse supplied operand");
    let (path, records) = plan.entry_records.iter().next().expect("entry records");
    let unit = package
        .nodes
        .values()
        .find(|node| &node.path == path)
        .expect("entry unit");
    let fields = records.values().next().expect("record fields");
    let field = fields
        .iter()
        .find(|field| unit.analysis.interner.resolve(field.name) == "input")
        .expect("input field");
    let MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::String(text))) =
        &field.value
    else {
        panic!("expected text operand")
    };
    assert_eq!(unit.analysis.interner.resolve(*text), "Ada");
    let mut missing = analyze();
    assert!(super::plan_cli_package(&mut missing, &[], CliPlanningMode::Parsed).is_err());
}

// ── `faber check --lower` plans subcommand records without argumenta ───────
//
// A subcommand whose function takes no argument record must not be planned:
// the global option fields would otherwise trip the `CLI argument records`
// rejection for `version`, which has no args binding.

#[test]
fn check_mode_plans_subcommand_records_without_argumenta() {
    let dir = crate::test_support::test_temp_dir("cli-check-mode-subcommand-records");
    std::fs::write(
        dir.join("main.fab"),
        r#"
@ cli "exemplum"
@ option verbose short "v" long "verbose" type bool global description "Enable verbose output"
main args args {
}

@ command "greet"
@ operand string nomen description "Name to greet"
fn greet() args args → void {
  print "Salve, §!"(args.nomen)
}

@ command "version"
fn version() → void {
  print "exemplum v0.1.0"
}
"#,
    )
    .expect("write package file");
    let mut package = crate::analyze::analyze_package(
        &radix_module::driver::Config::default(),
        &dir,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze package");
    let plan = super::plan_cli_package(&mut package, &[], CliPlanningMode::Check).unwrap_or_else(
        |diagnostics| {
            panic!(
                "check planning must not require argumenta, got {:?}",
                diagnostic_identities(&diagnostics)
            )
        },
    );
    assert!(plan.uses_cli_runtime);
    assert!(
        plan.dispatch.is_none(),
        "check planning must not install a CLI dispatch entry"
    );

    let mut record_count = 0;
    let mut verbose_records = 0;
    let mut nomen_values = Vec::new();
    for (path, records) in &plan.entry_records {
        let unit = package
            .nodes
            .values()
            .find(|node| &node.path == path)
            .expect("entry record unit");
        for fields in records.values() {
            record_count += 1;
            let field = |name: &str| {
                fields
                    .iter()
                    .find(|field| unit.analysis.interner.resolve(field.name) == name)
            };
            if let Some(verbose) = field("verbose") {
                assert!(
                    matches!(
                        &verbose.value,
                        MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Bool(_)))
                    ),
                    "the global option fields carry a bool default, got {:?}",
                    verbose.value
                );
                verbose_records += 1;
            }
            if let Some(nomen) = field("nomen") {
                nomen_values.push(nomen);
            }
        }
    }
    assert_eq!(
        record_count, 2,
        "the entry root and `greet` plan records; `version` takes no record"
    );
    assert_eq!(
        verbose_records, 2,
        "both the entry root and `greet` carry the global option fields"
    );
    assert_eq!(nomen_values.len(), 1, "only `greet` declares `nomen`");
    assert!(
        matches!(
            &nomen_values[0].value,
            MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::String(_)))
        ),
        "a required text operand plans a typed placeholder, got {:?}",
        nomen_values[0].value
    );
}

// ── option parsing refusals and value shapes ───────────────────────────────

const VALUE_OPTION_MAIN: &str = r#"
@ cli "tool"
@ option verbose short "v" long "verbose" type bool
@ option name short "n" long "name" type string
main args args {
  print args.verbose
  print args.name coalesce "none"
}
"#;

fn surfaces(diagnostics: &[radix_module::diagnostics::Diagnostic]) -> Vec<&str> {
    diagnostics
        .iter()
        .flat_map(|diag| diag.args.iter())
        .filter(|arg| arg.name == "surface")
        .map(|arg| arg.value.as_str())
        .collect()
}

#[test]
fn extra_positionals_have_the_cli_surface_diagnostic() {
    for (tag, source, args) in [
        (
            "cli-extra-root",
            "@ cli \"tool\"\nmain args args {}",
            vec!["extra".to_owned()],
        ),
        (
            "cli-extra-operand",
            "@ cli \"tool\"\n@ operand string name\nmain args args {}",
            vec!["first".to_owned(), "extra".to_owned()],
        ),
    ] {
        let dir = crate::test_support::test_temp_dir(tag);
        std::fs::write(dir.join("main.fab"), source).expect("write package file");
        let mut package = crate::analyze::analyze_package(
            &radix_module::driver::Config::default(),
            &dir,
            &crate::test_support::test_analysis_seams(),
        )
        .expect("analyze package");
        let diagnostics =
            match super::plan_cli_package(&mut package, &args, CliPlanningMode::Parsed) {
                Err(diagnostics) => diagnostics,
                Ok(_) => panic!("extra positional must be refused"),
            };
        assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
        assert_eq!(diagnostics[0].issue(), Some("cli_argument_error"));
        assert!(
            diagnostics[0]
                .args
                .iter()
                .any(|arg| arg.name == "operand" && arg.value == "extra")
        );
        assert!(diagnostics[0].args.iter().any(|arg| arg.name == "usage"));
    }
}

#[test]
fn package_mir_cli_refuses_an_undeclared_option() {
    for argument in ["--nope", "-z"] {
        let diagnostics = run_cli_package(
            "cli-unknown-option",
            &[("main.fab", VALUE_OPTION_MAIN)],
            &[argument],
        )
        .expect_err("an undeclared option must be refused");
        assert_eq!(
            diagnostics[0].issue(),
            Some("cli_argument_error"),
            "{argument}"
        );
        assert!(
            diagnostics[0]
                .args
                .iter()
                .any(|arg| arg.name == "option" && arg.value == argument)
        );
        assert_eq!(diagnostics.len(), 1, "{argument}");
    }
}

#[test]
fn package_mir_cli_refuses_a_value_option_with_no_value() {
    for argument in ["--name", "-n"] {
        let diagnostics = run_cli_package(
            "cli-missing-option-value",
            &[("main.fab", VALUE_OPTION_MAIN)],
            &[argument],
        )
        .expect_err("a value option at the end of argv must be refused");
        assert_eq!(
            diagnostics[0].issue(),
            Some("cli_argument_error"),
            "{argument}"
        );
        assert!(
            diagnostics[0]
                .args
                .iter()
                .any(|arg| arg.name == "option" && arg.value == argument)
        );
    }
}

#[test]
fn package_mir_cli_accepts_inline_long_short_and_flag_option_forms() {
    for (argumenta, expected) in [
        (vec!["--name=Ian"], vec!["false", "Ian"]),
        (vec!["--name", "Ian"], vec!["false", "Ian"]),
        (vec!["-n", "Ian", "-v"], vec!["true", "Ian"]),
        (vec!["--verbose"], vec!["true", "none"]),
        (vec![], vec!["false", "none"]),
    ] {
        let lines = run_cli_package(
            "cli-option-forms",
            &[("main.fab", VALUE_OPTION_MAIN)],
            &argumenta,
        )
        .unwrap_or_else(|diagnostics| {
            panic!(
                "{argumenta:?} must parse, got {:?}",
                diagnostic_identities(&diagnostics)
            )
        });
        assert_eq!(lines, expected, "arguments {argumenta:?}");
    }
}

#[test]
fn package_mir_cli_refuses_an_unmatched_command() {
    let main = r#"
@ cli "tool"
main args args {}

@ command "greet"
fn greet() args args {
  print "hi"
}
"#;
    let diagnostics = run_cli_package("cli-unmatched-command", &[("main.fab", main)], &["nope"])
        .expect_err("an unknown command must be refused");
    // Command matching refuses without a surface-unsupported diagnostic: the
    // argv is wrong, not the declared CLI shape.
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
    assert!(surfaces(&diagnostics).is_empty(), "{diagnostics:?}");
}

#[test]
fn package_mir_cli_refuses_an_exit_expression_in_subcommand_mode() {
    let main = r#"
@ cli "tool"
main args args exit 2 {}

@ command "greet"
fn greet() args args {
  print "hi"
}
"#;
    let diagnostics = run_cli_package("cli-subcommand-exit", &[("main.fab", main)], &[])
        .expect_err("an exit expression cannot be dispatched with commands");
    assert_eq!(
        diagnostics[0].diagnostic_id,
        Some(radix_module::diagnostics::DiagnosticId::PackageFeatureNotYet),
        "{diagnostics:?}"
    );
    assert_eq!(
        surfaces(&diagnostics),
        ["CLI exit expressions"],
        "{diagnostics:?}"
    );
}

// ── type import across tables ──────────────────────────────────────────────

#[test]
fn import_semantic_type_preserves_bounded_and_map_shapes() {
    use radix_types::{IndexExpr, Primitive, Type, TypeTable};
    let mut source = TypeTable::new();
    let number = source.primitive(Primitive::Int);
    let cap = source.intern_index(IndexExpr::Literal(4));
    let inputs = [
        source.bounded_array(number, cap),
        source.bounded_queue(number, cap),
        source.bounded_stack(number, cap),
        source.bounded_textus(cap),
        source.bounded_ascii(cap),
        source.bounded_octeti(cap),
        source.map(number, number),
    ];

    let mut target = TypeTable::new();
    let mut imported = std::collections::HashMap::new();
    let outputs: Vec<_> = inputs
        .iter()
        .map(|&input| {
            super::import_semantic_type_with_nominal(
                &source,
                &mut target,
                input,
                &mut imported,
                None,
            )
        })
        .collect();

    let number = target.primitive(Primitive::Int);
    let literal_four = |target: &TypeTable, cap| target.get_index(cap) == &IndexExpr::Literal(4);
    let shapes: Vec<_> = outputs
        .iter()
        .map(|&id| match target.get(id).clone() {
            Type::BoundedArray { element, capacity }
            | Type::BoundedQueue { element, capacity }
            | Type::BoundedStack { element, capacity } => {
                element == number && literal_four(&target, capacity)
            }
            Type::BoundedString { capacity }
            | Type::BoundedAscii { capacity }
            | Type::BoundedBytes { capacity } => literal_four(&target, capacity),
            Type::Map(key, value) => key == number && value == number,
            other => panic!("unexpected imported shape {other:?}"),
        })
        .collect();
    assert_eq!(shapes, [true; 7]);
    // Each source shape keeps its own constructor.
    let kinds: Vec<_> = outputs
        .iter()
        .map(|&id| std::mem::discriminant(target.get(id)))
        .collect();
    assert_eq!(
        kinds.iter().collect::<std::collections::HashSet<_>>().len(),
        7
    );
}

#[test]
fn native_process_plans_a_subcommand_dispatcher_without_argumenta() {
    let dir = crate::test_support::test_temp_dir("cli-native-process-subcommand-dispatch");
    std::fs::write(
        dir.join("main.fab"),
        r#"
@ command "greet"
@ alias "g"
@ operand { type = string, binding = nomen, description = "Name to greet" }
fn greet() args args → void {
}

@ command "version"
fn version() → void {
}

@ cli "exemplum"
@ option verbose short "v" long "verbose" type bool global description "Enable verbose output"
main args args {
}
"#,
    )
    .expect("write package file");
    let seams = crate::test_support::test_mir_seams();
    let switches = crate::mir::driver::with_prepared_package_mir_with_cli_mode(
        &radix_module::driver::Config::default(),
        &dir,
        &[],
        CliPlanningMode::NativeProcess,
        &seams,
        |_, lowered| {
            let program = lowered.validated.program();
            Ok(program
                .functions
                .iter()
                .filter(|function| function.name.is_none())
                .flat_map(|function| &function.blocks)
                .filter_map(|block| match &block.terminator.kind {
                    radix_mir::MirTerminatorKind::Switch { cases, .. } => Some(cases.len()),
                    _ => None,
                })
                .map(|cases| format!("switch over {cases} commands"))
                .collect::<Vec<_>>())
        },
    )
    .expect("native process planning lowers a dispatcher");
    assert_eq!(switches, ["switch over 2 commands"]);
}
