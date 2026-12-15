#![cfg(feature = "private-tests")]
#![cfg(feature = "mir-clif")]

//! Source-to-CLIF regressions for intersection-valued maps.

use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix_module::{ClifEngine, Output, Target};
use std::io::Write;

fn compile_clif(source: &str) -> radix_module::CompileResult {
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
    );
    compile(&session, "intersection.fab", source, ModuleCompileRequest::default())
}

#[test]
fn opaque_intersection_maps_execute_through_jit() {
    const CHILD: &str = "CLIF_INTERSECTION_MAP_CHILD";
    let cases = [
        (
            "direct",
            include_str!("../../../corpus/behavior/generic-call/concrete-intersection-in-map/main.fab"),
            "ok\n",
        ),
        (
            "forwarded",
            include_str!("../../../corpus/behavior/generic-call/forwarded-intersection-in-map/main.fab"),
            "forwarded\n",
        ),
    ];
    if let Ok(selected) = std::env::var(CHILD) {
        let (_, source, _) = cases.iter().find(|(name, _, _)| *name == selected).unwrap();
        let result = compile_clif(source);
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        assert!(output.program.has_entry());
        println!("PROGRAM_START");
        std::io::stdout().flush().unwrap();
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    for (name, _, expected) in cases {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "intersection_map_test::opaque_intersection_maps_execute_through_jit",
                "--nocapture",
            ])
            .env(CHILD, name)
            .output()
            .unwrap();
        assert!(child.status.success(), "{name}: {child:?}");
        let stdout = String::from_utf8(child.stdout).unwrap();
        let (_, actual) = stdout
            .split_once("PROGRAM_START\n")
            .expect("child ran the program");
        assert_eq!(actual, expected, "{name}");
    }
}

fn assert_refused(source: &str, slug: &str) {
    let result = compile_clif(source);
    assert!(result.output.is_none(), "intersection unexpectedly admitted");
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == slug)
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn materialized_intersection_is_refused() {
    assert_refused(
        include_str!("intersection_map_fixtures/materialized_intersection.fab"),
        "clif_union_not_yet",
    );
}

#[test]
fn reading_an_intersection_map_is_refused() {
    assert_refused(
        include_str!("intersection_map_fixtures/intersection_map_read.fab"),
        "clif_union_not_yet",
    );
    assert_refused(
        include_str!("intersection_map_fixtures/intersection_map_forward_read.fab"),
        "clif_union_not_yet",
    );
}

#[test]
fn intersection_map_length_is_not_admitted_as_opaque_forwarding() {
    assert_refused(
        include_str!("intersection_map_fixtures/intersection_map_length.fab"),
        "clif_union_not_yet",
    );
    assert_refused(
        include_str!("intersection_map_fixtures/intersection_map_forward_length.fab"),
        "clif_union_not_yet",
    );
}

#[test]
fn insertion_into_intersection_map_is_refused() {
    assert_refused(
        include_str!("intersection_map_fixtures/intersection_map_nonempty.fab"),
        "clif_union_not_yet",
    );
}

#[test]
fn non_owned_or_optional_intersection_map_parameter_is_refused() {
    for source in [
        include_str!("intersection_map_fixtures/intersection_map_optional.fab"),
        include_str!("intersection_map_fixtures/intersection_map_ref.fab"),
    ] {
        assert_refused(source, "clif_union_not_yet");
    }
}

#[test]
fn intersection_map_return_and_function_value_are_refused() {
    for source in [
        include_str!("intersection_map_fixtures/intersection_map_return.fab"),
        include_str!("intersection_map_fixtures/intersection_map_indirect.fab"),
    ] {
        assert_refused(source, "clif_union_not_yet");
    }
}
