//! Bounded octet-buffer acquisitions through the real pipeline: `copy` of a
//! bounded `list<b8, size N>` remains independent of its source and `own` moves
//! it, including when the buffer starts from the empty-bytes conversion
//! (`|| ↦ list<b8, size 4>`). The corpus case
//! `corpus/behavior/bounded-acquisition/copy-then-own-octets` carries the same
//! program for every target; this runner test pins the shared lowering on the
//! MIR runner so a change that drops the `duplicate` call or the move store
//! fails here before it reaches a backend.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session};
#[cfg(feature = "interpreter")]
use crate::mir::{BufferHost, RunSourceError, run_source};
use crate::mir::{MirLoweringOptions, dump_program, lower_analyzed_unit};

const CASE: &str = r#"main {
    do {
        mut list<b8, size 4> source ← || ↦ list<b8, size 4>
        source.append(1)
        mut list<b8, size 4> copied ← copy source
        mut list<b8, size 4> moved ← own source
        copied.append(2)
        moved.append(3)
        moved.append(4)
        print copied.length()
        print moved.length()
        print copied[1] ↦ u8
        print moved[1] ↦ u8
    }
    catch err {
        print "unexpected capacity error"
    }
}
"#;

fn session() -> Session {
    Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_dev_locale_root(),
    )
}

/// The case's four lines: the copy keeps its own two elements, the move keeps
/// the source's one element plus its two appends, and neither read aliases.
#[cfg(feature = "interpreter")]
#[test]
fn bounded_octet_copy_stays_independent_and_own_moves() {
    let source = format!("+++\nlocale = \"en\"\n+++\n{CASE}");
    let mut host = BufferHost::default();
    match run_source(&session(), "bounded-octets.fab", &source, &mut host) {
        Ok(()) => {}
        Err(RunSourceError::Stepper(errors)) => panic!("runner failed: {errors:?}"),
        Err(RunSourceError::Frontend(diagnostics)) => panic!("frontend failed: {diagnostics:?}"),
        Err(RunSourceError::Mir(error)) => panic!("MIR lowering failed: {error:?}"),
    }
    assert_eq!(host.stdout_lines, ["2", "3", "2", "3"]);
}

/// The shared lowering behind those lines: `copy` is a `duplicate` runtime
/// call on the source place, and `own` is a plain store of the same place, so
/// the two buffers never share a handle after the bind.
#[test]
fn bounded_octet_copy_lowers_to_duplicate_and_own_to_a_move() {
    let source = format!("+++\nlocale = \"en\"\n+++\n{CASE}");
    let unit = crate::driver::analyze_source(&session(), "bounded-octets.fab", &source, AnalyzeRequest::default())
        .expect("the bounded octet case analyzes");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("the bounded octet case lowers to MIR");
    let dump = dump_program(lowered.validated.program());
    assert!(
        dump.contains("runtime duplicate(_1)"),
        "the copy bind must duplicate its source place:\n{dump}"
    );
    assert!(
        dump.contains("_3 = _1: "),
        "the own bind must move the source place rather than duplicate it:\n{dump}"
    );
}

#[test]
fn bounded_byte_copy_behavior_fixture_lowers() {
    let case = include_str!("../../../../corpus/behavior/bounded-value/bytes-copy-bidirectional/main.fab");
    let body = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
    let unit = crate::driver::analyze_source(&session(), "byte-copy.fab", &source, AnalyzeRequest::default())
        .expect("the byte-copy fixture analyzes");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("the byte-copy fixture lowers");
    let dump = dump_program(lowered.validated.program());
    assert!(dump.contains("runtime duplicate("), "copy must duplicate its source:\n{dump}");
}

#[test]
fn bounded_record_copy_with_changes_behavior_fixture_lowers() {
    let case = include_str!("../../../../corpus/behavior/bounded-value/record-copy-with-changes/main.fab");
    let body = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
    let unit = crate::driver::analyze_source(&session(), "record-copy.fab", &source, AnalyzeRequest::default())
        .expect("the record-copy fixture analyzes");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("the record-copy fixture lowers");
    let dump = dump_program(lowered.validated.program());
    // Pin the inherited field at the record boundary, before either class conversion.
    // The next record construction must consume the duplicate, not the original projection.
    assert!(
        dump.contains("%4 = runtime duplicate(_0.sym#8)"),
        "inherited field is not duplicated:\n{dump}"
    );
    assert!(
        dump.contains("{sym#5: const int 2, sym#8: %4}"),
        "copied record must use the duplicated field:\n{dump}"
    );
}
