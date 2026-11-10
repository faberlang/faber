//! Execute the spread and index/key-walk exemplars, not just their frontend checks.
//! Map walks have unspecified order; only each map segment is compared unordered.

use super::{BufferHost, run_source};
use crate::codegen::Target;
use crate::driver::{Config, Session};

fn run_lines(name: &str, source: &str) -> Vec<String> {
    let mut host = BufferHost::default();
    run_source(
        &Session::new(Config::default().with_target(Target::MirStepper)),
        name,
        source,
        &mut host,
    )
    .unwrap_or_else(|error| panic!("{name} must execute through the runner: {error:?}"));
    assert!(host.stderr_lines.is_empty(), "{name}: {:?}", host.stderr_lines);
    host.stdout_lines
}

fn assert_unordered_lines(actual: &[String], expected: &[&str]) {
    let mut actual: Vec<_> = actual.iter().map(String::as_str).collect();
    let mut expected = expected.to_vec();
    actual.sort_unstable();
    expected.sort_unstable();
    // Compare multisets, not sets: a repeated or missing key must still fail.
    assert_eq!(actual, expected);
}

#[test]
fn ref_exemplar_runs_map_keys_then_bounded_list_indices() {
    let lines = run_lines(
        "reference/keyword/de/de.fab",
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/reference/keyword/de/de.fab")),
    );
    assert_eq!(lines.len(), 5);
    assert_unordered_lines(&lines[..2], &["aetas", "nomen"]);
    assert_eq!(&lines[2..], ["0", "1", "2"]);
}

#[test]
fn reference_iteration_example_runs_key_lookups_and_bounded_list_indices() {
    let lines = run_lines(
        "reference/keyword/de/de-in-itera.fab",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../corpus/reference/keyword/de/de-in-itera.fab"
        )),
    );
    assert_eq!(lines.len(), 9);
    assert_unordered_lines(&lines[..2], &["nomen", "urbs"]);
    assert_unordered_lines(&lines[2..4], &["nomen Marcus", "urbs Roma"]);
    assert_eq!(&lines[4..7], ["index: 0 valor: 10", "index: 1 valor: 20", "index: 2 valor: 30"]);
    assert_unordered_lines(&lines[7..], &["alpha", "beta"]);
}

#[test]
fn inferred_list_spreads_execute_destructuring_filter_map_and_sum() {
    let lines = run_lines(
        "reference/concept/integratio/destructura-sparsa.fab",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../corpus/reference/concept/integratio/destructura-sparsa.fab"
        )),
    );
    assert_eq!(lines, ["caput: 0 1 2", "36"]);
}
