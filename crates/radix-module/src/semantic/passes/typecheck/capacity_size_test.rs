//! Every count slot uses the explicit `size` marker, including its inference hole.
//!
//! Bare numbers and names keep their existing `*_needs_size` diagnostics; a bare `_`
//! in a count slot is retired by `capacity_hole_requires_size`. Type holes stay bare.

use crate::diagnostics::DiagnosticId;
use crate::driver::AnalyzeRequest;
use crate::{Config, Target};

fn english(source: &str) -> Vec<crate::Diagnostic> {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .unwrap_or_else(|err| panic!("installed en pack should load: {err:?}"));
    let session = crate::driver::Session::new(
        Config::new()
            .with_locale_pack(pack)
            .with_target(Target::HirRust),
    );
    match crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) {
        Ok(unit) => unit.diagnostics,
        Err(diagnostics) => diagnostics,
    }
}

fn has_any_id(diagnostics: &[crate::Diagnostic], ids: &[DiagnosticId]) -> bool {
    diagnostics
        .iter()
        .any(|diagnostic| diagnostic.is_error() && diagnostic.diagnostic_id.is_some_and(|id| ids.contains(&id)))
}

fn accepted(source: &str) {
    let diagnostics = english(source);
    assert!(
        !diagnostics.iter().any(crate::Diagnostic::is_error),
        "expected accepted source, got: {diagnostics:?}",
    );
}

fn refused(source: &str, id: DiagnosticId) {
    let diagnostics = english(source);
    assert!(has_any_id(&diagnostics, &[id]), "expected error {id:?}, got: {diagnostics:?}",);
}

fn refused_any(source: &str, ids: &[DiagnosticId]) {
    let diagnostics = english(source);
    assert!(has_any_id(&diagnostics, ids), "expected one of {ids:?}, got: {diagnostics:?}",);
}

#[test]
fn inferred_count_holes_require_the_size_marker() {
    refused(
        "fn f(list<int, _> xs) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::CapacityHoleRequiresSize,
    );
    refused(
        "fn f(queue<int, _> xs) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::CapacityHoleRequiresSize,
    );
    refused(
        "fn f(stack<int, _> xs) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::CapacityHoleRequiresSize,
    );
    refused(
        "fn f(string<_> xs) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::CapacityHoleRequiresSize,
    );
    refused(
        "fn f(ascii<_> xs) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::CapacityHoleRequiresSize,
    );
    refused(
        "fn f(vector<f32, _> xs) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::CapacityHoleRequiresSize,
    );
}

#[test]
fn marked_holes_are_count_holes_and_type_holes_stay_bare() {
    accepted(
        "fn l(list<int, size _> xs) → int { return 0 }\nfn q(queue<int, size _> xs) → int { return 0 }\nfn s(stack<int, size _> xs) → int { return 0 }\nfn t(string<size _> xs) → int { return 0 }\nfn a(ascii<size _> xs) → int { return 0 }\nfn v(vector<f32, size _> xs) → int { return 0 }\nfn shape(tensor<f32, [_]> xs) → int { return 0 }\nfn id<T>(T x) → T { return x }\nfn accept(list<_> xs) → int { return 0 }\nmain { let _ x ← 1\n print id<_>(x) }",
    );
}

#[test]
fn a_bare_capacity_is_retired_by_name() {
    refused(
        "main { mut queue<int, 4> q ← empty\n print q.length() }",
        DiagnosticId::CapacityNeedsSize,
    );
    refused(
        "main { mut stack<int, 4> s ← empty\n print s.length() }",
        DiagnosticId::CapacityNeedsSize,
    );
    refused(
        r#"main { let string<8> t ← "a" ↦ string<8>
 print t }"#,
        DiagnosticId::CapacityNeedsSize,
    );
    refused("main { let ascii<4> c ← 'x'\n print c }", DiagnosticId::CapacityNeedsSize);
    refused(
        "fn depth<size N>(queue<int, N> q) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::CapacityNeedsSize,
    );
    refused(
        "fn width<size N>(ascii<N> a) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::CapacityNeedsSize,
    );
}

#[test]
fn bracketed_capacities_accepted_for_all_six_bounded_types() {
    accepted(
        r#"
const size M = 8

type BoundedStr = string[8]
type BoundedAsc = ascii[16]
type BoundedVec = vector<f32, [4]>
type BoundedList = list<int, [8]>
type RangedList = list<int, [1 … 8]>
type HalfOpenList = list<int, [1 ‥ 8]>
type OpenList = list<int, [1 … ∞]>
type BoundedQueue = queue<int, [8]>
type BoundedStack = stack<int, [8]>

fn holes(
    string[_] s,
    ascii[_] a,
    vector<f32, [_]> v,
    list<int, [_]> l,
    queue<int, [_]> q,
    stack<int, [_]> st
) → int {
    return 0
}

fn symbolic<size N>(
    string[N] s,
    string[N + 1] s1,
    ascii[N] a,
    vector<f32, [N]> v,
    list<int, [N]> l,
    queue<int, [N]> q,
    stack<int, [N]> st
) → int {
    return s.length() + s1.length() + a.length() + l.length() + q.length() + st.length()
}

fn static_const(
    string[M] s,
    string[M + 1] s1,
    ascii[M] a,
    vector<f32, [4]> v,
    list<int, [M]> l,
    queue<int, [M]> q,
    stack<int, [M]> st
) → int {
    return s.length() + s1.length() + a.length() + l.length() + q.length() + st.length()
}

fn conversions(string raw, vector<u32, [4]> v) → void ⇥ string {
    let string[8] s ← raw ↦ string[8]
    let ascii[8] a ← 255 ↦ ascii[8] via hex
    let _ inferred_hex ← 255 ↦ ascii[_] via hex
    let list<b8, [16]> raw_bytes ← v ↦ list<b8, [16]> via le
    let vector<f32, [4]> vec ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, [4]>
    print s
    print a
    print inferred_hex
    print raw_bytes.length()
    print vec
    print raw[0]
}

main {
    mut list<int, [4]> xs ← [1, 2]
    mut list<int, [1 … 4]> ys ← [1, 2]
    mut list<int, [1 ‥ 4]> zs ← [1, 2]
    mut queue<int, [4]> q ← empty
    mut stack<int, [4]> st ← empty
    let string[8] s ← "hi" ↦ string[8]
    let ascii[8] a ← 'ok'
    let vector<f32, [2]> v ← [1.0, 2.0] ↦ vector<f32, [2]>
    print xs.length()
    print ys.length()
    print zs.length()
    print q.length()
    print st.length()
    print s
    print a
    print v
}
"#,
    );
}

#[test]
fn bracketed_capacities_reject_invalid_shapes_and_non_naturals() {
    for source in [
        "fn f(string[] s) → int { return 0 }\nmain { print 1 }",
        "fn f(string[4, 8] s) → int { return 0 }\nmain { print 1 }",
        "fn f(ascii[] a) → int { return 0 }\nmain { print 1 }",
        "fn f(ascii[4, 8] a) → int { return 0 }\nmain { print 1 }",
        "fn f(list<int, []> xs) → int { return 0 }\nmain { print 1 }",
        "fn f(list<int, [4, 8]> xs) → int { return 0 }\nmain { print 1 }",
        "fn f(queue<int, []> q) → int { return 0 }\nmain { print 1 }",
        "fn f(queue<int, [4, 8]> q) → int { return 0 }\nmain { print 1 }",
        "fn f(stack<int, []> s) → int { return 0 }\nmain { print 1 }",
        "fn f(stack<int, [4, 8]> s) → int { return 0 }\nmain { print 1 }",
        "fn f(int n) → void { let string[n] s ← \"a\" ↦ string[n]\n print s }\nmain { print 1 }",
    ] {
        refused_any(
            source,
            &[
                DiagnosticId::BoundedCapacityNotNatural,
                DiagnosticId::ResolveBoundedCapacityNotNatural,
            ],
        );
    }
    for source in [
        "fn f(words<[8]> w) → int { return 0 }\nmain { print 1 }",
        "fn f(pages<[8]> p) → int { return 0 }\nmain { print 1 }",
    ] {
        refused(source, DiagnosticId::WordsPagesAngleSyntaxRetired);
    }
    refused(
        "fn f(vector<f32, []> v) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::VectorWidthSingleDim,
    );
    refused(
        "fn f(vector<f32, [2, 3]> v) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::VectorWidthSingleDim,
    );
    refused(
        "fn f(ascii[hex] a) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::SemanticAsciiFormatHintNotCapacity,
    );
    refused(
        "fn f(list<int, [-1 … 8]> xs) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::RangedListBoundNegative,
    );
    refused(
        "fn f(list<int, [4 ‥ 4]> xs) → int { return 0 }\nmain { print 1 }",
        DiagnosticId::RangedListRangeEmpty,
    );
}
