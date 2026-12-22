//! A call's `mut`/`ref` arguments are checked for overlap on storage, not on
//! the argument's own binding: `mut alias ← g` names `g`'s tensor, so
//! `k(g, alias)` overlaps exactly like `k(g, g)`. Alias-spelled overlaps are
//! rejected with the same issues the direct spelling produces. Read/read
//! aliasing stays legal, `copy`/`own` binds do not alias, and call-scoped
//! borrows release at call end. A call result that can return an argument
//! aliases that argument's storage like a `←` bind of the place.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

const PRELUDE: &str = r"fn mut_read(mut tf32[2, 2] a, tf32[2, 2] b) → void {
    a ⇇ b
}

fn mut_ref(mut tf32[2, 2] a, ref tf32[2, 2] b) → void {
    a ⇇ b
}

fn mut_mut(mut tf32[2, 2] a, mut tf32[2, 2] b) → void {
    a ⇇ b
}

fn read_read(tf32[2, 2] a, tf32[2, 2] b) → void {
    print a.flatten()
    print b.flatten()
}

fn id(tf32[2, 2] a) → tf32[2, 2] {
    return a
}

fn id_copy(copy tf32[2, 2] a) → tf32[2, 2] {
    return a
}

fn list_first(ref list<signed> selected, ref list<signed> ignored) → ref list<signed> {
    return selected
}

fn list_rebound(ref list<signed> selected, ref list<signed> ignored) → ref list<signed> {
    selected ← ignored
    return selected
}

fn mut_ref_list(mut list<f32> target, ref list<f32> view) → void {
    target[0] ← view[0]
}

fn cg_fresh_vector(ref list<f32> source) → list<f32> {
    return [source[0]]
}

fn cg_alias_vector(ref list<f32> source) → list<f32> {
    return source
}

fn mut_list_read(mut list<signed> target, list<signed> view) → void {
    target.append(9)
    print view.length()
}
";

/// The fixtures are written in the English surface.
fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

/// `body` runs in `main` after `g` (a tensor) and `fresh` (an unrelated one).
fn program(body: &str) -> String {
    format!(
        r"{PRELUDE}
main {{
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    mut tf32[2, 2] g ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] fresh ← flat ↦ tf32[2, 2]
{body}
}}
"
    )
}

fn errors(body: &str) -> Vec<(SemanticErrorKind, Option<DiagnosticId>)> {
    analyze_en(&program(body))
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind.clone(), d.diagnostic_id))
        .collect()
}

fn assert_rejects(body: &str, expected: DiagnosticId) {
    let found = errors(body);
    assert!(
        found.iter().any(|(_, id)| *id == Some(expected)),
        "expected {expected:?}, got: {found:?}"
    );
}

// =============================================================================
// Rejected: an alias spelling overlaps like the direct spelling
// =============================================================================

#[test]
fn direct_spelling_of_the_same_overlap_is_rejected() {
    assert_rejects(
        "    mut_read(mut g, g)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
    assert_rejects(
        "    mut_mut(mut g, mut g)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn mut_then_aliased_read_argument_is_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut_read(mut g, alias)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn aliased_mut_then_read_argument_is_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut_read(mut alias, g)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn mut_then_aliased_ref_argument_is_a_shared_borrow_conflict() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut_ref(mut g, alias)",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn aliased_mut_then_ref_argument_is_a_shared_borrow_conflict() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut_ref(mut alias, g)",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn two_mut_arguments_through_an_alias_are_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut_mut(mut g, mut alias)",
        DiagnosticId::MutableBorrowConflict,
    );
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut_mut(mut alias, mut g)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn two_aliases_of_one_tensor_overlap() {
    assert_rejects(
        "    mut tf32[2, 2] left ← g\n    mut tf32[2, 2] right ← g\n    mut_mut(mut left, mut right)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn alias_of_an_alias_overlaps_transitively() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut tf32[2, 2] again ← alias\n    mut_mut(mut g, mut again)",
        DiagnosticId::MutableBorrowConflict,
    );
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut tf32[2, 2] again ← alias\n    mut_read(mut again, g)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn view_of_an_alias_passed_with_the_original_mut_is_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut_read(mut g, alias.transpose())",
        DiagnosticId::TensorViewReadOnly,
    );
}

#[test]
fn view_of_the_original_passed_with_an_aliased_mut_is_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut_read(mut alias, g.transpose())",
        DiagnosticId::TensorViewReadOnly,
    );
}

#[test]
fn stored_view_passed_with_an_alias_of_its_origin_mut_is_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    let tf32[2, 2] v ← g.transpose()\n    mut_read(mut alias, v)",
        DiagnosticId::TensorViewReadOnly,
    );
}

// =============================================================================
// Accepted: no overlap, or overlap that is only read/read
// =============================================================================

#[test]
fn aliased_ref_arguments_stay_legal() {
    let found = errors(
        "    mut tf32[2, 2] alias ← g\n    let ref tf32[2, 2] r ← g\n    read_read(alias, r)",
    );
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn own_bind_does_not_alias() {
    let found = errors("    let tf32[2, 2] taken ← own g\n    mut_mut(mut g, mut taken)");
    assert!(
        !found.iter().any(|(_, id)| matches!(
            id,
            Some(
                DiagnosticId::MutableBorrowConflict
                    | DiagnosticId::SharedBorrowConflict
                    | DiagnosticId::UseWhileMutablyBorrowed
            )
        )),
        "{found:?}"
    );
}

// =============================================================================
// Flow: an unconditional rebind detaches; a conditional rebind may-aliases
// =============================================================================

#[test]
fn source_rebind_keeps_the_other_aliases_of_the_old_storage() {
    assert_rejects(
        "    mut tf32[2, 2] left ← g\n    mut tf32[2, 2] right ← g\n    g ← fresh\n    mut_mut(mut left, mut right)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn conditional_alias_rebind_keeps_the_may_alias() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    if true {\n        alias ← fresh\n    }\n    mut_read(mut g, alias)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn conditional_source_rebind_keeps_the_may_alias() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    if true {\n        g ← fresh\n    }\n    mut_read(mut g, alias)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

// =============================================================================
// Call results: a result that can return an argument aliases its storage
// =============================================================================

#[test]
fn call_result_aliases_the_returned_argument() {
    assert_rejects(
        "    mut tf32[2, 2] viaid ← id(g)\n    mut_ref(mut g, viaid)",
        DiagnosticId::SharedBorrowConflict,
    );
    assert_rejects(
        "    mut tf32[2, 2] viaid ← id(g)\n    mut_read(mut viaid, g)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn call_result_alias_chains_through_a_bind_alias() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut tf32[2, 2] viaid ← id(alias)\n    mut_ref(mut g, viaid)",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn returned_list_alias_is_limited_to_the_parameter_that_is_returned() {
    let found = errors(
        "    mut list<signed> xs ← [1]\n    mut list<signed> ys ← [2]\n    let ref list<signed> result ← list_first(xs, ys)\n    mut_list_read(mut ys, result)",
    );
    assert!(
        found.is_empty(),
        "unreturned list argument must not alias result: {found:?}"
    );
}

#[test]
fn returned_list_still_conflicts_with_its_actual_source() {
    assert_rejects(
        "    mut list<signed> xs ← [1]\n    mut list<signed> ys ← [2]\n    let ref list<signed> result ← list_first(xs, ys)\n    mut_list_read(mut xs, result)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn fresh_vector_result_does_not_borrow_its_ref_list_argument() {
    let found = errors(
        "    mut list<f32> vector ← [1.0]\n    let list<f32> fresh_values ← cg_fresh_vector(vector)\n    mut_ref_list(mut vector, fresh_values)",
    );
    assert!(
        found.is_empty(),
        "a fresh vector result must not retain a borrow of its ref input: {found:?}"
    );
}

#[test]
fn vector_result_returning_its_ref_list_argument_still_aliases_it() {
    assert_rejects(
        "    mut list<f32> vector ← [1.0]\n    let list<f32> alias ← cg_alias_vector(vector)\n    mut_ref_list(mut vector, alias)",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn returned_list_tracks_a_rebound_parameter_source() {
    let original_source = errors(
        "    mut list<signed> xs ← [1]\n    mut list<signed> ys ← [2]\n    let ref list<signed> result ← list_rebound(xs, ys)\n    mut_list_read(mut xs, result)",
    );
    assert!(
        !original_source
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::UseWhileMutablyBorrowed)),
        "a rebind to the second parameter must detach the first source: {original_source:?}"
    );
    assert_rejects(
        "    mut list<signed> xs ← [1]\n    mut list<signed> ys ← [2]\n    let ref list<signed> result ← list_rebound(xs, ys)\n    mut_list_read(mut ys, result)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

// =============================================================================
// Container elements: an element of a literal aliases the places it lists
// =============================================================================

#[test]
fn container_element_aliases_the_listed_place() {
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    mut_ref(mut g, xs[0])",
        DiagnosticId::SharedBorrowConflict,
    );
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    mut_read(mut g, xs[0])",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    mut_read(mut xs[0], g)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn bound_container_element_aliases_the_listed_place() {
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    let tf32[2, 2] e ← xs[0]\n    mut_ref(mut g, e)",
        DiagnosticId::SharedBorrowConflict,
    );
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    mut tf32[2, 2] e ← xs[0]\n    mut_ref(mut g, e)",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn container_element_read_method_aliases_the_listed_place() {
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    mut_ref(mut g, xs.at(0))",
        DiagnosticId::SharedBorrowConflict,
    );
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    mut_read(mut g, xs.at(0))",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn bound_container_element_read_read_stays_legal() {
    let found = errors(
        "    mut list<tf32[2, 2]> xs ← [g]\n    let tf32[2, 2] e ← xs[0]\n    read_read(g, e)",
    );
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn container_element_matches_the_direct_spelling() {
    assert_rejects("    mut_ref(mut g, g)", DiagnosticId::SharedBorrowConflict);
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    mut_ref(mut g, xs[0])",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn container_element_of_any_index_may_alias_any_listed_place() {
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [fresh, g]\n    mut_ref(mut g, xs[0])",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn container_element_chains_through_a_bind_alias() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    mut list<tf32[2, 2]> xs ← [alias]\n    mut_ref(mut g, xs[0])",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn nested_container_element_aliases_the_listed_place() {
    assert_rejects(
        "    mut list<list<tf32[2, 2]>> xs ← [[g]]\n    mut_ref(mut g, xs[0][0])",
        DiagnosticId::SharedBorrowConflict,
    );
}

#[test]
fn container_element_survives_a_bind_of_the_container() {
    assert_rejects(
        "    mut list<tf32[2, 2]> xs ← [g]\n    mut list<tf32[2, 2]> ys ← xs\n    mut_ref(mut g, ys[0])",
        DiagnosticId::SharedBorrowConflict,
    );
}

// =============================================================================
// User method calls: the receiver's methods obey the same overlap rule
// =============================================================================

const METHOD_PRELUDE: &str = r"class Kern {
    fn mut_read(mut tf32[2, 2] a, tf32[2, 2] b) → void {
        a ⇇ b
    }

    fn mut_ref(mut tf32[2, 2] a, ref tf32[2, 2] b) → void {
        a ⇇ b
    }

    fn mut_mut(mut tf32[2, 2] a, mut tf32[2, 2] b) → void {
        a ⇇ b
    }

    fn read_read(tf32[2, 2] a, tf32[2, 2] b) → void {
        print a.flatten()
        print b.flatten()
    }
}
";

/// `body` runs in `main` after `g`, `fresh` and a `Kern` receiver `k`.
fn method_program(body: &str) -> String {
    format!(
        r"{METHOD_PRELUDE}
main {{
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    mut tf32[2, 2] g ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] fresh ← flat ↦ tf32[2, 2]
    let Kern k ← Kern {{}}
{body}
}}
"
    )
}

fn method_errors(body: &str) -> Vec<(SemanticErrorKind, Option<DiagnosticId>)> {
    analyze_en(&method_program(body))
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind.clone(), d.diagnostic_id))
        .collect()
}

fn assert_method_accepts(body: &str) {
    let found = method_errors(body);
    assert!(found.is_empty(), "expected no error, got: {found:?}");
}

#[test]
fn method_call_without_overlap_stays_legal() {
    assert_method_accepts("    k.mut_read(mut g, fresh)");
    assert_method_accepts("    k.mut_mut(mut g, mut fresh)");
    assert_method_accepts("    k.read_read(g, g)");
    assert_method_accepts("    mut tf32[2, 2] dup ← copy g\n    k.mut_read(mut g, dup)");
}

#[test]
fn sequential_method_calls_release_call_scoped_borrows() {
    assert_method_accepts("    k.mut_read(mut g, fresh)\n    k.mut_read(mut g, fresh)");
    assert_method_accepts(
        "    mut tf32[2, 2] alias ← g\n    k.mut_read(mut g, fresh)\n    k.mut_read(mut alias, fresh)",
    );
}

// =============================================================================
// Imported method calls (R02): a receiver whose class arrives through a file
// interface is held to its parameter modes like a locally declared class
// =============================================================================

/// The library surface an importing package sees: a `Mutator` class whose
/// `read` takes `mut list<int> a` and a plain `list<int> b`.
fn imported_mutator_interface() -> crate::file_interface::FileInterface {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
        InterfaceParam, InterfaceStructExport, InterfaceTypeSnapshot,
    };
    use crate::{Primitive, SemanticMutability, SemanticParamMode};

    // Locally, `mut list<int> a` lowers the marker into the parameter type
    // (`Type::Ref(Mut, …)`); an imported snapshot carries the same shape.
    let list_int =
        || InterfaceTypeSnapshot::Array(Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)));
    let mut_list_int =
        || InterfaceTypeSnapshot::Ref(SemanticMutability::Mutable, Box::new(list_int()));
    let read = InterfaceMethodExport {
        name: "read".to_owned(),
        callable: InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![
                InterfaceParam {
                    ty: mut_list_int(),
                    mode: SemanticParamMode::MutRef,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
                InterfaceParam {
                    ty: list_int(),
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
            ],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        },
        visibility: radix_syntax::MemberVisibility::Public,
        unavailable: Vec::new(),
    };
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Mutator".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: vec![InterfaceTypeSnapshot::Nominal(
                crate::file_interface::InterfaceNominalType {
                    kind: crate::file_interface::InterfaceNominalKind::Interface,
                    name: "MutatorContract".to_owned(),
                    identity: None,
                    kind_guessed: false,
                },
            )],
            name: "Mutator".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods: vec![read.clone()],
            annotation_contract: None,
        }),
    });
    // An exported contract with the same method: a `typus` alias of a genus
    // that names it in `implet` can be bound as a contract-typed receiver.
    interface.insert(FileExport {
        name: "MutatorContract".to_owned(),
        kind: FileExportKind::Interface(crate::file_interface::InterfaceNominalExport {
            name: "MutatorContract".to_owned(),
            params: Vec::new(),
            methods: vec![read],
            variants: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
        }),
    });
    // An exported `typus MutatorAlias ← Mutator`: the producer strips the
    // local alias to the genus nominal, so the export body is a `Nominal`.
    // The consumer names the alias in a type position and gets the genus's
    // methods through it.
    interface.insert(FileExport {
        name: "MutatorAlias".to_owned(),
        kind: FileExportKind::TypeAlias(crate::file_interface::InterfaceAliasExport {
            name: "MutatorAlias".to_owned(),
            params: Vec::new(),
            body: InterfaceTypeSnapshot::Nominal(crate::file_interface::InterfaceNominalType {
                kind: crate::file_interface::InterfaceNominalKind::Struct,
                name: "Mutator".to_owned(),
                identity: None,
                kind_guessed: false,
            }),
        }),
    });
    // `typus MutatorContractAlias ← MutatorContract`: the alias names the
    // method-carrying contract, so a receiver bound through the alias is an
    // interface-typed value.
    interface.insert(FileExport {
        name: "MutatorContractAlias".to_owned(),
        kind: FileExportKind::TypeAlias(crate::file_interface::InterfaceAliasExport {
            name: "MutatorContractAlias".to_owned(),
            params: Vec::new(),
            body: InterfaceTypeSnapshot::Nominal(crate::file_interface::InterfaceNominalType {
                kind: crate::file_interface::InterfaceNominalKind::Interface,
                name: "MutatorContract".to_owned(),
                identity: None,
                kind_guessed: false,
            }),
        }),
    });
    interface
}

/// The fixtures are written in the English surface; `library` is the imported
/// namespace (the exported surface of another file in the package).
fn analyze_imported_en(source: &str) -> AnalyzedFixture {
    use crate::passes::visibility_annotation::VisibilityTier;
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    config.namespace_exports = std::collections::BTreeMap::from([(
        "library".to_owned(),
        std::collections::BTreeMap::from([
            ("Mutator".to_owned(), VisibilityTier::Public),
            ("MutatorAlias".to_owned(), VisibilityTier::Public),
            ("MutatorContract".to_owned(), VisibilityTier::Public),
            ("MutatorContractAlias".to_owned(), VisibilityTier::Public),
        ]),
    )]);
    config.file_interfaces =
        std::collections::BTreeMap::from([("library".to_owned(), imported_mutator_interface())]);
    analyze_source_with_config(source, config)
}

/// `body` runs in `main` after `xs` (the overlapped list), the unrelated `ys`,
/// and the imported `Mutator` receiver `m`.
fn imported_program(body: &str) -> String {
    format!(
        r#"import from "./library" library

main {{
    mut list<signed> xs ← [1]
    mut list<signed> ys ← [2]
    let library.Mutator m ← library.Mutator {{}}
{body}
}}
"#
    )
}

fn imported_errors(source: &str) -> Vec<(SemanticErrorKind, Option<DiagnosticId>)> {
    analyze_imported_en(source)
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind.clone(), d.diagnostic_id))
        .collect()
}

#[test]
fn imported_method_same_storage_overlap_is_rejected() {
    let found = imported_errors(&imported_program("    m.read(mut xs, xs)"));
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::UseWhileMutablyBorrowed)
        }),
        "expected SEM052 UseWhileMutablyBorrowed, got: {found:?}"
    );
}

#[test]
fn imported_method_alias_spelled_overlap_is_rejected() {
    let found = imported_errors(&imported_program(
        "    mut list<signed> alias ← xs\n    m.read(mut xs, alias)",
    ));
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::UseWhileMutablyBorrowed)
        }),
        "expected SEM052 UseWhileMutablyBorrowed, got: {found:?}"
    );
}

#[test]
fn imported_alias_method_same_storage_overlap_is_rejected() {
    let found = imported_errors(&imported_program(
        "    let library.MutatorAlias ma ← library.Mutator {}\n    ma.read(mut xs, xs)",
    ));
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::UseWhileMutablyBorrowed)
        }),
        "expected SEM052 UseWhileMutablyBorrowed, got: {found:?}"
    );
}

#[test]
fn imported_alias_contract_method_same_storage_overlap_is_rejected() {
    let found = imported_errors(&imported_program(
        "    let library.MutatorContractAlias ma ← m\n    ma.read(mut xs, xs)",
    ));
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::UseWhileMutablyBorrowed)
        }),
        "expected SEM052 UseWhileMutablyBorrowed, got: {found:?}"
    );
}

#[test]
fn imported_contract_receiver_overlap_is_rejected() {
    let found = imported_errors(&imported_program(
        "    let library.MutatorContract c ← m\n    c.read(mut xs, xs)",
    ));
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::UseWhileMutablyBorrowed)
        }),
        "expected SEM052 UseWhileMutablyBorrowed, got: {found:?}"
    );
}

#[test]
fn imported_method_disjoint_storage_call_is_accepted() {
    let found = imported_errors(&imported_program("    m.read(mut xs, ys)"));
    assert!(found.is_empty(), "expected no error, got: {found:?}");
}

// =============================================================================
// Field-path call arguments: `mut p.a` borrows the field path on `p`, so a
// sibling field path can carry its own argument borrow while whole-root
// access still conflicts with each of them
// =============================================================================

/// `Pair` holds two writable sibling tensor fields. `h`'s record parameter
/// carries `ref` because an unmarked record destination is a value read that
/// registers no call borrow, so the whole-record conflict this section proves
/// could not fire; `g`'s tensor parameter carries `mut` so its argument is a
/// real call borrow (an unmarked one is only read, reporting
/// `use_while_mutably_borrowed`).
const PAIR_PRELUDE: &str = r"class Pair {
    mut tf32[2, 2] a
    mut tf32[2, 2] b
}

fn f(mut tf32[2, 2] a, mut tf32[2, 2] b) → void {
    a ⇇ b
}

fn h(ref Pair p, mut tf32[2, 2] a) → void {
    a ⇇ p.a
}

fn g(mut Pair q, mut tf32[2, 2] x) → void {
    x ⇇ q.a
}

fn f_whole(ref tf32[2, 2] a, mut Pair p) → void {
    p.a ⇇ a
}
";

/// `body` runs in `main` after `t` and `u`, two independent tensors.
fn pair_program(body: &str) -> String {
    format!(
        r"{PAIR_PRELUDE}
main {{
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    mut tf32[2, 2] t ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] u ← flat ↦ tf32[2, 2]
{body}
}}
"
    )
}

fn pair_errors(body: &str) -> Vec<(SemanticErrorKind, Option<DiagnosticId>)> {
    analyze_en(&pair_program(body))
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind.clone(), d.diagnostic_id))
        .collect()
}

fn pair_rejects(body: &str, expected: DiagnosticId) {
    let found = pair_errors(body);
    assert!(
        found.iter().any(|(_, id)| *id == Some(expected)),
        "expected {expected:?}, got: {found:?}"
    );
}

#[test]
fn sibling_field_arguments_borrow_independent_field_paths() {
    let found = pair_errors("    mut Pair p ← Pair { a = t, b = u }\n    f(mut p.a, mut p.b)");
    assert!(
        !found
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::MutableBorrowConflict)),
        "{found:?}"
    );
}

#[test]
fn the_same_field_argument_twice_is_rejected() {
    pair_rejects(
        "    mut Pair p ← Pair { a = t, b = u }\n    f(mut p.a, mut p.a)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn a_read_whole_record_argument_conflicts_with_a_mut_field_argument() {
    pair_rejects(
        "    mut Pair p ← Pair { a = t, b = u }\n    h(p, mut p.a)",
        DiagnosticId::MutableBorrowConflict,
    );
}

/// `g(mut q, t)` also reports `call_marker_missing` (`t` lacks the marker its
/// `mut` parameter declares); the assertion stays on code + diagnostic id.
#[test]
fn a_mut_record_argument_conflicts_with_a_tensor_held_in_its_fields() {
    pair_rejects(
        "    mut Pair q ← Pair { a = t, b = u }\n    g(mut q, t)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn field_argument_borrows_release_at_the_call_scope() {
    let found = pair_errors(
        "    mut Pair p ← Pair { a = t, b = u }\n    f(mut p.a, mut p.b)\n    f(mut p.a, mut p.b)",
    );
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn local_bindings_of_distinct_record_fields_are_accepted() {
    let found = pair_errors(
        "    mut Pair p ← Pair { a = t, b = u }\n    mut tf32[2, 2] pa ← p.a\n    mut tf32[2, 2] pb ← p.b\n    f(mut pa, mut pb)",
    );
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn local_bindings_of_same_record_field_are_rejected() {
    let found = pair_errors(
        "    mut Pair p ← Pair { a = t, b = u }\n    mut tf32[2, 2] pa ← p.a\n    mut tf32[2, 2] pb ← p.a\n    f(mut pa, mut pb)",
    );
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::MutableBorrowConflict)
        }),
        "expected MutableBorrowConflict/MutableBorrowConflict, got: {found:?}"
    );
}

#[test]
fn local_binding_of_record_field_conflicts_with_mut_whole_record() {
    let found = pair_errors(
        "    mut Pair p ← Pair { a = t, b = u }\n    let tf32[2, 2] a ← p.a\n    f_whole(a, mut p)",
    );
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::MutableBorrowConflict)
        }),
        "expected MutableBorrowConflict/MutableBorrowConflict, got: {found:?}"
    );
}

#[test]
fn region_borrowed_local_bindings_of_distinct_fields_are_accepted() {
    let found = pair_errors(
        "    mut Pair p ← Pair { a = t, b = u }\n    mut mut tf32[2, 2] pa ← p.a\n    mut mut tf32[2, 2] pb ← p.b\n    pa ⇇ pb",
    );
    assert!(
        !found
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::MutableBorrowConflict)),
        "{found:?}"
    );
}

#[test]
fn region_borrowed_local_bindings_of_same_field_are_rejected() {
    let found = pair_errors(
        "    mut Pair p ← Pair { a = t, b = u }\n    mut mut tf32[2, 2] pa ← p.a\n    mut mut tf32[2, 2] pb ← p.a\n    pa ⇇ pb",
    );
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::MutableBorrowConflict)
        }),
        "expected MutableBorrowConflict/MutableBorrowConflict, got: {found:?}"
    );
}

#[test]
fn sibling_field_arguments_sharing_storage_are_rejected() {
    pair_rejects(
        "    mut Pair p ← Pair { a = t, b = t }\n    f(mut p.a, mut p.b)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn local_bindings_of_shared_storage_record_fields_are_rejected() {
    pair_rejects(
        "    mut Pair p ← Pair { a = t, b = t }\n    mut tf32[2, 2] pa ← p.a\n    mut tf32[2, 2] pb ← p.b\n    f(mut pa, mut pb)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn region_borrowed_local_bindings_of_shared_storage_fields_are_rejected() {
    pair_rejects(
        "    mut Pair p ← Pair { a = t, b = t }\n    mut mut tf32[2, 2] pa ← p.a\n    mut mut tf32[2, 2] pb ← p.b\n    pa ⇇ pb",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn field_assignment_creating_shared_storage_conflicts_in_call() {
    pair_rejects(
        "    mut Pair p ← Pair { a = t, b = u }\n    p.b ← t\n    f(mut p.a, mut p.b)",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn field_assignment_restoring_disjoint_storage_allows_call() {
    let found =
        pair_errors("    mut Pair p ← Pair { a = t, b = t }\n    p.b ← u\n    f(mut p.a, mut p.b)");
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn field_storage_from_distinct_plain_parameters_may_overlap() {
    let source = format!(
        r"{PAIR_PRELUDE}
fn forward(tf32[2, 2] a, tf32[2, 2] b) → void {{
    mut Pair p ← Pair {{ a = a, b = b }}
    f(mut p.a, mut p.b)
}}
main {{ }}
"
    );
    let found = analyze_en(&source).result.diagnostics;
    assert!(
        found
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::MutableBorrowConflict)),
        "{found:?}"
    );

    let source = format!(
        r"{PAIR_PRELUDE}
fn forward(mut tf32[2, 2] a, tf32[2, 2] b) → void {{
    mut Pair p ← Pair {{ a = a, b = b }}
    f(mut p.a, mut p.b)
}}
main {{ }}
"
    );
    let found = analyze_en(&source).result.diagnostics;
    assert!(!found.iter().any(|d| d.is_error()), "{found:?}");
}
