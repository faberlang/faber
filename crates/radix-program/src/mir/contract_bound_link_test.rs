//! Package MIR link accepts contract methods reached through a generic bound.
//!
//! A call on a type parameter (`a.compare(b)` under `T implet Orderable<T>`)
//! keeps the contract method's definition until monomorphization picks the
//! witness, so package MIR link validation and per-call argument checks need a
//! `functions` signature for a contract method that has no body of its own.
//! These cases drive the whole package pipeline through its public entry point:
//! the first two shapes were refused with `PKG001` (`functions`) before the collector
//! recorded contract-method signatures, and the ordering shape before it recorded the
//! contract's own sentinel signature; all must link and validate here.
//!
//! The second case is the fragile half: a contract with no type parameter
//! (`implendum Nominatum`) declares no receiver name, so its recorded receiver
//! is the unspecified `ignotum` sink rather than the first type parameter.

use super::*;
use crate::mir::with_lowered_package_mir;

const BOUND_CONTRACT: &str = r#"interface Weighable<T> {
    fn weigh(T other) → int
}

class Box implements Weighable<Box> {
    mut int weight = 0

    fn weigh(Box other) → int {
        return self.weight - other.weight
    }
}

fn larger<T implements Weighable<T>>(T a, T b) → T {
    if a.weigh(b) ≻ 0 then return a

    return b
}

main {
    let Box heavyBox ← larger(Box { weight = 3 }, Box { weight = 5 })
    print "heavier box: §"(heavyBox.weight)
}
"#;

const BOUND_CONTRACT_WITHOUT_TYPE_PARAMETER: &str = r#"interface Nominatum {
    fn nomen() → string
}

interface Comparable<T> {
    fn confer(T alius) → int
}

fn f<T implements Comparable<T> ∩ Nominatum>(T a, T b) → string {
    if a.confer(b) ≻ 0 then return a.nomen()

    return b.nomen()
}

main {
    print "linked"
}
"#;

fn write_bound_package(
    name: &str,
    source: &str,
) -> (crate::test_support::TestDir, std::path::PathBuf) {
    let dir = crate::test_support::test_temp_dir(name);
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "contract-bound-link"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("main.fab"), source).expect("write main.fab");
    let entry = src.join("main.fab");
    (dir, entry)
}

fn assert_links(name: &str, source: &str) {
    let (_dir, entry) = write_bound_package(name, source);
    with_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| (),
    )
    .unwrap_or_else(|errors| {
        panic!("contract-bound package must link and validate through package MIR, got {errors:?}")
    });
}

#[test]
fn package_mir_links_contract_method_called_on_type_parameter() {
    assert_links("contract-bound-type-param", BOUND_CONTRACT);
}

#[test]
fn package_mir_links_contract_method_of_type_parameter_free_contract() {
    assert_links(
        "contract-bound-no-type-param",
        BOUND_CONTRACT_WITHOUT_TYPE_PARAMETER,
    );
}

/// The ordering contract is the fragile sentinel shape: a bound call on the claimed
/// ordering contract lowers with the contract's own definition as its callee until
/// monomorphization picks the witness, and a retained generic template keeps that
/// callee, so link validation needs the `compare` signature under the contract's
/// identity too. This shape refused with `PKG001` (`functions`, the contract's
/// definition) before that alias was recorded.
const ORDERING_BOUND_CONTRACT: &str = r#"
@ radix contract "ordering"
interface Orderable<T> {
    fn compare(T other) → int
}

class Person implements Orderable<Person> {
    mut int age = 0

    fn compare(Person other) → int {
        return self.age - other.age
    }
}

fn older<T implements Orderable<T>>(T a, T b) → T {
    if a.compare(b) ≻ 0 then return a

    return b
}

main {
    let Person p ← older(Person { age = 3 }, Person { age = 5 })
    print "older: §"(p.age)
}
"#;

#[test]
fn package_mir_links_ordering_bound_call_on_type_parameter() {
    assert_links("contract-bound-ordering-sentinel", ORDERING_BOUND_CONTRACT);
}

/// The reference intersection-bound exemplar drives the whole package pipeline: its
/// `T implements A ∩ B` template is specialized against the concrete class witness, both
/// contract methods link, and the resulting program passes CLIF capability classification.
/// No `Type::Intersection` survives in the specialized signature.
#[test]
fn package_mir_instantiates_intersection_bound_reference_case() {
    let source = include_str!("../../../../corpus/reference/keyword/implet/multi-bound.fab");
    let (_dir, entry) = write_bound_package("contract-bound-multi-bound-case", source);
    let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
    with_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let types = lowered.validated.validation().types.as_table();
            let both = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|name| lowered.interner.resolve(name) == "both")
                })
                .expect("specialized `both` instance");
            assert_eq!(both.params.len(), 1);
            assert!(
                matches!(types.get(both.params[0].ty.semantic_id()), Type::Struct(_)),
                "the intersection-bound parameter must bind to the concrete class witness"
            );
            assert!(
                !matches!(
                    types.get(both.params[0].ty.semantic_id()),
                    Type::Intersection(_)
                ),
                "no intersection may reach composition or capability"
            );
            let entry_id =
                radix_mir::MirNames::new(lowered.validated.program(), types, &lowered.interner)
                    .explicit_entry_function()
                    .expect("entry")
                    .id;
            assert!(
                radix_mir_clif::capability::classify_clif_reachable(
                    &lowered.validated,
                    Some(entry_id),
                    &lowered.interner,
                    None,
                )
                .is_capable(),
                "the specialized intersection-bound case must classify as CLIF-capable"
            );
        },
    )
    .unwrap_or_else(|errors| panic!("intersection-bound package must lower: {errors:?}"));
}
