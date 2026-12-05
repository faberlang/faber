//! Driver-to-native execution of wide list insertion.

use super::run_and_assert;

#[test]
fn list_mutation_wide_value_exact_clif() {
    let source = r#"+++
locale = "en"
+++
fn wide() → u128 {
    print 20
    return "18446744073709551616" ↦ u128 ⊥ 0
}
main {
    mut list<value> xs ← []
    xs.insert(0, wide())
    do { xs.insert(-1, wide()) } catch err { print 21 }
    let string actual ← "§{x}"(x: xs[0])
    if actual ≡ "18446744073709551616" { print 22 }
    print xs.length()
}
"#;
    run_and_assert(source, &[20, 20, 21, 22, 1]);
}

#[test]
fn list_mutation_optional_wide_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn present() → i128 ∪ none {
    print 30
    let i128 n ← "-18446744073709551616" ↦ i128 ⊥ 0
    return n
}
fn absent() → i128 ∪ none { return null }
main {
    mut list<value ∪ none> xs ← []
    xs.insert(0, present())
    xs.insert(1, absent())
    do { xs.insert(-1, present()) } catch err { print 31 }
    let value zero ← 0 ↦ value
    let value first ← xs.get(0) coalesce zero
    let string text ← "§{x}"(x: first)
    if text ≡ "-18446744073709551616" { print 32 }
    let value fallback ← 9 ↦ value
    let value second ← xs.get(1) coalesce fallback
    print second ↦ int
    print xs.length()
}
"#;
    run_and_assert(source, &[30, 30, 31, 32, 9, 2]);
}

#[test]
fn list_mutation_wide_unary_value_clif() {
    let source = r#"+++
locale = "en"
+++
main {
    let i128 n ← "18446744073709551616" ↦ i128 ⊥ 0
    mut list<value> xs ← []
    xs.insert(0, -n)
    let string text ← "§{x}"(x: xs[0])
    if text ≡ "-18446744073709551616" { print 43 }
    print xs.length()
}
"#;
    run_and_assert(source, &[43, 1]);
}

#[test]
fn list_mutation_inf_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn big() → inf {
    print 50
    return 18446744073709551616
}
fn maybe() → inf ∪ none { return big() }
fn missing() → inf ∪ none { return null }
main {
    let inf n ← big()
    mut list<value> xs ← []
    xs.insert(0, n)
    xs.insert(1, n)
    let list<inf> numbers ← [n]
    xs.insert(2, numbers)
    let list<value> boxed ← xs[2] ↦ list<value>
    let string text ← "§{x}"(x: boxed[0])
    if text ≡ "18446744073709551616" { print 51 }
    mut list<value ∪ none> opts ← []
    opts.insert(0, maybe())
    opts.insert(1, missing())
    let value fallback ← 0 ↦ value
    let value first ← opts.get(0) coalesce fallback
    let string first_text ← "§{x}"(x: first)
    if first_text ≡ "18446744073709551616" { print 52 }
    let value nine ← 9 ↦ value
    let value second ← opts.get(1) coalesce nine
    print second ↦ int
    print xs.length()
}
"#;
    run_and_assert(source, &[50, 51, 50, 52, 9, 3]);
}

#[test]
fn list_mutation_map_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn data() → map<string, int> {
    print 60
    mut map<string, int> result ← empty
    result["key"] ← 7
    return result
}
main {
    mut map<string, int> values ← data()
    mut list<value> xs ← []
    xs.insert(0, values)
    values["key"] ← 9
    do { xs.insert(-1, data()) } catch err { print 61 }
    let map<string, value> boxed ← xs[0] ↦ map<string, value>
    print boxed["key"] ↦ int
    print values["key"]
    print xs.length()
}
"#;
    run_and_assert(source, &[60, 60, 61, 7, 9, 1]);
}

#[test]
fn list_mutation_nontext_map_value_remains_refused_clif() {
    use crate::codegen::Target;
    use crate::driver::{Config, ModuleCompileRequest, Session, compile};
    let source = r#"+++
locale = "en"
+++
main {
    mut map<int, int> values ← empty
    values[1] ← 2
    mut list<value> xs ← []
    xs.insert(0, values)
}
"#;
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    let result = compile(&session, "map-value.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.issue() == Some("unsupported_mir_lowering_list_insert_element_conversion_not_yet")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn list_mutation_optional_map_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn present() → map<string, int> ∪ none {
    print 70
    mut map<string, int> data ← empty
    data["x"] ← 8
    return data
}
fn absent() → map<string, int> ∪ none { return null }
main {
    mut list<value ∪ none> xs ← []
    xs.insert(0, present())
    xs.insert(1, absent())
    do { xs.insert(-1, present()) } catch err { print 71 }
    let value fallback ← 0 ↦ value
    let value first ← xs.get(0) coalesce fallback
    let map<string, value> mapped ← first ↦ map<string, value>
    print mapped["x"] ↦ int
    let value nine ← 9 ↦ value
    let value second ← xs.get(1) coalesce nine
    print second ↦ int
    print xs.length()
}
"#;
    run_and_assert(source, &[70, 70, 71, 8, 9, 2]);
}
