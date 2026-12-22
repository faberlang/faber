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
    print second ↦ signed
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
    print second ↦ signed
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
    print boxed["key"] ↦ signed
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
    mut map<signed, int> values ← empty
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
    print mapped["x"] ↦ signed
    let value nine ← 9 ↦ value
    let value second ← xs.get(1) coalesce nine
    print second ↦ signed
    print xs.length()
}
"#;
    run_and_assert(source, &[70, 70, 71, 8, 9, 2]);
}

#[test]
fn list_mutation_nested_list_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn rows() → list<list<signed>> {
    print 80
    return [[1, 2], [3]]
}
main {
    mut list<list<signed>> original ← rows()
    mut list<value> xs ← []
    xs.insert(0, original)
    original[0][0] ← 9
    do { xs.insert(-1, rows()) } catch err { print 81 }
    let list<value> boxed ← xs[0] ↦ list<value>
    let list<value> first ← boxed[0] ↦ list<value>
    let list<value> second ← boxed[1] ↦ list<value>
    print first[0] ↦ signed
    print first[1] ↦ signed
    print second[0] ↦ signed
    print original[0][0]
    print xs.length()
}
"#;
    run_and_assert(source, &[80, 80, 81, 1, 2, 3, 9, 1]);
}

#[test]
fn list_mutation_deep_sized_list_value_clif() {
    let source = r#"+++
locale = "en"
+++
main {
    let list<u64> numbers ← [7, 8]
    let list<list<u64>> rows ← [numbers, []]
    let list<list<list<u64>>> data ← [rows, []]
    mut list<value> xs ← []
    xs.insert(0, data)
    let list<value> outer ← xs[0] ↦ list<value>
    let list<value> middle ← outer[0] ↦ list<value>
    let list<value> inner ← middle[0] ↦ list<value>
    print inner[0] ↦ signed
    print inner[1] ↦ signed
    let list<value> vacant ← middle[1] ↦ list<value>
    print vacant.length()
    print xs.length()
}
"#;
    run_and_assert(source, &[7, 8, 0, 1]);
}

#[test]
fn list_mutation_nested_map_value_clif() {
    let source = r#"+++
locale = "en"
+++
main {
    mut map<string, int> item ← empty
    item["x"] ← 7
    let list<map<string, int>> row ← [item]
    let list<list<map<string, int>>> rows ← [row]
    mut list<value> xs ← []
    xs.insert(0, rows)
    item["x"] ← 9
    let list<value> outer ← xs[0] ↦ list<value>
    let list<value> saved_row ← outer[0] ↦ list<value>
    let map<string, value> saved_item ← saved_row[0] ↦ map<string, value>
    print saved_item["x"] ↦ signed
    print xs.length()
}
"#;
    run_and_assert(source, &[7, 1]);
}

#[test]
fn list_mutation_value_map_clif() {
    let source = r#"+++
locale = "en"
+++
fn make() → map<string, value> {
    print 83
    mut map<string, value> data ← empty
    data["x"] ← 5 ↦ value
    data["y"] ← "word" ↦ value
    return data
}
main {
    mut map<string, value> data ← make()
    mut list<value> xs ← []
    xs.insert(0, data)
    data["x"] ← 9 ↦ value
    do { xs.insert(-1, make()) } catch err { print 84 }
    let map<string, value> saved ← xs[0] ↦ map<string, value>
    print saved["x"] ↦ signed
    if (saved["y"] ↦ string) ≡ "word" { print 85 }
    print data["x"] ↦ signed
    print xs.length()
}
"#;
    run_and_assert(source, &[83, 83, 84, 5, 85, 9, 1]);
}

#[test]
fn list_mutation_optional_value_map_clif() {
    let source = r#"+++
locale = "en"
+++
fn present() → map<string, value> ∪ none {
    print 86
    mut map<string, value> data ← empty
    data["x"] ← 6 ↦ value
    return data
}
fn missing() → map<string, value> ∪ none { return null }
main {
    mut list<value ∪ none> xs ← []
    xs.insert(0, present())
    xs.insert(1, missing())
    do { xs.insert(-1, present()) } catch err { print 87 }
    let value zero ← 0 ↦ value
    let value first ← xs.get(0) coalesce zero
    let map<string, value> mapped ← first ↦ map<string, value>
    print mapped["x"] ↦ signed
    let value nine ← 9 ↦ value
    let value absent ← xs.get(1) coalesce nine
    print absent ↦ signed
    print xs.length()
}
"#;
    run_and_assert(source, &[86, 86, 87, 6, 9, 2]);
}

#[test]
fn list_mutation_contextual_optional_nested_list_projections_clif() {
    for argument in ["present()", "saved", "rows.get(0)", "holder.item", "options[0]"] {
        let source = format!(
            r#"+++
locale = "en"
+++
class Holder {{ mut list<list<signed>> ∪ none item }}
fn present() → list<list<signed>> ∪ none {{ return [[1, 2]] }}
main {{
    let list<list<signed>> ∪ none saved ← present()
    let list<list<list<signed>>> rows ← [[[1, 2]]]
    let Holder holder ← Holder {{ item = present() }}
    let list<list<list<signed>> ∪ none> options ← [present()]
    mut list<value ∪ none> xs ← []
    xs.insert(0, {argument})
    let value fallback ← 0 ↦ value
    let value first ← xs.get(0) coalesce fallback
    let list<value> outer ← first ↦ list<value>
    let list<value> inner ← outer[0] ↦ list<value>
    print inner[0] ↦ signed
    print inner[1] ↦ signed
}}
"#
        );
        run_and_assert(&source, &[1, 2]);
    }
}

#[test]
fn list_mutation_contextual_optional_scalar_projections_clif() {
    let source = r#"+++
locale = "en"
+++
class Holder { mut i32 ∪ none item }
fn number() → i32 ∪ none { return 7 }
main {
    let Holder holder ← Holder { item = number() }
    let list<i32 ∪ none> options ← [number(), null]
    let list<i32> numbers ← [8]
    let list<bool ∪ none> flags ← [true, null]
    let list<string ∪ none> words ← ["word", null]
    let list<ascii ∪ none> letters ← ['A', null]
    mut list<value ∪ none> xs ← []
    xs.insert(0, holder.item)
    xs.insert(1, options[0])
    xs.insert(2, numbers.get(0))
    xs.insert(3, options[1])
    xs.insert(4, flags[0])
    xs.insert(5, flags[1])
    xs.insert(6, words[0])
    xs.insert(7, words[1])
    xs.insert(8, letters[0])
    xs.insert(9, letters[1])
    let value fallback ← 9 ↦ value
    let value fallback2 ← 9 ↦ value
    let value fallback3 ← 9 ↦ value
    let value fallback4 ← 9 ↦ value
    let value first ← xs.get(0) coalesce fallback
    let value second ← xs.get(1) coalesce fallback2
    let value third ← xs.get(2) coalesce fallback3
    let value fourth ← xs.get(3) coalesce fallback4
    print first ↦ signed
    print second ↦ signed
    print third ↦ signed
    print fourth ↦ signed
    let value true_fallback ← false ↦ value
    let value false_fallback ← false ↦ value
    let value fifth ← xs.get(4) coalesce true_fallback
    let value sixth ← xs.get(5) coalesce false_fallback
    if (fifth ↦ bool) { print 10 }
    if (sixth ↦ bool) ≡ false { print 11 }
    let value word_fallback ← "missing" ↦ value
    let value missing_fallback ← "missing" ↦ value
    let value seventh ← xs.get(6) coalesce word_fallback
    let value eighth ← xs.get(7) coalesce missing_fallback
    if (seventh ↦ string) ≡ "word" { print 12 }
    if (eighth ↦ string) ≡ "missing" { print 13 }
    let value ninth_fallback ← "missing" ↦ value
    let value tenth_fallback ← "missing" ↦ value
    let value ninth ← xs.get(8) coalesce ninth_fallback
    let value tenth ← xs.get(9) coalesce tenth_fallback
    if (ninth ↦ string) ≡ "A" { print 14 }
    if (tenth ↦ string) ≡ "missing" { print 15 }
}
"#;
    run_and_assert(source, &[7, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
}

#[test]
fn list_mutation_optional_nested_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn present() → list<list<signed>> ∪ none {
    print 86
    return [[4, 5]]
}
fn missing() → list<list<signed>> ∪ none { return null }
main {
    mut list<value ∪ none> xs ← []
    xs.insert(0, present())
    xs.insert(1, missing())
    do { xs.insert(-1, present()) } catch err { print 87 }
    let value zero ← 0 ↦ value
    let value first ← xs.get(0) coalesce zero
    let list<value> outer ← first ↦ list<value>
    let list<value> row ← outer[0] ↦ list<value>
    print row[0] ↦ signed
    print row[1] ↦ signed
    let value nine ← 9 ↦ value
    let value absent ← xs.get(1) coalesce nine
    print absent ↦ signed
    print xs.length()
}
"#;
    run_and_assert(source, &[86, 86, 87, 4, 5, 9, 2]);
}

#[test]
fn list_mutation_map_collection_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn make() → map<string, list<signed>> {
    print 90
    mut map<string, list<signed>> item ← empty
    item["x"] ← [4, 5]
    return item
}
main {
    mut map<string, list<signed>> item ← make()
    let list<map<string, list<signed>>> items ← [item]
    mut list<value> xs ← []
    xs.insert(0, item)
    xs.insert(1, items)
    item["x"][0] ← 9
    do { xs.insert(-1, make()) } catch err { print 91 }
    let map<string, value> saved ← xs[0] ↦ map<string, value>
    let list<value> inner ← saved["x"] ↦ list<value>
    let list<value> saved_items ← xs[1] ↦ list<value>
    let map<string, value> saved_item ← saved_items[0] ↦ map<string, value>
    let list<value> inner2 ← saved_item["x"] ↦ list<value>
    print inner[0] ↦ signed
    print inner[1] ↦ signed
    print inner2[0] ↦ signed
    print item["x"][0]
    print xs.length()
}
"#;
    run_and_assert(source, &[90, 90, 91, 4, 5, 4, 9, 2]);
}

#[test]
fn list_mutation_optional_into_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn present() → map<string, int> ∪ none {
    print 1
    mut map<string, int> data ← empty
    data["n"] ← 9
    return data
}
fn absent() → map<string, int> ∪ none { return null }
main {
    mut list<value> xs ← []
    xs.insert(0, present())
    xs.insert(1, absent())
    do { xs.insert(-1, present()) } catch err { print 2 }
    let map<string, value> mapped ← xs[0] ↦ map<string, value>
    print mapped["n"] ↦ signed
    if xs[1] ⊨ none { print 3 }
    print xs.length()
}
"#;
    run_and_assert(source, &[1, 1, 2, 9, 3, 2]);
}

#[test]
fn list_mutation_optional_list_and_scalar_into_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn present() → list<list<signed>> ∪ none { return [[4, 5]] }
fn absent() → list<list<signed>> ∪ none { return null }
fn number() → i32 ∪ none { return 17 }
fn missing_number() → i32 ∪ none { return null }
main {
    mut list<value> xs ← []
    xs.insert(0, present())
    xs.insert(1, absent())
    xs.insert(2, number())
    xs.insert(3, missing_number())
    let list<value> outer ← xs[0] ↦ list<value>
    let list<value> inner ← outer[0] ↦ list<value>
    print inner[0] ↦ signed
    print inner[1] ↦ signed
    if xs[1] ⊨ none { print 1 }
    print xs[2] ↦ signed
    if xs[3] ⊨ none { print 2 }
    print xs.length()
}
"#;
    run_and_assert(source, &[4, 5, 1, 17, 2, 4]);
}

#[test]
fn list_mutation_map_wide_value_clif() {
    let source = r#"+++
locale = "en"
+++
main {
    let u128 big ← "18446744073709551616" ↦ u128 ⊥ 0
    mut map<string, u128> numbers ← empty
    numbers["n"] ← big
    mut list<value> xs ← []
    xs.insert(0, numbers)
    numbers["n"] ← 2
    let map<string, value> saved ← xs[0] ↦ map<string, value>
    let string actual ← "§{x}"(x: saved["n"])
    if actual ≡ "18446744073709551616" { print 1 }
    print xs.length()
}
"#;
    run_and_assert(source, &[1, 1]);
}

#[test]
fn list_mutation_optional_list_of_maps_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn make() → list<map<string, int>> ∪ none {
    print 40
    mut map<string, int> item ← empty
    item["x"] ← 7
    return [item]
}
fn absent() → list<map<string, int>> ∪ none { return null }
main {
    mut list<value ∪ none> xs ← []
    xs.insert(0, make())
    xs.insert(1, absent())
    do { xs.insert(-1, make()) } catch err { print 41 }
    let value fallback ← 0 ↦ value
    let value first ← xs.get(0) coalesce fallback
    let list<value> items ← first ↦ list<value>
    let map<string, value> item ← items[0] ↦ map<string, value>
    print item["x"] ↦ signed
    let value nine ← 9 ↦ value
    let value second ← xs.get(1) coalesce nine
    print second ↦ signed
    print xs.length()
}
"#;
    run_and_assert(source, &[40, 40, 41, 7, 9, 2]);
}

#[test]
fn list_mutation_instant_list_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn stamps(list<instant> seed) → list<instant> {
    print 80
    return seed
}
main {
    let instant first ← "1979-05-27T07:32:00Z" ↦ instant
    mut list<instant> seed ← [first]
    mut list<value> xs ← []
    xs.insert(0, stamps(seed))
    do { xs.insert(-1, stamps(seed)) } catch err { print 81 }
    let list<value> boxed ← xs[0] ↦ list<value>
    let instant back ← boxed[0] ↦ instant
    if (back ↦ string) ≡ "1979-05-27T07:32:00Z" { print 82 }
    print xs.length()
}
"#;
    run_and_assert(source, &[80, 80, 81, 82, 1]);
}

#[test]
fn list_mutation_instant_map_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn stamps(instant stamp) → map<string, instant> {
    print 83
    mut map<string, instant> item ← empty
    item["stamp"] ← stamp
    return item
}
main {
    let instant stamp ← "1970-01-01T00:00:00Z" ↦ instant
    mut list<value> xs ← []
    xs.insert(0, stamps(stamp))
    do { xs.insert(-1, stamps(stamp)) } catch err { print 84 }
    let map<string, value> boxed ← xs[0] ↦ map<string, value>
    let instant back ← boxed["stamp"] ↦ instant
    if (back ↦ string) ≡ "1970-01-01T00:00:00Z" { print 85 }
    print xs.length()
}
"#;
    run_and_assert(source, &[83, 83, 84, 85, 1]);
}

#[test]
fn list_mutation_byte_list_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn blobs() → list<b8> {
    print 86
    return |41 42|
}
main {
    mut list<value> xs ← []
    xs.insert(0, blobs())
    do { xs.insert(-1, blobs()) } catch err { print 87 }
    let list<b8> back ← xs[0] ↦ list<b8>
    if (back ↦ string) ≡ "AB" { print 88 }
    print xs.length()
}
"#;
    run_and_assert(source, &[86, 86, 87, 88, 1]);
}

#[test]
fn list_mutation_half_float_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn halves() → list<f16> {
    print 90
    return [1.5, 2.5]
}
main {
    let f16 half ← 1.5 ↦ f16
    mut list<value> xs ← []
    xs.insert(0, half)
    do { xs.insert(-1, half) } catch err { print 91 }
    let float back ← xs[0] ↦ float
    if back ≡ 1.5 { print 92 }
    xs.insert(1, halves())
    do { xs.insert(-1, halves()) } catch err { print 93 }
    let list<value> boxed ← xs[1] ↦ list<value>
    let float first ← boxed[0] ↦ float
    if first ≡ 1.5 { print 94 }
    print xs.length()
}
"#;
    run_and_assert(source, &[91, 92, 90, 90, 93, 94, 2]);
}

#[test]
fn list_mutation_bfloat_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn halves() → list<bf16> {
    print 95
    return [1.5, 2.5]
}
main {
    let bf16 half ← 1.5 ↦ bf16
    mut list<value> xs ← []
    xs.insert(0, half)
    do { xs.insert(-1, half) } catch err { print 96 }
    let float back ← xs[0] ↦ float
    if back ≡ 1.5 { print 97 }
    xs.insert(1, halves())
    do { xs.insert(-1, halves()) } catch err { print 98 }
    let list<value> boxed ← xs[1] ↦ list<value>
    let float first ← boxed[0] ↦ float
    if first ≡ 1.5 { print 99 }
    print xs.length()
}
"#;
    run_and_assert(source, &[96, 97, 95, 95, 98, 99, 2]);
}

#[test]
fn list_mutation_half_float_map_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn data() → map<string, f16> {
    print 100
    mut map<string, f16> result ← empty
    result["key"] ← 1.5 ↦ f16
    return result
}
main {
    mut map<string, f16> values ← data()
    mut list<value> xs ← []
    xs.insert(0, values)
    values["key"] ← 9.5 ↦ f16
    do { xs.insert(-1, data()) } catch err { print 102 }
    let map<string, value> boxed ← xs[0] ↦ map<string, value>
    let float back ← boxed["key"] ↦ float
    if back ≡ 1.5 { print 101 }
    let float live ← values["key"] ↦ float
    if live ≡ 9.5 { print 103 }
    print xs.length()
}
"#;
    run_and_assert(source, &[100, 100, 102, 101, 103, 1]);
}

#[test]
fn list_mutation_bfloat_map_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn data() → map<string, bf16> {
    print 104
    mut map<string, bf16> result ← empty
    result["key"] ← 2.5 ↦ bf16
    return result
}
main {
    mut map<string, bf16> values ← data()
    mut list<value> xs ← []
    xs.insert(0, values)
    values["key"] ← 9.5 ↦ bf16
    do { xs.insert(-1, data()) } catch err { print 105 }
    let map<string, value> boxed ← xs[0] ↦ map<string, value>
    let float back ← boxed["key"] ↦ float
    if back ≡ 2.5 { print 106 }
    let float live ← values["key"] ↦ float
    if live ≡ 9.5 { print 107 }
    print xs.length()
}
"#;
    run_and_assert(source, &[104, 104, 105, 106, 107, 1]);
}

#[test]
fn list_mutation_float32_map_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn data() → map<string, f32> {
    print 108
    mut map<string, f32> result ← empty
    result["key"] ← 1.5 ↦ f32
    return result
}
main {
    mut map<string, f32> values ← data()
    mut list<value> xs ← []
    xs.insert(0, values)
    values["key"] ← 9.5 ↦ f32
    do { xs.insert(-1, data()) } catch err { print 109 }
    let map<string, value> boxed ← xs[0] ↦ map<string, value>
    let float back ← boxed["key"] ↦ float
    if back ≡ 1.5 { print 110 }
    let float live ← values["key"] ↦ float
    if live ≡ 9.5 { print 111 }
    print xs.length()
}
"#;
    run_and_assert(source, &[108, 108, 109, 110, 111, 1]);
}

#[test]
fn list_mutation_decimal_value_remains_refused_clif() {
    use crate::codegen::Target;
    use crate::driver::{Config, ModuleCompileRequest, Session, compile};
    for (bind, value, optional) in [
        ("let d64 d ← 1.5", "d", ""),
        ("let d64 d ← 1.5", "d", " ∪ none"),
        ("let d64 d ← 1.5\n    let list<d64> ys ← [d]", "ys", ""),
        ("let d64 d ← 1.5\n    let list<d64 ∪ none> opts ← [d]", "opts", ""),
        ("let d64 d ← 1.5\n    mut map<string, d64> m ← empty\n    m[\"k\"] ← d", "m", ""),
    ] {
        let source = format!(
            "+++\nlocale = \"en\"\n+++\nmain {{\n    {bind}\n    mut list<value{optional}> xs ← []\n    xs.insert(0, {value})\n}}\n"
        );
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root(),
        );
        let result = compile(&session, "decimal-value.fab", &source, ModuleCompileRequest::default());
        assert!(!result.success(), "{bind}");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.issue() == Some("unsupported_mir_lowering_list_insert_element_conversion_not_yet")),
            "{bind}: {:?}",
            result.diagnostics
        );
    }
}
