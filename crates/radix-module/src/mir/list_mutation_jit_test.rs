#![cfg(feature = "private-tests")]
//! Driver-to-native execution of checked list mutations.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};

static OUTPUT: std::sync::Mutex<Vec<i64>> = std::sync::Mutex::new(Vec::new());
static EXECUTION: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe extern "C" fn print_int(_: *const std::ffi::c_void, _: i32, value: i64) {
    OUTPUT.lock().unwrap().push(value);
}

#[test]
fn list_mutation_executes_clif() {
    let source = r#"+++
locale = "en"
+++
fn wrap(list<signed> xs) → list<signed> ∪ none {
    return xs
}

fn change(mut list<signed> xs) → void ⇥ string {
    xs.swap(0, xs.length())
}

fn value() → signed {
    print 90
    return 8
}

class Holder {
    mut list<signed> values
}

main {
    mut list<signed> xs ← [1, 2]
    xs.insert(xs.length(), 7)
    xs.swap(0, xs.length() - 1)
    print xs[0]
    print xs[1]
    print xs[2]
    do {
        xs.insert(-1, value())
    } catch err {
        print 91
    }
    print xs[0]
    print xs.length()
    do {
        xs.swap(0, 3)
    } catch err {
        print 92
    }
    print xs[0]
    mut list<signed> vacant ← []
    do {
        vacant.swap(0, 0)
    } catch err {
        print 93
    }
    vacant.insert(0, 9)
    print vacant[0]
    mut list<list<signed>> rows ← [[1, 2]]
    rows[0].insert(rows[0].length(), 7)
    rows[0].swap(0, rows[0].length() - 1)
    print rows[0][0]
    print rows[0][1]
    print rows[0][2]
    rows[0].insert(1, 6)
    rows[0].insert(0, 5)
    print rows[0][0]
    print rows[0][1]
    print rows[0][2]
    print rows[0][3]
    print rows[0][4]
    mut list<string> words ← ["a", "bb"]
    let string added ← "ccc"
    words.insert(1, added)
    words.swap(0, 2)
    print words[0].length()
    print words[1].length()
    print words[2].length()
    mut map<signed, list<signed>> table ← empty
    table[1] ← [3, 4]
    table[1].insert(table[1].length(), 5)
    table[1].swap(0, table[1].length() - 1)
    print table[1][0]
    print table[1][2]
    mut list<Holder> objects ← [Holder { values = [4, 5] }]
    objects[0].values.insert(objects[0].values.length(), 6)
    objects[0].values.swap(0, 2)
    print objects[0].values[0]
    print objects[0].values[2]
    mut list<signed> ∪ none maybe ← wrap([1, 2])
    maybe!insert(maybe!length(), 7)
    maybe!swap(0, maybe!length() - 1)
    print maybe![0]
    print maybe![2]
    do {
        maybe!insert(-1, value())
    } catch err {
        print 94
    }
    print maybe![0]
    mut list<signed> typed ← [1, 2]
    let i32 left ← 0
    let i32 right ← 1
    typed.insert(right, 8)
    typed.swap(left, right)
    print typed[0]
    print typed[1]
    do {
        change(mut typed)
    } catch err {
        print 95
    }
    print typed[0]
    print typed[1]
    mut list<i64> sized ← [1]
    let i32 narrow ← 6
    sized.insert(1, narrow)
    print sized[1]
}
"#;
    run_and_assert(
        source,
        &[
            7, 2, 1, 90, 91, 7, 3, 92, 7, 93, 9, 7, 2, 1, 5, 7, 6, 2, 1, 2, 3, 1, 5, 3, 6, 4, 7, 1, 90, 94, 7, 8, 1,
            95, 8, 1, 6,
        ],
    );
    for fixture in [
        include_str!("../../../../corpus/behavior/list-insert-swap-en/main.fab"),
        include_str!("../../../../corpus/behavior/list-insert-swap-la/main.fab"),
    ] {
        let (source, oracle) = fixture.split_once("+++ text stdout\n").unwrap();
        let expected: Vec<i64> = oracle.lines().map(|line| line.parse().unwrap()).collect();
        run_and_assert(source, &expected);
    }
}

#[test]
fn list_mutation_asserted_projected_receiver_clif() {
    let source = r#"+++
locale = "en"
+++
fn index() → signed {
    print 40
    return 0
}
fn value() → signed {
    print 41
    return 8
}
fn wrap(list<signed> xs) → list<signed> ∪ none {
    return xs
}
main {
    mut list<list<signed> ∪ none> rows ← [wrap([1, 2])]
    rows[index()]!insert(rows[0]!length(), 7)
    rows[index()]!swap(0, rows[0]!length() - 1)
    print rows[0]![0]
    print rows[0]![1]
    print rows[0]![2]
    do {
        rows[index()]!insert(-1, value())
    } catch err {
        print 42
    }
    print rows[0]![0]
    print rows[0]!length()
}
"#;
    run_and_assert(source, &[40, 40, 7, 2, 1, 40, 41, 42, 7, 3]);
}

#[test]
fn list_mutation_generic_clif() {
    let source = r#"+++
locale = "en"
+++
fn inject<T>(mut list<T> xs, T value) → void ⇥ string {
    xs.insert(0, value)
    xs.swap(0, 1)
}
main {
    mut list<signed> xs ← [8, 1]
    inject(mut xs, 7)
    print xs[0]
    print xs[1]
    print xs[2]
}
"#;
    run_and_assert(source, &[8, 7, 1]);
}

#[test]
fn list_mutation_asserted_member_receiver_clif() {
    let source = r#"+++
locale = "en"
+++
class Holder {
    mut list<signed> values
}
fn wrap() → Holder ∪ none {
    return Holder { values = [1, 2] }
}
main {
    mut Holder ∪ none holder ← wrap()
    holder!values.insert(holder!values.length(), 7)
    holder!values.swap(0, holder!values.length() - 1)
    print holder!values[0]
    print holder!values[2]
}
"#;
    run_and_assert(source, &[7, 1]);
}

#[test]
fn list_mutation_asserted_index_receiver_clif() {
    let source = r#"+++
locale = "en"
+++
fn index() → signed {
    print 40
    return 0
}
fn wrap() → list<list<signed>> ∪ none {
    return [[1, 2]]
}
main {
    mut list<list<signed>> ∪ none rows ← wrap()
    rows![index()].insert(rows![0].length(), 7)
    rows![index()].swap(0, rows![0].length() - 1)
    print rows![0][0]
    print rows![0][2]
    do {
        rows![index()].swap(0, 3)
    } catch err {
        print 41
    }
    print rows![0][0]
}
"#;
    run_and_assert(source, &[40, 40, 7, 1, 40, 41, 7]);
}

#[test]
fn list_mutation_nested_asserted_member_clif() {
    let source = r#"+++
locale = "en"
+++
class Holder {
    mut list<list<signed>> rows
}
fn wrap() → Holder ∪ none {
    return Holder { rows = [[1, 2]] }
}
fn index() → signed {
    print 40
    return 0
}
main {
    mut Holder ∪ none holder ← wrap()
    holder!rows[index()].insert(holder!rows[0].length(), 7)
    holder!rows[index()].swap(0, holder!rows[0].length() - 1)
    print holder!rows[0][0]
    print holder!rows[0][2]
}
"#;
    run_and_assert(source, &[40, 40, 7, 1]);
}

#[test]
fn list_mutation_insert_widened_optional_clif() {
    let source = r#"+++
locale = "en"
+++
fn value() → i32 {
    print 50
    return 9
}
fn optional() → i32 ∪ none {
    print 52
    let i32 x ← 11
    return x
}
fn absent() → i32 ∪ none {
    print 53
    return null
}
main {
    mut list<i64 ∪ none> xs ← [null]
    xs.insert(0, value())
    print xs.get(0) coalesce -1
    do {
        xs.insert(-1, value())
    } catch err {
        print 51
    }
    print xs.get(0) coalesce -1
    print xs.length()
    mut list<i64> plain ← [1]
    plain.insert(1, value())
    print plain[1]
    let i32 ∪ none present ← optional()
    let i32 ∪ none missing ← absent()
    xs.insert(0, present)
    xs.insert(1, missing)
    print xs.get(0) coalesce -1
    print xs.get(1) coalesce -1
    print xs.length()
}
"#;
    run_and_assert(source, &[50, 9, 50, 51, 9, 2, 50, 9, 52, 53, 11, -1, 4]);
}

#[test]
fn list_mutation_insert_widened_float_optional_clif() {
    let source = r#"+++
locale = "en"
+++
fn fraction() → f32 ∪ none {
    print 60
    let f32 x ← 1.5
    return x
}
fn absent() → f32 ∪ none {
    print 61
    return null
}
main {
    mut list<f64 ∪ none> values ← [null]
    values.insert(0, fraction())
    values.insert(1, absent())
    let f64 first ← values.get(0) coalesce 0.0
    let f64 second ← values.get(1) coalesce 2.0
    if first ≡ 1.5 {
        print 62
    }
    if second ≡ 2.0 {
        print 63
    }
    print values.length()
}
"#;
    run_and_assert(source, &[60, 61, 62, 63, 3]);
}

#[test]
fn list_mutation_insert_character_clif() {
    let source = r#"+++
locale = "en"
+++
fn letter() → char {
    print 70
    return 'Q'
}
fn optional_letter() → char ∪ none {
    print 73
    let char glyph ← 'Q'
    return glyph
}
fn absent() → char ∪ none {
    print 74
    return null
}
main {
    mut list<string> words ← []
    words.insert(0, letter())
    if words[0] ≡ "Q" {
        print 71
    }
    let char glyph ← letter()
    words.insert(1, glyph)
    words.insert(2, 'Z')
    if words[2] ≡ "Z" {
        print 77
    }
    do {
        words.insert(-1, letter())
    } catch err {
        print 72
    }
    print words.length()
    mut list<string ∪ none> optional_words ← [null]
    optional_words.insert(0, optional_letter())
    optional_words.insert(1, absent())
    if (optional_words.get(0) coalesce "") ≡ "Q" {
        print 75
    }
    if (optional_words.get(1) coalesce "missing") ≡ "missing" {
        print 76
    }
}
"#;
    run_and_assert(source, &[70, 71, 70, 77, 70, 72, 3, 73, 74, 75, 76]);
}

#[test]
fn list_mutation_insert_optional_element_clif() {
    let source = r#"+++
locale = "en"
+++
fn value() → signed {
    print 50
    return 9
}

main {
    mut list<signed ∪ none> xs ← [1, null]
    xs.insert(1, value())
    print xs.get(0) coalesce -1
    print xs.get(1) coalesce -1
    do {
        xs.insert(-1, value())
    } catch err {
        print 51
    }
    print xs.get(1) coalesce -1
    xs.insert(0, null)
    print xs.get(0) coalesce -1
    print xs.length()
    mut list<string> words ← []
    let string text ← "word"
    words.insert(0, text)
    words.swap(0, 0)
    print text.length()
    print words[0].length()
}
"#;
    run_and_assert(source, &[50, 1, 9, 50, 51, 9, -1, 4, 4, 4]);
}

fn run_and_assert(source: &str, expected: &[i64]) {
    let _guard = EXECUTION.lock().unwrap();
    faber_cli::package::register_clif_runtime();
    let mut symbols = crate::installed_clif_runtime().unwrap().symbols();
    for (name, address) in &mut symbols {
        if *name == "__faber_clif_v1_print_i64" {
            *address = print_int as *const u8;
        }
    }
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let result = compile(&session, "list-mutation.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::ClifJit(image)) = result.output else {
        panic!("no JIT image")
    };
    OUTPUT.lock().unwrap().clear();
    let mut status = None;
    // SAFETY: the host provides an arena for the entire JIT invocation.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((image.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
    assert_eq!(*OUTPUT.lock().unwrap(), expected);
}

#[test]
fn list_mutation_receiver_failure_precedes_arguments_clif() {
    const CHILD: &str = "RADIX_LIST_MUTATION_FAILURE_CHILD";
    if let Ok(case) = std::env::var(CHILD) {
        let call = match case.as_str() {
            "insert" => "rows[2].insert(0, value())",
            "swap" => "rows[2].swap(value(), value())",
            "nested" => "cube[2][value()].insert(0, value())",
            "asserted_insert" => "missing!insert(0, value())",
            "asserted_swap" => "missing!swap(value(), value())",
            "projected_insert" => "missing_rows[0]!insert(value(), value())",
            "projected_swap" => "missing_rows[0]!swap(value(), value())",
            "projected_oob" => "missing_rows[2]!insert(value(), value())",
            "member_insert" => "missing_holder!values.insert(value(), value())",
            "member_swap" => "missing_holder!values.swap(value(), value())",
            "asserted_index_none" => "missing_outer![value()].insert(value(), value())",
            "asserted_index_oob" => "present_outer![bad_index()].swap(value(), value())",
            "asserted_map_none" => "missing_map![bad_index()].insert(value(), value())",
            "asserted_map_none_swap" => "missing_map![bad_index()].swap(value(), value())",
            "asserted_map_key" => "present_map![bad_index()].swap(value(), value())",
            "asserted_map_key_insert" => "present_map![bad_index()].insert(value(), value())",
            "multiple_assertions_none" => "present_holder!maybe!insert(value(), value())",
            "nested_member_none" => "missing_holder!rows[value()].insert(value(), value())",
            "nested_member_oob" => "present_holder!rows[bad_index()].swap(value(), value())",
            "optional_value_oob" => "do { values.insert(-1, options[bad_index()]) } catch err { print 98765 }",
            _ => unreachable!(),
        };
        let source = format!(
            r#"+++
locale = "en"
+++
fn value() → signed {{
    print 98765
    return 0
}}
fn bad_index() → signed {{
    print 12345
    return 5
}}
fn absent_outer() → list<list<signed>> ∪ none {{
    return null
}}
fn present() → list<list<signed>> ∪ none {{
    return [[1]]
}}
fn absent_map() → map<signed, list<signed>> ∪ none {{
    return null
}}
fn present_map_value() → map<signed, list<signed>> ∪ none {{
    mut map<signed, list<signed>> values ← empty
    values[1] ← [2]
    return values
}}
class Holder {{
    mut list<signed> values
    mut list<list<signed>> rows
    mut list<signed> ∪ none maybe
}}
fn make_holder() → Holder ∪ none {{
    return Holder {{ values = [], rows = [[1]], maybe = null }}
}}
fn absent_holder() → Holder ∪ none {{
    return null
}}
fn absent() → list<signed> ∪ none {{
    return null
}}
main {{
    let list<i32 ∪ none> options ← [null]
    mut list<value ∪ none> values ← []
    mut list<list<signed>> rows ← [[1]]
    mut list<list<list<signed>>> cube ← [[[1]]]
    mut list<signed> ∪ none missing ← absent()
    mut list<list<signed> ∪ none> missing_rows ← [absent()]
    mut Holder ∪ none missing_holder ← absent_holder()
    mut Holder ∪ none present_holder ← make_holder()
    mut list<list<signed>> ∪ none missing_outer ← absent_outer()
    mut list<list<signed>> ∪ none present_outer ← present()
    mut map<signed, list<signed>> ∪ none missing_map ← absent_map()
    mut map<signed, list<signed>> ∪ none present_map ← present_map_value()
    {call}
}}
"#
        );
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "list-mutation-failure.fab", &source, ModuleCompileRequest::default());
        assert!(result.success(), "{:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(image)) = result.output else {
            panic!("no JIT image")
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(image.program)) {}
    }
    for case in [
        "insert",
        "swap",
        "nested",
        "asserted_insert",
        "asserted_swap",
        "projected_insert",
        "projected_swap",
        "projected_oob",
        "member_insert",
        "member_swap",
        "asserted_index_none",
        "asserted_index_oob",
        "asserted_map_none",
        "asserted_map_none_swap",
        "asserted_map_key",
        "asserted_map_key_insert",
        "multiple_assertions_none",
        "nested_member_none",
        "nested_member_oob",
        "optional_value_oob",
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::list_mutation_jit_test::list_mutation_receiver_failure_precedes_arguments_clif",
                "--nocapture",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "{case}: {output:?}");
        let expected = if case.starts_with("asserted_map_key") {
            "map missing key"
        } else if case != "projected_oob"
            && case != "asserted_index_oob"
            && case != "nested_member_oob"
            && (case.starts_with("asserted_")
                || case.starts_with("projected_")
                || case.starts_with("member_")
                || case.starts_with("nested_member_")
                || case == "multiple_assertions_none")
        {
            "unwrap"
        } else {
            "array index out of bounds"
        };
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected), "{case}: {output:?}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("98765"), "{case}: {output:?}");
        if case == "asserted_index_oob"
            || case == "nested_member_oob"
            || case == "optional_value_oob"
            || case.starts_with("asserted_map_key")
        {
            assert!(String::from_utf8_lossy(&output.stdout).contains("12345"), "{case}: {output:?}");
        } else if case.starts_with("asserted_map_none") {
            assert!(!String::from_utf8_lossy(&output.stdout).contains("12345"), "{case}: {output:?}");
        }
    }
}

#[test]
fn list_mutation_bounded_receivers_remain_refused_clif() {
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    for ty in ["list<signed, size 3>", "list<signed, [0 … 3]>"] {
        for call in ["insert(0, 4)", "swap(0, 0)"] {
            let source = format!("+++\nlocale = \"en\"\n+++\nmain {{\n    mut {ty} xs ← [1]\n    xs.{call}\n}}\n");
            let result = compile(&session, "bounded-mutation.fab", &source, ModuleCompileRequest::default());
            assert!(!result.success(), "{ty}.{call}");
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.issue() == Some("unsupported_mir_lowering_bounded_list_insert_swap_not_yet")),
                "{ty}.{call}: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn list_mutation_multiple_assertions_clif() {
    let source = r#"+++
locale = "en"
+++
class Holder {
    mut list<signed> ∪ none values
}
fn wrap() → Holder ∪ none {
    return Holder { values = [1, 2] }
}
fn value() → signed {
    print 40
    return 9
}
main {
    mut Holder ∪ none holder ← wrap()
    holder!values!insert(holder!values!length(), 7)
    holder!values!swap(0, holder!values!length() - 1)
    print holder!values![0]
    print holder!values![2]
    do {
        holder!values!insert(-1, value())
    } catch err {
        print 41
    }
    print holder!values![0]
    print holder!values!length()
}
"#;
    run_and_assert(source, &[7, 1, 40, 41, 7, 3]);
}

#[test]
fn list_mutation_instant_widening_clif() {
    let source = r#"+++
locale = "en"
+++
fn value(instant<ms> result) → instant<ms> {
    print 40
    return result
}
fn present(instant<ms> result) → instant<ms> ∪ none {
    return value(result)
}
fn absent() → instant<ms> ∪ none {
    return null
}
main {
    let instant<us> expected ← "1969-12-31T23:59:59.500000Z" ↦ instant<us>
    let instant<ms> source ← "1969-12-31T23:59:59.500Z" ↦ instant<ms>
    mut list<instant<us>> xs ← []
    xs.insert(0, value(source))
    if xs[0] ≡ expected { print 41 }
    do {
        xs.insert(-1, value(source))
    } catch err {
        print 42
    }
    print xs.length()
    mut list<instant<us> ∪ none> ys ← [null]
    ys.insert(0, present(source))
    ys.insert(1, absent())
    let instant<us> fallback ← "1970-01-01T00:00:00Z" ↦ instant<us>
    let instant<us> actual ← ys.get(0) coalesce fallback
    let instant<us> missing ← ys.get(1) coalesce fallback
    if actual ≡ expected { print 43 }
    if missing ≡ fallback { print 44 }
    print ys.length()
}
"#;
    run_and_assert(source, &[40, 41, 40, 42, 1, 40, 43, 44, 3]);
}

#[test]
fn list_mutation_optional_ascii_widening_clif() {
    let source = r#"+++
locale = "en"
+++
fn present() → ascii ∪ none {
    print 10
    let ascii value ← 'A'
    return value
}
fn bounded() → ascii<size 1> ∪ none {
    print 15
    let ascii<size 1> value ← 'B'
    return value
}
fn missing() → ascii ∪ none {
    print 11
    return null
}
main {
    mut list<string ∪ none> words ← [null]
    let ascii ∪ none saved ← present()
    words.insert(0, saved)
    words.insert(1, saved)
    words.insert(2, missing())
    let ascii<size 1> ∪ none letter ← bounded()
    words.insert(3, letter)
    if (words.get(3) coalesce "") ≡ "B" {
        print 16
    }
    if (words.get(0) coalesce "") ≡ "A" {
        print 12
    }
    if (words.get(2) coalesce "missing") ≡ "missing" {
        print 13
    }
    do {
        words.insert(-1, present())
    } catch err {
        print 14
    }
    print words.length()
}
"#;
    run_and_assert(source, &[10, 11, 15, 16, 12, 13, 10, 14, 5]);
}

#[test]
fn list_mutation_asserted_map_index_clif() {
    let source = r#"+++
locale = "en"
+++
fn wrap(map<signed, list<signed>> values) → map<signed, list<signed>> ∪ none {
    return values
}
fn wrap_text(map<string, list<signed>> values) → map<string, list<signed>> ∪ none {
    return values
}
fn key() → signed {
    print 20
    return 1
}
main {
    mut map<signed, list<signed>> initial ← empty
    initial[1] ← [3, 4]
    mut map<signed, list<signed>> ∪ none table ← wrap(initial)
    table![key()].insert(table![1].length(), 5)
    table![key()].swap(0, table![1].length() - 1)
    print table![1][0]
    print table![1][2]
    do {
        table![key()].insert(-1, 6)
    } catch err {
        print 21
    }
    print table![1].length()
    print table![1][0]
    do {
        table![key()].swap(0, 3)
    } catch err {
        print 22
    }
    print table![1][0]
    print table![1][2]
    mut map<string, list<signed>> text_initial ← empty
    text_initial["x"] ← [7, 8]
    mut map<string, list<signed>> ∪ none texts ← wrap_text(text_initial)
    let string name ← "x"
    texts![name].insert(texts!["x"].length(), 9)
    texts!["x"].swap(0, 2)
    print texts![name][0]
    print texts![name][2]
}
"#;
    run_and_assert(source, &[20, 20, 5, 3, 20, 21, 3, 5, 20, 22, 5, 3, 9, 7]);
}

#[test]
fn list_mutation_scalar_value_widening_clif() {
    let source = r#"+++
locale = "en"
+++
fn value() → signed {
    print 40
    return 7
}
fn other() → f32 {
    print 45
    return 2.5
}
main {
    mut list<value> xs ← []
    xs.insert(0, value())
    xs.insert(1, true)
    let string text ← "hello"
    xs.insert(2, text)
    let f32 fraction ← 1.5
    xs.insert(3, fraction)
    xs.insert(4, other())
    xs.insert(5, 2 + 3)
    xs.insert(6, -7)
    let i32 n ← 4
    xs.insert(7, -n)
    xs.insert(8, -1.5)
    let f32 f ← 2.5
    xs.insert(9, -f)
    xs.insert(10, ¬ false)
    do {
        xs.insert(-1, value())
    } catch err {
        print 41
    }
    print xs[0] ↦ signed
    if xs[1] ↦ bool { print 42 }
    if (xs[2] ↦ string) ≡ "hello" { print 43 }
    if (xs[3] ↦ float) ≡ 1.5 { print 44 }
    if (xs[4] ↦ float) ≡ 2.5 { print 46 }
    print xs[5] ↦ signed
    print xs[6] ↦ signed
    print xs[7] ↦ signed
    if (xs[8] ↦ float) ≡ -1.5 { print 52 }
    if (xs[9] ↦ float) ≡ -2.5 { print 53 }
    if xs[10] ↦ bool { print 55 }
    print xs.length()
}
"#;
    run_and_assert(source, &[40, 45, 40, 41, 7, 42, 43, 44, 46, 5, -7, -4, 52, 53, 55, 11]);
}

#[test]
fn list_mutation_unsigned_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn high() → u64 {
    print 80
    let u64 n ← "18446744073709551615" ↦ u64 ⊥ 0
    return n
}
main {
    mut list<value> xs ← []
    let u64 low ← 7
    xs.insert(0, low)
    xs.insert(1, high())
    do {
        xs.insert(-1, high())
    } catch err {
        print 81
    }
    print xs[0] ↦ signed
    if (xs[0] ↦ float) ≡ 7.0 { print 79 }
    let string text ← "§{x}"(x: xs[1])
    if text ≡ "18446744073709551615" { print 82 }
    let list<u64> numbers ← [7, 8]
    xs.insert(2, numbers)
    let list<value> boxed ← xs[2] ↦ list<value>
    print boxed[0] ↦ signed
    let string second ← "§{x}"(x: boxed[1])
    if second ≡ "8" { print 83 }
    print xs.length()
}
"#;
    run_and_assert(source, &[80, 80, 81, 7, 79, 82, 7, 83, 3]);
}

#[test]
fn list_mutation_optional_unsigned_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn present() → u64 ∪ none {
    print 84
    let u64 n ← 17
    return n
}
fn absent() → u64 ∪ none { return null }
main {
    mut list<value ∪ none> xs ← []
    xs.insert(0, present())
    xs.insert(1, absent())
    let value fallback ← 0 ↦ value
    let value first ← xs.get(0) coalesce fallback
    let string text ← "§{x}"(x: first)
    if text ≡ "17" { print 85 }
    let value fallback2 ← 0 ↦ value
    let value second ← xs.get(1) coalesce fallback2
    print second ↦ signed
    print xs.length()
}
"#;
    run_and_assert(source, &[84, 85, 0, 2]);
}

#[test]
fn list_mutation_wide_value_widening_clif() {
    for value in ["source()", "saved"] {
        let source = format!(
            "+++\nlocale = \"en\"\n+++\nfn source() → u128 {{ return 1 }}\nmain {{\n    let u128 saved ← source()\n    mut list<value> xs ← []\n    xs.insert(0, {value})\n    print xs[0] ↦ signed\n}}\n"
        );
        run_and_assert(&source, &[1]);
    }
}

#[test]
fn list_mutation_optional_value_widening_clif() {
    let source = r#"+++
locale = "en"
+++
fn source() → f32 {
    return 1.5
}
fn present() → f32 ∪ none {
    print 49
    let f32 x ← 2.5
    return x
}
fn absent() → f32 ∪ none { return null }
fn integer() → i32 ∪ none {
    let i32 x ← -17
    return x
}
main {
    mut list<value ∪ none> xs ← [null]
    xs.insert(0, source())
    xs.insert(1, present())
    xs.insert(2, absent())
    let f32 ∪ none saved ← present()
    xs.insert(3, saved)
    let value ∪ none existing ← 11 ↦ value
    xs.insert(4, existing)
    xs.insert(5, integer())
    let i32 n ← 6
    xs.insert(6, -n)
    xs.insert(7, -2.5)
    do {
        xs.insert(-1, present())
    } catch err {
        print 50
    }
    let value zero ← 0 ↦ value
    let value zero5 ← 0 ↦ value
    let value zero4 ← 0 ↦ value
    let value zero3 ← 0 ↦ value
    let value zero2 ← 0 ↦ value
    let value nine ← 9 ↦ value
    let value result ← xs.get(0) coalesce zero
    if (result ↦ float) ≡ 1.5 { print 47 }
    let value result2 ← xs.get(1) coalesce zero2
    if (result2 ↦ float) ≡ 2.5 { print 48 }
    let value result3 ← xs.get(2) coalesce nine
    print result3 ↦ signed
    let value result4 ← xs.get(3) coalesce zero3
    if (result4 ↦ float) ≡ 2.5 { print 51 }
    let value result5 ← xs.get(4) coalesce zero4
    print result5 ↦ signed
    let value result6 ← xs.get(5) coalesce zero5
    print result6 ↦ signed
    let value zero7 ← 0 ↦ value
    let value zero8 ← 0 ↦ value
    let value result7 ← xs.get(6) coalesce zero7
    print result7 ↦ signed
    let value result8 ← xs.get(7) coalesce zero8
    if (result8 ↦ float) ≡ -2.5 { print 54 }
    print xs.length()
}
"#;
    run_and_assert(source, &[49, 49, 49, 50, 47, 48, 9, 51, 11, -17, -6, 54, 9]);
}

#[test]
fn list_mutation_open_data_unwrap_clif() {
    let source = r#"+++
locale = "en"
+++
fn zero() → value {
    print 60
    return 0 ↦ value
}
main {
    let value ∪ none existing ← 11 ↦ value
    let value coalesced ← existing coalesce zero()
    print coalesced ↦ signed
    mut list<value> xs ← []
    xs.insert(0, coalesced)
    print xs[0] ↦ signed
}
"#;
    run_and_assert(source, &[11, 11]);
}

#[test]
fn list_mutation_collection_value_widening_clif() {
    let source = r#"+++
locale = "en"
+++
fn items() → list<signed> {
    print 70
    return [8, 9]
}
main {
    mut list<value> xs ← []
    xs.insert(0, items())
    mut list<signed> saved ← [3, 4]
    xs.insert(1, saved)
    saved[0] ← 33
    print saved[0]
    let list<string> words ← ["test"]
    xs.insert(2, words)
    let list<bool> flags ← [true, false]
    xs.insert(3, flags)
    do {
        xs.insert(-1, items())
    } catch err {
        print 71
    }
    let list<value> first ← xs[0] ↦ list<value>
    let list<value> second ← xs[1] ↦ list<value>
    print first[0] ↦ signed
    print first[1] ↦ signed
    print second[0] ↦ signed
    print second[1] ↦ signed
    let list<value> third ← xs[2] ↦ list<value>
    if (third[0] ↦ string) ≡ "test" { print 72 }
    let list<value> fourth ← xs[3] ↦ list<value>
    if fourth[0] ↦ bool { print 73 }
    if ¬ (fourth[1] ↦ bool) { print 74 }
    print xs.length()
}
"#;
    run_and_assert(source, &[70, 33, 70, 71, 8, 9, 3, 4, 72, 73, 74, 4]);
}

#[test]
fn list_mutation_sized_collection_value_clif() {
    let source = r#"+++
locale = "en"
+++
main {
    mut list<i32> values ← [-12, 2]
    mut list<value> xs ← []
    xs.insert(0, values)
    values[0] ← 10
    let list<f32> floats ← [1.5, -2.5]
    xs.insert(1, floats)
    let list<value> first ← xs[0] ↦ list<value>
    print first[0] ↦ signed
    print first[1] ↦ signed
    let list<value> second ← xs[1] ↦ list<value>
    if (second[0] ↦ float) ≡ 1.5 { print 17 }
    if (second[1] ↦ float) ≡ -2.5 { print 18 }
    print xs.length()
}
"#;
    run_and_assert(source, &[-12, 2, 17, 18, 2]);
}

#[test]
fn list_mutation_wide_collection_value_clif() {
    let source = r#"+++
locale = "en"
+++
fn number() → u128 {
    print 40
    return "18446744073709551616" ↦ u128 ⊥ 0
}
fn numbers() → list<u128> { return [1, number()] }
main {
    mut list<u128> values ← numbers()
    mut list<value> xs ← []
    xs.insert(0, values)
    values[0] ← 9
    do { xs.insert(-1, numbers()) } catch err { print 41 }
    let list<value> boxed ← xs[0] ↦ list<value>
    print boxed[0] ↦ signed
    let string text ← "§{x}"(x: boxed[1])
    if text ≡ "18446744073709551616" { print 42 }
    print xs.length()
}
"#;
    run_and_assert(source, &[40, 40, 41, 1, 42, 1]);
}

#[path = "list_mutation_wide_jit_test.rs"]
mod wide_test;
