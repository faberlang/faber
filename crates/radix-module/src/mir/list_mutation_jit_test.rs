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
fn wrap(list<int> xs) → list<int> ∪ none {
    return xs
}

fn change(mut list<int> xs) → void ⇥ string {
    xs.swap(0, xs.length())
}

fn value() → int {
    print 90
    return 8
}

class Holder {
    mut list<int> values
}

main {
    mut list<int> xs ← [1, 2]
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
    mut list<int> vacant ← []
    do {
        vacant.swap(0, 0)
    } catch err {
        print 93
    }
    vacant.insert(0, 9)
    print vacant[0]
    mut list<list<int>> rows ← [[1, 2]]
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
    mut map<int, list<int>> table ← empty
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
    mut list<int> ∪ none maybe ← wrap([1, 2])
    maybe!.insert(maybe!.length(), 7)
    maybe!.swap(0, maybe!.length() - 1)
    print maybe![0]
    print maybe![2]
    do {
        maybe!.insert(-1, value())
    } catch err {
        print 94
    }
    print maybe![0]
    mut list<int> typed ← [1, 2]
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
fn list_mutation_generic_clif() {
    let source = r#"+++
locale = "en"
+++
fn inject<T>(mut list<T> xs, T value) → void ⇥ string {
    xs.insert(0, value)
    xs.swap(0, 1)
}
main {
    mut list<int> xs ← [8, 1]
    inject(mut xs, 7)
    print xs[0]
    print xs[1]
    print xs[2]
}
"#;
    run_and_assert(source, &[8, 7, 1]);
}

#[test]
fn list_mutation_insert_optional_element_clif() {
    let source = r#"+++
locale = "en"
+++
fn value() → int {
    print 50
    return 9
}

main {
    mut list<int ∪ none> xs ← [1, null]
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
            "asserted_insert" => "missing!.insert(0, value())",
            "asserted_swap" => "missing!.swap(value(), value())",
            _ => unreachable!(),
        };
        let source = format!(
            r#"+++
locale = "en"
+++
fn value() → int {{
    print 98765
    return 0
}}
fn absent() → list<int> ∪ none {{
    return null
}}
main {{
    mut list<list<int>> rows ← [[1]]
    mut list<list<list<int>>> cube ← [[[1]]]
    mut list<int> ∪ none missing ← absent()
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
    for case in ["insert", "swap", "nested", "asserted_insert", "asserted_swap"] {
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
        let expected = if case.starts_with("asserted_") {
            "unwrap"
        } else {
            "array index out of bounds"
        };
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected), "{case}: {output:?}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("98765"), "{case}: {output:?}");
    }
}

#[test]
fn list_mutation_bounded_receivers_remain_refused_clif() {
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    for ty in ["list<int, size 3>", "list<int, [0 … 3]>"] {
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
