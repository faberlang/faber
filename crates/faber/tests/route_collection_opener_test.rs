#![cfg(feature = "mir-clif")]

use radix::module::codegen::Target;
use radix::module::driver::Config;

#[test]
fn answer_routes_unbox_collection_openers_in_clif_jit() {
    let source = r##"+++ toml
locale = "en"

+++ faber
@ answer '@faberlang/pagina:dom_text_set'
fn mock_text_set(list<string> args) → string {
    return "set §=§"(args[0], args[1])
}

@ answer '@faberlang/pagina:sum_ints'
fn mock_sum(list<signed> xs) → signed {
    mut signed total ← 0
    for from xs let x {
        total ← total + x
    }
    return total
}

@ answer '@faberlang/pagina:map_lookup'
fn mock_lookup(map<string, int> m) → signed {
    return m.get("a") coalesce -1
}

@ answer '@faberlang/pagina:int_key_lookup'
fn mock_int_key_lookup(map<signed, string> m) → string {
    return m.get(9) coalesce "missing"
}

@ answer '@faberlang/pagina:stream_ints'
fn mock_stream(list<signed> xs) generator → signed {
    for from xs let x {
        yield x
    }
}

fn test_inline_str_list() → string {
    return call '@faberlang/pagina:dom_text_set' ([".count", "42"]) ↦ string
}

fn test_typed_str_list() → string {
    let list<string> args ← ["#title", "hello"]
    return call '@faberlang/pagina:dom_text_set' (args) ↦ string
}

fn test_int_list() → signed {
    let list<signed> nums ← [10, 20, 12]
    return call '@faberlang/pagina:sum_ints' (nums) ↦ signed
}

fn test_map_opener() → signed {
    let map<string, int> m ← {"a": 77, "b": 2}
    return call '@faberlang/pagina:map_lookup' (m) ↦ signed
}

fn test_int_key_map_opener() → string {
    mut map<signed, string> m ← empty
    m[9] ← "nine"
    m[5] ← "five"
    return call '@faberlang/pagina:int_key_lookup' (m) ↦ string
}

fn test_generator_opener() → signed {
    let list<signed> xs ← [10, 20, 12]
    let channel s ← call '@faberlang/pagina:stream_ints' (xs)
    let receive<signed> incoming ← s.receive<signed>()
    mut signed total ← 0
    for from incoming.iterator() let frame {
        total ← total + frame.data
    }
    return total
}
"##;
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write route collection opener test");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    faber_cli::package::with_interpreted_lowered_package_mir(&config, &entry_path, |lowered| {
        let program = lowered.validated.program();
        let names = radix_mir::MirNames::new(
            program,
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        );
        for (name, expected_int, expected_text) in [
            ("test_inline_str_list", None, Some("set .count=42")),
            ("test_typed_str_list", None, Some("set #title=hello")),
            ("test_int_list", Some(42), None),
            ("test_map_opener", Some(77), None),
            ("test_int_key_map_opener", None, Some("nine")),
            ("test_generator_opener", Some(42), None),
        ] {
            let function = program
                .functions
                .iter()
                .find(|f| names.function(f) == name)
                .expect(name);
            let image = radix_mir_clif::emit_jit_value(
                &lowered.validated,
                &lowered.interner,
                &faber_rt_clif::runtime_symbols(),
                function.id,
            )
            .expect("CLIF JIT");
            unsafe {
                faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                    let mut cell = [0_i64; 2];
                    assert_eq!((image.value_entry())(arena, cell.as_mut_ptr()), 0);
                    if let Some(expected) = expected_int {
                        assert_eq!(cell[0], radix_mir_clif::abi::TAG_INT, "{name}");
                        assert_eq!(cell[1], expected, "{name}");
                    } else if let Some(expected) = expected_text {
                        assert_eq!(cell[0], radix_mir_clif::abi::TAG_TEXT, "{name}");
                        assert_eq!(
                            faber_rt_clif::text_string(cell[1] as *const u8),
                            expected,
                            "{name}"
                        );
                    }
                });
            }
        }
    })
    .unwrap_or_else(|errors| {
        panic!("route collection opener test failed MIR validation: {errors:?}")
    });
}

#[test]
fn external_routes_recover_via_default_and_catch_and_allow_answer_overrides_in_clif_jit() {
    let source = r##"+++ toml
locale = "en"

[routes]
host = "@demo/host"

+++ faber
answer 'host:fetch' (string key) external → string

answer 'host:greet' (string name) external → string

answer 'host:greet' (string name) → string {
    return "mock:" + name
}

fn test_fallback() → string {
    return call 'host:fetch' ("k") ↦ string ⊥ "fallback"
}

fn test_catch() → string {
    do {
        return call 'host:fetch' ("k") ↦ string
    } catch err {
        return "caught"
    }
}

fn test_override() → string {
    return call 'host:greet' ("faber") ↦ string
}
"##;
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write external route test");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    faber_cli::package::with_interpreted_lowered_package_mir(&config, &entry_path, |lowered| {
        let program = lowered.validated.program();
        let names = radix_mir::MirNames::new(
            program,
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        );
        for (name, expected_text) in [
            ("test_fallback", "fallback"),
            ("test_catch", "caught"),
            ("test_override", "mock:faber"),
        ] {
            let function = program
                .functions
                .iter()
                .find(|f| names.function(f) == name)
                .expect(name);
            let image = radix_mir_clif::emit_jit_value(
                &lowered.validated,
                &lowered.interner,
                &faber_rt_clif::runtime_symbols(),
                function.id,
            )
            .expect("CLIF JIT");
            unsafe {
                faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                    let mut cell = [0_i64; 2];
                    assert_eq!((image.value_entry())(arena, cell.as_mut_ptr()), 0);
                    assert_eq!(cell[0], radix_mir_clif::abi::TAG_TEXT, "{name}");
                    assert_eq!(
                        faber_rt_clif::text_string(cell[1] as *const u8),
                        expected_text,
                        "{name}"
                    );
                });
            }
        }
    })
    .unwrap_or_else(|errors| panic!("external route clif-jit test failed: {errors:?}"));
}
