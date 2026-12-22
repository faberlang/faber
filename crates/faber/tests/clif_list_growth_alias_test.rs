//! CLIF JIT regression tests for issue #236 (Epic #225):
//! list-header alias mutation across repeated growth, self-extend, reading
//! while appending, and callback-triggered growth during `filter`.

#![cfg(feature = "mir-clif")]

use radix::module::codegen::Target;
use radix::module::driver::Config;

fn run_clif_int_probe(label: &str, source: &str) -> i64 {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write probe source");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);

    let mut result = 0_i64;
    faber_cli::package::with_interpreted_lowered_package_mir(&config, &entry_path, |lowered| {
        let program = lowered.validated.program();
        let names = radix_mir::MirNames::new(
            program,
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        );
        let function = program
            .functions
            .iter()
            .find(|f| names.function(f) == "probe")
            .expect("probe function");
        let image = radix_mir_clif::emit_jit_value(
            &lowered.validated,
            &lowered.interner,
            &faber_rt_clif::runtime_symbols(),
            function.id,
        )
        .expect("CLIF JIT emit");
        let entry = image.value_entry();
        // SAFETY: `image` stays live throughout the arena execution.
        unsafe {
            faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                let mut cell = [0_i64; 2];
                let status = entry(arena, cell.as_mut_ptr());
                assert_eq!(status, 0, "{label}: exited {status}");
                assert_eq!(
                    cell[0],
                    radix_mir_clif::abi::TAG_INT,
                    "{label}: expected TAG_INT"
                );
                result = cell[1];
            });
        }
    })
    .unwrap_or_else(|errors| panic!("{label}: failed MIR validation: {errors:?}"));
    result
}

#[test]
fn clif_list_header_alias_mutation_survives_repeated_growth() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn mutate_through_alias(mut list<signed> alias, signed count) → signed {
    for exclusive count let i {
        alias.append(i * 3)
        if i ≡ 5 {
            alias[0] ← 999
        }
        if i ≡ 17 {
            alias[2] ← -77
        }
    }
    return alias.length()
}

fn probe() → signed {
    mut list<signed> xs ← []
    let list<signed> other ← xs
    let signed len ← mutate_through_alias(mut xs, 40)
    if len ≢ 40 {
        return -1
    }
    if other.length() ≢ 40 {
        return -2
    }
    if other[0] ≢ 999 {
        return -3
    }
    if xs[2] ≢ -77 {
        return -4
    }
    if other[39] ≢ 39 * 3 {
        return -5
    }
    mut signed sum ← 0
    for exclusive 40 let i {
        sum ← sum + other[i]
    }
    return sum
}
"#;
    // Sum of i*3 for 0..40 = 3 * 780 = 2340; replace index 0 (0 -> 999) and index 2 (6 -> -77).
    let expected = 2340 + 999 + (-77 - 6);
    assert_eq!(
        run_clif_int_probe("list_header_alias_mutation", source),
        expected
    );
}

#[test]
fn clif_list_self_extend_overlapping_read_across_growth() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → signed {
    mut list<signed> xs ← [1, 2, 3, 4, 5]
    xs.extend(xs)
    xs.extend(xs)
    xs.extend(xs)
    if xs.length() ≢ 40 {
        return -1
    }
    mut signed sum ← 0
    for exclusive 40 let i {
        let signed expected ← (i % 5) + 1
        if xs[i] ≢ expected {
            return -(i + 10)
        }
        sum ← sum + xs[i]
    }
    return sum
}
"#;
    // 8 copies of (1 + 2 + 3 + 4 + 5) = 8 * 15 = 120.
    assert_eq!(run_clif_int_probe("list_self_extend", source), 120);
}

#[test]
fn clif_list_read_and_write_interleaved_with_append_growth() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → signed {
    mut list<signed> xs ← [10]
    let list<signed> view_alias ← xs
    for exclusive 50 let i {
        let signed prev ← view_alias[i]
        xs.append(prev + i + 1)
        if i ≡ 8 {
            xs[0] ← 100
        }
        mut signed expected ← 10
        if i ≽ 8 {
            expected ← 100
        }
        if view_alias[0] ≢ expected {
            return -1
        }
    }
    if xs.length() ≢ 51 {
        return -2
    }
    return view_alias[0] + view_alias[50]
}
"#;
    // view_alias[50] = 10 + (1 + 2 + ... + 50) = 10 + 1275 = 1285; view_alias[0] = 100.
    assert_eq!(
        run_clif_int_probe("list_interleaved_read_write_append", source),
        1385
    );
}

#[test]
fn clif_list_filter_callback_growing_source_reloads_header() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn probe() → signed {
    mut list<signed> xs ← [1, 2, 3, 4]
    let list<signed> kept ← xs.filter(fn (signed x) capture → bool {
        xs.append(x * 10)
        return x % 2 ≡ 0
    })
    if kept.length() ≢ 2 {
        return -1
    }
    if kept[0] ≢ 2 {
        return -2
    }
    if kept[1] ≢ 4 {
        return -3
    }
    if xs.length() ≢ 8 {
        return -4
    }
    return xs[4] + xs[5] + xs[6] + xs[7] + kept[0] + kept[1]
}
"#;
    // xs gains [10, 20, 30, 40] (sum 100), kept is [2, 4] (sum 6).
    assert_eq!(
        run_clif_int_probe("list_filter_callback_growth", source),
        106
    );
}
