//! Differential JIT vs native (AOT object + linked executable) tests for the
//! packed `list<b8>` representation (#241, #645).
//!
//! Verifies:
//! - empty input (`len == 0`)
//! - byte boundaries `0` and `255` (`255` zero-extends to `255`, never `-1`, and
//!   `0` stays distinct from absent/null)
//! - direct literal construction (`[0, 1, 127, 128, 255]`)
//! - capacity growth across multiple doublings (`0 -> 4 -> ... -> 1024 -> 1500 -> 2048`)
//! - index boundaries: in-bounds `0`, `len - 1`; out-of-bounds negative, `>= len`,
//!   empty `buf[0]`, and `u64 > i64::MAX`, matching ordinary list trap behavior
//! - error recovery (`TryCall` with a packed byte-list live across it)
//! - escaping, aliasing, indexed-write, generic-helper, and slice-view paths
//!   all staying on the packed `list<b8>` carrier (#645).

#![cfg(feature = "mir-clif")]

use radix::module::codegen::Target;
use radix::module::driver::Config;

fn with_lowered(
    label: &str,
    source: &str,
    f: impl FnOnce(
        &radix_mir::ValidatedMir<'_>,
        &radix_lexer::Interner,
        radix_mir::MirFunctionId,
        Option<radix_mir::MirFunctionId>,
    ),
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write source");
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
        let probe = program
            .functions
            .iter()
            .find(|func| names.function(func) == "probe")
            .map(|func| func.id)
            .expect("probe function");
        let main = program
            .functions
            .iter()
            .find(|func| names.function(func) == "main")
            .map(|func| func.id);
        f(&lowered.validated, &lowered.interner, probe, main);
    })
    .unwrap_or_else(|errors| panic!("{label}: failed MIR validation: {errors:?}"));
}

fn run_jit_int(label: &str, source: &str) -> (i64, Vec<u8>) {
    let mut value = 0_i64;
    let mut obj_bytes = Vec::new();
    with_lowered(label, source, |validated, interner, probe, _| {
        let obj = radix_mir_clif::emit_object(validated, interner)
            .unwrap_or_else(|err| panic!("{label}: emit_object failed: {err:?}"));
        obj_bytes = obj.bytes;
        let image = radix_mir_clif::emit_jit_value(
            validated,
            interner,
            &faber_rt_clif::runtime_symbols(),
            probe,
        )
        .unwrap_or_else(|err| panic!("{label}: emit_jit_value failed: {err:?}"));
        let entry = image.value_entry();
        // SAFETY: `image` stays live for the duration of the arena callback.
        unsafe {
            faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                let mut cell = [0_i64; 2];
                let status = entry(arena, cell.as_mut_ptr());
                assert_eq!(status, 0, "{label}: JIT exited {status}");
                assert_eq!(
                    cell[0],
                    radix_mir_clif::abi::TAG_INT,
                    "{label}: expected TAG_INT"
                );
                value = cell[1];
            });
        }
    });
    (value, obj_bytes)
}

#[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
fn run_native_stdout(label: &str, body: &str) -> std::process::Output {
    let dir = tempfile::tempdir().expect("tempdir");
    let package = dir.path().join(label);
    std::fs::create_dir_all(package.join("src")).expect("create package");
    std::fs::write(
        package.join("faber.toml"),
        format!(
            "[package]\nname = \"{label}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n"
        ),
    )
    .expect("write manifest");
    let source = format!(
        "import from \"norma:console\" let console\n\n{body}\n\nmain {{\n    console.print(\"§\"(probe()))\n}}\n"
    );
    std::fs::write(package.join("src/main.fab"), source).expect("write source");
    let build = std::process::Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(&package)
        .args(["build", "-o", "dist"])
        .output()
        .unwrap_or_else(|err| panic!("{label}: spawn faber build failed: {err}"));
    assert!(
        build.status.success(),
        "{label}: faber build failed: stdout={} stderr={}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    std::process::Command::new(package.join("dist").join(label))
        .current_dir(&package)
        .output()
        .unwrap_or_else(|err| panic!("{label}: spawn native binary failed: {err}"))
}

fn object_mentions_symbol(bytes: &[u8], needle: &str) -> bool {
    bytes
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
}

fn wrap_with_main(body: &str) -> String {
    format!(
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:console" let console

{body}

main {{
    console.print("§"(probe()))
}}
"#
    )
}

fn assert_jit_and_native_eq(label: &str, body: &str, expected: i64) -> Vec<u8> {
    let source = wrap_with_main(body);
    let (jit, obj) = run_jit_int(label, &source);
    assert_eq!(jit, expected, "{label}: JIT mismatch");
    #[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
    {
        let output = run_native_stdout(label, body);
        assert!(
            output.status.success(),
            "{label}: native failed: status={} stderr={}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert_eq!(
            stdout.trim(),
            expected.to_string(),
            "{label}: native mismatch"
        );
    }
    obj
}

fn assert_packed_symbol_presence(label: &str, obj: &[u8], expect_packed: bool) {
    let has_packed_ctor = object_mentions_symbol(obj, "__faber_clif_v1_packed_byte_list_new")
        || object_mentions_symbol(obj, "__faber_clif_v1_packed_byte_list_with_capacity");
    let has_list_new = object_mentions_symbol(obj, "__faber_clif_v1_list_new");
    assert_eq!(
        has_packed_ctor, expect_packed,
        "{label}: expected has_packed_ctor={expect_packed}, got {has_packed_ctor}"
    );
    if expect_packed {
        // Admitted probe must not emit the ordinary list constructor for the packed carrier.
        assert!(
            !has_list_new,
            "{label}: packed path unexpectedly referenced __faber_clif_v1_list_new"
        );
    } else {
        assert!(
            has_list_new,
            "{label}: fallback control did not reference __faber_clif_v1_list_new"
        );
    }
}

#[test]
fn clif_packed_byte_list_empty_and_boundaries_differential() {
    let empty = r#"
fn probe() → signed {
    mut list<b8> buf ← []
    return buf.length()
}
"#;
    let obj = assert_jit_and_native_eq("packed_empty", empty, 0);
    assert_packed_symbol_presence("packed_empty", &obj, true);

    let boundaries = r#"
fn probe() → signed {
    mut list<b8> buf ← []
    let b8 zero ← (0 ↦ u8) ↦ b8
    let b8 low_max ← (127 ↦ u8) ↦ b8
    let b8 high_min ← (128 ↦ u8) ↦ b8
    let b8 max_byte ← (255 ↦ u8) ↦ b8
    buf.append(zero)
    buf.append(low_max)
    buf.append(high_min)
    buf.append(max_byte)
    if buf.length() ≢ 4 {
        return -1
    }
    let signed a ← buf[0] ↦ u8
    let signed b ← buf[1] ↦ u8
    let signed c ← buf[2] ↦ u8
    let signed d ← buf[3] ↦ u8
    if a ≢ 0 or b ≢ 127 or c ≢ 128 or d ≢ 255 {
        return -2
    }
    return a + b + c + d
}
"#;
    let obj = assert_jit_and_native_eq("packed_boundaries", boundaries, 0 + 127 + 128 + 255);
    assert_packed_symbol_presence("packed_boundaries", &obj, true);

    let literal = r#"
fn probe() → signed {
    let list<b8> buf ← [0, 1, 127, 128, 255]
    if buf.length() ≢ 5 {
        return -1
    }
    let signed first ← buf[0] ↦ u8
    let signed last ← buf[4] ↦ u8
    if first ≢ 0 or last ≢ 255 {
        return -2
    }
    return first * 1000 + last
}
"#;
    let obj = assert_jit_and_native_eq("packed_literal", literal, 255);
    assert_packed_symbol_presence("packed_literal", &obj, true);
}

#[test]
fn clif_packed_byte_list_growth_across_doublings_differential() {
    let growth = r#"
fn probe() → signed {
    mut list<b8> buf ← []
    for exclusive 1500 let j {
        let u8 u ← (j % 256) ↦ u8
        buf.append(u ↦ b8)
    }
    if buf.length() ≢ 1500 {
        return -1
    }
    mut signed sum ← 0
    for exclusive buf.length() let i {
        sum ← sum + (buf[i] ↦ u8)
    }
    # Check first, last, and doubling-boundary elements.
    if (buf[0] ↦ u8) ≢ 0 or (buf[255] ↦ u8) ≢ 255 or (buf[1024] ↦ u8) ≢ 0 or (buf[1499] ↦ u8) ≢ (1499 % 256) {
        return -2
    }
    return sum
}
"#;
    let expected: i64 = (0..1500_i64).map(|j| j % 256).sum();
    let obj = assert_jit_and_native_eq("packed_growth_1500", growth, expected);
    assert_packed_symbol_presence("packed_growth_1500", &obj, true);
}

#[test]
fn clif_packed_byte_list_try_call_recovery_differential() {
    let recovery = r#"
fn might_fail(bool boom) → signed ⇥ string {
    if boom {
        throw "boom"
    }
    return 42
}

fn probe() → signed {
    mut list<b8> buf ← []
    buf.append((0 ↦ u8) ↦ b8)
    buf.append((255 ↦ u8) ↦ b8)
    mut signed recovered ← 0
    do {
        recovered ← might_fail(true)
    }
    catch e {
        recovered ← 99
    }
    mut signed ok_val ← 0
    do {
        ok_val ← might_fail(false)
    }
    catch e {
        ok_val ← -1
    }
    buf.append((17 ↦ u8) ↦ b8)
    let signed a ← buf[0] ↦ u8
    let signed b ← buf[1] ↦ u8
    let signed c ← buf[2] ↦ u8
    return recovered * 10000 + ok_val * 100 + a + b + c
}
"#;
    let expected = 99 * 10000 + 42 * 100 + 272;
    let obj = assert_jit_and_native_eq("packed_try_call", recovery, expected);
    assert_packed_symbol_presence("packed_try_call", &obj, true);
}

#[test]
fn clif_packed_byte_list_escaping_and_aliasing_stay_packed() {
    // 1. Escaping return.
    let escape_return = r#"
fn build() → list<b8> {
    mut list<b8> buf ← []
    buf.append((0 ↦ u8) ↦ b8)
    buf.append((255 ↦ u8) ↦ b8)
    return buf
}
fn probe() → signed {
    let list<b8> xs ← build()
    return (xs[0] ↦ u8) + (xs[1] ↦ u8)
}
"#;
    let obj = assert_jit_and_native_eq("packed_escape_return", escape_return, 255);
    assert_packed_symbol_presence("packed_escape_return", &obj, true);

    // 2. Alias assignment.
    let alias_assign = r#"
fn probe() → signed {
    mut list<b8> buf ← []
    buf.append((7 ↦ u8) ↦ b8)
    let list<b8> alias ← buf
    buf.append((255 ↦ u8) ↦ b8)
    return (alias[0] ↦ u8) + (alias[1] ↦ u8) + alias.length()
}
"#;
    let obj = assert_jit_and_native_eq("packed_alias", alias_assign, 7 + 255 + 2);
    assert_packed_symbol_presence("packed_alias", &obj, true);

    // 3. Indexed write.
    let indexed_write = r#"
fn probe() → signed {
    mut list<b8> buf ← []
    buf.append((10 ↦ u8) ↦ b8)
    buf[0] ← (255 ↦ u8) ↦ b8
    return buf[0] ↦ u8
}
"#;
    let obj = assert_jit_and_native_eq("packed_indexed_write", indexed_write, 255);
    assert_packed_symbol_presence("packed_indexed_write", &obj, true);

    // 4. Pass to generic helper (caller list<b8> stays packed; generic callee may use List).
    let generic_helper = r#"
fn count<T>(ref list<T> xs) → signed {
    return xs.length()
}
fn probe() → signed {
    mut list<b8> buf ← []
    buf.append((1 ↦ u8) ↦ b8)
    buf.append((255 ↦ u8) ↦ b8)
    return count<b8>(buf) + (buf[1] ↦ u8)
}
"#;
    let obj = assert_jit_and_native_eq("packed_generic_helper", generic_helper, 257);
    assert!(
        object_mentions_symbol(&obj, "__faber_clif_v1_packed_byte_list_new")
            || object_mentions_symbol(&obj, "__faber_clif_v1_packed_byte_list_with_capacity"),
        "packed_generic_helper: caller list<b8> must use packed constructor"
    );

    // 5. Raw view / slice.
    let raw_slice = r#"
fn probe() → signed {
    mut list<b8> buf ← []
    buf.append((1 ↦ u8) ↦ b8)
    buf.append((200 ↦ u8) ↦ b8)
    buf.append((255 ↦ u8) ↦ b8)
    mut signed sum ← 0
    do {
        let ref list<b8, [2]> view ← buf.slice<size 2>(1)
        sum ← (view[0] ↦ u8) + (view[1] ↦ u8)
    }
    catch err {
        sum ← -1
    }
    return sum
}
"#;
    let obj = assert_jit_and_native_eq("packed_raw_slice", raw_slice, 455);
    assert_packed_symbol_presence("packed_raw_slice", &obj, true);
}

#[derive(Clone, Copy)]
struct TrapCase {
    name: &'static str,
    body: &'static str,
    expected_stderr: &'static str,
}

const TRAP_CASES: &[TrapCase] = &[
    TrapCase {
        name: "packed_empty_oob",
        body: r#"
fn probe() → signed {
    mut list<b8> buf ← []
    return buf[0] ↦ u8
}
"#,
        expected_stderr: "array index out of bounds",
    },
    TrapCase {
        name: "packed_negative_index",
        body: r#"
fn probe() → signed {
    mut list<b8> buf ← []
    buf.append((42 ↦ u8) ↦ b8)
    let signed idx ← -1
    return buf[idx] ↦ u8
}
"#,
        expected_stderr: "expected non-negative integer index",
    },
    TrapCase {
        name: "packed_past_end",
        body: r#"
fn probe() → signed {
    mut list<b8> buf ← []
    buf.append((42 ↦ u8) ↦ b8)
    let signed idx ← 1
    return buf[idx] ↦ u8
}
"#,
        expected_stderr: "array index out of bounds",
    },
    TrapCase {
        name: "packed_u64_above_i64_max",
        body: r#"
fn probe() → signed {
    mut list<b8> buf ← []
    buf.append((42 ↦ u8) ↦ b8)
    let u64 idx ← 9223372036854775808
    return buf[idx] ↦ u8
}
"#,
        expected_stderr: "array index out of bounds",
    },
    TrapCase {
        name: "ordinary_negative_index",
        body: r#"
fn escape_it() → list<b8> {
    mut list<b8> buf ← []
    buf.append((42 ↦ u8) ↦ b8)
    return buf
}
fn probe() → signed {
    let list<b8> buf ← escape_it()
    let signed idx ← -1
    return buf[idx] ↦ u8
}
"#,
        expected_stderr: "expected non-negative integer index",
    },
    TrapCase {
        name: "ordinary_u64_above_i64_max",
        body: r#"
fn escape_it() → list<b8> {
    mut list<b8> buf ← []
    buf.append((42 ↦ u8) ↦ b8)
    return buf
}
fn probe() → signed {
    let list<b8> buf ← escape_it()
    let u64 idx ← 9223372036854775808
    return buf[idx] ↦ u8
}
"#,
        expected_stderr: "array index out of bounds",
    },
];

/// Child-process entrypoint for JIT trap verification (traps call `process::exit(1)`).
#[test]
fn clif_packed_byte_list_jit_trap_child() {
    let Ok(name) = std::env::var("FABER_PACKED_BYTE_LIST_TRAP_CASE") else {
        return;
    };
    let case = TRAP_CASES
        .iter()
        .find(|case| case.name == name)
        .expect("known trap case");
    let source = wrap_with_main(case.body);
    let _ = run_jit_int(case.name, &source);
    panic!(
        "trap case {} unexpectedly returned without trapping",
        case.name
    );
}

#[test]
fn clif_packed_byte_list_index_traps_match_ordinary_list_jit_and_native() {
    let exe = std::env::current_exe().expect("current test exe");
    for case in TRAP_CASES {
        let jit_out = std::process::Command::new(&exe)
            .args([
                "--exact",
                "clif_packed_byte_list_test::clif_packed_byte_list_jit_trap_child",
                "--nocapture",
            ])
            .env("FABER_PACKED_BYTE_LIST_TRAP_CASE", case.name)
            .output()
            .expect("spawn JIT trap child");
        assert_eq!(
            jit_out.status.code(),
            Some(70),
            "{}: expected JIT exit 70, got {:?} stderr={}",
            case.name,
            jit_out.status,
            String::from_utf8_lossy(&jit_out.stderr)
        );
        let jit_stderr = String::from_utf8_lossy(&jit_out.stderr);
        assert!(
            jit_stderr.contains(case.expected_stderr),
            "{}: JIT stderr {jit_stderr:?} did not contain {:?}",
            case.name,
            case.expected_stderr
        );

        #[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
        {
            let native_out = run_native_stdout(case.name, case.body);
            assert_eq!(
                native_out.status.code(),
                jit_out.status.code(),
                "{}: native exit {:?} != JIT exit {:?} stderr={}",
                case.name,
                native_out.status,
                jit_out.status,
                String::from_utf8_lossy(&native_out.stderr)
            );
            let native_stderr = String::from_utf8_lossy(&native_out.stderr);
            assert!(
                native_stderr.contains(case.expected_stderr),
                "{}: native stderr {native_stderr:?} did not contain {:?}",
                case.name,
                case.expected_stderr
            );
            assert_eq!(
                native_stderr.trim(),
                jit_stderr.trim(),
                "{}: native stderr differed from JIT stderr",
                case.name
            );
        }
    }
}
