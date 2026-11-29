//! Raw bits (`b8 b16 b32 b64`) in the C leaf: the class is carried as the
//! unsigned C cell of its width, and every surface the leaf does not yet
//! carry is refused by name rather than emitted through a promoted integer
//! carrier, which would be a wrong program (operator ruling 2026-10-10:
//! `bits have their width always`).

use crate::conversio::bits_conversion_width_mismatch;
use crate::error::{UNSUPPORTED_ISSUE, unsupported};
use crate::test_support::emitted;
use crate::ty::{Ty, int_width_of_bits, refuse_bits_operand};
use radix_codegen_shared::CodegenError;
use radix_types::{BitsWidth, TypeTable};

/// The `construct` fact of a refusal, after asserting the `issue` and
/// `target` facts.
fn construct_of(error: &CodegenError) -> String {
    let arg = |wanted: &str| {
        error
            .args
            .iter()
            .find(|arg| arg.name == wanted)
            .map_or_else(
                || panic!("missing diagnostic arg {wanted}"),
                |arg| arg.value.clone(),
            )
    };
    let issue = arg("issue");
    assert!(
        issue == UNSUPPORTED_ISSUE
            || issue == radix_codegen_shared::not_yet_issue(UNSUPPORTED_ISSUE),
        "not the C leaf's refusal family: {issue}"
    );
    assert_eq!(arg("target"), "c");
    arg("construct")
}

/// Even though semantic analysis normally diagnoses this width change first,
/// the C boundary independently refuses `b8 ↦ b16` as a named unsupported
/// construct if mismatched HIR reaches it.
#[test]
fn bits_conversion_mixing_is_still_refused() {
    let construct =
        bits_conversion_width_mismatch(Some(Ty::Bits(BitsWidth::B8)), Ty::Bits(BitsWidth::B16))
            .expect("cross-width bits conversion must be named");
    let error = unsupported(construct);
    assert_eq!(
        construct_of(&error),
        "raw bits conversion at a different width"
    );
}

/// A raw-bits operand refuses every operator by name. Authored `bN` reaches
/// this leaf now that the C target carries it, but the front end refuses bits
/// arithmetic first with SEM011 `bits_arithmetic_refused`. Pin the target guard
/// at the class it reads: an operand whose type classifies to `Ty::Bits`.
#[test]
fn bits_arithmetic_refused_by_name() {
    let mut types = TypeTable::new();
    let int = types.sized_numeric(
        radix_types::Primitive::Numerus,
        radix_types::NumericWidth::I64,
    );
    for width in [
        BitsWidth::B8,
        BitsWidth::B16,
        BitsWidth::B32,
        BitsWidth::B64,
    ] {
        let ty = types.bits(width);
        let error = refuse_bits_operand(&types, Some(ty), "arithmetic on raw bits")
            .expect_err("a raw-bits operand must be refused");
        assert_eq!(construct_of(&error), "arithmetic on raw bits");
        let error = refuse_bits_operand(&types, Some(ty), "bitwise operator on raw bits")
            .expect_err("a raw-bits operand must be refused");
        assert_eq!(construct_of(&error), "bitwise operator on raw bits");
    }
    // An ordinary integer operand still passes: the guard names bits only.
    assert!(refuse_bits_operand(&types, Some(int), "arithmetic on raw bits").is_ok());
    assert!(refuse_bits_operand(&types, None, "arithmetic on raw bits").is_ok());
}

/// The 16- and 32-bit text pairs stay refused by name: the C leaf carries the
/// UTF-8 pair only, and a UTF-16 or UTF-32 unit list printed as a list would
/// be a wrong program, not a missing one.
#[test]
fn bits_bytes_text_wide_pairs_are_refused() {
    let construct = crate::test_support::rejected(
        "main {\n    let list<b16> units ← [0x0068]\n    let string word ← units ↦ string ⊥ \"?\"\n}",
    );
    assert_eq!(construct, "list of raw bits and text");
}

/// The carrier: a `bN` is held in the unsigned C cell of its own width, and
/// `b64` reads exact (it fills a `uint64_t` that no `int64_t` holds).
#[test]
fn bits_carrier_is_the_unsigned_cell() {
    assert_eq!(int_width_of_bits(BitsWidth::B8).c_type(), "uint8_t");
    assert_eq!(int_width_of_bits(BitsWidth::B16).c_type(), "uint16_t");
    assert_eq!(int_width_of_bits(BitsWidth::B32).c_type(), "uint32_t");
    assert_eq!(int_width_of_bits(BitsWidth::B64).c_type(), "uint64_t");
    assert_eq!(Ty::Bits(BitsWidth::B8).builtin_c_type(), Some("uint8_t"));
    assert_eq!(Ty::Bits(BitsWidth::B64).builtin_c_type(), Some("uint64_t"));
}

/// Same-width raw-bits/float list views use the scalar representation-copy helpers per element,
/// in both directions and at both IEEE widths.
#[test]
fn bits_float_list_views_copy_each_element_at_its_width() {
    let code = emitted(
        "main {\n    let list<b32> single_bits ← [0x3f800000]\n    let list<f32> singles ← single_bits ↦ list<f32>\n    let list<b32> single_back ← singles ↦ list<b32>\n    let list<b64> double_bits ← [0x3ff0000000000000]\n    let list<float> doubles ← double_bits ↦ list<float>\n    let list<b64> double_back ← doubles ↦ list<b64>\n}",
    );
    assert!(
        code.contains("faber_f32_of_bits((faber_bits_src)->items[faber_bits_i])"),
        "{code}"
    );
    assert!(
        code.contains("faber_bits_of_f32((faber_bits_src)->items[faber_bits_i])"),
        "{code}"
    );
    assert!(
        code.contains("faber_f64_of_bits((faber_bits_src)->items[faber_bits_i])"),
        "{code}"
    );
    assert!(
        code.contains("faber_bits_of_f64((faber_bits_src)->items[faber_bits_i])"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_f32_push(faber_a, faber_bits_out,"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_b32_push(faber_a, faber_bits_out,"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_f64_push(faber_a, faber_bits_out,"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_b64_push(faber_a, faber_bits_out,"),
        "{code}"
    );
}

#[test]
fn bounded_b8_list_equality_and_element_printing_compile_with_werror() {
    let source = concat!(
        "main {\n",
        "    let list<b8> raw ← |61 62|\n",
        "    let list<b8, size 8> a ← raw ↦ list<b8, size 8>\n",
        "    let list<b8, size 8> b ← raw ↦ list<b8, size 8>\n",
        "    if a ≡ b {\n",
        "        print 1\n",
        "    }\n",
        "    if a ≢ b {\n",
        "        print 2\n",
        "    }\n",
        "    for from a let elem {\n",
        "        print elem\n",
        "    }\n",
        "}\n",
    );
    let code = emitted(source);
    assert!(code.contains("if (faber_list_b8_equal("), "{code}");
    assert!(code.contains("if (!faber_list_b8_equal("), "{code}");
    assert!(code.contains("((int64_t)"), "{code}");

    let directory =
        std::env::temp_dir().join(format!("radix-hir-c-b8-list-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("create temp test directory");
    let c_path = directory.join("main.c");
    let bin_path = directory.join("main");
    std::fs::write(&c_path, &code).expect("write generated C source");
    let runtime = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runtime/c");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = std::process::Command::new(compiler)
        .args([
            "-std=c11",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-variable",
            "-pthread",
            "-I",
        ])
        .arg(&runtime)
        .arg(&c_path)
        .arg("-lm")
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("run C compiler");
    assert!(
        build.status.success(),
        "C compilation with -Werror failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = std::process::Command::new(&bin_path)
        .output()
        .expect("run compiled test binary");
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        run.status.success(),
        "compiled binary failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "1\n97\n98\n");
}
