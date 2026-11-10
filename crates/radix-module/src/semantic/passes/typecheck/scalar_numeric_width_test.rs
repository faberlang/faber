//! Regression coverage for scalar numeric width inference, arithmetic, and codegen emission.
//!
//! These tests lock the typecheck rules for float widths (f16, f32, f64, bf16),
//! number widths (i8, i16, i32, i64, u8, u16, u32, u64), modular word arithmetic,
//! cross-family rejection, explicit widening/narrowing conversion, and target-level
//! unsupported-width diagnostics.

use crate::codegen::Target;
use crate::semantic::passes::typecheck::test_support;

#[cfg(feature = "hir-rust")]
#[test]
fn rust_codegen_carries_bare_f16_through_f32() {
    let result = test_support::compile_and_get_result_la(
        r"
functio keep(f16 x) → f16 {
    redde x
}
",
    );
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let Some(crate::Output::Rust(output)) = result.output else {
        panic!("expected Rust output")
    };
    assert!(output.code.contains("f32"), "{}", output.code);
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_codegen_uses_modular_wrapping_operation() {
    let result = test_support::compile_and_get_result_la(
        r"
functio add(modulus<u32> x, modulus<u32> y) → modulus<u32> {
    redde x + y
}
",
    );
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let Some(crate::Output::Rust(output)) = result.output else {
        panic!("expected Rust output")
    };
    assert!(output.code.contains("u32::wrapping_add"), "{}", output.code);
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_codegen_roundtrips_modular_word_type() {
    let result = test_support::compile_for_target_and_get_result_la(
        r"
functio add(modulus<u32> x, modulus<u32> y) → modulus<u32> {
    redde x + y
}
",
        Target::HirFaber,
    );
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let Some(crate::Output::Faber(output)) = result.output else {
        panic!("expected Faber output")
    };
    assert!(output.code.contains("modulus<u32>"), "{}", output.code);
}

#[cfg(all(feature = "hir-go", feature = "mir-llvm", feature = "mir-wasm"))]
#[test]
fn go_llvm_and_wasm_accept_modular_words_at_emit() {
    let source = r"
functio add(modulus<u32> x, modulus<u32> y) → modulus<u32> {
    redde x + y
}
";
    // TypeScript was de-gated in the S7-U6 sweep (TS4-1) and Go lifted its
    // wrapping gate in U6g (0d498f28c). LLVM text and Wasm text lift the
    // modular-word gate at their emit boundaries: `modulus<W>` lowers as an
    // unsigned integral family there.
    for target in [Target::HirGo, Target::MirLlvm, Target::MirWasm] {
        let result = test_support::compile_for_target_and_get_result_la(source, target);
        assert!(result.success(), "{target:?} now emits modular words: {:?}", result.diagnostics);
    }
}

#[cfg(all(feature = "mir-metal", feature = "mir-wgsl"))]
#[test]
fn metal_and_wgsl_emit_u32_modular_word_kernels() {
    // K15 implements the 32-bit modular word on both device leaves, so the
    // old modular-word rejection no longer applies to `modulus<u32>`.
    let source = r"
@ nucleum
@ publica
functio wordAdd(modulus<u32> value) → modulus<u32> {
    redde value + 1
}
";
    for target in [Target::MirMetal, Target::MirWgsl] {
        let result = test_support::compile_for_target_and_get_result_la(source, target);
        assert!(
            result.success(),
            "{target:?} modulus<u32> kernel diagnostics: {:?}",
            result.diagnostics
        );
    }
}

#[cfg(all(feature = "hir-go", feature = "mir-llvm", feature = "mir-wasm"))]
#[test]
fn go_wasm_and_llvm_accept_every_modular_width() {
    const WIDTHS: [&str; 4] = ["u8", "u16", "u32", "u64"];
    // Go lifted its gate in U6g (0d498f28c); Wasm text and LLVM text lower the
    // whole modular-word family (Stage 3B B1 / llvm-host-parity emit boundary)
    // as unsigned integral scalars.
    for target in [Target::HirGo, Target::MirWasm, Target::MirLlvm] {
        for width in WIDTHS {
            let source = format!(
                "functio add(modulus<{width}> x, modulus<{width}> y) → modulus<{width}> {{\n    redde x + y\n}}\n"
            );
            let result = test_support::compile_for_target_and_get_result_la(&source, target);
            assert!(
                result.success(),
                "{target:?} modulus<{width}> now emits: {:?}",
                result.diagnostics
            );
        }
    }
}

#[cfg(all(feature = "mir-metal", feature = "mir-wgsl"))]
#[test]
fn metal_and_wgsl_reject_unimplemented_modular_widths_with_stable_issue() {
    // After the kernel-profile widening (need, 2026-10-16), the
    // sub-32-bit modular words (modulus<u8>/modulus<u16>, Wrapping policy)
    // are gate-admitted on the device leaves and fail later at the emitter
    // carrier seam. Ruling 2026-10-28 admits u64 at check as well: it is a
    // per-target capability fact: WGSL refuses it by name in its requirement
    // row, and Metal's emitter refuses the wide scalar layout (never a check
    // diagnostic).
    const WIDTHS: [&str; 1] = ["u64"];
    for width in WIDTHS {
        let source = format!(
            "@ nucleum\n@ publica\nfunctio wordAdd(modulus<{width}> value) → modulus<{width}> {{\n    redde value + 1\n}}\n"
        );
        for (target, issue) in [
            (Target::MirMetal, "mir_metal_text_unsupported"),
            (Target::MirWgsl, "kernel_target_requirements_not_met"),
        ] {
            let result = test_support::compile_for_target_and_get_result_la(&source, target);
            assert!(!result.success(), "{target:?} unexpectedly accepted a modulus<{width}> kernel");
            assert!(
                result.diagnostics.iter().any(|diagnostic| diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == issue)),
                "{target:?} modulus<{width}> diagnostics: {:?}",
                result.diagnostics
            );
        }
    }
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_accepts_every_modular_width() {
    // ss5 (6a53b353e) lifted the sexp modular/saturating gate and implemented
    // the words in radix-mir-sexp; every width must now emit.
    for (width, max) in [
        ("u8", "255"),
        ("u16", "65535"),
        ("u32", "4294967295"),
        ("u64", "18446744073709551615"),
    ] {
        let source = format!("incipit {{\n    sit modulus<{width}> max ← {max}\n    nota max + 1\n}}\n");
        let result = test_support::compile_for_target_and_get_result_la(&source, Target::MirSexp);
        assert!(result.success(), "Sexp modulus<{width}> now emits: {:?}", result.diagnostics);
    }
}

#[cfg(feature = "hir-go")]
#[test]
fn go_accepts_local_modular_words_before_emit() {
    let source = r"
incipit {
    sit modulus<u32> max ← 4294967295
    sit modulus<u32> one ← 1
    nota max + one
}
";
    // U6g (0d498f28c) lifted the Go gate; the same local modular-word program
    // must now emit there, as it does for TypeScript below.
    let result = test_support::compile_for_target_and_get_result_la(source, Target::HirGo);
    assert!(result.success(), "Go diagnostics: {:?}", result.diagnostics);
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_accepts_local_modular_words_before_emit() {
    // TS4-1 sibling: the S7-U6 sweep de-gated the TypeScript emit path, so
    // the same local modular-word program must now emit successfully there.
    let source = r"
incipit {
    sit modulus<u32> max ← 4294967295
    sit modulus<u32> one ← 1
    nota max + one
}
";
    let result = test_support::compile_for_target_and_get_result_la(source, Target::HirTypeScript);
    assert!(
        result.success(),
        "TypeScript now emits local modular words (TS4-1): {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_accepts_modular_words_at_emit() {
    let result = test_support::compile_for_target_and_get_result_la(
        r"
incipit {
    sit modulus<u32> max ← 4294967295
    nota max + 1
}
",
        Target::MirSexp,
    );
    assert!(result.success(), "Sexp now emits modular words: {:?}", result.diagnostics);
}

#[test]
fn explicit_list_target_warns_only_for_sized_numeric_narrowing() {
    let source = r"
incipit {
    sit f64 wide ← 1.0 ∷ f64
    sit lista<f32> xs ← [wide] ∷ lista<f32>
}
";
    let diagnostics = test_support::analyze_and_get_diagnostics_la(source);
    assert!(
        !diagnostics
            .iter()
            .any(radix_diagnostics::Diagnostic::is_error),
        "expected no errors for sized numeric narrowing, got: {diagnostics:?}",
    );
    let warning_count = diagnostics.iter().filter(|d| !d.is_error()).count();
    assert!(
        warning_count > 0,
        "expected at least one warning for sized numeric narrowing, but no diagnostics were emitted"
    );
}
