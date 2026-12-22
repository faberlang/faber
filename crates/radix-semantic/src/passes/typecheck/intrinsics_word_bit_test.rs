//! Semantic typing, width admissibility, and diagnostic tests for single-word bit methods.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::{analyze_ok_la, analyze_source_with_config, assert_rejects_with_id_la};
use radix_diagnostics::DiagnosticId;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../../../locale/en/pack.toml"))
        .expect("en locale pack loads")
}

fn la_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../../../locale/la/pack.toml"))
        .expect("la locale pack loads")
}

fn assert_ok_en(source: &str) {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    let unit = analyze_source_with_config(source, config);
    let errors: Vec<_> = unit
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(
        errors.is_empty(),
        "expected English source to pass, got errors: {errors:?}"
    );
}

fn assert_rejects_with_id_en(source: &str, expected: DiagnosticId) {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    let unit = analyze_source_with_config(source, config);
    let ids: Vec<_> = unit
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect();
    assert!(
        ids.contains(&expected),
        "expected English diagnostic {expected:?}, got: {ids:?} (all: {:?})",
        unit.result.diagnostics
    );
}

#[test]
fn word_bit_accepts_fixed_width_signed_unsigned_and_raw_bits_with_exact_result_types() {
    // Exact count-result types: iN -> uN, uN -> uN, signed[W] -> unsigned[W], bits[W] -> bits[W]
    let _ = analyze_ok_la(
        "functio f(
            i8 a,
            i32 b,
            u64 c,
            signatus[13] d,
            insignatus[13] e,
            b32 g,
            bits[13] h,
            bits[1] one_bit,
            insignatus[24] w24,
            verba[2] w64
        ) → vacuum {
            varia u8 r1 ← a.clz()
            varia u32 r2 ← b.ctz()
            varia u64 r3 ← c.ones()
            varia insignatus[13] r4 ← d.clz()
            varia insignatus[13] r5 ← e.ones()
            varia b32 r6 ← g.ctz()
            varia bits[13] r7 ← h.clz()
            varia bits[1] r8 ← one_bit.ones()
            varia i8 r9 ← a.rotl(9)
            varia i32 r10 ← b.rotr(0)
            varia u64 r11 ← c.bswap()
            varia insignatus[24] r12 ← w24.bswap()
            varia b32 r13 ← g.bswap()
            varia bits[13] r14 ← h.inverte()
            varia bits[1] r15 ← one_bit.rotl(37)
            varia b64 r16 ← w64.bswap()
            varia i8 r17 ← a.bswap()
            varia i32 dyn ← 5
            varia i8 r18 ← a.rotl(dyn)
            varia i8 r19 ← a.rotr(dyn)
            redde
        }",
    );

    assert_ok_en(
        "fn f(i32 x, bits[13] b) → void {
            mut u32 c ← x.clz()
            mut i32 r ← x.reverse()
            mut bits[13] rb ← b.reverse()
            mut list<i32> xs ← [1, 2]
            xs.reverse()
            return
        }",
    );
    assert_rejects_with_id_en(
        "fn f(list<i32> xs) → void { xs.reverse() }",
        DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver,
    );
}

#[test]
fn word_bit_rejects_bare_unsized_and_inf_receivers() {
    assert_rejects_with_id_la(
        "functio f(signatus x) → vacuum { x.clz() }",
        DiagnosticId::WordBitReceiverRequiresFixedWidth,
    );
    assert_rejects_with_id_la(
        "functio f(signatus x) → vacuum { x.ctz() }",
        DiagnosticId::WordBitReceiverRequiresFixedWidth,
    );
    assert_rejects_with_id_la(
        "functio f(insignatus x) → vacuum { x.ones() }",
        DiagnosticId::WordBitReceiverRequiresFixedWidth,
    );
    assert_rejects_with_id_la(
        "functio f(inf x) → vacuum { x.bswap() }",
        DiagnosticId::WordBitReceiverRequiresFixedWidth,
    );
    assert_rejects_with_id_en(
        "fn f(signed x) → void { x.reverse() }",
        DiagnosticId::WordBitReceiverRequiresFixedWidth,
    );
    assert_rejects_with_id_en(
        "fn f(signed x) → void { x.rotl(1) }",
        DiagnosticId::WordBitReceiverRequiresFixedWidth,
    );
    assert_rejects_with_id_en(
        "fn f(unsigned x) → void { x.rotr(1) }",
        DiagnosticId::WordBitReceiverRequiresFixedWidth,
    );
}

#[test]
fn word_bit_rejects_oversized_and_symbolic_widths() {
    assert_rejects_with_id_la(
        "functio f(i128 x) → vacuum { x.clz() }",
        DiagnosticId::WordBitWidthOutOfRange,
    );
    assert_rejects_with_id_la(
        "functio f(u128 x) → vacuum { x.ones() }",
        DiagnosticId::WordBitWidthOutOfRange,
    );
    assert_rejects_with_id_la(
        "functio f(b128 x) → vacuum { x.bswap() }",
        DiagnosticId::WordBitWidthOutOfRange,
    );
    assert_rejects_with_id_la(
        "functio f(bits[128] x) → vacuum { x.inverte() }",
        DiagnosticId::WordBitWidthOutOfRange,
    );
    assert_rejects_with_id_la(
        "functio f(verba[3] x) → vacuum { x.ctz() }",
        DiagnosticId::WordBitWidthOutOfRange,
    );
    assert_rejects_with_id_la(
        "functio f<magnitudo W>(bits[W] x) → vacuum { x.clz() }",
        DiagnosticId::WordBitWidthOutOfRange,
    );
    assert_rejects_with_id_la(
        "functio f<magnitudo W>(signatus[W] x) → vacuum { x.clz() }",
        DiagnosticId::WordBitWidthOutOfRange,
    );
}

#[test]
fn word_bit_rejects_bswap_on_non_byte_multiple_widths() {
    assert_rejects_with_id_la(
        "functio f(bits[13] x) → vacuum { x.bswap() }",
        DiagnosticId::WordBitBswapRequiresByteMultiple,
    );
    assert_rejects_with_id_la(
        "functio f(insignatus[13] x) → vacuum { x.bswap() }",
        DiagnosticId::WordBitBswapRequiresByteMultiple,
    );
    assert_rejects_with_id_la(
        "functio f(signatus[7] x) → vacuum { x.bswap() }",
        DiagnosticId::WordBitBswapRequiresByteMultiple,
    );
    assert_rejects_with_id_la(
        "functio f(bits[1] x) → vacuum { x.bswap() }",
        DiagnosticId::WordBitBswapRequiresByteMultiple,
    );
}

#[test]
fn word_bit_rejects_non_integer_and_negative_rotate_amounts() {
    assert_rejects_with_id_la(
        "functio f(u32 x) → vacuum { x.rotl(1.5) }",
        DiagnosticId::WordBitRotateAmountMustBeInteger,
    );
    assert_rejects_with_id_la(
        "functio f(u32 x, b8 k) → vacuum { x.rotr(k) }",
        DiagnosticId::WordBitRotateAmountMustBeInteger,
    );
    assert_rejects_with_id_la(
        "functio f(u32 x) → vacuum { x.rotl(-1) }",
        DiagnosticId::WordBitRotateCountNegative,
    );
    assert_rejects_with_id_la(
        "functio f(u32 x) → vacuum { x.rotr(1 - 4) }",
        DiagnosticId::WordBitRotateCountNegative,
    );
    assert_rejects_with_id_la(
        "fixum signatus K = -2
        functio f(u32 x) → vacuum { x.rotl(K) }",
        DiagnosticId::WordBitRotateCountNegative,
    );
}

#[test]
fn word_bit_does_not_admit_floats_or_policy_wrappers() {
    assert_rejects_with_id_la(
        "functio f(f32 x) → vacuum { x.clz() }",
        DiagnosticId::UnknownMethod,
    );
    assert_rejects_with_id_la(
        "functio f(modulus<u32> x) → vacuum { x.clz() }",
        DiagnosticId::UnknownMethod,
    );
    assert_rejects_with_id_la(
        "functio f(saturatus<u32> x) → vacuum { x.clz() }",
        DiagnosticId::UnknownMethod,
    );
}

#[test]
fn word_bit_diagnostics_resolve_in_latin_and_english_packs() {
    let ids = [
        DiagnosticId::WordBitReceiverRequiresFixedWidth,
        DiagnosticId::WordBitWidthOutOfRange,
        DiagnosticId::WordBitBswapRequiresByteMultiple,
        DiagnosticId::WordBitRotateAmountMustBeInteger,
        DiagnosticId::WordBitRotateCountNegative,
        DiagnosticId::WordBitTargetUnsupported,
    ];
    for pack in [la_pack(), en_pack()] {
        for id in ids {
            let entry = pack.diagnostics.get(id.code());
            assert!(
                entry.is_some(),
                "missing diagnostic {} in pack {}",
                id.code(),
                pack.metadata.id
            );
        }
    }
}

#[test]
fn word_bit_corpus_reject_cases_match_declared_diagnostics() {
    let corpus_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/word-bit");
    let cases = [
        (
            "reject-unsized/main.fab",
            DiagnosticId::WordBitReceiverRequiresFixedWidth,
        ),
        (
            "reject-oversized/main.fab",
            DiagnosticId::WordBitWidthOutOfRange,
        ),
        (
            "reject-bswap-non-byte/main.fab",
            DiagnosticId::WordBitBswapRequiresByteMultiple,
        ),
        (
            "reject-rotate-non-signed/main.fab",
            DiagnosticId::WordBitRotateAmountMustBeInteger,
        ),
        (
            "reject-rotate-negative/main.fab",
            DiagnosticId::WordBitRotateCountNegative,
        ),
    ];
    for (rel, expected) in cases {
        let content = std::fs::read_to_string(corpus_dir.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let (_, faber) = content
            .split_once("+++ faber\n")
            .unwrap_or_else(|| panic!("missing +++ faber section in {rel}"));
        let mut config = PassConfig::for_checking();
        config.locale_pack = Some(en_pack());
        let unit = analyze_source_with_config(faber, config);
        let errors: Vec<_> = unit
            .result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .collect();
        assert!(
            !errors.is_empty(),
            "{rel}: expected {expected:?}, got no errors"
        );
        assert!(
            errors.iter().all(|d| d.diagnostic_id == Some(expected)),
            "{rel}: expected only {expected:?}, got {errors:?}"
        );
    }
}

#[test]
fn word_bit_corpus_positive_cases_analyze_cleanly_without_console() {
    let corpus_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/word-bit");
    for (rel, pack) in [
        ("all-ops-en/main.fab", en_pack()),
        ("all-ops-la/main.fab", la_pack()),
    ] {
        let content = std::fs::read_to_string(corpus_dir.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let (_, rest) = content
            .split_once("+++ faber\n")
            .unwrap_or_else(|| panic!("missing +++ faber section in {rel}"));
        let faber = rest
            .split_once("+++ text stdout")
            .map_or(rest, |(src, _)| src);
        let stripped: String = faber
            .lines()
            .filter(|line| {
                let t = line.trim();
                !t.starts_with("import from \"norma:console\"")
                    && !t.starts_with("importa ex \"norma:console\"")
                    && !t.starts_with("console.out")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let mut config = PassConfig::for_checking();
        config.locale_pack = Some(pack);
        let unit = analyze_source_with_config(&stripped, config);
        let errors: Vec<_> = unit
            .result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .collect();
        assert!(
            errors.is_empty(),
            "{rel}: expected clean analysis, got errors: {errors:?}"
        );
    }
}
