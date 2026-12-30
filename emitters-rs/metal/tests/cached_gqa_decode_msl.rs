//! Metal MSL emission regression for 7B GQA cached-attention decode geometry.

use faber_emit_metal::kir::MetalPrinter;
use radix_kir::printer::Printer;
use radix_kir::validate::validate;
use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target};
use radix_kir_lower::attention::{
    self, AttentionOperand, AttentionScale, AttentionSpec, CursorScalar, CursorSource,
};

fn build_7b_cached_gqa_decode_msl() -> (String, String) {
    let target = Target::metal();
    let spec = AttentionSpec {
        name: "builtin_gqa_decode".into(),
        q: AttentionOperand::new("q", ScalarType::F32),
        k: AttentionOperand::new("k", ScalarType::F32),
        v: AttentionOperand::new("v", ScalarType::F32),
        cursor: Some(CursorSource::Scalars {
            pos: CursorScalar::Binding("query_pos".into()),
            valid_len: CursorScalar::Binding("valid_len".into()),
        }),
        out: AttentionOperand::new("out", ScalarType::F32),
        kv_heads: 4,
        q_per_kv: 7,
        head_dim: 128,
        scale: AttentionScale::Scalar("scale".into()),
        query_rows: Size::lit(1),
        capacity: Size::lit(16384),
        determinism: Determinism::Bounded,
    };
    let program = attention::build(&spec, &target, KernelTier::Default).expect("build attention");
    validate(&program, &target).expect("validate attention KIR");
    let printed = MetalPrinter
        .print(&program, &target)
        .expect("print Metal MSL");
    assert_eq!(printed.stages.len(), 1, "expected single attention stage");
    let entry = printed.stages[0].entry.clone();
    let msl = printed.artifact.text().expect("msl text").to_owned();
    (entry, msl)
}

fn extract_token_loop(msl: &str) -> (&str, &str) {
    let for_start = msl
        .find("for (uint ")
        .unwrap_or_else(|| panic!("missing token loop:\n{msl}"));
    let header_end = msl[for_start..]
        .find('{')
        .map(|offset| for_start + offset)
        .unwrap_or_else(|| panic!("missing token loop opening brace:\n{msl}"));
    let header = &msl[for_start..header_end];
    let mut depth = 0usize;
    let mut loop_end = None;
    for (offset, ch) in msl[header_end..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    loop_end = Some(header_end + offset + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let body_end = loop_end.unwrap_or_else(|| panic!("unclosed token loop:\n{msl}"));
    (header, &msl[for_start..body_end])
}

#[test]
fn cached_gqa_decode_7b_emits_msl_without_checked_add_in_token_loop() {
    let (entry, msl) = build_7b_cached_gqa_decode_msl();
    assert_eq!(entry, "kir_builtin_gqa_decode");
    assert!(
        msl.contains("kernel void kir_builtin_gqa_decode("),
        "missing kernel entry:\n{msl}"
    );
    assert!(
        msl.contains("device const float* b_k"),
        "expected read-only key buffer:\n{msl}"
    );
    assert!(
        msl.contains("device const float* b_v"),
        "expected read-only value buffer:\n{msl}"
    );
    assert!(
        msl.contains("device float* b_out"),
        "expected writable output buffer:\n{msl}"
    );

    let (loop_header, token_loop) = extract_token_loop(&msl);
    let bound_var = loop_header
        .split('<')
        .nth(1)
        .and_then(|rest| rest.split(';').next())
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| panic!("unexpected token loop header `{loop_header}`"));
    let bound_decl = format!("const uint {bound_var} = ");
    let bound_line = msl
        .lines()
        .find(|line| line.trim_start().starts_with(&bound_decl))
        .unwrap_or_else(|| panic!("missing token loop bound `{bound_decl}`:\n{msl}"));
    assert!(
        bound_line.contains("16384u"),
        "expected 16384 cache capacity clamp in token loop bound `{bound_line}`"
    );
    let cursor_scalars: Vec<&str> = msl
        .lines()
        .filter_map(|line| {
            line.trim_start()
                .strip_prefix("const int ")?
                .split('=')
                .next()
                .map(str::trim)
        })
        .collect();
    assert_eq!(
        cursor_scalars.len(),
        2,
        "expected query_pos and valid_len i32 stage scalars:\n{msl}"
    );
    for scalar in cursor_scalars {
        assert!(
            bound_line.contains(scalar),
            "expected cursor scalar `{scalar}` in token loop bound `{bound_line}`"
        );
    }

    assert!(
        token_loop.contains("simd_shuffle("),
        "expected packed subgroup dot shuffle in token loop:\n{token_loop}"
    );
    for forbidden in [
        "kir_add_overflows",
        "kir_sub_overflows",
        "kir_mul_overflows",
        "kir_shl_overflows",
        "kir_fault_write",
    ] {
        assert!(
            !token_loop.contains(forbidden),
            "unexpected `{forbidden}` fault site inside token loop:\n{token_loop}"
        );
    }
}
