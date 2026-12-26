use super::{AnalyzeRequest, analyze_source};
use crate::codegen::Target;
use crate::test_support::test_session;

const SHIFT: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel k_b32(tensor<u32, [64]> a, mut tensor<u32, [64]> out) → void {
    for from a at [i] thread lane let v {
        let b32 bits ← v ↦ b32
        let b32 shifted ← bits ⇒ 16
        out[[i]] ← shifted ↦ u32
    }
}
main {
    let tensor<u32, [64]> a ← tu32[64] {}
    mut tensor<u32, [64]> out ← tu32[64] {}
    k_b32(a, mut out)
}
"#;

#[test]
fn metal_coordinate_gate_erases_only_synthesized_ranges() {
    let session = test_session(Target::MirMetal);
    let unit = analyze_source(&session, "shift.fab", SHIFT, AnalyzeRequest::default())
        .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    radix_codegen_shared::reject_ranged_int_type(&unit.types, Target::MirMetal)
        .expect("loop coordinate is not a ranged store");

    let ranged_source = format!("{SHIFT}\nfn declared(saturating<u8, 10 ‥ 240> x) → u8 {{ return x ↦ u8 }}\n");
    let unit = analyze_source(&session, "ranged.fab", &ranged_source, AnalyzeRequest::default())
        .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    radix_codegen_shared::reject_ranged_int_type(&unit.types, Target::MirMetal)
        .expect("static RangedInt store must be admitted on Metal");

    let witness_source = format!("{SHIFT}\nfn witness<size N>(trapping<i32, 0 ‥ N> x) → i32 {{ return x }}\n");
    let unit = analyze_source(&session, "witness.fab", &witness_source, AnalyzeRequest::default())
        .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let error = radix_codegen_shared::reject_ranged_int_type(&unit.types, Target::MirMetal)
        .expect_err("authored witness-ended range must remain rejected");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "ranged_witness_store_not_built_not_yet")
    );
}
