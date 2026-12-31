//! Regression tests for field-lane disjoint-write proofs, alias rejection,
//! indirect collision rejection, and packed-word RMW word sharing (`#4458`).

use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;
use radix_types::{FieldLayout, SpaceRef};

use crate::PassConfig;
use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_checking();
    config.locale_pack =
        Some(LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack"));
    analyze_source_with_config(source, config)
}

fn find_space_id(fixture: &AnalyzedFixture, name: &str) -> radix_hir::DefId {
    let hir = fixture.result.hir.as_ref().expect("expected lowered HIR");
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if fixture.interner.resolve(space.name) == name => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("space `{name}` not found"))
}

fn expect_lane_error(source: &str, expected_reason: &str) {
    let fixture = analyze_en(source);
    let errors: Vec<_> = fixture
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(
        !errors.is_empty(),
        "expected E0884 ({expected_reason}), but program was accepted"
    );
    assert!(
        errors.iter().any(
            |d| d.diagnostic_id == Some(DiagnosticId::LaneIndependenceUnproven)
                && d.args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == expected_reason)
        ),
        "expected E0884 with reason `{expected_reason}`, got: {errors:?}"
    );
}

#[test]
fn field_lane_accepts_disjoint_write_and_distinct_gather_read() {
    let fixture = analyze_en(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn step(field<Worker, f32> prev, mut field<Worker, f32> dst) {
    for from Worker thread lane let p {
        dst[p] ← prev[p]
    }
}
"#,
    );
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    let worker = SpaceRef::Named(find_space_id(&fixture, "Worker"));
    let proofs: Vec<_> = fixture
        .result
        .shape_obligations
        .field_lane_proofs
        .values()
        .collect();
    assert_eq!(
        proofs.len(),
        2,
        "expected write + gather read proofs, got: {proofs:?}"
    );
    assert!(proofs.iter().any(|p| p.is_write
        && p.loop_domain == worker
        && p.field_domain == worker
        && p.layout == FieldLayout::Compact
        && p.independent_element
        && p.packed_bits.is_none()));
    assert!(proofs.iter().any(|p| !p.is_write
        && p.loop_domain == worker
        && p.field_domain == worker
        && p.layout == FieldLayout::Compact
        && p.independent_element
        && p.packed_bits.is_none()));
}

#[test]
fn field_lane_accepts_gather_from_fixed_key_of_distinct_field_and_own_rmw() {
    let fixture = analyze_en(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn gather(field<Worker, f32> prev, mut field<Worker, f32> dst) {
    for from Worker thread lane let p {
        dst[p] ← prev[Worker[0]] + dst[p]
    }
}
"#,
    );
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    let proofs = &fixture.result.shape_obligations.field_lane_proofs;
    assert_eq!(
        proofs.len(),
        3,
        "expected dst write + prev read + dst read: {proofs:?}"
    );
    assert_eq!(proofs.values().filter(|p| p.is_write).count(), 1);
    assert_eq!(proofs.values().filter(|p| !p.is_write).count(), 2);
}

#[test]
fn field_lane_accepts_filtered_subset_with_holes_and_nonzero_offset() {
    let fixture = analyze_en(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30, 40] }
space Senior = Worker { without id ≡ 20 }
fn update_compact(field<Worker, f32> prev, mut field<Worker, f32> dst) {
    for from Senior thread lane let p {
        dst[p] ← prev[p]
    }
}
fn update_masked(field<Worker, f32, via masked> prev, mut field<Worker, f32, via masked> dst) {
    for from Senior thread lane let p {
        dst[p] ← prev[p]
    }
}
fn update_with_coord(field<Worker, f32> prev, mut field<Worker, f32> dst) {
    for from Senior at [i] thread lane let p {
        dst[p] ← prev[p]
    }
}
"#,
    );
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    let worker = SpaceRef::Named(find_space_id(&fixture, "Worker"));
    let senior = SpaceRef::Named(find_space_id(&fixture, "Senior"));
    let proofs: Vec<_> = fixture
        .result
        .shape_obligations
        .field_lane_proofs
        .values()
        .collect();
    assert_eq!(proofs.len(), 6, "expected 3 writes + 3 reads: {proofs:?}");
    assert!(proofs.iter().any(|p| p.is_write
        && p.loop_domain == senior
        && p.field_domain == worker
        && p.layout == FieldLayout::Compact
        && p.independent_element));
    assert!(proofs.iter().any(|p| p.is_write
        && p.loop_domain == senior
        && p.field_domain == worker
        && p.layout == FieldLayout::Masked
        && p.independent_element));
}

#[test]
fn field_lane_rejects_indirect_and_fixed_point_write_collisions() {
    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn bad_fixed(mut field<Worker, f32> dst) {
    for from Worker thread lane let p {
        dst[Worker[0]] ← 1.0
    }
}
"#,
        "write_not_own_coordinate",
    );

    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn bad_param(mut field<Worker, f32> dst, point<Worker> target) {
    for from Worker thread lane let p {
        dst[target] ← 1.0
    }
}
"#,
        "write_not_own_coordinate",
    );

    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn map_key(point<Worker> p) → point<Worker> { return Worker[0] }
fn bad_indirect(mut field<Worker, f32> dst) {
    for from Worker thread lane let p {
        dst[map_key(p)] ← 1.0
    }
}
"#,
        "write_not_own_coordinate",
    );

    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn bad_nested(mut field<Worker, f32> dst) {
    for exclusive 2 thread lane let outer {
        for from Worker thread lane let p {
            dst[p] ← 1.0
        }
    }
}
"#,
        "write_not_own_coordinate",
    );
}

#[test]
fn field_lane_rejects_overlapping_writable_aliases_and_raw_backing_reads() {
    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn bad_alias_read(mut tensor<f32, [3]> buf) {
    do {
        mut field<Worker, f32> f ← buf ↦ field<Worker, f32>
        for from Worker thread lane let p {
            f[p] ← buf[0]
        }
    } catch err {}
}
"#,
        "written_storage_neighbor_read",
    );

    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
space Senior = Worker { without id ≡ 20 }
fn bad_shifted_view_read(mut tensor<f32, [3]> buf, field<Senior, f32> other) {
    do {
        mut field<Worker, f32> f ← buf ↦ field<Worker, f32>
        mut field<Worker, f32> alias ← buf ↦ field<Worker, f32>
        for from Senior thread lane let p {
            f[p] ← alias[Worker[0]]
        }
    } catch err {}
}
"#,
        "written_storage_neighbor_read",
    );

    let overlap_call = analyze_en(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
kernel step(field<Worker, f32> prev, mut field<Worker, f32> dst) {
    for from Worker thread lane let p {
        dst[p] ← prev[p]
    }
}
fn caller(mut field<Worker, f32> buf) {
    step(buf, mut buf)
}
"#,
    );
    assert!(
        overlap_call
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)),
        "expected KernelArgumentOverlap for aliased kernel field args, got: {:?}",
        overlap_call.result.diagnostics
    );

    let overlap_view_call = analyze_en(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
kernel step(field<Worker, f32> prev, mut field<Worker, f32> dst) {
    for from Worker thread lane let p {
        dst[p] ← prev[p]
    }
}
fn caller(mut tensor<f32, [3]> buf) {
    do {
        let field<Worker, f32> ro ← buf ↦ field<Worker, f32>
        mut field<Worker, f32> rw ← buf ↦ field<Worker, f32>
        step(ro, mut rw)
    } catch err {}
}
"#,
    );
    assert!(
        overlap_view_call
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)),
        "expected KernelArgumentOverlap for two views over the same tensor, got: {:?}",
        overlap_view_call.result.diagnostics
    );

    let overlap_inline_view_call = analyze_en(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
kernel step(field<Worker, f32> prev, mut field<Worker, f32> dst) {
    for from Worker thread lane let p {
        dst[p] ← prev[p]
    }
}
fn caller(mut tensor<f32, [3]> buf) {
    do {
        step(buf ↦ field<Worker, f32>, mut buf ↦ field<Worker, f32>)
    } catch err {}
}
"#,
    );
    assert!(
        overlap_inline_view_call
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)),
        "expected KernelArgumentOverlap for two inline field views over the same tensor, got: {:?}",
        overlap_inline_view_call.result.diagnostics
    );
}

#[test]
fn field_lane_rejects_packed_word_rmw_and_accepts_disjoint_words_and_native_scalars() {
    // Sub-word packed integer (`unsigned[4]`) shares word 0 across slots 0..7.
    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn bad_u4(mut field<Worker, unsigned[4]> dst) {
    for from Worker thread lane let p {
        dst[p] ← 1
    }
}
"#,
        "packed_word_rmw_conflict",
    );

    // Sub-word signed packed integer (`signed[5]`) shares word 0.
    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn bad_i5(mut field<Worker, signed[5]> dst) {
    for from Worker thread lane let p {
        dst[p] ← 1
    }
}
"#,
        "packed_word_rmw_conflict",
    );

    // Non-byte-aligned raw bits (`bits[4]`) shares word 0.
    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn bad_bits4(mut field<Worker, bits[4]> dst) {
    for from Worker thread lane let p {
        dst[p] ← 1
    }
}
"#,
        "packed_word_rmw_conflict",
    );

    // Parameterized sub-word float (`float[4, 3]` = 8-bit `PackedFloatWords`) shares word 0.
    expect_lane_error(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn bad_fp8(mut field<Worker, float[4, 3]> dst) {
    for from Worker thread lane let p {
        dst[p] ← 1.0
    }
}
"#,
        "packed_word_rmw_conflict",
    );

    // Masked filtered subset {0, 1} on unsigned[4] shares word 0 -> REJECTED.
    expect_lane_error(
        r#"
space Row { axis u32 col ∈ 0 ‥ 16 }
space SameWord = Row { with col ≡ 0 or col ≡ 1 }
fn bad_masked_same_word(mut field<Row, unsigned[4], via masked> dst) {
    for from SameWord thread lane let p {
        dst[p] ← 1
    }
}
"#,
        "packed_word_rmw_conflict",
    );

    // Masked filtered subset {0, 8} on unsigned[4] hits word 0 and word 1 (disjoint 32-bit words) -> ACCEPTED.
    let disjoint_words = analyze_en(
        r#"
space Row { axis u32 col ∈ 0 ‥ 16 }
space DistinctWords = Row { with col ≡ 0 or col ≡ 8 }
fn ok_masked_disjoint_words(mut field<Row, unsigned[4], via masked> dst) {
    for from DistinctWords thread lane let p {
        dst[p] ← 1
    }
}
"#,
    );
    assert!(
        disjoint_words.success(),
        "distinct 32-bit words should be accepted: {:?}",
        disjoint_words.result.diagnostics
    );
    let proof = disjoint_words
        .result
        .shape_obligations
        .field_lane_proofs
        .values()
        .next()
        .expect("expected field lane proof");
    assert!(proof.is_write);
    assert!(!proof.independent_element);
    assert_eq!(proof.packed_bits, Some(4));
    assert_eq!(proof.layout, FieldLayout::Masked);

    // Native dense scalars (`u8`, `u32`, `bool`) have independent byte/word cells -> ACCEPTED.
    let native_ok = analyze_en(
        r#"
space Worker { axis u32 id ∈ [10, 20, 30] }
fn ok_u8(mut field<Worker, u8> dst) {
    for from Worker thread lane let p { dst[p] ← 1 }
}
fn ok_u32(mut field<Worker, u32> dst) {
    for from Worker thread lane let p { dst[p] ← 1 }
}
fn ok_bool(mut field<Worker, bool> dst) {
    for from Worker thread lane let p { dst[p] ← true }
}
"#,
    );
    assert!(native_ok.success(), "{:?}", native_ok.result.diagnostics);
    assert!(
        native_ok
            .result
            .shape_obligations
            .field_lane_proofs
            .values()
            .all(|p| p.independent_element && p.packed_bits.is_none())
    );
}
