use super::*;

#[test]
fn artifact_version_is_13_for_lane_math() {
    // Version 29 added the internal TensorPermute carrier; these pins were
    // already stale before that bump (they still asserted 25) and track the
    // constant from here on.
    assert_eq!(PACKAGE_MIR_ARTIFACT_VERSION, 42);
    for operation in [
        radix_mir_core::MirEligibilityScopeOp::Enter,
        radix_mir_core::MirEligibilityScopeOp::Exit,
    ] {
        let intrinsic = radix_mir_core::MirIntrinsic::EligibilityScope(operation);
        let bytes = postcard::to_allocvec(&intrinsic).expect("encode permission marker");
        let restored: radix_mir_core::MirIntrinsic =
            postcard::from_bytes(&bytes).expect("decode permission marker");
        assert_eq!(restored, intrinsic);
    }
}

#[test]
fn list_join_operation_round_trips_in_version_33() {
    let op = radix_types::MirCollectionOp::Join;
    let bytes = postcard::to_allocvec(&op).expect("encode list join");
    let decoded: radix_types::MirCollectionOp =
        postcard::from_bytes(&bytes).expect("decode list join");
    assert_eq!(decoded, op);
    assert_eq!(PACKAGE_MIR_ARTIFACT_VERSION, 42);
}

#[test]
fn legacy_postcard_collection_ceiling_keeps_its_discriminant() {
    // `Ceiling` was variant 61 in package artifacts written before `Atan2` was
    // added. This historical inner enum tag remains live wire data independently
    // of the outer package artifact version.
    let legacy_ceiling_tag = [61];
    let decoded: radix_types::MirCollectionOp =
        postcard::from_bytes(&legacy_ceiling_tag).expect("legacy Ceiling tag decodes");
    assert_eq!(decoded, radix_types::MirCollectionOp::Ceiling);
}

#[test]
fn legacy_postcard_collection_neighbours_keep_their_discriminants() {
    // `Floor`, `Ceiling` and `Truncate` were variants 60, 61 and 62 in package
    // artifacts written before `ByteView` was added. A middle insertion shifts
    // the whole tail, so pin both neighbours of the tag above as well.
    for (tag, expected) in [
        ([60], radix_types::MirCollectionOp::Floor),
        ([61], radix_types::MirCollectionOp::Ceiling),
        ([62], radix_types::MirCollectionOp::Truncate),
    ] {
        let decoded: radix_types::MirCollectionOp =
            postcard::from_bytes(&tag).expect("legacy collection tag decodes");
        assert_eq!(decoded, expected);
    }
}

#[test]
fn byte_view_is_appended_after_the_legacy_collection_tags() {
    let bytes =
        postcard::to_allocvec(&radix_types::MirCollectionOp::ByteView).expect("encode byte view");
    let restored: radix_types::MirCollectionOp =
        postcard::from_bytes(&bytes).expect("decode byte view");
    assert_eq!(restored, radix_types::MirCollectionOp::ByteView);
    for legacy in [60u8, 61, 62] {
        assert_ne!(bytes, vec![legacy]);
    }
}

#[test]
fn strict_set_relations_are_appended_after_legacy_collection_tags() {
    for op in [
        radix_types::MirCollectionOp::IsStrictSubset,
        radix_types::MirCollectionOp::IsStrictSuperset,
    ] {
        let bytes = postcard::to_allocvec(&op).expect("encode strict set relation");
        let restored: radix_types::MirCollectionOp =
            postcard::from_bytes(&bytes).expect("decode strict set relation");
        assert_eq!(restored, op);
        for legacy in [60u8, 61, 62] {
            assert_ne!(bytes, vec![legacy]);
        }
    }
}

#[test]
fn axis_concat_ops_are_appended_after_the_legacy_collection_tags() {
    for op in [
        radix_types::MirCollectionOp::TensorConcat,
        radix_types::MirCollectionOp::TensorSliceAxis,
    ] {
        let bytes = postcard::to_allocvec(&op).expect("encode axis concat op");
        let restored: radix_types::MirCollectionOp =
            postcard::from_bytes(&bytes).expect("decode axis concat op");
        assert_eq!(restored, op);
        for legacy in [60u8, 61, 62] {
            assert_ne!(bytes, vec![legacy]);
        }
    }
}

#[test]
fn word_division_routes_round_trip_in_the_mir_vocabulary() {
    for width in [
        radix_types::NumericWidth::I8,
        radix_types::NumericWidth::U64,
    ] {
        for op in [
            radix_mir_core::MirBinOp::DivWord(width),
            radix_mir_core::MirBinOp::ModWord(width),
        ] {
            let bytes = postcard::to_allocvec(&op).expect("encode word route");
            let restored: radix_mir_core::MirBinOp =
                postcard::from_bytes(&bytes).expect("decode word route");
            assert_eq!(restored, op);
        }
    }
}

#[test]
fn device_program_wire_version_is_18_after_count_free_lifetime_break() {
    // validation step 3R U1 bumped the nested device-program wire version 3 → 4
    // (S1); S5-U5b bumps it 4 → 5 (the declared RepeatingStep step count
    // rides the lifetime variant); S5A-U1 bumps it 5 → 6 (every result
    // row's observation fact carries the explicit PerStep/EndOfRun
    // cadence); S6-C2 bumps it 6 → 7 (the recipe-variant wire mirrors and
    // the typed rank-extension broadcast fact change the canonical wire
    // bytes); council-7/council-8 (CB-2/CB-3) bumps it 7 → 8 (the GI3-1
    // shape changes become version-visible — wire-7 was an unpublished
    // clean break, no pre-GI3-1 wire-7 artifact escaped the repo — and
    // every AxisReduction plan + reduced buffer version carries the
    // producer-defined reduced-resource projection). The `9 → 10`
    // kernel-codegen break dropped the transitional composed-matmul
    // variant. S2 bumps it 10 → 11 (the batched plan variants
    // `BatchedTiledMatMul`/`BatchedRowSoftmax`/`BatchedTranspose` landed
    // inside wire-10 without a ratchet; a stale wire-10 device section
    // fails nested admission before field interpretation). The wire-shape
    // widening bumps it 11 → 12 (every buffer version carries the
    // producer-stamped parameter shape vector beside the flattened
    // element count). The 14 → 15 initial-generation break gives an
    // initialized read the distinct generation 0 and requires producer
    // dependencies for nonzero reads. The nested wire
    // version ratchets independently of the outer image version (S8) —
    // it currently does NOT coincide numerically with
    // `PACKAGE_MIR_ARTIFACT_VERSION`; the two are admitted by separate
    // gates. Version 18 makes RepeatingStep a unit variant, removing the
    // repetition count from portable program identity; version 19 accompanies
    // the thread-region mode metadata carrier.
    assert_eq!(WIRE_DEVICE_PROGRAM_VERSION, 24);
}

#[test]
fn distributed_section_versions_leave_the_accepted_wire_untouched() {
    // MD2-W1 (A7): the distributed section rides the accepted wire as an
    // optional sibling field with its OWN version ratchet. The nested
    // device-program wire version, the package artifact version, and the
    // section's own version are admitted by separate gates; none of the
    // frozen version constants changes with the distributed section.
    assert_eq!(WIRE_DISTRIBUTED_SECTION_VERSION, 1);
    assert_eq!(WIRE_DEVICE_PROGRAM_VERSION, 24);
    assert_eq!(PACKAGE_MIR_ARTIFACT_VERSION, 42);
}

#[test]
fn host_requirements_allowlist() {
    assert!(is_known_host_requirement("host:argv"));
    assert!(is_known_host_requirement("host:fs"));
    assert!(is_known_host_requirement("host:process"));
    assert!(!is_known_host_requirement("host:nope"));
    assert!(!is_known_host_requirement("kernel:foo.bar"));
    assert!(!is_known_host_requirement(""));
}

#[test]
fn target_feature_allowlist_extends_the_host_surface() {
    // DDCP2-U3: the device requirements migrate to typed target
    // features — `device:metal`/`device:cuda` spellings move to the
    // typed backend/target identity on the artifact. The known target
    // features are the compiled-in leaves' declared feature ids.
    assert!(is_known_target_feature("metal"));
    assert!(is_known_target_feature("cuda"));
    assert!(is_known_target_feature("macos-arm64"));
    assert!(is_known_target_feature("sm_120"));
    assert!(!is_known_target_feature("device:metal"));
    assert!(!is_known_target_feature("vulkan"));
    assert!(!is_known_target_feature(""));
}

#[test]
fn text_bytes_view_round_trips_as_a_typed_operation() {
    let op = radix_mir_core::MirIntrinsic::TextBytesView;
    let wire = postcard::to_allocvec(&op).expect("encode typed text byte view");
    let decoded: radix_mir_core::MirIntrinsic =
        postcard::from_bytes(&wire).expect("decode typed text byte view");
    assert_eq!(decoded, op);
}

#[test]
fn word_bit_round_trips_as_a_typed_operation() {
    for op in [
        radix_types::WordBitOp::Clz,
        radix_types::WordBitOp::Ctz,
        radix_types::WordBitOp::Ones,
        radix_types::WordBitOp::Rotl,
        radix_types::WordBitOp::Rotr,
        radix_types::WordBitOp::Bswap,
        radix_types::WordBitOp::Reverse,
    ] {
        let intrinsic = radix_mir_core::MirIntrinsic::WordBit(op);
        let wire = postcard::to_allocvec(&intrinsic).expect("encode word bit intrinsic");
        let decoded: radix_mir_core::MirIntrinsic =
            postcard::from_bytes(&wire).expect("decode word bit intrinsic");
        assert_eq!(decoded, intrinsic);
    }
}
