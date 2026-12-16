use super::*;

#[test]
fn packed_word_wire_restore_refuses_cpu_metadata() {
    for signed in [false, true] {
        let wire = KindWire::from(ElementKind {
            scalar: ScalarKind::PackedWord { bits: 6, signed },
            lanes: None,
        });
        assert_eq!(
            wire.restore().unwrap_err(),
            "cpu image element metadata is invalid"
        );
    }
    assert!(
        KindWire {
            scalar: ScalarWire::U32,
            lanes: None,
        }
        .restore()
        .is_ok()
    );
}

#[test]
fn kind_wire_accepts_packed_four_byte_vec3_and_refuses_narrow_lanes() {
    let valid = KindWire {
        scalar: ScalarWire::F32,
        lanes: Some(3),
    }
    .restore();
    assert!(matches!(valid, Ok(kind) if kind.width() == 12));

    let invalid = KindWire {
        scalar: ScalarWire::I8,
        lanes: Some(3),
    }
    .restore();
    assert!(
        invalid.is_err(),
        "vec3 with a one-byte lane is not admitted"
    );
}
