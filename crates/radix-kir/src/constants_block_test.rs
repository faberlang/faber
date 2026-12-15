//! The constants block's layout and pack contract.

use super::*;
use crate::param::{ConstantSlot, Param};
use crate::types::Type;

fn scalar(name: &str, ty: ScalarType) -> Param {
    Param::Scalar {
        name: name.to_owned(),
        ty: Type::Scalar(ty),
    }
}

fn extent(buffer: &str, axis: u8) -> Param {
    Param::Extent {
        buffer: buffer.to_owned(),
        axis,
    }
}

fn record() -> Type {
    Type::Record(crate::types::Record {
        name: "pair".to_owned(),
        size: 8,
        align: 4,
        fields: Vec::new(),
    })
}

#[test]
fn layout_places_inline_values_at_their_aligned_offsets() {
    let params = vec![
        extent("x", 0),
        scalar("half", ScalarType::Bf16),
        scalar("num", ScalarType::F32),
        Param::Range {
            name: "window".to_owned(),
        },
        scalar("wide", ScalarType::I64),
    ];
    let block = ConstantsBlock::layout("k_constants", &params).expect("lays out");
    let offsets: Vec<u32> = block.entries.iter().map(|entry| entry.offset).collect();
    assert_eq!(offsets, vec![0, 4, 8, 16, 24]);
    assert_eq!(block.size, 32);
}

#[test]
fn constants_slots_come_first_at_aligned_offsets() {
    let params = vec![
        extent("x", 0),
        Param::Constants {
            name: "cfg".to_owned(),
            slots: vec![
                ConstantSlot::Window("window".to_owned()),
                ConstantSlot::SlabOrigin {
                    buffer: "a".to_owned(),
                },
            ],
        },
    ];
    let block = ConstantsBlock::layout("k_constants", &params).expect("lays out");
    assert_eq!(block.entries[0].offset, 0);
    assert_eq!(
        block.entries[0].value,
        ConstantValue::Window("window".into())
    );
    assert_eq!(block.entries[1].offset, 8);
    assert_eq!(
        block.entries[1].value,
        ConstantValue::SlabOrigin {
            buffer: "a".to_owned()
        }
    );
    // The extent follows the slots.
    assert_eq!(block.entries[2].offset, 24);
    assert_eq!(block.size, 32);
}

#[test]
fn buffers_and_record_scalars_are_not_in_the_block() {
    let params = vec![
        Param::buffer("x", ScalarType::F32, crate::param::Access::Read),
        Param::Scalar {
            name: "pair".to_owned(),
            ty: record(),
        },
        scalar("num", ScalarType::F32),
    ];
    let block = ConstantsBlock::layout("k_constants", &params).expect("lays out");
    assert_eq!(block.entries.len(), 1);
    assert_eq!(
        block.entries[0].value,
        ConstantValue::Scalar {
            name: "num".to_owned(),
            ty: ScalarType::F32
        }
    );
    assert_eq!(block.size, 8);
}

#[test]
fn pack_writes_little_endian_values_at_their_offsets() {
    let params = vec![
        extent("x", 0),
        Param::Range {
            name: "window".to_owned(),
        },
    ];
    let block = ConstantsBlock::layout("k_constants", &params).expect("lays out");
    let bytes = block
        .pack(|value| match value {
            ConstantValue::Extent { .. } => Ok(7u32.to_le_bytes().to_vec()),
            ConstantValue::Window(_) => {
                let mut bytes = Vec::new();
                bytes.extend_from_slice(&3u32.to_le_bytes());
                bytes.extend_from_slice(&12u32.to_le_bytes());
                Ok(bytes)
            }
            other => Err(format!("unexpected {other:?}")),
        })
        .expect("packs");
    assert_eq!(&bytes[0..4], &7u32.to_le_bytes());
    assert_eq!(bytes[4..8], [0, 0, 0, 0]);
    assert_eq!(&bytes[8..12], &3u32.to_le_bytes());
    assert_eq!(&bytes[12..16], &12u32.to_le_bytes());
    assert_eq!(bytes.len(), 16);
}

#[test]
fn pack_into_matches_pack_byte_for_byte() {
    let params = vec![
        extent("x", 0),
        Param::Range {
            name: "window".to_owned(),
        },
    ];
    let block = ConstantsBlock::layout("k_constants", &params).expect("lays out");
    let packed = block
        .pack(|value| match value {
            ConstantValue::Extent { .. } => Ok(7u32.to_le_bytes().to_vec()),
            ConstantValue::Window(_) => {
                let mut bytes = Vec::new();
                bytes.extend_from_slice(&3u32.to_le_bytes());
                bytes.extend_from_slice(&12u32.to_le_bytes());
                Ok(bytes)
            }
            other => Err(format!("unexpected {other:?}")),
        })
        .expect("packs");
    let mut into = Vec::new();
    block
        .pack_into(&mut into, |value, out| match value {
            ConstantValue::Extent { .. } => {
                out.copy_from_slice(&7u32.to_le_bytes());
                Ok(())
            }
            ConstantValue::Window(_) => {
                out[..4].copy_from_slice(&3u32.to_le_bytes());
                out[4..].copy_from_slice(&12u32.to_le_bytes());
                Ok(())
            }
            other => Err(format!("unexpected {other:?}")),
        })
        .expect("packs into scratch");
    assert_eq!(into, packed);
}

#[test]
fn pack_into_reports_the_same_bounds_error_as_pack() {
    let block = ConstantsBlock {
        name: "k_constants".to_owned(),
        entries: vec![ConstantEntry {
            offset: 4,
            value: ConstantValue::Window("window".to_owned()),
        }],
        size: 8,
    };
    let packed = block.pack(|_| Ok::<_, String>(vec![0u8; 8]));
    let mut into = Vec::new();
    let packed_into = block.pack_into(&mut into, |_, out| {
        out.fill(0);
        Ok::<_, String>(())
    });
    assert_eq!(
        packed_into.expect_err("bounds are refused"),
        packed.expect_err("bounds are refused")
    );
}

#[test]
fn pack_refuses_a_value_whose_length_is_not_its_size() {
    let params = vec![scalar("num", ScalarType::I64)];
    let block = ConstantsBlock::layout("k_constants", &params).expect("lays out");
    let refused = block.pack(|_| Ok::<_, String>(vec![0u8; 4]));
    assert_eq!(
        refused,
        Err(PackError::Length {
            name: "num".to_owned(),
            expected: 8,
            found: 4,
        })
    );
}

#[test]
fn pack_refuses_a_value_that_runs_past_the_block() {
    let block = ConstantsBlock {
        name: "k_constants".to_owned(),
        entries: vec![ConstantEntry {
            offset: 4,
            value: ConstantValue::Window("window".to_owned()),
        }],
        size: 8,
    };
    let refused = block.pack(|_| Ok::<_, String>(vec![0u8; 8]));
    assert!(matches!(refused, Err(PackError::Bounds { .. })));
}

#[test]
fn bool_scalar_layout_packs_both_values_between_numeric_arguments() {
    let params = vec![
        scalar("a", ScalarType::U8),
        scalar("flag", ScalarType::Bool),
        scalar("b", ScalarType::U32),
    ];
    let block = ConstantsBlock::layout("constants", &params).unwrap();
    assert_eq!(
        block
            .entries
            .iter()
            .map(|entry| entry.offset)
            .collect::<Vec<_>>(),
        [0, 1, 4]
    );
    for flag in [false, true] {
        let bytes = block
            .pack(|value| -> Result<Vec<u8>, ()> {
                Ok(match value.name() {
                    "a" => vec![42],
                    "flag" => vec![u8::from(flag)],
                    "b" => 7u32.to_le_bytes().to_vec(),
                    _ => unreachable!(),
                })
            })
            .unwrap();
        assert_eq!(bytes, [42, u8::from(flag), 0, 0, 7, 0, 0, 0]);
    }
}
