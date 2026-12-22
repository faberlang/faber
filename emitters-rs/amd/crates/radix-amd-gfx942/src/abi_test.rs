use super::*;
use crate::{encode::encode, inst::Inst};
use radix_amd_hsaco::HsacoModule;

#[test]
fn entry_bindings_and_descriptor_match_all_combinations() {
    for mask in 0..64u32 {
        for (dim, bits) in [
            (WorkitemIds::X, 0),
            (WorkitemIds::XY, 1),
            (WorkitemIds::XYZ, 2),
        ] {
            let input = EntryInputs {
                private_segment_buffer: mask & 1 != 0,
                dispatch_ptr: mask & 2 != 0,
                kernarg_segment_ptr: mask & 4 != 0,
                workgroup_ids: [mask & 8 != 0, mask & 16 != 0, mask & 32 != 0],
                workitem_ids: dim,
                sgprs: 11,
                ..Default::default()
            };
            let p = EntryPlan::new(input.clone()).unwrap();
            let mut n = 0;
            let mut expected = |enabled: bool, count| {
                if enabled {
                    let old = n;
                    n += count;
                    Some(old)
                } else {
                    None
                }
            };
            let r = p.registers();
            assert_eq!(
                r.private_segment_buffer,
                expected(input.private_segment_buffer, 4)
            );
            assert_eq!(r.dispatch_ptr, expected(input.dispatch_ptr, 2));
            assert_eq!(
                r.kernarg_segment_ptr,
                expected(input.kernarg_segment_ptr, 2)
            );
            let user = u32::from(input.private_segment_buffer) * 4
                + u32::from(input.dispatch_ptr) * 2
                + u32::from(input.kernarg_segment_ptr) * 2;
            for i in 0..3 {
                assert_eq!(r.workgroup_ids[i], expected(input.workgroup_ids[i], 1));
            }
            let d = p.descriptor();
            assert_eq!(
                d.kernel_code_properties,
                (mask as u16 & 3) | (((mask as u16 >> 2) & 1) << 3)
            );
            assert_eq!(
                d.compute_pgm_rsrc2,
                (user << 1) | (((mask >> 3) & 7) << 7) | (bits << 11)
            );
            assert_eq!(
                r.workitem_id_bits,
                [
                    Some((0, 10)),
                    (bits >= 1).then_some((10, 10)),
                    (bits >= 2).then_some((20, 10))
                ]
            );
        }
    }
}

#[test]
fn resource_granules_and_limits() {
    for (v, a, alloc, offset) in [
        (1, 0, 0, 0),
        (4, 0, 0, 0),
        (5, 0, 0, 1),
        (8, 0, 0, 1),
        (9, 0, 1, 2),
        (5, 1, 1, 1),
        (8, 8, 1, 1),
        (9, 5, 2, 2),
        (256, 256, 63, 63),
    ] {
        let p = EntryPlan::new(EntryInputs {
            vgprs: v,
            agprs: a,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(p.descriptor().compute_pgm_rsrc1 & 63, alloc, "{v} {a}");
        assert_eq!(p.descriptor().compute_pgm_rsrc3, offset);
    }
    for (sgpr, encoded) in [(0, 0), (2, 0), (3, 1), (10, 1), (11, 2), (102, 13)] {
        let p = EntryPlan::new(EntryInputs {
            sgprs: sgpr,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(p.total_sgprs(), sgpr + 6);
        assert_eq!((p.descriptor().compute_pgm_rsrc1 >> 6) & 15, encoded);
    }
    for (input, error) in [
        (
            EntryInputs {
                sgprs: 103,
                ..Default::default()
            },
            EntryError::SgprLimit,
        ),
        (
            EntryInputs {
                vgprs: 257,
                ..Default::default()
            },
            EntryError::VgprLimit,
        ),
        (
            EntryInputs {
                agprs: 257,
                ..Default::default()
            },
            EntryError::VgprLimit,
        ),
        (
            EntryInputs {
                vgprs: 0,
                ..Default::default()
            },
            EntryError::EntryRegisterCount,
        ),
        (
            EntryInputs {
                dispatch_ptr: true,
                sgprs: 1,
                ..Default::default()
            },
            EntryError::EntryRegisterCount,
        ),
        (
            EntryInputs {
                lds_bytes: 65537,
                ..Default::default()
            },
            EntryError::LdsLimit,
        ),
        (
            EntryInputs {
                max_flat_workgroup_size: 1025,
                ..Default::default()
            },
            EntryError::InvalidWorkgroupSize,
        ),
    ] {
        assert_eq!(EntryPlan::new(input).unwrap_err(), error);
    }
    let p = EntryPlan::new(EntryInputs {
        private_bytes: 16,
        fp32_rounding: RoundingMode::TowardZero,
        fp32_denormals: DenormalMode::FlushSource,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(p.descriptor().compute_pgm_rsrc2 & 1, 1);
    assert_eq!((p.descriptor().compute_pgm_rsrc1 >> 12) & 3, 3);
    assert_eq!((p.descriptor().compute_pgm_rsrc1 >> 16) & 3, 2);
}

fn arg(name: &str, offset: u32, size: u32, align: u32, hidden: bool) -> ArgLayout {
    ArgLayout {
        field: KernargField {
            name: name.into(),
            offset,
            size,
            value_kind: if hidden {
                "hidden_global_offset_x"
            } else {
                "by_value"
            }
            .into(),
            address_space: None,
        },
        align,
        hidden,
    }
}

#[test]
fn kernarg_layout_validation_and_metadata() {
    let base = EntryInputs {
        args: vec![arg("a", 0, 4, 4, false), arg("h", 8, 8, 8, true)],
        hidden_align: 8,
        hidden_size: 8,
        sgprs: 14,
        vgprs: 5,
        agprs: 6,
        workgroup_ids: [true, false, true],
        dispatch_ptr: true,
        kernarg_segment_ptr: true,
        ..Default::default()
    };
    let p = EntryPlan::new(base.clone()).unwrap();
    assert_eq!(p.descriptor().kernarg_size, 16);
    let fields: Vec<_> = base.args.iter().map(|a| a.field.clone()).collect();
    let mut bad_kind = base.clone();
    bad_kind.args[0].field.value_kind = "nonsense".into();
    assert_eq!(
        EntryPlan::new(bad_kind).unwrap_err(),
        EntryError::InvalidKernargLayout
    );
    let mut bad_space = base.clone();
    bad_space.args[0].field.address_space = Some("global".into());
    assert_eq!(
        EntryPlan::new(bad_space).unwrap_err(),
        EntryError::InvalidKernargLayout
    );
    let mut bad_fields = fields.clone();
    bad_fields[0].offset = 4;
    assert_eq!(
        p.kernel("k".into(), vec![0; 4], bad_fields).unwrap_err(),
        EntryError::MetadataMismatch
    );
    for args in [
        vec![arg("a", 1, 4, 4, false)],
        vec![arg("a", 0, 8, 4, false), arg("b", 4, 4, 4, false)],
        vec![arg("h", 0, 8, 8, true), arg("a", 0, 4, 4, false)],
        vec![arg("h", 16, 8, 8, true)],
        vec![arg("a", 0, 0, 1, false)],
        vec![arg("a", 0, 1, 3, false)],
    ] {
        assert_eq!(
            EntryPlan::new(EntryInputs {
                args,
                ..base.clone()
            })
            .unwrap_err(),
            EntryError::InvalidKernargLayout
        );
    }
    assert_eq!(
        EntryPlan::new(EntryInputs {
            args: vec![arg("a", u32::MAX, 1, 1, false)],
            ..Default::default()
        })
        .unwrap_err(),
        EntryError::KernargOverflow
    );
    let kernel = p
        .kernel("test".into(), encode(Inst::EndPgm).unwrap(), fields)
        .unwrap();
    let module = HsacoModule {
        ef_amdgpu_mach: 0x4c,
        target_triple: "amdgcn-amd-amdhsa--gfx942".into(),
        kernels: vec![kernel],
    };
    let bytes = module.emit().unwrap();
    let u64le = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize;
    let shoff = u64le(40);
    let section = |index: usize| {
        let h = shoff + index * 64;
        let start = u64le(h + 24);
        &bytes[start..start + u64le(h + 32)]
    };
    let note = section(1);
    // The note writer serializes each key as MessagePack str32 then uint32.
    let note_value = |key: &str| {
        let pos = note
            .windows(key.len())
            .position(|w| w == key.as_bytes())
            .unwrap()
            + key.len();
        assert_eq!(note[pos], 0xce);
        u32::from_be_bytes(note[pos + 1..pos + 5].try_into().unwrap())
    };
    assert_eq!(
        note_value(".kernarg_segment_size"),
        p.descriptor().kernarg_size
    );
    assert_eq!(note_value(".sgpr_count"), p.total_sgprs());
    assert_eq!(note_value(".vgpr_count"), 5);
    assert_eq!(note_value(".agpr_count"), 6);
    assert_eq!(note_value(".max_flat_workgroup_size"), 1024);
    let rodata = section(5);
    let text = section(6);
    assert_eq!(text, encode(Inst::EndPgm).unwrap());
    let mut actual: [u8; 64] = rodata[..64].try_into().unwrap();
    actual[16..24].fill(0); // linker's entry displacement is image-relative
    assert_eq!(actual, p.descriptor().encode(0));
}

#[test]
fn descriptor_matches_llvm_mc_gfx942_reference() {
    // LLVM 23 llvm-mc, gfx942: next_free_sgpr=10, next_free_vgpr=5,
    // accum_offset=8, denorm_mode_32=3, workgroup_id_x disabled.
    let plan = EntryPlan::new(EntryInputs {
        sgprs: 10,
        vgprs: 5,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(plan.descriptor().compute_pgm_rsrc1, 0x00af_0040);
    assert_eq!(plan.descriptor().compute_pgm_rsrc2, 0);
    assert_eq!(plan.descriptor().compute_pgm_rsrc3, 1);
}

#[test]
fn fixed_kernarg_kind_sizes_and_alignment() {
    for (kind, size) in [
        ("global_buffer", 8),
        ("dynamic_shared_pointer", 4),
        ("sampler", 8),
        ("image", 8),
        ("pipe", 8),
        ("queue", 8),
        ("hidden_global_offset_x", 8),
        ("hidden_global_offset_y", 8),
        ("hidden_global_offset_z", 8),
        ("hidden_printf_buffer", 8),
        ("hidden_hostcall_buffer", 8),
        ("hidden_default_queue", 8),
        ("hidden_completion_action", 8),
        ("hidden_multigrid_sync_arg", 8),
        ("hidden_block_count_x", 4),
        ("hidden_block_count_y", 4),
        ("hidden_block_count_z", 4),
        ("hidden_group_size_x", 2),
        ("hidden_group_size_y", 2),
        ("hidden_group_size_z", 2),
        ("hidden_remainder_x", 2),
        ("hidden_remainder_y", 2),
        ("hidden_remainder_z", 2),
        ("hidden_grid_dims", 2),
        ("hidden_heap_v1", 8),
        ("hidden_dynamic_lds_size", 4),
        ("hidden_private_base", 4),
        ("hidden_shared_base", 4),
        ("hidden_queue_ptr", 8),
    ] {
        let hidden = kind.starts_with("hidden_");
        let mut a = arg("a", 0, size, size, hidden);
        a.field.value_kind = kind.into();
        let input = EntryInputs {
            args: vec![a],
            hidden_size: if hidden { size } else { 0 },
            hidden_align: size,
            ..Default::default()
        };
        assert!(EntryPlan::new(input.clone()).is_ok(), "{kind}");
        for (bad_size, bad_align) in [(size - 1, size), (size + 1, size), (size, size / 2)] {
            let mut bad = input.clone();
            bad.args[0].field.size = bad_size;
            bad.args[0].align = bad_align;
            assert_eq!(
                EntryPlan::new(bad).unwrap_err(),
                EntryError::InvalidKernargLayout,
                "{kind}: size {bad_size}, align {bad_align}"
            );
        }
    }
}

#[test]
fn variable_kernarg_kinds_and_overalignment() {
    for kind in ["by_value", "hidden_none"] {
        let hidden = kind.starts_with("hidden_");
        let mut a = arg("a", 0, 3, 1, hidden);
        a.field.value_kind = kind.into();
        assert!(
            EntryPlan::new(EntryInputs {
                args: vec![a],
                hidden_size: if hidden { 3 } else { 0 },
                ..Default::default()
            })
            .is_ok()
        );
    }
    let mut a = arg("p", 0, 8, 16, false);
    a.field.value_kind = "global_buffer".into();
    assert!(
        EntryPlan::new(EntryInputs {
            args: vec![a.clone()],
            ..Default::default()
        })
        .is_ok()
    );
    a.field.offset = 8;
    assert_eq!(
        EntryPlan::new(EntryInputs {
            args: vec![a],
            ..Default::default()
        })
        .unwrap_err(),
        EntryError::InvalidKernargLayout
    );
}
