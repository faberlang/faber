use super::*;
use radix_kir::{Determinism, KernelTier, Printer, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{MirProjection, MirTemp, MirTempId, MirValueKind};

#[test]
fn native_16_lane_copy_lowers_and_preserves_odd_buffer_bytes() {
    for (width, scalar, bytes) in [
        (
            NumericWidth::I16,
            ScalarType::I16,
            vec![0, 128, 255, 255, 0, 0, 1, 0, 255, 127],
        ),
        (
            NumericWidth::U16,
            ScalarType::U16,
            vec![0, 0, 1, 0, 0, 128, 254, 255, 255, 255],
        ),
    ] {
        let (mut types, interner, mut function) = lane_copy_with_extent_reads(&[]);
        let element = types.sized_numeric(Primitive::Int, width);
        let count = types.intern_index(IndexExpr::Literal(5));
        let tensor = MirType::semantic(types.tensor_with_shape(element, count));
        let element_ty = MirType::semantic(element);
        for param in &mut function.params[..2] {
            param.ty = tensor;
        }
        for local in &mut function.locals[..2] {
            local.ty = tensor;
        }
        function.temps.push(MirTemp {
            id: MirTempId(0),
            ty: element_ty,
            span: span(),
        });
        let index = |base| MirPlace {
            base: radix_mir::MirPlaceBase::Local(MirLocalId(base)),
            projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
                MirLocalId(2),
            )))],
        };
        function.blocks[0].statements = vec![
            lane_assign(
                MirPlace::temp(MirTempId(0)),
                0,
                MirValueKind::Operand(MirOperand::Place(index(0))),
                element_ty,
            ),
            lane_assign(
                index(1),
                1,
                MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                element_ty,
            ),
        ];
        let boolean = MirType::semantic(types.primitive(Primitive::Bool));
        function.temps.push(MirTemp {
            id: MirTempId(1),
            ty: boolean,
            span: span(),
        });
        let body = std::mem::take(&mut function.blocks[0].statements);
        function.blocks[0].statements.push(lane_assign(
            MirPlace::temp(MirTempId(1)),
            2,
            MirValueKind::Binary {
                op: radix_mir::MirBinOp::Lt,
                lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                rhs: MirOperand::Constant(radix_mir::MirConstant::Int(5)),
            },
            boolean,
        ));
        function.blocks[0].terminator.kind = MirTerminatorKind::Branch {
            condition: MirOperand::Temp(MirTempId(1)),
            then_block: MirBlockId(1),
            else_block: MirBlockId(2),
        };
        function.blocks.push(MirBlock {
            id: MirBlockId(1),
            statements: body,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(MirBlockId(2)),
                span: span(),
            },
            span: span(),
        });
        function.blocks.push(MirBlock {
            id: MirBlockId(2),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        });
        let validated = validated(&types, vec![function]);
        let context = radix_mir::device::MirDeviceContext::from_hir_roles(
            [(DefId(1), radix_mir::device::MirDeviceRole::Kernel)]
                .into_iter()
                .collect(),
        );
        let verdict =
            radix_mir::device::classify_device_safe_for_target_entry(&validated, &context);
        assert!(verdict.is_capable(), "device safety: {verdict:?}");
        let function = &validated.program().functions[0];
        let signature = radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            function, validated.validation(), &interner,
        ).expect("copy ABI");
        let mut metadata = fixture_metadata(&validated.program().functions);
        metadata
            .get_mut(&MirFunctionId(1))
            .unwrap()
            .lane_domain_local = Some(MirLocalId(0));
        let (device, _) = build_device_program(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &metadata,
        )
        .expect("device program");
        let elements = crate::profile_resources::lane_resource_elems(&device.kernels[0], &types);
        assert_eq!(elements.values().filter(|&&e| e == scalar).count(), 2);
        let cell = radix_kir::types::Type::Scalar(scalar);
        assert_eq!((cell.size_bytes(), cell.align_bytes()), (2, 2));
        let lane = crate::lane::LaneKernel {
            name: "copy",
            function,
            signature: &signature,
            context: validated.validation(),
            domain: 0,
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let kir = crate::lane::lower_lane_kernel(
                &lane,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("lower copy");
            radix_kir::validate(&kir, &target).expect("valid KIR");
            if target == Target::metal() {
                let output = radix_kir_msl::kir::MetalPrinter
                    .print(&kir, &target)
                    .expect("MSL");
                assert!(
                    output
                        .artifact
                        .text()
                        .unwrap()
                        .contains(if scalar == ScalarType::I16 {
                            "short"
                        } else {
                            "ushort"
                        })
                );
            } else if target == Target::nvptx_sm80() {
                let output = radix_kir_ptx::PtxPrinter::nvptx()
                    .print(&kir, &target)
                    .expect("PTX");
                assert!(
                    output
                        .artifact
                        .text()
                        .unwrap()
                        .contains(if scalar == ScalarType::I16 {
                            ".s16"
                        } else {
                            ".u16"
                        })
                );
            } else {
                let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &target, 0)
                    .expect("native stage");
                let mut output = vec![0_u8; bytes.len()];
                let rows = [
                    radix_kir_clif::PackedArgRepr {
                        read: bytes.as_ptr(),
                        scratch: std::ptr::null_mut(),
                        len: bytes.len(),
                        element: 0,
                    },
                    radix_kir_clif::PackedArgRepr {
                        read: output.as_ptr(),
                        scratch: output.as_mut_ptr(),
                        len: output.len(),
                        element: 2,
                    },
                ];
                let mut status = [u32::MAX; 4];
                // SAFETY: the input, output and status remain live and disjoint for the call.
                unsafe { (stage.entry())(0, 64, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
                assert_eq!(
                    status[radix_kir_clif::abi::STATUS_KIND],
                    radix_kir_clif::abi::STATUS_OK
                );
                assert_eq!(output, bytes);
                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_bytes(scalar, bytes.clone()))
                    .with_buffer("b1", Buffer::zeroed(scalar, 5));
                let result = run(&kir, &mut memory).expect("execute copy");
                assert!(result.fault.is_none(), "{:?}", result.fault);
                assert_eq!(memory.buffer("b1").unwrap().bytes(), bytes);
            }
        }
    }
}
