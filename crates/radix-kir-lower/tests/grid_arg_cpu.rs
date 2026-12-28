//! CPU execution of integer grid arg reductions against the KIR oracle.
use std::collections::BTreeMap;

use radix_kir::printer::BindingSource;
use radix_kir::{
    ConstantValue, Determinism, FoldOp, KernelTier, NamedExtents, ScalarType, Size, Target, Type,
};
use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
use radix_kir_lower::grid_reduce::{ArgCoords, GridCombine, GridReduceSpec, OutIndex, build};
use radix_kir_oracle::{Buffer, Memory, run};

#[test]
fn integer_grid_arg_cpu_matches_oracle() {
    let target = Target::cranelift();
    for (elem, low, high) in [
        (ScalarType::I8, i8::MIN as i64, i8::MAX as i64),
        (ScalarType::I16, i16::MIN as i64, i16::MAX as i64),
        (ScalarType::I32, i32::MIN as i64, i32::MAX as i64),
        (ScalarType::I64, i64::MIN, i64::MAX),
        (ScalarType::U8, 0, u8::MAX as i64),
        (ScalarType::U16, 0, u16::MAX as i64),
        (ScalarType::U32, 0, u32::MAX as i64),
        (ScalarType::U64, 0, -1),
    ] {
        // Tie across the canonical 1024-element block boundary.
        let mut values = vec![1i64; 2050];
        values[1023] = low;
        values[1024] = low;
        values[2047] = high;
        values[2048] = high;
        for (values, tied_identity) in [
            (values, false),
            (vec![low; 2050], true),
            (vec![high; 2050], true),
        ] {
            let width = elem.size_bytes() as usize;
            let input: Vec<u8> = values
                .iter()
                .flat_map(|v| v.to_le_bytes()[..width].to_vec())
                .collect();
            for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
                for output in [ScalarType::I32, ScalarType::U32] {
                    let spec = GridReduceSpec {
                        virtual_domain: None,
                        ordered: false,
                        name: "grid".into(),
                        op,
                        elem,
                        value: radix_kir_lower::lane::ReduceValue::Number,
                        term: None,
                        group: None,
                        group_captures: Vec::new(),
                        group_empty: None,
                        input: "x".into(),
                        output: "out".into(),
                        output_elem: output,
                        output_policy: radix_kir::ir::StorePolicy::Plain,
                        out_index: OutIndex::Const(0),
                        arg_coords: ArgCoords::Flat,
                        count: Size::lit(values.len() as u64),
                        determinism: Determinism::Deterministic,
                        combine: GridCombine::TwoStage,
                    };
                    let program = build(&spec, &target, KernelTier::Default).unwrap();
                    let mut oracle = Memory::new()
                        .with_buffer("x", Buffer::from_bytes(elem, input.clone()))
                        .with_buffer("out", Buffer::zeroed(output, 1));
                    run(&program, &mut oracle).unwrap();
                    let extents = NamedExtents::new();
                    let mut buffers = BTreeMap::from([
                        ("x".to_owned(), input.clone()),
                        ("out".to_owned(), vec![0u8; 4]),
                    ]);
                    for scratch in &program.scratch {
                        let Type::Scalar(ty) = scratch.elem else {
                            panic!("non-scalar scratch")
                        };
                        let n =
                            scratch.len.eval(&extents).unwrap() as usize * ty.size_bytes() as usize;
                        buffers.insert(scratch.name.clone(), vec![0xa5; n.max(4)]);
                    }
                    for stage in 0..program.stages.len() {
                        let compiled = compile_lane_stage(&program, &target, stage).unwrap();
                        let mut inline = Vec::new();
                        for binding in &compiled.stage.bindings {
                            inline.push(match &binding.source {
                                BindingSource::Constants(block) => block
                                    .pack(|value| match value {
                                        ConstantValue::Window(_) => Ok::<_, String>(
                                            [0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat(),
                                        ),
                                        other => panic!("unexpected constant {other:?}"),
                                    })
                                    .unwrap(),
                                BindingSource::FaultRecord => vec![0; 16],
                                _ => Vec::new(),
                            });
                        }
                        let mut args = Vec::new();
                        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
                            let bytes = match &binding.source {
                                BindingSource::Param(param) => {
                                    buffers.get_mut(param.name()).unwrap()
                                }
                                BindingSource::Scratch(name) => buffers.get_mut(name).unwrap(),
                                _ => &mut inline[i],
                            };
                            let element = match &binding.source {
                                BindingSource::Param(param) if param.name() == "x" => width as u32,
                                BindingSource::Scratch(name) => {
                                    let scratch =
                                        program.scratch.iter().find(|s| &s.name == name).unwrap();
                                    let Type::Scalar(ty) = scratch.elem else {
                                        panic!("non-scalar scratch")
                                    };
                                    ty.size_bytes()
                                }
                                _ => 4,
                            };
                            args.push(PackedArgRepr {
                                read: bytes.as_ptr().cast(),
                                scratch: bytes.as_mut_ptr().cast(),
                                len: bytes.len(),
                                element,
                            });
                        }
                        let (workgroup, grid) = compiled.stage.launch.eval(&extents).unwrap();
                        let mut status = [0; 4];
                        // SAFETY: the JIT and every bound buffer outlive the synchronous call.
                        unsafe {
                            (compiled.entry())(
                                0,
                                workgroup[0] * grid[0],
                                args.as_ptr(),
                                args.len(),
                                status.as_mut_ptr(),
                            );
                        }
                        assert_eq!(status[0], 0, "{status:?}");
                    }
                    let want = if tied_identity {
                        0u32
                    } else if op == FoldOp::ArgMax {
                        2047u32
                    } else {
                        1023u32
                    };
                    assert_eq!(oracle.buffer("out").unwrap().bytes(), want.to_le_bytes());
                    assert_eq!(
                        buffers["out"],
                        oracle.buffer("out").unwrap().bytes(),
                        "{elem:?} {op:?} {output:?}"
                    );
                }
            }
        }
    }
}
