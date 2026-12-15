// Exercise the actual CPU lane entry with distinct launch snapshots and writes.
pub fn run_cpu(program: &radix_kir::Program, input: &[f32], output_len: usize) -> Vec<u32> {
    use radix_kir::{ConstantValue, NamedExtents, Target, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    use std::collections::BTreeMap;
    let extents = NamedExtents::new().with("b0", 0, input.len() as u64);
    let mut buffers = BTreeMap::from([
        (
            "b0".to_owned(),
            input
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        ("b1".to_owned(), vec![0; output_len * 4]),
    ]);
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let len = scratch.len.eval(&extents).unwrap() as usize * ty.size_bytes() as usize;
        buffers.insert(scratch.name.clone(), vec![0; len.max(4)]);
    }
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &Target::cranelift(), stage).unwrap();
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        ConstantValue::Extent { buffer, axis } => {
                            Ok((extents.get(buffer, *axis).unwrap() as u32)
                                .to_le_bytes()
                                .to_vec())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .unwrap(),
                BindingSource::FaultRecord => vec![0; 16],
                _ => vec![],
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            let (read, write) = if let Some(name) = name {
                (
                    &snapshots[name][..],
                    &mut buffers.get_mut(name).unwrap()[..],
                )
            } else {
                let bytes = &mut inline[i];
                // Constants are immutable and are not aliased with a writable buffer.
                let ptr = bytes.as_mut_ptr();
                args.push(PackedArgRepr {
                    read: ptr,
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
                continue;
            };
            args.push(PackedArgRepr {
                read: read.as_ptr(),
                scratch: write.as_mut_ptr(),
                len: write.len(),
                element: 4,
            });
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).unwrap();
        let mut status = [0; 4];
        // SAFETY: argument rows and buffers remain alive for this synchronous call.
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
    buffers["b1"]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
