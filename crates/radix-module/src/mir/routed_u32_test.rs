use super::*;

#[test]
fn routed_u32_corpus_executes_on_cranelift() {
    use radix_kir::param::{Access, BoundParam};
    use radix_kir::printer::BindingSource;
    use radix_kir_clif::abi::{PackedArgRepr, STATUS_KIND, STATUS_OK};
    use radix_kir_oracle::{Buffer, Memory};

    let case = include_str!(
        "../../../../corpus/behavior/device-programs/unmasked-runtime-sized-routed-u32-matrix-product/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    // The isolated analysis session has no console provider; retain the authored kernels and calls.
    let source = source
        .lines()
        .filter(|line| !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "routed.fab", &source, AnalyzeRequest::default()).unwrap();
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).unwrap();
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap();
    let mut buffers = [vec![0_u32; 8], vec![0; 4], vec![0; 2], vec![0; 2]];
    for (name, mapping, lanes) in [
        ("fill_weights", vec![0], 8),
        ("fill_inputs", vec![1], 4),
        ("fill_routes", vec![2], 2),
        ("routed_matmul", vec![0, 1, 2, 3], 2),
    ] {
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name))
            .unwrap();
        let (i, unit) = device
            .kernels
            .iter()
            .enumerate()
            .find(|(_, k)| k.function == function.id)
            .unwrap();
        let emission = &emissions[i];
        let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, .. } =
            &unit.plan
        else {
            panic!("{name}")
        };
        let kernel = radix_kir_lower::lane::LaneKernel {
            name: &unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context: lowered.validated.validation(),
            domain: Some(*source_resource),
            rank: *rank,
            nested_workgroup: *nested_workgroup,
            functions: &lowered.validated.program().functions,
            recoverable: &[],
            checked_slots: &[],
        };
        let target = radix_kir::Target::cranelift();
        let kir = radix_kir_lower::lane::lower_lane_kernel(
            &kernel,
            &target,
            lowered.device_function_metadata[&unit.function].tier,
            radix_kir::Determinism::Bounded,
        )
        .unwrap();
        // Check that admission is not vacuous: the actual lowering must still
        // contain the signed sites the range analysis is expected to prove.
        if name == "fill_weights" || name == "routed_matmul" {
            let sites: Vec<_> = kir
                .stages
                .iter()
                .flat_map(|stage| {
                    stage
                        .kernel()
                        .unwrap()
                        .signed_word_sites(&kir.scratch)
                        .into_values()
                })
                .collect();
            assert!(sites.contains(&"i64 add"), "{name}: {sites:?}");
            if name == "routed_matmul" {
                assert!(sites.contains(&"i64 mul"), "{name}: {sites:?}");
            }
        }
        let report = radix_kir::capability::report(&kir, &target);
        assert!(
            !report
                .needs
                .iter()
                .any(|need| need.feature == radix_kir::Feature::WideIntegerCarrier),
            "{name}: unexpected wide signed carrier: {}",
            report.render()
        );
        let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &target, 0).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut memory = Memory::new();
        for (slot, &index) in mapping.iter().enumerate() {
            let key = format!("b{slot}");
            memory = memory.with_buffer(&key, Buffer::from_u32(&buffers[index]));
            let rank = match index {
                0 => 3,
                1 => 2,
                _ => 1,
            };
            for axis in 0..rank {
                memory = memory.with_extent(&key, axis, 2);
            }
        }
        let mut expected = memory.clone();
        let execution = radix_kir_oracle::run(&kir, &mut expected).unwrap();
        assert_eq!(execution.fault, None, "{name}");
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        let mut slots = Vec::new();
        for binding in &stage.stage.bindings {
            let (bytes, writable, slot) = match &binding.source {
                BindingSource::Param(BoundParam::Buffer { name, access, .. }) => (
                    memory.buffers[name].bytes().to_vec(),
                    *access != Access::Read,
                    Some(name.clone()),
                ),
                BindingSource::Constants(block) => {
                    let mut bytes = vec![0; block.size as usize];
                    for entry in &block.entries {
                        let radix_kir::ConstantValue::Extent { buffer, axis } = &entry.value else {
                            panic!("unexpected constant")
                        };
                        let value = u32::try_from(memory.extents[&(buffer.clone(), *axis)])
                            .unwrap()
                            .to_le_bytes();
                        bytes[entry.offset as usize..entry.offset as usize + 4].copy_from_slice(&value);
                    }
                    (bytes, false, None)
                }
                BindingSource::FaultRecord => (vec![0; 16], false, None),
                other => panic!("unexpected binding {other:?}"),
            };
            writes.push(writable.then(|| bytes.clone()));
            reads.push(bytes);
            slots.push(slot);
        }
        let rows: Vec<_> = reads
            .iter()
            .zip(writes.iter_mut())
            .map(|(read, write)| PackedArgRepr {
                read: read.as_ptr(),
                scratch: write.as_mut().map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
                len: read.len(),
                element: u32::from(write.is_some()),
            })
            .collect();
        let mut status = [u32::MAX; 4];
        // SAFETY: the bindings own live read and disjoint writable buffers for the call.
        unsafe { (stage.entry())(0, lanes, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
        assert_eq!(status[STATUS_KIND], STATUS_OK, "{name}: {status:?}");
        for (slot, write) in slots.iter().zip(&writes) {
            if let (Some(slot), Some(bytes)) = (slot, write) {
                assert_eq!(bytes, expected.buffers[slot].bytes(), "{name}: {slot}");
                let index: usize = slot[1..].parse().unwrap();
                buffers[mapping[index]] = bytes
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
            }
        }
    }
    assert_eq!(buffers[3], [17, 25]);
}
