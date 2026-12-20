//! Tests verifying batched CUDA lane emission through `emit --json` and
//! `program_codec::encode_programs`, preserving per-module lazy loading,
//! sequential module indices, byte-identical PTX, wire-limit splitting, named
//! refusal isolation, and fail-closed handling of malformed success responses.

use super::{emit_prepared_gpu_lanes_with_limits, kir_lane_units, prepare_gpu_lane_units};
use crate::device::kir_target::{KirRowUnits, ModuleSink, nominal_device};
use crate::device_kernels_cuda::BatchLimits;
use radix_kir::printer::{Artifact, Printed, PrintedStage};
use radix_kir::{Binding, BindingSource, Determinism, DispatchRecord, Program, Target};
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
use radix_kir_lower::recipes::{Recipe, recipe_of};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const CUDA_LANES_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel lane_a(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v + 1.0
    }
}

@ public
kernel lane_b(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v * 2.0
    }
}

@ public
kernel tail_c(tensor<f32, [512]> x) → f32 {
    return x.sum() + 3.0
}

@ public
kernel lane_d(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v - 1.0
    }
}

main {
    let tensor<f32, [4]> x ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    let tensor<f32, [512]> big ← tf32[512] {}
    lane_a(x, mut out)
    lane_b(x, mut out)
    let f32 _s ← tail_c(big)
    lane_d(x, mut out)
}
"#;

const MOCK_CUDA_SCRIPT: &str = r#"#!/usr/bin/env python3
import hashlib
import json
import pathlib
import sys

here = pathlib.Path(__file__).parent
table_path = here / "replies.json"
log_path = here / "calls.jsonl"

if sys.argv[1:] == ["capabilities"]:
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"cmd": "capabilities"}) + "\n")
    print(json.dumps({
        "protocol_version": 1,
        "target": "cuda",
        "output_extension": "ptx",
        "input_tiers": ["kir"],
        "schema_versions": {"kir": 1},
        "kir_target": "nvptx-sm80",
    }))
    sys.exit(0)

doc = sys.stdin.buffer.read()
key = hashlib.sha256(doc).hexdigest()[:16]
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"cmd": "emit", "key": key, "args": args}) + "\n")

table = json.loads(table_path.read_text(encoding="utf-8"))
entry = table.get(key)
if entry is None:
    sys.stderr.write(f"missing mock CUDA reply for {key}\n")
    sys.exit(2)
if entry.get("stderr"):
    sys.stderr.write(entry["stderr"])
if entry.get("stdout"):
    sys.stdout.write(entry["stdout"])
sys.exit(entry.get("code", 0))
"#;

fn doc_key(doc: &str) -> String {
    let digest = handroll::sha256::sha256(doc.as_bytes());
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn sanitize_symbol(name: &str) -> String {
    let ident: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("kir_{ident}")
}

fn synthetic_cuda_reply(program: &Program, target: &Target) -> serde_json::Value {
    let mut stages = Vec::with_capacity(program.stages.len());
    let mut ptx_parts = vec![String::from(
        "// Generated from KIR by mock CUDA emitter.\n.version 7.8\n.target sm_80\n.address_size 64\n",
    )];
    let mut entries = Vec::with_capacity(program.stages.len());
    for stage in &program.stages {
        let entry = sanitize_symbol(stage.name());
        entries.push(entry.clone());
        let mut bindings = Vec::new();
        let mut params_ptx = Vec::new();
        for param in stage.params() {
            let Some(bound) = radix_kir::param::BoundParam::of(param) else {
                continue;
            };
            let slot = bindings.len();
            let slot_u32 = u32::try_from(slot).expect("slot fits u32");
            let width = match &bound {
                radix_kir::param::BoundParam::Scalar { record, .. } => record.size,
                radix_kir::param::BoundParam::Buffer { .. } => 8,
            };
            let ptx_ty = match width {
                1 => ".u8",
                2 => ".u16",
                4 => ".u32",
                _ => ".u64",
            };
            bindings.push(Binding {
                slot: slot_u32,
                source: BindingSource::Param(bound),
            });
            params_ptx.push(format!("    .param {ptx_ty} {entry}_p{slot}"));
        }
        ptx_parts.push(format!(
            "\n.visible .entry {entry}(\n{}\n)\n{{\n    // program {}\n    ret;\n}}\n",
            params_ptx.join(",\n"),
            program.name
        ));
        stages.push(PrintedStage {
            entry,
            launch: stage.launch.clone(),
            bindings,
        });
    }
    let ptx = ptx_parts.join("");
    let printed = Printed {
        artifact: Artifact::Text(ptx.clone()),
        stages,
        extent_map: program.extent_map.clone(),
        scratch: program.scratch.clone(),
    };
    let dispatch = DispatchRecord::new(program, &printed).expect("synthetic dispatch record");
    serde_json::json!({
        "name": program.name,
        "target_id": target.id.0,
        "ptx": ptx,
        "dispatch": dispatch,
        "entries": entries,
    })
}

fn encode_doc(programs: &[&Program], target: &Target) -> String {
    if programs.len() == 1 {
        format!(
            "+++ sexp kir\n{}\n",
            radix_kir::program_codec::encode_program(programs[0], target).expect("encode program")
        )
    } else {
        let items: Vec<(Program, Target)> = programs
            .iter()
            .map(|p| ((*p).clone(), target.clone()))
            .collect();
        format!(
            "+++ sexp kir\n{}\n",
            radix_kir::program_codec::encode_programs(&items).expect("encode programs")
        )
    }
}

fn write_mock_emitter(
    dir: &Path,
    replies: &serde_json::Map<String, serde_json::Value>,
) -> (PathBuf, PathBuf) {
    let table_path = dir.join("replies.json");
    std::fs::write(&table_path, serde_json::to_string(replies).expect("json")).expect("write");
    let script_path = dir.join("faber-emit-cuda");
    std::fs::write(&script_path, MOCK_CUDA_SCRIPT).expect("write script");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&script_path)
            .expect("metadata")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).expect("chmod");
    }
    (script_path, dir.join("calls.jsonl"))
}

fn read_calls(log_path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(log_path)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("call log json"))
        .collect()
}

fn unit_source_name(
    unit: &radix_kir_lower::KernelUnit,
    functions: &[radix_mir::MirFunction],
    interner: &radix::module::lexer::Interner,
) -> String {
    functions
        .iter()
        .find(|function| function.id == unit.function)
        .and_then(|function| function.name)
        .map(|symbol| interner.resolve(symbol).to_owned())
        .unwrap_or_else(|| unit.entry.clone())
}

#[cfg(unix)]
#[test]
fn cuda_lane_batching_reduces_emit_processes_and_preserves_parity_and_isolation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, CUDA_LANES_SOURCE).expect("write fixture");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = crate::device::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let functions = &lowered.validated.program().functions;
        let validation = lowered.validated.validation();
        let emissions_map: BTreeMap<_, _> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        let lane_units: Vec<_> = program
            .kernels
            .iter()
            .filter(|unit| matches!(recipe_of(unit), Ok(Recipe::Lane)))
            .cloned()
            .collect();
        assert_eq!(
            lane_units.len(),
            4,
            "expected lane_a, lane_b, tail_c, lane_d"
        );

        let target = Target::nvptx_sm80();
        let device = nominal_device(&target).expect("CUDA nominal device");

        // Dummy emitter while preparing so prepare_gpu_lane_units sees printer_built == true.
        let prep_dir = tempfile::tempdir().expect("prep dir");
        let (prep_script, prep_log) = write_mock_emitter(prep_dir.path(), &serde_json::Map::new());
        let _prep_guard = crate::device_kernels_cuda::replay::enter_path(prep_script);
        let (prepared, _) = prepare_gpu_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare CUDA lanes");
        assert_eq!(prepared.len(), 4);
        assert_eq!(read_calls(&prep_log).len(), 0);

        let all_progs: Vec<&Program> = prepared.iter().map(|lane| &lane.program).collect();
        let all_replies: Vec<serde_json::Value> = all_progs
            .iter()
            .map(|p| synthetic_cuda_reply(p, &target))
            .collect();

        // Populate every single-program and full-batch reply.
        let mut table = serde_json::Map::new();
        for (prog, reply) in all_progs.iter().zip(&all_replies) {
            table.insert(
                doc_key(&encode_doc(&[*prog], &target)),
                serde_json::json!({
                    "code": 0,
                    "stdout": serde_json::to_string(&vec![reply.clone()]).expect("json"),
                }),
            );
        }
        table.insert(
            doc_key(&encode_doc(&all_progs, &target)),
            serde_json::json!({
                "code": 0,
                "stdout": serde_json::to_string(&all_replies).expect("json"),
            }),
        );

        let ok_dir = tempfile::tempdir().expect("ok dir");
        let (ok_script, ok_log) = write_mock_emitter(ok_dir.path(), &table);
        let _ok_guard = crate::device_kernels_cuda::replay::enter_path(ok_script);

        // 1. Batched session: N=4 lanes -> 1 capability + 1 emit --json call!
        let mut batched_sink = ModuleSink::default();
        let batched_out = kir_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
            None,
            &mut batched_sink,
        )
        .expect("batched kir_lane_units");
        let (batched_modules, batched_isolated, batched_metrics) =
            batched_sink.finish_with_metrics().expect("finish batched");
        assert!(batched_isolated.is_empty());
        assert_eq!(batched_metrics.capability_processes, 1);
        assert_eq!(batched_metrics.emit_processes, 1);
        assert_eq!(batched_metrics.emit_batch_sizes.get(&4), Some(&1));
        assert_eq!(batched_out.prepared_class_programs(), 4);
        assert_eq!(batched_modules.len(), 4);
        assert!(batched_out.refused.is_empty());
        assert!(batched_out.not_yet.is_empty());
        let calls = read_calls(&ok_log);
        assert_eq!(calls.len(), 2, "1 capabilities + 1 emit --json");
        assert_eq!(calls[0]["cmd"], "capabilities");
        assert_eq!(calls[1]["cmd"], "emit");
        assert_eq!(calls[1]["args"], serde_json::json!(["emit", "--json"]));

        // 2. Single-unit baseline: N=4 lanes -> 1 capability + 4 emits.
        let mut base_sink = ModuleSink::default();
        let mut base_out = KirRowUnits::default();
        for unit in &lane_units {
            let one = kir_lane_units(
                std::slice::from_ref(unit),
                &emissions_map,
                functions,
                validation,
                &lowered.device_function_metadata,
                Determinism::Bounded,
                device,
                false,
                None,
                &mut base_sink,
            )
            .expect("single kir_lane_units");
            base_out.absorb(one);
        }
        let (base_modules, _, base_metrics) =
            base_sink.finish_with_metrics().expect("finish baseline");
        assert_eq!(base_metrics.capability_processes, 1);
        assert_eq!(base_metrics.emit_processes, 4);
        assert_eq!(base_metrics.emit_batch_sizes.get(&1), Some(&4));
        assert_eq!(
            batched_out.prepared_class_programs(),
            base_out.prepared_class_programs()
        );
        assert_eq!(batched_out.reduction_tails, base_out.reduction_tails);
        assert_eq!(batched_modules.len(), base_modules.len());
        for (a, b) in batched_modules.iter().zip(&base_modules) {
            assert_eq!(a.entries(), b.entries());
            assert_eq!(a.source(), b.source());
        }
        assert_eq!(batched_out.units.len(), base_out.units.len());
        for (entry_key, batched_printed) in &batched_out.units {
            let base_printed = base_out.units.get(entry_key).expect("baseline entry");
            assert_eq!(batched_printed.function, base_printed.function);
            assert_eq!(batched_printed.classes, base_printed.classes);
        }

        // 3. Dry mode keeps module index 0 and pushes no modules.
        let mut dry_sink = ModuleSink::dry();
        let dry_out = kir_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
            None,
            &mut dry_sink,
        )
        .expect("dry kir_lane_units");
        let (dry_modules, _, dry_metrics) = dry_sink.finish_with_metrics().expect("finish dry");
        assert!(dry_modules.is_empty());
        assert_eq!(dry_metrics.capability_processes, 1);
        assert_eq!(dry_metrics.emit_processes, 1);
        assert_eq!(dry_out.units.len(), 4);
        for printed in dry_out.units.values() {
            for (_, idx) in &printed.classes {
                assert_eq!(*idx, 0);
            }
        }

        // 4. Multiple batches when request exceeds BatchLimits: 4 lanes split into 2+2 or smaller.
        let mut split_table = table.clone();
        for chunk in [&all_progs[..2], &all_progs[2..]] {
            let chunk_replies: Vec<serde_json::Value> = chunk
                .iter()
                .map(|p| synthetic_cuda_reply(p, &target))
                .collect();
            split_table.insert(
                doc_key(&encode_doc(chunk, &target)),
                serde_json::json!({
                    "code": 0,
                    "stdout": serde_json::to_string(&chunk_replies).expect("json"),
                }),
            );
        }
        let split_dir = tempfile::tempdir().expect("split dir");
        let (split_script, _) = write_mock_emitter(split_dir.path(), &split_table);
        let _split_guard = crate::device_kernels_cuda::replay::enter_path(split_script);
        let full_doc = encode_doc(&all_progs, &target);
        let half_limit = BatchLimits {
            max_bytes: full_doc.len() - 1,
            max_nodes: usize::MAX,
            max_children: usize::MAX,
        };
        let (split_prepared, mut split_out) = prepare_gpu_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare split");
        let mut split_sink = ModuleSink::default();
        emit_prepared_gpu_lanes_with_limits(
            split_prepared,
            functions,
            validation,
            None,
            half_limit,
            &mut split_sink,
            &mut split_out,
        )
        .expect("emit split");
        let (split_modules, _, split_metrics) =
            split_sink.finish_with_metrics().expect("finish split");
        assert_eq!(split_metrics.capability_processes, 1);
        assert!(split_metrics.emit_processes > 1);
        assert_eq!(
            split_metrics.emit_batch_sizes.values().sum::<u64>(),
            split_metrics.emit_processes
        );
        assert_eq!(split_modules.len(), 4);
        for (a, b) in split_modules.iter().zip(&base_modules) {
            assert_eq!(a.entries(), b.entries());
            assert_eq!(a.source(), b.source());
        }

        // 5. Attributed refusal in the middle (tail_c): zero publication for tail_c
        //    (including reduction_tails), remaining 3 siblings re-batched in 1 call.
        let tail_idx = prepared
            .iter()
            .position(|lane| {
                unit_source_name(lane.refusal.unit, functions, &lowered.interner) == "tail_c"
            })
            .expect("tail_c position");
        let tail_entry = prepared[tail_idx].entry.to_owned();
        let tail_prog_name = prepared[tail_idx].program.name.clone();
        let remaining_progs: Vec<&Program> = prepared
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != tail_idx)
            .map(|(_, lane)| &lane.program)
            .collect();
        let remaining_replies: Vec<serde_json::Value> = remaining_progs
            .iter()
            .map(|p| synthetic_cuda_reply(p, &target))
            .collect();
        let refusal_json = serde_json::json!({
            "kind": "target_refusal",
            "category": "not_yet",
            "issue": "ptx_not_implemented",
            "shape": "mock_tail",
            "message": format!("program `{tail_prog_name}`: mock refusal in middle"),
        })
        .to_string();
        let mut attr_table = serde_json::Map::new();
        attr_table.insert(
            doc_key(&encode_doc(&all_progs, &target)),
            serde_json::json!({
                "code": 1,
                "stdout": "",
                "stderr": format!("{refusal_json}\n"),
            }),
        );
        attr_table.insert(
            doc_key(&encode_doc(&remaining_progs, &target)),
            serde_json::json!({
                "code": 0,
                "stdout": serde_json::to_string(&remaining_replies).expect("json"),
            }),
        );
        let attr_dir = tempfile::tempdir().expect("attr dir");
        let (attr_script, _) = write_mock_emitter(attr_dir.path(), &attr_table);
        let _attr_guard = crate::device_kernels_cuda::replay::enter_path(attr_script);
        let mut attr_sink = ModuleSink::default();
        let attr_out = kir_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
            None,
            &mut attr_sink,
        )
        .expect("attributed refusal kir_lane_units");
        let (attr_modules, _, attr_metrics) = attr_sink.finish_with_metrics().expect("finish attr");
        assert_eq!(attr_metrics.capability_processes, 1);
        assert_eq!(
            attr_metrics.emit_processes, 2,
            "batch refusal + remaining 3-batch"
        );
        assert_eq!(attr_modules.len(), 3);
        assert_eq!(attr_out.units.len(), 3);
        assert!(!attr_out.units.contains_key(&tail_entry));
        assert!(!attr_out.reduction_tails.contains_key(&tail_entry));
        assert_eq!(attr_out.not_yet.len(), 1);
        assert_eq!(attr_out.not_yet[0].0, tail_entry);

        // 6. Unattributed refusal in the middle: bounded bisection isolates tail_c by name.
        let unattr_refusal = serde_json::json!({
            "kind": "target_refusal",
            "category": "not_yet",
            "issue": "ptx_not_implemented",
            "shape": "mock_unattr",
            "message": "unattributed refusal",
        })
        .to_string();
        let mut unattr_table = serde_json::Map::new();
        for (i, prog) in all_progs.iter().enumerate() {
            let entry_val = if i == tail_idx {
                serde_json::json!({
                    "code": 1,
                    "stdout": "",
                    "stderr": format!("{unattr_refusal}\n"),
                })
            } else {
                serde_json::json!({
                    "code": 0,
                    "stdout": serde_json::to_string(&vec![all_replies[i].clone()]).expect("json"),
                })
            };
            unattr_table.insert(doc_key(&encode_doc(&[*prog], &target)), entry_val);
        }
        // Any multi-program slice containing tail_c fails unattributed; others succeed.
        for slice in [all_progs.as_slice(), &all_progs[..2], &all_progs[2..]] {
            let contains_tail = slice.iter().any(|p| p.name == tail_prog_name);
            let value = if contains_tail {
                serde_json::json!({
                    "code": 1,
                    "stdout": "",
                    "stderr": format!("{unattr_refusal}\n"),
                })
            } else {
                let replies: Vec<serde_json::Value> = slice
                    .iter()
                    .map(|p| synthetic_cuda_reply(p, &target))
                    .collect();
                serde_json::json!({
                    "code": 0,
                    "stdout": serde_json::to_string(&replies).expect("json"),
                })
            };
            unattr_table.insert(doc_key(&encode_doc(slice, &target)), value);
        }
        let unattr_dir = tempfile::tempdir().expect("unattr dir");
        let (unattr_script, _) = write_mock_emitter(unattr_dir.path(), &unattr_table);
        let _unattr_guard = crate::device_kernels_cuda::replay::enter_path(unattr_script);
        let mut unattr_sink = ModuleSink::default();
        let unattr_out = kir_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
            None,
            &mut unattr_sink,
        )
        .expect("unattributed refusal kir_lane_units");
        let (unattr_modules, _, unattr_metrics) =
            unattr_sink.finish_with_metrics().expect("finish unattr");
        assert_eq!(unattr_metrics.capability_processes, 1);
        assert_eq!(unattr_modules.len(), 3);
        assert_eq!(unattr_out.units.len(), 3);
        assert!(!unattr_out.units.contains_key(&tail_entry));
        assert!(!unattr_out.reduction_tails.contains_key(&tail_entry));
        assert_eq!(unattr_out.not_yet.len(), 1);
        assert_eq!(unattr_out.not_yet[0].0, tail_entry);

        // 7. Malformed success response fails closed for the entire batch with NO retry
        //    and ZERO partial publication.
        let mut reordered_replies = all_replies.clone();
        reordered_replies.swap(0, 1);
        let mut bad_table = serde_json::Map::new();
        bad_table.insert(
            doc_key(&encode_doc(&all_progs, &target)),
            serde_json::json!({
                "code": 0,
                "stdout": serde_json::to_string(&reordered_replies).expect("json"),
            }),
        );
        let bad_dir = tempfile::tempdir().expect("bad dir");
        let (bad_script, _) = write_mock_emitter(bad_dir.path(), &bad_table);
        let _bad_guard = crate::device_kernels_cuda::replay::enter_path(bad_script);
        let mut bad_sink = ModuleSink::default();
        let bad_out = kir_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
            None,
            &mut bad_sink,
        )
        .expect("malformed response fails closed");
        let (bad_modules, _, bad_metrics) = bad_sink.finish_with_metrics().expect("finish bad");
        assert_eq!(
            bad_metrics.emit_processes, 1,
            "no per-program retry on malformed success"
        );
        assert!(bad_modules.is_empty(), "zero partial module publication");
        assert!(bad_out.units.is_empty(), "zero partial unit publication");
        assert!(
            bad_out.reduction_tails.is_empty(),
            "zero partial reduction_tails"
        );
        assert_eq!(bad_out.not_yet.len(), 4);
        for lane in &prepared {
            assert_eq!(
                bad_out.refusal_classes.get(&lane.function),
                Some(&radix_kir_lower::RefusalClass::Internal)
            );
        }
    })
    .expect("fixture lowers");
}
