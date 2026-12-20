//! Tests verifying GPU lane KIR preparation is decoupled from emission while
//! preserving per-unit refusals, metadata commit ordering, and emit counts.

use super::{
    GpuLaneRefusalContext, PreparedGpuLane, emit_prepared_gpu_lanes, kir_lane_units,
    prepare_gpu_lane_units,
};
use crate::device::kir_target::{KirRowUnits, ModuleSink, nominal_device};
use crate::device::kir_units::{KirProgram, KirSelection, kir_session_units};
use radix_kir::printer::{Artifact, Printed, PrintedStage};
use radix_kir::{Determinism, DispatchRecord, Program, Target};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
use radix_kir_lower::recipes::{Recipe, recipe_of};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const MIXED_SESSION: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel ok_lane(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v + 1.0
    }
}

@ public
kernel shift_refused(tensor<i32, [4]> x, mut tensor<i32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v ⇐ 1
    }
}

@ public
kernel nested_throw(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void ⇥ string {
    for from src at [i] thread lane let v {
        out[[i]] ← reduce via sum from src at [k] thread lane let s { return s }
        if i ≡ 1 { throw "fault" }
    }
}

@ public
kernel tail_sum(tensor<f32, [512]> x) → f32 {
    return x.sum() * 2.0
}

@ public
kernel soft(tensor<f32, [2, 4]> s, mut tensor<f32, [2, 4]> p) → void {
    p ⇇ s.softmax()
}

main {
    let tensor<f32, [4]> xf ← tf32[4] {}
    mut tensor<f32, [4]> outf ← tf32[4] {}
    let tensor<i32, [4]> xi ← ti32[4] {}
    mut tensor<i32, [4]> outi ← ti32[4] {}
    let tensor<f32, [512]> big ← tf32[512] {}
    let tensor<f32, [2, 4]> s ← tf32[2, 4] {}
    mut tensor<f32, [2, 4]> p ← tf32[2, 4] {}
    ok_lane(xf, mut outf)
    shift_refused(xi, mut outi)
    let bool run_unsupported ← false
    if run_unsupported {
        do all { nested_throw(xf, mut outf) } catch err { }
    }
    let f32 _total ← tail_sum(big)
    soft(s, mut p)
}
"#;

const MOCK_METAL_SCRIPT: &str = r#"#!/usr/bin/env python3
import hashlib
import json
import pathlib
import sys

here = pathlib.Path(__file__).parent
table_path = here / "replies.json"
log_path = here / "calls.jsonl"

if sys.argv[1:] == ["capabilities"]:
    print(json.dumps({
        "protocol_version": 1,
        "target": "metal",
        "output_extension": "metal",
        "input_tiers": ["kir"],
        "schema_versions": {"kir": 1},
        "kir_target": "metal",
    }))
    sys.exit(0)

document = sys.stdin.buffer.read().decode("utf-8")
args = sys.argv[1:]
as_module = "--module" in args
key = hashlib.sha256(document.encode("utf-8")).hexdigest()[:16]
table = json.loads(table_path.read_text(encoding="utf-8"))

with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"key": key, "module": as_module, "args": args}) + "\n")

mode_table = table["module"] if as_module else table["program"]
if key not in mode_table:
    sys.stderr.write(f"missing mock Metal reply for {'module' if as_module else 'program'} {key}\n")
    sys.exit(2)

entry = mode_table[key]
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
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("kir_{ident}")
}

fn synthetic_metal_reply(program: &Program) -> (String, DispatchRecord, Vec<String>) {
    let stages: Vec<PrintedStage> = program
        .stages
        .iter()
        .map(|stage| PrintedStage {
            entry: sanitize_symbol(stage.name()),
            launch: stage.launch.clone(),
            bindings: Vec::new(),
        })
        .collect();
    let entries: Vec<String> = stages.iter().map(|s| s.entry.clone()).collect();
    let msl = entries
        .iter()
        .map(|entry| format!("kernel void {entry}() {{}}\n"))
        .collect::<Vec<_>>()
        .join("\n");
    let printed = Printed {
        artifact: Artifact::Text(msl.clone()),
        stages,
        extent_map: program.extent_map.clone(),
        scratch: program.scratch.clone(),
    };
    let dispatch = DispatchRecord::new(program, &printed).expect("synthetic dispatch record");
    (msl, dispatch, entries)
}

fn write_mock_metal_emitter(
    dir: &Path,
    accepted: &[&Program],
    refused: &[(&Program, &str)],
    module_batches: &[Vec<&Program>],
    target: &Target,
) -> (PathBuf, PathBuf) {
    let mut program_replies = serde_json::Map::new();
    for program in accepted {
        let doc = format!(
            "+++ sexp kir\n{}\n",
            radix_kir::program_codec::encode_program(program, target).expect("encode program")
        );
        let (msl, dispatch, _) = synthetic_metal_reply(program);
        let stdout = serde_json::to_string(&serde_json::json!([{
            "msl": msl,
            "dispatch": dispatch,
        }]))
        .expect("serialize program response");
        program_replies.insert(
            doc_key(&doc),
            serde_json::json!({ "code": 0, "stdout": stdout, "stderr": "" }),
        );
    }
    for (program, shape) in refused {
        let doc = format!(
            "+++ sexp kir\n{}\n",
            radix_kir::program_codec::encode_program(program, target).expect("encode program")
        );
        let refusal = serde_json::json!({
            "kind": "refusal",
            "category": "not_yet",
            "issue": "metal_shift_not_yet",
            "shape": shape,
            "message": format!("{shape} is not supported yet"),
        });
        program_replies.insert(
            doc_key(&doc),
            serde_json::json!({
                "code": 1,
                "stdout": "",
                "stderr": format!("{refusal}\n"),
            }),
        );
    }
    let mut module_replies = serde_json::Map::new();
    for batch in module_batches {
        if batch.len() < 2 {
            continue;
        }
        let items: Vec<(Program, Target)> = batch
            .iter()
            .map(|p| ((*p).clone(), target.clone()))
            .collect();
        let doc = format!(
            "+++ sexp kir\n{}\n",
            radix_kir::program_codec::encode_programs(&items).expect("encode module batch")
        );
        let mut combined_msl = String::from("#include <metal_stdlib>\n");
        let mut all_entries = Vec::new();
        let mut programs_json = Vec::new();
        for program in batch {
            let (msl, dispatch, entries) = synthetic_metal_reply(program);
            combined_msl.push_str(&msl);
            all_entries.extend(entries.iter().cloned());
            programs_json.push(serde_json::json!({
                "isolated_msl": msl,
                "dispatch": dispatch,
                "entries": entries,
            }));
        }
        let stdout = serde_json::to_string(&serde_json::json!({
            "msl": combined_msl,
            "entries": all_entries,
            "programs": programs_json,
        }))
        .expect("serialize module response");
        module_replies.insert(
            doc_key(&doc),
            serde_json::json!({ "code": 0, "stdout": stdout, "stderr": "" }),
        );
    }
    let table_path = dir.join("replies.json");
    std::fs::write(
        &table_path,
        serde_json::to_string(&serde_json::json!({
            "program": program_replies,
            "module": module_replies,
        }))
        .expect("write replies"),
    )
    .expect("write replies.json");
    let script_path = dir.join("faber-emit-metal");
    std::fs::write(&script_path, MOCK_METAL_SCRIPT).expect("write mock emitter");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&script_path)
            .expect("script metadata")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).expect("chmod mock emitter");
    }
    (script_path, dir.join("calls.jsonl"))
}

fn read_call_count(log_path: &Path) -> usize {
    std::fs::read_to_string(log_path)
        .map(|text| text.lines().count())
        .unwrap_or(0)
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

fn entry_by_name<'a>(
    units: &'a [radix_kir_lower::KernelUnit],
    functions: &[radix_mir::MirFunction],
    interner: &radix::module::lexer::Interner,
    name: &str,
) -> &'a radix_kir_lower::KernelUnit {
    units
        .iter()
        .find(|unit| unit_source_name(unit, functions, interner) == name)
        .unwrap_or_else(|| panic!("expected kernel unit `{name}`"))
}

fn unit_summary(
    out: &KirRowUnits,
) -> BTreeMap<String, (radix_mir::MirFunctionId, Vec<(Vec<String>, usize)>)> {
    out.units
        .iter()
        .map(|(entry, printed)| {
            let classes = printed
                .classes
                .iter()
                .map(|(record, module_index)| {
                    (
                        record
                            .stages
                            .iter()
                            .map(|stage| stage.entry.clone())
                            .collect(),
                        *module_index,
                    )
                })
                .collect();
            (entry.clone(), (printed.function, classes))
        })
        .collect()
}

fn lower_soft_programs(
    soft_unit: &radix_kir_lower::KernelUnit,
    emissions: &BTreeMap<String, radix_kir_lower::KernelEmission>,
    functions: &[radix_mir::MirFunction],
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    target: &Target,
) -> Vec<Program> {
    let emission = emissions.get(&soft_unit.entry).expect("soft emission");
    let prelaunch = metadata
        .get(&soft_unit.function)
        .and_then(|row| row.prelaunch)
        .and_then(|id| functions.iter().find(|f| f.id == id));
    let operands =
        radix_kir_lower::recipes::row_operands_with_prelaunch(emission, &soft_unit.plan, prelaunch)
            .expect("soft operands");
    let elems = crate::device::kir_target::resource_elems(soft_unit, types);
    let tier = metadata
        .get(&soft_unit.function)
        .map_or(radix_kir::KernelTier::Default, |row| row.tier);
    radix_kir_lower::recipes::lower_row_kernel(
        &soft_unit.entry,
        &soft_unit.plan,
        &operands,
        &elems,
        target,
        tier,
        Determinism::Bounded,
    )
    .expect("soft lowers")
}

#[test]
fn gpu_lane_preparation_collects_accepted_lanes_before_emission() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mock_dir = tempfile::tempdir().expect("mock emitter dir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, MIXED_SESSION).expect("write fixture");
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
        let ok_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "ok_lane");
        let shift_unit = entry_by_name(
            &program.kernels,
            functions,
            &lowered.interner,
            "shift_refused",
        );
        let nested_unit = entry_by_name(
            &program.kernels,
            functions,
            &lowered.interner,
            "nested_throw",
        );
        let tail_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "tail_sum");
        let soft_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "soft");

        assert!(matches!(recipe_of(soft_unit), Ok(Recipe::RowStats)));
        assert!(matches!(
            tail_unit.plan,
            CollectionKernelPlan::TreeReduction(_)
        ));

        let target = Target::metal();
        let device = nominal_device(&target).expect("Metal nominal device");

        // Install a dummy script first so printer_built(&target) returns true
        // while proving prepare_gpu_lane_units makes zero emitter calls.
        let (probe_script, probe_log) =
            write_mock_metal_emitter(mock_dir.path(), &[], &[], &[], &target);
        let _guard = crate::device_kernels_metal::replay::enter_path(probe_script);

        // Phase 1 alone: prepare without touching any ModuleSink or emitter.
        let (prepared, prep_out) = prepare_gpu_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare GPU lanes");

        assert_eq!(
            read_call_count(&probe_log),
            0,
            "prepare_gpu_lane_units must not invoke the emitter"
        );
        let expected_prepared_order: Vec<&str> = lane_units
            .iter()
            .filter(|unit| unit.entry != nested_unit.entry)
            .map(|unit| unit.entry.as_str())
            .collect();
        let actual_prepared_order: Vec<&str> = prepared.iter().map(|lane| lane.entry).collect();
        assert_eq!(actual_prepared_order, expected_prepared_order);
        assert_eq!(prepared.len(), 3, "ok_lane, shift_refused, and tail_sum");
        assert!(prep_out.units.is_empty(), "no units committed before emit");
        assert!(
            prep_out.reduction_tails.is_empty(),
            "no reduction tails committed before emit"
        );
        // Lowering-phase refusal for nested_throw (on untaken runtime branch)
        // is already recorded before emission begins.
        assert_eq!(prep_out.refused.len(), 1);
        assert_eq!(prep_out.refused[0].0, nested_unit.function);
        assert!(
            prep_out.refused[0]
                .1
                .contains(radix_kir_lower::lane::RECOVERABLE_COOPERATIVE_RECIPE)
        );
        for lane in &prepared {
            let matching_unit = lane_units
                .iter()
                .find(|unit| unit.entry == lane.entry)
                .expect("prepared lane matches input unit");
            assert_eq!(lane.function, matching_unit.function);
            assert_eq!(lane.target.id, target.id);
            assert_eq!(lane.refusal.unit.entry, matching_unit.entry);
            assert!(!lane.refusal.spanned);
            if lane.entry == tail_unit.entry {
                assert!(
                    lane.reduction_tail_partials.is_some_and(|n| n > 0),
                    "tail_sum keeps reduction_tail_partials: {:?}",
                    lane.reduction_tail_partials
                );
            } else {
                assert_eq!(lane.reduction_tail_partials, None);
            }
        }

        let ok_prog = &prepared
            .iter()
            .find(|lane| lane.entry == ok_unit.entry)
            .expect("ok_lane prepared")
            .program;
        let shift_prog = &prepared
            .iter()
            .find(|lane| lane.entry == shift_unit.entry)
            .expect("shift_refused prepared")
            .program;
        let tail_prog = &prepared
            .iter()
            .find(|lane| lane.entry == tail_unit.entry)
            .expect("tail_sum prepared")
            .program;
        let soft_progs = lower_soft_programs(
            soft_unit,
            &emissions_map,
            functions,
            validation.types.as_table(),
            &lowered.device_function_metadata,
            &target,
        );
        let accepted_lane_batch: Vec<&Program> = prepared
            .iter()
            .filter(|lane| lane.entry != shift_unit.entry)
            .map(|lane| &lane.program)
            .collect();
        let mut session_batch: Vec<&Program> = soft_progs.iter().collect();
        session_batch.extend(accepted_lane_batch.iter().copied());
        let mut accepted_single: Vec<&Program> = vec![ok_prog, tail_prog];
        accepted_single.extend(soft_progs.iter());

        let (script, call_log) = write_mock_metal_emitter(
            mock_dir.path(),
            &accepted_single,
            &[(shift_prog, "exact left shift")],
            &[accepted_lane_batch, session_batch],
            &target,
        );
        let _guard = crate::device_kernels_metal::replay::enter_path(script);

        // Full kir_lane_units route vs per-unit emission baseline.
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
        .expect("kir_lane_units");
        let batched_emit_processes = batched_sink.metrics().emit_processes;
        let (batched_modules, batched_isolated, batched_finish_metrics) = batched_sink
            .finish_with_metrics()
            .expect("finish Metal sink");

        let mut baseline_sink = ModuleSink::default();
        let mut baseline_out = KirRowUnits::default();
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
                &mut baseline_sink,
            )
            .expect("single-unit kir_lane_units");
            baseline_out.absorb(one);
        }
        let baseline_emit_processes = baseline_sink.metrics().emit_processes;
        let (baseline_modules, baseline_isolated, baseline_finish_metrics) = baseline_sink
            .finish_with_metrics()
            .expect("finish baseline Metal sink");

        assert_eq!(unit_summary(&batched_out), unit_summary(&baseline_out));
        assert_eq!(batched_out.reduction_tails, baseline_out.reduction_tails);
        assert_eq!(batched_out.refusal_classes, baseline_out.refusal_classes);
        assert_eq!(batched_out.refused, baseline_out.refused);
        assert_eq!(batched_out.not_yet, baseline_out.not_yet);
        assert_eq!(
            batched_emit_processes, 3,
            "one individual emit per prepared GPU lane (ok, shift, tail)"
        );
        assert_eq!(
            batched_emit_processes, baseline_emit_processes,
            "emit_processes stays unchanged before batching (#940/#941)"
        );
        assert_eq!(
            batched_finish_metrics.emit_processes,
            baseline_finish_metrics.emit_processes
        );
        assert_eq!(batched_modules.len(), baseline_modules.len());
        for (a, b) in batched_modules.iter().zip(&baseline_modules) {
            assert_eq!(a.entries(), b.entries());
            assert_eq!(a.source(), b.source());
        }
        assert_eq!(batched_isolated.len(), baseline_isolated.len());
        for ((ak, av), (bk, bv)) in batched_isolated.iter().zip(&baseline_isolated) {
            assert_eq!(ak, bk);
            assert_eq!(av.entries(), bv.entries());
            assert_eq!(av.source(), bv.source());
        }
        assert!(batched_out.units.contains_key(&ok_unit.entry));
        assert!(batched_out.units.contains_key(&tail_unit.entry));
        assert!(batched_out.reduction_tails.contains_key(&tail_unit.entry));
        assert!(!batched_out.units.contains_key(&shift_unit.entry));
        assert!(!batched_out.units.contains_key(&nested_unit.entry));
        assert_eq!(batched_out.not_yet.len(), 1);
        assert_eq!(batched_out.not_yet[0].0, shift_unit.entry);

        // Full session including the non-lane softmax recipe.
        let mut session_sink = ModuleSink::default();
        let session_out = kir_session_units(
            KirProgram {
                units: &program.kernels,
                emissions: &emissions_map,
                functions,
                validation,
                metadata: &lowered.device_function_metadata,
            },
            KirSelection {
                determinism: Determinism::Bounded,
                providers_none: false,
                device,
                spanned: false,
                gpu_library: None,
            },
            &mut session_sink,
        )
        .expect("kir_session_units");
        assert!(session_out.units.contains_key(&ok_unit.entry));
        assert!(session_out.units.contains_key(&tail_unit.entry));
        assert!(session_out.units.contains_key(&soft_unit.entry));
        assert!(session_out.reduction_tails.contains_key(&tail_unit.entry));
        assert!(!session_out.units.contains_key(&shift_unit.entry));
        assert!(!session_out.units.contains_key(&nested_unit.entry));
        assert_eq!(session_out.refused.len(), 1);
        assert_eq!(session_out.refused[0].0, nested_unit.function);
        assert!(
            session_out.refused[0]
                .1
                .contains(radix_kir_lower::lane::RECOVERABLE_COOPERATIVE_RECIPE)
        );
        assert_eq!(
            session_sink.metrics().emit_processes,
            soft_progs.len() as u64 + 3,
            "session emits each soft class plus ok, shift, and tail individually"
        );
        // batched (3 lanes + 1 module) + baseline (3 lanes + 1 module) + session (soft classes + 3 lanes)
        assert_eq!(read_call_count(&call_log), 4 + 4 + soft_progs.len() + 3);

        // Dry run preserves module index 0, classes, refusals, and reduction tails.
        let mut dry_sink = ModuleSink::dry();
        let dry_out = kir_session_units(
            KirProgram {
                units: &program.kernels,
                emissions: &emissions_map,
                functions,
                validation,
                metadata: &lowered.device_function_metadata,
            },
            KirSelection {
                determinism: Determinism::Bounded,
                providers_none: false,
                device,
                spanned: false,
                gpu_library: None,
            },
            &mut dry_sink,
        )
        .expect("dry kir_session_units");
        assert_eq!(dry_out.units.len(), session_out.units.len());
        assert_eq!(dry_out.reduction_tails, session_out.reduction_tails);
        assert_eq!(dry_out.refused, session_out.refused);
        assert_eq!(dry_out.not_yet, session_out.not_yet);
        assert_eq!(dry_out.refusal_classes, session_out.refusal_classes);
        for printed in dry_out.units.values() {
            for (_, module_index) in &printed.classes {
                assert_eq!(*module_index, 0);
            }
        }
        // CPU path stays preserved on the same mixed session.
        #[cfg(feature = "mir-clif")]
        {
            let cpu_device = crate::device::kir_target::nominal_cpu_device();
            let mut cpu_dry = ModuleSink::dry();
            let cpu_out = kir_session_units(
                KirProgram {
                    units: &program.kernels,
                    emissions: &emissions_map,
                    functions,
                    validation,
                    metadata: &lowered.device_function_metadata,
                },
                KirSelection {
                    determinism: Determinism::Bounded,
                    providers_none: false,
                    device: cpu_device,
                    spanned: false,
                    gpu_library: None,
                },
                &mut cpu_dry,
            )
            .expect("CPU dry kir_session_units");
            assert!(cpu_out.units.contains_key(&ok_unit.entry));
            assert!(cpu_out.units.contains_key(&tail_unit.entry));
            assert!(cpu_out.units.contains_key(&soft_unit.entry));
            assert!(cpu_out.reduction_tails.contains_key(&tail_unit.entry));
        }
    })
    .expect("fixture lowers");
}

#[test]
fn printer_refusal_does_not_commit_reduction_tail_metadata() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mock_dir = tempfile::tempdir().expect("mock emitter dir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, MIXED_SESSION).expect("write fixture");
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
        let shift_unit = entry_by_name(
            &program.kernels,
            functions,
            &lowered.interner,
            "shift_refused",
        );
        let target = Target::metal();
        let device = nominal_device(&target).expect("Metal nominal device");
        let (probe_script, probe_log) =
            write_mock_metal_emitter(mock_dir.path(), &[], &[], &[], &target);
        let _guard = crate::device_kernels_metal::replay::enter_path(probe_script);
        let (mut prepared, mut out) = prepare_gpu_lane_units(
            std::slice::from_ref(shift_unit),
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare shift_refused");
        assert_eq!(prepared.len(), 1);
        assert_eq!(read_call_count(&probe_log), 0);

        let mut lane = prepared.remove(0);
        lane.reduction_tail_partials = Some(7);
        let entry_name = lane.entry.to_owned();
        let function = lane.function;
        let (script, call_log) = write_mock_metal_emitter(
            mock_dir.path(),
            &[],
            &[(&lane.program, "exact left shift")],
            &[],
            &target,
        );
        let _guard = crate::device_kernels_metal::replay::enter_path(script);
        let refusing_lane = PreparedGpuLane {
            function,
            entry: lane.entry,
            target: lane.target,
            program: lane.program,
            reduction_tail_partials: lane.reduction_tail_partials,
            refusal: GpuLaneRefusalContext {
                unit: lane.refusal.unit,
                emission: lane.refusal.emission,
                cooperative: lane.refusal.cooperative,
                spanned: lane.refusal.spanned,
            },
        };
        emit_prepared_gpu_lanes(
            vec![refusing_lane],
            functions,
            validation,
            None,
            &mut ModuleSink::dry(),
            &mut out,
        )
        .expect("emit prepared lane");
        assert_eq!(read_call_count(&call_log), 1);
        assert!(!out.units.contains_key(&entry_name));
        assert!(!out.reduction_tails.contains_key(&entry_name));
        assert_eq!(out.not_yet.len(), 1);
        assert_eq!(out.not_yet[0].0, entry_name);
        assert_eq!(
            out.refusal_classes.get(&function),
            Some(&radix_kir_lower::RefusalClass::NotYet)
        );
    })
    .expect("fixture lowers");
}
