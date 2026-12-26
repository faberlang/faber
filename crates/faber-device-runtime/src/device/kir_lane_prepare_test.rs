//! Tests verifying GPU lane KIR preparation is decoupled from emission while
//! preserving per-unit refusals, metadata commit ordering, and emit counts.

use super::{
    GpuLaneRefusalContext, PreparedGpuLane, emit_lane_individually, emit_prepared_gpu_lanes,
    kir_lane_units, prepare_gpu_lane_units,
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

fn read_call_logs(log_path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(log_path)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("parse call log line"))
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
        let all_lane_batch: Vec<&Program> = prepared.iter().map(|lane| &lane.program).collect();
        let mut session_batch: Vec<&Program> = soft_progs.iter().collect();
        session_batch.extend(accepted_lane_batch.iter().copied());
        let mut full_session_batch: Vec<&Program> = soft_progs.iter().collect();
        full_session_batch.extend(all_lane_batch.iter().copied());
        let mut accepted_single: Vec<&Program> = vec![ok_prog, tail_prog];
        accepted_single.extend(soft_progs.iter());

        let (script, call_log) = write_mock_metal_emitter(
            mock_dir.path(),
            &accepted_single,
            &[(shift_prog, "exact left shift")],
            &[accepted_lane_batch, session_batch],
            &target,
        );
        // Register refusing module replies for the full lane and mixed-session batches
        // so batch refusal falls back to per-lane attribution.
        let replies_path = mock_dir.path().join("replies.json");
        let mut replies: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&replies_path).expect("read replies"))
                .expect("parse replies");
        let refusal = serde_json::json!({
            "kind": "refusal",
            "category": "not_yet",
            "issue": "metal_shift_not_yet",
            "shape": "exact left shift",
            "message": "exact left shift is not supported yet",
        });
        for batch in [&all_lane_batch, &full_session_batch] {
            let items: Vec<(Program, Target)> = batch
                .iter()
                .map(|p| ((*p).clone(), target.clone()))
                .collect();
            let doc = format!(
                "+++ sexp kir\n{}\n",
                radix_kir::program_codec::encode_programs(&items).expect("encode refusing batch")
            );
            replies["module"][doc_key(&doc)] = serde_json::json!({
                "code": 1,
                "stdout": "",
                "stderr": format!("{refusal}\n"),
            });
        }
        std::fs::write(
            &replies_path,
            serde_json::to_string(&replies).expect("serialize replies"),
        )
        .expect("write replies");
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
        let (baseline_prepared, baseline_prep_out) = prepare_gpu_lane_units(
            &lane_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare baseline lanes");
        baseline_out.absorb(baseline_prep_out);
        for lane in baseline_prepared {
            emit_lane_individually(
                lane,
                functions,
                validation,
                None,
                &mut baseline_sink,
                &mut baseline_out,
            )
            .expect("per-program baseline emit");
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
            batched_emit_processes, 4,
            "one refused module batch plus bounded per-lane isolation (ok, shift, tail)"
        );
        assert_eq!(
            baseline_emit_processes, 3,
            "baseline calls kir_lane_units one unit at a time"
        );
        assert_eq!(
            batched_finish_metrics.emit_processes, 5,
            "4 during lane selection + 1 final combined module over ok and tail"
        );
        assert_eq!(baseline_finish_metrics.emit_processes, 4);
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
            soft_progs.len() as u64 + 4,
            "session emits each soft class, one refused combined batch, then per-lane isolation"
        );
        // batched (1 refused batch + 3 lanes + 1 final module) + baseline (3 lanes + 1 final module)
        // + session (soft classes + 1 refused batch + 3 lanes)
        assert_eq!(read_call_count(&call_log), 5 + 4 + soft_progs.len() + 4);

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
            advisories: lane.advisories,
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

fn set_stage_name(program: &mut Program, new_name: &str) {
    match &mut program.stages[0].work {
        radix_kir::program::StageWork::Kernel(kernel) => kernel.name = new_name.to_owned(),
        radix_kir::program::StageWork::Routine(routine) => routine.name = new_name.to_owned(),
    }
}

fn assign_collision_free_entry(
    raw_name: &str,
    taken: &mut std::collections::BTreeSet<String>,
) -> String {
    let base = sanitize_symbol(raw_name);
    if taken.insert(base.clone()) {
        return base;
    }
    let mut suffix = 2usize;
    loop {
        let candidate = format!("{base}_{suffix}");
        if taken.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}

fn synthetic_metal_reply_with_taken(
    program: &Program,
    taken: &mut std::collections::BTreeSet<String>,
) -> (String, DispatchRecord, Vec<String>) {
    let stages: Vec<PrintedStage> = program
        .stages
        .iter()
        .map(|stage| PrintedStage {
            entry: assign_collision_free_entry(stage.name(), taken),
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

fn write_collision_aware_mock_emitter(
    dir: &Path,
    program_replies_spec: &[(&Program, &Target, &[String])],
    module_batches: &[(&[(&Program, &Target)], serde_json::Value)],
    extra_refused: &[(&Program, &Target, &str)],
) -> (PathBuf, PathBuf) {
    let mut program_replies = serde_json::Map::new();
    for (program, target, taken_slice) in program_replies_spec {
        let doc = format!(
            "+++ sexp kir\n{}\n",
            radix_kir::program_codec::encode_program(program, target).expect("encode program")
        );
        let mut taken: std::collections::BTreeSet<String> = taken_slice.iter().cloned().collect();
        let (msl, dispatch, _) = synthetic_metal_reply_with_taken(program, &mut taken);
        let stdout = serde_json::to_string(&serde_json::json!([{
            "msl": msl,
            "dispatch": dispatch,
        }]))
        .expect("serialize program response");
        let entry_key = if taken_slice.is_empty() {
            doc_key(&doc)
        } else {
            format!("{}:{}", doc_key(&doc), taken_slice.join(","))
        };
        program_replies.insert(
            entry_key,
            serde_json::json!({ "code": 0, "stdout": stdout, "stderr": "" }),
        );
    }
    for (program, target, shape) in extra_refused {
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
    for (batch, override_entry) in module_batches {
        let items: Vec<(Program, Target)> = batch
            .iter()
            .map(|(p, t)| ((*p).clone(), (*t).clone()))
            .collect();
        let doc = format!(
            "+++ sexp kir\n{}\n",
            radix_kir::program_codec::encode_programs(&items).expect("encode module batch")
        );
        module_replies.insert(doc_key(&doc), override_entry.clone());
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
    let script = r#"#!/usr/bin/env python3
import hashlib
import json
import pathlib
import sys

here = pathlib.Path(__file__).parent
table = json.loads((here / "replies.json").read_text(encoding="utf-8"))
log_path = here / "calls.jsonl"
args = sys.argv[1:]

if args == ["capabilities"]:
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
as_module = "--module" in args
taken = []
i = 0
while i < len(args):
    if args[i] == "--taken" and i + 1 < len(args):
        taken.append(args[i + 1])
        i += 2
    else:
        i += 1
key = hashlib.sha256(document.encode("utf-8")).hexdigest()[:16]

with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"key": key, "module": as_module, "args": args, "taken": taken}) + "\n")

mode_table = table["module"] if as_module else table["program"]
lookup = f"{key}:{','.join(taken)}" if (not as_module and taken) else key
if lookup not in mode_table:
    sys.stderr.write(f"missing mock Metal reply for {'module' if as_module else 'program'} {lookup}\n")
    sys.exit(2)

entry = mode_table[lookup]
if entry.get("stderr"):
    sys.stderr.write(entry["stderr"])
if entry.get("stdout"):
    sys.stdout.write(entry["stdout"])
sys.exit(entry.get("code", 0))
"#;
    let script_path = dir.join("faber-emit-metal");
    std::fs::write(&script_path, script).expect("write mock emitter");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&script_path)
            .expect("script metadata")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).expect("chmod");
    }
    (script_path, dir.join("calls.jsonl"))
}

fn build_module_reply_json(batch: &[(&Program, &Target)]) -> serde_json::Value {
    let mut taken = std::collections::BTreeSet::new();
    let mut combined_msl = String::from("#include <metal_stdlib>\n");
    let mut all_entries = Vec::new();
    let mut programs_json = Vec::new();
    for (program, _) in batch {
        let (msl, dispatch, entries) = synthetic_metal_reply_with_taken(program, &mut taken);
        combined_msl.push_str(&msl);
        all_entries.extend(entries.iter().cloned());
        programs_json.push(serde_json::json!({
            "isolated_msl": msl,
            "dispatch": dispatch,
            "entries": entries,
        }));
    }
    serde_json::json!({
        "code": 0,
        "stderr": "",
        "stdout": serde_json::to_string(&serde_json::json!({
            "msl": combined_msl,
            "entries": all_entries,
            "programs": programs_json,
        }))
        .expect("serialize module response"),
    })
}

fn assert_complete_units_equal(actual: &KirRowUnits, expected: &KirRowUnits) {
    assert_eq!(actual.units.len(), expected.units.len());
    for ((ak, av), (ek, ev)) in actual.units.iter().zip(&expected.units) {
        assert_eq!(ak, ek);
        assert_eq!(av.function, ev.function);
        assert_eq!(
            av.classes, ev.classes,
            "complete DispatchRecord and module index equality for `{ak}`"
        );
    }
    assert_eq!(actual.reduction_tails, expected.reduction_tails);
    assert_eq!(actual.refused, expected.refused);
    assert_eq!(actual.not_yet, expected.not_yet);
    assert_eq!(actual.refusal_classes, expected.refusal_classes);
}

#[test]
fn compatible_metal_lanes_emit_once_and_preserve_single_program_path() {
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
        let ok_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "ok_lane");
        let tail_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "tail_sum");
        let compat_units = vec![ok_unit.clone(), tail_unit.clone()];
        let target = Target::metal();
        let device = nominal_device(&target).expect("Metal nominal device");

        let (probe_script, _) =
            write_mock_metal_emitter(mock_dir.path(), &[], &[], &[], &target);
        let _guard = crate::device_kernels_metal::replay::enter_path(probe_script);
        let (prepared, _) = prepare_gpu_lane_units(
            &compat_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare compatible lanes");
        assert_eq!(prepared.len(), 2);

        let batch: Vec<(&Program, &Target)> = prepared
            .iter()
            .map(|lane| (&lane.program, &lane.target))
            .collect();
        let module_reply = build_module_reply_json(&batch);
        let single_specs: Vec<(&Program, &Target, &[String])> = batch
            .iter()
            .map(|(p, t)| (*p, *t, &[][..]))
            .collect();
        let (script, call_log) = write_collision_aware_mock_emitter(
            mock_dir.path(),
            &single_specs,
            &[(&batch, module_reply)],
            &[],
        );
        let _guard = crate::device_kernels_metal::replay::enter_path(script);

        // Compatible multi-lane session emits once total (1 emit_module, 1 capabilities, 0 finish emits).
        let mut batched_sink = ModuleSink::default();
        let batched_out = kir_lane_units(
            &compat_units,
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
        .expect("compatible kir_lane_units");
        assert_eq!(batched_sink.metrics().capability_processes, 1);
        assert_eq!(batched_sink.metrics().emit_processes, 1);
        assert_eq!(batched_sink.metrics().emit_batch_sizes.get(&2), Some(&1));
        let (batched_modules, batched_isolated, batched_finish_metrics) = batched_sink
            .finish_with_metrics()
            .expect("finish batched sink");
        assert_eq!(batched_finish_metrics.capability_processes, 1);
        assert_eq!(batched_finish_metrics.emit_processes, 1);
        assert_eq!(batched_finish_metrics.emit_batch_sizes.get(&2), Some(&1));
        assert_eq!(read_call_count(&call_log), 1);
        let calls = read_call_logs(&call_log);
        assert_eq!(calls[0]["module"], true);

        // Per-program baseline via emit_lane_individually produces identical dispatches, modules, and isolated libraries.
        let mut baseline_sink = ModuleSink::default();
        let mut baseline_out = KirRowUnits::default();
        let (baseline_prepared, baseline_prep_out) = prepare_gpu_lane_units(
            &compat_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare baseline lanes");
        baseline_out.absorb(baseline_prep_out);
        for lane in baseline_prepared {
            emit_lane_individually(
                lane,
                functions,
                validation,
                None,
                &mut baseline_sink,
                &mut baseline_out,
            )
            .expect("per-program baseline emit");
        }
        let (baseline_modules, baseline_isolated, baseline_finish_metrics) = baseline_sink
            .finish_with_metrics()
            .expect("finish baseline sink");
        assert_eq!(
            baseline_finish_metrics.emit_processes, 3,
            "baseline emitted 2 individual programs plus 1 module finalization"
        );
        assert_complete_units_equal(&batched_out, &baseline_out);
        assert_eq!(batched_modules, baseline_modules);
        assert_eq!(batched_isolated, baseline_isolated);

        // One-lane-at-a-time kir_lane_units also reuses the combined batch reply for lane 2.
        let mut incremental_sink = ModuleSink::default();
        let mut incremental_out = KirRowUnits::default();
        for unit in &compat_units {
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
                &mut incremental_sink,
            )
            .expect("incremental kir_lane_units");
            incremental_out.absorb(one);
        }
        let (inc_modules, inc_isolated, inc_metrics) = incremental_sink
            .finish_with_metrics()
            .expect("finish incremental sink");
        assert_eq!(
            inc_metrics.emit_processes, 2,
            "incremental route emits lane 1 individually, then batches [lane 1, lane 2] with 0 finish emits"
        );
        assert_complete_units_equal(&incremental_out, &baseline_out);
        assert_eq!(inc_modules, baseline_modules);
        assert_eq!(inc_isolated, baseline_isolated);

        // Single-program path does not pass `--module`.
        let mut single_sink = ModuleSink::default();
        let _single_out = kir_lane_units(
            std::slice::from_ref(ok_unit),
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
            None,
            &mut single_sink,
        )
        .expect("single lane");
        let (_, _, single_metrics) = single_sink.finish_with_metrics().expect("finish single");
        assert_eq!(single_metrics.capability_processes, 1);
        assert_eq!(single_metrics.emit_processes, 1);
        assert_eq!(single_metrics.emit_batch_sizes.get(&1), Some(&1));
        let all_calls = read_call_logs(&call_log);
        assert_eq!(all_calls.last().expect("single call")["module"], false);
    })
    .expect("fixture lowers");
}

#[test]
fn mixed_recipes_preserve_order_collisions_dispatches_and_isolated_libraries() {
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
        let soft_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "soft");
        let ok_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "ok_lane");
        let tail_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "tail_sum");
        let target = Target::metal();
        let device = nominal_device(&target).expect("Metal nominal device");
        let soft_progs = lower_soft_programs(
            soft_unit,
            &emissions_map,
            functions,
            validation.types.as_table(),
            &lowered.device_function_metadata,
            &target,
        );
        assert!(soft_progs.len() >= 2);

        let (probe_script, _) = write_mock_metal_emitter(mock_dir.path(), &[], &[], &[], &target);
        let _guard = crate::device_kernels_metal::replay::enter_path(probe_script);
        let mixed_units = [ok_unit.clone(), tail_unit.clone()];
        let (prepared, _) = prepare_gpu_lane_units(
            &mixed_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare lanes");
        // Duplicate the first lane with a colliding sanitized symbol (mirrors `foo-bar` vs `foo_bar`).
        let mut dup_lane_prog = prepared[0].program.clone();
        dup_lane_prog.name = dup_lane_prog.name.clone();
        let mut dup_lane_prog_2 = dup_lane_prog.clone();
        let dup_name_1 = "dup-name";
        let dup_name_2 = "dup_name";
        dup_lane_prog.name = dup_name_1.to_owned();
        set_stage_name(&mut dup_lane_prog, dup_name_1);
        dup_lane_prog_2.name = dup_name_2.to_owned();
        set_stage_name(&mut dup_lane_prog_2, dup_name_2);
        let mut mixed_lanes = prepared;
        let ref_unit = mixed_lanes[0].refusal;
        let ref_fn = mixed_lanes[0].function;
        mixed_lanes.push(PreparedGpuLane {
            function: ref_fn,
            entry: "dup_a",
            target: target.clone(),
            program: dup_lane_prog.clone(),
            reduction_tail_partials: None,
            advisories: Vec::new(),
            refusal: ref_unit,
        });
        mixed_lanes.push(PreparedGpuLane {
            function: ref_fn,
            entry: "dup_b",
            target: target.clone(),
            program: dup_lane_prog_2.clone(),
            reduction_tail_partials: None,
            advisories: Vec::new(),
            refusal: ref_unit,
        });

        let mut full_batch_owned: Vec<(Program, Target)> = soft_progs
            .iter()
            .map(|p| (p.clone(), target.clone()))
            .collect();
        for lane in &mixed_lanes {
            full_batch_owned.push((lane.program.clone(), lane.target.clone()));
        }
        let full_batch: Vec<(&Program, &Target)> =
            full_batch_owned.iter().map(|(p, t)| (p, t)).collect();
        let module_reply = build_module_reply_json(&full_batch);

        // Single-program replies (including colliding `--taken kir_dup_name` for `dup_b`).
        let mut taken_tracker = std::collections::BTreeSet::new();
        let mut single_specs: Vec<(&Program, &Target, Vec<String>)> = Vec::new();
        for (p, t) in &full_batch {
            let colliding = if p.stages[0].name() == dup_name_2 {
                vec!["kir_dup_name".to_owned()]
            } else {
                Vec::new()
            };
            let _ = synthetic_metal_reply_with_taken(p, &mut taken_tracker);
            single_specs.push((*p, *t, colliding));
        }
        let single_spec_refs: Vec<(&Program, &Target, &[String])> = single_specs
            .iter()
            .map(|(p, t, taken)| (*p, *t, taken.as_slice()))
            .collect();
        let (script, _call_log) = write_collision_aware_mock_emitter(
            mock_dir.path(),
            &single_spec_refs,
            &[(&full_batch, module_reply)],
            &[],
        );
        let _guard = crate::device_kernels_metal::replay::enter_path(script);

        // Batched mixed route: earlier non-lane RowSoftmax items, then lane batch.
        let mut mixed_sink = ModuleSink::default();
        let mut prior_records = Vec::new();
        for soft_prog in &soft_progs {
            prior_records.push(
                crate::device::kir_target::print_class_into(
                    soft_prog,
                    &target,
                    &mut mixed_sink,
                    None,
                )
                .expect("print prior non-lane soft program"),
            );
        }
        let mut mixed_out = KirRowUnits::default();
        emit_prepared_gpu_lanes(
            mixed_lanes,
            functions,
            validation,
            None,
            &mut mixed_sink,
            &mut mixed_out,
        )
        .expect("emit mixed lane batch");
        assert_eq!(mixed_sink.metrics().capability_processes, 1);
        assert_eq!(
            mixed_sink.metrics().emit_processes,
            soft_progs.len() as u64 + 1,
            "each lane emitted once alongside prior non-lane items"
        );
        let (mixed_modules, mixed_isolated, mixed_finish_metrics) =
            mixed_sink.finish_with_metrics().expect("finish mixed sink");
        assert_eq!(
            mixed_finish_metrics.emit_processes,
            soft_progs.len() as u64 + 1,
            "finish_with_metrics must not emit the combined library a second time"
        );
        assert_eq!(mixed_modules.len(), 1);
        let entries = mixed_modules[0].entries();
        assert!(entries.contains(&"kir_dup_name".to_owned()));
        assert!(entries.contains(&"kir_dup_name_2".to_owned()));
        let idx_1 = entries
            .iter()
            .position(|e| e == "kir_dup_name")
            .expect("dup 1");
        let idx_2 = entries
            .iter()
            .position(|e| e == "kir_dup_name_2")
            .expect("dup 2");
        assert!(idx_1 < idx_2, "collision suffix order preserved");
        assert_eq!(
            mixed_out.units["dup_a"].classes[0].0.stages[0].entry,
            "kir_dup_name"
        );
        assert_eq!(
            mixed_out.units["dup_b"].classes[0].0.stages[0].entry,
            "kir_dup_name_2"
        );
        assert_eq!(mixed_out.units["dup_a"].classes[0].1, 0);
        assert_eq!(mixed_out.units["dup_b"].classes[0].1, 0);
        assert!(mixed_isolated.contains_key("kir_dup_name"));
        assert!(mixed_isolated.contains_key("kir_dup_name_2"));
        assert_eq!(
            mixed_isolated["kir_dup_name"].entries(),
            &["kir_dup_name".to_owned()]
        );
        assert_eq!(
            mixed_isolated["kir_dup_name_2"].entries(),
            &["kir_dup_name_2".to_owned()]
        );
        assert!(prior_records.iter().all(|(_, idx)| *idx == 0));

        // Compare combined & isolated libraries byte-for-byte against per-program baseline.
        let mut baseline_sink = ModuleSink::default();
        for (p, t) in &full_batch {
            let _ = crate::device::kir_target::print_class_into(p, t, &mut baseline_sink, None)
                .expect("baseline print");
        }
        let (baseline_modules, baseline_isolated, _) = baseline_sink
            .finish_with_metrics()
            .expect("finish baseline sink");
        assert_eq!(mixed_modules, baseline_modules);
        assert_eq!(mixed_isolated, baseline_isolated);
    })
    .expect("fixture lowers");
}

#[test]
fn metal_lane_batch_fails_closed_and_isolates_refused_middle_and_incompatible_targets() {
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
        let ok_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "ok_lane");
        let shift_unit = entry_by_name(
            &program.kernels,
            functions,
            &lowered.interner,
            "shift_refused",
        );
        let tail_unit = entry_by_name(&program.kernels, functions, &lowered.interner, "tail_sum");
        let target = Target::metal();
        let metal4 = Target::metal4();
        let device = nominal_device(&target).expect("Metal nominal device");

        let (probe_script, _) = write_mock_metal_emitter(mock_dir.path(), &[], &[], &[], &target);
        let _guard = crate::device_kernels_metal::replay::enter_path(probe_script);
        let ok_tail_units = [ok_unit.clone(), tail_unit.clone()];
        let (prepared_ok_tail, _) = prepare_gpu_lane_units(
            &ok_tail_units,
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare ok and tail");
        let (prepared_shift, _) = prepare_gpu_lane_units(
            std::slice::from_ref(shift_unit),
            &emissions_map,
            functions,
            validation,
            &lowered.device_function_metadata,
            Determinism::Bounded,
            device,
            false,
        )
        .expect("prepare shift");

        fn clone_lane<'a>(
            src: &PreparedGpuLane<'a>,
            target_override: Option<Target>,
        ) -> PreparedGpuLane<'a> {
            let mut program = src.program.clone();
            let target = target_override.unwrap_or_else(|| src.target.clone());
            if target != src.target {
                program.target = target.id.clone();
            }
            PreparedGpuLane {
                function: src.function,
                entry: src.entry,
                target,
                program,
                reduction_tail_partials: src.reduction_tail_partials,
                advisories: src.advisories.clone(),
                refusal: src.refusal,
            }
        }

        // 1. Missing isolated library fails closed with zero partial commit.
        let batch_pair: Vec<(&Program, &Target)> = prepared_ok_tail
            .iter()
            .map(|l| (&l.program, &l.target))
            .collect();
        let mut missing_iso = build_module_reply_json(&batch_pair);
        let mut parsed: serde_json::Value =
            serde_json::from_str(missing_iso["stdout"].as_str().expect("stdout")).expect("json");
        parsed["programs"][1]["isolated_msl"] = serde_json::json!("");
        missing_iso["stdout"] =
            serde_json::json!(serde_json::to_string(&parsed).expect("serialize"));
        let (script, _) = write_collision_aware_mock_emitter(
            mock_dir.path(),
            &[],
            &[(&batch_pair, missing_iso)],
            &[],
        );
        let _guard = crate::device_kernels_metal::replay::enter_path(script);
        let mut sink = ModuleSink::default();
        let mut out = KirRowUnits::default();
        let err = emit_prepared_gpu_lanes(
            vec![
                clone_lane(&prepared_ok_tail[0], None),
                clone_lane(&prepared_ok_tail[1], None),
            ],
            functions,
            validation,
            None,
            &mut sink,
            &mut out,
        )
        .expect_err("missing isolated MSL must fail closed");
        assert!(err.contains("missing isolated MSL"), "{err}");
        assert!(out.units.is_empty());
        assert!(out.reduction_tails.is_empty());
        let (modules, isolated, _) = sink.finish_with_metrics().expect("empty sink finishes");
        assert!(modules.is_empty());
        assert!(isolated.is_empty());

        // 2. Tampered prior non-lane item dispatch record fails closed without committing lanes.
        let prior_prog = prepared_ok_tail[0].program.clone();
        let mut prior_batch = vec![(&prior_prog, &target)];
        for lane in &prepared_ok_tail {
            prior_batch.push((&lane.program, &lane.target));
        }
        let mut prior_reply = build_module_reply_json(&prior_batch);
        let mut parsed_prior: serde_json::Value =
            serde_json::from_str(prior_reply["stdout"].as_str().expect("stdout")).expect("json");
        let mut prior_dispatch: DispatchRecord =
            serde_json::from_value(parsed_prior["programs"][0]["dispatch"].clone())
                .expect("dispatch");
        prior_dispatch.scratch.push(radix_kir::program::Scratch {
            name: "mismatch".to_owned(),
            elem: radix_kir::Type::Scalar(radix_kir::ScalarType::F32),
            len: radix_kir::Size::lit(4),
            init: radix_kir::program::ScratchInit::Zero,
        });
        parsed_prior["programs"][0]["dispatch"] =
            serde_json::to_value(prior_dispatch).expect("serialize tampered dispatch");
        prior_reply["stdout"] =
            serde_json::json!(serde_json::to_string(&parsed_prior).expect("serialize"));
        let (script, _) = write_collision_aware_mock_emitter(
            mock_dir.path(),
            &[(&prior_prog, &target, &[])],
            &[(&prior_batch, prior_reply)],
            &[],
        );
        let _guard = crate::device_kernels_metal::replay::enter_path(script);
        let mut sink = ModuleSink::default();
        let _ = crate::device::kir_target::print_class_into(&prior_prog, &target, &mut sink, None)
            .expect("prior item prints");
        let mut out = KirRowUnits::default();
        let err = emit_prepared_gpu_lanes(
            vec![
                clone_lane(&prepared_ok_tail[0], None),
                clone_lane(&prepared_ok_tail[1], None),
            ],
            functions,
            validation,
            None,
            &mut sink,
            &mut out,
        )
        .expect_err("tampered dispatch must fail closed");
        assert!(
            err.contains("scratch") || err.contains("dispatch record"),
            "{err}"
        );
        assert!(out.units.is_empty());
        assert!(out.reduction_tails.is_empty());

        // 3. Refused middle program attributes by name with zero partial metadata commit.
        let middle_batch = vec![
            (&prepared_ok_tail[0].program, &target),
            (&prepared_shift[0].program, &target),
            (&prepared_ok_tail[1].program, &target),
        ];
        let refusing_reply = serde_json::json!({
            "code": 1,
            "stdout": "",
            "stderr": format!("{}\n", serde_json::json!({
                "kind": "refusal",
                "category": "not_yet",
                "issue": "metal_shift_not_yet",
                "shape": "exact left shift",
                "message": "exact left shift is not supported yet",
            })),
        });
        let (script, _) = write_collision_aware_mock_emitter(
            mock_dir.path(),
            &[
                (&prepared_ok_tail[0].program, &target, &[]),
                (&prepared_ok_tail[1].program, &target, &[]),
            ],
            &[(&middle_batch, refusing_reply)],
            &[(&prepared_shift[0].program, &target, "exact left shift")],
        );
        let _guard = crate::device_kernels_metal::replay::enter_path(script);
        let mut sink = ModuleSink::default();
        let mut out = KirRowUnits::default();
        emit_prepared_gpu_lanes(
            vec![
                clone_lane(&prepared_ok_tail[0], None),
                clone_lane(&prepared_shift[0], None),
                clone_lane(&prepared_ok_tail[1], None),
            ],
            functions,
            validation,
            None,
            &mut sink,
            &mut out,
        )
        .expect("refused middle lane isolates per lane");
        assert!(out.units.contains_key(prepared_ok_tail[0].entry));
        assert!(out.units.contains_key(prepared_ok_tail[1].entry));
        assert!(out.reduction_tails.contains_key(prepared_ok_tail[1].entry));
        assert!(!out.units.contains_key(prepared_shift[0].entry));
        assert!(!out.reduction_tails.contains_key(prepared_shift[0].entry));
        assert_eq!(out.not_yet.len(), 1);
        assert_eq!(out.not_yet[0].0, prepared_shift[0].entry);

        // 4. Incompatible Metal target groups (metal vs metal4) stay in separate modules.
        let m4_lane = clone_lane(&prepared_ok_tail[0], Some(metal4.clone()));
        let mut m4_lane_2 = clone_lane(&prepared_ok_tail[1], Some(metal4.clone()));
        set_stage_name(&mut m4_lane_2.program, "tail_m4");
        m4_lane_2.entry = "tail_m4";
        let metal_group = vec![
            (&prepared_ok_tail[0].program, &target),
            (&prepared_ok_tail[1].program, &target),
        ];
        let mut m4_prog_1 = m4_lane.program.clone();
        set_stage_name(&mut m4_prog_1, "ok_m4");
        let m4_lane = PreparedGpuLane {
            program: m4_prog_1,
            entry: "ok_m4",
            ..m4_lane
        };
        let metal4_group = vec![(&m4_lane.program, &metal4), (&m4_lane_2.program, &metal4)];
        let (script, call_log) = write_collision_aware_mock_emitter(
            mock_dir.path(),
            &[],
            &[
                (&metal_group, build_module_reply_json(&metal_group)),
                (&metal4_group, build_module_reply_json(&metal4_group)),
            ],
            &[],
        );
        std::fs::write(&call_log, "").expect("reset call log");
        let _guard = crate::device_kernels_metal::replay::enter_path(script);
        let mut sink = ModuleSink::default();
        let mut out = KirRowUnits::default();
        emit_prepared_gpu_lanes(
            vec![
                clone_lane(&prepared_ok_tail[0], None),
                m4_lane,
                clone_lane(&prepared_ok_tail[1], None),
                m4_lane_2,
            ],
            functions,
            validation,
            None,
            &mut sink,
            &mut out,
        )
        .expect("incompatible target groups stay isolated");
        let (modules, isolated, metrics) = sink.finish_with_metrics().expect("finish sink");
        assert_eq!(modules.len(), 2, "separate module per incompatible target");
        assert_eq!(metrics.emit_processes, 2);
        assert_eq!(
            metrics.capability_processes, 2,
            "profile change re-validates"
        );
        assert_eq!(read_call_count(&call_log), 2);
        assert_eq!(out.units[prepared_ok_tail[0].entry].classes[0].1, 0);
        assert_eq!(out.units[prepared_ok_tail[1].entry].classes[0].1, 0);
        assert_eq!(out.units["ok_m4"].classes[0].1, 1);
        assert_eq!(out.units["tail_m4"].classes[0].1, 1);
        assert!(isolated.contains_key("kir_ok_m4"));
        assert!(isolated.contains_key("kir_tail_m4"));
    })
    .expect("fixture lowers");
}
