//! Explicit experimental resident Metal scheduling for trusted corpus fixtures.
//!
//! Set `FABER_CORPUS_METAL_RESIDENT` and run `faber corpus run --device metal LIST`, where
//! LIST contains one fixture path per line, relative to the list file. Only stdout-only,
//! zero-argument contracts are supported. The caller must select trusted, side-effect-free
//! programs with no file side effects that do not spawn children: the worker is not a security
//! sandbox. Each case has a private working directory; TMPDIR is private to the worker and is
//! shared across that worker's cases. Set `FABER_CORPUS_METAL_HISTORY` to persist observed costs.
use super::manifest::{self, ExitExpectation, ResolvedOutcome};
use super::metal_process::ProcessRuntime;
use super::metal_scheduler::{
    CostHistory, DevicePlacement, MetalCaseSpec, MetalSchedulePolicy, ScheduleConfig,
    run_metal_schedule_with_observer, verify_schedule_parity,
};
use super::{corpus_worker_count, fail_config, fail_usage};
use crate::cli::CorpusRunArgs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

pub(super) fn execute(args: &CorpusRunArgs) {
    if args.unified
        || args.device != "metal"
        || args.target != "clif-jit"
        || args.filter.is_some()
        || !args.domain.is_empty()
        || !args.category.is_empty()
        || !args.case.is_empty()
        || !args.targets.is_empty()
        || args.cache_dir.is_some()
        || args.static_preflight
        || args.release
        || args.library.library_home.is_some()
    {
        fail_usage(
            "resident Metal mode requires --device metal and a fixture list, without selectors or other execution options",
        );
    }
    let list = args
        .input
        .as_ref()
        .unwrap_or_else(|| fail_usage("resident Metal mode requires a fixture list path"));
    let contents = std::fs::read_to_string(list)
        .unwrap_or_else(|error| fail_config(&format!("cannot read Metal fixture list: {error}")));
    let base = list.parent().unwrap_or_else(|| std::path::Path::new("."));
    let paths: Vec<PathBuf> = contents
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let path = PathBuf::from(line);
            if path.is_absolute() {
                path
            } else {
                base.join(path)
            }
        })
        .collect();
    let mut cases =
        MetalCaseSpec::from_path_list(&paths, DevicePlacement::Metal, 1, Duration::from_secs(60))
            .unwrap_or_else(|error| fail_config(&error.to_string()));
    for case in &mut cases {
        if case.missing {
            continue;
        }
        if !case.path.is_file() {
            fail_config("resident Metal fixtures must be individual source files");
        }
        let manifest = manifest::load_single_manifest(&case.path, &["clif-jit"])
            .unwrap_or_else(|error| error.exit());
        let entry = &manifest.cases[0];
        let contract = entry.target("clif-jit").expect("requested target");
        let supported_stdout = contract.stdout.as_ref().is_some_and(|stdout| {
            stdout.format == radix::module::driver::SectionFormat::Text
                && entry.behavior.stdout.as_ref() == Some(stdout)
        });
        if contract.outcome != ResolvedOutcome::Pass
            || !supported_stdout
            || contract.from_target_override
            || contract.inherited_from_interpreter
            || !contract.args.is_empty()
            || contract.stdin.is_some()
            || contract.stderr.is_some()
            || contract.stdout_contains.is_some()
            || !contract.stderr_contains.is_empty()
            || !contract.files.is_empty()
            || contract.exit != ExitExpectation::Exact(0)
            || contract.check_only
            || contract.run_tests
            || !contract.reject_tokens.is_empty()
            || contract.device_mode.is_some()
            || contract.engine.is_some()
            || contract.threads.is_some()
        {
            fail_config(&format!(
                "unsupported resident Metal fixture contract: {}",
                case.path.display()
            ));
        }
        case.fingerprint.clone_from(&entry.fingerprint);
        case.timeout = contract.run_timeout.max(contract.setup_timeout);
        case.path = std::fs::canonicalize(&case.path)
            .unwrap_or_else(|error| fail_config(&format!("cannot resolve Metal fixture: {error}")));
    }
    let history_path = std::env::var_os("FABER_CORPUS_METAL_HISTORY").map(PathBuf::from);
    let mut history = history_path
        .as_deref()
        .map_or_else(
            || {
                Ok((
                    CostHistory::empty(),
                    super::metal_scheduler::HistoryLoadState::ColdMissing,
                ))
            },
            CostHistory::load_or_empty,
        )
        .unwrap_or_else(|error| fail_config(&error.to_string()))
        .0;
    let config = ScheduleConfig::new(corpus_worker_count(cases.len()));
    let baseline = run_metal_schedule_with_observer(
        &cases,
        MetalSchedulePolicy::StaticShards,
        &config,
        &history,
        &ProcessRuntime,
        &|receipt| emit_receipt("static_shards", receipt),
    )
    .unwrap_or_else(|error| fail_config(&error.to_string()));
    history.update_from_receipts(&baseline.receipts);
    let candidate = run_metal_schedule_with_observer(
        &cases,
        MetalSchedulePolicy::CostPrioritized,
        &config,
        &history,
        &ProcessRuntime,
        &|receipt| emit_receipt("cost_prioritized", receipt),
    )
    .unwrap_or_else(|error| fail_config(&error.to_string()));
    let parity = verify_schedule_parity(&baseline, &candidate);
    history.update_from_receipts(&candidate.receipts);
    if let Some(path) = history_path {
        history
            .save_atomic(&path)
            .unwrap_or_else(|error| fail_config(&error.to_string()));
    }
    println!(
        "{}",
        serde_json::json!({
            "mode": "resident_metal", "baseline": baseline, "candidate": candidate,
            "parity": parity.as_ref().map_or_else(|errors| format!("{errors:?}"), |()| "pass".to_owned()),
        })
    );
}

fn emit_receipt(policy: &str, receipt: &super::metal_scheduler::CaseLaunchReceipt) {
    let mut output = std::io::stdout().lock();
    let row = serde_json::json!({"mode": "resident_metal", "policy": policy, "receipt": receipt});
    let _ = writeln!(output, "{row}");
    let _ = output.flush();
}
