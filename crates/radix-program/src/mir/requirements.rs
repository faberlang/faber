//! Declare and recognize runtime requirements for package FMIR images.
//!
//! Collection reads a validated lowered program, its optional symbol interner, and the CLI plan;
//! it emits sorted, deduplicated `host:`/`kernel:` names for image metadata. Only top-level block
//! `RuntimeCall` statements are scanned, not nested intrinsic bodies or a transitive host-effect
//! analysis. Image admission checks declarations against known names before execution in `image`.
//!
//! Recognition proves that a requirement is named by the runtime catalog, not that a supplied
//! `Host` grants it. The active semantic kernel manifest is empty, so all `kernel:` declarations
//! currently fail recognition even though residual MIR provider enums can still produce them.
//! Collection does not check its own output against that manifest. Unknown declarations fail
//! closed with one diagnostic each; missing declarations are not inferred during admission.
//! These helpers do no I/O or capability probes. The catalogued `host:` spellings belong to
//! `radix-mir-fmir`; actual host/provider behavior belongs to `radix-mir-interpreter` and its host.

use super::{
    BTreeSet, CliPackagePlan, Diagnostic, FmirPackageImage, Interner, LoweredMirUnit,
    MirDiagnosticKind, MirIntrinsic, MirProviderKind, MirRuntimeCall, MirStatementKind,
    is_known_host_requirement, mir_issue_diag,
};

/// Reject all unknown declared requirements, preserving declaration order and duplicates.
///
/// An empty list succeeds. Does not inspect the program, compare declarations with operations,
/// or ask the host whether a recognized capability is available. This is a name-compatibility
/// check, not authority to execute effects or a complete effect manifest.
///
/// # Errors
/// Returns one `fmir_runtime_requirement_unsupported` diagnostic per unknown declaration, with
/// format and requirement arguments, attributed to the image's diagnostic path.
pub(super) fn check_fmir_runtime_requirements(
    image: &FmirPackageImage,
) -> Result<(), Vec<Diagnostic>> {
    let unsupported = image
        .runtime_requirements
        .iter()
        .filter(|requirement| !is_known_fmir_runtime_requirement(requirement))
        .cloned()
        .collect::<Vec<_>>();
    if unsupported.is_empty() {
        return Ok(());
    }
    Err(unsupported
        .into_iter()
        .map(|requirement| {
            mir_issue_diag(
                &image.diagnostic_path,
                "fmir_runtime_requirement_unsupported",
                format!(
                    "{} image declares unsupported runtime requirement `{requirement}`",
                    image.format.label()
                ),
            )
            .with_arg("format", image.format.label())
            .with_arg("requirement", requirement)
        })
        .collect())
}

/// Recognize a catalogued host capability or a supported `kernel:<module>.<verb>` requirement.
///
/// Exact string matching is used; no whitespace trimming or fallback capabilities are added.
/// The current empty kernel manifest makes only catalogued `host:` names recognizable.
pub(super) fn is_known_fmir_runtime_requirement(requirement: &str) -> bool {
    is_known_host_requirement(requirement) || is_known_fmir_kernel_requirement(requirement)
}

/// Recognize a kernel requirement only when both module resolution and verb lookup succeed.
///
/// Missing prefix/separator, unknown module, or unsupported verb returns `false`. Module lookup
/// currently always fails because the active manifest has no rows; retained enum variants do not
/// count as availability. This checks semantic import metadata, not the host's implementation.
pub(super) fn is_known_fmir_kernel_requirement(requirement: &str) -> bool {
    let Some(rest) = requirement.strip_prefix("kernel:") else {
        return false;
    };
    let Some((module_name, verb)) = rest.split_once('.') else {
        return false;
    };
    let Some(module) = radix_module::kernel::resolve_kernel_module_name(module_name) else {
        return false;
    };
    radix_module::kernel::kernel_module_supports_verb(module, verb)
}

/// Collect stable requirement names from CLI planning and block-level runtime calls.
///
/// CLI runtime use adds `host:argv`; a recorded exit status, including zero, adds `host:exit`.
/// Scans all functions, not just entry-reachable ones, without descending into captured intrinsic
/// bodies. Returns lexically sorted unique names; an empty vector means this scan found none,
/// not proof that the program is effect-free. In particular, non-kernel provider/conversation
/// routes contribute no requirement here, regardless of any effects their host may perform.
pub(super) fn collect_package_runtime_requirements(
    lowered: &LoweredMirUnit<'_>,
    cli_plan: &CliPackagePlan,
) -> Vec<String> {
    let mut requirements = BTreeSet::new();
    let interner = lowered.validated.validation().interner.as_interner();
    if cli_plan.uses_cli_runtime {
        requirements.insert("host:argv".to_owned());
    }
    if cli_plan.exit_code.is_some() {
        requirements.insert("host:exit".to_owned());
    }
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                collect_runtime_call_requirement(call, interner, &mut requirements);
            }
        }
    }
    requirements.into_iter().collect()
}

/// Add declarations implied by one runtime call without clearing the existing set.
///
/// Kernel providers normally add a module/verb name plus mapped host capabilities; raw process
/// argv is host-only. Non-kernel providers add nothing. With no interner, the verb is `#<number>`;
/// that fallback is for reporting, not a recognized kernel verb. A supplied interner must own
/// provider symbols. Embedded intrinsic MIR is not scanned for additional calls, and the mapping
/// does not inspect argument values to infer dynamic effects.
///
/// # Panics
/// Panics when a provider symbol is out of range in a supplied interner. An in-range foreign
/// symbol instead resolves to unrelated text, which this helper cannot detect.
pub(super) fn collect_runtime_call_requirement(
    call: &MirRuntimeCall,
    interner: Option<&Interner>,
    requirements: &mut BTreeSet<String>,
) {
    match &call.intrinsic {
        MirIntrinsic::Diagnostic(MirDiagnosticKind::Warn) => {
            requirements.insert("host:stderr".to_owned());
        }
        MirIntrinsic::Diagnostic(_) => {
            requirements.insert("host:stdout".to_owned());
        }
        MirIntrinsic::Provider(provider) => {
            if let MirProviderKind::Kernel(module) = provider.kind {
                let verb = interner.map_or_else(
                    || format!("#{}", provider.name.0),
                    |interner| interner.resolve(provider.name).to_owned(),
                );
                collect_kernel_host_requirements(module, &verb, requirements);
                // Raw entry arguments retain the legacy `processus.argv` provider identity,
                // but the runner serves them through Host::argumenta. Declaring a kernel name
                // would make this host-served operation fail the empty kernel catalog gate.
                let host_served =
                    module == radix_module::kernel::KernelModule::Process && verb == "argv";
                if !host_served {
                    requirements.insert(format!("kernel:{}.{}", module.name(), verb));
                }
            }
        }
        MirIntrinsic::Assert
        | MirIntrinsic::FormatString { .. }
        | MirIntrinsic::FormatValue { .. }
        | MirIntrinsic::Convert(_)
        | MirIntrinsic::Collection(_)
        | MirIntrinsic::ScaledContraction(_)
        | MirIntrinsic::CharClassification(_)
        | MirIntrinsic::Atomic(_)
        | MirIntrinsic::Complex(_)
        | MirIntrinsic::HostLaneLaunch(_)
        | MirIntrinsic::ShapedCompare(_)
        | MirIntrinsic::Panic
        | MirIntrinsic::Abort
        | MirIntrinsic::ChannelOpen
        | MirIntrinsic::ChannelSetOpener
        | MirIntrinsic::Channel(_)
        | MirIntrinsic::Suspend
        | MirIntrinsic::DeviceBlock(_)
        | MirIntrinsic::EligibilityScope(_)
        | MirIntrinsic::GpuBuiltin(_)
        | MirIntrinsic::Gradient(_)
        | MirIntrinsic::TypeCheck(_)
        | MirIntrinsic::TensorShapeCheck(_)
        | MirIntrinsic::TensorShapeSize(_)
        | MirIntrinsic::TensorEdgePolicy(_)
        | MirIntrinsic::ThreadReduce(_)
        | MirIntrinsic::Scan(_)
        | MirIntrinsic::TensorLift(_)
        | MirIntrinsic::TensorPermute(_)
        | MirIntrinsic::Pow
        | MirIntrinsic::VectorOp(_)
        | MirIntrinsic::Duplicate
        | MirIntrinsic::CursorStream(_) => {}
        MirIntrinsic::ReadLine | MirIntrinsic::ReadAll => {
            requirements.insert("host:stdin".to_owned());
        }
    }
}

/// Add the host capabilities mapped to a kernel module/verb pair.
///
/// Filesystem and random modules add their capability regardless of the verb; process/console
/// modules use specific verb matches. Unmatched verbs add nothing and are checked elsewhere.
/// JSON/TOML operations are in-process and add no host capability in this mapping. These are
/// residual provider identities, not a declaration that the modules can be imported today.
pub(super) fn collect_kernel_host_requirements(
    module: radix_module::kernel::KernelModule,
    verb: &str,
    requirements: &mut BTreeSet<String>,
) {
    match module {
        radix_module::kernel::KernelModule::Filesystem => {
            requirements.insert("host:fs".to_owned());
        }
        radix_module::kernel::KernelModule::Process => match verb {
            "argumenta" | "argv" => {
                requirements.insert("host:argv".to_owned());
            }
            "lege" | "scribe" => {
                requirements.insert("host:env".to_owned());
            }
            "sedes" | "muta" => {
                requirements.insert("host:cwd".to_owned());
            }
            "identitas" => {
                requirements.insert("host:pid".to_owned());
            }
            "exi" => {
                requirements.insert("host:exit".to_owned());
            }
            "exsequi" | "genera" => {
                requirements.insert("host:process".to_owned());
            }
            _ => {}
        },
        radix_module::kernel::KernelModule::Random => {
            requirements.insert("host:random".to_owned());
        }
        radix_module::kernel::KernelModule::Console => match verb {
            "dic" => {
                requirements.insert("host:stdout".to_owned());
            }
            "mone" => {
                requirements.insert("host:stderr".to_owned());
            }
            _ => {}
        },
        // TOML parse/serialize is in-process (no host capability).
        radix_module::kernel::KernelModule::Json | radix_module::kernel::KernelModule::Toml => {}
    }
}
