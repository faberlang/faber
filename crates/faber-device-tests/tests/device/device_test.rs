//! Test-mode facade over `faber_device_runtime::device` mounting CLIF-JIT and
//! hardware integration tests that require `crate::package::clif_device::test_support`.

#[allow(unused_imports)]
pub(crate) use faber_device_runtime::device::*;

#[cfg(all(feature = "device", feature = "device-runtime", feature = "mir-metal"))]
pub(crate) mod kir_print_test_support {
    use crate::package::with_lowered_package_mir;
    use radix::module::codegen::Target as CodegenTarget;
    use radix::module::driver::Config;
    use radix_kir_lower::device_program::DeviceProgramBuildOptions;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;

    pub(crate) fn device_program_build_options() -> DeviceProgramBuildOptions {
        DeviceProgramBuildOptions {
            shared_input_gemv: true,
            resident_transposes: radix_kir_lower::device_program::ResidentTransposePolicy::Fold,
            split_recipes: true,
            pointwise_fusion: Default::default(),
            ..Default::default()
        }
    }

    pub(crate) fn printed_device_text(
        package: &Path,
        target: &radix_kir::Target,
    ) -> Result<String, String> {
        let _metal_emitter = (target.kind == radix_kir::TargetKind::Metal)
            .then(crate::package::device_kernels_metal::replay::enter);
        let config = Config::default().with_target(CodegenTarget::MirStepper);
        with_lowered_package_mir(&config, package, |lowered| {
            let Some((device, _, _, emissions)) = super::device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &device_program_build_options(),
                None,
            )
            .map_err(|diagnostics| {
                format!("{package:?} builds a device program: {diagnostics:?}")
            })?
            else {
                return Err(format!("{package:?} has no device kernels"));
            };
            let emissions: BTreeMap<String, radix_kir_lower::KernelEmission> = device
                .kernels
                .iter()
                .zip(emissions)
                .map(|(unit, emission)| (unit.entry.clone(), emission))
                .collect();
            let device_for_target = super::nominal_device(target)
                .ok_or_else(|| format!("{target:?} has no nominal device"))?;
            let mut sink = super::ModuleSink::default();
            let mut units = super::kir_session_units(
                super::KirProgram {
                    units: &device.kernels,
                    emissions: &emissions,
                    functions: &lowered.validated.program().functions,
                    validation: lowered.validated.validation(),
                    metadata: &lowered.device_function_metadata,
                },
                super::KirSelection {
                    providers_none: false,
                    determinism: radix_kir::Determinism::Bounded,
                    device: device_for_target,
                    spanned: false,
                    gpu_library: None,
                },
                &mut sink,
            )
            .map_err(|error| format!("{package:?} prints for {target:?}: {error}"))?;
            let owned: BTreeSet<String> = device
                .kernels
                .iter()
                .map(|unit| unit.entry.clone())
                .collect();
            super::refuse_unlaunched_kir_owned(&mut units, &device.kernels, &owned);
            if !units.refused.is_empty() {
                return Err(format!(
                    "{package:?} on {target:?} refuses {:?}",
                    units.refused
                ));
            }
            let (modules, _) = sink.finish()?;
            modules
                .iter()
                .map(|module| {
                    std::str::from_utf8(module.source())
                        .map(str::to_owned)
                        .map_err(|error| format!("{package:?}: device text is not UTF-8: {error}"))
                })
                .collect::<Result<Vec<String>, String>>()
                .map(|sources| sources.concat())
        })
        .map_err(|diagnostics| format!("{package:?} lowers: {diagnostics:?}"))?
    }

    pub(crate) fn strip_comments(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                '"' => {
                    out.push(ch);
                    let mut escaped = false;
                    for next in chars.by_ref() {
                        out.push(next);
                        if escaped {
                            escaped = false;
                        } else if next == '\\' {
                            escaped = true;
                        } else if next == '"' {
                            break;
                        }
                    }
                }
                '/' if chars.peek() == Some(&'/') => {
                    for next in chars.by_ref() {
                        if next == '\n' {
                            out.push(next);
                            break;
                        }
                    }
                }
                '/' if chars.peek() == Some(&'*') => {
                    out.push(' ');
                    let mut previous = '\0';
                    for next in chars.by_ref() {
                        if next == '\n' {
                            out.push(next);
                        }
                        if previous == '*' && next == '/' {
                            break;
                        }
                        previous = next;
                    }
                }
                _ => out.push(ch),
            }
        }
        out
    }
}

#[path = "session_dispatch_hub_test.rs"]
pub(crate) mod session_dispatch;

#[path = "."]
pub(crate) mod cpu_engine {
    #[allow(unused_imports)]
    pub(crate) use faber_device_runtime::device::cpu_engine::*;
    #[allow(unused_imports)]
    use faber_device_runtime::device::element::ElementKind;
    #[allow(unused_imports)]
    use faber_device_runtime::radix_device_cpu::native::{self, changed_element_ranges};
    #[allow(unused_imports)]
    use radix::module::lexer::Interner;
    #[allow(unused_imports)]
    use radix_mir_values::Value;
    #[allow(unused_imports)]
    use radix_types::{IndexExpr, Primitive, Type, TypeTable};
    #[allow(unused_imports)]
    use std::rc::Rc;
    #[allow(unused_imports)]
    use std::sync::{Arc, Mutex};
    #[cfg(all(test, feature = "run", feature = "mir-clif"))]
    #[path = "cpu_engine_test.rs"]
    mod tests;
}

#[cfg(all(feature = "device", feature = "device-runtime", feature = "mir-clif"))]
#[path = "."]
pub(crate) mod cpu_kir {
    #[allow(unused_imports)]
    pub(crate) use faber_device_runtime::device::cpu_kir::*;
    #[cfg(test)]
    #[path = "cpu_kir_test.rs"]
    mod cpu_kir_test;
}

#[cfg(all(feature = "device", feature = "device-runtime", feature = "mir-clif"))]
#[path = "."]
pub(crate) mod cpu_kir_lane {
    #[allow(unused_imports)]
    pub(crate) use faber_device_runtime::device::cpu_kir_lane::*;
    #[cfg(test)]
    #[path = "cpu_kir_lane_test.rs"]
    mod cpu_kir_lane_test;
}

#[path = "."]
pub(crate) mod image {
    #[allow(unused_imports)]
    pub(crate) use faber_device_runtime::device::image::*;
    #[allow(unused_imports)]
    use faber_device_runtime::device::session_dispatch::{ELEMENT_COUNT_AXIS, FaultKind};
    #[allow(unused_imports)]
    use faber_device_runtime::device::{ExtentArg, FaultSite};
    #[allow(unused_imports)]
    use radix_kir_lower::device_program::{BufferId, KernelUnit};
    #[allow(unused_imports)]
    use radix_kir_lower::kernel_plan::CollectionKernelPlan;
    #[allow(unused_imports)]
    use radix_mir::{MirFunctionId, MirStructLayout};
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[cfg(test)]
    #[path = "amd_image_test.rs"]
    mod amd_image_test;
    #[cfg(test)]
    #[path = "image_test.rs"]
    mod tests;
}

#[cfg(feature = "mir-clif")]
#[path = "."]
pub(crate) mod native_clif {
    #[allow(unused_imports)]
    pub(crate) use faber_device_runtime::device::native_clif::*;
    #[cfg(all(test, feature = "run", feature = "device-runtime"))]
    #[path = "native_lanes_test.rs"]
    mod native_lanes_test;
}

#[cfg(all(test, feature = "mir-metal"))]
#[path = "kir_lane_gpu_test.rs"]
mod kir_lane_gpu_test;

#[cfg(all(
    test,
    feature = "device",
    feature = "device-runtime",
    feature = "mir-clif"
))]
#[path = "kir_lane_test.rs"]
mod kir_lane_test;

#[cfg(test)]
#[path = "kir_spanned_lane_test.rs"]
mod kir_spanned_lane_test;

#[cfg(all(
    test,
    feature = "run",
    feature = "device",
    feature = "device-runtime",
    feature = "mir-clif",
    feature = "mir-metal",
    target_os = "macos"
))]
#[path = "kir_split_hw_test.rs"]
mod kir_split_hw_test;

#[cfg(all(
    test,
    feature = "run",
    feature = "device-runtime",
    feature = "mir-clif"
))]
#[path = "single_lane_kir_test.rs"]
mod single_lane_kir_test;

#[cfg(all(test, feature = "device", feature = "device-runtime"))]
#[path = "three_sums_shape_test.rs"]
mod three_sums_shape_test;

#[cfg(all(
    test,
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif"
))]
#[path = "unchecked_tier_hw_test.rs"]
mod unchecked_tier_hw_test;

#[cfg(all(test, feature = "run"))]
#[path = "companion_fold_pair_test.rs"]
mod companion_fold_pair_test;

#[cfg(test)]
#[path = "route_agreement_test.rs"]
mod route_agreement_test;

#[cfg(test)]
#[path = "training_backward_lowering_test.rs"]
mod training_backward_lowering_test;

#[cfg(test)]
#[path = "elementary_math_test.rs"]
mod elementary_math_test;

#[cfg(all(
    test,
    feature = "run",
    feature = "device-runtime",
    feature = "mir-clif"
))]
#[path = "device_metal_case_test.rs"]
mod device_metal_case_test;

#[cfg(all(
    test,
    feature = "run",
    feature = "device",
    feature = "device-runtime",
    feature = "mir-clif",
    feature = "mir-metal"
))]
#[path = "rank5_lane_view_test.rs"]
mod rank5_lane_view_test;

#[cfg(all(
    test,
    feature = "run",
    feature = "device",
    feature = "device-runtime",
    feature = "mir-clif",
    feature = "mir-metal"
))]
#[path = "track7_metal_qualification_test.rs"]
mod track7_metal_qualification_test;
