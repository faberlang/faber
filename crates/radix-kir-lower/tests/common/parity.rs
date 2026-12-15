//! Recipe migration gate: lower, print, run the independent oracle, run the
//! printed artifact, then compare. Never link this harness into the product.
use radix_kir::printer::{Printed, Printer};
use radix_kir::{Determinism, Program, Target};
use radix_kir_lower::LowerError;
use radix_kir_oracle::{
    Execution, Memory, Value, reduction_within_bound, route_agreement, run, run_reference,
};

#[derive(Clone, Copy)]
pub enum Tolerance {
    Bits,
    Reduction { n: usize, sum_abs: f64 },
    RouteAgreement { sum_abs: f64 },
}

pub struct Output<'a> {
    pub name: &'a str,
    /// One bound per element, or one bound broadcast to every element.
    /// Ignored for exact domains and Deterministic programs: those always
    /// require byte equality, even if a caller asks for a tolerance.
    pub tolerance: &'a [Tolerance],
}

pub struct DeviceResult {
    pub memory: Memory,
    pub execution: Execution,
}

/// `lower` is the recipe/lane entrypoint under migration. The device closure
/// must compile and run `printed`, not the legacy emitter. A refusal from
/// either is an error, not an oracle pass or an interpreter fallback.
pub fn check_lowered(
    lower: impl FnOnce(&Target) -> Result<Program, LowerError>,
    target: &Target,
    printer: &impl Printer,
    inputs: &Memory,
    outputs: &[Output<'_>],
    device: impl FnOnce(&Printed, &Memory) -> Result<DeviceResult, String>,
) -> Result<(), String> {
    let program = lower(target).map_err(|e| format!("lowering refused: {e}"))?;
    check(&program, target, printer, inputs, outputs, device)
}

pub fn check(
    program: &Program,
    target: &Target,
    printer: &impl Printer,
    inputs: &Memory,
    outputs: &[Output<'_>],
    device: impl FnOnce(&Printed, &Memory) -> Result<DeviceResult, String>,
) -> Result<(), String> {
    let artifact = printer
        .print(program, target)
        .map_err(|e| format!("printer refused: {e}"))?;
    if artifact.stages.len() != program.stages.len()
        || artifact
            .stages
            .iter()
            .zip(&program.stages)
            .any(|(a, b)| a.launch != b.launch)
        || artifact.extent_map != program.extent_map
    {
        return Err("printer changed the program's launches or extent map".into());
    }
    let mut exact = inputs.clone();
    let predicted = run(program, &mut exact).map_err(|e| e.to_string())?;
    let mut reference = inputs.clone();
    run_reference(program, &mut reference).map_err(|e| e.to_string())?;
    let got = device(&artifact, inputs)?;
    if got.execution.lanes != predicted.lanes {
        return Err("device executed a different lane count".into());
    }
    if got.execution.fault != predicted.fault {
        return Err(format!(
            "fault mismatch: {:?} != {:?}",
            got.execution.fault, predicted.fault
        ));
    }
    for output in outputs {
        let want = exact
            .buffer(output.name)
            .ok_or_else(|| format!("missing oracle output {}", output.name))?;
        let actual = got
            .memory
            .buffer(output.name)
            .ok_or_else(|| format!("missing device output {}", output.name))?;
        if want.elem() != actual.elem() || want.len() != actual.len() {
            return Err(format!("output shape/type mismatch: {}", output.name));
        }
        if !want.elem().is_float()
            || program.determinism == Determinism::Deterministic
            || matches!(output.tolerance, [Tolerance::Bits])
        {
            if want.bytes() != actual.bytes() {
                return Err(format!("bit mismatch: {}", output.name));
            }
            continue;
        }
        if output.tolerance.len() != 1 && output.tolerance.len() != want.len() {
            return Err(format!("missing per-element tolerance: {}", output.name));
        }
        let refs = reference
            .reference(output.name)
            .ok_or_else(|| format!("missing f64 reference: {}", output.name))?;
        let bytes_per_elem = want.elem().size_bytes() as usize;
        for (index, &expected) in refs.iter().enumerate() {
            let tolerance = output.tolerance[if output.tolerance.len() == 1 {
                0
            } else {
                index
            }];
            if matches!(tolerance, Tolerance::Bits) {
                let start = index * bytes_per_elem;
                let end = start + bytes_per_elem;
                if want.bytes()[start..end] != actual.bytes()[start..end] {
                    return Err(format!("bit mismatch: {}[{index}]", output.name));
                }
                continue;
            }
            let value = actual.read(index as i128).map_err(|e| format!("{e:?}"))?;
            let pass = match (value, tolerance) {
                (Value::F32(value), Tolerance::Reduction { n, sum_abs }) => {
                    reduction_within_bound(value, expected, n, sum_abs)
                }
                (Value::F32(value), Tolerance::RouteAgreement { sum_abs }) => {
                    route_agreement(f64::from(value), expected, sum_abs)
                }
                (Value::F64(value), Tolerance::RouteAgreement { sum_abs }) => {
                    route_agreement(value, expected, sum_abs)
                }
                _ => false,
            };
            if !pass {
                return Err(format!(
                    "oracle bound mismatch: {}[{index}], reference {expected}",
                    output.name
                ));
            }
        }
    }
    Ok(())
}
