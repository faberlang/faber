//! Bound RoPE scalar and extent validation before encoding any KIR launch.

use super::{
    E_INVALID_ARGS, KernelUnit, ResourceSource, RunnerError, Span, Value, missing_fact,
    resolve_resource_value,
};
use radix_kir_lower::recipes::RopeOperands;

pub fn check_shapes(dim: i64, input: &[u64], table: &[u64]) -> Result<(), String> {
    let dim = u64::try_from(dim).map_err(|_| "rotated dimension must be positive".to_owned())?;
    if dim == 0 || dim % 2 != 0 {
        return Err("rotated dimension must be positive and even".to_owned());
    }
    let width = *input
        .last()
        .ok_or_else(|| "input has no row width".to_owned())?;
    let rows = match input {
        [_] => 1,
        [rows, _] => *rows,
        _ => return Err("input must have rank one or two".to_owned()),
    };
    if dim > width {
        return Err(format!("rotated dimension {dim} exceeds row width {width}"));
    }
    let expected = [rows, dim / 2, 3];
    if table != expected {
        return Err(format!(
            "table extents {table:?} must equal [{}, {}, 3]",
            expected[0], expected[1]
        ));
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "the unit and operands, bound arguments and shapes, and diagnostic span"
)]
pub fn check_launch(
    unit: &KernelUnit,
    operands: &RopeOperands,
    args: &[Value],
    genus_bindings: &[u32],
    sources: Option<&[Option<ResourceSource>]>,
    shapes: &[Vec<u64>],
    span: Span,
) -> Result<(), RunnerError> {
    use radix_kir_lower::recipes::RopeOperand;
    let scalar = |operand: RopeOperand| -> Result<i64, String> {
        match operand {
            RopeOperand::Literal(value) => i64::try_from(value)
                .map_err(|_| "literal scalar exceeds the signed launch ABI".to_owned()),
            RopeOperand::Binding(binding) => {
                let slot = unit
                    .resources
                    .iter()
                    .position(|resource| resource.binding.binding == binding)
                    .ok_or_else(|| format!("scalar binding {binding} is missing"))?;
                match resolve_resource_value(
                    slot,
                    &unit.resources[slot],
                    args,
                    sources,
                    genus_bindings,
                )
                .map(|(_, value)| value)
                {
                    Some(Value::Int(value)) => Ok(value),
                    Some(Value::UInt(value)) => i64::try_from(value)
                        .map_err(|_| "unsigned scalar exceeds the signed launch ABI".to_owned()),
                    _ => Err(format!("scalar binding {binding} is not an integer value")),
                }
            }
        }
    };
    let checked = (|| -> Result<(), String> {
        let _pos = scalar(operands.pos)?;
        let dim = scalar(operands.dim)?;
        let input_slot = unit
            .resources
            .iter()
            .position(|resource| resource.binding.binding == operands.input)
            .ok_or_else(|| "input resource is missing".to_owned())?;
        let table_slot = unit
            .resources
            .iter()
            .position(|resource| resource.binding.binding == operands.table)
            .ok_or_else(|| "table resource is missing".to_owned())?;
        let input = shapes
            .get(input_slot)
            .ok_or_else(|| "input extent is missing".to_owned())?;
        let table = shapes
            .get(table_slot)
            .ok_or_else(|| "table extent is missing".to_owned())?;
        check_shapes(dim, input, table)
    })();
    checked.map_err(|message| {
        let mut error = missing_fact(
            span,
            E_INVALID_ARGS,
            format!("kernel `{}`: {message}", unit.entry),
        );
        error.args.push((
            "shape_issue".to_owned(),
            "rope_invalid_runtime_shape".to_owned(),
        ));
        error.args.push(("kernel".to_owned(), unit.entry.clone()));
        for (name, operand) in [("pos", operands.pos), ("dim", operands.dim)] {
            if let Ok(value) = scalar(operand) {
                error.args.push((name.to_owned(), value.to_string()));
            }
        }
        for (name, binding) in [("input", operands.input), ("table", operands.table)] {
            if let Some(shape) = unit
                .resources
                .iter()
                .position(|resource| resource.binding.binding == binding)
                .and_then(|slot| shapes.get(slot))
            {
                error.args.push((name.to_owned(), format!("{shape:?}")));
            }
        }
        error
    })?;
    Ok(())
}

/// RoPE preserves its input shape even when a scalar precedes that input.
pub fn output_shape(
    unit: &KernelUnit,
    operands: Option<&RopeOperands>,
    shapes: &[Vec<u64>],
    span: Span,
) -> Result<Vec<u64>, RunnerError> {
    operands
        .and_then(|operands| {
            unit.resources
                .iter()
                .position(|resource| resource.binding.binding == operands.input)
        })
        .and_then(|slot| shapes.get(slot))
        .cloned()
        .ok_or_else(|| {
            missing_fact(
                span,
                E_INVALID_ARGS,
                format!(
                    "kernel `{}`: RoPE input shape is not bound before its output",
                    unit.entry
                ),
            )
        })
}

impl super::SessionKernelDispatcher {
    pub fn check_rope_launch(
        &self,
        unit: &KernelUnit,
        args: &[Value],
        genus_bindings: &[u32],
        sources: Option<&[Option<ResourceSource>]>,
        shapes: &[Vec<u64>],
        span: Span,
    ) -> Result<(), RunnerError> {
        if let Some(operands) = self.kir_rope_operands.get(&unit.entry) {
            check_launch(unit, operands, args, genus_bindings, sources, shapes, span)?;
        }
        Ok(())
    }
}
