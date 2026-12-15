//! Host bridge for routed expert contractions.

use super::*;

/// Execute a routed contraction against the original runtime tensor handles.
pub(super) unsafe extern "C" fn tensor_routed_contraction(
    arena: *const Arena,
    bank: i64,
    ids: i64,
    gates: i64,
    x: i64,
    kind: i64,
) -> i64 {
    use radix_runtime_contract::routed_contraction::{
        RoutedPlan, execute_routed_contraction_f32_into, execute_routed_contraction_into,
    };
    // SAFETY: the run's root arena lives for the entire call.
    let arena = unsafe { &*arena };
    let roots = [bank, ids, gates, x];
    let _roots = lift::operand_roots(arena, &roots);
    let tensors = with_bridge(arena, |state| {
        roots.map(|handle| lookup_tensor(arena, state, handle).borrow().clone())
    });
    let [bank, ids, gates, x] = &tensors;
    let plan = RoutedPlan::validate(&bank.shape, &ids.shape, &gates.shape, &x.shape)
        .unwrap_or_else(|err| trap(arena, err));
    let read = |tensor: &TensorValue, index| {
        views::view_logical_value(arena, tensor, index, "routed contraction invalid layout")
    };
    let read_id = |i| match read(ids, i) {
        Value::Int(v) => Some(v),
        Value::UInt(v) => i64::try_from(v).ok(),
        _ => None,
    };
    let storage = match kind {
        device::DENSE_KIND_F32 => {
            let mut out = vec![0.0_f32; plan.tokens * plan.outputs];
            execute_routed_contraction_f32_into(
                &plan,
                &mut out,
                |i| Some(narrow_f64(float(arena, &read(bank, i)))),
                read_id,
                |i| Some(narrow_f64(float(arena, &read(gates, i)))),
                |i| Some(narrow_f64(float(arena, &read(x, i)))),
            )
            .unwrap_or_else(|err| trap(arena, err));
            DenseStorage::F32(out)
        }
        device::DENSE_KIND_F64 => {
            let mut out = vec![0.0_f64; plan.tokens * plan.outputs];
            execute_routed_contraction_into(
                &plan,
                &mut out,
                |i| Some(float(arena, &read(bank, i))),
                read_id,
                |i| Some(float(arena, &read(gates, i))),
                |i| Some(float(arena, &read(x, i))),
            )
            .unwrap_or_else(|err| trap(arena, err));
            DenseStorage::F64(out)
        }
        _ => trap(arena, "routed contraction element type"),
    };
    let shape = vec![ids.shape[0], bank.shape[1]];
    let tensor = TensorValue::try_contiguous_typed(storage, shape)
        .unwrap_or_else(|| trap(arena, "routed contraction result layout is invalid"));
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &roots);
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

fn float(arena: &Arena, value: &Value) -> f64 {
    match value {
        Value::Float(v) => *v,
        _ => trap(arena, "routed contraction element type"),
    }
}
