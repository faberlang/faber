use super::{
    CodegenError, DefId, ExprEmitter, HirCallArg, HirExpression, Primitive, RustCodegen, Symbol,
    Type, TypeId, type_from_id,
};
use radix_diagnostics::DiagnosticArg;

/// The Rust method and carrier variant for a concrete intrinsic policy.
/// Keeping the mapping together lets call-site carriers and intrinsic dispatch
/// agree on the word domain without accepting a word from the other slot.
pub(super) fn concrete_word_policy(
    slot: radix_hir::WordPolicySlot,
    word: &str,
) -> Option<(&'static str, &'static str)> {
    use radix_hir::WordPolicySlot::{RopeLayout, SoftmaxMask};
    match (slot, word) {
        (RopeLayout, "interleaved") => Some(("rope", "faber::TensorRopeLayout::Interleaved")),
        (RopeLayout, "half") => Some(("rope_half", "faber::TensorRopeLayout::Half")),
        (SoftmaxMask, "full") => Some(("softmax", "faber::TensorSoftmaxMask::Full")),
        (SoftmaxMask, "causal") => Some(("softmax_causal", "faber::TensorSoftmaxMask::Causal")),
        _ => None,
    }
}

/// Rust carrier enum type for a forwarded tensor word-policy parameter.
pub(crate) fn word_policy_rust_type(slot: radix_hir::WordPolicySlot) -> &'static str {
    match slot {
        radix_hir::WordPolicySlot::RopeLayout => "faber::TensorRopeLayout",
        radix_hir::WordPolicySlot::SoftmaxMask => "faber::TensorSoftmaxMask",
    }
}

/// Collision-free, injective Rust parameter identifier for a carried policy parameter.
pub(crate) fn word_policy_param_ident(codegen: &RustCodegen<'_>, param: Symbol) -> String {
    format!("__faber_policy_{}", codegen.resolve_symbol(param))
}

/// A resolved intrinsic policy: either a concrete runtime method or a carried
/// parameter in the enclosing named function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PolicyPick {
    Concrete(&'static str),
    Forwarded(Symbol),
}

fn pick_word_policy<'a>(
    witness: radix_types::GenericWitness,
    slot: radix_hir::WordPolicySlot,
    facts: &[(usize, Symbol, radix_hir::WordPolicySlot)],
    resolve: impl Fn(Symbol) -> &'a str,
) -> Option<PolicyPick> {
    match witness {
        radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(word)) => {
            concrete_word_policy(slot, resolve(word))
                .map(|(method, _)| PolicyPick::Concrete(method))
        }
        radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Param(param))
            if facts
                .iter()
                .any(|(_, name, carried_slot)| *name == param && *carried_slot == slot) =>
        {
            Some(PolicyPick::Forwarded(param))
        }
        _ => None,
    }
}

fn current_word_policy_facts<'a>(
    emitter: &'a ExprEmitter<'_, '_>,
) -> &'a [(usize, Symbol, radix_hir::WordPolicySlot)] {
    emitter
        .codegen
        .current_shape_function()
        .as_ref()
        .map(|(def, _)| emitter.codegen.word_policy_params(*def))
        .unwrap_or_default()
}

fn pick_in_current_function(
    emitter: &ExprEmitter<'_, '_>,
    witness: radix_types::GenericWitness,
    slot: radix_hir::WordPolicySlot,
) -> Option<PolicyPick> {
    let facts = current_word_policy_facts(emitter);
    pick_word_policy(witness, slot, facts, |sym| {
        emitter.codegen.resolve_symbol(sym)
    })
}

/// Specialized clones substitute the canonical policy word directly into
/// `type_args` even when clones share the template's source span.
fn pick_concrete_from_type_args(
    emitter: &ExprEmitter<'_, '_>,
    type_args: &[TypeId],
    slot: radix_hir::WordPolicySlot,
) -> Option<(&'static str, &'static str)> {
    let carried = current_word_policy_facts(emitter);
    for &ty in type_args {
        let Type::Param(symbol) = type_from_id(ty, emitter.types) else {
            continue;
        };
        let Some(word) = radix_types::parse_explicit_policy(emitter.codegen.resolve_symbol(symbol))
        else {
            continue;
        };
        if carried
            .iter()
            .any(|(_, name, _)| emitter.codegen.resolve_symbol(*name) == word)
        {
            continue;
        }
        if let Some(pair) = concrete_word_policy(slot, word) {
            return Some(pair);
        }
    }
    None
}

pub(super) fn tensor_softmax_mask_word(
    emitter: &ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    type_args: &[TypeId],
) -> Result<Option<PolicyPick>, CodegenError> {
    if let Some((method, _)) =
        pick_concrete_from_type_args(emitter, type_args, radix_hir::WordPolicySlot::SoftmaxMask)
    {
        return Ok(Some(PolicyPick::Concrete(method)));
    }
    let binding = emitter
        .types
        .resolved_generic_calls
        .iter()
        .rev()
        .find(|row| row.call_id == Some(call_id))
        .and_then(|row| {
            row.bindings
                .iter()
                .find(|binding| emitter.codegen.resolve_symbol(binding.name) == "mask")
        });
    match binding.map(|binding| binding.witness) {
        None => Ok(None),
        Some(witness) => {
            match pick_in_current_function(emitter, witness, radix_hir::WordPolicySlot::SoftmaxMask)
            {
                Some(pick) => Ok(Some(pick)),
                None => Err(unsupported_policy_argument(
                    "Rust tensor softmax mask policy is not supported",
                )),
            }
        }
    }
}

fn unsupported_policy_argument(message: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![DiagnosticArg::new(
            "issue",
            "rust_tensor_intrinsic_explicit_type_arguments_unsupported",
        )],
    }
}

/// Prepend carrier enum arguments for a callee's forwarded tensor word-policy
/// parameters. Returns `Ok(true)` when at least one argument was emitted.
pub(super) fn write_word_policy_call_args(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    callee_def: Option<DefId>,
    type_args: &[TypeId],
    params: &[(usize, Symbol, radix_hir::WordPolicySlot)],
) -> Result<bool, CodegenError> {
    if params.is_empty() {
        return Ok(false);
    }
    let row = emitter
        .types
        .resolved_generic_calls
        .iter()
        .rev()
        .find(|row| {
            row.call_id == Some(call_id)
                && callee_def.is_none_or(|def| row.callee.is_none_or(|id| id == def))
        });
    let explicit_words: Vec<&str> = type_args
        .iter()
        .filter_map(|ty| {
            let Type::Param(sym) = type_from_id(*ty, emitter.types) else {
                return None;
            };
            radix_types::parse_explicit_policy(emitter.codegen.resolve_symbol(sym))
        })
        .collect();
    let carried = current_word_policy_facts(emitter);
    let mut rendered_args = Vec::with_capacity(params.len());
    for (param_pos, &(index, param_name, slot)) in params.iter().enumerate() {
        let witness = row
            .and_then(|row| row.bindings.get(index))
            .filter(|binding| binding.name == param_name)
            .map(|binding| binding.witness);
        let policy_ordinal = row.map_or(param_pos, |row| {
            row.bindings
                .iter()
                .take(index)
                .filter(|binding| matches!(binding.witness, radix_types::GenericWitness::Policy(_)))
                .count()
        });
        let arg_expr = match witness {
            Some(radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(
                word,
            ))) => concrete_word_policy(slot, emitter.codegen.resolve_symbol(word))
                .map(|(_, variant)| variant.to_owned()),
            Some(radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Param(
                outer,
            ))) => {
                if carried
                    .iter()
                    .any(|(_, name, carried_slot)| *name == outer && *carried_slot == slot)
                {
                    Some(word_policy_param_ident(emitter.codegen, outer))
                } else {
                    explicit_words
                        .get(policy_ordinal)
                        .and_then(|word| concrete_word_policy(slot, word))
                        .map(|(_, variant)| variant.to_owned())
                }
            }
            _ => explicit_words
                .get(policy_ordinal)
                .and_then(|word| concrete_word_policy(slot, word))
                .map(|(_, variant)| variant.to_owned()),
        }
        .ok_or_else(|| {
            unsupported_policy_argument(
                "Rust forwarded tensor word-policy argument is not concrete",
            )
        })?;
        rendered_args.push(arg_expr);
    }
    for (param_pos, arg_expr) in rendered_args.iter().enumerate() {
        if param_pos > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write(arg_expr);
    }
    Ok(true)
}

pub(super) fn generate_tensor_softmax(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    softmax_policy: Option<PolicyPick>,
) -> Result<(), CodegenError> {
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    match softmax_policy {
        Some(PolicyPick::Forwarded(param)) => {
            let ident = word_policy_param_ident(emitter.codegen, param);
            emitter.writer.write("(if ");
            emitter.writer.write(&ident);
            emitter
                .writer
                .write(" == faber::TensorSoftmaxMask::Causal { ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".softmax_causal() } else { ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".softmax() })");
        }
        Some(PolicyPick::Concrete(method)) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".");
            emitter.writer.write(method);
            emitter.writer.write("()");
        }
        None => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".softmax()");
        }
    }
    super::super::conversion_outcome::write_result_exact_err_outcome_at(emitter, mark, None)
}

pub(super) fn generate_tensor_rope(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    elem_ty: TypeId,
    type_args: &[TypeId],
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let [dim, ..] = type_args else {
        return Err(CodegenError {
            message: "tensor RoPE requires exactly one dimension type argument".to_owned(),
            args: Vec::new(),
        });
    };
    let [position, table] = args else {
        return Err(CodegenError {
            message: "tensor RoPE requires a position and table".to_owned(),
            args: Vec::new(),
        });
    };
    let f32_tensor = |type_id: TypeId| {
        let (_, payload) = emitter.types.peel_access_marker(type_id);
        matches!(
            type_from_id(payload, emitter.types),
            Type::Tensor(element, _)
                if matches!(
                    type_from_id(element, emitter.types),
                    Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
                )
        )
    };
    let input_is_f32 = matches!(
        type_from_id(elem_ty, emitter.types),
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
    );
    if !input_is_f32 || !table.expr.ty.is_some_and(f32_tensor) {
        return Err(CodegenError::not_yet(
            "Rust tensor RoPE currently requires f32 input and table tensors",
            vec![DiagnosticArg::new(
                "issue",
                "rust_tensor_rope_non_f32_unsupported",
            )],
        ));
    }

    let pick = if let Some((method, _)) =
        pick_concrete_from_type_args(emitter, type_args, radix_hir::WordPolicySlot::RopeLayout)
    {
        PolicyPick::Concrete(method)
    } else {
        let binding = emitter
            .types
            .resolved_generic_calls
            .iter()
            .rev()
            .find(|row| row.call_id == Some(call_id))
            .and_then(|row| {
                row.bindings
                    .iter()
                    .find(|binding| emitter.codegen.resolve_symbol(binding.name) == "layout")
            });
        match binding.map(|binding| binding.witness) {
            None if type_args.len() == 1 => PolicyPick::Concrete("rope"),
            Some(witness) => match pick_in_current_function(
                emitter,
                witness,
                radix_hir::WordPolicySlot::RopeLayout,
            ) {
                Some(pick) => pick,
                None if matches!(
                    witness,
                    radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(_))
                ) =>
                {
                    return Err(CodegenError {
                        message: "unknown Rust tensor rope layout".to_owned(),
                        args: Vec::new(),
                    });
                }
                None => {
                    return Err(unsupported_policy_argument(
                        "Rust tensor rope layout policy is not concrete",
                    ));
                }
            },
            None => {
                return Err(unsupported_policy_argument(
                    "Rust tensor rope layout policy is not concrete",
                ));
            }
        }
    };
    let dim = super::call_type_arg_to_rust(emitter.codegen, *dim, emitter.types);
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    let write_rope_call =
        |emitter: &mut ExprEmitter<'_, '_>, method: &str| -> Result<(), CodegenError> {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".");
            emitter.writer.write(method);
            emitter.writer.write("(");
            emitter.expr(&position.expr)?;
            emitter.writer.write(", ");
            emitter.writer.write(&dim);
            emitter.writer.write(" as usize, &");
            emitter.expr_unwrapped(&table.expr)?;
            emitter.writer.write(")");
            Ok(())
        };
    match pick {
        PolicyPick::Concrete(method) => write_rope_call(emitter, method)?,
        PolicyPick::Forwarded(param) => {
            let ident = word_policy_param_ident(emitter.codegen, param);
            emitter.writer.write("(if ");
            emitter.writer.write(&ident);
            emitter.writer.write(" == faber::TensorRopeLayout::Half { ");
            write_rope_call(emitter, "rope_half")?;
            emitter.writer.write(" } else { ");
            write_rope_call(emitter, "rope")?;
            emitter.writer.write(" })");
        }
    }
    super::intrinsics::write_tensor_result_outcome(
        emitter,
        mark,
        crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
    )?;
    Ok(true)
}

#[cfg(test)]
#[path = "tensor_policy_test.rs"]
mod tests;
