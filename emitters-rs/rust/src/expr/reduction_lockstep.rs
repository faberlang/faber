//! Lockstep range reductions for Rust: `reduce via sum from 1 … 3 with 10 … 12`.
//!
//! Every axis is a written range. The head evaluates each axis once, in
//! source order — start, end, then a step that traps `RangeStep` when
//! nonpositive, whatever another axis holds — and computes its member count
//! in the exact carrier the `itera` lockstep walker uses. The counts must
//! agree (`Lockstep`), so an empty implied-zero axis makes the whole fold the
//! operator's identity. One shared index then derives every binder from its
//! axis, the term folds per member, and the result leaves through the same
//! store policy as the one-range reduction.
use super::ExprEmitter;
use super::big_integer_int::is_inf_type;
use super::control::{
    integer_carrier_for_type, range_uses_wide_carrier, write_range_extent_lets_with_emitter,
    write_wide_lockstep_length, write_wide_range_extent_lets,
};
use super::exact_int;
use super::reduction::{result_store_width, term_body, write_term};
use super::trap_form::{self, TrapKind};
use crate::scratch::Scratch;
use crate::type_shape::{optional_value_type, type_from_id};
use crate::types::type_to_rust;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::{
    EXACT_ADD, EXACT_ADD_WIDE, EXACT_FIT, EXACT_MUL, EXACT_MUL_WIDE,
};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirRangeKind, HirReductionOp as Op};
use radix_types::{Type, TypeId};

const SCALARS: [&str; 13] = [
    "i8", "i16", "i32", "i64", "isize", "u8", "u16", "u32", "u64", "usize", "f32", "f64", "bool",
];

fn refusal() -> CodegenError {
    CodegenError::not_yet(
        "lockstep reductions are not lowered for the rust target",
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_reduction_lockstep_unsupported",
        )],
    )
}

/// The Rust carrier type of an axis's binder: its declared type, or the
/// range's own element when no binding declares one.
fn binder_type(
    emitter: &ExprEmitter<'_, '_>,
    binding: Option<DefId>,
    source: &HirExpression,
) -> Option<TypeId> {
    if let Some(ty) = binding.and_then(|def| emitter.codegen.binding_type(def)) {
        return Some(ty);
    }
    match type_from_id(source.ty?, emitter.types) {
        Type::Range(bound, _) => Some(bound),
        _ => None,
    }
}

/// One written range of the head and the binder it feeds.
struct Axis<'a> {
    source: &'a HirExpression,
    /// `None` only for the primary axis of a bodyless reduction.
    binding: Option<(DefId, radix_lexer::Symbol)>,
    /// Hygiene key of the axis's extent temporaries.
    key: u32,
}

/// Emit a lockstep range reduction as a Rust block expression.
///
/// `wide` keeps an exact integer accumulator raw for the exact-integer
/// consumer path, exactly as the one-range reduction does.
pub(super) fn generate_lockstep_reduction_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    wide: bool,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Reduction {
        op,
        source,
        lockstep,
        coordinates,
        walk_coordinates,
        group,
        filum,
        binding,
        filter,
        body,
        identity,
        mutable,
        prelude,
        raw_binding,
        ..
    } = &expr.kind
    else {
        return Err(refusal());
    };
    let op = *op;
    let is_pick = matches!(op, Op::Max | Op::Min | Op::First);
    let is_range = |expr: &HirExpression| matches!(expr.kind, HirExpressionKind::Range { .. });
    let admitted = matches!(
        op,
        Op::Sum | Op::Product | Op::Max | Op::Min | Op::Count | Op::All | Op::Any | Op::First
    ) && is_range(source)
        && lockstep
            .iter()
            .all(|extra| is_range(&extra.source) && extra.raw_binding.is_none())
        && coordinates.is_empty()
        && walk_coordinates.is_empty()
        && group.is_none()
        && filum.is_none()
        && identity.is_none()
        && !*mutable
        && prelude.is_empty()
        && raw_binding.is_none()
        && body.is_some() == binding.is_some();
    let (Some(result_ty), Some(source_ty)) = (expr.ty, source.ty) else {
        return Err(refusal());
    };
    if !admitted {
        return Err(refusal());
    }
    let Type::Range(element, _) = type_from_id(source_ty, emitter.types) else {
        return Err(refusal());
    };
    let term = match body {
        Some(body) => Some(term_body(body).ok_or_else(refusal)?),
        None => None,
    };
    let optional = optional_value_type(result_ty, emitter.types).is_some();
    let acc_ty = if op == Op::First {
        element
    } else {
        optional_value_type(result_ty, emitter.types).unwrap_or(result_ty)
    };
    let acc_rust = type_to_rust(emitter.codegen, acc_ty, emitter.types);
    // Inferred wide range terms keep a wide fold (a wide extremum only
    // compares and selects); other wide families refuse.
    let wide_range_acc = acc_rust == "i128" && matches!(op, Op::Sum | Op::Product);
    if !SCALARS.contains(&acc_rust.as_str())
        && !wide_range_acc
        && !(acc_rust == "i128" && matches!(op, Op::Min | Op::Max))
    {
        return Err(refusal());
    }
    let is_float = acc_rust.starts_with('f');
    let is_exact_int = wide_range_acc
        || matches!(
            acc_rust.as_str(),
            "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"
        );
    let exact_fold = matches!(op, Op::Sum | Op::Product) && is_exact_int;

    let mut axes: Vec<Axis<'_>> = Vec::with_capacity(lockstep.len() + 1);
    axes.push(Axis {
        source,
        binding: *binding,
        key: binding.map_or(source.id.0, |(def, _)| def.0),
    });
    for extra in lockstep {
        axes.push(Axis {
            source: &extra.source,
            binding: Some(extra.binding),
            key: extra.binding.0.0,
        });
    }
    // Start, end, step, exclusivity and the direction of one axis.
    fn extents(
        source: &HirExpression,
    ) -> Option<(
        &HirExpression,
        &HirExpression,
        Option<&HirExpression>,
        HirRangeKind,
        bool,
    )> {
        match &source.kind {
            HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                descending,
                ..
            } => Some((start, end, step.as_deref(), *kind, *descending)),
            _ => None,
        }
    }
    // Full-width bounds walk in the exact carrier; the ordinary walker's
    // `i64` endpoints otherwise, as the `itera` lockstep walker chooses.
    let wide_walk = axes
        .iter()
        .any(|axis| range_uses_wide_carrier(emitter, axis.source));

    emitter.writer.write("({ ");
    for axis in &axes {
        let Some((start, end, step, kind, descending)) = extents(axis.source) else {
            return Err(refusal());
        };
        if wide_walk {
            write_wide_range_extent_lets(emitter, axis.key, start, end, step, descending, kind)?;
        } else {
            write_range_extent_lets_with_emitter(
                emitter, axis.key, start, end, step, descending, kind,
            )?;
        }
        emitter.writer.write("; ");
    }
    let mut lengths: Vec<String> = Vec::with_capacity(axes.len());
    for axis in &axes {
        let Some((_, _, _, kind, descending)) = extents(axis.source) else {
            return Err(refusal());
        };
        let inclusive = descending || kind == HirRangeKind::Inclusive;
        let (s, e, d) = (
            emitter.codegen.temp_name('s', axis.key),
            emitter.codegen.temp_name('e', axis.key),
            emitter.codegen.temp_name('d', axis.key),
        );
        let len = emitter.codegen.temp_name('w', axis.key);
        if wide_walk {
            write_wide_lockstep_length(emitter, &len, &s, &e, &d, inclusive);
        } else {
            // The direction is decided per axis; the count is exact in `i128`.
            emitter.writer.write(&format!(
                "let {len}: i128 = if ({d} > 0 && {s} <= {e}) || ({d} < 0 && {s} >= {e}) {{ let distance = (({e} as i128) - ({s} as i128)).abs(); if {inclusive} {{ distance / ({d} as i128).abs() + 1 }} else {{ (distance + ({d} as i128).abs() - 1) / ({d} as i128).abs() }} }} else {{ 0 }}; "
            ));
        }
        lengths.push(len);
    }
    // Every step is validated above; only then must the counts agree.
    for other in lengths.iter().skip(1) {
        emitter.writer.write(&trap_form::require(
            &format!("{} == {other}", lengths[0]),
            TrapKind::Lockstep,
        ));
        emitter.writer.write("; ");
    }

    let acc = emitter.codegen.scratch(Scratch::ReduceAcc);
    let seen = emitter.codegen.scratch(Scratch::ReduceSeen);
    let elem = emitter.codegen.scratch(Scratch::ReduceElement);
    let value = emitter.codegen.scratch(Scratch::ReduceTerm);
    let zero = if is_float { "0.0" } else { "0" };
    let one = if is_float { "1.0" } else { "1" };
    let fold_identity = if op == Op::Product { one } else { zero };
    match op {
        Op::Sum | Op::Product if exact_fold => emitter
            .writer
            .write(&format!("let mut {acc}: i128 = {fold_identity}; ")),
        Op::Sum => emitter
            .writer
            .write(&format!("let mut {acc}: {acc_rust} = {zero}; ")),
        Op::Product => emitter
            .writer
            .write(&format!("let mut {acc}: {acc_rust} = {one}; ")),
        Op::Count => emitter.writer.write(&format!("let mut {acc}: i64 = 0; ")),
        Op::All => emitter.writer.write(&format!("let mut {acc} = true; ")),
        Op::Any => emitter.writer.write(&format!("let mut {acc} = false; ")),
        _ => emitter
            .writer
            .write(&format!("let mut {acc}: {acc_rust} = Default::default(); ")),
    }
    if is_pick {
        emitter.writer.write(&format!("let mut {seen} = false; "));
    }

    let seed = axes[0].key;
    let index = emitter.codegen.temp_name('i', seed);
    let current = emitter.codegen.temp_name('j', seed);
    if wide_walk {
        emitter.writer.write(&format!(
            "let mut {index} = faber::Magnus::zero(); while {index} < {} {{ let {current} = {index}; {index} = &{current} + &faber::Magnus::one(); ",
            lengths[0]
        ));
    } else {
        emitter
            .writer
            .write(&format!("for {index} in 0..{} {{ ", lengths[0]));
    }
    // A bodyless primary axis still yields its member as the selected element.
    let primary_name = binding
        .map(|(def, _)| emitter.codegen.resolve_def(def).to_owned())
        .or_else(|| term.is_none().then(|| elem.clone()));
    for axis in &axes {
        let (target, source) = match axis.binding {
            Some((def, _)) => (emitter.codegen.resolve_def(def).to_owned(), axis.source),
            None if std::ptr::eq(axis.source, source.as_ref()) => match &primary_name {
                Some(name) => (name.clone(), axis.source),
                None => continue,
            },
            None => continue,
        };
        let (s, d) = (
            emitter.codegen.temp_name('s', axis.key),
            emitter.codegen.temp_name('d', axis.key),
        );
        let ty = binder_type(emitter, axis.binding.map(|(def, _)| def), source);
        let inf = ty.is_some_and(|ty| is_inf_type(emitter.types, ty));
        emitter.writer.write(&format!("let {target} = "));
        if wide_walk {
            emitter
                .writer
                .write(&format!("(&{s} + &(&{current} * &{d}))"));
            if !inf {
                let carrier = ty
                    .and_then(|ty| integer_carrier_for_type(emitter, ty))
                    .unwrap_or("i64");
                let conversion = if carrier.starts_with('u') {
                    "to_u128"
                } else {
                    "to_i128"
                };
                emitter
                    .writer
                    .write(&format!(".{conversion}().unwrap() as {carrier}"));
            }
        } else {
            if inf {
                emitter.writer.write("faber::Magnus::from_i64(");
            }
            emitter
                .writer
                .write(&format!("(({s} as i128) + {index} * ({d} as i128)) as i64"));
            if inf {
                emitter.writer.write(")");
            } else if let Some(carrier) = ty.and_then(|ty| integer_carrier_for_type(emitter, ty)) {
                emitter.writer.write(&format!(" as {carrier}"));
            }
        }
        emitter.writer.write("; ");
    }
    if let Some(filter) = filter {
        emitter.writer.write("if !(");
        emitter.expr(filter)?;
        emitter.writer.write(") { continue; } ");
    }
    emitter.writer.write(&format!("let {value} = "));
    match (&term, &primary_name) {
        (Some(term), _) => write_term(emitter, term)?,
        (None, _) if matches!(op, Op::First | Op::Count) => emitter.writer.write("true"),
        (None, Some(name)) => emitter.writer.write(name),
        (None, None) => return Err(refusal()),
    }
    emitter.writer.write("; ");
    match op {
        Op::Param(_) | Op::ArgMax | Op::ArgMin => return Err(refusal()),
        Op::Sum | Op::Product if exact_fold => {
            let item = match (op, wide_range_acc) {
                (Op::Sum, true) => &EXACT_ADD_WIDE,
                (Op::Sum, false) => &EXACT_ADD,
                (_, true) => &EXACT_MUL_WIDE,
                (_, false) => &EXACT_MUL,
            };
            let fold = exact_int::helper(item)?;
            emitter
                .writer
                .write(&format!("{acc} = {fold}({acc}, ({value}) as i128); "));
        }
        Op::Sum => emitter.writer.write(&format!("{acc} += {value}; ")),
        Op::Product => emitter.writer.write(&format!("{acc} *= {value}; ")),
        Op::Count => emitter
            .writer
            .write(&format!("if {value} {{ {acc} += 1; }} ")),
        Op::All => emitter
            .writer
            .write(&format!("if !{value} {{ {acc} = false; }} ")),
        Op::Any => emitter
            .writer
            .write(&format!("if {value} {{ {acc} = true; }} ")),
        Op::First => {
            let Some(selected) = &primary_name else {
                return Err(refusal());
            };
            emitter.writer.write(&format!(
                "if !{seen} && {value} {{ {acc} = {selected}; {seen} = true; }} "
            ));
        }
        Op::Max | Op::Min => {
            let cmp = if op == Op::Max { ">" } else { "<" };
            let nan = if is_float {
                format!(" || ({acc}.is_nan() && !{value}.is_nan())")
            } else {
                String::new()
            };
            emitter.writer.write(&format!(
                "if !{seen} || {value} {cmp} {acc}{nan} {{ {acc} = {value}; {seen} = true; }} "
            ));
        }
    }
    emitter.writer.write("} ");

    let result = if exact_fold && !wide {
        let fit = exact_int::helper(&EXACT_FIT)?;
        format!("{fit}::<{acc_rust}>({acc})")
    } else {
        acc.clone()
    };
    // A count lives in an `i64` carrier: a narrower declared result applies
    // its width limit once, through the checked conversion.
    let result = if op == Op::Count {
        match result_store_width(emitter, result_ty) {
            Some(width) if width != "i64" => {
                let fit = exact_int::helper(&EXACT_FIT)?;
                format!("{fit}::<{width}>(({result}) as i128)")
            }
            _ => result,
        }
    } else {
        result
    };
    let result = match optional_value_type(result_ty, emitter.types) {
        Some(payload) if op == Op::First => {
            let payload_rust = type_to_rust(emitter.codegen, payload, emitter.types);
            if payload_rust == acc_rust {
                result
            } else {
                format!("({result}) as {payload_rust}")
            }
        }
        _ => result,
    };
    if is_pick && optional {
        emitter.writer.write(&format!(
            "if !{seen} {{ None }} else {{ Some({result}) }} }})"
        ));
    } else {
        emitter.writer.write(&format!("{result} }})"));
    }
    Ok(())
}
