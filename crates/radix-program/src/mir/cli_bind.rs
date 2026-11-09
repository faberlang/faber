//! Bind the fmir-text runtime CLI section into the lowered program.
//!
//! A package whose entry declares a CLI surface serializes that surface —
//! the entry record's fields and their value types — as the image's CLI
//! section; at run time the raw process arguments must become constants
//! inside the program. This module performs that binding on the merged
//! `MirProgram`: scalar operands are parsed and written into the entry
//! record's construct, and the single rest-list operand replaces the
//! record field's backing array. The image routes (`image.rs`) and the
//! interpreted device route (`routes.rs`) call in right before validation
//! and execution.
//!
//! Inputs: the program, the optional CLI section, the entry function's name,
//! the merged interner (mutated: field and argument strings are interned),
//! the host (queried once for its forwarded arguments), and the path used
//! for diagnostics. Every failure is fail-closed as a diagnostic vector;
//! the only effect outside the handed-in data is that one host argument
//! query.

use super::{
    Diagnostic, FmirTextCliSection, FmirTextCliValueType, HashSet, Host, Interner,
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirConstant, MirFunction,
    MirNamedOperand, MirOperand, MirPlace, MirProgram, MirStatementKind, Path, mir_diag,
};

/// Bind the host's forwarded runtime arguments into the program's CLI entry
/// record.
///
/// `None` section, or a section with no operands, means the package has no
/// runtime CLI surface and the program is returned untouched. Otherwise the
/// operand list must bind: at most one rest text-list operand is
/// allowed, and it consumes every remaining argument; with no rest operand
/// the arguments must match the scalar operand count exactly, and with one
/// they must at least fill the scalars.
///
/// # Errors
/// Returns diagnostics when the host exposes no arguments, when the counts
/// do not bind, when a scalar argument fails to parse as its declared type,
/// or when the entry record cannot be found and patched in the program.
pub(super) fn bind_fmir_text_runtime_cli<H: Host + ?Sized>(
    program: &mut MirProgram,
    cli: Option<&FmirTextCliSection>,
    entry_function: &str,
    interner: &mut Interner,
    host: &H,
    path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    let Some(cli) = cli else {
        return Ok(());
    };
    if cli.root.operand.is_empty() {
        return Ok(());
    }
    let argumenta = host
        .argumenta()
        .map_err(|e| vec![mir_diag(path, e.message)])?;
    let list_count = cli
        .root
        .operand
        .iter()
        .filter(|operand| matches!(operand.ty, FmirTextCliValueType::ListaTextus))
        .count();
    if list_count > 1 {
        return Err(vec![mir_diag(
            path,
            "fmir-text image supports at most one rest textus list operand",
        )]);
    }
    // The list consumes the entire tail, so a scalar after it would have no
    // argument to read and otherwise panic during binding.
    if cli
        .root
        .operand
        .last()
        .is_some_and(|operand| matches!(operand.ty, FmirTextCliValueType::ListaTextus))
        != (list_count == 1)
    {
        return Err(vec![mir_diag(
            path,
            "fmir-text rest textus list operand must be last",
        )]);
    }
    // The rest operand takes everything after the scalars, so the arity
    // rule differs by its presence: exact match without one, floor with one.
    let scalar_count = cli.root.operand.len() - list_count;
    if list_count == 0 {
        if argumenta.len() != scalar_count {
            return Err(vec![mir_diag(
                path,
                format!(
                    "fmir-text image expected {} runtime argument(s), got {}",
                    scalar_count,
                    argumenta.len()
                ),
            )]);
        }
    } else if argumenta.len() < scalar_count {
        return Err(vec![mir_diag(
            path,
            format!(
                "fmir-text image expected at least {scalar_count} runtime argument(s), got {}",
                argumenta.len()
            ),
        )]);
    }
    let mut bindings = Vec::new();
    let mut argument_index = 0;
    // Scalars bind in operand order, one argument each; the rest operand
    // (wherever the planner placed it — last, by contract) takes the tail.
    for operand in &cli.root.operand {
        let name = interner.intern(&operand.field);
        if matches!(operand.ty, FmirTextCliValueType::ListaTextus) {
            let items = argumenta[argument_index..]
                .iter()
                .map(|raw| MirOperand::Constant(MirConstant::String(interner.intern(raw))))
                .collect();
            argument_index = argumenta.len();
            bindings.push(FmirTextCliBinding::List { name, items });
            continue;
        }
        let raw = &argumenta[argument_index];
        argument_index += 1;
        let value = fmir_text_runtime_cli_operand(operand.ty, raw, interner, path)?;
        bindings.push(FmirTextCliBinding::Scalar(MirNamedOperand { name, value }));
    }
    if patch_fmir_text_cli_record(program, cli, entry_function, interner, &bindings) {
        Ok(())
    } else {
        Err(vec![mir_diag(
            path,
            "fmir-text image could not bind runtime CLI record",
        )])
    }
}

/// Parse one raw runtime argument as the scalar operand's declared type.
///
/// text passes through unchanged; integer, float, and boolean values
/// parse as `i64`, `f64`, and `bool` respectively. `ListaTextus` never
/// reaches a scalar slot: a list binds the remaining arguments as a whole,
/// so a list operand here is a malformed section.
///
/// # Errors
/// Returns a diagnostic naming the argument when it does not parse as the
/// declared type, or when a list operand is bound as a scalar.
pub(super) fn fmir_text_runtime_cli_operand(
    ty: FmirTextCliValueType,
    raw: &str,
    interner: &mut Interner,
    path: &Path,
) -> Result<MirOperand, Vec<Diagnostic>> {
    let constant = match ty {
        FmirTextCliValueType::Textus => MirConstant::String(interner.intern(raw)),
        FmirTextCliValueType::Numerus => MirConstant::Int(raw.parse::<i64>().map_err(|_| {
            vec![mir_diag(
                path,
                format!("fmir-text runtime argument `{raw}` is not numerus"),
            )]
        })?),
        FmirTextCliValueType::Fractus => MirConstant::Float(raw.parse::<f64>().map_err(|_| {
            vec![mir_diag(
                path,
                format!("fmir-text runtime argument `{raw}` is not fractus"),
            )]
        })?),
        FmirTextCliValueType::Bivalens => MirConstant::Bool(raw.parse::<bool>().map_err(|_| {
            vec![mir_diag(
                path,
                format!("fmir-text runtime argument `{raw}` is not bivalens"),
            )]
        })?),
        FmirTextCliValueType::ListaTextus => {
            return Err(vec![mir_diag(
                path,
                "fmir-text runtime list operand must bind remaining arguments, not a scalar",
            )]);
        }
    };
    Ok(MirOperand::Constant(constant))
}

/// One bound CLI operand: a parsed scalar value, or the rest list's items.
pub(super) enum FmirTextCliBinding {
    /// A scalar operand with its parsed constant value.
    Scalar(MirNamedOperand),
    /// The rest list operand with the string constants built from every
    /// remaining argument.
    List {
        name: radix_module::lexer::Symbol,
        items: Vec<MirOperand>,
    },
}

impl FmirTextCliBinding {
    /// The operand's field name in the entry record.
    fn name(&self) -> radix_module::lexer::Symbol {
        match self {
            Self::Scalar(field) => field.name,
            Self::List { name, .. } => *name,
        }
    }
}

/// Patch the entry function's CLI record with the bound values.
///
/// Finds the entry function (see [`fmir_text_function_matches_entry`]),
/// then the first record construct whose named field set matches the CLI
/// section's operands — matching is by field names, not by the serialized
/// record type name, whose only role here is marking the section present.
/// Scalar bindings are written straight into the record's fields; list
/// bindings are deferred (see [`patch_fmir_text_cli_record_fields`]) and
/// applied by [`apply_fmir_text_cli_list_patches`].
///
/// Returns whether a record was found and every patch applied; the caller
/// turns `false` into the bind-failure diagnostic.
pub(super) fn patch_fmir_text_cli_record(
    program: &mut MirProgram,
    cli: &FmirTextCliSection,
    entry_function: &str,
    interner: &Interner,
    bindings: &[FmirTextCliBinding],
) -> bool {
    // The serialized record name doubles as the section's presence marker;
    // an empty one means the package declared no CLI record to bind.
    if cli.root.record.is_empty() {
        return false;
    }
    for function in &mut program.functions {
        if !fmir_text_function_matches_entry(function, entry_function, interner) {
            continue;
        }
        let mut list_patches = Vec::new();
        let mut found_record = false;
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                let MirStatementKind::Construct { aggregate, .. } = &mut statement.kind else {
                    continue;
                };
                if !matches!(aggregate.kind, MirAggregateKind::Record) {
                    continue;
                }
                let MirAggregateFields::Named(fields) = &mut aggregate.fields else {
                    continue;
                };
                if patch_fmir_text_cli_record_fields(fields, bindings, &mut list_patches) {
                    // The entry's CLI record is the first construct whose
                    // field set matches; later records are unrelated data.
                    found_record = true;
                    break;
                }
            }
            if found_record {
                break;
            }
        }
        if found_record {
            return apply_fmir_text_cli_list_patches(function, list_patches);
        }
    }
    false
}

/// Whether `function` is the image's entry point.
///
/// `run_entry` names the synthesized entry frame the MIR entry lowering
/// produces (no source identity, no name, no parameters); any other entry
/// name is an explicit function matched by its interned name.
pub(super) fn fmir_text_function_matches_entry(
    function: &MirFunction,
    entry_function: &str,
    interner: &Interner,
) -> bool {
    if entry_function == "run_entry"
        && function.source.is_none()
        && function.name.is_none()
        && function.params.is_empty()
    {
        return true;
    }
    function
        .name
        .is_some_and(|name| interner.resolve(name) == entry_function)
}

/// Write the scalar bindings into the record's fields and collect the list
/// bindings as deferred patches.
///
/// The field set must match the binding set exactly (same names, same
/// count, any order). A list operand's field value is an operand referring
/// to the array constructed elsewhere in the function, so it cannot be
/// rewritten in place; the `(field value, items)` pair is handed back for
/// [`apply_fmir_text_cli_list_patches`] to match against that array
/// construct. Returns whether the field set matched.
pub(super) fn patch_fmir_text_cli_record_fields(
    fields: &mut [MirNamedOperand],
    bindings: &[FmirTextCliBinding],
    list_patches: &mut Vec<(MirOperand, Vec<MirOperand>)>,
) -> bool {
    if fields.len() != bindings.len() {
        return false;
    }
    let field_names = fields
        .iter()
        .map(|field| field.name)
        .collect::<HashSet<_>>();
    let binding_names = bindings
        .iter()
        .map(FmirTextCliBinding::name)
        .collect::<HashSet<_>>();
    if field_names != binding_names {
        return false;
    }
    for binding in bindings {
        let Some(field) = fields.iter_mut().find(|field| field.name == binding.name()) else {
            return false;
        };
        match binding {
            FmirTextCliBinding::Scalar(operand) => {
                field.value = operand.value.clone();
            }
            FmirTextCliBinding::List { items, .. } => {
                list_patches.push((field.value.clone(), items.clone()));
            }
        }
    }
    true
}

/// Replace the deferred list fields' backing arrays with the bound items.
///
/// Each deferred patch records the operand the record field held — the
/// temporary the entry lowering assigned the (empty placeholder) array
/// construct. An array construct whose destination is exactly that
/// temporary gets its items replaced. Returns whether every patch found
/// its construct; an unapplied patch means the program's shape does not
/// match the serialized CLI section.
pub(super) fn apply_fmir_text_cli_list_patches(
    function: &mut MirFunction,
    mut patches: Vec<(MirOperand, Vec<MirOperand>)>,
) -> bool {
    if patches.is_empty() {
        return true;
    }
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            let MirStatementKind::Construct {
                destination,
                aggregate,
            } = &mut statement.kind
            else {
                continue;
            };
            if !matches!(aggregate.kind, MirAggregateKind::Array) {
                continue;
            }
            let MirAggregateFields::Ordered(items) = &mut aggregate.fields else {
                continue;
            };
            let Some(patch_index) = patches.iter().position(|(operand, _)| {
                matches!(
                    operand,
                    MirOperand::Temp(temp) if destination == &MirPlace::temp(*temp)
                )
            }) else {
                continue;
            };
            // Order among the remaining patches no longer matters — every
            // one must find its construct for the binding to succeed — so
            // swap-remove keeps the scan cheap.
            let (_, new_items) = patches.swap_remove(patch_index);
            *items = new_items
                .into_iter()
                .map(MirAggregateItem::Operand)
                .collect();
        }
    }
    patches.is_empty()
}
