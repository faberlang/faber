use super::*;

pub(super) fn kernel_range_expr(v: &KernelRangeExprWire) -> Result<Sexp, HirArtifactError> {
    Ok(match v {
        KernelRangeExprWire::Constant(n) => node("const", [encode_i128(*n)]),
        KernelRangeExprWire::Shape(id) => node("shape", [encode_u64(u64::from(id.0))]),
        KernelRangeExprWire::Add(lhs, rhs) => {
            node("add", [kernel_range_expr(lhs)?, kernel_range_expr(rhs)?])
        }
        KernelRangeExprWire::Subtract(lhs, rhs) => node(
            "subtract",
            [kernel_range_expr(lhs)?, kernel_range_expr(rhs)?],
        ),
        KernelRangeExprWire::Multiply(lhs, rhs) => node(
            "multiply",
            [kernel_range_expr(lhs)?, kernel_range_expr(rhs)?],
        ),
        KernelRangeExprWire::FloorDivide(lhs, rhs) => node(
            "floor-divide",
            [kernel_range_expr(lhs)?, kernel_range_expr(rhs)?],
        ),
        KernelRangeExprWire::Minimum(lhs, rhs) => node(
            "minimum",
            [kernel_range_expr(lhs)?, kernel_range_expr(rhs)?],
        ),
        KernelRangeExprWire::Maximum(lhs, rhs) => node(
            "maximum",
            [kernel_range_expr(lhs)?, kernel_range_expr(rhs)?],
        ),
        KernelRangeExprWire::Parameter(def_id) => node("param", [encode_def_id(*def_id)?]),
    })
}

pub(super) fn read_kernel_range_expr(v: &Sexp) -> Result<KernelRangeExprWire, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "const" | "shape" | "param" => 1,
        "add" | "subtract" | "multiply" | "floor-divide" | "minimum" | "maximum" => 2,
        _ => return Err(invalid("unknown node variant")),
    };
    if rest.len() != expected {
        return Err(invalid("node arity mismatch"));
    }
    Ok(match tag {
        "const" => KernelRangeExprWire::Constant(decode_i128(&rest[0])?),
        "shape" => KernelRangeExprWire::Shape(IndexId(index_number(&rest[0])?)),
        "add" => KernelRangeExprWire::Add(
            Box::new(read_kernel_range_expr(&rest[0])?),
            Box::new(read_kernel_range_expr(&rest[1])?),
        ),
        "subtract" => KernelRangeExprWire::Subtract(
            Box::new(read_kernel_range_expr(&rest[0])?),
            Box::new(read_kernel_range_expr(&rest[1])?),
        ),
        "multiply" => KernelRangeExprWire::Multiply(
            Box::new(read_kernel_range_expr(&rest[0])?),
            Box::new(read_kernel_range_expr(&rest[1])?),
        ),
        "floor-divide" => KernelRangeExprWire::FloorDivide(
            Box::new(read_kernel_range_expr(&rest[0])?),
            Box::new(read_kernel_range_expr(&rest[1])?),
        ),
        "minimum" => KernelRangeExprWire::Minimum(
            Box::new(read_kernel_range_expr(&rest[0])?),
            Box::new(read_kernel_range_expr(&rest[1])?),
        ),
        "maximum" => KernelRangeExprWire::Maximum(
            Box::new(read_kernel_range_expr(&rest[0])?),
            Box::new(read_kernel_range_expr(&rest[1])?),
        ),
        "param" => KernelRangeExprWire::Parameter(decode_def_id(&rest[0])?),
        _ => return Err(invalid("unknown kernel range expression")),
    })
}

pub(super) fn kernel_value_range(v: &KernelValueRangeWire) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "range",
        [
            kernel_range_expr(&v.minimum)?,
            kernel_range_expr(&v.maximum)?,
        ],
    ))
}

pub(super) fn read_kernel_value_range(v: &Sexp) -> Result<KernelValueRangeWire, HirArtifactError> {
    let args = children(v, "range", 2)?;
    Ok(KernelValueRangeWire {
        minimum: read_kernel_range_expr(&args[0])?,
        maximum: read_kernel_range_expr(&args[1])?,
    })
}

pub(super) fn kernel_failure(v: &KernelRequirementFailureWire) -> Result<Sexp, HirArtifactError> {
    Ok(match v {
        KernelRequirementFailureWire::RecursiveCall => node("recursive-call", []),
        KernelRequirementFailureWire::CalleeNotAdmitted { callee } => {
            node("callee-not-admitted", [encode_def_id(*callee)?])
        }
        KernelRequirementFailureWire::UnsupportedIntegerWidth { span, width } => node(
            "unsupported-int-width",
            [encode_span(*span), encode_numeric_width(*width)],
        ),
        KernelRequirementFailureWire::UnsupportedFloatWidth { span, width } => node(
            "unsupported-float-width",
            [encode_span(*span), encode_numeric_width(*width)],
        ),
        KernelRequirementFailureWire::IntermediateOutOfRange { span, range } => node(
            "intermediate-out-of-range",
            [encode_span(*span), kernel_value_range(range)?],
        ),
        KernelRequirementFailureWire::StoreOutOfRange { span, range } => node(
            "store-out-of-range",
            [encode_span(*span), kernel_value_range(range)?],
        ),
        KernelRequirementFailureWire::UnsupportedIntegerRange { span } => {
            node("unsupported-int-range", [encode_span(*span)])
        }
        KernelRequirementFailureWire::DivideByZeroPossible { span } => {
            node("divide-by-zero-possible", [encode_span(*span)])
        }
        KernelRequirementFailureWire::NegativeShiftCountPossible { span } => {
            node("negative-shift-count-possible", [encode_span(*span)])
        }
        KernelRequirementFailureWire::TensorEdgePolicyDeferred { span } => {
            node("edge-policy-deferred", [encode_span(*span)])
        }
        KernelRequirementFailureWire::CheckedStoreLoweringUnsupported { span, width } => node(
            "checked-store-lowering-unsupported",
            [encode_span(*span), encode_numeric_width(*width)],
        ),
        KernelRequirementFailureWire::SaturatingLoweringDeferred { span, width } => node(
            "saturating-lowering-deferred",
            [encode_span(*span), encode_numeric_width(*width)],
        ),
    })
}

pub(super) fn read_kernel_failure(
    v: &Sexp,
) -> Result<KernelRequirementFailureWire, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "recursive-call" => 0,
        "callee-not-admitted"
        | "unsupported-int-range"
        | "divide-by-zero-possible"
        | "negative-shift-count-possible"
        | "edge-policy-deferred" => 1,
        "unsupported-int-width"
        | "unsupported-float-width"
        | "intermediate-out-of-range"
        | "store-out-of-range"
        | "checked-store-lowering-unsupported"
        | "saturating-lowering-deferred" => 2,
        _ => return Err(invalid("unknown node variant")),
    };
    if rest.len() != expected {
        return Err(invalid("node arity mismatch"));
    }
    Ok(match tag {
        "recursive-call" => KernelRequirementFailureWire::RecursiveCall,
        "callee-not-admitted" => KernelRequirementFailureWire::CalleeNotAdmitted {
            callee: decode_def_id(&rest[0])?,
        },
        "unsupported-int-width" => KernelRequirementFailureWire::UnsupportedIntegerWidth {
            span: decode_span(&rest[0])?,
            width: decode_numeric_width(&rest[1])?,
        },
        "unsupported-float-width" => KernelRequirementFailureWire::UnsupportedFloatWidth {
            span: decode_span(&rest[0])?,
            width: decode_numeric_width(&rest[1])?,
        },
        "intermediate-out-of-range" => KernelRequirementFailureWire::IntermediateOutOfRange {
            span: decode_span(&rest[0])?,
            range: read_kernel_value_range(&rest[1])?,
        },
        "store-out-of-range" => KernelRequirementFailureWire::StoreOutOfRange {
            span: decode_span(&rest[0])?,
            range: read_kernel_value_range(&rest[1])?,
        },
        "unsupported-int-range" => KernelRequirementFailureWire::UnsupportedIntegerRange {
            span: decode_span(&rest[0])?,
        },
        "divide-by-zero-possible" => KernelRequirementFailureWire::DivideByZeroPossible {
            span: decode_span(&rest[0])?,
        },
        "negative-shift-count-possible" => {
            KernelRequirementFailureWire::NegativeShiftCountPossible {
                span: decode_span(&rest[0])?,
            }
        }
        "edge-policy-deferred" => KernelRequirementFailureWire::TensorEdgePolicyDeferred {
            span: decode_span(&rest[0])?,
        },
        "checked-store-lowering-unsupported" => {
            KernelRequirementFailureWire::CheckedStoreLoweringUnsupported {
                span: decode_span(&rest[0])?,
                width: decode_numeric_width(&rest[1])?,
            }
        }
        "saturating-lowering-deferred" => {
            KernelRequirementFailureWire::SaturatingLoweringDeferred {
                span: decode_span(&rest[0])?,
                width: decode_numeric_width(&rest[1])?,
            }
        }
        _ => return Err(invalid("unknown kernel failure")),
    })
}

/// Target-neutral wide-intermediate fact carried by canonical `(facts ...)`
/// kernel nodes in schema-169 S-expression payloads.
///
/// WHY: this record is intentionally NOT reachable from `HirArtifact`, keeping
/// `wire_shape_hash()` and `SCHEMA_VERSION` unchanged while allowing
/// target-neutral serialization without hardcoded `mir-amd`/`mir-metal` rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelWideIntermediateWire {
    /// Source byte span of the intermediate expression.
    pub span: radix_lexer::Span,
    /// Minimum 64-bit lane (`I64` or `U64`) holding the intermediate's range.
    pub width: NumericWidth,
    /// Whether the expression's own type is already that 64-bit lane.
    pub native: bool,
}

/// Target-neutral kernel requirement facts decoded from canonical `(facts ...)`
/// kernel nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelNeutralFactsWire {
    /// Kernel function or method definition in the enclosing module.
    pub def_id: DefId,
    /// Resolved source name.
    pub name: String,
    /// Whether this kernel or a transitive kernel callee sits on a call cycle.
    pub recursive: bool,
    /// Direct and transitive kernel callees.
    pub callees: Vec<DefId>,
    /// Numeric carrier and store-policy requirements.
    pub widths: Vec<KernelWidthRequirementWire>,
    /// Launch-time extent obligations.
    pub extent_conditions: Vec<KernelExtentConditionWire>,
    /// Unproven stores requiring guarded lowering.
    pub trapping_stores: Vec<KernelTrappingStoreWire>,
    /// Target-independent refusal reasons.
    pub failures: Vec<KernelRequirementFailureWire>,
    /// Out-of-envelope integer intermediates whose admission depends on target
    /// wide-value support.
    pub wide_intermediates: Vec<KernelWideIntermediateWire>,
    /// Integer intermediates carried in 64 bits, by expression `HirId`.
    pub carried_intermediates: Vec<radix_hir::HirId>,
}

fn is_neutral_failure_wire(failure: &KernelRequirementFailureWire) -> bool {
    matches!(
        failure,
        KernelRequirementFailureWire::IntermediateOutOfRange { .. }
            | KernelRequirementFailureWire::StoreOutOfRange { .. }
            | KernelRequirementFailureWire::UnsupportedIntegerRange { .. }
            | KernelRequirementFailureWire::DivideByZeroPossible { .. }
            | KernelRequirementFailureWire::NegativeShiftCountPossible { .. }
            | KernelRequirementFailureWire::TensorEdgePolicyDeferred { .. }
    )
}

fn wire_supports_integer_width(
    supports_wide: bool,
    supports_wrapping: bool,
    width: &KernelWidthRequirementWire,
) -> bool {
    if width.primitive != KernelPrimitiveWire::Numerus {
        return true;
    }
    let narrow_integer = matches!(
        width.width,
        NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
    ) || (width.width.is_non_native_int()
        && width.width.int_bit_width().is_some_and(|bits| bits <= 32));
    let wide_integer = supports_wide
        && (matches!(width.width, NumericWidth::I64 | NumericWidth::U64)
            || (width.width.is_non_native_int()
                && width.width.int_bit_width().is_some_and(|bits| bits > 32)));
    let integer_width = narrow_integer || wide_integer;
    match width.policy {
        KernelNumericPolicyWire::Exact => {
            integer_width || (supports_wide && width.width == NumericWidth::D64)
        }
        KernelNumericPolicyWire::Saturating | KernelNumericPolicyWire::SaturatingRanged => {
            integer_width
        }
        KernelNumericPolicyWire::Wrapping => supports_wrapping && integer_width,
        KernelNumericPolicyWire::PolicyFloat => false,
    }
}

fn extract_neutral_wire_facts(kernel: &KernelRequirementWire) -> KernelNeutralFactsWire {
    let Some(first) = kernel.target_reports.first() else {
        return KernelNeutralFactsWire {
            def_id: kernel.def_id,
            name: kernel.name.clone(),
            recursive: false,
            callees: Vec::new(),
            widths: Vec::new(),
            extent_conditions: Vec::new(),
            trapping_stores: Vec::new(),
            failures: Vec::new(),
            wide_intermediates: Vec::new(),
            carried_intermediates: kernel.carried_intermediates.clone(),
        };
    };
    let recursive = kernel.target_reports.iter().any(|row| row.recursive);
    let widths = first.widths.clone();
    let mut failures = Vec::new();
    for failure in &first.failures {
        if is_neutral_failure_wire(failure) && !failures.contains(failure) {
            failures.push(failure.clone());
        }
    }
    let width_failures_for = |supports_wide: bool, supports_wrapping: bool| {
        widths
            .iter()
            .filter(|req| {
                req.primitive == KernelPrimitiveWire::Numerus
                    && !wire_supports_integer_width(supports_wide, supports_wrapping, req)
            })
            .map(|req| (req.span, req.width))
            .collect::<Vec<_>>()
    };
    let unexplained_wide =
        |row: &KernelTargetRequirementWire, supports_wide: bool, supports_wrapping: bool| {
            let from_widths = width_failures_for(supports_wide, supports_wrapping);
            row.failures
                .iter()
                .filter_map(|failure| match failure {
                    KernelRequirementFailureWire::UnsupportedIntegerWidth { span, width }
                        if !from_widths.contains(&(*span, *width)) =>
                    {
                        Some((*span, *width))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
    let amd_row = kernel
        .target_reports
        .iter()
        .find(|row| row.target == KernelTargetWire::MirAmd);
    let metal_row = kernel
        .target_reports
        .iter()
        .find(|row| row.target == KernelTargetWire::MirMetal);
    let metal_unexplained = metal_row
        .map(|row| unexplained_wide(row, true, true))
        .unwrap_or_default();
    let mut wide_intermediates = Vec::new();
    if let Some(amd) = amd_row {
        for (span, width) in unexplained_wide(amd, false, false) {
            let native = !metal_unexplained.contains(&(span, width));
            let entry = KernelWideIntermediateWire {
                span,
                width,
                native,
            };
            if !wide_intermediates.contains(&entry) {
                wide_intermediates.push(entry);
            }
        }
    }
    for (span, width) in metal_unexplained {
        let entry = KernelWideIntermediateWire {
            span,
            width,
            native: false,
        };
        if !wide_intermediates.contains(&entry) {
            wide_intermediates.push(entry);
        }
    }
    KernelNeutralFactsWire {
        def_id: kernel.def_id,
        name: kernel.name.clone(),
        recursive,
        callees: first.callees.clone(),
        widths,
        extent_conditions: first.extent_conditions.clone(),
        trapping_stores: first.trapping_stores.clone(),
        failures,
        wide_intermediates,
        carried_intermediates: kernel.carried_intermediates.clone(),
    }
}

fn encode_kernel_callees(callees: &[DefId]) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "callees",
        callees
            .iter()
            .map(|callee| encode_def_id(*callee))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

fn read_kernel_callees(value: &Sexp) -> Result<Vec<DefId>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "callees" {
        return Err(invalid("expected callees node"));
    }
    rest.iter().map(decode_def_id).collect()
}

fn encode_kernel_widths(widths: &[KernelWidthRequirementWire]) -> Sexp {
    node(
        "widths",
        widths.iter().map(|width| {
            node(
                "width",
                [
                    encode_span(width.span),
                    Sexp::Symbol(
                        match width.primitive {
                            KernelPrimitiveWire::Numerus => "integer",
                            KernelPrimitiveWire::Fractus => "float",
                        }
                        .into(),
                    ),
                    encode_numeric_width(width.width),
                    Sexp::Symbol(
                        match width.policy {
                            KernelNumericPolicyWire::Exact => "exact",
                            KernelNumericPolicyWire::Wrapping => "wrapping",
                            KernelNumericPolicyWire::Saturating => "saturating",
                            KernelNumericPolicyWire::SaturatingRanged => "saturating-ranged",
                            KernelNumericPolicyWire::PolicyFloat => "policy-float",
                        }
                        .into(),
                    ),
                ],
            )
        }),
    )
}

fn read_kernel_widths(value: &Sexp) -> Result<Vec<KernelWidthRequirementWire>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "widths" {
        return Err(invalid("expected widths node"));
    }
    rest.iter()
        .map(|width| {
            let entry = children(width, "width", 4)?;
            let Sexp::Symbol(primitive) = &entry[1] else {
                return Err(invalid("expected kernel primitive"));
            };
            let primitive = match primitive.as_str() {
                "integer" => KernelPrimitiveWire::Numerus,
                "float" => KernelPrimitiveWire::Fractus,
                _ => return Err(invalid("unknown kernel primitive")),
            };
            let Sexp::Symbol(policy) = &entry[3] else {
                return Err(invalid("expected kernel numeric policy"));
            };
            let policy = match policy.as_str() {
                "exact" => KernelNumericPolicyWire::Exact,
                "wrapping" => KernelNumericPolicyWire::Wrapping,
                "saturating" => KernelNumericPolicyWire::Saturating,
                "saturating-ranged" => KernelNumericPolicyWire::SaturatingRanged,
                "policy-float" => KernelNumericPolicyWire::PolicyFloat,
                _ => return Err(invalid("unknown kernel numeric policy")),
            };
            Ok(KernelWidthRequirementWire {
                span: decode_span(&entry[0])?,
                primitive,
                width: decode_numeric_width(&entry[2])?,
                policy,
            })
        })
        .collect()
}

fn encode_kernel_extents(
    extent_conditions: &[KernelExtentConditionWire],
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "extents",
        extent_conditions
            .iter()
            .map(|condition| {
                Ok(node(
                    "extent",
                    [
                        encode_span(condition.span),
                        kernel_value_range(&condition.range)?,
                        encode_i128(condition.minimum),
                        encode_i128(condition.maximum),
                    ],
                ))
            })
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

fn read_kernel_extents(value: &Sexp) -> Result<Vec<KernelExtentConditionWire>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "extents" {
        return Err(invalid("expected extents node"));
    }
    rest.iter()
        .map(|extent| {
            let entry = children(extent, "extent", 4)?;
            Ok(KernelExtentConditionWire {
                span: decode_span(&entry[0])?,
                range: read_kernel_value_range(&entry[1])?,
                minimum: decode_i128(&entry[2])?,
                maximum: decode_i128(&entry[3])?,
            })
        })
        .collect()
}

fn encode_kernel_traps(trapping_stores: &[KernelTrappingStoreWire]) -> Sexp {
    node(
        "traps",
        trapping_stores.iter().map(|store| {
            node(
                "trap",
                [encode_span(store.span), encode_numeric_width(store.width)],
            )
        }),
    )
}

fn read_kernel_traps(value: &Sexp) -> Result<Vec<KernelTrappingStoreWire>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "traps" {
        return Err(invalid("expected traps node"));
    }
    rest.iter()
        .map(|store| {
            let entry = children(store, "trap", 2)?;
            Ok(KernelTrappingStoreWire {
                span: decode_span(&entry[0])?,
                width: decode_numeric_width(&entry[1])?,
            })
        })
        .collect()
}

fn encode_kernel_failures(
    failures: &[KernelRequirementFailureWire],
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "failures",
        failures
            .iter()
            .map(kernel_failure)
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

fn read_kernel_failures(
    value: &Sexp,
) -> Result<Vec<KernelRequirementFailureWire>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "failures" {
        return Err(invalid("expected failures node"));
    }
    rest.iter().map(read_kernel_failure).collect()
}

fn encode_kernel_wide(wide: &[KernelWideIntermediateWire]) -> Sexp {
    node(
        "wide",
        wide.iter().map(|entry| {
            node(
                "w",
                [
                    encode_span(entry.span),
                    encode_numeric_width(entry.width),
                    bool_atom(entry.native),
                ],
            )
        }),
    )
}

fn read_kernel_wide(value: &Sexp) -> Result<Vec<KernelWideIntermediateWire>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "wide" {
        return Err(invalid("expected wide node"));
    }
    rest.iter()
        .map(|item| {
            let entry = children(item, "w", 3)?;
            Ok(KernelWideIntermediateWire {
                span: decode_span(&entry[0])?,
                width: decode_numeric_width(&entry[1])?,
                native: read_bool(&entry[2])?,
            })
        })
        .collect()
}

fn read_kernel_target_requirement(
    v: &Sexp,
) -> Result<KernelTargetRequirementWire, HirArtifactError> {
    let args = children(v, "report", 8)?;
    let Sexp::Symbol(target) = &args[0] else {
        return Err(invalid("expected kernel target"));
    };
    let target = match target.as_str() {
        "mir-amd" => KernelTargetWire::MirAmd,
        "mir-metal" => KernelTargetWire::MirMetal,
        _ => return Err(invalid("unknown kernel target")),
    };
    Ok(KernelTargetRequirementWire {
        target,
        admitted: read_bool(&args[1])?,
        recursive: read_bool(&args[2])?,
        callees: read_kernel_callees(&args[3])?,
        widths: read_kernel_widths(&args[4])?,
        extent_conditions: read_kernel_extents(&args[5])?,
        trapping_stores: read_kernel_traps(&args[6])?,
        failures: read_kernel_failures(&args[7])?,
    })
}

pub(in crate::sexp) fn kernel_requirements(
    v: &KernelRequirementsWire,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "kernel-requirements",
        v.kernels
            .iter()
            .map(|kernel| {
                let facts = extract_neutral_wire_facts(kernel);
                Ok(node(
                    "kernel",
                    [
                        encode_def_id(kernel.def_id)?,
                        text(&kernel.name),
                        node(
                            "facts",
                            [
                                bool_atom(facts.recursive),
                                encode_kernel_callees(&facts.callees)?,
                                encode_kernel_widths(&facts.widths),
                                encode_kernel_extents(&facts.extent_conditions)?,
                                encode_kernel_traps(&facts.trapping_stores),
                                encode_kernel_failures(&facts.failures)?,
                                encode_kernel_wide(&facts.wide_intermediates),
                            ],
                        ),
                        node(
                            "carried",
                            kernel.carried_intermediates.iter().map(|id| hir_id(*id)),
                        ),
                    ],
                ))
            })
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

pub(in crate::sexp) fn read_kernel_requirements(
    v: &Sexp,
) -> Result<(KernelRequirementsWire, Vec<KernelNeutralFactsWire>), HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    if tag != "kernel-requirements" {
        return Err(invalid("expected kernel-requirements node"));
    }
    let mut kernels = Vec::with_capacity(rest.len());
    let mut neutral_facts = Vec::new();
    for kernel in rest {
        let entry = children(kernel, "kernel", 4)?;
        let def_id = decode_def_id(&entry[0])?;
        let name = read_text(&entry[1])?;
        let (carried_tag, carried) = index_tag(&entry[3])?;
        if carried_tag != "carried" {
            return Err(invalid("expected carried node"));
        }
        let carried_intermediates: Vec<radix_hir::HirId> =
            carried.iter().map(read_hir_id).collect::<Result<_, _>>()?;
        let (body_tag, body_rest) = index_tag(&entry[2])?;
        match body_tag {
            "facts" => {
                if body_rest.len() != 7 {
                    return Err(invalid("node arity mismatch"));
                }
                neutral_facts.push(KernelNeutralFactsWire {
                    def_id,
                    name: name.clone(),
                    recursive: read_bool(&body_rest[0])?,
                    callees: read_kernel_callees(&body_rest[1])?,
                    widths: read_kernel_widths(&body_rest[2])?,
                    extent_conditions: read_kernel_extents(&body_rest[3])?,
                    trapping_stores: read_kernel_traps(&body_rest[4])?,
                    failures: read_kernel_failures(&body_rest[5])?,
                    wide_intermediates: read_kernel_wide(&body_rest[6])?,
                    carried_intermediates: carried_intermediates.clone(),
                });
                kernels.push(KernelRequirementWire {
                    def_id,
                    name,
                    target_reports: Vec::new(),
                    carried_intermediates,
                });
            }
            // Backward-compatible decoding of legacy schema-169 artifacts with per-target rows.
            "reports" => {
                let target_reports = body_rest
                    .iter()
                    .map(read_kernel_target_requirement)
                    .collect::<Result<_, _>>()?;
                kernels.push(KernelRequirementWire {
                    def_id,
                    name,
                    target_reports,
                    carried_intermediates,
                });
            }
            _ => return Err(invalid("expected facts or reports node")),
        }
    }
    Ok((KernelRequirementsWire { kernels }, neutral_facts))
}

pub(super) fn eligibility_diagnostic(v: &EligibilityDiagnosticWire) -> Sexp {
    node(
        "diag",
        [
            text(&v.code),
            optional_text(&v.issue),
            encode_span(v.span),
            node(
                "args",
                v.args
                    .iter()
                    .map(|(name, value)| node("arg", [text(name), text(value)])),
            ),
        ],
    )
}

pub(super) fn read_eligibility_diagnostic(
    v: &Sexp,
) -> Result<EligibilityDiagnosticWire, HirArtifactError> {
    let args = children(v, "diag", 4)?;
    let (args_tag, rows) = index_tag(&args[3])?;
    if args_tag != "args" {
        return Err(invalid("expected args node"));
    }
    let named = rows
        .iter()
        .map(|row| {
            let entry = children(row, "arg", 2)?;
            Ok((read_text(&entry[0])?, read_text(&entry[1])?))
        })
        .collect::<Result<_, _>>()?;
    Ok(EligibilityDiagnosticWire {
        code: read_text(&args[0])?,
        issue: read_optional_text(&args[1])?,
        span: decode_span(&args[2])?,
        args: named,
    })
}

pub(super) fn eligibility_reason(v: &EligibilityReasonWire) -> Result<Sexp, HirArtifactError> {
    Ok(match v {
        EligibilityReasonWire::Legality(diagnostic) => {
            node("legality", [eligibility_diagnostic(diagnostic)])
        }
        EligibilityReasonWire::MissingBody => node("missing-body", []),
        EligibilityReasonWire::MissingAnalysis => node("missing-analysis", []),
        EligibilityReasonWire::UnresolvedDependency(def_id) => {
            node("unresolved", [encode_def_id(*def_id)?])
        }
        EligibilityReasonWire::Generic => node("generic", []),
        EligibilityReasonWire::OutsideSupportedSubset(span) => {
            node("outside", [encode_span(*span)])
        }
        EligibilityReasonWire::UnknownCall(span) => node("unknown-call", [encode_span(*span)]),
        EligibilityReasonWire::Recursion => node("recursion", []),
        EligibilityReasonWire::Dependency(def_id) => node("dependency", [encode_def_id(*def_id)?]),
    })
}

pub(super) fn read_eligibility_reason(v: &Sexp) -> Result<EligibilityReasonWire, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "missing-body" | "missing-analysis" | "generic" | "recursion" => 0,
        "legality" | "unresolved" | "outside" | "unknown-call" | "dependency" => 1,
        _ => return Err(invalid("unknown node variant")),
    };
    if rest.len() != expected {
        return Err(invalid("node arity mismatch"));
    }
    Ok(match tag {
        "legality" => EligibilityReasonWire::Legality(read_eligibility_diagnostic(&rest[0])?),
        "missing-body" => EligibilityReasonWire::MissingBody,
        "missing-analysis" => EligibilityReasonWire::MissingAnalysis,
        "unresolved" => EligibilityReasonWire::UnresolvedDependency(decode_def_id(&rest[0])?),
        "generic" => EligibilityReasonWire::Generic,
        "outside" => EligibilityReasonWire::OutsideSupportedSubset(decode_span(&rest[0])?),
        "unknown-call" => EligibilityReasonWire::UnknownCall(decode_span(&rest[0])?),
        "recursion" => EligibilityReasonWire::Recursion,
        "dependency" => EligibilityReasonWire::Dependency(decode_def_id(&rest[0])?),
        _ => return Err(invalid("unknown eligibility reason")),
    })
}

pub(in crate::sexp) fn kernel_eligibility(
    v: &KernelEligibilityWire,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "kernel-eligibility",
        v.functions
            .iter()
            .map(|(def_id, function)| {
                Ok(node(
                    "elig",
                    [
                        encode_def_id(*def_id)?,
                        Sexp::Symbol(
                            match function.status {
                                EligibilityStatusWire::Proven => "proven",
                                EligibilityStatusWire::Conditional => "conditional",
                                EligibilityStatusWire::Rejected => "rejected",
                                EligibilityStatusWire::Unproven => "unproven",
                            }
                            .into(),
                        ),
                        node(
                            "reasons",
                            function
                                .reasons
                                .iter()
                                .map(eligibility_reason)
                                .collect::<Result<Vec<_>, _>>()?,
                        ),
                        node(
                            "dependencies",
                            function
                                .dependencies
                                .iter()
                                .map(|dependency| encode_def_id(*dependency))
                                .collect::<Result<Vec<_>, _>>()?,
                        ),
                    ],
                ))
            })
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

pub(in crate::sexp) fn read_kernel_eligibility(
    v: &Sexp,
) -> Result<KernelEligibilityWire, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    if tag != "kernel-eligibility" {
        return Err(invalid("expected kernel-eligibility node"));
    }
    let functions = rest
        .iter()
        .map(|row| {
            let entry = children(row, "elig", 4)?;
            let Sexp::Symbol(status) = &entry[1] else {
                return Err(invalid("expected eligibility status"));
            };
            let status = match status.as_str() {
                "proven" => EligibilityStatusWire::Proven,
                "conditional" => EligibilityStatusWire::Conditional,
                "rejected" => EligibilityStatusWire::Rejected,
                "unproven" => EligibilityStatusWire::Unproven,
                _ => return Err(invalid("unknown eligibility status")),
            };
            let (reasons_tag, reason_rows) = index_tag(&entry[2])?;
            if reasons_tag != "reasons" {
                return Err(invalid("expected reasons node"));
            }
            let reasons = reason_rows
                .iter()
                .map(read_eligibility_reason)
                .collect::<Result<_, _>>()?;
            let (deps_tag, deps) = index_tag(&entry[3])?;
            if deps_tag != "dependencies" {
                return Err(invalid("expected dependencies node"));
            }
            let dependencies = deps.iter().map(decode_def_id).collect::<Result<_, _>>()?;
            Ok((
                decode_def_id(&entry[0])?,
                FunctionEligibilityWire {
                    status,
                    reasons,
                    dependencies,
                },
            ))
        })
        .collect::<Result<_, _>>()?;
    Ok(KernelEligibilityWire { functions })
}

// ---------------------------------------------------------------------------
// Lanes, resolved uses, source identity, providers
// ---------------------------------------------------------------------------
