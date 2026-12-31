//! Composite declaration payloads.
use super::*;
use radix_hir::*;
use radix_syntax::{CallablePosture, FieldModifier};
use radix_types::TypeTable;

fn rows<'a>(v: &'a Sexp, tag: &str) -> Result<&'a [Sexp], HirArtifactError> {
    let (actual, rows) = index_tag(v)?;
    if actual != tag {
        return Err(invalid("unexpected sequence tag"));
    }
    Ok(rows)
}
fn opt<T>(
    v: &Option<T>,
    f: impl FnOnce(&T) -> Result<Sexp, HirArtifactError>,
) -> Result<Sexp, HirArtifactError> {
    v.as_ref().map_or(Ok(Sexp::Nil), f)
}
fn read_opt<T>(
    v: &Sexp,
    f: impl FnOnce(&Sexp) -> Result<T, HirArtifactError>,
) -> Result<Option<T>, HirArtifactError> {
    if matches!(v, Sexp::Nil) {
        Ok(None)
    } else {
        f(v).map(Some)
    }
}
fn boolean(v: &Sexp) -> Result<bool, HirArtifactError> {
    match v {
        Sexp::Bool(b) => Ok(*b),
        _ => Err(invalid("expected boolean")),
    }
}
fn symbol(v: &str) -> Sexp {
    Sexp::Symbol(v.into())
}
fn type_id(v: &Sexp, t: &TypeTable) -> Result<TypeId, HirArtifactError> {
    super::hir_expr_scope::read_type(v, t)
}
fn params(v: &[HirTypeParam], i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "type-params",
        v.iter()
            .map(|p| encode_hir_type_param(p, i))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}
fn read_params(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<Vec<HirTypeParam>, HirArtifactError> {
    rows(v, "type-params")?
        .iter()
        .map(|p| decode_hir_type_param(p, i, t))
        .collect()
}
pub(super) fn annotations(v: &[HirAnnotation], i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "annotations",
        v.iter()
            .map(|a| encode_hir_annotation(a, i, &|e| encode_hir_expression(e, i)))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}
pub(super) fn read_annotations(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<Vec<HirAnnotation>, HirArtifactError> {
    rows(v, "annotations")?
        .iter()
        .map(|a| decode_hir_annotation(a, i, t, &|v, i| decode_hir_expression(v, i, t)))
        .collect()
}
fn field(v: &HirField, i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "field",
        [
            encode_def_id(v.def_id)?,
            encode_symbol(v.name, i),
            encode_u64(v.ty.0.into()),
            v.modifier.map_or(Sexp::Nil, |m| {
                symbol(match m {
                    FieldModifier::Let => "let",
                    FieldModifier::Mut => "mut",
                    FieldModifier::Const => "const",
                })
            }),
            Sexp::Bool(v.sponte),
            annotations(&v.annotations, i)?,
            opt(&v.init, |e| encode_hir_expression(e, i))?,
            encode_span(v.span),
        ],
    ))
}
fn read_field(v: &Sexp, i: &mut Interner, t: &TypeTable) -> Result<HirField, HirArtifactError> {
    let a = children(v, "field", 8)?;
    let modifier = match &a[3] {
        Sexp::Nil => None,
        Sexp::Symbol(s) => Some(match s.as_str() {
            "let" => FieldModifier::Let,
            "mut" => FieldModifier::Mut,
            "const" => FieldModifier::Const,
            _ => return Err(invalid("unknown field modifier")),
        }),
        _ => return Err(invalid("invalid field modifier")),
    };
    Ok(HirField {
        def_id: decode_def_id(&a[0])?,
        name: decode_symbol(&a[1], i)?,
        ty: type_id(&a[2], t)?,
        modifier,
        sponte: boolean(&a[4])?,
        annotations: read_annotations(&a[5], i, t)?,
        init: read_opt(&a[6], |v| decode_hir_expression(v, i, t))?,
        span: decode_span(&a[7])?,
    })
}
fn method(
    v: &HirMethod,
    i: &Interner,
    mode: hir_function::FunctionWireMode,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "method",
        [
            encode_def_id(v.def_id)?,
            hir_function::encode_hir_function_with_mode(&v.func, i, mode)?,
            annotations(&v.annotations, i)?,
            symbol(match v.receiver {
                HirReceiver::None => "none",
                HirReceiver::Ref => "ref",
                HirReceiver::MutRef => "mut-ref",
                HirReceiver::Owned => "owned",
            }),
            encode_span(v.span),
        ],
    ))
}
fn read_method(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
    mode: hir_function::FunctionWireMode,
) -> Result<HirMethod, HirArtifactError> {
    let a = children(v, "method", 5)?;
    let receiver = match &a[3] {
        Sexp::Symbol(s) => match s.as_str() {
            "none" => HirReceiver::None,
            "ref" => HirReceiver::Ref,
            "mut-ref" => HirReceiver::MutRef,
            "owned" => HirReceiver::Owned,
            _ => return Err(invalid("unknown receiver")),
        },
        _ => return Err(invalid("expected receiver")),
    };
    Ok(HirMethod {
        def_id: decode_def_id(&a[0])?,
        func: hir_function::decode_hir_function_with_mode(&a[1], i, t, mode)?,
        annotations: read_annotations(&a[2], i, t)?,
        receiver,
        span: decode_span(&a[4])?,
    })
}
pub(super) fn structure_with_mode(
    v: &HirStruct,
    i: &Interner,
    mode: hir_function::FunctionWireMode,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "struct",
        [
            encode_symbol(v.name, i),
            params(&v.type_params, i)?,
            node(
                "fields",
                v.fields
                    .iter()
                    .map(|f| field(f, i))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "methods",
                v.methods
                    .iter()
                    .map(|m| method(m, i, mode))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "implements",
                v.implements
                    .iter()
                    .map(encode_contract_ref)
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ],
    ))
}
pub(super) fn read_structure_with_mode(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
    mode: hir_function::FunctionWireMode,
) -> Result<HirStruct, HirArtifactError> {
    let a = children(v, "struct", 5)?;
    let implements = rows(&a[4], "implements")?
        .iter()
        .map(|v| {
            let c = decode_contract_ref(v)?;
            for ty in &c.args {
                if ty.0 as usize >= t.type_count() {
                    return Err(invalid("contract type outside table"));
                }
            }
            Ok(c)
        })
        .collect::<Result<_, _>>()?;
    Ok(HirStruct {
        name: decode_symbol(&a[0], i)?,
        type_params: read_params(&a[1], i, t)?,
        fields: rows(&a[2], "fields")?
            .iter()
            .map(|v| read_field(v, i, t))
            .collect::<Result<_, _>>()?,
        methods: rows(&a[3], "methods")?
            .iter()
            .map(|v| read_method(v, i, t, mode))
            .collect::<Result<_, _>>()?,
        implements,
    })
}
fn posture(v: CallablePosture) -> Sexp {
    symbol(match v {
        CallablePosture::SyncFinite => "sync-finite",
        CallablePosture::AsyncFinite => "async-finite",
        CallablePosture::SyncStream => "sync-stream",
        CallablePosture::AsyncStream => "async-stream",
    })
}
fn read_posture(v: &Sexp) -> Result<CallablePosture, HirArtifactError> {
    match v {
        Sexp::Symbol(s) => match s.as_str() {
            "sync-finite" => Ok(CallablePosture::SyncFinite),
            "async-finite" => Ok(CallablePosture::AsyncFinite),
            "sync-stream" => Ok(CallablePosture::SyncStream),
            "async-stream" => Ok(CallablePosture::AsyncStream),
            _ => Err(invalid("unknown callable posture")),
        },
        _ => Err(invalid("expected callable posture")),
    }
}
fn availability(v: &HirAvailability, i: &Interner) -> Sexp {
    match v {
        HirAvailability::NotYet { target, reason } => node(
            "not-yet",
            [
                target.map_or(Sexp::Nil, |s| encode_symbol(s, i)),
                reason.map_or(Sexp::Nil, |s| encode_symbol(s, i)),
            ],
        ),
    }
}
fn read_availability(v: &Sexp, i: &mut Interner) -> Result<HirAvailability, HirArtifactError> {
    let a = children(v, "not-yet", 2)?;
    Ok(HirAvailability::NotYet {
        target: read_opt(&a[0], |s| decode_symbol(s, i))?,
        reason: read_opt(&a[1], |s| decode_symbol(s, i))?,
    })
}
fn interface_method(v: &HirInterfaceMethod, i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "interface-method",
        [
            encode_def_id(v.def_id)?,
            node(
                "availability",
                v.availability.iter().map(|a| availability(a, i)),
            ),
            encode_symbol(v.name, i),
            node(
                "parameters",
                v.params
                    .iter()
                    .map(|p| encode_hir_param(p, i))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            v.ret_ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
            v.err_ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
            posture(v.posture),
            node(
                "flags",
                [
                    Sexp::Bool(v.is_capturing),
                    Sexp::Bool(v.is_pure),
                    Sexp::Bool(v.is_readonly),
                    Sexp::Bool(v.is_static),
                ],
            ),
            encode_span(v.span),
        ],
    ))
}
fn read_interface_method(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<HirInterfaceMethod, HirArtifactError> {
    let a = children(v, "interface-method", 9)?;
    let f = children(&a[7], "flags", 4)?;
    Ok(HirInterfaceMethod {
        def_id: decode_def_id(&a[0])?,
        availability: rows(&a[1], "availability")?
            .iter()
            .map(|v| read_availability(v, i))
            .collect::<Result<_, _>>()?,
        name: decode_symbol(&a[2], i)?,
        params: rows(&a[3], "parameters")?
            .iter()
            .map(|v| decode_hir_param(v, i, t))
            .collect::<Result<_, _>>()?,
        ret_ty: super::hir_expr_scope::optional_type(&a[4], t)?,
        err_ty: super::hir_expr_scope::optional_type(&a[5], t)?,
        posture: read_posture(&a[6])?,
        is_capturing: boolean(&f[0])?,
        is_pure: boolean(&f[1])?,
        is_readonly: boolean(&f[2])?,
        is_static: boolean(&f[3])?,
        span: decode_span(&a[8])?,
    })
}
pub(super) fn interface(v: &HirInterface, i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "interface",
        [
            encode_symbol(v.name, i),
            params(&v.type_params, i)?,
            node(
                "sizes",
                v.sizes
                    .iter()
                    .map(|s| {
                        Ok(node(
                            "size",
                            [
                                encode_def_id(s.def_id)?,
                                annotations(&s.annotations, i)?,
                                encode_symbol(s.name, i),
                                encode_span(s.span),
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node(
                "methods",
                v.methods
                    .iter()
                    .map(|m| interface_method(m, i))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ],
    ))
}
pub(super) fn read_interface(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<HirInterface, HirArtifactError> {
    let a = children(v, "interface", 4)?;
    Ok(HirInterface {
        name: decode_symbol(&a[0], i)?,
        type_params: read_params(&a[1], i, t)?,
        sizes: rows(&a[2], "sizes")?
            .iter()
            .map(|s| {
                let a = children(s, "size", 4)?;
                Ok(HirInterfaceSize {
                    def_id: decode_def_id(&a[0])?,
                    annotations: read_annotations(&a[1], i, t)?,
                    name: decode_symbol(&a[2], i)?,
                    span: decode_span(&a[3])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        methods: rows(&a[3], "methods")?
            .iter()
            .map(|m| read_interface_method(m, i, t))
            .collect::<Result<_, _>>()?,
    })
}
pub(super) fn constant(v: &HirConst, i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "constant",
        [
            encode_symbol(v.name, i),
            v.ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
            encode_hir_expression(&v.value, i)?,
            Sexp::Bool(v.mutable),
            Sexp::Bool(v.is_await),
            opt(&v.statica, |s| {
                Ok(node(
                    "static",
                    [
                        opt(&s.authored, |e| encode_hir_expression(e, i))?,
                        Sexp::Bool(s.size_decl),
                    ],
                ))
            })?,
        ],
    ))
}
pub(super) fn read_constant(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<HirConst, HirArtifactError> {
    let a = children(v, "constant", 6)?;
    Ok(HirConst {
        name: decode_symbol(&a[0], i)?,
        ty: super::hir_expr_scope::optional_type(&a[1], t)?,
        value: decode_hir_expression(&a[2], i, t)?,
        mutable: boolean(&a[3])?,
        is_await: boolean(&a[4])?,
        statica: read_opt(&a[5], |s| {
            let a = children(s, "static", 2)?;
            Ok(HirStatic {
                authored: read_opt(&a[0], |e| decode_hir_expression(e, i, t).map(Box::new))?,
                size_decl: boolean(&a[1])?,
            })
        })?,
    })
}

pub(super) fn space(v: &radix_hir::HirSpaceDecl, i: &Interner) -> Result<Sexp, HirArtifactError> {
    let mut axis_lookup: Vec<(Symbol, DefId)> =
        v.axis_lookup.iter().map(|(k, d)| (*k, *d)).collect();
    axis_lookup
        .sort_by(|(la, ld), (ra, rd)| i.resolve(*la).cmp(i.resolve(*ra)).then(ld.0.cmp(&rd.0)));

    let mut method_lookup: Vec<(Symbol, DefId)> =
        v.method_lookup.iter().map(|(k, d)| (*k, *d)).collect();
    method_lookup
        .sort_by(|(la, ld), (ra, rd)| i.resolve(*la).cmp(i.resolve(*ra)).then(ld.0.cmp(&rd.0)));

    Ok(node(
        "space",
        [
            encode_symbol(v.name, i),
            params(&v.type_params, i)?,
            opt(&v.derived, |expr| encode_space_expr(expr, i))?,
            node(
                "axes",
                v.axes
                    .iter()
                    .map(|axis| encode_space_axis(axis, i))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "axis-lookup",
                axis_lookup
                    .iter()
                    .map(|(sym, def)| {
                        Ok(node(
                            "entry",
                            [encode_symbol(*sym, i), encode_def_id(*def)?],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node(
                "constraints",
                v.constraints
                    .iter()
                    .map(|c| encode_space_constraint(c, i))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "methods",
                v.methods
                    .iter()
                    .map(|m| encode_space_method(m, i))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "method-lookup",
                method_lookup
                    .iter()
                    .map(|(sym, def)| {
                        Ok(node(
                            "entry",
                            [encode_symbol(*sym, i), encode_def_id(*def)?],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node(
                "witness-kinds",
                v.witness_kinds.iter().map(|kind| match kind {
                    None => Sexp::Nil,
                    Some(radix_syntax::SpaceParamKind::Space) => node("space", []),
                    Some(radix_syntax::SpaceParamKind::Point) => node("point", []),
                }),
            ),
            node(
                "value-params",
                v.value_params
                    .iter()
                    .map(|p| encode_hir_param(p, i))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ],
    ))
}

pub(super) fn read_space(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<radix_hir::HirSpaceDecl, HirArtifactError> {
    let a = children(v, "space", 10)?;
    let name = decode_symbol(&a[0], i)?;
    let type_params = read_params(&a[1], i, t)?;
    let derived = read_opt(&a[2], |expr| decode_space_expr(expr, i, t))?;
    let axes = rows(&a[3], "axes")?
        .iter()
        .map(|row| decode_space_axis(row, i, t))
        .collect::<Result<Vec<_>, _>>()?;
    let mut axis_lookup = handroll::FxHashMap::default();
    for row in rows(&a[4], "axis-lookup")? {
        let entry = children(row, "entry", 2)?;
        let sym = decode_symbol(&entry[0], i)?;
        let def = decode_def_id(&entry[1])?;
        if axis_lookup.insert(sym, def).is_some() {
            return Err(invalid("duplicate axis-lookup entry in space"));
        }
    }
    let constraints = rows(&a[5], "constraints")?
        .iter()
        .map(|row| decode_space_constraint(row, i, t))
        .collect::<Result<Vec<_>, _>>()?;
    let methods = rows(&a[6], "methods")?
        .iter()
        .map(|row| decode_space_method(row, i, t))
        .collect::<Result<Vec<_>, _>>()?;
    let mut method_lookup = handroll::FxHashMap::default();
    for row in rows(&a[7], "method-lookup")? {
        let entry = children(row, "entry", 2)?;
        let sym = decode_symbol(&entry[0], i)?;
        let def = decode_def_id(&entry[1])?;
        if method_lookup.insert(sym, def).is_some() {
            return Err(invalid("duplicate method-lookup entry in space"));
        }
    }
    Ok(radix_hir::HirSpaceDecl {
        name,
        type_params,
        derived,
        axes,
        axis_lookup,
        constraints,
        methods,
        method_lookup,
        witness_kinds: rows(&a[8], "witness-kinds")?
            .iter()
            .map(|kind| {
                if matches!(kind, Sexp::Nil) {
                    return Ok(None);
                }
                match index_tag(kind)? {
                    ("space", []) => Ok(Some(radix_syntax::SpaceParamKind::Space)),
                    ("point", []) => Ok(Some(radix_syntax::SpaceParamKind::Point)),
                    _ => Err(invalid("unexpected space witness kind")),
                }
            })
            .collect::<Result<Vec<_>, _>>()?,
        value_params: rows(&a[9], "value-params")?
            .iter()
            .map(|p| decode_hir_param(p, i, t))
            .collect::<Result<Vec<_>, _>>()?,
    })
}

fn encode_space_axis(
    axis: &radix_hir::HirSpaceAxis,
    i: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "axis",
        [
            encode_def_id(axis.def_id)?,
            encode_symbol(axis.name, i),
            encode_u64(axis.ty.0.into()),
            encode_hir_expression(&axis.domain, i)?,
            annotations(&axis.annotations, i)?,
            encode_u64(u64::from(axis.order)),
            encode_span(axis.span),
        ],
    ))
}

fn decode_space_axis(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<radix_hir::HirSpaceAxis, HirArtifactError> {
    let a = children(v, "axis", 7)?;
    Ok(radix_hir::HirSpaceAxis {
        def_id: decode_def_id(&a[0])?,
        name: decode_symbol(&a[1], i)?,
        ty: type_id(&a[2], t)?,
        domain: decode_hir_expression(&a[3], i, t)?,
        annotations: read_annotations(&a[4], i, t)?,
        order: index_number(&a[5])?,
        span: decode_span(&a[6])?,
    })
}

fn encode_space_constraint(
    c: &radix_hir::HirSpaceConstraint,
    i: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "constraint",
        [
            super::leaf::encode_space_constraint_polarity(c.polarity),
            annotations(&c.annotations, i)?,
            encode_hir_expression(&c.predicate, i)?,
            encode_span(c.span),
        ],
    ))
}

fn decode_space_constraint(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<radix_hir::HirSpaceConstraint, HirArtifactError> {
    let a = children(v, "constraint", 4)?;
    Ok(radix_hir::HirSpaceConstraint {
        polarity: super::leaf::decode_space_constraint_polarity(&a[0])?,
        annotations: read_annotations(&a[1], i, t)?,
        predicate: decode_hir_expression(&a[2], i, t)?,
        span: decode_span(&a[3])?,
    })
}

fn encode_space_method(
    m: &radix_hir::HirSpaceMethod,
    i: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let deps = m
        .axis_deps
        .iter()
        .map(|d| encode_def_id(*d))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(node(
        "method",
        [
            encode_def_id(m.def_id)?,
            encode_symbol(m.name, i),
            encode_u64(m.ret_ty.0.into()),
            encode_hir_expression(&m.body, i)?,
            annotations(&m.annotations, i)?,
            encode_span(m.span),
            node("axis-deps", deps),
        ],
    ))
}

fn decode_space_method(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<radix_hir::HirSpaceMethod, HirArtifactError> {
    let a = children(v, "method", 7)?;
    let axis_deps = rows(&a[6], "axis-deps")?
        .iter()
        .map(decode_def_id)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(radix_hir::HirSpaceMethod {
        def_id: decode_def_id(&a[0])?,
        name: decode_symbol(&a[1], i)?,
        ret_ty: type_id(&a[2], t)?,
        body: decode_hir_expression(&a[3], i, t)?,
        annotations: read_annotations(&a[4], i, t)?,
        span: decode_span(&a[5])?,
        axis_deps,
    })
}

pub(super) fn encode_space_expr(
    expr: &radix_hir::HirSpaceExpr,
    i: &Interner,
) -> Result<Sexp, HirArtifactError> {
    use radix_hir::HirSpaceExprKind as K;

    let kind = match &expr.kind {
        K::Relation { left, right } => node(
            "relation",
            [encode_space_expr(left, i)?, encode_space_expr(right, i)?],
        ),
        K::Mapping { domain, codomain } => node(
            "mapping",
            [
                encode_space_expr(domain, i)?,
                encode_space_expr(codomain, i)?,
            ],
        ),
        K::Named { def_id, path } => node(
            "named",
            [
                opt(def_id, |d| encode_def_id(*d))?,
                node("path", path.iter().map(|s| encode_symbol(*s, i))),
            ],
        ),
        K::Paren(inner) => node("paren", [encode_space_expr(inner, i)?]),
        K::Apply { base, args } => node(
            "apply",
            [
                encode_space_expr(base, i)?,
                node(
                    "args",
                    args.iter()
                        .map(|arg| encode_hir_expression(arg, i))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            ],
        ),
        K::Binder {
            op,
            binder_def_id,
            binder,
            binder_span,
            domain,
            body,
        } => node(
            "binder",
            [
                Sexp::Symbol(
                    match op {
                        radix_syntax::SpaceBinderOp::Sum => "sum",
                        radix_syntax::SpaceBinderOp::Product => "product",
                    }
                    .into(),
                ),
                encode_def_id(*binder_def_id)?,
                encode_symbol(*binder, i),
                encode_span(*binder_span),
                encode_space_expr(domain, i)?,
                encode_space_expr(body, i)?,
            ],
        ),
        K::Specialize { base, args } => node(
            "specialize",
            [
                encode_space_expr(base, i)?,
                node(
                    "args",
                    args.iter()
                        .map(|arg| super::generic::encode_applied_arg(arg, i))
                        .collect::<Vec<_>>(),
                ),
            ],
        ),
        K::Refine { base, constraints } => node(
            "refine",
            [
                encode_space_expr(base, i)?,
                node(
                    "constraints",
                    constraints
                        .iter()
                        .map(|c| encode_space_constraint(c, i))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            ],
        ),
        K::Binary { left, op, right } => node(
            "binary",
            [
                encode_space_expr(left, i)?,
                super::leaf::encode_space_bin_op(*op),
                encode_space_expr(right, i)?,
            ],
        ),
    };
    Ok(node(
        "space-expr",
        [encode_u64(expr.id.0.into()), kind, encode_span(expr.span)],
    ))
}

pub(super) fn decode_space_expr(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
) -> Result<radix_hir::HirSpaceExpr, HirArtifactError> {
    use radix_hir::HirSpaceExprKind as K;

    let a = children(v, "space-expr", 3)?;
    let id = HirId(index_number(&a[0])?);
    let span = decode_span(&a[2])?;
    let (tag, args) = index_tag(&a[1])?;
    let kind = match (tag, args) {
        ("relation", [left, right]) => K::Relation {
            left: Box::new(decode_space_expr(left, i, t)?),
            right: Box::new(decode_space_expr(right, i, t)?),
        },
        ("mapping", [domain, codomain]) => K::Mapping {
            domain: Box::new(decode_space_expr(domain, i, t)?),
            codomain: Box::new(decode_space_expr(codomain, i, t)?),
        },
        ("named", [def_opt, path_node]) => {
            let def_id = read_opt(def_opt, decode_def_id)?;
            let path = rows(path_node, "path")?
                .iter()
                .map(|s| decode_symbol(s, i))
                .collect::<Result<Vec<_>, _>>()?;
            K::Named { def_id, path }
        }
        ("paren", [inner]) => K::Paren(Box::new(decode_space_expr(inner, i, t)?)),
        ("apply", [base, args]) => K::Apply {
            base: Box::new(decode_space_expr(base, i, t)?),
            args: rows(args, "args")?
                .iter()
                .map(|arg| decode_hir_expression(arg, i, t))
                .collect::<Result<Vec<_>, _>>()?,
        },
        ("binder", [op, binder_def, binder, binder_span, domain, body]) => K::Binder {
            op: match op {
                Sexp::Symbol(s) if s == "sum" => radix_syntax::SpaceBinderOp::Sum,
                Sexp::Symbol(s) if s == "product" => radix_syntax::SpaceBinderOp::Product,
                _ => return Err(invalid("unexpected space binder operator")),
            },
            binder_def_id: decode_def_id(binder_def)?,
            binder: decode_symbol(binder, i)?,
            binder_span: decode_span(binder_span)?,
            domain: Box::new(decode_space_expr(domain, i, t)?),
            body: Box::new(decode_space_expr(body, i, t)?),
        },
        ("specialize", [base, args_node]) => {
            let decoded_args = rows(args_node, "args")?
                .iter()
                .map(|arg| super::generic::decode_applied_arg(arg, i))
                .collect::<Result<Vec<_>, _>>()?;
            K::Specialize {
                base: Box::new(decode_space_expr(base, i, t)?),
                args: decoded_args,
            }
        }
        ("refine", [base, constraints_node]) => {
            let constraints = rows(constraints_node, "constraints")?
                .iter()
                .map(|c| decode_space_constraint(c, i, t))
                .collect::<Result<Vec<_>, _>>()?;
            K::Refine {
                base: Box::new(decode_space_expr(base, i, t)?),
                constraints,
            }
        }
        ("binary", [left, op, right]) => K::Binary {
            left: Box::new(decode_space_expr(left, i, t)?),
            op: super::leaf::decode_space_bin_op(op)?,
            right: Box::new(decode_space_expr(right, i, t)?),
        },
        _ => return Err(invalid("unexpected space-expr kind or arity")),
    };
    Ok(radix_hir::HirSpaceExpr { id, kind, span })
}
