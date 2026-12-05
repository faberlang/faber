//! Executable block codec, parameterized by the expression codec.
use super::*;
use radix_hir::*;
use radix_syntax::DoDiscipline;

type Enc<'a> = dyn Fn(&HirExpression) -> Result<Sexp, HirArtifactError> + 'a;
type Dec<'a> = dyn Fn(&Sexp, &mut Interner) -> Result<HirExpression, HirArtifactError> + 'a;

fn boolean(v: &Sexp) -> Result<bool, HirArtifactError> {
    match v {
        Sexp::Bool(b) => Ok(*b),
        _ => Err(invalid("expected boolean")),
    }
}
fn opt<T>(
    v: &Option<T>,
    f: impl FnOnce(&T) -> Result<Sexp, HirArtifactError>,
) -> Result<Sexp, HirArtifactError> {
    v.as_ref().map_or(Ok(Sexp::Nil), f)
}
fn unopt<T>(
    v: &Sexp,
    f: impl FnOnce(&Sexp) -> Result<T, HirArtifactError>,
) -> Result<Option<T>, HirArtifactError> {
    if matches!(v, Sexp::Nil) {
        Ok(None)
    } else {
        f(v).map(Some)
    }
}
fn breakable(v: HirBreakableKind) -> &'static str {
    use HirBreakableKind::*;
    match v {
        Do => "do",
        DoAll => "all",
        DoBatch => "batch",
        DoAllLoop => "all-loop",
        DoBatchLoop => "batch-loop",
        DoDevice => "device",
        DoDeviceLoop => "device-loop",
        DoEligible => "eligible",
        DoEligibleLoop => "eligible-loop",
    }
}
fn parse_breakable(v: &Sexp) -> Result<HirBreakableKind, HirArtifactError> {
    use HirBreakableKind::*;
    match v {
        Sexp::Symbol(s) => match s.as_str() {
            "do" => Ok(Do),
            "all" => Ok(DoAll),
            "batch" => Ok(DoBatch),
            "all-loop" => Ok(DoAllLoop),
            "batch-loop" => Ok(DoBatchLoop),
            "device" => Ok(DoDevice),
            "device-loop" => Ok(DoDeviceLoop),
            "eligible" => Ok(DoEligible),
            "eligible-loop" => Ok(DoEligibleLoop),
            _ => Err(invalid("unknown breakable kind")),
        },
        _ => Err(invalid("expected breakable kind")),
    }
}
fn store_kind(v: HirStoreKind) -> &'static str {
    use HirStoreKind::*;
    match v {
        Declaration => "declaration",
        Assignment => "assignment",
        Argument => "argument",
        ParameterDefault => "parameter-default",
        Return => "return",
        Yield => "yield",
        Throw => "throw",
        Field => "field",
        Element => "element",
        TuplePosition => "tuple-position",
        ConversionDefault => "conversion-default",
        AwaitBinding => "await-binding",
    }
}
fn parse_store_kind(v: &Sexp) -> Result<HirStoreKind, HirArtifactError> {
    use HirStoreKind::*;
    match v {
        Sexp::Symbol(s) => match s.as_str() {
            "declaration" => Ok(Declaration),
            "assignment" => Ok(Assignment),
            "argument" => Ok(Argument),
            "parameter-default" => Ok(ParameterDefault),
            "return" => Ok(Return),
            "yield" => Ok(Yield),
            "throw" => Ok(Throw),
            "field" => Ok(Field),
            "element" => Ok(Element),
            "tuple-position" => Ok(TuplePosition),
            "conversion-default" => Ok(ConversionDefault),
            "await-binding" => Ok(AwaitBinding),
            _ => Err(invalid("unknown store kind")),
        },
        _ => Err(invalid("expected store kind")),
    }
}
pub(super) fn encode_store(v: &HirStoreSite, i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "store",
        [
            Sexp::Symbol(store_kind(v.kind).into()),
            opt(&v.slot, |s| Ok(encode_symbol(*s, i)))?,
            opt(&v.inferred_from, |s| Ok(encode_span(*s)))?,
            opt(&v.inferred_text, |s| Ok(Sexp::Str(s.to_string())))?,
        ],
    ))
}
pub(super) fn decode_store(v: &Sexp, i: &mut Interner) -> Result<HirStoreSite, HirArtifactError> {
    let a = children(v, "store", 4)?;
    Ok(HirStoreSite {
        kind: parse_store_kind(&a[0])?,
        slot: unopt(&a[1], |s| decode_symbol(s, i))?,
        inferred_from: unopt(&a[2], decode_span)?,
        inferred_text: unopt(&a[3], |s| match s {
            Sexp::Str(s) => Ok(s.clone().into_boxed_str()),
            _ => Err(invalid("expected store text")),
        })?,
    })
}
fn encode_local(v: &HirLocal, i: &Interner, e: &Enc<'_>) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "local",
        [
            encode_def_id(v.def_id)?,
            encode_symbol(v.name, i),
            opt(&v.ty, |t| Ok(encode_u64(t.0.into())))?,
            opt(&v.init, e)?,
            Sexp::Bool(v.mutable),
            Sexp::Bool(v.is_await),
            Sexp::Bool(v.runtime_provided),
            opt(&v.await_store, |s| encode_store(s, i))?,
            Sexp::Symbol(
                match v.size {
                    HirLocalSize::None => "none",
                    HirLocalSize::Runtime => "runtime",
                    HirLocalSize::Static => "static",
                }
                .into(),
            ),
        ],
    ))
}
fn decode_local(
    v: &Sexp,
    i: &mut Interner,
    d: &Dec<'_>,
    types: Option<&radix_types::TypeTable>,
) -> Result<HirLocal, HirArtifactError> {
    let a = children(v, "local", 9)?;
    Ok(HirLocal {
        def_id: decode_def_id(&a[0])?,
        name: decode_symbol(&a[1], i)?,
        ty: unopt(&a[2], |v| {
            let ty = TypeId(index_number(v)?);
            if types.is_some_and(|types| ty.0 as usize >= types.type_count()) {
                return Err(invalid("local type outside table"));
            }
            Ok(ty)
        })?,
        init: unopt(&a[3], |v| d(v, i))?,
        mutable: boolean(&a[4])?,
        is_await: boolean(&a[5])?,
        runtime_provided: boolean(&a[6])?,
        await_store: unopt(&a[7], |v| decode_store(v, i))?,
        size: match &a[8] {
            Sexp::Symbol(s) if s == "none" => HirLocalSize::None,
            Sexp::Symbol(s) if s == "runtime" => HirLocalSize::Runtime,
            Sexp::Symbol(s) if s == "static" => HirLocalSize::Static,
            _ => return Err(invalid("unknown local size")),
        },
    })
}
pub(super) fn encode_statement(
    v: &HirStatement,
    i: &Interner,
    e: &Enc<'_>,
) -> Result<Sexp, HirArtifactError> {
    use HirStatementKind as K;
    let k = match &v.kind {
        K::Local(l) => node("local-statement", [encode_local(l, i, e)?]),
        K::Expr(x) => node("expr", [e(x)?]),
        K::Return(x) => node("return", [opt(x, e)?]),
        K::ReturnThread(x) => node("return-thread", [opt(x, e)?]),
        K::ReduceNext(x) => node("reduce-next", [e(x)?]),
        K::ReduceStop => node("reduce-stop", []),
        K::UnsupportedReduceStop => node("unsupported-reduce-stop", []),
        K::Break => node("break", []),
        K::Continue => node("continue", []),
        K::Pass => node("pass", []),
        K::IncDec(x) => node(
            "inc-dec",
            [
                e(&x.target)?,
                Sexp::Symbol(
                    match x.op {
                        HirIncDecOp::Inc => "inc",
                        HirIncDecOp::Dec => "dec",
                    }
                    .into(),
                ),
            ],
        ),
        K::Guard(g) => node(
            "guard",
            g.clauses
                .iter()
                .map(|c| {
                    Ok(node(
                        "clause",
                        [
                            e(&c.cond)?,
                            encode_hir_block(&c.body, i, e)?,
                            encode_span(c.span),
                        ],
                    ))
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?,
        ),
    };
    Ok(node(
        "statement",
        [encode_u64(v.id.0.into()), encode_span(v.span), k],
    ))
}
fn decode_statement(
    v: &Sexp,
    i: &mut Interner,
    d: &Dec<'_>,
    types: Option<&radix_types::TypeTable>,
) -> Result<HirStatement, HirArtifactError> {
    use HirStatementKind as K;
    let a = children(v, "statement", 3)?;
    let (tag, x) = index_tag(&a[2])?;
    let kind = match (tag, x) {
        ("local-statement", [v]) => K::Local(decode_local(v, i, d, types)?),
        ("expr", [v]) => K::Expr(d(v, i)?),
        ("return", [v]) => K::Return(unopt(v, |v| d(v, i))?),
        ("return-thread", [v]) => K::ReturnThread(unopt(v, |v| d(v, i))?),
        ("reduce-next", [v]) => K::ReduceNext(d(v, i)?),
        ("reduce-stop", []) => K::ReduceStop,
        ("unsupported-reduce-stop", []) => K::UnsupportedReduceStop,
        ("break", []) => K::Break,
        ("continue", []) => K::Continue,
        ("pass", []) => K::Pass,
        ("inc-dec", [target, op]) => K::IncDec(HirIncDec {
            target: d(target, i)?,
            op: match op {
                Sexp::Symbol(s) if s == "inc" => HirIncDecOp::Inc,
                Sexp::Symbol(s) if s == "dec" => HirIncDecOp::Dec,
                _ => return Err(invalid("unknown inc-dec op")),
            },
        }),
        ("guard", clauses) => K::Guard(HirGuard {
            clauses: clauses
                .iter()
                .map(|v| {
                    let a = children(v, "clause", 3)?;
                    Ok(HirGuardClause {
                        cond: d(&a[0], i)?,
                        body: decode_block(&a[1], i, d, types)?,
                        span: decode_span(&a[2])?,
                    })
                })
                .collect::<Result<_, HirArtifactError>>()?,
        }),
        _ => return Err(invalid("unknown statement or arity")),
    };
    Ok(HirStatement {
        id: HirId(index_number(&a[0])?),
        span: decode_span(&a[1])?,
        kind,
    })
}
/// Encode a block using the supplied expression encoder.
///
/// # Errors
/// Propagates invalid IDs and expression encoding failures.
pub fn encode_hir_block(v: &HirBlock, i: &Interner, e: &Enc<'_>) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "block",
        [
            node(
                "statements",
                v.statements
                    .iter()
                    .map(|s| encode_statement(s, i, e))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            opt(&v.expr, |x| e(x))?,
            encode_span(v.span),
            node(
                "discipline",
                [
                    Sexp::Bool(v.discipline.pure),
                    Sexp::Bool(v.discipline.readonly),
                    Sexp::Bool(v.discipline.r#static),
                ],
            ),
            opt(&v.breakable, |b| Ok(Sexp::Symbol(breakable(*b).into())))?,
            opt(&v.end, |end| {
                Ok(node(
                    "end",
                    [encode_u64(end.id.0.into()), encode_span(end.span)],
                ))
            })?,
        ],
    ))
}
/// Decode a block using the supplied expression decoder.
///
/// # Errors
/// Rejects malformed nested blocks, statements and expressions.
pub fn decode_hir_block(
    v: &Sexp,
    i: &mut Interner,
    d: &Dec<'_>,
) -> Result<HirBlock, HirArtifactError> {
    decode_block(v, i, d, None)
}

pub(super) fn decode_typed_block(
    v: &Sexp,
    i: &mut Interner,
    d: &Dec<'_>,
    types: &radix_types::TypeTable,
) -> Result<HirBlock, HirArtifactError> {
    decode_block(v, i, d, Some(types))
}

pub(super) fn decode_typed_statement(
    v: &Sexp,
    i: &mut Interner,
    d: &Dec<'_>,
    types: &radix_types::TypeTable,
) -> Result<HirStatement, HirArtifactError> {
    decode_statement(v, i, d, Some(types))
}

fn decode_block(
    v: &Sexp,
    i: &mut Interner,
    d: &Dec<'_>,
    types: Option<&radix_types::TypeTable>,
) -> Result<HirBlock, HirArtifactError> {
    let a = children(v, "block", 6)?;
    let (tag, statements) = index_tag(&a[0])?;
    if tag != "statements" {
        return Err(invalid("expected statements"));
    }
    let statements = statements
        .iter()
        .map(|s| decode_statement(s, i, d, types))
        .collect::<Result<_, _>>()?;
    let discipline = children(&a[3], "discipline", 3)?;
    Ok(HirBlock {
        statements,
        expr: unopt(&a[1], |x| Ok(Box::new(d(x, i)?)))?,
        span: decode_span(&a[2])?,
        discipline: DoDiscipline {
            pure: boolean(&discipline[0])?,
            readonly: boolean(&discipline[1])?,
            r#static: boolean(&discipline[2])?,
        },
        breakable: unopt(&a[4], parse_breakable)?,
        end: unopt(&a[5], |v| {
            let a = children(v, "end", 2)?;
            Ok(HirBlockEnd {
                id: HirSourceAnchorId(index_number(&a[0])?),
                span: decode_span(&a[1])?,
            })
        })?,
    })
}
