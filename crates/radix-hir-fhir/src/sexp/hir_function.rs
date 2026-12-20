//! Function declarations shared by module items and methods.
use super::*;
use radix_hir::{HirFunction, HirTestBodyBoundary, HirTestMetadata, HirTestModifier};
use radix_syntax::CallablePosture;
use radix_types::TypeTable;

fn rows<'a>(v: &'a Sexp, tag: &str) -> Result<&'a [Sexp], HirArtifactError> {
    let (actual, rows) = index_tag(v)?;
    if actual != tag {
        return Err(invalid("unexpected sequence tag"));
    }
    Ok(rows)
}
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
fn modifier(v: &HirTestModifier, i: &Interner) -> Sexp {
    use HirTestModifier::*;
    match v {
        ExpectedFailure => node("expected-failure", []),
        Only => node("only", []),
        Measure => node("measure", []),
        Skip(s) => node("skip", [encode_symbol(*s, i)]),
        Future(s) => node("future", [encode_symbol(*s, i)]),
        Tag(s) => node("tag", [encode_symbol(*s, i)]),
        OnlyIn(s) => node("only-in", [encode_symbol(*s, i)]),
        Timeout(n) => node("timeout", [encode_i128(i128::from(*n))]),
        Repeat(n) => node("repeat", [encode_i128(i128::from(*n))]),
        Flaky(n) => node("flaky", [encode_i128(i128::from(*n))]),
    }
}
fn read_modifier(v: &Sexp, i: &mut Interner) -> Result<HirTestModifier, HirArtifactError> {
    use HirTestModifier::*;
    let number = |v| i64::try_from(decode_i128(v)?).map_err(|_| invalid("test modifier overflow"));
    Ok(match index_tag(v)? {
        ("expected-failure", []) => ExpectedFailure,
        ("only", []) => Only,
        ("measure", []) => Measure,
        ("skip", [s]) => Skip(decode_symbol(s, i)?),
        ("future", [s]) => Future(decode_symbol(s, i)?),
        ("tag", [s]) => Tag(decode_symbol(s, i)?),
        ("only-in", [s]) => OnlyIn(decode_symbol(s, i)?),
        ("timeout", [n]) => Timeout(number(n)?),
        ("repeat", [n]) => Repeat(number(n)?),
        ("flaky", [n]) => Flaky(number(n)?),
        _ => return Err(invalid("invalid test modifier")),
    })
}
fn test_metadata(v: &HirTestMetadata, i: &Interner) -> Sexp {
    node(
        "test",
        [
            encode_symbol(v.name, i),
            node("suite", v.suite_path.iter().map(|s| encode_symbol(*s, i))),
            node("modifiers", v.modifiers.iter().map(|m| modifier(m, i))),
            v.case_body.map_or(Sexp::Nil, |b| {
                node(
                    "boundary",
                    [encode_u64(b.start.into()), encode_u64(b.end.into())],
                )
            }),
            encode_span(v.span),
            Sexp::Bool(v.is_async),
            node(
                "hook-bodies",
                v.hook_bodies.iter().map(|(b, async_)| {
                    node(
                        "hook-body",
                        [
                            encode_u64(b.start.into()),
                            encode_u64(b.end.into()),
                            Sexp::Bool(*async_),
                        ],
                    )
                }),
            ),
        ],
    )
}
fn read_test(v: &Sexp, i: &mut Interner) -> Result<HirTestMetadata, HirArtifactError> {
    let a = children(v, "test", 7)?;
    Ok(HirTestMetadata {
        name: decode_symbol(&a[0], i)?,
        suite_path: rows(&a[1], "suite")?
            .iter()
            .map(|s| decode_symbol(s, i))
            .collect::<Result<_, _>>()?,
        modifiers: rows(&a[2], "modifiers")?
            .iter()
            .map(|m| read_modifier(m, i))
            .collect::<Result<_, _>>()?,
        case_body: read_opt(&a[3], |v| {
            let b = children(v, "boundary", 2)?;
            let start = index_number(&b[0])?;
            let end = index_number(&b[1])?;
            if start > end {
                return Err(invalid("reversed test boundary"));
            }
            Ok(HirTestBodyBoundary { start, end })
        })?,
        span: decode_span(&a[4])?,
        is_async: boolean(&a[5])?,
        hook_bodies: rows(&a[6], "hook-bodies")?
            .iter()
            .map(|v| {
                let b = children(v, "hook-body", 3)?;
                let start = u32::try_from(index_number(&b[0])?)
                    .map_err(|_| invalid("hook start overflow"))?;
                let end = u32::try_from(index_number(&b[1])?)
                    .map_err(|_| invalid("hook end overflow"))?;
                if start > end {
                    return Err(invalid("reversed hook boundary"));
                }
                Ok((HirTestBodyBoundary { start, end }, boolean(&b[2])?))
            })
            .collect::<Result<_, HirArtifactError>>()?,
    })
}
/// Wire encoding mode for function declarations.
///
/// Legacy schema `169` stores `is_arena` at positional slot `flags[9]`.
/// Canonical `format 1` omits `is_arena` from the positional `(flags ...)` list
/// and encodes it as an optional trailing tagged advisory `(meta (is-arena #true))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FunctionWireMode {
    Legacy169,
    CanonicalV1,
}

/// Encode a complete function declaration, including defaults and test metadata.
///
/// # Errors
/// Rejects invalid identities in the signature or body.
///
/// # Panics
/// Panics if an interned symbol is missing from `i`.
pub fn encode_hir_function(v: &HirFunction, i: &Interner) -> Result<Sexp, HirArtifactError> {
    encode_hir_function_with_mode(v, i, FunctionWireMode::Legacy169)
}

pub(crate) fn encode_hir_function_with_mode(
    v: &HirFunction,
    i: &Interner,
    mode: FunctionWireMode,
) -> Result<Sexp, HirArtifactError> {
    let posture = match v.posture {
        CallablePosture::SyncFinite => "sync-finite",
        CallablePosture::AsyncFinite => "async-finite",
        CallablePosture::SyncStream => "sync-stream",
        CallablePosture::AsyncStream => "async-stream",
    };
    let mut flags = vec![
        Sexp::Bool(v.is_async),
        Sexp::Bool(v.is_generator),
        Sexp::Bool(v.is_capturing),
        Sexp::Bool(v.is_pure),
        Sexp::Bool(v.is_readonly),
        Sexp::Bool(v.is_static),
        Sexp::Bool(v.is_kernel),
        Sexp::Bool(v.field_walk_template),
        Sexp::Bool(v.field_walk_instance),
    ];
    if mode == FunctionWireMode::Legacy169 {
        flags.push(Sexp::Bool(v.is_arena));
    }
    let mut fields = vec![
        encode_symbol(v.name, i),
        node(
            "type-params",
            v.type_params
                .iter()
                .map(|p| encode_hir_type_param(p, i))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        node(
            "parameters",
            v.params
                .iter()
                .map(|p| encode_hir_param(p, i))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        opt(&v.cli_args, |p| encode_hir_param(p, i))?,
        v.ret_ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
        v.err_ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
        opt(&v.body, |b| {
            encode_hir_block(b, i, &|e| encode_hir_expression(e, i))
        })?,
        Sexp::Symbol(posture.into()),
        node("flags", flags),
        opt(&v.test, |t| Ok(test_metadata(t, i)))?,
    ];
    if mode == FunctionWireMode::CanonicalV1 && v.is_arena {
        let mut meta_entries = vec![("is-arena", vec![Sexp::Bool(true)])];
        if let Some(meta) = super::canonical::encode_meta(&mut meta_entries) {
            fields.push(meta);
        }
    }
    Ok(node("function", fields))
}

/// Decode a function declaration using the reconstructed type table.
///
/// # Errors
/// Rejects malformed nested forms and out-of-table types.
pub fn decode_hir_function(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<HirFunction, HirArtifactError> {
    decode_hir_function_with_mode(v, i, types, FunctionWireMode::Legacy169)
}

pub(crate) fn decode_hir_function_with_mode(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
    mode: FunctionWireMode,
) -> Result<HirFunction, HirArtifactError> {
    let (a, is_arena, flags) = match mode {
        FunctionWireMode::Legacy169 => {
            let a = children(v, "function", 10)?;
            let flags = children(&a[8], "flags", 10)?;
            (a, boolean(&flags[9])?, flags)
        }
        FunctionWireMode::CanonicalV1 => {
            let (tag, rest) = index_tag(v)?;
            if tag != "function" || !(10..=11).contains(&rest.len()) {
                return Err(invalid("unexpected node tag or arity"));
            }
            let flags = children(&rest[8], "flags", 9)?;
            let mut is_arena = false;
            if let Some(meta) = rest.get(10) {
                super::canonical::read_meta_tags(meta, |meta_tag, meta_args| {
                    if meta_tag == "is-arena" {
                        let [val] = meta_args else {
                            return Err(invalid("expected single boolean for is-arena meta tag"));
                        };
                        is_arena = boolean(val)?;
                    }
                    Ok(())
                })?;
            }
            (rest, is_arena, flags)
        }
    };
    let posture = match &a[7] {
        Sexp::Symbol(s) => match s.as_str() {
            "sync-finite" => CallablePosture::SyncFinite,
            "async-finite" => CallablePosture::AsyncFinite,
            "sync-stream" => CallablePosture::SyncStream,
            "async-stream" => CallablePosture::AsyncStream,
            _ => return Err(invalid("unknown callable posture")),
        },
        _ => return Err(invalid("expected callable posture")),
    };
    Ok(HirFunction {
        name: decode_symbol(&a[0], i)?,
        type_params: rows(&a[1], "type-params")?
            .iter()
            .map(|p| decode_hir_type_param(p, i, types))
            .collect::<Result<_, _>>()?,
        params: rows(&a[2], "parameters")?
            .iter()
            .map(|p| decode_hir_param(p, i, types))
            .collect::<Result<_, _>>()?,
        cli_args: read_opt(&a[3], |p| decode_hir_param(p, i, types))?,
        ret_ty: super::hir_expr_scope::optional_type(&a[4], types)?,
        err_ty: super::hir_expr_scope::optional_type(&a[5], types)?,
        body: read_opt(&a[6], |b| {
            super::hir_body::decode_typed_block(
                b,
                i,
                &|v, i| decode_hir_expression(v, i, types),
                types,
            )
        })?,
        posture,
        is_async: boolean(&flags[0])?,
        is_generator: boolean(&flags[1])?,
        is_capturing: boolean(&flags[2])?,
        is_pure: boolean(&flags[3])?,
        is_readonly: boolean(&flags[4])?,
        is_static: boolean(&flags[5])?,
        is_arena,
        is_kernel: boolean(&flags[6])?,
        field_walk_template: boolean(&flags[7])?,
        field_walk_instance: boolean(&flags[8])?,
        test: read_opt(&a[9], |t| read_test(t, i))?,
    })
}
