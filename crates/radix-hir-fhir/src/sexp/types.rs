use super::*;

/// Encode a semantic type as a canonical kebab-case node. `TypeId` and
/// `IndexId` references travel as source-arena offsets; the caller validates
/// them against the reconstructed arenas. `Record` and `Alias` delegate to
/// the existing field and alias codecs, so record text is independent of
/// source field order and an alias never conflates with its target.
///
/// # Errors
/// Rejects invalid definition identities in nominal and alias positions.
///
/// # Panics
/// Panics if a referenced symbol is absent from `interner`.
pub fn encode_type(value: &Type, interner: &Interner) -> Result<Sexp, HirArtifactError> {
    let ty = |id: &TypeId| encode_u64(u64::from(id.0));
    let ix = |id: &IndexId| encode_u64(u64::from(id.0));
    Ok(match value {
        Type::Rational => node("rational", []),
        Type::Primitive(primitive) => node("primitive", [encode_primitive(*primitive)]),
        Type::TensorEdgePolicy(policy) => node(
            "tensor-edge-policy",
            [encode_builtin_tensor_edge_policy(*policy)],
        ),
        Type::Array(element) => node("array", [ty(element)]),
        Type::BoundedArray { element, capacity } => {
            node("bounded-array", [ty(element), ix(capacity)])
        }
        Type::RangedArray { element, min, max } => node(
            "ranged-array",
            [
                ty(element),
                encode_u64(*min),
                max.map_or(Sexp::Nil, encode_u64),
            ],
        ),
        Type::Queue(element) => node("queue", [ty(element)]),
        Type::BoundedQueue { element, capacity } => {
            node("bounded-queue", [ty(element), ix(capacity)])
        }
        Type::Stack(element) => node("stack", [ty(element)]),
        Type::BoundedStack { element, capacity } => {
            node("bounded-stack", [ty(element), ix(capacity)])
        }
        Type::Heap {
            element,
            capacity,
            direction,
        } => node(
            "heap",
            [
                ty(element),
                capacity.map_or(Sexp::Nil, |capacity| ix(&capacity)),
                Sexp::Symbol(direction.canonical_name().to_owned()),
            ],
        ),
        Type::BoundedString { capacity } => node("bounded-string", [ix(capacity)]),
        Type::BoundedAscii { capacity } => node("bounded-ascii", [ix(capacity)]),
        Type::BoundedBytes { capacity } => node("bounded-bytes", [ix(capacity)]),
        Type::Map(key, val) => node("map", [ty(key), ty(val)]),
        Type::Ledger(key, val) => node("ledger", [ty(key), ty(val)]),
        Type::Record(fields) => encode_record_fields(fields.iter(), interner),
        Type::Set(element) => node("set", [ty(element)]),
        Type::Promise(element) => node("promise", [ty(element)]),
        Type::PromiseFailable(ok, alternate) => node("promise-failable", [ty(ok), ty(alternate)]),
        Type::Cursor(element) => node("cursor", [ty(element)]),
        Type::AsyncCursor(item, alternate) => node("async-cursor", [ty(item), ty(alternate)]),
        Type::Tensor(element, shape) => node("tensor", [ty(element), ix(shape)]),
        Type::Vector(element, size) => node("vector", [ty(element), ix(size)]),
        Type::Matrix(element, shape) => node("matrix", [ty(element), ix(shape)]),
        Type::Sparse(element, shape) => node("sparse", [ty(element), ix(shape)]),
        Type::Atomic(element) => node("atomic", [ty(element)]),
        Type::Range(element, step) => node("range", [ty(element), ix(step)]),
        Type::SizedNumeric(primitive, width) => node(
            "sized-numeric",
            [encode_primitive(*primitive), encode_numeric_width(*width)],
        ),
        Type::Bits(width) => node("bits", [encode_bits_width(*width)]),
        Type::Pages { count } => node("pages", [ix(count)]),
        Type::ModularWord(width) => node("modular-word", [encode_numeric_width(*width)]),
        Type::SaturatingWord(width) => node("saturating-word", [encode_numeric_width(*width)]),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => node(
            "ranged-int",
            [
                encode_int_policy(*policy),
                encode_numeric_width(*width),
                encode_i128(*lo),
                encode_i128(*hi),
            ],
        ),
        Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        } => node(
            "witness-ranged-int",
            [
                encode_int_policy(*policy),
                encode_numeric_width(*width),
                ix(lo),
                ix(hi),
            ],
        ),
        Type::PolicyFloat(policy, width) => node(
            "policy-float",
            [encode_float_policy(*policy), encode_numeric_width(*width)],
        ),
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => node(
            "ranged-float",
            [
                encode_float_policy(*policy),
                encode_numeric_width(*width),
                encode_f64(f64::from_bits(*lo)),
                encode_f64(f64::from_bits(*hi)),
                Sexp::Bool(*hi_inclusive),
            ],
        ),
        Type::SizedInstant(precision) => {
            node("sized-instant", [encode_instans_precision(*precision)])
        }
        Type::Option(inner) => node("option", [ty(inner)]),
        Type::Ref(mode, inner) => node("ref", [encode_semantic_mutability(*mode), ty(inner)]),
        Type::Struct(def) => node("struct", [encode_def_id(*def)?]),
        Type::Enum(def) => node("enum", [encode_def_id(*def)?]),
        Type::Interface(def) => node("interface", [encode_def_id(*def)?]),
        Type::Alias(def, target) => encode_alias(*def, *target)?,
        Type::Func(sig) => encode_func_sig(sig, interner)?,
        Type::Param(name) => node("param", [encode_symbol(*name, interner)]),
        Type::Applied(base, args) => node(
            "applied",
            [ty(base)]
                .into_iter()
                .chain(args.iter().map(|arg| encode_applied_arg(arg, interner))),
        ),
        Type::Infer(var) => node("infer", [encode_infer_var(*var)]),
        Type::InferUnion(var) => node("infer-union", [encode_infer_var(*var)]),
        Type::MarkerHole { family, var } => node(
            "marker-hole",
            [encode_marker_family(*family), encode_infer_var(*var)],
        ),
        Type::Union(members) => node("union", members.iter().map(ty)),
        Type::Intersection(members) => node("intersection", members.iter().map(ty)),
        Type::Tuple(members) => node("tuple", members.iter().map(ty)),
        Type::Error => node("error", []),
        Type::SymbolicFloat { sign, exp, mant } => {
            node("symbolic-float", [ix(sign), ix(exp), ix(mant)])
        }
        Type::Complex(component) => node("complex", [ty(component)]),
        Type::SymbolicSigned { width } => node("symbolic-signed", [ix(width)]),
        Type::SymbolicUnsigned { width } => node("symbolic-unsigned", [ix(width)]),
        Type::SymbolicBits { width } => node("symbolic-bits", [ix(width)]),
        Type::SymbolicDecimal { width, scale } => node("symbolic-decimal", [ix(width), ix(scale)]),
        Type::Space(def_id) => node("space", [encode_def_id(*def_id)?]),
        Type::Point(space_ref) => node("point", [encode_space_ref(space_ref, interner)?]),
        Type::Field {
            domain,
            element,
            layout,
        } => node(
            "field",
            [
                encode_space_ref(domain, interner)?,
                ty(element),
                Sexp::Symbol(
                    match layout {
                        radix_syntax::FieldLayout::Compact => "compact",
                        radix_syntax::FieldLayout::Masked => "masked",
                    }
                    .to_owned(),
                ),
            ],
        ),
    })
}

/// Decode a semantic type node, interning symbols in the destination interner.
/// Arena references remain offsets in the source table; callers must validate
/// them against the reconstructed arenas.
///
/// # Errors
/// Rejects unknown tags, wrong arity, unknown leaves and constraints, and
/// anything the nested codecs refuse.
pub fn decode_type(value: &Sexp, interner: &mut Interner) -> Result<Type, HirArtifactError> {
    let ty = |value: &Sexp| index_number(value).map(TypeId);
    let ix = |value: &Sexp| index_number(value).map(IndexId);
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("rational", []) => Type::Rational,
        ("primitive", [primitive]) => Type::Primitive(decode_primitive(primitive)?),
        ("tensor-edge-policy", [policy]) => {
            Type::TensorEdgePolicy(decode_builtin_tensor_edge_policy(policy)?)
        }
        ("array", [element]) => Type::Array(ty(element)?),
        ("bounded-array", [element, capacity]) => Type::BoundedArray {
            element: ty(element)?,
            capacity: ix(capacity)?,
        },
        ("ranged-array", [element, min, max]) => Type::RangedArray {
            element: ty(element)?,
            min: decode_u64(min)?,
            max: if matches!(max, Sexp::Nil) {
                None
            } else {
                Some(decode_u64(max)?)
            },
        },
        ("queue", [element]) => Type::Queue(ty(element)?),
        ("bounded-queue", [element, capacity]) => Type::BoundedQueue {
            element: ty(element)?,
            capacity: ix(capacity)?,
        },
        ("stack", [element]) => Type::Stack(ty(element)?),
        ("bounded-stack", [element, capacity]) => Type::BoundedStack {
            element: ty(element)?,
            capacity: ix(capacity)?,
        },
        ("heap", [element, capacity, direction]) => Type::Heap {
            element: ty(element)?,
            capacity: if matches!(capacity, Sexp::Nil) {
                None
            } else {
                Some(ix(capacity)?)
            },
            direction: match direction {
                Sexp::Symbol(word) if word == "asc" => radix_types::HeapDirection::Ascending,
                Sexp::Symbol(word) if word == "desc" => radix_types::HeapDirection::Descending,
                _ => return Err(invalid("invalid heap direction")),
            },
        },
        ("bounded-string", [capacity]) => Type::BoundedString {
            capacity: ix(capacity)?,
        },
        ("bounded-ascii", [capacity]) => Type::BoundedAscii {
            capacity: ix(capacity)?,
        },
        ("bounded-bytes", [capacity]) => Type::BoundedBytes {
            capacity: ix(capacity)?,
        },
        ("map", [key, val]) => Type::Map(ty(key)?, ty(val)?),
        ("ledger", [key, val]) => Type::Ledger(ty(key)?, ty(val)?),
        ("record", _) => Type::Record(decode_record_fields(value, interner)?.into_iter().collect()),
        ("set", [element]) => Type::Set(ty(element)?),
        ("promise", [element]) => Type::Promise(ty(element)?),
        ("promise-failable", [ok, alternate]) => Type::PromiseFailable(ty(ok)?, ty(alternate)?),
        ("cursor", [element]) => Type::Cursor(ty(element)?),
        ("async-cursor", [item, alternate]) => Type::AsyncCursor(ty(item)?, ty(alternate)?),
        ("tensor", [element, shape]) => Type::Tensor(ty(element)?, ix(shape)?),
        ("vector", [element, size]) => Type::Vector(ty(element)?, ix(size)?),
        ("matrix", [element, shape]) => Type::Matrix(ty(element)?, ix(shape)?),
        ("sparse", [element, shape]) => Type::Sparse(ty(element)?, ix(shape)?),
        ("atomic", [element]) => Type::Atomic(ty(element)?),
        ("range", [element, step]) => Type::Range(ty(element)?, ix(step)?),
        ("sized-numeric", [primitive, width]) => {
            Type::SizedNumeric(decode_primitive(primitive)?, decode_numeric_width(width)?)
        }
        ("bits", [width]) => Type::Bits(decode_bits_width(width)?),
        ("pages", [count]) => Type::Pages { count: ix(count)? },
        ("modular-word", [width]) => Type::ModularWord(decode_numeric_width(width)?),
        ("saturating-word", [width]) => Type::SaturatingWord(decode_numeric_width(width)?),
        ("ranged-int", [policy, width, lo, hi]) => Type::RangedInt {
            policy: decode_int_policy(policy)?,
            width: decode_numeric_width(width)?,
            lo: decode_i128(lo)?,
            hi: decode_i128(hi)?,
        },
        ("witness-ranged-int", [policy, width, lo, hi]) => Type::WitnessRangedInt {
            policy: decode_int_policy(policy)?,
            width: decode_numeric_width(width)?,
            lo: ix(lo)?,
            hi: ix(hi)?,
        },
        ("policy-float", [policy, width]) => {
            Type::PolicyFloat(decode_float_policy(policy)?, decode_numeric_width(width)?)
        }
        ("ranged-float", [policy, width, lo, hi, Sexp::Bool(hi_inclusive)]) => Type::RangedFloat {
            policy: decode_float_policy(policy)?,
            width: decode_numeric_width(width)?,
            lo: decode_f64(lo)?.to_bits(),
            hi: decode_f64(hi)?.to_bits(),
            hi_inclusive: *hi_inclusive,
        },
        ("sized-instant", [precision]) => Type::SizedInstant(decode_instans_precision(precision)?),
        ("option", [inner]) => Type::Option(ty(inner)?),
        ("ref", [mode, inner]) => Type::Ref(decode_semantic_mutability(mode)?, ty(inner)?),
        ("struct", [def]) => Type::Struct(decode_def_id(def)?),
        ("enum", [def]) => Type::Enum(decode_def_id(def)?),
        ("interface", [def]) => Type::Interface(decode_def_id(def)?),
        ("alias", _) => {
            let (def, target) = decode_alias(value)?;
            Type::Alias(def, target)
        }
        ("func", _) => Type::Func(decode_func_sig(value, interner)?),
        ("param", [name]) => Type::Param(decode_symbol(name, interner)?),
        ("applied", [base, rest @ ..]) => Type::Applied(
            ty(base)?,
            rest.iter()
                .map(|arg| decode_applied_arg(arg, interner))
                .collect::<Result<_, _>>()?,
        ),
        ("infer", [var]) => Type::Infer(decode_infer_var(var)?),
        ("infer-union", [var]) => Type::InferUnion(decode_infer_var(var)?),
        ("marker-hole", [family, var]) => Type::MarkerHole {
            family: decode_marker_family(family)?,
            var: decode_infer_var(var)?,
        },
        ("union", members) => Type::Union(members.iter().map(ty).collect::<Result<_, _>>()?),
        ("intersection", members) => {
            Type::Intersection(members.iter().map(ty).collect::<Result<_, _>>()?)
        }
        ("tuple", members) => Type::Tuple(members.iter().map(ty).collect::<Result<_, _>>()?),
        ("error", []) => Type::Error,
        ("symbolic-float", [sign, exp, mant]) => Type::SymbolicFloat {
            sign: ix(sign)?,
            exp: ix(exp)?,
            mant: ix(mant)?,
        },
        ("complex", [component]) => Type::Complex(ty(component)?),
        ("symbolic-signed", [width]) => Type::SymbolicSigned { width: ix(width)? },
        ("symbolic-unsigned", [width]) => Type::SymbolicUnsigned { width: ix(width)? },
        ("symbolic-bits", [width]) => Type::SymbolicBits { width: ix(width)? },
        ("symbolic-decimal", [width, scale]) => Type::SymbolicDecimal {
            width: ix(width)?,
            scale: ix(scale)?,
        },
        ("space", [def_id]) => Type::Space(decode_def_id(def_id)?),
        ("point", [space_ref]) => Type::Point(decode_space_ref(space_ref, interner)?),
        ("field", [domain, element, layout]) => Type::Field {
            domain: decode_space_ref(domain, interner)?,
            element: ty(element)?,
            layout: match layout {
                Sexp::Symbol(word) if word == "compact" => radix_syntax::FieldLayout::Compact,
                Sexp::Symbol(word) if word == "masked" => radix_syntax::FieldLayout::Masked,
                _ => return Err(invalid("unknown field layout")),
            },
        },
        _ => return Err(invalid("unexpected type tag or arity")),
    })
}

fn encode_space_ref(
    value: &radix_types::SpaceRef,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    use radix_types::SpaceRef;

    Ok(match value {
        SpaceRef::Named(def_id) => node("named", [encode_def_id(*def_id)?]),
        SpaceRef::Specialize { base, args } => node(
            "specialize",
            [
                encode_space_ref(base, interner)?,
                node(
                    "args",
                    args.iter()
                        .map(|arg| super::generic::encode_applied_arg(arg, interner))
                        .collect::<Vec<_>>(),
                ),
            ],
        ),
        SpaceRef::Refine { base, span } => node(
            "refine",
            [
                encode_space_ref(base, interner)?,
                encode_u64(u64::from(span.0)),
                encode_u64(u64::from(span.1)),
            ],
        ),
        SpaceRef::Apply { base, span } => node(
            "apply",
            [
                encode_space_ref(base, interner)?,
                encode_u64(u64::from(span.0)),
                encode_u64(u64::from(span.1)),
            ],
        ),
        SpaceRef::Binder {
            op,
            domain,
            body,
            span,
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
                encode_space_ref(domain, interner)?,
                encode_space_ref(body, interner)?,
                encode_u64(u64::from(span.0)),
                encode_u64(u64::from(span.1)),
            ],
        ),
        SpaceRef::Relation { left, right } => node(
            "relation",
            [
                encode_space_ref(left, interner)?,
                encode_space_ref(right, interner)?,
            ],
        ),
        SpaceRef::Mapping { domain, codomain } => node(
            "mapping",
            [
                encode_space_ref(domain, interner)?,
                encode_space_ref(codomain, interner)?,
            ],
        ),
        SpaceRef::Binary { left, op, right } => node(
            "binary",
            [
                encode_space_ref(left, interner)?,
                super::leaf::encode_space_bin_op(*op),
                encode_space_ref(right, interner)?,
            ],
        ),
    })
}

fn decode_space_ref(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<radix_types::SpaceRef, HirArtifactError> {
    use radix_types::SpaceRef;

    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("named", [def_id]) => SpaceRef::Named(decode_def_id(def_id)?),
        ("specialize", [base, args_node]) => {
            let (args_tag, raw_args) = index_tag(args_node)?;
            if args_tag != "args" {
                return Err(invalid("expected args list in space specialize"));
            }
            let decoded_args = raw_args
                .iter()
                .map(|item| super::generic::decode_applied_arg(item, interner))
                .collect::<Result<Vec<_>, _>>()?;
            SpaceRef::Specialize {
                base: Box::new(decode_space_ref(base, interner)?),
                args: decoded_args,
            }
        }
        ("refine", [base, start, end]) => {
            let start = index_number(start)?;
            let end = index_number(end)?;
            if start > end {
                return Err(invalid("invalid space refine span"));
            }
            SpaceRef::Refine {
                base: Box::new(decode_space_ref(base, interner)?),
                span: (start, end),
            }
        }
        ("apply", [base, start, end]) => {
            let start = index_number(start)?;
            let end = index_number(end)?;
            if start > end {
                return Err(invalid("invalid space application span"));
            }
            SpaceRef::Apply {
                base: Box::new(decode_space_ref(base, interner)?),
                span: (start, end),
            }
        }
        ("binder", [op, domain, body, start, end]) => {
            let op = match op {
                Sexp::Symbol(s) if s == "sum" => radix_syntax::SpaceBinderOp::Sum,
                Sexp::Symbol(s) if s == "product" => radix_syntax::SpaceBinderOp::Product,
                _ => return Err(invalid("unexpected space binder operator")),
            };
            let start = index_number(start)?;
            let end = index_number(end)?;
            if start > end {
                return Err(invalid("invalid space binder span"));
            }
            SpaceRef::Binder {
                op,
                domain: Box::new(decode_space_ref(domain, interner)?),
                body: Box::new(decode_space_ref(body, interner)?),
                span: (start, end),
            }
        }
        ("relation", [left, right]) => SpaceRef::Relation {
            left: Box::new(decode_space_ref(left, interner)?),
            right: Box::new(decode_space_ref(right, interner)?),
        },
        ("mapping", [domain, codomain]) => SpaceRef::Mapping {
            domain: Box::new(decode_space_ref(domain, interner)?),
            codomain: Box::new(decode_space_ref(codomain, interner)?),
        },
        ("binary", [left, op, right]) => SpaceRef::Binary {
            left: Box::new(decode_space_ref(left, interner)?),
            op: super::leaf::decode_space_bin_op(op)?,
            right: Box::new(decode_space_ref(right, interner)?),
        },
        _ => return Err(invalid("unexpected space ref tag or arity")),
    })
}
