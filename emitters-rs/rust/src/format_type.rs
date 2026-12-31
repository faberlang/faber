//! Canonical Faber type spelling from semantic [`Type`] values.
//!
//! Shared by the Faber pretty-printer and target backends that attach Faber
//! type annotations (Rust tensor comments in Stage 7).

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
// Long emitters stay single-scan by design.
#![allow(clippy::match_same_arms, clippy::too_many_lines)]
use crate::figura::format_figura;
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_types::{IndexId, Primitive, SemanticMutability, Type, TypeId, TypeTable};

/// Recover Faber source type syntax for one resolved [`TypeId`].
pub fn format_faber_type<F: Fn(DefId) -> String>(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolve_def: &F,
) -> String {
    let ty = types.get(type_id);

    match ty {
        Type::Space(def_id) => resolve_def(*def_id),
        Type::Point(space) => format!(
            "punctum<{}>",
            format_space_ref(space, types, interner, resolve_def)
        ),
        Type::Primitive(prim) => primitive_to_faber(*prim),
        Type::TensorEdgePolicy(policy) => policy.latin().to_owned(),

        Type::SizedInstant(precision) => format!("instans<{}>", precision.faber_marker()),

        Type::Array(elem) => format!(
            "lista<{}>",
            format_faber_type(*elem, types, interner, resolve_def)
        ),

        Type::BoundedArray { element, capacity } => format!(
            "lista<{}, {}>",
            format_faber_type(*element, types, interner, resolve_def),
            format_capacity(*capacity, types, interner)
        ),
        Type::RangedArray { element, min, max } => format!(
            "lista<{}, {min} … {}>",
            format_faber_type(*element, types, interner, resolve_def),
            max.map_or_else(|| "∞".to_owned(), |max| max.to_string())
        ),
        Type::Queue(elem) => format!(
            "queue<{}>",
            format_faber_type(*elem, types, interner, resolve_def)
        ),
        Type::BoundedQueue { element, capacity } => format!(
            "queue<{}, {}>",
            format_faber_type(*element, types, interner, resolve_def),
            format_capacity(*capacity, types, interner)
        ),
        Type::Stack(elem) => format!(
            "stack<{}>",
            format_faber_type(*elem, types, interner, resolve_def)
        ),
        Type::Heap {
            element,
            capacity,
            direction,
        } => {
            let mut out = format!(
                "heap<{}",
                format_faber_type(*element, types, interner, resolve_def)
            );
            if let Some(capacity) = capacity {
                out.push_str(&format!(
                    ", {}",
                    format_capacity(*capacity, types, interner)
                ));
            }
            if *direction != radix_types::HeapDirection::Ascending {
                out.push_str(&format!(", via {}", direction.canonical_name()));
            }
            out.push('>');
            out
        }
        Type::BoundedStack { element, capacity } => format!(
            "stack<{}, {}>",
            format_faber_type(*element, types, interner, resolve_def),
            format_capacity(*capacity, types, interner)
        ),
        Type::BoundedString { capacity } => {
            format!("textus<{}>", format_capacity(*capacity, types, interner))
        }
        Type::SymbolicFloat { sign, exp, mant } => {
            let s = format_capacity(*sign, types, interner);
            let e = format_capacity(*exp, types, interner);
            let m = format_capacity(*mant, types, interner);
            format!("fractus[{s}, {e}, {m}]")
        }
        Type::SymbolicSigned { width } => {
            format!(
                "{}[{}]",
                Primitive::Signed.canonical_name(),
                format_capacity(*width, types, interner)
            )
        }
        Type::SymbolicUnsigned { width } => {
            format!(
                "{}[{}]",
                Primitive::Unsigned.canonical_name(),
                format_capacity(*width, types, interner)
            )
        }
        Type::SymbolicBits { width } => {
            format!("bits[{}]", format_capacity(*width, types, interner))
        }
        Type::SymbolicDecimal { width, scale } => {
            format!(
                "{}[{}, {}]",
                Primitive::Decimal.canonical_name(),
                format_capacity(*width, types, interner),
                format_capacity(*scale, types, interner)
            )
        }
        Type::BoundedAscii { capacity } => {
            format!("ascii<{}>", format_capacity(*capacity, types, interner))
        }
        Type::BoundedBytes { capacity } => {
            format!("octeti<{}>", format_capacity(*capacity, types, interner))
        }

        Type::Map(key, value) => format!(
            "tabula<{}, {}>",
            format_faber_type(*key, types, interner, resolve_def),
            format_faber_type(*value, types, interner, resolve_def)
        ),

        Type::Ledger(key, value) => format!(
            "tabulae<{}, {}>",
            format_faber_type(*key, types, interner, resolve_def),
            format_faber_type(*value, types, interner, resolve_def)
        ),

        Type::Record(_) => "ignotum".to_owned(),

        Type::Set(elem) => format!(
            "copia<{}>",
            format_faber_type(*elem, types, interner, resolve_def)
        ),

        Type::Promise(inner) => format!(
            "promissum<{}>",
            format_faber_type(*inner, types, interner, resolve_def)
        ),

        Type::PromiseFailable(success, alternate) => format!(
            "promissum<{} ⇥ {}>",
            format_faber_type(*success, types, interner, resolve_def),
            format_faber_type(*alternate, types, interner, resolve_def)
        ),

        Type::Cursor(inner) => format!(
            "cursor<{}>",
            format_faber_type(*inner, types, interner, resolve_def)
        ),

        Type::AsyncCursor(item, alternate) => format!(
            "async cursor<{} ⇥ {}>",
            format_faber_type(*item, types, interner, resolve_def),
            format_faber_type(*alternate, types, interner, resolve_def)
        ),

        Type::Tensor(elem, shape) => format!(
            "tensor<{}, {}>",
            format_faber_type(*elem, types, interner, resolve_def),
            format_figura(*shape, types, interner)
        ),

        Type::Vector(elem, width) => format!(
            "vector<{}, {}>",
            format_faber_type(*elem, types, interner, resolve_def),
            format_vector_width(*width, types, interner)
        ),

        Type::Matrix(elem, shape) => format!(
            "matrix<{}, {}>",
            format_faber_type(*elem, types, interner, resolve_def),
            format_figura(*shape, types, interner)
        ),

        Type::Sparse(elem, shape) => format!(
            "sparsa<{}, {}>",
            format_faber_type(*elem, types, interner, resolve_def),
            format_figura(*shape, types, interner)
        ),

        Type::Atomic(elem) => format!(
            "atomic<{}>",
            format_faber_type(*elem, types, interner, resolve_def)
        ),

        Type::Range(bound, _) => {
            format!(
                "intervallum<{}>",
                format_faber_type(*bound, types, interner, resolve_def)
            )
        }

        // Bare width marker: the wrapped `numerus<W>` / `fractus<W>` spellings
        // are retired (N7c).
        Type::SizedNumeric(prim, width) => match prim {
            Primitive::Int | Primitive::Float => width.faber_marker().into_owned(),
            _ => "ignotum".to_owned(),
        },

        Type::ModularWord(width) => format!("modulus<{}>", width.faber_marker()),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => format!(
            "{}<{}, {} ‥ {}>",
            policy.latin(),
            width.faber_marker(),
            lo,
            hi + 1
        ),
        Type::WitnessRangedInt { policy, width, .. } => {
            format!("{}<{}>", policy.latin(), width.faber_marker())
        }
        Type::Bits(width) => width.faber_marker().into_owned(),
        Type::Pages { count } => match types.get_index(*count) {
            radix_types::IndexExpr::Literal(n) => format!("pages[{n}]"),
            _ => "pages[N]".to_owned(),
        },
        Type::SaturatingWord(width) => format!("saturatus<{}>", width.faber_marker()),
        Type::PolicyFloat(policy, width) => {
            let word = match policy {
                radix_types::FloatPolicy::Trapping => "exactus",
                radix_types::FloatPolicy::Saturating => "saturatus",
            };
            format!("{word}<{}>", width.faber_marker())
        }
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => {
            let word = match policy {
                radix_types::FloatPolicy::Trapping => "exactus",
                radix_types::FloatPolicy::Saturating => "saturatus",
            };
            format!(
                "{word}<{}, {}>",
                width.faber_marker(),
                radix_types::ranged_float_range_display(*lo, *hi, *hi_inclusive)
            )
        }

        Type::Option(inner) => {
            let inner =
                format_faber_type(flatten_option(*inner, types), types, interner, resolve_def);
            format!("{inner} ∪ nihil")
        }

        Type::Ref(mutability, inner) => {
            let prefix = match mutability {
                SemanticMutability::Immutable => "de",
                SemanticMutability::Mutable => "in",
                SemanticMutability::Own => "own",
                SemanticMutability::Copy => "copy",
            };
            format!(
                "{} {}",
                prefix,
                format_faber_type(*inner, types, interner, resolve_def)
            )
        }

        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => resolve_def(*def_id),

        Type::Alias(def_id, _resolved) => resolve_def(*def_id),

        Type::Func(sig) => {
            let params: Vec<String> = sig
                .params
                .iter()
                .map(|p| format_faber_type(p.ty, types, interner, resolve_def))
                .collect();
            let ret = format_faber_type(sig.ret, types, interner, resolve_def);
            if let Some(err) = sig.err {
                let err = format_faber_type(err, types, interner, resolve_def);
                format!("({}) → {} ⇥ {}", params.join(", "), ret, err)
            } else {
                format!("({}) → {}", params.join(", "), ret)
            }
        }

        Type::Param(sym) => interner.resolve(*sym).to_owned(),

        Type::Applied(base, args) => {
            let base_str = format_faber_type(*base, types, interner, resolve_def);
            let args_str: Vec<String> = args
                .iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => {
                        format_faber_type(*id, types, interner, resolve_def)
                    }
                    radix_types::AppliedArg::Size(id) => {
                        crate::figura::format_figura(*id, types, interner)
                    }
                    radix_types::AppliedArg::Policy(
                        radix_types::GenericPolicyArg::Policy(sym)
                        | radix_types::GenericPolicyArg::Param(sym),
                    ) => format!("via {}", interner.resolve(*sym)),
                    radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                        "via _".to_owned()
                    }
                })
                .collect();
            format!("{}<{}>", base_str, args_str.join(", "))
        }

        Type::Infer(_) => "_".to_owned(),
        Type::InferUnion(_) => "∪".to_owned(),
        Type::MarkerHole { .. } => "_".to_owned(),
        Type::Tuple(_) => "ignotum".to_owned(),
        Type::Union(_) => "ignotum".to_owned(),
        Type::Intersection(members) => {
            let inner: Vec<String> = members
                .iter()
                .map(|member| format_faber_type(*member, types, interner, resolve_def))
                .collect();
            inner.join(" ∩ ")
        }
        Type::Complex(elem) => {
            format!(
                "complexus<{}>",
                format_faber_type(*elem, types, interner, resolve_def)
            )
        }
        Type::Rational => "ratio".to_owned(),
        Type::Field {
            domain,
            element,
            layout,
        } => format!(
            "ager<{}, {}{}>",
            format_space_ref(domain, types, interner, resolve_def),
            format_faber_type(*element, types, interner, resolve_def),
            if *layout == radix_types::FieldLayout::Masked {
                ", via masked"
            } else {
                ""
            }
        ),
        Type::Error => "<error>".to_owned(),
    }
}

fn format_space_ref<F: Fn(DefId) -> String>(
    space: &radix_types::SpaceRef,
    types: &TypeTable,
    interner: &Interner,
    resolve_def: &F,
) -> String {
    use radix_types::{AppliedArg, GenericPolicyArg, SpaceRef};
    match space {
        SpaceRef::Named(def_id) => resolve_def(*def_id),
        SpaceRef::Specialize { base, args } => {
            let args = args
                .iter()
                .map(|arg| match arg {
                    AppliedArg::Type(id) => format_faber_type(*id, types, interner, resolve_def),
                    AppliedArg::Size(id) => format_figura(*id, types, interner),
                    AppliedArg::Policy(
                        GenericPolicyArg::Policy(sym) | GenericPolicyArg::Param(sym),
                    ) => format!("via {}", interner.resolve(*sym)),
                    AppliedArg::Policy(GenericPolicyArg::Infer(_)) => "via _".to_owned(),
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "{}<{args}>",
                format_space_ref(base, types, interner, resolve_def)
            )
        }
        SpaceRef::Refine { base, .. } => format_space_ref(base, types, interner, resolve_def),
        SpaceRef::Apply { base, .. } => format!(
            "{}(…)",
            format_space_ref(base, types, interner, resolve_def)
        ),
        SpaceRef::Binder {
            op, domain, body, ..
        } => format!(
            "({} _ ∈ {} {{ {} }})",
            match op {
                radix_syntax::SpaceBinderOp::Sum => "∑",
                radix_syntax::SpaceBinderOp::Product => "∏",
            },
            format_space_ref(domain, types, interner, resolve_def),
            format_space_ref(body, types, interner, resolve_def),
        ),
        SpaceRef::Mapping { domain, codomain } => format!(
            "({} → {})",
            format_space_ref(domain, types, interner, resolve_def),
            format_space_ref(codomain, types, interner, resolve_def)
        ),
        SpaceRef::Relation { left, right } => format!(
            "({} ↔ {})",
            format_space_ref(left, types, interner, resolve_def),
            format_space_ref(right, types, interner, resolve_def)
        ),
        SpaceRef::Binary { left, op, right } => {
            let op = match op {
                radix_syntax::SpaceBinOp::Product => "×",
                radix_syntax::SpaceBinOp::Intersection => "∩",
                radix_syntax::SpaceBinOp::Union => "∪",
                radix_syntax::SpaceBinOp::Difference => "∖",
            };
            format!(
                "({} {op} {})",
                format_space_ref(left, types, interner, resolve_def),
                format_space_ref(right, types, interner, resolve_def)
            )
        }
    }
}

fn flatten_option(mut type_id: TypeId, types: &TypeTable) -> TypeId {
    while let Type::Option(inner) = types.get(type_id) {
        type_id = *inner;
    }
    type_id
}

fn primitive_to_faber(prim: Primitive) -> String {
    match prim {
        Primitive::Ascii => "ascii",
        Primitive::String => "textus",
        Primitive::Int => "numerus",
        Primitive::Float => "fractus",
        Primitive::Bool => "bivalens",
        Primitive::None => "nihil",
        Primitive::Void => "vacuum",
        Primitive::Never => "numquam",
        Primitive::Unknown => "ignotum",
        Primitive::Json => "json",
        Primitive::Value => "valor",
        Primitive::Bytes => "lista<b8>",
        Primitive::Regex => "regex",
        // RD-3: internal display name only; there is no source spelling.
        Primitive::Match => "match",
        Primitive::Instant => "instans",
        Primitive::Signed | Primitive::Unsigned | Primitive::Decimal => prim.canonical_name(),
    }
    .to_owned()
}

#[cfg(test)]
#[path = "format_type_test.rs"]
mod tests;

/// A bounded head's capacity as written after the `size` marker
/// (`queue<int, size 4>`, `ascii<size 1>`, `ascii<size _>`).
fn format_capacity(capacity: IndexId, types: &TypeTable, interner: &Interner) -> String {
    let figura = format_figura(capacity, types, interner);
    format!("size {figura}")
}

/// A vector width: bracketed tuple extents (`[4]`) stay bare, while scalar
/// widths and holes take the `size` marker (`size 4`, `size _`).
fn format_vector_width(width: IndexId, types: &TypeTable, interner: &Interner) -> String {
    if matches!(types.get_index(width), radix_types::IndexExpr::Tuple(_)) {
        format_figura(width, types, interner)
    } else {
        format_capacity(width, types, interner)
    }
}
