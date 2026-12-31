//! Faber-oriented display spelling for semantic types, not target layout or source preservation.
//!
//! Reads a type and its companion type/index arenas and interner; a caller-supplied callback names
//! nominal definitions and aliases. Returns owned text for semantic diagnostics and artifact
//! constraint descriptions, not a type identity for import or linking. Shape/index spelling belongs
//! to `figura.rs`; declaration emission and locale/presentation recovery belong to their respective
//! consumers. [`format_faber_type_for_locale`] projects built-in type heads and qualifier keywords
//! through the active [`LocalePack`] so non-`la` diagnostics never leak raw Latin spellings;
//! [`format_faber_type`] retains fixed canonical spellings for internal mangling and artifacts.
//!
//! Inputs must be coherent and recursively traversable. The formatter itself only reads arenas,
//! emits no diagnostics, and accesses no files or tools; nominal-name callback effects belong to
//! the caller. Unresolved/error types produce display markers rather than a conversion error;
//! inference substitutions are not consulted. Not every output is parseable source or a lossless
//! type encoding.

use super::{
    CollectionKind, MarkerFamily, Primitive, SemanticMutability, TensorFamilyKind, Type, TypeId,
    TypeTable, format_figura,
};
use crate::locale::{LocalePack, TypeBindingKind, latin_type_surface};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol, TokenKind, keyword_spelling_for_token};
use radix_types::{AppliedArg, FloatPolicy, IndexExpr, IndexId, IntPolicy};

/// Render one semantic type as canonical Faber display text using the supplied nominal-name
/// callback, independent of any reader locale pack.
///
/// Use [`format_faber_type_for_locale`] for user-facing compiler diagnostics so built-in type and
/// qualifier words match the active reader locale. Keep this canonical entry point for internal
/// symbol mangling, artifact constraint strings, and canonical unit tests.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside its arena, or if `resolve_def` panics.
/// Recursive traversal assumes finite type/index structure; cyclic data is not detected.
pub fn format_faber_type<F: Fn(DefId) -> String>(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolve_def: &F,
) -> String {
    format_faber_type_for_locale(type_id, types, interner, None, resolve_def)
}

/// Render one semantic type as Faber-oriented display text, projecting built-in type heads and
/// qualifier keywords through `locale_pack` when present.
///
/// `type_id` and all reachable types, indices, and symbols must belong to `types` and `interner`.
/// `resolve_def` names struct, enum, interface, and alias definitions from that same analysis; its
/// result is inserted verbatim, without escaping, qualification, or validation. Aliases retain
/// their name rather than displaying the resolved target. The callback can be called repeatedly for
/// the same definition; this walk does not cache its results or constrain its side effects. No
/// inference substitution or declaration lookup runs here; callers needing resolved inference
/// variables must arrange that before formatting.
///
/// Record labels are sorted by spelling for deterministic output independent of hash iteration.
/// Tuple elements, applied arguments, and intersection members retain the type table's stored
/// order; only the first two are positional. Nested options collapse to one `∪ <none>`. Function
/// text includes parameter/return/error types, but omits parameter modes, optionality, generic
/// declarations, and async/generator flags.
///
/// This infallible display API is not a round-trip serializer: inference yields `_` or `∪`, marker
/// holes retain their family spelling, general unions and unsupported sized numeric families yield
/// the locale's unknown type spelling, and error types yield `<error>`. Runtime shape origins use
/// `format_figura`'s debug-style marker, and symbolic interval steps are omitted. An empty
/// intersection renders as an empty string; an empty tuple or record retains its container
/// spelling. Union and intersection display does not attempt source precedence reconstruction.
/// None of these spellings proves a type valid, and different semantic types can have the same
/// display text.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside its arena, or if `resolve_def` panics.
/// Recursive traversal assumes finite type/index structure; cyclic data is not detected.
pub fn format_faber_type_for_locale<F: Fn(DefId) -> String>(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
    resolve_def: &F,
) -> String {
    let ty = types.get(type_id);
    let rec =
        |id: TypeId| format_faber_type_for_locale(id, types, interner, locale_pack, resolve_def);
    let type_word = |kind: TypeBindingKind| surface_for_type(locale_pack, kind);
    let kw_word = |kind: TokenKind| surface_for_keyword(locale_pack, kind);
    let int_width = |width: radix_types::NumericWidth| {
        width.faber_spelling_localized(
            type_word(TypeBindingKind::ParamSigned),
            type_word(TypeBindingKind::ParamUnsigned),
            type_word(TypeBindingKind::Primitive(Primitive::Float)),
        )
    };

    match ty {
        Type::Rational => "rational".to_owned(),
        Type::Primitive(prim) => primitive_to_surface(*prim, locale_pack),
        Type::TensorEdgePolicy(policy) => {
            type_word(TypeBindingKind::TensorEdgePolicy(*policy)).to_owned()
        }

        Type::SizedInstant(precision) => format!(
            "{}<{}>",
            type_word(TypeBindingKind::Primitive(Primitive::Instant)),
            precision.faber_marker()
        ),

        Type::Array(elem) => format!(
            "{}<{}>",
            type_word(TypeBindingKind::Collection(CollectionKind::List)),
            rec(*elem)
        ),

        Type::BoundedArray { element, capacity } => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::Collection(CollectionKind::List)),
            rec(*element),
            format_capacity(*capacity, types, interner, locale_pack)
        ),
        Type::RangedArray { element, min, max } => format!(
            "{}<{}, {min} … {}>",
            type_word(TypeBindingKind::Collection(CollectionKind::List)),
            rec(*element),
            max.map_or_else(|| "∞".to_owned(), |max| max.to_string())
        ),
        Type::Queue(elem) => format!(
            "{}<{}>",
            type_word(TypeBindingKind::Collection(CollectionKind::Queue)),
            rec(*elem)
        ),
        Type::BoundedQueue { element, capacity } => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::Collection(CollectionKind::Queue)),
            rec(*element),
            format_capacity(*capacity, types, interner, locale_pack)
        ),
        Type::Stack(elem) => format!(
            "{}<{}>",
            type_word(TypeBindingKind::Collection(CollectionKind::Stack)),
            rec(*elem)
        ),
        Type::BoundedStack { element, capacity } => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::Collection(CollectionKind::Stack)),
            rec(*element),
            format_capacity(*capacity, types, interner, locale_pack)
        ),
        Type::Heap {
            element,
            capacity,
            direction,
        } => {
            // A bare `heap<T>` is the ascending default, so the direction word
            // is emitted only when it changes the type's identity.
            let mut out = format!(
                "{}<{}",
                type_word(TypeBindingKind::Collection(CollectionKind::Heap)),
                rec(*element)
            );
            if let Some(capacity) = capacity {
                out.push_str(&format!(
                    ", {}",
                    format_capacity(*capacity, types, interner, locale_pack)
                ));
            }
            if *direction != radix_types::HeapDirection::Ascending {
                out.push_str(&format!(
                    ", {} {}",
                    kw_word(TokenKind::Via),
                    locale_pack.map_or(direction.canonical_name(), |pack| pack
                        .contextual_keyword_surface(
                            radix_lexer::KeywordId::Descendens.canonical_key()
                        ))
                ));
            }
            out.push('>');
            out
        }
        Type::BoundedString { capacity } => format!(
            "{}<{}>",
            type_word(TypeBindingKind::Primitive(Primitive::String)),
            format_capacity(*capacity, types, interner, locale_pack)
        ),
        Type::BoundedAscii { capacity } => format!(
            "{}<{}>",
            type_word(TypeBindingKind::Primitive(Primitive::Ascii)),
            format_capacity(*capacity, types, interner, locale_pack)
        ),
        Type::BoundedBytes { capacity } => format!(
            "{}<b8, {}>",
            type_word(TypeBindingKind::Collection(CollectionKind::List)),
            format_capacity(*capacity, types, interner, locale_pack)
        ),
        Type::Pages { count } => format!(
            "{}[{}]",
            type_word(TypeBindingKind::Pages),
            format_capacity(*count, types, interner, locale_pack)
        ),

        Type::Map(key, value) => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::Collection(CollectionKind::Map)),
            rec(*key),
            rec(*value)
        ),

        Type::Ledger(key, value) => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::Collection(CollectionKind::Ledger)),
            rec(*key),
            rec(*value)
        ),

        Type::Record(fields) => {
            format_record_type(fields, types, interner, locale_pack, resolve_def)
        }

        Type::Set(elem) => format!(
            "{}<{}>",
            type_word(TypeBindingKind::Collection(CollectionKind::Set)),
            rec(*elem)
        ),

        Type::Promise(inner) => format!("{}<{}>", kw_word(TokenKind::Fiet), rec(*inner)),

        Type::PromiseFailable(success, alternate) => format!(
            "{}<{} ⇥ {}>",
            kw_word(TokenKind::Fiet),
            rec(*success),
            rec(*alternate)
        ),

        Type::Cursor(inner) => format!("{}<{}>", kw_word(TokenKind::Fiunt), rec(*inner)),

        Type::AsyncCursor(item, alternate) => {
            if types.equals(*alternate, types.primitive(Primitive::Never)) {
                format!("{}<{}>", kw_word(TokenKind::Flumen), rec(*item))
            } else {
                format!(
                    "{}<{} ⇥ {}>",
                    kw_word(TokenKind::Flumen),
                    rec(*item),
                    rec(*alternate)
                )
            }
        }

        Type::Tensor(elem, shape) => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::TensorFamily(TensorFamilyKind::Tensor)),
            rec(*elem),
            format_figura(*shape, types, interner)
        ),

        Type::Vector(elem, width) => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::TensorFamily(TensorFamilyKind::Vector)),
            rec(*elem),
            format_capacity(*width, types, interner, locale_pack)
        ),

        Type::Matrix(elem, shape) => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::TensorFamily(TensorFamilyKind::Matrix)),
            rec(*elem),
            format_figura(*shape, types, interner)
        ),

        Type::Sparse(elem, shape) => format!(
            "{}<{}, {}>",
            type_word(TypeBindingKind::TensorFamily(TensorFamilyKind::Sparse)),
            rec(*elem),
            format_figura(*shape, types, interner)
        ),

        Type::Atomic(elem) => format!(
            "{}<{}>",
            type_word(TypeBindingKind::TensorFamily(TensorFamilyKind::Atomic)),
            rec(*elem)
        ),
        Type::Complex(elem) => format!("{}<{}>", type_word(TypeBindingKind::Complex), rec(*elem)),

        Type::Range(bound, step) => {
            let head = type_word(TypeBindingKind::TensorFamily(TensorFamilyKind::Range));
            let bound = rec(*bound);
            // A literal step other than 1 renders as `<interval><T, S>`; the
            // canonical step 1 and any symbolic term keep the bare spelling.
            match types.get_index(*step) {
                IndexExpr::Literal(s) if *s != 1 => format!("{head}<{bound}, {s}>"),
                _ => format!("{head}<{bound}>"),
            }
        }

        // Width markers already identify the numeric family; do not invent a wrapper spelling.
        // An unexpected primitive/width pairing remains a display fallback, not a repaired type.
        Type::SizedNumeric(prim, width) => match prim {
            Primitive::Int => int_width(*width).into_owned(),
            Primitive::Float => int_width(*width).into_owned(),
            _ => type_word(TypeBindingKind::Primitive(Primitive::Unknown)).to_owned(),
        },

        Type::Bits(width) => {
            if let Some(short) = width.shorthand_marker() {
                short.to_owned()
            } else {
                let head = type_word(TypeBindingKind::ParamBits);
                format!("{head}[{}]", width.bits())
            }
        }

        Type::ModularWord(width) => {
            format!("{}<{}>", kw_word(TokenKind::Modulus), int_width(*width))
        }
        Type::SaturatingWord(width) => format!(
            "{}<{}>",
            type_word(TypeBindingKind::SaturatingWord),
            int_width(*width)
        ),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => format!(
            "{}<{}, {lo} … {hi}>",
            surface_for_int_policy(locale_pack, *policy),
            int_width(*width)
        ),
        Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        } => format!(
            "{}<{}, {} … {}>",
            surface_for_int_policy(locale_pack, *policy),
            int_width(*width),
            format_capacity(*lo, types, interner, locale_pack),
            format_capacity(*hi, types, interner, locale_pack)
        ),
        Type::PolicyFloat(policy, width) => format!(
            "{}<{}>",
            type_word(float_policy_binding(*policy)),
            int_width(*width)
        ),
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => format!(
            "{}<{}, {}>",
            type_word(float_policy_binding(*policy)),
            int_width(*width),
            radix_types::ranged_float_range_display(*lo, *hi, *hi_inclusive)
        ),
        Type::SymbolicFloat { sign, exp, mant } => {
            let head = type_word(TypeBindingKind::Primitive(Primitive::Float));
            let exp_s = format_capacity(*exp, types, interner, locale_pack);
            let mant_s = format_capacity(*mant, types, interner, locale_pack);
            if matches!(types.get_index(*sign), IndexExpr::Literal(1)) {
                format!("{head}[{exp_s}, {mant_s}]")
            } else {
                let sign_s = format_capacity(*sign, types, interner, locale_pack);
                format!("{head}[{sign_s}, {exp_s}, {mant_s}]")
            }
        }
        Type::SymbolicSigned { width } => {
            let head = type_word(TypeBindingKind::ParamSigned);
            let width_s = format_capacity(*width, types, interner, locale_pack);
            format!("{head}[{width_s}]")
        }
        Type::SymbolicUnsigned { width } => {
            let head = type_word(TypeBindingKind::ParamUnsigned);
            let width_s = format_capacity(*width, types, interner, locale_pack);
            format!("{head}[{width_s}]")
        }
        Type::SymbolicBits { width } => {
            if let IndexExpr::Scale { base, factor: 32 } = types.get_index(*width) {
                let head = type_word(TypeBindingKind::Words);
                let count_s = format_capacity(*base, types, interner, locale_pack);
                format!("{head}[{count_s}]")
            } else {
                let head = type_word(TypeBindingKind::ParamBits);
                let width_s = format_capacity(*width, types, interner, locale_pack);
                format!("{head}[{width_s}]")
            }
        }
        Type::SymbolicDecimal { width, scale } => {
            let head = type_word(TypeBindingKind::ParamDecimal);
            let scale_s = format_capacity(*scale, types, interner, locale_pack);
            if matches!(types.get_index(*width), IndexExpr::Literal(64)) {
                format!("{head}[{scale_s}]")
            } else {
                let width_s = format_capacity(*width, types, interner, locale_pack);
                format!("{head}[{width_s}, {scale_s}]")
            }
        }

        Type::Option(inner) => {
            // Optionality is idempotent in this display: repeating `∪ <none>` would obscure the
            // type.
            let inner = rec(flatten_option(*inner, types));
            let nil = type_word(TypeBindingKind::Primitive(Primitive::None));
            format!("{inner} ∪ {nil}")
        }

        Type::Ref(mutability, inner) => {
            let prefix = match mutability {
                SemanticMutability::Immutable => kw_word(TokenKind::De),
                SemanticMutability::Mutable => kw_word(TokenKind::In),
                SemanticMutability::Own => kw_word(TokenKind::Own),
                SemanticMutability::Copy => kw_word(TokenKind::Copy),
            };
            format!("{prefix} {}", rec(*inner))
        }

        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => resolve_def(*def_id),

        Type::Alias(def_id, _resolved) => resolve_def(*def_id),

        Type::Func(sig) => {
            // This is a type summary, not a declaration: source-only parameter metadata is omitted.
            let params: Vec<String> = sig.params.iter().map(|p| rec(p.ty)).collect();
            let ret = rec(sig.ret);
            let mut qualifiers = String::new();
            if sig.is_readonly {
                qualifiers.push(' ');
                qualifiers.push_str(kw_word(TokenKind::Immutata));
            }
            if sig.is_capturing {
                qualifiers.push(' ');
                qualifiers.push_str(kw_word(TokenKind::Captura));
            }
            if sig.is_pure {
                qualifiers.push(' ');
                qualifiers.push_str(kw_word(TokenKind::Purus));
            }
            if sig.is_static {
                qualifiers.push(' ');
                qualifiers.push_str(kw_word(TokenKind::Generis));
            }
            if let Some(err) = sig.err {
                let err = rec(err);
                format!("({}){} → {} ⇥ {}", params.join(", "), qualifiers, ret, err)
            } else {
                format!("({}){} → {}", params.join(", "), qualifiers, ret)
            }
        }

        Type::Param(sym) => interner.resolve(*sym).to_owned(),

        Type::Applied(base, args) => {
            let base_str = rec(*base);
            let via = kw_word(TokenKind::Via);
            let args_str: Vec<String> = args
                .iter()
                .map(|arg| match arg {
                    AppliedArg::Type(id) => rec(*id),
                    AppliedArg::Size(id) => format_figura(*id, types, interner),
                    AppliedArg::Policy(
                        radix_types::GenericPolicyArg::Policy(sym)
                        | radix_types::GenericPolicyArg::Param(sym),
                    ) => format!("{via} {}", interner.resolve(*sym)),
                    AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                        format!("{via} _")
                    }
                })
                .collect();
            format!("{}<{}>", base_str, args_str.join(", "))
        }

        Type::Infer(_) => "_".to_owned(),
        Type::InferUnion(_) => "∪".to_owned(),
        Type::MarkerHole { family, .. } => {
            let head = match family {
                MarkerFamily::Wrapping => kw_word(TokenKind::Modulus),
                MarkerFamily::Saturating => type_word(TypeBindingKind::SaturatingWord),
                MarkerFamily::Instant => type_word(TypeBindingKind::Primitive(Primitive::Instant)),
            };
            format!("{head}<_>")
        }
        Type::Tuple(elements) => {
            let args: Vec<String> = elements.iter().map(|e| rec(*e)).collect();
            format!("{}<{}>", kw_word(TokenKind::Iuncta), args.join(", "))
        }
        Type::Union(members) => {
            if members.is_empty() {
                type_word(TypeBindingKind::Primitive(Primitive::Unknown)).to_owned()
            } else {
                members
                    .iter()
                    .map(|member| rec(*member))
                    .collect::<Vec<_>>()
                    .join(" ∪ ")
            }
        }
        Type::Intersection(members) => members
            .iter()
            .map(|member| rec(*member))
            .collect::<Vec<_>>()
            .join(" ∩ "),
        Type::Space(def_id) => resolve_def(*def_id),
        Type::Point(space) | Type::Field { domain: space, .. } => {
            fn format_space_ref(
                space: &radix_types::SpaceRef,
                types: &TypeTable,
                interner: &Interner,
                via: &str,
                resolve_def: &dyn Fn(DefId) -> String,
                rec: &dyn Fn(TypeId) -> String,
            ) -> String {
                match space {
                    radix_types::SpaceRef::Named(def_id) => resolve_def(*def_id),
                    radix_types::SpaceRef::Apply { base, .. } => format!(
                        "{}(…)",
                        format_space_ref(base, types, interner, via, resolve_def, rec)
                    ),
                    radix_types::SpaceRef::Binder {
                        op, domain, body, ..
                    } => format!(
                        "({} _ ∈ {} {{ {} }})",
                        match op {
                            radix_syntax::SpaceBinderOp::Sum => "∑",
                            radix_syntax::SpaceBinderOp::Product => "∏",
                        },
                        format_space_ref(domain, types, interner, via, resolve_def, rec),
                        format_space_ref(body, types, interner, via, resolve_def, rec),
                    ),
                    radix_types::SpaceRef::Specialize { base, args } => {
                        let base_str =
                            format_space_ref(base, types, interner, via, resolve_def, rec);
                        let args_str: Vec<String> = args
                            .iter()
                            .map(|arg| match arg {
                                AppliedArg::Type(id) => rec(*id),
                                AppliedArg::Size(id) => format_figura(*id, types, interner),
                                AppliedArg::Policy(
                                    radix_types::GenericPolicyArg::Policy(sym)
                                    | radix_types::GenericPolicyArg::Param(sym),
                                ) => format!("{via} {}", interner.resolve(*sym)),
                                AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                                    format!("{via} _")
                                }
                            })
                            .collect();
                        format!("{base_str}<{}>", args_str.join(", "))
                    }
                    radix_types::SpaceRef::Refine { base, .. } => {
                        format_space_ref(base, types, interner, via, resolve_def, rec)
                    }
                    radix_types::SpaceRef::Mapping { domain, codomain } => {
                        let l = format_space_ref(domain, types, interner, via, resolve_def, rec);
                        let r = format_space_ref(codomain, types, interner, via, resolve_def, rec);
                        format!("({l}) → {r}")
                    }
                    radix_types::SpaceRef::Relation { left, right } => {
                        let l = format_space_ref(left, types, interner, via, resolve_def, rec);
                        let r = format_space_ref(right, types, interner, via, resolve_def, rec);
                        format!("(({l}) ↔ ({r}))")
                    }
                    radix_types::SpaceRef::Binary { left, op, right } => {
                        let l = format_space_ref(left, types, interner, via, resolve_def, rec);
                        let r = format_space_ref(right, types, interner, via, resolve_def, rec);
                        let op_str = match op {
                            radix_syntax::SpaceBinOp::Product => "×",
                            radix_syntax::SpaceBinOp::Intersection => "∩",
                            radix_syntax::SpaceBinOp::Union => "∪",
                            radix_syntax::SpaceBinOp::Difference => "∖",
                        };
                        format!("{l} {op_str} {r}")
                    }
                }
            }
            let inner = format_space_ref(
                space,
                types,
                interner,
                kw_word(TokenKind::Via),
                &resolve_def,
                &rec,
            );
            match ty {
                Type::Field {
                    element, layout, ..
                } => {
                    let head =
                        locale_pack.map_or("ager", |pack| pack.contextual_keyword_surface("ager"));
                    let suffix = if *layout == radix_syntax::FieldLayout::Masked {
                        format!(", {} masked", kw_word(TokenKind::Via))
                    } else {
                        String::new()
                    };
                    format!("{head}<{inner}, {}{suffix}>", rec(*element))
                }
                _ => {
                    let punctum = locale_pack.map_or("punctum", |pack| {
                        pack.contextual_keyword_surface(
                            radix_lexer::KeywordId::Punctum.canonical_key(),
                        )
                    });
                    format!("{punctum}<{inner}>")
                }
            }
        }
        Type::Error => "<error>".to_owned(),
    }
}

fn surface_for_type(locale_pack: Option<&LocalePack>, kind: TypeBindingKind) -> &str {
    match locale_pack {
        Some(pack) => pack.type_surface(kind),
        None => latin_type_surface(kind),
    }
}

fn surface_for_keyword(locale_pack: Option<&LocalePack>, kind: TokenKind) -> &str {
    let fallback = keyword_spelling_for_token(&kind);
    match locale_pack {
        Some(pack) => pack.keyword_surface(kind).or(fallback).unwrap_or(""),
        None => fallback.unwrap_or(""),
    }
}

fn surface_for_int_policy(locale_pack: Option<&LocalePack>, policy: IntPolicy) -> &str {
    match policy {
        IntPolicy::Wrapping => surface_for_keyword(locale_pack, TokenKind::Modulus),
        IntPolicy::Saturating => surface_for_type(locale_pack, TypeBindingKind::SaturatingWord),
        IntPolicy::Trapping => surface_for_type(locale_pack, TypeBindingKind::TrappingWord),
    }
}

const fn float_policy_binding(policy: FloatPolicy) -> TypeBindingKind {
    match policy {
        FloatPolicy::Trapping => TypeBindingKind::TrappingWord,
        FloatPolicy::Saturating => TypeBindingKind::SaturatingWord,
    }
}

/// Sort record labels by their resolved spelling rather than hash order or interner slot number.
///
/// This makes equivalent records display alike even when separate analyses intern labels in a
/// different order. Each field's type ID is retained for recursive formatting.
fn sorted_record_fields(
    fields: &FxHashMap<Symbol, TypeId>,
    interner: &Interner,
) -> Vec<(Symbol, TypeId)> {
    let mut ordered: Vec<_> = fields.iter().map(|(&name, &ty)| (name, ty)).collect();
    ordered.sort_by(|(left, _), (right, _)| interner.resolve(*left).cmp(interner.resolve(*right)));
    ordered
}

/// Render structural fields as a deterministic `<record><name: type, ...>` type summary.
///
/// Empty fields produce `<record><>`; labels are inserted verbatim, without identifier escaping.
fn format_record_type<F: Fn(DefId) -> String>(
    fields: &FxHashMap<Symbol, TypeId>,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
    resolve_def: &F,
) -> String {
    let entries: Vec<String> = sorted_record_fields(fields, interner)
        .into_iter()
        .map(|(name, ty)| {
            format!(
                "{}: {}",
                interner.resolve(name),
                format_faber_type_for_locale(ty, types, interner, locale_pack, resolve_def)
            )
        })
        .collect();
    format!(
        "{}<{}>",
        surface_for_type(locale_pack, TypeBindingKind::Ratio),
        entries.join(", ")
    )
}

/// Find the first non-option child so the caller emits the optionality suffix exactly once.
///
/// This is display normalization only: it neither changes the stored wrapper chain nor resolves
/// aliases or inference variables. The caller's finite-graph precondition also applies to the loop.
fn flatten_option(mut type_id: TypeId, types: &TypeTable) -> TypeId {
    while let Type::Option(inner) = types.get(type_id) {
        type_id = *inner;
    }
    type_id
}

/// Spell a primitive type using the active locale pack, or its canonical Latin identity when no
/// pack is supplied.
///
/// Byte buffers use their `<list><b8>` surface form. The internal match-result carrier has only a
/// display name; this mapping does not promise parseable source syntax for every primitive.
fn primitive_to_surface(prim: Primitive, locale_pack: Option<&LocalePack>) -> String {
    match prim {
        Primitive::Bytes => format!(
            "{}<b8>",
            surface_for_type(
                locale_pack,
                TypeBindingKind::Collection(CollectionKind::List)
            )
        ),
        // Internal display name only; there is no source spelling.
        Primitive::Match => "match".to_owned(),
        Primitive::Signed => surface_for_type(locale_pack, TypeBindingKind::ParamSigned).to_owned(),
        Primitive::Unsigned => {
            surface_for_type(locale_pack, TypeBindingKind::ParamUnsigned).to_owned()
        }
        Primitive::Decimal => {
            surface_for_type(locale_pack, TypeBindingKind::ParamDecimal).to_owned()
        }
        other => surface_for_type(locale_pack, TypeBindingKind::Primitive(other)).to_owned(),
    }
}

/// Prefix every bounded container capacity, including an inferred capacity, with the locale's
/// `size` (la `magnitudo`) keyword.
///
/// Without a locale pack, retains `"size"` so canonical display output stays unchanged.
fn format_capacity(
    capacity: IndexId,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
) -> String {
    let figura = format_figura(capacity, types, interner);
    let size_word = match locale_pack {
        Some(pack) => surface_for_keyword(Some(pack), TokenKind::Magnitudo),
        None => "size",
    };
    format!("{size_word} {figura}")
}
