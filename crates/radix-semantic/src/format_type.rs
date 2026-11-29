//! Faber-oriented display spelling for semantic types, not target layout or source preservation.
//!
//! Reads a type and its companion type/index arenas and interner; a caller-supplied callback names
//! nominal definitions and aliases. Returns owned text for semantic diagnostics and artifact
//! constraint descriptions, not a type identity for import or linking. Shape/index spelling belongs
//! to `figura.rs`; declaration emission and locale/presentation recovery belong to their respective
//! consumers. Constructor and primitive words here are fixed, not selected from a reader locale.
//!
//! Inputs must be coherent and recursively traversable. The formatter itself only reads arenas,
//! emits no diagnostics, and accesses no files or tools; nominal-name callback effects belong to
//! the caller. Unresolved/error types produce display markers rather than a conversion error;
//! inference substitutions are not consulted. Not every output is parseable source or a lossless
//! type encoding.

use super::{MarkerFamily, Primitive, SemanticMutability, Type, TypeId, TypeTable, format_figura};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};
use radix_types::{AppliedArg, IndexExpr, IndexId};

/// Render one semantic type as Faber-oriented display text using the supplied nominal-name
/// callback.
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
/// order; only the first two are positional. Nested options collapse to one `∪ nihil`. Function
/// text includes parameter/return/error types, but omits parameter modes, optionality, generic
/// declarations, and async/generator flags.
///
/// This infallible display API is not a round-trip serializer: inference yields `_` or `∪`, marker
/// holes retain their family spelling, general unions and unsupported sized numeric families yield
/// `ignotum`, and error types yield `<error>`. Runtime shape origins use `format_figura`'s
/// debug-style marker, and symbolic interval steps are omitted. An empty intersection renders as an
/// empty string; an empty tuple or record retains its container spelling. Union and intersection
/// display does not attempt source precedence reconstruction. None of these spellings proves a
/// type valid, and different semantic types can have the same display text.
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
    let ty = types.get(type_id);

    match ty {
        Type::Primitive(prim) => primitive_to_faber(*prim),
        Type::TensorEdgePolicy(policy) => policy.latin().to_owned(),

        Type::SizedInstans(precision) => format!("instans<{}>", precision.faber_marker()),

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
        Type::BoundedStack { element, capacity } => format!(
            "stack<{}, {}>",
            format_faber_type(*element, types, interner, resolve_def),
            format_capacity(*capacity, types, interner)
        ),
        Type::BoundedTextus { capacity } => {
            format!("textus<{}>", format_capacity(*capacity, types, interner))
        }
        Type::BoundedAscii { capacity } => {
            format!("ascii<{}>", format_capacity(*capacity, types, interner))
        }
        Type::BoundedOcteti { capacity } => {
            format!("lista<b8, {}>", format_capacity(*capacity, types, interner))
        }
        Type::Words { count } => match types.get_index(*count) {
            radix_types::IndexExpr::Literal(n)
                if (1..=radix_types::numeric_width::MAX_WORDS_COUNT).contains(n) =>
            {
                format!("w{n}")
            }
            _ => format!("verba<{}>", format_capacity(*count, types, interner)),
        },
        Type::Pages { count } => match types.get_index(*count) {
            radix_types::IndexExpr::Literal(n)
                if (1..=radix_types::numeric_width::MAX_PAGES_COUNT).contains(n) =>
            {
                format!("p{n}")
            }
            _ => format!("paginae<{}>", format_capacity(*count, types, interner)),
        },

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

        Type::Record(fields) => format_record_type(fields, types, interner, resolve_def),

        Type::Set(elem) => format!(
            "copia<{}>",
            format_faber_type(*elem, types, interner, resolve_def)
        ),

        Type::Promissum(inner) => format!(
            "promissum<{}>",
            format_faber_type(*inner, types, interner, resolve_def)
        ),

        Type::PromissumFailable(success, alternate) => format!(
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
            format_capacity(*width, types, interner)
        ),

        Type::Matrix(elem, shape) => format!(
            "matrix<{}, {}>",
            format_faber_type(*elem, types, interner, resolve_def),
            format_figura(*shape, types, interner)
        ),

        Type::Sparsa(elem, shape) => format!(
            "sparsa<{}, {}>",
            format_faber_type(*elem, types, interner, resolve_def),
            format_figura(*shape, types, interner)
        ),

        Type::Atomic(elem) => format!(
            "atomic<{}>",
            format_faber_type(*elem, types, interner, resolve_def)
        ),
        Type::Complex(elem) => format!(
            "complexus<{}>",
            format_faber_type(*elem, types, interner, resolve_def)
        ),

        Type::Intervallum(bound, step) => {
            let bound = format_faber_type(*bound, types, interner, resolve_def);
            // A literal step other than 1 renders as `intervallum<T, S>`; the
            // canonical step 1 and any symbolic term keep the bare spelling.
            match types.get_index(*step) {
                IndexExpr::Literal(s) if *s != 1 => format!("intervallum<{bound}, {s}>"),
                _ => format!("intervallum<{bound}>"),
            }
        }

        // Width markers already identify the numeric family; do not invent a wrapper spelling.
        // An unexpected primitive/width pairing remains a display fallback, not a repaired type.
        Type::SizedNumeric(prim, width) => match prim {
            Primitive::Numerus | Primitive::Fractus => width.display_marker().into_owned(),
            _ => "ignotum".to_owned(),
        },

        Type::Bits(width) => width.faber_marker().to_owned(),

        Type::ModularWord(width) => format!("modulus<{}>", width.faber_marker()),
        Type::SaturatingWord(width) => format!("saturatus<{}>", width.faber_marker()),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => format!("{}<{}, {lo} … {hi}>", policy.latin(), width.faber_marker()),
        Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        } => format!(
            "{}<{}, {} … {}>",
            policy.latin(),
            width.faber_marker(),
            format_capacity(*lo, types, interner),
            format_capacity(*hi, types, interner)
        ),
        Type::PolicyFloat(policy, width) => {
            let word = match policy {
                radix_types::FloatPolicy::Trapping => "exactus",
                radix_types::FloatPolicy::Saturating => "saturatus",
            };
            format!("{word}<{}>", width.display_marker())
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
                width.display_marker(),
                radix_types::ranged_float_range_display(*lo, *hi, *hi_inclusive)
            )
        }
        Type::SymbolicFloat { sign, exp, mant } => {
            let exp_s = format_capacity(*exp, types, interner);
            let mant_s = format_capacity(*mant, types, interner);
            if matches!(types.get_index(*sign), IndexExpr::Literal(1)) {
                format!("fractus[{exp_s}, {mant_s}]")
            } else {
                let sign_s = format_capacity(*sign, types, interner);
                format!("fractus[{sign_s}, {exp_s}, {mant_s}]")
            }
        }

        Type::Option(inner) => {
            // Optionality is idempotent in this display: repeating `∪ nihil` would obscure the
            // type.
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
            // This is a type summary, not a declaration: source-only parameter metadata is omitted.
            let params: Vec<String> = sig
                .params
                .iter()
                .map(|p| format_faber_type(p.ty, types, interner, resolve_def))
                .collect();
            let ret = format_faber_type(sig.ret, types, interner, resolve_def);
            let mut qualifiers = String::new();
            if sig.is_free {
                qualifiers.push_str(" liber");
            }
            if sig.is_pure {
                qualifiers.push_str(" purus");
            }
            if let Some(err) = sig.err {
                let err = format_faber_type(err, types, interner, resolve_def);
                format!("({}){} → {} ⇥ {}", params.join(", "), qualifiers, ret, err)
            } else {
                format!("({}){} → {}", params.join(", "), qualifiers, ret)
            }
        }

        Type::Param(sym) => interner.resolve(*sym).to_owned(),

        Type::Applied(base, args) => {
            let base_str = format_faber_type(*base, types, interner, resolve_def);
            let args_str: Vec<String> = args
                .iter()
                .map(|arg| match arg {
                    AppliedArg::Type(id) => format_faber_type(*id, types, interner, resolve_def),
                    AppliedArg::Size(id) => format_figura(*id, types, interner),
                    AppliedArg::Via(
                        radix_types::GenericPolicyArg::Policy(sym)
                        | radix_types::GenericPolicyArg::Param(sym),
                    ) => format!("via {}", interner.resolve(*sym)),
                })
                .collect();
            format!("{}<{}>", base_str, args_str.join(", "))
        }

        Type::Infer(_) => "_".to_owned(),
        Type::InferUnion(_) => "∪".to_owned(),
        Type::MarkerHole { family, .. } => match family {
            MarkerFamily::Modulus => "modulus<_>",
            MarkerFamily::Saturatus => "saturatus<_>",
            MarkerFamily::Instans => "instans<_>",
        }
        .to_owned(),
        Type::Tuple(elements) => {
            let args: Vec<String> = elements
                .iter()
                .map(|e| format_faber_type(*e, types, interner, resolve_def))
                .collect();
            format!("iuncta<{}>", args.join(", "))
        }
        Type::Union(_) => "ignotum".to_owned(),
        Type::Intersection(members) => members
            .iter()
            .map(|member| format_faber_type(*member, types, interner, resolve_def))
            .collect::<Vec<_>>()
            .join(" ∩ "),
        Type::Error => "<error>".to_owned(),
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

/// Render structural fields as a deterministic `ratio<name: type, ...>` type summary.
///
/// Empty fields produce `ratio<>`; labels are inserted verbatim, without identifier escaping.
fn format_record_type<F: Fn(DefId) -> String>(
    fields: &FxHashMap<Symbol, TypeId>,
    types: &TypeTable,
    interner: &Interner,
    resolve_def: &F,
) -> String {
    let entries: Vec<String> = sorted_record_fields(fields, interner)
        .into_iter()
        .map(|(name, ty)| {
            format!(
                "{}: {}",
                interner.resolve(name),
                format_faber_type(ty, types, interner, resolve_def)
            )
        })
        .collect();
    format!("ratio<{}>", entries.join(", "))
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

/// Choose the fixed Latin/display spelling, independent of any reader locale pack.
///
/// Byte buffers use their `lista<b8>` surface form. The internal match-result carrier has only a
/// display name; this mapping does not promise parseable source syntax for every primitive.
fn primitive_to_faber(prim: Primitive) -> String {
    match prim {
        Primitive::Ascii => "ascii",
        Primitive::Littera => "littera",
        Primitive::Textus => "textus",
        Primitive::Numerus => "numerus",
        Primitive::Fractus => "fractus",
        Primitive::Bivalens => "bivalens",
        Primitive::Nihil => "nihil",
        Primitive::Vacuum => "vacuum",
        Primitive::Numquam => "numquam",
        Primitive::Ignotum => "ignotum",
        Primitive::Json => "json",
        Primitive::Valor => "valor",
        Primitive::Octeti => "lista<b8>",
        Primitive::Regex => "regex",
        // Internal display name only; there is no source spelling.
        Primitive::Match => "match",
        Primitive::Instans => "instans",
    }
    .to_owned()
}

/// Prefix every bounded container capacity, including an inferred capacity, with `size`.
///
/// Capacity holes are spelled `size _`; bare `_` is reserved for a type hole.
fn format_capacity(capacity: IndexId, types: &TypeTable, interner: &Interner) -> String {
    let figura = format_figura(capacity, types, interner);
    format!("size {figura}")
}
