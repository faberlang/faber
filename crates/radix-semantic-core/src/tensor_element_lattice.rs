//! Canonical numeric tensor-element fixtures and ordered conversion-pair enumeration.
//!
//! This catalog removes spelling duplicates for default widths so tests can count semantic
//! pairs rather than aliases. It is deliberately a fixture subset, not an enumeration of every
//! numeric element recognized by the compiler. Pairs are directed: source and destination roles
//! are not interchangeable. Acceptance comes from
//! `numeric_width::tensor_element_conversion_allowed`; this file is not a second conversion policy.
//! Fixture labels and source/type spellings feed conversion tests, while type IDs are interned
//! into a caller-owned table as needed. No input HIR or shape-obligation table is required;
//! this catalog only classifies element pairs, never tensor shape compatibility.
//!
//! Helpers may extend that table and its equality caches. They do not run the generated
//! source, emit target code, or report diagnostics. `tensor_element_lattice_test` pins pair
//! counts; an emission-class count alone does not prove a backend accepts or executes a pair.
//! This distinction matters for narrowing: admission describes a conversion path, not a proof
//! that every source value fits the destination. Value checks belong to conversion lowering
//! and the selected runtime.

use super::numeric_width;
use super::{NumericWidth, Primitive, TypeId, TypeTable};

/// One canonical spelling of a numeric tensor element for conversion fixtures.
///
/// Type construction uses private primitive/width fields rather than the public strings.
/// Changing a copied spec's public spelling changes generated fixture text, not the element
/// type interned by `element_type_id`. Display and fixture spellings do not establish target
/// support, and are not checked for consistency with the private fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorElementSpec {
    /// Stable fixture key, distinguishing numeric family and non-default width.
    pub label: &'static str,
    /// Faber element spelling inserted verbatim by `conversion_source`.
    pub faber: &'static str,
    /// Rust scalar spelling for consumers comparing expected element representations.
    /// This is fixture data, not a request to a Rust type resolver or backend.
    pub rust: &'static str,
    /// Primitive family used for semantic construction independently of fixture spellings.
    prim: Primitive,
    /// `None` selects the bare default; `Some` selects a sized carrier. Default-width aliases
    /// are omitted from `SPECS` so they do not duplicate semantic conversion pairs.
    width: Option<NumericWidth>,
}

/// Ordered canonical numeric element catalog: bare `signatus`/`fractus` and non-default widths.
///
/// Bare entries stand for `i64` and `f64`; their sized aliases are intentionally absent.
/// Enumeration uses the slice order and includes identity pairs. It covers signed/unsigned
/// fixed integers and binary floats other than `bf16`; decimal, unbounded, and nonnumeric
/// elements are outside this fixture catalog, not necessarily outside the language's tensor
/// element rules.
// Legacy numerus labels below are internal-only stable fixture keys, not type spellings;
// generated source uses `faber` and formatters do not consume these labels.
pub const SPECS: &[TensorElementSpec] = &[
    TensorElementSpec {
        label: "numerus",
        faber: "signatus",
        rust: "i64",
        prim: Primitive::Int,
        width: None,
    },
    TensorElementSpec {
        label: "numerus_i8",
        faber: "i8",
        rust: "i8",
        prim: Primitive::Int,
        width: Some(NumericWidth::I8),
    },
    TensorElementSpec {
        label: "numerus_i16",
        faber: "i16",
        rust: "i16",
        prim: Primitive::Int,
        width: Some(NumericWidth::I16),
    },
    TensorElementSpec {
        label: "numerus_i32",
        faber: "i32",
        rust: "i32",
        prim: Primitive::Int,
        width: Some(NumericWidth::I32),
    },
    TensorElementSpec {
        label: "numerus_u8",
        faber: "u8",
        rust: "u8",
        prim: Primitive::Int,
        width: Some(NumericWidth::U8),
    },
    TensorElementSpec {
        label: "numerus_u16",
        faber: "u16",
        rust: "u16",
        prim: Primitive::Int,
        width: Some(NumericWidth::U16),
    },
    TensorElementSpec {
        label: "numerus_u32",
        faber: "u32",
        rust: "u32",
        prim: Primitive::Int,
        width: Some(NumericWidth::U32),
    },
    TensorElementSpec {
        label: "numerus_u64",
        faber: "u64",
        rust: "u64",
        prim: Primitive::Int,
        width: Some(NumericWidth::U64),
    },
    TensorElementSpec {
        label: "fractus",
        faber: "fractus",
        rust: "f64",
        prim: Primitive::Float,
        width: None,
    },
    TensorElementSpec {
        label: "fractus_f32",
        faber: "f32",
        rust: "f32",
        prim: Primitive::Float,
        width: Some(NumericWidth::F32),
    },
];

/// Intern the spec's primitive/default or sized numeric type into `types`.
///
/// Returns an ID meaningful only in that table; repeated construction may reuse an entry.
/// A private `None` width selects the primitive's default width; `Some` interns a sized numeric
/// carrier. Does not parse the spec's strings, validate a shape, or construct a tensor type.
pub fn element_type_id(types: &mut TypeTable, spec: &TensorElementSpec) -> TypeId {
    match spec.width {
        Some(width) => types.sized_numeric(spec.prim, width),
        None => types.primitive(spec.prim),
    }
}

/// Query element-conversion policy for an ordered source/destination pair.
///
/// Interns both element types into `types` and delegates to the shared numeric-width policy.
/// `true` establishes element compatibility only, not shape compatibility or backend support.
/// Source and destination are ordered even when both directions happen to be allowed; do not
/// use this as an assignability test or a value-range proof. The spec's public string fields
/// have no effect on this query.
pub fn conversion_allowed(
    types: &mut TypeTable,
    from: &TensorElementSpec,
    to: &TensorElementSpec,
) -> bool {
    let from_id = element_type_id(types, from);
    let to_id = element_type_id(types, to);
    numeric_width::tensor_element_conversio_allowed(types, from_id, to_id)
}

/// Whether an allowed pair has structurally unequal element types.
///
/// Tests use this as the expected `.convert_elements` emission class: identity needs no
/// conversion, while allowed width changes do. Returns `false` for rejected pairs too, so
/// `false` alone does not prove identity or an allowed no-op. This checks equality, not
/// assignability, and does not inspect emitted code. Both types are interned into `types`.
pub fn needs_convert_elements(
    types: &mut TypeTable,
    from: &TensorElementSpec,
    to: &TensorElementSpec,
) -> bool {
    let from_id = element_type_id(types, from);
    let to_id = element_type_id(types, to);
    numeric_width::tensor_element_conversio_allowed(types, from_id, to_id)
        && !types.equals(from_id, to_id)
}

/// Build an illustrative Faber `incipit` fixture for one ordered element-conversion pair.
///
/// The source uses rank-zero tensor annotations and a `vacua` initializer, then converts
/// to the destination element. Strings are inserted verbatim without parsing or compiling, even
/// for pairs the policy rejects. Reader-locale selection belongs to the test caller.
#[must_use]
pub fn conversion_source(from: &TensorElementSpec, to: &TensorElementSpec) -> String {
    format!(
        "incipit {{\n  sit tensor<{}, []> a ← vacua\n  sit _ b ← a ↦ tensor<{}, []>\n}}",
        from.faber, to.faber
    )
}

/// Build an illustrative Faber `incipit` fixture for one ordered element pair as a
/// shaped conversion `a ↠ <to>`.
///
/// A float source narrowing to an integer names `trunc`, the per-element policy the
/// retired same-shape `↦` pair applied; every other pair carries no `via` tail. This
/// is fixture text only: admission belongs to the scalar conversion rows typecheck
/// applies to each element, not to this catalog.
pub fn shaped_conversion_source(from: &TensorElementSpec, to: &TensorElementSpec) -> String {
    let via = if from.prim == Primitive::Float && to.prim == Primitive::Int {
        " via trunc"
    } else {
        ""
    };
    // Reuse the scalar-arrow fixture's frame so this file owns one Latin frame literal.
    conversion_source(from, to)
        .replacen(" ↦ tensor<", " ↠ ", 1)
        .replace(
            &format!(" {}, []>", to.faber),
            &format!("{}{}", to.faber, via),
        )
}

/// Count the Cartesian product of `SPECS`, including identity pairs, in catalog order.
///
/// Returns `(allowed, rejected, converts)`, where `allowed + rejected == SPECS.len().pow(2)`
/// and `converts` counts allowed pairs with unequal element types. Populates `types` as the
/// pair queries require; no parsing, emission, or runtime acceptance is tested here.
/// `converts` is a subset of `allowed`, not a third disjoint outcome. All counters start at
/// zero for each call, independently of any element types already present in `types`.
pub fn lattice_pair_counts(types: &mut TypeTable) -> (usize, usize, usize) {
    let mut allowed = 0usize;
    let mut rejected = 0usize;
    let mut emits_convert = 0usize;
    // Keep both directions and identities: an unordered-pair count would hide asymmetric
    // conversion rules, while excluding identities would change the admission denominator.
    for from in SPECS {
        let from_id = element_type_id(types, from);
        for to in SPECS {
            let to_id = element_type_id(types, to);
            if numeric_width::tensor_element_conversio_allowed(types, from_id, to_id) {
                allowed += 1;
                if !types.equals(from_id, to_id) {
                    emits_convert += 1;
                }
            } else {
                rejected += 1;
            }
        }
    }
    (allowed, rejected, emits_convert)
}
