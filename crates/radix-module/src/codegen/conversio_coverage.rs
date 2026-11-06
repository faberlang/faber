//! Read-only predictions for conversion coverage at type-family granularity.
//!
//! The conversion (`↦`) analog of `super::coverage`. Where the `HIR` coverage
//! matrix asks "can target X lower grammar production Y over the corpus", this
//! matrix asks "can target X lower the `↦` operator for the family pair
//! (src, tgt)". The universe is the **type-family** cartesian product, not a
//! source-fixture inventory. Inputs are ordered family pairs and a local prediction
//! column; the output is one tier, without diagnostics, mutation, I/O, HIR lowering,
//! or MIR validation. Optional type attribution borrows a coherent type arena;
//! direct family classification requires no side tables at all.
//!
//! The rejection predicate runs first for every target. HIR-oriented branches then
//! distinguish explicit modeled arms from fallback paths; MIR-oriented branches
//! return dedicated or not-emitted without a fallback tier. Per-target exclusions
//! take precedence over dedicated-arm checks within their branch.
//!
//! These are hand-maintained rules, not target availability or execution results.
//! Agreement with every current semantic/emit path is not verified here. Width,
//! element type, shape, literal requirements, conversion modifiers, and runtime
//! value correctness cannot be established from a family cell. In particular,
//! the Wasm rule deliberately models only a small text/scalar subset.
//!
//! | Glyph | Tier | Meaning |
//! |---|---|---|
//! | ✓ | `Dedicated` | a dedicated path is present in the local prediction |
//! | ◐ | `Fallback` | no rejection or dedicated path is modeled; output may not compile |
//! | ✕ | `Rejected` | the target-independent rejection model excludes the pair |
//! | — | `NotEmitted` | the selected column excludes an otherwise admitted pair |
//!
//! Tier precedence for one (src, tgt, target) cell:
//!
//! ```text
//! Rejected  >  NotEmitted  >  Dedicated  >  Fallback
//! ```
//!
//! `Rejected` is target-independent and approximates the semantic conversion policy
//! owned by `crates/radix-semantic/src/passes/typecheck/convert.rs`. Other tiers model
//! target dispatch locally; no backend is queried. Production admission lives in the
//! semantic checker and `crate::codegen`, not in this reporting model. A tier is not
//! a structured emission error and must not substitute for those checks.
//!
//! ## Family-level granularity
//!
//! v1 treats each aggregate family (`tensor`, `vector`, `matrix`, `sparsa`,
//! `intervallum`) as one cell. Conditional rejections that depend on concrete
//! type instances — element mismatch, shape mismatch, literal-required sources,
//! sized-numeric widths (e.g. ``fractus<f32>``) — are NOT family-level verdicts.
//! Each cell collapses those distinctions to one prediction; see
//! `grammar/CONVERSIO_MATRIX.md` for the matrix vocabulary and conditional cases.
//!
//! ## Honesty scope
//!
//! This reports modeled lowering structure, not runtime value correctness. A
//! `Dedicated` cell does not establish that concrete HIR typechecks, that lowering
//! produces validated MIR, or that target code compiles or produces correct values.
//! Focused tests in `conversio_coverage_test.rs` pin this model's domain and rules;
//! they do not execute conversions on the predicted targets.

/// Four-tier conversion prediction, independent of actual compiler admission.
///
/// Returned tiers are mutually exclusive for a cell, not accumulated evidence or
/// an ordering implemented by this enum. The classifier applies rejection and
/// target exclusions before selecting a dedicated path or fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConversioCoverage {
    /// ✓ the model identifies an explicit lowering path for this family pair.
    Dedicated,
    /// ◐ no modeled dedicated arm; a fallback may be reached and need not compile.
    Fallback,
    /// ✕ the model rejects the pair independently of the selected target.
    Rejected,
    /// — admitted by the rejection model but excluded by the target prediction.
    NotEmitted,
}

impl ConversioCoverage {
    /// Return the display glyph: `✓`, `◐`, `✕`, or `—`, respectively.
    #[must_use]
    pub fn glyph(self) -> &'static str {
        match self {
            Self::Dedicated => "✓",
            Self::Fallback => "◐",
            Self::Rejected => "✕",
            Self::NotEmitted => "—",
        }
    }

    /// Return the stable lowercase tier label; not-emitted uses a hyphen.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Dedicated => "dedicated",
            Self::Fallback => "fallback",
            Self::Rejected => "rejected",
            Self::NotEmitted => "not-emitted",
        }
    }
}

/// Coarse type-family universe for the conversion matrix.
///
/// One row/column per family. Numeric widths, aggregate elements and shapes,
/// instant precision, and the recognized cursor/promise wrappers collapse into
/// their matching family. Other wrappers are not automatically peeled by attribution.
/// There is no row for every possible semantic type; absence from this universe is
/// not a semantic rejection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConversioTypeFamily {
    // Scalar lane (HIR).
    /// Integer family, including sized integers recognized by `from_type`.
    Numerus,
    /// Floating-point family, including sized floats recognized by `from_type`.
    Fractus,
    /// Boolean scalar family.
    Bivalens,
    /// Text scalar family; bounded text variants are not mapped by `from_type`.
    Textus,
    /// ASCII scalar family; bounded ASCII variants are not mapped by `from_type`.
    Ascii,
    /// Byte-buffer primitive family, distinct from arrays of numeric elements.
    Octeti,
    // Dynamic / data lane (HIR).
    /// Regular-expression value family.
    Regex,
    /// JSON value family, distinct from the dynamic `Valor` carrier.
    Json,
    /// Dynamic value-carrier family.
    Valor,
    /// Instant family, collapsing both primitive and sized precisions.
    Instans,
    /// Modular-word family, collapsing word widths but not other arithmetic-policy types.
    Modulus,
    // Collection lane (HIR).
    /// Array family, collapsing ordinary, bounded, and ranged array forms.
    Lista,
    /// Map family, ignoring key and value types.
    Tabula,
    /// Set family, ignoring element type.
    Copia,
    /// Interval family, ignoring element and bound details.
    Intervallum,
    // ML aggregate lane (systems).
    /// Tensor family, ignoring element type, rank, and shape.
    Tensor,
    /// Vector family, ignoring element type and lane count.
    Vector,
    /// Matrix family, ignoring element type and dimensions.
    Matrix,
    /// Sparse tensor family, ignoring element type and shape.
    Sparsa,
    // Stream / async lane (cross).
    /// Cursor family, combining synchronous and asynchronous cursors.
    Cursor,
    /// Promise family, combining ordinary and failable promises.
    Promissum,
}

impl ConversioTypeFamily {
    /// Every tracked family in stable row/column order; not a list of all semantic types.
    /// Matrix consumers should iterate this slice rather than infer a numeric enum range.
    pub const ALL: &[Self] = &[
        Self::Numerus,
        Self::Fractus,
        Self::Bivalens,
        Self::Textus,
        Self::Ascii,
        Self::Octeti,
        Self::Regex,
        Self::Json,
        Self::Valor,
        Self::Instans,
        Self::Modulus,
        Self::Lista,
        Self::Tabula,
        Self::Copia,
        Self::Intervallum,
        Self::Tensor,
        Self::Vector,
        Self::Matrix,
        Self::Sparsa,
        Self::Cursor,
        Self::Promissum,
    ];

    /// Return an exhaustive spelling anchor for the family domain.
    ///
    /// The wildcard-free match forces new variants to choose a spelling. Companion
    /// tests compare `ALL` against explicit expected names and compare this method
    /// with `name`; a length-only check would miss replacing one family with another.
    #[must_use]
    pub fn universe_spelling(self) -> &'static str {
        match self {
            Self::Numerus => "numerus",
            Self::Fractus => "fractus",
            Self::Bivalens => "bivalens",
            Self::Textus => "textus",
            Self::Ascii => "ascii",
            Self::Octeti => "octeti",
            Self::Regex => "regex",
            Self::Json => "json",
            Self::Valor => "valor",
            Self::Instans => "instans",
            Self::Modulus => "modulus",
            Self::Lista => "lista",
            Self::Tabula => "tabula",
            Self::Copia => "copia",
            Self::Intervallum => "intervallum",
            Self::Tensor => "tensor",
            Self::Vector => "vector",
            Self::Matrix => "matrix",
            Self::Sparsa => "sparsa",
            Self::Cursor => "cursor",
            Self::Promissum => "promissum",
        }
    }

    /// Return the canonical lowercase row/column label, independent of reader locale.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Numerus => "numerus",
            Self::Fractus => "fractus",
            Self::Bivalens => "bivalens",
            Self::Textus => "textus",
            Self::Ascii => "ascii",
            Self::Octeti => "octeti",
            Self::Regex => "regex",
            Self::Json => "json",
            Self::Valor => "valor",
            Self::Instans => "instans",
            Self::Modulus => "modulus",
            Self::Lista => "lista",
            Self::Tabula => "tabula",
            Self::Copia => "copia",
            Self::Intervallum => "intervallum",
            Self::Tensor => "tensor",
            Self::Vector => "vector",
            Self::Matrix => "matrix",
            Self::Sparsa => "sparsa",
            Self::Cursor => "cursor",
            Self::Promissum => "promissum",
        }
    }

    /// Attribute a semantic type to a tracked family without resolving aliases.
    ///
    /// Recognizes only the explicitly matched constructors. Numeric widths,
    /// instant precision, collection details, and cursor/promise wrappers are
    /// discarded. `None` means untracked, including optional/reference/alias,
    /// nominal/record, policy-numeric, and bounded-string forms; it is not an
    /// unsupported-conversion verdict. The type is borrowed without mutation.
    /// Child type IDs are not traversed or validated: a recognized aggregate constructor
    /// is enough to assign a family even though its concrete conversion may be invalid.
    #[must_use]
    pub fn from_type(ty: &crate::semantic::Type) -> Option<Self> {
        use crate::semantic::{Primitive, Type};
        match ty {
            Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => Some(Self::Numerus),
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => Some(Self::Fractus),
            Type::Primitive(Primitive::Bivalens) => Some(Self::Bivalens),
            Type::Primitive(Primitive::Textus) => Some(Self::Textus),
            Type::Primitive(Primitive::Ascii) => Some(Self::Ascii),
            Type::Primitive(Primitive::Octeti) => Some(Self::Octeti),
            Type::Primitive(Primitive::Regex) => Some(Self::Regex),
            Type::Primitive(Primitive::Json) => Some(Self::Json),
            Type::Primitive(Primitive::Valor) => Some(Self::Valor),
            Type::Primitive(Primitive::Instans) | Type::SizedInstans(_) => Some(Self::Instans),
            Type::ModularWord(_) => Some(Self::Modulus),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => Some(Self::Lista),
            Type::Map(_, _) => Some(Self::Tabula),
            Type::Set(_) => Some(Self::Copia),
            Type::Intervallum(..) => Some(Self::Intervallum),
            Type::Tensor(_, _) => Some(Self::Tensor),
            Type::Vector(_, _) => Some(Self::Vector),
            Type::Matrix(_, _) => Some(Self::Matrix),
            Type::Sparsa(_, _) => Some(Self::Sparsa),
            Type::Cursor(_) | Type::AsyncCursor(_, _) => Some(Self::Cursor),
            Type::Promissum(_) | Type::PromissumFailable(_, _) => Some(Self::Promissum),
            _ => None,
        }
    }

    /// Resolve an arena-local type ID, then apply `from_type` without alias peeling.
    ///
    /// `id` must belong to `types`; a numerically valid ID from another arena can
    /// silently classify the wrong type. `None` has the same untracked meaning as
    /// in `from_type`, not a missing arena entry.
    ///
    /// # Panics
    ///
    /// Panics through `TypeTable::get` if `id` is outside the table.
    #[must_use]
    pub fn from_type_id(types: &crate::semantic::TypeTable, id: crate::semantic::TypeId) -> Option<Self> {
        Self::from_type(types.get(id))
    }
}

/// Prediction columns, distinct from the driver's available-target inventory.
///
/// Variants select local rules even when their corresponding emitters are not
/// compiled in. A variant or a dedicated prediction does not establish a public
/// product route, toolchain availability, or execution support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConversioCoverageTarget {
    /// Rust HIR prediction: dedicated scalar/composite arms or a fallback.
    Rust,
    /// TypeScript HIR prediction: modular words and tensor-to-bytes are excluded.
    TypeScript,
    /// Go HIR prediction: excludes unrepresentable families and both byte/tensor directions.
    Go,
    /// Faber source re-emission prediction: every non-rejected pair is dedicated.
    Faber,
    /// LLVM-text prediction: both families must be in the modeled value set.
    LlvmText,
    /// Wasm-text prediction: only the modeled text/scalar parse/render subset.
    WasmText,
    /// Binary Wasm prediction, sharing the Wasm-text rule without checking encoding.
    Wasm,
    /// WGSL-text prediction: every non-rejected pair is not-emitted.
    WgslText,
    /// Structural S-expression prediction, including byte/tensor pairs.
    SexpStructural,
    /// Executable S-expression prediction, excluding both byte/tensor directions.
    Sexp,
}

impl ConversioCoverageTarget {
    /// Return the canonical prediction-column label, not a feature-availability check.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "ts",
            Self::Go => "go",
            Self::Faber => "faber",
            Self::LlvmText => "llvm-text",
            Self::WasmText => "wasm-text",
            Self::Wasm => "wasm",
            Self::WgslText => "wgsl-text",
            Self::SexpStructural => "sexp-struct",
            Self::Sexp => "sexp",
        }
    }

    /// All modeled columns in stable order: HIR-oriented first, then MIR-oriented.
    pub const ALL: &[Self] = &[
        Self::Rust,
        Self::TypeScript,
        Self::Go,
        Self::Faber,
        Self::LlvmText,
        Self::WasmText,
        Self::Wasm,
        Self::WgslText,
        Self::SexpStructural,
        Self::Sexp,
    ];
}

/// Predict the coverage tier for one (src, tgt, target) cell without emitting.
///
/// `src` and `tgt` are ordered: reversing them can change the verdict. All enum
/// combinations produce a tier without HIR, arena access, mutation, or I/O. The
/// target-independent rejection model wins over every target rule. A returned
/// dedicated tier records a modeled path, not a concrete typechecking, emission,
/// or runtime proof.
#[must_use]
pub fn classify_conversio_coverage(
    src: ConversioTypeFamily,
    tgt: ConversioTypeFamily,
    target: ConversioCoverageTarget,
) -> ConversioCoverage {
    if semantic_conversio_rejected(src, tgt) {
        return ConversioCoverage::Rejected;
    }
    match target {
        ConversioCoverageTarget::Rust => {
            if rust_has_dedicated_conversio_arm(src, tgt) {
                ConversioCoverage::Dedicated
            } else {
                ConversioCoverage::Fallback
            }
        }
        ConversioCoverageTarget::TypeScript => {
            // Keep the byte/tensor prediction asymmetric: TypeScript models
            // decoding but excludes encoding before the shared dedicated set.
            if driver_modular_word_blocked(src, tgt)
                || (src == ConversioTypeFamily::Tensor && tgt == ConversioTypeFamily::Octeti)
            {
                ConversioCoverage::NotEmitted
            } else if ts_has_dedicated_conversio_arm(src, tgt) {
                ConversioCoverage::Dedicated
            } else {
                ConversioCoverage::Fallback
            }
        }
        ConversioCoverageTarget::Go => {
            // Modular words have a Go prediction of their own; the TypeScript
            // modular-word exclusion must not be applied to this branch.
            if go_family_unrepresentable(src) || go_family_unrepresentable(tgt) || octeti_tensor_declined(src, tgt) {
                // Representation exclusions outrank any shared scalar-arm rule;
                // a fallback cannot supply a missing target value representation.
                ConversioCoverage::NotEmitted
            } else if go_has_dedicated_conversio_arm(src, tgt) {
                ConversioCoverage::Dedicated
            } else {
                ConversioCoverage::Fallback
            }
        }
        ConversioCoverageTarget::Faber => {
            // Printing the conversion syntax requires no target coercion arm;
            // all pairs surviving this module's rejection model use that path.
            ConversioCoverage::Dedicated
        }
        ConversioCoverageTarget::LlvmText => {
            if mir_llvm_text_lowers_conversio(src, tgt) {
                ConversioCoverage::Dedicated
            } else {
                ConversioCoverage::NotEmitted
            }
        }
        // Text and binary Wasm share the same family prediction; encoding
        // constraints are not represented by a conversion cell.
        ConversioCoverageTarget::WasmText | ConversioCoverageTarget::Wasm => {
            if wasm_text_lowers_conversio(src, tgt) {
                ConversioCoverage::Dedicated
            } else {
                ConversioCoverage::NotEmitted
            }
        }
        // No conversion path is modeled for the shader-text column.
        ConversioCoverageTarget::WgslText => ConversioCoverage::NotEmitted,
        // Both S-expression columns share a modeled pair set; the executable
        // column additionally excludes byte/tensor reinterpretation.
        ConversioCoverageTarget::SexpStructural | ConversioCoverageTarget::Sexp => {
            // Structural representation does not imply executable conversion;
            // retain the executable column's extra exclusion before the allow-list.
            if target == ConversioCoverageTarget::Sexp && octeti_tensor_declined(src, tgt) {
                ConversioCoverage::NotEmitted
            } else if sexp_lowers_conversio(src, tgt) {
                ConversioCoverage::Dedicated
            } else {
                ConversioCoverage::NotEmitted
            }
        }
    }
}

/// Identify either byte-buffer/tensor direction before generic arm prediction.
/// Go and executable S-expression columns exclude both; TypeScript excludes only
/// tensor-to-bytes. Endianness and shape cannot be inspected at this granularity.
fn octeti_tensor_declined(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    matches!(
        (src, tgt),
        (ConversioTypeFamily::Octeti, ConversioTypeFamily::Tensor)
            | (ConversioTypeFamily::Tensor, ConversioTypeFamily::Octeti)
    )
}

/// Shared S-expression pair allow-list, evaluated after semantic rejection.
/// Includes collection projections, dynamic-value bridges, tensor and text
/// targets, selected numeric coercions, and vector identity. A regex source is
/// excluded before the later text-target match can admit it.
fn sexp_lowers_conversio(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    // The regex-source exclusion intentionally outranks the text formatting set
    // below, which still lists Regex among its candidate source families.
    if src == ConversioTypeFamily::Regex {
        return false;
    }
    // Map/list projection is a dedicated prediction independent of its key/value
    // selector, which the family pair cannot encode.
    if src == ConversioTypeFamily::Tabula && tgt == ConversioTypeFamily::Lista {
        return true;
    }
    // Flat tensor/list projection is distinct from construction of a tensor target.
    if src == ConversioTypeFamily::Tensor && tgt == ConversioTypeFamily::Lista {
        return true;
    }
    let boxable = |family: ConversioTypeFamily| {
        matches!(
            family,
            ConversioTypeFamily::Numerus
                | ConversioTypeFamily::Fractus
                | ConversioTypeFamily::Bivalens
                | ConversioTypeFamily::Textus
        )
    };
    // Scalar and selected composite boxing are explicit predictions; nominal
    // values are outside the family universe and cannot be attributed here.
    let composite_source = matches!(
        src,
        ConversioTypeFamily::Lista | ConversioTypeFamily::Tabula | ConversioTypeFamily::Tensor
    );
    if tgt == ConversioTypeFamily::Valor && (boxable(src) || src == ConversioTypeFamily::Modulus || composite_source) {
        return true;
    }
    // Dynamic extraction and identity precede the broader tensor-target set.
    if src == ConversioTypeFamily::Valor
        && (boxable(tgt)
            || matches!(
                tgt,
                ConversioTypeFamily::Valor | ConversioTypeFamily::Lista | ConversioTypeFamily::Tabula
            ))
    {
        return true;
    }
    if tgt == ConversioTypeFamily::Tensor {
        return matches!(
            src,
            ConversioTypeFamily::Bivalens
                | ConversioTypeFamily::Textus
                | ConversioTypeFamily::Ascii
                | ConversioTypeFamily::Octeti
                | ConversioTypeFamily::Json
                | ConversioTypeFamily::Valor
                | ConversioTypeFamily::Modulus
                | ConversioTypeFamily::Lista
                | ConversioTypeFamily::Tensor
                | ConversioTypeFamily::Vector
                | ConversioTypeFamily::Matrix
                | ConversioTypeFamily::Sparsa
        );
    }
    if tgt == ConversioTypeFamily::Textus {
        return matches!(
            src,
            ConversioTypeFamily::Numerus
                | ConversioTypeFamily::Fractus
                | ConversioTypeFamily::Bivalens
                | ConversioTypeFamily::Textus
                | ConversioTypeFamily::Ascii
                | ConversioTypeFamily::Octeti
                | ConversioTypeFamily::Regex
        );
    }
    // Word sources join the integer coercion set, but word-target legality has
    // already been filtered by the target-independent rejection model.
    let is_integer =
        |family: ConversioTypeFamily| matches!(family, ConversioTypeFamily::Numerus | ConversioTypeFamily::Modulus);
    if is_integer(src) && (is_integer(tgt) || tgt == ConversioTypeFamily::Fractus) {
        return true;
    }
    if src == ConversioTypeFamily::Fractus && tgt == ConversioTypeFamily::Fractus {
        return true;
    }
    src == ConversioTypeFamily::Vector && tgt == ConversioTypeFamily::Vector
}

// ===========================================================================
// Semantic rejection (✕) — target-independent
//
// The semantic conversion checker is the authority. This local model can only
// encode unconditional family rules, not element/shape mismatches, literal
// requirements, or width-specific restrictions.
// ===========================================================================

/// Numeric/truth families excluded from ambiguous raw-byte reinterpretation.
fn is_numeric_family(family: ConversioTypeFamily) -> bool {
    matches!(
        family,
        ConversioTypeFamily::Numerus | ConversioTypeFamily::Fractus | ConversioTypeFamily::Bivalens
    )
}

/// Integer and float families excluded from scalar/tensor conversion in this model.
fn is_scalar_extract_family(family: ConversioTypeFamily) -> bool {
    matches!(family, ConversioTypeFamily::Numerus | ConversioTypeFamily::Fractus)
}

/// Apply the target-independent family rejection model, not the actual typechecker.
/// Identity is not universally admitted: special-family restrictions run first.
fn semantic_conversio_rejected(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    // Ambiguous byte-reinterpretation pairs (`{numerus,fractus,bivalens} ↔ octeti`).
    if is_numeric_family(src) && tgt == ConversioTypeFamily::Octeti {
        return true;
    }
    if src == ConversioTypeFamily::Octeti && is_numeric_family(tgt) {
        return true;
    }

    // Word targets admit only integer-like sources in this model; allowing text
    // or float here would bypass the word-specific conversion restriction.
    if tgt == ConversioTypeFamily::Modulus
        && !matches!(src, ConversioTypeFamily::Numerus | ConversioTypeFamily::Modulus)
    {
        return true;
    }

    // Async boundary: `promissum` converts only to `promissum`.
    if (src == ConversioTypeFamily::Promissum) != (tgt == ConversioTypeFamily::Promissum) {
        return true;
    }

    // Dense/sparse representation: `sparsa` converts only to/from `tensor`/`sparsa`.
    if matches!(src, ConversioTypeFamily::Sparsa)
        && !matches!(tgt, ConversioTypeFamily::Tensor | ConversioTypeFamily::Sparsa)
    {
        return true;
    }
    if matches!(tgt, ConversioTypeFamily::Sparsa)
        && !matches!(src, ConversioTypeFamily::Tensor | ConversioTypeFamily::Sparsa)
    {
        return true;
    }

    // Tensor ↔ scalar extraction holdouts.
    if src == ConversioTypeFamily::Tensor && is_scalar_extract_family(tgt) {
        return true;
    }
    if tgt == ConversioTypeFamily::Tensor && is_scalar_extract_family(src) {
        return true;
    }

    // `valor` extraction holdouts (promissum handled above).
    if src == ConversioTypeFamily::Valor && matches!(tgt, ConversioTypeFamily::Regex | ConversioTypeFamily::Cursor) {
        return true;
    }
    if tgt == ConversioTypeFamily::Valor && src == ConversioTypeFamily::Cursor {
        return true;
    }

    // `↦ regex` requires a text-shaped source.
    if tgt == ConversioTypeFamily::Regex && !matches!(src, ConversioTypeFamily::Textus | ConversioTypeFamily::Ascii) {
        return true;
    }

    // Cross-collection pairs outside the allow-list.
    if collection_conversio_rejected(src, tgt) {
        return true;
    }

    false
}

/// Collection set used by this local rejection model: list, set, map, tensor,
/// cursor, and promise. Vector, matrix, sparse tensor, and interval families stay
/// outside this cross-collection test and reach their separate rules instead.
fn is_semantic_collection_family(family: ConversioTypeFamily) -> bool {
    matches!(
        family,
        ConversioTypeFamily::Lista
            | ConversioTypeFamily::Copia
            | ConversioTypeFamily::Tabula
            | ConversioTypeFamily::Tensor
            | ConversioTypeFamily::Cursor
            | ConversioTypeFamily::Promissum
    )
}

/// Approximate cross-collection rejection from the semantic allow-list.
/// Concrete element types and selectors cannot be checked from these family tags.
///
/// Allowed: `lista ↔ copia`, `tensor ↔ lista`, `cursor ↔ lista`, `tabula → lista`.
/// Everything else between two distinct collection families is rejected.
fn collection_conversio_rejected(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    if src == tgt {
        return false;
    }
    if !is_semantic_collection_family(src) || !is_semantic_collection_family(tgt) {
        return false;
    }
    let allowed = matches!(
        (src, tgt),
        (
            ConversioTypeFamily::Lista,
            ConversioTypeFamily::Copia | ConversioTypeFamily::Tensor | ConversioTypeFamily::Cursor
        ) | (
            ConversioTypeFamily::Copia
                | ConversioTypeFamily::Tensor
                | ConversioTypeFamily::Cursor
                | ConversioTypeFamily::Tabula,
            ConversioTypeFamily::Lista
        )
    );
    !allowed
}

// ===========================================================================
// Rust HIR backend — Dedicated (✓) vs Fallback (◐)
//
// Model explicit scalar and composite paths separately. Pairs surviving the
// rejection model but absent from both sets receive Fallback, not NotEmitted;
// that distinction does not promise the fallback source will compile.
// ===========================================================================

/// Combine the Rust scalar and composite dedicated-arm predictions.
fn rust_has_dedicated_conversio_arm(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    // Scalar / byte / truthiness arms (the explicit primitive match).
    if rust_dedicated_scalar_arm(src, tgt) {
        return true;
    }

    // Dedicated composite paths.
    rust_dedicated_composite_arm(src, tgt)
}

/// Shared scalar/text/byte/truthiness prediction reused by other HIR columns.
/// Callers must apply semantic and target-specific exclusions independently.
fn rust_dedicated_scalar_arm(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    use ConversioTypeFamily::{Ascii, Bivalens, Fractus, Instans, Numerus, Octeti, Regex, Textus};
    matches!(
        (src, tgt),
        // Text parsing and truthiness.
        (Textus | Fractus | Bivalens, Numerus)
            | (Textus | Numerus | Bivalens, Fractus)
            | (Textus | Numerus | Fractus | Ascii, Bivalens)
            | (Numerus | Fractus | Ascii | Octeti | Instans, Textus)
            // Integer-to-ASCII belongs to digit formatting, not byte reinterpretation.
            | (Textus | Numerus | Octeti, Ascii)
            | (Textus | Ascii, Regex | Octeti)
    )
}

/// Predict explicit Rust aggregate, instant, JSON, dynamic-value, and interval paths.
/// Shape, width, conversion modifiers, and runtime validation are not represented.
fn rust_dedicated_composite_arm(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    use ConversioTypeFamily::{
        Ascii, Bivalens, Copia, Cursor, Fractus, Instans, Intervallum, Json, Lista, Matrix, Numerus, Octeti, Sparsa,
        Tabula, Tensor, Textus, Valor, Vector,
    };

    // Tensor / sparsa element bridges.
    if matches!((src, tgt), (Tensor | Sparsa, Tensor) | (Tensor, Sparsa)) {
        return true;
    }

    // `octeti ↦ tensor<E, [shape]> via Le|Be`: chunked `from_*_bytes` decode;
    // `tensor<E, [shape]> ↦ octeti via Le|Be`: `to_*_bytes` flatten.
    if matches!((src, tgt), (Octeti, Tensor) | (Tensor, Octeti)) {
        return true;
    }

    // Collection bridges include vector/matrix construction from lists; concrete
    // dimensions are deliberately not part of the family prediction.
    if matches!(
        (src, tgt),
        (Lista, Copia | Tensor | Cursor | Vector | Matrix) | (Copia | Tensor | Cursor | Tabula, Lista)
    ) {
        return true;
    }

    // Instant precision and parsing/epoch-source bridges share a family verdict;
    // the concrete precision and epoch interpretation are outside this model.
    if matches!((src, tgt), (Instans | Valor | Textus | Numerus, Instans)) {
        return true;
    }

    // JSON genus / wire arms.
    if matches!((src, tgt), (Json, Valor | Textus | Json) | (Valor | Textus, Json)) {
        return true;
    }

    // Scalar `valor ↦ T` extraction (nihil is not a matrix family).
    if src == Valor && matches!(tgt, Bivalens | Numerus | Fractus | Textus | Ascii | Octeti) {
        return true;
    }

    // Aggregate `valor ↦ lista|tabula` extraction.
    if src == Valor && matches!(tgt, Lista | Tabula) {
        return true;
    }

    // Dynamic boxing is explicit only for the modeled source families.
    if tgt == Valor
        && matches!(
            src,
            Numerus | Fractus | Bivalens | Textus | Ascii | Instans | Octeti | Tensor | Lista | Tabula
        )
    {
        return true;
    }

    // `intervallum` clamp and materialization.
    if matches!(tgt, Intervallum) && matches!(src, Numerus | Fractus | Intervallum) {
        return true;
    }
    if src == Intervallum && matches!(tgt, Lista | Tensor | Intervallum) {
        return true;
    }

    false
}

// ===========================================================================
// TypeScript / Go HIR backends — Dedicated (✓) vs Fallback (◐)
//
// These predictions reuse Rust arm sets but apply distinct exclusions first.
// TypeScript excludes modular words; Go models word coercions explicitly and
// excludes selected value representations. Remaining pairs receive Fallback.
// ===========================================================================

/// TypeScript-only modular-word exclusion used before dedicated-arm prediction.
/// The helper's name is historical; it does not query driver policy or availability.
fn driver_modular_word_blocked(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    src == ConversioTypeFamily::Modulus || tgt == ConversioTypeFamily::Modulus
}

/// Reuse the Rust dedicated set for TypeScript, but remove every JSON edge.
fn ts_has_dedicated_conversio_arm(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    use ConversioTypeFamily::Json;
    // JSON has no dedicated TypeScript prediction even when the shared Rust
    // model admits it; absent an earlier exclusion these cells become Fallback.
    rust_has_dedicated_conversio_arm(src, tgt) && tgt != Json && src != Json
}

/// Add Go instant/dynamic-value/word/regex predictions to the shared scalar set.
fn go_has_dedicated_conversio_arm(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    use ConversioTypeFamily::{Ascii, Bivalens, Fractus, Instans, Modulus, Numerus, Octeti, Regex, Textus, Valor};
    // The scalar set is shared, while instant/dynamic/word bridges below are
    // Go-specific. Tensor/sparse pairs without an explicit rule receive Fallback;
    // vector/matrix/interval pairs were already excluded by the caller.
    if rust_dedicated_scalar_arm(src, tgt) {
        return true;
    }
    if matches!(
        (src, tgt),
        (Instans | Valor | Textus | Numerus, Instans) | (Numerus | Fractus | Bivalens | Textus | Ascii, Valor)
    ) {
        return true;
    }
    // Modular-word sources have dedicated scalar/text/byte/value/instans predictions;
    // `numerus ↦ modulus` also has a dedicated path in this model.
    // Collection and ML targets take the type-assertion fallback.
    if matches!(
        (src, tgt),
        (
            Modulus,
            Numerus | Fractus | Bivalens | Textus | Ascii | Octeti | Valor | Instans | Modulus
        ) | (Numerus, Modulus)
    ) {
        return true;
    }
    // The arm model includes dynamic-value-to-regex, but the semantic rejection
    // filter currently rules that pair out before this helper can be consulted.
    if tgt == Regex && matches!(src, Textus | Ascii | Valor) {
        return true;
    }
    // `valor ↦ T` scalar/byte extraction only; collection and ML targets fall
    // to the type-assertion fallback.
    matches!((src, tgt), (Valor, Numerus | Fractus | Bivalens | Textus | Ascii | Octeti))
}

/// Value-family exclusions for the Go prediction, not an emitter query.
///
/// The model excludes vector, matrix, and interval in either source or target
/// position. This check runs before dedicated/fallback selection so a shared arm
/// does not accidentally claim support for an excluded representation.
fn go_family_unrepresentable(family: ConversioTypeFamily) -> bool {
    matches!(
        family,
        ConversioTypeFamily::Vector | ConversioTypeFamily::Matrix | ConversioTypeFamily::Intervallum
    )
}

// ===========================================================================
// MIR lanes — Dedicated (✓) vs NotEmitted (—)
//
// MIR-oriented predictions have no Fallback tier: the modeled runtime or value
// representation is present (Dedicated) or absent (NotEmitted). This table does
// not lower HIR to MIR, validate MIR, or invoke the selected emitter.
// ===========================================================================

/// LLVM-text value-family allow-list used by the coarse pair prediction.
/// This only models representations; it does not inspect a concrete conversion
/// intrinsic or establish that every pair of admitted families has a runtime call.
fn mir_llvm_text_representable(family: ConversioTypeFamily) -> bool {
    use ConversioTypeFamily::{
        Ascii, Bivalens, Copia, Fractus, Instans, Intervallum, Lista, Numerus, Octeti, Regex, Sparsa, Tabula, Tensor,
        Textus, Valor,
    };
    matches!(
        family,
        Numerus
            | Fractus
            | Bivalens
            | Textus
            | Ascii
            | Octeti
            | Regex
            | Instans
            | Valor
            | Lista
            | Tabula
            | Copia
            | Intervallum
            | Tensor
            | Sparsa
    )
}

/// Predict dedicated when both LLVM-text families have modeled representations.
/// The semantic rejection filter must run before this intentionally coarse test.
fn mir_llvm_text_lowers_conversio(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    mir_llvm_text_representable(src) && mir_llvm_text_representable(tgt)
}

/// Conservative Wasm text/scalar subset, shared by text and binary columns.
/// Only text-to-integer/float and integer/float/boolean-to-text are modeled.
/// Current emitter parity outside this subset is not verified; extending actual
/// runtime support does not automatically update this hand-maintained prediction.
fn wasm_text_lowers_conversio(src: ConversioTypeFamily, tgt: ConversioTypeFamily) -> bool {
    matches!(
        (src, tgt),
        (
            ConversioTypeFamily::Textus,
            ConversioTypeFamily::Numerus | ConversioTypeFamily::Fractus
        ) | (
            ConversioTypeFamily::Numerus | ConversioTypeFamily::Fractus | ConversioTypeFamily::Bivalens,
            ConversioTypeFamily::Textus
        )
    )
}

#[cfg(test)]
#[path = "conversio_coverage_test.rs"]
mod tests;
