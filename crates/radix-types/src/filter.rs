//! Provider-neutral relational plan data, not a query executor or validator.
//!
//! A [`FiltrumPlan`] carries an explicit source, input/output schemas, a closed predicate
//! tree, ordered sort keys, a window, and capability requirements. Symbols and schema type
//! handles require the matching interner and type arena; serialization does not make their
//! raw IDs globally meaningful. Projection is determined by the output schema, not SQL text.
//!
//! Producers must establish column membership, operand compatibility, and nonempty predicate
//! lists. Output-schema compatibility can be checked with [`crate::schema_subset()`]. Public
//! fields and derived deserialization enforce neither these obligations nor the version. Only
//! [`Window::new`] validates signed window inputs here. Predicates have total equality/hash
//! semantics, including canonical float NaNs and zeros; plan equality remains structural.
//!
//! No generated SQL, connection, closure, or mutation operation is carried, and nothing
//! executes, emits diagnostics, or performs I/O here. Version rejection, provider capability
//! enforcement, and execution policy belong to consumers; their implementation is not verified
//! here. See [`crate::SchemaDef`] for schema metadata.

use crate::schema::SchemaDef;
use radix_lexer::Symbol as LexSymbol;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

/// Encoding version producers should store in a current relational plan.
///
/// Consumers must reject unsupported versions rather than reinterpret them. This constant
/// does not add a version check to the derived deserializer or provide migration support.
pub const FILTRUM_ENCODING_VERSION_V1: u32 = 1;

/// Explicit relation/model identity in the plan's source slot.
///
/// The public field is a symbol in the plan's interner, not an unchecked SQL fragment.
/// Consumers must resolve it through their source metadata before generating provider text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourceIdentity(pub LexSymbol);

/// Reference to a column in the plan's input schema, using that schema's interner.
///
/// The public symbol field names the column; it does not itself carry or check its type.
/// Predicate and order columns may be absent from the output schema and remain invisible
/// in results. Producers must check membership and operator compatibility against input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColumnRef(pub LexSymbol);

/// Closed comparison vocabulary for a scalar column and a concrete operand.
///
/// The operator alone does not prove that its column type admits the comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ComparisonOp {
    /// `eq` (`=`).
    Eq,
    /// `ne` (`≢`).
    Ne,
    /// `gt` (`>`).
    Gt,
    /// `gte` (`≽`).
    Gte,
    /// `lt` (`<`).
    Lt,
    /// `lte` (`≼`).
    Lte,
}

/// Concrete scalar predicate operand; null is represented only by [`Predicate::IsNull`].
///
/// Variants retain scalar type identity, so text and timestamp strings never compare equal
/// across variants. Float equality/hash canonicalize all NaNs together and both zeros
/// together; this is plan identity, not ordinary IEEE comparison or provider SQL semantics.
/// Timestamp text is stored verbatim, with no parsing or canonicalization here.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PredicateValue {
    /// Signed `numerus` scalar in an `i64` carrier.
    #[serde(rename = "Numerus")]
    Int(i64),
    /// `textus` scalar.
    #[serde(rename = "Textus")]
    String(String),
    /// `bivalens` scalar.
    #[serde(rename = "Bivalens")]
    Bool(bool),
    /// `instans` scalar, expected to use RFC 3339 wire text; not validated here.
    #[serde(rename = "Instans")]
    Instant(String),
    /// IEEE-754 double; NaNs and signed zeros use canonical plan-identity bits.
    #[serde(rename = "Fractus")]
    Float(f64),
}

impl PartialEq for PredicateValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::String(a), Self::String(b)) | (Self::Instant(a), Self::Instant(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => {
                canonical_fractus_bits(*a) == canonical_fractus_bits(*b)
            }
            _ => false,
        }
    }
}

impl Eq for PredicateValue {}

impl Hash for PredicateValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Int(v) => v.hash(state),
            Self::String(v) | Self::Instant(v) => v.hash(state),
            Self::Bool(v) => v.hash(state),
            Self::Float(v) => canonical_fractus_bits(*v).hash(state),
        }
    }
}

/// One bit form per float plan-identity class, shared by equality and hashing.
///
/// IEEE NaN equality is not reflexive, so using it directly would violate `Eq`. Canonicalizing
/// NaN payloads and signed zeros also keeps equal predicate values on the same hash path.
fn canonical_fractus_bits(value: f64) -> u64 {
    if value.is_nan() {
        // Canonical quiet NaN — all NaN payloads compare equal.
        0x7FF8_0000_0000_0000
    } else if value == 0.0 {
        // IEEE: -0.0 == 0.0; one canonical bit form keeps equality total.
        0
    } else {
        value.to_bits()
    }
}

/// Declared provider-specific facility required to interpret a plan.
///
/// These names are requirements, not evidence of an available adapter or executable route.
/// A consumer must check them against its provider and reject unmet requirements. This
/// record does not extend the predicate vocabulary with raw provider expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapabilityRequirement {
    /// `PostgreSQL` regex operators.
    Regex,
    /// `PostgreSQL` arrays.
    Arrays,
    /// `PostgreSQL` full-text search.
    FullText,
    /// JSON-array handling requirement associated with SQLite.
    JsonArray,
}

/// Closed predicate tree with no raw SQL escape hatch or arbitrary closure.
///
/// Producers must validate every column against the input schema and every operand against
/// its column's type. Nonempty membership/conjunction/disjunction lists are construction
/// obligations, not Rust type guarantees: public variants and deserialization allow empty
/// vectors. Tree and list order participate in equality/hash; logical equivalence does not
/// normalize or reorder predicates.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Predicate {
    /// Scalar comparison against an input column; `value` must have the column's type.
    /// Null is not an operand variant; use a null test instead.
    Compare {
        /// Column of `I` being compared.
        column: ColumnRef,
        /// Comparison operator.
        op: ComparisonOp,
        /// Concrete scalar value of the column's type.
        value: PredicateValue,
    },
    /// Inclusive `low <= column <= high`; the input column must admit ordering and
    /// both bounds must have its scalar type. No bound-order check occurs here.
    Between {
        /// Column of `I` being range-tested.
        column: ColumnRef,
        /// Inclusive lower bound of the column's type.
        low: PredicateValue,
        /// Inclusive upper bound of the column's type.
        high: PredicateValue,
    },
    /// Equality membership in a finite list, required to be nonempty and homogeneous
    /// with the input column's type. The vector representation does not enforce this.
    In {
        /// Column of `I` being tested for membership.
        column: ColumnRef,
        /// Non-empty value list of the column's type.
        values: Vec<PredicateValue>,
    },
    /// SQL `LIKE` pattern over a `textus` input column, not a regular expression.
    /// The pattern is data, not an SQL fragment to interpolate unchecked.
    Like {
        /// `textus` column of `I` being pattern-tested.
        column: ColumnRef,
        /// SQL `LIKE` pattern literal.
        pattern: String,
    },
    /// Null test on an input column: `polarity = true` means `IS NULL`, false means
    /// `IS NOT NULL`. This is the only representation of a null test.
    IsNull {
        /// Column of `I` being tested for null.
        column: ColumnRef,
        /// `true` = `IS NULL`, `false` = `IS NOT NULL`.
        polarity: bool,
    },
    /// Conjunction of one or more children. Producers must reject empty vectors and
    /// represent an unrestricted plan by omitting its predicate instead.
    And(Vec<Predicate>),
    /// Disjunction of one or more children; producers must reject an empty vector.
    Or(Vec<Predicate>),
    /// `Not(predicate)` — exactly one child.
    Not(Box<Predicate>),
}

/// Direction of a sort key; tie/null ordering is not encoded here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SortDirection {
    /// Ascending (`asc`).
    Asc,
    /// Descending (`desc`).
    Desc,
}

/// One sort key naming an input column and its direction.
///
/// Earlier rows are primary and later rows break ties. Vector order is preserved by
/// serialization and is part of plan equality; this record does not verify sortability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OrderRow {
    /// Column of `I` to sort by.
    pub column: ColumnRef,
    /// Sort direction.
    pub direction: SortDirection,
}

/// Non-negative row window, normally constructed by [`Window::new`].
///
/// `limit = Some(0)` requests no rows, not an unlimited result. A canonical present window
/// has at least one field, but public fields/deserialization allow both to be absent.
/// Unsigned fields exclude negative values, not noncanonical empty windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Window {
    /// Maximum row count; `None` is unlimited, `Some(0)` requests an empty result.
    pub limit: Option<u64>,
    /// Rows skipped before taking the limit; `None` means no offset.
    pub offset: Option<u64>,
}

/// Rejection of a negative signed input to [`Window::new`].
///
/// If both inputs are negative, the limit error is returned first. Each payload preserves
/// the rejected value for diagnostics; this module does not emit a diagnostic itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowError {
    /// Negative limit.
    NegativeLimit(i64),
    /// Negative offset.
    NegativeOffset(i64),
}

impl Window {
    /// Convert signed row counts to a canonical optional window, checking limit first.
    ///
    /// `Ok(None)` means neither input was supplied: store no plan window. Otherwise success
    /// contains at least one unsigned count. Zero is preserved, not treated as absence.
    ///
    /// # Errors
    ///
    /// Returns [`WindowError::NegativeLimit`] or
    /// [`WindowError::NegativeOffset`] when the corresponding value is
    /// negative.
    pub fn new(limit: Option<i64>, offset: Option<i64>) -> Result<Option<Self>, WindowError> {
        let limit = match limit {
            Some(v) => Some(u64::try_from(v).map_err(|_| WindowError::NegativeLimit(v))?),
            None => None,
        };
        let offset = match offset {
            Some(v) => Some(u64::try_from(v).map_err(|_| WindowError::NegativeOffset(v))?),
            None => None,
        };
        if limit.is_none() && offset.is_none() {
            return Ok(None);
        }
        Ok(Some(Self { limit, offset }))
    }
}

/// Relational query intent with explicit input and output schema metadata.
///
/// Producers must establish that the output is a compatible subset of input using
/// [`crate::schema_subset()`]. Projection comes from output columns and their source mappings
/// in [`crate::SchemaColumnDef`], so no separate unchecked selection list is stored.
/// Public fields and derived deserialization do not prove these invariants. Equality compares
/// stored structure, not semantic query equivalence. Field declaration order records version,
/// source, schemas, predicate, order, window, then requirements; codecs own their wire format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FiltrumPlan {
    /// Serialization version; producers should use [`FILTRUM_ENCODING_VERSION_V1`].
    /// Consumers must check it explicitly; deserialization accepts other numbers.
    pub encoding_version: u32,
    /// Explicit relation/model identity in the accompanying interner.
    pub source: SourceIdentity,
    /// Input contract: columns available to predicates, sort keys, and projection.
    pub input_schema: SchemaDef,
    /// Visible result heading, required to be a compatible subset of `input_schema`.
    /// Only these columns are projected, in schema order.
    pub output_schema: SchemaDef,
    /// Author restriction; `None` imposes none, but does not bypass provider policy.
    pub predicate: Option<Predicate>,
    /// Sort keys in priority order; `None` promises no ordering. `Some(vec![])` contains
    /// no sort keys and is not normalized to absence by this model.
    pub order: Option<Vec<OrderRow>>,
    /// Row window; `None` means no limit or offset. Use [`Window::new`] to avoid a
    /// present window with both counts absent.
    pub window: Option<Window>,
    /// Required provider-specific facilities; empty requests only the shared core.
    /// Order and duplicates are retained and affect structural equality.
    pub requirements: Vec<CapabilityRequirement>,
}
