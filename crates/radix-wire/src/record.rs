//! Format-2 keyed-record schemas, builders, views, and bounded structural validators.
//!
//! Every Format-2 structural record has the shape `(tag (key value) ...)` where `tag`
//! and every `key` are lowercase ASCII kebab-case symbols (`^[a-z][a-z0-9-]*$`), keys
//! are unique and sorted in strictly ascending raw UTF-8 byte order, declared defaults
//! are omitted by encoders, unknown keys can be bounded-validated and skipped for
//! forward compatibility, and `(meta ...)` is permanently forbidden both as a node tag
//! and as a field key.

use std::fmt;

use radix_sexp::sexp::{MAX_DEPTH, Sexp};

/// Default maximum nesting depth for general Format-2 tree validation.
pub const DEFAULT_MAX_DEPTH: usize = MAX_DEPTH;

/// Default maximum S-expression node count for general Format-2 tree validation.
pub const DEFAULT_MAX_NODES: usize = 4_194_304;

/// Default maximum nesting depth when validating an unknown extension payload.
pub const DEFAULT_UNKNOWN_MAX_DEPTH: usize = 64;

/// Default maximum S-expression node count when validating an unknown extension payload.
pub const DEFAULT_UNKNOWN_MAX_NODES: usize = 65_536;

/// Validate a Format-2 tag or field key against lowercase ASCII kebab-case (`^[a-z][a-z0-9-]*$`).
///
/// Note: `"meta"` matches this character grammar and is explicitly rejected by record
/// builders, views, and validators as a forbidden extension tag/key.
pub fn is_valid_kebab_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    let Some((&first, rest)) = bytes.split_first() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    rest.iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
}

/// Forward-compatibility policy for unknown record keys and unknown optional root sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnknownKeyPolicy {
    /// Structurally validate unknown payloads within [`RecordLimits`] (rejecting nested
    /// `(meta ...)` and resource limit violations) and skip them cleanly.
    Skip,
    /// Reject any key or optional root section not declared by the active schema.
    Reject,
}

/// Resource bounds enforced by iterative Format-2 tree and unknown-payload validators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordLimits {
    /// Maximum list nesting depth allowed during traversal.
    pub max_depth: usize,
    /// Maximum total S-expression nodes (lists and atoms) visited during traversal.
    pub max_nodes: usize,
}

impl Default for RecordLimits {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            max_nodes: DEFAULT_MAX_NODES,
        }
    }
}

impl RecordLimits {
    /// Conservative resource bounds sized for unknown advisory payloads.
    pub const fn unknown_field_default() -> Self {
        Self {
            max_depth: DEFAULT_UNKNOWN_MAX_DEPTH,
            max_nodes: DEFAULT_UNKNOWN_MAX_NODES,
        }
    }
}

/// Explicit schema for one keyed Format-2 record tag: required and optional field keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordSchema {
    /// Record head tag (for example `"function"`, `"source"`, `"hir"`).
    pub tag: &'static str,
    /// Field keys (or required root section tags) that must be present.
    pub required: &'static [&'static str],
    /// Field keys (or optional root section tags) that may be present.
    pub optional: &'static [&'static str],
}

impl RecordSchema {
    /// Construct a [`RecordSchema`] from a tag, required keys, and optional keys.
    pub const fn new(
        tag: &'static str,
        required: &'static [&'static str],
        optional: &'static [&'static str],
    ) -> Self {
        Self {
            tag,
            required,
            optional,
        }
    }

    /// Return `true` when `key` is declared in either `required` or `optional`.
    pub fn allows(self, key: &str) -> bool {
        self.required.contains(&key) || self.optional.contains(&key)
    }

    /// Return `true` when `key` is in `required`.
    pub fn is_required(self, key: &str) -> bool {
        self.required.contains(&key)
    }

    /// Return `true` when `key` is in `optional`.
    pub fn is_optional(self, key: &str) -> bool {
        self.optional.contains(&key)
    }
}

/// Path-qualified error produced while building, reading, or validating Format-2 records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordError {
    /// A `(meta ...)` tag or `meta` field key was encountered.
    ForbiddenMeta {
        /// Path within the Format-2 tree where `(meta ...)` appeared.
        path: String,
    },
    /// A record tag or section tag violated lowercase kebab-case syntax.
    InvalidTag {
        /// Path within the Format-2 tree.
        path: String,
        /// Offending tag string.
        tag: String,
    },
    /// Expected a keyed record node `(tag ...)` but encountered another shape.
    ExpectedRecord {
        /// Path within the Format-2 tree.
        path: String,
        /// Expected record tag.
        expected: String,
        /// Description of what was found instead.
        detail: String,
    },
    /// A record tag is not registered in the active schema.
    UnsupportedRecordTag {
        /// Path within the Format-2 tree.
        path: String,
        /// Unregistered tag.
        tag: String,
    },
    /// A record field was not a `(key value)` pair list.
    PositionalField {
        /// Path within the Format-2 tree.
        path: String,
        /// Enclosing record tag.
        tag: String,
    },
    /// A record field list did not have exact arity `2`.
    InvalidFieldArity {
        /// Path within the Format-2 tree.
        path: String,
        /// Enclosing record tag.
        tag: String,
        /// Actual number of elements in the field list.
        found: usize,
    },
    /// A field key was not a valid lowercase kebab-case symbol.
    InvalidKey {
        /// Path within the Format-2 tree.
        path: String,
        /// Enclosing record tag.
        tag: String,
        /// Offending key text or representation.
        key: String,
    },
    /// A field key or root section is not permitted by the active schema under [`UnknownKeyPolicy::Reject`].
    UnsupportedField {
        /// Path within the Format-2 tree.
        path: String,
        /// Enclosing record tag.
        tag: String,
        /// Unsupported field key or section tag.
        key: String,
    },
    /// A field key or root section tag appeared more than once in the same record.
    DuplicateKey {
        /// Path within the Format-2 tree.
        path: String,
        /// Enclosing record tag.
        tag: String,
        /// Duplicated key.
        key: String,
    },
    /// Field keys or root sections were not in strictly ascending raw UTF-8 byte order.
    UnsortedKeys {
        /// Path within the Format-2 tree.
        path: String,
        /// Enclosing record tag.
        tag: String,
        /// Preceding key.
        previous: String,
        /// Out-of-order key that followed `previous`.
        key: String,
    },
    /// A required field key or required root section was omitted.
    MissingRequiredField {
        /// Path within the Format-2 tree.
        path: String,
        /// Enclosing record tag.
        tag: String,
        /// Missing required key.
        key: String,
    },
    /// A typed field accessor encountered an unexpected S-expression atom/list shape.
    InvalidFieldValue {
        /// Path within the Format-2 tree.
        path: String,
        /// Enclosing record tag.
        tag: String,
        /// Field key.
        key: String,
        /// Expected value kind.
        expected: &'static str,
    },
    /// Traversal exceeded [`RecordLimits::max_depth`].
    DepthLimitExceeded {
        /// Path within the Format-2 tree.
        path: String,
        /// Configured depth ceiling.
        max_depth: usize,
    },
    /// Traversal exceeded [`RecordLimits::max_nodes`].
    NodeLimitExceeded {
        /// Path within the Format-2 tree.
        path: String,
        /// Configured node ceiling.
        max_nodes: usize,
    },
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForbiddenMeta { path } => {
                write!(
                    f,
                    "format 2 at {path}: `(meta ...)` is forbidden in format 2"
                )
            }
            Self::InvalidTag { path, tag } => {
                write!(
                    f,
                    "format 2 at {path}: invalid kebab-case record tag `{tag}`"
                )
            }
            Self::ExpectedRecord {
                path,
                expected,
                detail,
            } => write!(
                f,
                "format 2 at {path}: expected record `{expected}`: {detail}"
            ),
            Self::UnsupportedRecordTag { path, tag } => {
                write!(f, "format 2 at {path}: unsupported record tag `{tag}`")
            }
            Self::PositionalField { path, tag } => write!(
                f,
                "format 2 at {path}: record `{tag}` fields must be `(key value)` pairs"
            ),
            Self::InvalidFieldArity { path, tag, found } => write!(
                f,
                "format 2 at {path}: record `{tag}` field must have arity 2, found {found}"
            ),
            Self::InvalidKey { path, tag, key } => write!(
                f,
                "format 2 at {path}: record `{tag}` has invalid field key `{key}`"
            ),
            Self::UnsupportedField { path, tag, key } => write!(
                f,
                "format 2 at {path}: record `{tag}` has unsupported field `{key}`"
            ),
            Self::DuplicateKey { path, tag, key } => write!(
                f,
                "format 2 at {path}: record `{tag}` has duplicate field `{key}`"
            ),
            Self::UnsortedKeys {
                path,
                tag,
                previous,
                key,
            } => write!(
                f,
                "format 2 at {path}: record `{tag}` keys must be strictly ascending UTF-8 bytes: `{previous}` before `{key}`"
            ),
            Self::MissingRequiredField { path, tag, key } => write!(
                f,
                "format 2 at {path}: record `{tag}` is missing required field `{key}`"
            ),
            Self::InvalidFieldValue {
                path,
                tag,
                key,
                expected,
            } => write!(
                f,
                "format 2 at {path}/{key}: record `{tag}` expected {expected}"
            ),
            Self::DepthLimitExceeded { path, max_depth } => write!(
                f,
                "format 2 at {path}: nesting depth exceeds limit {max_depth}"
            ),
            Self::NodeLimitExceeded { path, max_nodes } => {
                write!(
                    f,
                    "format 2 at {path}: node count exceeds limit {max_nodes}"
                )
            }
        }
    }
}

impl std::error::Error for RecordError {}

/// Builder for emitting one keyed Format-2 record `(tag (key value) ...)` with byte-sorted
/// unique keys and declared default omission.
pub struct RecordBuilder<'a> {
    tag: &'static str,
    schema: Option<RecordSchema>,
    path: &'a str,
    fields: Vec<(&'static str, Sexp)>,
}

impl<'a> RecordBuilder<'a> {
    /// Start building a schema-checked keyed record at `path`.
    ///
    /// # Errors
    /// Returns [`RecordError::ForbiddenMeta`] if `schema.tag == "meta"`, or
    /// [`RecordError::InvalidTag`] if `schema.tag` is not lowercase kebab-case.
    pub fn new(schema: RecordSchema, path: &'a str) -> Result<Self, RecordError> {
        validate_tag_name(schema.tag, path)?;
        Ok(Self {
            tag: schema.tag,
            schema: Some(schema),
            path,
            fields: Vec::new(),
        })
    }

    /// Start building a keyed record without a fixed field allowlist.
    ///
    /// Still enforces kebab-case tag/key names, forbids `meta`, rejects duplicate keys, and sorts
    /// keys in strictly ascending raw UTF-8 byte order.
    ///
    /// # Errors
    /// Returns [`RecordError::ForbiddenMeta`] if `tag == "meta"`, or [`RecordError::InvalidTag`]
    /// if `tag` is not lowercase kebab-case.
    pub fn unconstrained(tag: &'static str, path: &'a str) -> Result<Self, RecordError> {
        validate_tag_name(tag, path)?;
        Ok(Self {
            tag,
            schema: None,
            path,
            fields: Vec::new(),
        })
    }

    /// Add a required or unconditional field.
    pub fn field(&mut self, key: &'static str, value: Sexp) {
        self.fields.push((key, value));
    }

    /// Add a field only when `value` is `Some(_)`; `#nil` / `None` is omitted.
    pub fn opt(&mut self, key: &'static str, value: Option<Sexp>) {
        if let Some(val) = value {
            self.fields.push((key, val));
        }
    }

    /// Add a boolean field only when `value` is `true`; `#false` is omitted.
    pub fn flag(&mut self, key: &'static str, value: bool) {
        if value {
            self.fields.push((key, Sexp::Bool(true)));
        }
    }

    /// Add a list field only when `items` is non-empty; `()` is omitted.
    pub fn non_empty_list(&mut self, key: &'static str, items: Vec<Sexp>) {
        if !items.is_empty() {
            self.fields.push((key, Sexp::List(items)));
        }
    }

    /// Add a string field only when `value` is non-empty; `""` is omitted.
    pub fn non_empty_str(&mut self, key: &'static str, value: &str) {
        if !value.is_empty() {
            self.fields.push((key, Sexp::Str(value.to_owned())));
        }
    }

    /// Add an unsigned integer field only when `value != 0`; `0` is omitted.
    pub fn non_zero_u64(&mut self, key: &'static str, value: u64) {
        if value != 0 {
            self.fields.push((key, Sexp::Uint(value)));
        }
    }

    /// Validate keys, schema obligations, and absence of `(meta ...)`, then emit
    /// `(tag (key value) ...)` with strictly ascending raw UTF-8 byte key order.
    ///
    /// # Errors
    /// Returns [`RecordError`] for invalid/duplicate/unsupported/missing keys or nested `(meta ...)`.
    pub fn build(mut self) -> Result<Sexp, RecordError> {
        let mut seen: Vec<&'static str> = Vec::with_capacity(self.fields.len());
        for (key, value) in &self.fields {
            if *key == "meta" {
                return Err(RecordError::ForbiddenMeta {
                    path: child_path(self.path, key),
                });
            }
            if !is_valid_kebab_key(key) {
                return Err(RecordError::InvalidKey {
                    path: self.path.to_owned(),
                    tag: self.tag.to_owned(),
                    key: (*key).to_owned(),
                });
            }
            if let Some(schema) = self.schema
                && !schema.allows(key)
            {
                return Err(RecordError::UnsupportedField {
                    path: self.path.to_owned(),
                    tag: self.tag.to_owned(),
                    key: (*key).to_owned(),
                });
            }
            if seen.contains(key) {
                return Err(RecordError::DuplicateKey {
                    path: self.path.to_owned(),
                    tag: self.tag.to_owned(),
                    key: (*key).to_owned(),
                });
            }
            validate_no_meta_iter(value, &child_path(self.path, key))?;
            seen.push(key);
        }
        if let Some(schema) = self.schema {
            for required in schema.required {
                if !seen.contains(required) {
                    return Err(RecordError::MissingRequiredField {
                        path: self.path.to_owned(),
                        tag: self.tag.to_owned(),
                        key: (*required).to_owned(),
                    });
                }
            }
        }
        self.fields
            .sort_unstable_by(|(left, _), (right, _)| left.as_bytes().cmp(right.as_bytes()));
        let mut items = Vec::with_capacity(self.fields.len() + 1);
        items.push(Sexp::Symbol(self.tag.to_owned()));
        for (key, value) in self.fields {
            items.push(Sexp::List(vec![Sexp::Symbol(key.to_owned()), value]));
        }
        Ok(Sexp::List(items))
    }
}

/// Validated view over a decoded Format-2 keyed record `(tag (key value) ...)`.
#[derive(Debug, Clone)]
pub struct RecordView<'a> {
    tag: &'a str,
    path: String,
    fields: Vec<(&'a str, &'a Sexp)>,
    skipped_unknown_count: usize,
}

impl<'a> RecordView<'a> {
    /// Parse and validate `value` against `schema`, applying `policy` and `limits` to any unknown
    /// keys encountered.
    ///
    /// Unknown keys skipped under [`UnknownKeyPolicy::Skip`] are structurally validated within
    /// `limits` (rejecting nested `(meta ...)` and resource limit violations) and omitted from
    /// [`RecordView::fields`]; [`RecordView::skipped_unknown_count`] counts them.
    ///
    /// # Errors
    /// Returns [`RecordError`] for malformed shape, wrong tag, invalid/unsorted/duplicate/missing
    /// keys, forbidden `meta`, or bounded-validation failure on an unknown field value.
    pub fn parse_with_schema(
        value: &'a Sexp,
        schema: RecordSchema,
        policy: UnknownKeyPolicy,
        limits: &RecordLimits,
        path: &str,
    ) -> Result<Self, RecordError> {
        parse_record_inner(value, Some(schema), policy, limits, path)
    }

    /// Parse and validate any keyed record `(tag (key value) ...)` without a fixed field list.
    ///
    /// Enforces kebab-case tag and key syntax, forbids `meta`, and enforces strictly ascending raw
    /// UTF-8 byte key order and key uniqueness.
    ///
    /// # Errors
    /// Returns [`RecordError`] for malformed shape, invalid/unsorted/duplicate keys, or `meta`.
    pub fn parse_any(
        value: &'a Sexp,
        limits: &RecordLimits,
        path: &str,
    ) -> Result<Self, RecordError> {
        parse_record_inner(value, None, UnknownKeyPolicy::Skip, limits, path)
    }

    /// The record's head tag symbol.
    pub fn tag(&self) -> &'a str {
        self.tag
    }

    /// Retained `(key, value)` pairs in strictly ascending UTF-8 byte order.
    pub fn fields(&self) -> &[(&'a str, &'a Sexp)] {
        &self.fields
    }

    /// Number of unknown advisory fields structurally validated and skipped.
    pub fn skipped_unknown_count(&self) -> usize {
        self.skipped_unknown_count
    }

    /// Look up an optional retained field by key using binary search.
    pub fn get(&self, key: &str) -> Option<&'a Sexp> {
        self.fields
            .binary_search_by(|(candidate, _)| candidate.as_bytes().cmp(key.as_bytes()))
            .ok()
            .map(|idx| self.fields[idx].1)
    }

    /// Look up a field that must be present.
    ///
    /// # Errors
    /// Returns [`RecordError::MissingRequiredField`] when `key` is absent.
    pub fn require(&self, key: &str) -> Result<&'a Sexp, RecordError> {
        self.get(key)
            .ok_or_else(|| RecordError::MissingRequiredField {
                path: self.path.clone(),
                tag: self.tag.to_owned(),
                key: key.to_owned(),
            })
    }

    /// Read an optional boolean flag (`#false` when omitted).
    ///
    /// # Errors
    /// Returns [`RecordError::InvalidFieldValue`] if present and not `Sexp::Bool`.
    pub fn flag(&self, key: &str) -> Result<bool, RecordError> {
        let Some(value) = self.get(key) else {
            return Ok(false);
        };
        match value {
            Sexp::Bool(b) => Ok(*b),
            _ => Err(RecordError::InvalidFieldValue {
                path: self.path.clone(),
                tag: self.tag.to_owned(),
                key: key.to_owned(),
                expected: "boolean (`#true` or `#false`)",
            }),
        }
    }

    /// Read an optional string field.
    ///
    /// # Errors
    /// Returns [`RecordError::InvalidFieldValue`] if present and not `Sexp::Str`.
    pub fn opt_str(&self, key: &str) -> Result<Option<&'a str>, RecordError> {
        let Some(value) = self.get(key) else {
            return Ok(None);
        };
        match value {
            Sexp::Str(s) => Ok(Some(s.as_str())),
            _ => Err(RecordError::InvalidFieldValue {
                path: self.path.clone(),
                tag: self.tag.to_owned(),
                key: key.to_owned(),
                expected: "string",
            }),
        }
    }

    /// Read a string field defaulting to `""` when omitted.
    ///
    /// # Errors
    /// Returns [`RecordError::InvalidFieldValue`] if present and not `Sexp::Str`.
    pub fn str_or_empty(&self, key: &str) -> Result<&'a str, RecordError> {
        Ok(self.opt_str(key)?.unwrap_or(""))
    }

    /// Read an optional unsigned integer field.
    ///
    /// # Errors
    /// Returns [`RecordError::InvalidFieldValue`] if present and not `Sexp::Uint`.
    pub fn opt_u64(&self, key: &str) -> Result<Option<u64>, RecordError> {
        let Some(value) = self.get(key) else {
            return Ok(None);
        };
        match value {
            Sexp::Uint(n) => Ok(Some(*n)),
            _ => Err(RecordError::InvalidFieldValue {
                path: self.path.clone(),
                tag: self.tag.to_owned(),
                key: key.to_owned(),
                expected: "unsigned integer",
            }),
        }
    }

    /// Read an unsigned integer field defaulting to `0` when omitted.
    ///
    /// # Errors
    /// Returns [`RecordError::InvalidFieldValue`] if present and not `Sexp::Uint`.
    pub fn u64_or_zero(&self, key: &str) -> Result<u64, RecordError> {
        Ok(self.opt_u64(key)?.unwrap_or(0))
    }

    /// Read an optional list field.
    ///
    /// # Errors
    /// Returns [`RecordError::InvalidFieldValue`] if present and not `Sexp::List`.
    pub fn opt_list(&self, key: &str) -> Result<Option<&'a [Sexp]>, RecordError> {
        let Some(value) = self.get(key) else {
            return Ok(None);
        };
        match value {
            Sexp::List(items) => Ok(Some(items.as_slice())),
            _ => Err(RecordError::InvalidFieldValue {
                path: self.path.clone(),
                tag: self.tag.to_owned(),
                key: key.to_owned(),
                expected: "list",
            }),
        }
    }

    /// Read a list field defaulting to `&[]` when omitted.
    ///
    /// # Errors
    /// Returns [`RecordError::InvalidFieldValue`] if present and not `Sexp::List`.
    pub fn list_or_empty(&self, key: &str) -> Result<&'a [Sexp], RecordError> {
        Ok(self.opt_list(key)?.unwrap_or(&[]))
    }

    /// Iterate over retained `(key, value)` pairs in ascending UTF-8 byte order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, &'a Sexp)> + '_ {
        self.fields.iter().copied()
    }
}

/// Iteratively validate an arbitrary S-expression value against `limits` and reject any nested
/// `(meta ...)` node or field key.
///
/// # Errors
/// Returns [`RecordError::ForbiddenMeta`], [`RecordError::DepthLimitExceeded`], or
/// [`RecordError::NodeLimitExceeded`].
pub fn validate_bounded_value(
    value: &Sexp,
    limits: &RecordLimits,
    path: &str,
) -> Result<(), RecordError> {
    let mut nodes: usize = 0;
    validate_bounded_value_budgeted(value, 0, &mut nodes, limits, path)
}

/// Validate a single keyed record node `(tag (key value) ...)` against `schema` without descending
/// into known field payloads (use [`validate_keyed_tree`] for full subtree validation).
///
/// Unknown field payloads are still structurally validated within `limits` when `policy` is
/// [`UnknownKeyPolicy::Skip`].
///
/// # Errors
/// Returns [`RecordError`] on any record structure, key ordering, schema, or bounds violation.
pub fn validate_record_node(
    value: &Sexp,
    schema: RecordSchema,
    policy: UnknownKeyPolicy,
    limits: &RecordLimits,
    path: &str,
) -> Result<(), RecordError> {
    let _view = RecordView::parse_with_schema(value, schema, policy, limits, path)?;
    Ok(())
}

/// Iteratively validate a Format-2 subtree using `lookup_schema` to identify keyed records.
///
/// Known record tags are validated against their [`RecordSchema`] (enforcing kebab-case keys,
/// strict ascending UTF-8 byte order, uniqueness, required fields, and unknown-key policy).
/// Unknown field payloads under [`UnknownKeyPolicy::Skip`] are validated against `limits` and
/// rejected if they contain nested `(meta ...)`. Compact positional variants (whose head tags are
/// disjoint from keyed record tags) have their children traversed for nested keyed records and
/// `(meta ...)` checks within `limits`.
///
/// # Errors
/// Returns [`RecordError`] on the first schema, ordering, `(meta ...)`, or resource-limit failure.
pub fn validate_keyed_tree<F>(
    value: &Sexp,
    lookup_schema: F,
    policy: UnknownKeyPolicy,
    limits: &RecordLimits,
    path: &str,
) -> Result<(), RecordError>
where
    F: Fn(&str) -> Option<RecordSchema>,
{
    let mut nodes: usize = 0;
    let mut stack: Vec<(&Sexp, usize, String)> = vec![(value, 0, path.to_owned())];
    while let Some((node, depth, cur_path)) = stack.pop() {
        nodes = nodes
            .checked_add(1)
            .ok_or_else(|| RecordError::NodeLimitExceeded {
                path: cur_path.clone(),
                max_nodes: limits.max_nodes,
            })?;
        if nodes > limits.max_nodes {
            return Err(RecordError::NodeLimitExceeded {
                path: cur_path,
                max_nodes: limits.max_nodes,
            });
        }
        let Sexp::List(items) = node else {
            continue;
        };
        if depth >= limits.max_depth {
            return Err(RecordError::DepthLimitExceeded {
                path: cur_path,
                max_depth: limits.max_depth,
            });
        }
        let Some(Sexp::Symbol(tag)) = items.first() else {
            for (index, item) in items.iter().enumerate().rev() {
                stack.push((item, depth + 1, indexed_path(&cur_path, "item", index)));
            }
            continue;
        };
        if tag == "meta" {
            return Err(RecordError::ForbiddenMeta { path: cur_path });
        }
        if let Some(schema) = lookup_schema(tag) {
            let view =
                parse_record_inner_budgeted(node, Some(schema), policy, depth, limits, &cur_path)?;
            // `parse_record_inner_budgeted` already accounted for unknown fields' node/depth
            // budgets; account for the record head + retained `(key value)` wrappers here, then
            // push each retained field's value onto `stack`.
            nodes = nodes
                .checked_add(1 + view.fields.len() * 2)
                .ok_or_else(|| RecordError::NodeLimitExceeded {
                    path: cur_path.clone(),
                    max_nodes: limits.max_nodes,
                })?;
            if nodes > limits.max_nodes {
                return Err(RecordError::NodeLimitExceeded {
                    path: cur_path,
                    max_nodes: limits.max_nodes,
                });
            }
            if depth + 1 >= limits.max_depth && !view.fields.is_empty() {
                return Err(RecordError::DepthLimitExceeded {
                    path: cur_path,
                    max_depth: limits.max_depth,
                });
            }
            for (key, field_val) in view.fields.into_iter().rev() {
                stack.push((field_val, depth + 2, child_path(&cur_path, key)));
            }
        } else {
            // Account for the head symbol node and push argument children at `depth + 1`.
            nodes = nodes
                .checked_add(1)
                .ok_or_else(|| RecordError::NodeLimitExceeded {
                    path: cur_path.clone(),
                    max_nodes: limits.max_nodes,
                })?;
            if nodes > limits.max_nodes {
                return Err(RecordError::NodeLimitExceeded {
                    path: cur_path,
                    max_nodes: limits.max_nodes,
                });
            }
            for (index, item) in items[1..].iter().enumerate().rev() {
                stack.push((item, depth + 1, indexed_path(&cur_path, "child", index + 1)));
            }
        }
    }
    Ok(())
}

/// Validate the sorted root section list of a Format-2 envelope (children `3..`).
///
/// Checks that every section is a list headed by a valid lowercase kebab-case symbol (never
/// `meta`), that section tags are unique and strictly ascending in raw UTF-8 byte order, that all
/// `root_schema.required` sections are present, and that each section validates according to
/// `lookup_schema` and `policy`.
///
/// # Errors
/// Returns [`RecordError`] on ordering, duplicate, missing required section, `(meta ...)`, or
/// section-body validation failures.
pub fn validate_format2_sections<F>(
    sections: &[Sexp],
    root_schema: RecordSchema,
    lookup_schema: F,
    policy: UnknownKeyPolicy,
    limits: &RecordLimits,
    path: &str,
) -> Result<(), RecordError>
where
    F: Fn(&str) -> Option<RecordSchema>,
{
    let mut seen: Vec<&str> = Vec::with_capacity(sections.len());
    for (index, section) in sections.iter().enumerate() {
        let Sexp::List(items) = section else {
            return Err(RecordError::ExpectedRecord {
                path: indexed_path(path, "section", index),
                expected: root_schema.tag.to_owned(),
                detail: "root sections must be keyed record nodes".to_owned(),
            });
        };
        let Some(Sexp::Symbol(tag)) = items.first() else {
            return Err(RecordError::ExpectedRecord {
                path: indexed_path(path, "section", index),
                expected: root_schema.tag.to_owned(),
                detail: "root section must start with a symbol tag".to_owned(),
            });
        };
        let sec_path = child_path(path, tag);
        if tag == "meta" {
            return Err(RecordError::ForbiddenMeta { path: sec_path });
        }
        if !is_valid_kebab_key(tag) {
            return Err(RecordError::InvalidTag {
                path: sec_path,
                tag: tag.clone(),
            });
        }
        if seen.iter().any(|prev| *prev == tag) {
            return Err(RecordError::DuplicateKey {
                path: path.to_owned(),
                tag: root_schema.tag.to_owned(),
                key: tag.clone(),
            });
        }
        if let Some(&previous) = seen.last()
            && previous.as_bytes() >= tag.as_bytes()
        {
            return Err(RecordError::UnsortedKeys {
                path: path.to_owned(),
                tag: root_schema.tag.to_owned(),
                previous: previous.to_owned(),
                key: tag.clone(),
            });
        }
        seen.push(tag.as_str());

        if root_schema.allows(tag) {
            if let Some(sec_schema) = lookup_schema(tag) {
                validate_record_node(section, sec_schema, policy, limits, &sec_path)?;
                validate_keyed_tree(section, &lookup_schema, policy, limits, &sec_path)?;
            } else {
                let view = RecordView::parse_any(section, limits, &sec_path)?;
                for (key, field_val) in view.iter() {
                    validate_keyed_tree(
                        field_val,
                        &lookup_schema,
                        policy,
                        limits,
                        &child_path(&sec_path, key),
                    )?;
                }
            }
        } else {
            match policy {
                UnknownKeyPolicy::Reject => {
                    return Err(RecordError::UnsupportedField {
                        path: path.to_owned(),
                        tag: root_schema.tag.to_owned(),
                        key: tag.clone(),
                    });
                }
                UnknownKeyPolicy::Skip => {
                    // Validate unknown optional root section as a keyed record with bounded
                    // value inspection and strict rejection of nested `(meta ...)`.
                    let view = RecordView::parse_any(section, limits, &sec_path)?;
                    for (key, field_val) in view.iter() {
                        validate_bounded_value(field_val, limits, &child_path(&sec_path, key))?;
                    }
                }
            }
        }
    }

    for required in root_schema.required {
        if !seen.contains(required) {
            return Err(RecordError::MissingRequiredField {
                path: path.to_owned(),
                tag: root_schema.tag.to_owned(),
                key: (*required).to_owned(),
            });
        }
    }
    Ok(())
}

fn validate_tag_name(tag: &str, path: &str) -> Result<(), RecordError> {
    if tag == "meta" {
        return Err(RecordError::ForbiddenMeta {
            path: path.to_owned(),
        });
    }
    if !is_valid_kebab_key(tag) {
        return Err(RecordError::InvalidTag {
            path: path.to_owned(),
            tag: tag.to_owned(),
        });
    }
    Ok(())
}

fn child_path(path: &str, segment: &str) -> String {
    format!("{path}/{segment}")
}

fn indexed_path(path: &str, segment: &str, index: usize) -> String {
    format!("{path}/{segment}[{index}]")
}

fn validate_no_meta_iter(value: &Sexp, path: &str) -> Result<(), RecordError> {
    let mut stack = vec![value];
    while let Some(node) = stack.pop() {
        let Sexp::List(items) = node else {
            continue;
        };
        if let Some(Sexp::Symbol(head)) = items.first()
            && head == "meta"
        {
            return Err(RecordError::ForbiddenMeta {
                path: path.to_owned(),
            });
        }
        for item in items.iter().rev() {
            stack.push(item);
        }
    }
    Ok(())
}

fn validate_bounded_value_budgeted(
    value: &Sexp,
    base_depth: usize,
    nodes: &mut usize,
    limits: &RecordLimits,
    path: &str,
) -> Result<(), RecordError> {
    let mut stack: Vec<(&Sexp, usize)> = vec![(value, base_depth)];
    while let Some((node, depth)) = stack.pop() {
        *nodes = nodes
            .checked_add(1)
            .ok_or_else(|| RecordError::NodeLimitExceeded {
                path: path.to_owned(),
                max_nodes: limits.max_nodes,
            })?;
        if *nodes > limits.max_nodes {
            return Err(RecordError::NodeLimitExceeded {
                path: path.to_owned(),
                max_nodes: limits.max_nodes,
            });
        }
        let Sexp::List(items) = node else {
            continue;
        };
        if depth >= limits.max_depth {
            return Err(RecordError::DepthLimitExceeded {
                path: path.to_owned(),
                max_depth: limits.max_depth,
            });
        }
        if let Some(Sexp::Symbol(head)) = items.first()
            && head == "meta"
        {
            return Err(RecordError::ForbiddenMeta {
                path: path.to_owned(),
            });
        }
        for item in items.iter().rev() {
            stack.push((item, depth + 1));
        }
    }
    Ok(())
}

fn parse_record_inner<'a>(
    value: &'a Sexp,
    schema: Option<RecordSchema>,
    policy: UnknownKeyPolicy,
    limits: &RecordLimits,
    path: &str,
) -> Result<RecordView<'a>, RecordError> {
    parse_record_inner_budgeted(value, schema, policy, 0, limits, path)
}

fn parse_record_inner_budgeted<'a>(
    value: &'a Sexp,
    schema: Option<RecordSchema>,
    policy: UnknownKeyPolicy,
    base_depth: usize,
    limits: &RecordLimits,
    path: &str,
) -> Result<RecordView<'a>, RecordError> {
    let expected_name = schema.map_or("record", |s| s.tag);
    let Sexp::List(items) = value else {
        return Err(RecordError::ExpectedRecord {
            path: path.to_owned(),
            expected: expected_name.to_owned(),
            detail: "expected list".to_owned(),
        });
    };
    let Some(Sexp::Symbol(actual_tag)) = items.first() else {
        return Err(RecordError::ExpectedRecord {
            path: path.to_owned(),
            expected: expected_name.to_owned(),
            detail: "expected leading record tag symbol".to_owned(),
        });
    };
    if actual_tag == "meta" {
        return Err(RecordError::ForbiddenMeta {
            path: path.to_owned(),
        });
    }
    if !is_valid_kebab_key(actual_tag) {
        return Err(RecordError::InvalidTag {
            path: path.to_owned(),
            tag: actual_tag.clone(),
        });
    }
    if let Some(expected_schema) = schema
        && actual_tag != expected_schema.tag
    {
        return Err(RecordError::ExpectedRecord {
            path: path.to_owned(),
            expected: expected_schema.tag.to_owned(),
            detail: format!("found `{actual_tag}`"),
        });
    }

    let raw_fields = &items[1..];
    let mut seen_keys: Vec<&'a str> = Vec::with_capacity(raw_fields.len());
    let mut retained: Vec<(&'a str, &'a Sexp)> = Vec::with_capacity(raw_fields.len());
    let mut skipped_unknown_count = 0_usize;

    for field in raw_fields {
        let Sexp::List(pair) = field else {
            return Err(RecordError::PositionalField {
                path: path.to_owned(),
                tag: actual_tag.clone(),
            });
        };
        if pair.len() != 2 {
            return Err(RecordError::InvalidFieldArity {
                path: path.to_owned(),
                tag: actual_tag.clone(),
                found: pair.len(),
            });
        }
        let Some(Sexp::Symbol(key)) = pair.first() else {
            return Err(RecordError::InvalidKey {
                path: path.to_owned(),
                tag: actual_tag.clone(),
                key: "<non-symbol>".to_owned(),
            });
        };
        if key == "meta" {
            return Err(RecordError::ForbiddenMeta {
                path: child_path(path, key),
            });
        }
        if !is_valid_kebab_key(key) {
            return Err(RecordError::InvalidKey {
                path: path.to_owned(),
                tag: actual_tag.clone(),
                key: key.clone(),
            });
        }
        if seen_keys.iter().any(|seen| *seen == key) {
            return Err(RecordError::DuplicateKey {
                path: path.to_owned(),
                tag: actual_tag.clone(),
                key: key.clone(),
            });
        }
        if let Some(&previous) = seen_keys.last()
            && previous.as_bytes() >= key.as_bytes()
        {
            return Err(RecordError::UnsortedKeys {
                path: path.to_owned(),
                tag: actual_tag.clone(),
                previous: previous.to_owned(),
                key: key.clone(),
            });
        }
        seen_keys.push(key.as_str());

        let field_val = &pair[1];
        if let Some(expected_schema) = schema
            && !expected_schema.allows(key)
        {
            match policy {
                UnknownKeyPolicy::Reject => {
                    return Err(RecordError::UnsupportedField {
                        path: path.to_owned(),
                        tag: actual_tag.clone(),
                        key: key.clone(),
                    });
                }
                UnknownKeyPolicy::Skip => {
                    let mut nodes: usize = 0;
                    validate_bounded_value_budgeted(
                        field_val,
                        base_depth + 2,
                        &mut nodes,
                        limits,
                        &child_path(path, key),
                    )?;
                    skipped_unknown_count += 1;
                    continue;
                }
            }
        }
        retained.push((key.as_str(), field_val));
    }

    if let Some(expected_schema) = schema {
        for required in expected_schema.required {
            if !seen_keys.contains(required) {
                return Err(RecordError::MissingRequiredField {
                    path: path.to_owned(),
                    tag: actual_tag.clone(),
                    key: (*required).to_owned(),
                });
            }
        }
    }

    Ok(RecordView {
        tag: actual_tag.as_str(),
        path: path.to_owned(),
        fields: retained,
        skipped_unknown_count,
    })
}

#[cfg(test)]
#[path = "record_test.rs"]
mod tests;
