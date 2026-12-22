//! Keyed-record schema, builder, and validation for provisional Format 2 text.
//!
//! Every record node is `(tag (key value) ...)`. Keys are unique and sorted in
//! strictly ascending raw UTF-8 byte order; declared defaults are omitted by
//! the caller. Positional records and `(meta ...)` extension bags are rejected.

use handroll::sexp::Sexp;

use crate::HirArtifactError;

/// Build a path-aware Format 2 error.
pub(super) fn fail(path: &str, detail: impl AsRef<str>) -> HirArtifactError {
    HirArtifactError::MalformedSnapshot {
        kind: "format2",
        detail: format!("format 2 at {path}: {}", detail.as_ref()),
    }
}

/// Join a child node path segment.
pub(super) fn child(path: &str, segment: &str) -> String {
    format!("{path}/{segment}")
}

/// Join an indexed child node path segment.
pub(super) fn indexed(path: &str, segment: &str, index: usize) -> String {
    format!("{path}/{segment}[{index}]")
}

/// Explicit record schema: allowed and required keys for one record tag.
#[derive(Clone, Copy, Debug)]
pub(super) struct RecordSchema {
    pub(super) tag: &'static str,
    pub(super) required: &'static [&'static str],
    pub(super) optional: &'static [&'static str],
}

impl RecordSchema {
    fn allows(self, key: &str) -> bool {
        self.required.contains(&key) || self.optional.contains(&key)
    }
}

/// Complete provisional record schema for the supported Format 2 subset.
///
/// The root `hir` record is an envelope whose required sections are sorted
/// record nodes after the `(format 2 0)` and `(requires (...))` header.
/// Every other entry validates the keyed fields of its node tag.
pub(super) const RECORD_SCHEMAS: &[RecordSchema] = &[
    RecordSchema {
        tag: "hir",
        required: &["interner", "module", "source", "type-table"],
        optional: &[],
    },
    RecordSchema {
        tag: "source",
        required: &[],
        optional: &["content-hash", "path"],
    },
    RecordSchema {
        tag: "interner",
        required: &[],
        optional: &["symbols"],
    },
    RecordSchema {
        tag: "type-table",
        required: &[],
        optional: &[
            "authored-bits",
            "authored-over-128-int",
            "authored-page-width",
            "authored-wide-int",
            "indices",
            "next-index-var",
            "types",
            "unspecified-shape",
        ],
    },
    RecordSchema {
        tag: "module",
        required: &[],
        optional: &["entry", "entry-args-name", "entry-is-async", "items"],
    },
    RecordSchema {
        tag: "item",
        required: &["def", "id", "kind", "span"],
        optional: &[],
    },
    RecordSchema {
        tag: "function",
        required: &["name"],
        optional: &[
            "body",
            "cli-args",
            "err-ty",
            "field-walk-instance",
            "field-walk-template",
            "is-arena",
            "is-async",
            "is-capturing",
            "is-generator",
            "is-kernel",
            "is-pure",
            "is-readonly",
            "is-static",
            "parameters",
            "posture",
            "ret-ty",
        ],
    },
    RecordSchema {
        tag: "parameter",
        required: &["def", "name", "span", "ty"],
        optional: &["default", "mode", "optional", "sponte"],
    },
    RecordSchema {
        tag: "block",
        required: &["span"],
        optional: &[
            "breakable",
            "end",
            "expr",
            "pure",
            "readonly",
            "statements",
            "static",
        ],
    },
    RecordSchema {
        tag: "end",
        required: &["id", "span"],
        optional: &[],
    },
    RecordSchema {
        tag: "statement",
        required: &["id", "kind", "span"],
        optional: &[],
    },
    RecordSchema {
        tag: "local",
        required: &["def", "name"],
        optional: &[
            "await-store",
            "init",
            "is-await",
            "mutable",
            "runtime-provided",
            "size",
            "ty",
        ],
    },
    RecordSchema {
        tag: "return",
        required: &[],
        optional: &["value"],
    },
    RecordSchema {
        tag: "expression",
        required: &["id", "kind", "span"],
        optional: &["ty"],
    },
    RecordSchema {
        tag: "argument",
        required: &["expr", "span"],
        optional: &["marker", "name", "spread"],
    },
    RecordSchema {
        tag: "call",
        required: &["callee"],
        optional: &["arguments", "error", "type-args"],
    },
    RecordSchema {
        tag: "conversion",
        required: &["source", "target"],
        optional: &["implicit", "params", "recovery", "route"],
    },
    RecordSchema {
        tag: "widen",
        required: &["from", "operand", "to"],
        optional: &[],
    },
    RecordSchema {
        tag: "assert",
        required: &["condition"],
        optional: &["message"],
    },
    RecordSchema {
        tag: "store",
        required: &["kind"],
        optional: &["inferred-from", "inferred-text", "slot"],
    },
];

/// Look up a record schema by tag.
pub(super) fn lookup_schema(tag: &str) -> Result<RecordSchema, HirArtifactError> {
    if tag == "meta" {
        return Err(fail(
            tag,
            "the `(meta ...)` extension bag is forbidden in format 2",
        ));
    }
    RECORD_SCHEMAS
        .iter()
        .copied()
        .find(|schema| schema.tag == tag)
        .ok_or_else(|| fail(tag, format!("unsupported record tag `{tag}`")))
}

fn is_record_tag(tag: &str) -> bool {
    RECORD_SCHEMAS.iter().any(|schema| schema.tag == tag)
}

/// Build one keyed Format 2 record with schema-checked fields.
pub(super) struct RecordBuilder<'a> {
    tag: &'static str,
    path: &'a str,
    fields: Vec<(&'static str, Sexp)>,
}

impl<'a> RecordBuilder<'a> {
    /// Start a record for `tag` at `path`, rejecting `meta` and unknown tags.
    pub(super) fn new(tag: &'static str, path: &'a str) -> Result<Self, HirArtifactError> {
        if tag == "meta" {
            return Err(fail(
                path,
                "the `(meta ...)` extension bag is forbidden in format 2",
            ));
        }
        lookup_schema(tag)?;
        Ok(Self {
            tag,
            path,
            fields: Vec::new(),
        })
    }

    /// Add a field only when it has a non-default value.
    pub(super) fn opt(&mut self, key: &'static str, value: Option<Sexp>) {
        if let Some(value) = value {
            self.fields.push((key, value));
        }
    }

    /// Add a required field.
    pub(super) fn field(&mut self, key: &'static str, value: Sexp) {
        self.fields.push((key, value));
    }

    /// Add a boolean field only when true; `#false` is the declared default.
    pub(super) fn flag(&mut self, key: &'static str, value: bool) {
        if value {
            self.fields.push((key, Sexp::Bool(true)));
        }
    }

    /// Validate and emit `(tag (key value) ...)` with byte-sorted unique keys.
    pub(super) fn build(mut self) -> Result<Sexp, HirArtifactError> {
        let schema = lookup_schema(self.tag)?;
        let mut seen: Vec<&'static str> = Vec::with_capacity(self.fields.len());
        for (key, _) in &self.fields {
            if *key == "meta" {
                return Err(fail(
                    self.path,
                    format!("record `{}` cannot carry a `meta` field", self.tag),
                ));
            }
            if !schema.allows(key) {
                return Err(fail(
                    self.path,
                    format!("record `{}` has unsupported field `{key}`", self.tag),
                ));
            }
            if seen.contains(key) {
                return Err(fail(
                    self.path,
                    format!("record `{}` has duplicate field `{key}`", self.tag),
                ));
            }
            seen.push(key);
        }
        for required in schema.required {
            if !seen.contains(required) {
                return Err(fail(
                    self.path,
                    format!(
                        "record `{}` is missing required field `{required}`",
                        self.tag
                    ),
                ));
            }
        }
        self.fields
            .sort_unstable_by(|(left, _), (right, _)| left.as_bytes().cmp(right.as_bytes()));
        if self
            .fields
            .windows(2)
            .any(|pair| pair[0].0.as_bytes() >= pair[1].0.as_bytes())
        {
            return Err(fail(
                self.path,
                format!("record `{}` keys are not strictly ascending", self.tag),
            ));
        }
        let mut items = Vec::with_capacity(self.fields.len() + 1);
        items.push(Sexp::Symbol(self.tag.to_owned()));
        for (key, value) in self.fields {
            items.push(Sexp::List(vec![Sexp::Symbol(key.to_owned()), value]));
        }
        Ok(Sexp::List(items))
    }
}

/// Validate one keyed record node `(tag (key value) ...)` at `path`.
///
/// Positional shapes, duplicate or unsorted keys, unknown schema keys, missing
/// required keys, and `(meta ...)` records are rejected with node/field context.
pub(super) fn validate_record_node(
    tag: &str,
    value: &Sexp,
    path: &str,
) -> Result<(), HirArtifactError> {
    if tag == "meta" {
        return Err(fail(
            path,
            "the `(meta ...)` extension bag is forbidden in format 2",
        ));
    }
    let schema = lookup_schema(tag)?;
    let Sexp::List(items) = value else {
        return Err(fail(path, format!("expected record node `{tag}`")));
    };
    let Some(Sexp::Symbol(actual)) = items.first() else {
        return Err(fail(path, format!("expected record head `{tag}`")));
    };
    if actual != tag {
        return Err(fail(
            path,
            format!("expected record head `{tag}`, found `{actual}`"),
        ));
    }
    validate_record_fields(schema, &items[1..], path)?;
    for field in &items[1..] {
        let Sexp::List(pair) = field else {
            continue;
        };
        let key = match pair.first() {
            Some(Sexp::Symbol(key)) => key.as_str(),
            _ => "field",
        };
        if let Some(value) = pair.get(1) {
            validate_keyed_tree(value, &child(path, key))?;
        }
    }
    Ok(())
}

fn validate_record_fields(
    schema: RecordSchema,
    fields: &[Sexp],
    path: &str,
) -> Result<(), HirArtifactError> {
    let mut keys: Vec<String> = Vec::with_capacity(fields.len());
    for field in fields {
        let Sexp::List(pair) = field else {
            return Err(fail(
                path,
                format!(
                    "record `{}` fields must be `(key value)` pairs, found a positional field",
                    schema.tag
                ),
            ));
        };
        if pair.len() != 2 {
            return Err(fail(
                path,
                format!(
                    "record `{}` field must have exactly one key and one value, found {} elements",
                    schema.tag,
                    pair.len()
                ),
            ));
        }
        let Some(Sexp::Symbol(key)) = pair.first() else {
            return Err(fail(
                path,
                format!("record `{}` field key must be a symbol", schema.tag),
            ));
        };
        if key == "meta" {
            return Err(fail(
                path,
                format!("record `{}` cannot carry a `meta` field", schema.tag),
            ));
        }
        if !schema.allows(key) {
            return Err(fail(
                path,
                format!("record `{}` has unsupported field `{key}`", schema.tag),
            ));
        }
        if keys.iter().any(|seen| seen == key) {
            return Err(fail(
                path,
                format!("record `{}` has duplicate field `{key}`", schema.tag),
            ));
        }
        if let Some(previous) = keys.last()
            && previous.as_bytes() >= key.as_bytes()
        {
            return Err(fail(
                path,
                format!(
                    "record `{}` keys must be strictly ascending raw UTF-8 bytes: `{previous}` before `{key}`",
                    schema.tag
                ),
            ));
        }
        keys.push(key.clone());
    }
    for required in schema.required {
        if !keys.iter().any(|key| key == required) {
            return Err(fail(
                path,
                format!(
                    "record `{}` is missing required field `{required}`",
                    schema.tag
                ),
            ));
        }
    }
    Ok(())
}

/// Validate the Format 2 root envelope and every nested keyed record.
///
/// Also rejects any `(meta ...)` node anywhere in the tree.
pub(super) fn validate_keyed_tree(value: &Sexp, path: &str) -> Result<(), HirArtifactError> {
    let Sexp::List(items) = value else {
        return Ok(());
    };
    let Some(Sexp::Symbol(tag)) = items.first() else {
        for (index, item) in items.iter().enumerate() {
            validate_keyed_tree(item, &indexed(path, "item", index))?;
        }
        return Ok(());
    };
    if tag == "meta" {
        return Err(fail(
            path,
            "the `(meta ...)` extension bag is forbidden in format 2",
        ));
    }
    if tag == "hir" {
        return validate_root(items, path);
    }
    if is_record_tag(tag) {
        return validate_record_node(tag, value, path);
    }
    for (index, item) in items.iter().enumerate() {
        validate_keyed_tree(item, &indexed(path, "child", index))?;
    }
    Ok(())
}

fn validate_root(items: &[Sexp], path: &str) -> Result<(), HirArtifactError> {
    let Some(Sexp::List(format)) = items.get(1) else {
        return Err(fail(path, "root is missing `(format 2 0)` header"));
    };
    if !matches!(
        format.as_slice(),
        [Sexp::Symbol(tag), Sexp::Uint(2), Sexp::Uint(0)] if tag == "format"
    ) {
        return Err(fail(
            path,
            "root format header must be exactly `(format 2 0)`",
        ));
    }
    let Some(Sexp::List(requires)) = items.get(2) else {
        return Err(fail(path, "root is missing `(requires (...))` header"));
    };
    let [Sexp::Symbol(head), Sexp::List(tags)] = requires.as_slice() else {
        return Err(fail(
            path,
            "root requires header must be `(requires (<tag> ...))`",
        ));
    };
    if head != "requires" {
        return Err(fail(
            path,
            "root requires header must start with `requires`",
        ));
    }
    let mut previous: Option<&str> = None;
    for tag in tags {
        let Sexp::Symbol(tag) = tag else {
            return Err(fail(path, "requires tags must be bare symbols"));
        };
        if let Some(previous) = previous
            && previous.as_bytes() >= tag.as_bytes()
        {
            return Err(fail(
                path,
                "requires tags must be strictly sorted and deduplicated",
            ));
        }
        previous = Some(tag.as_str());
    }
    let schema = lookup_schema("hir")?;
    let sections = &items[3..];
    let mut keys: Vec<String> = Vec::with_capacity(sections.len());
    for section in sections {
        let Sexp::List(section_items) = section else {
            return Err(fail(path, "root sections must be keyed record nodes"));
        };
        let Some(Sexp::Symbol(tag)) = section_items.first() else {
            return Err(fail(path, "root section must start with a symbol tag"));
        };
        if tag == "meta" {
            return Err(fail(
                path,
                "the `(meta ...)` extension bag is forbidden in format 2",
            ));
        }
        if !schema.allows(tag) {
            return Err(fail(path, format!("root has unsupported section `{tag}`")));
        }
        if let Some(previous) = keys.last()
            && previous.as_bytes() >= tag.as_bytes()
        {
            return Err(fail(
                path,
                format!(
                    "root sections must be strictly ascending raw UTF-8 bytes: `{previous}` before `{tag}`"
                ),
            ));
        }
        keys.push(tag.clone());
        validate_record_node(tag, section, &child(path, tag))?;
    }
    for required in schema.required {
        if !keys.iter().any(|key| key == required) {
            return Err(fail(
                path,
                format!("root is missing required section `{required}`"),
            ));
        }
    }
    Ok(())
}
