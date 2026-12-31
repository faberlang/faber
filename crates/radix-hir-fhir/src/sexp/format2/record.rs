//! Keyed-record schema, builder, and validation for provisional Format 2 text.
//!
//! Every record node is `(tag (key value) ...)`. Keys are unique and sorted in
//! strictly ascending raw UTF-8 byte order; declared defaults are omitted by
//! the caller. Positional records and `(meta ...)` extension bags are rejected.

use radix_sexp::sexp::Sexp;
use radix_types::DefId;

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

/// Encode one definition identity as a compact `(def band offset)` atom.
pub(super) fn def_at(value: DefId, path: &str) -> Result<Sexp, HirArtifactError> {
    crate::sexp::encode_def_id(value)
        .map_err(|error| fail(path, format!("invalid definition identity: {error}")))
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
        optional: &[
            "analysis-stamp",
            "callable-discipline",
            "display-tokens",
            "function-facts",
            "gpu-builtins",
            "kernel-eligibility",
            "presentation",
            "provenance",
            "resolved-generic-calls",
            "resolved-uses",
            "resolver",
        ],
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
        tag: "array-lit",
        required: &[],
        optional: &["elements"],
    },
    RecordSchema {
        tag: "range-expr",
        required: &["end", "kind", "start", "step-fact"],
        optional: &["descending", "implied-start", "step"],
    },
    RecordSchema {
        tag: "store",
        required: &["kind"],
        optional: &["inferred-from", "inferred-text", "slot"],
    },
    RecordSchema {
        tag: "presentation",
        required: &[],
        optional: &["authored-types", "trivia"],
    },
    RecordSchema {
        tag: "trivia",
        required: &[],
        optional: &[
            "attachments",
            "block-ends",
            "entry",
            "owners",
            "program-end",
        ],
    },
    RecordSchema {
        tag: "owner",
        required: &["id", "kind"],
        optional: &["semantic"],
    },
    RecordSchema {
        tag: "attachment",
        required: &["anchor"],
        optional: &["leading"],
    },
    RecordSchema {
        tag: "block-end",
        required: &["id", "span"],
        optional: &[],
    },
    RecordSchema {
        tag: "program-end",
        required: &["id", "span"],
        optional: &[],
    },
    RecordSchema {
        tag: "authored",
        required: &["form", "site"],
        optional: &[],
    },
    RecordSchema {
        tag: "site",
        required: &["owner", "slot"],
        optional: &[],
    },
    RecordSchema {
        tag: "slot",
        required: &["kind"],
        optional: &["annotation", "field", "ordinal"],
    },
    RecordSchema {
        tag: "form",
        required: &["head", "ty"],
        optional: &["args", "label"],
    },
    RecordSchema {
        tag: "resolver",
        required: &[],
        optional: &["conversions"],
    },
    RecordSchema {
        tag: "conv",
        required: &["destination", "source", "span"],
        optional: &["builtin", "fn"],
    },
    RecordSchema {
        tag: "resolved-generic-calls",
        required: &[],
        optional: &["calls"],
    },
    RecordSchema {
        tag: "generic-call",
        required: &["span"],
        optional: &["bindings", "call-id", "callee"],
    },
    RecordSchema {
        tag: "binding",
        required: &["name", "source", "witness"],
        optional: &[],
    },
    RecordSchema {
        tag: "function-facts",
        required: &[],
        optional: &["entries", "entry"],
    },
    RecordSchema {
        tag: "entry",
        required: &["def", "fact"],
        optional: &[],
    },
    RecordSchema {
        tag: "fact",
        required: &[],
        optional: &[
            "calls",
            "captures",
            "direct-failure",
            "err-ty",
            "is-async",
            "is-generator",
            "may-fail",
            "parameters",
            "requires-await",
        ],
    },
    RecordSchema {
        tag: "capture",
        required: &["def", "mode"],
        optional: &[],
    },
    RecordSchema {
        tag: "param-mode",
        required: &["def", "mode"],
        optional: &[],
    },
    RecordSchema {
        tag: "provenance",
        required: &[],
        optional: &["functions"],
    },
    RecordSchema {
        tag: "provenance-row",
        required: &["function", "returned-borrow"],
        optional: &["last-uses", "regions"],
    },
    RecordSchema {
        tag: "region",
        required: &["from", "to"],
        optional: &[],
    },
    RecordSchema {
        tag: "last-use",
        required: &["borrower", "site"],
        optional: &[],
    },
    RecordSchema {
        tag: "resolved-uses",
        required: &[],
        optional: &["uses"],
    },
    RecordSchema {
        tag: "use",
        required: &["key", "kind"],
        optional: &["enclosing", "local"],
    },
    RecordSchema {
        tag: "gpu-builtins",
        required: &[],
        optional: &["builtins"],
    },
    RecordSchema {
        tag: "builtin",
        required: &["def", "name"],
        optional: &[],
    },
    RecordSchema {
        tag: "kernel-eligibility",
        required: &[],
        optional: &["functions"],
    },
    RecordSchema {
        tag: "elig",
        required: &["def", "status"],
        optional: &["dependencies", "reasons"],
    },
    RecordSchema {
        tag: "diag",
        required: &["code", "span"],
        optional: &["args", "issue"],
    },
    RecordSchema {
        tag: "callable-discipline",
        required: &[],
        optional: &["rows"],
    },
    RecordSchema {
        tag: "discipline-row",
        required: &["key"],
        optional: &[
            "authored-pure",
            "authored-static",
            "settled-pure",
            "settled-static",
        ],
    },
    RecordSchema {
        tag: "display-tokens",
        required: &[],
        optional: &["false", "none", "true", "tuple"],
    },
    RecordSchema {
        tag: "analysis-stamp",
        required: &["value"],
        optional: &[],
    },
    RecordSchema {
        tag: "space-decl",
        required: &["name"],
        optional: &[
            "axes",
            "axis-lookup",
            "constraints",
            "derived",
            "method-lookup",
            "methods",
            "type-params",
            "value-params",
            "witness-kinds",
        ],
    },
    RecordSchema {
        tag: "space-axis",
        required: &["def", "domain", "name", "order", "span", "ty"],
        optional: &["annotations"],
    },
    RecordSchema {
        tag: "space-constraint",
        required: &["polarity", "predicate", "span"],
        optional: &["annotations"],
    },
    RecordSchema {
        tag: "space-method",
        required: &["body", "def", "name", "ret-ty", "span"],
        optional: &["annotations", "axis-deps"],
    },
    RecordSchema {
        tag: "space-lookup",
        required: &["def", "name"],
        optional: &[],
    },
    RecordSchema {
        tag: "space-expr",
        required: &["id", "kind", "span"],
        optional: &[],
    },
    RecordSchema {
        tag: "space-named",
        required: &["path"],
        optional: &["def"],
    },
    RecordSchema {
        tag: "space-paren",
        required: &["expr"],
        optional: &[],
    },
    RecordSchema {
        tag: "space-apply",
        required: &["base"],
        optional: &["args"],
    },
    RecordSchema {
        tag: "space-binder",
        required: &[
            "op",
            "binder-def",
            "binder",
            "binder-span",
            "domain",
            "body",
        ],
        optional: &[],
    },
    RecordSchema {
        tag: "space-specialize",
        required: &["base"],
        optional: &["args"],
    },
    RecordSchema {
        tag: "space-refine",
        required: &["base"],
        optional: &["constraints"],
    },
    RecordSchema {
        tag: "space-mapping",
        required: &["domain", "codomain"],
        optional: &[],
    },
    RecordSchema {
        tag: "space-relation",
        required: &["left", "right"],
        optional: &[],
    },
    RecordSchema {
        tag: "space-binary",
        required: &["left", "op", "right"],
        optional: &[],
    },
    RecordSchema {
        tag: "point-construct",
        required: &["space", "target"],
        optional: &["fields"],
    },
    RecordSchema {
        tag: "object-field",
        required: &["key"],
        optional: &["value"],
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
