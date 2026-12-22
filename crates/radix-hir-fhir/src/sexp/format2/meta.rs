//! Format 2 engine metadata records: source identity, interner, and type table.

use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;
use radix_types::{TypeId, TypeTableSnapshot};

use crate::HirArtifactError;
use crate::artifact::{AuthoredWideIntWire, SourceIdentity};

use super::record::{RecordBuilder, child, fail};

/// Encode one type id value used by expression, local, and parameter fields.
pub(super) fn encode_type_id(ty: TypeId) -> Sexp {
    Sexp::Uint(u64::from(ty.0))
}

/// Encode one source identity record with empty default strings omitted.
pub(super) fn encode_source(value: &SourceIdentity, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("source", path)?;
    record.opt(
        "content-hash",
        (!value.content_hash.is_empty()).then(|| Sexp::Str(value.content_hash.clone())),
    );
    record.opt(
        "path",
        (!value.relative_path.is_empty()).then(|| Sexp::Str(value.relative_path.clone())),
    );
    record.build()
}

/// Encode the ordered interner string table as `(interner (symbols (...)))`.
pub(super) fn encode_interner(strings: &[String], path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("interner", path)?;
    record.opt(
        "symbols",
        (!strings.is_empty())
            .then(|| Sexp::List(strings.iter().map(|text| Sexp::Str(text.clone())).collect())),
    );
    record.build()
}

/// Encode the type table as a keyed metadata record with compact positional
/// type and index constructors.
pub(super) fn encode_type_table(
    snapshot: &TypeTableSnapshot,
    authored_wide_int: Option<AuthoredWideIntWire>,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("type-table", path)?;
    if snapshot.authored_bits() != 0 {
        record.field("authored-bits", Sexp::Uint(snapshot.authored_bits()));
    }
    if let Some(first) = snapshot.authored_over_128_int() {
        // Tri-state provenance: absence means legacy unknown, while `#nil`
        // records that provenance is known and no over-128-bit integer exists.
        record.field(
            "authored-over-128-int",
            first.map_or(Sexp::Nil, crate::sexp::encode_numeric_width),
        );
    }
    if snapshot.authored_page_width() {
        record.field("authored-page-width", Sexp::Bool(true));
    }
    if let Some(AuthoredWideIntWire { first }) = authored_wide_int {
        record.field(
            "authored-wide-int",
            first.map_or(Sexp::Nil, crate::sexp::encode_numeric_width),
        );
    }
    if !snapshot.assoc_size_value_indices().is_empty() {
        return Err(fail(
            &child(path, "assoc-size-values"),
            "assoc-size projection rows are outside the format 2 spike subset",
        ));
    }
    if !snapshot.forwarded_builtin_policy_words().is_empty() {
        return Err(fail(
            &child(path, "forwarded-policy-words"),
            "forwarded policy-word rows are outside the format 2 spike subset",
        ));
    }
    let indices_path = child(path, "indices");
    if !snapshot.indices().is_empty() {
        let indices = snapshot
            .indices()
            .iter()
            .enumerate()
            .map(|(index, value)| {
                crate::sexp::encode_index(value, interner).map_err(|error| {
                    fail(
                        &format!("{indices_path}[{index}]"),
                        format!("invalid index expression: {error}"),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        record.field("indices", Sexp::List(indices));
    }
    if snapshot.next_index_var() != 0 {
        record.field(
            "next-index-var",
            Sexp::Uint(u64::from(snapshot.next_index_var())),
        );
    }
    let types_path = child(path, "types");
    if !snapshot.types().is_empty() {
        let types = snapshot
            .types()
            .iter()
            .enumerate()
            .map(|(index, value)| {
                crate::sexp::encode_type(value, interner).map_err(|error| {
                    fail(
                        &format!("{types_path}[{index}]"),
                        format!("invalid type expression: {error}"),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        record.field("types", Sexp::List(types));
    }
    if let Some(shape) = snapshot.unspecified_shape() {
        record.field("unspecified-shape", Sexp::Uint(u64::from(shape.0)));
    }
    record.build()
}
