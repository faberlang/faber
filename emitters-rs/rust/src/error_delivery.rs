//! Shared Rust error-delivery adapter for mixed caught error unions.
//!
//! Every producer that hands an error to a channel (a throw, a failable call,
//! a checked route) goes through one plan keyed by the producer's semantic
//! source type and the destination error type:
//!
//! - identical carriers pass through;
//! - a direct member takes the destination wrapper's explicit constructor;
//! - a proper source subunion is moved variant-by-variant through an
//!   exhaustive consuming `match`.
//!
//! Variants are keyed by canonical Faber member identity (semantic type
//! equality), never by the erased dynamic tag or the Rust payload spelling,
//! so distinct members sharing either stay apart; `From` is not used to
//! disambiguate those cases.

use crate::module::RustCodegen;
use crate::type_shape::type_from_id;
use radix_codegen_shared::CodegenError;
use radix_types::{Type, TypeId, TypeTable};

/// How one error value reaches its destination channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ErrorDelivery {
    /// Source and destination carriers are the same type, or the destination
    /// is not a sealed union: the value is written unchanged.
    PassThrough,
    /// The source is one member of the destination union.
    Member { wrapper: String, variant: String },
    /// The source is a proper subunion of the destination union: each source
    /// variant moves into the destination variant of the same member.
    SubUnion {
        source: String,
        arms: Vec<(String, String)>,
    },
}

impl ErrorDelivery {
    /// Whether the value is written unchanged.
    pub(crate) fn is_pass_through(&self) -> bool {
        matches!(self, Self::PassThrough)
    }

    /// Text around the producer's error value: `prefix`, then the value, then
    /// `suffix`.
    pub(crate) fn wrap(&self) -> (String, String) {
        match self {
            Self::PassThrough => (String::new(), String::new()),
            Self::Member { wrapper, variant } => (format!("{wrapper}::{variant}("), ")".to_owned()),
            Self::SubUnion { source, arms } => {
                let arms = arms
                    .iter()
                    .map(|(from, to)| format!("{source}::{from}({INNER}) => {to}({INNER})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                ("match ".to_owned(), format!(" {{ {arms} }}"))
            }
        }
    }

    /// A `map_err` argument adapting the producer's error outcome: the
    /// explicit constructor for a member, a consuming closure for a subunion.
    /// `None` when the value is written unchanged.
    pub(crate) fn map_err(&self) -> Option<String> {
        match self {
            Self::PassThrough => None,
            Self::Member { wrapper, variant } => Some(format!("{wrapper}::{variant}")),
            Self::SubUnion { source: _, arms: _ } => {
                let (prefix, suffix) = self.wrap();
                Some(format!("|{CLOSURE_ARG}| {prefix}{CLOSURE_ARG}{suffix}"))
            }
        }
    }
}

/// Binding for the moved payload inside each subunion arm.
const INNER: &str = "__faber_member";
/// Closure parameter receiving the producer's error outcome.
const CLOSURE_ARG: &str = "__faber_err";

/// Resolve aliases so member identity compares the underlying types.
fn resolved(types: &TypeTable, ty: TypeId) -> TypeId {
    match types.get(ty) {
        Type::Alias(_, underlying) => resolved(types, *underlying),
        _ => ty,
    }
}

/// Plan how an error of `source_ty` reaches the `dest_ty` channel.
pub(crate) fn error_delivery(
    codegen: &RustCodegen<'_>,
    source_ty: Option<TypeId>,
    dest_ty: Option<TypeId>,
    types: &TypeTable,
) -> Result<ErrorDelivery, CodegenError> {
    let (Some(source), Some(dest)) = (source_ty, dest_ty) else {
        return Ok(ErrorDelivery::PassThrough);
    };
    let Type::Union(dest_members) = type_from_id(dest, types).clone() else {
        return Ok(ErrorDelivery::PassThrough);
    };
    if !crate::heritage::union_is_nominal(&dest_members, types) {
        return Ok(ErrorDelivery::PassThrough);
    }
    if types.equals(resolved(types, source), resolved(types, dest)) {
        return Ok(ErrorDelivery::PassThrough);
    }
    let wrapper = codegen.union_wrapper_name_for(&dest_members, types);
    let dest_variant = |member: TypeId| {
        dest_members
            .iter()
            .find(|dest| types.equals(**dest, member))
            .map(|dest| {
                crate::heritage::union_member_variant_name(codegen, &dest_members, *dest, types)
            })
    };
    if let Some(variant) = dest_variant(source) {
        return Ok(ErrorDelivery::Member { wrapper, variant });
    }
    if let Type::Union(source_members) = type_from_id(source, types).clone() {
        if !crate::heritage::union_is_nominal(&source_members, types) {
            return Err(CodegenError::not_yet(
                "a primitive-only source union cannot be delivered into a nominal error union",
                Vec::new(),
            ));
        }
        let arms = source_members
            .iter()
            .filter_map(|member| {
                dest_variant(*member).map(|to| {
                    (
                        crate::heritage::union_member_variant_name(
                            codegen,
                            &source_members,
                            *member,
                            types,
                        ),
                        format!("{wrapper}::{to}"),
                    )
                })
            })
            .collect::<Vec<_>>();
        if arms.len() == source_members.len() {
            return Ok(ErrorDelivery::SubUnion {
                source: codegen.union_wrapper_name_for(&source_members, types),
                arms,
            });
        }
    }
    Ok(ErrorDelivery::PassThrough)
}
