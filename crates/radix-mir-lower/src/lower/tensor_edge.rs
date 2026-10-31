//! Portable tensor edge-policy identity: the selector, identity, provider
//! and limes-template types carried by [`super::LoweredMirUnit`], and the
//! translation of the semantically checked provider table into that portable
//! form. Custom callbacks stay source `DefId`s; package linking resolves them
//! to final MIR function IDs.

use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};
use radix_mir::{MirBuiltinEdgePolicy, MirTempId};
use radix_semantic::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};
use radix_types::SemanticMutability;

/// Portable selector for one semantically checked tensor edge-policy
/// provider. Custom callbacks remain source `DefId`s until package linking
/// has assigned final MIR function IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirTensorEdgePolicySelector {
    /// Compiler-owned shape-aware policy.
    Builtin(MirBuiltinEdgePolicy),
    /// Checked, zero-field custom policy and its ordinary callback methods.
    Custom {
        policy_def: DefId,
        remap: DefId,
        transform: Option<DefId>,
    },
}

/// Arena-independent identity for a concrete policy or tensor element type.
/// Only closed, fully resolved forms are admitted; unsupported symbolic forms
/// stay out of the provider table and fail closed at package linking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeTypeIdentity {
    Primitive(Primitive),
    BuiltinPolicy(radix_types::BuiltinTensorEdgePolicy),
    Struct(DefId),
    Enum(DefId),
    Interface(DefId),
    Applied(Box<Self>, Vec<MirTensorEdgeAppliedArg>),
    Array(Box<Self>),
    Option(Box<Self>),
    Ref(SemanticMutability, Box<Self>),
    Tensor(Box<Self>, MirTensorEdgeShapeIdentity),
    Vector(Box<Self>, MirTensorEdgeShapeIdentity),
    Matrix(Box<Self>, MirTensorEdgeShapeIdentity),
    Sparsa(Box<Self>, MirTensorEdgeShapeIdentity),
    SizedNumeric(Primitive, NumericWidth),
    ModularWord(NumericWidth),
    SaturatingWord(NumericWidth),
    PolicyFloat(radix_types::FloatPolicy, NumericWidth),
    SizedInstans(radix_types::InstansPrecision),
    Tuple(Vec<Self>),
    Union(Vec<Self>),
    Intersection(Vec<Self>),
    Record(Vec<(String, Self)>),
}

/// A statically closed shape inside a concrete tensor-valued element or
/// policy type argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeShapeIdentity {
    Literal(u64),
    Tuple(Vec<Self>),
}

/// An applied type argument, with size terms represented by closed values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeAppliedArg {
    Type(MirTensorEdgeTypeIdentity),
    Size(MirTensorEdgeShapeIdentity),
}

/// A checked policy provider available to concrete generic specializations.
/// The callback signatures were checked against the element type during
/// semantic discharge; package MIR rechecks the final method MIDs and tensor
/// rank after substitution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirTensorEdgePolicyProvider {
    /// Concrete selector identity (builtin tag or custom source nominal).
    pub selector: MirTensorEdgePolicySelector,
    /// Exact custom policy type. Builtins are universal and use `None`.
    pub policy_type: Option<MirTensorEdgeTypeIdentity>,
    /// Exact tensor element type accepted by a custom transform. Builtins
    /// are universal and use `None`.
    pub element_type: Option<MirTensorEdgeTypeIdentity>,
    /// Statically known tensor rank accepted by the semantic policy check.
    pub rank: usize,
}

/// One symbolic `limes<P>()` site in a generic MIR template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirTensorLimesTemplate {
    /// Template source identity, rewritten to the package namespace at link.
    pub source: DefId,
    /// Destination temporary used to locate this runtime call in a clone.
    pub destination: MirTempId,
    /// Zero-based index among typus arguments in the monomorphization key.
    pub policy_type_argument: usize,
    /// Statically known tensor rank.
    pub rank: usize,
}

/// Cross-unit facts needed to resolve deferred generic limes sites.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MirTensorEdgePolicyMetadata {
    /// All semantically checked concrete providers reachable in the package.
    pub providers: Vec<MirTensorEdgePolicyProvider>,
    /// Symbolic limes sites retained for generic templates.
    pub generic_limes: Vec<MirTensorLimesTemplate>,
}

pub(super) fn portable_tensor_edge_policy_providers(
    policies: &radix_hir::TensorEdgePolicyTable,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<MirTensorEdgePolicyProvider> {
    let mut providers = Vec::new();
    for provider in &policies.provider_impls {
        let (selector, policy_type, element_type) = match provider.policy {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => (
                MirTensorEdgePolicySelector::Builtin(match policy {
                    radix_types::BuiltinTensorEdgePolicy::Clamp => MirBuiltinEdgePolicy::Clamp,
                    radix_types::BuiltinTensorEdgePolicy::Reflect => MirBuiltinEdgePolicy::Reflect,
                    radix_types::BuiltinTensorEdgePolicy::Wrap => MirBuiltinEdgePolicy::Wrap,
                }),
                None,
                None,
            ),
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform } => {
                let (Some(policy_type), Some(element_type)) = (
                    portable_tensor_edge_type_identity(types, interner, provider.policy_type),
                    portable_tensor_edge_type_identity(types, interner, provider.element_type),
                ) else {
                    continue;
                };
                (
                    MirTensorEdgePolicySelector::Custom { policy_def, remap, transform },
                    Some(policy_type),
                    Some(element_type),
                )
            }
            radix_hir::ResolvedTensorEdgePolicy::Deferred { .. } => continue,
        };
        let portable = MirTensorEdgePolicyProvider { selector, policy_type, element_type, rank: provider.rank };
        if !providers.contains(&portable) {
            providers.push(portable);
        }
    }
    providers
}

pub(super) fn portable_tensor_edge_type_identity(
    types: &TypeTable,
    interner: &Interner,
    ty: TypeId,
) -> Option<MirTensorEdgeTypeIdentity> {
    use radix_types::AppliedArg;

    let identity = match types.get(ty) {
        Type::Primitive(primitive) => MirTensorEdgeTypeIdentity::Primitive(*primitive),
        Type::TensorEdgePolicy(policy) => MirTensorEdgeTypeIdentity::BuiltinPolicy(*policy),
        Type::Struct(definition) => MirTensorEdgeTypeIdentity::Struct(*definition),
        Type::Enum(definition) => MirTensorEdgeTypeIdentity::Enum(*definition),
        Type::Interface(definition) => MirTensorEdgeTypeIdentity::Interface(*definition),
        Type::Alias(_, inner) => return portable_tensor_edge_type_identity(types, interner, *inner),
        Type::Applied(base, args) => MirTensorEdgeTypeIdentity::Applied(
            Box::new(portable_tensor_edge_type_identity(types, interner, *base)?),
            args.iter()
                .map(|argument| match argument {
                    AppliedArg::Type(ty) => Some(MirTensorEdgeAppliedArg::Type(portable_tensor_edge_type_identity(
                        types, interner, *ty,
                    )?)),
                    AppliedArg::Size(shape) => Some(MirTensorEdgeAppliedArg::Size(
                        portable_tensor_edge_shape_identity(types, *shape)?,
                    )),
                })
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Array(element) => {
            MirTensorEdgeTypeIdentity::Array(Box::new(portable_tensor_edge_type_identity(types, interner, *element)?))
        }
        Type::Option(element) => {
            MirTensorEdgeTypeIdentity::Option(Box::new(portable_tensor_edge_type_identity(types, interner, *element)?))
        }
        Type::Ref(mutability, referent) => MirTensorEdgeTypeIdentity::Ref(
            *mutability,
            Box::new(portable_tensor_edge_type_identity(types, interner, *referent)?),
        ),
        Type::Tensor(element, shape) => MirTensorEdgeTypeIdentity::Tensor(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Vector(element, shape) => MirTensorEdgeTypeIdentity::Vector(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Matrix(element, shape) => MirTensorEdgeTypeIdentity::Matrix(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Sparsa(element, shape) => MirTensorEdgeTypeIdentity::Sparsa(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::SizedNumeric(primitive, width) => MirTensorEdgeTypeIdentity::SizedNumeric(*primitive, *width),
        Type::ModularWord(width) => MirTensorEdgeTypeIdentity::ModularWord(*width),
        Type::SaturatingWord(width) => MirTensorEdgeTypeIdentity::SaturatingWord(*width),
        Type::PolicyFloat(policy, width) => MirTensorEdgeTypeIdentity::PolicyFloat(*policy, *width),
        Type::SizedInstans(precision) => MirTensorEdgeTypeIdentity::SizedInstans(*precision),
        Type::Tuple(items) => MirTensorEdgeTypeIdentity::Tuple(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Union(items) => MirTensorEdgeTypeIdentity::Union(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Intersection(items) => MirTensorEdgeTypeIdentity::Intersection(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Record(fields) => portable_tensor_edge_record_identity(types, interner, fields)?,
        // A ranged cell has no portable tensor-edge identity (tensor edges
        // over ranges are need 5 of the ranged-policy series).
        Type::RangedInt { .. }
        | Type::BoundedArray { .. } | Type::RangedArray { .. }
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::BoundedTextus { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedOcteti { .. }
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Set(_)
        | Type::Promissum(_)
        | Type::PromissumFailable(_, _)
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Atomic(_)
        | Type::Intervallum(..)
        // Bits have no tensor-edge provider identity.
        | Type::Bits(_)
        | Type::Func(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => return None,
    };
    Some(identity)
}

fn portable_tensor_edge_record_identity(
    types: &TypeTable,
    interner: &Interner,
    fields: &FxHashMap<Symbol, TypeId>,
) -> Option<MirTensorEdgeTypeIdentity> {
    let mut fields = fields
        .iter()
        .map(|(name, field_ty)| {
            Some((
                interner.resolve(*name).to_owned(),
                portable_tensor_edge_type_identity(types, interner, *field_ty)?,
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    fields.sort_by(|left, right| left.0.cmp(&right.0));
    Some(MirTensorEdgeTypeIdentity::Record(fields))
}

fn portable_tensor_edge_shape_identity(types: &TypeTable, shape: IndexId) -> Option<MirTensorEdgeShapeIdentity> {
    match types.get_index(shape) {
        IndexExpr::Literal(value) => Some(MirTensorEdgeShapeIdentity::Literal(*value)),
        IndexExpr::Tuple(items) => Some(MirTensorEdgeShapeIdentity::Tuple(
            items
                .iter()
                .map(|item| portable_tensor_edge_shape_identity(types, *item))
                .collect::<Option<Vec<_>>>()?,
        )),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}
