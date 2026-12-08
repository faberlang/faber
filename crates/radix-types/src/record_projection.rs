//! Static record leaf selection; no differentiation or tensor execution.
//!
//! All handles and symbols must come from one coherent analyzed type arena and interner.
//! Definition-rooted paths identify source parameters within that analysis, not storage
//! aliases or persistent checkpoint identities. Applied aliases and opaque carriers fail
//! closed because this module cannot discover their fields from a `TypeTable` alone.
//! Index handles must be acyclic, resolved terms in the same generic size-binding
//! environment; this query neither elaborates aliases nor substitutes across binders.
//! Known scalar metadata and integer tensors are recorded but never selected as gradients.
//! Nominal enums can carry tensor payloads, so they are refused along with nominal classes,
//! unknown/inferred types, and containers whose tensor contents this query cannot establish.
//! Aliases and access markers are normalized without changing source keys. Arena IDs must
//! be in bounds, and shape terms must already be coherent and acyclic; arena queries may
//! panic for invalid IDs. Symbolic shapes are retained, not evaluated or proved concrete.
//! The query allocates only compiler metadata/types; it neither supplies gradient values
//! nor proves AD support, ownership, physical aliasing, or device execution.

use crate::{DefId, IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Interner, Symbol};

/// Refusal identity for a record carrying a `Sparsa` leaf (D8).
pub const RECORD_GRADIENT_SPARSE_UNSETTLED: &str = "record_gradient_sparse_unsettled";

/// Outer-to-inner record labels in the accompanying interner.
pub type FieldPath = Vec<Symbol>;

/// Analysis-local source identity, independent of type equality and physical storage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParameterKey {
    pub root: DefId,
    pub path: FieldPath,
}

/// Tensor element and shape handles, without allocating a tensor value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorLeaf {
    pub element: TypeId,
    pub shape: IndexId,
}

/// One scalar metadata or tensor leaf of an analyzed structural record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordLeaf {
    pub key: ParameterKey,
    pub ty: TypeId,
    pub tensor: Option<TensorLeaf>,
}

/// Typed refusal at a record path; all IDs retain their input namespaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectionError {
    /// An omitted shape or inference hole is not an established symbolic extent.
    UnresolvedShape {
        path: FieldPath,
        shape: IndexId,
    },
    ExpectedRecord {
        path: FieldPath,
        ty: TypeId,
    },
    UnsupportedType {
        path: FieldPath,
        ty: TypeId,
    },
    CyclicType {
        path: FieldPath,
        ty: TypeId,
    },
    UnknownPath {
        path: FieldPath,
    },
    NonDifferentiable {
        path: FieldPath,
    },
    Overlap {
        first: FieldPath,
        second: FieldPath,
    },
    InvalidMappedElement {
        path: FieldPath,
        ty: TypeId,
    },
    MissingLeaf {
        path: FieldPath,
    },
    ExtraLeaf {
        path: FieldPath,
    },
    ExpectedTensor {
        path: FieldPath,
        ty: TypeId,
    },
    ElementMismatch {
        path: FieldPath,
        expected: TypeId,
        observed: TypeId,
    },
    ShapeMismatch {
        path: FieldPath,
        expected: IndexId,
        observed: IndexId,
    },
    /// A `Sparsa` leaf cannot carry a record gradient yet; the shape stays unsettled.
    /// Its identity is [`RECORD_GRADIENT_SPARSE_UNSETTLED`].
    SparseGradientUnsettled {
        path: FieldPath,
    },
}

/// Lexically ordered leaves and record nodes from one source parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordLeafSchema {
    root: DefId,
    leaves: Vec<RecordLeaf>,
    records: Vec<FieldPath>,
}

/// Explicitly selected floating tensor leaves, still carrying source identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordProjection {
    root: DefId,
    leaves: Vec<RecordLeaf>,
    schema: RecordLeafSchema,
}

impl RecordLeaf {
    /// Whether this leaf is a floating tensor the projection can select.
    ///
    /// # Errors
    /// Refuses an element whose alias chain cycles.
    pub fn is_floating(&self, types: &TypeTable) -> Result<bool, ProjectionError> {
        match self.tensor {
            Some(tensor) => floating_element(tensor.element, types, &self.key.path),
            None => Ok(false),
        }
    }
}

/// Refuse a `Sparsa` leaf anywhere under a prospective record gradient root.
///
/// # Errors
/// Reports [`ProjectionError::SparseGradientUnsettled`] before the schema's generic
/// [`ProjectionError::UnsupportedType`] can stand in for the unsettled shape, and any
/// cyclic alias or access chain encountered on the way.
pub fn refuse_sparse_leaf(
    ty: TypeId,
    types: &TypeTable,
    interner: &Interner,
) -> Result<(), ProjectionError> {
    scan_sparse(
        ty,
        &mut Vec::new(),
        types,
        interner,
        &mut FxHashSet::default(),
    )
}

fn scan_sparse(
    ty: TypeId,
    path: &mut FieldPath,
    types: &TypeTable,
    interner: &Interner,
    ancestors: &mut FxHashSet<TypeId>,
) -> Result<(), ProjectionError> {
    let payload = normalize(ty, types, path)?;
    if !ancestors.insert(payload) {
        return Err(ProjectionError::CyclicType {
            path: path.clone(),
            ty: payload,
        });
    }
    match types.get(payload) {
        Type::Record(fields) => {
            let mut fields: Vec<_> = fields.iter().collect();
            fields.sort_by_key(|(label, _)| interner.resolve(**label));
            for (label, field) in fields {
                path.push(*label);
                scan_sparse(*field, path, types, interner, ancestors)?;
                path.pop();
            }
        }
        Type::Sparse(_, _) => {
            return Err(ProjectionError::SparseGradientUnsettled { path: path.clone() });
        }
        _ => {}
    }
    ancestors.remove(&payload);
    Ok(())
}

impl RecordLeafSchema {
    /// Extract static leaves from a record root, following aliases/access wrappers.
    ///
    /// # Errors
    /// Refuses non-record roots and carriers whose structure cannot be established.
    pub fn extract(
        root: DefId,
        root_type: TypeId,
        types: &TypeTable,
        interner: &Interner,
    ) -> Result<Self, ProjectionError> {
        let root_type = normalize(root_type, types, &[])?;
        if !matches!(types.get(root_type), Type::Record(_)) {
            return Err(ProjectionError::ExpectedRecord {
                path: Vec::new(),
                ty: root_type,
            });
        }
        let mut schema = Self {
            root,
            leaves: Vec::new(),
            records: Vec::new(),
        };
        schema.visit(
            root_type,
            &mut Vec::new(),
            types,
            interner,
            &mut FxHashSet::default(),
        )?;
        Ok(schema)
    }

    pub fn leaves(&self) -> &[RecordLeaf] {
        &self.leaves
    }

    /// Extract the lexically ordered leaf shape of a record type for byte layout.
    ///
    /// The root is [`DefId::INVALID`]: the schema's keys name layout paths only and
    /// carry no source-parameter identity, so this is a layout fact and never a
    /// projection selection key. Layout consumers such as MIR's struct resolver use
    /// this entry point; it reuses `extract` and `visit`, and no second walker exists.
    ///
    /// # Errors
    /// Refuses non-record roots and carriers whose structure cannot be established.
    pub fn extract_shape(
        root_type: TypeId,
        types: &TypeTable,
        interner: &Interner,
    ) -> Result<Self, ProjectionError> {
        Self::extract(DefId::INVALID, root_type, types, interner)
    }

    /// Select exact leaves or complete record subtrees; an empty path names the root.
    ///
    /// # Errors
    /// Rejects missing, overlapping, or nondifferentiable explicit selections. Overlap is
    /// checked before filtering metadata. An empty selector list selects nothing; metadata
    /// beneath a selected subtree is omitted, and a subtree with no floating leaves fails.
    /// Overlap validation is quadratic in selector count; subtree selectors keep that count
    /// independent of the number of tensor leaves.
    pub fn select(
        &self,
        paths: &[FieldPath],
        types: &TypeTable,
    ) -> Result<RecordProjection, ProjectionError> {
        // Validate authored paths before filtering metadata: overlap must never disappear.
        for (i, first) in paths.iter().enumerate() {
            for second in &paths[i + 1..] {
                if first.starts_with(second) || second.starts_with(first) {
                    return Err(ProjectionError::Overlap {
                        first: first.clone(),
                        second: second.clone(),
                    });
                }
            }
        }
        let mut floating = Vec::new();
        for leaf in &self.leaves {
            if let Some(tensor) = leaf.tensor
                && floating_element(tensor.element, types, &leaf.key.path)?
            {
                floating.push(leaf);
            }
        }
        for path in paths {
            if !self.records.contains(path)
                && !self.leaves.iter().any(|leaf| leaf.key.path == *path)
            {
                return Err(ProjectionError::UnknownPath { path: path.clone() });
            }
            if !floating.iter().any(|leaf| leaf.key.path.starts_with(path)) {
                return Err(ProjectionError::NonDifferentiable { path: path.clone() });
            }
        }
        let leaves = floating
            .into_iter()
            .filter(|leaf| paths.iter().any(|path| leaf.key.path.starts_with(path)))
            .cloned()
            .collect();
        Ok(RecordProjection {
            root: self.root,
            leaves,
            schema: self.clone(),
        })
    }

    /// Build the full record shape of a backward gradient slot.
    ///
    /// Every source path is retained. A selected floating tensor leaf keeps its tensor
    /// type, an unselected floating tensor leaf becomes `nihil`, and every other leaf
    /// (scalar metadata, non-floating tensors) forwards its original type.
    ///
    /// # Errors
    /// Refuses a leaf whose element cannot be classified. The selection must come from
    /// this schema over one coherent table; it is matched by source path.
    pub fn gradient_type(
        &self,
        selection: &RecordProjection,
        types: &mut TypeTable,
    ) -> Result<TypeId, ProjectionError> {
        let mut leaves = Vec::with_capacity(self.leaves.len());
        for leaf in &self.leaves {
            let ty = match leaf.tensor {
                Some(tensor) if leaf.is_floating(types)? => {
                    if selection
                        .leaves()
                        .iter()
                        .any(|selected| selected.key.path == leaf.key.path)
                    {
                        types.tensor_with_shape(tensor.element, tensor.shape)
                    } else {
                        types.primitive(Primitive::None)
                    }
                }
                _ => leaf.ty,
            };
            leaves.push((leaf.key.path.clone(), ty));
        }
        Ok(build_record(types, &leaves, 0))
    }

    fn visit(
        &mut self,
        ty: TypeId,
        path: &mut FieldPath,
        types: &TypeTable,
        interner: &Interner,
        ancestors: &mut FxHashSet<TypeId>,
    ) -> Result<(), ProjectionError> {
        let payload = normalize(ty, types, path)?;
        if !ancestors.insert(payload) {
            return Err(ProjectionError::CyclicType {
                path: path.clone(),
                ty: payload,
            });
        }
        match types.get(payload) {
            Type::Record(fields) => {
                self.records.push(path.clone());
                let mut fields: Vec<_> = fields.iter().collect();
                fields.sort_by_key(|(label, _)| interner.resolve(**label));
                for (label, field) in fields {
                    path.push(*label);
                    self.visit(*field, path, types, interner, ancestors)?;
                    path.pop();
                }
            }
            Type::Tensor(element, shape) => {
                if !shape_is_resolved(*shape, types) {
                    return Err(ProjectionError::UnresolvedShape {
                        path: path.clone(),
                        shape: *shape,
                    });
                }
                let normalized_element = normalize(*element, types, path)?;
                if !scalar_metadata(types.get(normalized_element)) {
                    return Err(ProjectionError::not_yet_type(path.clone(), *element));
                }
                self.leaves.push(RecordLeaf {
                    key: ParameterKey {
                        root: self.root,
                        path: path.clone(),
                    },
                    ty,
                    tensor: Some(TensorLeaf {
                        element: *element,
                        shape: *shape,
                    }),
                });
            }
            scalar if scalar_metadata(scalar) => self.leaves.push(RecordLeaf {
                key: ParameterKey {
                    root: self.root,
                    path: path.clone(),
                },
                ty,
                tensor: None,
            }),
            _ => {
                return Err(ProjectionError::not_yet_type(path.clone(), payload));
            }
        }
        ancestors.remove(&payload);
        Ok(())
    }
}

impl ProjectionError {
    /// A valid record field type the projection has not implemented yet.
    fn not_yet_type(path: FieldPath, ty: TypeId) -> Self {
        Self::UnsupportedType { path, ty }
    }
}

impl RecordProjection {
    pub fn root(&self) -> DefId {
        self.root
    }

    pub fn leaves(&self) -> &[RecordLeaf] {
        &self.leaves
    }

    pub fn schema_leaves(&self) -> &[RecordLeaf] {
        self.schema.leaves()
    }

    pub(crate) fn schema(&self) -> &RecordLeafSchema {
        &self.schema
    }

    /// Build this projection's full structural gradient slot.
    ///
    /// # Errors
    /// Refuses an invalid leaf classification or a projection from another schema.
    pub fn gradient_type(&self, types: &mut TypeTable) -> Result<TypeId, ProjectionError> {
        self.validate_schema()?;
        self.schema.gradient_type(self, types)
    }

    /// Find this projection's full structural gradient type without extending the arena.
    ///
    /// The signature planner must have interned the slot already; `None` means that exact
    /// record type is absent from `types`.
    pub fn find_gradient_type(&self, types: &TypeTable) -> Result<Option<TypeId>, ProjectionError> {
        self.validate_schema()?;
        let mut leaves = Vec::with_capacity(self.schema.leaves.len());
        for leaf in &self.schema.leaves {
            let ty = match leaf.tensor {
                Some(tensor) if leaf.is_floating(types)? => {
                    if self
                        .leaves
                        .iter()
                        .any(|selected| selected.key.path == leaf.key.path)
                    {
                        let Some(ty) =
                            types.find_interned(&Type::Tensor(tensor.element, tensor.shape))
                        else {
                            return Ok(None);
                        };
                        ty
                    } else {
                        types.primitive(Primitive::None)
                    }
                }
                _ => leaf.ty,
            };
            leaves.push((leaf.key.path.clone(), ty));
        }
        Ok(find_record(types, &leaves, 0))
    }

    fn validate_schema(&self) -> Result<(), ProjectionError> {
        if self.schema.root != self.root
            || self.leaves.iter().any(|selected| {
                !self
                    .schema
                    .leaves
                    .iter()
                    .any(|leaf| leaf.key == selected.key)
            })
        {
            return Err(ProjectionError::ExtraLeaf {
                path: self
                    .leaves
                    .first()
                    .map_or_else(Vec::new, |leaf| leaf.key.path.clone()),
            });
        }
        Ok(())
    }

    /// Build a structural record retaining selected elements and symbolic shape handles.
    ///
    /// # Errors
    /// Refuses invalid tensor or element contracts.
    pub fn project(&self, types: &mut TypeTable) -> Result<TypeId, ProjectionError> {
        self.build(types, None)
    }

    /// Map each selected element type while preserving names and shape identities.
    ///
    /// # Errors
    /// Refuses a mapped element that is not a plain binary floating type. The caller chooses
    /// each dtype explicitly; this API does not infer an optimizer's precision policy.
    /// Interned nodes may remain in the append-only table if a later mapping is refused.
    pub fn map_elements(
        &self,
        types: &mut TypeTable,
        mut element_for: impl FnMut(&RecordLeaf) -> TypeId,
    ) -> Result<TypeId, ProjectionError> {
        self.build(types, Some(&mut element_for))
    }

    /// Check exact projected paths, shape terms and explicitly chosen element types.
    ///
    /// # Errors
    /// Reports missing/extra leaves and mismatched tensor, shape or element contracts.
    /// Extra metadata and empty record fields are refused too. Extra empty record paths use
    /// `ExtraLeaf` because the path is absent from the projected structure.
    pub fn validate_counterpart(
        &self,
        counterpart: TypeId,
        types: &TypeTable,
        interner: &Interner,
        mut element_for: impl FnMut(&RecordLeaf) -> TypeId,
    ) -> Result<(), ProjectionError> {
        let observed = RecordLeafSchema::extract(self.root, counterpart, types, interner)?;
        let by_path: FxHashMap<_, _> = observed
            .leaves
            .iter()
            .map(|leaf| (&leaf.key.path, leaf))
            .collect();
        for leaf in &self.leaves {
            let path = &leaf.key.path;
            let Some(other) = by_path.get(path) else {
                return Err(ProjectionError::MissingLeaf { path: path.clone() });
            };
            let Some(tensor) = other.tensor else {
                return Err(ProjectionError::ExpectedTensor {
                    path: path.clone(),
                    ty: other.ty,
                });
            };
            let expected = element_for(leaf);
            if !floating_element(expected, types, path)? {
                return Err(ProjectionError::InvalidMappedElement {
                    path: path.clone(),
                    ty: expected,
                });
            }
            if !types.equals(expected, tensor.element) {
                return Err(ProjectionError::ElementMismatch {
                    path: path.clone(),
                    expected,
                    observed: tensor.element,
                });
            }
            if let Some(source) = leaf.tensor
                && !types.index_equals(source.shape, tensor.shape)
            {
                return Err(ProjectionError::ShapeMismatch {
                    path: path.clone(),
                    expected: source.shape,
                    observed: tensor.shape,
                });
            }
        }
        let expected: FxHashSet<_> = self.leaves.iter().map(|leaf| &leaf.key.path).collect();
        for leaf in &observed.leaves {
            if !expected.contains(&leaf.key.path) {
                return Err(ProjectionError::ExtraLeaf {
                    path: leaf.key.path.clone(),
                });
            }
        }
        let expected_records: FxHashSet<&[Symbol]> = self
            .leaves
            .iter()
            .flat_map(|leaf| {
                let path = leaf.key.path.as_slice();
                (1..path.len()).map(move |length| &path[..length])
            })
            .collect();
        // Empty record fields have no leaves, but are still extra structure.
        for path in &observed.records {
            if !path.is_empty() && !expected_records.contains(path.as_slice()) {
                return Err(ProjectionError::ExtraLeaf { path: path.clone() });
            }
        }
        Ok(())
    }

    fn build(
        &self,
        types: &mut TypeTable,
        mut element_for: Option<&mut dyn FnMut(&RecordLeaf) -> TypeId>,
    ) -> Result<TypeId, ProjectionError> {
        let mut leaves = Vec::with_capacity(self.leaves.len());
        for leaf in &self.leaves {
            let Some(tensor) = leaf.tensor else {
                return Err(ProjectionError::ExpectedTensor {
                    path: leaf.key.path.clone(),
                    ty: leaf.ty,
                });
            };
            let element = element_for.as_mut().map_or(tensor.element, |map| map(leaf));
            if !floating_element(element, types, &leaf.key.path)? {
                return Err(ProjectionError::InvalidMappedElement {
                    path: leaf.key.path.clone(),
                    ty: element,
                });
            }
            leaves.push((
                leaf.key.path.clone(),
                types.tensor_with_shape(element, tensor.shape),
            ));
        }
        Ok(build_record(types, &leaves, 0))
    }
}

fn find_record(types: &TypeTable, leaves: &[(FieldPath, TypeId)], depth: usize) -> Option<TypeId> {
    let mut fields = Vec::new();
    let mut start = 0;
    while start < leaves.len() {
        let label = leaves[start].0.get(depth).copied()?;
        let mut end = start + 1;
        while end < leaves.len() && leaves[end].0[depth] == label {
            end += 1;
        }
        let ty = if leaves[start].0.len() == depth + 1 {
            leaves[start].1
        } else {
            find_record(types, &leaves[start..end], depth + 1)?
        };
        fields.push((label, ty));
        start = end;
    }
    types.find_interned(&Type::Record(fields.into_iter().collect()))
}

fn build_record(types: &mut TypeTable, leaves: &[(FieldPath, TypeId)], depth: usize) -> TypeId {
    let mut fields = Vec::new();
    let mut start = 0;
    while start < leaves.len() {
        let label = leaves[start].0[depth];
        let mut end = start + 1;
        while end < leaves.len() && leaves[end].0[depth] == label {
            end += 1;
        }
        let ty = if leaves[start].0.len() == depth + 1 {
            leaves[start].1
        } else {
            build_record(types, &leaves[start..end], depth + 1)
        };
        fields.push((label, ty));
        start = end;
    }
    types.record(fields)
}

fn normalize(
    mut ty: TypeId,
    types: &TypeTable,
    path: &[Symbol],
) -> Result<TypeId, ProjectionError> {
    let mut seen = FxHashSet::default();
    loop {
        if !seen.insert(ty) {
            return Err(ProjectionError::CyclicType {
                path: path.to_vec(),
                ty,
            });
        }
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return Ok(ty),
        }
    }
}

// Shape terms come from the coherent, acyclic index arena. Preserve symbolic and
// runtime-origin terms; equality of two missing shapes is not a shape proof.
fn shape_is_resolved(shape: IndexId, types: &TypeTable) -> bool {
    match types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. } => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            shape_is_resolved(*base, types)
        }
        IndexExpr::Divide { numerator, .. } => shape_is_resolved(*numerator, types),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            shape_is_resolved(*lhs, types) && shape_is_resolved(*rhs, types)
        }
        IndexExpr::Tuple(axes) => axes.iter().all(|axis| shape_is_resolved(*axis, types)),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    }
}

fn floating_element(
    ty: TypeId,
    types: &TypeTable,
    path: &[Symbol],
) -> Result<bool, ProjectionError> {
    Ok(match types.get(normalize(ty, types, path)?) {
        Type::Primitive(Primitive::Float) => true,
        Type::SizedNumeric(Primitive::Float, width) => width.is_float(),
        _ => false,
    })
}

fn scalar_metadata(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(
            Primitive::Ascii
                | Primitive::String
                | Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal
                | Primitive::Bool
                | Primitive::None
                | Primitive::Instant
                | Primitive::Char
        ) | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::SymbolicBits { .. }
            | Type::Complex(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::SizedInstant(_)
            | Type::BoundedAscii { .. }
            | Type::BoundedString { .. }
    )
}
