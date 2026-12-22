//! Reconstruct MIR values as typed HIR initializers for `praefixum` evaluation.
//!
//! The caller supplies an analyzed module, a site span, and a value whose types and symbols
//! correspond to that module. This file owns literal reconstruction, not execution or installation
//! into the initializer slot; those live in `praefixum_run` and `praefixum` respectively.
//! Scalars, escaped text/byte payloads, arrays, tuples, maps, and local non-generic structs have
//! reconstruction paths. Unsupported type/value pairs return `praefixum_result_not_literal`.
//! This is reconstruction, not typechecking: numeric width/range compatibility and an acyclic
//! runtime aggregate graph are caller obligations. Non-nil options reconstruct at their inner
//! type, so the root type need not equal the requested option type.
//!
//! New expression IDs start above the live module's maximum, and every node carries a type and
//! the site span. The type arena and interner can grow, including before a later error; existing
//! HIR is not replaced here. Aliases must be acyclic and ID allocation must have `u32` headroom.
//! Reconstruction performs no I/O and does not establish that every backend accepts the result.

use super::evaluation::invalid;
use crate::driver::AnalyzedModule;
use crate::semantic::SemanticError;
use crate::semantic::embed::{octeti_literal_payload, textus_literal_payload};
use radix_hir::{
    DefId, HirArrayElement, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirObjectField,
    HirObjectKey, HirUnOp,
};
use radix_lexer::Span;
use radix_mir_values::Value;
use radix_mir_values::value::MapKey;
use radix_types::{Primitive, Type, TypeId};

/// Stateful reconstruction context for one initializer and its matching semantic arenas.
///
/// Keep one builder for an entire recursive value so synthesized expression IDs stay distinct.
pub(super) struct LiteralBuilder<'u> {
    /// Owns the type and symbol namespaces used by the input value and output expressions.
    unit: &'u mut AnalyzedModule,
    /// Diagnostic location attached to every generated node and reconstruction error.
    span: Span,
    /// Next unused expression ID, above the maximum live HIR ID seen at construction.
    next_id: u32,
}

impl<'u> LiteralBuilder<'u> {
    /// Reserve an ID sequence above the live HIR without modifying its initializer.
    /// The caller must leave enough `u32` ID space for the complete reconstructed tree. The
    /// maximum scan excludes authored-body/presentation sidecars; these IDs belong to live HIR.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, panics if the live maximum is already `u32::MAX`.
    /// Without those checks the arithmetic wraps; this function is not an exhaustion check.
    pub(super) fn new(unit: &'u mut AnalyzedModule, span: Span) -> Self {
        let next_id = crate::semantic::passes::statics::max_hir_id(&unit.hir) + 1;
        Self { unit, span, next_id }
    }

    /// Use the same site-local rejection for unsupported shapes and missing struct metadata.
    fn not_literal(&self) -> SemanticError {
        invalid(radix_diagnostics::DiagnosticId::ComptimeResultNotLiteral, self.span)
    }

    /// Allocate a typed node; the site span avoids inventing target-code source locations.
    fn node(&mut self, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
        let id = HirId(self.next_id);
        self.next_id += 1;
        HirExpression { id, kind, ty: Some(ty), span: self.span }
    }

    /// Wrap a scalar payload using the same ID/type/span rules as aggregate nodes.
    fn literal(&mut self, literal: HirLiteral, ty: TypeId) -> HirExpression {
        self.node(HirExpressionKind::Literal(literal), ty)
    }

    /// Keep signed magnitudes in the unary form used by semantic literal lowering.
    fn negated(&mut self, inner: HirExpression, ty: TypeId) -> HirExpression {
        self.node(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(inner)), ty)
    }

    /// Follow aliases for shape matching while preserving the authored type on outer nodes.
    /// Alias cycles are an upstream semantic error; this loop does not detect them.
    fn resolve(&self, mut ty: TypeId) -> TypeId {
        while let Type::Alias(_, inner) = self.unit.types.get(ty) {
            ty = *inner;
        }
        ty
    }

    /// Build a literal tree using `ty` from this module's type arena.
    ///
    /// The caller supplies a type-compatible, acyclic value graph. This matches supported
    /// shapes but does not check numeric ranges or insert narrowing conversions. Shared array,
    /// map, and struct cells are read through runtime borrows; reconstruction does not mutate
    /// them. Repeated references are materialized independently, not as shared HIR nodes.
    ///
    /// Non-nil option values are rebuilt at the option's inner type. Struct fields follow
    /// declaration order; absent runtime cells are omitted rather than synthesized, and cells
    /// absent from the declaration are ignored. Float reconstruction accepts finite values and
    /// infinities, and currently normalizes negative zero to positive zero.
    ///
    /// # Errors
    ///
    /// Returns `praefixum_result_not_literal` for an unsupported type/value pair, mismatched
    /// tuple arity or struct identity, or a struct without local non-generic field metadata.
    /// Symbol and type interning performed before failure is not rolled back.
    ///
    /// # Panics
    ///
    /// Invalid arena IDs or runtime borrow conflicts can panic. With overflow checks enabled,
    /// the ID sequence panics on exhaustion; otherwise it wraps and violates uniqueness. Alias
    /// cycles do not terminate, and cyclic/deep runtime aggregates have no recursion-depth guard.
    pub(super) fn build(&mut self, value: &Value, ty: TypeId) -> Result<HirExpression, SemanticError> {
        let resolved = self.resolve(ty);
        match (self.unit.types.get(resolved).clone(), value) {
            (
                Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _),
                Value::Int(v),
            ) => {
                let magnitude = self.literal(HirLiteral::Int(v.unsigned_abs()), ty);
                Ok(if *v < 0 { self.negated(magnitude, ty) } else { magnitude })
            }
            (
                Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _),
                Value::UInt(v),
            ) => Ok(self.literal(HirLiteral::Int(*v), ty)),
            // Preserve arbitrary-precision magnitudes instead of truncating to a machine carrier.
            (Type::SizedNumeric(Primitive::Int, _), Value::BigInt(v)) => {
                let magnitude = self.literal(HirLiteral::BigInt(v.abs().to_string().into()), ty);
                Ok(if v.is_negative() {
                    self.negated(magnitude, ty)
                } else {
                    magnitude
                })
            }
            (
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(..)
                | Type::RangedFloat { .. },
                Value::Float(v),
            ) if !v.is_nan() => {
                let literal = if v.is_infinite() {
                    HirLiteral::Infinity
                } else {
                    HirLiteral::Float(v.abs())
                };
                let magnitude = self.literal(literal, ty);
                Ok(if v.is_sign_negative() && *v != 0.0 {
                    self.negated(magnitude, ty)
                } else {
                    magnitude
                })
            }
            (Type::Primitive(Primitive::Bool), Value::Bool(b)) => Ok(self.literal(HirLiteral::Bool(*b), ty)),
            (Type::Primitive(Primitive::String), Value::Str(text)) => {
                let payload = self.unit.interner.intern(&textus_literal_payload(text));
                Ok(self.literal(HirLiteral::String(payload), ty))
            }
            (Type::Primitive(Primitive::Bytes), Value::Bytes(bytes)) => {
                let payload = self.unit.interner.intern(&octeti_literal_payload(bytes));
                Ok(self.literal(HirLiteral::Bytes(payload), ty))
            }
            (Type::Option(_) | Type::Union(_), Value::Nil) => Ok(self.literal(HirLiteral::Nil, ty)),
            // Runtime option payloads are unwrapped values, not HIR wrapper constructors.
            // Preserve the inner type here rather than attaching an option type to its scalar.
            (Type::Option(inner), value) => self.build(value, inner),
            (Type::Array(element), Value::Array(cells)) => {
                let cells = cells.borrow().clone();
                let elements = cells
                    .iter()
                    .map(|cell| self.build(cell, element).map(HirArrayElement::Expr))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(self.node(HirExpressionKind::Array(elements), ty))
            }
            (Type::Tuple(parts), Value::Tuple(values)) if parts.len() == values.len() => {
                let elements = values
                    .iter()
                    .zip(parts.iter())
                    .map(|(value, part)| self.build(value, *part))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(self.node(HirExpressionKind::Tuple(elements, Some(parts)), ty))
            }
            (Type::Map(key_ty, value_ty), Value::Map(cells)) => {
                let mut entries: Vec<(MapKey, Value)> = cells
                    .borrow()
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect();
                // Prefer payload order to map traversal order where the comparator distinguishes
                // keys. Struct keys have no payload tie-breaker, so their relative order remains
                // the map's iteration order even when reconstruction succeeds.
                entries.sort_by(|(a, _), (b, _)| map_key_order(a, b));
                let text_keys = matches!(self.unit.types.get(self.resolve(key_ty)), Type::Primitive(Primitive::String));
                let mut fields = Vec::with_capacity(entries.len());
                for (key, value) in &entries {
                    let key = match key {
                        MapKey::Str(text) if text_keys => {
                            HirObjectKey::String(self.unit.interner.intern(&textus_literal_payload(text)))
                        }
                        other => HirObjectKey::Computed(self.build(&other.to_value(), key_ty)?),
                    };
                    let value = self.build(value, value_ty)?;
                    fields.push(HirObjectField { key, value: Some(value) });
                }
                Ok(self.construction(fields, ty))
            }
            (Type::Struct(def_id), Value::Struct(value_def, cells)) if def_id == *value_def => {
                let fields = self
                    .struct_fields(def_id)
                    .ok_or_else(|| self.not_literal())?;
                let cells = cells.borrow().clone();
                let mut entries = Vec::with_capacity(fields.len());
                for (name, field_ty) in fields {
                    let Some(cell) = cells.get(&name) else {
                        continue;
                    };
                    let value = self.build(cell, field_ty)?;
                    entries.push(HirObjectField { key: HirObjectKey::Ident(name), value: Some(value) });
                }
                Ok(self.construction(entries, ty))
            }
            _ => Err(self.not_literal()),
        }
    }

    /// Typed construction `T { … }`, represented as the `Verte` form produced by lowering.
    /// The empty unit-tuple source is a placeholder, not another runtime aggregate to convert;
    /// the target type and explicit entries carry the reconstructed object's contents.
    fn construction(&mut self, entries: Vec<HirObjectField>, ty: TypeId) -> HirExpression {
        let unit_ty = self.unit.types.intern(Type::Tuple(Vec::new()));
        let placeholder = self.node(HirExpressionKind::Tuple(Vec::new(), None), unit_ty);
        self.node(
            HirExpressionKind::Ascribe { source: Box::new(placeholder), target: ty, entries: Some(entries) },
            ty,
        )
    }

    /// Instance fields of a local, non-generic struct, in declaration order.
    /// `None` means the nominal is absent locally or generic, not that it has zero fields.
    fn struct_fields(&self, def_id: DefId) -> Option<Vec<(radix_lexer::Symbol, TypeId)>> {
        self.unit
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Struct(strukt) if item.def_id == def_id && strukt.type_params.is_empty() => Some(
                    strukt
                        .fields
                        .iter()
                        .filter(|field| !field.is_static())
                        .map(|field| (field.name, field.ty))
                        .collect(),
                ),
                _ => None,
            })
    }
}

/// Order supported literal keys by class and payload, recursively for tuple keys.
///
/// Signed, unsigned, and arbitrary-precision integer carriers have separate ordering cases.
/// Rational keys compare by exact cross-multiplication (denominators are positive), without
/// narrowing either component. Instant, enum, and struct keys tie within their class; this is
/// not a total order over all runtime keys. Local non-generic struct keys can still reconstruct,
/// retaining iteration order among ties; instant and enum values have no reconstruction arm in
/// `build`.
pub(super) fn map_key_order(a: &MapKey, b: &MapKey) -> std::cmp::Ordering {
    /// Group unrelated key kinds without comparing their runtime identity or display text.
    /// Equal ranks still need a payload comparison below to distinguish individual keys.
    fn rank(key: &MapKey) -> u8 {
        match key {
            MapKey::Int(_) | MapKey::UInt(_) | MapKey::BigInt(_) => 0,
            MapKey::Bool(_) => 1,
            MapKey::Str(_) => 2,
            MapKey::Instant(_, _) => 3,
            MapKey::Unit => 4,
            MapKey::Tuple(_) => 5,
            // These classes have no payload tie-breaker, even for reconstructible struct keys.
            MapKey::Enum(_, _) => 6,
            MapKey::Struct(_, _) => 7,
            MapKey::Rational(_) => 8,
        }
    }
    match (a, b) {
        (MapKey::Int(x), MapKey::Int(y)) => x.cmp(y),
        (MapKey::Int(_), MapKey::UInt(_)) => std::cmp::Ordering::Less,
        (MapKey::UInt(_), MapKey::Int(_)) => std::cmp::Ordering::Greater,
        (MapKey::UInt(x), MapKey::UInt(y)) => x.cmp(y),
        // Compare arbitrary-precision payloads without narrowing to a machine integer.
        (MapKey::BigInt(x), MapKey::BigInt(y)) => x.cmp(y),
        (MapKey::BigInt(x), MapKey::Int(_) | MapKey::UInt(_)) => {
            if x.is_negative() {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        }
        (MapKey::Int(_) | MapKey::UInt(_), MapKey::BigInt(y)) => {
            if y.is_negative() {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            }
        }
        (MapKey::Bool(x), MapKey::Bool(y)) => x.cmp(y),
        // Denominators are positive by construction, so cross-multiplication preserves order.
        (MapKey::Rational(x), MapKey::Rational(y)) => {
            (x.numerator() * y.denominator()).cmp(&(y.numerator() * x.denominator()))
        }
        (MapKey::Str(x), MapKey::Str(y)) => x.cmp(y),
        (MapKey::Tuple(x), MapKey::Tuple(y)) => x
            .iter()
            .zip(y.iter())
            .map(|(p, q)| map_key_order(p, q))
            .find(|order| order.is_ne())
            .unwrap_or_else(|| x.len().cmp(&y.len())),
        _ => rank(a).cmp(&rank(b)),
    }
}
