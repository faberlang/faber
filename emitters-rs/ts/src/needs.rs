//! Structured TypeScript HIR emission needs.
//!
//! Records helper demand from HIR-visible types, not the whole `TypeTable`.
//! Callers may seed extra kinds that are not type-carried. Rendered
//! TypeScript must not be scanned to decide compiler policy.

use handroll::FxHashSet;
use radix_hir::visit::{
    HirVisitor, walk_expr, walk_field, walk_function, walk_item, walk_local, walk_program,
};
use radix_hir::{
    HirExpression, HirExpressionKind, HirField, HirFunction, HirItem, HirItemKind, HirLocal,
    HirModule,
};
use radix_lexer::Interner;
use radix_types::{Primitive, Type, TypeId, TypeTable};

use crate::module::TsCodegen;

/// A TypeScript runtime helper the target may need to emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TsNeedsKind {
    ResultHelper,
    RegexHelper,
    InstantHelper,
    FrameHelper,
    IntervalHelper,
    /// The `lege` line reader (`@faber/runtime/stdin`): a closed input is `null`.
    StdinHelper,
    /// The big-integer-aware `json` codec for JSON payloads and `inf`.
    BigIntJsonCodec,
    /// Shared tier-1 `@ ad` route table (A4/U8): handler modules register
    /// into it and `sermo.open` reads it.
    RouteTableHelper,
}

/// TypeScript target emission needs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TsNeeds {
    helpers: FxHashSet<TsNeedsKind>,
}

impl TsNeeds {
    #[must_use]
    pub fn contains(&self, kind: TsNeedsKind) -> bool {
        self.helpers.contains(&kind)
    }

    pub fn insert(&mut self, kind: TsNeedsKind) {
        self.helpers.insert(kind);
    }
}

/// Collect TypeScript needs from typed HIR (no body-text scan).
///
/// The fact table and interner are read off the backend's emit context
/// (ARCH-U5 construction contract), not threaded per call.
#[must_use]
#[expect(
    clippy::implicit_hasher,
    reason = "FxHashSet is the crate-wide hash-set type"
)]
pub fn collect_ts_needs(
    codegen: &TsCodegen<'_>,
    hir: &HirModule,
    forced: FxHashSet<TsNeedsKind>,
) -> TsNeeds {
    let mut needs = TsNeeds { helpers: forced };

    {
        let mut walker = TsNeedsWalker {
            needs: &mut needs,
            types: codegen.types,
            interner: codegen.interner,
            visited: FxHashSet::default(),
        };
        walk_program(&mut walker, hir);
    }

    needs
}

struct TsNeedsWalker<'a> {
    needs: &'a mut TsNeeds,
    types: &'a TypeTable,
    interner: &'a Interner,
    visited: FxHashSet<TypeId>,
}

impl HirVisitor for TsNeedsWalker<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Enum(enum_item) => {
                for variant in &enum_item.variants {
                    for field in &variant.fields {
                        self.record_type_carrier(field.ty);
                    }
                }
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    for param in &method.params {
                        self.record_type_carrier(param.ty);
                    }
                    if let Some(ret) = method.ret_ty {
                        self.record_type_carrier(ret);
                    }
                    if let Some(err) = method.err_ty {
                        self.record_type_carrier(err);
                    }
                }
            }
            HirItemKind::TypeAlias(alias) => self.record_type_carrier(alias.ty),
            HirItemKind::Constant(constant) => {
                if let Some(ty) = constant.ty {
                    self.record_type_carrier(ty);
                }
            }
            HirItemKind::Function(_)
            | HirItemKind::Struct(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_)
            | HirItemKind::Import(_) => {}
        }
        walk_item(self, item);
    }

    fn visit_function(&mut self, function: &HirFunction) {
        for param in &function.params {
            self.record_type_carrier(param.ty);
        }
        if let Some(cli_args) = &function.cli_args {
            self.record_type_carrier(cli_args.ty);
        }
        if let Some(ret) = function.ret_ty {
            self.record_type_carrier(ret);
        }
        if let Some(err) = function.err_ty {
            self.record_type_carrier(err);
        }
        walk_function(self, function);
    }

    fn visit_field(&mut self, field: &HirField) {
        self.record_type_carrier(field.ty);
        walk_field(self, field);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            self.record_type_carrier(ty);
        }
        if let HirExpressionKind::TypeCheck { ty, .. } = expr.kind {
            self.record_type_carrier(ty);
        }
        // `text.munita()` (escape) calls the runtime package's
        // `regex.escape`; neither its receiver nor its result is a regex type.
        if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
            && args.is_empty()
            && radix_intrinsics::IntrinsicId::from_canonical_key(self.interner.resolve(*method))
                == Some(radix_intrinsics::IntrinsicId::Escape)
            && receiver_is_text(self.types, receiver)
        {
            self.needs.insert(TsNeedsKind::RegexHelper);
        }
        if matches!(expr.kind, HirExpressionKind::ReadLine) {
            self.needs.insert(TsNeedsKind::StdinHelper);
        }
        walk_expr(self, expr);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(ty) = local.ty {
            self.record_type_carrier(ty);
        }
        walk_local(self, local);
    }
}

/// Whether a method receiver spells the `string` carrier a `text` does:
/// the bounded and ascii forms widen to the same runtime value, so a
/// `munita` on them imports the `regex` escape exactly as an unbounded
/// `text` does.
fn receiver_is_text(types: &TypeTable, receiver: &HirExpression) -> bool {
    let Some(mut ty) = receiver.ty else {
        return false;
    };
    loop {
        match types.get(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. } => return true,
            _ => return false,
        }
    }
}

impl TsNeedsWalker<'_> {
    fn record_type_carrier(&mut self, ty: TypeId) {
        if !self.visited.insert(ty) {
            return;
        }

        let child_types = match self.types.get(ty).clone() {
            // JSON can carry wide integers even when this module has no `inf`
            // cells (including documents passed in from another module).
            Type::Primitive(Primitive::Json) => {
                self.needs.insert(TsNeedsKind::BigIntJsonCodec);
                Vec::new()
            }
            // The unbounded integer also needs the exact wire codec.
            Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
                self.needs.insert(TsNeedsKind::BigIntJsonCodec);
                Vec::new()
            }
            // Shaped carriers live in the runtime package. Type and expression
            // spelling records namespace imports; only child helper needs remain.
            Type::Field { element: elem, .. }
            | Type::Tensor(elem, _)
            | Type::Vector(elem, _)
            | Type::Matrix(elem, _)
            | Type::Sparse(elem, _)
            | Type::Atomic(elem)
            | Type::Complex(elem) => vec![elem],
            Type::Range(bound, _) => {
                self.needs.insert(TsNeedsKind::IntervalHelper);
                vec![bound]
            }
            // The regex carrier and its match live in the runtime package's
            // `regex` namespace (one import covers both).
            Type::Primitive(Primitive::Regex | Primitive::Match) => {
                self.needs.insert(TsNeedsKind::RegexHelper);
                Vec::new()
            }
            Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. } => Vec::new(),
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
                self.needs.insert(TsNeedsKind::InstantHelper);
                Vec::new()
            }
            Type::Array(inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Heap { element: inner, .. }
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner) => vec![inner],
            Type::PromiseFailable(success, alternate) | Type::AsyncCursor(success, alternate) => {
                vec![success, alternate]
            }
            Type::Map(key, value) | Type::Ledger(key, value) => {
                vec![key, value]
            }
            Type::Record(fields) => fields.into_values().collect(),
            Type::Func(sig) => {
                let mut children = sig
                    .params
                    .into_iter()
                    .map(|param| param.ty)
                    .collect::<Vec<_>>();
                children.push(sig.ret);
                if let Some(err) = sig.err {
                    children.push(err);
                }
                children
            }
            Type::Applied(base, args) => {
                let mut children = vec![base];
                children.extend(args.into_iter().filter_map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => Some(id),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
                }));
                children
            }
            Type::Union(members) | Type::Intersection(members) => members,
            // Modular-word carriers are native numbers/bigints. Operations
            // record the runtime namespace when they spell a helper call.
            Type::ModularWord(_)
            // No TypeScript carrier or helper: type spelling rejects bits.
            | Type::Bits(_)
            // N7e: a float cell is a bare float; the trapping store check is
            // inline in the emitted TypeScript and needs no helper block.
            | Type::PolicyFloat(_, _)
            // Type-only intrinsic selector; no runtime carrier/helper exists.
            | Type::TensorEdgePolicy(_)
            | Type::Primitive(_)
            | Type::SizedNumeric(_, _)
            | Type::Tuple(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::RangedFloat { .. }
            | Type::Rational
            | Type::Error => Vec::new(),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => vec![element],
            Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Pages { .. }
            | Type::Space(_)
            | Type::Point(_) => Vec::new(),
        };

        for child in child_types {
            self.record_type_carrier(child);
        }
    }
}

#[cfg(test)]
#[path = "needs_test.rs"]
mod tests;
