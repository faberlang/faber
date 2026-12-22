//! Static conversion-cost estimates and integer operation facts over validated MIR.
//!
//! Owns the relative logarithmic cost vocabulary, revisable family-to-tag table, conversion
//! classifier, site collection, and per-function summaries. The classifier reads conversion flavor
//! and semantic types; the walker additionally reads the program and matching type table through
//! [`ValidatedMir`]. It traces constant-fed bindings, amplifies classes for concrete type extents,
//! and marks loop blocks. The accompanying type/index arenas supply those extents; no layout or
//! target calibration table is consulted. Reporting, source-file resolution, and rendering belong
//! to `faber cost`.
//!
//! These are static estimates, not timings or a whole-program cost model. Calibration against
//! measured target runtimes is not verified here. Local function calls and most intrinsics have no
//! site here. Definition calls, provider calls, and unmatched conversions are explicitly uncosted
//! rather than treated as free. Foldable tags describe this walker's limited, function-wide operand
//! trace, not a sound constant-propagation proof or proof that an optimizer removed a conversion.
//! Hotness is a CFG property, not measured frequency. Entry for loop discovery is the validated MIR
//! entry block `bb0`; unreachable blocks are still scanned for cost sites but do not seed loop DFS.
//!
//! Per-site processing keeps the type/flavor family even when constant tracing overrides its tag.
//! Otherwise the basis tag is amplified by the first available source/target static element count.
//! Hotness is independent of both decisions. Rollups retain counts and a maximum class, not a sum
//! of relative units, an estimate of trip counts, or costs propagated through the call graph.
//!
//! Inputs must retain coherent function, type, index, and symbol identities. Bare conversion APIs
//! assume valid type IDs and terminating alias chains; the walker uses validated input instead of
//! returning diagnostics. All analysis is read-only, with owned result vectors and no I/O or
//! program execution. [`cost_sites`] preserves traversal order; [`cost_rollups`] groups its
//! caller's chosen sites without adding omitted functions. Core MIR validation lives in
//! `crate::validate`.

use crate::figura::i64s_from_literal_index;
use crate::read_analysis::{
    operand_local, statement_destination, statement_destination_place, temp_forward_local,
};
use crate::visit::terminator_successors;
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBinOp, MirBlockId, MirCallee,
    MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirIntrinsic, MirLocalId,
    MirOperand, MirPlace, MirPlaceBase, MirRuntimeCall, MirStatement, MirStatementKind, MirTempId,
    MirTerminatorKind, MirType, MirUnOp, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{Primitive, Type, TypeTable};
use std::collections::BTreeMap;

/// A relative cost expressed as a base-ten exponent, not elapsed time or bytes.
///
/// `C0` through `C3` denote 1, 10, 100, and 1000 relative cost units. Any `u8` exponent is
/// representable through [`Self::from_log10`]; amplification adds an exponent and saturates at
/// `u8::MAX`. Ordering compares exponents, including classes beyond the initial table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CostClass(u8);

impl CostClass {
    /// Baseline class: one relative cost unit (exponent zero).
    pub const C0: Self = Self(0);
    /// Ten relative cost units (exponent one).
    pub const C1: Self = Self(1);
    /// One hundred relative cost units (exponent two).
    pub const C2: Self = Self(2);
    /// One thousand relative cost units (exponent three).
    pub const C3: Self = Self(3);

    /// Construct any representable exponent (`0` means `C0`); no cost-basis lookup is performed.
    #[must_use]
    pub const fn from_log10(log10: u8) -> Self {
        Self(log10)
    }

    /// Log10 exponent of this class.
    #[must_use]
    pub const fn log10(self) -> u8 {
        self.0
    }

    /// Relative units (`10^log10`). Saturates at `u64::MAX`.
    ///
    /// Distinct large classes can therefore have the same unit value. Use class ordering, not
    /// ordering of this projection, when selecting a dominant class.
    #[must_use]
    pub fn units(self) -> u64 {
        10u64.saturating_pow(u32::from(self.0))
    }

    /// Add `round(log10(element_count))` to the exponent, saturating at `u8::MAX`.
    ///
    /// Counts zero and one leave the class unchanged; zero elements do not make a site free.
    /// Rounding uses an integer comparison against the half-decade threshold, so no floating-point
    /// computation or platform rounding is involved. For example, counts three and four add zero
    /// and one respectively, while a count of one thousand adds three.
    #[must_use]
    pub fn amplify(self, element_count: u64) -> Self {
        Self(self.0.saturating_add(round_log10(element_count)))
    }
}

/// Site tag: foldable, uncosted, or a C-class. Every site gets exactly one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CostTag {
    /// Constant-fed conversion according to the operand trace; counted outside numeric classes.
    /// The trace neither evaluates the conversion nor proves that it succeeds or is removed by
    /// an optimizer. See [`cost_sites`] for tracing limitations.
    F,
    /// Definition/provider call or conversion without intrinsic cost data; unknown is not free.
    U,
    /// A relative cost class, including any size amplification already applied by the walker.
    Class(CostClass),
}

impl CostTag {
    /// Amplify only a class tag using [`CostClass::amplify`]; `F` and `U` remain unchanged.
    ///
    /// Counts zero and one do not change any tag. No constant-trace or cost-basis lookup occurs.
    #[must_use]
    pub fn amplify(self, element_count: u64) -> Self {
        match self {
            Self::Class(class) => Self::Class(class.amplify(element_count)),
            Self::F | Self::U => self,
        }
    }
}

/// Conversion family keyed by the cost-basis table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CostFamily {
    /// Cast/proven conversion flavors, or a runtime conversion between numeric scalar types.
    Cast,
    /// Byte-sequence to integer conversion; type classification does not check window width.
    BytesWindowUnpack,
    /// Text-to-integer parsing, including bounded text and sized integer types.
    StringToInt,
    /// Integer-to-text formatting; floating-point sources do not match this row.
    IntToString,
    /// Dynamic `value` to a struct; checked before the broader JSON/record family.
    ClassRecordExtraction,
    /// Array/list to tensor or tensor to array/list, independent of element type and shape.
    ListTensor,
    /// Byte-sequence to vector or vector to byte-sequence conversion.
    RegisterWindow,
    /// Conversion between two vector types.
    RegisterBridge,
    /// Array/list to vector or vector to array/list conversion.
    RegisterList,
    /// Text-to-regular-expression conversion.
    StringToRegex,
    /// Dynamic `value` to JSON, or JSON to a struct.
    ValueJson,
    /// Operand-trace override used by the walker, never returned by the type-pair classifier.
    ConstantOperand,
    /// Unmatched conversion or definition/provider call without intrinsic cost information.
    UnknownExtern,
}

impl CostFamily {
    /// All families in cost-basis table order; includes walker-only and uncosted families.
    pub const ALL: [Self; 13] = [
        Self::Cast,
        Self::BytesWindowUnpack,
        Self::StringToInt,
        Self::IntToString,
        Self::ClassRecordExtraction,
        Self::ListTensor,
        Self::RegisterWindow,
        Self::RegisterBridge,
        Self::RegisterList,
        Self::StringToRegex,
        Self::ValueJson,
        Self::ConstantOperand,
        Self::UnknownExtern,
    ];
}

/// One revisable cost-basis entry. Pass logic looks up this table; it does not hard-code class
/// numbers beside family predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CostBasisRow {
    /// Conversion or call category for lookup; each current family has one row.
    pub family: CostFamily,
    /// Intrinsic tag before operand tracing, size amplification, or hotness annotation.
    pub tag: CostTag,
}

/// Initial relative estimates, centralized so a family can be reweighted without changing matching.
///
/// These entries are not target-specific measurements. Each current family occurs once;
/// [`basis_tag`] uses the first matching row and returns [`CostTag::U`] if a family has no row.
pub const COST_BASIS: &[CostBasisRow] = &[
    // Model casts as baseline register work, without allocation or scanning in the estimate.
    CostBasisRow {
        family: CostFamily::Cast,
        tag: CostTag::Class(CostClass::C0),
    },
    // Model byte-window unpacking as fixed register work; the classifier does not inspect width.
    CostBasisRow {
        family: CostFamily::BytesWindowUnpack,
        tag: CostTag::Class(CostClass::C0),
    },
    // Text parsing receives one decade above register work; input text length is not measured.
    CostBasisRow {
        family: CostFamily::StringToInt,
        tag: CostTag::Class(CostClass::C1),
    },
    // Give integer formatting the same baseline as integer parsing.
    CostBasisRow {
        family: CostFamily::IntToString,
        tag: CostTag::Class(CostClass::C1),
    },
    // Model record extraction as a shallow per-field copy, without counting individual fields.
    CostBasisRow {
        family: CostFamily::ClassRecordExtraction,
        tag: CostTag::Class(CostClass::C1),
    },
    // Account for allocation and elementwise copying; the walker adds rounded log10 of a known
    // size.
    CostBasisRow {
        family: CostFamily::ListTensor,
        tag: CostTag::Class(CostClass::C2),
    },
    // Model byte/vector windows as register work rather than allocated collection copies.
    CostBasisRow {
        family: CostFamily::RegisterWindow,
        tag: CostTag::Class(CostClass::C0),
    },
    // Model vector element bridging as register work; vector width is not amplified by the walker.
    CostBasisRow {
        family: CostFamily::RegisterBridge,
        tag: CostTag::Class(CostClass::C0),
    },
    // List/vector bridging carries the same allocation/copy baseline as list/tensor conversion.
    CostBasisRow {
        family: CostFamily::RegisterList,
        tag: CostTag::Class(CostClass::C2),
    },
    // Regular-expression compilation gets an allocation-heavy baseline, not a pattern-length model.
    CostBasisRow {
        family: CostFamily::StringToRegex,
        tag: CostTag::Class(CostClass::C2),
    },
    // Model JSON conversion as a full-tree walk and transformation, without measuring tree size.
    CostBasisRow {
        family: CostFamily::ValueJson,
        tag: CostTag::Class(CostClass::C3),
    },
    // Keep constant-fed sites visible in their own bucket rather than silently dropping them.
    CostBasisRow {
        family: CostFamily::ConstantOperand,
        tag: CostTag::F,
    },
    // Missing intrinsic data must remain unknown, never silently become zero cost.
    CostBasisRow {
        family: CostFamily::UnknownExtern,
        tag: CostTag::U,
    },
];

/// Look up the tag for a family. Missing rows fail closed to `U`.
#[must_use]
pub fn basis_tag(family: CostFamily) -> CostTag {
    COST_BASIS
        .iter()
        .find(|row| row.family == family)
        .map_or(CostTag::U, |row| row.tag)
}

/// Return the intrinsic estimate for a conversion's flavor and alias-resolved semantic types.
///
/// Does not validate conversion legality, inspect operands, or apply size amplification. Constant
/// tracing belongs to [`cost_sites`]; direct callers can apply [`amplify_class`] separately.
/// Unmatched type pairs return [`CostTag::U`]. Layout IDs and conversion parameters are ignored.
///
/// # Panics
///
/// Panics if a consulted semantic type ID or alias target is outside `types`. The caller must also
/// supply acyclic alias chains; alias resolution has no cycle detection.
#[must_use]
pub fn classify_conversion(conversion: &MirConversion, types: &TypeTable) -> CostTag {
    basis_tag(conversion_family(conversion, types))
}

/// Classify a conversion by flavor first, then by its alias-resolved source and target types.
///
/// `Cast` and `Proven` flavors match [`CostFamily::Cast`] without consulting types. Other flavors
/// use ordered type predicates, ignoring layout, conversion parameters, and recovery facts. In
/// particular, `value` to struct takes precedence over JSON-related cases, and numeric pairs are
/// the last fallback before unknown. No match yields [`CostFamily::UnknownExtern`], not a legality
/// error. Never returns [`CostFamily::ConstantOperand`]; operand tracing is separate from type
/// classification.
///
/// # Panics
///
/// Panics if a consulted semantic type ID or alias target is outside `types`. Alias chains must
/// terminate; this function does not detect cycles.
#[must_use]
pub fn conversion_family(conversion: &MirConversion, types: &TypeTable) -> CostFamily {
    if matches!(
        conversion.flavor,
        MirConversionFlavor::Cast | MirConversionFlavor::Proven
    ) {
        return CostFamily::Cast;
    }
    let source = type_kind(types, conversion.source_ty);
    let target = type_kind(types, conversion.target_ty);
    if is_bytes(source) && is_number(target) {
        return CostFamily::BytesWindowUnpack;
    }
    if is_text(source) && is_number(target) {
        return CostFamily::StringToInt;
    }
    if is_number(source) && is_text(target) {
        return CostFamily::IntToString;
    }
    if is_value(source) && is_struct(target) {
        return CostFamily::ClassRecordExtraction;
    }
    if is_list_tensor_pair(source, target) {
        return CostFamily::ListTensor;
    }
    if (is_bytes(source) && is_vector(target)) || (is_vector(source) && is_bytes(target)) {
        return CostFamily::RegisterWindow;
    }
    if is_vector(source) && is_vector(target) {
        return CostFamily::RegisterBridge;
    }
    if (is_vector(source) && is_list(target)) || (is_list(source) && is_vector(target)) {
        return CostFamily::RegisterList;
    }
    if is_text(source) && is_regex(target) {
        return CostFamily::StringToRegex;
    }
    if is_value_json_pair(source, target) {
        return CostFamily::ValueJson;
    }
    if is_numeric_scalar(source) && is_numeric_scalar(target) {
        return CostFamily::Cast;
    }
    CostFamily::UnknownExtern
}

/// `F` tag from the [`CostFamily::ConstantOperand`] basis row. Walker applies this when its operand
/// trace identifies a constant-fed binding, not only a direct literal.
#[must_use]
pub fn foldable_tag() -> CostTag {
    basis_tag(CostFamily::ConstantOperand)
}

/// `U` tag from the [`CostFamily::UnknownExtern`] basis row. Walker applies this for
/// definition/provider calls without intrinsic cost data.
#[must_use]
pub fn uncosted_tag() -> CostTag {
    basis_tag(CostFamily::UnknownExtern)
}

/// Add a rounded base-ten size exponent to `intrinsic`, with saturating class arithmetic.
///
/// Counts zero and one do not amplify. See [`CostClass::amplify`] for the rounding contract.
#[must_use]
pub fn amplify_class(intrinsic: CostClass, element_count: u64) -> CostClass {
    intrinsic.amplify(element_count)
}

/// Resolve semantic aliases only; IDs must belong to this table and alias chains must terminate.
fn type_kind(types: &TypeTable, ty: MirType) -> &Type {
    let mut id = ty.semantic_id();
    loop {
        match types.get(id) {
            Type::Alias(_, inner) => id = *inner,
            resolved => return resolved,
        }
    }
}

// These predicates consume already alias-resolved types. They deliberately classify broad families,
// not conversion legality: widths, element types, bounds, and conversion parameters are not
// checked.
fn is_text(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::String) | Type::BoundedString { .. }
    )
}

fn is_number(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _)
    )
}

fn is_bytes(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. }
    )
}

fn is_regex(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(Primitive::Regex))
}

fn is_value(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(Primitive::Value))
}

fn is_json(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(Primitive::Json))
}

fn is_struct(ty: &Type) -> bool {
    matches!(ty, Type::Struct(_))
}

fn is_list(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
    )
}

fn is_tensor(ty: &Type) -> bool {
    matches!(ty, Type::Tensor(_, _))
}

fn is_vector(ty: &Type) -> bool {
    matches!(ty, Type::Vector(_, _))
}

fn is_numeric_scalar(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    )
}

fn is_list_tensor_pair(source: &Type, target: &Type) -> bool {
    (is_list(source) && is_tensor(target)) || (is_tensor(source) && is_list(target))
}

fn is_value_json_pair(source: &Type, target: &Type) -> bool {
    (is_value(source) && is_json(target)) || (is_json(source) && is_struct(target))
}

/// `round(log10(n))` as a class bump. Counts `0` and `1` add nothing.
fn round_log10(element_count: u64) -> u8 {
    if element_count <= 1 {
        return 0;
    }
    let floor = u8::try_from(element_count.ilog10()).unwrap_or(u8::MAX);
    let pow = u128::from(10u64.saturating_pow(u32::from(floor)));
    let n = u128::from(element_count);
    // Squaring compares n with 10^floor * sqrt(10) exactly, avoiding floating-point log rounding.
    let rounds_up = n.saturating_mul(n) >= pow.saturating_mul(pow).saturating_mul(10);
    floor.saturating_add(u8::from(rounds_up))
}

/// Width of an integer's semantic type, as recorded in MIR.
///
/// A fixed width can be a rounded type chosen by inference. It does not establish
/// the minimum number of bits required by a particular operation or value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegerWidth {
    /// Width of the semantic integer type in bits.
    Fixed(u16),
    /// The semantic type is `inf`.
    Unbounded,
    /// The operand has no directly recoverable integer type in this walk.
    Unknown,
}

/// Precision known from the operation's semantic types, independent of a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegerPrecision {
    /// All operand and result widths are statically fixed.
    Static,
    /// At least one operand or the result has unbounded type.
    Unbounded,
    /// At least one width is unknown and none is known to be unbounded.
    Unknown,
}

/// Integer operation as represented in MIR, including any word-division policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegerOperation {
    /// One-input operation.
    Unary(MirUnOp),
    /// Two-input operation.
    Binary(MirBinOp),
}

/// Type facts for one integer arithmetic operation. No backend costs are inferred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerOperationSite {
    /// Containing function in the validated program.
    pub function: MirFunctionId,
    /// Containing block.
    pub block: MirBlockId,
    /// Source byte range of the computation, without a file identity.
    pub span: Span,
    /// Operation applied to the operands.
    pub operation: IntegerOperation,
    /// Operand widths in evaluation order. Unary operations have no second operand.
    pub operands: [Option<IntegerWidth>; 2],
    /// Semantic result type width, before any subsequent store conversion.
    pub result: IntegerWidth,
    /// Precision derived from the widths, without predicting allocation or runtime.
    pub precision: IntegerPrecision,
    /// Whether the block belongs to the same loop-member set used by conversion sites.
    pub hot: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum IntegerSlot {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl From<&MirPlaceBase> for IntegerSlot {
    fn from(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(id) => Self::Local(*id),
            MirPlaceBase::Temp(id) => Self::Temp(*id),
        }
    }
}

/// Collect scalar integer arithmetic and bitwise operations in stored traversal order.
///
/// Operand types are read from direct local, temporary and same-block value
/// references. Projected places and untyped literals are reported as unknown.
/// Only operations with an integer result type are included. Comparisons,
/// conversions and store checks remain separate from this view.
#[must_use]
pub fn integer_operation_sites(validated: &ValidatedMir<'_>) -> Vec<IntegerOperationSite> {
    let types = validated.validation().types.as_table();
    let mut sites = Vec::new();
    for function in &validated.program().functions {
        let mut slots = FxHashMap::default();
        for local in &function.locals {
            slots.insert(IntegerSlot::Local(local.id), local.ty);
        }
        for param in &function.params {
            slots.insert(IntegerSlot::Local(param.local), param.ty);
        }
        for temp in &function.temps {
            slots.insert(IntegerSlot::Temp(temp.id), temp.ty);
        }
        let hot_blocks = loop_member_blocks(function);
        for block in &function.blocks {
            let mut values = FxHashMap::default();
            for statement in &block.statements {
                let MirStatementKind::Assign { value, .. } = &statement.kind else {
                    continue;
                };
                if let Some(site) = integer_site(
                    function.id,
                    block.id,
                    value,
                    hot_blocks.contains(&block.id),
                    &slots,
                    &values,
                    types,
                ) {
                    sites.push(site);
                }
                values.insert(value.id, value.ty);
            }
        }
    }
    sites
}

fn integer_site(
    function: MirFunctionId,
    block: MirBlockId,
    value: &MirValue,
    hot: bool,
    slots: &FxHashMap<IntegerSlot, MirType>,
    values: &FxHashMap<MirValueId, MirType>,
    types: &TypeTable,
) -> Option<IntegerOperationSite> {
    let result = integer_width(value.ty, types)?;
    let operand_width = |operand: &MirOperand| {
        let ty = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => {
                slots.get(&IntegerSlot::from(&place.base))
            }
            MirOperand::Temp(id) => slots.get(&IntegerSlot::Temp(*id)),
            MirOperand::Value(id) => values.get(id),
            _ => None,
        };
        ty.and_then(|ty| integer_width(*ty, types))
            .unwrap_or(IntegerWidth::Unknown)
    };
    let (operation, operands) = match &value.kind {
        MirValueKind::Unary {
            op: op @ (MirUnOp::Neg | MirUnOp::BitNot),
            operand,
        } => (
            IntegerOperation::Unary(*op),
            [Some(operand_width(operand)), None],
        ),
        MirValueKind::Binary {
            op:
                op @ (MirBinOp::Add
                | MirBinOp::Sub
                | MirBinOp::Mul
                | MirBinOp::Div
                | MirBinOp::Mod
                | MirBinOp::DivWord(_)
                | MirBinOp::ModWord(_)
                | MirBinOp::BitAnd
                | MirBinOp::BitOr
                | MirBinOp::BitXor
                | MirBinOp::Shl
                | MirBinOp::Shr),
            lhs,
            rhs,
        } => (
            IntegerOperation::Binary(*op),
            [Some(operand_width(lhs)), Some(operand_width(rhs))],
        ),
        _ => return None,
    };
    let widths = || operands.iter().flatten().copied().chain([result]);
    let precision = if widths().any(|width| width == IntegerWidth::Unbounded) {
        IntegerPrecision::Unbounded
    } else if widths().any(|width| width == IntegerWidth::Unknown) {
        IntegerPrecision::Unknown
    } else {
        IntegerPrecision::Static
    };
    Some(IntegerOperationSite {
        function,
        block,
        span: value.span,
        operation,
        operands,
        result,
        precision,
        hot,
    })
}

fn integer_width(ty: MirType, types: &TypeTable) -> Option<IntegerWidth> {
    let width = match type_kind(types, ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            return Some(IntegerWidth::Fixed(64));
        }
        Type::Primitive(Primitive::Unsigned) => return Some(IntegerWidth::Fixed(64)),
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => *width,
        _ => return None,
    };
    if width.is_unbounded() {
        Some(IntegerWidth::Unbounded)
    } else {
        width.int_bit_width().map(IntegerWidth::Fixed)
    }
}

/// Origin of a cost site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CostSiteKind {
    /// `MirIntrinsic::Convert` runtime call.
    Convert,
    /// `Call`/`TryCall` to a `Definition` callee, or a `Provider` runtime call. These are uncosted
    /// even when a local body shares the definition identity.
    ExternCall,
}

/// One conversion or uncosted call site copied from a [`ValidatedMir`] program.
///
/// IDs remain scoped to that program and its companion arenas. `span` is only a byte range, not a
/// file identity: consumers need a separate source map/context to render a path. `source` and
/// `name` are optional function metadata, not substitutes for that mapping. Full multi-file path
/// resolution is not established by this record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CostSite {
    /// Containing function ID in the analyzed MIR program.
    pub function: MirFunctionId,
    /// Source definition of the containing function; `None` for a source-less function.
    pub source: Option<DefId>,
    /// Containing function name in the matching interner; `None` when unnamed.
    pub name: Option<Symbol>,
    /// Containing block ID, local to `function`.
    pub block: MirBlockId,
    /// Statement or terminator byte range; carries no source-file identity.
    pub span: Span,
    /// Whether this records a conversion or an uncosted definition/provider call.
    pub kind: CostSiteKind,
    /// Type/flavor family before any constant-fed override; extern sites use `UnknownExtern`.
    pub family: CostFamily,
    /// Final classification after constant tracing and available size amplification.
    pub tag: CostTag,
    /// Whether the block is in the loop-member set found from DFS back edges reachable from `bb0`.
    pub hot: bool,
    /// Concrete tensor extent product or bounded-array capacity, source preferred over target.
    /// Literal, affine, and exact-division dimensions can qualify through shared index evaluation.
    /// `None` means no supported static count (also used for extern calls); zero is retained, and
    /// a rank-zero extent has product one. Products saturate at `u64::MAX`; this is a type bound,
    /// not necessarily live list length. It is retained even for an `F` or `U` tag.
    pub element_count: Option<u64>,
}

/// Per-function maximum cost class and histogram over the supplied sites, not an execution total.
///
/// Foldable and uncosted sites are separate counters and do not contribute a class. Hotness is
/// counted independently, so a hot site is also included in exactly one tag bucket. Rendering and
/// any filtering before aggregation belong to the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CostFunctionRollup {
    /// Function whose supplied sites were summarized.
    pub function: MirFunctionId,
    /// Largest class seen, not the most frequent; `None` when all sites are `F` or `U`.
    pub dominant: Option<CostClass>,
    /// Nonempty class buckets and site counts in ascending exponent order; empty with no classes.
    pub class_histogram: Vec<(CostClass, usize)>,
    /// Number of supplied sites tagged `F`.
    pub foldable: usize,
    /// Number of supplied sites tagged `U`; unknown cost is not folded into a numeric estimate.
    pub uncosted: usize,
    /// Number of supplied loop-member sites, regardless of tag.
    pub hot: usize,
}

/// Enumerate conversion statements and uncosted definition/provider calls in validated MIR.
///
/// Results follow function order, then block order, then statement order, with a block's `TryCall`
/// site last. All stored blocks are scanned, not only reachable ones. Local `Function`, closure,
/// and value callees and other intrinsics produce no site. Empty input or no matching operations
/// yields an empty vector; functions without sites get no placeholder.
///
/// For each conversion, preserve the type/flavor family, then choose `F` when the first argument
/// traces as constant-fed, otherwise amplify the intrinsic tag using a supported static count.
/// Hotness is independent of tag and uses DFS back edges from `bb0` plus predecessor walks, not
/// trip counts or profiling. This heuristic is not a dominator-based loop proof. No MIR or
/// validation metadata is modified.
///
/// Constant tracing scans stored statements without a control-flow dataflow solution. It does not
/// process writes in `TryCall` terminators or track mutations through call arguments. Local-place
/// projections use base-local membership without checking their index operands; temp places must
/// be unprojected. Assignment value IDs are accumulated function-wide and never revoked, although
/// MIR validates value uses within each block. Thus `F` is informational, not permission to fold,
/// remove, or reorder a conversion. Reachability and traversal order can affect the trace.
#[must_use]
pub fn cost_sites(validated: &ValidatedMir<'_>) -> Vec<CostSite> {
    let types = validated.validation().types.as_table();
    let mut sites = Vec::new();
    for function in &validated.program().functions {
        let hot_blocks = loop_member_blocks(function);
        let foldable = foldable_bindings(function);
        for block in &function.blocks {
            let hot = hot_blocks.contains(&block.id);
            let loc = SiteLoc {
                function,
                block: block.id,
                hot,
            };
            for statement in &block.statements {
                if let Some(site) = site_from_statement(loc, statement, &foldable, types) {
                    sites.push(site);
                }
            }
            if let Some(site) =
                site_from_terminator(loc, &block.terminator.kind, block.terminator.span)
            {
                sites.push(site);
            }
        }
    }
    sites
}

/// Group supplied sites by function, preserving first occurrence order of functions.
///
/// Classes are maximized, not summed; histogram buckets are ascending. Empty input returns an empty
/// vector, and functions absent from `sites` receive no row. Duplicate sites count twice. Callers
/// may filter first, but must not mix function-ID namespaces from independent programs.
#[must_use]
pub fn cost_rollups(sites: &[CostSite]) -> Vec<CostFunctionRollup> {
    let mut order = Vec::new();
    let mut grouped: BTreeMap<u32, Vec<&CostSite>> = BTreeMap::new();
    for site in sites {
        grouped
            .entry(site.function.0)
            .or_insert_with(|| {
                order.push(site.function);
                Vec::new()
            })
            .push(site);
    }
    order
        .into_iter()
        .map(|function| {
            rollup_function(
                function,
                grouped.get(&function.0).map_or(&[], Vec::as_slice),
            )
        })
        .collect()
}

/// Keep class buckets separate from `F`/`U`; unknown or foldable costs cannot dominate a class.
fn rollup_function(function: MirFunctionId, sites: &[&CostSite]) -> CostFunctionRollup {
    let mut counts: BTreeMap<u8, usize> = BTreeMap::new();
    let mut foldable = 0;
    let mut uncosted = 0;
    let mut hot = 0;
    let mut dominant = None;
    for site in sites {
        hot += usize::from(site.hot);
        match site.tag {
            CostTag::F => foldable += 1,
            CostTag::U => uncosted += 1,
            CostTag::Class(class) => {
                *counts.entry(class.log10()).or_insert(0) += 1;
                dominant = Some(dominant.map_or(class, |best: CostClass| best.max(class)));
            }
        }
    }
    CostFunctionRollup {
        function,
        dominant,
        class_histogram: counts
            .into_iter()
            .map(|(log10, count)| (CostClass::from_log10(log10), count))
            .collect(),
        foldable,
        uncosted,
        hot,
    }
}

/// Borrowed site context shared by statement and terminator adapters; no source-map lookup occurs.
#[derive(Clone, Copy)]
struct SiteLoc<'a> {
    function: &'a MirFunction,
    block: MirBlockId,
    hot: bool,
}

/// Record only conversions, providers, and definition calls; all other statement costs are omitted.
fn site_from_statement(
    loc: SiteLoc<'_>,
    statement: &MirStatement,
    foldable: &Foldable,
    types: &TypeTable,
) -> Option<CostSite> {
    match &statement.kind {
        MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
            MirIntrinsic::Convert(conversion) => Some(convert_site(
                loc,
                statement.span,
                call,
                conversion,
                foldable,
                types,
            )),
            MirIntrinsic::Provider(_) => Some(extern_site(loc, statement.span)),
            _ => None,
        },
        MirStatementKind::Call { callee, .. } if is_extern_callee(callee) => {
            Some(extern_site(loc, statement.span))
        }
        MirStatementKind::Assign { .. }
        | MirStatementKind::Construct { .. }
        | MirStatementKind::Call { .. } => None,
    }
}

/// Only definition `TryCall` terminators have a site; normal/error edges do not add separate costs.
fn site_from_terminator(
    loc: SiteLoc<'_>,
    terminator: &MirTerminatorKind,
    span: Span,
) -> Option<CostSite> {
    let MirTerminatorKind::TryCall { callee, .. } = terminator else {
        return None;
    };
    is_extern_callee(callee).then(|| extern_site(loc, span))
}

/// Preserve the intrinsic family even when operand tracing replaces the tag with `F`.
fn convert_site(
    loc: SiteLoc<'_>,
    span: Span,
    call: &MirRuntimeCall,
    conversion: &MirConversion,
    foldable: &Foldable,
    types: &TypeTable,
) -> CostSite {
    let family = conversion_family(conversion, types);
    // Keep the extent as site metadata even when F overrides the numeric estimate. Reporting can
    // still distinguish a known type bound from an unavailable one without recomputing the shape.
    let element_count = conversion_element_count(conversion, types);
    let source_foldable = call
        .args
        .first()
        .is_some_and(|operand| operand_is_foldable(operand, loc.function, foldable));
    let tag = if source_foldable {
        foldable_tag()
    } else {
        let intrinsic = classify_conversion(conversion, types);
        element_count.map_or(intrinsic, |count| intrinsic.amplify(count))
    };
    CostSite {
        function: loc.function.id,
        source: loc.function.source,
        name: loc.function.name,
        block: loc.block,
        span,
        kind: CostSiteKind::Convert,
        family,
        tag,
        hot: loc.hot,
        element_count,
    }
}

/// Represent missing intrinsic cost explicitly as `U`, with no static element count.
fn extern_site(loc: SiteLoc<'_>, span: Span) -> CostSite {
    CostSite {
        function: loc.function.id,
        source: loc.function.source,
        name: loc.function.name,
        block: loc.block,
        span,
        kind: CostSiteKind::ExternCall,
        family: CostFamily::UnknownExtern,
        tag: uncosted_tag(),
        hot: loc.hot,
        element_count: None,
    }
}

/// Definition identity is the external-cost boundary here, not the emitted name or call effects.
fn is_extern_callee(callee: &MirCallee) -> bool {
    matches!(callee, MirCallee::Definition { .. })
}

/// Prefer a supported source extent, falling back to target only when no source count is available.
fn conversion_element_count(conversion: &MirConversion, types: &TypeTable) -> Option<u64> {
    static_element_count(conversion.source_ty, types)
        .or_else(|| static_element_count(conversion.target_ty, types))
}

/// Read concrete tensor dimensions or bounded-array capacity using shared index resolution.
///
/// Literal dimensions and evaluable affine/exact-division dimensions qualify. Unsupported shapes,
/// unavailable arithmetic results, and dimensions outside nonnegative `i64` yield `None`. Product
/// overflow saturates rather than making an oversized aggregate appear cheap. An empty dimension
/// tuple yields one, the multiplicative identity. Vectors and unbounded/ranged arrays have no
/// count here.
fn static_element_count(ty: MirType, types: &TypeTable) -> Option<u64> {
    let shape = match type_kind(types, ty) {
        Type::Tensor(_, shape) => *shape,
        Type::BoundedArray { capacity, .. } => *capacity,
        _ => return None,
    };
    let dims = i64s_from_literal_index(shape, types)?;
    let mut product = 1u64;
    for dim in dims {
        product = product.saturating_mul(u64::try_from(dim).ok()?);
    }
    Some(product)
}

/// Function-wide constant-fed local/temp sets and assignment-value IDs used by operand tracing.
///
/// This is membership metadata, not a map to constant values. In particular, it cannot compare two
/// literal writes for equality or evaluate whether a constant-fed conversion would trap.
struct Foldable {
    /// Non-parameter local bases not yet excluded by a non-foldable statement write.
    locals: FxHashSet<MirLocalId>,
    /// Whole temporary slots admitted by foldable, unprojected statement writes.
    temps: FxHashSet<MirTempId>,
    /// Accumulated numeric IDs without block keys; insertion is not undone on later taint.
    values: FxHashSet<MirValueId>,
}

/// Iterate stored statements until membership stabilizes, without CFG order or dominance analysis.
///
/// Parameters start tainted. A non-foldable write permanently taints its destination local or whole
/// temp, so a later literal write cannot restore it. Value IDs are accumulated separately. Scanning
/// repeats because a binding discovered later in vector order may feed an earlier statement, but
/// discovering a non-foldable source can already have permanently excluded that destination.
/// This is a limited trace for tagging, not constant evaluation or proof of conversion elimination.
/// Terminator destinations do not participate in either membership or taint updates.
fn foldable_bindings(function: &MirFunction) -> Foldable {
    let params: FxHashSet<MirLocalId> = function.params.iter().map(|param| param.local).collect();
    let mut foldable = Foldable {
        locals: FxHashSet::default(),
        temps: FxHashSet::default(),
        values: FxHashSet::default(),
    };
    let mut tainted_locals = params.clone();
    let mut tainted_temps = FxHashSet::default();
    let mut changed = true;
    while changed {
        changed = false;
        for block in &function.blocks {
            for statement in &block.statements {
                changed |= absorb_statement(
                    function,
                    statement,
                    &params,
                    &mut foldable,
                    &mut tainted_locals,
                    &mut tainted_temps,
                );
            }
        }
    }
    foldable
}

/// Accumulate a foldable assignment-value ID, then update the destination binding classification.
///
/// Local destinations are identified by base even when projected; temp destinations are tracked
/// only when unprojected. The returned change flag covers foldable-set membership, not new taints.
/// Value-ID membership only grows: it is not invalidated when a previously traced source binding
/// becomes tainted, nor when another block defines the same numeric value ID.
fn absorb_statement(
    function: &MirFunction,
    statement: &MirStatement,
    params: &FxHashSet<MirLocalId>,
    foldable: &mut Foldable,
    tainted_locals: &mut FxHashSet<MirLocalId>,
    tainted_temps: &mut FxHashSet<MirTempId>,
) -> bool {
    let src_foldable = statement_source_foldable(function, statement, foldable);
    let mut changed = false;
    if let MirStatementKind::Assign { value, .. } = &statement.kind
        && src_foldable
    {
        changed |= foldable.values.insert(value.id);
    }
    if let Some(local) = statement_destination(statement) {
        changed |= consider_local(local, src_foldable, params, foldable, tainted_locals);
        return changed;
    }
    let Some(place) = statement_destination_place(statement) else {
        return changed;
    };
    changed |= consider_temp_place(place, src_foldable, foldable, tainted_temps);
    changed
}

/// Trace operand assignments, constant-fed aggregate fields, and the first argument of conversions.
///
/// Ordinary calls and other runtime intrinsics are not evaluated, even if their inputs are
/// constant.
fn statement_source_foldable(
    function: &MirFunction,
    statement: &MirStatement,
    foldable: &Foldable,
) -> bool {
    match &statement.kind {
        MirStatementKind::Assign { value, .. } => value_is_foldable(value, function, foldable),
        MirStatementKind::Construct { aggregate, .. } => {
            aggregate_operands_foldable(aggregate, function, foldable)
        }
        MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
            MirIntrinsic::Convert(_) => call
                .args
                .first()
                .is_some_and(|operand| operand_is_foldable(operand, function, foldable)),
            _ => false,
        },
        MirStatementKind::Call { .. } => false,
    }
}

/// Never admit parameters; any non-foldable source permanently excludes this local from the set.
fn consider_local(
    id: MirLocalId,
    src_foldable: bool,
    params: &FxHashSet<MirLocalId>,
    foldable: &mut Foldable,
    tainted_locals: &mut FxHashSet<MirLocalId>,
) -> bool {
    if params.contains(&id) || !src_foldable {
        tainted_locals.insert(id);
        return foldable.locals.remove(&id);
    }
    !tainted_locals.contains(&id) && foldable.locals.insert(id)
}

/// Track whole temps only; a non-foldable write taints the slot and removes current membership.
fn consider_temp_place(
    place: &MirPlace,
    src_foldable: bool,
    foldable: &mut Foldable,
    tainted_temps: &mut FxHashSet<MirTempId>,
) -> bool {
    if !place.projections.is_empty() {
        return false;
    }
    let MirPlaceBase::Temp(id) = place.base else {
        return false;
    };
    if src_foldable {
        return !tainted_temps.contains(&id) && foldable.temps.insert(id);
    }
    tainted_temps.insert(id);
    foldable.temps.remove(&id)
}

/// Follow operand copies only; arithmetic, closures, extents, and options are not
/// constant-evaluated.
fn value_is_foldable(value: &MirValue, function: &MirFunction, foldable: &Foldable) -> bool {
    match &value.kind {
        MirValueKind::Operand(operand) => operand_is_foldable(operand, function, foldable),
        MirValueKind::Closure(_)
        | MirValueKind::Unary { .. }
        | MirValueKind::Binary { .. }
        | MirValueKind::TensorExtent { .. }
        | MirValueKind::Option(_) => false,
    }
}

/// Require every stored operand, including spreads and keyed keys; an empty aggregate qualifies.
fn aggregate_operands_foldable(
    aggregate: &MirAggregate,
    function: &MirFunction,
    foldable: &Foldable,
) -> bool {
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => items.iter().all(|item| {
            let (MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand)) = item;
            operand_is_foldable(operand, function, foldable)
        }),
        MirAggregateFields::Named(fields) => fields
            .iter()
            .all(|field| operand_is_foldable(&field.value, function, foldable)),
        MirAggregateFields::Keyed(fields) => fields.iter().all(|field| {
            operand_is_foldable(&field.key, function, foldable)
                && operand_is_foldable(&field.value, function, foldable)
        }),
    }
}

/// Recognize constants and recorded bindings; bare temps can also follow the shared local-copy
/// trace. The forwarding query requires exactly one whole-local copy of that bare temp in the
/// stored function; it does not follow a general chain of copies or analyze its reaching writes.
fn operand_is_foldable(operand: &MirOperand, function: &MirFunction, foldable: &Foldable) -> bool {
    match operand {
        MirOperand::Constant(_) => true,
        MirOperand::Place(_) => place_operand_foldable(operand, foldable),
        MirOperand::Temp(temp) => {
            foldable.temps.contains(temp)
                || temp_forward_local(function, *temp)
                    .is_some_and(|local| foldable.locals.contains(&local))
        }
        MirOperand::Value(value) => foldable.values.contains(value),
    }
}

/// Use a local base's membership even for projections; temp places must be unprojected.
///
/// Projection/index operands are not independently checked by this helper.
fn place_operand_foldable(operand: &MirOperand, foldable: &Foldable) -> bool {
    if let Some(local) = operand_local(operand) {
        return foldable.locals.contains(&local);
    }
    let MirOperand::Place(place) = operand else {
        return false;
    };
    if !place.projections.is_empty() {
        return false;
    }
    matches!(place.base, MirPlaceBase::Temp(temp) if foldable.temps.contains(&temp))
}

/// Build CFG adjacency once, then union predecessor walks for DFS back edges reachable from `bb0`.
fn loop_member_blocks(function: &MirFunction) -> FxHashSet<MirBlockId> {
    if function.blocks.is_empty() {
        return FxHashSet::default();
    }
    let mut successors = FxHashMap::default();
    let mut predecessors: FxHashMap<MirBlockId, Vec<MirBlockId>> = FxHashMap::default();
    for block in &function.blocks {
        let succs = terminator_successors(&block.terminator.kind);
        for &succ in &succs {
            predecessors.entry(succ).or_default().push(block.id);
        }
        successors.insert(block.id, succs);
    }
    let mut members = FxHashSet::default();
    // DFS restricts which edges seed hotness, not the subsequent predecessor walk. Without a
    // dominance/reachability filter on that walk, membership is only a loop-shaped CFG heuristic.
    for (tail, head) in dfs_back_edges(MirBlockId(0), &successors) {
        collect_natural_loop(tail, head, &predecessors, &mut members);
    }
    members
}

/// DFS lifecycle: unvisited, on the active stack, or fully explored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DfsColor {
    White,
    Gray,
    Black,
}

/// Use an explicit DFS stack to report edges to gray ancestors without recursive stack growth.
fn dfs_back_edges(
    entry: MirBlockId,
    successors: &FxHashMap<MirBlockId, Vec<MirBlockId>>,
) -> Vec<(MirBlockId, MirBlockId)> {
    let mut color = FxHashMap::default();
    let mut back_edges = Vec::new();
    let mut stack = vec![(entry, 0usize)];
    color.insert(entry, DfsColor::Gray);
    while let Some((id, idx)) = stack.pop() {
        let succs = successors.get(&id).map_or(&[][..], Vec::as_slice);
        if idx < succs.len() {
            stack.push((id, idx + 1));
            let succ = succs[idx];
            match color.get(&succ).copied().unwrap_or(DfsColor::White) {
                DfsColor::Gray => back_edges.push((id, succ)),
                DfsColor::White => {
                    color.insert(succ, DfsColor::Gray);
                    stack.push((succ, 0));
                }
                DfsColor::Black => {}
            }
        } else {
            color.insert(id, DfsColor::Black);
        }
    }
    back_edges
}

/// Include the head and walk backwards from the tail, stopping at blocks already in the shared set.
///
/// A self-edge contributes only its head. No dominance test is performed before the predecessor
/// walk.
fn collect_natural_loop(
    tail: MirBlockId,
    head: MirBlockId,
    predecessors: &FxHashMap<MirBlockId, Vec<MirBlockId>>,
    members: &mut FxHashSet<MirBlockId>,
) {
    members.insert(head);
    if tail == head {
        return;
    }
    let mut stack = vec![tail];
    while let Some(id) = stack.pop() {
        if !members.insert(id) {
            continue;
        }
        if let Some(preds) = predecessors.get(&id) {
            stack.extend(preds.iter().copied());
        }
    }
}

#[cfg(test)]
#[path = "cost_analysis_test.rs"]
mod tests;

#[cfg(test)]
#[path = "cost_walker_test.rs"]
mod walker_tests;
