//! Conversion alternate exits use the ordinary named enum record ABI. No rendered
//! message, input spelling or offending value is a field of the record.

use super::convert::conversion_fault;
use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirAggregateKind, MirType, Primitive, Rep,
    Type, Value, abi, resolve, types,
};
use radix_hir::DefId;
use radix_runtime_contract::trap::ConversionTrap;

/// Site labels use the canonical type-head vocabulary, never a localized
/// spelling or the value that failed conversion.
pub(super) mod label {
    use radix_types::{BuiltinTypeHead, CollectionKind, Primitive};
    pub(in crate::lower) const INT: &str = Primitive::Int.canonical_name();
    pub(in crate::lower) const FLOAT: &str = Primitive::Float.canonical_name();
    pub(in crate::lower) const TEXT: &str = Primitive::String.canonical_name();
    pub(in crate::lower) const CHAR: &str = "character";
    pub(in crate::lower) const VALUE: &str = Primitive::Value.canonical_name();
    pub(in crate::lower) const LIST: &str = CollectionKind::List.canonical_name();
    pub(in crate::lower) const TENSOR: &str = "tensor";
    pub(in crate::lower) const WORDS: &str = BuiltinTypeHead::Words.canonical_name();
    pub(in crate::lower) const PAGES: &str = BuiltinTypeHead::Pages.canonical_name();
}

/// Deferred message source paired with a generated failure flag, not a compiler diagnostic.
#[derive(Clone)]
pub(super) enum Failure {
    /// Compiler-known text materialized only if the emitted failure branch needs it.
    Static(&'static str),
    /// A site with legacy-specific prose, kept separate from the nominal fields.
    Site {
        message: &'static str,
        variant: &'static str,
        from: &'static str,
        to: &'static str,
    },
    /// Compiler-known text assembled from the shared trap vocabulary.
    Owned(String, &'static str, &'static str),
    /// A conversion failure carrying its compile-time-constant site facts: the
    /// `ConversioFault` variant (`Failed` or `OutOfRange`) and the `from`/`to`
    /// type labels. An uncaught failure rebuilds the contract trap and prints
    /// its coded line; only legacy channels materialize the plain text.
    Fault {
        variant: &'static str,
        from: &'static str,
        to: &'static str,
    },
    /// A snapshotted `i32` runtime status code. A recoverable channel renders its text through
    /// `abi::CONVERT_MESSAGE`; an uncaught failure traps through `abi::TRAP_CONVERSION_STATUS`.
    /// Later status-setting calls cannot replace this captured value.
    Code(Value),
    /// A checked tensor narrowing reports a range violation, not a parse failure.
    NarrowTensor,
    /// A runtime text handle already produced alongside the failed operation.
    Message(Value, &'static str, &'static str),
    /// A runtime symbol that takes no operands and returns the failure text, called only on the
    /// failure branch.
    Call(&'static abi::RuntimeSymbol, &'static str, &'static str),
    /// A ranged float store/conversion violation that traps via `TRAP_FLOAT_STORE` (exit 70)
    /// when unhandled, or reports FormatFloat-'g' value digits plus `suffix` on a recoverable
    /// error channel ([`abi::FLOAT_STORE_MESSAGE`], matching Go).
    ///
    /// `narrow` is set when the cell width is `f32`, so the recoverable wording uses
    /// FormatFloat bits=32 (f32-shortest / 'g' exponent digits) rather than the f64-promoted
    /// Display of the carrier.
    FloatStore {
        value: Value,
        suffix: String,
        narrow: bool,
    },
}

impl Failure {
    /// Integer-to-integer conversions share this failure identity.
    pub(super) const fn integer_out_of_range() -> Self {
        Self::conversion("OutOfRange", label::INT, label::INT)
    }

    /// A `ConversioFault` carrying only the compile-time-constant site labels.
    pub(super) const fn conversion(
        variant: &'static str,
        from: &'static str,
        to: &'static str,
    ) -> Self {
        Self::Fault { variant, from, to }
    }
}

impl FunctionLower<'_, '_> {
    pub(super) fn return_conversion_fault(
        &mut self,
        family: DefId,
        failure: Failure,
    ) -> Lowered<()> {
        match failure {
            Failure::Fault { variant, from, to }
            | Failure::Site {
                variant, from, to, ..
            } => self.return_fault_record(family, variant, from, to),
            Failure::Message(_, from, to)
            | Failure::Call(_, from, to)
            | Failure::Owned(_, from, to) => self.return_fault_record(family, "Failed", from, to),
            Failure::NarrowTensor => {
                self.return_fault_record(family, "OutOfRange", "tensor", "tensor")
            }
            Failure::FloatStore { .. } => {
                self.return_fault_record(family, "OutOfRange", label::FLOAT, label::FLOAT)
            }
            Failure::Static(_) => Err(Decline::new("text-only failure on nominal channel")),
            Failure::Code(status) => self.return_status_fault(family, status),
        }
    }

    /// Mirror `numeric::convert_fault` on the snapshotted status, not the
    /// mutable runtime status cell. Zero already took the success edge.
    fn return_status_fault(&mut self, family: DefId, status: Value) -> Lowered<()> {
        for code in ConversionTrap::SPECIAL_STATUSES {
            let matched = self.builder.create_block();
            let remaining = self.builder.create_block();
            let expected = self.builder.ins().iconst(types::I32, i64::from(code));
            let equal = self.builder.ins().icmp(IntCC::Equal, status, expected);
            self.builder.ins().brif(equal, matched, &[], remaining, &[]);
            self.builder.switch_to_block(matched);
            self.return_trap_record(family, ConversionTrap::from_status(code))?;
            self.builder.switch_to_block(remaining);
        }
        self.return_trap_record(family, ConversionTrap::from_status(1))
    }

    fn return_fault_record(
        &mut self,
        family: DefId,
        variant: &str,
        from: &str,
        to: &str,
    ) -> Lowered<()> {
        self.return_trap_record(family, conversion_fault(variant, from, to)?)
    }

    fn return_trap_record(&mut self, family: DefId, trap: ConversionTrap) -> Lowered<()> {
        let (from, to) = match &trap {
            ConversionTrap::Failed { from, to } | ConversionTrap::OutOfRange { from, to } => {
                (from, to)
            }
        };
        let (family_name, variant_name) = trap.fault_identity();
        let meta = self.state.input.structs;
        let def = meta
            .enum_variants
            .get(&family)
            .into_iter()
            .flatten()
            .copied()
            .find(|def| {
                meta.names.get(def).and_then(|name| name.split_once('.'))
                    == Some((family_name, variant_name))
            })
            .ok_or_else(|| Decline::new("missing conversion variant"))?;
        let family_ty = self
            .state
            .input
            .types
            .find_interned(&Type::Enum(family))
            .ok_or_else(|| Decline::new("missing conversion family type"))?;
        let record = self.named_aggregate(
            MirAggregateKind::EnumVariant(def),
            MirType::semantic(family_ty),
            |lower, field, ty, _| {
                if !matches!(
                    resolve(lower.state.input.types, ty.semantic_id()),
                    Type::Primitive(Primitive::String)
                ) {
                    return Err(Decline::new("conversion field type"));
                }
                let label = match lower.state.input.interner.resolve(field) {
                    "from" => from,
                    "to" => to,
                    _ => return Err(Decline::new("unknown conversion field")),
                };
                Ok((lower.text_literal(label.as_bytes())?, Rep::Text))
            },
        )?;
        self.error_return(record, Rep::Record)
    }
}
