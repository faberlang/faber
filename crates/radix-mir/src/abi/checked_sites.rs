//! Compiler-inserted run-time checks that device code reports through a fault record.
//!
//! The language checks some values at run time on every target: an implicit store whose value
//! was not proven to fit its integer slot traps (ruling 18, option F), a failable conversion
//! without a `⊥` default fails through the function's `⇥` channel, a failed check such as a
//! non-positive range step panics, an explicit `mori` with constant text aborts, and a failed
//! `assert` whose message is constant text or absent reports that message. A device cannot raise
//! any of these where they happen, so each one
//! becomes a fault-record site: the lane writes the site and leaves, and the host raises the
//! site's outcome after the launch, withholding the kernel's outputs.
//!
//! [`checked_sites`] finds them in block-vector then statement order. The list position is the
//! site's ordinal after the constant-throw sites; `abi/signature.rs` reserves the slots,
//! `abi/reflection.rs` labels them with [`checked_site_text`], and each device emitter maps a
//! statement back to its slot with the same scan. Proven stores, value-preserving widenings,
//! conversions with a `⊥` default, policy cells and `d64` endpoints are not sites: they cannot
//! fail, recover inline, or own another fault path. An `assert` whose message is not constant
//! text is not a site either: the lane cannot render it. The scan reads one function and its type
//! table; it emits no diagnostics and allocates only the returned list.

use radix_lexer::Interner;
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

use crate::{
    MirConstant, MirConversion, MirConversionFlavor, MirFaultKind, MirFunction, MirIntrinsic,
    MirOperand, MirStatementKind, MirType, store_trap::store_trap_suffix,
};

/// What a checked site guards; it decides the host's response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckedSiteKind {
    /// An implicit store not proven to fit its integer slot. Fatal, like the host's store trap.
    StoreTrap,
    /// A failable conversion with no `⊥` default in a function whose error channel is text.
    /// Recoverable: the host delivers the conversion's failure text through that channel.
    Conversion,
    /// A runtime panic or an explicit `mori` with constant text (for example a range step
    /// that is not positive, or a kernel body that stops with a fixed message). Fatal.
    Panic,
    /// A failed `assert` whose message is constant text or absent (the shared default
    /// text). Fatal, like the host backends' abort; a message the lane cannot render
    /// (a computed text) leaves no site.
    Assert,
}

/// One checked run-time site, located by its statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckedSite {
    /// Position of the statement's block in `function.blocks` (not its block ID).
    pub block: usize,
    /// Position of the statement in that block.
    pub statement: usize,
    /// What the site guards.
    pub kind: CheckedSiteKind,
}

impl CheckedSite {
    /// The host's response when a lane reports this site.
    #[must_use]
    pub fn fault_kind(self) -> MirFaultKind {
        match self.kind {
            CheckedSiteKind::Conversion => MirFaultKind::Recoverable,
            CheckedSiteKind::StoreTrap | CheckedSiteKind::Panic | CheckedSiteKind::Assert => {
                MirFaultKind::Fatal
            }
        }
    }
}

/// Find every checked run-time site of `function`, in block-vector then statement order.
///
/// `types` must be the arena `function` refers to. A conversion site needs a text error channel;
/// in a function without one, a failable conversion without a default is not a site (the checker
/// refuses that body, and a device emitter refuses the conversion by name).
#[must_use]
pub fn checked_sites(function: &MirFunction, types: &TypeTable) -> Vec<CheckedSite> {
    let text_errors = function.error_ty.is_some_and(|ty| {
        matches!(
            types.get(ty.semantic_id()),
            Type::Primitive(Primitive::String)
        )
    });
    let mut sites = Vec::new();
    for (block, data) in function.blocks.iter().enumerate() {
        for (statement, data) in data.statements.iter().enumerate() {
            let MirStatementKind::RuntimeCall { call, .. } = &data.kind else {
                continue;
            };
            let kind = match &call.intrinsic {
                MirIntrinsic::Convert(conversion) => match conversion_check(conversion, types) {
                    Some(CheckedSiteKind::Conversion) if !text_errors => None,
                    kind => kind,
                },
                MirIntrinsic::Panic | MirIntrinsic::Abort => {
                    panic_text(&call.args).map(|_| CheckedSiteKind::Panic)
                }
                MirIntrinsic::Assert => assert_message(&call.args)
                    .is_some()
                    .then_some(CheckedSiteKind::Assert),
                _ => None,
            };
            if let Some(kind) = kind {
                sites.push(CheckedSite {
                    block,
                    statement,
                    kind,
                });
            }
        }
    }
    sites
}

/// The host-visible text of one site, matching the host backends' wording.
///
/// A store trap reads `a value does not fit in `u32` (assignment to `out`)`: the shared store
/// suffix after "a value", because the device cannot format the value itself. A conversion uses
/// the host's fixed conversion text; a panic its constant message. Without an interner, slot
/// names and panic text resolve to empty strings.
///
/// # Panics
///
/// Panics if `site` does not locate a checked statement of `function` (use a site that
/// [`checked_sites`] returned for the same function).
#[must_use]
pub fn checked_site_text(
    function: &MirFunction,
    site: CheckedSite,
    types: &TypeTable,
    interner: Option<&Interner>,
) -> String {
    let MirStatementKind::RuntimeCall { call, .. } =
        &function.blocks[site.block].statements[site.statement].kind
    else {
        return "checked site does not name a runtime call".to_owned();
    };
    match (&call.intrinsic, site.kind) {
        (MirIntrinsic::Convert(conversion), CheckedSiteKind::StoreTrap) => {
            let Some(store) = conversion.store.as_ref() else {
                return "a value does not fit in an integer slot".to_owned();
            };
            let Some(width) = integer_width(conversion.target_ty, types) else {
                return "a value does not fit in an integer slot".to_owned();
            };
            let slot = store
                .slot
                .and_then(|slot| interner.map(|interner| interner.resolve(slot).to_owned()));
            format!(
                "a value{}",
                store_trap_suffix(store, slot.as_deref(), &width.faber_marker(), false)
            )
        }
        (MirIntrinsic::Convert(conversion), CheckedSiteKind::Conversion) => {
            if float_type(conversion.source_ty, types) {
                "float to integer conversion out of range".to_owned()
            } else {
                "integer conversion out of range".to_owned()
            }
        }
        (MirIntrinsic::Panic | MirIntrinsic::Abort, CheckedSiteKind::Panic) => {
            let Some(text) = panic_text(&call.args) else {
                return String::new();
            };
            interner.map_or_else(String::new, |interner| interner.resolve(text).to_owned())
        }
        (MirIntrinsic::Assert, CheckedSiteKind::Assert) => match assert_message(&call.args) {
            Some(Some(text)) => {
                interner.map_or_else(String::new, |interner| interner.resolve(text).to_owned())
            }
            _ => radix_runtime_contract::trap::text::ASSERTION_FAILED.to_owned(),
        },
        _ => "checked site kind does not match its statement".to_owned(),
    }
}

/// Classify a conversion: a store trap, a failable conversion, or `None` when it cannot fail,
/// recovers inline, or belongs to another fault path.
fn conversion_check(conversion: &MirConversion, types: &TypeTable) -> Option<CheckedSiteKind> {
    if conversion.recovery.is_some() || conversion.flavor == MirConversionFlavor::Proven {
        return None;
    }
    let target = integer_width(conversion.target_ty, types)?;
    if let Some(source) = integer_width(conversion.source_ty, types) {
        if NumericWidth::is_widening_assignable(source, target) {
            return None;
        }
        return Some(if conversion.store.is_some() {
            CheckedSiteKind::StoreTrap
        } else if conversion.flavor == MirConversionFlavor::Runtime {
            CheckedSiteKind::Conversion
        } else {
            return None;
        });
    }
    (float_type(conversion.source_ty, types)
        && conversion.store.is_none()
        && conversion.flavor == MirConversionFlavor::Runtime)
        .then_some(CheckedSiteKind::Conversion)
}

/// The width of a plain integer type: a sized integer or bare `int` (a 64-bit carrier). Policy
/// cells, decimals and every non-integer type give `None`.
fn integer_width(ty: MirType, types: &TypeTable) -> Option<NumericWidth> {
    match types.get(ty.semantic_id()) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(NumericWidth::I64),
        Type::SizedNumeric(Primitive::Int, width)
            if width.is_signed_int() || width.is_unsigned_int() =>
        {
            Some(*width)
        }
        Type::Alias(_, target) => integer_width(MirType::semantic(*target), types),
        _ => None,
    }
}

/// Whether `ty` is a plain float (bare or sized).
fn float_type(ty: MirType, types: &TypeTable) -> bool {
    match types.get(ty.semantic_id()) {
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => true,
        Type::Alias(_, target) => float_type(MirType::semantic(*target), types),
        _ => false,
    }
}

/// The constant message of a panic or abort call.
fn panic_text(args: &[MirOperand]) -> Option<radix_lexer::Symbol> {
    match args {
        [MirOperand::Constant(MirConstant::String(text))] => Some(*text),
        _ => None,
    }
}

/// The constant message of an assert call: `None` for the default text, `Some` for a
/// constant-text message, and `None` overall for a message the lane cannot render (or a
/// malformed arity the validator owns).
fn assert_message(args: &[MirOperand]) -> Option<Option<radix_lexer::Symbol>> {
    match args {
        [_] => Some(None),
        [_, MirOperand::Constant(MirConstant::String(text))] => Some(Some(*text)),
        _ => None,
    }
}
