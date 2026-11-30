//! Constant-text alternate exits that device code can report through a fault record.
//!
//! Reads one MIR function and its matching semantic type table; returns throw sites
//! with function-local block/slot IDs and symbols from the function's interner. It
//! does not resolve the symbols, allocate fault-record bindings, or validate MIR.
//! `crate::device` uses failure to recognize this restricted shape as an admission
//! refusal; ABI signature and reflection construction consume the recognized sites.
//!
//! Each `ReturnError`, including one in an unreachable block, must contain a string
//! literal (text or ASCII) or read a projection-free slot whose sole write is a literal
//! assignment. The whole-function scan is not a dominance or reachability proof:
//! callers must supply well-formed MIR. Site order is block-vector order, not
//! block-ID order; equal messages remain separate sites.
//! These are throw ordinals, not absolute fault-record slots. `abi/signature.rs`
//! reserves the preceding index/group/helper slots, and `abi/reflection.rs` attaches
//! recoverable messages. This analysis only allocates local collections; it emits no
//! diagnostics, writes no files, and never launches device work.

use std::collections::BTreeMap;

use radix_lexer::Symbol;
use radix_types::{Primitive, Type, TypeTable};

use crate::{
    MirBlockId, MirConstant, MirFunction, MirOperand, MirPlaceBase, MirStatementKind,
    MirTerminatorKind, MirValueKind,
};

use super::lane_index::BaseKey;

/// One recognized constant-text `ReturnError`, scoped to the inspected function.
///
/// The list position is its throw ordinal; it is not the final fault-record slot.
/// Several sites may share a text symbol or supplying slot. This record owns no
/// interner, so retain the originating interner to recover the message bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct ThrowSite {
    /// Function-local block whose terminator reports this error.
    pub block: MirBlockId,
    /// Constant error message, to be resolved with the function's interner.
    pub text: Symbol,
    /// Single-write temp/local supplying the message, or `None` for a literal
    /// operand. Device classification can exempt this slot from text storage.
    pub slot: Option<MirPlaceBase>,
}

/// Recognize all constant-text alternate exits, preserving block-vector order.
///
/// `types` must be the arena referenced by `function`. `Some` means its declared
/// error type is directly `Textus` and every `ReturnError` has a supported operand;
/// an empty vector means that text-error function has no such terminator. Aliases
/// of text are not unwrapped. `None` means no error channel, a different error type,
/// or at least one unrecognized throw; no partial site list is returned.
///
/// Slot recognition counts all writes, including projected writes, call results,
/// constructions, and both `TryCall` destinations. It does not propagate copies,
/// resolve `MirValueId` operands, or prove a defining assignment dominates its use.
/// Invalid arena IDs are outside this helper's contract; validation is separate.
/// Recognition does not certify other uses of a text slot or make arbitrary text
/// operations device-safe. The device classifier checks the rest of the body.
///
/// # Panics
///
/// Panics if the declared error type's semantic ID is outside `types`. No type
/// lookup occurs when the function has no declared error channel.
#[must_use]
pub fn throw_sites(function: &MirFunction, types: &TypeTable) -> Option<Vec<ThrowSite>> {
    let error_ty = function.error_ty?;
    if !matches!(
        types.get(error_ty.semantic_id()),
        Type::Primitive(Primitive::String)
    ) {
        return None;
    }
    // A write anywhere can invalidate a slot, even if it occurs after the throw
    // in vector order. Collect the full write history before recognizing uses.
    let mut constants: BTreeMap<BaseKey, Symbol> = BTreeMap::new();
    let mut multi = std::collections::BTreeSet::new();
    for block in &function.blocks {
        for statement in &block.statements {
            let destinations: Vec<&crate::MirPlace> = match &statement.kind {
                MirStatementKind::Assign { place, value } => {
                    let key = BaseKey::of(&place.base);
                    if let (
                        true,
                        MirValueKind::Operand(MirOperand::Constant(
                            MirConstant::String(text) | MirConstant::Ascii(text),
                        )),
                    ) = (place.projections.is_empty(), &value.kind)
                        && !constants.contains_key(&key)
                    {
                        constants.insert(key, *text);
                        continue;
                    }
                    vec![place]
                }
                MirStatementKind::Call { destination, .. }
                | MirStatementKind::RuntimeCall { destination, .. } => destination.iter().collect(),
                MirStatementKind::Construct { destination, .. } => vec![destination],
            };
            // A projected write also changes the base slot; it cannot preserve
            // the single literal definition required by device fault reporting.
            for place in destinations {
                multi.insert(BaseKey::of(&place.base));
            }
        }
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &block.terminator.kind
        {
            for place in destination.iter().chain(std::iter::once(error_place)) {
                multi.insert(BaseKey::of(&place.base));
            }
        }
    }
    // Keep one site per terminator rather than interning equal messages: the
    // device reports a source site, not just a message identity.
    let mut sites = Vec::new();
    for block in &function.blocks {
        let MirTerminatorKind::ReturnError(operand) = &block.terminator.kind else {
            continue;
        };
        let (text, slot) = match operand {
            MirOperand::Constant(MirConstant::String(text) | MirConstant::Ascii(text)) => {
                (*text, None)
            }
            other => {
                // Only a base slot has a whole-function write history above. A
                // projected place or block-local value needs a different proof.
                let key = super::lane_index::operand_key(other)?;
                if multi.contains(&key) {
                    return None;
                }
                let slot = match other {
                    MirOperand::Temp(temp) => MirPlaceBase::Temp(*temp),
                    MirOperand::Place(place) => place.base.clone(),
                    _ => return None,
                };
                (*constants.get(&key)?, Some(slot))
            }
        };
        sites.push(ThrowSite {
            block: block.id,
            text,
            slot,
        });
    }
    Some(sites)
}
