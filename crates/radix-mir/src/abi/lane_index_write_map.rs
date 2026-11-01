//! Transfer-slice recognition for lane kernels with call-invariant row prefixes.
//!
//! Consumes a function, its validation tables and signature, and the tensor parameter defining the
//! lane domain. Reuses `lane_index.rs` to describe written resources as fixed leading coordinates
//! followed by the dense lane-coordinate suffix. The maps feed host transfer/partition planning,
//! not bounds-check elimination: actual suffix shapes and prefix bounds are checked at the call,
//! and device index guards remain in force.
//!
//! Every writable parameter resource must have a recognized store and no hidden writes through
//! calls or direct construction. Unknown expressions or writes refuse the entire result (`None`),
//! allowing callers to retain conservative launch/transfer policy. No diagnostics, MIR mutation,
//! file access, or kernel execution occurs here. Bindings belong to the supplied signature and
//! argument selectors to the supplied function; those inputs must describe the same MIR snapshot.

use super::{BaseKey, IndexPlaces, LaneIndexProof, Sym, operand_key};
use crate::abi::MirKernelResourceAccess;
use crate::visit::MirVisitor;
use crate::{
    MirFunction, MirKernelSignature, MirLocalId, MirOperand, MirParamMode, MirPlace, MirPlaceBase,
    MirStatementKind, MirTerminatorKind, MirValidationContext, MirValueKind,
};

/// A leading tensor coordinate whose value is fixed during one kernel invocation.
///
/// Consumers must resolve it against the actual call and reject negative, noninteger, or
/// out-of-extent argument values. Recognition here does not establish a coordinate's runtime
/// bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaneWriteSelector {
    /// Nonnegative coordinate value, independent of call arguments; still requires an extent check.
    Constant(u64),
    /// Zero-based position in the declaring function's parameters after excluding lane-mode inputs.
    /// This counts tensor and other parameters too, not just scalar arguments. The consumer must
    /// check that the actual argument supplies a usable integer coordinate.
    Argument(usize),
}

/// A possible dense lane-domain slice written through one signature resource binding.
///
/// Multiple maps may name a binding when the body addresses several fixed prefixes. Conditional
/// stores are included without proving that every lane actually writes. This is a transfer-range
/// description, not proof of full initialization or permission to omit device guards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneWriteMap {
    /// Written tensor's ABI binding number in the supplied signature, not its resource-vector
    /// index.
    pub binding: u32,
    /// Leading coordinates in axis order; empty means the lane domain starts at axis zero.
    pub prefix: Vec<LaneWriteSelector>,
}

/// Recover candidate transfer slices for every writable parameter resource.
///
/// `source` must name the tensor parameter whose shape defines the lane domain; `signature` and
/// `validation` must describe `function`. A recognized guarded lane parameter is required. Results
/// follow signature resource iteration order, then store visitor order, with identical `(binding,
/// prefix)` maps deduplicated. Resources without a source local, such as fault records, are
/// skipped. `Some(empty)` is possible when no writable parameter resource is considered.
///
/// `None` means the function/domain/shape is unsupported, a writable parameter has no recognized
/// store, a call or construction may hide writes, or any visited store cannot be classified. It
/// refuses the whole result rather than returning an incomplete map. Callers must still verify
/// actual suffix-shape equality and prefix bounds; no runtime bounds proof is produced here.
#[must_use]
pub fn lane_write_maps(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    signature: &MirKernelSignature,
    source: MirLocalId,
) -> Option<Vec<LaneWriteMap>> {
    let proof = LaneIndexProof::new(function, validation)?;
    proof.lane?;
    let domain = proof.tensor_dims(source)?;
    let mut maps = Vec::new();
    let mut places = IndexPlaces::default();
    places.visit_function(function);
    for resource in signature
        .resources()
        .filter(|r| r.access != MirKernelResourceAccess::Read)
    {
        // Fault records are not tensor parameters and have their own combine law.
        let Some(local) = resource.source_local else {
            continue;
        };
        if !known_stores_only(function, local) {
            return None;
        }
        let dims = proof.tensor_dims(local)?;
        let prefix_len = dims.len().checked_sub(domain.len())?;
        let mut found = false;
        for (place, store) in &places.found {
            if !store {
                continue;
            }
            let (target, index) = proof.addressed_tensor(place)?;
            if target != local {
                continue;
            }
            found = true;
            let axes = if dims.len() == 1 {
                vec![(index.clone(), None)]
            } else {
                proof.coordinates(index, &dims)?
            };
            // Shape equality is checked again against the actual call. Here match the
            // lane-coordinate expression, without assuming a bound.
            for axis in 0..domain.len() {
                let mut expected = Sym::Lane;
                for later in (axis + 1..domain.len()).rev() {
                    expected = Sym::Div(Box::new(expected), Box::new(domain[later].clone()));
                }
                if axis > 0 {
                    expected = Sym::Mod(Box::new(expected), Box::new(domain[axis].clone()));
                }
                if proof.eval_operand(&axes[prefix_len + axis].0, 0) != expected {
                    return None;
                }
            }
            let prefix = axes[..prefix_len]
                .iter()
                .map(|(operand, _)| selector(&proof, operand, 0))
                .collect::<Option<Vec<_>>>()?;
            let map = LaneWriteMap {
                binding: resource.binding,
                prefix,
            };
            if !maps.contains(&map) {
                maps.push(map);
            }
        }
        if !found {
            return None;
        }
    }
    Some(maps)
}

/// Refuse opaque writes to a parameter or its recognized local-copy aliases.
///
/// Calls are not inspected for purity: passing the whole tensor or receiving a result into it can
/// hide additional stores. Assignment stores remain available for explicit index analysis above.
fn known_stores_only(function: &MirFunction, local: MirLocalId) -> bool {
    let aliases = super::ParameterAliases::new(function);
    let touches = |place: &MirPlace| match place.base {
        MirPlaceBase::Local(base) => aliases.resolve(base) == local,
        MirPlaceBase::Temp(_) => false,
    };
    let argument = |arg: &MirOperand| {
        matches!(arg, MirOperand::Place(place)
        if place.projections.is_empty() && touches(place))
    };
    for block in &function.blocks {
        for statement in &block.statements {
            let unknown = match &statement.kind {
                MirStatementKind::Assign { .. } => false,
                MirStatementKind::Call {
                    destination, args, ..
                } => destination.as_ref().is_some_and(touches) || args.iter().any(argument),
                MirStatementKind::RuntimeCall { destination, call } => {
                    destination.as_ref().is_some_and(touches) || call.args.iter().any(argument)
                }
                MirStatementKind::Construct { destination, .. } => touches(destination),
            };
            if unknown {
                return false;
            }
        }
        if let MirTerminatorKind::TryCall {
            args,
            destination,
            error_place,
            ..
        } = &block.terminator.kind
            && (args.iter().any(argument)
                || destination.as_ref().is_some_and(touches)
                || touches(error_place))
        {
            return false;
        }
    }
    true
}

/// Follow at most 64 levels of single-definition copies to a nonnegative constant or parameter.
///
/// Arbitrary computed parameters and multiply written values are not call-invariant selectors. The
/// final parameter lookup counts all non-lane parameters so host argument positions agree.
fn selector(
    proof: &LaneIndexProof<'_>,
    operand: &MirOperand,
    depth: u32,
) -> Option<LaneWriteSelector> {
    if depth > 64 {
        return None;
    }
    if let Sym::Const(value) = proof.eval_operand(operand, 0) {
        return u64::try_from(value).ok().map(LaneWriteSelector::Constant);
    }
    let key = operand_key(operand)?;
    if proof.defs.multi.contains(&key) {
        return None;
    }
    if let Some(value) = proof.defs.single.get(&key) {
        return match &value.kind {
            MirValueKind::Operand(source) => selector(proof, source, depth + 1),
            _ => None,
        };
    }
    proof
        .function
        .params
        .iter()
        .filter(|p| p.mode != MirParamMode::Lane)
        .position(|p| key == BaseKey::Local(p.local.0))
        .map(LaneWriteSelector::Argument)
}
