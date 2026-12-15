//! Transfer-slice recognition for lane kernels with call-invariant row prefixes.
//!
//! Consumes a function, its validation tables and signature, and the tensor parameter defining the
//! lane domain. Reuses `lane_index.rs` to describe written resources as fixed leading coordinates
//! followed by the dense lane-coordinate suffix. The maps feed host transfer/partition planning,
//! not bounds-check elimination: actual suffix shapes and prefix bounds are checked at the call,
//! and device index guards remain in force.
//!
//! Every writable parameter resource must have a recognized store. Explicit whole-tensor call
//! arguments and call/constructor destinations involving that resource refuse the entire result
//! (`None`), as do unrecognized indexed stores. The scan is not an interprocedural effect proof:
//! effects reachable only through an indirect callee's captured environment are not verified.
//! Callers retain conservative launch/transfer policy on refusal. No diagnostics, MIR mutation,
//! file access, or kernel execution occurs here. Bindings belong to the supplied signature and
//! argument selectors to the supplied function; those inputs must describe the same MIR snapshot.
//! `lane_index_read_map.rs` adds the path-coverage check needed for complete per-lane writes.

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
/// stores are included without proving that every lane actually writes. Prefix coordinates are
/// not checked against runtime extents. This is a transfer-range description, not proof of full
/// initialization, disjointness between actual call arguments, or permission to omit device guards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneWriteMap {
    /// Written tensor's ABI binding number in the supplied signature, not its resource-vector
    /// index.
    pub binding: u32,
    /// Leading coordinates in axis order; empty means the lane domain starts at axis zero. The
    /// omitted suffix is the source tensor's lane domain, not additional unspecified selectors.
    pub prefix: Vec<LaneWriteSelector>,
}

/// Recover candidate transfer slices for every writable parameter resource.
///
/// `source` must name the tensor parameter whose shape defines the lane domain; `signature` and
/// `validation` must describe `function`. A recognized guarded lane parameter is required. Results
/// follow signature resource iteration order, then store visitor order, with identical `(binding,
/// prefix)` maps deduplicated. Resources without a source local, such as fault records, are
/// skipped. `Some(empty)` is also returned when a complete non-identity permutation of lane
/// coordinates is recognized: it proves that the write is not a contiguous lane slice. Callers
/// must preserve that distinction from `None` and choose a safe, unsplit path.
///
/// `None` means the function/domain/shape is unsupported, a writable parameter has no recognized
/// store, a call or construction may hide writes, or any visited store cannot be classified. It
/// refuses the whole result rather than returning an incomplete map. Callers must not reinterpret
/// failed recognition as whole-shape byte ownership. Callers with a map must still verify actual
/// suffix-shape equality and prefix bounds; no runtime bounds proof is produced here. Parameter
/// alias resolution follows local copies only. This function does not analyze helper bodies or
/// effects hidden in closure environments, and it does not diagnose an unsupported form.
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
        if resource.source_field().is_some() {
            return None;
        }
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
            // Classification precedes the target filter intentionally: an unrelated indexed store
            // that cannot be identified must not disappear from an otherwise accepted write map.
            let (target, None, index) = proof.addressed_tensor_target(place)? else {
                return None;
            };
            if target != local {
                continue;
            }
            found = true;
            let axes = if dims.len() == 1 {
                vec![(index.clone(), None)]
            } else {
                proof.coordinates(index, &dims)?
            };
            // A permutation still proves one writer per cell when the physical extents follow
            // that permutation, but it is not a contiguous lane slice. Return a present, empty
            // slice table so span planning refuses partitioning instead of guessing offsets.
            if prefix_len == 0 && domain.len() >= 2 {
                let expected = (0..domain.len())
                    .map(|axis| {
                        let mut coordinate = Sym::Lane;
                        for later in (axis + 1..domain.len()).rev() {
                            coordinate =
                                Sym::Div(Box::new(coordinate), Box::new(domain[later].clone()));
                        }
                        if axis > 0 {
                            coordinate =
                                Sym::Mod(Box::new(coordinate), Box::new(domain[axis].clone()));
                        }
                        coordinate
                    })
                    .collect::<Vec<_>>();
                let actual = axes
                    .iter()
                    .map(|(operand, _)| proof.eval_operand(operand, 0))
                    .collect::<Vec<_>>();
                if is_nonidentity_permutation(&actual, &expected) {
                    return Some(Vec::new());
                }
            }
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

/// Whether `actual` is a non-identity permutation of the complete lane-coordinate tuple.
fn is_nonidentity_permutation(actual: &[Sym], expected: &[Sym]) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    let mut seen = vec![false; expected.len()];
    let mut nonidentity = false;
    for (axis, coordinate) in actual.iter().enumerate() {
        let Some(domain_axis) = expected
            .iter()
            .position(|candidate| candidate == coordinate)
        else {
            return false;
        };
        if seen[domain_axis] {
            return false;
        }
        seen[domain_axis] = true;
        nonidentity |= axis != domain_axis;
    }
    nonidentity && seen.into_iter().all(|axis| axis)
}

/// Refuse explicit call/constructor effects involving a parameter or its local-copy aliases.
///
/// Calls are not inspected for purity: passing the whole tensor or receiving a result into it can
/// hide additional stores. Only explicit arguments and destinations are screened; indirect callee
/// values, captured environments, and constructor field operands are not inspected. Assignments
/// remain available for index analysis above rather than being classified as unknown here.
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

/// Follow single-definition copies within a depth budget of 64 to a constant or parameter.
///
/// Signed literal arithmetic is folded by the shared evaluator before copy recognition; a
/// nonnegative result becomes a `Constant`. Other computations and multiply written values are not
/// selectors. The final parameter lookup counts all non-lane parameters so host argument positions
/// agree. `None` includes negative constants, unsupported expressions, and over-depth chains.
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
