#![cfg(feature = "private-tests")]
//! Mixed caught error unions at the MIR: a handler and a `capta` receive a
//! direct member or a proper source subunion through the failable-call error
//! edge, the validated MIR accepts the delivery, and an already-compatible
//! union carrier is written straight into its destination (no adaptors).

use super::return_shape_test::with_lowered_in;
use super::*;

/// One `TryCall` error edge: the callee, the type written on the edge, and the
/// operands assigned into another place from that edge's temporary on the error
/// successor.
#[derive(Debug)]
struct ErrorEdge {
    callee: String,
    place: MirPlace,
    edge_ty: MirType,
    /// `(destination, destination type)` for each assignment of the edge
    /// temporary on the error successor.
    forwards: Vec<(MirPlace, MirType)>,
}

fn place_ty(function: &MirFunction, place: &MirPlace) -> MirType {
    match &place.base {
        MirPlaceBase::Local(local) => {
            function
                .locals
                .iter()
                .find(|candidate| candidate.id == *local)
                .expect("declared local")
                .ty
        }
        MirPlaceBase::Temp(temp) => {
            function
                .temps
                .iter()
                .find(|candidate| candidate.id == *temp)
                .expect("declared temp")
                .ty
        }
    }
}

/// Collect every `TryCall` error edge in `function`, in block order.
fn error_edges(lowered: &LoweredMirUnit<'_>, function: &MirFunction) -> Vec<ErrorEdge> {
    let mut edges = Vec::new();
    for block in &function.blocks {
        let MirTerminatorKind::TryCall { callee, error_place, error_block, .. } = &block.terminator.kind else {
            continue;
        };
        let callee = match callee {
            MirCallee::Definition { source, .. } => lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|candidate| candidate.source == Some(*source))
                .and_then(|callee| callee.name)
                .map(|symbol| lowered.interner.resolve(symbol))
                .unwrap_or("?")
                .to_owned(),
            MirCallee::Function(id) => {
                let name = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|candidate| candidate.id == *id)
                    .and_then(|callee| callee.name)
                    .map(|symbol| lowered.interner.resolve(symbol))
                    .unwrap_or("?");
                name.to_owned()
            }
            other => format!("{other:?}"),
        };
        let edge_ty = place_ty(function, error_place);
        let successor = function
            .blocks
            .iter()
            .find(|candidate| candidate.id == *error_block)
            .expect("error successor block");
        let forwards = successor
            .statements
            .iter()
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Assign { place, value }
                    if matches!(&value.kind, MirValueKind::Operand(MirOperand::Temp(temp)) if MirPlace::temp(*temp) == *error_place) =>
                {
                    Some((place.clone(), place_ty(function, place)))
                }
                _ => None,
            })
            .collect();
        edges.push(ErrorEdge { callee, place: error_place.clone(), edge_ty, forwards });
    }
    edges
}

fn function<'a>(lowered: &'a LoweredMirUnit<'_>, name: &str) -> &'a MirFunction {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
        })
        .unwrap_or_else(|| panic!("missing lowered function {name}"))
}

fn edge<'a>(edges: &'a [ErrorEdge], callee: &str) -> &'a ErrorEdge {
    edges
        .iter()
        .find(|edge| edge.callee == callee)
        .unwrap_or_else(|| panic!("no error edge for {callee}: {edges:?}"))
}

const PRODUCERS: &str = "
functio cadit_textum() → signatus ⇥ textus {
    iace \"x\"
}

functio cadit_indicem() → signatus ⇥ IndexFault {
    iace finge IndexFault.NegativeIndex
}

functio cadit_aliud() → signatus ⇥ textus ∪ IndexFault {
    iace \"y\"
}

functio cadit_numerum() → signatus ⇥ numerus {
    iace 7
}
";

/// The type of the error value each called producer writes, in edge order.
fn producer_error_types<'a>(lowered: &LoweredMirUnit<'_>, edges: &'a [ErrorEdge]) -> Vec<(&'a str, MirType)> {
    edges
        .iter()
        .map(|edge| {
            (
                edge.callee.as_str(),
                function(lowered, &edge.callee)
                    .error_ty
                    .expect("failable producer"),
            )
        })
        .collect()
}

/// A handler collecting a family, an ordinary error and a proper subunion
/// receives each producer in its own representation on the edge, then forwards
/// it into the catch's union slot; the validated MIR accepts every edge.
#[test]
fn mixed_family_caught_errors_source_subunion_injects_on_the_error_edge() {
    let source = format!(
        "{PRODUCERS}\n{}\n",
        r#"
functio f() → signatus {
    fac {
        si verum {
            redde cadit_textum()
        }
        si verum {
            redde cadit_indicem()
        }
        si verum {
            redde cadit_numerum()
        }
        redde cadit_aliud()
    } cape err {
        redde 0
    }
}
"#
    );
    with_lowered_in("la", &source, |lowered| {
        let f = function(lowered, "f");
        let errors = error_edges(lowered, f);
        assert_eq!(errors.len(), 4, "one edge per producer: {errors:?}");
        let producer_tys = producer_error_types(lowered, &errors);
        let called: Vec<&str> = errors.iter().map(|edge| edge.callee.as_str()).collect();
        assert_eq!(called, ["cadit_textum", "cadit_indicem", "cadit_numerum", "cadit_aliud"]);
        let mut slots = Vec::new();
        for (name, producer_ty) in &producer_tys {
            let edge = edge(&errors, name);
            assert!(
                edge.edge_ty == *producer_ty,
                "{name} must write its own type on the edge, got {edge:?}"
            );
            let [(slot, slot_ty)] = &edge.forwards[..] else {
                panic!("{name} must forward its edge temporary into the catch slot once: {edge:?}");
            };
            assert!(
                *slot_ty != *producer_ty,
                "{name} lands in a wider catch slot, not a same-type copy"
            );
            slots.push(slot.clone());
        }
        assert!(
            slots.iter().all(|slot| *slot == slots[0]),
            "every producer shares one catch slot: {slots:?}"
        );
        let [(_, textus)] = producer_tys[..1] else { panic!() };
        let subunion = edge(&errors, "cadit_aliud").edge_ty;
        assert_ne!(subunion, textus, "the source subunion keeps its own identity on the edge");
    })
    .expect("mixed subunion catch lowers and validates");
}

/// When the catch's union is exactly the producer's union, the `TryCall` writes
/// straight into the handler slot: no edge temporary is forwarded, so the
/// compatible carrier is not wrapped a second time.
#[test]
fn mixed_family_caught_errors_compatible_union_is_not_adapted() {
    let source = format!(
        "{PRODUCERS}\n{}\n",
        r#"
functio f() → signatus {
    fac {
        si verum {
            redde cadit_textum()
        }
        redde cadit_aliud()
    } cape err {
        redde 0
    }
}
"#
    );
    with_lowered_in("la", &source, |lowered| {
        let errors = error_edges(lowered, function(lowered, "f"));
        assert_eq!(errors.len(), 2, "{errors:?}");
        let subunion = function(lowered, "cadit_aliud")
            .error_ty
            .expect("failable producer");
        let compatible = edge(&errors, "cadit_aliud");
        assert!(
            compatible.forwards.is_empty(),
            "a compatible union is not adapted: {compatible:?}"
        );
        assert!(
            compatible.edge_ty == subunion,
            "the TryCall writes the compatible union straight into the handler slot: {compatible:?}"
        );
        assert_eq!(
            edge(&errors, "cadit_textum").forwards.len(),
            1,
            "a direct member still needs its injection"
        );
    })
    .expect("compatible union catch lowers and validates");
}

/// `capta` delivers a direct member and a proper source subunion into the same
/// `trapped<R, T>` thrown slot: each edge writes the producer's representation
/// and the thrown construction consumes that temporary directly.
#[test]
fn mixed_family_caught_errors_capta_subset_injection() {
    let source = format!(
        "{PRODUCERS}\n{}\n",
        r#"
functio f() → signatus {
    sit _ r ← capta {
        si verum {
            redde cadit_textum()
        }
        si verum {
            redde cadit_indicem()
        }
        redde cadit_aliud()
    }
    nota r
    redde 0
}
"#
    );
    with_lowered_in("la", &source, |lowered| {
        let f = function(lowered, "f");
        let errors = error_edges(lowered, f);
        assert_eq!(errors.len(), 3, "{errors:?}");
        let thrown: Vec<_> = f
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Construct { aggregate, .. }
                    if matches!(aggregate.kind, MirAggregateKind::EnumVariant(_)) =>
                {
                    Some(aggregate.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(thrown.len(), 3, "one thrown construction per producer");
        for (name, producer_ty) in producer_error_types(lowered, &errors) {
            let edge = edge(&errors, &name);
            assert!(edge.edge_ty == producer_ty, "{name} writes its own type on the edge: {edge:?}");
            assert!(edge.forwards.is_empty(), "{name} needs no slot forward: {edge:?}");
            let MirPlaceBase::Temp(temp) = edge.place.base else {
                panic!("{name} must write a temporary: {edge:?}");
            };
            let consumes = thrown.iter().any(|aggregate| {
                let MirAggregateFields::Named(fields) = &aggregate.fields else {
                    return false;
                };
                fields
                    .iter()
                    .any(|field| field.value == MirOperand::Temp(temp))
                    && aggregate.ty == thrown[0].ty
            });
            assert!(consumes, "{name}'s edge temporary must feed the thrown slot directly: {edge:?}");
        }
    })
    .expect("capta subset injection lowers and validates");
}
