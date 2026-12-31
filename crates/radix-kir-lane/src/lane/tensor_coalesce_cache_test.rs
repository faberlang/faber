//! Shared lane operands must be proved once per binding. A chain of squares
//! `v_i = v_{i-1} * v_{i-1}` is linear in the source and exponential if each
//! use walks the earlier definition again.
use super::*;

const DEPTH: u32 = 20;

fn groups_of_shared_squares(float: bool, faulting_tail: bool) -> (Vec<Vec<Stmt>>, Expr) {
    let base = Expr::u32(0);
    let wide = VarId(1);
    let mut groups = Vec::new();
    for lane in 0..4 {
        let mut body = vec![Stmt::Let {
            var: wide,
            value: Expr::Load {
                from: Place::Buffer {
                    param: "in".to_owned(),
                    index: Box::new(base.clone()),
                },
                width: AccessWidth::W4,
                align: AlignFact::Bytes(16),
            },
        }];
        let extracted = VarId(2);
        body.push(Stmt::Let {
            var: extracted,
            value: Expr::Extract {
                vector: Box::new(Expr::Var(wide)),
                lane: lane as u8,
            },
        });
        let mut current = extracted;
        let steps = if faulting_tail { DEPTH + 1 } else { DEPTH };
        for step in 0..steps {
            let next = VarId(3 + step);
            // The tail of the integer chain is an exact multiply, which can
            // leave the carrier. Every earlier step wraps, which cannot.
            let op = if float || step < DEPTH {
                if float {
                    ArithOp::Mul
                } else {
                    ArithOp::WrapMul
                }
            } else {
                ArithOp::Mul
            };
            body.push(Stmt::Let {
                var: next,
                value: Expr::arith(op, Expr::Var(current), Expr::Var(current)),
            });
            current = next;
        }
        let index = if lane == 0 {
            base.clone()
        } else {
            Expr::arith(ArithOp::Add, base.clone(), Expr::u32(lane as u32))
        };
        body.push(Stmt::Store {
            target: Place::Buffer {
                param: "out".to_owned(),
                index: Box::new(index),
            },
            value: Expr::Var(current),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        });
        groups.push(body);
    }
    (groups, base)
}

fn wide_of(float: bool) -> (BTreeMap<String, Expr>, BTreeMap<String, bool>) {
    let mut reads = BTreeMap::new();
    reads.insert("in".to_owned(), Expr::Var(VarId(1)));
    let mut families = BTreeMap::new();
    families.insert("in".to_owned(), float);
    (reads, families)
}

fn store_shapes(groups: &[Vec<Stmt>]) -> Vec<(AccessWidth, Option<usize>)> {
    groups
        .iter()
        .flat_map(|group| group.iter())
        .filter_map(|stmt| match stmt {
            Stmt::Store { value, width, .. } => Some((
                *width,
                match value {
                    Expr::Pack { lanes } => Some(lanes.len()),
                    _ => None,
                },
            )),
            _ => None,
        })
        .collect()
}

#[test]
fn shared_lane_squares_are_proved_once_and_still_merge() {
    let (mut groups, base) = groups_of_shared_squares(true, false);
    let (reads, families) = wide_of(true);
    // One extract plus one square per level, in each of the four lanes.
    let definitions = 4 * (1 + DEPTH);
    super::reset_lane_definition_exams();
    super::coalesce_copy_stores(&mut groups, "out", &base, &reads, &families);
    assert_eq!(
        super::lane_definition_exams(),
        definitions,
        "each bound definition is examined once"
    );
    assert_eq!(
        store_shapes(&groups),
        vec![(AccessWidth::W4, Some(4))],
        "four float stores pack"
    );
}

#[test]
fn shared_unproven_integer_squares_stay_scalar() {
    let (mut groups, base) = groups_of_shared_squares(false, true);
    let (reads, families) = wide_of(false);
    // The first lane's exact multiply refuses the group, so later lanes are
    // not examined. That multiply's two uses of the shared chain must not
    // walk it again: one extract, each wrapping square, and the multiply.
    let definitions = 1 + DEPTH + 1;
    super::reset_lane_definition_exams();
    super::coalesce_copy_stores(&mut groups, "out", &base, &reads, &families);
    assert_eq!(
        super::lane_definition_exams(),
        definitions,
        "the refusing integer binding is not rewalked from both operands"
    );
    assert_eq!(
        store_shapes(&groups),
        vec![
            (AccessWidth::W1, None),
            (AccessWidth::W1, None),
            (AccessWidth::W1, None),
            (AccessWidth::W1, None),
        ],
        "an unproven integer lane stays four scalar stores"
    );
}
