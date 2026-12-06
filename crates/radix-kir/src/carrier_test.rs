use super::*;
use crate::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope};
use crate::size::Size;
use crate::types::ScalarType;

#[test]
fn fold_result_counts_as_definition() {
    let result = VarId(1);
    let fold = Stmt::Fold(Fold {
        op: FoldOp::Sum,
        ty: ScalarType::I64,
        domain: Domain {
            count: Size::lit(4),
            index: VarId(0),
            elem: Box::new(Expr::Var(VarId(0))),
        },
        scope: FoldScope::Serial,
        order: FoldOrder::Target,
        result,
    });
    assert!(single_definitions(&vec![fold.clone()]).contains(&result));
    let block = vec![
        fold,
        Stmt::Assign {
            var: result,
            value: Expr::Var(VarId(0)),
        },
    ];
    assert!(!single_definitions(&block).contains(&result));
}

/// An `i64`-typed integer literal, as the KIR index tests build them.
fn int(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value,
    })
}

/// A proven index over nested additions with bounded non-negative siblings.
/// Every `Add` node is reachable through both the `Add` and the `Prefix` step
/// of its parent, so an unpruned walk doubles its work at every level: `2^depth`
/// visits for this left chain.
#[test]
fn nested_bounded_additions_visit_each_level_once() {
    let depth = 32_usize;
    let mut index = Expr::Var(VarId(0));
    for axis in 0..depth {
        index = Expr::arith(
            ArithOp::Add,
            index,
            Expr::ExtentOf {
                buffer: "b".into(),
                axis: u8::try_from(axis % 4).unwrap(),
            },
        );
    }
    let body = vec![Stmt::For {
        var: VarId(0),
        from: int(0),
        to: int(4),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::Let {
            var: VarId(1),
            value: index.clone(),
        }],
    }];
    let mut facts = Facts::analyze(&body, &[], None);
    let (sites, visits) = proven_index_wrap_sites_visits(&index, &mut facts);
    assert!(sites.is_empty(), "the fixture's whole offset is proven");
    assert!(
        visits <= 4 * (depth + 1),
        "{visits} visits for {depth} nested additions"
    );
}

/// A nested addition whose innermost term is only admitted through the `Add`
/// step: the sibling's range buys the `low` that keeps the offset above
/// `INDEX_LIMIT` across the subtraction, while the `Prefix` route keeps the
/// unchanged bounds and lands one below it. Dropping either route would change
/// the sites; the pruned walk returns both.
#[test]
fn nested_additions_keep_the_sites_each_step_admits() {
    // `MAX + low - high >= INDEX_LIMIT` holds for the `Add` step and fails for
    // the unchanged `Prefix` bound by exactly one.
    let high = i64::MAX as i128 - i128::from(INDEX_LIMIT) + 1;
    let big = 1_i128 << 40;
    // `a * b` is unproven (its range runs past `i64`) with a known
    // non-negative lower bound, so it is a recorded site.
    let product = Expr::arith(ArithOp::Mul, Expr::Var(VarId(0)), Expr::Var(VarId(1)));
    let mut index = Expr::arith(ArithOp::Sub, product, int(high));
    for _ in 0..3 {
        index = Expr::arith(ArithOp::Add, index, int(1));
    }
    let body = vec![Stmt::For {
        var: VarId(1),
        from: int(big),
        to: int(big + 4),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::For {
            var: VarId(0),
            from: int(big),
            to: int(big + 4),
            step: Size::lit(1),
            law: None,
            body: vec![Stmt::Let {
                var: VarId(2),
                value: index.clone(),
            }],
        }],
    }];
    let mut facts = Facts::analyze(&body, &[], None);
    assert_eq!(
        proven_index_wrap_sites(&index, &mut facts),
        vec![
            Vec::<usize>::new(),
            vec![0],
            vec![0, 0],
            vec![0, 0, 0],
            vec![0, 0, 0, 0],
        ],
        "the product is admitted only through the Add steps above it"
    );
}

#[test]
fn refused_mul_path_can_be_repaired_by_descendant_subtraction() {
    let max = i64::MAX as i128;
    let product = Expr::arith(ArithOp::Mul, Expr::Var(VarId(0)), Expr::Var(VarId(1)));
    let sub = Expr::arith(ArithOp::Sub, product, int(max));
    let add = Expr::arith(ArithOp::Add, sub, int(max));
    let add = Expr::arith(ArithOp::Add, add, int(max));
    let index = Expr::arith(ArithOp::Mul, add, int(1));
    let mut facts = Facts::analyze(&vec![], &[], None);
    let sites = proven_index_wrap_sites(&index, &mut facts);
    assert!(!sites.contains(&vec![0, 0, 0]));
    assert!(sites.contains(&vec![0, 0, 0, 0]), "{sites:?}");
}

#[test]
fn refused_guard_without_repair_stays_refused() {
    let max = i64::MAX as i128;
    let product = Expr::arith(ArithOp::Mul, Expr::Var(VarId(0)), Expr::Var(VarId(1)));
    let sub = Expr::arith(ArithOp::Sub, product, int(1));
    let add = Expr::arith(ArithOp::Add, sub, int(max));
    let add = Expr::arith(ArithOp::Add, add, int(max));
    let index = Expr::arith(ArithOp::Mul, add, int(1));
    let mut facts = Facts::analyze(&vec![], &[], None);
    let sites = proven_index_wrap_sites(&index, &mut facts);
    assert!(!sites.contains(&vec![0, 0, 0, 0]), "{sites:?}");
}

#[test]
fn nested_large_additions_prune_irreparable_paths() {
    let depth = 24;
    let mut index = Expr::Var(VarId(0));
    for axis in 0..depth {
        index = Expr::arith(
            ArithOp::Add,
            index,
            int(i64::MAX as i128 - (1_i128 << axis)),
        );
    }
    let body = vec![Stmt::For {
        var: VarId(0),
        from: int(0),
        to: int(4),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::Let {
            var: VarId(1),
            value: index.clone(),
        }],
    }];
    let mut facts = Facts::analyze(&body, &[], None);
    let (_, visits) = proven_index_wrap_sites_visits(&index, &mut facts);
    assert!(
        visits <= (depth + 1) * (depth + 1) * (depth + 1),
        "{visits} visits"
    );
}

/// The original unpruned traversal, used as an independent site-set oracle.
fn exhaustive_index_sites(index: &Expr, facts: &mut Facts) -> Vec<Vec<usize>> {
    fn visit(
        expr: &Expr,
        facts: &mut Facts,
        path: &mut Vec<CheckedPathStep>,
        children: &mut Vec<usize>,
        sites: &mut Vec<Vec<usize>>,
    ) {
        if matches!(
            expr,
            Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, ..)
        ) && checked_index_site_is_admitted(expr, facts, path, true)
            && !facts.proven_in(expr, i64::MIN as i128, i64::MAX as i128)
            && !sites.contains(children)
        {
            sites.push(children.clone());
        }
        let steps: Vec<(&Expr, usize, CheckedPathStep)> = match expr {
            Expr::Arith(ArithOp::Add, left, right) => {
                let mut steps = vec![];
                if let Some((low, high)) = bounded_range(facts, right) {
                    steps.push((left.as_ref(), 0, CheckedPathStep::Add { low, high }));
                }
                if let Some((low, high)) = bounded_range(facts, left) {
                    steps.push((right.as_ref(), 1, CheckedPathStep::Add { low, high }));
                }
                if non_negative_term(facts, left, right) {
                    steps.push((left.as_ref(), 0, CheckedPathStep::Prefix));
                }
                if non_negative_term(facts, right, left) {
                    steps.push((right.as_ref(), 1, CheckedPathStep::Prefix));
                }
                steps
            }
            Expr::Arith(ArithOp::Sub, left, right) => bounded_range(facts, right)
                .map(|(low, high)| vec![(left.as_ref(), 0, CheckedPathStep::Sub { low, high })])
                .unwrap_or_default(),
            Expr::Arith(ArithOp::Mul, left, right) => {
                let mut steps = vec![];
                if bounded_range(facts, right).is_some_and(|(low, _)| low >= 1) {
                    steps.push((left.as_ref(), 0, CheckedPathStep::Mul));
                }
                if bounded_range(facts, left).is_some_and(|(low, _)| low >= 1) {
                    steps.push((right.as_ref(), 1, CheckedPathStep::Mul));
                }
                steps
            }
            _ => vec![],
        };
        for (child, index, step) in steps {
            path.push(step);
            children.push(index);
            visit(child, facts, path, children, sites);
            children.pop();
            path.pop();
        }
    }
    let mut sites = vec![];
    visit(index, facts, &mut vec![], &mut vec![], &mut sites);
    sites
}

#[test]
fn pruned_walk_matches_exhaustive_guarded_paths() {
    let max = i64::MAX as i128;
    for sibling in [1, max / 2, max] {
        for subtract in [1, max / 2, max] {
            let product = Expr::arith(ArithOp::Mul, Expr::Var(VarId(0)), Expr::Var(VarId(1)));
            let mut index = Expr::arith(ArithOp::Sub, product, int(subtract));
            for _ in 0..6 {
                index = Expr::arith(ArithOp::Add, index, int(sibling));
            }
            index = Expr::arith(ArithOp::Mul, index, int(1));
            let big = 1_i128 << 40;
            let body = vec![Stmt::For {
                var: VarId(0),
                from: int(big),
                to: int(big + 4),
                step: Size::lit(1),
                law: None,
                body: vec![Stmt::For {
                    var: VarId(1),
                    from: int(big),
                    to: int(big + 4),
                    step: Size::lit(1),
                    law: None,
                    body: vec![Stmt::Let {
                        var: VarId(2),
                        value: index.clone(),
                    }],
                }],
            }];
            let mut facts = Facts::analyze(&body, &[], None);
            let mut expected = exhaustive_index_sites(&index, &mut facts);
            let mut actual = proven_index_wrap_sites(&index, &mut facts);
            expected.sort();
            actual.sort();
            assert_eq!(actual, expected, "sibling={sibling}, subtract={subtract}");
        }
    }
}

#[test]
fn prefix_guard_can_be_repaired_by_a_descendant() {
    let max = i64::MAX as i128;
    let mut path = vec![
        CheckedPathStep::Prefix,
        CheckedPathStep::Add {
            low: max,
            high: max,
        },
        CheckedPathStep::Add {
            low: max,
            high: max,
        },
    ];
    assert!(checked_path_state(&path).is_none());
    path.push(CheckedPathStep::Sub {
        low: max,
        high: max,
    });
    assert!(checked_path_state(&path).is_some());
}

#[test]
fn nested_additions_keep_prefix_only_product() {
    let max = i64::MAX as i128;
    let big = 1_i128 << 40;
    let product = Expr::arith(ArithOp::Mul, Expr::Var(VarId(0)), Expr::Var(VarId(1)));
    let mut index = product.clone();
    for _ in 0..3 {
        index = Expr::arith(ArithOp::Add, index, int(max));
    }
    let body = vec![Stmt::For {
        var: VarId(0),
        from: int(big),
        to: int(big + 4),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::For {
            var: VarId(1),
            from: int(big),
            to: int(big + 4),
            step: Size::lit(1),
            law: None,
            body: vec![Stmt::Let {
                var: VarId(2),
                value: index.clone(),
            }],
        }],
    }];
    let mut facts = Facts::analyze(&body, &[], None);
    let add_path = vec![
        CheckedPathStep::Add {
            low: max,
            high: max
        };
        3
    ];
    let prefix_path = vec![CheckedPathStep::Prefix; 3];
    assert!(!checked_index_site_is_admitted(
        &product, &mut facts, &add_path, true
    ));
    assert!(checked_index_site_is_admitted(
        &product,
        &mut facts,
        &prefix_path,
        true
    ));
    assert_eq!(
        proven_index_wrap_sites(&index, &mut facts),
        vec![vec![], vec![0], vec![0, 0], vec![0, 0, 0]]
    );
}

#[test]
fn nested_additions_repairable_guard_work() {
    let depth = 24;
    let max = i64::MAX as i128;
    let big = 1_i128 << 40;
    let product = Expr::arith(ArithOp::Mul, Expr::Var(VarId(0)), Expr::Var(VarId(1)));
    let large_subtrahend = Expr::arith(ArithOp::Mul, int(max), int(depth as i128));
    let mut index = Expr::arith(ArithOp::Sub, product, large_subtrahend);
    for axis in 0..depth {
        index = Expr::arith(ArithOp::Add, index, int(max - (1_i128 << axis)));
    }
    let body = vec![Stmt::For {
        var: VarId(0),
        from: int(big),
        to: int(big + 4),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::For {
            var: VarId(1),
            from: int(big),
            to: int(big + 4),
            step: Size::lit(1),
            law: None,
            body: vec![],
        }],
    }];
    let mut facts = Facts::analyze(&body, &[], None);
    let (sites, visits) = proven_index_wrap_sites_visits(&index, &mut facts);
    assert!(sites.contains(&vec![0; depth + 1]));
    assert!(
        visits <= (depth + 1) * (depth + 1) * (depth + 1),
        "visits {visits}"
    );
}

#[test]
fn admission_domains_match_checked_guard_and_overflow_steps() {
    fn admitted(path: &[CheckedPathStep], mut hi: i128, mut lo: i128) -> bool {
        for step in path.iter().rev() {
            let next = match *step {
                CheckedPathStep::Add { low, high } => hi.checked_add(low).zip(lo.checked_add(high)),
                CheckedPathStep::Sub { low, high } => hi.checked_sub(high).zip(lo.checked_sub(low)),
                CheckedPathStep::Mul | CheckedPathStep::Prefix if hi >= 0 && lo <= 0 => {
                    Some((hi, lo))
                }
                _ => None,
            };
            let Some((next_hi, next_lo)) = next else {
                return false;
            };
            hi = next_hi;
            lo = next_lo;
        }
        hi >= i128::from(INDEX_LIMIT) && lo <= -1
    }
    let steps = [
        CheckedPathStep::Prefix,
        CheckedPathStep::Mul,
        CheckedPathStep::Add { low: 1, high: 2 },
        CheckedPathStep::Sub { low: 1, high: 2 },
        CheckedPathStep::Add {
            low: i128::MAX,
            high: i128::MAX,
        },
        CheckedPathStep::Sub {
            low: i128::MAX,
            high: i128::MAX,
        },
        CheckedPathStep::Add {
            low: i128::MIN,
            high: i128::MIN,
        },
    ];
    let inputs = [
        i128::MIN,
        i128::MIN + 1,
        -2,
        -1,
        0,
        1,
        2,
        i128::from(INDEX_LIMIT),
        i128::MAX - 1,
        i128::MAX,
    ];
    for a in steps {
        for b in steps {
            let path = [a, b];
            let Some(summary) = PathSummary::new(&path) else {
                continue;
            };
            let domain = summary.admission_domain(DescendantDeltas { hi: None, lo: None });
            for hi in inputs {
                for lo in inputs {
                    let contains = domain.is_some_and(|d| {
                        d.hi_min <= hi && hi <= d.hi_max && d.lo_min <= lo && lo <= d.lo_max
                    });
                    assert_eq!(contains, admitted(&path, hi, lo));
                }
            }
        }
    }
}
