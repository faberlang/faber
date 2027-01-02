use super::*;
use radix_kir::param::AlignFact;
use radix_kir::types::AccessWidth;

fn load(index: Expr) -> Expr {
    Expr::Load {
        from: Place::Buffer {
            param: "input".into(),
            index: Box::new(index),
        },
        width: AccessWidth::W1,
        align: AlignFact::Element,
    }
}

#[test]
fn expands_aliases_at_definition_and_keeps_counter() {
    let counter = VarId(1);
    let mut env = Env::new();
    env.insert(VarId(2), Expr::u32(3));
    let captured = expand(&load(Expr::var(VarId(2))), &env, Some(counter)).unwrap();
    env.insert(VarId(2), Expr::u32(4));
    let indexed = expand(&load(Expr::var(counter)), &env, Some(counter)).unwrap();
    let sum = Expr::arith(ArithOp::Add, captured.clone(), indexed.clone());
    let mut terms = Vec::new();
    flatten(sum, counter, &mut terms).unwrap();
    assert_eq!(terms, vec![captured, indexed]);
    assert_ne!(terms[0], load(Expr::u32(4)));
}

#[test]
fn rejects_unknown_index_variables_and_nonload_terms() {
    let mut terms = Vec::new();
    assert!(flatten(load(Expr::var(VarId(3))), VarId(1), &mut terms).is_none());
    assert!(flatten(Expr::u32(7), VarId(1), &mut terms).is_none());
}

#[test]
fn part_lookup_checks_equality_after_hash_collision() {
    let one = Expr::u32(1);
    let two = Expr::u32(2);
    assert_eq!(fingerprint(&one), fingerprint(&two));
    let mut parts = Parts::default();
    parts.gather(&one);
    assert!(parts.contains(&one));
    assert!(!parts.contains(&two));
}

#[test]
fn entry_interval_rejects_a_mixed_branch() {
    let state = EntryState {
        start: "start",
        max_start: 10,
        values: HashMap::new(),
        loops: 0,
        stores: 0,
        output_index: None,
        accumulator: VarId(0),
    };
    let test = |limit| {
        Expr::compare(
            CompareOp::Gt,
            Expr::ScalarOf("start".into()),
            Expr::u32(limit),
        )
    };
    assert!(matches!(
        entry_value(&test(10), &state),
        Some(EntryValue::Bool(false))
    ));
    assert!(entry_value(&test(9), &state).is_none());
}
