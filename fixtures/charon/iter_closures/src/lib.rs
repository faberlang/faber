use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub id: i64,
    pub score: i64,
}

// --- Positive functions: non-escaping read-only captures + standard iterator combinators ---

pub fn has_item_id(items: &[Item], target: i64) -> bool {
    items.iter().any(|x| x.id == target)
}

pub fn all_above_min(items: &[i64], min_val: i64) -> bool {
    items.iter().all(|x| *x >= min_val)
}

pub fn find_first_above(items: &[Item], threshold: i64) -> Option<i64> {
    items.iter().find(|x| x.score > threshold).map(|x| x.id)
}

pub fn scale_and_filter_collect(items: Vec<i64>, factor: i64, bias: i64, min_out: i64) -> Vec<i64> {
    items
        .into_iter()
        .map(|x| x * factor + bias)
        .filter(|y| *y >= min_out)
        .collect()
}

pub fn zip_enum_weighted_collect(lhs: &[i64], rhs: &[i64], weight: i64) -> Vec<i64> {
    lhs.iter()
        .zip(rhs.iter())
        .enumerate()
        .map(|(idx, (a, b))| (idx as i64) + (*a + *b) * weight)
        .collect()
}

pub fn btree_map_filter_keys(entries: &BTreeMap<i64, i64>, min_val: i64) -> Vec<i64> {
    entries
        .iter()
        .filter(|(_k, v)| **v >= min_val)
        .map(|(k, _v)| *k)
        .collect()
}

pub fn btree_set_scale_collect(items: &BTreeSet<i64>, offset: i64) -> Vec<i64> {
    items.iter().map(|x| *x + offset).collect()
}

pub fn chain_readonly_capture(items: &[Item], min_id: i64, bonus: i64) -> i64 {
    let scaled: Vec<i64> = items
        .iter()
        .filter(|x| x.id >= min_id)
        .map(|x| x.score + bonus)
        .collect();
    if scaled.iter().any(|v| *v > 100) {
        scaled.len() as i64
    } else {
        0
    }
}

// --- Negative controls: must fail closed with explicit diagnostic reasons ---

pub fn neg_escaping_return(target: i64) -> impl Fn(i64) -> bool {
    move |x| x == target
}

pub struct ClosureHolder<F> {
    pub cb: F,
}

pub fn neg_stored_closure(target: i64) -> ClosureHolder<impl Fn(i64) -> bool> {
    ClosureHolder {
        cb: move |x| x == target,
    }
}

pub fn neg_mut_capture(items: &[i64]) -> i64 {
    let mut total = 0i64;
    let mut add = |x: i64| {
        total += x;
    };
    for x in items {
        add(*x);
    }
    total
}

pub fn neg_escaping_mut_capture<'a>(acc: &'a mut i64) -> impl FnMut(i64) -> i64 + 'a {
    move |v| {
        *acc += v;
        *acc
    }
}

pub fn neg_dyn_fn(items: &[i64], pred: &dyn Fn(i64) -> bool) -> bool {
    items.iter().any(|x| pred(*x))
}

pub fn neg_fn_ptr(x: i64, f: fn(i64) -> i64) -> i64 {
    f(x)
}

pub fn neg_hash_map_iter(entries: &HashMap<i64, i64>, min_val: i64) -> Vec<i64> {
    entries
        .iter()
        .filter(|(_k, v)| **v >= min_val)
        .map(|(k, _v)| *k)
        .collect()
}

pub fn neg_hash_set_iter(items: &HashSet<i64>, offset: i64) -> Vec<i64> {
    items.iter().map(|x| *x + offset).collect()
}
