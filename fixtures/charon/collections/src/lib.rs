use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub fn str_ops(a: &str, c: char) {
    let mut s = String::new();
    s.push(c);
    s.push_str(a);
    let _ = s.len();
    let _ = s.is_empty();
    let _ = s.as_str().starts_with(a);
    let _ = s.as_str().ends_with(a);
    let _ = s.as_str().contains(a);
    let _ = s.as_str().replace(a, a);
    let _ = s.as_str().trim();
    let _ = s.as_str().split(c);
}

pub fn vec_ops(s: &[i64], w: &[&str], i: usize) -> i64 {
    let mut v = Vec::new();
    v.push(0i64);
    let _ = v.pop();
    v.extend(s);
    let _ = v.len();
    let _ = v.is_empty();
    let _ = v.get(i);
    let _ = v.contains(&0);
    let _ = w.join(",");
    v[i]
}

pub fn map_ops(k: String, q: &str, v: i64) {
    let mut bm = BTreeMap::new();
    bm.insert(k, v);
    let _ = bm.contains_key(q);
    let _ = bm.get(q);
    let _ = bm.keys();
    let _ = bm.remove(q);
    let _ = bm.len();
}

pub fn hmap_ops(k: String, q: &str, v: i64) {
    let mut hm = HashMap::new();
    hm.insert(k, v);
    let _ = hm.contains_key(q);
    let _ = hm.get(q);
    let _ = hm.remove(q);
    let _ = hm.len();
}

pub fn set_ops(k: String, q: &str) {
    let mut bs = BTreeSet::new();
    bs.insert(k);
    let _ = bs.contains(q);
    let _ = bs.iter();
    let _ = bs.remove(q);
    let _ = bs.len();
}

pub fn hset_ops(k: String, q: &str) {
    let mut hs = HashSet::new();
    hs.insert(k);
    let _ = hs.contains(q);
    let _ = hs.remove(q);
    let _ = hs.len();
}

pub fn box_ops(x: i64) -> i64 {
    *Box::new(x)
}
