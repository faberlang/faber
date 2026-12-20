use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub fn btree_map_ops(k: String, q: &str, v: i64) {
    let mut bm = BTreeMap::new();
    bm.insert(k, v);
    let _ = bm.contains_key(q);
    let _ = bm.get(q);
    let _ = bm.keys();
    let _ = bm.values();
    let _ = bm.remove(q);
    let _ = bm.len();
}

pub fn btree_set_ops(k: String, q: &str) {
    let mut bs = BTreeSet::new();
    bs.insert(k);
    let _ = bs.contains(q);
    let _ = bs.iter();
    let _ = bs.remove(q);
    let _ = bs.len();
}

pub fn hash_ops(k: String, q: &str, v: i64) {
    let mut hm = HashMap::new();
    hm.insert(k.clone(), v);
    let _ = hm.contains_key(q);
    let _ = hm.get(q);
    let _ = hm.remove(q);
    let _ = hm.len();
    let mut hs = HashSet::new();
    hs.insert(k);
    let _ = hs.contains(q);
    let _ = hs.remove(q);
    let _ = hs.len();
}

pub fn box_ops(x: i64) -> i64 {
    *Box::new(x)
}

pub fn float_bit_ops(x: f32, y: f32) -> (u32, f32, [u8; 4], [u8; 4], f32, f32, f32) {
    let bits = x.to_bits();
    let round = f32::from_bits(bits);
    let be = x.to_be_bytes();
    let le = x.to_le_bytes();
    let cs = x.copysign(y);
    let mn = x.min(y);
    let mx = x.max(y);
    (bits, round, be, le, cs, mn, mx)
}

pub fn mem_ops(a: &mut i32, b: &mut i32) -> (i32, i32) {
    let old = core::mem::replace(a, 99);
    let taken = core::mem::take(b);
    core::mem::swap(a, b);
    (old, taken)
}

pub fn str_iter_ops(s: &str) {
    let _ = s.chars();
    let _ = s.bytes();
}
