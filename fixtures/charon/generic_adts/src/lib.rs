use std::collections::{BTreeMap, BTreeSet};

pub type VarId = u32;
pub type Interval = (Option<i128>, Option<i128>);

pub struct MemoTable<T> {
    pub entries: BTreeMap<VarId, T>,
    pub open: BTreeSet<VarId>,
}

impl<T> Default for MemoTable<T> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            open: BTreeSet::new(),
        }
    }
}

impl<T> MemoTable<T> {
    pub fn mark_open(&mut self, var: VarId) -> bool {
        self.open.insert(var)
    }

    pub fn is_open(&self, var: &VarId) -> bool {
        self.open.contains(var)
    }

    pub fn put(&mut self, var: VarId, val: T) {
        self.entries.insert(var, val);
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn clear_entries(&mut self) {
        self.entries.clear();
    }
}

#[derive(Default)]
pub struct BaseCache {
    pub bounds: MemoTable<Option<u128>>,
    pub ranges: MemoTable<Interval>,
}

impl BaseCache {
    pub fn clear_results(&mut self) {
        self.bounds.clear_entries();
        self.ranges.clear_entries();
    }
}

pub fn run_memo_cache(seed: u64) -> u64 {
    let mut cache: BaseCache = BaseCache::default();
    let v0: VarId = (seed as u32) + 1;
    let v1: VarId = v0 + 1;

    let inserted_first = cache.bounds.mark_open(v0);
    let inserted_dup = cache.bounds.mark_open(v0);
    cache.bounds.put(v0, Some((seed as u128) * 100));
    cache.bounds.put(v1, None);

    let lo: i128 = -((seed as i128) + 5);
    let hi: i128 = (seed as i128) * 10 + 7;
    cache.ranges.put(v0, (Some(lo), Some(hi)));
    cache.ranges.put(v1, (None, Some(hi)));

    let b_len = cache.bounds.entry_count() as u64;
    let r_len = cache.ranges.entry_count() as u64;
    let open_hit = if cache.bounds.is_open(&v0) { 1u64 } else { 0u64 };
    let open_miss = if cache.bounds.is_open(&v1) { 1u64 } else { 0u64 };
    let ins_bits = (if inserted_first { 10u64 } else { 0u64 })
        + (if inserted_dup { 1u64 } else { 0u64 });

    let b_val: u64 = match cache.bounds.entries.get(&v0) {
        Some(Some(x)) => (*x & 0xffff_ffff) as u64,
        Some(None) => 999,
        None => 888,
    };

    let r_span: u64 = match cache.ranges.entries.get(&v0) {
        Some((Some(a), Some(b))) => (*b - *a) as u64,
        _ => 0,
    };

    cache.clear_results();
    let cleared = (cache.bounds.entry_count() + cache.ranges.entry_count()) as u64;

    b_len * 100000 + r_len * 10000 + open_hit * 1000 + open_miss * 100 + ins_bits + b_val + r_span + cleared
}

pub struct Guard<E> {
    pub expr: E,
    pub lo: i64,
    pub hi: i64,
}

pub struct FlowEntry<T, V> {
    pub value: T,
    pub deps: BTreeSet<V>,
}

pub struct FlowFacts<V, E> {
    pub guards: Vec<FlowEntry<Guard<E>, V>>,
    pub pinned: BTreeMap<V, E>,
}

impl<V, E> Default for FlowFacts<V, E> {
    fn default() -> Self {
        Self {
            guards: Vec::new(),
            pinned: BTreeMap::new(),
        }
    }
}

pub struct FlowSnapshot(pub FlowFacts<u32, i64>);

pub struct State<A, B, C> {
    pub map: BTreeMap<A, B>,
    pub log: Vec<C>,
}

impl<A, B, C> State<A, B, C> {
    pub fn empty() -> Self {
        Self {
            map: BTreeMap::new(),
            log: Vec::new(),
        }
    }

    pub fn push_log(&mut self, item: C) {
        self.log.push(item);
    }
}

pub fn run_nested_flow(x: i64) -> i64 {
    let mut facts: FlowFacts<u32, i64> = FlowFacts::default();
    let mut deps: BTreeSet<u32> = BTreeSet::new();
    deps.insert(1);
    deps.insert(3);
    facts.guards.push(FlowEntry {
        value: Guard {
            expr: x + 10,
            lo: 0,
            hi: x + 20,
        },
        deps,
    });
    facts.pinned.insert(7, x * 3);

    let snap = FlowSnapshot(facts);
    let g = &snap.0.guards[0];
    let guard_sum = g.value.expr + g.value.hi - g.value.lo + (g.deps.len() as i64);
    let pinned_val = match snap.0.pinned.get(&7) {
        Some(v) => *v,
        None => -1,
    };

    let mut st: State<u32, i64, bool> = State::empty();
    st.map.insert(2, x + 5);
    st.push_log(guard_sum > 0);
    st.push_log(pinned_val > 0);

    let mval = match st.map.get(&2) {
        Some(v) => *v,
        None => 0,
    };
    let mut log_score: i64 = 0;
    for flag in &st.log {
        if *flag {
            log_score += 1;
        }
    }

    guard_sum + pinned_val + mval + log_score
}

pub enum Either<L, R> {
    Left(L),
    Right(R),
}

pub enum Node<T> {
    Leaf(T),
    Branch(Box<Node<T>>, Box<Node<T>>),
}

fn eval_either(e: Either<i64, u32>) -> i64 {
    match e {
        Either::Left(v) => v * 2 + 1,
        Either::Right(u) => (u as i64) * 3,
    }
}

fn sum_node(n: &Node<i64>) -> i64 {
    match n {
        Node::Leaf(v) => *v,
        Node::Branch(l, r) => sum_node(l) + sum_node(r),
    }
}

pub fn run_generic_enums(a: i64, b: u32) -> i64 {
    let e1: Either<i64, u32> = Either::Left(a);
    let e2: Either<i64, u32> = Either::Right(b);
    let tree: Node<i64> = Node::Branch(
        Box::new(Node::Leaf(a)),
        Box::new(Node::Branch(
            Box::new(Node::Leaf(a + 2)),
            Box::new(Node::Leaf(b as i64)),
        )),
    );
    eval_either(e1) + eval_either(e2) + sum_node(&tree)
}

pub fn bad_uninst<T>(table: &MemoTable<T>) -> usize {
    table.open.len()
}
