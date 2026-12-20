pub struct SubCounters {
    pub ops: u32,
    pub labels: u32,
}

pub struct EmitterState {
    pub indent: u32,
    pub emitted_lines: u32,
    pub acc: u64,
    pub sub: SubCounters,
}

pub fn bump_sub(sub: &mut SubCounters, delta: u32) {
    sub.ops = sub.ops.wrapping_add(delta);
    sub.labels = sub.labels.wrapping_add(1);
}

impl EmitterState {
    pub fn new() -> EmitterState {
        EmitterState {
            indent: 0,
            emitted_lines: 0,
            acc: 0,
            sub: SubCounters { ops: 0, labels: 0 },
        }
    }

    pub fn depth(&self) -> u32 {
        self.indent
    }

    pub fn summary(&self) -> u64 {
        self.acc
            .wrapping_add((self.emitted_lines as u64).wrapping_mul(100))
            .wrapping_add((self.indent as u64).wrapping_mul(1000))
            .wrapping_add((self.sub.ops as u64).wrapping_mul(10))
            .wrapping_add(self.sub.labels as u64)
    }

    pub fn indent(&mut self) {
        self.indent = self.indent.wrapping_add(1);
    }

    pub fn dedent(&mut self) {
        if self.indent > 0 {
            self.indent = self.indent.wrapping_sub(1);
        }
    }

    pub fn add_acc(&mut self, weight: u64) {
        let scaled = weight.wrapping_mul((self.indent.wrapping_add(1)) as u64);
        self.acc = self.acc.wrapping_add(scaled);
    }

    pub fn emit_op(&mut self, weight: u64) {
        self.add_acc(weight);
        self.emitted_lines = self.emitted_lines.wrapping_add(1);
        bump_sub(&mut self.sub, 1);
    }
}

pub fn run_emitter(steps: u32, weight: u64) -> u64 {
    let mut st = EmitterState::new();
    st.indent();
    let mut i: u32 = 0;
    while i < steps {
        st.emit_op(weight.wrapping_add(i as u64));
        if i == 1 {
            st.indent();
        }
        i = i.wrapping_add(1);
    }
    st.dedent();
    let d = st.depth() as u64;
    st.summary().wrapping_add(d.wrapping_mul(7))
}

pub fn escape_mut(s: &mut EmitterState) -> &mut u32 {
    &mut s.indent
}

pub struct Holder<'a> {
    pub target: &'a mut u32,
}

pub fn use_holder(s: &mut EmitterState) -> u32 {
    let h = Holder { target: &mut s.indent };
    *h.target
}

pub fn mutate_then_overflow(s: &mut EmitterState, x: u32) -> u32 {
    s.indent = s.indent.wrapping_add(1);
    x + 1
}
