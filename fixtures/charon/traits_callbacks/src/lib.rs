pub trait Emit {
    fn line(&mut self, text: impl AsRef<str>);
    fn rd(&mut self) -> String;
    fn r(&mut self) -> String;
    fn p(&mut self) -> String;
}

pub struct Asm {
    pub buf: String,
    pub next_r: i32,
    pub next_p: i32,
}

impl Asm {
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            next_r: 0,
            next_p: 0,
        }
    }
}

fn reg_name(prefix: &str, id: i32) -> String {
    let mut s = String::from(prefix);
    s.push((b'0' + (id as u8)) as char);
    s
}

impl Emit for Asm {
    fn line(&mut self, text: impl AsRef<str>) {
        self.buf.push_str(text.as_ref());
        self.buf.push('\n');
    }

    fn rd(&mut self) -> String {
        let id = self.next_r;
        self.next_r += 1;
        reg_name("%rd", id)
    }

    fn r(&mut self) -> String {
        let id = self.next_r;
        self.next_r += 1;
        reg_name("%r", id)
    }

    fn p(&mut self) -> String {
        let id = self.next_p;
        self.next_p += 1;
        reg_name("%p", id)
    }
}

pub struct KernelEmit {
    pub buf: String,
    pub count: i32,
}

impl KernelEmit {
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            count: 0,
        }
    }
}

impl Emit for KernelEmit {
    fn line(&mut self, text: impl AsRef<str>) {
        self.buf.push_str("  ");
        self.buf.push_str(text.as_ref());
        self.buf.push('\n');
    }

    fn rd(&mut self) -> String {
        let id = self.count;
        self.count += 1;
        reg_name("%krd", id)
    }

    fn r(&mut self) -> String {
        let id = self.count;
        self.count += 1;
        reg_name("%kr", id)
    }

    fn p(&mut self) -> String {
        let id = self.count;
        self.count += 1;
        reg_name("%kp", id)
    }
}

pub fn emit_negate<E: Emit>(e: &mut E, src: &str) -> String {
    let dst = e.rd();
    let p = e.p();
    e.line(src);
    e.line(&p);
    dst
}

pub fn emit_pair(e: &mut impl Emit, tag: &str) -> String {
    let a = e.r();
    e.line(tag);
    e.line(&a);
    a
}

pub fn run_emit_negate() -> (String, String, String, String) {
    let mut asm = Asm::new();
    let d1 = emit_negate(&mut asm, "neg");
    let mut ke = KernelEmit::new();
    let d2 = emit_negate(&mut ke, "neg");
    (d1, asm.buf, d2, ke.buf)
}

pub fn run_emit_pair() -> (String, String, String, String) {
    let mut asm = Asm::new();
    let a1 = emit_pair(&mut asm, "pair");
    let mut ke = KernelEmit::new();
    let a2 = emit_pair(&mut ke, "pair");
    (a1, asm.buf, a2, ke.buf)
}

pub fn wrap_as_ref(s: impl AsRef<str>) -> String {
    format!("[{}]", s.as_ref())
}

pub fn wrap_into_string(s: impl Into<String>) -> String {
    let mut out = s.into();
    out.push('!');
    out
}

pub fn run_convert_helpers() -> String {
    let a = wrap_as_ref("hi");
    let owned = String::from("yo");
    let b = wrap_as_ref(owned);
    let c = wrap_into_string("go");
    let owned2 = String::from("ok");
    let d = wrap_into_string(owned2);
    format!("{}|{}|{}|{}", a, b, c, d)
}

pub fn lower_with_callbacks(
    n: i32,
    fresh: &mut dyn FnMut(i32) -> i32,
    label: &mut dyn FnMut() -> String,
    line: &mut dyn FnMut(String),
) -> i32 {
    let mut total = 0;
    let mut i = 0;
    while i < n {
        let v = fresh(i);
        let lbl = label();
        line(format!("{}:v{}", lbl, v));
        total += v;
        i += 1;
    }
    total
}

pub fn run_callbacks(n: i32) -> String {
    let mut next_id = 10;
    let mut lbl_id = 0;
    let mut log = String::new();
    let mut fresh = |kind: i32| -> i32 {
        let id = next_id + kind;
        next_id += 2;
        id
    };
    let mut label = || -> String {
        let cur = lbl_id;
        lbl_id += 1;
        format!("L{}", cur)
    };
    let mut line = |s: String| {
        log.push_str(&s);
        log.push(';');
    };
    let total = lower_with_callbacks(n, &mut fresh, &mut label, &mut line);
    format!("{}|{}", total, log)
}

pub struct Builder {
    pub out: String,
    pub depth: i32,
}

impl Builder {
    pub fn new() -> Self {
        Self {
            out: String::new(),
            depth: 0,
        }
    }

    pub fn guarded<T>(&mut self, cond: bool, body: impl FnOnce(&mut Self) -> T) -> T {
        self.depth += 1;
        if cond {
            self.out.push_str("{");
        } else {
            self.out.push_str("(");
        }
        let res = body(self);
        if cond {
            self.out.push_str("}");
        } else {
            self.out.push_str(")");
        }
        self.depth -= 1;
        res
    }
}

pub fn run_guarded(flag: bool) -> String {
    let mut b = Builder::new();
    let tag = if flag { "T" } else { "F" };
    let v = b.guarded(flag, |inner| {
        inner.out.push_str(tag);
        inner.depth * 10
    });
    format!("{}|{}|{}", v, b.depth, b.out)
}

pub trait DynSink {
    fn value(&self) -> i32;
}

pub struct SinkImpl {
    pub v: i32,
}

impl DynSink for SinkImpl {
    fn value(&self) -> i32 {
        self.v
    }
}

pub struct BoxedHolder {
    pub inner: Box<dyn DynSink>,
}

pub fn escape_box_dyn(v: i32) -> Box<dyn DynSink> {
    Box::new(SinkImpl { v })
}

pub fn use_dyn_holder(h: BoxedHolder) -> i32 {
    h.inner.value()
}

pub fn escape_ref_dyn(s: &SinkImpl) -> &dyn DynSink {
    s
}
