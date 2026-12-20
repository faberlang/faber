use std::fs;
use std::path::{Path, PathBuf};

use radix_kir::decimal::DecimalRounding;
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{
    ArithOp, AtomicOp, DecimalOp, Expr, MathFn, Rounding, SerialLaw, Stmt, StorePolicy, UnaryOp,
    VarId, adjacent_sincos,
};
use radix_kir::lane_expr::pointwise_extremum;
use radix_kir::param::BoundParam;
use radix_kir::printer::kernel_stages_only;
use radix_kir::range::block_exits_arm;
use radix_kir::semantics::{f32_to_f16, f64_to_f32};
use radix_kir::types::{AccessWidth, ScalarType, VectorWidth};
use radix_kir::{Program, StageWork};
use serde_json::{Map, Value};

#[derive(Clone)]
struct SexpParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

#[derive(Debug)]
enum Sexp {
    Atom(String),
    Str(String),
    List(Vec<Sexp>),
}

impl<'a> SexpParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.pos += 1; // opening quote
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => return Err(format!("unsupported escape \\{}", esc as char)),
                }
            } else {
                out.push(b as char);
            }
        }
        Err("unterminated string".into())
    }

    fn parse_atom(&mut self) -> String {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() || b == b'(' || b == b')' {
                break;
            }
            self.pos += 1;
        }
        String::from_utf8_lossy(&self.bytes[start..self.pos]).into_owned()
    }

    fn parse_node(&mut self) -> Result<Sexp, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err("unexpected EOF".into());
        }
        match self.bytes[self.pos] {
            b'(' => {
                self.pos += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        return Err("unclosed list".into());
                    }
                    if self.bytes[self.pos] == b')' {
                        self.pos += 1;
                        return Ok(Sexp::List(items));
                    }
                    items.push(self.parse_node()?);
                }
            }
            b'"' => Ok(Sexp::Str(self.parse_str()?)),
            _ => Ok(Sexp::Atom(self.parse_atom())),
        }
    }
}

fn sexp_to_json(node: &Sexp) -> Result<Value, String> {
    let Sexp::List(items) = node else {
        return Err("expected tagged list".into());
    };
    let Some(Sexp::Atom(tag)) = items.first() else {
        return Err("expected atom tag".into());
    };
    match tag.as_str() {
        "object" => {
            let mut m = Map::new();
            for entry in &items[1..] {
                let Sexp::List(kv) = entry else {
                    return Err("expected object kv pair".into());
                };
                if kv.len() != 2 {
                    return Err("expected kv pair of length 2".into());
                }
                let Sexp::Str(k) = &kv[0] else {
                    return Err("expected string key".into());
                };
                m.insert(k.clone(), sexp_to_json(&kv[1])?);
            }
            Ok(Value::Object(m))
        }
        "array" => {
            let mut out = Vec::with_capacity(items.len() - 1);
            for el in &items[1..] {
                out.push(sexp_to_json(el)?);
            }
            Ok(Value::Array(out))
        }
        "string" => match items.get(1) {
            Some(Sexp::Str(s)) => Ok(Value::String(s.clone())),
            _ => Err("expected string payload".into()),
        },
        "number" => match items.get(1) {
            Some(Sexp::Atom(n)) => serde_json::from_str::<Value>(n)
                .map_err(|e| format!("bad number {n}: {e}")),
            _ => Err("expected number payload".into()),
        },
        "bool" => match items.get(1) {
            Some(Sexp::Atom(b)) if b == "true" => Ok(Value::Bool(true)),
            Some(Sexp::Atom(b)) if b == "false" => Ok(Value::Bool(false)),
            _ => Err("expected bool payload".into()),
        },
        "null" => Ok(Value::Null),
        other => Err(format!("unknown tagged value: {other}")),
    }
}

fn decode_kir_file(path: &Path) -> Result<Vec<Program>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
    let marker = "+++ sexp kir\n";
    let Some(idx) = text.find(marker) else {
        return Err("missing kir section".into());
    };
    let rest = &text[idx + marker.len()..];
    let body = rest.split("\n+++ ").next().unwrap_or(rest);
    let mut parser = SexpParser {
        bytes: body.as_bytes(),
        pos: 0,
    };
    let root = parser.parse_node()?;
    let Sexp::List(items) = root else {
        return Err("expected root list".into());
    };
    let Some(Sexp::Atom(tag)) = items.first() else {
        return Err("expected root tag".into());
    };
    let kir_nodes: &[Sexp] = match tag.as_str() {
        "kir" => std::slice::from_ref(&items[0]),
        "kir-programs" if items.len() > 1 => &items[1..],
        _ => return Err(format!("invalid root tag: {tag}")),
    };
    let mut programs = Vec::new();
    for kn in kir_nodes {
        let Sexp::List(kitems) = kn else {
            return Err("expected kir envelope list".into());
        };
        if kitems.len() != 2 {
            return Err("invalid kir envelope".into());
        }
        let env = sexp_to_json(&kitems[1])?;
        let prog_val = env
            .get("program")
            .ok_or_else(|| "missing program field".to_string())?;
        let prog: Program =
            serde_json::from_value(prog_val.clone()).map_err(|e| format!("decode program: {e}"))?;
        programs.push(prog);
    }
    Ok(programs)
}

fn visit_exprs(expr: &Expr, f: &mut impl FnMut(&Expr)) {
    f(expr);
    for child in expr.children() {
        visit_exprs(child, f);
    }
}

fn walk_block(
    name: &str,
    stage_idx: usize,
    stmts: &Vec<Stmt>,
    pe_hits: &mut usize,
    sc_hits: &mut usize,
    exits_count: &mut usize,
) {
    if block_exits_arm(stmts) {
        *exits_count += 1;
    }
    for pair in stmts.windows(2) {
        if let Some((a, b, c, flipped)) = adjacent_sincos(&pair[0], &pair[1]) {
            *sc_hits += 1;
            println!(
                "SINCOS {name} s{stage_idx} {} {} {} {}",
                a.0, b.0, c.0, flipped
            );
        }
    }
    for stmt in stmts {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::FragFill { value, .. } => {
                visit_exprs(value, &mut |e| {
                    if let Some((_, _, ge, flipped)) = pointwise_extremum(e) {
                        *pe_hits += 1;
                        println!("EXTREMUM {name} s{stage_idx} {ge} {flipped}");
                    }
                });
            }
            Stmt::Store { target, value, .. } => {
                visit_exprs(target.index(), &mut |e| {
                    if let Some((_, _, ge, flipped)) = pointwise_extremum(e) {
                        *pe_hits += 1;
                        println!("EXTREMUM {name} s{stage_idx} {ge} {flipped}");
                    }
                });
                visit_exprs(value, &mut |e| {
                    if let Some((_, _, ge, flipped)) = pointwise_extremum(e) {
                        *pe_hits += 1;
                        println!("EXTREMUM {name} s{stage_idx} {ge} {flipped}");
                    }
                });
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                visit_exprs(cond, &mut |e| {
                    if let Some((_, _, ge, flipped)) = pointwise_extremum(e) {
                        *pe_hits += 1;
                        println!("EXTREMUM {name} s{stage_idx} {ge} {flipped}");
                    }
                });
                walk_block(name, stage_idx, then_block, pe_hits, sc_hits, exits_count);
                walk_block(name, stage_idx, else_block, pe_hits, sc_hits, exits_count);
            }
            Stmt::For { from, to, body, .. } => {
                visit_exprs(from, &mut |e| {
                    if let Some((_, _, ge, flipped)) = pointwise_extremum(e) {
                        *pe_hits += 1;
                        println!("EXTREMUM {name} s{stage_idx} {ge} {flipped}");
                    }
                });
                visit_exprs(to, &mut |e| {
                    if let Some((_, _, ge, flipped)) = pointwise_extremum(e) {
                        *pe_hits += 1;
                        println!("EXTREMUM {name} s{stage_idx} {ge} {flipped}");
                    }
                });
                walk_block(name, stage_idx, body, pe_hits, sc_hits, exits_count);
            }
            Stmt::Loop { body } => {
                walk_block(name, stage_idx, body, pe_hits, sc_hits, exits_count);
            }
            _ => {}
        }
    }
}

fn dump_fixture(label: &str, path: &Path) {
    match decode_kir_file(path) {
        Err(_) => {
            println!("REFUSED {label}");
        }
        Ok(programs) => {
            println!("DECODED {label} count={}", programs.len());
            for (pi, prog) in programs.iter().enumerate() {
                let konly = kernel_stages_only(prog, "nvptx").is_ok();
                println!(
                    "PROGRAM {label}[{pi}] name={} target={} stages={} scratch={} extents={} kernel_only={konly}",
                    prog.name,
                    prog.target.0,
                    prog.stages.len(),
                    prog.scratch.len(),
                    prog.extent_map.entries.len(),
                );
                for (si, stage) in prog.stages.iter().enumerate() {
                    let sname = stage.name();
                    match &stage.work {
                        StageWork::Kernel(k) => {
                            let mut bound_count = 0usize;
                            for p in &k.params {
                                if BoundParam::of(p).is_some() {
                                    bound_count += 1;
                                }
                            }
                            let mut pe_hits = 0usize;
                            let mut sc_hits = 0usize;
                            let mut exits_count = 0usize;
                            walk_block(
                                &format!("{label}[{pi}]"),
                                si,
                                &k.body,
                                &mut pe_hits,
                                &mut sc_hits,
                                &mut exits_count,
                            );
                            println!(
                                "STAGE {label}[{pi}].{si} kernel name={sname} params={} sig={} bound={bound_count} body={} shared={} priv={} pe={pe_hits} sc={sc_hits} exits={exits_count}",
                                k.params.len(),
                                k.signature.len(),
                                k.body.len(),
                                k.shared.len(),
                                k.private.len(),
                            );
                        }
                        StageWork::Routine(r) => {
                            println!(
                                "STAGE {label}[{pi}].{si} routine name={sname} params={}",
                                r.params.len()
                            );
                        }
                    }
                }
            }
        }
    }
}

fn sorted_kir_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read fixture dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "kir"))
        .collect();
    files.sort();
    files
}

fn main() {
    let fixtures_dir = std::env::args()
        .nth(1)
        .expect("usage: rust-dump <fixtures-dir>");
    let root = Path::new(&fixtures_dir);

    for path in sorted_kir_files(root) {
        let name = path.file_name().unwrap().to_string_lossy();
        dump_fixture(&name, &path);
    }
    for path in sorted_kir_files(&root.join("refusals")) {
        let name = format!("refusals/{}", path.file_name().unwrap().to_string_lossy());
        dump_fixture(&name, &path);
    }

    // Semantics: f64_to_f32
    let f64_cases: [u64; 12] = [
        0x0000_0000_0000_0000, // +0.0
        0x8000_0000_0000_0000, // -0.0
        0x3ff0_0000_0000_0000, // 1.0
        0x3ff8_0000_0000_0000, // 1.5
        0x4009_21fb_5444_2d18, // pi
        0x3fff_ffff_f000_0000, // near 2.0 tie
        0x36a0_0000_0000_0000, // min f32 subnormal-ish
        0x369f_ffff_ffff_ffff, // below f32 subnormal
        0x47ef_ffff_f000_0000, // near f32 max
        0x7ff0_0000_0000_0000, // +inf
        0xfff0_0000_0000_0000, // -inf
        0x7ff8_0000_0000_0000, // quiet NaN
    ];
    for bits in f64_cases {
        let x = f64::from_bits(bits);
        let rn = f64_to_f32(x, Rounding::NearestEven).to_bits();
        let rz = f64_to_f32(x, Rounding::TowardZero).to_bits();
        println!("F64_F32 0x{bits:016x} rn=0x{rn:08x} rz=0x{rz:08x}");
    }

    // Semantics: f32_to_f16
    let f32_cases: [u32; 12] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3f80_0000, // 1.0
        0x3f80_1000, // half tie even
        0x3f80_3000, // half tie odd
        0x4049_0fdb, // pi
        0x3380_0000, // f16 min subnormal
        0x3880_0000, // f16 min normal
        0x477f_e000, // f16 max normal
        0x4780_0000, // overflow to inf
        0x7f80_0000, // +inf
        0x7fc0_0000, // NaN
    ];
    for bits in f32_cases {
        let x = f32::from_bits(bits);
        let rn = f32_to_f16(x, Rounding::NearestEven);
        let rz = f32_to_f16(x, Rounding::TowardZero);
        println!("F32_F16 0x{bits:08x} rn=0x{rn:04x} rz=0x{rz:04x}");
    }

    // Helpers & enum metadata parity
    for w in [AccessWidth::W1, AccessWidth::W2, AccessWidth::W4] {
        println!("ACCESS_WIDTH {}", w.lanes());
    }
    for w in [VectorWidth::W2, VectorWidth::W4] {
        println!("VECTOR_WIDTH {}", w.lanes());
    }
    for m in [
        MathFn::Abs,
        MathFn::Sqrt,
        MathFn::Sin,
        MathFn::Cos,
        MathFn::Tanh,
        MathFn::Pow,
        MathFn::Atan2,
        MathFn::Ldexp,
        MathFn::SinCos,
    ] {
        println!("MATH_FN {} {}", m.name(), m.arity());
    }
    for r in [
        DecimalRounding::Trunc,
        DecimalRounding::Floor,
        DecimalRounding::Ceil,
        DecimalRounding::HalfEven,
    ] {
        println!("DEC_ROUND {} {}", r.name(), r.code());
    }
    for d in [
        DecimalOp::Widen,
        DecimalOp::Add,
        DecimalOp::Mul,
        DecimalOp::Neg,
        DecimalOp::Compare(radix_kir::ir::CompareOp::Lt),
        DecimalOp::ToInt {
            mode: DecimalRounding::HalfEven,
            to: ScalarType::I64,
        },
    ] {
        println!("DEC_OP_ARITY {}", d.arity());
    }
    for op in [
        FoldOp::Sum,
        FoldOp::Product,
        FoldOp::Max,
        FoldOp::Min,
        FoldOp::ArgMax,
        FoldOp::ArgMin,
        FoldOp::All,
        FoldOp::Any,
        FoldOp::Count,
        FoldOp::Mean,
    ] {
        println!("FOLD_OP {} {}", op.name(), op.is_ordered());
    }
    for sc in [
        FoldScope::Serial,
        FoldScope::Subgroup,
        FoldScope::Workgroup,
        FoldScope::Grid,
    ] {
        println!("FOLD_SCOPE {}", sc.name());
    }
    let fo = FoldOrder::defined(4);
    println!("FOLD_ORDER_DEFINED {}", matches!(fo, FoldOrder::Defined { partials: 4, .. }));
    for p in [
        StorePolicy::Plain,
        StorePolicy::Wrapping,
        StorePolicy::Saturating,
        StorePolicy::Trapping,
    ] {
        println!("POLICY {}", p.name());
    }
    for u in [UnaryOp::Neg, UnaryOp::Not, UnaryOp::BitNot] {
        println!("UNARY {}", u.name());
    }
    for a in [ArithOp::Add, ArithOp::Mul, ArithOp::WrapAdd, ArithOp::WrapShl] {
        println!("ARITH {}", a.name());
    }
    for a in [
        AtomicOp::Add,
        AtomicOp::Min,
        AtomicOp::Exchange,
        AtomicOp::CompareExchange,
    ] {
        println!("ATOMIC {}", a.name());
    }
    for s in [
        ScalarType::F16,
        ScalarType::Bf16,
        ScalarType::F32,
        ScalarType::F64,
        ScalarType::I32,
        ScalarType::U64,
        ScalarType::Bool,
        ScalarType::B32,
    ] {
        println!("SCALAR {}", s.name());
    }
    println!("SERIAL_LAW {}", SerialLaw::StreamingSoftmax.name());

    // Synthetic adjacent_sincos check
    let s1 = Stmt::Let {
        var: VarId(10),
        value: Expr::Math {
            func: MathFn::Sin,
            args: vec![Expr::Var(VarId(1))],
        },
    };
    let s2 = Stmt::Let {
        var: VarId(11),
        value: Expr::Math {
            func: MathFn::Cos,
            args: vec![Expr::Var(VarId(1))],
        },
    };
    let sc = adjacent_sincos(&s1, &s2);
    if let Some((a, b, c, fl)) = sc {
        println!("SYNTH_SINCOS {} {} {} {}", a.0, b.0, c.0, fl);
    }

    // Synthetic pointwise_extremum check
    let pe = Expr::Select {
        cond: Box::new(Expr::Compare(
            radix_kir::ir::CompareOp::Ge,
            Box::new(Expr::Var(VarId(2))),
            Box::new(Expr::Var(VarId(3))),
        )),
        then: Box::new(Expr::Var(VarId(2))),
        otherwise: Box::new(Expr::Var(VarId(3))),
    };
    if let Some((_, _, ge, fl)) = pointwise_extremum(&pe) {
        println!("SYNTH_EXTREMUM {ge} {fl}");
    }
}
