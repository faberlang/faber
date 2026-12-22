//! Canonical S-expression codec and `+++ sexp lir` section formatter.
//!
//! Uses `radix_sexp::sexp` with the same schema-gated envelope convention as
//! `radix-mir/src/sexp.rs`: `(lir (schema 1) ...)`.

use crate::ir::{
    AtomicOp, BitOp, Block, BlockHint, BlockId, CmpOp, Constant, ConvertOp, DataId, FloatBinOp,
    FuncId, ImportId, Inst, IntBinOp, IntOvfOp, IntSatOp, Op, Ordering, SlotId, SwitchCase, Term,
    ValId,
};
use crate::program::{
    DataObject, Entry, EntryKind, Function, Import, Program, SlotKind, StackSlot,
};

use crate::types::{AlignFact, CallConv, MemFlags, RoundingMode, Sig, TrapKind, Ty};
use radix_sexp::sexp::{self, Sexp, SexpError};
use std::fmt;

/// Version of the legacy LIR S-expression envelope understood by this crate.
pub const SCHEMA_VERSION: u64 = 1;

/// Major version of the canonical `(lir (format 1) (requires (...)) ...)` envelope.
pub const CANONICAL_FORMAT_VERSION: u32 = 1;

/// Wire contract family carried by a LIR S-expression envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WireFamily {
    /// Legacy sequential schema envelope: `(lir (schema 1) ...)`.
    Legacy,
    /// Canonical versioned envelope: `(lir (format 1) (requires (...)) ...)`.
    Canonical,
}

/// Parsed envelope header distinguishing legacy `(schema N)` from canonical `(format N)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirHeader {
    pub family: WireFamily,
    pub version: u64,
    pub requires: Vec<String>,
}

/// Decoded LIR program paired with the envelope header it arrived in.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedLir {
    pub header: LirHeader,
    pub program: Program,
}

/// Validate a canonical IR feature tag against `^[a-z][a-z0-9-]*-v[1-9][0-9]*$`.
#[must_use]
pub fn valid_feature_tag(tag: &str) -> bool {
    let Some((prefix, version)) = tag.rsplit_once("-v") else {
        return false;
    };
    let prefix_bytes = prefix.as_bytes();
    if prefix_bytes.is_empty() || !prefix_bytes[0].is_ascii_lowercase() {
        return false;
    }
    if !prefix_bytes[1..]
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
    {
        return false;
    }
    let version_bytes = version.as_bytes();
    if version_bytes.is_empty() || !matches!(version_bytes[0], b'1'..=b'9') {
        return false;
    }
    version_bytes[1..].iter().all(u8::is_ascii_digit)
}

/// Failure to decode a `(lir (schema 1) ...)` or `(lir (format 1) (requires (...)) ...)` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    Syntax(SexpError),
    InvalidEnvelope,
    UnsupportedSchema(u64),
    UnsupportedFormat(u64),
    LegacyTargetField,
    Malformed(String),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(err) => write!(f, "{err}"),
            Self::InvalidEnvelope => f.write_str("invalid LIR S-expression envelope"),
            Self::UnsupportedSchema(v) => write!(f, "unsupported LIR schema {v}"),
            Self::UnsupportedFormat(v) => write!(f, "unsupported LIR format {v}"),
            Self::LegacyTargetField => f.write_str(
                "legacy LIR `(target ...)` envelope field is refused in target-free schema 1",
            ),
            Self::Malformed(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for CodecError {}

fn sym(s: impl Into<String>) -> Sexp {
    Sexp::Symbol(s.into())
}

fn list(items: Vec<Sexp>) -> Sexp {
    Sexp::List(items)
}

fn val_sym(v: ValId) -> Sexp {
    sym(format!("v{}", v.0))
}

fn bb_sym(b: BlockId) -> Sexp {
    sym(format!("bb{}", b.0))
}

fn slot_sym(s: SlotId) -> Sexp {
    sym(format!("s{}", s.0))
}

fn fn_sym(f: FuncId) -> Sexp {
    sym(format!("fn{}", f.0))
}

fn imp_sym(i: ImportId) -> Sexp {
    sym(format!("imp{}", i.0))
}

fn data_sym(d: DataId) -> Sexp {
    sym(format!("data{}", d.0))
}

/// Encode a [`Program`] into a legacy `(lir (schema 1) ...)` [`Sexp`] tree.
pub fn encode(program: &Program) -> Sexp {
    encode_with_header(
        program,
        vec![list(vec![sym("schema"), Sexp::Uint(SCHEMA_VERSION)])],
    )
}

/// Encode a [`Program`] into a canonical `(lir (format 1) (requires (...)) ...)` [`Sexp`] tree.
pub fn encode_canonical(program: &Program) -> Sexp {
    let requires: Vec<Sexp> = crate::capability::required_feature_tags(program)
        .into_iter()
        .map(sym)
        .collect();
    encode_with_header(
        program,
        vec![
            list(vec![
                sym("format"),
                Sexp::Uint(u64::from(CANONICAL_FORMAT_VERSION)),
            ]),
            list(vec![sym("requires"), list(requires)]),
        ],
    )
}

fn encode_with_header(program: &Program, header: Vec<Sexp>) -> Sexp {
    let mut top = vec![sym("lir")];
    top.extend(header);
    top.push(list(vec![sym("name"), Sexp::Str(program.name.clone())]));

    if !program.data.is_empty() {
        let mut items = vec![sym("data")];
        for d in &program.data {
            let bytes: Vec<Sexp> = d.bytes.iter().map(|&b| Sexp::Uint(u64::from(b))).collect();
            let mut obj = vec![
                sym("obj"),
                data_sym(d.id),
                Sexp::Str(d.name.clone()),
                list(vec![sym("align"), Sexp::Uint(u64::from(d.align))]),
                list(vec![sym("readonly"), Sexp::Bool(d.readonly)]),
            ];
            if let Some(sec) = &d.section {
                obj.push(list(vec![sym("section"), Sexp::Str(sec.clone())]));
            }
            obj.push(list({
                let mut v = vec![sym("bytes")];
                v.extend(bytes);
                v
            }));
            items.push(list(obj));
        }
        top.push(list(items));
    }

    if !program.imports.is_empty() {
        let mut items = vec![sym("imports")];
        for imp in &program.imports {
            items.push(list(vec![
                sym("import"),
                imp_sym(imp.id),
                Sexp::Str(imp.name.clone()),
                encode_sig(&imp.sig),
            ]));
        }
        top.push(list(items));
    }

    if !program.entries.is_empty() {
        let mut items = vec![sym("entries")];
        for e in &program.entries {
            items.push(list(vec![
                sym("entry"),
                sym(e.kind.name()),
                Sexp::Str(e.name.clone()),
                fn_sym(e.func),
            ]));
        }
        top.push(list(items));
    }

    let mut fns = vec![sym("functions")];
    for func in &program.functions {
        fns.push(encode_function(func));
    }
    top.push(list(fns));

    list(top)
}

/// Render a [`Program`] as a pretty-printed legacy `(lir (schema 1) ...)` S-expression string.
pub fn to_string_pretty(program: &Program) -> String {
    encode(program).to_string_pretty()
}

/// Render a [`Program`] as a pretty-printed canonical `(lir (format 1) (requires (...)) ...)` S-expression string.
pub fn to_string_pretty_canonical(program: &Program) -> String {
    encode_canonical(program).to_string_pretty()
}

/// Render a [`Program`] as a legacy `+++ sexp lir` frontmatter section.
pub fn format_section(program: &Program) -> String {
    format!("+++ sexp lir\n{}\n", to_string_pretty(program))
}

/// Render a [`Program`] as a canonical `+++ sexp lir` frontmatter section.
pub fn format_section_canonical(program: &Program) -> String {
    format!("+++ sexp lir\n{}\n", to_string_pretty_canonical(program))
}

fn encode_sig(sig: &Sig) -> Sexp {
    let mut params = vec![sym("params")];
    for ty in &sig.params {
        params.push(sym(ty.name()));
    }
    let mut rets = vec![sym("rets")];
    for ty in &sig.rets {
        rets.push(sym(ty.name()));
    }
    list(vec![
        sym("sig"),
        list(vec![sym("cc"), sym(sig.cc.name())]),
        list(params),
        list(rets),
    ])
}

fn encode_function(func: &Function) -> Sexp {
    let mut items = vec![
        sym("fn"),
        fn_sym(func.id),
        Sexp::Str(func.name.clone()),
        encode_sig(&func.sig),
    ];

    if let Some(sec) = &func.section {
        items.push(list(vec![sym("section"), Sexp::Str(sec.clone())]));
    }

    if !func.slots.is_empty() {
        let mut slots = vec![sym("slots")];
        for s in &func.slots {
            slots.push(list(vec![
                sym("slot"),
                slot_sym(s.id),
                sym(s.kind.name()),
                list(vec![sym("size"), Sexp::Uint(u64::from(s.size))]),
                list(vec![sym("align"), Sexp::Uint(u64::from(s.align))]),
            ]));
        }
        items.push(list(slots));
    }

    for block in &func.blocks {
        items.push(encode_block(block));
    }
    list(items)
}

fn encode_block(block: &Block) -> Sexp {
    let mut items = vec![sym("block"), bb_sym(block.id)];
    if block.hint != BlockHint::Normal {
        items.push(list(vec![sym("hint"), sym(block.hint.name())]));
    }
    if !block.params.is_empty() {
        let mut params = vec![sym("params")];
        for &(v, ty) in &block.params {
            params.push(list(vec![val_sym(v), sym(ty.name())]));
        }
        items.push(list(params));
    }
    for inst in &block.insts {
        items.push(encode_inst(inst));
    }
    items.push(encode_term(&block.term));
    list(items)
}

fn encode_inst(inst: &Inst) -> Sexp {
    let mut res = vec![sym("res")];
    for &(v, ty) in &inst.results {
        res.push(list(vec![val_sym(v), sym(ty.name())]));
    }
    list(vec![sym("inst"), list(res), encode_op(&inst.op)])
}

fn encode_align(align: AlignFact) -> Sexp {
    match align {
        AlignFact::Unaligned => sym("unaligned"),
        AlignFact::Natural => sym("natural"),
        AlignFact::Bytes(n) => list(vec![sym("bytes"), Sexp::Uint(u64::from(n))]),
    }
}

fn encode_mem_flags(flags: MemFlags) -> Sexp {
    if flags.volatile {
        list(vec![sym("volatile"), encode_align(flags.align)])
    } else {
        encode_align(flags.align)
    }
}

fn encode_constant(c: Constant) -> Sexp {
    match c {
        Constant::I8(v) => list(vec![sym("i8"), Sexp::Int(i128::from(v))]),
        Constant::I16(v) => list(vec![sym("i16"), Sexp::Int(i128::from(v))]),
        Constant::I32(v) => list(vec![sym("i32"), Sexp::Int(i128::from(v))]),
        Constant::I64(v) => list(vec![sym("i64"), Sexp::Int(i128::from(v))]),
        Constant::I128(v) => list(vec![sym("i128"), Sexp::Int(v)]),
        Constant::F32(v) => list(vec![sym("f32"), Sexp::Float(f64::from(v))]),
        Constant::F64(v) => list(vec![sym("f64"), Sexp::Float(v)]),
        Constant::NullPtr => list(vec![sym("null-ptr")]),
    }
}

fn encode_convert_op(op: ConvertOp) -> Sexp {
    match op {
        ConvertOp::SExt => sym("sext"),
        ConvertOp::ZExt => sym("zext"),
        ConvertOp::Trunc => sym("trunc"),
        ConvertOp::SIntToFloat => sym("sitofp"),
        ConvertOp::UIntToFloat => sym("uitofp"),
        ConvertOp::FloatToSInt(m) => list(vec![sym("fptosi"), sym(m.name())]),
        ConvertOp::FloatToUInt(m) => list(vec![sym("fptoui"), sym(m.name())]),
        ConvertOp::FloatPromote => sym("fpromote"),
        ConvertOp::FloatDemote => sym("fdemote"),
        ConvertOp::Bitcast => sym("bitcast"),
    }
}

fn encode_atomic_op(op: AtomicOp) -> &'static str {
    match op {
        AtomicOp::Load => "load",
        AtomicOp::Store => "store",
        AtomicOp::Add => "add",
        AtomicOp::Exchange => "xchg",
        AtomicOp::CompareExchange => "cmpxchg",
    }
}

fn encode_op(op: &Op) -> Sexp {
    match op {
        Op::Const(c) => list(vec![sym("const"), encode_constant(*c)]),
        Op::IntBin { op, lhs, rhs } => list(vec![
            sym("int"),
            sym(op.name()),
            val_sym(*lhs),
            val_sym(*rhs),
        ]),
        Op::IntBinOvf { op, lhs, rhs } => list(vec![
            sym("int.ovf"),
            sym(op.name()),
            val_sym(*lhs),
            val_sym(*rhs),
        ]),
        Op::IntBinSat { op, lhs, rhs } => list(vec![
            sym("int.sat"),
            sym(op.name()),
            val_sym(*lhs),
            val_sym(*rhs),
        ]),
        Op::FloatBin { op, lhs, rhs } => list(vec![
            sym("float"),
            sym(op.name()),
            val_sym(*lhs),
            val_sym(*rhs),
        ]),
        Op::Fma { a, b, c } => list(vec![sym("fma"), val_sym(*a), val_sym(*b), val_sym(*c)]),
        Op::Bit { op, lhs, rhs } => list(vec![
            sym("bit"),
            sym(op.name()),
            val_sym(*lhs),
            val_sym(*rhs),
        ]),
        Op::BitNot(v) => list(vec![sym("bitnot"), val_sym(*v)]),
        Op::Cmp { op, lhs, rhs } => list(vec![
            sym("cmp"),
            sym(op.name()),
            val_sym(*lhs),
            val_sym(*rhs),
        ]),
        Op::Select {
            cond,
            when_true,
            when_false,
        } => list(vec![
            sym("select"),
            val_sym(*cond),
            val_sym(*when_true),
            val_sym(*when_false),
        ]),
        Op::Convert { op, src, dst } => list(vec![
            sym("convert"),
            encode_convert_op(*op),
            val_sym(*src),
            sym(dst.name()),
        ]),
        Op::StackAddr(slot) => list(vec![sym("stack.addr"), slot_sym(*slot)]),
        Op::DataAddr(data) => list(vec![sym("data.addr"), data_sym(*data)]),
        Op::FuncAddr(func) => list(vec![sym("func.addr"), fn_sym(*func)]),
        Op::PtrAdd { base, offset } => list(vec![sym("ptr.add"), val_sym(*base), val_sym(*offset)]),
        Op::Load {
            addr,
            offset,
            ty,
            flags,
        } => list(vec![
            sym("load"),
            sym(ty.name()),
            val_sym(*addr),
            Sexp::Int(i128::from(*offset)),
            encode_mem_flags(*flags),
        ]),
        Op::Store {
            addr,
            offset,
            val,
            flags,
        } => list(vec![
            sym("store"),
            val_sym(*addr),
            Sexp::Int(i128::from(*offset)),
            val_sym(*val),
            encode_mem_flags(*flags),
        ]),
        Op::Fence(ordering) => list(vec![sym("fence"), sym(ordering.name())]),
        Op::MemCopy { dst, src, len } => list(vec![
            sym("memcpy"),
            val_sym(*dst),
            val_sym(*src),
            val_sym(*len),
        ]),
        Op::MemZero { dst, len } => list(vec![sym("memzero"), val_sym(*dst), val_sym(*len)]),
        Op::Call { func, args } => {
            let mut items = vec![sym("call"), fn_sym(*func)];
            items.extend(args.iter().map(|&v| val_sym(v)));
            list(items)
        }
        Op::CallImport { import, args } => {
            let mut items = vec![sym("call.import"), imp_sym(*import)];
            items.extend(args.iter().map(|&v| val_sym(v)));
            list(items)
        }
        Op::CallIndirect { callee, sig, args } => {
            let mut items = vec![sym("call.indirect"), encode_sig(sig), val_sym(*callee)];
            items.extend(args.iter().map(|&v| val_sym(v)));
            list(items)
        }
        Op::Atomic {
            op,
            addr,
            val,
            expected,
            ordering,
        } => list(vec![
            sym("atomic"),
            sym(encode_atomic_op(*op)),
            sym(ordering.name()),
            val_sym(*addr),
            val.map_or(Sexp::Nil, val_sym),
            expected.map_or(Sexp::Nil, val_sym),
        ]),
    }
}

fn encode_edge(target: BlockId, args: &[ValId]) -> Sexp {
    let mut items = vec![bb_sym(target)];
    items.extend(args.iter().map(|&v| val_sym(v)));
    list(items)
}

fn encode_term(term: &Term) -> Sexp {
    match term {
        Term::Jump { target, args } => list(vec![sym("jmp"), encode_edge(*target, args)]),
        Term::Branch {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } => list(vec![
            sym("br"),
            val_sym(*cond),
            encode_edge(*then_bb, then_args),
            encode_edge(*else_bb, else_args),
        ]),
        Term::Switch {
            val,
            cases,
            default_bb,
            default_args,
        } => {
            let mut cs = vec![sym("cases")];
            for c in cases {
                cs.push(list(vec![
                    Sexp::Int(i128::from(c.value)),
                    encode_edge(c.target, &c.args),
                ]));
            }
            list(vec![
                sym("switch"),
                val_sym(*val),
                list(cs),
                encode_edge(*default_bb, default_args),
            ])
        }
        Term::Return { vals } => {
            let mut items = vec![sym("ret")];
            items.extend(vals.iter().map(|&v| val_sym(v)));
            list(items)
        }
        Term::Trap { kind, site } => list(vec![
            sym("trap"),
            sym(kind.name()),
            Sexp::Uint(u64::from(*site)),
        ]),
        Term::Unreachable => list(vec![sym("unreachable")]),
    }
}

fn expect_list<'a>(sexp: &'a Sexp, ctx: &str) -> Result<&'a [Sexp], CodecError> {
    match sexp {
        Sexp::List(items) => Ok(items),
        _ => Err(CodecError::Malformed(format!("expected list for {ctx}"))),
    }
}

fn expect_sym<'a>(sexp: &'a Sexp, ctx: &str) -> Result<&'a str, CodecError> {
    match sexp {
        Sexp::Symbol(s) => Ok(s.as_str()),
        _ => Err(CodecError::Malformed(format!("expected symbol for {ctx}"))),
    }
}

fn expect_str<'a>(sexp: &'a Sexp, ctx: &str) -> Result<&'a str, CodecError> {
    match sexp {
        Sexp::Str(s) => Ok(s.as_str()),
        _ => Err(CodecError::Malformed(format!("expected string for {ctx}"))),
    }
}

fn expect_u32(sexp: &Sexp, ctx: &str) -> Result<u32, CodecError> {
    match sexp {
        Sexp::Uint(n) => u32::try_from(*n)
            .map_err(|_| CodecError::Malformed(format!("u32 out of range for {ctx}"))),
        _ => Err(CodecError::Malformed(format!("expected uint for {ctx}"))),
    }
}

fn expect_i128(sexp: &Sexp, ctx: &str) -> Result<i128, CodecError> {
    match sexp {
        Sexp::Int(n) => Ok(*n),
        Sexp::Uint(n) => Ok(i128::from(*n)),
        _ => Err(CodecError::Malformed(format!("expected integer for {ctx}"))),
    }
}

fn parse_prefixed_id(sexp: &Sexp, prefix: &str) -> Result<u32, CodecError> {
    let s = expect_sym(sexp, prefix)?;
    let rest = s
        .strip_prefix(prefix)
        .ok_or_else(|| CodecError::Malformed(format!("expected `{prefix}<n>`, got `{s}`")))?;
    rest.parse::<u32>()
        .map_err(|_| CodecError::Malformed(format!("invalid id `{s}`")))
}

fn parse_ty(sexp: &Sexp) -> Result<Ty, CodecError> {
    let name = expect_sym(sexp, "type")?;
    Ty::from_name(name).ok_or_else(|| CodecError::Malformed(format!("unknown type `{name}`")))
}

fn parse_sig(sexp: &Sexp) -> Result<Sig, CodecError> {
    let items = expect_list(sexp, "sig")?;
    if items.len() != 4 || expect_sym(&items[0], "sig")? != "sig" {
        return Err(CodecError::Malformed("malformed sig".to_owned()));
    }
    let cc_list = expect_list(&items[1], "cc")?;
    if cc_list.len() != 2 || expect_sym(&cc_list[0], "cc")? != "cc" {
        return Err(CodecError::Malformed("malformed cc".to_owned()));
    }
    let cc_name = expect_sym(&cc_list[1], "cc")?;
    let cc = CallConv::from_name(cc_name)
        .ok_or_else(|| CodecError::Malformed(format!("unknown cc `{cc_name}`")))?;

    let params_list = expect_list(&items[2], "params")?;
    if params_list
        .first()
        .and_then(|s| expect_sym(s, "params").ok())
        != Some("params")
    {
        return Err(CodecError::Malformed("malformed params".to_owned()));
    }
    let params = params_list[1..]
        .iter()
        .map(parse_ty)
        .collect::<Result<Vec<_>, _>>()?;

    let rets_list = expect_list(&items[3], "rets")?;
    if rets_list.first().and_then(|s| expect_sym(s, "rets").ok()) != Some("rets") {
        return Err(CodecError::Malformed("malformed rets".to_owned()));
    }
    let rets = rets_list[1..]
        .iter()
        .map(parse_ty)
        .collect::<Result<Vec<_>, _>>()?;

    Ok(Sig { params, rets, cc })
}

fn parse_align(sexp: &Sexp) -> Result<AlignFact, CodecError> {
    match sexp {
        Sexp::Symbol(s) if s == "unaligned" => Ok(AlignFact::Unaligned),
        Sexp::Symbol(s) if s == "natural" => Ok(AlignFact::Natural),
        Sexp::List(items) if items.len() == 2 && expect_sym(&items[0], "align")? == "bytes" => {
            Ok(AlignFact::Bytes(expect_u32(&items[1], "align bytes")?))
        }
        _ => Err(CodecError::Malformed("malformed align".to_owned())),
    }
}

fn parse_mem_flags(sexp: &Sexp) -> Result<MemFlags, CodecError> {
    if let Sexp::List(items) = sexp
        && items.len() == 2
        && expect_sym(&items[0], "mem flags").ok() == Some("volatile")
    {
        return Ok(MemFlags {
            align: parse_align(&items[1])?,
            volatile: true,
        });
    }
    Ok(MemFlags {
        align: parse_align(sexp)?,
        volatile: false,
    })
}

fn parse_constant(sexp: &Sexp) -> Result<Constant, CodecError> {
    let items = expect_list(sexp, "const")?;
    if items.is_empty() {
        return Err(CodecError::Malformed("empty const".to_owned()));
    }
    match expect_sym(&items[0], "const")? {
        "null-ptr" if items.len() == 1 => Ok(Constant::NullPtr),
        "i8" if items.len() == 2 => i8::try_from(expect_i128(&items[1], "i8")?)
            .map(Constant::I8)
            .map_err(|_| CodecError::Malformed("i8 out of range".to_owned())),
        "i16" if items.len() == 2 => i16::try_from(expect_i128(&items[1], "i16")?)
            .map(Constant::I16)
            .map_err(|_| CodecError::Malformed("i16 out of range".to_owned())),
        "i32" if items.len() == 2 => i32::try_from(expect_i128(&items[1], "i32")?)
            .map(Constant::I32)
            .map_err(|_| CodecError::Malformed("i32 out of range".to_owned())),
        "i64" if items.len() == 2 => i64::try_from(expect_i128(&items[1], "i64")?)
            .map(Constant::I64)
            .map_err(|_| CodecError::Malformed("i64 out of range".to_owned())),
        "i128" if items.len() == 2 => Ok(Constant::I128(expect_i128(&items[1], "i128")?)),
        "f32" if items.len() == 2 => match items[1] {
            #[allow(clippy::cast_possible_truncation)]
            Sexp::Float(v) => Ok(Constant::F32(v as f32)),
            _ => Err(CodecError::Malformed("expected f32 float".to_owned())),
        },
        "f64" if items.len() == 2 => match items[1] {
            Sexp::Float(v) => Ok(Constant::F64(v)),
            _ => Err(CodecError::Malformed("expected f64 float".to_owned())),
        },
        other => Err(CodecError::Malformed(format!("malformed const `{other}`"))),
    }
}

fn parse_convert_op(sexp: &Sexp) -> Result<ConvertOp, CodecError> {
    match sexp {
        Sexp::Symbol(s) => match s.as_str() {
            "sext" => Ok(ConvertOp::SExt),
            "zext" => Ok(ConvertOp::ZExt),
            "trunc" => Ok(ConvertOp::Trunc),
            "sitofp" => Ok(ConvertOp::SIntToFloat),
            "uitofp" => Ok(ConvertOp::UIntToFloat),
            "fpromote" => Ok(ConvertOp::FloatPromote),
            "fdemote" => Ok(ConvertOp::FloatDemote),
            "bitcast" => Ok(ConvertOp::Bitcast),
            _ => Err(CodecError::Malformed(format!("unknown convert op `{s}`"))),
        },
        Sexp::List(items) if items.len() == 2 => {
            let mode_name = expect_sym(&items[1], "rounding")?;
            let mode = RoundingMode::from_name(mode_name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown rounding `{mode_name}`")))?;
            match expect_sym(&items[0], "convert")? {
                "fptosi" => Ok(ConvertOp::FloatToSInt(mode)),
                "fptoui" => Ok(ConvertOp::FloatToUInt(mode)),
                other => Err(CodecError::Malformed(format!(
                    "unknown convert op `{other}`"
                ))),
            }
        }
        _ => Err(CodecError::Malformed("malformed convert op".to_owned())),
    }
}

fn parse_edge(sexp: &Sexp) -> Result<(BlockId, Vec<ValId>), CodecError> {
    let items = expect_list(sexp, "edge")?;
    if items.is_empty() {
        return Err(CodecError::Malformed("empty edge".to_owned()));
    }
    let target = BlockId(parse_prefixed_id(&items[0], "bb")?);
    let args = items[1..]
        .iter()
        .map(|s| Ok(ValId(parse_prefixed_id(s, "v")?)))
        .collect::<Result<Vec<_>, CodecError>>()?;
    Ok((target, args))
}

fn parse_op(sexp: &Sexp) -> Result<Op, CodecError> {
    let items = expect_list(sexp, "op")?;
    if items.is_empty() {
        return Err(CodecError::Malformed("empty op".to_owned()));
    }
    match expect_sym(&items[0], "op")? {
        "const" if items.len() == 2 => Ok(Op::Const(parse_constant(&items[1])?)),
        "int" if items.len() == 4 => {
            let name = expect_sym(&items[1], "signed op")?;
            let op = IntBinOp::from_name(name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown signed op `{name}`")))?;
            Ok(Op::IntBin {
                op,
                lhs: ValId(parse_prefixed_id(&items[2], "v")?),
                rhs: ValId(parse_prefixed_id(&items[3], "v")?),
            })
        }
        "int.ovf" if items.len() == 4 => {
            let name = expect_sym(&items[1], "int.ovf op")?;
            let op = IntOvfOp::from_name(name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown int.ovf op `{name}`")))?;
            Ok(Op::IntBinOvf {
                op,
                lhs: ValId(parse_prefixed_id(&items[2], "v")?),
                rhs: ValId(parse_prefixed_id(&items[3], "v")?),
            })
        }
        "int.sat" if items.len() == 4 => {
            let name = expect_sym(&items[1], "int.sat op")?;
            let op = IntSatOp::from_name(name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown int.sat op `{name}`")))?;
            Ok(Op::IntBinSat {
                op,
                lhs: ValId(parse_prefixed_id(&items[2], "v")?),
                rhs: ValId(parse_prefixed_id(&items[3], "v")?),
            })
        }
        "float" if items.len() == 4 => {
            let name = expect_sym(&items[1], "float op")?;
            let op = FloatBinOp::from_name(name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown float op `{name}`")))?;
            Ok(Op::FloatBin {
                op,
                lhs: ValId(parse_prefixed_id(&items[2], "v")?),
                rhs: ValId(parse_prefixed_id(&items[3], "v")?),
            })
        }
        "fma" if items.len() == 4 => Ok(Op::Fma {
            a: ValId(parse_prefixed_id(&items[1], "v")?),
            b: ValId(parse_prefixed_id(&items[2], "v")?),
            c: ValId(parse_prefixed_id(&items[3], "v")?),
        }),
        "bit" if items.len() == 4 => {
            let name = expect_sym(&items[1], "bit op")?;
            let op = BitOp::from_name(name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown bit op `{name}`")))?;
            Ok(Op::Bit {
                op,
                lhs: ValId(parse_prefixed_id(&items[2], "v")?),
                rhs: ValId(parse_prefixed_id(&items[3], "v")?),
            })
        }
        "bitnot" if items.len() == 2 => Ok(Op::BitNot(ValId(parse_prefixed_id(&items[1], "v")?))),
        "cmp" if items.len() == 4 => {
            let name = expect_sym(&items[1], "cmp op")?;
            let op = CmpOp::from_name(name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown cmp op `{name}`")))?;
            Ok(Op::Cmp {
                op,
                lhs: ValId(parse_prefixed_id(&items[2], "v")?),
                rhs: ValId(parse_prefixed_id(&items[3], "v")?),
            })
        }
        "select" if items.len() == 4 => Ok(Op::Select {
            cond: ValId(parse_prefixed_id(&items[1], "v")?),
            when_true: ValId(parse_prefixed_id(&items[2], "v")?),
            when_false: ValId(parse_prefixed_id(&items[3], "v")?),
        }),
        "convert" if items.len() == 4 => Ok(Op::Convert {
            op: parse_convert_op(&items[1])?,
            src: ValId(parse_prefixed_id(&items[2], "v")?),
            dst: parse_ty(&items[3])?,
        }),
        "stack.addr" if items.len() == 2 => {
            Ok(Op::StackAddr(SlotId(parse_prefixed_id(&items[1], "s")?)))
        }
        "data.addr" if items.len() == 2 => {
            Ok(Op::DataAddr(DataId(parse_prefixed_id(&items[1], "data")?)))
        }
        "func.addr" if items.len() == 2 => {
            Ok(Op::FuncAddr(FuncId(parse_prefixed_id(&items[1], "fn")?)))
        }
        "ptr.add" if items.len() == 3 => Ok(Op::PtrAdd {
            base: ValId(parse_prefixed_id(&items[1], "v")?),
            offset: ValId(parse_prefixed_id(&items[2], "v")?),
        }),
        "load" if items.len() == 5 => Ok(Op::Load {
            ty: parse_ty(&items[1])?,
            addr: ValId(parse_prefixed_id(&items[2], "v")?),
            offset: i32::try_from(expect_i128(&items[3], "load offset")?)
                .map_err(|_| CodecError::Malformed("load offset out of range".to_owned()))?,
            flags: parse_mem_flags(&items[4])?,
        }),
        "store" if items.len() == 5 => Ok(Op::Store {
            addr: ValId(parse_prefixed_id(&items[1], "v")?),
            offset: i32::try_from(expect_i128(&items[2], "store offset")?)
                .map_err(|_| CodecError::Malformed("store offset out of range".to_owned()))?,
            val: ValId(parse_prefixed_id(&items[3], "v")?),
            flags: parse_mem_flags(&items[4])?,
        }),
        "fence" if items.len() == 2 => {
            let ord_name = expect_sym(&items[1], "ordering")?;
            let ordering = Ordering::from_name(ord_name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown ordering `{ord_name}`")))?;
            Ok(Op::Fence(ordering))
        }
        "memcpy" if items.len() == 4 => Ok(Op::MemCopy {
            dst: ValId(parse_prefixed_id(&items[1], "v")?),
            src: ValId(parse_prefixed_id(&items[2], "v")?),
            len: ValId(parse_prefixed_id(&items[3], "v")?),
        }),
        "memzero" if items.len() == 3 => Ok(Op::MemZero {
            dst: ValId(parse_prefixed_id(&items[1], "v")?),
            len: ValId(parse_prefixed_id(&items[2], "v")?),
        }),
        "call" if items.len() >= 2 => Ok(Op::Call {
            func: FuncId(parse_prefixed_id(&items[1], "fn")?),
            args: items[2..]
                .iter()
                .map(|s| Ok(ValId(parse_prefixed_id(s, "v")?)))
                .collect::<Result<Vec<_>, CodecError>>()?,
        }),
        "call.import" if items.len() >= 2 => Ok(Op::CallImport {
            import: ImportId(parse_prefixed_id(&items[1], "imp")?),
            args: items[2..]
                .iter()
                .map(|s| Ok(ValId(parse_prefixed_id(s, "v")?)))
                .collect::<Result<Vec<_>, CodecError>>()?,
        }),
        "call.indirect" if items.len() >= 3 => Ok(Op::CallIndirect {
            sig: parse_sig(&items[1])?,
            callee: ValId(parse_prefixed_id(&items[2], "v")?),
            args: items[3..]
                .iter()
                .map(|s| Ok(ValId(parse_prefixed_id(s, "v")?)))
                .collect::<Result<Vec<_>, CodecError>>()?,
        }),
        "atomic" if items.len() == 6 => {
            let op = match expect_sym(&items[1], "atomic op")? {
                "load" => AtomicOp::Load,
                "store" => AtomicOp::Store,
                "add" => AtomicOp::Add,
                "xchg" => AtomicOp::Exchange,
                "cmpxchg" => AtomicOp::CompareExchange,
                other => return Err(CodecError::Malformed(format!("unknown atomic `{other}`"))),
            };
            let ord_name = expect_sym(&items[2], "ordering")?;
            let ordering = Ordering::from_name(ord_name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown ordering `{ord_name}`")))?;
            let val = match &items[4] {
                Sexp::Nil => None,
                s => Some(ValId(parse_prefixed_id(s, "v")?)),
            };
            let expected = match &items[5] {
                Sexp::Nil => None,
                s => Some(ValId(parse_prefixed_id(s, "v")?)),
            };
            Ok(Op::Atomic {
                op,
                addr: ValId(parse_prefixed_id(&items[3], "v")?),
                val,
                expected,
                ordering,
            })
        }
        other => Err(CodecError::Malformed(format!("malformed op `{other}`"))),
    }
}

fn parse_term(sexp: &Sexp) -> Result<Term, CodecError> {
    let items = expect_list(sexp, "term")?;
    if items.is_empty() {
        return Err(CodecError::Malformed("empty term".to_owned()));
    }
    match expect_sym(&items[0], "term")? {
        "jmp" if items.len() == 2 => {
            let (target, args) = parse_edge(&items[1])?;
            Ok(Term::Jump { target, args })
        }
        "br" if items.len() == 4 => {
            let (then_bb, then_args) = parse_edge(&items[2])?;
            let (else_bb, else_args) = parse_edge(&items[3])?;
            Ok(Term::Branch {
                cond: ValId(parse_prefixed_id(&items[1], "v")?),
                then_bb,
                then_args,
                else_bb,
                else_args,
            })
        }
        "switch" if items.len() == 4 => {
            let val = ValId(parse_prefixed_id(&items[1], "v")?);
            let cases_list = expect_list(&items[2], "cases")?;
            if cases_list.first().and_then(|s| expect_sym(s, "cases").ok()) != Some("cases") {
                return Err(CodecError::Malformed("malformed switch cases".to_owned()));
            }
            let mut cases = Vec::with_capacity(cases_list.len().saturating_sub(1));
            for c in &cases_list[1..] {
                let pair = expect_list(c, "case")?;
                if pair.len() != 2 {
                    return Err(CodecError::Malformed("malformed switch case".to_owned()));
                }
                let value = i64::try_from(expect_i128(&pair[0], "case value")?)
                    .map_err(|_| CodecError::Malformed("case value out of range".to_owned()))?;
                let (target, args) = parse_edge(&pair[1])?;
                cases.push(SwitchCase {
                    value,
                    target,
                    args,
                });
            }
            let (default_bb, default_args) = parse_edge(&items[3])?;
            Ok(Term::Switch {
                val,
                cases,
                default_bb,
                default_args,
            })
        }
        "ret" => Ok(Term::Return {
            vals: items[1..]
                .iter()
                .map(|s| Ok(ValId(parse_prefixed_id(s, "v")?)))
                .collect::<Result<Vec<_>, CodecError>>()?,
        }),
        "trap" if items.len() == 3 => {
            let kind_name = expect_sym(&items[1], "trap kind")?;
            let kind = TrapKind::from_name(kind_name)
                .ok_or_else(|| CodecError::Malformed(format!("unknown trap `{kind_name}`")))?;
            Ok(Term::Trap {
                kind,
                site: expect_u32(&items[2], "trap site")?,
            })
        }
        "unreachable" if items.len() == 1 => Ok(Term::Unreachable),
        other => Err(CodecError::Malformed(format!("malformed term `{other}`"))),
    }
}

fn parse_block(sexp: &Sexp) -> Result<Block, CodecError> {
    let items = expect_list(sexp, "block")?;
    if items.len() < 3 || expect_sym(&items[0], "block")? != "block" {
        return Err(CodecError::Malformed("malformed block".to_owned()));
    }
    let id = BlockId(parse_prefixed_id(&items[1], "bb")?);
    let mut hint = BlockHint::Normal;
    let mut params = Vec::new();
    let mut insts = Vec::new();
    let mut idx = 2;

    if idx < items.len()
        && let Sexp::List(head) = &items[idx]
        && head.first().and_then(|s| expect_sym(s, "hint").ok()) == Some("hint")
    {
        if head.len() != 2 {
            return Err(CodecError::Malformed("malformed block hint".to_owned()));
        }
        let hname = expect_sym(&head[1], "hint")?;
        hint = BlockHint::from_name(hname)
            .ok_or_else(|| CodecError::Malformed(format!("unknown block hint `{hname}`")))?;
        idx += 1;
    }

    if idx < items.len()
        && let Sexp::List(head) = &items[idx]
        && head.first().and_then(|s| expect_sym(s, "params").ok()) == Some("params")
    {
        for p in &head[1..] {
            let pair = expect_list(p, "block param")?;
            if pair.len() != 2 {
                return Err(CodecError::Malformed("malformed block param".to_owned()));
            }
            params.push((
                ValId(parse_prefixed_id(&pair[0], "v")?),
                parse_ty(&pair[1])?,
            ));
        }
        idx += 1;
    }

    if idx >= items.len() {
        return Err(CodecError::Malformed("block missing terminator".to_owned()));
    }

    for item in &items[idx..items.len() - 1] {
        let ilist = expect_list(item, "inst")?;
        if ilist.len() != 3 || expect_sym(&ilist[0], "inst")? != "inst" {
            return Err(CodecError::Malformed("malformed inst".to_owned()));
        }
        let res_list = expect_list(&ilist[1], "res")?;
        if res_list.first().and_then(|s| expect_sym(s, "res").ok()) != Some("res") {
            return Err(CodecError::Malformed("malformed inst res".to_owned()));
        }
        let mut results = Vec::with_capacity(res_list.len().saturating_sub(1));
        for r in &res_list[1..] {
            let pair = expect_list(r, "res pair")?;
            if pair.len() != 2 {
                return Err(CodecError::Malformed("malformed res pair".to_owned()));
            }
            results.push((
                ValId(parse_prefixed_id(&pair[0], "v")?),
                parse_ty(&pair[1])?,
            ));
        }
        insts.push(Inst {
            results,
            op: parse_op(&ilist[2])?,
        });
    }

    let term = parse_term(&items[items.len() - 1])?;
    Ok(Block {
        id,
        hint,
        params,
        insts,
        term,
    })
}

fn parse_function(sexp: &Sexp) -> Result<Function, CodecError> {
    let items = expect_list(sexp, "fn")?;
    if items.len() < 4 || expect_sym(&items[0], "fn")? != "fn" {
        return Err(CodecError::Malformed("malformed fn".to_owned()));
    }
    let id = FuncId(parse_prefixed_id(&items[1], "fn")?);
    let name = expect_str(&items[2], "fn name")?.to_owned();
    let sig = parse_sig(&items[3])?;
    let mut section = None;
    let mut slots = Vec::new();
    let mut idx = 4;

    if idx < items.len()
        && let Sexp::List(head) = &items[idx]
        && head.first().and_then(|s| expect_sym(s, "section").ok()) == Some("section")
    {
        if head.len() != 2 {
            return Err(CodecError::Malformed("malformed fn section".to_owned()));
        }
        section = Some(expect_str(&head[1], "fn section")?.to_owned());
        idx += 1;
    }

    if idx < items.len()
        && let Sexp::List(head) = &items[idx]
        && head.first().and_then(|s| expect_sym(s, "slots").ok()) == Some("slots")
    {
        for s in &head[1..] {
            let sl = expect_list(s, "slot")?;
            if sl.len() != 5 || expect_sym(&sl[0], "slot")? != "slot" {
                return Err(CodecError::Malformed("malformed slot".to_owned()));
            }
            let sid = SlotId(parse_prefixed_id(&sl[1], "s")?);
            let kname = expect_sym(&sl[2], "slot kind")?;
            let kind = SlotKind::from_name(kname)
                .ok_or_else(|| CodecError::Malformed(format!("unknown slot kind `{kname}`")))?;
            let sz_l = expect_list(&sl[3], "slot size")?;
            let al_l = expect_list(&sl[4], "slot align")?;
            if sz_l.len() != 2
                || expect_sym(&sz_l[0], "size")? != "size"
                || al_l.len() != 2
                || expect_sym(&al_l[0], "align")? != "align"
            {
                return Err(CodecError::Malformed("malformed slot attrs".to_owned()));
            }
            slots.push(StackSlot {
                id: sid,
                kind,
                size: expect_u32(&sz_l[1], "slot size")?,
                align: expect_u32(&al_l[1], "slot align")?,
            });
        }
        idx += 1;
    }

    let blocks = items[idx..]
        .iter()
        .map(parse_block)
        .collect::<Result<Vec<_>, _>>()?;

    Ok(Function {
        id,
        name,
        sig,
        section,
        slots,
        blocks,
    })
}

fn parse_requires_field(sexp: &Sexp) -> Result<Vec<String>, CodecError> {
    let items = expect_list(sexp, "requires")?;
    if items.len() != 2 || expect_sym(&items[0], "requires")? != "requires" {
        return Err(CodecError::Malformed(
            "expected `(requires (<tag> ...))`".to_owned(),
        ));
    }
    let tags_list = expect_list(&items[1], "requires tag list")?;
    let mut tags = Vec::with_capacity(tags_list.len());
    let mut prev: Option<&str> = None;
    for tag_node in tags_list {
        let tag = expect_sym(tag_node, "feature tag")?;
        if !valid_feature_tag(tag) {
            return Err(CodecError::Malformed(format!(
                "invalid feature tag `{tag}`"
            )));
        }
        if let Some(previous) = prev {
            match previous.as_bytes().cmp(tag.as_bytes()) {
                std::cmp::Ordering::Equal => {
                    return Err(CodecError::Malformed(format!(
                        "duplicate feature tag `{tag}` in `requires`"
                    )));
                }
                std::cmp::Ordering::Greater => {
                    return Err(CodecError::Malformed(format!(
                        "unsorted feature tag `{tag}` in `requires` (must follow `{previous}`)"
                    )));
                }
                std::cmp::Ordering::Less => {}
            }
        }
        prev = Some(tag);
        tags.push(tag.to_owned());
    }
    Ok(tags)
}

fn parse_envelope_header(fields: &[Sexp]) -> Result<(LirHeader, usize), CodecError> {
    if fields.len() < 2 || fields[0] != Sexp::Symbol("lir".into()) {
        return Err(CodecError::InvalidEnvelope);
    }
    match &fields[1] {
        Sexp::List(header) if header.len() == 2 && header[0] == Sexp::Symbol("schema".into()) => {
            match header[1] {
                Sexp::Uint(SCHEMA_VERSION) => Ok((
                    LirHeader {
                        family: WireFamily::Legacy,
                        version: SCHEMA_VERSION,
                        requires: Vec::new(),
                    },
                    2,
                )),
                Sexp::Uint(v) => Err(CodecError::UnsupportedSchema(v)),
                _ => Err(CodecError::InvalidEnvelope),
            }
        }
        Sexp::List(header) if header.len() == 2 && header[0] == Sexp::Symbol("format".into()) => {
            match header[1] {
                Sexp::Uint(v) if v == u64::from(CANONICAL_FORMAT_VERSION) => {
                    let Some(req_field) = fields.get(2) else {
                        return Err(CodecError::InvalidEnvelope);
                    };
                    let requires = parse_requires_field(req_field)?;
                    Ok((
                        LirHeader {
                            family: WireFamily::Canonical,
                            version: v,
                            requires,
                        },
                        3,
                    ))
                }
                Sexp::Uint(v) => Err(CodecError::UnsupportedFormat(v)),
                _ => Err(CodecError::InvalidEnvelope),
            }
        }
        _ => Err(CodecError::InvalidEnvelope),
    }
}

/// Parse only the envelope header (`(schema 1)` or `(format 1) (requires (...))`).
///
/// # Errors
/// Returns [`CodecError`] on syntax errors, invalid/hybrid envelopes, or unsupported versions.
pub fn decode_header(text: &str) -> Result<LirHeader, CodecError> {
    let parsed = sexp::parse(text).map_err(CodecError::Syntax)?;
    let Sexp::List(fields) = parsed else {
        return Err(CodecError::InvalidEnvelope);
    };
    let (header, _) = parse_envelope_header(&fields)?;
    Ok(header)
}

/// Parse either a legacy `(lir (schema 1) ...)` or canonical `(lir (format 1) (requires (...)) ...)`
/// document into an unvalidated [`Program`] together with its decoded [`LirHeader`].
///
/// Call [`crate::validate`] on the returned program before execution or emission.
///
/// # Errors
/// Returns [`CodecError`] on syntax errors, envelope/schema/format mismatches, hybrid headers,
/// or malformed nodes.
pub fn decode_with_header(text: &str) -> Result<DecodedLir, CodecError> {
    let parsed = sexp::parse(text).map_err(CodecError::Syntax)?;
    let Sexp::List(fields) = parsed else {
        return Err(CodecError::InvalidEnvelope);
    };
    let (header, body_start) = parse_envelope_header(&fields)?;

    let mut name: Option<String> = None;
    let mut seen_data = false;
    let mut seen_imports = false;
    let mut seen_entries = false;
    let mut seen_functions = false;
    let mut data = Vec::new();
    let mut imports = Vec::new();
    let mut entries = Vec::new();
    let mut functions = Vec::new();

    for field in &fields[body_start..] {
        let items = expect_list(field, "top-level field")?;
        if items.is_empty() {
            return Err(CodecError::Malformed("empty top-level field".to_owned()));
        }
        match expect_sym(&items[0], "field")? {
            "target" => return Err(CodecError::LegacyTargetField),
            "schema" | "format" | "requires" => {
                return Err(CodecError::Malformed(format!(
                    "unexpected header field `{}` in LIR body",
                    expect_sym(&items[0], "field")?
                )));
            }
            "name" => {
                if items.len() != 2 {
                    return Err(CodecError::Malformed("malformed name".to_owned()));
                }
                if name.is_some() {
                    return Err(CodecError::Malformed("duplicate field `name`".to_owned()));
                }
                name = Some(expect_str(&items[1], "name")?.to_owned());
            }
            "data" => {
                if seen_data {
                    return Err(CodecError::Malformed("duplicate field `data`".to_owned()));
                }
                seen_data = true;
                for obj in &items[1..] {
                    let o = expect_list(obj, "data obj")?;
                    if (o.len() != 6 && o.len() != 7) || expect_sym(&o[0], "obj")? != "obj" {
                        return Err(CodecError::Malformed("malformed data obj".to_owned()));
                    }
                    let id = DataId(parse_prefixed_id(&o[1], "data")?);
                    let dname = expect_str(&o[2], "data name")?.to_owned();
                    let al = expect_list(&o[3], "align")?;
                    let ro = expect_list(&o[4], "readonly")?;
                    let (section, by_idx) = if o.len() == 7 {
                        let sec = expect_list(&o[5], "section")?;
                        if sec.len() != 2 || expect_sym(&sec[0], "section")? != "section" {
                            return Err(CodecError::Malformed("malformed data section".to_owned()));
                        }
                        (Some(expect_str(&sec[1], "data section")?.to_owned()), 6)
                    } else {
                        (None, 5)
                    };
                    let by = expect_list(&o[by_idx], "bytes")?;
                    if al.len() != 2
                        || expect_sym(&al[0], "align")? != "align"
                        || ro.len() != 2
                        || expect_sym(&ro[0], "readonly")? != "readonly"
                        || by.is_empty()
                        || expect_sym(&by[0], "bytes")? != "bytes"
                    {
                        return Err(CodecError::Malformed("malformed data obj attrs".to_owned()));
                    }
                    let align = expect_u32(&al[1], "data align")?;
                    let readonly = match ro.get(1) {
                        Some(Sexp::Bool(b)) => *b,
                        _ => return Err(CodecError::Malformed("malformed readonly".to_owned())),
                    };
                    let bytes = by[1..]
                        .iter()
                        .map(|b| {
                            u8::try_from(expect_u32(b, "byte")?)
                                .map_err(|_| CodecError::Malformed("byte out of range".to_owned()))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    data.push(DataObject {
                        id,
                        name: dname,
                        align,
                        readonly,
                        section,
                        bytes,
                    });
                }
            }
            "imports" => {
                if seen_imports {
                    return Err(CodecError::Malformed(
                        "duplicate field `imports`".to_owned(),
                    ));
                }
                seen_imports = true;
                for imp in &items[1..] {
                    let il = expect_list(imp, "import")?;
                    if il.len() != 4 || expect_sym(&il[0], "import")? != "import" {
                        return Err(CodecError::Malformed("malformed import".to_owned()));
                    }
                    imports.push(Import {
                        id: ImportId(parse_prefixed_id(&il[1], "imp")?),
                        name: expect_str(&il[2], "import name")?.to_owned(),
                        sig: parse_sig(&il[3])?,
                    });
                }
            }
            "entries" => {
                if seen_entries {
                    return Err(CodecError::Malformed(
                        "duplicate field `entries`".to_owned(),
                    ));
                }
                seen_entries = true;
                for ent in &items[1..] {
                    let el = expect_list(ent, "entry")?;
                    if el.len() != 4 || expect_sym(&el[0], "entry")? != "entry" {
                        return Err(CodecError::Malformed("malformed entry".to_owned()));
                    }
                    let kname = expect_sym(&el[1], "entry kind")?;
                    let kind = EntryKind::from_name(kname)
                        .ok_or_else(|| CodecError::Malformed(format!("unknown entry `{kname}`")))?;
                    entries.push(Entry {
                        kind,
                        name: expect_str(&el[2], "entry name")?.to_owned(),
                        func: FuncId(parse_prefixed_id(&el[3], "fn")?),
                    });
                }
            }
            "functions" => {
                if seen_functions {
                    return Err(CodecError::Malformed(
                        "duplicate field `functions`".to_owned(),
                    ));
                }
                seen_functions = true;
                for f in &items[1..] {
                    functions.push(parse_function(f)?);
                }
            }
            other => return Err(CodecError::Malformed(format!("unknown field `{other}`"))),
        }
    }

    Ok(DecodedLir {
        header,
        program: Program {
            name: name.ok_or_else(|| CodecError::Malformed("missing `name`".to_owned()))?,
            data,
            imports,
            functions,
            entries,
        },
    })
}

/// Parse either a legacy `(lir (schema 1) ...)` or canonical `(lir (format 1) (requires (...)) ...)`
/// document into an unvalidated [`Program`].
///
/// Call [`crate::validate`] on the returned program before execution or emission.
///
/// # Errors
/// Returns [`CodecError`] on syntax errors, envelope/schema/format mismatches, or malformed nodes.
pub fn decode(text: &str) -> Result<Program, CodecError> {
    decode_with_header(text).map(|decoded| decoded.program)
}

#[cfg(test)]
#[path = "sexp_test.rs"]
mod tests;

#[cfg(test)]
#[path = "sexp_coverage_test.rs"]
mod coverage;
