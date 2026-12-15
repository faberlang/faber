//! A stable, deterministic text dump of a [`Program`], for golden tests and
//! `faber debug device-kernels`.
//!
//! The format is line oriented: one declaration or statement per line, two
//! spaces of indentation per nesting level, explicit types everywhere a type
//! is known, and fully parenthesized infix expressions. Output depends only
//! on the program's data (no hash-map order, no addresses), so equal programs
//! dump to equal text.
//!
//! ```text
//! program <name> target=<id> tier=<default|relaxed|unsafe> determinism=<bounded|deterministic>
//! select <predicate>                                  (only when present)
//! scratch <name>: <type>[<len>] init=<zero|undefined>
//! extent <buffer>.<axis> <- <buffer>.<axis>           (one per extent-map entry)
//! stage <n>
//!   launch workgroup=[x, y, z] grid=[x, y, z]
//!   span <split-lanes|split-workgroups|replicate|first> ...   (only when not first=unstated)
//!   kernel <name>
//!     param buffer <name>: <elem> <access> align=<element|N>
//!     param extent <buffer>.<axis>
//!     param scalar <name>: <type>
//!     param range <name>
//!     shared <name>: <type>[<len>] stride=<n|none> max=<n|none>
//!     private <name>: <type>[<len>] max=<n|none>
//!     body
//!       let v0 = <expr>
//!       var v1: <type>
//!       v1 = <expr>
//!       store <space>:<name>[<index>] = <expr> width=<n> policy=<policy>
//!       if <expr> {  ...  } else {  ...  }
//!       for v2 in <from>..<to> step <size> {  ...  }
//!       loop {  ...  }
//!       break | return | barrier
//!       atomic <op> <place> <- <expr> [expected <expr>] scope=<s> order=<o> [-> v3]
//!       fence scope=<s> order=<o>
//!       fold v4: <type> = <op> scope=<s> order=<order> over v5 in 0..<count> of <expr>
//!       scan <op> <inclusive|exclusive> order=blocked(<block>, <carry>) over v6 in 0..<count> of <expr> -> <place>
//!       frag_fill f0 <elem> <m>x<n>x<k> <expr>
//!       frag_load f0 <elem> <m>x<n>x<k> <place> pitch=<expr> transpose=<bool>
//!       frag_store f0 <place> pitch=<expr>
//!       tile_mma <elem> <m>x<n>x<k> f2 += f0 * f1
//!       fault code=<n> [detail <expr>]
//! ```
//!
//! Expressions: constants carry their type (`3u32`, `1.0f32`, `true`);
//! locals are `v<n>`; operators are infix and parenthesized; every other
//! operation is `name(args)` with keyword arguments for its non-operand
//! fields (`load(global:in[v1], width=4, align=element)`).

use crate::fold::{Domain, Fold, FoldOrder};
use crate::ir::{ArithOp, Block, Constant, Expr, Place, Stmt};
use crate::param::{AlignFact, Param};
use crate::program::{ClassPredicate, Kernel, Program, RoutineCall, RoutineOp, StageWork};
use crate::scan::{Scan, ScanOrder};
use std::fmt::Write as _;

/// Render `program` in the stable dump format.
pub fn dump(program: &Program) -> String {
    let mut out = Dumper {
        text: String::new(),
        depth: 0,
    };
    out.program(program);
    out.text
}

struct Dumper {
    text: String,
    depth: usize,
}

fn arith_symbol(op: ArithOp) -> &'static str {
    match op {
        ArithOp::Add => "+",
        ArithOp::Sub => "-",
        ArithOp::Mul => "*",
        ArithOp::Div => "/",
        ArithOp::Rem => "%",
        ArithOp::BitAnd => "&",
        ArithOp::BitOr => "|",
        ArithOp::BitXor => "^",
        ArithOp::Shl => "<<",
        ArithOp::Shr => ">>",
        ArithOp::And => "&&",
        ArithOp::Or => "||",
        ArithOp::WrapAdd => "+%",
        ArithOp::WrapSub => "-%",
        ArithOp::WrapMul => "*%",
        ArithOp::WrapShl => "<<%",
    }
}

fn option_name<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "none".to_owned(), |v| v.to_string())
}

fn predicate(p: &ClassPredicate) -> String {
    match p {
        ClassPredicate::Always => "always".to_owned(),
        ClassPredicate::Compare { lhs, op, rhs } => format!("({lhs} {} {rhs})", op.symbol()),
        ClassPredicate::All(parts) => format!(
            "all({})",
            parts.iter().map(predicate).collect::<Vec<_>>().join(", ")
        ),
        ClassPredicate::Any(parts) => format!(
            "any({})",
            parts.iter().map(predicate).collect::<Vec<_>>().join(", ")
        ),
        ClassPredicate::Not(inner) => format!("not({})", predicate(inner)),
    }
}

fn constant(c: &Constant) -> String {
    match c {
        Constant::Bool(value) => value.to_string(),
        Constant::Int { ty, value } => format!("{value}{ty}"),
        Constant::Float { ty, value } => format!("{value:?}{ty}"),
    }
}

fn place(p: &Place) -> String {
    format!("{}:{}[{}]", p.space().name(), p.name(), expr(p.index()))
}

fn args(list: &[&Expr]) -> String {
    list.iter().map(|e| expr(e)).collect::<Vec<_>>().join(", ")
}

fn expr(e: &Expr) -> String {
    match e {
        Expr::Const(c) => constant(c),
        Expr::Var(v) => format!("v{}", v.0),
        Expr::ScalarOf(name) => format!("scalar({name})"),
        Expr::FieldOf { param, field } => format!("field({param}.{field})"),
        Expr::Unary(op, a) => format!("{}({})", op.name(), expr(a)),
        Expr::Arith(op, a, b) => format!("({} {} {})", expr(a), arith_symbol(*op), expr(b)),
        Expr::Fma(a, b, c) => format!("fma({})", args(&[a, b, c])),
        Expr::Compare(op, a, b) => format!("({} {} {})", expr(a), op.symbol(), expr(b)),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => format!("select({})", args(&[cond, then, otherwise])),
        Expr::Convert {
            value,
            to,
            policy,
            rounding,
        } => {
            format!(
                "convert<{to}>({}, policy={}, rounding={})",
                expr(value),
                policy.name(),
                rounding.name()
            )
        }
        Expr::Bitcast { value, to } => format!("bitcast<{to}>({})", expr(value)),
        Expr::Math { func, args: list } => format!(
            "{}({})",
            func.name(),
            args(&list.iter().collect::<Vec<_>>())
        ),
        Expr::Load { from, width, align } => {
            let align = align_name(*align);
            format!(
                "load({}, width={}, align={align})",
                place(from),
                width.lanes()
            )
        }
        Expr::PackedLoad { from, width, align } => {
            let align = align_name(*align);
            format!(
                "packed_load({}, bytes={}, align={align})",
                place(from),
                width.lanes()
            )
        }
        Expr::IntDot {
            a,
            b,
            acc,
            a_signed,
            b_signed,
        } => format!(
            "int_dot({}, a={}, b={})",
            args(&[a, b, acc]),
            if *a_signed { "signed" } else { "unsigned" },
            if *b_signed { "signed" } else { "unsigned" },
        ),
        Expr::FloatFromBits { bits, format } => {
            format!("float_from_bits({}, {})", expr(bits), format.name())
        }
        Expr::FloatToBits { value, format } => {
            format!("float_to_bits({}, {})", expr(value), format.name())
        }
        Expr::Extract { vector, lane } => format!("extract({}, {lane})", expr(vector)),
        Expr::Pack { lanes: list } => format!("pack({})", args(&list.iter().collect::<Vec<_>>())),
        Expr::Dot { a, b, width, .. } => format!(
            "dot({}, width={}, order=target)",
            args(&[a, b]),
            width.lanes()
        ),
        Expr::MulHi(a, b) => format!("mulhi({})", args(&[a, b])),
        Expr::Word { op, carrier, a, b } => {
            format!("word.{}<{}>({})", op.name(), carrier.name(), args(&[a, b]))
        }
        Expr::Overflows { op, carrier, a, b } => {
            format!(
                "overflows.{}<{}>({})",
                op.name(),
                carrier.name(),
                args(&[a, b])
            )
        }
        Expr::Decimal { op, args: list } => format!(
            "decimal.{}({})",
            op.name(),
            args(&list.iter().collect::<Vec<_>>())
        ),
        Expr::SubgroupBroadcast { value, lane } => {
            format!("subgroup_broadcast({})", args(&[value, lane]))
        }
        Expr::SubgroupShuffle { value, src_lane } => {
            format!("subgroup_shuffle({})", args(&[value, src_lane]))
        }
        Expr::WorkgroupBroadcast { value } => {
            format!("workgroup_broadcast({})", args(&[value]))
        }
        Expr::ThreadId(axis) => format!("thread_id.{}", axis.name()),
        Expr::GroupId(axis) => format!("group_id.{}", axis.name()),
        Expr::GroupSize(axis) => format!("group_size.{}", axis.name()),
        Expr::SubgroupLane => "subgroup_lane".to_owned(),
        Expr::SubgroupWidth => "subgroup_width".to_owned(),
        Expr::ExtentOf { buffer, axis } => format!("extent({buffer}.{axis})"),
        Expr::RangeOf(name) => format!("range({name})"),
        Expr::SlabOriginOf(buffer) => format!("slab_origin({buffer})"),
    }
}

fn align_name(align: AlignFact) -> String {
    match align {
        AlignFact::Element => "element".to_owned(),
        AlignFact::Bytes(n) => n.to_string(),
    }
}

fn order(o: &FoldOrder) -> String {
    match o {
        FoldOrder::Defined { partials, grid, .. } => {
            let grid = match grid {
                None => "none".to_owned(),
                Some(stage) => format!("({}, {})", stage.partials, stage.combine.name()),
            };
            format!("defined(partials={partials}, tree=halving, grid={grid})")
        }
        FoldOrder::Target => "target".to_owned(),
    }
}

fn domain(d: &Domain) -> String {
    format!("v{} in 0..{} of {}", d.index.0, d.count, expr(&d.elem))
}

impl Dumper {
    fn line(&mut self, text: &str) {
        for _ in 0..self.depth {
            self.text.push_str("  ");
        }
        self.text.push_str(text);
        self.text.push('\n');
    }

    fn program(&mut self, program: &Program) {
        self.line(&format!(
            "program {} target={} tier={} determinism={}",
            program.name,
            program.target,
            program.tier.label(),
            program.determinism.name()
        ));
        if let Some(selection) = &program.selection {
            self.line(&format!("select {}", predicate(selection)));
        }
        for scratch in &program.scratch {
            self.line(&format!(
                "scratch {}: {}[{}] init={}",
                scratch.name,
                scratch.elem,
                scratch.len,
                scratch.init.name()
            ));
        }
        for entry in &program.extent_map.entries {
            self.line(&format!(
                "extent {}.{} <- {}.{}",
                entry.logical.0, entry.logical.1, entry.physical.0, entry.physical.1
            ));
        }
        for (index, stage) in program.stages.iter().enumerate() {
            self.line(&format!("stage {index}"));
            self.depth += 1;
            let shape = |s: &[crate::size::Size; 3]| format!("[{}, {}, {}]", s[0], s[1], s[2]);
            self.line(&format!(
                "launch workgroup={} grid={}",
                shape(&stage.launch.workgroup),
                shape(&stage.launch.grid)
            ));
            if let Some(span) = span_line(&stage.span) {
                self.line(&span);
            }
            match &stage.work {
                StageWork::Kernel(kernel) => self.kernel(kernel),
                StageWork::Routine(call) => self.routine(call),
            }
            self.depth -= 1;
        }
    }

    fn routine(&mut self, call: &RoutineCall) {
        match &call.op {
            RoutineOp::Gemm {
                left,
                right,
                out,
                m,
                k,
                n,
            } => self.line(&format!(
                "routine {} gemm({left}, {right}, {out}; {m}, {k}, {n})",
                call.name
            )),
        }
    }

    fn kernel(&mut self, kernel: &Kernel) {
        self.line(&format!("kernel {}", kernel.name));
        self.depth += 1;
        for param in &kernel.params {
            let text = match param {
                Param::Buffer {
                    name,
                    elem,
                    access,
                    align,
                } => {
                    let align = align_name(*align);
                    format!(
                        "param buffer {name}: {elem} {} align={align}",
                        access.name()
                    )
                }
                Param::Extent { buffer, axis } => format!("param extent {buffer}.{axis}"),
                Param::Scalar { name, ty } => format!("param scalar {name}: {ty}"),
                Param::Range { name } => format!("param range {name}"),
                Param::SlabOrigin { buffer } => format!("param slab_origin {buffer}"),
                Param::Constants { name, slots } => format!("param constants {name} {slots:?}"),
            };
            self.line(&text);
        }
        for array in &kernel.shared {
            self.line(&format!(
                "shared {}: {}[{}] stride={} max={}",
                array.name,
                array.elem,
                array.len,
                option_name(array.stride),
                option_name(array.max_len)
            ));
        }
        for array in &kernel.private {
            let init = array
                .init
                .as_ref()
                .map_or(String::new(), |values| format!(" init=[{}]", values.len()));
            self.line(&format!(
                "private {}: {}[{}] max={}{init}",
                array.name,
                array.elem,
                array.len,
                option_name(array.max_len)
            ));
        }
        self.line("body");
        self.depth += 1;
        self.block(&kernel.body);
        self.depth -= 2;
    }

    fn block(&mut self, block: &Block) {
        for stmt in block {
            self.stmt(stmt);
        }
    }

    fn nested(&mut self, header: &str, body: &Block) {
        self.line(&format!("{header} {{"));
        self.depth += 1;
        self.block(body);
        self.depth -= 1;
        self.line("}");
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let { var, value } => self.line(&format!("let v{} = {}", var.0, expr(value))),
            Stmt::Var { var, ty } => self.line(&format!("var v{}: {ty}", var.0)),
            Stmt::Assign { var, value } => self.line(&format!("v{} = {}", var.0, expr(value))),
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align,
            } => self.line(&format!(
                "store {} = {} width={} policy={} align={}",
                place(target),
                expr(value),
                width.lanes(),
                policy.name(),
                align_name(*align)
            )),
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                self.nested(&format!("if {}", expr(cond)), then_block);
                if !else_block.is_empty() {
                    self.nested("else", else_block);
                }
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => {
                let law = law.map_or_else(String::new, |law| format!(" law {}", law.name()));
                self.nested(
                    &format!(
                        "for v{} in {}..{} step {step}{law}",
                        var.0,
                        expr(from),
                        expr(to)
                    ),
                    body,
                );
            }
            Stmt::Loop { body } => self.nested("loop", body),
            Stmt::Break => self.line("break"),
            Stmt::Return => self.line("return"),
            Stmt::Barrier => self.line("barrier"),
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                scope,
                order,
                result,
            } => {
                let mut text = format!("atomic {} {} <- {}", op.name(), place(target), expr(value));
                if let Some(expected) = expected {
                    let _ = write!(text, " expected {}", expr(expected));
                }
                let _ = write!(text, " scope={} order={}", scope.name(), order.name());
                if let Some(result) = result {
                    let _ = write!(text, " -> v{}", result.0);
                }
                self.line(&text);
            }
            Stmt::Fence { scope, order } => self.line(&format!(
                "fence scope={} order={}",
                scope.name(),
                order.name()
            )),
            Stmt::Fold(fold) => self.fold(fold),
            Stmt::Scan(scan) => self.scan(scan),
            Stmt::FragFill { frag, spec, value } => self.line(&format!(
                "frag_fill f{} {} {}x{}x{} {}",
                frag.0,
                spec.elem,
                spec.shape.m,
                spec.shape.n,
                spec.shape.k,
                expr(value)
            )),
            Stmt::FragLoad {
                frag,
                spec,
                from,
                pitch,
                transpose,
            } => self.line(&format!(
                "frag_load f{} {} {}x{}x{} {} pitch={} transpose={transpose}",
                frag.0,
                spec.elem,
                spec.shape.m,
                spec.shape.n,
                spec.shape.k,
                place(from),
                expr(pitch)
            )),
            Stmt::FragStore {
                frag,
                to,
                pitch,
                epilogue,
            } => {
                self.line(&format!(
                    "frag_store f{} {} pitch={}{}",
                    frag.0,
                    place(to),
                    expr(pitch),
                    if epilogue.is_some() { " epilogue" } else { "" }
                ));
            }
            Stmt::TileMma { spec, a, b, acc } => self.line(&format!(
                "tile_mma {} {}x{}x{} f{} += f{} * f{}",
                spec.elem, spec.shape.m, spec.shape.n, spec.shape.k, acc.0, a.0, b.0
            )),
            Stmt::Matmul2d {
                tile_m,
                tile_n,
                simdgroups,
                transpose_right,
                elem,
                acc,
                out_elem,
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
            } => self.line(&format!(
                "matmul2d {}->{}/{} {}x{} sg={} {} {} = {} * {} ({}, {}, {}) @ ({}, {})",
                elem,
                acc,
                out_elem,
                tile_m,
                tile_n,
                simdgroups,
                if *transpose_right { "nt" } else { "nn" },
                place(c),
                place(a),
                place(b),
                expr(m),
                expr(n),
                expr(k),
                expr(tile_row),
                expr(tile_col),
            )),
            Stmt::Fault(record) => {
                let mut text = format!("fault code={}", record.code);
                if let Some(detail) = &record.detail {
                    let _ = write!(text, " detail {}", expr(detail));
                }
                self.line(&text);
            }
        }
    }

    fn fold(&mut self, fold: &Fold) {
        self.line(&format!(
            "fold v{}: {} = {} scope={} order={} over {}",
            fold.result.0,
            fold.ty,
            fold.op.name(),
            fold.scope.name(),
            order(&fold.order),
            domain(&fold.domain)
        ));
    }

    fn scan(&mut self, scan: &Scan) {
        let order = match &scan.order {
            ScanOrder::Blocked { block, carry_order } => {
                format!("blocked({block}, {})", carry_order.name())
            }
            ScanOrder::TwoLevel {
                block,
                group,
                carry_order,
            } => format!("two-level({block}, {group}, {})", carry_order.name()),
        };
        self.line(&format!(
            "scan {} {} order={} over {} -> {}",
            scan.op.name(),
            scan.total.name(),
            order,
            domain(&scan.domain),
            place(&scan.output)
        ));
    }
}

/// The `span` line of a stage, or `None` for the default (first, unstated).
fn read_window(read: &crate::program::ReadWindow) -> String {
    use crate::program::WriteTarget;
    let target = match &read.target {
        WriteTarget::Buffer(name) => format!("buffer {name}"),
        WriteTarget::Scratch(name) => format!("scratch {name}"),
    };
    let relative = read.relative.as_ref().map(|r| {
        if r.align_rows == 1 {
            format!(
                "relative({},{},{})",
                r.bytes_per_unit, r.before_bytes, r.after_bytes
            )
        } else {
            format!(
                "relative({},{},{},align={})",
                r.bytes_per_unit, r.before_bytes, r.after_bytes, r.align_rows
            )
        }
    });
    let absolute = read
        .absolute
        .as_ref()
        .map(|(offset, length)| format!("absolute({offset},{length})"));
    format!(
        "{target}: {}",
        [relative, absolute]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" ")
    )
}

/// The `span` line of a stage, or `None` for the default (first, unstated).
fn span_line(span: &crate::program::StageSpan) -> Option<String> {
    use crate::program::{SpanReason, StageSpan, WriteTarget};
    let owned = |owned: &[crate::program::OwnedWrite]| {
        owned
            .iter()
            .map(|w| {
                let target = match &w.target {
                    WriteTarget::Buffer(name) => format!("buffer {name}"),
                    WriteTarget::Scratch(name) => format!("scratch {name}"),
                };
                let direction = match w.order {
                    crate::program::UnitOrder::Ascending => "",
                    crate::program::UnitOrder::Mirrored => " mirrored",
                };
                format!(
                    "{target}:{} of {}{direction}",
                    w.bytes_per_unit, w.total_bytes
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    match span {
        StageSpan::First {
            reason: SpanReason::Unstated,
        } => None,
        StageSpan::First { reason } => Some(format!("span first reason={}", reason.name())),
        StageSpan::Replicate => Some("span replicate".to_owned()),
        StageSpan::SplitLanes {
            range,
            lanes,
            owned: o,
            reads,
        } => Some(format!(
            "span split-lanes range={range} lanes={lanes} owns [{}] reads [{}]",
            owned(o),
            reads.iter().map(read_window).collect::<Vec<_>>().join(", ")
        )),
        StageSpan::SplitWorkgroupsTiled {
            range,
            workgroups_per_unit,
            tile,
            owned: o,
            reads,
        } => Some(format!(
            "span split-workgroups-tiled range={range} workgroups_per_unit={workgroups_per_unit} rows={} columns={} stride={} owns [{}] reads [{}]",
            tile.rows,
            tile.columns,
            tile.stride_bytes,
            owned(o),
            reads.iter().map(read_window).collect::<Vec<_>>().join(", ")
        )),
        StageSpan::SplitWorkgroups {
            range,
            workgroups_per_unit,
            owned: o,
            reads,
        } => Some(format!(
            "span split-workgroups range={range} workgroups_per_unit={workgroups_per_unit} owns [{}] reads [{}]",
            owned(o),
            reads.iter().map(read_window).collect::<Vec<_>>().join(", ")
        )),
    }
}
