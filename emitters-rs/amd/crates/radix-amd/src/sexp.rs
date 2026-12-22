//! Deterministic, readable S-expression rendering.
use crate::ir::*;
use crate::reg::*;
use crate::target::AccumAlias;
use std::fmt::Write;

fn preg(r: PReg) -> String {
    match r {
        PReg::General { bank, index, width } => format!("({bank:?} {index} {width})"),
        PReg::Special(s) => format!("{s:?}"),
    }
}
fn ty(t: Type) -> String {
    match t {
        Type::Reg { bank, width } => format!("(reg {bank:?} {width})"),
        Type::LaneMask { words } => format!("(lane-mask {words})"),
        Type::ScalarBool => "scalar-bool".into(),
    }
}
fn register(reg: Register) -> String {
    match reg {
        Register::Virtual(v) => format!("%{}", v.0),
        Register::Physical(p) => preg(p),
        Register::Literal(bits) => format!("(literal 0x{bits:08x})"),
    }
}
fn operand(o: &Operand) -> String {
    let r = register(o.reg);
    let mut s = format!("({:?} {r} {}", o.access, ty(o.ty));
    if let Some(f) = o.fixed {
        write!(s, " (fixed {})", preg(f)).unwrap();
    }
    if let Some(t) = o.tied {
        write!(s, " (tied {t})").unwrap();
    }
    if o.implicit {
        s.push_str(" implicit");
    }
    s.push(')');
    s
}
fn edge(e: &Edge) -> String {
    let mut s = format!("(edge b{}", e.target.0);
    for a in &e.args {
        write!(s, " {}", operand(a)).unwrap();
    }
    s.push(')');
    s
}
fn op(op: &Op) -> String {
    match op {
        Op::SaveExec => "save-exec".into(),
        Op::MaskAnd => "mask-and".into(),
        Op::MaskAndNot => "mask-and-not".into(),
        Op::RestoreExec => "restore-exec".into(),
        Op::Constant(value) => format!("(constant {value})"),
        Op::KernargPointer { offset } => format!("(kernarg-pointer {offset})"),
        Op::ThreadIdX => "thread-id-x".into(),
        Op::GroupIdX => "group-id-x".into(),
        Op::ZeroExtend32 => "zero-extend-32".into(),
        Op::GlobalAddress => "global-address".into(),
        Op::FloatAdd { contract } => format!("(float-add contract={contract})"),
        Op::Arithmetic(op) => format!("(arithmetic {op:?})"),
        Op::Selected(name) => format!("(selected {name:?})"),
        Op::VMov => "v_mov".into(),
        Op::Address(space) => format!("(address {space:?})"),
        Op::Memory { space, effect } => format!("(memory {space:?} {effect:?})"),
        Op::Wait { completion, space } => format!("(wait {completion:?} {space:?})"),
        Op::Fence {
            scope,
            effect,
            order,
        } => format!("(fence {scope:?} {effect:?} {order:?})"),
        Op::WorkgroupBarrier => "workgroup-barrier".into(),
    }
}
/// Render all profile, CFG and operand information in stable input order.
pub fn dump(m: &Module) -> String {
    let p = &m.profile;
    let mut s = format!(
        "(module\n  (stage {:?})\n  (profile {:?} (wave {:?}) (sgpr {} {}) (vgpr {} {})",
        m.stage, p.name, p.wave, p.sgpr.count, p.sgpr.granule, p.vgpr.count, p.vgpr.granule
    );
    if let Some(a) = p.accum {
        s.push_str(&format!(" (accum {} {}", a.bank.count, a.bank.granule));
        match a.alias {
            AccumAlias::Separate => s.push_str(" separate"),
            AccumAlias::SharedPool {
                offset_alignment,
                minimum_offset,
                ceiling,
            } => write!(
                s,
                " (shared-pool {offset_alignment} {minimum_offset} {ceiling})"
            )
            .unwrap(),
        }
        s.push(')');
    } else {
        s.push_str(" (accum none)");
    }
    write!(
        s,
        " (special {} {} {} {}) (valu-ports {} {}) (valu-constant-bus {}) (tuple-widths",
        p.special.exec,
        p.special.vcc,
        p.special.scc,
        p.special.m0,
        p.valu_sgpr_ports,
        p.valu_literal_ports,
        p.valu_constant_bus_ports
    )
    .unwrap();
    for w in p.tuple_widths {
        write!(s, " {w}").unwrap();
    }
    s.push_str("))\n");
    for k in &m.kernels {
        writeln!(s, "  (kernel {:?}", k.name).unwrap();
        for b in &k.blocks {
            write!(s, "    (block b{} (params", b.id.0).unwrap();
            for p in &b.params {
                write!(s, " ({} {})", register(p.reg), ty(p.ty)).unwrap();
            }
            s.push_str(")\n");
            for i in &b.instructions {
                write!(s, "      ({}", op(&i.op)).unwrap();
                for o in &i.operands {
                    write!(s, " {}", operand(o)).unwrap();
                }
                s.push_str(")\n");
            }
            let t = match &b.terminator {
                None => "(missing-terminator)".into(),
                Some(Terminator::Return) => "(return)".into(),
                Some(Terminator::Branch(e)) => format!("(branch {})", edge(e)),
                Some(Terminator::BranchIf {
                    condition,
                    then_edge,
                    else_edge,
                }) => format!(
                    "(branch-if {} {} {})",
                    operand(condition),
                    edge(then_edge),
                    edge(else_edge)
                ),
                Some(Terminator::BranchExecZero { zero, nonzero }) => {
                    format!("(branch-exec-zero {} {})", edge(zero), edge(nonzero))
                }
            };
            writeln!(s, "      {t})").unwrap();
        }
        s.push_str("  )\n");
    }
    s.push_str(")\n");
    s
}
