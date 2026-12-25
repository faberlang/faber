//! Direct, typed projection from compiler LIR (`radix_lir::Program`) to the
//! generated Norma LIR model (`faber_gen_norma::lir::decode::DecodedLir`).

mod ops;
#[cfg(faber_generated_norma)]
mod types;

#[cfg(faber_generated_norma)]
use faber_gen_norma::lir::{decode::DecodedLir, ir as d, program as p, types as t};
use radix_lir as s;

pub use ops::{EncodedConstant, encode_constant};

/// Whether Stage-1 generated Norma LIR types were compiled into this bridge.
pub const fn is_available() -> bool {
    cfg!(faber_generated_norma)
}

/// Validate a compiler `radix_lir::Program` and derive its canonical format
/// version and sorted, deduplicated feature tags.
///
/// # Errors
///
/// Returns an `invalid LIR: ...` message when `radix_lir::validate` rejects `program`.
pub fn validate_and_header(program: &s::Program) -> Result<(i64, Vec<String>), String> {
    s::validate(program).map_err(|errors| format!("invalid LIR: {errors:?}"))?;
    Ok((
        i64::from(s::sexp::CANONICAL_FORMAT_VERSION),
        s::capability::required_feature_tags(program),
    ))
}

/// Validate and project a compiler `radix_lir::Program` directly into
/// `faber_gen_norma::lir::decode::DecodedLir` without S-expression serialization.
///
/// # Errors
///
/// Returns an error if `radix_lir::validate` rejects `program`, or if any
/// constant cannot be represented losslessly (such as a signalling `f32` `NaN`).
#[cfg(faber_generated_norma)]
pub fn convert(program: &s::Program) -> Result<DecodedLir, String> {
    let (version, requires) = validate_and_header(program)?;
    Ok(DecodedLir {
        header: t::LirHeader {
            family: t::WireFamily::Canonical,
            version,
            requires,
        },
        prog: p::Program {
            name: program.name.clone(),
            data: program
                .data
                .iter()
                .map(|v| p::DataObject {
                    id: v.id.0.into(),
                    name: v.name.clone(),
                    align: v.align.into(),
                    readonly: v.readonly,
                    section: v.section.clone(),
                    bytes: v.bytes.clone(),
                })
                .collect(),
            imports: program
                .imports
                .iter()
                .map(|v| p::Import {
                    id: v.id.0.into(),
                    name: v.name.clone(),
                    sig: types::sig(&v.sig),
                })
                .collect(),
            entries: program
                .entries
                .iter()
                .map(|v| p::Entry {
                    name: v.name.clone(),
                    func: v.func.0.into(),
                    kind: match v.kind {
                        s::EntryKind::Main => p::EntryKind::Main,
                        s::EntryKind::Test => p::EntryKind::Test,
                        s::EntryKind::Export => p::EntryKind::Export,
                    },
                })
                .collect(),
            functions: program
                .functions
                .iter()
                .map(function)
                .collect::<Result<_, _>>()?,
        },
    })
}

#[cfg(faber_generated_norma)]
fn function(v: &s::Function) -> Result<p::Function, String> {
    Ok(p::Function {
        id: v.id.0.into(),
        name: v.name.clone(),
        sig: types::sig(&v.sig),
        section: v.section.clone(),
        slots: v
            .slots
            .iter()
            .map(|x| p::StackSlot {
                id: x.id.0.into(),
                size: x.size.into(),
                align: x.align.into(),
                kind: match x.kind {
                    s::SlotKind::Local => p::SlotKind::Local,
                    s::SlotKind::OutParam => p::SlotKind::OutParam,
                },
            })
            .collect(),
        blocks: v.blocks.iter().map(block).collect::<Result<_, _>>()?,
    })
}

#[cfg(faber_generated_norma)]
fn bindings(v: &[(s::ValId, s::Ty)]) -> Vec<d::ValBinding> {
    v.iter()
        .map(|(id, ty)| d::ValBinding {
            val: id.0.into(),
            ty: types::ty(*ty),
        })
        .collect()
}

#[cfg(faber_generated_norma)]
pub(crate) fn vals(v: &[s::ValId]) -> Vec<i64> {
    v.iter().map(|v| v.0.into()).collect()
}

#[cfg(faber_generated_norma)]
fn block(v: &s::Block) -> Result<d::Block, String> {
    Ok(d::Block {
        id: v.id.0.into(),
        hint: match v.hint {
            s::BlockHint::Normal => d::BlockHint::Normal,
            s::BlockHint::Cold => d::BlockHint::Cold,
        },
        params: bindings(&v.params),
        insts: v
            .insts
            .iter()
            .map(|i| {
                Ok(d::Inst {
                    results: bindings(&i.results),
                    op: ops::op(&i.op)?,
                })
            })
            .collect::<Result<_, String>>()?,
        term: term(&v.term),
    })
}

#[cfg(faber_generated_norma)]
fn term(v: &s::Term) -> d::Term {
    match v {
        s::Term::Jump { target, args } => d::Term::Jump {
            target: target.0.into(),
            args: vals(args),
        },
        s::Term::Branch {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } => d::Term::Branch {
            cond: cond.0.into(),
            then_bb: then_bb.0.into(),
            then_args: vals(then_args),
            else_bb: else_bb.0.into(),
            else_args: vals(else_args),
        },
        s::Term::Switch {
            val,
            cases,
            default_bb,
            default_args,
        } => d::Term::Switch {
            val: val.0.into(),
            cases: cases
                .iter()
                .map(|c| d::SwitchCase {
                    value: c.value,
                    target: c.target.0.into(),
                    args: vals(&c.args),
                })
                .collect(),
            default_bb: default_bb.0.into(),
            default_args: vals(default_args),
        },
        s::Term::Return { vals: v } => d::Term::Return { vals: vals(v) },
        s::Term::Trap { kind, site } => d::Term::Trap {
            kind: types::trap(*kind),
            site: (*site).into(),
        },
        s::Term::Unreachable => d::Term::Unreachable,
    }
}

#[cfg(test)]
#[path = "bridge_test.rs"]
mod tests;
