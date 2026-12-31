//! Hand-built MIR console fixtures shared across Cranelift lowering and link-and-run tests.
//!
//! Defers allocation of the sink locals until each function's own locals and the fixture's
//! interner are available.

use radix_lexer::{Interner, Span, Symbol};
use radix_mir_core::{
    MirConstant, MirConversion, MirConversionFlavor, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirSermoOp, MirStatement, MirStatementKind,
    MirType,
};
use radix_types::{Primitive, Type, TypeTable};

const LINE: Symbol = Symbol(u32::MAX);

fn call(
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    destination: Option<MirPlace>,
    return_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span: Span::default(),
    }
}

/// Emit a deferred console-line placeholder statement expanded by [`finish`].
pub fn line(value: MirOperand, unit: MirType) -> MirStatement {
    call(
        MirIntrinsic::FormatString { template: LINE },
        vec![value],
        None,
        unit,
    )
}

/// Expand deferred [`line`] placeholders into concrete `consolum:dic` channel sends.
pub fn finish(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    linked: bool,
) -> (MirProgram, TypeTable, Interner) {
    let mut program = program.clone();
    let mut types = types.clone();
    let mut interner = interner.clone();
    let route = interner.intern("consolum:dic");
    let template = interner.intern(if linked { "§\n" } else { "§" });
    let text = MirType::semantic(types.primitive(Primitive::String));
    let handle = MirType::semantic(types.intern(Type::Struct(radix_hir::DefId(9000))));
    let base = types.intern(Type::Struct(radix_hir::DefId(9001)));
    let view = MirType::semantic(types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    )));
    for f in &mut program.functions {
        let mut next = f.locals.iter().map(|l| l.id.0 + 1).max().unwrap_or(0);
        for block in &mut f.blocks {
            for stmt in std::mem::take(&mut block.statements) {
                let MirStatementKind::RuntimeCall {
                    call:
                        MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatString { template: LINE },
                            args,
                            return_ty: unit,
                        },
                    ..
                } = stmt.kind
                else {
                    block.statements.push(stmt);
                    continue;
                };
                let place = |n| MirPlace::local(MirLocalId(next + n));
                let arg = |n| MirOperand::Place(place(n));
                for (id, ty) in [(next, handle), (next + 1, view), (next + 2, text)] {
                    f.locals.push(MirLocal {
                        id: MirLocalId(id),
                        name: None,
                        mutable: true,
                        ty,
                        span: Span::default(),
                    });
                }
                block.statements.extend([
                    call(
                        MirIntrinsic::ChannelOpen,
                        vec![MirOperand::Constant(MirConstant::String(route))],
                        Some(place(0)),
                        handle,
                    ),
                    call(
                        MirIntrinsic::Channel(MirSermoOp::SendView),
                        vec![arg(0)],
                        Some(place(1)),
                        view,
                    ),
                    call(
                        MirIntrinsic::FormatString { template },
                        args,
                        Some(place(2)),
                        text,
                    ),
                    call(
                        MirIntrinsic::Channel(MirSermoOp::Send),
                        vec![arg(1), arg(2)],
                        None,
                        unit,
                    ),
                ]);
                if linked {
                    // The archive queues sends; the console leaf serves its opener on materialization.
                    block.statements.extend([
                        call(
                            MirIntrinsic::ChannelSetOpener,
                            vec![arg(0), arg(2)],
                            None,
                            unit,
                        ),
                        call(
                            MirIntrinsic::Convert(MirConversion {
                                source_ty: handle,
                                target_ty: unit,
                                flavor: MirConversionFlavor::Runtime,
                                store: None,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            vec![arg(0)],
                            None,
                            unit,
                        ),
                    ]);
                }
                next += 3;
            }
        }
    }
    (program, types, interner)
}
