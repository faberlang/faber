//! Wasm host answer shim expressed entirely in ordinary LIR.

use crate::{LowerError, refuse};
use radix_lir::{
    Block, BlockHint, BlockId, CallConv, CmpOp, Constant, ConvertOp, DataId, DataObject, Entry,
    EntryKind, FuncId, Function, Import, ImportId, Inst, Op, Program, Sig, Term, Ty, ValId,
};
use std::collections::{HashMap, HashSet};

const ANSWER: &str = "__faber_answer";
const FROM_MEM: &str = "__faber_rt_v1_text_from_mem";
const TEXT_EQ: &str = "__faber_rt_v1_text_eq";
const PARSE_INT: &str = "__faber_rt_v1_text_parse_integer";
const PARSE_FLOAT: &str = "__faber_rt_v1_text_parse_float";
const FROM_INT: &str = "__faber_rt_v1_text_from_i64";
const FROM_FLOAT: &str = "__faber_rt_v1_text_from_f64";
const FROM_BOOL: &str = "__faber_rt_v1_text_from_bool";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueShape {
    Void,
    Text,
    Int,
    Float,
    Bool,
}

fn next_id(ids: impl Iterator<Item = u32>) -> Result<u32, LowerError> {
    ids.max()
        .map_or(Some(0), |id| id.checked_add(1))
        .ok_or_else(|| refuse("wasm32-answer-id-overflow", ANSWER))
}

fn import(
    existing: &HashMap<&str, &Import>,
    symbols: &HashSet<&str>,
    pending: &mut Vec<Import>,
    next: &mut u32,
    name: &str,
    params: Vec<Ty>,
    ret: Ty,
) -> Result<ImportId, LowerError> {
    if symbols.contains(name) {
        return Err(refuse("wasm32-answer-symbol-conflict", name));
    }
    let sig = Sig {
        params,
        rets: vec![ret],
        cc: CallConv::PlatformC,
    };
    if let Some(imp) = existing.get(name) {
        if imp.sig != sig {
            return Err(refuse("wasm32-answer-import-conflict", name));
        }
        return Ok(imp.id);
    }
    let id = ImportId(*next);
    *next = next
        .checked_add(1)
        .ok_or_else(|| refuse("wasm32-answer-id-overflow", ANSWER))?;
    pending.push(Import {
        id,
        name: name.to_owned(),
        sig,
    });
    Ok(id)
}

struct Builder {
    next: u32,
}
impl Builder {
    fn value(&mut self, insts: &mut Vec<Inst>, ty: Ty, op: Op) -> ValId {
        let id = ValId(self.next);
        self.next += 1;
        insts.push(Inst {
            results: vec![(id, ty)],
            op,
        });
        id
    }
    fn convert(&mut self, insts: &mut Vec<Inst>, op: ConvertOp, src: ValId, dst: Ty) -> ValId {
        self.value(insts, dst, Op::Convert { op, src, dst })
    }
}

fn route_shape(f: &Function, name: &str) -> Result<(ValueShape, ValueShape), LowerError> {
    let input = match f.sig.params.as_slice() {
        [Ty::Ptr] => ValueShape::Void,
        [Ty::Ptr, Ty::Ptr] => ValueShape::Text,
        [Ty::Ptr, Ty::I64] => ValueShape::Int,
        [Ty::Ptr, Ty::F64] => ValueShape::Float,
        _ => return Err(refuse("wasm32-answer-route-signature", name)),
    };
    let output = match f.sig.rets.as_slice() {
        [] => ValueShape::Void,
        [Ty::Ptr] => ValueShape::Text,
        [Ty::I64] => ValueShape::Int,
        [Ty::F64] => ValueShape::Float,
        [Ty::I8] => ValueShape::Bool,
        _ => return Err(refuse("wasm32-answer-route-signature", name)),
    };
    i32::try_from(name.len()).map_err(|_| refuse("wasm32-answer-route-too-long", name))?;
    Ok((input, output))
}

struct BlockImports {
    from_mem: ImportId,
    text_eq: ImportId,
    canonical_arity: Option<usize>,
    parse_int: Option<ImportId>,
    parse_float: Option<ImportId>,
    from_int: Option<ImportId>,
    from_float: Option<ImportId>,
    from_bool: Option<ImportId>,
    empty_id: DataId,
}

fn build_blocks(
    routes: &[(String, FuncId)],
    shapes: &[(ValueShape, ValueShape)],
    data_ids: &[DataId],
    imports: BlockImports,
) -> Result<Vec<Block>, LowerError> {
    if routes.len() != shapes.len() || routes.len() != data_ids.len() {
        return Err(refuse("wasm32-answer-route-shape-mismatch", ANSWER));
    }
    let BlockImports {
        from_mem,
        text_eq,
        canonical_arity,
        parse_int,
        parse_float,
        from_int,
        from_float,
        from_bool,
        empty_id,
    } = imports;
    let canonical_eq = canonical_arity.is_some();
    let mut b = Builder { next: 2 };
    let mut blocks = Vec::new();
    for (index, (((name, target), (input, output)), data_id)) in
        routes.iter().zip(shapes).zip(data_ids).enumerate()
    {
        let mut insts = Vec::new();
        let addr = b.value(&mut insts, Ty::Ptr, Op::DataAddr(*data_id));
        let len = b.value(
            &mut insts,
            Ty::I32,
            Op::Const(Constant::I32(name.len() as i32)),
        );
        let route = b.value(
            &mut insts,
            Ty::I32,
            Op::CallImport {
                import: from_mem,
                args: vec![addr, len],
            },
        );
        let eq_args = if canonical_eq {
            let a64 = b.convert(&mut insts, ConvertOp::ZExt, ValId(0), Ty::I64);
            let a = b.convert(&mut insts, ConvertOp::Bitcast, a64, Ty::Ptr);
            let r64 = b.convert(&mut insts, ConvertOp::ZExt, route, Ty::I64);
            let r = b.convert(&mut insts, ConvertOp::Bitcast, r64, Ty::Ptr);
            if canonical_arity == Some(3) {
                let z = b.value(&mut insts, Ty::I32, Op::Const(Constant::I32(0)));
                let z64 = b.convert(&mut insts, ConvertOp::ZExt, z, Ty::I64);
                let arena = b.convert(&mut insts, ConvertOp::Bitcast, z64, Ty::Ptr);
                vec![arena, a, r]
            } else {
                vec![a, r]
            }
        } else {
            vec![ValId(0), route]
        };
        let eq_ty = if canonical_eq { Ty::I8 } else { Ty::I32 };
        let eq = b.value(
            &mut insts,
            eq_ty,
            Op::CallImport {
                import: text_eq,
                args: eq_args,
            },
        );
        let zero = b.value(
            &mut insts,
            eq_ty,
            Op::Const(if canonical_eq {
                Constant::I8(0)
            } else {
                Constant::I32(0)
            }),
        );
        let condition = b.value(
            &mut insts,
            Ty::I8,
            Op::Cmp {
                op: CmpOp::Ne,
                lhs: eq,
                rhs: zero,
            },
        );
        let check_id = BlockId((index * 2) as u32);
        let hit_id = BlockId((index * 2 + 1) as u32);
        let next = BlockId((index * 2 + 2) as u32);
        blocks.push(Block {
            id: check_id,
            hint: BlockHint::Normal,
            params: if index == 0 {
                vec![(ValId(0), Ty::I32), (ValId(1), Ty::I32)]
            } else {
                vec![]
            },
            insts,
            term: Term::Branch {
                cond: condition,
                then_bb: hit_id,
                then_args: vec![],
                else_bb: next,
                else_args: vec![],
            },
        });
        let mut insts = Vec::new();
        let z = b.value(&mut insts, Ty::I32, Op::Const(Constant::I32(0)));
        let z64 = b.convert(&mut insts, ConvertOp::ZExt, z, Ty::I64);
        let arena = b.convert(&mut insts, ConvertOp::Bitcast, z64, Ty::Ptr);
        let mut args = vec![arena];
        match input {
            ValueShape::Text => {
                let payload64 = b.convert(&mut insts, ConvertOp::ZExt, ValId(1), Ty::I64);
                args.push(b.convert(&mut insts, ConvertOp::Bitcast, payload64, Ty::Ptr));
            }
            ValueShape::Int | ValueShape::Float => {
                let (imp, ty) = if *input == ValueShape::Int {
                    (
                        parse_int
                            .ok_or_else(|| refuse("wasm32-answer-missing-import", PARSE_INT))?,
                        Ty::I64,
                    )
                } else {
                    (
                        parse_float
                            .ok_or_else(|| refuse("wasm32-answer-missing-import", PARSE_FLOAT))?,
                        Ty::F64,
                    )
                };
                args.push(b.value(
                    &mut insts,
                    ty,
                    Op::CallImport {
                        import: imp,
                        args: vec![ValId(1)],
                    },
                ));
            }
            ValueShape::Void => {}
            ValueShape::Bool => return Err(refuse("wasm32-answer-route-signature", ANSWER)),
        }
        let answer = if *output == ValueShape::Text {
            let p = b.value(
                &mut insts,
                Ty::Ptr,
                Op::Call {
                    func: *target,
                    args,
                },
            );
            let bits = b.convert(&mut insts, ConvertOp::Bitcast, p, Ty::I64);
            b.convert(&mut insts, ConvertOp::Trunc, bits, Ty::I32)
        } else if *output == ValueShape::Void {
            insts.push(Inst {
                results: vec![],
                op: Op::Call {
                    func: *target,
                    args,
                },
            });
            let p = b.value(&mut insts, Ty::Ptr, Op::DataAddr(empty_id));
            let n = b.value(&mut insts, Ty::I32, Op::Const(Constant::I32(0)));
            b.value(
                &mut insts,
                Ty::I32,
                Op::CallImport {
                    import: from_mem,
                    args: vec![p, n],
                },
            )
        } else {
            let (ty, imp) = match output {
                ValueShape::Int => (
                    Ty::I64,
                    from_int.ok_or_else(|| refuse("wasm32-answer-missing-import", FROM_INT))?,
                ),
                ValueShape::Float => (
                    Ty::F64,
                    from_float.ok_or_else(|| refuse("wasm32-answer-missing-import", FROM_FLOAT))?,
                ),
                ValueShape::Bool => (
                    Ty::I8,
                    from_bool.ok_or_else(|| refuse("wasm32-answer-missing-import", FROM_BOOL))?,
                ),
                _ => return Err(refuse("wasm32-answer-route-signature", ANSWER)),
            };
            let result = b.value(
                &mut insts,
                ty,
                Op::Call {
                    func: *target,
                    args,
                },
            );
            let arg = if ty == Ty::I8 {
                b.convert(&mut insts, ConvertOp::ZExt, result, Ty::I32)
            } else {
                result
            };
            b.value(
                &mut insts,
                Ty::I32,
                Op::CallImport {
                    import: imp,
                    args: vec![arg],
                },
            )
        };
        blocks.push(Block {
            id: hit_id,
            hint: BlockHint::Normal,
            params: vec![],
            insts,
            term: Term::Return { vals: vec![answer] },
        });
    }
    let mut insts = Vec::new();
    let missing = b.value(&mut insts, Ty::I32, Op::Const(Constant::I32(-1)));
    blocks.push(Block {
        id: BlockId((routes.len() * 2) as u32),
        hint: BlockHint::Normal,
        params: if routes.is_empty() {
            vec![(ValId(0), Ty::I32), (ValId(1), Ty::I32)]
        } else {
            vec![]
        },
        insts,
        term: Term::Return {
            vals: vec![missing],
        },
    });
    Ok(blocks)
}

/// Append an exported wasm32 host dispatcher to a fresh, unpublished program.
pub(super) fn append_dispatcher(
    program: &mut Program,
    routes: &[(String, FuncId)],
) -> Result<(), LowerError> {
    if program.functions.iter().any(|f| f.name == ANSWER)
        || program.imports.iter().any(|i| i.name == ANSWER)
        || program.data.iter().any(|d| d.name == ANSWER)
        || program.entries.iter().any(|e| e.name == ANSWER)
    {
        return Err(refuse("wasm32-answer-symbol-conflict", ANSWER));
    }
    if routes.windows(2).any(|w| w[0].0 >= w[1].0) {
        return Err(refuse("wasm32-answer-routes-not-unique-sorted", ANSWER));
    }
    // Ensure the generated SSA and block IDs fit before constructing anything.
    if routes.len() > (u32::MAX as usize - 16) / 24 {
        return Err(refuse("wasm32-answer-id-overflow", ANSWER));
    }
    let functions: HashMap<_, _> = program.functions.iter().map(|f| (f.id, f)).collect();
    let symbols: HashSet<_> = program
        .functions
        .iter()
        .map(|f| f.name.as_str())
        .chain(program.data.iter().map(|d| d.name.as_str()))
        .collect();
    let mut existing = HashMap::new();
    for imp in &program.imports {
        if existing.insert(imp.name.as_str(), imp).is_some() {
            return Err(refuse("wasm32-answer-import-conflict", &imp.name));
        }
    }
    let mut shapes = Vec::with_capacity(routes.len());
    for (name, id) in routes {
        let f = functions
            .get(id)
            .ok_or_else(|| refuse("wasm32-answer-unknown-route", name))?;
        shapes.push(route_shape(f, name)?);
    }
    let answer_id = FuncId(next_id(program.functions.iter().map(|f| f.id.0))?);
    let mut next_import = next_id(program.imports.iter().map(|i| i.id.0))?;
    let mut pending = Vec::new();
    let from_mem = import(
        &existing,
        &symbols,
        &mut pending,
        &mut next_import,
        FROM_MEM,
        vec![Ty::Ptr, Ty::I32],
        Ty::I32,
    )?;
    let canonical_arity = existing.get(TEXT_EQ).and_then(|i| {
        if i.sig.cc != CallConv::PlatformC || i.sig.rets != [Ty::I8] {
            return None;
        }
        match i.sig.params.as_slice() {
            [Ty::Ptr, Ty::Ptr] => Some(2),
            [Ty::Ptr, Ty::Ptr, Ty::Ptr] => Some(3),
            _ => None,
        }
    });
    let canonical_eq = canonical_arity.is_some();
    if canonical_eq && symbols.contains(TEXT_EQ) {
        return Err(refuse("wasm32-answer-symbol-conflict", TEXT_EQ));
    }
    let text_eq = if let Some(imp) = existing.get(TEXT_EQ).filter(|_| canonical_eq) {
        imp.id
    } else {
        import(
            &existing,
            &symbols,
            &mut pending,
            &mut next_import,
            TEXT_EQ,
            vec![Ty::I32, Ty::I32],
            Ty::I32,
        )?
    };
    let mut optional_import = |name, params, ret| {
        import(
            &existing,
            &symbols,
            &mut pending,
            &mut next_import,
            name,
            params,
            ret,
        )
    };
    let parse_int = if shapes.iter().any(|s| s.0 == ValueShape::Int) {
        Some(optional_import(PARSE_INT, vec![Ty::I32], Ty::I64)?)
    } else {
        None
    };
    let parse_float = if shapes.iter().any(|s| s.0 == ValueShape::Float) {
        Some(optional_import(PARSE_FLOAT, vec![Ty::I32], Ty::F64)?)
    } else {
        None
    };
    let from_int = if shapes.iter().any(|s| s.1 == ValueShape::Int) {
        Some(optional_import(FROM_INT, vec![Ty::I64], Ty::I32)?)
    } else {
        None
    };
    let from_float = if shapes.iter().any(|s| s.1 == ValueShape::Float) {
        Some(optional_import(FROM_FLOAT, vec![Ty::F64], Ty::I32)?)
    } else {
        None
    };
    let from_bool = if shapes.iter().any(|s| s.1 == ValueShape::Bool) {
        Some(optional_import(FROM_BOOL, vec![Ty::I32], Ty::I32)?)
    } else {
        None
    };
    let mut next_data = next_id(program.data.iter().map(|d| d.id.0))?;
    let mut data = Vec::new();
    let mut data_ids = Vec::with_capacity(routes.len());
    for (index, (name, _)) in routes.iter().enumerate() {
        let id = DataId(next_data);
        next_data = next_data
            .checked_add(1)
            .ok_or_else(|| refuse("wasm32-answer-id-overflow", ANSWER))?;
        let symbol = format!("__faber_answer_route_{index}");
        if symbols.contains(symbol.as_str()) || existing.contains_key(symbol.as_str()) {
            return Err(refuse("wasm32-answer-symbol-conflict", &symbol));
        }
        data.push(DataObject {
            id,
            name: symbol,
            align: 1,
            readonly: true,
            section: None,
            bytes: name.as_bytes().to_vec(),
        });
        data_ids.push(id);
    }
    let empty_symbol = "__faber_answer_empty";
    if symbols.contains(empty_symbol) || existing.contains_key(empty_symbol) {
        return Err(refuse("wasm32-answer-symbol-conflict", empty_symbol));
    }
    let empty_id = DataId(next_data);
    data.push(DataObject {
        id: empty_id,
        name: empty_symbol.to_owned(),
        align: 1,
        readonly: true,
        section: None,
        bytes: vec![],
    });

    let blocks = build_blocks(
        routes,
        &shapes,
        &data_ids,
        BlockImports {
            from_mem,
            text_eq,
            canonical_arity,
            parse_int,
            parse_float,
            from_int,
            from_float,
            from_bool,
            empty_id,
        },
    )?;
    program.imports.extend(pending);
    program.data.extend(data);
    program.functions.push(Function {
        id: answer_id,
        name: ANSWER.to_owned(),
        sig: Sig {
            params: vec![Ty::I32, Ty::I32],
            rets: vec![Ty::I32],
            cc: CallConv::PlatformC,
        },
        section: None,
        slots: vec![],
        blocks,
    });
    program.entries.push(Entry {
        name: ANSWER.to_owned(),
        func: answer_id,
        kind: EntryKind::Export,
    });
    Ok(())
}
