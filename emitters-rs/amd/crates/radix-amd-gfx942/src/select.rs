//! Select a restricted straight-line bounded-index f32 program before allocation.
//!
//! Addresses use the hardware scalar-base plus unsigned vector-offset form,
//! which performs the full 64-bit addition in the memory instruction.
use radix_amd::ir::{self, AddressSpace, Arithmetic, Inst, MemoryEffect, Op};
use radix_amd::reg::{Access, Bank, Operand, PReg, Register, Special, Type, VReg};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
enum Value {
    Register(OperandRef),
    Lane(OperandRef, u32),
    Known(OperandRef, u32),
    Wide(OperandRef, u32),
    /// A 64-bit per-lane byte offset in two VGPR words.
    Wide64 {
        lo: OperandRef,
        hi: OperandRef,
    },
    WideConstant(u64),
    Address(OperandRef, OperandRef),
    /// A 64-bit per-lane address in one aligned VGPR pair.
    VectorAddress(OperandRef),
}
#[derive(Clone, Copy, Debug)]
struct OperandRef {
    id: u32,
    ty: Type,
}
impl OperandRef {
    fn operand(self, access: Access) -> Operand {
        Operand::virtual_reg(self.id, self.ty, access)
    }
}
fn vector() -> Type {
    Type::Reg {
        bank: Bank::Vector,
        width: 1,
    }
}
fn scalar_pair() -> Type {
    Type::Reg {
        bank: Bank::Scalar,
        width: 2,
    }
}
fn scalar() -> Type {
    Type::Reg {
        bank: Bank::Scalar,
        width: 1,
    }
}
fn vector_pair() -> Type {
    Type::Reg {
        bank: Bank::Vector,
        width: 2,
    }
}
fn physical(bank: Bank, index: u16, width: u8, access: Access) -> Operand {
    Operand {
        reg: Register::Physical(PReg::General { bank, index, width }),
        ty: Type::Reg { bank, width },
        access,
        fixed: None,
        tied: None,
        implicit: false,
    }
}
fn exec() -> Operand {
    Operand {
        reg: Register::Physical(PReg::Special(Special::Exec)),
        ty: Type::LaneMask { words: 2 },
        access: Access::Use,
        fixed: None,
        tied: None,
        implicit: true,
    }
}
fn literal(value: u32) -> Operand {
    Operand {
        reg: Register::Literal(value),
        ty: Type::Reg {
            bank: Bank::Scalar,
            width: 1,
        },
        access: Access::Use,
        fixed: None,
        tied: None,
        implicit: false,
    }
}
fn selected(name: impl Into<String>, mut operands: Vec<Operand>, vector: bool) -> Inst {
    if vector {
        operands.push(exec());
    }
    Inst {
        op: Op::Selected(name.into()),
        operands,
    }
}
fn id(o: &Operand) -> Result<u32, String> {
    match o.reg {
        Register::Virtual(VReg(id)) => Ok(id),
        _ => Err("expected virtual register".into()),
    }
}
fn get(values: &HashMap<u32, Value>, operand: &Operand) -> Result<Value, String> {
    values
        .get(&id(operand)?)
        .copied()
        .ok_or_else(|| "undefined selected value".into())
}
fn reg(v: Value) -> Result<OperandRef, String> {
    match v {
        Value::Register(r) | Value::Lane(r, _) | Value::Known(r, _) => Ok(r),
        _ => Err("expected selected register".into()),
    }
}
fn temp(next_id: &mut Option<u32>, ty: Type) -> Result<OperandRef, String> {
    let id = next_id.ok_or("vreg exhausted")?;
    *next_id = id.checked_add(1);
    Ok(OperandRef { id, ty })
}
fn vcc(access: Access) -> Operand {
    Operand {
        reg: Register::Physical(PReg::Special(Special::Vcc)),
        ty: Type::LaneMask { words: 2 },
        access,
        fixed: None,
        tied: None,
        implicit: true,
    }
}
/// `src << shift` within one 32-bit word: the source itself for a zero
/// shift and zero once the shift reaches 32.
fn shifted(
    code: &mut Vec<Inst>,
    next_id: &mut Option<u32>,
    src: OperandRef,
    shift: u32,
) -> Result<OperandRef, String> {
    if shift == 0 {
        return Ok(src);
    }
    let dst = temp(next_id, vector())?;
    if shift >= 32 {
        code.push(selected(
            "v_mov_b32",
            vec![dst.operand(Access::Def), literal(0)],
            true,
        ));
    } else {
        code.push(selected(
            format!("v_lshlrev_b32:{shift}"),
            vec![
                dst.operand(Access::Def),
                literal(shift),
                src.operand(Access::Use),
            ],
            true,
        ));
    }
    Ok(dst)
}
/// One power-of-two term of a 64-bit product. A shift below 32 puts `src <<
/// shift` in the low word and `src >> (32 - shift)` in the high word; a shift
/// of 32 or more leaves the low word zero and puts `src << (shift - 32)` in
/// the high word.
fn term64(
    code: &mut Vec<Inst>,
    next_id: &mut Option<u32>,
    src: OperandRef,
    shift: u32,
) -> Result<(OperandRef, OperandRef), String> {
    if shift >= 32 {
        let zero = shifted(code, next_id, src, 32)?;
        return Ok((zero, shifted(code, next_id, src, shift - 32)?));
    }
    let low = shifted(code, next_id, src, shift)?;
    let high = if shift == 0 {
        shifted(code, next_id, src, 32)?
    } else {
        let high = temp(next_id, vector())?;
        code.push(selected(
            format!("v_lshrrev_b32:{}", 32 - shift),
            vec![
                high.operand(Access::Def),
                literal(32 - shift),
                src.operand(Access::Use),
            ],
            true,
        ));
        high
    };
    Ok((low, high))
}
/// Two-word sum with an explicit low-word carry. The consumer stays adjacent
/// to the producer so the VCC read follows the documented delay only. With
/// `pair`, the low word is defined as an aligned pair whose high word is
/// still undefined, so a later `v_pair` only has one word to move into it.
fn add64(
    code: &mut Vec<Inst>,
    next_id: &mut Option<u32>,
    a: (OperandRef, OperandRef),
    b: (OperandRef, OperandRef),
    pair: bool,
) -> Result<(OperandRef, OperandRef), String> {
    let low = temp(next_id, if pair { vector_pair() } else { vector() })?;
    code.push(selected(
        "v_add_co_u32",
        vec![
            low.operand(Access::Def),
            a.0.operand(Access::Use),
            b.0.operand(Access::Use),
            vcc(Access::Def),
        ],
        true,
    ));
    let high = temp(next_id, vector())?;
    code.push(selected(
        "v_addc_co_u32",
        vec![
            high.operand(Access::Def),
            a.1.operand(Access::Use),
            b.1.operand(Access::Use),
            vcc(Access::UseDef),
        ],
        true,
    ));
    Ok((low, high))
}
/// `src * factor` as two words, for any 64-bit factor.
fn product64(
    code: &mut Vec<Inst>,
    next_id: &mut Option<u32>,
    src: OperandRef,
    factor: u64,
) -> Result<Value, String> {
    let mut sum = None;
    let mut remaining = factor;
    while remaining != 0 {
        let shift = remaining.trailing_zeros();
        remaining &= remaining - 1;
        let term = term64(code, next_id, src, shift)?;
        sum = Some(match sum {
            None => term,
            Some(previous) => add64(code, next_id, previous, term, false)?,
        });
    }
    let (lo, hi) = sum.ok_or("empty product")?;
    Ok(Value::Wide64 { lo, hi })
}
/// Add a two-word offset to a scalar base pair, keeping the whole address in
/// VGPRs because the high word differs per lane.
fn vector_address(
    code: &mut Vec<Inst>,
    next_id: &mut Option<u32>,
    splits: &mut HashMap<u32, (OperandRef, OperandRef)>,
    base: OperandRef,
    lo: OperandRef,
    hi: OperandRef,
) -> Result<Value, String> {
    let words = match splits.get(&base.id) {
        Some(words) => *words,
        None => {
            let mut words = Vec::with_capacity(2);
            for part in 0..2 {
                let word = temp(next_id, scalar())?;
                code.push(selected(
                    format!("s_word:{part}"),
                    vec![word.operand(Access::Def), base.operand(Access::Use)],
                    false,
                ));
                words.push(word);
            }
            let words = (words[0], words[1]);
            splits.insert(base.id, words);
            words
        }
    };
    let mut moved = Vec::with_capacity(2);
    for word in [words.0, words.1] {
        let reg = temp(next_id, vector())?;
        code.push(selected(
            "v_mov_b32",
            vec![reg.operand(Access::Def), word.operand(Access::Use)],
            true,
        ));
        moved.push(reg);
    }
    let (low, high) = add64(code, next_id, (moved[0], moved[1]), (lo, hi), true)?;
    let address = temp(next_id, vector_pair())?;
    code.push(selected(
        "v_pair",
        vec![
            address.operand(Access::Def),
            low.operand(Access::Use),
            high.operand(Access::Use),
        ],
        true,
    ));
    Ok(Value::VectorAddress(address))
}
/// Select only the admitted bounded-index f32 subset. Other shapes are refused.
/// The entry ABI must enable only the kernarg pointer and X workitem ID.
///
/// # Errors
/// Returns an error for invalid IR or an unsupported operation or address.
pub fn select(module: &ir::Module) -> Result<ir::Module, String> {
    select_impl(module, false)
}

// The lowerer has checked that this dispatch has exactly one workgroup.
pub(crate) fn select_single_group(module: &ir::Module) -> Result<ir::Module, String> {
    select_impl(module, true)
}

fn select_impl(module: &ir::Module, single_group: bool) -> Result<ir::Module, String> {
    radix_amd::verify::verify(module).map_err(|e| e.to_string())?;
    if module.stage != ir::Stage::Virtual
        || module.profile != radix_amd::target::TargetProfile::gfx942()
    {
        return Err("expected virtual gfx942 module".into());
    }
    let mut out = module.clone();
    for kernel in &mut out.kernels {
        if kernel.blocks.len() != 1
            || kernel.blocks[0].terminator != Some(ir::Terminator::Return)
            || !kernel.blocks[0].params.is_empty()
        {
            return Err("expected a single return block without parameters".into());
        }
        let block = &mut kernel.blocks[0];
        block.params = vec![
            ir::Param {
                reg: Register::Physical(PReg::General {
                    bank: Bank::Scalar,
                    index: 0,
                    width: 2,
                }),
                ty: scalar_pair(),
            },
            ir::Param {
                reg: Register::Physical(PReg::General {
                    bank: Bank::Vector,
                    index: 0,
                    width: 1,
                }),
                ty: vector(),
            },
        ];
        let mut values = HashMap::new();
        let mut splits = HashMap::new();
        let mut code = Vec::new();
        let mut next_id = block
            .instructions
            .iter()
            .flat_map(|i| &i.operands)
            .filter_map(|o| match o.reg {
                Register::Virtual(VReg(n)) => Some(n),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            .checked_add(1);
        let mut instructions = std::mem::take(&mut block.instructions)
            .into_iter()
            .peekable();
        while let Some(inst) = instructions.next() {
            let ops = &inst.operands;
            let has_unsupported_constraint = |o: &Operand| {
                o.fixed.is_some()
                    || o.tied.is_some()
                    || (o.implicit
                        && !(inst.op == Op::VMov
                            && o.reg == Register::Physical(PReg::Special(Special::Exec))
                            && o.access == Access::Use))
            };
            if ops.iter().any(has_unsupported_constraint) {
                return Err("unsupported operand constraint".into());
            }
            match inst.op {
                Op::KernargPointer { offset } if ops.len() == 1 => {
                    // Consecutive pointer fields are one SMEM quad, followed by
                    // scalar pair copies. Model the whole tuple as a live use so
                    // allocation cannot clobber either half prematurely.
                    let combine = instructions.peek().is_some_and(|next| {
                        matches!(next.op, Op::KernargPointer { offset: n } if offset.checked_add(8) == Some(n))
                            && next.operands.len() == 1
                            && next.operands[0].fixed.is_none()
                            && next.operands[0].tied.is_none()
                            && !next.operands[0].implicit
                    });
                    if combine {
                        let next = instructions.next().ok_or("missing paired kernarg")?;
                        let quad = OperandRef {
                            id: next_id.ok_or("vreg exhausted")?,
                            ty: Type::Reg {
                                bank: Bank::Scalar,
                                width: 4,
                            },
                        };
                        next_id = quad.id.checked_add(1);
                        code.push(selected(
                            format!("s_load_dwordx4:{offset}"),
                            vec![
                                quad.operand(Access::Def),
                                physical(Bank::Scalar, 0, 2, Access::Use),
                            ],
                            false,
                        ));
                        for (part, op) in [(&ops[0], 0), (&next.operands[0], 1)] {
                            let dst = OperandRef {
                                id: id(part)?,
                                ty: scalar_pair(),
                            };
                            values.insert(dst.id, Value::Register(dst));
                            code.push(selected(
                                format!("s_extract_pair:{op}"),
                                vec![dst.operand(Access::Def), quad.operand(Access::Use)],
                                false,
                            ));
                        }
                        continue;
                    }
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: scalar_pair(),
                    };
                    values.insert(dst.id, Value::Register(dst));
                    code.push(selected(
                        format!("s_load_dwordx2:{offset}"),
                        vec![
                            dst.operand(Access::Def),
                            physical(Bank::Scalar, 0, 2, Access::Use),
                        ],
                        false,
                    ));
                }
                Op::GroupIdX if single_group && ops.len() == 1 => {
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: vector(),
                    };
                    values.insert(dst.id, Value::Known(dst, 0));
                    code.push(selected(
                        "v_mov_b32",
                        vec![dst.operand(Access::Def), literal(0)],
                        true,
                    ));
                }
                Op::ThreadIdX if ops.len() == 1 => {
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: vector(),
                    };
                    values.insert(dst.id, Value::Lane(dst, 1023));
                    code.push(selected(
                        "v_mov_b32",
                        vec![
                            dst.operand(Access::Def),
                            physical(Bank::Vector, 0, 1, Access::Use),
                        ],
                        true,
                    ));
                }
                Op::Constant(bits)
                    if ops.len() == 1
                        && ops[0].access == Access::Def
                        && ops[0].ty == vector()
                        && u32::try_from(bits).is_ok() =>
                {
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: vector(),
                    };
                    values.insert(dst.id, Value::Known(dst, bits as u32));
                    code.push(selected(
                        "v_mov_b32",
                        vec![dst.operand(Access::Def), literal(bits as u32)],
                        true,
                    ));
                }
                Op::Constant(bits)
                    if ops.len() == 1
                        && ops[0].access == Access::Def
                        && ops[0].ty == scalar()
                        && u32::try_from(bits).is_ok() =>
                {
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: scalar(),
                    };
                    values.insert(dst.id, Value::Known(dst, bits as u32));
                }
                Op::VMov
                    if (ops.len() == 2 || ops.len() == 3)
                        && ops[0].access == Access::Def
                        && ops[0].ty == vector()
                        && ops[1].access == Access::Use =>
                {
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: vector(),
                    };
                    match get(&values, &ops[1])? {
                        Value::Known(_, bits) => {
                            values.insert(dst.id, Value::Known(dst, bits));
                            code.push(selected(
                                "v_mov_b32",
                                vec![dst.operand(Access::Def), literal(bits)],
                                true,
                            ));
                        }
                        Value::Register(src) => {
                            values.insert(dst.id, Value::Register(dst));
                            code.push(selected(
                                "v_mov_b32",
                                vec![dst.operand(Access::Def), src.operand(Access::Use)],
                                true,
                            ));
                        }
                        Value::Lane(src, bound) => {
                            values.insert(dst.id, Value::Lane(dst, bound));
                            code.push(selected(
                                "v_mov_b32",
                                vec![dst.operand(Access::Def), src.operand(Access::Use)],
                                true,
                            ));
                        }
                        _ => return Err("unsupported vmov source".into()),
                    }
                }
                Op::ZeroExtend32 if ops.len() == 2 => {
                    let wide = match get(&values, &ops[1])? {
                        Value::Lane(src, bound) => Value::Wide(src, bound),
                        Value::Register(src) if src.ty == vector() => Value::Wide(src, u32::MAX),
                        Value::Known(_, bits) => Value::WideConstant(u64::from(bits)),
                        _ => return Err("unsupported index source".into()),
                    };
                    values.insert(id(&ops[0])?, wide);
                }
                Op::Constant(bits)
                    if ops.len() == 1
                        && ops[0].access == Access::Def
                        && ops[0].ty
                            == (Type::Reg {
                                bank: Bank::Vector,
                                width: 2,
                            }) =>
                {
                    values.insert(id(&ops[0])?, Value::WideConstant(bits));
                }
                Op::Arithmetic(Arithmetic::Mul)
                    if ops.len() == 3
                        && ops.iter().map(|o| (o.access, o.ty)).eq([
                            (
                                Access::Def,
                                Type::Reg {
                                    bank: Bank::Vector,
                                    width: 2,
                                },
                            ),
                            (
                                Access::Use,
                                Type::Reg {
                                    bank: Bank::Vector,
                                    width: 2,
                                },
                            ),
                            (
                                Access::Use,
                                Type::Reg {
                                    bank: Bank::Vector,
                                    width: 2,
                                },
                            ),
                        ]) =>
                {
                    let a = get(&values, &ops[1])?;
                    let b = get(&values, &ops[2])?;
                    if let (Value::WideConstant(a), Value::WideConstant(b)) = (a, b) {
                        let product = a.checked_mul(b).ok_or("unsupported index multiplication")?;
                        values.insert(id(&ops[0])?, Value::WideConstant(product));
                        continue;
                    }
                    let (src, bound, factor) = match (a, b) {
                        (Value::Wide(v, bound), Value::WideConstant(factor))
                        | (Value::WideConstant(factor), Value::Wide(v, bound)) => {
                            (v, bound, factor)
                        }
                        _ => return Err("unsupported index multiplication".into()),
                    };
                    let product = u64::from(bound)
                        .checked_mul(factor)
                        .ok_or("unsupported index multiplication")?;
                    if product > u64::from(u32::MAX) {
                        // The product can exceed 32 bits, so keep its high word.
                        values.insert(
                            id(&ops[0])?,
                            product64(&mut code, &mut next_id, src, factor)?,
                        );
                        continue;
                    }
                    // Within 32 bits, a nonzero bound keeps the factor there too.
                    let factor = if bound == 0 {
                        0
                    } else {
                        u32::try_from(factor).map_err(|_| "unsupported index multiplication")?
                    };
                    if factor != 0 && !factor.is_power_of_two() {
                        // Decompose a bounded product into shifted terms. Each
                        // intermediate is no larger than the proven bound.
                        let mut sum: Option<OperandRef> = None;
                        let mut remaining = factor;
                        while remaining != 0 {
                            let shift = remaining.trailing_zeros();
                            remaining &= remaining - 1;
                            let term = if shift == 0 {
                                src
                            } else {
                                let temp = OperandRef {
                                    id: next_id.ok_or("vreg exhausted")?,
                                    ty: vector(),
                                };
                                next_id = temp.id.checked_add(1);
                                code.push(selected(
                                    format!("v_lshlrev_b32:{shift}"),
                                    vec![
                                        temp.operand(Access::Def),
                                        literal(shift),
                                        src.operand(Access::Use),
                                    ],
                                    true,
                                ));
                                temp
                            };
                            sum = Some(if let Some(previous) = sum {
                                let dst = OperandRef {
                                    id: if remaining == 0 {
                                        id(&ops[0])?
                                    } else {
                                        next_id.ok_or("vreg exhausted")?
                                    },
                                    ty: vector(),
                                };
                                if remaining != 0 {
                                    next_id = dst.id.checked_add(1);
                                }
                                let vcc = Operand {
                                    reg: Register::Physical(PReg::Special(Special::Vcc)),
                                    ty: Type::LaneMask { words: 2 },
                                    access: Access::Def,
                                    fixed: None,
                                    tied: None,
                                    implicit: true,
                                };
                                code.push(selected(
                                    "v_add_co_u32",
                                    vec![
                                        dst.operand(Access::Def),
                                        previous.operand(Access::Use),
                                        term.operand(Access::Use),
                                        vcc,
                                    ],
                                    true,
                                ));
                                dst
                            } else {
                                term
                            });
                        }
                        values.insert(
                            id(&ops[0])?,
                            Value::Wide(sum.ok_or("empty product")?, bound * factor),
                        );
                        continue;
                    }
                    let shift = factor.trailing_zeros();
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: vector(),
                    };
                    values.insert(dst.id, Value::Wide(dst, bound * factor));
                    if factor == 0 {
                        code.push(selected(
                            "v_mov_b32",
                            vec![dst.operand(Access::Def), literal(0)],
                            true,
                        ));
                    } else if shift == 0 {
                        code.push(selected(
                            "v_mov_b32",
                            vec![dst.operand(Access::Def), src.operand(Access::Use)],
                            true,
                        ));
                    } else {
                        code.push(selected(
                            format!("v_lshlrev_b32:{shift}"),
                            vec![
                                dst.operand(Access::Def),
                                literal(shift),
                                src.operand(Access::Use),
                            ],
                            true,
                        ));
                    }
                }
                Op::GlobalAddress if ops.len() == 3 => {
                    let base = reg(get(&values, &ops[1])?)?;
                    if base.ty != scalar_pair() {
                        return Err("unsupported address".into());
                    }
                    let address = match get(&values, &ops[2])? {
                        Value::Wide(offset, _) => {
                            if offset.ty != vector() {
                                return Err("unsupported address".into());
                            }
                            Value::Address(base, offset)
                        }
                        Value::Wide64 { lo, hi } => {
                            vector_address(&mut code, &mut next_id, &mut splits, base, lo, hi)?
                        }
                        Value::WideConstant(bits) => {
                            let mut base = base;
                            let high = (bits >> 32) as u32;
                            if high != 0 {
                                let adjusted = OperandRef {
                                    id: next_id.ok_or("vreg exhausted")?,
                                    ty: scalar_pair(),
                                };
                                next_id = adjusted.id.checked_add(1);
                                let scc = Operand {
                                    reg: Register::Physical(PReg::Special(Special::Scc)),
                                    ty: Type::ScalarBool,
                                    access: Access::Def,
                                    fixed: None,
                                    tied: None,
                                    implicit: true,
                                };
                                code.push(selected(
                                    "s_add_high",
                                    vec![
                                        adjusted.operand(Access::Def),
                                        base.operand(Access::Use),
                                        literal(high),
                                        scc,
                                    ],
                                    false,
                                ));
                                base = adjusted;
                            }
                            let dst = OperandRef {
                                id: next_id.ok_or("vreg exhausted")?,
                                ty: vector(),
                            };
                            next_id = dst.id.checked_add(1);
                            code.push(selected(
                                "v_mov_b32",
                                vec![dst.operand(Access::Def), literal(bits as u32)],
                                true,
                            ));
                            Value::Address(base, dst)
                        }
                        other => {
                            let offset = reg(other)?;
                            if offset.ty != vector() {
                                return Err("unsupported address".into());
                            }
                            Value::Address(base, offset)
                        }
                    };
                    values.insert(id(&ops[0])?, address);
                }
                Op::Memory {
                    space: AddressSpace::Global,
                    effect: MemoryEffect::Read,
                } if ops.len() == 2
                    && ops[0].access == Access::Def
                    && ops[0].ty == vector()
                    && ops[1].access == Access::Use
                    && ops[1].ty
                        == (Type::Reg {
                            bank: Bank::Vector,
                            width: 2,
                        }) =>
                {
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: vector(),
                    };
                    let operands = match get(&values, &ops[1])? {
                        Value::Address(base, offset) => vec![
                            dst.operand(Access::Def),
                            base.operand(Access::Use),
                            offset.operand(Access::Use),
                        ],
                        Value::VectorAddress(address) => {
                            vec![dst.operand(Access::Def), address.operand(Access::Use)]
                        }
                        _ => return Err("unsupported load address".into()),
                    };
                    values.insert(dst.id, Value::Register(dst));
                    code.push(selected("global_load_dword", operands, true));
                }
                Op::Memory {
                    space: AddressSpace::Global,
                    effect: MemoryEffect::Write,
                } if ops.len() == 2
                    && ops[0].access == Access::Use
                    && ops[0].ty
                        == (Type::Reg {
                            bank: Bank::Vector,
                            width: 2,
                        })
                    && ops[1].access == Access::Use
                    && ops[1].ty == vector() =>
                {
                    let src = reg(get(&values, &ops[1])?)?;
                    let operands = match get(&values, &ops[0])? {
                        Value::Address(base, offset) => vec![
                            src.operand(Access::Use),
                            base.operand(Access::Use),
                            offset.operand(Access::Use),
                        ],
                        Value::VectorAddress(address) => {
                            vec![src.operand(Access::Use), address.operand(Access::Use)]
                        }
                        _ => return Err("unsupported store address".into()),
                    };
                    code.push(selected("global_store_dword", operands, true));
                }
                Op::FloatAdd { .. } if ops.len() == 3 => {
                    let a = reg(get(&values, &ops[1])?)?;
                    let b = reg(get(&values, &ops[2])?)?;
                    let dst = OperandRef {
                        id: id(&ops[0])?,
                        ty: vector(),
                    };
                    values.insert(dst.id, Value::Register(dst));
                    code.push(selected(
                        "v_add_f32",
                        vec![
                            dst.operand(Access::Def),
                            a.operand(Access::Use),
                            b.operand(Access::Use),
                        ],
                        true,
                    ));
                }
                Op::Wait {
                    space: AddressSpace::Global,
                    ..
                } if ops.is_empty() => (),
                other => return Err(format!("unsupported operation {other:?}")),
            }
        }
        block.instructions = code;
    }
    radix_amd::verify::verify(&out).map_err(|e| e.to_string())?;
    Ok(out)
}

/// Translate an allocated selected kernel to encoded bytes and insert memory drains.
/// Unestablished physical hazard sequences are refused.
///
/// # Errors
/// Refuses unknown instructions, malformed operands and invalid encodings.
pub fn encode_kernel(kernel: &ir::Kernel) -> Result<Vec<u8>, String> {
    use crate::inst::{
        GlobalAddress, Inst as Machine, ScalarLoadDst, ScalarSource, Sgpr, SgprPair, SgprQuad,
        VectorOp, VectorSource, Vgpr, VgprPair,
    };
    if kernel.blocks.len() != 1 || kernel.blocks[0].terminator != Some(ir::Terminator::Return) {
        return Err("expected a single return block".into());
    }
    fn preg(o: &Operand, bank: Bank, width: u8, access: Access) -> Result<u8, String> {
        if o.access != access || o.implicit || o.ty != (Type::Reg { bank, width }) {
            return Err("invalid physical operand".into());
        }
        match o.reg {
            Register::Physical(PReg::General {
                bank: b,
                index,
                width: w,
            }) if b == bank && w == width => {
                u8::try_from(index).map_err(|_| "register out of range".into())
            }
            _ => Err("expected physical register".into()),
        }
    }
    fn v(o: &Operand, access: Access) -> Result<Vgpr, String> {
        Ok(Vgpr(preg(o, Bank::Vector, 1, access)?))
    }
    fn s2(o: &Operand) -> Result<SgprPair, String> {
        Ok(SgprPair(preg(o, Bank::Scalar, 2, Access::Use)?))
    }
    let mut code = Vec::new();
    for inst in &kernel.blocks[0].instructions {
        let Op::Selected(name) = &inst.op else {
            return Err("unexpected selected operation".into());
        };
        let ops = &inst.operands;
        let is_vector = !name.starts_with("s_");
        let n = if is_vector {
            ops.len().checked_sub(1).ok_or("missing EXEC")?
        } else {
            ops.len()
        };
        if is_vector && ops[n] != exec() {
            return Err("invalid EXEC effect".into());
        }
        let args = &ops[..n];
        if let Some(part) = name.strip_prefix("s_extract_pair:") {
            if args.len() != 2 {
                return Err("invalid scalar extraction".into());
            }
            let dst = preg(&args[0], Bank::Scalar, 2, Access::Def)?;
            let quad = preg(&args[1], Bank::Scalar, 4, Access::Use)?;
            if dst % 2 != 0 || dst > 100 || quad % 4 != 0 || quad > 98 {
                return Err("invalid scalar extraction registers".into());
            }
            let offset = match part {
                "0" => 0,
                "1" => 2,
                _ => return Err("invalid scalar extraction".into()),
            };
            for word in 0..2 {
                code.push(Machine::MovB32 {
                    dst: Sgpr(dst + word),
                    src: ScalarSource::Sgpr(Sgpr(quad + offset + word)),
                });
            }
            continue;
        }
        if name == "s_add_high" {
            if args.len() != 4
                || args[3].reg != Register::Physical(PReg::Special(Special::Scc))
                || args[3].access != Access::Def
                || !args[3].implicit
            {
                return Err("invalid scalar high addition".into());
            }
            let dst = preg(&args[0], Bank::Scalar, 2, Access::Def)?;
            let src = preg(&args[1], Bank::Scalar, 2, Access::Use)?;
            if dst % 2 != 0 || src % 2 != 0 || dst > 100 || src > 100 {
                return Err("invalid scalar high addition registers".into());
            }
            let Register::Literal(high) = args[2].reg else {
                return Err("invalid scalar high addition".into());
            };
            code.push(Machine::MovB32 {
                dst: Sgpr(dst),
                src: ScalarSource::Sgpr(Sgpr(src)),
            });
            code.push(Machine::AddU32 {
                dst: Sgpr(dst + 1),
                src0: ScalarSource::Sgpr(Sgpr(src + 1)),
                src1: ScalarSource::Literal(high),
            });
            continue;
        }
        if let Some(part) = name.strip_prefix("s_word:") {
            if args.len() != 2 {
                return Err("invalid scalar word split".into());
            }
            let dst = preg(&args[0], Bank::Scalar, 1, Access::Def)?;
            let base = preg(&args[1], Bank::Scalar, 2, Access::Use)?;
            if dst > 101 || base % 2 != 0 || base > 100 {
                return Err("invalid scalar word split registers".into());
            }
            let word = match part {
                "0" => 0,
                "1" => 1,
                _ => return Err("invalid scalar word split".into()),
            };
            code.push(Machine::MovB32 {
                dst: Sgpr(dst),
                src: ScalarSource::Sgpr(Sgpr(base + word)),
            });
            continue;
        }
        if name == "v_pair" {
            // Complete an address pair: copy its low word, then move the
            // separately computed high word in. The high word never shares a
            // register with the live pair, so only one order can clobber it.
            if args.len() != 3 || args[1].ty != (vector_pair()) || args[2].ty != (vector()) {
                return Err("invalid vector pair".into());
            }
            let pair = preg(&args[0], Bank::Vector, 2, Access::Def)?;
            let low = preg(&args[1], Bank::Vector, 2, Access::Use)?;
            let high = v(&args[2], Access::Use)?;
            if pair % 2 != 0 || low % 2 != 0 {
                return Err("misaligned vector pair".into());
            }
            let copy_low = Machine::VectorMov {
                dst: Vgpr(pair),
                src: VectorSource::Vgpr(Vgpr(low)),
            };
            let copy_high = Machine::VectorMov {
                dst: Vgpr(pair + 1),
                src: VectorSource::Vgpr(high),
            };
            if high.0 == pair {
                code.push(copy_high);
                code.push(copy_low);
            } else {
                code.push(copy_low);
                code.push(copy_high);
            }
            continue;
        }
        let m = if let Some(offset) = name.strip_prefix("s_load_dwordx4:") {
            if args.len() != 2 {
                return Err("invalid scalar load".into());
            }
            Machine::ScalarLoad {
                dst: ScalarLoadDst::Dwordx4(SgprQuad(preg(
                    &args[0],
                    Bank::Scalar,
                    4,
                    Access::Def,
                )?)),
                base: s2(&args[1])?,
                offset: offset.parse().map_err(|_| "invalid scalar offset")?,
            }
        } else if let Some(offset) = name.strip_prefix("s_load_dwordx2:") {
            if args.len() != 2 {
                return Err("invalid scalar load".into());
            }
            let dst = preg(&args[0], Bank::Scalar, 2, Access::Def)?;
            Machine::ScalarLoad {
                dst: ScalarLoadDst::Dwordx2(SgprPair(dst)),
                base: s2(&args[1])?,
                offset: offset.parse().map_err(|_| "invalid scalar offset")?,
            }
        } else {
            match (name.as_str(), args) {
                ("v_mov_b32", [dst, src]) => Machine::VectorMov {
                    dst: v(dst, Access::Def)?,
                    src: match src.reg {
                        Register::Literal(bits) if src.access == Access::Use => {
                            VectorSource::Scalar(ScalarSource::Literal(bits))
                        }
                        _ if src.ty == scalar() && src.access == Access::Use => {
                            VectorSource::Scalar(ScalarSource::Sgpr(Sgpr(preg(
                                src,
                                Bank::Scalar,
                                1,
                                Access::Use,
                            )?)))
                        }
                        _ => VectorSource::Vgpr(v(src, Access::Use)?),
                    },
                },
                (name, [dst, imm, src])
                    if name.starts_with("v_lshlrev_b32:") || name.starts_with("v_lshrrev_b32:") =>
                {
                    let (shift, op, prefix) =
                        if let Some(shift) = name.strip_prefix("v_lshrrev_b32:") {
                            (shift, VectorOp::LshrRevB32, "v_lshrrev_b32:")
                        } else {
                            (
                                &name["v_lshlrev_b32:".len()..],
                                VectorOp::LshlRevB32,
                                "v_lshlrev_b32:",
                            )
                        };
                    let shift: u32 = shift.parse().map_err(|_| "invalid shift")?;
                    if !(1..=31).contains(&shift)
                        || name != format!("{prefix}{shift}")
                        || imm.reg != Register::Literal(shift)
                    {
                        return Err("invalid shift".into());
                    }
                    Machine::VectorAlu32 {
                        op,
                        dst: v(dst, Access::Def)?,
                        src0: VectorSource::Scalar(ScalarSource::Inline(shift as i32)),
                        src1: v(src, Access::Use)?,
                    }
                }
                // A pair destination is the address low word; its high word
                // stays undefined until `v_pair` completes the address.
                ("v_add_co_u32", [dst, a, b, carry])
                    if carry.reg == Register::Physical(PReg::Special(Special::Vcc))
                        && carry.ty == (Type::LaneMask { words: 2 })
                        && carry.access == Access::Def
                        && carry.implicit =>
                {
                    let low = match dst.ty {
                        t if t == vector() => v(dst, Access::Def)?,
                        t if t == vector_pair() => {
                            let low = preg(dst, Bank::Vector, 2, Access::Def)?;
                            if low % 2 != 0 {
                                return Err("misaligned vector pair".into());
                            }
                            Vgpr(low)
                        }
                        _ => return Err("invalid carry destination".into()),
                    };
                    Machine::VectorAlu32 {
                        op: VectorOp::AddCoU32,
                        dst: low,
                        src0: VectorSource::Vgpr(v(a, Access::Use)?),
                        src1: v(b, Access::Use)?,
                    }
                }
                ("v_addc_co_u32", [dst, a, b, carry])
                    if carry.reg == Register::Physical(PReg::Special(Special::Vcc))
                        && carry.ty == (Type::LaneMask { words: 2 })
                        && carry.access == Access::UseDef
                        && carry.implicit =>
                {
                    Machine::VectorAlu32 {
                        op: VectorOp::AddcCoU32,
                        dst: v(dst, Access::Def)?,
                        src0: VectorSource::Vgpr(v(a, Access::Use)?),
                        src1: v(b, Access::Use)?,
                    }
                }
                ("v_add_f32", [dst, a, b]) => Machine::VectorAlu32 {
                    op: VectorOp::AddF32,
                    dst: v(dst, Access::Def)?,
                    src0: VectorSource::Vgpr(v(a, Access::Use)?),
                    src1: v(b, Access::Use)?,
                },
                ("global_load_dword", [dst, base, offset]) => Machine::GlobalLoad {
                    dst: v(dst, Access::Def)?,
                    address: GlobalAddress::ScalarBase {
                        base: s2(base)?,
                        offset: v(offset, Access::Use)?,
                    },
                    offset: 0,
                },
                ("global_load_dword", [dst, address]) => Machine::GlobalLoad {
                    dst: v(dst, Access::Def)?,
                    address: GlobalAddress::Vector(VgprPair(preg(
                        address,
                        Bank::Vector,
                        2,
                        Access::Use,
                    )?)),
                    offset: 0,
                },
                ("global_store_dword", [src, base, offset]) => Machine::GlobalStore {
                    src: v(src, Access::Use)?,
                    address: GlobalAddress::ScalarBase {
                        base: s2(base)?,
                        offset: v(offset, Access::Use)?,
                    },
                    offset: 0,
                },
                ("global_store_dword", [src, address]) => Machine::GlobalStore {
                    src: v(src, Access::Use)?,
                    address: GlobalAddress::Vector(VgprPair(preg(
                        address,
                        Bank::Vector,
                        2,
                        Access::Use,
                    )?)),
                    offset: 0,
                },
                _ => return Err(format!("unsupported selected instruction {name}")),
            }
        };
        code.push(m);
    }
    code.push(Machine::EndPgm);
    let code = crate::hazards::prepare(&code).map_err(str::to_owned)?;
    let mut bytes = Vec::new();
    for instruction in code {
        bytes.extend(crate::encode::encode(instruction).map_err(|e| format!("encoding: {e:?}"))?);
    }
    Ok(bytes)
}
