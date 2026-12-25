//! Reference interpreter oracle for [`ValidatedLir`].
//!
//! Executes LIR functions directly against [`radix_lir::semantics`] with linear byte-addressed
//! stack frames, read-only [`radix_lir::DataObject`] memory, and a pluggable [`RuntimeHost`]
//! for `faber-rt-v1` imports. Used to verify `MIR oracle == LIR oracle == native backend`.

use radix_lir::semantics::{
    EvalError, Scalar, eval_bit, eval_cmp, eval_convert, eval_float_bin, eval_int_bin,
    eval_int_ovf, eval_int_sat,
};
use radix_lir::{
    AtomicOp, BlockId, CANONICAL_PTR_BYTES, Constant, DataId, FuncId, Import, Op, SlotId, Target,
    Term, TrapKind, ValId, ValidatedLir,
};
use std::collections::HashMap;
use std::fmt;

/// Host hook for external `faber-rt-v1` import calls during oracle execution.
pub trait RuntimeHost {
    /// Invoke `import` with evaluated `args`, returning its scalar result (if any) or a trap.
    ///
    /// # Errors
    /// Returns [`TrapKind`] if the runtime import terminates execution.
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        memory: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind>;
}

/// Default no-op host that traps if an unexpected runtime import is called.
#[derive(Debug, Default)]
pub struct NoopHost;

impl RuntimeHost for NoopHost {
    fn call_import(
        &mut self,
        _import: &Import,
        _args: &[Scalar],
        _memory: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        Err(TrapKind::ProgramLogic)
    }
}

/// Result of executing an LIR function on the oracle.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Returned(Vec<Scalar>),
    Trapped { kind: TrapKind, site: u32 },
}

/// Oracle execution failure (distinct from a program-level [`Outcome::Trapped`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OracleError {
    UnknownFunction(FuncId),
    UnknownBlock(BlockId),
    UndefinedValue(ValId),
    InvalidMemoryAccess { addr: u64, len: usize },
    UnsupportedOp(&'static str),
    StepLimitExceeded,
    UnreachableReached,
    TypeMismatch,
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFunction(id) => write!(f, "unknown function fn{}", id.0),
            Self::UnknownBlock(id) => write!(f, "unknown block bb{}", id.0),
            Self::UndefinedValue(id) => write!(f, "undefined value v{}", id.0),
            Self::InvalidMemoryAccess { addr, len } => {
                write!(f, "invalid memory access at 0x{addr:x} (len {len})")
            }
            Self::UnsupportedOp(name) => write!(f, "unsupported oracle op `{name}`"),
            Self::StepLimitExceeded => f.write_str("oracle step limit exceeded"),
            Self::UnreachableReached => f.write_str("executed unreachable terminator"),
            Self::TypeMismatch => f.write_str("runtime scalar type mismatch"),
        }
    }
}

impl std::error::Error for OracleError {}

/// Linear byte-addressed memory holding static data objects, active stack frames,
/// and synthetic non-dereferenceable addresses for internal functions.
#[derive(Debug, Default)]
pub struct OracleMemory {
    bytes: Vec<u8>,
    data_addrs: HashMap<DataId, u64>,
    func_addrs: HashMap<FuncId, u64>,
    addr_to_func: HashMap<u64, FuncId>,
    /// Half-open `[start, start+len)` ranges that must not be written (static `DataObjects`).
    readonly_ranges: Vec<(u64, usize)>,
}

const FUNC_ADDR_BASE: u64 = 0xF000_0000;
const FUNC_ADDR_STRIDE: u64 = 16;

impl OracleMemory {
    fn new(validated: &ValidatedLir<'_>) -> Self {
        // Reserve byte 0..16 so address 0 is always an invalid null pointer.
        let mut mem = Self {
            bytes: vec![0; 16],
            data_addrs: HashMap::new(),
            func_addrs: HashMap::new(),
            addr_to_func: HashMap::new(),
            readonly_ranges: Vec::new(),
        };
        for obj in &validated.program().data {
            let align = usize::try_from(obj.align.max(1)).unwrap_or(1);
            let addr = mem.alloc_bytes(obj.bytes.len(), align);
            let start = usize::try_from(addr).unwrap_or(0);
            mem.bytes[start..start + obj.bytes.len()].copy_from_slice(&obj.bytes);
            mem.data_addrs.insert(obj.id, addr);
            if obj.readonly {
                mem.readonly_ranges.push((addr, obj.bytes.len()));
            }
        }
        for (idx, func) in validated.program().functions.iter().enumerate() {
            let addr = FUNC_ADDR_BASE + (idx as u64) * FUNC_ADDR_STRIDE;
            mem.func_addrs.insert(func.id, addr);
            mem.addr_to_func.insert(addr, func.id);
        }
        mem
    }

    /// Allocate `size` zeroed bytes aligned to `align`, returning the base address.
    pub fn alloc_bytes(&mut self, size: usize, align: usize) -> u64 {
        let rem = self.bytes.len() % align.max(1);
        if rem != 0 {
            self.bytes.resize(self.bytes.len() + (align - rem), 0);
        }
        let base = self.bytes.len();
        self.bytes.resize(base + size, 0);
        base as u64
    }

    fn overlaps_readonly(&self, addr: u64, len: usize) -> bool {
        let Ok(start) = usize::try_from(addr) else {
            return true;
        };
        let Some(end) = start.checked_add(len) else {
            return true;
        };
        // Half-open ranges: empty write (`len == 0`) or empty readonly object
        // never overlaps, even when the point lies strictly inside the other.
        self.readonly_ranges.iter().any(|&(ro_addr, ro_len)| {
            let Ok(ro_start) = usize::try_from(ro_addr) else {
                return true;
            };
            let Some(ro_end) = ro_start.checked_add(ro_len) else {
                return true;
            };
            start.max(ro_start) < end.min(ro_end)
        })
    }

    /// Read `len` bytes starting at `addr`.
    ///
    /// # Errors
    /// Returns [`OracleError::InvalidMemoryAccess`] if `addr` is null or out of bounds.
    pub fn read(&self, addr: u64, len: usize) -> Result<&[u8], OracleError> {
        if addr == 0 {
            return Err(OracleError::InvalidMemoryAccess { addr, len });
        }
        let start =
            usize::try_from(addr).map_err(|_| OracleError::InvalidMemoryAccess { addr, len })?;
        let end = start
            .checked_add(len)
            .ok_or(OracleError::InvalidMemoryAccess { addr, len })?;
        self.bytes
            .get(start..end)
            .ok_or(OracleError::InvalidMemoryAccess { addr, len })
    }

    /// Write `src` bytes starting at `addr`.
    ///
    /// # Errors
    /// Returns [`OracleError::InvalidMemoryAccess`] if `addr` is null, out of bounds, or
    /// overlaps a read-only data object.
    pub fn write(&mut self, addr: u64, src: &[u8]) -> Result<(), OracleError> {
        let len = src.len();
        if addr == 0 || self.overlaps_readonly(addr, len) {
            return Err(OracleError::InvalidMemoryAccess { addr, len });
        }
        let start =
            usize::try_from(addr).map_err(|_| OracleError::InvalidMemoryAccess { addr, len })?;
        let end = start
            .checked_add(len)
            .ok_or(OracleError::InvalidMemoryAccess { addr, len })?;
        let slice = self
            .bytes
            .get_mut(start..end)
            .ok_or(OracleError::InvalidMemoryAccess { addr, len })?;
        slice.copy_from_slice(src);
        Ok(())
    }

    /// Zero `len` bytes starting at `addr` without allocating a temporary buffer.
    ///
    /// # Errors
    /// Returns [`OracleError::InvalidMemoryAccess`] if `addr` is null, out of bounds, or
    /// overlaps a read-only data object.
    pub fn zero(&mut self, addr: u64, len: usize) -> Result<(), OracleError> {
        if addr == 0 || self.overlaps_readonly(addr, len) {
            return Err(OracleError::InvalidMemoryAccess { addr, len });
        }
        let start =
            usize::try_from(addr).map_err(|_| OracleError::InvalidMemoryAccess { addr, len })?;
        let end = start
            .checked_add(len)
            .ok_or(OracleError::InvalidMemoryAccess { addr, len })?;
        let slice = self
            .bytes
            .get_mut(start..end)
            .ok_or(OracleError::InvalidMemoryAccess { addr, len })?;
        slice.fill(0);
        Ok(())
    }
}

/// Execute `func` in `validated` with `args` using `host` for external imports.
///
/// # Errors
/// Returns [`OracleError`] on internal execution failures (step limit, invalid memory, etc.).
pub fn run(
    validated: &ValidatedLir<'_>,
    func: FuncId,
    args: &[Scalar],
    host: &mut dyn RuntimeHost,
) -> Result<Outcome, OracleError> {
    run_with_ptr_bytes(validated, CANONICAL_PTR_BYTES, func, args, host)
}

/// Execute `func` under a consumer `target`'s pointer width. A 4-byte consumer
/// (`Target::wasm32()`, `ptr_bytes == 4`) narrows the canonical 8-byte forms: `Bitcast`
/// `Ptr -> I64` zero-extends and `I64 -> Ptr` keeps the low 32 bits, `PtrAdd` wraps in
/// 32 bits, and `Load`/`Store` of `Ty::Ptr` transfer `target.ptr_bytes` bytes.
///
/// # Errors
/// Returns [`OracleError`] on internal execution failures (step limit, invalid memory, etc.).
pub fn run_for_target(
    validated: &ValidatedLir<'_>,
    target: &Target,
    func: FuncId,
    args: &[Scalar],
    host: &mut dyn RuntimeHost,
) -> Result<Outcome, OracleError> {
    run_with_ptr_bytes(validated, target.ptr_bytes, func, args, host)
}

fn run_with_ptr_bytes(
    validated: &ValidatedLir<'_>,
    ptr_bytes: u32,
    func: FuncId,
    args: &[Scalar],
    host: &mut dyn RuntimeHost,
) -> Result<Outcome, OracleError> {
    let mut memory = OracleMemory::new(validated);
    let mut steps = 0usize;
    exec_function(
        validated,
        ptr_bytes,
        func,
        args,
        host,
        &mut memory,
        &mut steps,
    )
}

const MAX_STEPS: usize = 1_000_000;

fn eval_constant(c: Constant) -> Scalar {
    match c {
        Constant::I8(v) => Scalar::I8(v),
        Constant::I16(v) => Scalar::I16(v),
        Constant::I32(v) => Scalar::I32(v),
        Constant::I64(v) => Scalar::I64(v),
        Constant::I128(v) => Scalar::I128(v),
        Constant::F32(v) => Scalar::F32(v),
        Constant::F64(v) => Scalar::F64(v),
        Constant::NullPtr => Scalar::Ptr(0),
    }
}

fn narrow_addr(addr: u64, ptr_bytes: u32) -> u64 {
    if ptr_bytes == 4 {
        #[allow(clippy::cast_possible_truncation)]
        let narrow = addr as u32;
        u64::from(narrow)
    } else {
        addr
    }
}

fn scalar_as_i64(s: Scalar) -> Result<i64, OracleError> {
    match s {
        Scalar::I8(v) => Ok(i64::from(v)),
        Scalar::I16(v) => Ok(i64::from(v)),
        Scalar::I32(v) => Ok(i64::from(v)),
        Scalar::I64(v) => Ok(v),
        _ => Err(OracleError::TypeMismatch),
    }
}

fn eval_bitnot(s: Scalar) -> Result<Scalar, OracleError> {
    match s {
        Scalar::I8(v) => Ok(Scalar::I8(!v)),
        Scalar::I16(v) => Ok(Scalar::I16(!v)),
        Scalar::I32(v) => Ok(Scalar::I32(!v)),
        Scalar::I64(v) => Ok(Scalar::I64(!v)),
        Scalar::I128(v) => Ok(Scalar::I128(!v)),
        _ => Err(OracleError::TypeMismatch),
    }
}

fn exec_function(
    validated: &ValidatedLir<'_>,
    ptr_bytes: u32,
    func_id: FuncId,
    args: &[Scalar],
    host: &mut dyn RuntimeHost,
    memory: &mut OracleMemory,
    steps: &mut usize,
) -> Result<Outcome, OracleError> {
    let program = validated.program();
    let func = program
        .function(func_id)
        .ok_or(OracleError::UnknownFunction(func_id))?;

    let mut slot_addrs: HashMap<SlotId, u64> = HashMap::new();
    for slot in &func.slots {
        let size = usize::try_from(slot.size).unwrap_or(0);
        let align = usize::try_from(slot.align.max(1)).unwrap_or(1);
        slot_addrs.insert(slot.id, memory.alloc_bytes(size, align));
    }

    let mut env: HashMap<ValId, Scalar> = HashMap::new();
    let mut current_bb = BlockId(0);
    let mut incoming: Vec<Scalar> = args.to_vec();

    loop {
        let block = func
            .block(current_bb)
            .ok_or(OracleError::UnknownBlock(current_bb))?;
        for (&(val_id, _), &val) in block.params.iter().zip(&incoming) {
            env.insert(val_id, val);
        }

        for inst in &block.insts {
            *steps += 1;
            if *steps > MAX_STEPS {
                return Err(OracleError::StepLimitExceeded);
            }

            let get = |id: ValId| -> Result<Scalar, OracleError> {
                env.get(&id).copied().ok_or(OracleError::UndefinedValue(id))
            };

            match &inst.op {
                Op::Const(c) => {
                    env.insert(inst.results[0].0, eval_constant(*c));
                }
                Op::IntBin { op, lhs, rhs } => match eval_int_bin(*op, get(*lhs)?, get(*rhs)?) {
                    Ok(v) => {
                        env.insert(inst.results[0].0, v);
                    }
                    Err(EvalError::Trap(kind)) => return Ok(Outcome::Trapped { kind, site: 0 }),
                    Err(EvalError::TypeMismatch) => return Err(OracleError::TypeMismatch),
                },
                Op::IntBinOvf { op, lhs, rhs } => {
                    let (val, ovf) = eval_int_ovf(*op, get(*lhs)?, get(*rhs)?)
                        .map_err(|_| OracleError::TypeMismatch)?;
                    env.insert(inst.results[0].0, val);
                    env.insert(inst.results[1].0, ovf);
                }
                Op::IntBinSat { op, lhs, rhs } => {
                    let v = eval_int_sat(*op, get(*lhs)?, get(*rhs)?)
                        .map_err(|_| OracleError::TypeMismatch)?;
                    env.insert(inst.results[0].0, v);
                }
                Op::FloatBin { op, lhs, rhs } => {
                    let v = eval_float_bin(*op, get(*lhs)?, get(*rhs)?)
                        .map_err(|_| OracleError::TypeMismatch)?;
                    env.insert(inst.results[0].0, v);
                }
                Op::Fma { a, b, c } => {
                    let v = match (get(*a)?, get(*b)?, get(*c)?) {
                        (Scalar::F32(x), Scalar::F32(y), Scalar::F32(z)) => {
                            Scalar::F32(x.mul_add(y, z))
                        }
                        (Scalar::F64(x), Scalar::F64(y), Scalar::F64(z)) => {
                            Scalar::F64(x.mul_add(y, z))
                        }
                        _ => return Err(OracleError::TypeMismatch),
                    };
                    env.insert(inst.results[0].0, v);
                }
                Op::Bit { op, lhs, rhs } => {
                    let v = eval_bit(*op, get(*lhs)?, get(*rhs)?)
                        .map_err(|_| OracleError::TypeMismatch)?;
                    env.insert(inst.results[0].0, v);
                }
                Op::BitNot(v) => {
                    env.insert(inst.results[0].0, eval_bitnot(get(*v)?)?);
                }
                Op::Cmp { op, lhs, rhs } => {
                    let v = eval_cmp(*op, get(*lhs)?, get(*rhs)?)
                        .map_err(|_| OracleError::TypeMismatch)?;
                    env.insert(inst.results[0].0, v);
                }
                Op::Select {
                    cond,
                    when_true,
                    when_false,
                } => {
                    let Scalar::I8(flag) = get(*cond)? else {
                        return Err(OracleError::TypeMismatch);
                    };
                    let chosen = if flag != 0 {
                        get(*when_true)?
                    } else {
                        get(*when_false)?
                    };
                    env.insert(inst.results[0].0, chosen);
                }
                Op::Convert { op, src, dst } => {
                    match eval_convert(*op, get(*src)?, *dst, ptr_bytes) {
                        Ok(v) => {
                            env.insert(inst.results[0].0, v);
                        }
                        Err(EvalError::Trap(kind)) => {
                            return Ok(Outcome::Trapped { kind, site: 0 });
                        }
                        Err(EvalError::TypeMismatch) => return Err(OracleError::TypeMismatch),
                    }
                }
                Op::StackAddr(slot) => {
                    let addr = *slot_addrs
                        .get(slot)
                        .ok_or(OracleError::InvalidMemoryAccess { addr: 0, len: 0 })?;
                    env.insert(inst.results[0].0, Scalar::Ptr(addr));
                }
                Op::DataAddr(data) => {
                    let addr = *memory
                        .data_addrs
                        .get(data)
                        .ok_or(OracleError::InvalidMemoryAccess { addr: 0, len: 0 })?;
                    env.insert(inst.results[0].0, Scalar::Ptr(addr));
                }
                Op::FuncAddr(func_id) => {
                    let addr = *memory
                        .func_addrs
                        .get(func_id)
                        .ok_or(OracleError::UnknownFunction(*func_id))?;
                    env.insert(inst.results[0].0, Scalar::Ptr(addr));
                }
                Op::PtrAdd { base, offset } => {
                    let Scalar::Ptr(b) = get(*base)? else {
                        return Err(OracleError::TypeMismatch);
                    };
                    let off = scalar_as_i64(get(*offset)?)?;
                    let next = if ptr_bytes == 4 {
                        #[allow(clippy::cast_possible_truncation)]
                        let narrowed = (b as u32).wrapping_add(off as u32);
                        u64::from(narrowed)
                    } else {
                        b.wrapping_add_signed(off)
                    };
                    env.insert(inst.results[0].0, Scalar::Ptr(next));
                }
                Op::Load {
                    addr, offset, ty, ..
                } => {
                    let Scalar::Ptr(base) = get(*addr)? else {
                        return Err(OracleError::TypeMismatch);
                    };
                    let eff = narrow_addr(base.wrapping_add_signed(i64::from(*offset)), ptr_bytes);
                    let len = usize::try_from(ty.byte_size(ptr_bytes)).unwrap_or(0);
                    let raw = memory.read(eff, len)?;
                    let val = Scalar::from_le_bytes(*ty, raw).ok_or(OracleError::TypeMismatch)?;
                    env.insert(inst.results[0].0, val);
                }
                Op::Store {
                    addr, offset, val, ..
                } => {
                    let Scalar::Ptr(base) = get(*addr)? else {
                        return Err(OracleError::TypeMismatch);
                    };
                    let eff = narrow_addr(base.wrapping_add_signed(i64::from(*offset)), ptr_bytes);
                    let raw = get(*val)?.to_le_bytes(ptr_bytes);
                    memory.write(eff, &raw)?;
                }
                Op::Fence(_) => {}
                Op::MemCopy { dst, src, len } => {
                    let (Scalar::Ptr(d), Scalar::Ptr(s)) = (get(*dst)?, get(*src)?) else {
                        return Err(OracleError::TypeMismatch);
                    };
                    let n = usize::try_from(scalar_as_i64(get(*len)?)?)
                        .map_err(|_| OracleError::InvalidMemoryAccess { addr: d, len: 0 })?;
                    let copy = memory.read(s, n)?.to_vec();
                    memory.write(d, &copy)?;
                }
                Op::MemZero { dst, len } => {
                    let Scalar::Ptr(d) = get(*dst)? else {
                        return Err(OracleError::TypeMismatch);
                    };
                    let n = usize::try_from(scalar_as_i64(get(*len)?)?)
                        .map_err(|_| OracleError::InvalidMemoryAccess { addr: d, len: 0 })?;
                    memory.zero(d, n)?;
                }
                Op::Call { func: callee, args } => {
                    let call_args = args
                        .iter()
                        .map(|&v| get(v))
                        .collect::<Result<Vec<_>, _>>()?;
                    match exec_function(
                        validated, ptr_bytes, *callee, &call_args, host, memory, steps,
                    )? {
                        Outcome::Returned(vals) => {
                            for (&(res_id, _), val) in inst.results.iter().zip(vals) {
                                env.insert(res_id, val);
                            }
                        }
                        trapped @ Outcome::Trapped { .. } => return Ok(trapped),
                    }
                }
                Op::CallImport { import, args } => {
                    let imp = program
                        .import(*import)
                        .ok_or(OracleError::UnsupportedOp("unknown import"))?;
                    let call_args = args
                        .iter()
                        .map(|&v| get(v))
                        .collect::<Result<Vec<_>, _>>()?;
                    match host.call_import(imp, &call_args, memory) {
                        Ok(Some(v)) => {
                            if let Some(&(res_id, _)) = inst.results.first() {
                                env.insert(res_id, v);
                            }
                        }
                        Ok(None) => {}
                        Err(kind) => return Ok(Outcome::Trapped { kind, site: 0 }),
                    }
                }
                Op::CallIndirect { callee, sig, args } => {
                    let Scalar::Ptr(addr) = get(*callee)? else {
                        return Err(OracleError::TypeMismatch);
                    };
                    let func_id = *memory
                        .addr_to_func
                        .get(&addr)
                        .ok_or(OracleError::InvalidMemoryAccess { addr, len: 0 })?;
                    let target_fn = program
                        .function(func_id)
                        .ok_or(OracleError::UnknownFunction(func_id))?;
                    if &target_fn.sig != sig {
                        return Err(OracleError::TypeMismatch);
                    }
                    let call_args = args
                        .iter()
                        .map(|&v| get(v))
                        .collect::<Result<Vec<_>, _>>()?;
                    match exec_function(
                        validated, ptr_bytes, func_id, &call_args, host, memory, steps,
                    )? {
                        Outcome::Returned(vals) => {
                            for (&(res_id, _), val) in inst.results.iter().zip(vals) {
                                env.insert(res_id, val);
                            }
                        }
                        trapped @ Outcome::Trapped { .. } => return Ok(trapped),
                    }
                }
                Op::Atomic {
                    op,
                    addr,
                    val,
                    expected,
                    ordering: _,
                } => {
                    let Scalar::Ptr(base) = get(*addr)? else {
                        return Err(OracleError::TypeMismatch);
                    };
                    let eff = narrow_addr(base, ptr_bytes);
                    match op {
                        AtomicOp::Load => {
                            let (res_id, res_ty) = inst.results[0];
                            let len = usize::try_from(res_ty.byte_size(ptr_bytes)).unwrap_or(0);
                            let raw = memory.read(eff, len)?;
                            let v = Scalar::from_le_bytes(res_ty, raw)
                                .ok_or(OracleError::TypeMismatch)?;
                            env.insert(res_id, v);
                        }
                        AtomicOp::Store => {
                            let src = val.ok_or(OracleError::TypeMismatch)?;
                            let raw = get(src)?.to_le_bytes(ptr_bytes);
                            memory.write(eff, &raw)?;
                        }
                        AtomicOp::Add => {
                            let src = val.ok_or(OracleError::TypeMismatch)?;
                            let rhs = get(src)?;
                            let (res_id, res_ty) = inst.results[0];
                            let len = usize::try_from(res_ty.byte_size(ptr_bytes)).unwrap_or(0);
                            let raw = memory.read(eff, len)?;
                            let old = Scalar::from_le_bytes(res_ty, raw)
                                .ok_or(OracleError::TypeMismatch)?;
                            let next = match (old, rhs) {
                                (Scalar::I8(l), Scalar::I8(r)) => Scalar::I8(l.wrapping_add(r)),
                                (Scalar::I16(l), Scalar::I16(r)) => Scalar::I16(l.wrapping_add(r)),
                                (Scalar::I32(l), Scalar::I32(r)) => Scalar::I32(l.wrapping_add(r)),
                                (Scalar::I64(l), Scalar::I64(r)) => Scalar::I64(l.wrapping_add(r)),
                                (Scalar::I128(l), Scalar::I128(r)) => {
                                    Scalar::I128(l.wrapping_add(r))
                                }
                                _ => return Err(OracleError::TypeMismatch),
                            };
                            memory.write(eff, &next.to_le_bytes(ptr_bytes))?;
                            env.insert(res_id, old);
                        }
                        AtomicOp::Exchange => {
                            let src = val.ok_or(OracleError::TypeMismatch)?;
                            let next = get(src)?;
                            let (res_id, res_ty) = inst.results[0];
                            let len = usize::try_from(res_ty.byte_size(ptr_bytes)).unwrap_or(0);
                            let raw = memory.read(eff, len)?;
                            let old = Scalar::from_le_bytes(res_ty, raw)
                                .ok_or(OracleError::TypeMismatch)?;
                            memory.write(eff, &next.to_le_bytes(ptr_bytes))?;
                            env.insert(res_id, old);
                        }
                        AtomicOp::CompareExchange => {
                            let src = val.ok_or(OracleError::TypeMismatch)?;
                            let exp_id = expected.ok_or(OracleError::TypeMismatch)?;
                            let next = get(src)?;
                            let exp = get(exp_id)?;
                            let (res_id, res_ty) = inst.results[0];
                            let len = usize::try_from(res_ty.byte_size(ptr_bytes)).unwrap_or(0);
                            let raw = memory.read(eff, len)?;
                            let old = Scalar::from_le_bytes(res_ty, raw)
                                .ok_or(OracleError::TypeMismatch)?;
                            if old == exp {
                                memory.write(eff, &next.to_le_bytes(ptr_bytes))?;
                            }
                            env.insert(res_id, old);
                        }
                    }
                }
            }
        }

        let eval_args = |vals: &[ValId]| -> Result<Vec<Scalar>, OracleError> {
            vals.iter()
                .map(|id| env.get(id).copied().ok_or(OracleError::UndefinedValue(*id)))
                .collect()
        };

        match &block.term {
            Term::Jump { target, args } => {
                incoming = eval_args(args)?;
                current_bb = *target;
            }
            Term::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let Scalar::I8(flag) = env
                    .get(cond)
                    .copied()
                    .ok_or(OracleError::UndefinedValue(*cond))?
                else {
                    return Err(OracleError::TypeMismatch);
                };
                if flag != 0 {
                    incoming = eval_args(then_args)?;
                    current_bb = *then_bb;
                } else {
                    incoming = eval_args(else_args)?;
                    current_bb = *else_bb;
                }
            }
            Term::Switch {
                val,
                cases,
                default_bb,
                default_args,
            } => {
                let scrut = scalar_as_i64(
                    env.get(val)
                        .copied()
                        .ok_or(OracleError::UndefinedValue(*val))?,
                )?;
                if let Some(case) = cases.iter().find(|c| c.value == scrut) {
                    incoming = eval_args(&case.args)?;
                    current_bb = case.target;
                } else {
                    incoming = eval_args(default_args)?;
                    current_bb = *default_bb;
                }
            }
            Term::Return { vals } => return Ok(Outcome::Returned(eval_args(vals)?)),
            Term::Trap { kind, site } => {
                return Ok(Outcome::Trapped {
                    kind: *kind,
                    site: *site,
                });
            }
            Term::Unreachable => return Err(OracleError::UnreachableReached),
        }
    }
}

pub mod provider;

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
