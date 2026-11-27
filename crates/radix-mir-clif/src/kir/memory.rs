//! Loads, stores and aggregates: every access is checked against its row's
//! length before the address is formed.

use super::lane::{Cell, Lane, Row};
use super::numeric::cell_float;
use super::values::{Val, is_bits, is_integer, is_packed_vector, scalar_carrier};
use super::{impossible, internal, not_yet};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    InstBuilder, MemFlagsData, StackSlotData, StackSlotKind, Value, types,
};
use radix_kir::ir::{Expr, Place, StorePolicy};
use radix_kir::printer::PrintError;
use radix_kir::types::{AccessWidth, ScalarType, Type, VectorWidth};

/// The byte offset of the sticky `bad` flag word of a stored `Decimal128`
/// (two 64-bit value words, a 32-bit scale, then the flag).
const DECIMAL_BAD_OFFSET: i32 = 20;

impl Lane<'_, '_> {
    fn row_of(&self, place: &Place) -> Result<Row, PrintError> {
        let found = match place {
            Place::Buffer { param, .. } => self.buffers.get(param),
            Place::Scratch { name, .. } => self.scratch.get(name),
            Place::Shared { .. } => return Err(not_yet("shared arrays")),
            Place::Private { array, .. } => self.private.get(array),
        };
        found.cloned().ok_or_else(|| {
            internal(format!(
                "a place `{}` the stage does not bind",
                place.name()
            ))
        })
    }

    /// The checked address of `width` consecutive cells from `place`'s index.
    pub(super) fn cell_address(
        &mut self,
        place: &Place,
        width: AccessWidth,
        write: bool,
    ) -> Result<(Value, Cell), PrintError> {
        let row = self.row_of(place)?;
        let index = self.expr(place.index())?;
        let index = index.one();
        let mut bad = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, index, row.count);
        if width != AccessWidth::W1 {
            let last = self.b.ins().iadd_imm_s(index, i64::from(width.lanes() - 1));
            let past = self
                .b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, last, row.count);
            bad = self.b.ins().bor(bad, past);
        }
        if write {
            let zero = self.b.ins().iconst(self.pointer, 0);
            let none = self.b.ins().icmp(IntCC::Equal, row.scratch, zero);
            bad = self.b.ins().bor(bad, none);
        }
        self.fatal_if(bad, self.fatal_bounds);
        let base = if write {
            row.scratch
        } else if self.sequential || self.owns_cell(place) {
            // One sequential lane, or a lane loading a cell it stores to itself: a read after a
            // write of that cell must see the write. The scratch is one private copy per
            // binding, shared by every lane of the chunk, so only a cell this lane provably
            // stores to may read it; every other cell reads the launch snapshot.
            let zero = self.b.ins().iconst(self.pointer, 0);
            let none = self.b.ins().icmp(IntCC::Equal, row.scratch, zero);
            self.b.ins().select(none, row.read, row.scratch)
        } else {
            row.read
        };
        let offset = self.b.ins().imul_imm_s(index, i64::from(row.cell.size()));
        let address = self.b.ins().iadd(base, offset);
        Ok((address, row.cell))
    }

    /// A vector value from its scalar lanes: packed into one `f32x4` when the
    /// type is packed, one carrier per lane otherwise. Lanes that are all the
    /// same value are one `splat`, which is what a scalar multiplicand over a
    /// vector addend is.
    #[allow(clippy::wrong_self_convention)]
    pub(super) fn from_lanes(&mut self, ty: Type, lanes: Vec<Value>) -> Val {
        if !is_packed_vector(&ty) {
            return Val { ty, parts: lanes };
        }
        let same = lanes.iter().all(|lane| *lane == lanes[0]);
        let mut packed = self.b.ins().splat(types::F32X4, lanes[0]);
        for (index, lane) in lanes.iter().enumerate().skip(1) {
            if same {
                break;
            }
            let at = u8::try_from(index).expect("a lane index below four");
            packed = self.b.ins().insertlane(packed, *lane, at);
        }
        Val {
            ty,
            parts: vec![packed],
        }
    }

    /// `Load { from, width }`.
    pub fn load_place(&mut self, from: &Place, width: AccessWidth) -> Result<Val, PrintError> {
        let (address, cell) = self.cell_address(from, width, false)?;
        match cell {
            Cell::Aggregate(ty) => {
                if width != AccessWidth::W1 {
                    return Err(not_yet("wide access to a record or decimal element"));
                }
                Ok(Val {
                    ty,
                    parts: vec![address],
                })
            }
            Cell::Scalar(scalar) => {
                if width == AccessWidth::W1 {
                    return Ok(self.load_scalar(scalar, address));
                }
                let lane_ty = widened_load_type(scalar);
                let ty = Type::Vector {
                    elem: lane_ty,
                    width: if width == AccessWidth::W2 {
                        VectorWidth::W2
                    } else {
                        VectorWidth::W4
                    },
                };
                if scalar == ScalarType::F32 && is_packed_vector(&ty) {
                    // One four-wide access: the bounds check above covers all
                    // four cells, and an unaligned vector load is allowed.
                    let value = self
                        .b
                        .ins()
                        .load(types::F32X4, MemFlagsData::new(), address, 0);
                    return Ok(Val {
                        ty,
                        parts: vec![value],
                    });
                }
                let mut parts = Vec::new();
                for lane in 0..width.lanes() {
                    let offset = i32::try_from(lane * scalar.size_bytes())
                        // target: a Cranelift memory offset is a 32-bit signed immediate
                        .map_err(|_| impossible("an access offset beyond 2^31"))?;
                    let at = self.b.ins().iadd_imm_s(address, i64::from(offset));
                    parts.push(self.load_scalar(scalar, at).one());
                }
                Ok(self.from_lanes(ty, parts))
            }
        }
    }

    /// One cell of type `scalar` at `address`, in its carrier. `f16` and `bf16`
    /// widen to `f32` exactly.
    pub fn load_scalar(&mut self, scalar: ScalarType, address: Value) -> Val {
        let flags = MemFlagsData::new();
        let value = match scalar {
            ScalarType::F32 => self.b.ins().load(types::F32, flags, address, 0),
            ScalarType::F64 => self.b.ins().load(types::F64, flags, address, 0),
            ScalarType::F16 => {
                let cell = self.b.ins().load(types::I16, flags, address, 0);
                let bits = self.b.ins().uextend(types::I32, cell);
                self.call_half_to_f32(bits)
            }
            ScalarType::Bf16 => {
                let cell = self.b.ins().load(types::I16, flags, address, 0);
                let bits = self.b.ins().uextend(types::I32, cell);
                let bits = self.b.ins().ishl_imm_u(bits, 16);
                self.b.ins().bitcast(types::F32, flags, bits)
            }
            ScalarType::Bool => {
                let cell = self.b.ins().load(types::I8, flags, address, 0);
                let zero = self.b.ins().iconst(types::I8, 0);
                self.b.ins().icmp(IntCC::NotEqual, cell, zero)
            }
            ScalarType::I8 => {
                let cell = self.b.ins().load(types::I8, flags, address, 0);
                self.b.ins().sextend(types::I64, cell)
            }
            ScalarType::I16 => {
                let cell = self.b.ins().load(types::I16, flags, address, 0);
                self.b.ins().sextend(types::I64, cell)
            }
            ScalarType::I32 => {
                let cell = self.b.ins().load(types::I32, flags, address, 0);
                self.b.ins().sextend(types::I64, cell)
            }
            ScalarType::U8 | ScalarType::B8 => {
                let cell = self.b.ins().load(types::I8, flags, address, 0);
                self.b.ins().uextend(types::I64, cell)
            }
            ScalarType::U16 | ScalarType::B16 => {
                let cell = self.b.ins().load(types::I16, flags, address, 0);
                self.b.ins().uextend(types::I64, cell)
            }
            ScalarType::U32 | ScalarType::B32 => {
                let cell = self.b.ins().load(types::I32, flags, address, 0);
                self.b.ins().uextend(types::I64, cell)
            }
            ScalarType::I64 | ScalarType::U64 | ScalarType::B64 => {
                self.b.ins().load(types::I64, flags, address, 0)
            }
        };
        Val::scalar(widened_load_type(scalar), value)
    }

    /// `Store { target, value, width, policy }`.
    pub fn store_place(
        &mut self,
        target: &Place,
        value: &Expr,
        width: AccessWidth,
        policy: StorePolicy,
    ) -> Result<(), PrintError> {
        let value = self.expr(value)?;
        let (address, cell) = self.cell_address(target, width, true)?;
        match cell {
            Cell::Aggregate(ty) => {
                if !value.is_aggregate() || width != AccessWidth::W1 {
                    return Err(internal("a store that is not one whole record or decimal"));
                }
                if ty == Type::Decimal128 {
                    // A sticky `bad` flag turns into a fault at the store.
                    let flag = self.b.ins().load(
                        types::I32,
                        MemFlagsData::new(),
                        value.one(),
                        DECIMAL_BAD_OFFSET,
                    );
                    let zero = self.b.ins().iconst(types::I32, 0);
                    let bad = self.b.ins().icmp(IntCC::NotEqual, flag, zero);
                    self.fatal_if(bad, self.fatal_arith);
                }
                self.copy_bytes(address, value.one(), ty.size_bytes());
                Ok(())
            }
            Cell::Scalar(scalar) => {
                if width == AccessWidth::W4
                    && scalar == ScalarType::F32
                    && policy == StorePolicy::Plain
                    && is_packed_vector(&value.ty)
                {
                    // One four-wide access: the bounds check above covers all
                    // four cells, and an unaligned vector store is allowed.
                    self.b
                        .ins()
                        .store(MemFlagsData::new(), value.one(), address, 0);
                    return Ok(());
                }
                for lane in 0..width.lanes() {
                    let part = if width == AccessWidth::W1 {
                        value.clone()
                    } else {
                        self.vector_lane(
                            &value,
                            u8::try_from(lane).expect("a lane index below four"),
                        )?
                    };
                    let offset = i32::try_from(lane * scalar.size_bytes())
                        // target: a Cranelift memory offset is a 32-bit signed immediate
                        .map_err(|_| impossible("an access offset beyond 2^31"))?;
                    let at = self.b.ins().iadd_imm_s(address, i64::from(offset));
                    self.store_cell(scalar, at, &part, policy)?;
                }
                Ok(())
            }
        }
    }

    /// Store `value` into one cell of type `cell` under `policy`.
    fn store_cell(
        &mut self,
        cell: ScalarType,
        address: Value,
        value: &Val,
        policy: StorePolicy,
    ) -> Result<(), PrintError> {
        let Some(source) = value.scalar_type() else {
            return Err(internal("a store of a value that is not a scalar"));
        };
        scalar_carrier(source)?;
        let flags = MemFlagsData::new();
        let raw = if is_integer(cell) {
            let fitted = self.fit_from(value.one(), source, cell, policy);
            narrow(self, fitted, cell)
        } else if is_bits(cell) {
            narrow(self, value.one(), cell)
        } else if cell == ScalarType::Bool {
            value.one()
        } else {
            cell_float(self, value, cell, policy)?
        };
        self.b.ins().store(flags, raw, address, 0);
        Ok(())
    }

    /// Copy `size` bytes; every piece is read before any is written, so a
    /// source and destination that overlap copy correctly.
    pub fn copy_bytes(&mut self, destination: Value, source: Value, size: u32) {
        let flags = MemFlagsData::new();
        let mut pieces = Vec::new();
        let mut offset = 0u32;
        while offset < size {
            let left = size - offset;
            let ty = match left {
                8.. => types::I64,
                4..=7 => types::I32,
                2..=3 => types::I16,
                _ => types::I8,
            };
            let at = i32::try_from(offset).unwrap_or(i32::MAX);
            let value = self.b.ins().load(ty, flags, source, at);
            pieces.push((at, value));
            offset += ty.bytes();
        }
        for (at, value) in pieces {
            self.b.ins().store(flags, value, destination, at);
        }
    }

    /// A fresh stack slot for a value of aggregate type `ty`, as a pointer.
    pub fn new_slot(&mut self, ty: &Type) -> Value {
        let align = ty.align_bytes().max(1);
        let shift = u8::try_from(align.trailing_zeros()).unwrap_or(0);
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            ty.size_bytes().max(1),
            shift,
        ));
        self.b.ins().stack_addr(self.pointer, slot, 0)
    }

    /// A value the program owns: an aggregate is copied into its own slot,
    /// anything else is already a plain carrier.
    pub fn own(&mut self, value: Val) -> Val {
        if !value.is_aggregate() {
            return value;
        }
        let slot = self.new_slot(&value.ty);
        self.copy_bytes(slot, value.one(), value.ty.size_bytes());
        Val {
            ty: value.ty,
            parts: vec![slot],
        }
    }
}

/// Drop an `i64` carrier to the cell's width.
fn narrow(lane: &mut Lane<'_, '_>, value: Value, cell: ScalarType) -> Value {
    match cell.size_bytes() {
        1 => lane.b.ins().ireduce(types::I8, value),
        2 => lane.b.ins().ireduce(types::I16, value),
        4 => lane.b.ins().ireduce(types::I32, value),
        _ => value,
    }
}

/// The value type a cell loads as: `f16` and `bf16` widen to `f32`.
fn widened_load_type(scalar: ScalarType) -> ScalarType {
    if matches!(scalar, ScalarType::F16 | ScalarType::Bf16) {
        ScalarType::F32
    } else {
        scalar
    }
}
