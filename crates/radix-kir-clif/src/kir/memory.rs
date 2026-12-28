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
use radix_kir::Size;
use radix_kir::ir::{Expr, Place, StorePolicy};
use radix_kir::printer::PrintError;
use radix_kir::types::{AccessWidth, ScalarType, Type, VectorWidth};

/// The byte offset of the sticky `bad` flag word of a stored `Decimal128`
/// (two 64-bit value words, a 32-bit scale, then the flag).
const DECIMAL_BAD_OFFSET: i32 = 20;

impl Lane<'_, '_> {
    pub(super) fn row_of(&self, place: &Place) -> Result<Row, PrintError> {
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

    /// Bounds-checked `(row, index)` for `width` consecutive cells from `place`'s index.
    fn checked_index(
        &mut self,
        place: &Place,
        width: AccessWidth,
        write: bool,
    ) -> Result<(Row, Value), PrintError> {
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
            // The last-cell addition can wrap even when the first index is in
            // range. Reject that case before forming an address.
            let wrapped = self.b.ins().icmp(IntCC::UnsignedLessThan, last, index);
            bad = self.b.ins().bor(bad, past);
            bad = self.b.ins().bor(bad, wrapped);
        }
        if write {
            let zero = self.b.ins().iconst(self.pointer, 0);
            let none = self.b.ins().icmp(IntCC::Equal, row.scratch, zero);
            bad = self.b.ins().bor(bad, none);
        }
        self.fatal_if(bad, self.fatal_bounds);
        Ok((row, index))
    }

    /// Base pointer for reading a single cell at `index`: `row.scratch` if this lane owns it
    /// (sequential, exact cell store, or inside this lane's proven row stripe), else `row.read`.
    fn read_base_for_cell(
        &mut self,
        place: &Place,
        row: &Row,
        index: Value,
    ) -> Result<Value, PrintError> {
        if self.sequential || self.owns_cell(place) {
            let zero = self.b.ins().iconst(self.pointer, 0);
            let none = self.b.ins().icmp(IntCC::Equal, row.scratch, zero);
            Ok(self.b.ins().select(none, row.read, row.scratch))
        } else if let Some((stride, offset)) = self.row_stripe_of(place)
            && let Some(lane) = self.linear_lane()
        {
            let stride_val = self.b.ins().iconst(types::I64, stride);
            let mut row_start = self.b.ins().imul(lane, stride_val);
            if offset != 0 {
                let offset_val = self.b.ins().iconst(types::I64, offset);
                row_start = self.b.ins().iadd(row_start, offset_val);
            }
            let rel = self.b.ins().isub(index, row_start);
            let in_stripe = self.b.ins().icmp(IntCC::UnsignedLessThan, rel, stride_val);
            let zero = self.b.ins().iconst(self.pointer, 0);
            let none = self.b.ins().icmp(IntCC::Equal, row.scratch, zero);
            let scratch_or_read = self.b.ins().select(none, row.read, row.scratch);
            Ok(self.b.ins().select(in_stripe, scratch_or_read, row.read))
        } else if let Some(stripe) = self.runtime_row_stripe_of(place).cloned()
            && let Some(lane) = self.linear_lane()
        {
            let (stride_val, no_wrap) = if stripe.requires_no_wrap {
                let (val, ok) = self.checked_runtime_stripe(&stripe.stride)?;
                (val, Some(ok))
            } else {
                (self.size(&stripe.stride)?, None)
            };
            let row_start = self.b.ins().imul(lane, stride_val);
            let rel = self.b.ins().isub(index, row_start);
            let mut in_stripe = self.b.ins().icmp(IntCC::UnsignedLessThan, rel, stride_val);
            if let Some(no_wrap) = no_wrap {
                in_stripe = self.b.ins().band(in_stripe, no_wrap);
            }
            let zero = self.b.ins().iconst(self.pointer, 0);
            let none = self.b.ins().icmp(IntCC::Equal, row.scratch, zero);
            let scratch_or_read = self.b.ins().select(none, row.read, row.scratch);
            Ok(self.b.ins().select(in_stripe, scratch_or_read, row.read))
        } else {
            Ok(row.read)
        }
    }

    /// Evaluate `size` with unsigned 64-bit overflow detection, returning `(value, ok)`
    /// where `ok` is an `i8` boolean (`1` iff no multiplication overflowed `u64`).
    fn checked_stripe_size(&mut self, size: &Size) -> Result<(Value, Value), PrintError> {
        match size {
            Size::Literal(value) => {
                let val = self.b.ins().iconst(types::I64, value.cast_signed());
                let ok = self.b.ins().iconst(types::I8, 1);
                Ok((val, ok))
            }
            Size::Extent { buffer, axis } => {
                let val = *self.extents.get(&(buffer.clone(), *axis)).ok_or_else(|| {
                    internal(format!(
                        "a size that reads extent {buffer}.{axis}, which the kernel does not declare"
                    ))
                })?;
                let ok = self.b.ins().iconst(types::I8, 1);
                Ok((val, ok))
            }
            Size::Mul(a, b) => {
                let (av, a_ok) = self.checked_stripe_size(a)?;
                let (bv, b_ok) = self.checked_stripe_size(b)?;
                let lo = self.b.ins().imul(av, bv);
                let hi = self.b.ins().umulhi(av, bv);
                let zero = self.b.ins().iconst(types::I64, 0);
                let mul_ok = self.b.ins().icmp(IntCC::Equal, hi, zero);
                let both_ok = self.b.ins().band(a_ok, b_ok);
                Ok((lo, self.b.ins().band(both_ok, mul_ok)))
            }
            _ => {
                let val = self.size(size)?;
                let ok = self.b.ins().iconst(types::I8, 0);
                Ok((val, ok))
            }
        }
    }

    /// Evaluate a runtime stripe stride and return an `i8` proof flag that `total_lanes * stride`
    /// fits in `u64` without wrapping (so 64-bit `WrapMul`/`WrapAdd` index arithmetic cannot alias
    /// across lanes).
    fn checked_runtime_stripe(&mut self, stride: &Size) -> Result<(Value, Value), PrintError> {
        let (stride_val, stride_ok) = self.checked_stripe_size(stride)?;
        let zero = self.b.ins().iconst(types::I64, 0);
        let grid_x = self.grid_shape[0];
        let wg_x = self.workgroup_shape[0];
        let grid_lanes = self.b.ins().imul(grid_x, wg_x);
        let grid_hi = self.b.ins().umulhi(grid_x, wg_x);
        let grid_ok = self.b.ins().icmp(IntCC::Equal, grid_hi, zero);
        let (total_lanes, lanes_ok) = match &self.stage.span {
            radix_kir::StageSpan::SplitLanes { range, .. } => {
                if let Some(first) = self
                    .ranges
                    .get(range)
                    .and_then(|r| r.parts.first().copied())
                {
                    let (end, carry) = self.b.ins().uadd_overflow(first, grid_lanes);
                    let zero_i8 = self.b.ins().iconst(types::I8, 0);
                    let no_carry = self.b.ins().icmp(IntCC::Equal, carry, zero_i8);
                    (end, self.b.ins().band(grid_ok, no_carry))
                } else {
                    (grid_lanes, self.b.ins().iconst(types::I8, 0))
                }
            }
            _ => (grid_lanes, grid_ok),
        };
        let total_hi = self.b.ins().umulhi(total_lanes, stride_val);
        let total_ok = self.b.ins().icmp(IntCC::Equal, total_hi, zero);
        let ok = self.b.ins().band(stride_ok, lanes_ok);
        Ok((stride_val, self.b.ins().band(ok, total_ok)))
    }

    /// The checked address of `width` consecutive cells from `place`'s index.
    pub(super) fn cell_address(
        &mut self,
        place: &Place,
        width: AccessWidth,
        write: bool,
    ) -> Result<(Value, Cell), PrintError> {
        let (row, index) = self.checked_index(place, width, write)?;
        let base = if write {
            row.scratch
        } else if width == AccessWidth::W1 || self.sequential || self.owns_cell(place) {
            // One sequential lane, or a lane loading a cell it stores to itself: a read after a
            // write of that cell must see the write. The scratch is one private copy per
            // binding, shared by every lane of the chunk, so only a cell this lane provably
            // stores to may read it; every other cell reads the launch snapshot.
            self.read_base_for_cell(place, &row, index)?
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
        if width != AccessWidth::W1
            && !self.sequential
            && !self.owns_cell(from)
            && (self.row_stripe_of(from).is_some() || self.runtime_row_stripe_of(from).is_some())
        {
            let (row, index) = self.checked_index(from, width, false)?;
            let Cell::Scalar(scalar) = row.cell else {
                return Err(not_yet("wide access to a record or decimal element"));
            };
            let lane_ty = widened_load_type(scalar);
            let ty = Type::Vector {
                elem: lane_ty,
                width: if width == AccessWidth::W2 {
                    VectorWidth::W2
                } else {
                    VectorWidth::W4
                },
            };
            let mut parts = Vec::new();
            for lane in 0..width.lanes() {
                let cell_index = self.b.ins().iadd_imm_s(index, i64::from(lane));
                let base = self.read_base_for_cell(from, &row, cell_index)?;
                let offset = self
                    .b
                    .ins()
                    .imul_imm_s(cell_index, i64::from(row.cell.size()));
                let at = self.b.ins().iadd(base, offset);
                parts.push(self.load_scalar(scalar, at).one());
            }
            return Ok(self.from_lanes(ty, parts));
        }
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
                if cfg!(target_endian = "little")
                    && scalar == ScalarType::F32
                    && width == AccessWidth::W2
                {
                    // Read exactly two cells, including at an unaligned address.
                    let word = self
                        .b
                        .ins()
                        .load(types::I64, MemFlagsData::new(), address, 0);
                    let lo = self.b.ins().ireduce(types::I32, word);
                    let hi = self.b.ins().ushr_imm_u(word, 32);
                    let hi = self.b.ins().ireduce(types::I32, hi);
                    let lo = self.b.ins().bitcast(types::F32, MemFlagsData::new(), lo);
                    let hi = self.b.ins().bitcast(types::F32, MemFlagsData::new(), hi);
                    return Ok(self.from_lanes(ty, vec![lo, hi]));
                }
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
        let word = super::words::Word::of_type(widened_load_type(scalar));
        let value = self.mark(value, word);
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
                if cfg!(target_endian = "little")
                    && width == AccessWidth::W2
                    && scalar == ScalarType::F32
                    && policy == StorePolicy::Plain
                    && value.ty
                        == (Type::Vector {
                            elem: ScalarType::F32,
                            width: VectorWidth::W2,
                        })
                {
                    let lo = self.vector_lane(&value, 0)?.one();
                    let hi = self.vector_lane(&value, 1)?.one();
                    let lo = self.b.ins().bitcast(types::I32, MemFlagsData::new(), lo);
                    let hi = self.b.ins().bitcast(types::I32, MemFlagsData::new(), hi);
                    let lo = self.b.ins().uextend(types::I64, lo);
                    let hi = self.b.ins().uextend(types::I64, hi);
                    let hi = self.b.ins().ishl_imm_u(hi, 32);
                    let word = self.b.ins().bor(lo, hi);
                    self.b.ins().store(MemFlagsData::new(), word, address, 0);
                    return Ok(());
                }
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
            let unsigned = crate::kir::values::is_u64(source)
                || self.word(value.one()) == super::words::Word::Unsigned;
            let fitted = self.fit_word(value.one(), unsigned, cell, policy);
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
