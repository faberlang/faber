//! Core CPU tensor lowering over `faber-rt-v1` (`__faber_rt_v1_tensor_*`).
//!
//! `HandleKind::Tensor` stores the `i64` generational tensor handle bitcast as `Ty::Ptr`.
//! `HandleKind::TensorEdgePolicy` stores the built-in edge policy code bitcast as `Ty::Ptr`.
//! All tensor handles returned by `rt_v1_tensor` are already pinned on the active run arena.

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::conversion_errors::ConversionFailureSource;
use crate::layout::{HandleKind, ImportTable, ValueRepr, peel_aliases, repr_abi_value_kind};
use crate::{Block, BlockCursor, FnLowerer, LowerError, ScalarInfo, refuse};
use radix_abi::{
    SYMBOL_SPARSE_NONZERO_COUNT, SYMBOL_TENSOR_ARITHMETIC, SYMBOL_TENSOR_COPY_INTO,
    SYMBOL_TENSOR_CREATE, SYMBOL_TENSOR_DUPLICATE, SYMBOL_TENSOR_EMPTY, SYMBOL_TENSOR_EXPAND,
    SYMBOL_TENSOR_EXTENT, SYMBOL_TENSOR_EXTREMUM, SYMBOL_TENSOR_FILL, SYMBOL_TENSOR_FILL_ROW,
    SYMBOL_TENSOR_FLAT_FAILURE, SYMBOL_TENSOR_FLATTEN, SYMBOL_TENSOR_FMA, SYMBOL_TENSOR_FORMAT,
    SYMBOL_TENSOR_FROM_BYTES, SYMBOL_TENSOR_FROM_FLAT_CELLS, SYMBOL_TENSOR_GET,
    SYMBOL_TENSOR_GET_OPT, SYMBOL_TENSOR_INDEX, SYMBOL_TENSOR_LDEXP_SCALAR,
    SYMBOL_TENSOR_LDEXP_TENSOR, SYMBOL_TENSOR_LENGTH, SYMBOL_TENSOR_LIFT,
    SYMBOL_TENSOR_LIMES_BUILTIN, SYMBOL_TENSOR_MAP, SYMBOL_TENSOR_MAP2, SYMBOL_TENSOR_MATERIALIZE,
    SYMBOL_TENSOR_MATMUL, SYMBOL_TENSOR_MEAN, SYMBOL_TENSOR_METHOD, SYMBOL_TENSOR_NARROW_CHECKED,
    SYMBOL_TENSOR_NARROW_FAILURE, SYMBOL_TENSOR_RANK, SYMBOL_TENSOR_RESHAPE,
    SYMBOL_TENSOR_ROUTED_CONTRACTION, SYMBOL_TENSOR_ROWS, SYMBOL_TENSOR_SCALED_CONTRACTION,
    SYMBOL_TENSOR_SELECT, SYMBOL_TENSOR_SET, SYMBOL_TENSOR_SET_INDEX_UNCHECKED,
    SYMBOL_TENSOR_SHAPE, SYMBOL_TENSOR_SHAPE_CHECK, SYMBOL_TENSOR_SHAPE_SIZE,
    SYMBOL_TENSOR_SHAPED_COMPARE, SYMBOL_TENSOR_SHIFT, SYMBOL_TENSOR_SLICE, SYMBOL_TENSOR_SLICE_ND,
    SYMBOL_TENSOR_SLICE_VIEW_COPY_INTO, SYMBOL_TENSOR_SUM, SYMBOL_TENSOR_TO_BYTES,
    SYMBOL_TENSOR_TOPK, SYMBOL_TENSOR_TRANSPOSE, SYMBOL_TENSOR_UNBACKED_SEED,
    SYMBOL_TENSOR_WHOLE_EQ, SYMBOL_VALOR_TENSOR, TRAP_KIND_CONVERSION, TRAP_KIND_PROGRAM_LOGIC,
    VALUE_KIND_F32, VALUE_KIND_F64, VALUE_KIND_I64, VALUE_KIND_VALOR,
};
use radix_lir::{
    BitOp, BlockHint, CmpOp, Constant, ConvertOp, ImportId, Inst, IntBinOp, MemFlags, Op, Term,
    TrapKind, Ty, ValId,
};
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBinOp, MirBuiltinEdgePolicy,
    MirConversion, MirConversionFlavor, MirEdgePolicy, MirOperand, MirPlace, MirShapeCheck,
    MirShapeExpr, MirType, list_tensor_conversion::literal_tensor_dims,
};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{BitsWidth, FloatFormat, NumericWidth, Primitive, Type, TypeId, TypeTable};

// Exact runtime tag codes from `runtime/clif/src/values.rs`.
pub(crate) const TAG_INT: i32 = 0;
pub(crate) const TAG_FLOAT: i32 = 1;
pub(crate) const TAG_BOOL: i32 = 2;
pub(crate) const TAG_TEXT: i32 = 3;
pub(crate) const TAG_OPT: i32 = 10;
pub(crate) const TAG_DEC: i32 = 15;
pub(crate) const TAG_FLOAT32: i32 = 18;
pub(crate) const TAG_TENSOR: i32 = 19;
pub(crate) const TAG_U64: i32 = 24;
pub(crate) const TAG_COMPLEX: i32 = 29;

// Exact device/tensor kind codes from `crates/radix-mir-clif/src/abi.rs` (`mod device`).
pub(crate) const DENSE_KIND_F32: i64 = 0;
pub(crate) const DENSE_KIND_F64: i64 = 1;
pub(crate) const DENSE_KIND_I32: i64 = 2;
pub(crate) const DENSE_KIND_I64: i64 = 3;
pub(crate) const DENSE_KIND_U8: i64 = 4;
pub(crate) const DENSE_KIND_U32: i64 = 5;
pub(crate) const DENSE_KIND_U64: i64 = 6;
pub(crate) const DENSE_KIND_BOOL: i64 = 7;
pub(crate) const TENSOR_KIND_BF16: i64 = 8;
pub(crate) const TENSOR_KIND_TEXT: i64 = 9;
pub(crate) const TENSOR_KIND_I8: i64 = 10;
pub(crate) const TENSOR_KIND_I16: i64 = 11;
pub(crate) const TENSOR_KIND_U16: i64 = 12;
pub(crate) const TENSOR_KIND_OPT: i64 = 13;
pub(crate) const TENSOR_KIND_F16: i64 = 15;
pub(crate) const TENSOR_KIND_CF32: i64 = 16;
pub(crate) const TENSOR_KIND_CF64: i64 = 17;
pub(crate) const TENSOR_KIND_WIDE_I128: i64 = -1;
const PACKED_KIND_BASE: i64 = 18;
const PACKED_FLOAT_KIND_BASE: i64 = 256;

macro_rules! tensor_imports {
    ($( $fn_name:ident => ($sym:ident, [$($p:expr),* $(,)?], [$($r:expr),* $(,)?]); )* ) => {
        impl ImportTable {
            $(
                pub(crate) fn $fn_name(&mut self) -> ImportId {
                    self.intern($sym, vec![$($p),*], vec![$($r),*])
                }
            )*
        }
    };
}

tensor_imports! {
    tensor_empty => (SYMBOL_TENSOR_EMPTY, [], [Ty::I64]);
    tensor_create => (SYMBOL_TENSOR_CREATE, [Ty::I32, Ty::I64, Ty::Ptr, Ty::I64], [Ty::I64]);
    tensor_fill => (SYMBOL_TENSOR_FILL, [Ty::I64, Ty::I32, Ty::I64, Ty::I32], [Ty::I64]);
    tensor_from_flat_cells => (SYMBOL_TENSOR_FROM_FLAT_CELLS, [Ty::Ptr, Ty::Ptr, Ty::I64, Ty::I32, Ty::I64, Ty::I32], [Ty::I64]);
    tensor_from_bytes => (SYMBOL_TENSOR_FROM_BYTES, [Ty::Ptr, Ty::Ptr, Ty::I64, Ty::I32], [Ty::I64]);
    tensor_to_bytes => (SYMBOL_TENSOR_TO_BYTES, [Ty::I64, Ty::I32, Ty::I32], [Ty::Ptr]);
    tensor_unbacked_seed => (SYMBOL_TENSOR_UNBACKED_SEED, [Ty::I64], [Ty::I64]);
    tensor_duplicate => (SYMBOL_TENSOR_DUPLICATE, [Ty::I64], [Ty::I64]);
    tensor_materialize => (SYMBOL_TENSOR_MATERIALIZE, [Ty::I64], [Ty::I64]);
    tensor_flatten => (SYMBOL_TENSOR_FLATTEN, [Ty::I64, Ty::I32], [Ty::Ptr]);
    tensor_expand => (SYMBOL_TENSOR_EXPAND, [Ty::I64, Ty::Ptr], [Ty::I64]);
    tensor_length => (SYMBOL_TENSOR_LENGTH, [Ty::I64], [Ty::I64]);
    tensor_rank => (SYMBOL_TENSOR_RANK, [Ty::I64], [Ty::I64]);
    tensor_extent => (SYMBOL_TENSOR_EXTENT, [Ty::I64, Ty::I32], [Ty::I64]);
    tensor_shape => (SYMBOL_TENSOR_SHAPE, [Ty::I64], [Ty::Ptr]);
    tensor_shape_check => (SYMBOL_TENSOR_SHAPE_CHECK, [Ty::Ptr, Ty::I64, Ty::Ptr], [Ty::I64]);
    tensor_shape_size => (SYMBOL_TENSOR_SHAPE_SIZE, [Ty::Ptr, Ty::I64, Ty::Ptr], [Ty::I64]);
    tensor_reshape => (SYMBOL_TENSOR_RESHAPE, [Ty::I64, Ty::Ptr], [Ty::I64]);
    tensor_transpose => (SYMBOL_TENSOR_TRANSPOSE, [Ty::I64], [Ty::I64]);
    tensor_get => (SYMBOL_TENSOR_GET, [Ty::I64, Ty::Ptr], [Ty::I64]);
    tensor_get_opt => (SYMBOL_TENSOR_GET_OPT, [Ty::I64, Ty::Ptr], [Ty::I64]);
    tensor_index => (SYMBOL_TENSOR_INDEX, [Ty::I64, Ty::I64], [Ty::I64]);
    tensor_set => (SYMBOL_TENSOR_SET, [Ty::I64, Ty::Ptr, Ty::I32, Ty::I64], []);
    tensor_set_index_unchecked => (SYMBOL_TENSOR_SET_INDEX_UNCHECKED, [Ty::I64, Ty::I64, Ty::I64], []);
    tensor_slice => (SYMBOL_TENSOR_SLICE, [Ty::I64, Ty::I64, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_slice_nd => (SYMBOL_TENSOR_SLICE_ND, [Ty::I64, Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr, Ty::Ptr], [Ty::I64]);
    tensor_rows => (SYMBOL_TENSOR_ROWS, [Ty::I64, Ty::I64, Ty::I64, Ty::F64, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_fill_row => (SYMBOL_TENSOR_FILL_ROW, [Ty::I64, Ty::I64, Ty::I32], [Ty::I64]);
    tensor_copy_into => (SYMBOL_TENSOR_COPY_INTO, [Ty::I64, Ty::I64], []);
    tensor_slice_view_copy_into => (SYMBOL_TENSOR_SLICE_VIEW_COPY_INTO, [Ty::I64, Ty::I64, Ty::I64, Ty::I64], []);
    tensor_arithmetic => (SYMBOL_TENSOR_ARITHMETIC, [Ty::I64, Ty::I32, Ty::I64, Ty::I32, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_lift => (SYMBOL_TENSOR_LIFT, [Ty::I64, Ty::I32, Ty::I64, Ty::I32, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_shaped_compare => (SYMBOL_TENSOR_SHAPED_COMPARE, [Ty::I64, Ty::I32, Ty::I64, Ty::I32, Ty::I64], [Ty::I8]);
    tensor_fma => (SYMBOL_TENSOR_FMA, [Ty::I64, Ty::I64, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_select => (SYMBOL_TENSOR_SELECT, [Ty::I32, Ty::I64, Ty::I32, Ty::I64, Ty::I32, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_shift => (SYMBOL_TENSOR_SHIFT, [Ty::I64, Ty::Ptr], [Ty::I64]);
    tensor_ldexp_scalar => (SYMBOL_TENSOR_LDEXP_SCALAR, [Ty::I64, Ty::I64, Ty::I32, Ty::I64], [Ty::I64]);
    tensor_ldexp_tensor => (SYMBOL_TENSOR_LDEXP_TENSOR, [Ty::I64, Ty::I64, Ty::I32, Ty::I64], [Ty::I64]);
    tensor_map => (SYMBOL_TENSOR_MAP, [Ty::I64, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_map2 => (SYMBOL_TENSOR_MAP2, [Ty::I64, Ty::I64, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_method => (SYMBOL_TENSOR_METHOD, [Ty::I64, Ty::I32, Ty::I64, Ty::I32, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_matmul => (SYMBOL_TENSOR_MATMUL, [Ty::I64, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_sum => (SYMBOL_TENSOR_SUM, [Ty::I64, Ty::I64], [Ty::I64]);
    tensor_mean => (SYMBOL_TENSOR_MEAN, [Ty::I64], [Ty::F64]);
    tensor_extremum => (SYMBOL_TENSOR_EXTREMUM, [Ty::I64, Ty::I32, Ty::Ptr], [Ty::Ptr]);
    tensor_topk => (SYMBOL_TENSOR_TOPK, [Ty::I64, Ty::I64, Ty::I64, Ty::I8], [Ty::Ptr]);
    tensor_limes_builtin => (SYMBOL_TENSOR_LIMES_BUILTIN, [Ty::I64, Ty::I64], [Ty::I64]);
    tensor_narrow_checked => (SYMBOL_TENSOR_NARROW_CHECKED, [Ty::I64, Ty::I64], [Ty::I64]);
    tensor_narrow_failure => (SYMBOL_TENSOR_NARROW_FAILURE, [], [Ty::Ptr]);
    tensor_flat_failure => (SYMBOL_TENSOR_FLAT_FAILURE, [], [Ty::Ptr]);
    tensor_scaled_contraction => (SYMBOL_TENSOR_SCALED_CONTRACTION, [Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64], [Ty::I64]);
    tensor_routed_contraction => (SYMBOL_TENSOR_ROUTED_CONTRACTION, [Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64], [Ty::I64]);
    sparse_nonzero_count => (SYMBOL_SPARSE_NONZERO_COUNT, [Ty::I64], [Ty::I64]);
    tensor_whole_eq => (SYMBOL_TENSOR_WHOLE_EQ, [Ty::I64, Ty::I64], [Ty::I8]);
    tensor_format => (SYMBOL_TENSOR_FORMAT, [Ty::I64], [Ty::Ptr]);
    valor_tensor => (SYMBOL_VALOR_TENSOR, [Ty::I64], [Ty::Ptr]);
}

/// Resolved indexed tensor element target for reads and writes.
#[derive(Debug, Clone)]
pub(crate) struct TensorPlace {
    pub(crate) handle: ValId,
    pub(crate) index: ValId,
    pub(crate) is_coord_list: bool,
    pub(crate) elem_repr: Box<ValueRepr>,
    pub(crate) elem_ty: TypeId,
}

pub(crate) fn resolve_type(table: &TypeTable, mut id: TypeId) -> &Type {
    for _ in 0..64 {
        match table.get(id) {
            Type::Alias(_, inner) => id = *inner,
            ty => return ty,
        }
    }
    table.get(id)
}

pub(crate) fn packed_kind_code(bits: u8, signed: bool) -> Option<i64> {
    matches!((signed, bits), (false, 1..=63) | (true, 2..=63))
        .then_some(PACKED_KIND_BASE + i64::from(bits) * 2 + i64::from(signed))
}

pub(crate) fn packed_float_kind_code(sign: u8, exp: u8, mant: u8) -> Option<i64> {
    if exp == 0 || exp > 15 || mant > 63 || sign > 1 {
        return None;
    }
    Some(
        PACKED_FLOAT_KIND_BASE
            + ((i64::from(sign) << 10) | (i64::from(exp) << 6) | i64::from(mant)),
    )
}

pub(crate) fn complex_sum_kind_code(format: FloatFormat) -> i64 {
    if format == FloatFormat::F32 {
        return TENSOR_KIND_CF32;
    }
    if format == FloatFormat::F64 {
        return TENSOR_KIND_CF64;
    }
    4096 + PACKED_FLOAT_KIND_BASE
        + (i64::from(format.is_signed()) << 10)
        + (i64::from(format.exp_bits()) << 6)
        + i64::from(format.mant_bits())
}

pub(crate) fn dense_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve_type(table, element) {
        Type::Primitive(Primitive::Bool) => Some(DENSE_KIND_BOOL),
        Type::Primitive(Primitive::Float) => Some(DENSE_KIND_F64),
        Type::Primitive(Primitive::Unsigned) => Some(DENSE_KIND_U64),
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(DENSE_KIND_I64),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some(DENSE_KIND_F32),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some(DENSE_KIND_F64),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32) => Some(DENSE_KIND_I32),
        Type::Primitive(Primitive::Decimal)
        | Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::I64 | NumericWidth::D64 | NumericWidth::DecimalBits(_),
        ) => Some(DENSE_KIND_I64),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8) | Type::Bits(BitsWidth::B8) => {
            Some(DENSE_KIND_U8)
        }
        Type::SizedNumeric(Primitive::Int, NumericWidth::U32) | Type::Bits(BitsWidth::B32) => {
            Some(DENSE_KIND_U32)
        }
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64) | Type::Bits(BitsWidth::B64) => {
            Some(DENSE_KIND_U64)
        }
        Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => match width {
            NumericWidth::I32 => Some(DENSE_KIND_I32),
            NumericWidth::I64 => Some(DENSE_KIND_I64),
            NumericWidth::U8 => Some(DENSE_KIND_U8),
            NumericWidth::U32 => Some(DENSE_KIND_U32),
            NumericWidth::U64 => Some(DENSE_KIND_U64),
            _ => None,
        },
        _ => None,
    }
}

pub(crate) fn tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve_type(table, element) {
        Type::Complex(_) => match table.complex_float_format(element)? {
            FloatFormat::F32 => Some(TENSOR_KIND_CF32),
            FloatFormat::F64 => Some(TENSOR_KIND_CF64),
            _ => None,
        },
        Type::Primitive(Primitive::String) => Some(TENSOR_KIND_TEXT),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::I16)
        | Type::ModularWord(NumericWidth::I8 | NumericWidth::I16)
        | Type::SaturatingWord(NumericWidth::I8 | NumericWidth::I16) => Some(DENSE_KIND_I64),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
        | Type::ModularWord(NumericWidth::U16)
        | Type::SaturatingWord(NumericWidth::U16)
        | Type::Bits(BitsWidth::B16) => Some(TENSOR_KIND_U16),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => Some(TENSOR_KIND_F16),
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => Some(TENSOR_KIND_BF16),
        Type::PolicyFloat(radix_types::FloatPolicy::Trapping, NumericWidth::F32) => {
            Some(DENSE_KIND_F32)
        }
        _ => dense_kind_code(table, element),
    }
}

pub(crate) fn packed_tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve_type(table, element) {
        Type::SizedNumeric(Primitive::Int, width) => {
            let (bits, signed) = radix_mir_core::non_native_int_width(*width)?;
            packed_kind_code(bits, signed)
        }
        Type::Bits(BitsWidth::Width(bits)) if (1..=63).contains(bits) =>
        {
            #[allow(clippy::cast_possible_truncation)]
            packed_kind_code(*bits as u8, false)
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::FloatBits(format)) => {
            packed_float_kind_code(format.sign_bits(), format.exp_bits(), format.mant_bits())
        }
        _ => None,
    }
}

pub(crate) fn tensor_store_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve_type(table, element) {
        Type::Complex(_) => None,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8)
        | Type::ModularWord(NumericWidth::I8)
        | Type::SaturatingWord(NumericWidth::I8) => Some(TENSOR_KIND_I8),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16)
        | Type::ModularWord(NumericWidth::I16)
        | Type::SaturatingWord(NumericWidth::I16) => Some(TENSOR_KIND_I16),
        _ => tensor_kind_code(table, element).or_else(|| packed_tensor_kind_code(table, element)),
    }
}

pub(crate) fn optional_tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve_type(table, element) {
        Type::Option(inner)
            if dense_kind_code(table, *inner).is_some()
                && !matches!(
                    resolve_type(table, *inner),
                    Type::SizedNumeric(Primitive::Int, NumericWidth::DecimalBits(_))
                ) =>
        {
            Some(TENSOR_KIND_OPT)
        }
        _ => None,
    }
}

pub(crate) fn is_wide_tensor_element(table: &TypeTable, element: TypeId) -> bool {
    matches!(
        resolve_type(table, element),
        Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(128))
    )
}

pub(crate) fn is_unsigned_int_type(table: &TypeTable, ty: TypeId) -> bool {
    match resolve_type(table, ty) {
        Type::Primitive(Primitive::Unsigned) => true,
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => matches!(
            width,
            NumericWidth::U8
                | NumericWidth::U16
                | NumericWidth::U32
                | NumericWidth::U64
                | NumericWidth::UnsignedBits(_)
        ),
        _ => false,
    }
}

pub(crate) fn element_is_decimal(table: &TypeTable, element: TypeId) -> bool {
    matches!(
        resolve_type(table, element),
        Type::Primitive(Primitive::Decimal)
    ) || matches!(
        resolve_type(table, element),
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
    )
}

pub(crate) fn tensor_elem_tag(table: &TypeTable, elem: TypeId) -> i32 {
    match resolve_type(table, elem) {
        Type::Primitive(Primitive::Bool) => TAG_BOOL,
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::PolicyFloat(_, NumericWidth::F64) => TAG_FLOAT,
        Type::SizedNumeric(Primitive::Float, _) | Type::PolicyFloat(_, _) => TAG_FLOAT32,
        Type::Primitive(Primitive::String) | Type::BoundedString { .. } => TAG_TEXT,
        Type::Primitive(Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
        | Type::ModularWord(NumericWidth::U64)
        | Type::SaturatingWord(NumericWidth::U64)
        | Type::Bits(BitsWidth::B64) => TAG_U64,
        Type::Primitive(Primitive::Decimal)
        | Type::SizedNumeric(Primitive::Int, NumericWidth::D64 | NumericWidth::DecimalBits(_)) => {
            TAG_DEC
        }
        Type::Complex(_) => TAG_COMPLEX,
        Type::Option(_) => TAG_OPT,
        Type::Tensor(..) => TAG_TENSOR,
        _ => TAG_INT,
    }
}

pub(crate) fn tensor_element_type(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    match resolve_type(table, ty) {
        Type::Tensor(elem, _) | Type::Sparse(elem, _) => Some(*elem),
        _ => None,
    }
}

pub(crate) const fn tensor_edge_policy_code(policy: MirBuiltinEdgePolicy) -> i64 {
    match policy {
        MirBuiltinEdgePolicy::Clamp => 0,
        MirBuiltinEdgePolicy::Reflect => 1,
        MirBuiltinEdgePolicy::Wrap => 2,
    }
}

#[path = "tensor_shape.rs"]
mod tensor_shape;
pub(crate) use self::tensor_shape::{
    encode_shape_check, encode_shape_size, project_shape_check, project_shape_size,
};

/// Failure identity for a zero handle returned by a tensor construction/conversion helper.
#[derive(Debug, Clone, Copy)]
pub(crate) enum TensorZeroHandleFailure {
    FlatList,
    Bytes,
    Narrow,
}

fn tensor_dense_elem_width_bytes(table: &TypeTable, element: TypeId) -> Option<u32> {
    match resolve_type(table, element) {
        Type::Primitive(Primitive::Bool)
        | Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::U8)
        | Type::Bits(BitsWidth::B8) => Some(1),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16 | NumericWidth::U16)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F16 | NumericWidth::BF16)
        | Type::Bits(BitsWidth::B16) => Some(2),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        | Type::PolicyFloat(_, NumericWidth::F32)
        | Type::Bits(BitsWidth::B32) => Some(4),
        Type::Primitive(
            Primitive::Float
            | Primitive::Unsigned
            | Primitive::Int
            | Primitive::Signed
            | Primitive::Decimal,
        )
        | Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::I64
            | NumericWidth::U64
            | NumericWidth::D64
            | NumericWidth::DecimalBits(_),
        )
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::PolicyFloat(_, NumericWidth::F64)
        | Type::Bits(BitsWidth::B64) => Some(8),
        Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => match width {
            NumericWidth::I8 | NumericWidth::U8 => Some(1),
            NumericWidth::I16 | NumericWidth::U16 => Some(2),
            NumericWidth::I32 | NumericWidth::U32 => Some(4),
            NumericWidth::I64 | NumericWidth::U64 => Some(8),
            _ => None,
        },
        _ => None,
    }
}

impl FnLowerer<'_> {
    pub(crate) fn tensor_ptr_to_i64(&mut self, insts: &mut Vec<Inst>, ptr: ValId) -> ValId {
        self.emit_convert(insts, ConvertOp::Bitcast, ptr, Ty::I64)
    }

    pub(crate) fn i64_to_tensor_ptr(&mut self, insts: &mut Vec<Inst>, handle: ValId) -> ValId {
        self.emit_convert(insts, ConvertOp::Bitcast, handle, Ty::Ptr)
    }

    pub(crate) fn lower_tensor_handle_i64(
        &mut self,
        operand: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let expected = ValueRepr::Handle(HandleKind::Tensor);
        let val = self.lower_typed_operand(operand, cursor, completed, Some(&expected))?;
        let LoweredValue::Handle {
            ptr,
            kind: HandleKind::Tensor,
        } = val
        else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        Ok(self.tensor_ptr_to_i64(&mut cursor.insts, ptr))
    }

    pub(crate) fn emit_tensor_handle_value(
        &mut self,
        insts: &mut Vec<Inst>,
        handle_i64: ValId,
    ) -> LoweredValue {
        LoweredValue::Handle {
            ptr: self.i64_to_tensor_ptr(insts, handle_i64),
            kind: HandleKind::Tensor,
        }
    }

    pub(crate) fn emit_present_box(
        &mut self,
        insts: &mut Vec<Inst>,
        tag: ValId,
        bits: ValId,
    ) -> ValId {
        let ptr = self.emit_arena_alloc(insts, 16, 8);
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: ptr,
                offset: 0,
                val: tag,
                flags: MemFlags::natural(),
            },
        });
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: ptr,
                offset: 8,
                val: bits,
                flags: MemFlags::natural(),
            },
        });
        ptr
    }

    pub(crate) fn emit_i64_rt_array(&mut self, insts: &mut Vec<Inst>, dims: &[i64]) -> ValId {
        let mut arr = self.emit_array_new(insts, VALUE_KIND_I64);
        for &d in dims {
            let v = self.emit_const(insts, Constant::I64(d));
            arr = self.emit_array_push(insts, arr, v);
        }
        arr
    }

    pub(crate) fn emit_tensor_extents(
        &mut self,
        target: MirType,
        shape_op: Option<&MirOperand>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if let Some(dims) = literal_tensor_dims(target.semantic_id(), self.types) {
            return Ok(self.emit_i64_rt_array(&mut cursor.insts, &dims));
        }
        let Some(op) = shape_op else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let LoweredValue::RuntimeArray { handle, .. } =
            self.lower_typed_operand(op, cursor, completed, None)?
        else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        Ok(handle)
    }

    /// Encode one `LoweredValue` as `(tag: i32, bits: i64)` for tensor runtime calls.
    pub(crate) fn encode_tensor_cell_value(
        &mut self,
        insts: &mut Vec<Inst>,
        val: LoweredValue,
        elem_ty: Option<TypeId>,
    ) -> Result<(ValId, ValId), LowerError> {
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Tensor,
            } => {
                let tag = self.emit_const(insts, Constant::I32(TAG_TENSOR));
                let bits = self.tensor_ptr_to_i64(insts, ptr);
                Ok((tag, bits))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            } => {
                let tag = self.emit_const(insts, Constant::I32(TAG_TEXT));
                let bits = self.emit_convert(insts, ConvertOp::Bitcast, ptr, Ty::I64);
                Ok((tag, bits))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Decimal,
            } => {
                let tag = self.emit_const(insts, Constant::I32(TAG_DEC));
                let bits = self.emit_convert(insts, ConvertOp::Bitcast, ptr, Ty::I64);
                Ok((tag, bits))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Complex,
            } => {
                let tag = self.emit_const(insts, Constant::I32(TAG_COMPLEX));
                let bits = self.emit_convert(insts, ConvertOp::Bitcast, ptr, Ty::I64);
                Ok((tag, bits))
            }
            LoweredValue::Scalar(v, info) => {
                let tag_code = match info.policy {
                    crate::ScalarPolicy::Bool => TAG_BOOL,
                    crate::ScalarPolicy::Float => {
                        if info.ty == Ty::F32 {
                            TAG_FLOAT32
                        } else {
                            TAG_FLOAT
                        }
                    }
                    _ if elem_ty.is_some_and(|t| is_unsigned_int_type(self.types, t))
                        && info.bit_width >= 64 =>
                    {
                        TAG_U64
                    }
                    _ if info.is_unsigned() && info.bit_width >= 64 => TAG_U64,
                    _ => TAG_INT,
                };
                if info.ty == Ty::I128 {
                    return Err(refuse("runtime-call-tensor", &self.name));
                }
                let bits = match info.ty {
                    Ty::F32 => {
                        let f64_val = self.emit_convert(insts, ConvertOp::FloatPromote, v, Ty::F64);
                        self.emit_convert(insts, ConvertOp::Bitcast, f64_val, Ty::I64)
                    }
                    Ty::F64 => self.emit_convert(insts, ConvertOp::Bitcast, v, Ty::I64),
                    Ty::I64 => v,
                    Ty::I8 | Ty::I16 | Ty::I32 => {
                        let op = if info.is_signed_int() {
                            ConvertOp::SExt
                        } else {
                            ConvertOp::ZExt
                        };
                        self.emit_convert(insts, op, v, Ty::I64)
                    }
                    _ => return Err(refuse("runtime-call-tensor", &self.name)),
                };
                let tag = self.emit_const(insts, Constant::I32(tag_code));
                Ok((tag, bits))
            }
            _ => Err(refuse("runtime-call-tensor", &self.name)),
        }
    }

    pub(crate) fn decode_tensor_cell_value(
        &mut self,
        insts: &mut Vec<Inst>,
        bits: ValId,
        repr: &ValueRepr,
    ) -> Result<LoweredValue, LowerError> {
        match repr {
            ValueRepr::Scalar(info) => {
                let v = match info.ty {
                    Ty::F64 => self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::F64),
                    Ty::F32 => {
                        let f = self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::F64);
                        self.emit_convert(insts, ConvertOp::FloatDemote, f, Ty::F32)
                    }
                    Ty::I64 => bits,
                    Ty::I8 | Ty::I16 | Ty::I32 => {
                        self.emit_convert(insts, ConvertOp::Trunc, bits, info.ty)
                    }
                    _ => return Err(refuse("runtime-call-tensor", &self.name)),
                };
                Ok(LoweredValue::Scalar(v, *info))
            }
            ValueRepr::Handle(kind) => Ok(LoweredValue::Handle {
                ptr: self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::Ptr),
                kind: *kind,
            }),
            ValueRepr::RuntimeArray(info) => Ok(LoweredValue::RuntimeArray {
                handle: self.emit_convert(insts, ConvertOp::Bitcast, bits, Ty::Ptr),
                info: info.clone(),
            }),
            _ => Err(refuse("runtime-call-tensor", &self.name)),
        }
    }

    /// Lower `MirAggregateKind::Tensor`.
    pub(crate) fn lower_tensor_construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(refuse("aggregate-construct-tensor", &self.name));
        };
        let dst = self.resolve_place_typed(destination, cursor, completed)?;
        if items.is_empty() {
            let imp = self.imports.tensor_empty();
            let h = self.call_rt_import_val(&mut cursor.insts, imp, &[], Ty::I64);
            let val = self.emit_tensor_handle_value(&mut cursor.insts, h);
            return self.write_resolved_place(dst, val, cursor, completed);
        }
        let Some(elem_ty) = tensor_element_type(self.types, aggregate.ty.semantic_id()) else {
            return Err(refuse("aggregate-construct-tensor", &self.name));
        };
        let Some(kind) = tensor_kind_code(self.types, elem_ty) else {
            return Err(refuse("aggregate-construct-tensor", &self.name));
        };
        let Some(dims) = literal_tensor_dims(aggregate.ty.semantic_id(), self.types) else {
            return Err(refuse("aggregate-construct-tensor", &self.name));
        };
        let elem_repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(elem_ty),
            &self.name,
            self.channel_handles,
        )?;
        let is_f32 = matches!(elem_repr, ValueRepr::Scalar(s) if s.ty == Ty::F32);
        let elem_kind = if is_f32 {
            VALUE_KIND_F64
        } else {
            repr_abi_value_kind(&elem_repr)
        };
        let mut flat = self.emit_array_new(&mut cursor.insts, elem_kind);
        for item in items {
            let MirAggregateItem::Operand(op) = item else {
                return Err(refuse("aggregate-construct-tensor", &self.name));
            };
            let v = self.lower_typed_operand(op, cursor, completed, Some(&elem_repr))?;
            let encoded = if is_f32 {
                let LoweredValue::Scalar(fv, _) = v else {
                    return Err(refuse("aggregate-construct-tensor", &self.name));
                };
                let f64_v =
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, fv, Ty::F64);
                self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, f64_v, Ty::I64)
            } else {
                self.encode_array_elem_value(v, &elem_repr, cursor, completed)?
            };
            flat = self.emit_array_push(&mut cursor.insts, flat, encoded);
        }
        let shape = self.emit_i64_rt_array(&mut cursor.insts, &dims);
        let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let z_tag = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let z_bits = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let imp = self.imports.tensor_from_flat_cells();
        let h = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[flat, shape, kind_v, z_tag, z_bits, z_tag],
            Ty::I64,
        );
        self.trap_on_tensor_zero_handle(cursor, completed, h, false)?;
        let val = self.emit_tensor_handle_value(&mut cursor.insts, h);
        self.write_resolved_place(dst, val, cursor, completed)
    }

    /// Lower `MirValueKind::TensorExtent { tensor, axis }`.
    pub(crate) fn lower_tensor_extent(
        &mut self,
        tensor: &MirOperand,
        axis: u32,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let handle = self.lower_tensor_handle_i64(tensor, cursor, completed)?;
        let axis_v = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(axis).map_err(|_| refuse("tensor-extent", &self.name))?),
        );
        let imp = self.imports.tensor_extent();
        let extent = self.call_rt_import_val(&mut cursor.insts, imp, &[handle, axis_v], Ty::I64);
        Ok(LoweredValue::Scalar(extent, crate::collections::i64_info()))
    }

    /// Resolve `MirProjection::Index` on a `HandleKind::Tensor` slot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_tensor_index_place(
        &mut self,
        addr: ValId,
        static_offset: u32,
        tensor_ty: Option<TypeId>,
        idx_op: &MirOperand,
        is_last: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ResolvedPlace, LowerError> {
        let Some(elem_ty) = tensor_ty.and_then(|t| tensor_element_type(self.types, t)) else {
            return Err(refuse("place-projection-index-non-array", &self.name));
        };
        if !is_last {
            return Err(refuse("place-projection-index-non-array", &self.name));
        }
        let load_addr = if i32::try_from(static_offset).is_ok() {
            addr
        } else {
            self.emit_ptr_offset(&mut cursor.insts, addr, static_offset)
        };
        let load_off = i32::try_from(static_offset).unwrap_or(0);
        let ptr = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(ptr, Ty::Ptr)],
            op: Op::Load {
                addr: load_addr,
                offset: load_off,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        let handle = self.tensor_ptr_to_i64(&mut cursor.insts, ptr);
        let elem_repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(elem_ty),
            &self.name,
            self.channel_handles,
        )?;
        let idx_val = self.lower_typed_operand(idx_op, cursor, completed, None)?;
        let (index, is_coord_list) = match idx_val {
            LoweredValue::RuntimeArray {
                handle: list_ptr, ..
            } => (list_ptr, true),
            LoweredValue::Scalar(v, info) => {
                let i64_idx = self.widen_scalar(&mut cursor.insts, v, info, Ty::I64);
                (i64_idx, false)
            }
            _ => return Err(refuse("place-projection-index-non-array", &self.name)),
        };
        Ok(ResolvedPlace::TensorElement(TensorPlace {
            handle,
            index,
            is_coord_list,
            elem_repr: Box::new(elem_repr),
            elem_ty,
        }))
    }

    pub(crate) fn read_tensor_element(
        &mut self,
        place: TensorPlace,
        cursor: &mut BlockCursor,
    ) -> LoweredValue {
        let bits = if place.is_coord_list {
            let imp = self.imports.tensor_get();
            self.call_rt_import_val(
                &mut cursor.insts,
                imp,
                &[place.handle, place.index],
                Ty::I64,
            )
        } else {
            let imp = self.imports.tensor_index();
            self.call_rt_import_val(
                &mut cursor.insts,
                imp,
                &[place.handle, place.index],
                Ty::I64,
            )
        };
        self.decode_tensor_cell_value(&mut cursor.insts, bits, &place.elem_repr)
            .unwrap_or(LoweredValue::Void)
    }

    pub(crate) fn is_f32_elem_type(&self, elem_ty: TypeId) -> bool {
        matches!(
            resolve_type(self.types, elem_ty),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
                | Type::PolicyFloat(_, NumericWidth::F32)
        )
    }

    pub(crate) fn emit_f32_rt_array_to_tensor_flat(
        &mut self,
        src: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        self.emit_f32_rt_array_map(src, true, cursor, completed)
    }

    pub(crate) fn emit_tensor_flat_to_f32_rt_array(
        &mut self,
        src: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        self.emit_f32_rt_array_map(src, false, cursor, completed)
    }

    fn emit_f32_rt_array_map(
        &mut self,
        src: ValId,
        to_tensor_flat: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        let len = self.emit_array_length(&mut cursor.insts, src);
        let init_dst = self.emit_array_new(
            &mut cursor.insts,
            if to_tensor_flat {
                VALUE_KIND_F64
            } else {
                VALUE_KIND_F32
            },
        );
        let dst_slot = self.alloc_layout_slot(8, 8);
        let dst_addr = self.emit_stack_addr(&mut cursor.insts, dst_slot);
        self.store_i64(&mut cursor.insts, dst_addr, init_dst);
        let (head_bb, body_bb, exit_bb, idx_v) = (
            self.alloc_block(),
            self.alloc_block(),
            self.alloc_block(),
            self.alloc_val(),
        );
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        completed.push(Block {
            id: cursor.cur_bb_id,
            params: std::mem::take(&mut cursor.cur_bb_params),
            hint: BlockHint::Normal,
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Jump {
                target: head_bb,
                args: vec![zero],
            },
        });
        let mut h_insts = vec![];
        let more = self.emit_cmp(&mut h_insts, CmpOp::ULt, idx_v, len);
        completed.push(Block {
            id: head_bb,
            params: vec![(idx_v, Ty::I64)],
            hint: BlockHint::Normal,
            insts: h_insts,
            term: Term::Branch {
                cond: more,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: exit_bb,
                else_args: vec![],
            },
        });
        let mut b_insts = vec![];
        let raw = self.emit_array_get(&mut b_insts, src, idx_v);
        let mapped = if to_tensor_flat {
            let b32 = self.emit_convert(&mut b_insts, ConvertOp::Trunc, raw, Ty::I32);
            let f32_v = self.emit_convert(&mut b_insts, ConvertOp::Bitcast, b32, Ty::F32);
            let f64_v = self.emit_convert(&mut b_insts, ConvertOp::FloatPromote, f32_v, Ty::F64);
            self.emit_convert(&mut b_insts, ConvertOp::Bitcast, f64_v, Ty::I64)
        } else {
            let f64_v = self.emit_convert(&mut b_insts, ConvertOp::Bitcast, raw, Ty::F64);
            let f32_v = self.emit_convert(&mut b_insts, ConvertOp::FloatDemote, f64_v, Ty::F32);
            let b32 = self.emit_convert(&mut b_insts, ConvertOp::Bitcast, f32_v, Ty::I32);
            self.emit_convert(&mut b_insts, ConvertOp::ZExt, b32, Ty::I64)
        };
        let cur_dst = self.emit_load_at(&mut b_insts, dst_addr, 0, Ty::Ptr);
        let next_dst = self.emit_array_push(&mut b_insts, cur_dst, mapped);
        self.store_i64(&mut b_insts, dst_addr, next_dst);
        let one = self.emit_const(&mut b_insts, Constant::I64(1));
        let next_i = self.emit_tagged(
            &mut b_insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: idx_v,
                rhs: one,
            },
        );
        completed.push(Block {
            id: body_bb,
            params: vec![],
            hint: BlockHint::Normal,
            insts: b_insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![next_i],
            },
        });
        cursor.cur_bb_id = exit_bb;
        self.emit_load_at(&mut cursor.insts, dst_addr, 0, Ty::Ptr)
    }

    pub(crate) fn write_tensor_element(
        &mut self,
        place: TensorPlace,
        val: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (tag, bits) =
            self.encode_tensor_cell_value(&mut cursor.insts, val, Some(place.elem_ty))?;
        if place.is_coord_list {
            let imp = self.imports.tensor_set();
            self.call_rt_import_void(
                &mut cursor.insts,
                imp,
                &[place.handle, place.index, tag, bits],
            );
            return Ok(());
        }
        let len_imp = self.imports.tensor_length();
        let len = self.call_rt_import_val(&mut cursor.insts, len_imp, &[place.handle], Ty::I64);
        let oob = self.emit_cmp(&mut cursor.insts, CmpOp::UGe, place.index, len);
        let (oob_bb, ok_bb) = (self.alloc_block(), self.alloc_block());
        Self::branch_to(cursor, completed, oob, oob_bb, ok_bb);
        let mut oob_insts = vec![];
        let bad_coords = self.emit_i64_rt_array(&mut oob_insts, &[-1]);
        let set_imp = self.imports.tensor_set();
        self.call_rt_import_void(
            &mut oob_insts,
            set_imp,
            &[place.handle, bad_coords, tag, bits],
        );
        self.extra_blocks.push(Block {
            id: oob_bb,
            params: vec![],
            hint: BlockHint::Cold,
            insts: oob_insts,
            term: Term::Trap {
                kind: TrapKind::IndexOutOfBounds,
                site: 0,
            },
        });
        cursor.cur_bb_id = ok_bb;
        let imp = self.imports.tensor_set_index_unchecked();
        self.call_rt_import_void(&mut cursor.insts, imp, &[place.handle, place.index, bits]);
        Ok(())
    }

    fn emit_shape_args_rt_array(
        &mut self,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let mut arr = self.emit_array_new(&mut cursor.insts, VALUE_KIND_VALOR);
        for arg in args {
            let v = self.lower_typed_operand(arg, cursor, completed, None)?;
            let boxed = match v {
                LoweredValue::Nil => self.emit_const(&mut cursor.insts, Constant::NullPtr),
                LoweredValue::Physical {
                    addr,
                    layout:
                        crate::layout::PhysicalLayout {
                            kind:
                                crate::layout::AggregateLayoutKind::Option {
                                    payload,
                                    payload_offset,
                                    ..
                                },
                            ..
                        },
                    ..
                } => {
                    let tag = self.load_option_tag(&mut cursor.insts, addr);
                    let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                    let is_none = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, zero);
                    let none_bb = self.alloc_block();
                    let some_bb = self.alloc_block();
                    let join_bb = self.alloc_block();
                    let out_v = self.alloc_val();
                    let prev_id = cursor.cur_bb_id;
                    let prev_params = std::mem::take(&mut cursor.cur_bb_params);
                    let prev_insts = std::mem::take(&mut cursor.insts);
                    completed.push(Block {
                        id: prev_id,
                        params: prev_params,
                        hint: BlockHint::Normal,
                        insts: prev_insts,
                        term: Term::Branch {
                            cond: is_none,
                            then_bb: none_bb,
                            then_args: vec![],
                            else_bb: some_bb,
                            else_args: vec![],
                        },
                    });
                    let mut n_insts = vec![];
                    let null_p = self.emit_const(&mut n_insts, Constant::NullPtr);
                    completed.push(Block {
                        id: none_bb,
                        params: vec![],
                        hint: BlockHint::Normal,
                        insts: n_insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![null_p],
                        },
                    });
                    let mut s_insts = vec![];
                    let p_addr = self.emit_ptr_offset(&mut s_insts, addr, payload_offset);
                    let inner = self.load_from_addr(&mut s_insts, p_addr, &payload);
                    let (t, b) = self.encode_tensor_cell_value(&mut s_insts, inner, None)?;
                    let p = self.emit_present_box(&mut s_insts, t, b);
                    completed.push(Block {
                        id: some_bb,
                        params: vec![],
                        hint: BlockHint::Normal,
                        insts: s_insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![p],
                        },
                    });
                    cursor.cur_bb_id = join_bb;
                    cursor.cur_bb_params = vec![(out_v, Ty::Ptr)];
                    out_v
                }
                other => {
                    let (t, b) = self.encode_tensor_cell_value(&mut cursor.insts, other, None)?;
                    self.emit_present_box(&mut cursor.insts, t, b)
                }
            };
            let boxed_i64 =
                self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, boxed, Ty::I64);
            arr = self.emit_array_push(&mut cursor.insts, arr, boxed_i64);
        }
        Ok(arr)
    }

    pub(crate) fn lower_tensor_shape_check(
        &mut self,
        check: &MirShapeCheck,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some((check, projected)) = project_shape_check(check, args) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(bytes) = encode_shape_check(&check) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let data_id = self.data.intern_raw_bytes(&bytes);
        let desc = self.emit_data_addr(&mut cursor.insts, data_id);
        let len = self.emit_const(
            &mut cursor.insts,
            Constant::I64(i64::try_from(bytes.len()).unwrap_or(0)),
        );
        let list = self.emit_shape_args_rt_array(&projected, cursor, completed)?;
        let imp = self.imports.tensor_shape_check();
        let err_i64 = self.call_rt_import_val(&mut cursor.insts, imp, &[desc, len, list], Ty::I64);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, err_i64, zero);
        self.trap_on_text_ptr_if(cursor, completed, failed, err_i64, TRAP_KIND_PROGRAM_LOGIC)
    }

    pub(crate) fn lower_tensor_shape_size(
        &mut self,
        destination: &Option<MirPlace>,
        expr: &MirShapeExpr,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some((expr, projected)) = project_shape_size(expr, args) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(bytes) = encode_shape_size(&expr) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let data_id = self.data.intern_raw_bytes(&bytes);
        let desc = self.emit_data_addr(&mut cursor.insts, data_id);
        let len = self.emit_const(
            &mut cursor.insts,
            Constant::I64(i64::try_from(bytes.len()).unwrap_or(0)),
        );
        let list = self.emit_shape_args_rt_array(&projected, cursor, completed)?;
        let imp = self.imports.tensor_shape_size();
        let extent = self.call_rt_import_val(&mut cursor.insts, imp, &[desc, len, list], Ty::I64);
        let dst_repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            return_ty,
            &self.name,
            self.channel_handles,
        )?;
        let val = match dst_repr {
            ValueRepr::Scalar(info) if info.ty.is_float() => {
                let f =
                    self.emit_convert(&mut cursor.insts, ConvertOp::UIntToFloat, extent, info.ty);
                LoweredValue::Scalar(f, info)
            }
            ValueRepr::Scalar(info) => {
                let v = self.fit_extend(
                    &mut cursor.insts,
                    extent,
                    crate::collections::i64_info(),
                    info.ty,
                );
                LoweredValue::Scalar(v, info)
            }
            _ => return Err(refuse("runtime-call-tensor", &self.name)),
        };
        self.write_opt_dest(destination, val, cursor, completed)
    }

    pub(crate) fn lower_tensor_edge_policy(
        &mut self,
        destination: &Option<MirPlace>,
        policy: &MirEdgePolicy,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let MirEdgePolicy::Builtin(builtin) = policy else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let [recv] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let handle = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let code = self.emit_const(
            &mut cursor.insts,
            Constant::I64(tensor_edge_policy_code(*builtin)),
        );
        let imp = self.imports.tensor_limes_builtin();
        let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle, code], Ty::I64);
        let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    pub(crate) fn lower_tensor_permute(
        &mut self,
        destination: &Option<MirPlace>,
        axes: &[u8],
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [recv] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        if axes != [1, 0] {
            return Err(refuse("runtime-call-tensor", &self.name));
        }
        let handle = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let imp = self.imports.tensor_transpose();
        let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::I64);
        let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    pub(crate) fn trap_on_tensor_zero_handle(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        handle: ValId,
        is_narrow: bool,
    ) -> Result<(), LowerError> {
        let failure = if is_narrow {
            TensorZeroHandleFailure::Narrow
        } else {
            TensorZeroHandleFailure::FlatList
        };
        self.route_tensor_zero_handle(cursor, completed, handle, failure, false)
    }

    pub(crate) fn route_tensor_zero_handle(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        handle: ValId,
        failure: TensorZeroHandleFailure,
        route_error_channel: bool,
    ) -> Result<(), LowerError> {
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, handle, zero);
        let fail_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        let saved_vals = cursor.block_vals.clone();
        let prev_id = cursor.cur_bb_id;
        let prev_params = std::mem::take(&mut cursor.cur_bb_params);
        let prev_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: prev_id,
            params: prev_params,
            hint: BlockHint::Normal,
            insts: prev_insts,
            term: Term::Branch {
                cond: failed,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: cont_bb,
                else_args: vec![],
            },
        });
        let mut fail_cursor = BlockCursor {
            cur_bb_id: fail_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: saved_vals.clone(),
        };
        let (variant, from, to, msg_ptr) = match failure {
            TensorZeroHandleFailure::FlatList => {
                let imp = self.imports.tensor_flat_failure();
                let ptr = self.call_rt_import_val(&mut fail_cursor.insts, imp, &[], Ty::Ptr);
                ("Failed", "lista", "tensor", ptr)
            }
            TensorZeroHandleFailure::Bytes => {
                let id = self
                    .data
                    .intern_text(trap_text::BYTES_TENSOR_LENGTH_MISMATCH);
                let ptr = self.emit_data_addr(&mut fail_cursor.insts, id);
                ("Failed", "bytes", "tensor", ptr)
            }
            TensorZeroHandleFailure::Narrow => {
                let imp = self.imports.tensor_narrow_failure();
                let ptr = self.call_rt_import_val(&mut fail_cursor.insts, imp, &[], Ty::Ptr);
                ("OutOfRange", "tensor", "tensor", ptr)
            }
        };
        let fail_term = if route_error_channel && self.is_conversion_error_channel() {
            self.emit_conversion_failure_term(
                ConversionFailureSource::Fault {
                    variant,
                    from,
                    to,
                    err_msg: Some(msg_ptr),
                },
                &mut fail_cursor,
                completed,
            )?
        } else {
            let trap_imp = self.imports.trap();
            let kind = self.emit_const(&mut fail_cursor.insts, Constant::I32(TRAP_KIND_CONVERSION));
            self.call_rt_import_void(&mut fail_cursor.insts, trap_imp, &[msg_ptr, kind]);
            Term::Trap {
                kind: TrapKind::ConversionFailed,
                site: 0,
            }
        };
        self.extra_blocks.push(Block {
            id: fail_cursor.cur_bb_id,
            params: fail_cursor.cur_bb_params,
            hint: BlockHint::Cold,
            insts: fail_cursor.insts,
            term: fail_term,
        });
        cursor.cur_bb_id = cont_bb;
        cursor.block_vals = saved_vals;
        Ok(())
    }

    pub(crate) fn trap_on_text_ptr_if(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        cond: ValId,
        msg_i64: ValId,
        trap_kind: i32,
    ) -> Result<(), LowerError> {
        let fail_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        let prev_id = cursor.cur_bb_id;
        let prev_params = std::mem::take(&mut cursor.cur_bb_params);
        let prev_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: prev_id,
            params: prev_params,
            hint: BlockHint::Normal,
            insts: prev_insts,
            term: Term::Branch {
                cond,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: cont_bb,
                else_args: vec![],
            },
        });
        let mut fail_insts = vec![];
        let msg_ptr = self.emit_convert(&mut fail_insts, ConvertOp::Bitcast, msg_i64, Ty::Ptr);
        let trap_imp = self.imports.trap();
        let kind = self.emit_const(&mut fail_insts, Constant::I32(trap_kind));
        self.call_rt_import_void(&mut fail_insts, trap_imp, &[msg_ptr, kind]);
        self.extra_blocks.push(Block {
            id: fail_bb,
            params: vec![],
            hint: BlockHint::Cold,
            insts: fail_insts,
            term: Term::Trap {
                kind: TrapKind::ProgramLogic,
                site: 0,
            },
        });
        cursor.cur_bb_id = cont_bb;
        Ok(())
    }

    pub(crate) fn finish_tensor_conversion_result(
        &mut self,
        handle: ValId,
        failure: TensorZeroHandleFailure,
        route_error_channel: bool,
        recovery: Option<&MirOperand>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let Some(rec_op) = recovery else {
            self.route_tensor_zero_handle(cursor, completed, handle, failure, route_error_channel)?;
            return Ok(handle);
        };
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, handle, zero);
        let fail_bb = self.alloc_block();
        let ok_bb = self.alloc_block();
        let join_bb = self.alloc_block();
        let out_h = self.alloc_val();
        let prev_id = cursor.cur_bb_id;
        let prev_params = std::mem::take(&mut cursor.cur_bb_params);
        let prev_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: prev_id,
            params: prev_params,
            hint: BlockHint::Normal,
            insts: prev_insts,
            term: Term::Branch {
                cond: failed,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: ok_bb,
                else_args: vec![],
            },
        });
        let mut fail_cursor = BlockCursor {
            cur_bb_id: fail_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        let fallback = self.lower_tensor_handle_i64(rec_op, &mut fail_cursor, completed)?;
        completed.push(Block {
            id: fail_cursor.cur_bb_id,
            params: fail_cursor.cur_bb_params,
            hint: BlockHint::Normal,
            insts: fail_cursor.insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![fallback],
            },
        });
        completed.push(Block {
            id: ok_bb,
            params: vec![],
            hint: BlockHint::Normal,
            insts: vec![],
            term: Term::Jump {
                target: join_bb,
                args: vec![handle],
            },
        });
        cursor.cur_bb_id = join_bb;
        cursor.cur_bb_params = vec![(out_h, Ty::I64)];
        Ok(out_h)
    }

    fn tensor_byte_order_flag(
        &self,
        conv: &MirConversion,
        dst_elem: TypeId,
    ) -> Result<i32, LowerError> {
        let width_bytes = tensor_dense_elem_width_bytes(self.types, dst_elem);
        let param = self.interner.and_then(|interner| {
            conv.params
                .iter()
                .map(|sym| interner.resolve(*sym))
                .find(|word| matches!(*word, "le" | "be"))
        });
        match param {
            Some("be") => Ok(1),
            Some("le") => Ok(0),
            None if width_bytes == Some(1) => Ok(0),
            _ => Err(refuse("runtime-call-convert", &self.name)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_bytes_handle_to_tensor(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_elem: TypeId,
        bytes: ValId,
        shape_op: Option<&MirOperand>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(kind) = dense_kind_code(self.types, dst_elem) else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let big_endian = self.tensor_byte_order_flag(conv, dst_elem)?;
        let shape = self.emit_tensor_extents(conv.target_ty, shape_op, cursor, completed)?;
        let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let flags = self.emit_const(&mut cursor.insts, Constant::I32(big_endian));
        let imp = self.imports.tensor_from_bytes();
        let h = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[bytes, shape, kind_v, flags],
            Ty::I64,
        );
        let h = self.finish_tensor_conversion_result(
            h,
            TensorZeroHandleFailure::Bytes,
            conv.store.is_none(),
            conv.recovery.as_ref(),
            cursor,
            completed,
        )?;
        let val = self.emit_tensor_handle_value(&mut cursor.insts, h);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    /// Lower tensor conversions: `list -> tensor`, `tensor -> list`, `tensor -> tensor`,
    /// `bytes <-> tensor`. (`tensor -> valor` is handled in `box_to_value`.)
    pub(crate) fn try_lower_tensor_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let Some(arg) = args.first() else {
            return Ok(false);
        };
        let src_ty = peel_aliases(self.mir_ctx, conv.source_ty.semantic_id())
            .unwrap_or(conv.source_ty.semantic_id());
        let dst_ty = peel_aliases(self.mir_ctx, conv.target_ty.semantic_id())
            .unwrap_or(conv.target_ty.semantic_id());
        let src_is_tensor = matches!(self.types.get(src_ty), Type::Tensor(..));
        let dst_is_tensor = matches!(self.types.get(dst_ty), Type::Tensor(..));
        if !src_is_tensor && !dst_is_tensor {
            return Ok(false);
        }
        if conv.recovery_block.is_some() || !conv.struct_defaults.is_empty() {
            return Err(refuse("runtime-call-convert", &self.name));
        }
        // `list<T> -> tensor<T, shape>` and `list<b8> -> tensor<T, shape> via le|be`
        if dst_is_tensor && matches!(self.types.get(src_ty), Type::Array(_)) {
            let Type::Array(src_elem) = *self.types.get(src_ty) else {
                unreachable!();
            };
            let Some(dst_elem) = tensor_element_type(self.types, dst_ty) else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let src_elem_peeled = peel_aliases(self.mir_ctx, src_elem).unwrap_or(src_elem);
            let dst_elem_peeled = peel_aliases(self.mir_ctx, dst_elem).unwrap_or(dst_elem);
            let is_b8_decode = matches!(
                resolve_type(self.types, src_elem_peeled),
                Type::Bits(BitsWidth::B8)
            ) && (!matches!(
                resolve_type(self.types, dst_elem_peeled),
                Type::Bits(BitsWidth::B8)
            ) || !conv.params.is_empty());
            let LoweredValue::RuntimeArray {
                handle: raw_list, ..
            } = self.lower_typed_operand(arg, cursor, completed, None)?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            if is_b8_decode {
                let len = self.emit_array_length(&mut cursor.insts, raw_list);
                let bytes = self.copy_list_to_bytes(raw_list, len, cursor, completed)?;
                self.lower_bytes_handle_to_tensor(
                    destination,
                    conv,
                    dst_elem,
                    bytes,
                    args.get(1),
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
            let Some(kind) = tensor_kind_code(self.types, dst_elem) else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let list = if self.is_f32_elem_type(src_elem) {
                self.emit_f32_rt_array_to_tensor_flat(raw_list, cursor, completed)
            } else {
                raw_list
            };
            let shape = self.emit_tensor_extents(conv.target_ty, args.get(1), cursor, completed)?;
            let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
            let z_tag = self.emit_const(&mut cursor.insts, Constant::I32(0));
            let z_bits = self.emit_const(&mut cursor.insts, Constant::I64(0));
            let imp = self.imports.tensor_from_flat_cells();
            let h = self.call_rt_import_val(
                &mut cursor.insts,
                imp,
                &[list, shape, kind_v, z_tag, z_bits, z_tag],
                Ty::I64,
            );
            let h = self.finish_tensor_conversion_result(
                h,
                TensorZeroHandleFailure::FlatList,
                conv.store.is_none(),
                conv.recovery.as_ref(),
                cursor,
                completed,
            )?;
            let val = self.emit_tensor_handle_value(&mut cursor.insts, h);
            self.write_opt_dest(destination, val, cursor, completed)?;
            return Ok(true);
        }
        // `tensor<T, shape> -> text`
        if src_is_tensor && matches!(self.types.get(dst_ty), Type::Primitive(Primitive::String)) {
            let h = self.lower_tensor_handle_i64(arg, cursor, completed)?;
            let ptr = self.i64_to_tensor_ptr(&mut cursor.insts, h);
            let txt = self.emit_tensor_format(&mut cursor.insts, ptr);
            self.write_opt_dest(
                destination,
                LoweredValue::Handle {
                    ptr: txt,
                    kind: HandleKind::Text,
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }
        // `tensor<T, shape> -> list<T>`
        if src_is_tensor && matches!(self.types.get(dst_ty), Type::Array(_)) {
            let Type::Array(elem_ty) = *self.types.get(dst_ty) else {
                unreachable!();
            };
            let h = self.lower_tensor_handle_i64(arg, cursor, completed)?;
            let tag = self.emit_const(
                &mut cursor.insts,
                Constant::I32(tensor_elem_tag(self.types, elem_ty)),
            );
            let imp = self.imports.tensor_flatten();
            let raw_list = self.call_rt_import_val(&mut cursor.insts, imp, &[h, tag], Ty::Ptr);
            let list = if self.is_f32_elem_type(elem_ty) {
                self.emit_tensor_flat_to_f32_rt_array(raw_list, cursor, completed)
            } else {
                raw_list
            };
            let info = self.runtime_array_info_for_ty(MirType::semantic(dst_ty))?;
            self.write_opt_dest(
                destination,
                LoweredValue::RuntimeArray { handle: list, info },
                cursor,
                completed,
            )?;
            return Ok(true);
        }
        // `bytes -> tensor<T, shape>`
        if dst_is_tensor && matches!(self.types.get(src_ty), Type::Primitive(Primitive::Bytes)) {
            let Some(dst_elem) = tensor_element_type(self.types, dst_ty) else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let LoweredValue::Handle {
                ptr: bytes,
                kind: HandleKind::Bytes,
            } = self.lower_typed_operand(arg, cursor, completed, None)?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            self.lower_bytes_handle_to_tensor(
                destination,
                conv,
                dst_elem,
                bytes,
                args.get(1),
                cursor,
                completed,
            )?;
            return Ok(true);
        }
        // `tensor<u32|f32, shape> -> bytes`
        if src_is_tensor && matches!(self.types.get(dst_ty), Type::Primitive(Primitive::Bytes)) {
            let Some(src_elem) = tensor_element_type(self.types, src_ty) else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let (width, is_float) = match resolve_type(self.types, src_elem) {
                Type::SizedNumeric(Primitive::Int, NumericWidth::U32) => (4, false),
                Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => (4, true),
                _ => return Err(refuse("runtime-call-convert", &self.name)),
            };
            let h = self.lower_tensor_handle_i64(arg, cursor, completed)?;
            let width_v = self.emit_const(&mut cursor.insts, Constant::I32(width));
            let flags_v = self.emit_const(
                &mut cursor.insts,
                Constant::I32(if is_float { 4 } else { 0 }),
            );
            let imp = self.imports.tensor_to_bytes();
            let bytes =
                self.call_rt_import_val(&mut cursor.insts, imp, &[h, width_v, flags_v], Ty::Ptr);
            self.write_opt_dest(
                destination,
                LoweredValue::Handle {
                    ptr: bytes,
                    kind: HandleKind::Bytes,
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }
        // `tensor<T1, s> -> tensor<T2, s>` (identity, float cast, checked int narrowing, or shaped cast)
        if src_is_tensor && dst_is_tensor {
            let (Some(src_elem), Some(dst_elem)) = (
                tensor_element_type(self.types, src_ty),
                tensor_element_type(self.types, dst_ty),
            ) else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let h = self.lower_tensor_handle_i64(arg, cursor, completed)?;
            if src_elem == dst_elem && conv.params.is_empty() && conv.recovery.is_none() {
                let val = self.emit_tensor_handle_value(&mut cursor.insts, h);
                self.write_opt_dest(destination, val, cursor, completed)?;
                return Ok(true);
            }
            if matches!(conv.flavor, MirConversionFlavor::Shaped) {
                let out =
                    self.lower_tensor_shaped_cast(h, src_elem, dst_elem, cursor, completed)?;
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
                return Ok(true);
            }
            let is_flt = |id| {
                matches!(
                    resolve_type(self.types, id),
                    Type::Primitive(Primitive::Float)
                        | Type::SizedNumeric(Primitive::Float, _)
                        | Type::PolicyFloat(..)
                )
            };
            let Some(dst_kind) = tensor_store_kind_code(self.types, dst_elem)
                .or_else(|| tensor_kind_code(self.types, dst_elem))
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let out = if is_flt(dst_elem) {
                if !conv.params.is_empty() || conv.recovery.is_some() {
                    return Err(refuse("runtime-call-convert", &self.name));
                }
                let (op_v, kind_v) = (
                    self.emit_const(&mut cursor.insts, Constant::I64(102)),
                    self.emit_const(&mut cursor.insts, Constant::I64(dst_kind)),
                );
                let imp = self.imports.tensor_map();
                self.call_rt_import_val(&mut cursor.insts, imp, &[h, op_v, kind_v], Ty::I64)
            } else if is_flt(src_elem) && !conv.params.is_empty() {
                let names = self.param_names(&conv.params)?;
                let base = match names.as_slice() {
                    [r] if r == "trunc" => 0,
                    [r] if r == "floor" => 1,
                    [r] if r == "ceil" => 2,
                    [r] if r == "half_even" => 3,
                    _ => return Err(refuse("runtime-call-convert", &self.name)),
                };
                let (is_trap, pol_base) = match resolve_type(self.types, dst_elem) {
                    Type::SaturatingWord(_) => (false, 113),
                    Type::ModularWord(_) => (false, 117),
                    _ => (true, 109),
                };
                if is_trap && base == 0 {
                    let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(dst_kind));
                    let imp = self.imports.tensor_narrow_checked();
                    let r = self.call_rt_import_val(&mut cursor.insts, imp, &[h, kind_v], Ty::I64);
                    self.finish_tensor_conversion_result(
                        r,
                        TensorZeroHandleFailure::Narrow,
                        conv.store.is_none(),
                        conv.recovery.as_ref(),
                        cursor,
                        completed,
                    )?
                } else if conv.recovery.is_some() {
                    return Err(refuse("runtime-call-convert", &self.name));
                } else {
                    let (op_v, kind_v) = (
                        self.emit_const(&mut cursor.insts, Constant::I64(pol_base + base)),
                        self.emit_const(&mut cursor.insts, Constant::I64(dst_kind)),
                    );
                    let imp = self.imports.tensor_map();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[h, op_v, kind_v], Ty::I64)
                }
            } else if !conv.params.is_empty() {
                return Err(refuse("runtime-call-convert", &self.name));
            } else {
                let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(dst_kind));
                let imp = self.imports.tensor_narrow_checked();
                let r = self.call_rt_import_val(&mut cursor.insts, imp, &[h, kind_v], Ty::I64);
                self.finish_tensor_conversion_result(
                    r,
                    TensorZeroHandleFailure::Narrow,
                    conv.store.is_none(),
                    conv.recovery.as_ref(),
                    cursor,
                    completed,
                )?
            };
            let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
            self.write_opt_dest(destination, val, cursor, completed)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn lower_tensor_shaped_cast(
        &mut self,
        src: ValId,
        src_elem: TypeId,
        dst_elem: TypeId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let Some(dst_kind) = tensor_kind_code(self.types, dst_elem)
            .or_else(|| packed_tensor_kind_code(self.types, dst_elem))
        else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let src_info = super::classify_type(self.types, MirType::semantic(src_elem), &self.name)?
            .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
        let dst_info = super::classify_type(self.types, MirType::semantic(dst_elem), &self.name)?
            .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
        let dst_repr = ValueRepr::Scalar(dst_info);
        let src_repr = ValueRepr::Scalar(src_info);
        let seed_imp = self.imports.tensor_unbacked_seed();
        let is_seed = self.call_rt_import_val(&mut cursor.insts, seed_imp, &[src], Ty::I64);
        let zero64 = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let seed_cond = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, is_seed, zero64);

        let seed_bb = self.alloc_block();
        let work_bb = self.alloc_block();
        let head_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let build_bb = self.alloc_block();
        let join_bb = self.alloc_block();
        let idx_v = self.alloc_val();
        let out_h = self.alloc_val();

        let prev_id = cursor.cur_bb_id;
        let prev_params = std::mem::take(&mut cursor.cur_bb_params);
        let prev_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: prev_id,
            params: prev_params,
            hint: BlockHint::Normal,
            insts: prev_insts,
            term: Term::Branch {
                cond: seed_cond,
                then_bb: seed_bb,
                then_args: vec![],
                else_bb: work_bb,
                else_args: vec![],
            },
        });
        let mut s_insts = vec![];
        let empty_imp = self.imports.tensor_empty();
        let empty_h = self.call_rt_import_val(&mut s_insts, empty_imp, &[], Ty::I64);
        completed.push(Block {
            id: seed_bb,
            params: vec![],
            hint: BlockHint::Normal,
            insts: s_insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![empty_h],
            },
        });
        let mut w_insts = vec![];
        let len_imp = self.imports.tensor_length();
        let length = self.call_rt_import_val(&mut w_insts, len_imp, &[src], Ty::I64);
        let mut list = self.emit_array_new(&mut w_insts, repr_abi_value_kind(&dst_repr));
        let start = self.emit_const(&mut w_insts, Constant::I64(0));
        // Store list handle in a slot so loop iterations see updates if array_push reallocates.
        let list_slot = self.alloc_layout_slot(8, 8);
        let list_addr = self.emit_stack_addr(&mut w_insts, list_slot);
        w_insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: list_addr,
                offset: 0,
                val: list,
                flags: MemFlags::natural(),
            },
        });
        completed.push(Block {
            id: work_bb,
            params: vec![],
            hint: BlockHint::Normal,
            insts: w_insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![start],
            },
        });
        let mut h_insts = vec![];
        let more = self.emit_cmp(&mut h_insts, CmpOp::ULt, idx_v, length);
        completed.push(Block {
            id: head_bb,
            params: vec![(idx_v, Ty::I64)],
            hint: BlockHint::Normal,
            insts: h_insts,
            term: Term::Branch {
                cond: more,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: build_bb,
                else_args: vec![],
            },
        });
        let mut b_insts = vec![];
        let idx_imp = self.imports.tensor_index();
        let bits = self.call_rt_import_val(&mut b_insts, idx_imp, &[src, idx_v], Ty::I64);
        let LoweredValue::Scalar(src_val, _) =
            self.decode_tensor_cell_value(&mut b_insts, bits, &src_repr)?
        else {
            unreachable!();
        };
        let conv = MirConversion {
            source_ty: MirType::semantic(src_elem),
            target_ty: MirType::semantic(dst_elem),
            params: vec![],
            flavor: MirConversionFlavor::Cast,
            recovery: None,
            recovery_block: None,
            store: None,
            struct_defaults: vec![],
        };
        let dst_val = self.emit_scalar_convert(&mut b_insts, src_val, src_info, dst_info, &conv)?;
        let encoded = match dst_info.ty {
            Ty::F64 => self.emit_convert(&mut b_insts, ConvertOp::Bitcast, dst_val, Ty::I64),
            Ty::F32 => {
                let f = self.emit_convert(&mut b_insts, ConvertOp::FloatPromote, dst_val, Ty::F64);
                self.emit_convert(&mut b_insts, ConvertOp::Bitcast, f, Ty::I64)
            }
            Ty::I64 => dst_val,
            _ => {
                let op = if dst_info.is_signed_int() {
                    ConvertOp::SExt
                } else {
                    ConvertOp::ZExt
                };
                self.emit_convert(&mut b_insts, op, dst_val, Ty::I64)
            }
        };
        let cur_list = self.alloc_val();
        b_insts.push(Inst {
            results: vec![(cur_list, Ty::Ptr)],
            op: Op::Load {
                addr: list_addr,
                offset: 0,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        list = self.emit_array_push(&mut b_insts, cur_list, encoded);
        b_insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: list_addr,
                offset: 0,
                val: list,
                flags: MemFlags::natural(),
            },
        });
        let one = self.emit_const(&mut b_insts, Constant::I64(1));
        let next = self.emit_tagged(
            &mut b_insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: idx_v,
                rhs: one,
            },
        );
        completed.push(Block {
            id: body_bb,
            params: vec![],
            hint: BlockHint::Normal,
            insts: b_insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![next],
            },
        });
        let mut bl_insts = vec![];
        let final_list = self.alloc_val();
        bl_insts.push(Inst {
            results: vec![(final_list, Ty::Ptr)],
            op: Op::Load {
                addr: list_addr,
                offset: 0,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        let shape_imp = self.imports.tensor_shape();
        let shape = self.call_rt_import_val(&mut bl_insts, shape_imp, &[src], Ty::Ptr);
        let kind_v = self.emit_const(&mut bl_insts, Constant::I64(dst_kind));
        let z_tag = self.emit_const(&mut bl_insts, Constant::I32(0));
        let z_bits = self.emit_const(&mut bl_insts, Constant::I64(0));
        let ff_imp = self.imports.tensor_from_flat_cells();
        let built = self.call_rt_import_val(
            &mut bl_insts,
            ff_imp,
            &[final_list, shape, kind_v, z_tag, z_bits, z_tag],
            Ty::I64,
        );
        completed.push(Block {
            id: build_bb,
            params: vec![],
            hint: BlockHint::Normal,
            insts: bl_insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![built],
            },
        });
        cursor.cur_bb_id = join_bb;
        cursor.cur_bb_params = vec![(out_h, Ty::I64)];
        Ok(out_h)
    }

    pub(crate) fn emit_tensor_format(&mut self, insts: &mut Vec<Inst>, ptr: ValId) -> ValId {
        let h = self.tensor_ptr_to_i64(insts, ptr);
        let imp = self.imports.tensor_format();
        self.call_rt_import_val(insts, imp, &[h], Ty::Ptr)
    }

    pub(crate) fn emit_valor_tensor(&mut self, insts: &mut Vec<Inst>, ptr: ValId) -> ValId {
        let h = self.tensor_ptr_to_i64(insts, ptr);
        let imp = self.imports.valor_tensor();
        self.call_rt_import_val(insts, imp, &[h], Ty::Ptr)
    }

    pub(crate) fn emit_tensor_duplicate(&mut self, insts: &mut Vec<Inst>, ptr: ValId) -> ValId {
        let h = self.tensor_ptr_to_i64(insts, ptr);
        let imp = self.imports.tensor_duplicate();
        let dup = self.call_rt_import_val(insts, imp, &[h], Ty::I64);
        self.i64_to_tensor_ptr(insts, dup)
    }

    pub(crate) fn emit_tensor_whole_eq(
        &mut self,
        insts: &mut Vec<Inst>,
        lp: ValId,
        rp: ValId,
    ) -> ValId {
        let lh = self.tensor_ptr_to_i64(insts, lp);
        let rh = self.tensor_ptr_to_i64(insts, rp);
        let imp = self.imports.tensor_whole_eq();
        self.call_rt_import_val(insts, imp, &[lh, rh], Ty::I8)
    }

    pub(crate) fn lower_tensor_eq(
        &mut self,
        op: MirBinOp,
        lp: ValId,
        rp: ValId,
        insts: &mut Vec<Inst>,
    ) -> Option<ValId> {
        if !matches!(op, MirBinOp::Eq | MirBinOp::NotEq) {
            return None;
        }
        let eq = self.emit_tensor_whole_eq(insts, lp, rp);
        if op == MirBinOp::NotEq {
            let one = self.emit_const(insts, Constant::I8(1));
            Some(self.emit_bit(insts, BitOp::Xor, Ty::I8, eq, one))
        } else {
            Some(eq)
        }
    }

    #[allow(dead_code)]
    pub(crate) fn scalar_info_for_type(&self, ty: TypeId) -> Option<ScalarInfo> {
        super::classify_type(self.types, MirType::semantic(ty), &self.name)
            .ok()
            .flatten()
    }
}

pub(crate) const fn unsupported_construct_feature(
    kind: &radix_mir_core::MirAggregateKind,
) -> &'static str {
    use radix_mir_core::MirAggregateKind;
    match kind {
        MirAggregateKind::Map => "aggregate-construct-map",
        MirAggregateKind::Set => "aggregate-construct-set",
        MirAggregateKind::EnumVariant(_) => "aggregate-construct-enum",
        MirAggregateKind::ClosureEnvironment(_) => "aggregate-construct-closure",
        MirAggregateKind::SharedCell => "aggregate-construct-shared-cell",
        MirAggregateKind::Tensor => "aggregate-construct-tensor",
        MirAggregateKind::SparseTensor => "aggregate-construct-sparse-tensor",
        MirAggregateKind::Interval { .. } => "aggregate-construct-interval",
        MirAggregateKind::Vector => "aggregate-construct-vector",
        MirAggregateKind::Matrix => "aggregate-construct-matrix",
        MirAggregateKind::Complex => "aggregate-construct-complex",
        MirAggregateKind::Point => "aggregate-construct-point",
        MirAggregateKind::Pages => "aggregate-construct-pages",
        MirAggregateKind::Tuple
        | MirAggregateKind::Array
        | MirAggregateKind::Record
        | MirAggregateKind::Struct(_) => "aggregate-construct",
    }
}

#[cfg(test)]
#[path = "tensor_test.rs"]
mod tests;

#[cfg(test)]
#[path = "tensor_conversion_test.rs"]
mod conversion_tests;
