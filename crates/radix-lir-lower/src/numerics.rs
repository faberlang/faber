//! Extended numeric lowering (`inf`, `decimal`, `rational`, `complex`,
//! `f16`/`bf16`/parameterized floats, and `interval`) to schema-1 LIR backed by
//! the `faber-rt-v1` runtime facade (`runtime/clif/src/rt_v1_numerics.rs`).

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::layout::{HandleKind, ImportTable, ValueRepr, peel_aliases};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_abi::{
    SYMBOL_APPROX_INT, SYMBOL_COMPLEX_ABS, SYMBOL_COMPLEX_BINARY, SYMBOL_COMPLEX_CMP,
    SYMBOL_COMPLEX_FROM_BYTES, SYMBOL_COMPLEX_IM, SYMBOL_COMPLEX_NEW, SYMBOL_COMPLEX_RE,
    SYMBOL_COMPLEX_TO_BYTES, SYMBOL_COMPLEX_TO_TEXT, SYMBOL_COMPLEX_UNARY, SYMBOL_DEC_BINARY,
    SYMBOL_DEC_COMPARE, SYMBOL_DEC_FLOAT_COMPARE, SYMBOL_DEC_FROM_BITS_WS, SYMBOL_DEC_FROM_FLOAT,
    SYMBOL_DEC_FROM_FLOAT_WS, SYMBOL_DEC_FROM_INT, SYMBOL_DEC_FROM_INT_WS, SYMBOL_DEC_FROM_TEXT,
    SYMBOL_DEC_FROM_TEXT_WS, SYMBOL_DEC_INT, SYMBOL_DEC_LIST_SUM, SYMBOL_DEC_NEG, SYMBOL_DEC_SQRT,
    SYMBOL_DEC_STORE, SYMBOL_DEC_STORE_WS, SYMBOL_DEC_STORED, SYMBOL_DEC_STORED_SCALED,
    SYMBOL_DEC_TEXT, SYMBOL_DEC_TO_BITS_WS, SYMBOL_DEC_TO_FLOAT, SYMBOL_DEC_TO_INT,
    SYMBOL_DEC_TRAP_STORE, SYMBOL_F16_FROM_BITS, SYMBOL_F16_TO_BITS, SYMBOL_FLOAT_ATAN2,
    SYMBOL_FLOAT_FMA, SYMBOL_FLOAT_HYPOT, SYMBOL_FLOAT_LDEXP, SYMBOL_FLOAT_SINCOS,
    SYMBOL_INF_APPROX_EQ, SYMBOL_INF_BINARY, SYMBOL_INF_BOX, SYMBOL_INF_COMPARE,
    SYMBOL_INF_DEC_COMPARE, SYMBOL_INF_DIGITS, SYMBOL_INF_FLOAT, SYMBOL_INF_FLOAT_COMPARE,
    SYMBOL_INF_FROM_BYTES, SYMBOL_INF_FROM_DEC, SYMBOL_INF_FROM_FLOAT, SYMBOL_INF_INT,
    SYMBOL_INF_LIST_SUM, SYMBOL_INF_NEG, SYMBOL_INF_NEGATIVE, SYMBOL_INF_PARSE, SYMBOL_INF_SHIFT,
    SYMBOL_INF_TEXT, SYMBOL_INF_TO_BYTES, SYMBOL_INF_TO_FLOAT, SYMBOL_INF_TO_INT,
    SYMBOL_INF_TO_U64, SYMBOL_INF_TRAP_STORE, SYMBOL_INF_UNBOX, SYMBOL_INF_WIDE,
    SYMBOL_INTERVAL_COMBINE, SYMBOL_INTERVAL_MATERIALIZE_ARRAY, SYMBOL_INTERVAL_NEW,
    SYMBOL_INTERVAL_NEW_STEPPED, SYMBOL_INTERVAL_QUERY, SYMBOL_INTERVAL_RELATION,
    SYMBOL_INTERVAL_TEXT, SYMBOL_MATH_F64, SYMBOL_NUMERIC_PARSE_STATUS,
    SYMBOL_PARAM_FLOAT_FROM_BITS, SYMBOL_PARAM_FLOAT_ROUND, SYMBOL_PARAM_FLOAT_SATURATING_ROUND,
    SYMBOL_PARAM_FLOAT_TO_BITS, SYMBOL_RATIONAL_BINARY, SYMBOL_RATIONAL_COMPARE,
    SYMBOL_RATIONAL_FROM_INF, SYMBOL_RATIONAL_FROM_TEXTS, SYMBOL_RATIONAL_PARSE,
    SYMBOL_RATIONAL_TEXT, SYMBOL_RATIONAL_TO_FLOAT, SYMBOL_RATIONAL_UNARY,
};
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, FloatBinOp, ImportId, Inst, IntBinOp,
    MemFlags, Op, Term, TrapKind, Ty, ValId,
};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBinOp, MirBlockId, MirComplexPart,
    MirConstant, MirConversion, MirOperand, MirPlace, MirProjection, MirSwitchCase, MirType,
    MirUnOp,
};
use radix_types::{
    DecimalFormat, FloatFormat, FloatPolicy, MirCollectionOp, MirComplexOp, MirMathFunction,
    NumericWidth, Primitive, Type, TypeId, TypeTable,
};

// ---------------------------------------------------------------------------
// `ImportTable` accessors for `faber-rt-v1` extended numeric symbols
// ---------------------------------------------------------------------------

impl ImportTable {
    pub(crate) fn numeric_parse_status(&mut self) -> ImportId {
        self.intern(SYMBOL_NUMERIC_PARSE_STATUS, vec![], vec![Ty::I32])
    }

    pub(crate) fn inf_int(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_INT, vec![Ty::I64], vec![Ty::Ptr])
    }
    pub(crate) fn inf_wide(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_WIDE, vec![Ty::I64, Ty::I64], vec![Ty::Ptr])
    }
    pub(crate) fn inf_digits(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_DIGITS, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn inf_parse(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_PARSE, vec![Ty::Ptr, Ty::I32], vec![Ty::Ptr])
    }
    pub(crate) fn inf_from_float(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_FROM_FLOAT, vec![Ty::F64, Ty::I32], vec![Ty::Ptr])
    }
    pub(crate) fn inf_from_dec(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_FROM_DEC, vec![Ty::Ptr, Ty::I32], vec![Ty::Ptr])
    }
    pub(crate) fn inf_binary(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INF_BINARY,
            vec![Ty::Ptr, Ty::Ptr, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn inf_shift(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INF_SHIFT,
            vec![Ty::Ptr, Ty::Ptr, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn inf_neg(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_NEG, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn inf_compare(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_COMPARE, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I32])
    }
    pub(crate) fn inf_dec_compare(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INF_DEC_COMPARE,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::I32],
        )
    }
    pub(crate) fn inf_float_compare(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INF_FLOAT_COMPARE,
            vec![Ty::Ptr, Ty::F64],
            vec![Ty::I32],
        )
    }
    pub(crate) fn inf_approx_eq(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_APPROX_EQ, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }
    pub(crate) fn inf_negative(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_NEGATIVE, vec![Ty::Ptr], vec![Ty::I8])
    }
    pub(crate) fn inf_text(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn inf_to_float(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_TO_FLOAT, vec![Ty::Ptr], vec![Ty::F64])
    }
    pub(crate) fn inf_float(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_FLOAT, vec![Ty::Ptr, Ty::I32], vec![Ty::F64])
    }
    pub(crate) fn inf_to_int(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INF_TO_INT,
            vec![Ty::Ptr, Ty::I64, Ty::I64],
            vec![Ty::I64],
        )
    }
    pub(crate) fn inf_to_u64(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_TO_U64, vec![Ty::Ptr], vec![Ty::I64])
    }
    pub(crate) fn inf_from_bytes(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_FROM_BYTES, vec![Ty::Ptr, Ty::I32], vec![Ty::Ptr])
    }
    pub(crate) fn inf_to_bytes(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_TO_BYTES, vec![Ty::Ptr, Ty::I32], vec![Ty::Ptr])
    }
    pub(crate) fn inf_box(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_BOX, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn inf_unbox(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_UNBOX, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn inf_trap_store(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INF_TRAP_STORE,
            vec![Ty::Ptr, Ty::Ptr, Ty::I64, Ty::I8],
            vec![],
        )
    }
    pub(crate) fn inf_list_sum(&mut self) -> ImportId {
        self.intern(SYMBOL_INF_LIST_SUM, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn dec_int(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_INT, vec![Ty::I64], vec![Ty::Ptr])
    }
    pub(crate) fn dec_stored(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_STORED, vec![Ty::I64], vec![Ty::Ptr])
    }
    pub(crate) fn dec_stored_scaled(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_STORED_SCALED,
            vec![Ty::I64, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn dec_binary(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_BINARY,
            vec![Ty::Ptr, Ty::Ptr, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn dec_neg(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_NEG, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn dec_sqrt(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_SQRT, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn dec_compare(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_COMPARE, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I32])
    }
    pub(crate) fn dec_float_compare(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_FLOAT_COMPARE,
            vec![Ty::Ptr, Ty::F64],
            vec![Ty::I32],
        )
    }
    pub(crate) fn dec_text(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn dec_store(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_STORE, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn dec_store_ws(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_STORE_WS,
            vec![Ty::Ptr, Ty::I32, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn dec_trap_store(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_TRAP_STORE,
            vec![Ty::Ptr, Ty::Ptr, Ty::I64],
            vec![],
        )
    }
    pub(crate) fn dec_from_int(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_FROM_INT, vec![Ty::I64], vec![Ty::Ptr])
    }
    pub(crate) fn dec_from_int_ws(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_FROM_INT_WS,
            vec![Ty::I64, Ty::I32, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn dec_from_float(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_FROM_FLOAT, vec![Ty::F64], vec![Ty::Ptr])
    }
    pub(crate) fn dec_from_float_ws(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_FROM_FLOAT_WS,
            vec![Ty::F64, Ty::I32, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn dec_from_text(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_FROM_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn dec_from_text_ws(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_FROM_TEXT_WS,
            vec![Ty::Ptr, Ty::I32, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn dec_to_bits_ws(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_TO_BITS_WS,
            vec![Ty::Ptr, Ty::I32, Ty::I32],
            vec![Ty::I64],
        )
    }
    pub(crate) fn dec_from_bits_ws(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_FROM_BITS_WS,
            vec![Ty::I64, Ty::I32, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn dec_to_float(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_TO_FLOAT, vec![Ty::Ptr, Ty::I32], vec![Ty::F64])
    }
    pub(crate) fn dec_to_int(&mut self) -> ImportId {
        self.intern(
            SYMBOL_DEC_TO_INT,
            vec![Ty::Ptr, Ty::I32, Ty::I64, Ty::I64],
            vec![Ty::I64],
        )
    }
    pub(crate) fn dec_list_sum(&mut self) -> ImportId {
        self.intern(SYMBOL_DEC_LIST_SUM, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn rational_from_texts(&mut self) -> ImportId {
        self.intern(
            SYMBOL_RATIONAL_FROM_TEXTS,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn rational_parse(&mut self) -> ImportId {
        self.intern(SYMBOL_RATIONAL_PARSE, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn rational_from_inf(&mut self) -> ImportId {
        self.intern(SYMBOL_RATIONAL_FROM_INF, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn rational_unary(&mut self) -> ImportId {
        self.intern(SYMBOL_RATIONAL_UNARY, vec![Ty::I32, Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn rational_binary(&mut self) -> ImportId {
        self.intern(
            SYMBOL_RATIONAL_BINARY,
            vec![Ty::I32, Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn rational_compare(&mut self) -> ImportId {
        self.intern(
            SYMBOL_RATIONAL_COMPARE,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::I32],
        )
    }
    pub(crate) fn rational_text(&mut self) -> ImportId {
        self.intern(SYMBOL_RATIONAL_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn rational_to_float(&mut self) -> ImportId {
        self.intern(SYMBOL_RATIONAL_TO_FLOAT, vec![Ty::Ptr], vec![Ty::F64])
    }

    pub(crate) fn complex_new(&mut self) -> ImportId {
        self.intern(
            SYMBOL_COMPLEX_NEW,
            vec![Ty::F64, Ty::F64, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn complex_re(&mut self) -> ImportId {
        self.intern(SYMBOL_COMPLEX_RE, vec![Ty::Ptr], vec![Ty::F64])
    }
    pub(crate) fn complex_im(&mut self) -> ImportId {
        self.intern(SYMBOL_COMPLEX_IM, vec![Ty::Ptr], vec![Ty::F64])
    }
    pub(crate) fn complex_abs(&mut self) -> ImportId {
        self.intern(SYMBOL_COMPLEX_ABS, vec![Ty::Ptr, Ty::I32], vec![Ty::F64])
    }
    pub(crate) fn complex_unary(&mut self) -> ImportId {
        self.intern(
            SYMBOL_COMPLEX_UNARY,
            vec![Ty::I32, Ty::Ptr, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn complex_binary(&mut self) -> ImportId {
        self.intern(
            SYMBOL_COMPLEX_BINARY,
            vec![Ty::I32, Ty::Ptr, Ty::Ptr, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn complex_cmp(&mut self) -> ImportId {
        self.intern(
            SYMBOL_COMPLEX_CMP,
            vec![Ty::I32, Ty::Ptr, Ty::Ptr],
            vec![Ty::I8],
        )
    }
    pub(crate) fn complex_to_text(&mut self) -> ImportId {
        self.intern(SYMBOL_COMPLEX_TO_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }
    pub(crate) fn complex_from_bytes(&mut self) -> ImportId {
        self.intern(
            SYMBOL_COMPLEX_FROM_BYTES,
            vec![Ty::Ptr, Ty::I32, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn complex_to_bytes(&mut self) -> ImportId {
        self.intern(
            SYMBOL_COMPLEX_TO_BYTES,
            vec![Ty::Ptr, Ty::I32, Ty::I32],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn f16_to_bits(&mut self) -> ImportId {
        self.intern(SYMBOL_F16_TO_BITS, vec![Ty::F64], vec![Ty::I64])
    }
    pub(crate) fn f16_from_bits(&mut self) -> ImportId {
        self.intern(SYMBOL_F16_FROM_BITS, vec![Ty::I64], vec![Ty::F64])
    }
    pub(crate) fn param_float_round(&mut self) -> ImportId {
        self.intern(
            SYMBOL_PARAM_FLOAT_ROUND,
            vec![Ty::F64, Ty::I32],
            vec![Ty::F64],
        )
    }
    pub(crate) fn param_float_saturating_round(&mut self) -> ImportId {
        self.intern(
            SYMBOL_PARAM_FLOAT_SATURATING_ROUND,
            vec![Ty::F64, Ty::I32],
            vec![Ty::F64],
        )
    }
    pub(crate) fn param_float_to_bits(&mut self) -> ImportId {
        self.intern(
            SYMBOL_PARAM_FLOAT_TO_BITS,
            vec![Ty::F64, Ty::I32],
            vec![Ty::I64],
        )
    }
    pub(crate) fn param_float_from_bits(&mut self) -> ImportId {
        self.intern(
            SYMBOL_PARAM_FLOAT_FROM_BITS,
            vec![Ty::I64, Ty::I32],
            vec![Ty::F64],
        )
    }
    pub(crate) fn math_f64(&mut self) -> ImportId {
        self.intern(SYMBOL_MATH_F64, vec![Ty::I32, Ty::F64], vec![Ty::F64])
    }
    pub(crate) fn float_atan2(&mut self) -> ImportId {
        self.intern(SYMBOL_FLOAT_ATAN2, vec![Ty::F64, Ty::F64], vec![Ty::F64])
    }
    pub(crate) fn float_hypot(&mut self) -> ImportId {
        self.intern(SYMBOL_FLOAT_HYPOT, vec![Ty::F64, Ty::F64], vec![Ty::F64])
    }
    pub(crate) fn float_sincos(&mut self) -> ImportId {
        self.intern(SYMBOL_FLOAT_SINCOS, vec![Ty::F64, Ty::Ptr], vec![Ty::F64])
    }
    pub(crate) fn float_ldexp(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FLOAT_LDEXP,
            vec![Ty::F64, Ty::I64, Ty::I8, Ty::I32],
            vec![Ty::F64],
        )
    }
    pub(crate) fn float_fma(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FLOAT_FMA,
            vec![Ty::F64, Ty::F64, Ty::F64, Ty::I32],
            vec![Ty::F64],
        )
    }
    pub(crate) fn approx_int(&mut self) -> ImportId {
        self.intern(SYMBOL_APPROX_INT, vec![Ty::I64, Ty::I64], vec![Ty::I8])
    }

    pub(crate) fn interval_new(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INTERVAL_NEW,
            vec![Ty::I64, Ty::I64, Ty::I32],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn interval_new_stepped(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INTERVAL_NEW_STEPPED,
            vec![Ty::I64, Ty::I64, Ty::I32, Ty::I64],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn interval_combine(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INTERVAL_COMBINE,
            vec![Ty::I32, Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn interval_relation(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INTERVAL_RELATION,
            vec![Ty::I32, Ty::Ptr, Ty::Ptr],
            vec![Ty::I8],
        )
    }
    pub(crate) fn interval_query(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INTERVAL_QUERY,
            vec![Ty::I32, Ty::Ptr, Ty::I64],
            vec![Ty::I64],
        )
    }
    pub(crate) fn interval_materialize_array(&mut self) -> ImportId {
        self.intern(
            SYMBOL_INTERVAL_MATERIALIZE_ARRAY,
            vec![Ty::Ptr],
            vec![Ty::Ptr],
        )
    }
    pub(crate) fn interval_text(&mut self) -> ImportId {
        self.intern(SYMBOL_INTERVAL_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }
}

// ---------------------------------------------------------------------------
// Pure type/format helpers
// ---------------------------------------------------------------------------

/// Pack a [`FloatFormat`] into the single `i32` descriptor shared with `runtime/clif`.
pub(crate) fn pack_float_format(format: FloatFormat) -> i32 {
    let signed = i32::from(format.is_signed());
    let exp = i32::from(format.exp_bits());
    let mant = i32::from(format.mant_bits());
    (signed << 16) | (exp << 8) | mant
}

/// Extract the [`DecimalFormat`] of a decimal type (`d64` or `decimal[W, S]`), peeling aliases.
pub(crate) fn decimal_format_of_type(types: &TypeTable, ty_id: TypeId) -> Option<DecimalFormat> {
    match types.get(ty_id) {
        Type::Alias(_, inner) => decimal_format_of_type(types, *inner),
        Type::Primitive(Primitive::Decimal) => Some(DecimalFormat::D64),
        Type::SizedNumeric(_, width) => width.decimal_format(),
        _ => None,
    }
}

/// Extract the [`FloatFormat`] of any binary float type including policy and ranged wrappers.
pub(crate) fn any_float_format(types: &TypeTable, ty_id: TypeId) -> Option<FloatFormat> {
    match types.get(ty_id) {
        Type::Alias(_, inner) => any_float_format(types, *inner),
        Type::Primitive(Primitive::Float) => Some(FloatFormat::F64),
        Type::SizedNumeric(Primitive::Float, width)
        | Type::PolicyFloat(_, width)
        | Type::RangedFloat { width, .. } => width.float_format(),
        _ => None,
    }
}

/// Extract the [`FloatPolicy`] of a float type, if wrapped with one.
pub(crate) fn float_policy_of_type(types: &TypeTable, ty_id: TypeId) -> Option<FloatPolicy> {
    match types.get(ty_id) {
        Type::Alias(_, inner) => float_policy_of_type(types, *inner),
        Type::PolicyFloat(policy, _) | Type::RangedFloat { policy, .. } => Some(*policy),
        _ => None,
    }
}

/// Returns `true` when `handle_kind` belongs to the extended numeric family.
pub(crate) const fn is_numeric_handle(kind: HandleKind) -> bool {
    matches!(
        kind,
        HandleKind::Inf
            | HandleKind::Decimal
            | HandleKind::Rational
            | HandleKind::Complex
            | HandleKind::Interval
    )
}

fn i64_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::I64,
        policy: ScalarPolicy::TrappingSigned,
        bit_width: 64,
    }
}

fn bool_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::I8,
        policy: ScalarPolicy::Bool,
        bit_width: 1,
    }
}

fn f64_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::F64,
        policy: ScalarPolicy::Float,
        bit_width: 64,
    }
}

fn cmp_op_for_mir(op: MirBinOp) -> Option<CmpOp> {
    match op {
        MirBinOp::Eq => Some(CmpOp::Eq),
        MirBinOp::NotEq => Some(CmpOp::Ne),
        MirBinOp::Lt => Some(CmpOp::SLt),
        MirBinOp::LtEq => Some(CmpOp::SLe),
        MirBinOp::Gt => Some(CmpOp::SGt),
        MirBinOp::GtEq => Some(CmpOp::SGe),
        _ => None,
    }
}

fn flip_cmp(op: MirBinOp) -> MirBinOp {
    match op {
        MirBinOp::Lt => MirBinOp::Gt,
        MirBinOp::Gt => MirBinOp::Lt,
        MirBinOp::LtEq => MirBinOp::GtEq,
        MirBinOp::GtEq => MirBinOp::LtEq,
        other => other,
    }
}

fn inf_bin_code(op: MirBinOp) -> Option<i32> {
    match op {
        MirBinOp::Add => Some(0),
        MirBinOp::Sub => Some(1),
        MirBinOp::Mul => Some(2),
        MirBinOp::Div => Some(3),
        MirBinOp::Mod => Some(4),
        MirBinOp::BitAnd => Some(5),
        MirBinOp::BitOr => Some(6),
        MirBinOp::BitXor => Some(7),
        _ => None,
    }
}

fn dec_bin_code(op: MirBinOp) -> Option<i32> {
    match op {
        MirBinOp::Add => Some(0),
        MirBinOp::Sub => Some(1),
        MirBinOp::Mul => Some(2),
        MirBinOp::Div => Some(3),
        MirBinOp::Mod => Some(4),
        _ => None,
    }
}

fn rational_bin_code(op: MirBinOp) -> Option<i32> {
    match op {
        MirBinOp::Add => Some(0),
        MirBinOp::Sub => Some(1),
        MirBinOp::Mul => Some(2),
        MirBinOp::Div => Some(3),
        _ => None,
    }
}

fn complex_bin_code(op: MirBinOp) -> Option<i32> {
    match op {
        MirBinOp::Add => Some(0),
        MirBinOp::Sub => Some(1),
        MirBinOp::Mul => Some(2),
        MirBinOp::Div => Some(3),
        _ => None,
    }
}

fn decimal_rounding_code(op: MirCollectionOp) -> Option<i32> {
    match op {
        MirCollectionOp::Floor => Some(0),
        MirCollectionOp::Ceiling => Some(1),
        MirCollectionOp::Round => Some(2),
        MirCollectionOp::Truncate => Some(3),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Constants, operand coercion, unary/binary lowering
// ---------------------------------------------------------------------------

impl FnLowerer<'_> {
    fn emit_text_ptr(&mut self, insts: &mut Vec<Inst>, text: &str) -> ValId {
        let data_id = self.data.intern_text(text);
        self.emit_data_addr(insts, data_id)
    }

    fn emit_parse_status_trap(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        trap_kind: TrapKind,
    ) {
        let imp = self.imports.numeric_parse_status();
        let status = self.call_rt_import_val(&mut cursor.insts, imp, &[], Ty::I32);
        let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
        if trap_kind == TrapKind::ConversionFailed {
            self.emit_conversion_status_trap_branch(cursor, completed, failed, status);
        } else {
            self.emit_trap_branch(cursor, completed, failed, trap_kind);
        }
    }

    fn emit_parse_status_failed(&mut self, insts: &mut Vec<Inst>) -> ValId {
        let imp = self.imports.numeric_parse_status();
        let status = self.call_rt_import_val(insts, imp, &[], Ty::I32);
        let zero = self.emit_const(insts, Constant::I32(0));
        self.emit_cmp(insts, CmpOp::Ne, status, zero)
    }

    /// Resolve a conversion's rounding-mode hint (`floor`/`ceil`/`half_even`/`trunc`).
    /// Mode codes match the runtime ABI: 0 floor, 1 ceil, 2 half-even, 3 toward zero.
    fn conversion_rounding_mode(&self, conv: &MirConversion, default: i32) -> i32 {
        let Some(interner) = self.interner else {
            return default;
        };
        conv.params
            .iter()
            .find_map(|param| match interner.resolve(*param) {
                "floor" => Some(0),
                "ceil" => Some(1),
                "half_even" => Some(2),
                "trunc" => Some(3),
                _ => None,
            })
            .unwrap_or(default)
    }

    /// Resolve a conversion's radix hint (`hex`/`bin`/`oct`); defaults to decimal (`10`).
    fn conversion_radix_hint(&self, conv: &MirConversion) -> i32 {
        let Some(interner) = self.interner else {
            return 10;
        };
        conv.params
            .iter()
            .find_map(|param| match interner.resolve(*param) {
                "hex" => Some(16),
                "bin" => Some(2),
                "oct" => Some(8),
                _ => None,
            })
            .unwrap_or(10)
    }

    /// Coerce a scalar or `Inf` value into `HandleKind::{Inf, Decimal, Rational}`.
    pub(crate) fn try_coerce_to_numeric_handle(
        &mut self,
        val: &LoweredValue,
        dst_kind: HandleKind,
        insts: &mut Vec<Inst>,
    ) -> Result<Option<ValId>, LowerError> {
        match (dst_kind, val) {
            (HandleKind::Inf, LoweredValue::Scalar(v, info)) if !info.ty.is_float() => Ok(Some(
                self.coerce_to_inf(LoweredValue::Scalar(*v, *info), insts)?,
            )),
            (HandleKind::Decimal, LoweredValue::Scalar(v, info)) => Ok(Some(self.coerce_to_dec(
                LoweredValue::Scalar(*v, *info),
                false,
                insts,
            )?)),
            (
                HandleKind::Decimal,
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
            ) => Ok(Some(self.coerce_to_dec(
                LoweredValue::Handle {
                    ptr: *ptr,
                    kind: HandleKind::Inf,
                },
                false,
                insts,
            )?)),
            (HandleKind::Rational, LoweredValue::Scalar(v, info)) if !info.ty.is_float() => Ok(
                Some(self.coerce_to_rational(LoweredValue::Scalar(*v, *info), insts)?),
            ),
            (
                HandleKind::Rational,
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
            ) => Ok(Some(self.coerce_to_rational(
                LoweredValue::Handle {
                    ptr: *ptr,
                    kind: HandleKind::Inf,
                },
                insts,
            )?)),
            _ => Ok(None),
        }
    }

    /// Lower a mutable complex component write (`z.re ← v` / `z.im ← v`).
    pub(crate) fn try_write_complex_part(
        &mut self,
        place: &MirPlace,
        val: &LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let [MirProjection::ComplexPart(part)] = place.projections.as_slice() else {
            return Ok(false);
        };
        let LoweredValue::Scalar(new_v, new_info) = val else {
            return Err(refuse("place-projection-complex-part", &self.name));
        };
        let base = MirPlace {
            base: place.base.clone(),
            projections: Vec::new(),
        };
        let resolved = self.resolve_place_typed(&base, cursor, completed)?;
        let LoweredValue::Handle {
            ptr: old_ptr,
            kind: HandleKind::Complex,
        } = self.read_resolved_place(resolved.clone(), cursor)
        else {
            return Err(refuse("place-projection-complex-part", &self.name));
        };
        let new_f64 = self.widen_scalar(&mut cursor.insts, *new_v, *new_info, Ty::F64);
        let (re, im) = match part {
            MirComplexPart::Real => {
                let im_imp = self.imports.complex_im();
                let old_im =
                    self.call_rt_import_val(&mut cursor.insts, im_imp, &[old_ptr], Ty::F64);
                (new_f64, old_im)
            }
            MirComplexPart::Imag => {
                let re_imp = self.imports.complex_re();
                let old_re =
                    self.call_rt_import_val(&mut cursor.insts, re_imp, &[old_ptr], Ty::F64);
                (old_re, new_f64)
            }
        };
        let ty_opt = match base.base {
            radix_mir::MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
            radix_mir::MirPlaceBase::Temp(id) => self.temp_tys.get(&id).copied(),
        };
        let fmt = ty_opt
            .and_then(|t| self.types.complex_float_format(t))
            .unwrap_or(FloatFormat::F64);
        let pf = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
        let new_imp = self.imports.complex_new();
        let updated = self.call_rt_import_val(&mut cursor.insts, new_imp, &[re, im, pf], Ty::Ptr);
        self.write_resolved_place(
            resolved,
            LoweredValue::Handle {
                ptr: updated,
                kind: HandleKind::Complex,
            },
            cursor,
            completed,
        )?;
        Ok(true)
    }

    /// Lower `MirConstant::{Magnus, Decimal, Rational}` into an arena-owned handle.
    pub(crate) fn try_lower_numeric_constant(
        &mut self,
        c: &MirConstant,
        insts: &mut Vec<Inst>,
    ) -> Option<LoweredValue> {
        match c {
            MirConstant::Magnus(digits) => {
                let text_ptr = self.emit_text_ptr(insts, digits);
                let imp = self.imports.inf_digits();
                let ptr = self.call_rt_import_val(insts, imp, &[text_ptr], Ty::Ptr);
                Some(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                })
            }
            MirConstant::Decimal { carrier, scale, .. } => {
                let c_val = self.emit_const(insts, Constant::I64(*carrier));
                let s_val = self.emit_const(insts, Constant::I32(i32::from(*scale)));
                let imp = self.imports.dec_stored_scaled();
                let ptr = self.call_rt_import_val(insts, imp, &[c_val, s_val], Ty::Ptr);
                Some(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                })
            }
            MirConstant::Rational {
                numerator,
                denominator,
            } => {
                let n_ptr = self.emit_text_ptr(insts, numerator);
                let d_ptr = self.emit_text_ptr(insts, denominator);
                let imp = self.imports.rational_from_texts();
                let ptr = self.call_rt_import_val(insts, imp, &[n_ptr, d_ptr], Ty::Ptr);
                Some(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Rational,
                })
            }
            _ => None,
        }
    }

    /// Materialize an `inf` handle from a lowered value (`Inf`, scalar int/wide).
    pub(crate) fn coerce_to_inf(
        &mut self,
        val: LoweredValue,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Inf,
            } => Ok(ptr),
            LoweredValue::Scalar(v, info) if info.ty == Ty::I128 => {
                let (lo, hi) = self.split_wide_to_i64_pair(insts, v, info);
                let imp = self.imports.inf_wide();
                Ok(self.call_rt_import_val(insts, imp, &[lo, hi], Ty::Ptr))
            }
            LoweredValue::Scalar(v, info) if info.is_unsigned() && info.bit_width >= 64 => {
                let lo = self.widen_scalar(insts, v, info, Ty::I64);
                let hi = self.emit_const(insts, Constant::I64(0));
                let imp = self.imports.inf_wide();
                Ok(self.call_rt_import_val(insts, imp, &[lo, hi], Ty::Ptr))
            }
            LoweredValue::Scalar(v, info) if !info.ty.is_float() => {
                let v64 = self.widen_scalar(insts, v, info, Ty::I64);
                let imp = self.imports.inf_int();
                Ok(self.call_rt_import_val(insts, imp, &[v64], Ty::Ptr))
            }
            _ => Err(refuse("inf-operand-coerce", &self.name)),
        }
    }

    /// Materialize a `decimal` handle from a lowered value (`Decimal`, `Inf`, int, or float).
    pub(crate) fn coerce_to_dec(
        &mut self,
        val: LoweredValue,
        carrier_literal: bool,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Decimal,
            } => Ok(ptr),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Inf,
            } => {
                let txt_imp = self.imports.inf_text();
                let txt = self.call_rt_import_val(insts, txt_imp, &[ptr], Ty::Ptr);
                let dec_imp = self.imports.dec_from_text();
                Ok(self.call_rt_import_val(insts, dec_imp, &[txt], Ty::Ptr))
            }
            LoweredValue::Scalar(v, info) if info.ty.is_float() => {
                let v64 = self.widen_scalar(insts, v, info, Ty::F64);
                let imp = self.imports.dec_from_float();
                Ok(self.call_rt_import_val(insts, imp, &[v64], Ty::Ptr))
            }
            LoweredValue::Scalar(v, info) => {
                let v64 = self.widen_scalar(insts, v, info, Ty::I64);
                let imp = if carrier_literal {
                    self.imports.dec_stored()
                } else {
                    self.imports.dec_int()
                };
                Ok(self.call_rt_import_val(insts, imp, &[v64], Ty::Ptr))
            }
            _ => Err(refuse("decimal-operand-coerce", &self.name)),
        }
    }

    /// Materialize a `rational` handle from a lowered value (`Rational`, `Inf`, or scalar int).
    pub(crate) fn coerce_to_rational(
        &mut self,
        val: LoweredValue,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Rational,
            } => Ok(ptr),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Inf,
            } => {
                let imp = self.imports.rational_from_inf();
                Ok(self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr))
            }
            LoweredValue::Scalar(v, info) if !info.ty.is_float() => {
                let inf = self.coerce_to_inf(LoweredValue::Scalar(v, info), insts)?;
                let imp = self.imports.rational_from_inf();
                Ok(self.call_rt_import_val(insts, imp, &[inf], Ty::Ptr))
            }
            _ => Err(refuse("rational-operand-coerce", &self.name)),
        }
    }

    /// Lower unary operations (`Neg`, `BitNot`) producing a numeric handle.
    pub(crate) fn lower_numeric_handle_unary(
        &mut self,
        op: MirUnOp,
        operand: &MirOperand,
        dst_kind: HandleKind,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let hint = ValueRepr::Handle(dst_kind);
        let src = self.lower_typed_operand(operand, cursor, completed, Some(&hint))?;
        match (dst_kind, op) {
            (HandleKind::Inf, MirUnOp::Neg) => {
                let ptr = self.coerce_to_inf(src, &mut cursor.insts)?;
                let imp = self.imports.inf_neg();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Inf,
                })
            }
            (HandleKind::Inf, MirUnOp::BitNot) => {
                let ptr = self.coerce_to_inf(src, &mut cursor.insts)?;
                let neg_imp = self.imports.inf_neg();
                let neg = self.call_rt_import_val(&mut cursor.insts, neg_imp, &[ptr], Ty::Ptr);
                let one_raw = self.emit_const(&mut cursor.insts, Constant::I64(1));
                let inf_int_imp = self.imports.inf_int();
                let one =
                    self.call_rt_import_val(&mut cursor.insts, inf_int_imp, &[one_raw], Ty::Ptr);
                let sub_code = self.emit_const(&mut cursor.insts, Constant::I32(1));
                let bin_imp = self.imports.inf_binary();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    bin_imp,
                    &[neg, one, sub_code],
                    Ty::Ptr,
                );
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Inf,
                })
            }
            (HandleKind::Decimal, MirUnOp::Neg) => {
                let ptr = self.coerce_to_dec(src, false, &mut cursor.insts)?;
                let imp = self.imports.dec_neg();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Decimal,
                })
            }
            (HandleKind::Rational, MirUnOp::Neg) => {
                let ptr = self.coerce_to_rational(src, &mut cursor.insts)?;
                let code = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let imp = self.imports.rational_unary();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[code, ptr], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Rational,
                })
            }
            (HandleKind::Complex, MirUnOp::Neg) => {
                let LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Complex,
                } = src
                else {
                    return Err(refuse("complex-unary-operand", &self.name));
                };
                let fmt_val = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(pack_float_format(FloatFormat::F64)),
                );
                let code = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let imp = self.imports.complex_unary();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[code, ptr, fmt_val], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Complex,
                })
            }
            _ => Err(refuse("numeric-handle-unary", &self.name)),
        }
    }

    /// Lower `MirUnOp::F16Round` through `faber-rt-v1` IEEE `f16` bit-pattern round-trip.
    pub(crate) fn lower_f16_round(
        &mut self,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> (ValId, ScalarInfo) {
        let f64_val = self.widen_scalar(&mut cursor.insts, src, src_info, Ty::F64);
        let to_bits = self.imports.f16_to_bits();
        let bits = self.call_rt_import_val(&mut cursor.insts, to_bits, &[f64_val], Ty::I64);
        let from_bits = self.imports.f16_from_bits();
        let rounded = self.call_rt_import_val(&mut cursor.insts, from_bits, &[bits], Ty::F64);
        let out = self.finish_scalar_to_dst(cursor, completed, rounded, f64_info(), dst_info);
        (out, dst_info)
    }

    /// Lower a binary op returning an extended numeric handle (`Inf`, `Decimal`, `Rational`, `Complex`).
    pub(crate) fn lower_numeric_handle_binary(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_kind: HandleKind,
        dst_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let base_op = op.without_word_route();
        let hint = ValueRepr::Handle(dst_kind);
        let lhs = self.lower_typed_operand(lhs_op, cursor, completed, Some(&hint))?;
        let rhs = self.lower_typed_operand(rhs_op, cursor, completed, Some(&hint))?;
        match dst_kind {
            HandleKind::Inf => {
                let a = self.coerce_to_inf(lhs, &mut cursor.insts)?;
                let b = self.coerce_to_inf(rhs, &mut cursor.insts)?;
                let out = if matches!(base_op, MirBinOp::Shl | MirBinOp::Shr) {
                    let dir = self.emit_const(
                        &mut cursor.insts,
                        Constant::I32(i32::from(matches!(base_op, MirBinOp::Shr))),
                    );
                    let imp = self.imports.inf_shift();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[a, b, dir], Ty::Ptr)
                } else {
                    let Some(code) = inf_bin_code(base_op) else {
                        return Err(refuse("inf-binary-op", &self.name));
                    };
                    let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                    let imp = self.imports.inf_binary();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[a, b, code_val], Ty::Ptr)
                };
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Inf,
                })
            }
            HandleKind::Decimal => {
                let Some(code) = dec_bin_code(base_op) else {
                    return Err(refuse("decimal-binary-op", &self.name));
                };
                let a = self.coerce_to_dec(lhs, false, &mut cursor.insts)?;
                let b = self.coerce_to_dec(rhs, false, &mut cursor.insts)?;
                let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                let imp = self.imports.dec_binary();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[a, b, code_val], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Decimal,
                })
            }
            HandleKind::Rational => {
                let Some(code) = rational_bin_code(base_op) else {
                    return Err(refuse("rational-binary-op", &self.name));
                };
                let a = self.coerce_to_rational(lhs, &mut cursor.insts)?;
                let b = self.coerce_to_rational(rhs, &mut cursor.insts)?;
                let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                let imp = self.imports.rational_binary();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[code_val, a, b], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Rational,
                })
            }
            HandleKind::Complex => {
                let Some(code) = complex_bin_code(base_op) else {
                    return Err(refuse("complex-binary-op", &self.name));
                };
                let (
                    LoweredValue::Handle {
                        ptr: a,
                        kind: HandleKind::Complex,
                    },
                    LoweredValue::Handle {
                        ptr: b,
                        kind: HandleKind::Complex,
                    },
                ) = (lhs, rhs)
                else {
                    return Err(refuse("complex-binary-operand", &self.name));
                };
                let fmt = self
                    .types
                    .complex_float_format(dst_ty.semantic_id())
                    .unwrap_or(FloatFormat::F64);
                let fmt_val =
                    self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                let imp = self.imports.complex_binary();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[code_val, a, b, fmt_val],
                    Ty::Ptr,
                );
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Complex,
                })
            }
            _ => Err(refuse("numeric-handle-binary", &self.name)),
        }
    }

    /// Lower comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, `≈`, `≉`) involving extended numeric handles.
    pub(crate) fn try_lower_numeric_compare(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<(ValId, ScalarInfo)>, LowerError> {
        let base_op = op.without_word_route();
        let is_eq_or_ord = matches!(
            base_op,
            MirBinOp::Eq
                | MirBinOp::NotEq
                | MirBinOp::Lt
                | MirBinOp::LtEq
                | MirBinOp::Gt
                | MirBinOp::GtEq
        );
        if !is_eq_or_ord {
            return Ok(None);
        }
        let lhs_repr = self.peek_operand_repr(lhs_op, &cursor.block_vals);
        let rhs_repr = self.peek_operand_repr(rhs_op, &cursor.block_vals);
        let has_numeric_handle = matches!(
            lhs_repr.as_ref(),
            Some(ValueRepr::Handle(k)) if is_numeric_handle(*k)
        ) || matches!(
            rhs_repr.as_ref(),
            Some(ValueRepr::Handle(k)) if is_numeric_handle(*k)
        );
        if !has_numeric_handle {
            return Ok(None);
        }

        let lhs = self.lower_typed_operand(lhs_op, cursor, completed, None)?;
        let rhs = self.lower_typed_operand(rhs_op, cursor, completed, None)?;

        let bool_val = match (&lhs, &rhs) {
            // Complex comparisons
            (
                LoweredValue::Handle {
                    ptr: a,
                    kind: HandleKind::Complex,
                },
                LoweredValue::Handle {
                    ptr: b,
                    kind: HandleKind::Complex,
                },
            ) => {
                let code = match base_op {
                    MirBinOp::Eq => 0,
                    MirBinOp::NotEq => 1,
                    _ => return Err(refuse("complex-compare-op", &self.name)),
                };
                let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                let imp = self.imports.complex_cmp();
                self.call_rt_import_val(&mut cursor.insts, imp, &[code_val, *a, *b], Ty::I8)
            }
            // Inf vs Decimal
            (
                LoweredValue::Handle {
                    ptr: i,
                    kind: HandleKind::Inf,
                },
                LoweredValue::Handle {
                    ptr: d,
                    kind: HandleKind::Decimal,
                },
            ) => {
                let imp = self.imports.inf_dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[*i, *d], Ty::I32);
                self.cmp_order_result(base_op, ord, cursor)?
            }
            (
                LoweredValue::Handle {
                    ptr: d,
                    kind: HandleKind::Decimal,
                },
                LoweredValue::Handle {
                    ptr: i,
                    kind: HandleKind::Inf,
                },
            ) => {
                let imp = self.imports.inf_dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[*i, *d], Ty::I32);
                self.cmp_order_result(flip_cmp(base_op), ord, cursor)?
            }
            // Inf vs Float
            (
                LoweredValue::Handle {
                    ptr: i,
                    kind: HandleKind::Inf,
                },
                LoweredValue::Scalar(f, finfo),
            ) if finfo.ty.is_float() => {
                let f64_val = self.widen_scalar(&mut cursor.insts, *f, *finfo, Ty::F64);
                let imp = self.imports.inf_float_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[*i, f64_val], Ty::I32);
                self.cmp_order_result_unordered(base_op, ord, cursor)?
            }
            (
                LoweredValue::Scalar(f, finfo),
                LoweredValue::Handle {
                    ptr: i,
                    kind: HandleKind::Inf,
                },
            ) if finfo.ty.is_float() => {
                let f64_val = self.widen_scalar(&mut cursor.insts, *f, *finfo, Ty::F64);
                let imp = self.imports.inf_float_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[*i, f64_val], Ty::I32);
                self.cmp_order_result_unordered(flip_cmp(base_op), ord, cursor)?
            }
            // Decimal vs Float
            (
                LoweredValue::Handle {
                    ptr: d,
                    kind: HandleKind::Decimal,
                },
                LoweredValue::Scalar(f, finfo),
            ) if finfo.ty.is_float() => {
                let f64_val = self.widen_scalar(&mut cursor.insts, *f, *finfo, Ty::F64);
                let imp = self.imports.dec_float_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[*d, f64_val], Ty::I32);
                self.cmp_order_result_unordered(base_op, ord, cursor)?
            }
            (
                LoweredValue::Scalar(f, finfo),
                LoweredValue::Handle {
                    ptr: d,
                    kind: HandleKind::Decimal,
                },
            ) if finfo.ty.is_float() => {
                let f64_val = self.widen_scalar(&mut cursor.insts, *f, *finfo, Ty::F64);
                let imp = self.imports.dec_float_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[*d, f64_val], Ty::I32);
                self.cmp_order_result_unordered(flip_cmp(base_op), ord, cursor)?
            }
            // Rational comparisons
            (
                LoweredValue::Handle {
                    kind: HandleKind::Rational,
                    ..
                },
                _,
            )
            | (
                _,
                LoweredValue::Handle {
                    kind: HandleKind::Rational,
                    ..
                },
            ) => {
                let a = self.coerce_to_rational(lhs, &mut cursor.insts)?;
                let b = self.coerce_to_rational(rhs, &mut cursor.insts)?;
                let imp = self.imports.rational_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[a, b], Ty::I32);
                self.cmp_order_result(base_op, ord, cursor)?
            }
            // Wide integer peer beside Decimal: lift via `inf` for exact comparison beyond `i64`.
            (
                LoweredValue::Handle {
                    ptr: d,
                    kind: HandleKind::Decimal,
                },
                LoweredValue::Scalar(s, sinfo),
            ) if !sinfo.ty.is_float()
                && (sinfo.ty == Ty::I128 || (sinfo.is_unsigned() && sinfo.bit_width >= 64)) =>
            {
                let i = self.coerce_to_inf(LoweredValue::Scalar(*s, *sinfo), &mut cursor.insts)?;
                let imp = self.imports.inf_dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[i, *d], Ty::I32);
                self.cmp_order_result(flip_cmp(base_op), ord, cursor)?
            }
            (
                LoweredValue::Scalar(s, sinfo),
                LoweredValue::Handle {
                    ptr: d,
                    kind: HandleKind::Decimal,
                },
            ) if !sinfo.ty.is_float()
                && (sinfo.ty == Ty::I128 || (sinfo.is_unsigned() && sinfo.bit_width >= 64)) =>
            {
                let i = self.coerce_to_inf(LoweredValue::Scalar(*s, *sinfo), &mut cursor.insts)?;
                let imp = self.imports.inf_dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[i, *d], Ty::I32);
                self.cmp_order_result(base_op, ord, cursor)?
            }
            // Decimal comparisons
            (
                LoweredValue::Handle {
                    kind: HandleKind::Decimal,
                    ..
                },
                _,
            )
            | (
                _,
                LoweredValue::Handle {
                    kind: HandleKind::Decimal,
                    ..
                },
            ) => {
                let a = self.coerce_to_dec(lhs, false, &mut cursor.insts)?;
                let b = self.coerce_to_dec(rhs, false, &mut cursor.insts)?;
                let imp = self.imports.dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[a, b], Ty::I32);
                self.cmp_order_result(base_op, ord, cursor)?
            }
            // Inf comparisons
            (
                LoweredValue::Handle {
                    kind: HandleKind::Inf,
                    ..
                },
                _,
            )
            | (
                _,
                LoweredValue::Handle {
                    kind: HandleKind::Inf,
                    ..
                },
            ) => {
                let a = self.coerce_to_inf(lhs, &mut cursor.insts)?;
                let b = self.coerce_to_inf(rhs, &mut cursor.insts)?;
                let imp = self.imports.inf_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[a, b], Ty::I32);
                self.cmp_order_result(base_op, ord, cursor)?
            }
            _ => return Ok(None),
        };
        let out = self.finish_scalar_to_dst(cursor, completed, bool_val, bool_info(), dst_info);
        Ok(Some((out, dst_info)))
    }

    fn cmp_order_result(
        &mut self,
        op: MirBinOp,
        ord: ValId,
        cursor: &mut BlockCursor,
    ) -> Result<ValId, LowerError> {
        let Some(cc) = cmp_op_for_mir(op) else {
            return Err(refuse("numeric-compare-op", &self.name));
        };
        let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
        Ok(self.emit_cmp(&mut cursor.insts, cc, ord, zero))
    }

    fn cmp_order_result_unordered(
        &mut self,
        op: MirBinOp,
        ord: ValId,
        cursor: &mut BlockCursor,
    ) -> Result<ValId, LowerError> {
        let two = self.emit_const(&mut cursor.insts, Constant::I32(2));
        let is_nan = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, two);
        if matches!(op, MirBinOp::NotEq) {
            let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
            let ne = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, ord, zero);
            return Ok(self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, is_nan, ne));
        }
        let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
        let ordered = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, is_nan, one);
        let cmp = self.cmp_order_result(op, ord, cursor)?;
        Ok(self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, ordered, cmp))
    }

    // -----------------------------------------------------------------------
    // Complex intrinsic, construction, and projection
    // -----------------------------------------------------------------------

    /// Lower `MirIntrinsic::Complex(op)` through `faber-rt-v1`.
    pub(crate) fn lower_complex_intrinsic(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirComplexOp,
        return_ty: MirType,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let fmt = self
            .types
            .complex_float_format(return_ty.semantic_id())
            .or_else(|| self.types.binary_float_format(return_ty.semantic_id()))
            .unwrap_or(FloatFormat::F64);
        let fmt_val = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));

        let out = match op {
            MirComplexOp::Neg
            | MirComplexOp::Conj
            | MirComplexOp::Exp
            | MirComplexOp::Ln
            | MirComplexOp::Sqrt
            | MirComplexOp::Sin
            | MirComplexOp::Cos => {
                let [arg] = args else {
                    return Err(refuse("complex-unary-arity", &self.name));
                };
                let LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Complex,
                } = self.lower_typed_operand(
                    arg,
                    cursor,
                    completed,
                    Some(&ValueRepr::Handle(HandleKind::Complex)),
                )?
                else {
                    return Err(refuse("complex-unary-operand", &self.name));
                };
                let code = match op {
                    MirComplexOp::Neg => 0,
                    MirComplexOp::Conj => 1,
                    MirComplexOp::Exp => 2,
                    MirComplexOp::Ln => 3,
                    MirComplexOp::Sqrt => 4,
                    MirComplexOp::Sin => 5,
                    MirComplexOp::Cos => 6,
                    _ => return Err(refuse("runtime-call-complex", &self.name)),
                };
                let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                let imp = self.imports.complex_unary();
                let res = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[code_val, ptr, fmt_val],
                    Ty::Ptr,
                );
                LoweredValue::Handle {
                    ptr: res,
                    kind: HandleKind::Complex,
                }
            }
            MirComplexOp::Abs => {
                let [arg] = args else {
                    return Err(refuse("complex-abs-arity", &self.name));
                };
                let LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Complex,
                } = self.lower_typed_operand(
                    arg,
                    cursor,
                    completed,
                    Some(&ValueRepr::Handle(HandleKind::Complex)),
                )?
                else {
                    return Err(refuse("complex-abs-operand", &self.name));
                };
                let imp = self.imports.complex_abs();
                let val = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, fmt_val], Ty::F64);
                LoweredValue::Scalar(val, f64_info())
            }
            MirComplexOp::Add | MirComplexOp::Sub | MirComplexOp::Mul | MirComplexOp::Div => {
                let [lhs_arg, rhs_arg] = args else {
                    return Err(refuse("complex-binary-arity", &self.name));
                };
                let hint = ValueRepr::Handle(HandleKind::Complex);
                let (
                    LoweredValue::Handle {
                        ptr: a,
                        kind: HandleKind::Complex,
                    },
                    LoweredValue::Handle {
                        ptr: b,
                        kind: HandleKind::Complex,
                    },
                ) = (
                    self.lower_typed_operand(lhs_arg, cursor, completed, Some(&hint))?,
                    self.lower_typed_operand(rhs_arg, cursor, completed, Some(&hint))?,
                )
                else {
                    return Err(refuse("complex-binary-operand", &self.name));
                };
                let code = match op {
                    MirComplexOp::Add => 0,
                    MirComplexOp::Sub => 1,
                    MirComplexOp::Mul => 2,
                    MirComplexOp::Div => 3,
                    _ => return Err(refuse("runtime-call-complex", &self.name)),
                };
                let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                let imp = self.imports.complex_binary();
                let res = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[code_val, a, b, fmt_val],
                    Ty::Ptr,
                );
                LoweredValue::Handle {
                    ptr: res,
                    kind: HandleKind::Complex,
                }
            }
            MirComplexOp::Eq
            | MirComplexOp::Ne
            | MirComplexOp::ApproxEq
            | MirComplexOp::ApproxNe => {
                let [lhs_arg, rhs_arg] = args else {
                    return Err(refuse("complex-cmp-arity", &self.name));
                };
                let hint = ValueRepr::Handle(HandleKind::Complex);
                let (
                    LoweredValue::Handle {
                        ptr: a,
                        kind: HandleKind::Complex,
                    },
                    LoweredValue::Handle {
                        ptr: b,
                        kind: HandleKind::Complex,
                    },
                ) = (
                    self.lower_typed_operand(lhs_arg, cursor, completed, Some(&hint))?,
                    self.lower_typed_operand(rhs_arg, cursor, completed, Some(&hint))?,
                )
                else {
                    return Err(refuse("complex-cmp-operand", &self.name));
                };
                let code = match op {
                    MirComplexOp::Eq => 0,
                    MirComplexOp::Ne => 1,
                    MirComplexOp::ApproxEq => 2,
                    MirComplexOp::ApproxNe => 3,
                    _ => return Err(refuse("runtime-call-complex", &self.name)),
                };
                let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                let imp = self.imports.complex_cmp();
                let val =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[code_val, a, b], Ty::I8);
                LoweredValue::Scalar(val, bool_info())
            }
        };

        if let Some(dest) = destination {
            let resolved = self.resolve_place_typed(dest, cursor, completed)?;
            self.write_resolved_place(resolved, out, cursor, completed)?;
        }
        Ok(())
    }

    /// Lower `MirAggregateKind::Complex` construction (`{ re, im }` or ordered `[re, im]`).
    pub(crate) fn lower_complex_construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (re_op, im_op) = match &aggregate.fields {
            MirAggregateFields::Ordered(items) => match items.as_slice() {
                [MirAggregateItem::Operand(re), MirAggregateItem::Operand(im)] => (re, im),
                _ => return Err(refuse("aggregate-construct-complex", &self.name)),
            },
            MirAggregateFields::Named(named) => {
                let Some(interner) = self.interner else {
                    return Err(refuse("aggregate-construct-complex", &self.name));
                };
                let mut re = None;
                let mut im = None;
                for field in named {
                    match interner.resolve(field.name) {
                        "re" | "realis" => re = Some(&field.value),
                        "im" | "imaginaria" => im = Some(&field.value),
                        _ => {}
                    }
                }
                match (re, im) {
                    (Some(r), Some(i)) => (r, i),
                    _ => return Err(refuse("aggregate-construct-complex", &self.name)),
                }
            }
            MirAggregateFields::Keyed(_) => {
                return Err(refuse("aggregate-construct-complex", &self.name));
            }
        };
        let (re, re_info) =
            self.lower_scalar_operand(re_op, cursor, completed, Some(f64_info()))?;
        let (im, im_info) =
            self.lower_scalar_operand(im_op, cursor, completed, Some(f64_info()))?;
        let re64 = self.widen_scalar(&mut cursor.insts, re, re_info, Ty::F64);
        let im64 = self.widen_scalar(&mut cursor.insts, im, im_info, Ty::F64);
        let fmt = self
            .types
            .complex_float_format(aggregate.ty.semantic_id())
            .unwrap_or(FloatFormat::F64);
        let fmt_val = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
        let imp = self.imports.complex_new();
        let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[re64, im64, fmt_val], Ty::Ptr);
        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Complex,
            },
            cursor,
            completed,
        )
    }

    /// Lower `MirProjection::ComplexPart(part)` (`z.re` / `z.im`).
    pub(crate) fn lower_complex_part_read(
        &mut self,
        ptr: ValId,
        part: MirComplexPart,
        cursor: &mut BlockCursor,
    ) -> LoweredValue {
        let imp = match part {
            MirComplexPart::Real => self.imports.complex_re(),
            MirComplexPart::Imag => self.imports.complex_im(),
        };
        let val = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::F64);
        LoweredValue::Scalar(val, f64_info())
    }

    // -----------------------------------------------------------------------
    // Interval construction and collection ops
    // -----------------------------------------------------------------------

    /// Lower `MirAggregateKind::Interval { inclusive }`.
    pub(crate) fn lower_interval_construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        inclusive: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(refuse("aggregate-construct-interval", &self.name));
        };
        let (start_op, end_op, step_op) = match items.as_slice() {
            [MirAggregateItem::Operand(s), MirAggregateItem::Operand(e)] => (s, e, None),
            [
                MirAggregateItem::Operand(s),
                MirAggregateItem::Operand(e),
                MirAggregateItem::Operand(st),
            ] => (s, e, Some(st)),
            _ => return Err(refuse("aggregate-construct-interval", &self.name)),
        };
        let bound_hint = if matches!(
            self.types.get(peel_aliases(self.mir_ctx, aggregate.ty.semantic_id()).unwrap_or(aggregate.ty.semantic_id())),
            Type::Range(b, _) if matches!(
                self.types.get(peel_aliases(self.mir_ctx, *b).unwrap_or(*b)),
                Type::Primitive(Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
                    | Type::ModularWord(NumericWidth::U64)
                    | Type::SaturatingWord(NumericWidth::U64)
            )
        ) {
            Some(ScalarInfo {
                ty: Ty::I64,
                policy: ScalarPolicy::TrappingUnsigned,
                bit_width: 64,
            })
        } else {
            None
        };
        let (s, s_info) = self.lower_scalar_operand(start_op, cursor, completed, bound_hint)?;
        let (e, e_info) = self.lower_scalar_operand(end_op, cursor, completed, bound_hint)?;
        let s64 = self.widen_scalar(&mut cursor.insts, s, s_info, Ty::I64);
        let e64 = self.widen_scalar(&mut cursor.insts, e, e_info, Ty::I64);
        let inc = self.emit_const(&mut cursor.insts, Constant::I32(i32::from(inclusive)));
        let ptr = if let Some(st_op) = step_op {
            let (st, st_info) =
                self.lower_scalar_operand(st_op, cursor, completed, Some(i64_info()))?;
            let st64 = self.widen_scalar(&mut cursor.insts, st, st_info, Ty::I64);
            let imp = self.imports.interval_new_stepped();
            self.call_rt_import_val(&mut cursor.insts, imp, &[s64, e64, inc, st64], Ty::Ptr)
        } else {
            let imp = self.imports.interval_new();
            self.call_rt_import_val(&mut cursor.insts, imp, &[s64, e64, inc], Ty::Ptr)
        };
        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Interval,
            },
            cursor,
            completed,
        )
    }

    /// Lower extended numeric `MirCollectionOp` calls (interval, decimal, and inf methods).
    pub(crate) fn try_lower_numeric_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let Some(first) = args.first() else {
            return Ok(false);
        };
        // `int.clamp(range)` (handles constant `args[0]` where `peek_operand_repr` is `None`)
        if matches!(op, MirCollectionOp::IntervalClamp) && args.len() == 2 {
            if let Some(ValueRepr::Handle(HandleKind::Interval)) =
                self.peek_operand_repr(&args[1], &cursor.block_vals)
            {
                let (val, v_info) =
                    self.lower_scalar_operand(first, cursor, completed, Some(i64_info()))?;
                let v64 = self.widen_scalar(&mut cursor.insts, val, v_info, Ty::I64);
                let LoweredValue::Handle {
                    ptr: iv,
                    kind: HandleKind::Interval,
                } = self.lower_typed_operand(&args[1], cursor, completed, None)?
                else {
                    return Ok(false);
                };
                let mode = self.emit_const(&mut cursor.insts, Constant::I32(2));
                let imp = self.imports.interval_query();
                let clamped =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[mode, iv, v64], Ty::I64);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Scalar(clamped, i64_info()),
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
        }
        // Approximate equality (`≈` / `≉`) over extended numerics — checked before
        // unwrapping `first_repr` so bare constants on the LHS still lower.
        if matches!(op, MirCollectionOp::Approximate) && args.len() >= 2 {
            let lhs_repr = self.peek_operand_repr(&args[0], &cursor.block_vals);
            let rhs_repr = self.peek_operand_repr(&args[1], &cursor.block_vals);
            let is_num = |r: Option<&ValueRepr>| {
                matches!(
                    r,
                    Some(ValueRepr::Handle(
                        HandleKind::Inf | HandleKind::Decimal | HandleKind::Rational
                    ))
                )
            };
            if is_num(lhs_repr.as_ref()) || is_num(rhs_repr.as_ref()) {
                return self.lower_numeric_approximate(destination, args, cursor, completed);
            }
        }
        let first_repr = match self.peek_operand_repr(first, &cursor.block_vals) {
            Some(r) => r,
            None => return Ok(false),
        };
        match (op, &first_repr) {
            // `list<inf>.sum()` / `list<dec>.sum()`
            (MirCollectionOp::Sum, ValueRepr::RuntimeArray(info)) => match info.elem.as_ref() {
                ValueRepr::Handle(HandleKind::Inf) => {
                    let LoweredValue::RuntimeArray { handle: arr } =
                        self.lower_typed_operand(first, cursor, completed, None)?
                    else {
                        return Ok(false);
                    };
                    let imp = self.imports.inf_list_sum();
                    let out = self.call_rt_import_val(&mut cursor.insts, imp, &[arr], Ty::Ptr);
                    self.write_optional_dest(
                        destination,
                        LoweredValue::Handle {
                            ptr: out,
                            kind: HandleKind::Inf,
                        },
                        cursor,
                        completed,
                    )?;
                    Ok(true)
                }
                ValueRepr::Handle(HandleKind::Decimal) => {
                    let LoweredValue::RuntimeArray { handle: arr } =
                        self.lower_typed_operand(first, cursor, completed, None)?
                    else {
                        return Ok(false);
                    };
                    let imp = self.imports.dec_list_sum();
                    let out = self.call_rt_import_val(&mut cursor.insts, imp, &[arr], Ty::Ptr);
                    self.write_optional_dest(
                        destination,
                        LoweredValue::Handle {
                            ptr: out,
                            kind: HandleKind::Decimal,
                        },
                        cursor,
                        completed,
                    )?;
                    Ok(true)
                }
                _ => Ok(false),
            },
            // Decimal scalar methods
            (_, ValueRepr::Handle(HandleKind::Decimal)) => {
                self.lower_decimal_method(destination, *op, args, return_ty, cursor, completed)
            }
            // Inf scalar methods
            (_, ValueRepr::Handle(HandleKind::Inf)) => {
                self.lower_inf_method(destination, *op, args, cursor, completed)
            }
            // Interval methods
            (_, ValueRepr::Handle(HandleKind::Interval)) => {
                self.lower_interval_method(destination, *op, args, return_ty, cursor, completed)
            }
            // `int.clamp(range)`
            (MirCollectionOp::IntervalClamp, ValueRepr::Scalar(_)) if args.len() == 2 => {
                let Some(second_repr) = self.peek_operand_repr(&args[1], &cursor.block_vals) else {
                    return Ok(false);
                };
                if !matches!(second_repr, ValueRepr::Handle(HandleKind::Interval)) {
                    return Ok(false);
                }
                let (val, v_info) =
                    self.lower_scalar_operand(first, cursor, completed, Some(i64_info()))?;
                let v64 = self.widen_scalar(&mut cursor.insts, val, v_info, Ty::I64);
                let LoweredValue::Handle {
                    ptr: iv,
                    kind: HandleKind::Interval,
                } = self.lower_typed_operand(&args[1], cursor, completed, None)?
                else {
                    return Ok(false);
                };
                let mode = self.emit_const(&mut cursor.insts, Constant::I32(2));
                let imp = self.imports.interval_query();
                let clamped =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[mode, iv, v64], Ty::I64);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Scalar(clamped, i64_info()),
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(crate) fn emit_float_bin(
        &mut self,
        insts: &mut Vec<Inst>,
        op: FloatBinOp,
        lhs: ValId,
        rhs: ValId,
    ) -> ValId {
        let out = self.alloc_val();
        insts.push(Inst {
            results: vec![(out, Ty::F64)],
            op: Op::FloatBin { op, lhs, rhs },
        });
        out
    }

    pub(crate) fn emit_fabs(&mut self, insts: &mut Vec<Inst>, val: ValId) -> ValId {
        let bits = self.emit_convert(insts, ConvertOp::Bitcast, val, Ty::I64);
        let mask = self.emit_const(insts, Constant::I64(i64::MAX));
        let cleared = self.emit_bit(insts, BitOp::And, Ty::I64, bits, mask);
        self.emit_convert(insts, ConvertOp::Bitcast, cleared, Ty::F64)
    }

    /// Ignore a single NaN operand when selecting maximum (matches CLIF `rust_fmax`).
    pub(crate) fn emit_rust_fmax(&mut self, insts: &mut Vec<Inst>, a: ValId, b: ValId) -> ValId {
        let greater = self.emit_cmp(insts, CmpOp::FGt, a, b);
        let picked = self.emit_select(insts, Ty::F64, greater, a, b);
        let b_nan = self.emit_cmp(insts, CmpOp::FNe, b, b);
        self.emit_select(insts, Ty::F64, b_nan, a, picked)
    }

    fn coerce_to_f64_for_approx(
        &mut self,
        val: LoweredValue,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Decimal,
            } => {
                let narrow = self.emit_const(insts, Constant::I32(0));
                let imp = self.imports.dec_to_float();
                Ok(self.call_rt_import_val(insts, imp, &[ptr, narrow], Ty::F64))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Inf,
            } => {
                let imp = self.imports.inf_to_float();
                Ok(self.call_rt_import_val(insts, imp, &[ptr], Ty::F64))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Rational,
            } => {
                let imp = self.imports.rational_to_float();
                Ok(self.call_rt_import_val(insts, imp, &[ptr], Ty::F64))
            }
            LoweredValue::Scalar(v, info) if info.ty.is_float() => {
                Ok(self.widen_scalar(insts, v, info, Ty::F64))
            }
            LoweredValue::Scalar(v, info) if info.ty == Ty::I128 => {
                let inf = self.coerce_to_inf(LoweredValue::Scalar(v, info), insts)?;
                let imp = self.imports.inf_to_float();
                Ok(self.call_rt_import_val(insts, imp, &[inf], Ty::F64))
            }
            LoweredValue::Scalar(v, info) => {
                let op = if info.is_unsigned() {
                    ConvertOp::UIntToFloat
                } else {
                    ConvertOp::SIntToFloat
                };
                Ok(self.emit_convert(insts, op, v, Ty::F64))
            }
            _ => Err(refuse("approximate-operand-coerce", &self.name)),
        }
    }

    fn lower_numeric_approximate(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let eq = match args {
            [left, right, tolerance] => {
                let lhs = self.lower_typed_operand(left, cursor, completed, None)?;
                let rhs = self.lower_typed_operand(right, cursor, completed, None)?;
                let tol = self.lower_typed_operand(tolerance, cursor, completed, None)?;
                let a = self.coerce_to_f64_for_approx(lhs, &mut cursor.insts)?;
                let b = self.coerce_to_f64_for_approx(rhs, &mut cursor.insts)?;
                let t = self.coerce_to_f64_for_approx(tol, &mut cursor.insts)?;
                let diff = self.emit_float_bin(&mut cursor.insts, FloatBinOp::Sub, a, b);
                let dist = self.emit_fabs(&mut cursor.insts, diff);
                self.emit_cmp(&mut cursor.insts, CmpOp::FLe, dist, t)
            }
            [left, right, relative, absolute, negated] => {
                let (neg_val, neg_info) =
                    self.lower_scalar_operand(negated, cursor, completed, Some(bool_info()))?;
                let default_tolerance = matches!(
                    (relative, absolute),
                    (
                        MirOperand::Constant(MirConstant::Float(rel)),
                        MirOperand::Constant(MirConstant::Float(abs)),
                    ) if (*rel - 1e-9).abs() == 0.0 && *abs == 0.0
                );
                let lhs = self.lower_typed_operand(left, cursor, completed, None)?;
                let rhs = self.lower_typed_operand(right, cursor, completed, None)?;
                let is_int_family = |v: &LoweredValue| {
                    matches!(
                        v,
                        LoweredValue::Handle {
                            kind: HandleKind::Inf,
                            ..
                        }
                    ) || matches!(v, LoweredValue::Scalar(_, info) if !info.ty.is_float())
                };
                let equal = if default_tolerance && is_int_family(&lhs) && is_int_family(&rhs) {
                    let a = self.coerce_to_inf(lhs, &mut cursor.insts)?;
                    let b = self.coerce_to_inf(rhs, &mut cursor.insts)?;
                    let imp = self.imports.inf_approx_eq();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[a, b], Ty::I8)
                } else {
                    let rel_v = self.lower_typed_operand(relative, cursor, completed, None)?;
                    let abs_v = self.lower_typed_operand(absolute, cursor, completed, None)?;
                    let a = self.coerce_to_f64_for_approx(lhs, &mut cursor.insts)?;
                    let b = self.coerce_to_f64_for_approx(rhs, &mut cursor.insts)?;
                    let rel = self.coerce_to_f64_for_approx(rel_v, &mut cursor.insts)?;
                    let abs = self.coerce_to_f64_for_approx(abs_v, &mut cursor.insts)?;
                    let mag_a = self.emit_fabs(&mut cursor.insts, a);
                    let mag_b = self.emit_fabs(&mut cursor.insts, b);
                    let larger = self.emit_rust_fmax(&mut cursor.insts, mag_a, mag_b);
                    let scaled =
                        self.emit_float_bin(&mut cursor.insts, FloatBinOp::Mul, rel, larger);
                    let limit = self.emit_rust_fmax(&mut cursor.insts, scaled, abs);
                    let diff = self.emit_float_bin(&mut cursor.insts, FloatBinOp::Sub, a, b);
                    let dist = self.emit_fabs(&mut cursor.insts, diff);
                    self.emit_cmp(&mut cursor.insts, CmpOp::FLe, dist, limit)
                };
                let neg_i8 = self.widen_scalar(&mut cursor.insts, neg_val, neg_info, Ty::I8);
                self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, equal, neg_i8)
            }
            _ => return Err(refuse("approximate-arity", &self.name)),
        };
        self.write_optional_dest(
            destination,
            LoweredValue::Scalar(eq, bool_info()),
            cursor,
            completed,
        )?;
        Ok(true)
    }

    fn write_optional_dest(
        &mut self,
        destination: &Option<MirPlace>,
        val: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if let Some(dest) = destination {
            let resolved = self.resolve_place_typed(dest, cursor, completed)?;
            self.write_resolved_place(resolved, val, cursor, completed)?;
        }
        Ok(())
    }

    fn lower_decimal_method(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let LoweredValue::Handle {
            ptr: recv,
            kind: HandleKind::Decimal,
        } = self.lower_typed_operand(&args[0], cursor, completed, None)?
        else {
            return Ok(false);
        };
        let out = match op {
            MirCollectionOp::Absolute => {
                let z_raw = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let dec_int = self.imports.dec_int();
                let z = self.call_rt_import_val(&mut cursor.insts, dec_int, &[z_raw], Ty::Ptr);
                let cmp_imp = self.imports.dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[recv, z], Ty::I32);
                let zero32 = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let is_neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, ord, zero32);
                let neg_imp = self.imports.dec_neg();
                let flipped = self.call_rt_import_val(&mut cursor.insts, neg_imp, &[recv], Ty::Ptr);
                let ptr = self.emit_select(&mut cursor.insts, Ty::Ptr, is_neg, flipped, recv);
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                }
            }
            MirCollectionOp::Signum => {
                let z_raw = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let dec_int = self.imports.dec_int();
                let z = self.call_rt_import_val(&mut cursor.insts, dec_int, &[z_raw], Ty::Ptr);
                let cmp_imp = self.imports.dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[recv, z], Ty::I32);
                let ord64 = self.emit_convert(&mut cursor.insts, ConvertOp::SExt, ord, Ty::I64);
                let ptr = self.call_rt_import_val(&mut cursor.insts, dec_int, &[ord64], Ty::Ptr);
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                }
            }
            MirCollectionOp::ScalarMath(MirMathFunction::Sqrt) => {
                let imp = self.imports.dec_sqrt();
                let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[recv], Ty::Ptr);
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                }
            }
            MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
                let [_, other_op] = args else {
                    return Err(refuse("decimal-extremum-arity", &self.name));
                };
                let hint = ValueRepr::Handle(HandleKind::Decimal);
                let other_val =
                    self.lower_typed_operand(other_op, cursor, completed, Some(&hint))?;
                let other = self.coerce_to_dec(other_val, false, &mut cursor.insts)?;
                let cmp_imp = self.imports.dec_compare();
                let ord =
                    self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[recv, other], Ty::I32);
                let zero32 = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let cc = if matches!(op, MirCollectionOp::Minimum) {
                    CmpOp::SLt
                } else {
                    CmpOp::SGt
                };
                let pick_recv = self.emit_cmp(&mut cursor.insts, cc, ord, zero32);
                let ptr = self.emit_select(&mut cursor.insts, Ty::Ptr, pick_recv, recv, other);
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                }
            }
            MirCollectionOp::Floor
            | MirCollectionOp::Ceiling
            | MirCollectionOp::Round
            | MirCollectionOp::Truncate => {
                let Some(mode_code) = decimal_rounding_code(op) else {
                    return Ok(false);
                };
                let mode = self.emit_const(&mut cursor.insts, Constant::I32(mode_code));
                let lo = self.emit_const(&mut cursor.insts, Constant::I64(i64::MIN));
                let hi = self.emit_const(&mut cursor.insts, Constant::I64(i64::MAX));
                let imp = self.imports.dec_to_int();
                let integer =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[recv, mode, lo, hi], Ty::I64);
                self.emit_parse_status_trap(cursor, completed, TrapKind::ConversionFailed);
                if decimal_format_of_type(self.types, return_ty.semantic_id()).is_some() {
                    let dec_int = self.imports.dec_int();
                    let ptr =
                        self.call_rt_import_val(&mut cursor.insts, dec_int, &[integer], Ty::Ptr);
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Decimal,
                    }
                } else {
                    LoweredValue::Scalar(integer, i64_info())
                }
            }
            _ => return Ok(false),
        };
        self.write_optional_dest(destination, out, cursor, completed)?;
        Ok(true)
    }

    fn lower_inf_method(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let LoweredValue::Handle {
            ptr: recv,
            kind: HandleKind::Inf,
        } = self.lower_typed_operand(&args[0], cursor, completed, None)?
        else {
            return Ok(false);
        };
        let out = match op {
            MirCollectionOp::Absolute => {
                let neg_imp = self.imports.inf_negative();
                let is_neg = self.call_rt_import_val(&mut cursor.insts, neg_imp, &[recv], Ty::I8);
                let flip_imp = self.imports.inf_neg();
                let flipped =
                    self.call_rt_import_val(&mut cursor.insts, flip_imp, &[recv], Ty::Ptr);
                let ptr = self.emit_select(&mut cursor.insts, Ty::Ptr, is_neg, flipped, recv);
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                }
            }
            MirCollectionOp::Signum => {
                let z_raw = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let inf_int = self.imports.inf_int();
                let z = self.call_rt_import_val(&mut cursor.insts, inf_int, &[z_raw], Ty::Ptr);
                let cmp_imp = self.imports.inf_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[recv, z], Ty::I32);
                let ord64 = self.emit_convert(&mut cursor.insts, ConvertOp::SExt, ord, Ty::I64);
                let ptr = self.call_rt_import_val(&mut cursor.insts, inf_int, &[ord64], Ty::Ptr);
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                }
            }
            MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
                let [_, other_op] = args else {
                    return Err(refuse("inf-extremum-arity", &self.name));
                };
                let other_val = self.lower_typed_operand(other_op, cursor, completed, None)?;
                let other = self.coerce_to_inf(other_val, &mut cursor.insts)?;
                let cmp_imp = self.imports.inf_compare();
                let ord =
                    self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[recv, other], Ty::I32);
                let zero32 = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let cc = if matches!(op, MirCollectionOp::Minimum) {
                    CmpOp::SLt
                } else {
                    CmpOp::SGt
                };
                let pick_recv = self.emit_cmp(&mut cursor.insts, cc, ord, zero32);
                let ptr = self.emit_select(&mut cursor.insts, Ty::Ptr, pick_recv, recv, other);
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                }
            }
            _ => return Ok(false),
        };
        self.write_optional_dest(destination, out, cursor, completed)?;
        Ok(true)
    }

    fn lower_interval_method(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        _return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let LoweredValue::Handle {
            ptr: recv,
            kind: HandleKind::Interval,
        } = self.lower_typed_operand(&args[0], cursor, completed, None)?
        else {
            return Ok(false);
        };
        match op {
            MirCollectionOp::IntervalLength => {
                let mode = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let imp = self.imports.interval_query();
                let len =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[mode, recv, zero], Ty::I64);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Scalar(len, i64_info()),
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            MirCollectionOp::IntervalContains => {
                let [_, val_op] = args else {
                    return Err(refuse("interval-query-arity", &self.name));
                };
                let (v, v_info) =
                    self.lower_scalar_operand(val_op, cursor, completed, Some(i64_info()))?;
                let v64 = self.widen_scalar(&mut cursor.insts, v, v_info, Ty::I64);
                let mode = self.emit_const(&mut cursor.insts, Constant::I32(1));
                let imp = self.imports.interval_query();
                let raw =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[mode, recv, v64], Ty::I64);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let flag = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, raw, zero);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Scalar(flag, bool_info()),
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            MirCollectionOp::IntervalIntersect | MirCollectionOp::IntervalUnion => {
                let [_, other_op] = args else {
                    return Err(refuse("interval-combine-arity", &self.name));
                };
                let LoweredValue::Handle {
                    ptr: other,
                    kind: HandleKind::Interval,
                } = self.lower_typed_operand(other_op, cursor, completed, None)?
                else {
                    return Err(refuse("interval-combine-operand", &self.name));
                };
                let mode_code = i32::from(matches!(op, MirCollectionOp::IntervalUnion));
                let mode = self.emit_const(&mut cursor.insts, Constant::I32(mode_code));
                let imp = self.imports.interval_combine();
                let raw =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[mode, recv, other], Ty::Ptr);
                self.write_nullable_interval_option(destination, raw, cursor, completed)?;
                Ok(true)
            }
            MirCollectionOp::IntervalClamp => {
                let [_, val_op] = args else {
                    return Err(refuse("interval-query-arity", &self.name));
                };
                let Some(val_repr) = self.peek_operand_repr(val_op, &cursor.block_vals) else {
                    return Err(refuse("interval-query-operand", &self.name));
                };
                if matches!(val_repr, ValueRepr::Handle(HandleKind::Interval)) {
                    let LoweredValue::Handle {
                        ptr: other,
                        kind: HandleKind::Interval,
                    } = self.lower_typed_operand(val_op, cursor, completed, None)?
                    else {
                        return Err(refuse("interval-clamp-operand", &self.name));
                    };
                    let mode = self.emit_const(&mut cursor.insts, Constant::I32(2));
                    let imp = self.imports.interval_combine();
                    let raw = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[mode, recv, other],
                        Ty::Ptr,
                    );
                    let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                    let is_empty = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, raw, null);
                    self.emit_trap_branch(cursor, completed, is_empty, TrapKind::ProgramLogic);
                    self.write_optional_dest(
                        destination,
                        LoweredValue::Handle {
                            ptr: raw,
                            kind: HandleKind::Interval,
                        },
                        cursor,
                        completed,
                    )?;
                    Ok(true)
                } else {
                    let (v, v_info) =
                        self.lower_scalar_operand(val_op, cursor, completed, Some(i64_info()))?;
                    let v64 = self.widen_scalar(&mut cursor.insts, v, v_info, Ty::I64);
                    let mode = self.emit_const(&mut cursor.insts, Constant::I32(2));
                    let imp = self.imports.interval_query();
                    let out = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[mode, recv, v64],
                        Ty::I64,
                    );
                    self.write_optional_dest(
                        destination,
                        LoweredValue::Scalar(out, i64_info()),
                        cursor,
                        completed,
                    )?;
                    Ok(true)
                }
            }
            MirCollectionOp::IsSubset
            | MirCollectionOp::IsSuperset
            | MirCollectionOp::IsStrictSubset
            | MirCollectionOp::IsStrictSuperset => {
                let [_, other_op] = args else {
                    return Err(refuse("interval-relation-arity", &self.name));
                };
                let LoweredValue::Handle {
                    ptr: other,
                    kind: HandleKind::Interval,
                } = self.lower_typed_operand(other_op, cursor, completed, None)?
                else {
                    return Err(refuse("interval-relation-operand", &self.name));
                };
                let base_mode = match op {
                    MirCollectionOp::IsSubset => 0,
                    MirCollectionOp::IsSuperset => 1,
                    MirCollectionOp::IsStrictSubset => 2,
                    MirCollectionOp::IsStrictSuperset => 3,
                    _ => return Ok(false),
                };
                let unsigned = self.interval_operand_is_u64(&args[0]);
                let mode = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(base_mode + if unsigned { 4 } else { 0 }),
                );
                let imp = self.imports.interval_relation();
                let flag =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[mode, recv, other], Ty::I8);
                self.write_optional_dest(
                    destination,
                    LoweredValue::Scalar(flag, bool_info()),
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            MirCollectionOp::IntervalMaterialize => {
                let imp = self.imports.interval_materialize_array();
                let arr = self.call_rt_import_val(&mut cursor.insts, imp, &[recv], Ty::Ptr);
                self.write_optional_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: arr },
                    cursor,
                    completed,
                )?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn write_nullable_interval_option(
        &mut self,
        destination: &Option<MirPlace>,
        raw_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(dest) = destination else {
            return Ok(());
        };
        let resolved = self.resolve_place_typed(dest, cursor, completed)?;
        match resolved {
            ResolvedPlace::Physical {
                addr,
                layout,
                base: _,
            } => {
                let crate::layout::AggregateLayoutKind::Option { payload_offset, .. } = layout.kind
                else {
                    return Err(refuse("interval-combine-dest", &self.name));
                };
                let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, raw_ptr, null);
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset: 0,
                        val: present,
                        flags: MemFlags::natural(),
                    },
                });
                let off = i32::try_from(payload_offset)
                    .map_err(|_| refuse("interval-combine-dest", &self.name))?;
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr,
                        offset: off,
                        val: raw_ptr,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            }
            _ => Err(refuse("interval-combine-dest", &self.name)),
        }
    }

    fn interval_operand_is_u64(&self, op: &MirOperand) -> bool {
        let Some(ty_id) = (match op {
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                radix_mir::MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
                radix_mir::MirPlaceBase::Temp(id) => self.temp_tys.get(&id).copied(),
            },
            MirOperand::Temp(id) => self.temp_tys.get(id).copied(),
            _ => None,
        }) else {
            return false;
        };
        let peeled = peel_aliases(self.mir_ctx, ty_id).unwrap_or(ty_id);
        let Type::Range(bound, _) = self.types.get(peeled) else {
            return false;
        };
        let b = peel_aliases(self.mir_ctx, *bound).unwrap_or(*bound);
        matches!(
            self.types.get(b),
            Type::Primitive(Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
                | Type::ModularWord(NumericWidth::U64)
                | Type::SaturatingWord(NumericWidth::U64)
                | Type::RangedInt {
                    width: NumericWidth::U64,
                    ..
                }
                | Type::WitnessRangedInt {
                    width: NumericWidth::U64,
                    ..
                }
        )
    }

    // -----------------------------------------------------------------------
    // Formatting and switch
    // -----------------------------------------------------------------------

    /// Format an extended numeric handle as UTF-8 text, returning `None` for other values.
    pub(crate) fn try_render_numeric_handle_to_text(
        &mut self,
        val: &LoweredValue,
        cursor: &mut BlockCursor,
    ) -> Option<ValId> {
        let LoweredValue::Handle { ptr, kind } = val else {
            return None;
        };
        let imp = match kind {
            HandleKind::Inf => self.imports.inf_text(),
            HandleKind::Decimal => self.imports.dec_text(),
            HandleKind::Rational => self.imports.rational_text(),
            HandleKind::Complex => self.imports.complex_to_text(),
            HandleKind::Interval => self.imports.interval_text(),
            _ => return None,
        };
        Some(self.call_rt_import_val(&mut cursor.insts, imp, &[*ptr], Ty::Ptr))
    }

    /// Lower a `switch` over `Inf`, `Decimal`, or `Rational` scrutinees.
    pub(crate) fn try_lower_numeric_switch(
        &mut self,
        value: &MirOperand,
        cases: &[MirSwitchCase],
        default: MirBlockId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<Term>, LowerError> {
        let Some(repr) = self.peek_operand_repr(value, &cursor.block_vals) else {
            return Ok(None);
        };
        let ValueRepr::Handle(
            kind @ (HandleKind::Inf | HandleKind::Decimal | HandleKind::Rational),
        ) = repr
        else {
            return Ok(None);
        };
        let LoweredValue::Handle { ptr: scrut, .. } =
            self.lower_typed_operand(value, cursor, completed, Some(&repr))?
        else {
            return Ok(None);
        };
        let default_bb = self.resolve_block(default)?;
        let mut next = default_bb;
        for case in cases.iter().rev() {
            let bb = self.alloc_block();
            let mut insts = Vec::new();
            let case_ptr = match self.try_lower_numeric_constant(&case.value, &mut insts) {
                Some(LoweredValue::Handle { ptr, kind: c_kind }) if c_kind == kind => ptr,
                _ => match (&case.value, kind) {
                    (MirConstant::Int(n), HandleKind::Inf) => {
                        let v = self.emit_const(&mut insts, Constant::I64(*n));
                        let imp = self.imports.inf_int();
                        self.call_rt_import_val(&mut insts, imp, &[v], Ty::Ptr)
                    }
                    (MirConstant::Int(n), HandleKind::Decimal) => {
                        let v = self.emit_const(&mut insts, Constant::I64(*n));
                        let imp = self.imports.dec_int();
                        self.call_rt_import_val(&mut insts, imp, &[v], Ty::Ptr)
                    }
                    _ => {
                        return Err(refuse(
                            crate::emit::switch_constant_kind(&case.value),
                            &self.name,
                        ));
                    }
                },
            };
            let cmp_imp = match kind {
                HandleKind::Inf => self.imports.inf_compare(),
                HandleKind::Decimal => self.imports.dec_compare(),
                HandleKind::Rational => self.imports.rational_compare(),
                _ => return Ok(None),
            };
            let ord = self.call_rt_import_val(&mut insts, cmp_imp, &[scrut, case_ptr], Ty::I32);
            let zero = self.emit_const(&mut insts, Constant::I32(0));
            let eq = self.emit_cmp(&mut insts, CmpOp::Eq, ord, zero);
            let target = self.resolve_block(case.target)?;
            self.extra_blocks.push(Block {
                id: bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts,
                term: Term::Branch {
                    cond: eq,
                    then_bb: target,
                    then_args: vec![],
                    else_bb: next,
                    else_args: vec![],
                },
            });
            next = bb;
        }
        Ok(Some(Term::Jump {
            target: next,
            args: vec![],
        }))
    }

    // -----------------------------------------------------------------------
    // Conversions and checked stores
    // -----------------------------------------------------------------------

    /// Lower extended numeric conversions (`inf`, `decimal`, `rational`, `complex`,
    /// `f16`/`bf16`/parameterized floats). Returns `Ok(true)` when handled.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn try_lower_numeric_convert(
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
        let src_repr = match self.peek_operand_repr(arg, &cursor.block_vals) {
            Some(r) => r,
            None => match crate::layout::classify_repr_with_channels(
                self.mir_ctx,
                conv.source_ty,
                &self.name,
                self.channel_handles,
            ) {
                Ok(r) => r,
                Err(_) => return Ok(false),
            },
        };
        let Ok(dst_repr) = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            conv.target_ty,
            &self.name,
            self.channel_handles,
        ) else {
            return Ok(false);
        };

        // 1. Parameterized float / f16 / bf16 stores, rounding, and bitcasts
        let src_fmt = any_float_format(self.types, src_ty);
        let dst_fmt = any_float_format(self.types, dst_ty);
        let is_non_native_float = |fmt: Option<FloatFormat>| {
            fmt.is_some_and(|f| f != FloatFormat::F32 && f != FloatFormat::F64)
        };
        if (is_non_native_float(src_fmt) || is_non_native_float(dst_fmt))
            && matches!(src_repr, ValueRepr::Scalar(_))
            && matches!(dst_repr, ValueRepr::Scalar(_))
        {
            return self.lower_param_float_convert(
                destination,
                conv,
                arg,
                src_ty,
                dst_ty,
                src_fmt,
                dst_fmt,
                dst_repr,
                cursor,
                completed,
            );
        }

        // 2. Numeric handle involvement check
        let involves_numeric_handle = matches!(
            &src_repr,
            ValueRepr::Handle(k) if is_numeric_handle(*k)
        ) || matches!(
            &dst_repr,
            ValueRepr::Handle(k) if is_numeric_handle(*k)
        );
        if !involves_numeric_handle {
            return Ok(false);
        }

        let src_val = self.lower_typed_operand(arg, cursor, completed, None)?;

        // 3. `complex` conversions
        if let Some(out) =
            self.try_lower_complex_convert(&src_val, src_ty, dst_ty, &dst_repr, cursor, completed)?
        {
            self.write_optional_dest(destination, out, cursor, completed)?;
            return Ok(true);
        }

        // 4. `decimal` conversions and checked stores
        if matches!(src_repr, ValueRepr::Handle(HandleKind::Decimal))
            || matches!(dst_repr, ValueRepr::Handle(HandleKind::Decimal))
        {
            return self.try_lower_decimal_convert(
                destination,
                conv,
                src_val,
                src_ty,
                dst_ty,
                &dst_repr,
                cursor,
                completed,
            );
        }

        // 5. `inf` conversions and checked stores
        if matches!(src_repr, ValueRepr::Handle(HandleKind::Inf))
            || matches!(dst_repr, ValueRepr::Handle(HandleKind::Inf))
        {
            return self.try_lower_inf_convert(
                destination,
                conv,
                src_val,
                dst_ty,
                &dst_repr,
                cursor,
                completed,
            );
        }

        // 6. `rational` conversions
        if matches!(src_repr, ValueRepr::Handle(HandleKind::Rational))
            || matches!(dst_repr, ValueRepr::Handle(HandleKind::Rational))
        {
            return self.try_lower_rational_convert(
                destination,
                src_val,
                &dst_repr,
                cursor,
                completed,
            );
        }

        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_param_float_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        _src_ty: TypeId,
        dst_ty: TypeId,
        src_fmt: Option<FloatFormat>,
        dst_fmt: Option<FloatFormat>,
        dst_repr: ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let ValueRepr::Scalar(dst_info) = dst_repr else {
            return Ok(false);
        };
        let (src, src_info) = self.lower_scalar_operand(arg, cursor, completed, None)?;

        // Float -> Bits bitcast
        if let (Some(fmt), true) = (src_fmt, matches!(dst_info.policy, ScalarPolicy::Bits)) {
            let f64_val = self.widen_scalar(&mut cursor.insts, src, src_info, Ty::F64);
            let bits = if fmt == FloatFormat::F16 {
                let imp = self.imports.f16_to_bits();
                self.call_rt_import_val(&mut cursor.insts, imp, &[f64_val], Ty::I64)
            } else {
                let pf = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let imp = self.imports.param_float_to_bits();
                self.call_rt_import_val(&mut cursor.insts, imp, &[f64_val, pf], Ty::I64)
            };
            let out = self.finish_scalar_to_dst(cursor, completed, bits, i64_info(), dst_info);
            self.write_optional_dest(
                destination,
                LoweredValue::Scalar(out, dst_info),
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // Bits -> Float bitcast
        if let (true, Some(fmt)) = (matches!(src_info.policy, ScalarPolicy::Bits), dst_fmt) {
            let raw = self.widen_scalar(&mut cursor.insts, src, src_info, Ty::I64);
            let f64_val = if fmt == FloatFormat::F16 {
                let imp = self.imports.f16_from_bits();
                self.call_rt_import_val(&mut cursor.insts, imp, &[raw], Ty::F64)
            } else {
                let pf = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let imp = self.imports.param_float_from_bits();
                self.call_rt_import_val(&mut cursor.insts, imp, &[raw, pf], Ty::F64)
            };
            let out = self.finish_scalar_to_dst(cursor, completed, f64_val, f64_info(), dst_info);
            self.write_optional_dest(
                destination,
                LoweredValue::Scalar(out, dst_info),
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // Float/Int -> param float
        if let Some(fmt) = dst_fmt {
            let f64_val = if src_info.ty.is_float() {
                self.widen_scalar(&mut cursor.insts, src, src_info, Ty::F64)
            } else {
                self.convert_int_exact_for_narrow_float(
                    &mut cursor.insts,
                    src,
                    src_info,
                    fmt.mant_bits(),
                )
            };
            let policy = float_policy_of_type(self.types, dst_ty);
            let pf = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
            let rounded = if matches!(policy, Some(FloatPolicy::Saturating)) {
                let imp = self.imports.param_float_saturating_round();
                self.call_rt_import_val(&mut cursor.insts, imp, &[f64_val, pf], Ty::F64)
            } else {
                let imp = self.imports.param_float_round();
                self.call_rt_import_val(&mut cursor.insts, imp, &[f64_val, pf], Ty::F64)
            };
            let checked = self.apply_float_policy_or_range(
                cursor,
                completed,
                rounded,
                f64_info(),
                rounded,
                f64_info(),
                dst_ty,
                conv,
            )?;
            let out = self.finish_scalar_to_dst(cursor, completed, checked, f64_info(), dst_info);
            self.write_optional_dest(
                destination,
                LoweredValue::Scalar(out, dst_info),
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // Param float -> native float or int
        let f64_val = self.widen_scalar(&mut cursor.insts, src, src_info, Ty::F64);
        let val =
            self.emit_scalar_convert(&mut cursor.insts, f64_val, f64_info(), dst_info, conv)?;
        let out = if dst_info.ty.is_float() {
            self.apply_float_policy_or_range(
                cursor,
                completed,
                f64_val,
                f64_info(),
                val,
                dst_info,
                dst_ty,
                conv,
            )?
        } else {
            val
        };
        self.write_optional_dest(
            destination,
            LoweredValue::Scalar(out, dst_info),
            cursor,
            completed,
        )?;
        Ok(true)
    }

    /// Branchless count-leading-zeros on `Ty::I64` or `Ty::I128` (returns bit width for `0`).
    fn emit_clz(&mut self, insts: &mut Vec<Inst>, val: ValId, ty: Ty) -> ValId {
        let zero = self.emit_const(insts, crate::emit::encode_constant(ty, 0));
        let mut x = val;
        let mut n = zero;
        let steps: &[i128] = if ty == Ty::I128 {
            &[64, 32, 16, 8, 4, 2, 1]
        } else {
            &[32, 16, 8, 4, 2, 1]
        };
        for &step in steps {
            let shift = self.emit_const(insts, crate::emit::encode_constant(ty, step));
            let hi = self.emit_bit(insts, BitOp::LShr, ty, x, shift);
            let hi_is_zero = self.emit_cmp(insts, CmpOp::Eq, hi, zero);
            let shifted_x = self.emit_bit(insts, BitOp::Shl, ty, x, shift);
            x = self.emit_select(insts, ty, hi_is_zero, shifted_x, x);
            let n_plus = self.emit_tagged(
                insts,
                ty,
                Op::IntBin {
                    op: IntBinOp::Add,
                    lhs: n,
                    rhs: shift,
                },
            );
            n = self.emit_select(insts, ty, hi_is_zero, n_plus, n);
        }
        let is_zero = self.emit_cmp(insts, CmpOp::Eq, val, zero);
        let width = self.emit_const(
            insts,
            crate::emit::encode_constant(ty, if ty == Ty::I128 { 128 } else { 64 }),
        );
        self.emit_select(insts, ty, is_zero, width, n)
    }

    /// Convert an integer (`<= 64`-bit or `128`-bit) to `f64` with round-to-odd conditioning
    /// so a downstream rounding to `mant_bits <= 50` never double-rounds (ties-to-even for
    /// `mant_bits == 51`).
    fn convert_int_exact_for_narrow_float(
        &mut self,
        insts: &mut Vec<Inst>,
        src: ValId,
        src_info: ScalarInfo,
        mant_bits: u8,
    ) -> ValId {
        let unsigned = src_info.is_unsigned();
        let work_ty = if src_info.ty == Ty::I128 {
            Ty::I128
        } else {
            Ty::I64
        };
        let value = if src_info.ty == work_ty {
            src
        } else {
            self.fit_extend(insts, src, src_info, work_ty)
        };
        if mant_bits >= 52 {
            let op = if unsigned {
                ConvertOp::UIntToFloat
            } else {
                ConvertOp::SIntToFloat
            };
            return self.emit_convert(insts, op, value, Ty::F64);
        }
        let zero = self.emit_const(insts, crate::emit::encode_constant(work_ty, 0));
        let (neg, mag) = if unsigned {
            let f = self.emit_const(insts, Constant::I8(0));
            (f, value)
        } else {
            let neg = self.emit_cmp(insts, CmpOp::SLt, value, zero);
            let negated = self.emit_tagged(
                insts,
                work_ty,
                Op::IntBin {
                    op: IntBinOp::Sub,
                    lhs: zero,
                    rhs: value,
                },
            );
            let mag = self.emit_select(insts, work_ty, neg, negated, value);
            (neg, mag)
        };
        let lz = self.emit_clz(insts, mag, work_ty);
        let (cond_bits, carry_val) = if work_ty == Ty::I128 {
            (
                if mant_bits == 51 { 76_i128 } else { 75_i128 },
                340_282_366_920_938_463_463_374_607_431_768_211_456.0_f64,
            )
        } else {
            (
                if mant_bits == 51 { 12_i128 } else { 11_i128 },
                18_446_744_073_709_551_616.0_f64,
            )
        };
        let limit = self.emit_const(insts, crate::emit::encode_constant(work_ty, cond_bits));
        let needs_cond = self.emit_cmp(insts, CmpOp::ULt, lz, limit);
        let raw_shift = self.emit_tagged(
            insts,
            work_ty,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: limit,
                rhs: lz,
            },
        );
        let shift = self.emit_select(insts, work_ty, needs_cond, raw_shift, zero);
        let one = self.emit_const(insts, crate::emit::encode_constant(work_ty, 1));
        let bit_at_shift = self.emit_bit(insts, BitOp::Shl, work_ty, one, shift);
        let neg_one = self.emit_const(insts, crate::emit::encode_constant(work_ty, -1));
        let low_mask = self.emit_tagged(
            insts,
            work_ty,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: bit_at_shift,
                rhs: neg_one,
            },
        );
        let low_bits = self.emit_bit(insts, BitOp::And, work_ty, mag, low_mask);
        let high_mask = self.emit_bit(insts, BitOp::Xor, work_ty, low_mask, neg_one);
        let cleared = self.emit_bit(insts, BitOp::And, work_ty, mag, high_mask);
        let conditioned = if mant_bits == 51 {
            let raw_shift_m1 = self.emit_tagged(
                insts,
                work_ty,
                Op::IntBin {
                    op: IntBinOp::Add,
                    lhs: shift,
                    rhs: neg_one,
                },
            );
            let shift_m1 = self.emit_select(insts, work_ty, needs_cond, raw_shift_m1, zero);
            let half = self.emit_bit(insts, BitOp::Shl, work_ty, one, shift_m1);
            let gt_half = self.emit_cmp(insts, CmpOp::UGt, low_bits, half);
            let eq_half = self.emit_cmp(insts, CmpOp::Eq, low_bits, half);
            let lsb_bit = self.emit_bit(insts, BitOp::And, work_ty, mag, bit_at_shift);
            let lsb_odd = self.emit_cmp(insts, CmpOp::Ne, lsb_bit, zero);
            let tie_up = self.emit_bit(insts, BitOp::And, Ty::I8, eq_half, lsb_odd);
            let round_up = self.emit_bit(insts, BitOp::Or, Ty::I8, gt_half, tie_up);
            let inc = self.emit_select(insts, work_ty, round_up, bit_at_shift, zero);
            self.emit_tagged(
                insts,
                work_ty,
                Op::IntBin {
                    op: IntBinOp::Add,
                    lhs: cleared,
                    rhs: inc,
                },
            )
        } else {
            let has_low = self.emit_cmp(insts, CmpOp::Ne, low_bits, zero);
            let sticky = self.emit_select(insts, work_ty, has_low, bit_at_shift, zero);
            self.emit_bit(insts, BitOp::Or, work_ty, cleared, sticky)
        };
        let final_mag = self.emit_select(insts, work_ty, needs_cond, conditioned, mag);
        let f_mag = self.emit_convert(insts, ConvertOp::UIntToFloat, final_mag, Ty::F64);
        let f_mag = if mant_bits == 51 {
            let wrapped = self.emit_cmp(insts, CmpOp::Eq, final_mag, zero);
            let carry_out = self.emit_bit(insts, BitOp::And, Ty::I8, needs_cond, wrapped);
            let carry = self.emit_const(insts, Constant::F64(carry_val));
            self.emit_select(insts, Ty::F64, carry_out, carry, f_mag)
        } else {
            f_mag
        };
        let f_neg = self.emit_float_neg(insts, f_mag, Ty::F64);
        self.emit_select(insts, Ty::F64, neg, f_neg, f_mag)
    }

    fn try_lower_complex_convert(
        &mut self,
        src_val: &LoweredValue,
        src_ty: TypeId,
        dst_ty: TypeId,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<LoweredValue>, LowerError> {
        let src_fmt = self.types.complex_float_format(src_ty);
        let dst_fmt = self.types.complex_float_format(dst_ty);
        match (src_val, dst_repr) {
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Complex,
                },
                ValueRepr::Handle(HandleKind::Complex),
            ) => {
                let fmt = dst_fmt.unwrap_or(FloatFormat::F64);
                let re_imp = self.imports.complex_re();
                let im_imp = self.imports.complex_im();
                let re = self.call_rt_import_val(&mut cursor.insts, re_imp, &[*ptr], Ty::F64);
                let im = self.call_rt_import_val(&mut cursor.insts, im_imp, &[*ptr], Ty::F64);
                let pf = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let new_imp = self.imports.complex_new();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, new_imp, &[re, im, pf], Ty::Ptr);
                Ok(Some(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Complex,
                }))
            }
            (LoweredValue::Scalar(v, info), ValueRepr::Handle(HandleKind::Complex))
                if info.ty.is_float() =>
            {
                let fmt = dst_fmt.unwrap_or(FloatFormat::F64);
                let re = self.widen_scalar(&mut cursor.insts, *v, *info, Ty::F64);
                let im = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
                let pf = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let new_imp = self.imports.complex_new();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, new_imp, &[re, im, pf], Ty::Ptr);
                Ok(Some(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Complex,
                }))
            }
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Complex,
                },
                ValueRepr::Handle(HandleKind::Text),
            ) => {
                let imp = self.imports.complex_to_text();
                let txt = self.call_rt_import_val(&mut cursor.insts, imp, &[*ptr], Ty::Ptr);
                Ok(Some(LoweredValue::Handle {
                    ptr: txt,
                    kind: HandleKind::Text,
                }))
            }
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Complex,
                },
                ValueRepr::Handle(HandleKind::Bytes),
            ) => {
                let fmt = src_fmt.unwrap_or(FloatFormat::F64);
                let pf = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let be = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let imp = self.imports.complex_to_bytes();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[*ptr, pf, be], Ty::Ptr);
                Ok(Some(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Bytes,
                }))
            }
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Bytes,
                },
                ValueRepr::Handle(HandleKind::Complex),
            ) => {
                let fmt = dst_fmt.unwrap_or(FloatFormat::F64);
                let pf = self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let be = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let imp = self.imports.complex_from_bytes();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[*ptr, pf, be], Ty::Ptr);
                self.emit_parse_status_trap(cursor, completed, TrapKind::ConversionFailed);
                Ok(Some(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Complex,
                }))
            }
            _ => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_decimal_convert_with_recovery<F>(
        &mut self,
        failed: ValId,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        build_ok: F,
    ) -> Result<(), LowerError>
    where
        F: FnOnce(&mut Self, &mut BlockCursor, &mut Vec<Block>) -> Result<LoweredValue, LowerError>,
    {
        let ok_bb = self.alloc_block();
        let fail_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let saved_vals = cursor.block_vals.clone();
        let cur = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: ok_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals.clone(),
            },
        );
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Branch {
                cond: failed,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: ok_bb,
                else_args: vec![],
            },
        });
        let ok_val = build_ok(self, cursor, completed)?;
        self.write_optional_dest(destination, ok_val, cursor, completed)?;
        let ok_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: fail_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals.clone(),
            },
        );
        completed.push(Block {
            id: ok_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: ok_done.cur_bb_params,
            insts: ok_done.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });
        let fail_term = if let Some(rec_bb) = conv.recovery_block {
            Term::Jump {
                target: self.resolve_block(rec_bb)?,
                args: vec![],
            }
        } else if let Some(rec_op) = &conv.recovery {
            let fb = self.lower_typed_operand(rec_op, cursor, completed, Some(dst_repr))?;
            let fb = match dst_repr {
                ValueRepr::Handle(HandleKind::Decimal) => {
                    let ptr = self.coerce_to_dec(fb, false, &mut cursor.insts)?;
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Decimal,
                    }
                }
                ValueRepr::Handle(HandleKind::Inf) => {
                    let ptr = self.coerce_to_inf(fb, &mut cursor.insts)?;
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Inf,
                    }
                }
                _ => fb,
            };
            self.write_optional_dest(destination, fb, cursor, completed)?;
            Term::Jump {
                target: done_bb,
                args: vec![],
            }
        } else {
            Term::Trap {
                kind: TrapKind::ConversionFailed,
                site: 0,
            }
        };
        let fail_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: done_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals,
            },
        );
        completed.push(Block {
            id: fail_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: fail_done.cur_bb_params,
            insts: fail_done.insts,
            term: fail_term,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_lower_decimal_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        src_val: LoweredValue,
        src_ty: TypeId,
        dst_ty: TypeId,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let has_recovery = conv.recovery_block.is_some() || conv.recovery.is_some();
        let out = match (src_val, dst_repr) {
            // Decimal -> Decimal (including store check & parameterized decimal[W, S])
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                },
                ValueRepr::Handle(HandleKind::Decimal),
            ) => {
                let fmt = decimal_format_of_type(self.types, dst_ty).unwrap_or(DecimalFormat::D64);
                let checked = if fmt == DecimalFormat::D64 {
                    let imp = self.imports.dec_store();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr)
                } else {
                    let bits =
                        self.emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.bits())));
                    let scale =
                        self.emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.scale())));
                    let imp = self.imports.dec_store_ws();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, bits, scale], Ty::Ptr)
                };
                let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, checked, null);
                if has_recovery {
                    self.emit_decimal_convert_with_recovery(
                        failed,
                        destination,
                        conv,
                        dst_repr,
                        cursor,
                        completed,
                        |_, _, _| {
                            Ok(LoweredValue::Handle {
                                ptr: checked,
                                kind: HandleKind::Decimal,
                            })
                        },
                    )?;
                    return Ok(true);
                }
                self.emit_dec_store_trap_branch(cursor, completed, failed, ptr, conv, fmt);
                LoweredValue::Handle {
                    ptr: checked,
                    kind: HandleKind::Decimal,
                }
            }
            // Int / Float / Text / Inf -> Decimal
            (src, ValueRepr::Handle(HandleKind::Decimal)) => {
                let fmt = decimal_format_of_type(self.types, dst_ty).unwrap_or(DecimalFormat::D64);
                let is_default = fmt == DecimalFormat::D64;
                let (ptr, fallible) = match src {
                    LoweredValue::Scalar(v, info) if info.ty.is_float() => {
                        let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::F64);
                        let out = if is_default {
                            let imp = self.imports.dec_from_float();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[v64], Ty::Ptr)
                        } else {
                            let bits = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.bits())),
                            );
                            let scale = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.scale())),
                            );
                            let imp = self.imports.dec_from_float_ws();
                            self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[v64, bits, scale],
                                Ty::Ptr,
                            )
                        };
                        (out, true)
                    }
                    LoweredValue::Scalar(v, info) if matches!(info.policy, ScalarPolicy::Bits) => {
                        let raw = self.widen_scalar(&mut cursor.insts, v, info, Ty::I64);
                        let bits = self
                            .emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.bits())));
                        let scale = self
                            .emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.scale())));
                        let imp = self.imports.dec_from_bits_ws();
                        let out = self.call_rt_import_val(
                            &mut cursor.insts,
                            imp,
                            &[raw, bits, scale],
                            Ty::Ptr,
                        );
                        (out, false)
                    }
                    LoweredValue::Scalar(v, info) => {
                        let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::I64);
                        let out = if is_default {
                            let imp = self.imports.dec_from_int();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[v64], Ty::Ptr)
                        } else {
                            let bits = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.bits())),
                            );
                            let scale = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.scale())),
                            );
                            let imp = self.imports.dec_from_int_ws();
                            self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[v64, bits, scale],
                                Ty::Ptr,
                            )
                        };
                        (out, true)
                    }
                    LoweredValue::Handle {
                        ptr: txt,
                        kind: HandleKind::Text,
                    } => {
                        let out = if is_default {
                            let imp = self.imports.dec_from_text();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[txt], Ty::Ptr)
                        } else {
                            let bits = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.bits())),
                            );
                            let scale = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.scale())),
                            );
                            let imp = self.imports.dec_from_text_ws();
                            self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[txt, bits, scale],
                                Ty::Ptr,
                            )
                        };
                        (out, true)
                    }
                    LoweredValue::Handle {
                        ptr: inf,
                        kind: HandleKind::Inf,
                    } => {
                        let txt_imp = self.imports.inf_text();
                        let txt =
                            self.call_rt_import_val(&mut cursor.insts, txt_imp, &[inf], Ty::Ptr);
                        let out = if is_default {
                            let imp = self.imports.dec_from_text();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[txt], Ty::Ptr)
                        } else {
                            let bits = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.bits())),
                            );
                            let scale = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.scale())),
                            );
                            let imp = self.imports.dec_from_text_ws();
                            self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[txt, bits, scale],
                                Ty::Ptr,
                            )
                        };
                        (out, true)
                    }
                    _ => return Err(refuse("decimal-convert-src", &self.name)),
                };
                if fallible {
                    if has_recovery {
                        let failed = self.emit_parse_status_failed(&mut cursor.insts);
                        self.emit_decimal_convert_with_recovery(
                            failed,
                            destination,
                            conv,
                            dst_repr,
                            cursor,
                            completed,
                            |_, _, _| {
                                Ok(LoweredValue::Handle {
                                    ptr,
                                    kind: HandleKind::Decimal,
                                })
                            },
                        )?;
                        return Ok(true);
                    }
                    self.emit_parse_status_trap(cursor, completed, TrapKind::ConversionFailed);
                }
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                }
            }
            // Decimal -> Text
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                },
                ValueRepr::Handle(HandleKind::Text),
            ) => {
                let imp = self.imports.dec_text();
                let txt = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                LoweredValue::Handle {
                    ptr: txt,
                    kind: HandleKind::Text,
                }
            }
            // Decimal -> Inf
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                },
                ValueRepr::Handle(HandleKind::Inf),
            ) => {
                let mode = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(self.conversion_rounding_mode(conv, 2)),
                );
                let imp = self.imports.inf_from_dec();
                let inf = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, mode], Ty::Ptr);
                if has_recovery {
                    let failed = self.emit_parse_status_failed(&mut cursor.insts);
                    self.emit_decimal_convert_with_recovery(
                        failed,
                        destination,
                        conv,
                        dst_repr,
                        cursor,
                        completed,
                        |_, _, _| {
                            Ok(LoweredValue::Handle {
                                ptr: inf,
                                kind: HandleKind::Inf,
                            })
                        },
                    )?;
                    return Ok(true);
                }
                self.emit_parse_status_trap(cursor, completed, TrapKind::ConversionFailed);
                LoweredValue::Handle {
                    ptr: inf,
                    kind: HandleKind::Inf,
                }
            }
            // Decimal -> Bits / Int / Float
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                },
                ValueRepr::Scalar(dst_info),
            ) => {
                if matches!(dst_info.policy, ScalarPolicy::Bits) {
                    let fmt =
                        decimal_format_of_type(self.types, src_ty).unwrap_or(DecimalFormat::D64);
                    let bits =
                        self.emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.bits())));
                    let scale =
                        self.emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.scale())));
                    let imp = self.imports.dec_to_bits_ws();
                    let raw = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[ptr, bits, scale],
                        Ty::I64,
                    );
                    let out =
                        self.finish_scalar_to_dst(cursor, completed, raw, i64_info(), *dst_info);
                    LoweredValue::Scalar(out, *dst_info)
                } else if dst_info.ty.is_float() {
                    let dst_fmt = any_float_format(self.types, dst_ty);
                    let is_non_native =
                        dst_fmt.is_some_and(|f| f != FloatFormat::F32 && f != FloatFormat::F64);
                    let rounded = if is_non_native {
                        let narrow = self.emit_const(&mut cursor.insts, Constant::I32(0));
                        let imp = self.imports.dec_to_float();
                        let f64_val = self.call_rt_import_val(
                            &mut cursor.insts,
                            imp,
                            &[ptr, narrow],
                            Ty::F64,
                        );
                        let fmt = dst_fmt.unwrap_or(FloatFormat::F64);
                        let pf = self
                            .emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                        let policy = float_policy_of_type(self.types, dst_ty);
                        if matches!(policy, Some(FloatPolicy::Saturating)) {
                            let imp = self.imports.param_float_saturating_round();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[f64_val, pf], Ty::F64)
                        } else {
                            let imp = self.imports.param_float_round();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[f64_val, pf], Ty::F64)
                        }
                    } else {
                        let narrow = self.emit_const(
                            &mut cursor.insts,
                            Constant::I32(i32::from(dst_info.ty == Ty::F32)),
                        );
                        let imp = self.imports.dec_to_float();
                        self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, narrow], Ty::F64)
                    };
                    let checked = self.apply_float_policy_or_range(
                        cursor,
                        completed,
                        rounded,
                        f64_info(),
                        rounded,
                        f64_info(),
                        dst_ty,
                        conv,
                    )?;
                    let out = self.finish_scalar_to_dst(
                        cursor,
                        completed,
                        checked,
                        f64_info(),
                        *dst_info,
                    );
                    LoweredValue::Scalar(out, *dst_info)
                } else {
                    let (lo_i, hi_i) =
                        dst_info.int_range().map_or((i64::MIN, i64::MAX), |(l, h)| {
                            (
                                i64::try_from(l).unwrap_or(i64::MIN),
                                i64::try_from(h).unwrap_or(i64::MAX),
                            )
                        });
                    let mode = self.emit_const(
                        &mut cursor.insts,
                        Constant::I32(self.conversion_rounding_mode(conv, 2)),
                    );
                    let lo = self.emit_const(&mut cursor.insts, Constant::I64(lo_i));
                    let hi = self.emit_const(&mut cursor.insts, Constant::I64(hi_i));
                    let imp = self.imports.dec_to_int();
                    let raw = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[ptr, mode, lo, hi],
                        Ty::I64,
                    );
                    if has_recovery {
                        let failed = self.emit_parse_status_failed(&mut cursor.insts);
                        let dst_info = *dst_info;
                        self.emit_decimal_convert_with_recovery(
                            failed,
                            destination,
                            conv,
                            dst_repr,
                            cursor,
                            completed,
                            |this, cur, comp| {
                                let out =
                                    this.finish_scalar_to_dst(cur, comp, raw, i64_info(), dst_info);
                                Ok(LoweredValue::Scalar(out, dst_info))
                            },
                        )?;
                        return Ok(true);
                    }
                    self.emit_parse_status_trap(cursor, completed, TrapKind::ConversionFailed);
                    let out =
                        self.finish_scalar_to_dst(cursor, completed, raw, i64_info(), *dst_info);
                    LoweredValue::Scalar(out, *dst_info)
                }
            }
            _ => return Err(refuse("decimal-convert", &self.name)),
        };
        self.write_optional_dest(destination, out, cursor, completed)?;
        Ok(true)
    }

    fn emit_dec_store_trap_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        cond: ValId,
        dec_ptr: ValId,
        conv: &MirConversion,
        fmt: DecimalFormat,
    ) {
        let suffix = conv.store.as_ref().map_or_else(
            || format!(" -> {}", fmt.format_spelling("decimal")),
            |site| {
                let slot = site
                    .slot
                    .and_then(|sym| self.interner.map(|i| i.resolve(sym)));
                radix_mir::store_trap::store_trap_suffix(
                    site,
                    slot,
                    &fmt.format_spelling("decimal"),
                    false,
                )
            },
        );
        let suffix_data = self.data.intern_raw_utf8(&suffix);
        let suffix_len = i64::try_from(suffix.len()).unwrap_or(0);
        let trap_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        let term = Term::Branch {
            cond,
            then_bb: trap_bb,
            then_args: vec![],
            else_bb: cont_bb,
            else_args: vec![],
        };
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term,
        });
        let mut trap_insts = Vec::new();
        let s_ptr = self.emit_data_addr(&mut trap_insts, suffix_data);
        let s_len = self.emit_const(&mut trap_insts, Constant::I64(suffix_len));
        let imp = self.imports.dec_trap_store();
        self.call_rt_import_void(&mut trap_insts, imp, &[dec_ptr, s_ptr, s_len]);
        completed.push(Block {
            id: trap_bb,
            hint: BlockHint::Cold,
            params: vec![],
            insts: trap_insts,
            term: Term::Trap {
                kind: TrapKind::StoreOverflow,
                site: 0,
            },
        });
        cursor.cur_bb_id = cont_bb;
        cursor.block_vals.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn try_lower_inf_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        src_val: LoweredValue,
        dst_ty: TypeId,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let out = match (src_val, dst_repr) {
            // Int / Float / Text / Bytes / Value -> Inf
            (src, ValueRepr::Handle(HandleKind::Inf)) => {
                let ptr = match src {
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Inf,
                    } => ptr,
                    LoweredValue::Scalar(v, info) if info.ty.is_float() => {
                        let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::F64);
                        let mode = self.emit_const(
                            &mut cursor.insts,
                            Constant::I32(self.conversion_rounding_mode(conv, 3)),
                        );
                        let imp = self.imports.inf_from_float();
                        let out =
                            self.call_rt_import_val(&mut cursor.insts, imp, &[v64, mode], Ty::Ptr);
                        self.emit_parse_status_trap(cursor, completed, TrapKind::ConversionFailed);
                        out
                    }
                    LoweredValue::Scalar(v, info) => {
                        self.coerce_to_inf(LoweredValue::Scalar(v, info), &mut cursor.insts)?
                    }
                    LoweredValue::Handle {
                        ptr: txt,
                        kind: HandleKind::Text,
                    } => {
                        let radix = self.emit_const(
                            &mut cursor.insts,
                            Constant::I32(self.conversion_radix_hint(conv)),
                        );
                        let imp = self.imports.inf_parse();
                        let out =
                            self.call_rt_import_val(&mut cursor.insts, imp, &[txt, radix], Ty::Ptr);
                        self.emit_parse_status_trap(cursor, completed, TrapKind::ConversionFailed);
                        out
                    }
                    LoweredValue::Handle {
                        ptr: bytes,
                        kind: HandleKind::Bytes,
                    } => {
                        let be = self.emit_const(&mut cursor.insts, Constant::I32(0));
                        let imp = self.imports.inf_from_bytes();
                        self.call_rt_import_val(&mut cursor.insts, imp, &[bytes, be], Ty::Ptr)
                    }
                    LoweredValue::Handle {
                        ptr: valor,
                        kind: HandleKind::Value,
                    } => {
                        let imp = self.imports.inf_unbox();
                        let out =
                            self.call_rt_import_val(&mut cursor.insts, imp, &[valor], Ty::Ptr);
                        let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                        let bad = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, out, null);
                        self.emit_trap_branch(cursor, completed, bad, TrapKind::ConversionFailed);
                        out
                    }
                    _ => return Err(refuse("inf-convert-src", &self.name)),
                };
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                }
            }
            // Inf -> Text
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Handle(HandleKind::Text),
            ) => {
                let imp = self.imports.inf_text();
                let txt = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                LoweredValue::Handle {
                    ptr: txt,
                    kind: HandleKind::Text,
                }
            }
            // Inf -> Bytes
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Handle(HandleKind::Bytes),
            ) => {
                let be = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let imp = self.imports.inf_to_bytes();
                let bytes = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, be], Ty::Ptr);
                LoweredValue::Handle {
                    ptr: bytes,
                    kind: HandleKind::Bytes,
                }
            }
            // Inf -> Value
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Handle(HandleKind::Value),
            ) => {
                let imp = self.imports.inf_box();
                let boxed = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                LoweredValue::Handle {
                    ptr: boxed,
                    kind: HandleKind::Value,
                }
            }
            // Inf -> Float or fixed Int
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                },
                ValueRepr::Scalar(dst_info),
            ) => {
                if dst_info.ty.is_float() {
                    let fmt = any_float_format(self.types, dst_ty).unwrap_or(FloatFormat::F64);
                    let f64_val = if fmt == FloatFormat::F64 {
                        let imp = self.imports.inf_to_float();
                        self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::F64)
                    } else {
                        let code = if fmt == FloatFormat::F32 {
                            1
                        } else if fmt == FloatFormat::F16 {
                            2
                        } else if fmt == FloatFormat::BF16 {
                            3
                        } else {
                            0
                        };
                        let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                        let imp = self.imports.inf_float();
                        let raw = self.call_rt_import_val(
                            &mut cursor.insts,
                            imp,
                            &[ptr, code_val],
                            Ty::F64,
                        );
                        if code == 0 {
                            let pf = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(pack_float_format(fmt)),
                            );
                            let rnd = self.imports.param_float_round();
                            self.call_rt_import_val(&mut cursor.insts, rnd, &[raw, pf], Ty::F64)
                        } else {
                            raw
                        }
                    };
                    let out = self.finish_scalar_to_dst(
                        cursor,
                        completed,
                        f64_val,
                        f64_info(),
                        *dst_info,
                    );
                    LoweredValue::Scalar(out, *dst_info)
                } else if dst_info.is_unsigned() && dst_info.bit_width == 64 {
                    let imp = self.imports.inf_to_u64();
                    let raw = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::I64);
                    self.emit_inf_store_status_trap(cursor, completed, ptr, conv, *dst_info);
                    LoweredValue::Scalar(raw, *dst_info)
                } else {
                    let (lo_i, hi_i) =
                        dst_info.int_range().map_or((i64::MIN, i64::MAX), |(l, h)| {
                            (
                                i64::try_from(l).unwrap_or(i64::MIN),
                                i64::try_from(h).unwrap_or(i64::MAX),
                            )
                        });
                    let lo = self.emit_const(&mut cursor.insts, Constant::I64(lo_i));
                    let hi = self.emit_const(&mut cursor.insts, Constant::I64(hi_i));
                    let imp = self.imports.inf_to_int();
                    let raw =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, lo, hi], Ty::I64);
                    self.emit_inf_store_status_trap(cursor, completed, ptr, conv, *dst_info);
                    let out =
                        self.finish_scalar_to_dst(cursor, completed, raw, i64_info(), *dst_info);
                    LoweredValue::Scalar(out, *dst_info)
                }
            }
            _ => return Err(refuse("inf-convert", &self.name)),
        };
        self.write_optional_dest(destination, out, cursor, completed)?;
        Ok(true)
    }

    fn emit_inf_store_status_trap(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        inf_ptr: ValId,
        conv: &MirConversion,
        dst_info: ScalarInfo,
    ) {
        let status_imp = self.imports.numeric_parse_status();
        let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
        let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
        let marker = if dst_info.is_unsigned() {
            format!("u{}", dst_info.bit_width)
        } else {
            format!("i{}", dst_info.bit_width)
        };
        let suffix = conv.store.as_ref().map_or_else(
            || format!(" -> {marker} (integer overflow)"),
            |site| {
                let slot = site
                    .slot
                    .and_then(|sym| self.interner.map(|i| i.resolve(sym)));
                let mut s = radix_mir::store_trap::store_trap_suffix(site, slot, &marker, false);
                s.push_str(" (integer overflow)");
                s
            },
        );
        let suffix_data = self.data.intern_raw_utf8(&suffix);
        let suffix_len = i64::try_from(suffix.len()).unwrap_or(0);
        let trap_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond: failed,
                then_bb: trap_bb,
                then_args: vec![],
                else_bb: cont_bb,
                else_args: vec![],
            },
        });
        let mut trap_insts = Vec::new();
        let s_ptr = self.emit_data_addr(&mut trap_insts, suffix_data);
        let s_len = self.emit_const(&mut trap_insts, Constant::I64(suffix_len));
        let uns = self.emit_const(
            &mut trap_insts,
            Constant::I8(i8::from(dst_info.is_unsigned())),
        );
        let trap_imp = self.imports.inf_trap_store();
        self.call_rt_import_void(&mut trap_insts, trap_imp, &[inf_ptr, s_ptr, s_len, uns]);
        completed.push(Block {
            id: trap_bb,
            hint: BlockHint::Cold,
            params: vec![],
            insts: trap_insts,
            term: Term::Trap {
                kind: TrapKind::StoreOverflow,
                site: 0,
            },
        });
        cursor.cur_bb_id = cont_bb;
        cursor.block_vals.clear();
    }

    fn try_lower_rational_convert(
        &mut self,
        destination: &Option<MirPlace>,
        src_val: LoweredValue,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let out = match (src_val, dst_repr) {
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Rational,
                },
                ValueRepr::Handle(HandleKind::Text),
            ) => {
                let imp = self.imports.rational_text();
                let txt = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                LoweredValue::Handle {
                    ptr: txt,
                    kind: HandleKind::Text,
                }
            }
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Rational,
                },
                ValueRepr::Scalar(dst_info),
            ) if dst_info.ty.is_float() => {
                let imp = self.imports.rational_to_float();
                let f64_val = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::F64);
                let out =
                    self.finish_scalar_to_dst(cursor, completed, f64_val, f64_info(), *dst_info);
                LoweredValue::Scalar(out, *dst_info)
            }
            (
                LoweredValue::Handle {
                    ptr: txt,
                    kind: HandleKind::Text,
                },
                ValueRepr::Handle(HandleKind::Rational),
            ) => {
                let imp = self.imports.rational_parse();
                let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[txt], Ty::Ptr);
                self.emit_parse_status_trap(cursor, completed, TrapKind::ConversionFailed);
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Rational,
                }
            }
            (src, ValueRepr::Handle(HandleKind::Rational)) => {
                let ptr = self.coerce_to_rational(src, &mut cursor.insts)?;
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Rational,
                }
            }
            _ => return Err(refuse("rational-convert", &self.name)),
        };
        self.write_optional_dest(destination, out, cursor, completed)?;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "numerics_test.rs"]
mod tests;
