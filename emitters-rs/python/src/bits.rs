//! Raw-bits (`b8 b16 b32 b64`) operations: a value is a non-negative `int`
//! held inside its N bits, and every operation acts at that width, never wider.

use crate::PythonCodegen;
use crate::error::not_yet;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirUnOp};
use radix_types::numeric_width::NumericWidth;
use radix_types::{Primitive, Type, TypeId};

/// The checked scalar reads of the flat carriers: a list or text index past
/// its end is the runner's trap, worded like the runner's, raised as
/// `FaberTrap` so `cape` cannot catch it. `{trap_class}` is replaced with the
/// program-logic class at write time.
pub(crate) const AT_HELPERS: &str = r#"def _faber_list_at(xs, i):
    if 0 <= i < len(xs):
        return xs[i]
    raise FaberTrap("array index out of bounds", {trap_class})

def _faber_list_geti(xs, i):
    if 0 <= i < len(xs):
        return xs[i]
    raise FaberTrap("{negative_index}" if i < 0 else "array index out of bounds", {trap_class})

def _faber_list_set(xs, i, value):
    if 0 <= i < len(xs):
        xs[i] = value
        return
    raise FaberTrap("array index out of bounds", {trap_class})

def _faber_text_at(s, i):
    if 0 <= i < len(s):
        return s[i]
    raise FaberTrap("text index out of bounds", {trap_class})

def _faber_text_geti(s, i):
    if 0 <= i < len(s):
        return s[i]
    raise FaberTrap("{negative_index}" if i < 0 else "text index out of bounds", {trap_class})
"#;

/// The helpers a unit that names a raw-bits type may call. The trap raises
/// carry `{trap_class}`, replaced with the program-logic class at write time.
pub(crate) const HELPERS: &str = r#"def _faber_bshl(a, n, bits):
    if n < 0:
        raise FaberTrap("negative shift count", {trap_class})
    return (a << n) & ((1 << bits) - 1) if n < bits else 0

def _faber_bshr(a, n, bits):
    if n < 0:
        raise FaberTrap("negative shift count", {trap_class})
    return a >> n if n < bits else 0

def _faber_window(xs, lo, hi, inclusive, step=1, text=False):
    if step <= 0:
        raise FaberTrap("interval step must be positive" if text else "range step must be positive", {trap_class})
    if lo < 0 or hi < 0:
        raise FaberTrap("{negative_index}", {trap_class})
    end = hi + 1 if inclusive else hi
    if lo > end or end > len(xs):
        if text:
            raise FaberTrap("text range %d‥%d outside 0‥%d" % (lo, end, len(xs)), {trap_class})
        raise FaberTrap("list range %d‥%d outside 0‥%d" % (lo, end, len(xs)), {trap_class})
    return xs[lo:end:step]

def _faber_pack(value, kind, bits, big, _struct=__import__("struct")):
    order = "big" if big else "little"
    if kind == "g":
        value = _struct.unpack("<I", _struct.pack("<f", value))[0] >> 16
        return value.to_bytes(2, order)
    if kind == "f":
        return _struct.pack((">" if big else "<") + {16: "e", 32: "f", 64: "d"}[bits], value)
    return (value & ((1 << bits) - 1)).to_bytes(bits // 8, order)

def _faber_unpack(chunk, kind, bits, big, _struct=__import__("struct")):
    order = "big" if big else "little"
    if kind == "g":
        return _struct.unpack("<f", _struct.pack("<I", int.from_bytes(chunk, order) << 16))[0]
    if kind == "f":
        return _struct.unpack((">" if big else "<") + {16: "e", 32: "f", 64: "d"}[bits], chunk)[0]
    value = int.from_bytes(chunk, order)
    if kind == "i" and value >= 1 << (bits - 1):
        value -= 1 << bits
    return value

def _faber_regroup(xs, from_kind, from_bits, to_kind, to_bits, big):
    data = b"".join(_faber_pack(x, from_kind, from_bits, big) for x in xs)
    size = to_bits // 8
    if len(data) % size:
        raise FaberTrap("byte stream does not divide into elements", {trap_class})
    return [_faber_unpack(data[i:i + size], to_kind, to_bits, big) for i in range(0, len(data), size)]

def _faber_from_bytes(xs, kind, bits, big, recover):
    if len(xs) != bits // 8:
        if recover is None:
            raise FaberError("byte window does not match the element width")
        return recover()
    return _faber_unpack(bytes(xs), kind, bits, big)

def _faber_utf_encode(text, bits):
    if bits == 8:
        return list(text.encode("utf-8"))
    codec = "utf-16-le" if bits == 16 else "utf-32-le"
    data = text.encode(codec)
    size = bits // 8
    return [int.from_bytes(data[i:i + size], "little") for i in range(0, len(data), size)]

def _faber_bound(value, capacity, recover, message):
    if len(value) > capacity:
        if recover is None:
            raise FaberError(message)
        return recover()
    return value

def _faber_bound_list(value, capacity, recover):
    if len(value) > capacity:
        if recover is None:
            raise FaberError("list to bounded list conversion failed")
        return recover()
    return value

def _faber_inf_to_bytes(value, big):
    length = ((value + 1).bit_length() + 8) // 8 if value < 0 else (value.bit_length() + 8) // 8
    return list(value.to_bytes(length, "big" if big else "little", signed=True))

def _faber_inf_from_bytes(xs, big):
    return int.from_bytes(bytes(xs), "big" if big else "little", signed=True)

def _faber_utf_decode(xs, bits, recover):
    try:
        codec = {8: "utf-8", 16: "utf-16-le", 32: "utf-32-le"}[bits]
        return b"".join(x.to_bytes(bits // 8, "little") for x in xs).decode(codec)
    except UnicodeDecodeError:
        if recover is None:
            raise FaberError("list<b8> to text conversion failed" if bits == 8 else "bits list to text conversion failed")
        return recover()

def _faber_ascii_from_text(text, recover):
    if all(ord(ch) < 128 for ch in text):
        return text
    if recover is None:
        raise FaberError("text to ascii conversion failed")
    return recover()

def _faber_ascii_decode(xs, recover):
    if all(0 <= b <= 127 for b in xs):
        return bytes(xs).decode("ascii")
    if recover is None:
        raise FaberError("list<b8> to ascii conversion failed")
    return recover()
"#;

/// The raw-bits helpers with the program-logic trap class substituted in.
#[must_use]
pub(crate) fn helpers_text() -> String {
    HELPERS
        .replace(
            "{trap_class}",
            &crate::trap::program_logic_class().to_string(),
        )
        .replace(
            "{negative_index}",
            radix_runtime_contract::trap::text::NEGATIVE_INDEX,
        )
}

/// The checked scalar reads with the program-logic trap class substituted in.
#[must_use]
pub(crate) fn at_helpers_text() -> String {
    AT_HELPERS
        .replace(
            "{trap_class}",
            &crate::trap::program_logic_class().to_string(),
        )
        .replace(
            "{negative_index}",
            radix_runtime_contract::trap::text::NEGATIVE_INDEX,
        )
}

/// Whether the unit shifts raw bits, takes a byte window, or converts to or
/// from raw bits (a value of a bits type or a list of them): then the helpers
/// are written.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &radix_hir::HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl Finder<'_, '_> {
        fn mentions_bits(&self, ty: Option<TypeId>) -> bool {
            let Some(ty) = ty else {
                return false;
            };
            match crate::arith::peel_type(self.codegen, ty) {
                Type::Bits(_) | Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => {
                    true
                }
                Type::Array(element) | Type::BoundedArray { element, .. } => {
                    self.mentions_bits(Some(*element))
                }
                _ => false,
            }
        }
    }
    impl radix_hir::visit::HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Binary(HirBinOp::Shl | HirBinOp::Shr, lhs, _)
                    if width_of(self.codegen, lhs).is_some() =>
                {
                    self.found = true;
                }
                HirExpressionKind::Index(_, index)
                    if matches!(index.kind, HirExpressionKind::Range { .. }) =>
                {
                    self.found = true;
                }
                HirExpressionKind::Conversion { source, target, .. } => {
                    let HirConversionTarget::Type(ty) = target;
                    if self.mentions_bits(source.ty)
                        || self.mentions_bits(Some(*ty))
                        || is_text_to_ascii(self.codegen, source.ty, *ty)
                    {
                        self.found = true;
                    }
                    if matches!(
                        crate::arith::peel_type(self.codegen, *ty),
                        Type::BoundedString { .. } | Type::BoundedBytes { .. }
                    ) {
                        self.found = true;
                    }
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    radix_hir::visit::HirVisitor::visit_program(&mut finder, hir);
    finder.found
}

/// Whether any expression reads a list or text through a scalar index: the
/// checked `_faber_list_at`/`_faber_text_at` helpers are needed. Window
/// reads (`xs[lo‥hi]`) are `_faber_window`'s and do not count.
pub(crate) fn module_uses_at(codegen: &PythonCodegen<'_>, hir: &radix_hir::HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl Finder<'_, '_> {
        fn scalar_indexed(&self, recv: &radix_hir::HirExpression) -> bool {
            let Some(ty) = recv.ty else {
                return false;
            };
            matches!(
                crate::arith::peel_type(self.codegen, ty),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::Vector(..)
                    | Type::BoundedBytes { .. }
                    | Type::Primitive(Primitive::String | Primitive::Ascii)
                    | Type::BoundedAscii { .. }
                    | Type::BoundedString { .. }
            )
        }
    }
    impl radix_hir::visit::HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let HirExpressionKind::Index(recv, index) = &expr.kind
                && !matches!(index.kind, HirExpressionKind::Range { .. })
                && self.scalar_indexed(recv)
            {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    radix_hir::visit::HirVisitor::visit_program(&mut finder, hir);
    finder.found
}

/// The width in bits of a raw-bits expression, `None` for any other type.
pub(crate) fn width_of(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> Option<u32> {
    match crate::arith::peel_type(codegen, expr.ty?) {
        Type::Bits(width) if width.bits() <= 128 => Some(width.bits()),
        _ => None,
    }
}

/// Emit `lhs op rhs` over raw bits, or report that the operator is not a bit
/// operation (`Ok(false)`): the caller then lowers it as it would any integer.
pub(crate) fn write_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(bits) = width_of(codegen, lhs) else {
        return Ok(false);
    };
    match op {
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
            let token = match op {
                HirBinOp::BitAnd => "&",
                HirBinOp::BitOr => "|",
                _ => "^",
            };
            writer.write("(");
            generate_expr(codegen, lhs, writer)?;
            writer.write(&format!(" {token} "));
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        HirBinOp::Shl | HirBinOp::Shr => {
            if let Some(shift) = crate::arith::nonneg_int_literal(rhs)
                && shift < u64::from(bits)
            {
                if op == HirBinOp::Shl {
                    let mask = if bits == 128 {
                        u128::MAX
                    } else {
                        (1_u128 << bits) - 1
                    };
                    writer.write("((");
                    generate_expr(codegen, lhs, writer)?;
                    writer.write(&format!(" << {shift}) & 0x{mask:x})"));
                } else {
                    writer.write("(");
                    generate_expr(codegen, lhs, writer)?;
                    writer.write(&format!(" >> {shift})"));
                }
                return Ok(true);
            }
            let helper = if op == HirBinOp::Shl {
                "_faber_bshl"
            } else {
                "_faber_bshr"
            };
            writer.write(&format!("{helper}("));
            generate_expr(codegen, lhs, writer)?;
            writer.write(", ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(&format!(", {bits})"));
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Emit `∼ inner` over raw bits: flip exactly N bits.
pub(crate) fn write_not(
    codegen: &PythonCodegen<'_>,
    op: HirUnOp,
    inner: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if op != HirUnOp::BitNot {
        return Ok(false);
    }
    let Some(bits) = width_of(codegen, inner) else {
        return Ok(false);
    };
    writer.write("(");
    generate_expr(codegen, inner, writer)?;
    writer.write(&format!(" ^ {})", (1u128 << bits) - 1));
    Ok(true)
}

/// How an element is stored: raw bits, an unsigned or signed integer, or a float.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Elem {
    Bits(u32),
    Unsigned(u32),
    Signed(u32),
    Float(u32),
    /// `bf16`: the high half of an `f32`.
    BrainFloat,
}

impl Elem {
    fn bits(self) -> u32 {
        match self {
            Self::Bits(n) | Self::Unsigned(n) | Self::Signed(n) | Self::Float(n) => n,
            Self::BrainFloat => 16,
        }
    }

    /// The `_faber_pack` kind tag: unsigned for raw bits and unsigned integers.
    fn tag(self) -> &'static str {
        match self {
            Self::Bits(_) | Self::Unsigned(_) => "u",
            Self::Signed(_) => "i",
            Self::Float(_) => "f",
            Self::BrainFloat => "g",
        }
    }
}

fn elem_of(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<Elem> {
    Some(match crate::arith::peel_type(codegen, ty) {
        Type::Bits(width) => Elem::Bits(width.bits()),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            NumericWidth::U8 => Elem::Unsigned(8),
            NumericWidth::U16 => Elem::Unsigned(16),
            NumericWidth::U32 => Elem::Unsigned(32),
            NumericWidth::U64 => Elem::Unsigned(64),
            NumericWidth::I8 => Elem::Signed(8),
            NumericWidth::I16 => Elem::Signed(16),
            NumericWidth::I32 => Elem::Signed(32),
            NumericWidth::I64 => Elem::Signed(64),
            _ => return None,
        },
        Type::SizedNumeric(Primitive::Float, width) => match width {
            NumericWidth::F16 => Elem::Float(16),
            NumericWidth::BF16 => Elem::BrainFloat,
            NumericWidth::F32 => Elem::Float(32),
            NumericWidth::F64 => Elem::Float(64),
            _ => return None,
        },
        // A policy word converts into the bit pattern of its own width: the
        // carrier only ever holds in-range values, so the unsigned widths are
        // their own pattern and a signed width reinterprets through the same
        // signed rows a sized integer takes.
        Type::ModularWord(width) | Type::SaturatingWord(width) => match width {
            NumericWidth::U8 => Elem::Unsigned(8),
            NumericWidth::U16 => Elem::Unsigned(16),
            NumericWidth::U32 => Elem::Unsigned(32),
            NumericWidth::U64 => Elem::Unsigned(64),
            NumericWidth::I8 => Elem::Signed(8),
            NumericWidth::I16 => Elem::Signed(16),
            NumericWidth::I32 => Elem::Signed(32),
            NumericWidth::I64 => Elem::Signed(64),
            _ => return None,
        },
        Type::Primitive(Primitive::Float) => Elem::Float(64),
        _ => return None,
    })
}

/// The scalar kind of a list's elements; a bounded byte buffer holds raw
/// bytes.
fn list_elem(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<Elem> {
    match crate::arith::peel_type(codegen, ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => elem_of(codegen, *element),
        Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => Some(Elem::Bits(8)),
        _ => None,
    }
}

/// The literal capacity of a bounded text or byte buffer.
fn capacity_of(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<u64> {
    let (Type::BoundedString { capacity } | Type::BoundedBytes { capacity }) =
        crate::arith::peel_type(codegen, ty)
    else {
        return None;
    };
    match codegen.types.get_index(*capacity) {
        radix_types::IndexExpr::Literal(width) => Some(*width),
        _ => None,
    }
}

fn list_capacity(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<u64> {
    let Type::BoundedArray { capacity, .. } = crate::arith::peel_type(codegen, ty) else {
        return None;
    };
    match codegen.types.get_index(*capacity) {
        radix_types::IndexExpr::Literal(width) => Some(*width),
        _ => None,
    }
}

/// Whether `source` converts into the bounded `target` by a length check:
/// `Some(true)` for text into a bounded text, `Some(false)` for a byte list
/// into a bounded byte buffer.
fn bounded_source(codegen: &PythonCodegen<'_>, source: TypeId, target: TypeId) -> Option<bool> {
    let source_ty = crate::arith::peel_type(codegen, source);
    match crate::arith::peel_type(codegen, target) {
        Type::BoundedString { .. }
            if matches!(
                source_ty,
                Type::Primitive(Primitive::String) | Type::BoundedString { .. }
            ) =>
        {
            Some(true)
        }
        Type::BoundedBytes { .. } => match list_elem(codegen, source) {
            Some(Elem::Bits(8) | Elem::Unsigned(8)) => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// Emit one scalar of `from` as the same bit pattern read as `to`.
fn write_scalar(
    from: Elem,
    to: Elem,
    operand: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if from.bits() != to.bits() {
        return Err(not_yet(
            "bits_conversion",
            "a scalar bit reinterpretation between different widths",
        ));
    }
    let bits = from.bits();
    match (from, to) {
        (Elem::Float(_) | Elem::BrainFloat, Elem::Float(_) | Elem::BrainFloat) => {
            writer.write(operand);
        }
        (Elem::Float(_) | Elem::BrainFloat, _) => writer.write(&format!(
            "_faber_unpack(_faber_pack({operand}, \"{}\", {bits}, False), \"{}\", {bits}, False)",
            from.tag(),
            to.tag()
        )),
        (_, Elem::Float(_) | Elem::BrainFloat) => writer.write(&format!(
            "_faber_unpack(_faber_pack({operand}, \"u\", {bits}, False), \"{}\", {bits}, False)",
            to.tag()
        )),
        (Elem::Signed(_), Elem::Bits(_) | Elem::Unsigned(_)) => {
            writer.write(&format!("({operand} & {})", (1u128 << bits) - 1));
        }
        (Elem::Bits(_) | Elem::Unsigned(_), Elem::Signed(_)) => {
            writer.write(&format!(
                "(({operand}) - {} if ({operand}) >= {} else ({operand}))",
                1u128 << bits,
                1u128 << (bits - 1)
            ));
        }
        _ => writer.write(operand),
    }
    Ok(())
}

/// Whether a type is the unbounded integer `inf`.
fn is_inf(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    radix_types::numeric_width::numerus_integer_width(codegen.types, ty)
        .is_some_and(NumericWidth::is_unbounded)
}

/// A `via le` / `via be` hint: `Some(big_endian)`.
fn endian(codegen: &PythonCodegen<'_>, params: &[radix_lexer::Symbol]) -> Option<bool> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "le" => Some(false),
            "be" => Some(true),
            _ => None,
        })
}

fn render(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> Result<String, CodegenError> {
    let mut writer = CodeWriter::new();
    generate_expr(codegen, expr, &mut writer)?;
    Ok(writer.finish())
}

fn is_text_to_ascii(codegen: &PythonCodegen<'_>, source: Option<TypeId>, target: TypeId) -> bool {
    source.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, ty),
            Type::Primitive(Primitive::String)
        )
    }) && matches!(
        crate::arith::peel_type(codegen, target),
        Type::Primitive(Primitive::Ascii)
    )
}

/// Whether a bits or text-to-ascii conversion can raise `FaberError`.
/// Returns `None` for conversions handled elsewhere.
pub(crate) fn conversion_can_fail(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
) -> Option<bool> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        route: None,
        implicit: None,
        ..
    } = &expr.kind
    else {
        return None;
    };
    let source_ty = source.ty?;
    let big = endian(codegen, params);
    if let Some(_big_endian) = big
        && is_inf(codegen, source_ty)
        && matches!(
            crate::arith::peel_type(codegen, *target),
            Type::Array(element) | Type::BoundedArray { element, .. }
                if elem_of(codegen, *element) == Some(Elem::Bits(8))
        )
    {
        return Some(false);
    }
    if big.is_some()
        && list_elem(codegen, source_ty) == Some(Elem::Bits(8))
        && is_inf(codegen, *target)
    {
        return Some(false);
    }
    if capacity_of(codegen, *target).is_some()
        && params.is_empty()
        && bounded_source(codegen, source_ty, *target).is_some()
    {
        return Some(true);
    }
    if big.is_some()
        && let Some(capacity) = capacity_of(codegen, *target)
        && let Some(from) = elem_of(codegen, source_ty)
        && u64::from(from.bits() / 8) == capacity
    {
        return Some(false);
    }
    if params.is_empty()
        && matches!(
            crate::arith::peel_type(codegen, source_ty),
            Type::BoundedString { .. } | Type::BoundedAscii { .. }
        )
        && matches!(
            crate::arith::peel_type(codegen, *target),
            Type::Primitive(Primitive::String)
        )
    {
        return Some(false);
    }
    if let (Some(from), Some(to)) = (elem_of(codegen, source_ty), elem_of(codegen, *target))
        && matches!(from, Elem::Bits(_)) != matches!(to, Elem::Bits(_))
        && params.is_empty()
    {
        return Some(false);
    }
    if list_elem(codegen, source_ty) == Some(Elem::Bits(8))
        && elem_of(codegen, *target).is_some()
        && big.is_some()
    {
        return Some(true);
    }
    if let (Some(from), Some(to)) = (list_elem(codegen, source_ty), list_elem(codegen, *target))
        && (matches!(from, Elem::Bits(_)) || matches!(to, Elem::Bits(_)))
    {
        return Some(
            from.bits() == to.bits() && big.is_none() && list_capacity(codegen, *target).is_some(),
        );
    }
    let to_text = matches!(
        crate::arith::peel_type(codegen, *target),
        Type::Primitive(Primitive::String)
    );
    let from_text = matches!(
        crate::arith::peel_type(codegen, source_ty),
        Type::Primitive(Primitive::String | Primitive::Ascii)
    );
    let to_ascii = matches!(
        crate::arith::peel_type(codegen, *target),
        Type::Primitive(Primitive::Ascii)
    );
    if is_text_to_ascii(codegen, Some(source_ty), *target) {
        return Some(true);
    }
    if to_ascii && list_elem(codegen, source_ty) == Some(Elem::Bits(8)) {
        return Some(true);
    }
    if from_text
        && let Some(Elem::Bits(bits)) = list_elem(codegen, *target)
        && matches!(bits, 8 | 16 | 32)
    {
        return Some(false);
    }
    if to_text
        && let Some(Elem::Bits(bits)) = list_elem(codegen, source_ty)
        && matches!(bits, 8 | 16 | 32)
    {
        return Some(true);
    }
    None
}

/// A conversion that touches raw bits: a scalar reinterpretation, a list of
/// bits regrouped through a byte order, or the UTF encode and decode of text.
/// `Ok(false)` leaves every other conversion to the general rows.
///
/// # Errors
///
/// Returns a [`CodegenError`] for a bit conversion this target does not lower.
pub(crate) fn generate_conversio(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return Ok(false);
    };
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let big = endian(codegen, params);
    let conversion = BitConversion {
        source,
        source_ty,
        target: *target,
        params,
        recovery: recovery.as_deref(),
        big,
    };
    Ok(write_bounded_conversion(codegen, &conversion, writer)?
        || write_scalar_conversion(codegen, &conversion, writer)?
        || write_list_conversion(codegen, &conversion, writer)?
        || write_text_conversion(codegen, &conversion, writer)?)
}

/// The operands and hints shared by the raw-bit conversion rows.
struct BitConversion<'e> {
    source: &'e HirExpression,
    source_ty: TypeId,
    target: TypeId,
    params: &'e [radix_lexer::Symbol],
    recovery: Option<&'e HirExpression>,
    big: Option<bool>,
}

fn write_bounded_conversion(
    codegen: &PythonCodegen<'_>,
    conversion: &BitConversion<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let BitConversion {
        source,
        source_ty,
        target,
        params,
        recovery,
        big,
        ..
    } = *conversion;
    // `inf ↦ list<b8> via be/le`: the minimal two's-complement bytes, and the
    // inverse `list<b8> ↦ inf via be/le`.
    if let Some(big_endian) = big
        && is_inf(codegen, source_ty)
        && matches!(
            crate::arith::peel_type(codegen, target),
            Type::Array(element) | Type::BoundedArray { element, .. }
                if elem_of(codegen, *element) == Some(Elem::Bits(8))
        )
    {
        writer.write(&format!(
            "_faber_inf_to_bytes({}, {})",
            render(codegen, source)?,
            if big_endian { "True" } else { "False" }
        ));
        return Ok(true);
    }
    if let Some(big_endian) = big
        && list_elem(codegen, source_ty) == Some(Elem::Bits(8))
        && is_inf(codegen, target)
    {
        writer.write(&format!(
            "_faber_inf_from_bytes({}, {})",
            render(codegen, source)?,
            if big_endian { "True" } else { "False" }
        ));
        return Ok(true);
    }
    // A capacity-checked text or byte buffer: the value itself when it fits.
    if let Some(capacity) = capacity_of(codegen, target)
        && params.is_empty()
        && let Some(source_text) = bounded_source(codegen, source_ty, target)
    {
        let recover = match recovery {
            Some(recovery) => format!("lambda: {}", render(codegen, recovery)?),
            None => "None".to_owned(),
        };
        let operand = render(codegen, source)?;
        let operand = if source_text {
            operand
        } else {
            format!("list({operand})")
        };
        let message = if source_text {
            radix_runtime_contract::trap::text::TEXTUS_TO_BOUNDED_TEXTUS_FAILED
        } else {
            radix_runtime_contract::trap::text::BYTES_TO_BOUNDED_FAILED
        };
        writer.write(&format!(
            "_faber_bound({operand}, {capacity}, {recover}, \"{message}\")"
        ));
        return Ok(true);
    }
    // A numeric scalar written into an exact-width bounded bytes
    // (`u16 ↦ bytes<2> via le`): the capacity is the scalar's byte width.
    if let Some(big_endian) = big
        && let Some(capacity) = capacity_of(codegen, target)
        && let Some(from) = elem_of(codegen, source_ty)
        && u64::from(from.bits() / 8) == capacity
    {
        writer.write(&format!(
            "list(_faber_pack({}, \"{}\", {}, {}))",
            render(codegen, source)?,
            from.tag(),
            from.bits(),
            if big_endian { "True" } else { "False" }
        ));
        return Ok(true);
    }
    // A bounded text read back as text is the same string.
    if params.is_empty()
        && matches!(
            crate::arith::peel_type(codegen, source_ty),
            Type::BoundedString { .. } | Type::BoundedAscii { .. }
        )
        && matches!(
            crate::arith::peel_type(codegen, target),
            Type::Primitive(Primitive::String)
        )
    {
        writer.write(&render(codegen, source)?);
        return Ok(true);
    }
    Ok(false)
}

fn write_scalar_conversion(
    codegen: &PythonCodegen<'_>,
    conversion: &BitConversion<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let BitConversion {
        source,
        source_ty,
        target,
        params,
        big,
        recovery,
    } = *conversion;
    // Scalars.
    if let (Some(from), Some(to)) = (elem_of(codegen, source_ty), elem_of(codegen, target))
        && matches!(from, Elem::Bits(_)) != matches!(to, Elem::Bits(_))
        && params.is_empty()
    {
        write_scalar(from, to, &render(codegen, source)?, writer)?;
        return Ok(true);
    }
    // A byte list read as one scalar through a byte order.
    if let Some(from_elem) = list_elem(codegen, source_ty)
        && from_elem == Elem::Bits(8)
        && let Some(to) = elem_of(codegen, target)
        && let Some(big) = big
    {
        writer.write(&format!(
            "_faber_from_bytes({}, \"{}\", {}, {}, {})",
            render(codegen, source)?,
            to.tag(),
            to.bits(),
            if big { "True" } else { "False" },
            match recovery {
                Some(recovery) => format!("lambda: {}", render(codegen, recovery)?),
                None => "None".to_owned(),
            }
        ));
        return Ok(true);
    }
    Ok(false)
}

fn write_list_conversion(
    codegen: &PythonCodegen<'_>,
    conversion: &BitConversion<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let BitConversion {
        source,
        source_ty,
        target,
        big,
        recovery,
        ..
    } = *conversion;
    // Lists of scalars.
    if let (Some(from_elem), Some(to_elem)) =
        (list_elem(codegen, source_ty), list_elem(codegen, target))
        && let (from, to) = (from_elem, to_elem)
        && (matches!(from, Elem::Bits(_)) || matches!(to, Elem::Bits(_)))
    {
        let operand = render(codegen, source)?;
        if from.bits() == to.bits() && big.is_none() {
            let mapped = if from == to
                || (from.tag() == to.tag() && !matches!(from, Elem::Float(_) | Elem::BrainFloat))
            {
                format!("list({operand})")
            } else {
                let mut item = CodeWriter::new();
                write_scalar(from, to, "__x", &mut item)?;
                format!("[{} for __x in {operand}]", item.finish())
            };
            if let Some(capacity) = list_capacity(codegen, target) {
                let recover = match recovery {
                    Some(recovery) => format!("lambda: {}", render(codegen, recovery)?),
                    None => "None".to_owned(),
                };
                writer.write(&format!(
                    "_faber_bound_list({mapped}, {capacity}, {recover})"
                ));
            } else {
                writer.write(&mapped);
            }
            return Ok(true);
        }
        let Some(big) = big else {
            return Err(not_yet(
                "bits_conversion",
                "a width-changing list conversion without a byte order",
            ));
        };
        writer.write(&format!(
            "_faber_regroup({operand}, \"{}\", {}, \"{}\", {}, {})",
            from.tag(),
            from.bits(),
            to.tag(),
            to.bits(),
            if big { "True" } else { "False" }
        ));
        return Ok(true);
    }
    Ok(false)
}

fn write_text_conversion(
    codegen: &PythonCodegen<'_>,
    conversion: &BitConversion<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let BitConversion {
        source,
        source_ty,
        target,
        recovery,
        ..
    } = *conversion;
    // Text and lists of raw bits.
    let to_text = matches!(
        crate::arith::peel_type(codegen, target),
        Type::Primitive(Primitive::String)
    );
    let from_text = matches!(
        crate::arith::peel_type(codegen, source_ty),
        Type::Primitive(Primitive::String | Primitive::Ascii)
    );
    let to_ascii = matches!(
        crate::arith::peel_type(codegen, target),
        Type::Primitive(Primitive::Ascii)
    );
    if is_text_to_ascii(codegen, Some(source_ty), target) {
        let recover = match recovery {
            Some(recovery) => format!("lambda: {}", render(codegen, recovery)?),
            None => "None".to_owned(),
        };
        writer.write(&format!(
            "_faber_ascii_from_text({}, {recover})",
            render(codegen, source)?
        ));
        return Ok(true);
    }
    if to_ascii && let Some(Elem::Bits(8)) = list_elem(codegen, source_ty) {
        let recover = match recovery {
            Some(recovery) => format!("lambda: {}", render(codegen, recovery)?),
            None => "None".to_owned(),
        };
        writer.write(&format!(
            "_faber_ascii_decode({}, {recover})",
            render(codegen, source)?
        ));
        return Ok(true);
    }
    if from_text
        && let Some(Elem::Bits(bits)) = list_elem(codegen, target)
        && matches!(bits, 8 | 16 | 32)
    {
        writer.write(&format!(
            "_faber_utf_encode({}, {bits})",
            render(codegen, source)?
        ));
        return Ok(true);
    }
    if to_text
        && let Some(Elem::Bits(bits)) = list_elem(codegen, source_ty)
        && matches!(bits, 8 | 16 | 32)
    {
        let recover = match recovery {
            Some(recovery) => format!("lambda: {}", render(codegen, recovery)?),
            None => "None".to_owned(),
        };
        writer.write(&format!(
            "_faber_utf_decode({}, {bits}, {recover})",
            render(codegen, source)?
        ));
        return Ok(true);
    }
    Ok(false)
}
