//! Exact decimal helpers for the Python tier (D11.7, delivery rulings 19-20).
//!
//! An unstored decimal is a `(carrier, scale)` pair of Python `int`s; `+ -`
//! align scales, `*` adds scales, `/` rounds half-even at the larger operand
//! scale, no intermediate is bounded (a Python `int` carries any width), and
//! only the store rounds half-even to scale 8 and traps outside the `i64`
//! range.

pub(crate) const DECIMAL_HELPER: &str = r#"from fractions import Fraction
from math import isqrt as _faber_dec_isqrt

def _faber_decimal_rhe(numerator, denominator):
    if denominator == 0:
        raise FaberTrap("integer division failed", {trap_class})
    negative = (numerator < 0) != (denominator < 0)
    quotient, remainder = divmod(abs(numerator), abs(denominator))
    twice = remainder * 2
    if twice > abs(denominator) or (twice == abs(denominator) and quotient % 2 != 0):
        quotient += 1
    return -quotient if negative else quotient

def _faber_dec_of(value):
    return (value, 8)

def _faber_dec_int(value):
    return (value, 0)

def _faber_dec_norm(carrier, scale):
    while scale > 8 and carrier % 10 == 0:
        carrier //= 10
        scale -= 1
    return (carrier, scale)

def _faber_dec_align(a, b):
    scale = max(a[1], b[1])
    return a[0] * 10 ** (scale - a[1]), b[0] * 10 ** (scale - b[1]), scale

def _faber_dec_add(a, b):
    x, y, scale = _faber_dec_align(a, b)
    return _faber_dec_norm(x + y, scale)

def _faber_dec_sub(a, b):
    x, y, scale = _faber_dec_align(a, b)
    return _faber_dec_norm(x - y, scale)

def _faber_dec_mul(a, b):
    return _faber_dec_norm(a[0] * b[0], a[1] + b[1])

def _faber_dec_pow(a, n):
    if n < 0:
        raise FaberTrap("integer power failed: negative exponent", {trap_class})
    result = (100000000, 8)
    while n:
        if n % 2:
            result = _faber_dec_mul(result, a)
        n //= 2
        if n:
            a = _faber_dec_mul(a, a)
    return result

def _faber_dec_div(a, b):
    if b[0] == 0:
        raise FaberTrap("integer division failed", {trap_class})
    scale = max(a[1], b[1])
    numerator = a[0] * 10 ** (scale + b[1] - a[1])
    return _faber_dec_norm(_faber_decimal_rhe(numerator, b[0]), scale)

def _faber_dec_rem(a, b):
    x, y, scale = _faber_dec_align(a, b)
    if y == 0:
        raise FaberTrap("integer division failed", {trap_class})
    return _faber_dec_norm(x % y, scale)

def _faber_dec_neg(a):
    return _faber_dec_norm(-a[0], a[1])

def _faber_dec_sqrt(a):
    if a[0] < 0:
        raise FaberTrap("sqrt of negative float", {trap_class})
    if a[0] == 0:
        return _faber_dec_norm(0, a[1])
    scaled = a[0] * (10 ** a[1])
    root = _faber_dec_isqrt(scaled)
    if scaled - root * root > root:
        root += 1
    return _faber_dec_norm(root, a[1])

def _faber_dec_cmp(a, b):
    scale = max(a[1], b[1])
    x = a[0] * 10 ** (scale - a[1])
    y = b[0] * 10 ** (scale - b[1])
    return (x > y) - (x < y)

def _faber_dec_float_cmp(a, f):
    if f != f:
        return 2
    if f == float("inf"):
        return -1
    if f == float("-inf"):
        return 1
    left = Fraction(a[0], 10 ** a[1])
    right = Fraction(f)
    return (left > right) - (left < right)

def _faber_dec_fmt(a):
    digits = a[1]
    magnitude = str(abs(a[0])).rjust(digits + 1, "0")
    integer = magnitude[:len(magnitude) - digits]
    fraction = magnitude[len(magnitude) - digits:].rstrip("0")
    sign = "-" if a[0] < 0 else ""
    return sign + integer + ("." + fraction if fraction else "")

def _faber_dec_try_store(a):
    if a[1] > 8:
        rounded = _faber_decimal_rhe(a[0], 10 ** (a[1] - 8))
    else:
        rounded = a[0] * 10 ** (8 - a[1])
    if rounded < -(1 << 63) or rounded > (1 << 63) - 1:
        return None
    return rounded

def _faber_dec_store(a, at, inferred):
    value = _faber_dec_try_store(a)
    if value is None:
        raise FaberTrap(f"{_faber_dec_fmt(a)} does not fit in `d64` ({at}){inferred}", {trap_class})
    return value

def _faber_dec_convert(a, recover):
    value = _faber_dec_try_store(a)
    if value is None:
        if recover is not None:
            return recover()
        raise FaberError("text to integer conversion out of range")
    return value

def _faber_dec_round(a):
    return _faber_decimal_rhe(a[0], 10 ** a[1])

def _faber_dec_f64(a):
    return float(a[0]) / float(10 ** a[1])
"#;
