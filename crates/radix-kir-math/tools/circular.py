#!/usr/bin/env python3
"""Constants for the f64 sin/cos range reduction (src/circular.rs), from exact
integer arithmetic (mpmath supplies pi to 1500 bits).

    python3 circular.py

Prints Rust constants: the Cody-Waite parts of pi/2 (two with 33 mantissa
bits, so k * part is exact for |k| < 2^20, then two full doubles), 2/pi as a
double, pi/2 as a double-double, and 2/pi as 64-bit words for Payne-Hanek.
"""
import struct
from fractions import Fraction

import mpmath

mpmath.mp.prec = 1600

def pi_fraction():
    # pi as an exact Fraction of 1500 bits (mpmath's value is correct to its precision).
    m = mpmath.mp.pi
    man, exp = m.man, m.exp
    return Fraction(int(man)) * (Fraction(2) ** int(exp))


PI = pi_fraction()
HALF_PI = PI / 2


def f64bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def round_bits(x: Fraction, bits: int, floor=False) -> Fraction:
    """x rounded (or floored) to `bits` mantissa bits."""
    if x == 0:
        return Fraction(0)
    sign = -1 if x < 0 else 1
    x = abs(x)
    exp = 0
    while x >= 2:
        x /= 2
        exp += 1
    while x < 1:
        x *= 2
        exp -= 1
    mant = x * (1 << (bits - 1))
    q, r = divmod(mant.numerator, mant.denominator)
    if not floor:
        rem = Fraction(r, mant.denominator)
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and q % 2):
            q += 1
    return sign * Fraction(q) * Fraction(2) ** (exp - (bits - 1))


def emit(name, doc, value):
    print(f"/// {doc}")
    print(f"const {name}: u64 = 0x{f64bits(float(value)):016x};")


rest = HALF_PI
p1 = round_bits(rest, 33, floor=True)
rest -= p1
p2 = round_bits(rest, 33, floor=True)
rest -= p2
p3 = round_bits(rest, 53)
rest -= p3
p4 = round_bits(rest, 53)
rest -= p4
print(f"// leftover after four parts: {float(rest):e}")
emit("PIO2_1", "pi/2, top 33 bits", p1)
emit("PIO2_2", "pi/2, next 33 bits", p2)
emit("PIO2_3", "pi/2, next 53 bits", p3)
emit("PIO2_4", "pi/2, next 53 bits", p4)
emit("TWO_OVER_PI_F64", "2/pi", round_bits(2 / PI, 53))
ph = round_bits(HALF_PI, 53)
pl = round_bits(HALF_PI - ph, 53)
emit("PIO2_HI", "pi/2 as a double-double, high", ph)
emit("PIO2_LO", "pi/2 as a double-double, low", pl)

# 2/pi fractional bits as 64-bit words: 2/pi = sum W[i] 2^(-64 (i + 1)).
inv = 2 / PI
words = []
x = inv
for _ in range(19):
    x *= 1 << 64
    w = int(x)
    words.append(w)
    x -= w
print("/// 2/pi as 64-bit words, most significant first (word i weighs 2^(-64 (i + 1))).")
print("const TWO_OVER_PI_WORDS: [u64; 19] = [")
for w in words:
    print(f"    0x{w:016x},")
print("];")
