#!/usr/bin/env python3
"""Constants for the sin/cos range reduction, from exact integer arithmetic.

Prints the `f32` parts of pi/2 (Cody-Waite), and the 24-bit chunks of 2/pi
(Payne-Hanek). pi comes from Machin's formula on Python integers.
"""
import struct
from fractions import Fraction

BITS = 600


def arctan_inv(n, one):
    # arctan(1/n) * one, by the alternating series on integers.
    total = term = one // n
    n2 = n * n
    k = 1
    sign = -1
    while term:
        term //= n2
        total += sign * (term // (2 * k + 1))
        sign = -sign
        k += 1
    return total


one = 1 << (BITS + 64)
pi_scaled = 4 * (4 * arctan_inv(5, one) - arctan_inv(239, one))
PI = Fraction(pi_scaled, one)


def f32_round(x: Fraction) -> float:
    # Round a Fraction to the nearest f32 (via exact scaling).
    if x == 0:
        return 0.0
    import math

    sign = -1 if x < 0 else 1
    x = abs(x)
    exp = 0
    while x >= 2:
        x /= 2
        exp += 1
    while x < 1:
        x *= 2
        exp -= 1
    mant = x * (1 << 23)
    q, r = divmod(mant.numerator, mant.denominator)
    rem = Fraction(r, mant.denominator)
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and q % 2):
        q += 1
    return sign * q * 2.0 ** (exp - 23)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


half_pi = PI / 2
rest = half_pi
print("// pi/2 as f32 parts (Cody-Waite):")
for i in range(4):
    p = f32_round(rest)
    print(f"//   P{i + 1}: 0x{bits(p):08x} ({p!r})")
    rest -= Fraction(p)
print(f"//   remainder after four parts: {float(rest):e}")
inv = 2 / PI
print(f"// 2/pi as f32: 0x{bits(f32_round(inv)):08x}")
print("// 2/pi in 24-bit chunks, most significant first:")
x = inv
chunks = []
for j in range(10):
    x *= 1 << 24
    c = int(x)
    chunks.append(c)
    x -= c
print("//   " + ", ".join(f"0x{c:06x}" for c in chunks))


# ln 2 and 1/ln 2 as f64 words.
def ln2_fraction():
    # ln 2 = 2 atanh(1/3) = 2 sum (1/3)^(2k+1) / (2k+1), on integers.
    scale = 1 << (BITS + 64)
    total = 0
    term = scale // 3
    k = 0
    while term:
        total += term // (2 * k + 1)
        term //= 9
        k += 1
    return Fraction(2 * total, scale)


def f64_round(x: Fraction) -> float:
    if x == 0:
        return 0.0
    sign = -1 if x < 0 else 1
    x = abs(x)
    exp = 0
    while x >= 2:
        x /= 2
        exp += 1
    while x < 1:
        x *= 2
        exp -= 1
    mant = x * (1 << 52)
    q, r = divmod(mant.numerator, mant.denominator)
    rem = Fraction(r, mant.denominator)
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and q % 2):
        q += 1
    return sign * q * 2.0 ** (exp - 52)


def f64bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


ln2 = ln2_fraction()
# HI: 42 mantissa bits (low 11 bits of the 53 cleared), truncated.
hi = f64_round(ln2)
hi_bits = f64bits(hi) & ~((1 << 11) - 1)
hi = struct.unpack("<d", struct.pack("<Q", hi_bits))[0]
# Truncation may round the wrong way for the cleared bits: recompute by floor.
m, e = Fraction(ln2), -1
scaled = ln2 * (1 << 42) * 2  # ln2 in [0.5, 1): mantissa bits at 2^-43 granularity after *2^43
hi = Fraction(int(ln2 * (1 << 43)), 1 << 43)
rest = ln2 - hi
mid = f64_round(rest)
rest2 = rest - Fraction(mid)
lo = f64_round(rest2)
print("// ln 2 words (f64): HI keeps 42 bits")
print(f"//   HI  0x{f64bits(float(hi)):016x} {float(hi)!r}")
print(f"//   MID 0x{f64bits(mid):016x} {mid!r}")
print(f"//   LO  0x{f64bits(lo):016x} {lo!r}")
inv = 1 / ln2
inv_hi = f64_round(inv)
inv_lo = f64_round(inv - Fraction(inv_hi))
print(f"// 1/ln2: HI 0x{f64bits(inv_hi):016x}  LO 0x{f64bits(inv_lo):016x} ({inv_lo!r})")
