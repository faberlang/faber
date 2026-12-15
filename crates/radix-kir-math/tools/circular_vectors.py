#!/usr/bin/env python3
"""Reference vectors for the f64 sin and cos (tests/data/circular_f64.txt).

    python3 circular_vectors.py > ../tests/data/circular_f64.txt

One line per argument: the bit pattern of x, then for sin and for cos the bit
pattern of the correctly rounded result and the bit pattern of the double
nearest the remainder (true value minus rounded value), so a test can measure
an error in ulps without a big-number library. The arguments mix random
magnitudes with doubles nearest to multiples of pi/2 (where the reduction is
hardest) and the edges of the Cody-Waite and Payne-Hanek ranges.
"""
import random
import struct

import mpmath

mpmath.mp.prec = 3400
random.seed(20261120)


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def to_double(x):
    return float(x)  # mpmath rounds to nearest


def line(x):
    xm = mpmath.mpf(x)
    out = [f"{bits(x):016x}"]
    for f in (mpmath.sin, mpmath.cos):
        t = f(xm)
        r = to_double(t)
        lo = to_double(t - mpmath.mpf(r))
        out += [f"{bits(r):016x}", f"{bits(lo):016x}"]
    return " ".join(out)


def nearest_multiple(k):
    return to_double(mpmath.mpf(k) * mpmath.pi / 2)


def neighbors(x):
    b = bits(x)
    return [struct.unpack("<d", struct.pack("<Q", b + d))[0] for d in (-1, 0, 1)]


points = []
# Random magnitudes up to the Cody-Waite range.
for _ in range(1500):
    e = random.uniform(-30, 20)
    points.append(random.choice((-1, 1)) * 2.0 ** e * random.uniform(1, 2))
# Dense small arguments.
for _ in range(300):
    points.append(random.uniform(-4, 4))
# Nearest doubles to multiples of pi/2, and their neighbors.
for _ in range(200):
    k = random.randrange(1, 1 << 20)
    points += neighbors(nearest_multiple(random.choice((-1, 1)) * k))
for e in range(21, 120, 3):
    k = random.randrange(1 << e, 1 << (e + 1))
    points += neighbors(nearest_multiple(k))
# Large random magnitudes to the top of the range.
for _ in range(1500):
    e = random.randrange(20, 1024)
    m = random.getrandbits(52) | (1 << 52)
    points.append(random.choice((-1, 1)) * float(m) * 2.0 ** (e - 52))
# The edges, and known hard cases.
points += [
    2.0**20 - 2.0**-32, 2.0**20, 2.0**20 + 2.0**-32, -(2.0**20),
    1e22, 1e300, 2.0**1023, 1.7976931348623157e308, -1.7976931348623157e308,
    6381956970095103.0 * 2.0**797, 0.5, 1.0, 2.0, 3.0, 4.0, 10.0, 100.0, 1e6,
    1e-8, 1e-300, 5e-324, -1e-8,
]
for x in points:
    if x == 0 or x != x or abs(x) == float("inf"):
        continue
    print(line(x))
