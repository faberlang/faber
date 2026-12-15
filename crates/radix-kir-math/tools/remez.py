#!/usr/bin/env python3
"""Minimax polynomial fits for the radix-kir-math expansions.

Weighted Remez exchange in plain Python floats (monomial basis on a small
interval, so the conditioning is fine for the degrees used). The fitted
coefficients are printed as `f32` bit patterns so the Rust constants can be
checked against this script.

    python3 remez.py <name>

`name` selects one of the fits in FITS below. Each fit minimises
`|(p(t) - target(t)) * weight(t)|` over `[lo, hi]`, where the polynomial is
`sum c_i t^i` over the listed powers.
"""
import math
import struct
import sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))
        x[r] = s / m[r][r]
    return x


def remez(target, weight, lo, hi, powers, iters=40):
    n = len(powers) + 1  # unknowns: coefficients + levelled error
    # Chebyshev extrema as the initial reference.
    ref = [
        0.5 * (lo + hi) - 0.5 * (hi - lo) * math.cos(math.pi * i / (n - 1))
        for i in range(n)
    ]
    coeffs = None
    err = 0.0
    for _ in range(iters):
        a = []
        b = []
        for i, t in enumerate(ref):
            w = weight(t)
            a.append([w * t**p for p in powers] + [(-1) ** i])
            b.append(w * target(t))
        sol = solve(a, b)
        coeffs, err = sol[:-1], sol[-1]

        def e(t):
            return (sum(c * t**p for c, p in zip(coeffs, powers)) - target(t)) * weight(t)

        # Locate the extrema of the error between the reference points.
        grid = 4000
        pts = [lo + (hi - lo) * i / grid for i in range(grid + 1)]
        es = [e(t) for t in pts]
        ext = [0]
        for i in range(1, grid):
            if (es[i] - es[i - 1]) * (es[i + 1] - es[i]) <= 0 and abs(es[i]) >= 0:
                ext.append(i)
        ext.append(grid)
        # Keep alternating extrema of largest magnitude.
        chosen = []
        for i in ext:
            if chosen and (es[i] > 0) == (es[chosen[-1]] > 0):
                if abs(es[i]) > abs(es[chosen[-1]]):
                    chosen[-1] = i
            else:
                chosen.append(i)
        while len(chosen) > n:
            if abs(es[chosen[0]]) < abs(es[chosen[-1]]):
                chosen.pop(0)
            else:
                chosen.pop()
        if len(chosen) < n:
            break
        ref = [pts[i] for i in chosen]
        if max(abs(es[i]) for i in chosen) - abs(err) < 1e-3 * abs(err):
            break
    maxerr = max(abs(e(t)) for t in pts)
    return coeffs, maxerr


def show(name, coeffs, maxerr, powers):
    print(f"// {name}: max weighted error {maxerr:.3e} (2^{math.log2(maxerr):.2f})")
    for c, p in zip(coeffs, powers):
        print(f"//   t^{p}: {c!r}  f32 0x{f32bits(c):08x} ({f32(c)!r})")


LN2 = math.log(2.0)
SQRT_PI = math.sqrt(math.pi)

FITS = {}


def fit(name):
    def wrap(fn):
        FITS[name] = fn
        return fn

    return wrap


@fit("exp")
def _():
    # (e^r - 1 - r) / r^2 on |r| <= ln2/2, absolute error in q, scaled by r^2.
    def target(r):
        return (math.expm1(r) - r) / (r * r) if abs(r) > 1e-8 else 0.5 + r / 6

    return target, (lambda r: 1.0), -LN2 / 2 - 1e-3, LN2 / 2 + 1e-3, [0, 1, 2, 3, 4]


@fit("exp2")
def _():
    # (2^r - 1 - r ln2) / r^2 on |r| <= 1/2.
    def target(r):
        v = math.expm1(r * LN2) - r * LN2
        return v / (r * r) if abs(r) > 1e-8 else 0.5 * LN2 * LN2

    return target, (lambda r: 1.0), -0.5, 0.5, [0, 1, 2, 3, 4]



@fit("exp2")
def _():
    # (2^r - 1) / r on |r| <= 1/2: the whole Horner factor, constant term free.
    def target(r):
        return math.expm1(r * LN2) / r if abs(r) > 1e-9 else LN2

    return target, (lambda r: 1.0), -0.5, 0.5, [0, 1, 2, 3, 4, 5]


@fit("log")
def _():
    # R(z)/z, with R(z) = 2 (atanh(s)/s - 1), z = s^2, s = f/(2+f).
    def target(z):
        if z < 1e-12:
            return 2.0 / 3.0
        s = math.sqrt(z)
        return 2.0 * (math.atanh(s) / s - 1.0) / z

    return target, (lambda z: 1.0), 0.0, 0.0295, [0, 1, 2, 3]


@fit("log1p_q")
def _():
    # (log1p(f) - f + f^2/2) / f^3, evaluated as a stable series.
    def target(f):
        return sum((-f)**k / (k + 3) for k in range(100))

    return target, (lambda f: 1.0), math.sqrt(0.5) - 1, math.sqrt(2) - 1, list(range(9))


@fit("log2_df")
def _():
    # V(z) = (atanh(sqrt(z))/sqrt(z) - 1 - z/3) / z^2 on z <= 2^-5, the tail
    # factor of log2_df's fraction. Fitted in u = 32 z: the interval is too
    # small for the monomial basis directly. The target is the term series
    # (evaluating atanh there cancels catastrophically at small z).
    zmax = 2.0**-5

    def target(u):
        z = u * zmax
        return sum(z**k / (2 * k + 5) for k in range(16))

    return target, (lambda u: 1.0), 0.0, 1.0, [0, 1, 2, 3]


def tanh_series(terms=16):
    from fractions import Fraction
    # tanh = sinh / cosh as a power series in x (odd powers), exact.
    n = 2 * terms + 2
    sinh = [Fraction(0)] * n
    cosh = [Fraction(0)] * n
    fact = Fraction(1)
    for k in range(n):
        if k > 0:
            fact *= k
        if k % 2:
            sinh[k] = 1 / fact
        else:
            cosh[k] = 1 / fact
    out = [Fraction(0)] * n
    for k in range(n):
        acc = sinh[k] - sum(out[j] * cosh[k - j] for j in range(k))
        out[k] = acc / cosh[0]
    return [float(out[2 * m + 1]) for m in range(terms)]


TANH = tanh_series()


def tanh_fit(deg):
    def target(y):
        if y < 0.09:
            # (tanh x - x) / x^3 from the series in y = x^2.
            return sum(TANH[m] * y ** (m - 1) for m in range(1, len(TANH)))
        x = math.sqrt(y)
        return (math.tanh(x) - x) / (x * x * x)

    return target, (lambda y: 1.0), 0.0, 0.3025, list(range(deg + 1))


for _d in (3, 4, 5):
    FITS[f"tanh{_d}"] = (lambda d=_d: tanh_fit(d))


def _erf_small(y):
    if y < 1e-12:
        return 2.0 / SQRT_PI
    x = math.sqrt(y)
    return math.erf(x) / x


def _g(x):
    # erfc(x) * exp(x^2), the factor beside exp(-x^2) in erfc.
    return math.erfc(x) * math.exp(x * x)


C0 = 2.0 / SQRT_PI


def _erf_q(y):
    # (erf(x) / x - 2 / sqrt(pi)) / y, so erf(x) = x (c0 + y q(y)).
    if y < 1e-6:
        series = [-1.0 / 3.0, 1.0 / 10.0, -1.0 / 42.0, 1.0 / 216.0]
        return C0 * sum(c * y**k for k, c in enumerate(series))
    x = math.sqrt(y)
    return (math.erf(x) / x - C0) / y


@fit("erf_small")
def _():
    # q(y) on [0, 1], absolute error (the y factor and c0 stay outside).
    return _erf_q, (lambda y: 1.0), 0.0, 1.0, list(range(8))


@fit("erfc_a")
def _():
    # g(x) on x = 1.5 + t / 2, t in [-1, 1], relative error.
    return (lambda t: _g(1.5 + t / 2)), (lambda t: 1.0 / _g(1.5 + t / 2)), -1.0, 1.0, list(range(9))


@fit("erfc_b")
def _():
    # g(x) on x = 3 + t, t in [-1, 1], relative error.
    return (lambda t: _g(3.0 + t)), (lambda t: 1.0 / _g(3.0 + t)), -1.0, 1.0, list(range(9))


def _atan_p(z):
    # (atan(t) - t) / t^3 as a polynomial in z = t^2 on t in [0, 1], so
    # atan(t) = t + t^3 p(z). The t^3 factor scales the absolute error, so the
    # relative error of atan shrinks with t and the fit is hardest at t = 1.
    if z < 1e-9:
        return -1.0 / 3.0
    t = math.sqrt(z)
    return (math.atan(t) - t) / (t * z)


for _d in (8, 9, 10, 12):
    FITS[f"atan{_d}"] = (lambda d=_d: (_atan_p, (lambda z: 1.0), 0.0, 1.0, list(range(d + 1))))


def _series_sin_q(y):
    # (sin r - r) / r^3 as a series in y = r^2 (small y, where subtraction cancels).
    terms = [-1 / 6, 1 / 120, -1 / 5040, 1 / 362880, -1 / 39916800, 1 / 6227020800]
    return sum(c * y**k for k, c in enumerate(terms))


def _sin_q(y):
    if y < 0.05:
        return _series_sin_q(y)
    r = math.sqrt(y)
    return (math.sin(r) - r) / (r * y)


def _cos_q(y):
    if y < 0.05:
        terms = [1 / 24, -1 / 720, 1 / 40320, -1 / 3628800, 1 / 479001600, -1 / 87178291200]
        return sum(c * y**k for k, c in enumerate(terms))
    r = math.sqrt(y)
    return (math.cos(r) - 1.0 + y / 2) / (y * y)


YMAX = 0.64  # |r| <= 0.8, a margin past pi/4 for the quadrant rounding


for _d in (2, 3):
    FITS[f"sin{_d}"] = (lambda d=_d: (_sin_q, (lambda y: 1.0), 0.0, YMAX, list(range(d + 1))))
    FITS[f"cos{_d}"] = (lambda d=_d: (_cos_q, (lambda y: 1.0), 0.0, YMAX, list(range(d + 1))))


if __name__ == "__main__":
    name = sys.argv[1]
    target, weight, lo, hi, powers = FITS[name]()
    coeffs, maxerr = remez(target, weight, lo, hi, powers)
    show(name, coeffs, maxerr, powers)
    if name == "atan12":
        for c in coeffs:
            print(f"(0x{f32bits(c):08x}, 0x{f32bits(c - f32(c)):08x}),")
    if name == "log2_df":
        zmax = 2.0**-5
        for c, p in zip(coeffs, [0, 1, 2, 3]):
            z = c / zmax**p
            print(f"// z^{p}: 0x{f32bits(z):08x} ({f32(z)!r})")
