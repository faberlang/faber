"""Tests for the Numba baseline. Run from this directory:
python3 -m unittest test_swarm_fast   (needs numpy + numba; first run compiles, ~10 s)

The golden sections are the same bytes the Faber routes verify against
(compare.py), so every byte-exact claim here doubles as cross-route agreement:
the baseline, the Faber host port, the rust route and the device routes all
print identical hashes, summaries and snapshots.
"""
import os
import random
import subprocess
import sys
import unittest

import numpy as np

import d64
import swarm
import swarm_fast as sf
from d64 import D, S, Trap, div8, show, st

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "golden")


def golden(name):
    with open(os.path.join(GOLDEN, name), "rb") as f:
        return f.read()


class D64Helpers(unittest.TestCase):
    """The 128-bit fixed-point core, randomized against d64.py as the oracle."""

    def test_divrem128_matches_python_big_ints(self):
        rng = random.Random(11)
        cases = []
        for _ in range(3000):
            n = rng.randrange(0, 1 << 96)
            d = rng.choice([rng.randrange(1, 1 << 26), rng.randrange(1 << 26, 1 << 37),
                            rng.randrange(1 << 37, 1 << 54)])
            cases.append((n >> 64, n & ((1 << 64) - 1), d))
        for n in (0, 1, 10 ** 18, 10 ** 26, (1 << 96) - 1, 5 * (1 << 64), 6 * (1 << 64) + 5):
            for d in (1, 2, 10 ** 8, 10 ** 11, 10 ** 16, (1 << 26) - 1, 2 * 10 ** 8):
                cases.append((n >> 64, n & ((1 << 64) - 1), d))
        for hi, lo, d in cases:
            n = (hi << 64) | lo
            if n // d >= 1 << 64:
                with self.assertRaises(ValueError):
                    sf.divrem128(np.uint64(hi), np.uint64(lo), np.uint64(d))
            else:
                q, r = sf.divrem128(np.uint64(hi), np.uint64(lo), np.uint64(d))
                self.assertEqual((q, r), (n // d, n % d), (hi, lo, d))

    def test_st128_matches_d64_st_including_traps(self):
        rng = random.Random(5)
        for _ in range(2000):
            scale = rng.choice([16, 24])
            mag = rng.randrange(0, 1 << (60 if scale == 16 else 84))
            neg = rng.random() < 0.5
            v = -mag if neg else mag
            try:
                want = st(v, scale)
            except Trap:
                want = None
            try:
                got = sf.st128(np.int64(1 if neg else 0), np.uint64(mag >> 64),
                               np.uint64(mag & ((1 << 64) - 1)), scale)
            except ValueError:
                got = None
            self.assertEqual(got, want, (scale, v))

    def test_div8_matches_d64(self):
        rng = random.Random(9)
        for _ in range(1500):
            a = rng.randrange(-3 * 10 ** 13, 3 * 10 ** 13)
            b = rng.choice([rng.randrange(1, 2 * 10 ** 8), rng.randrange(10 ** 8, 16 * 10 ** 10), 2 * 10 ** 8])
            try:
                want = div8(a, b)
            except Trap:
                want = None
            try:
                got = sf.div8(np.int64(a), np.int64(b))
            except ValueError:
                got = None
            self.assertEqual(got, want, (a, b))

    def test_smul64_is_exact_even_at_the_i64_minimum(self):
        for a, b in ((-(1 << 62), (1 << 62) + 7), (-(1 << 63), -(1 << 63)), (0, -(1 << 63))):
            neg, hi, lo = sf.smul64(np.int64(a), np.int64(b))
            got = (-1 if neg else 1) * ((int(hi) << 64) | int(lo))
            self.assertEqual(got, a * b)


class Kernels(unittest.TestCase):
    def test_rsqrt_matches_the_reference_exactly(self):
        xs = [D(t) for t in ("0.00000001", "0.0001", "0.25", "0.5", "0.99999999", "1.0",
                             "2.0", "3.14159265", "100.0", "4096.0", "65536.5", "1000000.0")]
        rng = random.Random(3)
        xs += [rng.randrange(1, 10 ** 14) for _ in range(200)]
        for x in xs:
            self.assertEqual(int(sf.rsqrt(np.int64(x))), swarm.rsqrt(x), x)

    def test_aim_returns_zero_when_squared_distance_rounds_to_zero(self):
        # Run in a subprocess so a regression to rsqrt(0)'s non-terminating
        # reduction loop fails with a timeout instead of hanging the test suite.
        code = (
            "import numpy as np; import swarm_fast as sf; "
            "print(sf.aim(np.int64(1), np.int64(0), np.int64(0), np.int64(200000000)))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True,
            timeout=15, check=True,
        )
        self.assertEqual(result.stdout.strip(), "(0, 0, 0)")
        self.assertEqual(swarm.aim(1, 0, 0, 200000000), (0, 0, 0))

    def test_aim_and_cap_speed_match_the_reference_exactly(self):
        rng = random.Random(4)
        for _ in range(200):
            dx, dy, dz = (rng.randrange(-2 * 10 ** 10, 2 * 10 ** 10) for _ in range(3))
            sp = rng.choice([swarm.PREY_FLOCK_V, swarm.PRED_CHASE_V, swarm.PREY_WANDER_V])
            got = sf.aim(np.int64(dx), np.int64(dy), np.int64(dz), np.int64(sp))
            self.assertEqual(tuple(int(v) for v in got), tuple(swarm.aim(dx, dy, dz, sp)))
            v = [rng.randrange(-8 * 10 ** 8, 8 * 10 ** 8) for _ in range(3)]
            got = sf.cap_speed(np.int64(v[0]), np.int64(v[1]), np.int64(v[2]),
                               np.int64(swarm.PREY_VMAX), np.int64(swarm.PREY_VMAX2))
            self.assertEqual(tuple(int(x) for x in got),
                             tuple(swarm.cap_speed(*v, swarm.PREY_VMAX, swarm.PREY_VMAX2)))

    def test_rng_matches_the_reference(self):
        self.assertEqual(int(sf.mix(np.uint64(0))), swarm.mix(0))
        rng = random.Random(6)
        for _ in range(300):
            t, i, p = rng.randrange(0, 600), rng.randrange(0, 2000), rng.randrange(1, 17)
            self.assertEqual(int(sf.rnd(np.int64(t), np.int64(i), np.int64(p))), swarm.rnd(t, i, p))
            h = swarm.rnd(t, i, p)
            self.assertEqual(int(sf.unit(np.uint64(h))), swarm.unit(h))


class Structures(unittest.TestCase):
    def test_grid_is_a_counting_sort_by_cell_then_id(self):
        w = sf.World()
        sf.build_grid(w.prey, w.nP, w.cell_idx, w.cnt, w.cur, w.starts[0], w.items[0])
        self.assertEqual(int(w.starts[0, 0]), 0)
        self.assertEqual(int(w.starts[0, swarm.NCELL]), w.nP)
        items = [int(v) for v in w.items[0, :w.nP]]
        self.assertEqual(sorted(items), list(range(w.nP)))
        for c in range(swarm.NCELL):
            run = items[int(w.starts[0, c]):int(w.starts[0, c + 1])]
            self.assertEqual(run, sorted(run))

    def test_populations_stay_above_zero_for_500_ticks(self):
        w = sf.World()
        pops = [(w.nP, w.nQ, w.nF)]
        for _ in range(swarm.TICKS):
            w.step(parallel=False)
            pops.append((w.nP, w.nQ, w.nF))
        self.assertGreater(min(p[0] for p in pops), 0)
        self.assertGreater(min(p[1] for p in pops), 0)
        self.assertEqual({p[2] for p in pops}, {swarm.NFOOD})
        self.assertLessEqual(max(p[0] for p in pops), swarm.PREY_MAX)
        self.assertLessEqual(max(p[1] for p in pops), swarm.PRED_MAX)


class Golden(unittest.TestCase):
    def test_serial_run_reproduces_the_golden_bytes(self):
        files = sf.run_output(swarm.TICKS, parallel=False)
        for name, text in files.items():
            self.assertEqual(text.encode(), golden(name), name)

    def test_parallel_run_reproduces_the_golden_bytes(self):
        # prange schedules lanes in a nondeterministic order; the output may not move
        files = sf.run_output(swarm.TICKS, parallel=True)
        for name, text in files.items():
            self.assertEqual(text.encode(), golden(name), name)

    def test_parallel_run_is_identical_twice(self):
        a = sf.run_output(swarm.TICKS, parallel=True)["hashes.txt"]
        b = sf.run_output(swarm.TICKS, parallel=True)["hashes.txt"]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
