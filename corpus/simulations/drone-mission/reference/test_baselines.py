"""Unit tests for the Python-family baselines.

Run from this directory: python3 -m unittest test_baselines
(needs the numba venv: numpy and numba on sys.path).

The baselines must satisfy the reference contract:
  * mission_numba / mission_numpy reproduce the golden bytes exactly (only
    + - * / and sqrt, float64, identical operation order, repr formatting);
  * sweep_numba / sweep_numpy agree with the scalar reference's scenario
    verdicts (flags and error codes exact on a spot sample) and reproduce the
    golden search answers byte for byte, as the Faber sweep does;
  * the two sweep baselines agree with each other byte for byte.
"""
import unittest

import scenarios as S
import drone
import mission_numba
import mission_numpy
import sweep_numba
import sweep_numpy

GOLDEN_TRACE = open("golden/trace.csv", encoding="utf-8").read()
GOLDEN_SUMMARY = open("golden/summary.csv", encoding="utf-8").read()


class MissionBytes(unittest.TestCase):
    def test_mission_numba_trace_is_byte_exact(self):
        self.assertEqual(mission_numba.trace_csv(), GOLDEN_TRACE)

    def test_mission_numba_summary_is_byte_exact(self):
        self.assertEqual(mission_numba.summary_csv(), GOLDEN_SUMMARY)

    def test_mission_numba_rules_match_reference(self):
        self.assertEqual(mission_numba.rules_text(), drone.rules_text())

    def test_mission_numpy_process_is_byte_exact(self):
        golden = ("== trace\n" + GOLDEN_TRACE + "== summary\n" + GOLDEN_SUMMARY
                  + "== rules\n" + drone.rules_text())
        self.assertEqual(mission_numpy.run_process(), golden)


class SweepContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prm = sweep_numba.param_table()
        cls.ph = sweep_numba.phase_table()
        cls.ocv_soc, cls.ocv_volts = sweep_numba.ocv_tables()
        cls.env = sweep_numba.env_table()
        cls.pay, cls.dist, cls.acx, cls.task = sweep_numba.grid_scenarios()

    def test_numba_grid_flags_match_reference_on_sample(self):
        """The pass flag and error codes of a spread of grid scenarios against
        the scalar float64 reference (the full 972 run is sweep_compare.py's
        contract, run deliberately)."""
        import numpy as np
        codes = {"pack_collapse": 1, "pack_empty": 2, "vortex_ring": 3, "step_limit": 4}
        out = [np.empty(972, dtype=np.int32) for _ in range(3)]
        stats = [np.empty(972, dtype=np.float32) for _ in range(4)]
        sweep_numba.fly_scenarios(self.pay, self.dist, self.acx, self.prm, self.ph,
                                  self.ocv_soc, self.ocv_volts, self.env, *out, *stats)
        for i in range(0, 972, 61):
            ac_name = S.AIRCRAFT_ORDER[int(self.acx[i])]
            res = drone.evaluate(S.AIRCRAFT[ac_name], S.MISSION, float(self.pay[i]), float(self.dist[i]))
            want = 1 if all(ok for _, ok, _ in res) else 0
            self.assertEqual(int(out[0][i]), want, f"scenario {i} pass flag")
            for flight, code_col in ((None, 1), (S.FAIL_T_S, 2)):
                try:
                    drone.fly(S.AIRCRAFT[ac_name], S.MISSION, float(self.pay[i]),
                              float(self.dist[i]), flight)
                    want_code = 0
                except drone.MissionError as e:
                    want_code = codes[str(e)]
                self.assertEqual(int(out[code_col][i]), want_code,
                                 f"scenario {i} flight {flight} error code")

    def test_grid_answers_reproduce_golden_summary(self):
        import numpy as np
        best = [None] * 12
        out = [np.empty(972, dtype=np.int32) for _ in range(3)]
        stats = [np.empty(972, dtype=np.float32) for _ in range(4)]
        sweep_numba.fly_scenarios(self.pay, self.dist, self.acx, self.prm, self.ph,
                                  self.ocv_soc, self.ocv_volts, self.env, *out, *stats)
        for i in range(972):
            if int(out[0][i]) == 1:
                t = self.task[i]
                x = float(self.pay[i]) if t % 6 < 3 else float(self.dist[i])
                cur = best[t] if best[t] is not None else -1.0
                if x > cur:
                    best[t] = x
        lines = ["search,aircraft,payload_kg,distance_m,result"]
        for a in range(2):
            for k in range(3):
                lines.append(f"max_payload,{S.AIRCRAFT_ORDER[a]},,"
                             + repr(S.SUMMARY_DISTANCES_M[k]) + "," + mission_numba.fmt(best[a * 6 + k]))
            for k in range(3):
                lines.append(f"max_range,{S.AIRCRAFT_ORDER[a]},"
                             + repr(S.SUMMARY_PAYLOADS_KG[k]) + ",,"
                             + mission_numba.fmt(best[a * 6 + 3 + k]))
        self.assertEqual("\n".join(lines) + "\n", GOLDEN_SUMMARY)

    def test_bisect_answers_reproduce_golden_summary(self):
        answers = sweep_numba.bisect(self.prm, self.ph, self.ocv_soc, self.ocv_volts, self.env)
        lines = ["search,aircraft,payload_kg,distance_m,result"]
        for a in range(2):
            for k in range(3):
                lines.append(f"max_payload,{S.AIRCRAFT_ORDER[a]},,"
                             + repr(S.SUMMARY_DISTANCES_M[k]) + "," + sweep_numba.fmt(answers[a * 6 + k]))
            for k in range(3):
                lines.append(f"max_range,{S.AIRCRAFT_ORDER[a]},"
                             + repr(S.SUMMARY_PAYLOADS_KG[k]) + ",,"
                             + sweep_numba.fmt(answers[a * 6 + 3 + k]))
        self.assertEqual("\n".join(lines) + "\n", GOLDEN_SUMMARY)

    def test_numba_and_numpy_grids_are_byte_identical(self):
        self.assertEqual(sweep_numba.grid_output(), sweep_numpy.grid_output())


if __name__ == "__main__":
    unittest.main()
