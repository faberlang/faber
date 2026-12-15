import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("refusal-ledger")


class RefusalLedgerTest(unittest.TestCase):
    def test_suites_codes_and_refusals_without_diagnostics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / "reference.jsonl"
            behavior = root / "behavior.jsonl"
            reference.write_text("\n".join(json.dumps(row) for row in [
                {"type": "case", "case": "a", "status": "refused", "refusal": "never",
                 "diagnostics": "error[ENGINE001:refused] x\nerror[ENGINE001:refused] y\nerror[E1234] z"},
                {"type": "case", "case": "b", "status": "pass", "diagnostics": "error[E9999]"},
                {"type": "case", "case": "c", "status": "refused", "refusal": "not-yet"},
                {"type": "summary", "refused": 2},
            ]) + "\n")
            behavior.write_text(json.dumps({"type": "case", "case": "a", "status": "refused",
                                            "diagnostics": "error[ENGINE001:refused]"}) + "\n")
            run = subprocess.run([sys.executable, str(SCRIPT), f"reference={reference}",
                                  f"behavior={behavior}"], capture_output=True, text=True, check=True)
            result = json.loads(run.stdout)
            self.assertEqual(result["codes"], {"E1234": 1, "ENGINE001": 2})
            self.assertEqual([(r["suite"], r["case"], r["codes"]) for r in result["cases"]], [
                ("behavior", "a", ["ENGINE001"]), ("reference", "a", ["E1234", "ENGINE001"]),
                ("reference", "c", []),
            ])
            self.assertEqual(result["cases"][1]["refusal"], "never")
            self.assertIn("error[E1234]", result["cases"][1]["diagnostics"])

    def test_cpu_reasons_and_diagnostic_stream_are_combined_per_case(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cpu.jsonl"
            rows = [
                {"schema": 1, "type": "case", "case": "designed.fab", "target": "clif-jit",
                 "status": "refused", "refusal": "designed", "reason": "E0528, SEM005:x, E0528",
                 "diagnostics": "error[SEM005:x] detail\nerror[SEM010:y] detail"},
                {"schema": 1, "type": "case", "case": "other.fab", "target": "clif-jit",
                 "status": "refused", "refusal": "not-yet", "reason": "error[SEM010:y] failure"},
                {"schema": 1, "type": "case", "case": "no-code.fab", "target": "clif-jit",
                 "status": "refused", "reason": "runtime unavailable"},
                {"schema": 1, "type": "case", "case": "passed.fab", "status": "pass", "reason": "E0528"},
            ]
            path.write_text("\n".join(map(json.dumps, rows)) + "\n")
            run = subprocess.run([sys.executable, str(SCRIPT), f"reference={path}"],
                                 capture_output=True, text=True, check=True)
            result = json.loads(run.stdout)
            self.assertEqual(result["codes"], {"E0528": 1, "SEM005": 1, "SEM010": 2})
            self.assertEqual([case["codes"] for case in result["cases"]],
                             [["E0528", "SEM005", "SEM010"], [], ["SEM010"]])
            self.assertEqual(result["cases"][0]["reason"], rows[0]["reason"])
            self.assertEqual(result["cases"][1]["reason"], "runtime unavailable")

    def test_workflow_stages_ledger_before_provenance_and_upload(self):
        workflow = (SCRIPT.parent.parent / "workflows" / "main-corpus.yml").read_text()
        ledger = workflow.index('python3 .github/corpus/refusal-ledger "${ledger_inputs[@]}" > "$EVIDENCE/refusal-ledger.json"')
        provenance = workflow.index('python3 - "$EVIDENCE/provenance.json"')
        upload = workflow.index('path: ${{ runner.temp }}/corpus-evidence')
        self.assertLess(ledger, provenance)
        self.assertLess(provenance, upload)
        self.assertIn('glob.glob(os.path.join(os.environ["EVIDENCE"], "*"))', workflow)
        self.assertIn('ledger_inputs+=("$suite=$EVIDENCE/$out")', workflow)

    def test_corrupt_input_fails_instead_of_silent_partial_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.jsonl"
            path.write_text('{"type":"case"}\n{broken\n')
            run = subprocess.run([sys.executable, str(SCRIPT), f"product={path}"],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(":2: invalid JSON", run.stderr)
            self.assertEqual(run.stdout, "")


if __name__ == "__main__":
    unittest.main()
