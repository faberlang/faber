import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('reconcile', Path(__file__).with_name('reconcile.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def row(key, classification, decision='confirmed'):
    return {'dedup_key': key, 'destination': 'public backlog', 'owner': 'compiler team',
            'dependency': 'none', 'classification': classification, 'decision': decision,
            'summary': 'Sanitized summary', 'private_history': 'secret history',
            'reference': 'secret reference', 'operational': 'secret operations'}


class ReconciliationTest(unittest.TestCase):
    def test_fixture_reconciliation_and_projection(self):
        rows = [row('a', 'duplicate'), row('b', 'private-only'),
                row('c', 'deferred-epic', 'pending')]
        report = module.reconcile(rows, [{'dedup_key': k} for k in 'abcx'],
                                  [{'dedup_key': k} for k in 'az'])
        self.assertEqual(report['public_writes'], 0)
        self.assertEqual(report['source_unclassified'], ['x'])
        self.assertEqual(report['manifest_not_in_source'], [])
        self.assertEqual(report['public_matches'], ['a'])
        self.assertEqual(report['public_unmatched'], ['z'])
        self.assertEqual(report['classification_conflicts'], [])
        self.assertEqual([x['classification'] for x in report['projection']],
                         ['duplicate', 'private-only', 'deferred-epic'])
        self.assertEqual(report['projection'][2]['decision'], 'pending')
        self.assertEqual(report['projection'][0]['decision'], 'confirmed')
        self.assertNotIn('secret', str(report['projection']))
        self.assertTrue(all('dedup_key' not in x for x in report['projection']))
        self.assertEqual(report['projection'][1],
                         {'classification': 'private-only', 'decision': 'confirmed'})

    def test_cli_is_offline_and_does_not_write_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            payloads = [[row('a', 'duplicate'), row('b', 'private-only'),
                         row('c', 'deferred-epic', 'pending')],
                        [{'dedup_key': key} for key in 'abc'], [{'dedup_key': 'a'}]]
            paths = [base / f'{i}.json' for i in range(3)]
            for path, payload in zip(paths, payloads):
                path.write_text(json.dumps(payload), encoding='utf-8')
            before = {p.name: p.read_bytes() for p in base.iterdir()}
            result = subprocess.run([sys.executable, str(Path(module.__file__)),
                                     *map(str, paths)], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)['public_writes'], 0)
            self.assertEqual(before, {p.name: p.read_bytes() for p in base.iterdir()})

    def test_required_and_collision(self):
        for field in module.REQUIRED:
            for value in ('', '  ', None):
                item = row('a', 'migrate')
                item[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    module.reconcile([item], [], [])
        with self.assertRaises(ValueError):
            module.reconcile([row('a', 'duplicate'), row('a', 'migrate')], [], [])

    def test_invalid_and_ignored(self):
        for field, value in [('classification', 'unknown'), ('decision', 'unknown'),
                             ('summary', '')]:
            item = row('a', 'migrate')
            item[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                module.reconcile([item], [], [])
        ignored = row('a', 'migrate')
        ignored['labels'] = ['status:ignore']
        with self.assertRaises(ValueError):
            module.reconcile([ignored], [], [])
        self.assertEqual(module.reconcile([], [ignored], [copy.deepcopy(ignored)])['public_unmatched'], [])

    def test_conflicting_classifications_are_reported(self):
        report = module.reconcile([row('a', 'duplicate'), row('b', 'private-only')],
                                  [{'dedup_key': 'a'}, {'dedup_key': 'b'}],
                                  [{'dedup_key': 'b'}])
        self.assertEqual(report['classification_conflicts'], ['a', 'b'])

    def test_invalid_snapshots(self):
        for snapshot in [[{}], [{'dedup_key': 'a'}, {'dedup_key': 'a'}], [None]]:
            with self.subTest(snapshot=snapshot), self.assertRaises(ValueError):
                module.reconcile([], snapshot, [])


if __name__ == '__main__':
    unittest.main()
