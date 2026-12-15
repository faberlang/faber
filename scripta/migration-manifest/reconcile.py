#!/usr/bin/env python3
"""Offline reconciliation; inputs and stdout must remain in a private workspace.

The public projection is an allowlist, not a substitute for human review of
its free-text values. This tool never contacts GitHub or writes any files.
"""
import json
import sys

REQUIRED = ('destination', 'owner', 'dependency', 'dedup_key')
CLASSIFICATIONS = {'duplicate', 'private-only', 'deferred-epic', 'migrate'}
DECISIONS = {'confirmed', 'pending'}
PUBLIC_FIELDS = ('destination', 'owner', 'dependency',
                 'classification', 'decision', 'summary')


def reconcile(manifest, source, public):
    """Validate rows and compare their keys with two operator-provided snapshots."""
    if not all(isinstance(x, list) for x in (manifest, source, public)):
        raise ValueError('manifest and snapshots must be lists')
    seen = set()

    def ignored(item):
        labels = item.get('labels', [])
        if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
            raise ValueError('labels must be a list of strings')
        return 'status:ignore' in labels

    projection = []
    for row in manifest:
        if not isinstance(row, dict):
            raise ValueError('manifest rows must be objects')
        if ignored(row):
            raise ValueError('ignored issue must not be processed')
        for field in REQUIRED + ('classification', 'decision', 'summary'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'missing or invalid {field}')
        if row['classification'] not in CLASSIFICATIONS or row['decision'] not in DECISIONS:
            raise ValueError('invalid classification or decision')
        key = row['dedup_key']
        if key in seen:
            raise ValueError('duplicate dedup_key')
        seen.add(key)
        if row['classification'] == 'private-only':
            # Even otherwise public fields may contain private identifiers.
            projection.append({'classification': 'private-only',
                               'decision': row['decision']})
        else:
            projection.append({field: row[field] for field in PUBLIC_FIELDS})

    def snapshot_keys(snapshot):
        keys = set()
        for item in snapshot:
            if not isinstance(item, dict):
                raise ValueError('snapshot rows must be objects')
            if ignored(item):
                continue
            key = item.get('dedup_key')
            if not isinstance(key, str) or not key.strip() or key in keys:
                raise ValueError('invalid or duplicate snapshot dedup_key')
            keys.add(key)
        return keys

    source_keys, public_keys = snapshot_keys(source), snapshot_keys(public)
    return {
        'public_writes': 0,
        'source_unclassified': sorted(source_keys - seen),
        'manifest_not_in_source': sorted(seen - source_keys),
        'public_matches': sorted(seen & public_keys),
        'public_unmatched': sorted(public_keys - seen),
        'classification_conflicts': sorted(
            row['dedup_key'] for row in manifest
            if (row['classification'] == 'duplicate' and row['dedup_key'] not in public_keys)
            or (row['classification'] == 'private-only' and row['dedup_key'] in public_keys)
        ),
        'projection': projection,
    }


def main():
    if len(sys.argv) != 4:
        raise ValueError('usage: reconcile.py MANIFEST SOURCE_SNAPSHOT PUBLIC_SNAPSHOT')
    inputs = []
    for path in sys.argv[1:]:
        with open(path, encoding='utf-8') as file:
            inputs.append(json.load(file))
    print(json.dumps(reconcile(*inputs), indent=2))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, TypeError) as error:
        print(f'reconciliation failed: {error}', file=sys.stderr)
        sys.exit(1)
