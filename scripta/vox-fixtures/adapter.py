#!/usr/bin/env python3
"""Receipt fixture: the mode precedes the appended corpus and Wasm paths."""
import json
import sys

mode = sys.argv[1]
if mode == 'exit':
    sys.exit(3)
if mode == 'stdout-exit':
    print('adapter failed on stdout')
    sys.exit(4)
if mode == 'stdout-bytes':
    sys.stdout.buffer.write(b'\xff')
    sys.exit()
if mode == 'stderr-bytes':
    sys.stderr.buffer.write(b'\xff')
if mode == 'null':
    print('null')
    sys.exit()
data = {'case_count': 2, 'passed': 2, 'checksum': 1, 'elapsed_seconds': 1, 'audio_seconds': 2}
if mode == 'mismatch':
    data['checksum'] = 2
elif mode == 'partial':
    data['passed'] = 1
elif mode == 'missing':
    del data['checksum']
elif mode == 'nonfinite':
    data['checksum'] = float('nan')
elif mode == 'bool':
    data['checksum'] = True
elif mode == 'tiny':
    print('{"case_count":2,"passed":2,"checksum":1e-400,"elapsed_seconds":1,"audio_seconds":1e-400}')
    sys.exit()
elif mode == 'zero':
    data['checksum'] = 0
elif mode == 'huge':
    print('{"case_count":2,"passed":2,"checksum":1e400,"elapsed_seconds":1e400,"audio_seconds":1e-400}')
    sys.exit()
elif mode == 'largeint':
    print('{"case_count":2,"passed":2,"checksum":1' + '0' * 5000 + ',"elapsed_seconds":1,"audio_seconds":2}')
    sys.exit()
elif mode == 'differentcount':
    data['case_count'] = 3
    data['passed'] = 3
elif mode == 'badcount':
    data['case_count'] = True
elif mode == 'badaudio':
    data['audio_seconds'] = 0
elif mode == 'badelapsed':
    data['elapsed_seconds'] = -1
elif mode == 'badjson':
    print('{')
    sys.exit()
print(json.dumps(data))
