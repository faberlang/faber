#!/usr/bin/env python3
"""Measure list<b8> RSS with an operator-supplied release compiler.

Run from any directory: python3 scripta/byte-list-rss.py --faber /path/to/faber
Results include compiler/JIT overhead and are comparable only on the same host.
No build, thresholds, or CI measurements are performed.
"""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

SIZES = (1, 1_530_566, 16_808_081)
ROUTES = ("ref", "owned", "frame", "optional")
PROBE = Path(__file__).with_name("byte-list-rss-probe.fab").resolve()
# A fixed, repeated SHA-256 stream block; independent of Python's PRNG version.
BLOCK = b"".join(hashlib.sha256(b"faber-byte-list-rss-v1" + i.to_bytes(4, "big")).digest() for i in range(256))
MIB = 1024 * 1024
HEADER = "payload (B) | route | file size (B) | peak RSS (MiB) | delta vs baseline (MiB) | delta B/byte | checksum"


def write_payload(path, size):
    digest = hashlib.sha256()
    checksum = 0
    with open(path, "wb") as out:
        remaining = size
        while remaining:
            chunk = BLOCK[:min(remaining, len(BLOCK))]
            out.write(chunk)
            digest.update(chunk)
            checksum += sum(chunk)
            remaining -= len(chunk)
    return digest.hexdigest(), checksum


def rss_bytes(value, system):
    if system == "Darwin":
        return value
    if system == "Linux":
        return value * 1024
    raise ValueError("only Darwin and Linux RSS units are supported")


def format_row(size, route, file_size, rss, baseline, checksum):
    delta = rss - baseline
    per_byte = "-" if size == 1 else f"{delta / (size - 1):.2f}"
    return f"{size} | {route} | {file_size} | {rss / MIB:.2f} | {delta / MIB:.2f} | {per_byte} | {checksum}"


def measure(command):
    # Files avoid pipe deadlocks while wait4 obtains this exact child's rusage.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        child = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        stdout.seek(0)
        stderr.seek(0)
        output = stdout.read().decode("utf-8").strip()
        error = stderr.read().decode("utf-8", errors="replace")
        if child.returncode:
            raise RuntimeError(f"probe failed ({child.returncode}): {error}")
        try:
            checksum = int(output)
        except ValueError as exc:
            raise RuntimeError(f"invalid probe checksum: {output!r}; stderr: {error}") from exc
        return rss_bytes(usage.ru_maxrss, platform.system()), checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", required=True, help="path to an existing release faber executable")
    args = parser.parse_args()
    if os.name != "posix" or not hasattr(os, "wait4") or platform.system() not in ("Darwin", "Linux"):
        parser.error("requires POSIX wait4 on Darwin or Linux")
    compiler = Path(args.faber).resolve()
    if not compiler.is_file() or not os.access(compiler, os.X_OK):
        parser.error(f"faber is not an executable file: {compiler}")
    try:
        version = subprocess.run([str(compiler), "--version"], check=True, capture_output=True, text=True).stdout.strip()
        with compiler.open("rb") as binary:
            compiler_hash = hashlib.file_digest(binary, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(binary.read()).hexdigest()
        print(f"platform: {platform.system()} {platform.machine()} | {version} | faber sha256: {compiler_hash}")
        print("RSS includes compiler/JIT overhead; compare only on the same host.")
        with tempfile.TemporaryDirectory(prefix="faber-byte-rss-") as directory:
            payloads = []
            for size in SIZES:
                path = Path(directory) / str(size)
                digest, checksum = write_payload(path, size)
                payloads.append((size, path, checksum))
                print(f"payload {size} B sha256: {digest}")
            print(HEADER)
            for route in ROUTES:
                baseline = None
                for size, path, expected in payloads:
                    rss, checksum = measure([str(compiler), "run", str(PROBE), "--", str(path), route])
                    if checksum != expected:
                        raise RuntimeError(f"{route} {size}: checksum {checksum} != {expected}")
                    if baseline is None:
                        baseline = rss
                    print(format_row(size, route, path.stat().st_size, rss, baseline, checksum), flush=True)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
