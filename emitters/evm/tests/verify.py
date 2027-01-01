#!/usr/bin/env python3
"""Full parity and live Shanghai EVM execution suite for `faber-emit-evm`.

Compiles every fixture through the pure-Faber `faber-emit-evm` plugin (both
via `faber build --target clif` native binary and live `faber emit --target evm`
discovery), deploys the resulting Shanghai EVM init bytecode in an exact
in-process Shanghai EVM interpreter, verifies installed runtime bytes, and
checks every raw-word case, every `@ contract { target = "evm" }` ABI method,
all 237 checked-in `contract-abi.jsonl` transactions, and all structured
refusals.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMITTER = ROOT / "src" / "main.fab"
FIXTURES = ROOT / "tests" / "fixtures"
RECEIPT = ROOT / "tests" / "receipts" / "contract-abi.jsonl"
FABER = os.environ.get("FABER", "faber")

def expected_hir_schema() -> int:
    envelope = (ROOT.parents[1] / "native" / "norma" / "src" / "hir" / "envelope.fab").read_text(encoding="utf-8")
    match = re.search(r"fn\s+schema_version\(\)\s*→\s*signed\s*\{\s*return\s+(\d+)\s*\}", envelope)
    assert match is not None, "could not read schema_version() from native/norma/src/hir/envelope.fab"
    return int(match.group(1))


MASK256 = (1 << 256) - 1
SIGN256 = 1 << 255
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
U64_MAX = (1 << 64) - 1


def to_u256(v: int) -> int:
    return v & MASK256


def to_s256(v: int) -> int:
    v &= MASK256
    return v - (1 << 256) if v >= SIGN256 else v


def signed_word(v: int) -> bytes:
    return to_u256(v).to_bytes(32, "big")


def encode_calldata(args: list[int]) -> bytes:
    return b"".join(signed_word(a) for a in args)


def valid_jumpdests(code: bytes) -> set[int]:
    dests: set[int] = set()
    pc = 0
    n = len(code)
    while pc < n:
        op = code[pc]
        if op == 0x5B:
            dests.add(pc)
            pc += 1
        elif 0x60 <= op <= 0x7F:
            pc += 1 + (op - 0x5F)
        else:
            pc += 1
    return dests


@dataclass
class EvmResult:
    status: str  # "return", "revert", "halt"
    output: bytes
    steps: int


def run_evm(code: bytes, calldata: bytes = b"", callvalue: int = 0, max_steps: int = 200_000) -> EvmResult:
    """Exact Shanghai EVM interpreter for the scalar bytecode subset."""
    dests = valid_jumpdests(code)
    stack: list[int] = []
    mem = bytearray()
    pc = 0
    steps = 0
    n = len(code)

    def ensure_mem(offset: int, size: int) -> None:
        if size <= 0:
            return
        need = offset + size
        if need > len(mem):
            padded = ((need + 31) // 32) * 32
            mem.extend(b"\x00" * (padded - len(mem)))

    while pc < n:
        steps += 1
        if steps > max_steps:
            return EvmResult("halt", b"step_limit", steps)
        op = code[pc]
        pc += 1

        if op == 0x00:  # STOP
            return EvmResult("return", b"", steps)
        elif op == 0x01:  # ADD
            a, b = stack.pop(), stack.pop()
            stack.append((a + b) & MASK256)
        elif op == 0x02:  # MUL
            a, b = stack.pop(), stack.pop()
            stack.append((a * b) & MASK256)
        elif op == 0x03:  # SUB
            a, b = stack.pop(), stack.pop()
            stack.append((a - b) & MASK256)
        elif op == 0x05:  # SDIV
            a, b = to_s256(stack.pop()), to_s256(stack.pop())
            if b == 0:
                q = 0
            elif a == -(1 << 255) and b == -1:
                q = -(1 << 255)
            else:
                q = abs(a) // abs(b)
                if (a < 0) ^ (b < 0):
                    q = -q
            stack.append(to_u256(q))
        elif op == 0x07:  # SMOD
            a, b = to_s256(stack.pop()), to_s256(stack.pop())
            if b == 0:
                r = 0
            else:
                r = abs(a) % abs(b)
                if a < 0:
                    r = -r
            stack.append(to_u256(r))
        elif op == 0x10:  # LT
            a, b = stack.pop(), stack.pop()
            stack.append(1 if a < b else 0)
        elif op == 0x12:  # SLT
            a, b = to_s256(stack.pop()), to_s256(stack.pop())
            stack.append(1 if a < b else 0)
        elif op == 0x13:  # SGT
            a, b = to_s256(stack.pop()), to_s256(stack.pop())
            stack.append(1 if a > b else 0)
        elif op == 0x14:  # EQ
            a, b = stack.pop(), stack.pop()
            stack.append(1 if a == b else 0)
        elif op == 0x15:  # ISZERO
            a = stack.pop()
            stack.append(1 if a == 0 else 0)
        elif op == 0x16:  # AND
            a, b = stack.pop(), stack.pop()
            stack.append(a & b)
        elif op == 0x17:  # OR
            a, b = stack.pop(), stack.pop()
            stack.append(a | b)
        elif op == 0x18:  # XOR
            a, b = stack.pop(), stack.pop()
            stack.append(a ^ b)
        elif op == 0x19:  # NOT
            a = stack.pop()
            stack.append((~a) & MASK256)
        elif op == 0x1B:  # SHL
            shift, val = stack.pop(), stack.pop()
            stack.append(0 if shift >= 256 else ((val << shift) & MASK256))
        elif op == 0x1C:  # SHR
            shift, val = stack.pop(), stack.pop()
            stack.append(0 if shift >= 256 else (val >> shift))
        elif op == 0x1D:  # SAR
            shift, val = stack.pop(), to_s256(stack.pop())
            if shift >= 256:
                stack.append(MASK256 if val < 0 else 0)
            else:
                stack.append(to_u256(val >> shift))
        elif op == 0x34:  # CALLVALUE
            stack.append(callvalue & MASK256)
        elif op == 0x35:  # CALLDATALOAD
            off = stack.pop()
            chunk = calldata[off : off + 32]
            if len(chunk) < 32:
                chunk = chunk + b"\x00" * (32 - len(chunk))
            stack.append(int.from_bytes(chunk, "big"))
        elif op == 0x36:  # CALLDATASIZE
            stack.append(len(calldata))
        elif op == 0x39:  # CODECOPY
            dest, off, size = stack.pop(), stack.pop(), stack.pop()
            ensure_mem(dest, size)
            chunk = code[off : off + size]
            if len(chunk) < size:
                chunk = chunk + b"\x00" * (size - len(chunk))
            mem[dest : dest + size] = chunk
        elif op == 0x50:  # POP
            stack.pop()
        elif op == 0x51:  # MLOAD
            off = stack.pop()
            ensure_mem(off, 32)
            stack.append(int.from_bytes(mem[off : off + 32], "big"))
        elif op == 0x52:  # MSTORE
            off, val = stack.pop(), stack.pop()
            ensure_mem(off, 32)
            mem[off : off + 32] = val.to_bytes(32, "big")
        elif op == 0x56:  # JUMP
            target = stack.pop()
            if target not in dests:
                return EvmResult("halt", b"bad_jump", steps)
            pc = target
        elif op == 0x57:  # JUMPI
            target, cond = stack.pop(), stack.pop()
            if cond != 0:
                if target not in dests:
                    return EvmResult("halt", b"bad_jumpi", steps)
                pc = target
        elif op == 0x5B:  # JUMPDEST
            pass
        elif 0x60 <= op <= 0x7F:  # PUSH1..PUSH32
            size = op - 0x5F
            imm = code[pc : pc + size]
            if len(imm) < size:
                imm = imm + b"\x00" * (size - len(imm))
            pc += size
            stack.append(int.from_bytes(imm, "big"))
        elif 0x80 <= op <= 0x8F:  # DUP1..DUP16
            depth = op - 0x7F
            stack.append(stack[-depth])
        elif 0x90 <= op <= 0x9F:  # SWAP1..SWAP16
            depth = op - 0x8F
            stack[-1], stack[-1 - depth] = stack[-1 - depth], stack[-1]
        elif op == 0xF3:  # RETURN
            off, size = stack.pop(), stack.pop()
            ensure_mem(off, size)
            return EvmResult("return", bytes(mem[off : off + size]), steps)
        elif op == 0xFD:  # REVERT
            off, size = stack.pop(), stack.pop()
            ensure_mem(off, size)
            return EvmResult("revert", bytes(mem[off : off + size]), steps)
        else:
            return EvmResult("halt", f"unknown_op_0x{op:02x}".encode(), steps)

        if len(stack) > 1024:
            return EvmResult("halt", b"stack_overflow", steps)

    return EvmResult("return", b"", steps)


def compile_via_plugin(plugin_bin: Path, fab_path: Path) -> tuple[int, bytes, str]:
    env = dict(os.environ)
    env["PATH"] = f"{plugin_bin.parent}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        [FABER, "emit", "--target", "evm", str(fab_path)],
        capture_output=True,
        env=env,
    )
    return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", errors="replace")


def compile_direct(plugin_bin: Path, fab_path: Path) -> tuple[int, bytes, str]:
    hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab_path)], capture_output=True, text=True)
    if hir.returncode != 0:
        raise AssertionError(f"hir emit failed for {fab_path.name}:\n{hir.stderr}")
    mir = subprocess.run([FABER, "emit", "--target", "mir", str(fab_path)], capture_output=True, text=True)
    if mir.returncode != 0:
        raise AssertionError(f"mir emit failed for {fab_path.name}:\n{mir.stderr}")
    doc = hir.stdout + "\n" + mir.stdout
    proc = subprocess.run(
        [str(plugin_bin), "emit", "-"],
        input=doc.encode("utf-8"),
        capture_output=True,
    )
    return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", errors="replace")


def generated_pairs() -> list[tuple[int, int]]:
    pairs = [(7, 2), (-7, 2), (7, -2), (-7, -2), (0, 1), (1, -1)]
    seed = 0x5EED_1234
    for _ in range(32):
        seed = (seed * 1_664_525 + 1_013_904_223) & 0xFFFFFFFF
        a = (seed % 257) - 128
        seed = (seed * 1_664_525 + 1_013_904_223) & 0xFFFFFFFF
        b = (seed % 257) - 128
        pairs.append((a, 1 if b == 0 else b))
    return pairs


def build_raw_fixtures() -> list[tuple[str, list[tuple[list[int], str, int | None]], list[int]]]:
    pairs = generated_pairs()
    high_bit = 1 << 63

    def div_cases(rem: bool) -> list[tuple[list[int], str, int | None]]:
        out: list[tuple[list[int], str, int | None]] = []
        for a, b in pairs:
            q = a // b
            out.append(([a, b], "word", a - q * b if rem else q))
        out.append(([7, 0], "revert", None))
        if not rem:
            out.append(([I64_MIN, -1], "revert", None))
        return out

    width_cases: list[tuple[list[int], str, int | None]] = [
        ([200, 55], "word", 255),
        ([0, 0], "word", 0),
        ([200, 100], "revert", None),
    ]
    pol_pairs = [(200, 100), (255, 255), (0, 0), (254, 1)]
    signed_cases = [(I64_MIN, -1), (-1, I64_MAX), (-17, 0x55), (0x1234, -0x1234)]

    fixtures: list[tuple[str, list[tuple[list[int], str, int | None]], list[int]]] = [
        ("arithmetic", [([a, b], "word", (a - b) * 3 + a) for a, b in pairs], []),
        ("division", div_cases(False), []),
        ("remainder", div_cases(True), []),
        (
            "branches",
            [([a, b], "word", 7 if a == b else -abs(a - b)) for a, b in pairs + [(0, 0), (-9, -9), (8, 8)]],
            [],
        ),
        (
            "loop_continue",
            [([n], "word", ((max(n, 0) + 1) // 2) ** 2) for n in range(-2, 41)],
            [],
        ),
        ("internal_calls", [([a], "word", 19 * a + 37) for a, _ in pairs], []),
        (
            "boolean",
            [([flag, a], "word", int(flag == 1 and a > 0)) for a, _ in pairs for flag in (0, 1)],
            [2],
        ),
        ("identity", [([v], "word", v) for v in (I64_MIN, I64_MIN + 1, -1, 0, 1, I64_MAX - 1, I64_MAX)], []),
        (
            "add_trap",
            [
                ([I64_MAX, 0], "word", I64_MAX),
                ([I64_MIN, 0], "word", I64_MIN),
                ([I64_MAX - 1, 1], "word", I64_MAX),
                ([I64_MIN + 1, -1], "word", I64_MIN),
                ([I64_MAX, 1], "revert", None),
                ([I64_MIN, -1], "revert", None),
            ],
            [],
        ),
        (
            "store_width",
            [([a, b], "word", (a + b) // 2) for a, b in [(200, 100), (255, 255), (0, 0), (1, 2), (254, 255)]],
            [-1, 256],
        ),
        ("store_trap", width_cases, [-1, 256]),
        ("return_trap", width_cases, [-1, 256]),
        (
            "intermediate_cap",
            [
                ([I64_MAX, I64_MAX], "word", I64_MAX),
                ([I64_MIN, I64_MAX], "word", -1),
                ([I64_MIN, I64_MIN], "revert", None),
            ],
            [],
        ),
        (
            "multiply_cap",
            [
                ([I64_MAX, 2], "word", I64_MAX),
                ([I64_MIN, 1], "word", I64_MIN // 2),
                ([I64_MAX, 3], "revert", None),
                ([I64_MIN, 2], "revert", None),
            ],
            [],
        ),
        (
            "unsigned_identity",
            [([v], "word", v) for v in (0, 1, I64_MAX, I64_MAX + 1, U64_MAX)],
            [-1, U64_MAX + 1],
        ),
        ("void", [([], "empty", None)], []),
        ("wrapping_store", [([a, b], "word", (a + b) % 256) for a, b in pol_pairs], [-1, 256]),
        ("saturating_store", [([a, b], "word", min(a + b, 255)) for a, b in pol_pairs], [-1, 256]),
        ("wrapping_average", [([a, b], "word", (a + b) // 2) for a, b in pol_pairs], [-1, 256]),
        (
            "wrapping_u64_store",
            [
                ([0, U64_MAX, 1, 2], "word", 0),
                ([1, U64_MAX, 1, 2], "word", U64_MAX - 1),
            ],
            [2],
        ),
        (
            "bit_and",
            [
                ([a, b], "word", a & b)
                for a, b in [
                    (0, U64_MAX),
                    (high_bit, 0x7FFF_FFFF_FFFF_FFFF),
                    (U64_MAX, 0x8000_0000_0000_0001),
                    (0xFEED_BEEF_DEAD_CAFE, 0x0F0F_F0F0_AAAA_5555),
                ]
            ],
            [-1, U64_MAX + 1],
        ),
        ("bit_or", [([a, b], "word", a | b) for a, b in signed_cases], []),
        ("bit_xor", [([a, b], "word", a ^ b) for a, b in signed_cases], []),
        ("bit_not", [([v], "word", ~v) for v in (I64_MIN, I64_MIN + 1, -1, 0, 1, I64_MAX)], []),
        (
            "bit_not_wrapping",
            [
                ([0], "word", 255),
                ([1], "word", 254),
                ([255], "word", 0),
                ([256], "word", 255),
                ([U64_MAX], "revert", None),
            ],
            [-1, U64_MAX + 1],
        ),
        (
            "bit_not_saturating",
            [
                ([0], "word", 0),
                ([1], "word", 0),
                ([255], "word", 0),
                ([256], "word", 0),
                ([U64_MAX], "revert", None),
            ],
            [-1, U64_MAX + 1],
        ),
        (
            "shift_left",
            [
                ([0, 0], "word", 0),
                ([0, 1], "word", 0),
                ([0, 63], "word", 0),
                ([0, 64], "word", 0),
                ([0, 255], "word", 0),
                ([0, 256], "word", 0),
                ([0, U64_MAX], "word", 0),
                ([1, 0], "word", 1),
                ([1, 1], "word", 2),
                ([1, 63], "word", high_bit),
                ([1, 64], "revert", None),
                ([1, 255], "revert", None),
                ([1, 256], "revert", None),
                ([1, U64_MAX], "revert", None),
                ([3, 5], "word", 96),
                ([5, 3], "word", 40),
                ([3, 62], "word", 3 * (1 << 62)),
                ([3, 63], "revert", None),
                ([2, 63], "revert", None),
                ([U64_MAX, 0], "word", U64_MAX),
                ([U64_MAX, 1], "revert", None),
            ],
            [-1, U64_MAX + 1],
        ),
        (
            "shift_right_unsigned",
            [
                ([high_bit, 0], "word", high_bit),
                ([high_bit, 1], "word", high_bit // 2),
                ([high_bit, 62], "word", 2),
                ([high_bit, 63], "word", 1),
                ([high_bit, 64], "word", 0),
                ([U64_MAX, 1], "word", high_bit - 1),
                ([U64_MAX, 63], "word", 1),
                ([U64_MAX, 64], "word", 0),
                ([0xDEAD_BEEF_0000_0000, 32], "word", 0xDEAD_BEEF),
                ([0, U64_MAX], "word", 0),
                ([5, U64_MAX], "word", 0),
            ],
            [-1, U64_MAX + 1],
        ),
        (
            "shift_right",
            [
                ([5, 0], "word", 5),
                ([5, 1], "word", 2),
                ([-5, 1], "word", -3),
                ([1000, 3], "word", 125),
                ([-1000, 3], "word", -125),
                ([200, 3], "word", 25),
                ([3, 200], "word", 0),
                ([5, 63], "word", 0),
                ([5, 64], "word", 0),
                ([5, 255], "word", 0),
                ([5, 256], "word", 0),
                ([5, I64_MAX], "word", 0),
                ([0, I64_MAX], "word", 0),
                ([-1, 0], "word", -1),
                ([-1, 1], "word", -1),
                ([-1, 63], "word", -1),
                ([-1, 64], "word", -1),
                ([-1, 255], "word", -1),
                ([-1, 256], "word", -1),
                ([-1, I64_MAX], "word", -1),
                ([I64_MIN, 63], "word", -1),
                ([I64_MIN, 64], "word", -1),
                ([I64_MIN, I64_MAX], "word", -1),
                ([0, -1], "revert", None),
                ([1, -1], "revert", None),
            ],
            [],
        ),
        (
            "shift_left_signed",
            [
                ([0, 0], "word", 0),
                ([0, 64], "word", 0),
                ([0, I64_MAX], "word", 0),
                ([1, 62], "word", 1 << 62),
                ([1, 63], "revert", None),
                ([-1, 0], "word", -1),
                ([-1, 63], "word", I64_MIN),
                ([-1, 64], "revert", None),
                ([-2, 62], "word", I64_MIN),
                ([-2, 63], "revert", None),
                ([0, -1], "revert", None),
                ([1, -1], "revert", None),
            ],
            [],
        ),
    ]
    return fixtures


REFUSALS = [
    ("refuse_float", "unsupported_type_not_yet"),
    ("refuse_heap", "unsupported_type_not_yet"),
    ("refuse_recursion", "recursive_call"),
]


def verify_raw_fixture(plugin_bin: Path, name: str, cases: list, invalid_first: list[int]) -> tuple[int, int]:
    fab_path = FIXTURES / f"{name}.fab"
    rc, init_bytes, stderr = compile_direct(plugin_bin, fab_path)
    if rc != 0:
        raise AssertionError(f"{name}: emit failed (rc={rc}):\n{stderr}")
    dep = run_evm(init_bytes)
    if dep.status != "return" or len(dep.output) == 0:
        raise AssertionError(f"{name}: deployment failed: {dep}")
    runtime = dep.output
    # Raw deployment prefix is exactly 15 bytes; runtime must match init[15:].
    if runtime != init_bytes[15:]:
        raise AssertionError(f"{name}: installed runtime ({len(runtime)}B) != init[15:] ({len(init_bytes)-15}B)")

    ok_calls = 0
    reverts = 0
    for args, kind, val in cases:
        res = run_evm(runtime, encode_calldata(args))
        if kind == "revert":
            if res.status != "revert":
                raise AssertionError(f"{name} {args}: expected revert, got {res}")
            reverts += 1
        elif kind == "empty":
            if res.status != "return" or res.output != b"":
                raise AssertionError(f"{name} {args}: expected empty return, got {res}")
            ok_calls += 1
        elif kind == "word":
            assert val is not None
            want = signed_word(val)
            if res.status != "return" or res.output != want:
                raise AssertionError(f"{name} {args}: expected {want.hex()}, got {res.status} {res.output.hex()}")
            ok_calls += 1

    # Verify short/trailing calldata reverts.
    sample_args = cases[0][0]
    sample_cd = encode_calldata(sample_args)
    bad_calldatas = [sample_cd + b"\x00", sample_cd + b"\x00" * 32]
    if len(sample_cd) > 0:
        bad_calldatas.append(sample_cd[:-1])
    for bad in bad_calldatas:
        res = run_evm(runtime, bad)
        if res.status != "revert":
            raise AssertionError(f"{name}: expected calldata revert for len={len(bad)}, got {res}")
        reverts += 1

    # Verify invalid first-word reverts.
    for bad_w in invalid_first:
        mut_args = [bad_w] + sample_args[1:]
        res = run_evm(runtime, encode_calldata(mut_args))
        if res.status != "revert":
            raise AssertionError(f"{name}: expected invalid-word revert for {bad_w}, got {res}")
        reverts += 1

    return ok_calls, reverts


def verify_contract_abi(plugin_bin: Path) -> int:
    fab_path = FIXTURES / "contract_abi.fab"
    rc, init_bytes, stderr = compile_via_plugin(plugin_bin, fab_path)
    if rc != 0:
        raise AssertionError(f"contract_abi: live `faber emit --target evm` failed (rc={rc}):\n{stderr}")

    # Byte-for-byte parity check against the checked-in Shanghai revm deployment receipt.
    first_row = json.loads(RECEIPT.read_text().splitlines()[0])
    receipt_init = bytes.fromhex(first_row["calldata"][2:])
    if init_bytes != receipt_init:
        raise AssertionError(
            f"contract_abi: emitted init ({len(init_bytes)}B) differs from receipt ({len(receipt_init)}B)"
        )

    # Nonpayable deployment must revert on nonzero CALLVALUE.
    bad_dep = run_evm(init_bytes, callvalue=1)
    if bad_dep.status != "revert":
        raise AssertionError(f"contract_abi: expected deployment value revert, got {bad_dep}")

    dep = run_evm(init_bytes, callvalue=0)
    if dep.status != "return" or dep.output != init_bytes[27:]:
        raise AssertionError(f"contract_abi: deployment failed or runtime mismatch: {dep.status}")
    runtime = dep.output

    # Replay every transaction from the checked-in Shanghai revm receipt!
    tx_count = 0
    for line in RECEIPT.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "transaction":
            continue
        case_id = row["case_id"]
        outcome = row["outcome"]
        value = int(row["value"])
        cd = bytes.fromhex(row["calldata"][2:])
        if outcome == "deployment_success":
            # Verify our deployment executes cleanly with value=0.
            r = run_evm(init_bytes, callvalue=value)
            if r.status != "return":
                raise AssertionError(f"{case_id}: expected deployment_success, got {r}")
        elif outcome == "deployment_revert":
            r = run_evm(init_bytes, callvalue=value)
            if r.status != "revert":
                raise AssertionError(f"{case_id}: expected deployment_revert, got {r}")
        elif outcome == "successful_call":
            r = run_evm(runtime, calldata=cd, callvalue=value)
            if r.status != "return":
                raise AssertionError(f"{case_id}: expected successful_call, got {r}")
        elif outcome in ("numeric_revert", "calldata_revert", "value_revert"):
            r = run_evm(runtime, calldata=cd, callvalue=value)
            if r.status != "revert":
                raise AssertionError(f"{case_id}: expected {outcome}, got {r}")
        else:
            raise AssertionError(f"unexpected receipt outcome {outcome} in {case_id}")
        tx_count += 1

    # Also verify exact return values for key ABI calls via their canonical selectors!
    # Selectors taken from the receipt's verified Keccak-256 hashes:
    # add(int64,int64) -> 0x1bcd61d4, helpers(int64,int64) -> check dynamically from receipt
    method_sel: dict[str, bytes] = {}
    for line in RECEIPT.read_text().splitlines():
        row = json.loads(line)
        if row.get("kind") == "transaction" and row.get("method") and row["outcome"] == "successful_call":
            method_sel.setdefault(row["method"], bytes.fromhex(row["calldata"][2:10]))

    spot_checks = [
        ("add(int64,int64)", [7, 2], signed_word(9)),
        ("add(int64,int64)", [-7, 2], signed_word(-5)),
        ("subtract(int64,int64)", [7, 2], signed_word(5)),
        ("helpers(int64,int64)", [7, 2], signed_word(15)),
        ("divide(int64,int64)", [-7, 2], signed_word(-4)),
        ("divide(int64,int64)", [7, -2], signed_word(-4)),
        ("signed8(int8)", [-128], signed_word(-128)),
        ("unsigned64(uint64)", [U64_MAX], signed_word(U64_MAX)),
        ("enabled(bool,int64)", [1, 1], signed_word(1)),
        ("enabled(bool,int64)", [1, 0], signed_word(0)),
        ("narrowAdd(uint8,uint8)", [200, 55], signed_word(255)),
        ("finish()", [], b""),
    ]
    for sig, args, want in spot_checks:
        sel = method_sel[sig]
        r = run_evm(runtime, calldata=sel + encode_calldata(args), callvalue=0)
        if r.status != "return" or r.output != want:
            raise AssertionError(f"contract_abi {sig}{args}: expected {want.hex()}, got {r.status} {r.output.hex()}")

    return tx_count


def verify_contract_selection_guards(plugin_bin: Path) -> None:
    fab_path = FIXTURES / "contract_abi.fab"
    hir = subprocess.run([FABER, "emit", "--target", "hir", str(fab_path)], capture_output=True, text=True)
    mir = subprocess.run([FABER, "emit", "--target", "mir", str(fab_path)], capture_output=True, text=True)
    assert hir.returncode == 0 and mir.returncode == 0
    hir_text = hir.stdout
    mir_text = mir.stdout

    def run_doc(mod_hir: str) -> tuple[int, dict]:
        proc = subprocess.run(
            [str(plugin_bin), "emit", "-"],
            input=(mod_hir + "\n" + mir_text).encode("utf-8"),
            capture_output=True,
        )
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        rec = json.loads(err.splitlines()[-1]) if err else {}
        return proc.returncode, rec

    # 1. Non-EVM contract target must be ignored (falls through to missing_entry).
    other_target_hir = hir_text.replace('(string "evm")', '(string "other")')
    assert other_target_hir != hir_text, "expected (string \"evm\") in contract_abi HIR"
    rc, rec = run_doc(other_target_hir)
    if rc != 2 or rec.get("issue") != "missing_entry":
        raise AssertionError(f"non-EVM contract target: expected missing_entry, got rc={rc} rec={rec}")

    # 2. Declared fields on a selected EVM contract must be rejected.
    fields_hir = hir_text.replace("(fields)", "(fields (field (def user 9999) \"x\" 0 let false (annotations) nil (span 0 0)))", 1)
    assert fields_hir != hir_text, "expected empty (fields) in contract_abi HIR"
    rc, rec = run_doc(fields_hir)
    if rc != 2 or rec.get("issue") != "contract_fields_unsupported":
        raise AssertionError(f"contract with fields: expected contract_fields_unsupported, got rc={rc} rec={rec}")

    # 3. Multiple EVM contract items must be rejected, and a preceding non-EVM
    #    contract must be skipped in favor of the EVM contract.
    evm_ann = hir_text.find('(string "evm")')
    assert evm_ann >= 0, "expected (string \"evm\") in contract_abi HIR"
    item_tok = hir_text.rfind("\n        item\n", 0, evm_ann)
    assert item_tok >= 0, "expected enclosing item for contract annotation"
    item_start = hir_text.rfind("(", 0, item_tok)
    assert item_start >= 0
    # Find balanced end of that (item ...) form.
    depth = 0
    in_str = False
    esc = False
    end = item_start
    for i in range(item_start, len(hir_text)):
        c = hir_text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
    contract_item = hir_text[item_start:end]
    dup_hir = hir_text[:end] + " " + contract_item + hir_text[end:]
    rc, rec = run_doc(dup_hir)
    if rc != 2 or rec.get("issue") != "multiple_contracts":
        raise AssertionError(f"multiple EVM contracts: expected multiple_contracts, got rc={rc} rec={rec}")

    other_first_item = contract_item.replace('(string "evm")', '(string "other")')
    mixed_hir = hir_text[:item_start] + other_first_item + " " + hir_text[item_start:]
    proc = subprocess.run(
        [str(plugin_bin), "emit", "-"],
        input=(mixed_hir + "\n" + mir_text).encode("utf-8"),
        capture_output=True,
    )
    if proc.returncode != 0 or len(proc.stdout) == 0:
        raise AssertionError(
            f"preceding non-EVM contract should be skipped: rc={proc.returncode} err={proc.stderr.decode('utf-8', 'replace')}"
        )


def main() -> int:
    # 1. Check strict zero-warning lowering.
    chk = subprocess.run([FABER, "check", "--lower", "--deny-warnings", str(EMITTER)], capture_output=True, text=True)
    if chk.returncode != 0:
        sys.stderr.write(f"faber check failed:\n{chk.stdout}\n{chk.stderr}\n")
        return 1
    print("ok   faber check --lower --deny-warnings")

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        bld = subprocess.run(
            [FABER, "build", "--target", "clif", str(EMITTER), "-o", str(out_dir)],
            capture_output=True,
            text=True,
        )
        if bld.returncode != 0:
            sys.stderr.write(f"CLIF build failed:\n{bld.stdout}\n{bld.stderr}\n")
            return 1
        plugin_bin = out_dir / "faber-emit-evm"
        if not plugin_bin.exists():
            sys.stderr.write(f"expected built binary at {plugin_bin}\n")
            return 1
        print(f"ok   CLIF build ({plugin_bin.name})")

        # 2. Capabilities handshake + live `faber targets` discovery.
        caps_proc = subprocess.run([str(plugin_bin), "capabilities"], capture_output=True, text=True)
        if caps_proc.returncode != 0:
            raise AssertionError(f"capabilities failed: {caps_proc.stderr}")
        caps = json.loads(caps_proc.stdout)
        assert caps["protocol_version"] == 1
        assert caps["target"] == "evm"
        assert caps["input_tiers"] == ["hir", "mir"]
        assert caps["schema_versions"] == {"hir": expected_hir_schema(), "mir": 2}, caps
        env = dict(os.environ)
        env["PATH"] = f"{out_dir}{os.pathsep}{env.get('PATH', '')}"
        tgt = subprocess.run([FABER, "targets"], capture_output=True, text=True, env=env)
        assert tgt.returncode == 0 and "evm available=yes" in tgt.stdout, f"faber targets missed evm:\n{tgt.stdout}"
        print("ok   capabilities + faber targets discovery")

        # 3. Live `faber emit --target evm` smoke on raw fixture.
        rc, raw_out, raw_err = compile_via_plugin(plugin_bin, FIXTURES / "arithmetic.fab")
        assert rc == 0 and len(raw_out) > 15, f"live faber emit arithmetic failed: rc={rc} {raw_err}"
        print(f"ok   live faber emit --target evm arithmetic.fab ({len(raw_out)} bytes)")

        # 4. All 30 raw fixtures.
        total_ok = 0
        total_rev = 0
        raw_fixtures = build_raw_fixtures()
        for name, cases, invalid_first in raw_fixtures:
            ok_c, rev_c = verify_raw_fixture(plugin_bin, name, cases, invalid_first)
            total_ok += ok_c
            total_rev += rev_c
            print(f"ok   raw/{name} ({ok_c} ok, {rev_c} reverts)")

        # 5. All 3 refusal fixtures (structured JSON refusal parity).
        for name, expected_issue in REFUSALS:
            rc, out, err = compile_direct(plugin_bin, FIXTURES / f"{name}.fab")
            if rc != 2:
                raise AssertionError(f"{name}: expected exit 2, got {rc} (stderr={err})")
            rec = json.loads(err.strip().splitlines()[-1])
            if rec.get("kind") != "refusal" or rec.get("issue") != expected_issue:
                raise AssertionError(f"{name}: expected issue={expected_issue}, got {rec}")
            print(f"ok   refusal/{name} (issue={expected_issue})")

        # 6. Full @ contract { target = "evm" } ABI suite + 237 receipt transactions.
        tx_count = verify_contract_abi(plugin_bin)
        print(f"ok   contract_abi ({tx_count} receipt transactions + 12 exact ABI spot checks)")

        # 7. Contract selection guards (target filtering, multiple contracts, declared fields).
        verify_contract_selection_guards(plugin_bin)
        print("ok   contract selection guards (non-EVM target, declared fields, multiple contracts)")

        print(
            f"\nALL PASSED: {len(raw_fixtures)} raw fixtures ({total_ok} calls, {total_rev} reverts), "
            f"{len(REFUSALS)} refusals, 1 contract ABI suite ({tx_count} receipt txs)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
