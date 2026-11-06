"""Deterministic synthetic clip generator — the Python twin of `src/clipgen.fab`.

Both are ports of the acceptance fixture producer's `translation` kind
(`corpus/acceptance/h264-encoder/common.py`, seed 20261030), so the Python
baseline and the Faber routes encode byte-identical clips without reading any
fixture file. The checked-in `fixtures/translation-16x16-2.yuv` is this
producer's output at 16x16 x 2 frames; SHA-256 in PROVENANCE.md.
"""

SEED = 20261030


def mix(value: int) -> int:
    value &= 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    value ^= value >> 15
    value = (value * 0x846CA68B) & 0xFFFFFFFF
    value ^= value >> 16
    return value


def luma(x: int, y: int, frame: int, width: int, height: int, seed: int) -> int:
    sx = (frame * 3 + seed) % max(width, 8)
    sy = (frame * 2 + seed // 3) % max(height, 8)
    hx = min(sx + width // 4, width)
    hy = min(sy + height // 4, height)
    inside = sx <= x < hx and sy <= y < hy
    base = 48 if inside else 112
    return min(235, base + ((x + y + frame) & 15))


def make_frame(out: bytearray, width: int, height: int, frame: int, seed: int) -> None:
    for y in range(height):
        for x in range(width):
            out.append(luma(x, y, frame, width, height, seed))
    cw, ch = width // 2, height // 2
    for y in range(ch):
        for x in range(cw):
            out.append(128 + (mix(seed + frame * 31 + x * 17 + y * 7) % 49) - 24)
    for y in range(ch):
        for x in range(cw):
            out.append(128 + (mix(seed + frame * 47 + x * 11 + y * 19) % 49) - 24)


def make_clip(width: int, height: int, frames: int, seed: int = SEED) -> bytes:
    out = bytearray()
    for frame in range(frames):
        make_frame(out, width, height, frame, seed)
    return bytes(out)


if __name__ == "__main__":
    import hashlib

    fixture = make_clip(16, 16, 2)
    print("clip 16x16x2 sha256", hashlib.sha256(fixture).hexdigest())
    print("expect (PROVENANCE) 75bfb868444b57a213f0c3045e631c92257b5b0836680f4047ad304f62a041f0")
