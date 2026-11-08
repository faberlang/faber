"""Numba njit port of the h264-encoder simulation's encode process.

Same algorithm, same stage order, same syntax tables as `h264_reference.py`
(the tables are imported from there so there is one source of VLC truth) —
but the per-macroblock work runs on numpy arrays under `@njit`, which is the
genuinely fast way to write this workload in the Python family: the encode is
sequential (macroblock order, within-macroblock context chains, one
bitstream), so whole-frame NumPy vectorization is blocked by the data
dependencies, and typed njit loops remove the interpreter overhead while
keeping the exact integer semantics. Single-threaded by construction: plain
`@njit`, no `parallel=True`, no prange.

Output contract: byte-exact. The stream equals `h264_reference.encode`'s
(and the Faber routes') Annex-B output; the reconstruction equals the
checked `expected/translation-16x16-2-reconstruction.yuv`.
"""

import numpy as np
from numba import njit

import h264_reference as ref
from clipgen import make_clip

# --- flattened syntax tables (built from h264_reference's lists) --------------

def _pad_flat(rows, width):
    flat = np.zeros(len(rows) * width, dtype=np.int64)
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            flat[r * width + c] = v
    return flat, width


TOKEN0_BITS_F, T_W = _pad_flat(ref.TOKEN_BITS0, 16)
TOKEN0_LEN_F, _ = _pad_flat(ref.TOKEN_LEN0, 16)
TOKEN1_BITS_F, _ = _pad_flat(ref.TOKEN_BITS1, 16)
TOKEN1_LEN_F, _ = _pad_flat(ref.TOKEN_LEN1, 16)
TOKEN2_BITS_F, _ = _pad_flat(ref.TOKEN_BITS2, 16)
TOKEN2_LEN_F, _ = _pad_flat(ref.TOKEN_LEN2, 16)
CHROMA_TOKEN_BITS_F, C_W = _pad_flat(ref.CHROMA_TOKEN_BITS, 4)
CHROMA_TOKEN_LEN_F, _ = _pad_flat(ref.CHROMA_TOKEN_LEN, 4)
TZ_BITS_F, TZ_W = _pad_flat(ref.TOTAL_ZERO_BITS, 16)
TZ_LEN_F, _ = _pad_flat(ref.TOTAL_ZERO_LEN, 16)
CZ_BITS_F, CZ_W = _pad_flat(ref.CHROMA_ZERO_BITS, 4)
CZ_LEN_F, _ = _pad_flat(ref.CHROMA_ZERO_LEN, 4)
RUN_BITS_F, R_W = _pad_flat(ref.RUN_BITS, 15)
RUN_LEN_F, _ = _pad_flat(ref.RUN_LEN, 15)
ZIGZAG_F = np.array(ref.ZIGZAG4, dtype=np.int64)
QUANT_F = np.array(ref.QUANT, dtype=np.int64)
DEQUANT_F = np.array(ref.DEQUANT, dtype=np.int64)
CHROMA_QP_F = np.array(ref.CHROMA_QP, dtype=np.int64)


# --- bit writer (byte array + bit position threading) -------------------------

@njit
def put_bit(buf, pos, value):
    if pos % 8 == 0:
        buf[pos // 8] = 0
    buf[pos // 8] |= (value & 1) << (7 - pos % 8)
    return pos + 1


@njit
def put_bits(buf, pos, value, width):
    if width <= 0:
        return pos
    shift = width - 1
    while shift >= 0:
        pos = put_bit(buf, pos, (value >> shift) & 1)
        shift -= 1
    return pos


@njit
def put_ue(buf, pos, value):
    code = value + 1
    width = 0
    probe = code
    while probe > 1:
        width += 1
        probe >>= 1
    for _ in range(width):
        pos = put_bit(buf, pos, 0)
    return put_bits(buf, pos, code, width + 1)


@njit
def put_se(buf, pos, value):
    if value > 0:
        code = value * 2 - 1
    else:
        code = value * -2
    return put_ue(buf, pos, code)


@njit
def trailing(buf, pos):
    pos = put_bit(buf, pos, 1)
    while pos % 8 != 0:
        pos = put_bit(buf, pos, 0)
    return pos


@njit
def rbsp_escape_into(stream, stream_pos, rbsp, rbsp_bytes):
    zeros = 0
    for i in range(rbsp_bytes):
        value = rbsp[i]
        if zeros >= 2 and value <= 3:
            stream[stream_pos] = 3
            stream_pos += 1
            zeros = 0
        stream[stream_pos] = value
        stream_pos += 1
        if value == 0:
            zeros += 1
        else:
            zeros = 0
    return stream_pos


@njit
def annex_b_into(stream, stream_pos, nal_header, rbsp, rbsp_bits):
    rbsp_bytes = rbsp_bits // 8
    stream[stream_pos] = 0
    stream[stream_pos + 1] = 0
    stream[stream_pos + 2] = 0
    stream[stream_pos + 3] = 1
    stream[stream_pos + 4] = nal_header
    stream_pos += 5
    return rbsp_escape_into(stream, stream_pos, rbsp, rbsp_bytes)


# --- transform ----------------------------------------------------------------

@njit
def clamp_byte(x):
    if x < 0:
        return 0
    if x > 255:
        return 255
    return x


@njit
def position_class(i):
    return i % 2 + i // 4 % 2


@njit
def forward4(src, out):
    t = np.empty(16, dtype=np.int64)
    for r in range(4):
        i = r * 4
        s0 = src[i] + src[i + 3]
        s1 = src[i + 1] + src[i + 2]
        s2 = src[i + 1] - src[i + 2]
        s3 = src[i] - src[i + 3]
        t[i] = s0 + s1
        t[i + 1] = 2 * s3 + s2
        t[i + 2] = s0 - s1
        t[i + 3] = s3 - 2 * s2
    for c in range(4):
        s0 = t[c] + t[12 + c]
        s1 = t[4 + c] + t[8 + c]
        s2 = t[4 + c] - t[8 + c]
        s3 = t[c] - t[12 + c]
        out[c] = s0 + s1
        out[4 + c] = 2 * s3 + s2
        out[8 + c] = s0 - s1
        out[12 + c] = s3 - 2 * s2


@njit
def inverse4(coeff, out):
    t = np.empty(16, dtype=np.int64)
    for r in range(4):
        i = r * 4
        s0 = coeff[i] + coeff[i + 2]
        s1 = coeff[i] - coeff[i + 2]
        s2 = (coeff[i + 1] >> 1) - coeff[i + 3]
        s3 = coeff[i + 1] + (coeff[i + 3] >> 1)
        t[i] = s0 + s3
        t[i + 1] = s1 + s2
        t[i + 2] = s1 - s2
        t[i + 3] = s0 - s3
    for c in range(4):
        s0 = t[c] + t[8 + c]
        s1 = t[c] - t[8 + c]
        s2 = (t[4 + c] >> 1) - t[12 + c]
        s3 = t[4 + c] + (t[12 + c] >> 1)
        out[c] = (s0 + s3 + 32) >> 6
        out[4 + c] = (s1 + s2 + 32) >> 6
        out[8 + c] = (s1 - s2 + 32) >> 6
        out[12 + c] = (s0 - s3 + 32) >> 6


@njit
def quantize4(coeff, qp, out):
    shift = 15 + qp // 6
    rounding = 1 << (shift - 1)
    for i in range(16):
        x = coeff[i]
        magnitude = -x if x < 0 else x
        scale = QUANT_F[qp % 6 * 3 + position_class(i)]
        q = (magnitude * scale + rounding) >> shift
        out[i] = -q if x < 0 else q


@njit
def dequantize4(coeff, qp, out):
    for i in range(16):
        scale = DEQUANT_F[qp % 6 * 3 + position_class(i)]
        out[i] = coeff[i] * scale << (qp // 6)


@njit
def chroma_qp(qp):
    if qp < 30:
        return qp
    return CHROMA_QP_F[qp - 30]


@njit
def chroma_dc_quant(sums, qp, out):
    q = chroma_qp(qp)
    shift = 16 + q // 6
    rounding = 1 << (shift - 1)
    # hadamard2
    a = sums[0] + sums[1]
    b = sums[0] - sums[1]
    c = sums[2] + sums[3]
    d = sums[2] - sums[3]
    dc0 = a + c
    dc1 = b + d
    dc2 = a - c
    dc3 = b - d
    dc = (dc0, dc1, dc2, dc3)
    for k in range(4):
        value = dc[k]
        magnitude = -value if value < 0 else value
        level = (magnitude * QUANT_F[q % 6 * 3] + rounding) >> shift
        out[k] = -level if value < 0 else level


@njit
def chroma_dc_inverse(levels, qp, out):
    q = chroma_qp(qp)
    a = levels[0] + levels[1]
    b = levels[0] - levels[1]
    c = levels[2] + levels[3]
    d = levels[2] - levels[3]
    dc = (a + c, b + d, a - c, b - d)
    for k in range(4):
        out[k] = dc[k] * DEQUANT_F[q % 6 * 3] << (q // 6) >> 1


# --- cavlc --------------------------------------------------------------------

@njit
def cavlc_zero_token(buf, pos, n_c):
    if n_c == -1:
        return put_bits(buf, pos, 1, 2)
    if n_c < 2:
        return put_bits(buf, pos, 1, 1)
    if n_c < 4:
        return put_bits(buf, pos, 3, 2)
    if n_c < 8:
        return put_bits(buf, pos, 15, 4)
    return put_bits(buf, pos, 3, 6)


@njit
def cavlc_token(buf, pos, total_coeff, trailing_ones, n_c):
    if total_coeff == 0:
        return cavlc_zero_token(buf, pos, n_c)
    if n_c == -1:
        return put_bits(buf, pos, CHROMA_TOKEN_BITS_F[total_coeff * C_W + trailing_ones],
                        CHROMA_TOKEN_LEN_F[total_coeff * C_W + trailing_ones])
    if n_c < 0:
        return pos
    if n_c >= 8:
        return put_bits(buf, pos, (total_coeff - 1) * 4 + trailing_ones, 6)
    table = 0
    if n_c >= 4:
        table = 2
    elif n_c >= 2:
        table = 1
    idx = (total_coeff - 1)
    if table == 0:
        return put_bits(buf, pos, TOKEN0_BITS_F[trailing_ones * T_W + idx],
                        TOKEN0_LEN_F[trailing_ones * T_W + idx])
    if table == 1:
        return put_bits(buf, pos, TOKEN1_BITS_F[trailing_ones * T_W + idx],
                        TOKEN1_LEN_F[trailing_ones * T_W + idx])
    return put_bits(buf, pos, TOKEN2_BITS_F[trailing_ones * T_W + idx],
                    TOKEN2_LEN_F[trailing_ones * T_W + idx])


@njit
def cavlc_total_zeros(buf, pos, total_coeff, total_zeros, max_coeff):
    if total_coeff == max_coeff:
        return pos
    if max_coeff == 4:
        row = total_coeff - 1
        return put_bits(buf, pos, CZ_BITS_F[row * CZ_W + total_zeros],
                        CZ_LEN_F[row * CZ_W + total_zeros])
    row = total_coeff - 1
    return put_bits(buf, pos, TZ_BITS_F[row * TZ_W + total_zeros],
                    TZ_LEN_F[row * TZ_W + total_zeros])


@njit
def cavlc_run_before(buf, pos, zeros_left, run):
    if zeros_left <= 0:
        return pos
    row = 6 if zeros_left >= 7 else zeros_left - 1
    return put_bits(buf, pos, RUN_BITS_F[row * R_W + run], RUN_LEN_F[row * R_W + run])


@njit
def cavlc_level(buf, pos, level, first, trailing_ones, suffix_length):
    magnitude = -level if level < 0 else level
    if level < 0:
        code_base = magnitude * 2 - 1
    else:
        code_base = magnitude * 2 - 2
    if first and trailing_ones < 3:
        level_code = code_base - 2
    else:
        level_code = code_base
    one = 1
    prefix = 0
    suffix = 0
    selected = False
    while not selected:
        suffix_size = suffix_length
        if prefix == 14 and suffix_length == 0:
            suffix_size = 4
        if prefix >= 15:
            suffix_size = prefix - 3
        p = prefix if prefix < 15 else 15
        base = p << suffix_length
        if prefix >= 15 and suffix_length == 0:
            base = base + 15
        if prefix >= 16:
            base = base + (one << (prefix - 3)) - 4096
        if level_code >= base and level_code < base + (one << suffix_size):
            suffix = level_code - base
            selected = True
        else:
            prefix += 1
    for _ in range(prefix):
        pos = put_bit(buf, pos, 0)
    pos = put_bit(buf, pos, 1)
    pos = put_bits(buf, pos, suffix, suffix_size)
    if suffix_length == 0:
        suffix_length = 1
    if suffix_length == 1 and magnitude > 3:
        suffix_length = 2
    elif suffix_length == 2 and magnitude > 6:
        suffix_length = 3
    elif suffix_length == 3 and magnitude > 12:
        suffix_length = 4
    elif suffix_length == 4 and magnitude > 24:
        suffix_length = 5
    elif suffix_length == 5 and magnitude > 48:
        suffix_length = 6
    return pos, suffix_length


@njit
def cavlc_write(buf, pos, coeffs, n_c, max_coeff):
    levels = np.empty(max_coeff, dtype=np.int64)
    runs = np.empty(max_coeff, dtype=np.int64)
    n_levels = 0
    run = 0
    for i in range(max_coeff):
        value = coeffs[i]
        if value == 0:
            run += 1
        else:
            levels[n_levels] = value
            runs[n_levels] = run
            n_levels += 1
            run = 0
    total_coeff = n_levels
    if total_coeff == 0:
        return cavlc_zero_token(buf, pos, n_c), 0
    trailing_ones = 0
    ti = total_coeff - 1
    while ti >= 0 and trailing_ones < 3:
        magnitude = -levels[ti] if levels[ti] < 0 else levels[ti]
        if magnitude != 1:
            ti = -1
        else:
            trailing_ones += 1
            ti -= 1
    pos = cavlc_token(buf, pos, total_coeff, trailing_ones, n_c)
    sign_i = total_coeff - 1
    while sign_i >= total_coeff - trailing_ones:
        pos = put_bit(buf, pos, 1 if levels[sign_i] < 0 else 0)
        sign_i -= 1
    suffix_length = 1 if (total_coeff > 10 and trailing_ones < 3) else 0
    level_i = total_coeff - trailing_ones - 1
    first = True
    while level_i >= 0:
        pos, suffix_length = cavlc_level(buf, pos, levels[level_i], first,
                                         trailing_ones, suffix_length)
        first = False
        level_i -= 1
    total_zeros = 0
    for k in range(n_levels):
        total_zeros += runs[k]
    pos = cavlc_total_zeros(buf, pos, total_coeff, total_zeros, max_coeff)
    zeros_left = total_zeros
    run_i = total_coeff - 1
    while run_i > 0 and zeros_left > 0:
        before = runs[run_i]
        pos = cavlc_run_before(buf, pos, zeros_left, before)
        zeros_left -= before
        run_i -= 1
    return pos, total_coeff


# --- inter --------------------------------------------------------------------

SEARCH = np.array([0, -2, 2, -4, 4], dtype=np.int64)
BX_ORDER_P = np.array([0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3], dtype=np.int64)
BY_ORDER_P = np.array([0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3], dtype=np.int64)
BX_ORDER_I = np.array([0, 4, 0, 4, 8, 12, 8, 12, 0, 4, 0, 4, 8, 12, 8, 12], dtype=np.int64)
BY_ORDER_I = np.array([0, 0, 4, 4, 0, 0, 4, 4, 8, 8, 12, 12, 8, 8, 12, 12], dtype=np.int64)


@njit
def inter_encode_mb(buf, pos, frame_num, mb_index, qp, source, reference,
                    prediction, recon_mb, counts, scratch16):
    dx = 0
    dy = 0
    best = 2147483647
    for cy in range(5):
        for cx in range(5):
            cdy = SEARCH[cy]
            cdx = SEARCH[cx]
            total = 0
            for y in range(16):
                base_ref = (y + cdy + 4) * 24 + cdx + 4
                base_src = y * 16
                for x in range(16):
                    d = source[base_src + x] - reference[base_ref + x]
                    total += -d if d < 0 else d
            if total < best:
                best = total
                dx = cdx
                dy = cdy
    # build prediction
    for y in range(16):
        src_row = (y + dy + 4) * 24 + dx + 4
        dst_row = y * 16
        for x in range(16):
            prediction[dst_row + x] = reference[src_row + x]
    for plane in range(2):
        rbase = 576 + plane * 144
        pbase = 256 + plane * 64
        for y in range(8):
            rrow = rbase + (y + dy // 2 + 2) * 12 + dx // 2 + 2
            prow = pbase + y * 8
            for x in range(8):
                prediction[prow + x] = reference[rrow + x]
    # slice header
    pos = put_ue(buf, pos, mb_index)
    pos = put_ue(buf, pos, 5)
    pos = put_ue(buf, pos, 0)
    pos = put_bits(buf, pos, frame_num % 16, 4)
    pos = put_bit(buf, pos, 0)
    pos = put_bit(buf, pos, 0)
    pos = put_bit(buf, pos, 0)
    pos = put_se(buf, pos, 0)
    pos = put_ue(buf, pos, 1)
    pos = put_ue(buf, pos, 0)
    pos = put_ue(buf, pos, 0)
    pos = put_se(buf, pos, dx * 4)
    pos = put_se(buf, pos, dy * 4)
    pos = put_ue(buf, pos, 12)  # CBP 47: all luma plus chroma DC and AC
    pos = put_se(buf, pos, 0)
    for i in range(384):
        recon_mb[i] = 128
    for k in range(16):
        counts[k] = 0
    for block in range(16):
        bx = BX_ORDER_P[block]
        by = BY_ORDER_P[block]
        for y in range(4):
            srow = (by * 4 + y) * 16 + bx * 4
            for x in range(4):
                scratch16[y * 4 + x] = source[srow + x] - prediction[srow + x]
        forward4(scratch16[0:16], scratch16[16:32])
        quantize4(scratch16[16:32], qp, scratch16[16:32])
        for i in range(16):
            scratch16[32 + i] = scratch16[16 + ZIGZAG_F[i]]
        local_x = bx * 4
        local_y = by * 4
        left = local_x > 0
        top = local_y > 0
        if left and top:
            ncv = (counts[local_y // 4 * 4 + local_x // 4 - 1]
                   + counts[(local_y // 4 - 1) * 4 + local_x // 4] + 1) // 2
        elif left:
            ncv = counts[local_y // 4 * 4 + local_x // 4 - 1]
        elif top:
            ncv = counts[(local_y // 4 - 1) * 4 + local_x // 4]
        else:
            ncv = 0
        pos, total_coeff = cavlc_write(buf, pos, scratch16[32:48], ncv, 16)
        counts[by * 4 + bx] = total_coeff
        dequantize4(scratch16[16:32], qp, scratch16[16:32])
        inverse4(scratch16[16:32], scratch16[16:32])
        for y in range(4):
            srow = (by * 4 + y) * 16 + bx * 4
            for x in range(4):
                pred = prediction[srow + x]
                v = pred + scratch16[16 + y * 4 + x]
                recon_mb[srow + x] = clamp_byte(v)
    # Chroma residual: both planes' DC blocks, then each plane's four AC
    # blocks. One macroblock is one slice, so the 2x2 chroma AC array's own
    # neighbours carry the nC context: block 0 none, block 1 block 0 (left),
    # block 2 block 0 (top), block 3 the average of blocks 1 and 2.
    qcv = chroma_qp(qp)
    for plane in range(2):
        src_base = 256 if plane == 0 else 320
        poff = 64 + plane * 60
        for by in range(2):
            for bx in range(2):
                block = by * 2 + bx
                total = 0
                for y in range(4):
                    srow = src_base + (by * 4 + y) * 8 + bx * 4
                    for x in range(4):
                        scratch16[48 + y * 4 + x] = source[srow + x] - prediction[srow + x]
                for k in range(16):
                    total += scratch16[48 + k]
                scratch16[32 + block] = total
                forward4(scratch16[48:64], scratch16[16:32])
                quantize4(scratch16[16:32], qcv, scratch16[16:32])
                for i in range(15):
                    scratch16[poff + block * 15 + i] = scratch16[16 + ZIGZAG_F[i + 1]]
        chroma_dc_quant(scratch16[32:36], qp, scratch16[16:20])
        for k in range(4):
            scratch16[40 + plane * 4 + k] = 0
        for k in range(4):
            scratch16[k] = scratch16[16 + k]
        pos, _ = cavlc_write(buf, pos, scratch16[0:4], -1, 4)
        chroma_dc_inverse(scratch16[0:4], qp, scratch16[16:20])
        for k in range(4):
            scratch16[40 + plane * 4 + k] = scratch16[16 + k]
    for plane in range(2):
        src_base = 256 if plane == 0 else 320
        poff = 64 + plane * 60
        t0 = cavlc_write(buf, pos, scratch16[poff:poff + 15], 0, 15)
        pos = t0[0]
        t0c = t0[1]
        t1 = cavlc_write(buf, pos, scratch16[poff + 15:poff + 30], t0c, 15)
        pos = t1[0]
        t1c = t1[1]
        t2 = cavlc_write(buf, pos, scratch16[poff + 30:poff + 45], t0c, 15)
        pos = t2[0]
        t2c = t2[1]
        pos, _ = cavlc_write(buf, pos, scratch16[poff + 45:poff + 60], (t1c + t2c + 1) // 2, 15)
        for by in range(2):
            for bx in range(2):
                block = by * 2 + bx
                for i in range(16):
                    scratch16[184 + i] = 0
                for i in range(15):
                    scratch16[184 + ZIGZAG_F[i + 1]] = scratch16[poff + block * 15 + i]
                dequantize4(scratch16[184:200], qcv, scratch16[200:216])
                scratch16[200] = scratch16[40 + plane * 4 + block]
                inverse4(scratch16[200:216], scratch16[200:216])
                for y in range(4):
                    srow = src_base + (by * 4 + y) * 8 + bx * 4
                    for x in range(4):
                        v = prediction[srow + x] + scratch16[200 + y * 4 + x]
                        recon_mb[srow + x] = clamp_byte(v)
    pos = trailing(buf, pos)
    return pos, dx, dy


# --- intra --------------------------------------------------------------------

@njit
def intra_slice(buf, pos, mb_index, qp, source, recon_mb, counts, scratch32):
    pos = put_ue(buf, pos, mb_index)
    pos = put_ue(buf, pos, 7)
    pos = put_ue(buf, pos, 0)
    pos = put_bits(buf, pos, 0, 4)
    pos = put_ue(buf, pos, 0)
    pos = put_bit(buf, pos, 0)
    pos = put_bit(buf, pos, 0)
    pos = put_se(buf, pos, 0)
    pos = put_ue(buf, pos, 1)
    # macroblock header: mb_type I4x4, sixteen CBP luma flags, CBP chroma,
    # mb_qp_delta.
    pos = put_ue(buf, pos, 0)
    for _ in range(16):
        pos = put_bit(buf, pos, 1)
    pos = put_ue(buf, pos, 0)
    pos = put_ue(buf, pos, 0)  # CBP 47: all luma plus chroma DC and AC
    pos = put_se(buf, pos, 0)
    for i in range(384):
        recon_mb[i] = 128
    for k in range(16):
        counts[k] = 0
    # 16 luma 4x4 blocks in the intra block order; source is a 16x16 plane
    # with an 8x8 chroma continuation at 256/320, laid out like a full frame.
    for block in range(16):
        bx = BX_ORDER_I[block]
        by = BY_ORDER_I[block]
        have_left = bx > 0
        have_top = by > 0
        if have_left and have_top:
            left = 0
            top = 0
            for k in range(4):
                left += recon_mb[(by + k) * 16 + bx - 1]
                top += recon_mb[(by - 1) * 16 + bx + k]
            pred = (left + top + 4) >> 3
        elif have_left:
            left = 0
            for k in range(4):
                left += recon_mb[(by + k) * 16 + bx - 1]
            pred = (left + 2) >> 2
        elif have_top:
            top = 0
            for k in range(4):
                top += recon_mb[(by - 1) * 16 + bx + k]
            pred = (top + 2) >> 2
        else:
            pred = 128
        for y in range(4):
            srow = (by + y) * 16 + bx
            for x in range(4):
                scratch32[y * 4 + x] = source[srow + x] - pred
        forward4(scratch32[0:16], scratch32[16:32])
        quantize4(scratch32[16:32], qp, scratch32[16:32])
        for i in range(16):
            scratch32[32 + i] = scratch32[16 + ZIGZAG_F[i]]
        left_c = bx > 0
        top_c = by > 0
        if left_c and top_c:
            ncv = (counts[by // 4 * 4 + bx // 4 - 1]
                   + counts[(by // 4 - 1) * 4 + bx // 4] + 1) // 2
        elif left_c:
            ncv = counts[by // 4 * 4 + bx // 4 - 1]
        elif top_c:
            ncv = counts[(by // 4 - 1) * 4 + bx // 4]
        else:
            ncv = 0
        pos, total_coeff = cavlc_write(buf, pos, scratch32[32:48], ncv, 16)
        counts[by // 4 * 4 + bx // 4] = total_coeff
        dequantize4(scratch32[16:32], qp, scratch32[16:32])
        inverse4(scratch32[16:32], scratch32[16:32])
        for y in range(4):
            srow = (by + y) * 16 + bx
            for x in range(4):
                v = pred + scratch32[16 + y * 4 + x]
                recon_mb[srow + x] = clamp_byte(v)
    # Chroma residual: both planes' DC blocks, then each plane's four AC
    # blocks (the same 2x2-array nC context as the inter path).
    qcv = chroma_qp(qp)
    for plane in range(2):
        base = 256 if plane == 0 else 320
        poff = 64 + plane * 60
        for by in range(2):
            for bx in range(2):
                block = by * 2 + bx
                total = 0
                for y in range(4):
                    srow = base + (by * 4 + y) * 8 + bx * 4
                    for x in range(4):
                        scratch32[48 + y * 4 + x] = source[srow + x] - 128
                for k in range(16):
                    total += scratch32[48 + k]
                scratch32[32 + block] = total
                forward4(scratch32[48:64], scratch32[16:32])
                quantize4(scratch32[16:32], qcv, scratch32[16:32])
                for i in range(15):
                    scratch32[poff + block * 15 + i] = scratch32[16 + ZIGZAG_F[i + 1]]
        chroma_dc_quant(scratch32[32:36], qp, scratch32[16:20])
        for k in range(4):
            scratch32[k] = scratch32[16 + k]
        pos, _ = cavlc_write(buf, pos, scratch32[0:4], -1, 4)
        chroma_dc_inverse(scratch32[0:4], qp, scratch32[16:20])
        for k in range(4):
            scratch32[40 + plane * 4 + k] = scratch32[16 + k]
    for plane in range(2):
        base = 256 if plane == 0 else 320
        poff = 64 + plane * 60
        t0 = cavlc_write(buf, pos, scratch32[poff:poff + 15], 0, 15)
        pos = t0[0]
        t0c = t0[1]
        t1 = cavlc_write(buf, pos, scratch32[poff + 15:poff + 30], t0c, 15)
        pos = t1[0]
        t1c = t1[1]
        t2 = cavlc_write(buf, pos, scratch32[poff + 30:poff + 45], t0c, 15)
        pos = t2[0]
        t2c = t2[1]
        pos, _ = cavlc_write(buf, pos, scratch32[poff + 45:poff + 60], (t1c + t2c + 1) // 2, 15)
        for by in range(2):
            for bx in range(2):
                block = by * 2 + bx
                for i in range(16):
                    scratch32[184 + i] = 0
                for i in range(15):
                    scratch32[184 + ZIGZAG_F[i + 1]] = scratch32[poff + block * 15 + i]
                dequantize4(scratch32[184:200], qcv, scratch32[200:216])
                scratch32[200] = scratch32[40 + plane * 4 + block]
                inverse4(scratch32[200:216], scratch32[200:216])
                for y in range(4):
                    srow = base + (by * 4 + y) * 8 + bx * 4
                    for x in range(4):
                        v = 128 + scratch32[200 + y * 4 + x]
                        recon_mb[srow + x] = clamp_byte(v)
    return trailing(buf, pos)


@njit
def write_sps_pps(stream, stream_pos, width, height, qp):
    scratch = np.empty(64, dtype=np.uint8)
    pos = 0
    mb_w = width // 16
    mb_h = height // 16
    pos = put_bits(scratch, pos, 66, 8)
    pos = put_bits(scratch, pos, 64, 8)
    pos = put_bits(scratch, pos, 40, 8)
    pos = put_ue(scratch, pos, 0)
    pos = put_ue(scratch, pos, 0)
    pos = put_ue(scratch, pos, 2)
    pos = put_ue(scratch, pos, 1)
    pos = put_bit(scratch, pos, 0)
    pos = put_ue(scratch, pos, mb_w - 1)
    pos = put_ue(scratch, pos, mb_h - 1)
    pos = put_bit(scratch, pos, 1)
    pos = put_bit(scratch, pos, 1)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 1)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 1)
    pos = put_bits(scratch, pos, 5, 3)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 1)
    pos = put_bits(scratch, pos, 1, 32)
    pos = put_bits(scratch, pos, 60, 32)
    pos = put_bit(scratch, pos, 1)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = trailing(scratch, pos)
    stream_pos = annex_b_into(stream, stream_pos, 103, scratch, pos)
    pos = 0
    pos = put_ue(scratch, pos, 0)
    pos = put_ue(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = put_ue(scratch, pos, 0)
    pos = put_ue(scratch, pos, 0)
    pos = put_ue(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = put_bits(scratch, pos, 0, 2)
    pos = put_se(scratch, pos, qp - 26)
    pos = put_se(scratch, pos, 0)
    pos = put_se(scratch, pos, 0)
    pos = put_bit(scratch, pos, 1)
    pos = put_bit(scratch, pos, 0)
    pos = put_bit(scratch, pos, 0)
    pos = trailing(scratch, pos)
    stream_pos = annex_b_into(stream, stream_pos, 104, scratch, pos)
    return stream_pos


# --- serial driver --------------------------------------------------------------

@njit
def encode_frames_numba(clip, width, height, count, qp,
                        stream, recon):
    frame_size = width * height * 3 // 2
    stream_pos = write_sps_pps(stream, 0, width, height, qp)
    previous = np.empty(frame_size, dtype=np.uint8)
    moving = 0
    source = np.empty(384, dtype=np.int64)
    reference = np.empty(576 + 288, dtype=np.int64)
    prediction = np.empty(384, dtype=np.int64)
    recon_mb = np.empty(384, dtype=np.uint8)
    counts = np.empty(16, dtype=np.int64)
    scratch = np.empty(256, dtype=np.int64)
    rbsp = np.empty(1 << 18, dtype=np.uint8)
    for frame in range(count):
        lo = frame * frame_size
        recon_frame = recon[lo:lo + frame_size]
        recon_frame[:] = 128
        blocks = (width // 16) * (height // 16)
        for mb in range(blocks):
            mx = mb % (width // 16)
            my = mb // (width // 16)
            # extract 384-sample source block
            k = 0
            for y in range(16):
                row = lo + (my * 16 + y) * width + mx * 16
                for x in range(16):
                    source[k] = clip[row + x]
                    k += 1
            for plane in range(2):
                base = width * height + plane * (width * height // 4)
                for y in range(8):
                    row = lo + base + (my * 8 + y) * (width // 2) + mx * 8
                    for x in range(8):
                        source[k] = clip[row + x]
                        k += 1
            is_intra = frame % 30 == 0
            if is_intra:
                pos = intra_slice(rbsp, 0, mb, qp, source, recon_mb, counts, scratch)
                nal = 101
            else:
                # motion window (24x24 luma + 12x12 x2 chroma, clamped borders)
                k = 0
                for y in range(24):
                    ry = my * 16 + y - 4
                    if ry < 0:
                        ry = 0
                    if ry > height - 1:
                        ry = height - 1
                    for x in range(24):
                        rx = mx * 16 + x - 4
                        if rx < 0:
                            rx = 0
                        if rx > width - 1:
                            rx = width - 1
                        reference[k] = previous[ry * width + rx]
                        k += 1
                for plane in range(2):
                    pbase = width * height + plane * (width * height // 4)
                    for y in range(12):
                        ry = my * 8 + y - 2
                        if ry < 0:
                            ry = 0
                        if ry > height // 2 - 1:
                            ry = height // 2 - 1
                        for x in range(12):
                            rx = mx * 8 + x - 2
                            if rx < 0:
                                rx = 0
                            if rx > width // 2 - 1:
                                rx = width // 2 - 1
                            reference[k] = previous[pbase + ry * (width // 2) + rx]
                            k += 1
                pos, dx, dy = inter_encode_mb(rbsp, 0, frame % 30, mb, qp,
                                              source, reference, prediction,
                                              recon_mb, counts, scratch)
                if dx != 0 or dy != 0:
                    moving += 1
                nal = 65
            stream_pos = annex_b_into(stream, stream_pos, nal, rbsp, pos)
            # scatter recon block into the frame
            k = 0
            for y in range(16):
                row = (my * 16 + y) * width + mx * 16
                for x in range(16):
                    recon_frame[row + x] = recon_mb[k]
                    k += 1
            for plane in range(2):
                base = width * height + plane * (width * height // 4)
                for y in range(8):
                    row = base + (my * 8 + y) * (width // 2) + mx * 8
                    for x in range(8):
                        recon_frame[row + x] = recon_mb[k]
                        k += 1
        if frame + 1 < count:
            previous[:] = recon_frame
    return stream_pos, moving


def encode(clip_bytes, width, height, count, qp):
    """Encode bytes -> (stream bytes, reconstruction bytes, moving blocks)."""
    clip = np.frombuffer(clip_bytes, dtype=np.uint8)
    frame_size = width * height * 3 // 2
    if clip.size != frame_size * count:
        raise ValueError("input length does not match dimensions and frame count")
    # generous stream capacity: raw bits plus worst-case escape growth
    cap = clip.size * 8 * 2 + (1 << 20)
    stream = np.empty(cap, dtype=np.uint8)
    recon = np.empty(clip.size, dtype=np.uint8)
    stream_pos, moving = encode_frames_numba(clip, width, height, count, qp,
                                             stream, recon)
    return stream[:stream_pos].tobytes(), recon.tobytes(), moving


if __name__ == "__main__":
    import hashlib
    import sys
    import time

    width, height, frames, qp = 16, 16, 2, 28
    if len(sys.argv) > 4:
        width, height, frames, qp = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    clip = make_clip(width, height, frames)
    start = time.perf_counter()
    encode(clip[:384], 16, 16, 1, qp)  # compile warmup (excluded from any timing)
    compile_s = time.perf_counter() - start
    start = time.perf_counter()
    stream, recon, moving = encode(clip, width, height, frames, qp)
    elapsed = time.perf_counter() - start
    print("compile seconds (first call, excluded from timing)", round(compile_s, 3))
    print("stream bytes", len(stream), "sha256", hashlib.sha256(stream).hexdigest())
    print("recon bytes", len(recon), "sha256", hashlib.sha256(recon).hexdigest())
    print("moving blocks", moving, "| encode seconds", round(elapsed, 6))
