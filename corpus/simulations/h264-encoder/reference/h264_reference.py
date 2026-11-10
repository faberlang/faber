"""Pure-Python port of the h264-encoder simulation's encode process.

This is the readable, line-by-line twin of the Faber package sources
(`src/bits.fab`, `src/cavlc.fab`, `src/transform.fab`, `src/inter.fab`,
`src/intra.fab`, `src/serial.fab`): one I4 slice or restricted P16x16 slice
per macroblock, macroblock order, CAVLC, QP 28-style quantization, serial
reference chain. Division and shift semantics match Faber's number rules:
`/` and `>>` floor (Python's native `//` and `>>`), `%` takes the divisor's
sign (divisors here are always positive).

The output is byte-exact: the Annex-B stream equals the checked
`expected/translation-16x16-2.264` for the checked fixture at QP 28, and the
reconstruction equals `expected/translation-16x16-2-reconstruction.yuv`.
"""

from clipgen import make_clip

# --- transform.fab -----------------------------------------------------------

ZIGZAG4 = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15]
DEQUANT = [10, 13, 16, 11, 14, 18, 13, 16, 20, 14, 18, 23, 16, 20, 25, 18, 23, 29]
QUANT = [13107, 8066, 5243, 11916, 7490, 4660, 10082, 6554, 4194,
         9362, 5825, 3647, 8192, 5243, 3355, 7282, 4559, 2893]
CHROMA_QP = [29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36,
             37, 37, 37, 38, 38, 38, 39, 39, 39, 39]


def clamp_byte(x):
    return min(max(x, 0), 255)


def position_class(i):
    return i % 2 + i // 4 % 2


def forward4(src):
    t = [0] * 16
    out = [0] * 16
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
    return out


def inverse4(coeff):
    t = [0] * 16
    out = [0] * 16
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
    return out


def quantize4(coeff, qp):
    shift = 15 + qp // 6
    rounding = 1 << (shift - 1)
    out = []
    for i in range(16):
        x = coeff[i]
        magnitude = -x if x < 0 else x
        scale = QUANT[qp % 6 * 3 + position_class(i)]
        q = (magnitude * scale + rounding) >> shift
        out.append(-q if x < 0 else q)
    return out


def dequantize4(coeff, qp):
    out = []
    for i in range(16):
        scale = DEQUANT[qp % 6 * 3 + position_class(i)]
        out.append(coeff[i] * scale << (qp // 6))
    return out


def zigzag4(block):
    return [block[i] for i in ZIGZAG4]


def chroma_qp(qp):
    return qp if qp < 30 else CHROMA_QP[qp - 30]


def hadamard2(values):
    a = values[0] + values[1]
    b = values[0] - values[1]
    c = values[2] + values[3]
    d = values[2] - values[3]
    return [a + c, b + d, a - c, b - d]


def chroma_dc_quant(sums, qp):
    q = chroma_qp(qp)
    shift = 16 + q // 6
    rounding = 1 << (shift - 1)
    dc = hadamard2(sums)
    out = []
    for value in dc:
        magnitude = -value if value < 0 else value
        level = (magnitude * QUANT[q % 6 * 3] + rounding) >> shift
        out.append(-level if value < 0 else level)
    return out


def chroma_dc_inverse(levels, qp):
    q = chroma_qp(qp)
    dc = hadamard2(levels)
    return [value * DEQUANT[q % 6 * 3] << (q // 6) >> 1 for value in dc]


# --- bits.fab ----------------------------------------------------------------


class Bits:
    def __init__(self):
        self.data = bytearray()
        self.used = 0

    def put_bit(self, value):
        bit = value & 1
        if self.used % 8 == 0:
            self.data.append(0)
        index = len(self.data) - 1
        shift = 7 - self.used % 8
        self.data[index] |= bit << shift
        self.used += 1

    def put_bits(self, value, width):
        if width <= 0:
            return
        shift = width - 1
        while shift >= 0:
            self.put_bit(value >> shift & 1)
            shift -= 1

    def put_ue(self, value):
        code = value + 1
        width = 0
        probe = code
        while probe > 1:
            width += 1
            probe >>= 1
        for _ in range(width):
            self.put_bit(0)
        self.put_bits(code, width + 1)

    def put_se(self, value):
        if value > 0:
            code = value * 2 - 1
        else:
            code = value * -2
        self.put_ue(code)

    def trailing(self):
        self.put_bit(1)
        while self.used % 8 != 0:
            self.put_bit(0)


def rbsp_escape(source):
    result = bytearray()
    zeros = 0
    for byte in source:
        value = byte
        if zeros >= 2 and value <= 3:
            result.append(3)
            zeros = 0
        result.append(byte)
        zeros = zeros + 1 if value == 0 else 0
    return bytes(result)


def annex_b(nal_header, rbsp):
    result = bytearray([0, 0, 0, 1, nal_header])
    result.extend(rbsp_escape(rbsp.data))
    return bytes(result)


# --- cavlc.fab ---------------------------------------------------------------

TOKEN_BITS0 = [[5, 7, 7, 7, 7, 15, 11, 8, 15, 11, 15, 11, 15, 11, 7, 4], [1, 4, 6, 6, 6, 6, 14, 10, 14, 10, 14, 10, 1, 14, 10, 6], [0, 1, 5, 5, 5, 5, 5, 13, 9, 13, 9, 13, 9, 13, 9, 5], [0, 0, 3, 3, 4, 4, 4, 4, 4, 12, 12, 8, 12, 8, 12, 8]]
TOKEN_LEN0 = [[6, 8, 9, 10, 11, 13, 13, 13, 14, 14, 15, 15, 16, 16, 16, 16], [2, 6, 8, 9, 10, 11, 13, 13, 14, 14, 15, 15, 15, 16, 16, 16], [0, 3, 7, 8, 9, 10, 11, 13, 13, 14, 14, 15, 15, 16, 16, 16], [0, 0, 5, 6, 7, 8, 9, 10, 11, 13, 14, 14, 15, 15, 16, 16]]
TOKEN_BITS1 = [[11, 7, 7, 7, 4, 7, 15, 11, 15, 11, 8, 15, 11, 7, 9, 7], [2, 7, 10, 6, 6, 6, 6, 14, 10, 14, 10, 14, 10, 11, 8, 6], [0, 3, 9, 5, 5, 5, 5, 13, 9, 13, 9, 13, 9, 6, 10, 5], [0, 0, 5, 4, 6, 8, 4, 4, 4, 12, 8, 12, 12, 8, 1, 4]]
TOKEN_LEN1 = [[6, 6, 7, 8, 8, 9, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14], [2, 5, 6, 6, 7, 8, 9, 11, 11, 12, 12, 13, 13, 14, 14, 14], [0, 3, 6, 6, 7, 8, 9, 11, 11, 12, 12, 13, 13, 13, 14, 14], [0, 0, 4, 4, 5, 6, 6, 7, 9, 11, 11, 12, 13, 13, 13, 14]]
TOKEN_BITS2 = [[15, 11, 8, 15, 11, 9, 8, 15, 11, 15, 11, 8, 13, 9, 5, 1], [14, 15, 12, 10, 8, 14, 10, 14, 14, 10, 14, 10, 7, 12, 8, 4], [0, 13, 14, 11, 9, 13, 9, 13, 10, 13, 9, 13, 9, 11, 7, 3], [0, 0, 12, 11, 10, 9, 8, 13, 12, 12, 12, 8, 12, 10, 6, 2]]
TOKEN_LEN2 = [[6, 6, 6, 7, 7, 7, 7, 8, 8, 9, 9, 9, 10, 10, 10, 10], [4, 5, 5, 5, 5, 6, 6, 7, 8, 8, 9, 9, 9, 10, 10, 10], [0, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10], [0, 0, 4, 4, 4, 4, 4, 5, 6, 7, 8, 8, 9, 10, 10, 10]]
CHROMA_TOKEN_BITS = [[1, 0, 0, 0], [7, 1, 0, 0], [4, 6, 1, 0], [3, 3, 2, 5], [2, 3, 2, 0]]
CHROMA_TOKEN_LEN = [[2, 0, 0, 0], [6, 1, 0, 0], [6, 6, 3, 0], [6, 7, 7, 6], [6, 8, 8, 7]]
TOTAL_ZERO_BITS = [[1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1], [7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0], [5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0], [3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0], [5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0], [1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0], [1, 1, 5, 4, 3, 3, 2, 1, 1, 0], [1, 1, 1, 3, 3, 2, 2, 1, 0], [1, 0, 1, 3, 2, 1, 1, 1], [1, 0, 1, 3, 2, 1, 1], [0, 1, 1, 2, 1, 3], [0, 1, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1], [0, 1]]
TOTAL_ZERO_LEN = [[1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9], [3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6], [4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6], [5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5], [4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5], [6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6], [6, 5, 3, 3, 3, 2, 3, 4, 3, 6], [6, 4, 5, 3, 2, 2, 3, 3, 6], [6, 6, 4, 2, 2, 3, 2, 5], [5, 5, 3, 2, 2, 2, 4], [4, 4, 3, 3, 1, 3], [4, 4, 2, 1, 3], [3, 3, 1, 2], [2, 2, 1], [1, 1]]
CHROMA_ZERO_BITS = [[1, 1, 1, 0], [1, 1, 0], [1, 0]]
CHROMA_ZERO_LEN = [[1, 2, 3, 3], [1, 2, 2], [1, 1]]
RUN_BITS = [[1, 0], [1, 1, 0], [3, 2, 1, 0], [3, 2, 1, 1, 0], [3, 2, 3, 2, 1, 0], [3, 0, 1, 3, 2, 5, 4], [7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]]
RUN_LEN = [[1, 1], [1, 2, 2], [2, 2, 2, 2], [2, 2, 2, 3, 3], [2, 2, 3, 3, 3, 3], [2, 3, 3, 3, 3, 3, 3], [3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11]]


def cavlc_zero_token(out, n_c):
    if n_c == -1:
        out.put_bits(1, 2)
    elif n_c < 2:
        out.put_bits(1, 1)
    elif n_c < 4:
        out.put_bits(3, 2)
    elif n_c < 8:
        out.put_bits(15, 4)
    else:
        out.put_bits(3, 6)


def cavlc_token(out, total_coeff, trailing_ones, n_c):
    if total_coeff == 0:
        cavlc_zero_token(out, n_c)
        return
    if n_c == -1:
        out.put_bits(CHROMA_TOKEN_BITS[total_coeff][trailing_ones],
                     CHROMA_TOKEN_LEN[total_coeff][trailing_ones])
        return
    if n_c < 0:
        raise ValueError("CAVLC nC=-2 is not admitted in the 4:2:0 path")
    if n_c >= 8:
        out.put_bits((total_coeff - 1) * 4 + trailing_ones, 6)
        return
    table = 0
    if n_c >= 4:
        table = 2
    elif n_c >= 2:
        table = 1
    if table == 0:
        out.put_bits(TOKEN_BITS0[trailing_ones][total_coeff - 1],
                     TOKEN_LEN0[trailing_ones][total_coeff - 1])
    elif table == 1:
        out.put_bits(TOKEN_BITS1[trailing_ones][total_coeff - 1],
                     TOKEN_LEN1[trailing_ones][total_coeff - 1])
    else:
        out.put_bits(TOKEN_BITS2[trailing_ones][total_coeff - 1],
                     TOKEN_LEN2[trailing_ones][total_coeff - 1])


def cavlc_total_zeros(out, total_coeff, total_zeros, max_coeff):
    if total_coeff == max_coeff:
        return
    if total_zeros < 0 or total_zeros > max_coeff - total_coeff:
        raise ValueError("CAVLC total_zeros exceeds block bounds")
    if max_coeff == 4:
        row = total_coeff - 1
        out.put_bits(CHROMA_ZERO_BITS[row][total_zeros],
                     CHROMA_ZERO_LEN[row][total_zeros])
        return
    row = total_coeff - 1
    out.put_bits(TOTAL_ZERO_BITS[row][total_zeros],
                 TOTAL_ZERO_LEN[row][total_zeros])


def cavlc_run_before(out, zeros_left, run):
    if zeros_left <= 0:
        return
    row = 6 if zeros_left >= 7 else zeros_left - 1
    out.put_bits(RUN_BITS[row][run], RUN_LEN[row][run])


def cavlc_level(out, level, first, trailing_ones, suffix_length_box):
    suffix_length = suffix_length_box[0]
    magnitude = -level if level < 0 else level
    code_base = magnitude * 2 - 1 if level < 0 else magnitude * 2 - 2
    level_code = code_base - 2 if (first and trailing_ones < 3) else code_base
    one = 1
    prefix = 0
    selected = False
    suffix = 0
    while not selected:
        suffix_size = suffix_length
        if prefix == 14 and suffix_length == 0:
            suffix_size = 4
        if prefix >= 15:
            suffix_size = prefix - 3
        base = min(prefix, 15) << suffix_length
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
        out.put_bit(0)
    out.put_bit(1)
    out.put_bits(suffix, suffix_size)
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
    suffix_length_box[0] = suffix_length


def cavlc_write(out, coeffs, n_c, max_coeff):
    levels = []
    runs = []
    run = 0
    for i in range(max_coeff):
        value = coeffs[i]
        if value == 0:
            run += 1
        else:
            levels.append(value)
            runs.append(run)
            run = 0
    total_coeff = len(levels)
    if total_coeff == 0:
        cavlc_zero_token(out, n_c)
        return 0
    trailing_ones = 0
    ti = total_coeff - 1
    while ti >= 0 and trailing_ones < 3:
        magnitude = -levels[ti] if levels[ti] < 0 else levels[ti]
        if magnitude != 1:
            ti = -1
        else:
            trailing_ones += 1
            ti -= 1
    cavlc_token(out, total_coeff, trailing_ones, n_c)
    sign_i = total_coeff - 1
    while sign_i >= total_coeff - trailing_ones:
        out.put_bit(1 if levels[sign_i] < 0 else 0)
        sign_i -= 1
    suffix_length_box = [1 if (total_coeff > 10 and trailing_ones < 3) else 0]
    level_i = total_coeff - trailing_ones - 1
    first = True
    while level_i >= 0:
        cavlc_level(out, levels[level_i], first, trailing_ones, suffix_length_box)
        first = False
        level_i -= 1
    total_zeros = sum(runs)
    cavlc_total_zeros(out, total_coeff, total_zeros, max_coeff)
    zeros_left = total_zeros
    run_i = total_coeff - 1
    while run_i > 0 and zeros_left > 0:
        before = runs[run_i]
        cavlc_run_before(out, zeros_left, before)
        zeros_left -= before
        run_i -= 1
    return total_coeff


# --- inter.fab ---------------------------------------------------------------

SEARCH = [0, -2, 2, -4, 4]


def clamp_index(x, n):
    return min(max(x, 0), n - 1)


def luma_window(reference, width, height, mb_x, mb_y):
    window = bytearray()
    for y in range(24):
        for x in range(24):
            rx = clamp_index(mb_x * 16 + x - 4, width)
            ry = clamp_index(mb_y * 16 + y - 4, height)
            window.append(reference[ry * width + rx])
    return window


def motion_window(reference, width, height, mb_x, mb_y):
    window = bytearray(luma_window(reference, width, height, mb_x, mb_y))
    cwidth = width // 2
    cheight = height // 2
    ubase = width * height
    vbase = ubase + cwidth * cheight
    for plane in range(2):
        base = ubase if plane == 0 else vbase
        for y in range(12):
            for x in range(12):
                rx = clamp_index(mb_x * 8 + x - 2, cwidth)
                ry = clamp_index(mb_y * 8 + y - 2, cheight)
                window.append(reference[base + ry * cwidth + rx])
    return window


def sad(source, reference, dx, dy):
    total = 0
    for y in range(16):
        for x in range(16):
            a = source[y * 16 + x]
            b = reference[(y + dy + 4) * 24 + x + dx + 4]
            d = a - b
            total += -d if d < 0 else d
    return total


def build_prediction(reference, dx, dy):
    prediction = bytearray()
    for y in range(16):
        for x in range(16):
            prediction.append(reference[(y + dy + 4) * 24 + x + dx + 4])
    for plane in range(2):
        base = 576 + plane * 144
        for y in range(8):
            for x in range(8):
                prediction.append(reference[base + (y + dy // 2 + 2) * 12 + x + dx // 2 + 2])
    return prediction


def choose_motion(source, reference):
    best = 2147483647
    best_dx = 0
    best_dy = 0
    for dy in SEARCH:
        for dx in SEARCH:
            score = sad(source, reference, dx, dy)
            if score < best:
                best = score
                best_dx = dx
                best_dy = dy
    return best_dx, best_dy


def n_c(counts, bx, by):
    left = bx > 0
    top = by > 0
    if left and top:
        return (counts[by // 4 * 4 + bx // 4 - 1] + counts[(by // 4 - 1) * 4 + bx // 4] + 1) // 2
    if left:
        return counts[by // 4 * 4 + bx // 4 - 1]
    if top:
        return counts[(by // 4 - 1) * 4 + bx // 4]
    return 0


def put_block_byte(out, index, value):
    out[index] = clamp_byte(value)


def encode_luma(out, source, prediction, reconstruction, bx, by, qp, counts):
    residual = []
    for y in range(4):
        for x in range(4):
            src = source[(by * 4 + y) * 16 + bx * 4 + x]
            pred = prediction[(by * 4 + y) * 16 + bx * 4 + x]
            residual.append(src - pred)
    transformed = forward4(residual)
    quantized = quantize4(transformed, qp)
    scan = zigzag4(quantized)
    local_x = bx * 4
    local_y = by * 4
    result = cavlc_write(out, scan, n_c(counts, local_x, local_y), 16)
    counts[by * 4 + bx] = result
    dequantized = dequantize4(quantized, qp)
    restored = inverse4(dequantized)
    for y in range(4):
        for x in range(4):
            pred = prediction[(by * 4 + y) * 16 + bx * 4 + x]
            put_block_byte(reconstruction, (by * 4 + y) * 16 + bx * 4 + x,
                           pred + restored[y * 4 + x])


def chroma_plane_scans(source, prediction, plane, qp):
    """Per-block AC scans and the DC sums of one chroma plane."""
    base = 256 if plane == 0 else 320
    q = chroma_qp(qp)
    sums = []
    scans = []
    for by in range(2):
        for bx in range(2):
            residual = []
            total = 0
            for y in range(4):
                for x in range(4):
                    index = base + (by * 4 + y) * 8 + bx * 4 + x
                    value = source[index] - prediction[index]
                    residual.append(value)
                    total += value
            sums.append(total)
            scan = zigzag4(quantize4(forward4(residual), q))
            scans.append(scan[1:])
    levels = chroma_dc_quant(sums, qp)
    return levels, scans


def chroma_reconstruct_block(prediction, reconstruction, base, block, q, dc, ac):
    bx = block % 2
    by = block // 2
    natural = [0] * 16
    for i in range(15):
        natural[ZIGZAG4[i + 1]] = ac[i]
    dequantized = dequantize4(natural, q)
    dequantized[0] = dc
    pixels = inverse4(dequantized)
    for y in range(4):
        for x in range(4):
            index = base + (by * 4 + y) * 8 + bx * 4 + x
            reconstruction[index] = clamp_byte(prediction[index] + pixels[y * 4 + x])


def inter_encode_mb(frame_num, mb_index, qp, source, reference):
    dx, dy = choose_motion(source, reference)
    prediction = build_prediction(reference, dx, dy)
    out = Bits()
    out.put_ue(mb_index)
    out.put_ue(5)
    out.put_ue(0)
    out.put_bits(frame_num % 16, 4)
    out.put_bit(0)
    out.put_bit(0)
    out.put_bit(0)
    out.put_se(0)
    out.put_ue(1)
    out.put_ue(0)
    out.put_ue(0)
    out.put_se(dx * 4)
    out.put_se(dy * 4)
    out.put_ue(12)  # CBP 47: all luma groups plus chroma DC and AC (Table 9-2)
    out.put_se(0)
    reconstruction = bytearray(384)
    for i in range(384):
        reconstruction[i] = 128
    counts = [0] * 16
    bx_order = [0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3]
    by_order = [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3]
    for block in range(16):
        encode_luma(out, source, prediction, reconstruction,
                    bx_order[block], by_order[block], qp, counts)
    # Chroma residual order: both planes' DC, then each plane's four AC
    # blocks. One macroblock is one slice, so the 2x2 chroma AC array's own
    # neighbours carry the nC context: block 0 none, block 1 block 0 (left),
    # block 2 block 0 (top), block 3 the average of blocks 1 and 2.
    q = chroma_qp(qp)
    planes = [chroma_plane_scans(source, prediction, plane, qp) for plane in range(2)]
    dc_by_plane = []
    for plane in range(2):
        levels = planes[plane][0]
        cavlc_write(out, levels, -1, 4)
        dc_by_plane.append(chroma_dc_inverse(levels, qp))
    for plane in range(2):
        base = 256 if plane == 0 else 320
        dc = dc_by_plane[plane]
        scans = planes[plane][1]
        t0 = cavlc_write(out, scans[0], 0, 15)
        chroma_reconstruct_block(prediction, reconstruction, base, 0, q, dc[0], scans[0])
        t1 = cavlc_write(out, scans[1], t0, 15)
        chroma_reconstruct_block(prediction, reconstruction, base, 1, q, dc[1], scans[1])
        t2 = cavlc_write(out, scans[2], t0, 15)
        chroma_reconstruct_block(prediction, reconstruction, base, 2, q, dc[2], scans[2])
        cavlc_write(out, scans[3], (t1 + t2 + 1) // 2, 15)
        chroma_reconstruct_block(prediction, reconstruction, base, 3, q, dc[3], scans[3])
    out.trailing()
    return annex_b(65, out), reconstruction, dx, dy


# --- intra.fab ---------------------------------------------------------------


def intra_sps(width, height):
    mb_w = width // 16
    mb_h = height // 16
    out = Bits()
    out.put_bits(66, 8)
    out.put_bits(64, 8)
    out.put_bits(40, 8)
    out.put_ue(0)
    out.put_ue(0)
    out.put_ue(2)
    out.put_ue(1)
    out.put_bit(0)
    out.put_ue(mb_w - 1)
    out.put_ue(mb_h - 1)
    out.put_bit(1)
    out.put_bit(1)
    out.put_bit(0)
    out.put_bit(1)
    out.put_bit(0)
    out.put_bit(0)
    out.put_bit(1)
    out.put_bits(5, 3)
    out.put_bit(0)
    out.put_bit(0)
    out.put_bit(0)
    out.put_bit(1)
    out.put_bits(1, 32)
    out.put_bits(60, 32)
    out.put_bit(1)
    out.put_bit(0)
    out.put_bit(0)
    out.put_bit(0)
    out.put_bit(0)
    out.trailing()
    return annex_b(103, out)


def intra_pps(qp):
    out = Bits()
    out.put_ue(0)
    out.put_ue(0)
    out.put_bit(0)
    out.put_bit(0)
    out.put_ue(0)
    out.put_ue(0)
    out.put_ue(0)
    out.put_bit(0)
    out.put_bits(0, 2)
    out.put_se(qp - 26)
    out.put_se(0)
    out.put_se(0)
    out.put_bit(1)
    out.put_bit(0)
    out.put_bit(0)
    out.trailing()
    return annex_b(104, out)


def dc_predict(recon, width, x, y, local_x, local_y):
    have_left = local_x > 0
    have_top = local_y > 0
    if have_left and have_top:
        left = 0
        top = 0
        for k in range(4):
            left += recon[(y + k) * width + x - 1]
            top += recon[(y - 1) * width + x + k]
        return (left + top + 4) >> 3
    if have_left:
        left = 0
        for k in range(4):
            left += recon[(y + k) * width + x - 1]
        return (left + 2) >> 2
    if have_top:
        top = 0
        for k in range(4):
            top += recon[(y - 1) * width + x + k]
        return (top + 2) >> 2
    return 128


def block_n_c(counts, bx, by):
    left = bx > 0
    top = by > 0
    if left and top:
        return (counts[by // 4 * 4 + bx // 4 - 1] + counts[(by // 4 - 1) * 4 + bx // 4] + 1) // 2
    if left:
        return counts[by // 4 * 4 + bx // 4 - 1]
    if top:
        return counts[(by // 4 - 1) * 4 + bx // 4]
    return 0


def encode_luma_block(out, src, recon, width, bx, by, qp, counts):
    pred = dc_predict(recon, width, bx, by, bx % 16, by % 16)
    residual = []
    for y in range(4):
        for x in range(4):
            residual.append(src[(by + y) * width + bx + x] - pred)
    transformed = forward4(residual)
    quantized = quantize4(transformed, qp)
    scan = zigzag4(quantized)
    local_x = bx % 16
    local_y = by % 16
    result = cavlc_write(out, scan, block_n_c(counts, local_x, local_y), 16)
    counts[local_y // 4 * 4 + local_x // 4] = result
    dequantized = dequantize4(quantized, qp)
    restored = inverse4(dequantized)
    for y in range(4):
        for x in range(4):
            recon[(by + y) * width + bx + x] = clamp_byte(pred + restored[y * 4 + x])


def write_i4_mb(out, src, recon, width, height, mb_x, mb_y, qp):
    y_size = width * height
    c_width = width // 2
    c_size = c_width * (height // 2)
    u_base = y_size
    v_base = y_size + c_size
    out.put_ue(0)
    for _ in range(16):
        out.put_bit(1)
    out.put_ue(0)
    out.put_ue(0)  # CBP 47: all luma groups plus chroma DC and AC (Table 9-2)
    out.put_se(0)
    counts = [0] * 16
    bx_order = [0, 4, 0, 4, 8, 12, 8, 12, 0, 4, 0, 4, 8, 12, 8, 12]
    by_order = [0, 0, 4, 4, 0, 0, 4, 4, 8, 8, 12, 12, 8, 8, 12, 12]
    for block in range(16):
        encode_luma_block(out, src, recon, width,
                          mb_x * 16 + bx_order[block], mb_y * 16 + by_order[block],
                          qp, counts)
    # Chroma residual order: both planes' DC, then each plane's four AC
    # blocks (the same 2x2-array nC context as the inter path).
    q = chroma_qp(qp)
    dc_by_plane = []
    scans_by_plane = []
    for plane in range(2):
        base = u_base if plane == 0 else v_base
        sums = []
        scans = []
        for by in range(2):
            for bx in range(2):
                residual = []
                total = 0
                for dy in range(4):
                    for dx in range(4):
                        p = base + (mb_y * 8 + by * 4 + dy) * c_width + mb_x * 8 + bx * 4 + dx
                        value = src[p] - 128
                        residual.append(value)
                        total += value
                sums.append(total)
                scan = zigzag4(quantize4(forward4(residual), q))
                scans.append(scan[1:])
        levels = chroma_dc_quant(sums, qp)
        cavlc_write(out, levels, -1, 4)
        dc_by_plane.append(chroma_dc_inverse(levels, qp))
        scans_by_plane.append(scans)
    for plane in range(2):
        base = u_base if plane == 0 else v_base
        dc = dc_by_plane[plane]
        scans = scans_by_plane[plane]
        for block in range(4):
            bx = block % 2
            by = block // 2
            natural = [0] * 16
            for i in range(15):
                natural[ZIGZAG4[i + 1]] = scans[block][i]
            dequantized = dequantize4(natural, q)
            dequantized[0] = dc[block]
            pixels = inverse4(dequantized)
            for y in range(4):
                for x in range(4):
                    p = base + (mb_y * 8 + by * 4 + y) * c_width + mb_x * 8 + bx * 4 + x
                    recon[p] = clamp_byte(128 + pixels[y * 4 + x])
        t0 = cavlc_write(out, scans[0], 0, 15)
        t1 = cavlc_write(out, scans[1], t0, 15)
        t2 = cavlc_write(out, scans[2], t0, 15)
        cavlc_write(out, scans[3], (t1 + t2 + 1) // 2, 15)


def intra_slice(width, height, frame_num, mb_index, mb_x, mb_y, qp, src, recon):
    out = Bits()
    out.put_ue(mb_index)
    out.put_ue(7)
    out.put_ue(0)
    out.put_bits(0, 4)
    out.put_ue(0)
    out.put_bit(0)
    out.put_bit(0)
    out.put_se(0)
    out.put_ue(1)
    write_i4_mb(out, src, recon, width, height, mb_x, mb_y, qp)
    out.trailing()
    return annex_b(101, out)


# --- serial.fab --------------------------------------------------------------

def extract_mb_source(frame, width, height, mx, my):
    source = bytearray()
    for plane in range(3):
        stride = width if plane == 0 else width // 2
        side = 16 if plane == 0 else 8
        base = 0 if plane == 0 else width * height + (plane - 1) * (width * height // 4)
        for y in range(side):
            for x in range(side):
                source.append(frame[base + (my * side + y) * stride + mx * side + x])
    return source


def scatter_mb_recon(frame, block, width, height, mx, my):
    for plane in range(3):
        stride = width if plane == 0 else width // 2
        side = 16 if plane == 0 else 8
        base = 0 if plane == 0 else width * height + (plane - 1) * (width * height // 4)
        from_base = 0 if plane == 0 else 256 + (plane - 1) * 64
        for y in range(side):
            for x in range(side):
                frame[base + (my * side + y) * stride + mx * side + x] = \
                    block[from_base + y * side + x]


def encode(clip, width, height, count, qp):
    """Encode and return (stream, reconstruction, moving_blocks)."""
    frame_size = width * height * 3 // 2
    if len(clip) != frame_size * count:
        raise ValueError("input length does not match dimensions and frame count")
    stream = bytearray()
    stream.extend(intra_sps(width, height))
    stream.extend(intra_pps(qp))
    reconstruction = bytearray()
    previous = bytearray()
    moving = 0
    for frame in range(count):
        lo = frame * frame_size
        current = clip[lo:lo + frame_size]
        recon_frame = bytearray(b"\x80" * frame_size)
        blocks = (width // 16) * (height // 16)
        for mb in range(blocks):
            mx = mb % (width // 16)
            my = mb // (width // 16)
            source = extract_mb_source(current, width, height, mx, my)
            recon_mb = bytearray(b"\x80" * 384)
            dx = dy = 0
            if frame % 30 == 0:
                chunk = intra_slice(16, 16, 0, mb, 0, 0, qp, source, recon_mb)
                stream.extend(chunk)
            else:
                window = motion_window(previous, width, height, mx, my)
                chunk, recon_mb, dx, dy = inter_encode_mb(frame % 30, mb, qp, source, window)
                stream.extend(chunk)
            if dx != 0 or dy != 0:
                moving += 1
            scatter_mb_recon(recon_frame, recon_mb, width, height, mx, my)
        reconstruction.extend(recon_frame)
        previous = bytearray(recon_frame)
    return bytes(stream), bytes(reconstruction), moving


if __name__ == "__main__":
    import hashlib
    import sys

    width, height, frames, qp = 16, 16, 2, 28
    if len(sys.argv) > 4:
        width, height, frames, qp = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    clip = make_clip(width, height, frames)
    stream, recon, moving = encode(clip, width, height, frames, qp)
    print("stream bytes", len(stream), "sha256", hashlib.sha256(stream).hexdigest())
    print("recon bytes", len(recon), "sha256", hashlib.sha256(recon).hexdigest())
    print("moving blocks", moving)
