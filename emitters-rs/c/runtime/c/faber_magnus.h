#ifndef FABER_MAGNUS_H
#define FABER_MAGNUS_H

/* Arena-owned sign/magnitude arbitrary precision integers. Include faber.h
 * first. Differential check: build a private handroll target, pipe
 * `cargo run -p handroll --bin magnus_cases` to a strict C build of
 * `runtime/c/tests/faber_magnus_test.c`; generated rows are not checked in.
 * The Rust generator is the oracle for operation, operands, ceiling and result. */
#include <ctype.h>
#include <inttypes.h>
#include <stddef.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct faber_magnus {
  bool negative;
  size_t length;
  uint32_t *limbs; /* little-endian base 2^32; zero has length zero */
} faber_magnus;

typedef enum {
  FABER_MAGNUS_BIN = 2,
  FABER_MAGNUS_OCT = 8,
  FABER_MAGNUS_DEC = 10,
  FABER_MAGNUS_HEX = 16
} faber_magnus_radix;

static inline faber_magnus faber_magnus_make(faber_arena *a, bool neg,
                                             size_t n) {
  faber_magnus x;
  size_t bytes;
  if (n > SIZE_MAX / sizeof(uint32_t))
    faber_trap("out of memory");
  bytes = n * sizeof(uint32_t);
  x.limbs = n == 0 ? NULL : faber_alloc(a, bytes);
  x.length = n;
  x.negative = neg;
  return x;
}
static inline faber_magnus faber_magnus_norm(faber_magnus x) {
  while (x.length && x.limbs[x.length - 1] == 0)
    --x.length;
  if (!x.length)
    x.negative = false;
  return x;
}
static inline faber_magnus faber_magnus_from_u128(faber_arena *a,
                                                  faber_u128 v) {
  faber_magnus x = faber_magnus_make(a, false, 4);
  size_t i;
  for (i = 0; i < 4; i++) {
    x.limbs[i] = (uint32_t)v;
    v >>= 32;
  }
  return faber_magnus_norm(x);
}
static inline faber_magnus faber_magnus_from_i128(faber_arena *a,
                                                  faber_i128 v) {
  faber_u128 u = (faber_u128)v;
  bool neg = v < 0;
  if (neg)
    u = (faber_u128)0 - u;
  faber_magnus x = faber_magnus_from_u128(a, u);
  x.negative = neg && x.length != 0;
  return x;
}
static inline faber_magnus faber_magnus_from_u64(faber_arena *a, uint64_t v) {
  return faber_magnus_from_u128(a, (faber_u128)v);
}
static inline faber_magnus faber_magnus_from_i64(faber_arena *a, int64_t v) {
  return faber_magnus_from_i128(a, (faber_i128)v);
}
static inline faber_magnus faber_magnus_neg(faber_magnus x) {
  if (x.length)
    x.negative = !x.negative;
  return x;
}
static inline bool faber_magnus_to_i128(faber_magnus x, faber_i128 *out) {
  faber_u128 magnitude = 0;
  size_t i;
  if (x.length > 4)
    return false;
  for (i = x.length; i; i--)
    magnitude = (magnitude << 32) | x.limbs[i - 1];
  if (x.negative) {
    faber_u128 limit = (faber_u128)1 << 127;
    if (magnitude > limit)
      return false;
    *out = magnitude == limit ? -((faber_i128)(limit - 1)) - 1
                              : -(faber_i128)magnitude;
    return true;
  }
  if (magnitude > (((faber_u128)1 << 127) - 1))
    return false;
  *out = (faber_i128)magnitude;
  return true;
}
static inline faber_i128 faber_magnus_i128_or_trap(faber_magnus x) {
  faber_i128 value;
  if (!faber_magnus_to_i128(x, &value))
    faber_trap("inf value does not fit in the exact conversion carrier");
  return value;
}
static inline int faber_magnus_try_int(faber_magnus x, faber_i128 low,
                                      faber_i128 high, faber_i128 *out) {
  faber_i128 value;
  if (!faber_magnus_to_i128(x, &value) || value < low || value > high)
    return 1;
  *out = value;
  return 0;
}
static inline faber_i128 faber_magnus_mod(faber_magnus x, unsigned width) {
  uint64_t low = 0;
  uint64_t mask;
  if (width == 0 || width > 64)
    faber_trap("invalid Magnus modulus width");
  if (x.length > 0)
    low = x.limbs[0];
  if (x.length > 1)
    low |= (uint64_t)x.limbs[1] << 32;
  if (x.negative)
    low = (uint64_t)0 - low;
  mask = width == 64 ? UINT64_MAX : (UINT64_C(1) << width) - 1;
  return (faber_i128)(low & mask);
}
static inline faber_i128 faber_magnus_clamp(faber_magnus x, faber_i128 low,
                                             faber_i128 high) {
  faber_i128 value;
  if (!faber_magnus_to_i128(x, &value))
    return x.negative ? low : high;
  return value < low ? low : value > high ? high : value;
}
static inline int faber_magnus_cmp_abs(faber_magnus a, faber_magnus b) {
  size_t i;
  if (a.length != b.length)
    return a.length < b.length ? -1 : 1;
  for (i = a.length; i; i--)
    if (a.limbs[i - 1] != b.limbs[i - 1])
      return a.limbs[i - 1] < b.limbs[i - 1] ? -1 : 1;
  return 0;
}
static inline int faber_magnus_cmp(faber_magnus a, faber_magnus b) {
  int c;
  if (a.negative != b.negative)
    return a.negative ? -1 : 1;
  c = faber_magnus_cmp_abs(a, b);
  return a.negative ? -c : c;
}
static inline faber_magnus faber_magnus_add_abs(faber_arena *ar, faber_magnus a,
                                                faber_magnus b, bool neg) {
  size_t n = a.length > b.length ? a.length : b.length, i;
  uint64_t carry = 0;
  faber_magnus r = faber_magnus_make(ar, neg, n + 1);
  for (i = 0; i < n; i++) {
    uint64_t z = carry + (i < a.length ? a.limbs[i] : 0) +
                 (i < b.length ? b.limbs[i] : 0);
    r.limbs[i] = (uint32_t)z;
    carry = z >> 32;
  }
  r.limbs[n] = (uint32_t)carry;
  return faber_magnus_norm(r);
}
static inline faber_magnus faber_magnus_sub_abs(faber_arena *ar, faber_magnus a,
                                                faber_magnus b, bool neg) {
  size_t i;
  uint64_t borrow = 0;
  faber_magnus r = faber_magnus_make(ar, false, a.length);
  for (i = 0; i < a.length; i++) {
    uint64_t av = a.limbs[i], bv = (i < b.length ? b.limbs[i] : 0) + borrow;
    r.limbs[i] = (uint32_t)(av - bv);
    borrow = av < bv;
  }
  r.negative = neg;
  return faber_magnus_norm(r);
}
static inline faber_magnus faber_magnus_add(faber_arena *ar, faber_magnus a,
                                            faber_magnus b) {
  int c;
  if (a.negative == b.negative)
    return faber_magnus_add_abs(ar, a, b, a.negative);
  c = faber_magnus_cmp_abs(a, b);
  if (!c)
    return faber_magnus_from_u64(ar, 0);
  return c > 0 ? faber_magnus_sub_abs(ar, a, b, a.negative)
               : faber_magnus_sub_abs(ar, b, a, b.negative);
}
static inline faber_magnus faber_magnus_sub(faber_arena *ar, faber_magnus a,
                                            faber_magnus b) {
  if (b.length)
    b.negative = !b.negative;
  return faber_magnus_add(ar, a, b);
}
static inline faber_magnus faber_magnus_mul(faber_arena *ar, faber_magnus a,
                                            faber_magnus b) {
  size_t i, j;
  faber_magnus r =
      faber_magnus_make(ar, a.negative != b.negative, a.length + b.length);
  if (r.length)
    memset(r.limbs, 0, r.length * sizeof(uint32_t));
  for (i = 0; i < a.length; i++) {
    uint64_t carry = 0;
    for (j = 0; j < b.length; j++) {
      uint64_t z = (uint64_t)a.limbs[i] * b.limbs[j] + r.limbs[i + j] + carry;
      r.limbs[i + j] = (uint32_t)z;
      carry = z >> 32;
    }
    j = i + b.length;
    while (carry && j < r.length) {
      uint64_t z = (uint64_t)r.limbs[j] + carry;
      r.limbs[j++] = (uint32_t)z;
      carry = z >> 32;
    }
  }
  return faber_magnus_norm(r);
}
/* Binary long division over magnitudes, followed by floor-sign correction. */
static inline void faber_magnus_divrem(faber_arena *ar, faber_magnus a,
                                      faber_magnus b, faber_magnus *quotient,
                                      faber_magnus *remainder) {
  size_t i, j;
  bool opposite = a.negative != b.negative;
  if (!b.length)
    faber_trap("integer division failed");
  faber_magnus q = faber_magnus_make(ar, false, a.length);
  faber_magnus r = faber_magnus_make(ar, false, b.length + 1);
  if (q.length) memset(q.limbs, 0, q.length * sizeof(uint32_t));
  memset(r.limbs, 0, r.length * sizeof(uint32_t));
  b.negative = false;
  for (i = a.length; i; --i) {
    unsigned bit = 32;
    while (bit--) {
      uint32_t carry = (a.limbs[i - 1] >> bit) & 1u;
      for (j = 0; j < r.length; ++j) {
        uint32_t next = r.limbs[j] >> 31;
        r.limbs[j] = (r.limbs[j] << 1) | carry;
        carry = next;
      }
      faber_magnus view = faber_magnus_norm(r);
      if (faber_magnus_cmp_abs(view, b) >= 0) {
        uint64_t borrow = 0;
        for (j = 0; j < r.length; ++j) {
          uint64_t av = r.limbs[j];
          uint64_t bv = (j < b.length ? b.limbs[j] : 0) + borrow;
          r.limbs[j] = (uint32_t)(av - bv);
          borrow = av < bv;
        }
        q.limbs[i - 1] |= (uint32_t)1 << bit;
      }
    }
  }
  q = faber_magnus_norm(q);
  r = faber_magnus_norm(r);
  if (opposite && r.length) {
    q = faber_magnus_add_abs(ar, q, faber_magnus_from_u64(ar, 1), true);
    r = faber_magnus_sub_abs(ar, b, r, false);
  } else {
    q.negative = opposite && q.length;
  }
  r.negative = r.length && (opposite ? !a.negative : a.negative);
  *quotient = q;
  *remainder = r;
}
static inline faber_magnus faber_magnus_div(faber_arena *ar, faber_magnus a,
                                            faber_magnus b) {
  faber_magnus q, r;
  faber_magnus_divrem(ar, a, b, &q, &r);
  return q;
}
static inline faber_magnus faber_magnus_rem(faber_arena *ar, faber_magnus a,
                                            faber_magnus b) {
  faber_magnus q, r;
  faber_magnus_divrem(ar, a, b, &q, &r);
  return r;
}
static inline faber_magnus faber_magnus_abs(faber_magnus x) {
  x.negative = false;
  return x;
}
static inline bool faber_magnus_approx(faber_arena *ar, faber_magnus a,
                                       faber_magnus b) {
  faber_magnus aa = faber_magnus_abs(a);
  faber_magnus ab = faber_magnus_abs(b);
  faber_magnus difference = faber_magnus_abs(faber_magnus_sub(ar, a, b));
  faber_magnus scale = faber_magnus_from_u64(ar, UINT64_C(1000000000));
  faber_magnus scaled = faber_magnus_mul(ar, difference, scale);
  faber_magnus larger = faber_magnus_cmp(aa, ab) >= 0 ? aa : ab;
  return faber_magnus_cmp(scaled, larger) <= 0;
}
static inline faber_magnus faber_magnus_parse(faber_arena *a, const char *s,
                                              unsigned base, bool *ok);
static inline faber_magnus faber_magnus_from_double(faber_arena *a, double value,
                                                     unsigned mode, bool *ok) {
  char digits[1200];
  double rounded;
  int length;
  if (!isfinite(value)) {
    *ok = false;
    return faber_magnus_from_u64(a, 0);
  }
  switch (mode) {
  case 0:
    rounded = floor(value);
    break;
  case 1:
    rounded = ceil(value);
    break;
  case 2:
    rounded = trunc(value);
    break;
  default: {
    double below = floor(value);
    double gap = value - below;
    if (gap < 0.5)
      rounded = below;
    else if (gap > 0.5)
      rounded = below + 1.0;
    else
      rounded = fmod(below, 2.0) == 0.0 ? below : below + 1.0;
    break;
  }
  }
  length = snprintf(digits, sizeof(digits), "%.0f", rounded);
  if (length < 0 || (size_t)length >= sizeof(digits)) {
    *ok = false;
    return faber_magnus_from_u64(a, 0);
  }
  return faber_magnus_parse(a, digits, 10, ok);
}
static inline uint64_t faber_magnus_bits(faber_magnus x) {
  uint32_t top;
  uint64_t n;
  if (!x.length)
    return 0;
  top = x.limbs[x.length - 1];
  n = (uint64_t)(x.length - 1) * 32;
  while (top) {
    n++;
    top >>= 1;
  }
  return n;
}
static inline bool faber_magnus_exceeds(faber_magnus x, uint64_t bits) {
  return faber_magnus_bits(x) > bits;
}
static inline bool faber_magnus_add_within(faber_arena *a, faber_magnus x,
                                           faber_magnus y, uint64_t cap,
                                           faber_magnus *out) {
  *out = faber_magnus_add(a, x, y);
  return !faber_magnus_exceeds(*out, cap);
}
static inline bool faber_magnus_sub_within(faber_arena *a, faber_magnus x,
                                           faber_magnus y, uint64_t cap,
                                           faber_magnus *out) {
  *out = faber_magnus_sub(a, x, y);
  return !faber_magnus_exceeds(*out, cap);
}
static inline bool faber_magnus_mul_within(faber_arena *a, faber_magnus x,
                                           faber_magnus y, uint64_t cap,
                                           faber_magnus *out) {
  if (x.length && y.length &&
      faber_magnus_bits(x) + faber_magnus_bits(y) - 1 > cap)
    return false;
  *out = faber_magnus_mul(a, x, y);
  return !faber_magnus_exceeds(*out, cap);
}
static inline int faber_magnus_digit(unsigned char c) {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'z')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'Z')
    return c - 'A' + 10;
  return -1;
}
static inline faber_magnus faber_magnus_parse(faber_arena *a, const char *s,
                                              unsigned base, bool *ok) {
  size_t cap = 1, n = 0, i;
  bool neg = false;
  uint32_t *v;
  if (!s || base < 2 || base > 36) {
    *ok = false;
    return faber_magnus_from_u64(a, 0);
  }
  if (*s == '-' || *s == '+') {
    neg = *s == '-';
    s++;
  }
  if (!*s) {
    *ok = false;
    return faber_magnus_from_u64(a, 0);
  }
  v = faber_alloc(a, cap * sizeof(uint32_t));
  for (; *s; s++) {
    int d = faber_magnus_digit((unsigned char)*s);
    uint64_t carry;
    if (d < 0 || (unsigned)d >= base) {
      *ok = false;
      return faber_magnus_from_u64(a, 0);
    }
    carry = (unsigned)d;
    for (i = 0; i < n; i++) {
      uint64_t z = (uint64_t)v[i] * base + carry;
      v[i] = (uint32_t)z;
      carry = z >> 32;
    }
    if (carry) {
      if (n == cap) {
        size_t nc = cap * 2;
        uint32_t *q = faber_alloc(a, nc * sizeof(uint32_t));
        memcpy(q, v, n * sizeof(uint32_t));
        v = q;
        cap = nc;
      }
      v[n++] = (uint32_t)carry;
    }
  }
  {
    faber_magnus x = faber_magnus_make(a, neg, n);
    if (n)
      memcpy(x.limbs, v, n * sizeof(uint32_t));
    *ok = true;
    return faber_magnus_norm(x);
  }
}
static inline char *faber_magnus_text(faber_arena *a, faber_magnus x,
                                      unsigned base) {
  static const char digits[] = "0123456789abcdefghijklmnopqrstuvwxyz";
  size_t n = x.length, i;
  char *s;
  uint32_t *v;
  if (base < 2 || base > 36)
    faber_trap("invalid Magnus radix");
  if (!n) {
    s = faber_alloc(a, 2);
    strcpy(s, "0");
    return s;
  }
  v = faber_alloc(a, n * sizeof(uint32_t));
  memcpy(v, x.limbs, n * sizeof(uint32_t));
  s = faber_alloc(a, (size_t)(faber_magnus_bits(x) + 2));
  i = 0;
  while (n) {
    uint64_t rem = 0;
    size_t j = n;
    while (j) {
      uint64_t z = (rem << 32) | v[--j];
      v[j] = (uint32_t)(z / base);
      rem = z % base;
    }
    while (n && v[n - 1] == 0)
      n--;
    s[i++] = digits[rem];
  }
  if (x.negative)
    s[i++] = '-';
  s[i] = 0;
  {
    size_t j;
    for (j = 0; j < i / 2; j++) {
      char t = s[j];
      s[j] = s[i - 1 - j];
      s[i - 1 - j] = t;
    }
  }
  return s;
}
static inline char *faber_magnus_decimal(faber_arena *a, faber_magnus x) {
  return faber_magnus_text(a, x, 10);
}
static inline faber_text faber_magnus_text_value(faber_arena *a, faber_magnus x) {
  char *text = faber_magnus_decimal(a, x);
  size_t length = strlen(text);
  return faber_text_make(a, text, length, (int64_t)length);
}
static inline double faber_magnus_f64(faber_arena *a, faber_magnus x) {
  return strtod(faber_magnus_decimal(a, x), NULL);
}
static inline faber_i128 faber_magnus_store(faber_arena *a, faber_magnus x,
                                            faber_i128 low, faber_i128 high,
                                            const char *width, const char *at) {
  faber_i128 value;
  if (!faber_magnus_to_i128(x, &value) || value < low || value > high) {
    fprintf(stderr, "error: %s does not fit in `%s` (%s)\\n",
            faber_magnus_decimal(a, x), width, at);
    exit(EX_SOFTWARE);
  }
  return value;
}

typedef struct faber_magnus_bytes {
  size_t length;
  uint8_t *items;
} faber_magnus_bytes;

static inline faber_magnus_bytes faber_magnus_to_bytes(faber_arena *a,
                                                       faber_magnus x,
                                                       bool big_endian) {
  uint64_t bits = faber_magnus_bits(x);
  size_t magnitude_bytes = bits ? (size_t)(bits / 8 + (bits % 8 != 0)) : 1;
  bool extend = false;
  size_t length, i;
  uint8_t carry = 1;
  faber_magnus_bytes result;
  if (bits && bits % 8 == 0) {
    if (!x.negative) {
      extend = true;
    } else {
      bool power_two = true;
      for (i = 0; i + 1 < x.length; i++)
        power_two = power_two && x.limbs[i] == 0;
      power_two = power_two && x.limbs[x.length - 1] != 0 &&
                  (x.limbs[x.length - 1] & (x.limbs[x.length - 1] - 1)) == 0;
      extend = !power_two;
    }
  }
  if (magnitude_bytes > SIZE_MAX - (size_t)extend)
    faber_trap("out of memory");
  length = magnitude_bytes + (size_t)extend;
  result.items = faber_alloc(a, length);
  result.length = length;
  for (i = 0; i < length; i++) {
    uint32_t magnitude = i < magnitude_bytes && i / 4 < x.length
                             ? (x.limbs[i / 4] >> ((i % 4) * 8)) & UINT32_C(255)
                             : 0;
    uint8_t byte;
    if (x.negative) {
      byte = (uint8_t)(~magnitude + carry);
      carry = byte == 0;
    } else {
      byte = (uint8_t)magnitude;
    }
    result.items[big_endian ? length - i - 1 : i] = byte;
  }
  return result;
}

static inline faber_magnus faber_magnus_from_bytes(faber_arena *a,
                                                   const uint8_t *bytes,
                                                   size_t length,
                                                   bool big_endian) {
  size_t count, i;
  uint8_t carry = 1;
  bool negative;
  faber_magnus result;
  if (!length)
    return faber_magnus_from_u64(a, 0);
  negative = ((big_endian ? bytes[0] : bytes[length - 1]) & UINT8_C(128)) != 0;
  count = length / 4 + (length % 4 != 0);
  result = faber_magnus_make(a, negative, count);
  if (count)
    memset(result.limbs, 0, count * sizeof(uint32_t));
  for (i = 0; i < length; i++) {
    uint8_t byte = big_endian ? bytes[length - i - 1] : bytes[i];
    uint8_t magnitude;
    if (negative) {
      magnitude = (uint8_t)(~byte + carry);
      carry = magnitude == 0;
    } else {
      magnitude = byte;
    }
    result.limbs[i / 4] |= (uint32_t)magnitude << ((i % 4) * 8);
  }
  return faber_magnus_norm(result);
}

static inline faber_valor *faber_valor_magnus(faber_arena *a, faber_magnus x) {
  faber_valor *value = faber_valor_alloc(a, FABER_VALOR_MAGNUS);
  value->as.magnus = faber_alloc(a, sizeof *value->as.magnus);
  *value->as.magnus = x;
  value->magnus_text = faber_magnus_decimal(a, x);
  return value;
}

static inline bool faber_valor_inf(faber_arena *a, const faber_valor *value,
                                   faber_magnus *out) {
  if (!value)
    return false;
  if (value->tag == FABER_VALOR_NUMERUS) {
    *out = faber_magnus_from_i64(a, value->as.numerus);
    return true;
  }
  if (value->tag == FABER_VALOR_MAGNUS) {
    *out = *value->as.magnus;
    return true;
  }
  return false;
}
#endif
