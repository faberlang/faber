#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int64_t faber_mix_add(int64_t a, int64_t b);
extern int64_t faber_wrap_add(int64_t a, int64_t b);
extern int64_t faber_wrap_arith(int64_t a, int64_t b);
extern int64_t faber_wrap_shift(int64_t val, int64_t shift);
extern int64_t faber_sdiv_floor(int64_t a, int64_t b);

static int64_t parse_i64(const char *s) {
    char *end = NULL;
    return (int64_t)strtoll(s, &end, 10);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: c_calls_faber <mode> <a> <b> [shift]\n");
        return 2;
    }

    const char *mode = argv[1];
    int64_t a = parse_i64(argv[2]);
    int64_t b = parse_i64(argv[3]);

    if (mode[0] == 'd' && mode[1] == '\0') {
        int64_t q = faber_sdiv_floor(a, b);
        printf("sdiv=%" PRId64 "\n", q);
        return 0;
    }

    int64_t shift = (argc >= 5) ? parse_i64(argv[4]) : 0;
    int64_t mix = faber_mix_add(a, b);
    int64_t wadd = faber_wrap_add(a, b);
    int64_t warith = faber_wrap_arith(a, b);
    int64_t wshift = faber_wrap_shift(a, shift);
    int64_t q = faber_sdiv_floor(a, (b == 0) ? 1 : b);
    /* Under strict C -O3 with nsw pollution, (a + b) < a for b > 0 could fold
     * to false. Faber omits nsw/nuw so wrapping must survive inlining into C. */
    int wrapped_lt_a = (wadd < a) ? 1 : 0;

    printf("mix=%" PRId64 " wadd=%" PRId64 " warith=%" PRId64 " wshift=%" PRId64 " sdiv=%" PRId64 " lt=%d\n",
           mix, wadd, warith, wshift, q, wrapped_lt_a);
    return 0;
}
