#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int64_t faber_calls_c_compute(int64_t x, int64_t y, int64_t n);

static int64_t parse_i64(const char *s) {
    char *end = NULL;
    return (int64_t)strtoll(s, &end, 10);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: d2_driver <x> <y> <n>\n");
        return 2;
    }

    int64_t x = parse_i64(argv[1]);
    int64_t y = parse_i64(argv[2]);
    int64_t n = parse_i64(argv[3]);
    int64_t out = faber_calls_c_compute(x, y, n);
    printf("d2=%" PRId64 "\n", out);
    return 0;
}
