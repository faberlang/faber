#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int64_t faber_calls_rust_compute(int64_t a, int64_t b);
extern int64_t rust_calls_faber(int64_t a, int64_t b);

static int64_t parse_i64(const char *s) {
    char *end = NULL;
    return (int64_t)strtoll(s, &end, 10);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: rust_driver <a> <b>\n");
        return 2;
    }

    int64_t a = parse_i64(argv[1]);
    int64_t b = parse_i64(argv[2]);
    int64_t fr = faber_calls_rust_compute(a, b);
    int64_t rf = rust_calls_faber(a, b);
    printf("fr=%" PRId64 " rf=%" PRId64 "\n", fr, rf);
    return 0;
}
