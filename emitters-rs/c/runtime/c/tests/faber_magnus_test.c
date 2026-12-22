#include "faber.h"
#include "faber_magnus.h"

#include <stdlib.h>

static char *field(char **cursor) {
    char *start = *cursor;
    char *end = strchr(start, '|');
    if (end != NULL) {
        *end = '\0';
        *cursor = end + 1;
    } else {
        *cursor = start + strlen(start);
    }
    return start;
}

int main(void) {
    char line[65536];
    size_t cases = 0;
    size_t counts[5] = {0, 0, 0, 0, 0};
    int failures = 0;
    while (fgets(line, sizeof line, stdin) != NULL) {
        size_t length = strlen(line);
        char *cursor = line;
        char *op = field(&cursor);
        char *a_text = field(&cursor);
        char *b_text = field(&cursor);
        char *cap_text = field(&cursor);
        char *expected = field(&cursor);
        bool ok_a = false, ok_b = false;
        faber_arena arena = {0};
        faber_magnus a = faber_magnus_parse(&arena, a_text, 10, &ok_a);
        faber_magnus b = faber_magnus_parse(&arena, b_text, 10, &ok_b);
        faber_magnus result = faber_magnus_from_u64(&arena, 0);
        char actual[4096];
        if (length && line[length - 1] == '\n') line[length - 1] = '\0';
        if (!ok_a || !ok_b) {
            fprintf(stderr, "invalid generated operands at case %zu\n", cases);
            return 1;
        }
        if (strcmp(op, "cmp") == 0) {
            counts[0]++;
            snprintf(actual, sizeof actual, "%d", (faber_magnus_cmp(a, b) > 0) - (faber_magnus_cmp(a, b) < 0));
        } else if (strcmp(op, "add") == 0) {
            counts[1]++;
            result = faber_magnus_add(&arena, a, b);
            snprintf(actual, sizeof actual, "%s", faber_magnus_decimal(&arena, result));
        } else if (strcmp(op, "sub") == 0) {
            counts[2]++;
            result = faber_magnus_sub(&arena, a, b);
            snprintf(actual, sizeof actual, "%s", faber_magnus_decimal(&arena, result));
        } else if (strcmp(op, "mul") == 0) {
            counts[3]++;
            result = faber_magnus_mul(&arena, a, b);
            snprintf(actual, sizeof actual, "%s", faber_magnus_decimal(&arena, result));
        } else if (strcmp(op, "mulwithin") == 0) {
            counts[4]++;
            uint64_t cap = strtoull(cap_text, NULL, 10);
            if (faber_magnus_mul_within(&arena, a, b, cap, &result)) {
                snprintf(actual, sizeof actual, "%s", faber_magnus_decimal(&arena, result));
            } else {
                snprintf(actual, sizeof actual, "ERR:CeilingExceeded");
            }
        } else {
            fprintf(stderr, "unknown operation %s at case %zu\n", op, cases);
            return 1;
        }
        if (strcmp(actual, expected) != 0) {
            fprintf(stderr, "case %zu %s(%s,%s; cap %s): got %s expected %s\n", cases, op, a_text, b_text, cap_text, actual, expected);
            failures++;
            break;
        }
        cases++;
    }
    if (failures) return 1;
    fprintf(stderr, "Magnus differential: %zu cases passed; cmp=%zu add=%zu sub=%zu mul=%zu mulwithin=%zu\\n", cases, counts[0], counts[1], counts[2], counts[3], counts[4]);
    return 0;
}
