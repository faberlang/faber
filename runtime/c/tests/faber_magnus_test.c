#include "faber.h"
#include "faber_magnus.h"

int main(void) {
    faber_arena arena = {0};
    bool ok;
    faber_magnus a = faber_magnus_parse(&arena, "123456789012345678901234567890", 10, &ok);
    faber_magnus b = faber_magnus_parse(&arena, "-98765432109876543210", 10, &ok);
    faber_magnus sum = faber_magnus_add(&arena, a, b);
    faber_magnus product = faber_magnus_mul(&arena, a, b);
    faber_magnus expected = faber_magnus_parse(&arena, "123456788913580246791358024680", 10, &ok);
    faber_magnus bounded;
    int failures = 0;
    if (!ok || faber_magnus_cmp(sum, expected) != 0) failures++;
    if (strcmp(faber_magnus_decimal(&arena, sum), "123456788913580246791358024680") != 0) failures++;
    if (strcmp(faber_magnus_decimal(&arena, product), "-12193263113702179522496570642237463801111263526900") != 0) failures++;
    if (faber_magnus_cmp(faber_magnus_sub(&arena, sum, sum), faber_magnus_from_i64(&arena, 0)) != 0) failures++;
    if (faber_magnus_add_within(&arena, a, b, 96, &bounded)) failures++;
    if (!faber_magnus_mul_within(&arena, faber_magnus_from_i64(&arena, -7), faber_magnus_from_i64(&arena, 9), 6, &bounded)) failures++;
    if (faber_magnus_cmp(bounded, faber_magnus_from_i64(&arena, -63)) != 0) failures++;
    if (failures) fprintf(stderr, "Magnus C test: %d failure(s)\n", failures);
    return failures != 0;
}
