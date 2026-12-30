/*
 * Runtime checks for faber.h, run by crates/radix-hir-c/scripta/diffcheck
 * under UndefinedBehaviorSanitizer and AddressSanitizer. Each check compares
 * with what the MIR runner prints for the same operation.
 */
#include "faber.h"
#include "faber_regex.h"

#include <assert.h>
#include <locale.h>

FABER_TENSOR(f32, float)
FABER_TENSOR_ARITH(f32, float)

/* Backed literals: text values fed into helpers that read the header. */
FABER_TEXT_LITERAL(faber_LTA, "a", 1, 1);
FABER_TEXT_LITERAL(faber_LBC, "bc", 2, 2);
FABER_TEXT_LITERAL(faber_LXE, "x=", 2, 2);
FABER_TEXT_LITERAL(faber_LBANG, "!", 1, 1);
FABER_TEXT_LITERAL(faber_LQE, "q\"\\\n\t\r\x1b" "e", 8, 8);

FABER_TEXT_LITERAL(faber_LUNICODE, " Héllo ", 8, 7);
FABER_TEXT_LITERAL(faber_LUNICODE_UPPER, " HÉLLO ", 8, 7);

typedef int *faber_test_genus_pointer;
FABER_LIST_FAMILY(test_genus_pointer, faber_test_genus_pointer, NULL)

static int failures;

static void check_text(const char *what, faber_text got, const char *want) {
    if (strcmp(got, want) != 0) {
        fprintf(stderr, "FAIL %s: got [%s], want [%s]\n", what, got, want);
        failures++;
    }
}

static void check_text_list(const char *what, const faber_list_text *got,
                            const char *const *want, size_t count) {
    size_t at;
    if (got->len != (int64_t)count) {
        fprintf(stderr, "FAIL %s length: got %" PRId64 ", want %zu\n", what, got->len, count);
        failures++;
        return;
    }
    for (at = 0; at < count; ++at) {
        char label[128];
        (void)snprintf(label, sizeof label, "%s[%zu]", what, at);
        check_text(label, got->items[at], want[at]);
    }
}

static void check_int(const char *what, faber_i128 got, faber_i128 want) {
    if (got != want) {
        char a[41];
        char b[41];
        fprintf(stderr, "FAIL %s: got %s, want %s\n", what, faber_i128_text(got, a),
                faber_i128_text(want, b));
        failures++;
    }
}

static faber_text regex_test_replacer(faber_arena *arena, void *environment,
                                      faber_match *match) {
    (void)environment;
    return faber_match_named(arena, match->regex, match, "val");
}

static faber_text regex_counting_replacer(faber_arena *arena, void *environment,
                                          faber_match *match) {
    int *count = environment;
    (void)match;
    ++*count;
    return faber_text_make(arena, "-", 1, 1);
}

static void decimal_norm_test(void) {
    const faber_i128 max = (faber_i128)(((faber_u128)1 << 127) - 1);
    const faber_i128 min = -max - 1;
    const faber_i128 values[] = {0, 1, -1, 10, -10, 100, -100,
        (faber_i128)1000000000000000000LL, -(faber_i128)1000000000000000000LL,
        min, max, max - max % 10};
    for (size_t i = 0; i < sizeof values / sizeof values[0]; ++i) {
        for (uint32_t scale = 0; scale <= 55; ++scale) {
            faber_dec expected = faber_dec_make(values[i], scale);
            while (expected.scale > 8 && expected.carrier % 10 == 0) {
                expected.carrier /= 10;
                --expected.scale;
            }
            faber_dec actual = faber_dec_norm(faber_dec_make(values[i], scale));
            assert(actual.carrier == expected.carrier && actual.scale == expected.scale);
        }
    }
    faber_dec zero = faber_dec_norm(faber_dec_make(0, UINT32_MAX));
    assert(zero.carrier == 0 && zero.scale == 8);
    assert(faber_dec_cmp(faber_dec_make(min, 8), faber_dec_make(max, 8)) == -1);
    faber_i128 power = 1, got;
    for (uint32_t i = 0; i <= 38; ++i) {
        assert(faber_dec_pow10_try(i, &got) && got == power);
        if (i != 38) power *= 10;
    }
    assert(!faber_dec_pow10_try(39, &got));
}

static void ranged_wrap_test(void) {
    /* A source at either end of the exact carrier reduces by an unsigned
     * sign-and-magnitude span: no signed step overflows (UBSan). Span 96. */
    const faber_i128 max = (faber_i128)(((faber_u128)1 << 127) - 1);
    const faber_i128 min = -max - 1;
    check_int("ranged wrap min", faber_ranged_wrapping(min, 5, 100), 64);
    check_int("ranged wrap max", faber_ranged_wrapping(max, -5, 90), 31);
    check_int("ranged wrap ends", faber_ranged_wrapping(-29, max - 27, max), max - 16);
    check_int("ranged wrap floor", faber_ranged_wrapping(5, 5, 100), 5);
    check_int("ranged wrap ceiling", faber_ranged_wrapping(100, 5, 100), 100);
    check_int("ranged wrap one span below", faber_ranged_wrapping(-91, 5, 100), 5);
    check_int("ranged wrap below floor", faber_ranged_wrapping(-92, 5, 100), 100);
    check_int("ranged wrap whole carrier", faber_ranged_wrapping(min, min, max), min);
    check_int("ranged wrap whole carrier max", faber_ranged_wrapping(max, min, max), max);
}

int main(int argc, char **argv) {
    decimal_norm_test();
    ranged_wrap_test();
    faber_arena arena = {0};
    char buffer[41];
    int overflow = 0;
    faber_list_i64 *ints;
    faber_list_text *texts;
    faber_list_bool *flags;
    faber_list_b8 *bits;
    int64_t index;
    (void)setlocale(LC_CTYPE, "C");

    if (argc == 2 && strcmp(argv[1], "--nul-char-text") == 0) {
        (void)faber_char_text(&arena, 0);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--invalid-regex-find") == 0) {
        faber_regex *invalid = faber_regex_literal(&arena, "(", "");
        (void)faber_regex_find(&arena, invalid, "a");
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--invalid-regex-split") == 0) {
        faber_regex *invalid = faber_regex_literal(&arena, "(", "");
        (void)faber_regex_split(&arena, invalid, "a");
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--decimal-align-overflow") == 0) {
        faber_i128 max = (faber_i128)(((faber_u128)1 << 127) - 1);
        (void)faber_dec_add(faber_dec_make(max, 0), faber_dec_make(1, 1));
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--decimal-power-overflow") == 0) {
        (void)faber_dec_add(faber_dec_make(1, 0), faber_dec_make(1, 39));
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--overflow-capacity") == 0) {
        (void)faber_list_i64_new(&arena, INT64_C(2305843009213693952));
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--trap-class") == 0) {
        char *end = NULL;
        long exit_class = strtol(argv[2], &end, 10);
        if (end == argv[2] || *end != '\0' || exit_class < 64 || exit_class > 77) {
            fprintf(stderr, "invalid trap class\n");
            return 2;
        }
        faber_trap_class("runtime class test", (int)exit_class);
    }
    if (argc != 1) {
        fprintf(stderr, "usage: faber_test [--nul-char-text | --invalid-regex-find | --invalid-regex-split | --overflow-capacity | --decimal-align-overflow | --decimal-power-overflow | --trap-class N]\n");
        return 2;
    }

    {
        int64_t left_shape[2] = {1, 3};
        int64_t right_shape[2] = {3, 33};
        const float left_values[3] = {16777216.0f, 1.0f, -16777216.0f};
        float right_values[99];
        size_t index;
        faber_tensor_f32 left;
        faber_tensor_f32 right;
        faber_tensor_f32 product;

        for (index = 0; index < 99; index++) {
            right_values[index] = 1.0f;
        }
        left = faber_tensor_f32_from(3, left_values, 2, left_shape);
        right = faber_tensor_f32_from(99, right_values, 2, right_shape);
        product = faber_tensor_f32_matmul(left, right, 0);

        for (index = 0; index < 33; index++) {
            if (product.storage->data[index] != 1.0f) {
                fprintf(stderr,
                        "FAIL f32 matmul rounds after the complete dot product: column %zu got %.9g, want 1.0\n",
                        index, (double)product.storage->data[index]);
                failures++;
                break;
            }
        }
        faber_tensor_f32_release(&product);
        faber_tensor_f32_release(&left);
        faber_tensor_f32_release(&right);
    }

    (void)faber_alloc(&arena, 1);
    if ((uintptr_t)faber_alloc(&arena, sizeof(faber_dec)) % _Alignof(faber_dec) != 0) {
        fprintf(stderr, "FAIL arena allocation alignment for faber_dec\n");
        failures++;
    }

    /* Floor division and remainder take the divisor's sign. */
    check_int("div -7/2", faber_div(-7, 2), -4);
    check_int("rem -7%2", faber_rem(-7, 2), 1);
    check_int("div 7/-2", faber_div(7, -2), -4);
    check_int("rem 7%-2", faber_rem(7, -2), -1);
    check_int("fdiv -7/2", faber_fdiv_i64(-7, 2), -4);
    check_int("fmod -7%-3", faber_fmod_i64(-7, -3), -1);
    check_int("fmod max%-2", faber_fmod_i64(INT64_MAX, -2), -1);
    check_int("fdiv min/2", faber_fdiv_i64(INT64_MIN, 2), INT64_MIN / 2);
    {
        int retry = 0;
        check_int("fmod_o -7%2", faber_fmod_o(-7, 2, &retry), 1);
        check_int("fmod_o 7%-2", faber_fmod_o(7, -2, &retry), -1);
        check_int("fmod_o -7%-2", faber_fmod_o(-7, -2, &retry), -1);
        check_int("fmod_o ordinary does not retry", retry, 0);
        (void)faber_fmod_o(INT64_MIN, -1, &retry);
        check_int("fmod_o signed edge retries", retry, 1);
        retry = 0;
        (void)faber_fmod_o(7, 0, &retry);
        check_int("fmod_o zero divisor retries", retry, 1);
    }

    /* The cap admits 2^64 - 1 and an intermediate beyond int64. */
    check_int("cap top", faber_add(INT64_MAX, (faber_i128)INT64_MAX + 1), (faber_i128)UINT64_MAX);
    check_text("i128 text", faber_i128_text(-((faber_i128)1 << 63), buffer), "-9223372036854775808");
    check_int("absolute signed minimum follows runner", faber_abs(INT64_MIN), INT64_MIN);
    {
        bool done = false;
        faber_i128 current = faber_range_advance((faber_i128)INT64_MIN + 1, INT64_MIN, 1,
                                                 false, true, &done);
        check_int("range reaches signed minimum", current, INT64_MIN);
        check_int("range endpoint remains active", done, false);
        current = faber_range_advance(current, INT64_MIN, 1, false, true, &done);
        check_int("range terminal update is held", current, INT64_MIN);
        check_int("range terminal update completes", done, true);
    }
    {
        bool done = false;
        int64_t current = faber_range_advance_i64(0, 3, 1, true, false, &done);
        check_int("native range ascends", current, 1);
        check_int("native range remains active", done, false);
        current = faber_range_advance_i64(INT64_MAX - 1, INT64_MAX, 1, true, true, &done);
        check_int("native range reaches signed maximum", current, INT64_MAX);
        check_int("native range maximum remains active", done, false);
        current = faber_range_advance_i64(current, INT64_MAX, 1, true, true, &done);
        check_int("native range maximum update is held", current, INT64_MAX);
        check_int("native range maximum completes", done, true);
        done = false;
        current = faber_range_advance_i64(INT64_MIN + 1, INT64_MIN, 1, false, true, &done);
        check_int("native range reaches signed minimum", current, INT64_MIN);
        check_int("native range minimum remains active", done, false);
        current = faber_range_advance_i64(current, INT64_MIN, 1, false, true, &done);
        check_int("native range minimum update is held", current, INT64_MIN);
        check_int("native range minimum completes", done, true);
        done = false;
        current = faber_range_advance_i64(INT64_MAX - 1, INT64_MAX, 2, true, true, &done);
        check_int("native range overflowing step is held", current, INT64_MAX - 1);
        check_int("native range overflowing step completes", done, true);
        done = false;
        current = faber_range_advance_i64(INT64_MAX - 1, INT64_MAX, 1, true, false, &done);
        check_int("native range exclusive endpoint is held", current, INT64_MAX - 1);
        check_int("native range exclusive endpoint completes", done, true);
    }

    /* The fast path flags overflow and keeps going without UB. */
    (void)faber_mul_o(INT64_MAX, 2, &overflow);
    check_int("mul_o flags", overflow, 1);

    /* Text. */
    check_text("concat", faber_concat(&arena, faber_LTA.s, faber_LBC.s), "abc");
    check_text("join", faber_join(&arena, 3, faber_LXE.s, faber_int_text(&arena, -12), faber_LBANG.s), "x=-12!");
    {
        char scratch[] = "[0.0, 0.0]";
        faber_text sealed = faber_text_from_cstr(&arena, scratch);
        check_text("from_cstr ascii", sealed, "[0.0, 0.0]");
        check_int("from_cstr ascii bytes", faber_text_hdr(sealed)->bytes, 10);
        check_int("from_cstr ascii cps", faber_text_hdr(sealed)->cps, 10);
        check_text("from_cstr join", faber_join(&arena, 2, sealed, faber_LBANG.s), "[0.0, 0.0]!");
        faber_text utf8 = faber_text_from_cstr(&arena, "é!");
        check_int("from_cstr utf8 bytes", faber_text_hdr(utf8)->bytes, 3);
        check_int("from_cstr utf8 cps", faber_text_hdr(utf8)->cps, 2);
    }
    check_text("quoted", faber_quoted(&arena, faber_LQE.s), "\"q\\\"\\\\\\n\\t\\r\\u{1b}e\"");
    check_text("text uppercase latin-1", faber_text_case(&arena, faber_LUNICODE.s, true), " HÉLLO ");
    check_text("text lowercase latin-1", faber_text_case(&arena, faber_LUNICODE_UPPER.s, false), " héllo ");

    /* Tagged valor nodes and strict conversions use the same arena as the program. */
    {
        faber_valor *nil = faber_valor_nihil(&arena);
        faber_valor *truth = faber_valor_bivalens(&arena, true);
        faber_valor *number = faber_valor_numerus(&arena, 42);
        faber_valor *floating = faber_valor_fractus(&arena, 1.0);
        faber_valor *text = faber_valor_textus(&arena, "salve");
        faber_valor *list = faber_valor_lista_new(&arena, 2);
        faber_valor *table = faber_valor_tabula_new(&arena, 3);
        int64_t extracted = 0;
        double widened = 0.0;
        faber_list_i64 *converted;
        faber_map_text_i64 *mapped;
        faber_valor_lista_set(list, 0, number);
        faber_valor_lista_set(list, 1, text);
        faber_valor_tabula_put(table, "z", number);
        faber_valor_tabula_put(table, faber_LTA.s, number);
        check_text("valor nihil display", faber_valor_show(&arena, nil, "verum", "falsum", "nihil"), "nihil");
        check_text("valor bool display", faber_valor_show(&arena, truth, "verum", "falsum", "nihil"), "verum");
        check_text("valor numerus display", faber_valor_show(&arena, number, "verum", "falsum", "nihil"), "42");
        check_text("valor fractus display", faber_valor_show(&arena, floating, "verum", "falsum", "nihil"), "1.0");
        check_text("valor textus display", faber_valor_show(&arena, text, "verum", "falsum", "nihil"), "salve");
        check_text("valor lista display", faber_valor_show(&arena, list, "verum", "falsum", "nihil"), "[42, salve]");
        check_text("valor tabula display", faber_valor_show(&arena, table, "verum", "falsum", "nihil"), "{\"a\": 42, \"z\": 42}");
        if (!faber_valor_numerus_i64(number, &extracted) || extracted != 42 ||
            faber_valor_numerus_i64(text, &extracted) ||
            !faber_valor_numerus_f64(number, &widened) || widened != 42.0) {
            fprintf(stderr, "FAIL valor strict scalar extraction\n");
            failures++;
        }
        converted = faber_valor_lista_numerus(&arena, list);
        if (converted != NULL) {
            fprintf(stderr, "FAIL valor strict list rejects text member\n");
            failures++;
        }
        faber_valor_lista_set(list, 1, faber_valor_numerus(&arena, 7));
        converted = faber_valor_lista_numerus(&arena, list);
        if (converted == NULL || converted->len != 2 || converted->items[1] != 7) {
            fprintf(stderr, "FAIL valor numeric list extraction\n");
            failures++;
        }
        mapped = faber_valor_tabula_numerus(&arena, table);
        if (mapped == NULL || mapped->values->len != 2 || mapped->values->items[0] != 42 ||
            mapped->values->items[1] != 42) {
            fprintf(stderr, "FAIL valor numeric table extraction\n");
            failures++;
        }
        faber_valor_tabula_put(table, "bad", text);
        if (faber_valor_tabula_numerus(&arena, table) != NULL) {
            fprintf(stderr, "FAIL valor strict table rejects text member\n");
            failures++;
        }
    }

    /* Regex carrier, dialect scanner and POSIX-backed replacement helpers. */
    {
        const char *error = NULL;
        unsigned options = 0;
        const char *translated;
        translated = faber_regex_scan(&arena, "a|ab", "", &options, &error);
        if (translated == NULL || error != NULL) {
            fprintf(stderr, "FAIL regex retains ordered alternatives for find: %s\n",
                    error == NULL ? "no translation" : error);
            failures++;
        }
        translated = faber_regex_scan(&arena, "(a)|(b)", "", &options, &error);
        if (translated == NULL || error != NULL) {
            fprintf(stderr, "FAIL regex admits disjoint ordered alternatives: %s\n",
                    error == NULL ? "no error" : error);
            failures++;
        }
        translated = faber_regex_scan(&arena, "(?i)a|A", "", &options, &error);
        if (translated == NULL || error != NULL) {
            fprintf(stderr, "FAIL regex retains case-insensitive ordered alternatives\n");
            failures++;
        }
        translated = faber_regex_scan(&arena, "^(?:\\d+)$", "", &options, &error);
        if (translated == NULL || strcmp(translated, "^([0-9]+)$") != 0 || error != NULL) {
            fprintf(stderr, "FAIL regex digit translation: got [%s] (%s)\n",
                    translated == NULL ? "<rejected>" : translated,
                    error == NULL ? "no error" : error);
            failures++;
        }
        translated = faber_regex_scan(&arena, "(?i)\\w+", "", &options, &error);
        if (translated == NULL || strcmp(translated, "[A-Za-z0-9_]+") != 0 ||
            (options & FABER_REGEX_CASE_INSENSITIVE) == 0) {
            fprintf(stderr, "FAIL regex inline flags: got [%s]\n",
                    translated == NULL ? "<rejected>" : translated);
            failures++;
        }
        translated = faber_regex_scan(&arena, "a.b", "", &options, &error);
        if (translated == NULL || strcmp(translated, "a[^\n]b") != 0) {
            fprintf(stderr, "FAIL regex dot translation: got [%s]\n",
                    translated == NULL ? "<rejected>" : translated);
            failures++;
        }
        translated = faber_regex_scan(&arena, "(?s:a.b).c", "", &options, &error);
        if (translated == NULL || strcmp(translated, "(a.b)[^\n]c") != 0 || options != 0) {
            fprintf(stderr, "FAIL regex scoped flag restoration: got [%s]\n",
                    translated == NULL ? "<rejected>" : translated);
            failures++;
        }
        translated = faber_regex_scan(&arena, "(?x)a # ignored\n .", "", &options, &error);
        if (translated == NULL || strcmp(translated, "a[^\n]") != 0 ||
            (options & FABER_REGEX_VERBOSE) == 0) {
            fprintf(stderr, "FAIL regex verbose flag: got [%s]\n",
                    translated == NULL ? "<rejected>" : translated);
            failures++;
        }
        translated = faber_regex_scan(&arena, "[[:alpha:]\\d]", "", &options, &error);
        if (translated == NULL || strcmp(translated, "[[:alpha:]0-9]") != 0) {
            fprintf(stderr, "FAIL regex class translation: got [%s]\n",
                    translated == NULL ? "<rejected>" : translated);
            failures++;
        }
        translated = faber_regex_scan(&arena, "(?=x)", "", &options, &error);
        if (translated != NULL || error == NULL || strcmp(error, "lookahead: lookahead is not supported") != 0) {
            fprintf(stderr, "FAIL regex lookahead rejection\n");
            failures++;
        }
        translated = faber_regex_scan(&arena, "(?<=x)", "", &options, &error);
        if (translated != NULL || error == NULL || strcmp(error, "lookbehind: lookbehind is not supported") != 0) {
            fprintf(stderr, "FAIL regex lookbehind rejection\n");
            failures++;
        }
        translated = faber_regex_scan(&arena, "(?:a)(?<name>b)(?P<other>c)", "", &options, &error);
        if (translated == NULL || strcmp(translated, "(a)(b)(c)") != 0 || error != NULL) {
            fprintf(stderr, "FAIL regex named-group translation: got [%s]\n",
                    translated == NULL ? "<rejected>" : translated);
            failures++;
        }
        {
            static const char *const backreferences[] = {
                "(a)\\1", "(?P<n>a)\\k<n>", "(?P<n>a)(?P=n)", "\\0", "\\012"
            };
            size_t i;
            for (i = 0; i < sizeof backreferences / sizeof backreferences[0]; ++i) {
                translated = faber_regex_scan(&arena, backreferences[i], "", &options, &error);
                if (translated != NULL || error == NULL || strncmp(error, "backreference: ", 15) != 0) {
                    fprintf(stderr, "FAIL regex backreference rejection [%s]: %s\n",
                            backreferences[i], error == NULL ? "no error" : error);
                    failures++;
                }
            }
        }
        {
            static const char *const unsupported_flags[] = {
                "(?g)a", "(?y)a", "(?U)a+", "(?u)a", "(?-u)a"
            };
            size_t i;
            for (i = 0; i < sizeof unsupported_flags / sizeof unsupported_flags[0]; ++i) {
                translated = faber_regex_scan(&arena, unsupported_flags[i], "", &options, &error);
                if (translated != NULL || error == NULL || strncmp(error, "unsupported_flag: ", 18) != 0) {
                    fprintf(stderr, "FAIL regex unsupported-flag rejection [%s]: %s\n",
                            unsupported_flags[i], error == NULL ? "no error" : error);
                    failures++;
                }
            }
        }
        translated = faber_regex_scan(&arena, "(?i)", "ii", &options, &error);
        if (translated != NULL || error == NULL || strcmp(error, "duplicate regex flag") != 0) {
            fprintf(stderr, "FAIL regex duplicate flag rejection\n");
            failures++;
        }
        translated = faber_regex_scan(&arena, "(x", "", &options, &error);
        if (translated != NULL || error == NULL || strcmp(error, "syntax: unclosed group") != 0) {
            fprintf(stderr, "FAIL regex unclosed group rejection\n");
            failures++;
        }
        {
            static const char *const malformed_repetitions[] = {
                "a{2,1}", "*a", "a**", "a{100000}"
            };
            size_t i;
            for (i = 0; i < sizeof malformed_repetitions / sizeof malformed_repetitions[0]; ++i) {
                translated = faber_regex_scan(
                    &arena, malformed_repetitions[i], "", &options, &error);
                if (translated != NULL || error == NULL || strncmp(error, "syntax:", 7) != 0) {
                    fprintf(stderr, "FAIL regex malformed repetition [%s]: %s\n",
                            malformed_repetitions[i], error == NULL ? "no error" : error);
                    failures++;
                }
            }
        }
        {
            faber_regex *literal = faber_regex_literal(&arena, "x+", "im");
            faber_regex *flagged = faber_regex_literal(&arena, "(?i)\\d+", "");
            faber_regex *malformed_literal = faber_regex_literal(&arena, "(", "");
            faber_regex *dynamic = faber_regex_from_text(&arena, "\\d+");
            faber_regex *invalid = faber_regex_from_text(&arena, "(");
            check_text("regex literal pattern", literal->pattern, "x+");
            check_text("regex literal flags", literal->flags, "im");
            check_text("regex literal translated", flagged->translated, "[0-9]+");
            check_text("regex dynamic translated", dynamic->translated, "[0-9]+");
            check_text("regex dynamic flags", dynamic->flags, "");
            check_int("regex dynamic match", faber_regex_matches(dynamic, "abc123"), 1);
            check_int("regex dynamic miss", faber_regex_matches(dynamic, "abc"), 0);
            check_int("regex flags carrier", literal->options,
                      FABER_REGEX_CASE_INSENSITIVE | FABER_REGEX_MULTILINE);
            if ((flagged->options & FABER_REGEX_CASE_INSENSITIVE) == 0 ||
                flagged->error != NULL || malformed_literal->error == NULL ||
                strcmp(malformed_literal->error, "syntax: unclosed group") != 0 ||
                strcmp(malformed_literal->pattern, "(") != 0 || malformed_literal->translated != NULL ||
                literal->error != NULL || dynamic->error != NULL || invalid->error == NULL ||
                strcmp(invalid->error, "syntax: unclosed group") != 0 || invalid->translated != NULL) {
                fprintf(stderr, "FAIL regex deferred scanner error\n");
                failures++;
            }
        }
    }

    /* POSIX-backed regex matching, finding, and splitting. */
    {
        static const char *const consentit_patterns[] = {
            "\\d+", "^Roma", "three\\.js", "mori.*deferred", "href=.*canonical",
            "\\s+", "\\{.*\"manual\""
        };
        static const char *const consentit_matches[] = {
            "abc123", "Romae", "import 'three.js'", "mori \"deferred pending\"",
            "href=\"/en/canonical/\"", "a  b", "{\"manual\": 1}"
        };
        static const char *const consentit_misses[] = {
            "abc", "in Roma", "threejs", "mori done", "href=\"/other/\"", "ab",
            "{\"auto\": 1}"
        };
        static const char *const edge_want[] = {"", "a", ""};
        static const char *const adjacent_want[] = {"a", "", "b"};
        static const char *const empty_pattern_want[] = {"", "a", "b", "c", ""};
        static const char *const star_want[] = {"", "b", "c", ""};
        static const char *const spaces_want[] = {"", "a", "b", ""};
        static const char *const capture_want[] = {"a", "b"};
        static const char *const astral_want[] = {"😀", "a"};
        faber_regex *digits = faber_regex_literal(&arena, "\\d+", "");
        faber_regex *comma = faber_regex_literal(&arena, ",", "");
        faber_regex *dot = faber_regex_literal(&arena, "^.$", "");
        faber_regex *empty = faber_regex_literal(&arena, "", "");
        faber_regex *star = faber_regex_literal(&arena, "a*", "");
        faber_regex *spaces = faber_regex_literal(&arena, "\\s+", "");
        faber_regex *capture = faber_regex_literal(&arena, "(,)", "");
        faber_regex *ordered = faber_regex_literal(&arena, "a|ab", "");
        faber_regex *capture_priority = faber_regex_literal(
            &arena, "(a|ab)(c|bcd)(d*)", "");
        faber_regex *greedy_before_alternative = faber_regex_literal(
            &arena, "(a*)(aa|a)", "");
        faber_regex *lazy_before_alternative = faber_regex_literal(
            &arena, "(a*?)(aa|a)", "");
        faber_text order = faber_text_make(&arena, "order 42 placed", 15, 15);
        faber_text edge = faber_text_make(&arena, ",a,", 3, 3);
        faber_text adjacent = faber_text_make(&arena, "a,,b", 4, 4);
        faber_text letters = faber_text_make(&arena, "abc", 3, 3);
        faber_text repeated = faber_text_make(&arena, "baaac", 5, 5);
        faber_text spaced = faber_text_make(&arena, " a b ", 5, 5);
        faber_text captured = faber_text_make(&arena, "a,b", 3, 3);
        faber_text astral = faber_text_make(&arena, "😀,a", 6, 3);
        faber_match *found = faber_regex_find(&arena, digits, order);
        faber_match *ordered_found = ordered->translated == NULL
                                         ? NULL
                                         : faber_regex_find(&arena, ordered, "ab");
        faber_match *priority_found = capture_priority->translated == NULL
                                          ? NULL
                                          : faber_regex_find(&arena, capture_priority, "abcd");
        faber_match *greedy_found = greedy_before_alternative->translated == NULL
                                        ? NULL
                                        : faber_regex_find(&arena, greedy_before_alternative, "aaa");
        faber_match *lazy_found = lazy_before_alternative->translated == NULL
                                      ? NULL
                                      : faber_regex_find(&arena, lazy_before_alternative, "aaa");
        for (size_t consentit_index = 0;
             consentit_index < sizeof consentit_patterns / sizeof consentit_patterns[0];
             ++consentit_index) {
            faber_regex *pattern = faber_regex_from_text(&arena, consentit_patterns[consentit_index]);
            if (pattern->error != NULL ||
                !faber_regex_matches(pattern, consentit_matches[consentit_index]) ||
                faber_regex_matches(pattern, consentit_misses[consentit_index])) {
                fprintf(stderr, "FAIL regex consentit matcher pattern [%s]\n",
                        consentit_patterns[consentit_index]);
                failures++;
            }
        }
        if (!faber_regex_matches(digits, order) || faber_regex_matches(digits, "nothing")) {
            fprintf(stderr, "FAIL regex matching\n");
            failures++;
        }
        if (faber_regex_matches(dot, "\n")) {
            fprintf(stderr, "FAIL regex dot matches line feed\n");
            failures++;
        }
        if (!faber_regex_matches(dot, "n")) {
            fprintf(stderr, "FAIL regex dot rejects letter n\n");
            failures++;
        }
        check_text("regex find text", faber_match_text(&arena, found), "42");
        if (ordered_found == NULL) {
            fprintf(stderr, "FAIL regex find leftmost-first alternative was rejected\n");
            failures++;
        } else {
            check_text("regex find leftmost-first text", faber_match_text(&arena, ordered_found), "a");
        }
        if (priority_found == NULL) {
            fprintf(stderr, "FAIL regex find capture-priority alternative was rejected\n");
            failures++;
        } else {
            check_text("regex find leftmost-first whole match",
                       faber_match_text(&arena, priority_found), "abcd");
            check_text("regex find leftmost-first first capture",
                       faber_match_group(&arena, priority_found, 1), "a");
            check_text("regex find leftmost-first second capture",
                       faber_match_group(&arena, priority_found, 2), "bcd");
            check_text("regex find leftmost-first greedy capture",
                       faber_match_group(&arena, priority_found, 3), "");
        }
        if (greedy_found == NULL) {
            fprintf(stderr, "FAIL regex find greedy prefix before alternative was rejected\n");
            failures++;
        } else {
            check_text("regex find greedy-prefix whole match",
                       faber_match_text(&arena, greedy_found), "aaa");
            check_text("regex find greedy-prefix capture",
                       faber_match_group(&arena, greedy_found, 1), "aa");
            check_text("regex find greedy-prefix alternative capture",
                       faber_match_group(&arena, greedy_found, 2), "a");
        }
        if (lazy_found == NULL) {
            fprintf(stderr, "FAIL regex find lazy prefix before alternative was rejected\n");
            failures++;
        } else {
            check_text("regex find lazy-prefix whole match",
                       faber_match_text(&arena, lazy_found), "aa");
            check_text("regex find lazy-prefix capture",
                       faber_match_group(&arena, lazy_found, 1), "");
            check_text("regex find lazy-prefix alternative capture",
                       faber_match_group(&arena, lazy_found, 2), "aa");
        }
        check_text_list("regex split edges", faber_regex_split(&arena, comma, edge),
                        edge_want, sizeof edge_want / sizeof edge_want[0]);
        check_text_list("regex split adjacent", faber_regex_split(&arena, comma, adjacent),
                        adjacent_want, sizeof adjacent_want / sizeof adjacent_want[0]);
        check_text_list("regex split empty pattern", faber_regex_split(&arena, empty, letters),
                        empty_pattern_want,
                        sizeof empty_pattern_want / sizeof empty_pattern_want[0]);
        check_text_list("regex split a-star", faber_regex_split(&arena, star, repeated),
                        star_want, sizeof star_want / sizeof star_want[0]);
        check_text_list("regex split whitespace", faber_regex_split(&arena, spaces, spaced),
                        spaces_want, sizeof spaces_want / sizeof spaces_want[0]);
        check_text_list("regex split capture", faber_regex_split(&arena, capture, captured),
                        capture_want, sizeof capture_want / sizeof capture_want[0]);
        check_text_list("regex split astral", faber_regex_split(&arena, comma, astral),
                        astral_want, sizeof astral_want / sizeof astral_want[0]);
    }

    /* Capture lookup must skip POSIX-only groups inserted by the scanner. */
    {
        faber_regex *synthetic = faber_regex_literal(&arena, "(?:a)(?P<x>b)", "");
        faber_regex *scoped = faber_regex_literal(&arena, "(?i:a)(?<x>b)", "");
        faber_regex *verbose_comment = faber_regex_literal(&arena, "(?x)#(?:ignored)\n(a)", "");
        faber_regex *scoped_verbose_comment = faber_regex_literal(
            &arena, "(?x:#(?:ignored)\n)(a)", "");
        faber_match *synthetic_match = faber_regex_find(
            &arena, synthetic, faber_text_make(&arena, "ab", 2, 2));
        faber_match *scoped_match = faber_regex_find(
            &arena, scoped, faber_text_make(&arena, "ab", 2, 2));
        faber_match *verbose_match = faber_regex_find(
            &arena, verbose_comment, faber_text_make(&arena, "a", 1, 1));
        faber_match *scoped_verbose_match = faber_regex_find(
            &arena, scoped_verbose_comment, faber_text_make(&arena, "a", 1, 1));
        check_text("regex group after noncapturing group",
                   faber_match_group(&arena, synthetic_match, 1), "b");
        check_text("regex named group after noncapturing group",
                   faber_match_named(&arena, synthetic, synthetic_match, "x"), "b");
        check_text("regex group after scoped flags",
                   faber_match_group(&arena, scoped_match, 1), "b");
        check_text("regex named group after scoped flags",
                   faber_match_named(&arena, scoped, scoped_match, "x"), "b");
        if (verbose_match == NULL || verbose_match->group_count != 2) {
            fprintf(stderr, "FAIL regex verbose comment contains no POSIX captures\n");
            failures++;
        } else {
            faber_text verbose_capture = faber_match_group(&arena, verbose_match, 1);
            if (verbose_capture == NULL) {
                fprintf(stderr, "FAIL regex group after verbose-mode comment: got no capture\n");
                failures++;
            } else {
                check_text("regex group after verbose-mode comment", verbose_capture, "a");
            }
        }
        if (scoped_verbose_match == NULL || scoped_verbose_match->group_count != 2) {
            fprintf(stderr, "FAIL regex scoped verbose comment capture slots\n");
            failures++;
        } else {
            faber_text scoped_capture = faber_match_group(&arena, scoped_verbose_match, 1);
            if (scoped_capture == NULL) {
                fprintf(stderr, "FAIL regex group after scoped verbose-mode comment: got no capture\n");
                failures++;
            } else {
                check_text("regex group after scoped verbose-mode comment", scoped_capture, "a");
            }
        }
    }

    /* POSIX-backed regex replacement, literal output, captures, and empty matches. */
    {
        faber_regex *literal = faber_regex_literal(&arena, "[a-z]+", "");
        faber_regex *empty = faber_regex_literal(&arena, "", "");
        faber_regex *named = faber_regex_literal(
            &arena, "(?P<key>[a-z]+)=(?P<val>[0-9]+)", "");
        faber_regex *disjoint_alternatives = faber_regex_literal(&arena, "(a)|(b)", "");
        faber_regex *stars = faber_regex_literal(&arena, "a*", "");
        int callback_count = 0;
        faber_text replaced = faber_regex_replace(&arena, literal, "ab cd", "$1");
        faber_text disjoint = faber_regex_replace(&arena, disjoint_alternatives, "ab", "x");
        faber_text empties = faber_regex_replace(&arena, empty, "ab", "-");
        faber_text terminal = faber_regex_replace(&arena, stars, "aa", "-");
        faber_text closure = faber_regex_replace_each(
            &arena, named, "x=1 yy=22",
            (faber_fn){(void (*)(void))regex_test_replacer, NULL});
        faber_text terminal_closure = faber_regex_replace_each(
            &arena, stars, "aa",
            (faber_fn){(void (*)(void))regex_counting_replacer, &callback_count});
        check_text("regex literal replacement", replaced, "$1 $1");
        check_text("regex disjoint alternatives remain supported", disjoint, "xx");
        check_text("regex empty replacement", empties, "-a-b-");
        check_text("regex terminal empty replacement suppression", terminal, "-");
        check_text("regex callback terminal empty replacement suppression", terminal_closure, "-");
        check_int("regex callback terminal empty invocation suppression", callback_count, 1);
        check_text("regex callback and named captures", closure, "1 22");
    }

    /* Persistent find_all matches retain captures and Unicode code-point spans;
     * split applies the same non-overlapping empty-match advancement rule. */
    {
        faber_regex *stars = faber_regex_literal(&arena, "a*", "");
        faber_regex *named = faber_regex_literal(
            &arena, "(?P<key>[a-z]+)=([0-9]+)?", "");
        faber_regex *empty = faber_regex_literal(&arena, "", "");
        faber_regex *dot = faber_regex_literal(&arena, ".", "");
        faber_text accented = faber_text_make(&arena, "\303\251", 2, 1);
        regmatch_t partial_utf8[] = {{0, 1}};
        faber_list_match *matches = faber_regex_find_all(&arena, stars, "baaac");
        faber_list_match *named_matches = faber_regex_find_all(&arena, named, "a=1 b= c=3");
        faber_list_match *empty_matches = faber_regex_find_all(&arena, empty, "ab");
        faber_list_match *unicode_matches = faber_regex_find_all(&arena, dot, accented);
        faber_list_text *pieces = faber_regex_split(&arena, stars, "baaac");
        faber_list_text *empty_pieces = faber_regex_split(&arena, empty, "ab");
        check_int("regex find_all empty-match count", matches->len, 3);
        check_int("regex find_all first empty start", faber_match_start(matches->items[0]), 0);
        check_int("regex find_all nonempty start", faber_match_start(matches->items[1]), 1);
        check_int("regex find_all nonempty end", faber_match_end(matches->items[1]), 4);
        check_text("regex find_all text", faber_match_text(&arena, matches->items[1]), "aaa");
        check_int("regex find_all last empty start", faber_match_start(matches->items[2]), 5);
        check_text("regex find_all named capture",
                   faber_match_named(&arena, named, named_matches->items[0], "key"), "a");
        check_text("regex find_all numeric capture",
                   faber_match_group(&arena, named_matches->items[0], 2), "1");
        check_int("regex find_all empty pattern count", empty_matches->len, 3);
        check_int("regex find_all rejects partial UTF-8 spans",
                  faber_regex_utf8_groups(accented, 2, 1, partial_utf8), 0);
        check_int("regex find_all Unicode scalar count", unicode_matches->len, 1);
        if (unicode_matches->len == 1) {
            check_text("regex find_all Unicode scalar text",
                       faber_match_text(&arena, unicode_matches->items[0]), "\303\251");
            check_int("regex find_all Unicode scalar start",
                      faber_match_start(unicode_matches->items[0]), 0);
            check_int("regex find_all Unicode scalar end",
                      faber_match_end(unicode_matches->items[0]), 1);
        }
        check_int("regex split empty-match count", pieces->len, 4);
        check_text("regex split leading empty", pieces->items[0], "");
        check_text("regex split interior", pieces->items[1], "b");
        check_text("regex split trailing empty", pieces->items[3], "");
        check_int("regex split empty pattern count", empty_pieces->len, 4);
        check_text("regex split first character", empty_pieces->items[1], "a");

        /* Regression coverage for #4051: lazy empty-match, anchors, group repeat, Unicode names, syntax prefix. */
        {
            faber_regex *lazy_star = faber_regex_literal(&arena, "a*?", "");
            faber_list_match *lazy_matches = faber_regex_find_all(&arena, lazy_star, "baaac");
            faber_list_text *lazy_pieces = faber_regex_split(&arena, lazy_star, "baaac");
            faber_text lazy_replaced = faber_regex_replace(&arena, lazy_star, "baaac", "-");
            faber_regex *multi_A = faber_regex_literal(&arena, "(?m)\\Ab", "");
            faber_regex *rep_grp = faber_regex_literal(&arena, "((a)|b)*", "");
            faber_match *rep_match = faber_regex_find(&arena, rep_grp, "ab");
            faber_regex *star_grp = faber_regex_literal(&arena, "(a*)*", "");
            faber_match *star_match = faber_regex_find(&arena, star_grp, "b");
            faber_regex *uni_name = faber_regex_literal(&arena, "(?P<\303\251>a)", "");
            faber_match *uni_match = faber_regex_find(&arena, uni_name, "a");
            faber_regex *bad_class = faber_regex_from_text(&arena, "\\d[");
            faber_regex *scoped_p = faber_regex_literal(&arena, "(?P<x>(?i)a)b", "");
            faber_regex *scoped_angle = faber_regex_literal(&arena, "(?<x>(?i)a)b", "");
            check_int("regex lazy empty-match find_all count", lazy_matches->len, 6);
            check_int("regex lazy empty-match split count", lazy_pieces->len, 7);
            check_text("regex lazy empty-match replace", lazy_replaced, "-b-a-a-a-c-");
            check_int("regex multiline \\A does not match after newline",
                      faber_regex_matches(multi_A, "a\nb"), 0);
            check_text("regex repeated group keeps last participating iteration",
                       faber_match_group(&arena, rep_match, 2), "a");
            check_text("regex star-of-star empty group participates",
                       faber_match_group(&arena, star_match, 1), "");
            check_text("regex unicode named group",
                       faber_match_named(&arena, uni_name, uni_match, "\303\251"), "a");
            check_int("regex P-named group scopes inline flags (match Ab)",
                      faber_regex_matches(scoped_p, "Ab"), 1);
            check_int("regex P-named group scopes inline flags (reject aB)",
                      faber_regex_matches(scoped_p, "aB"), 0);
            check_int("regex angle-named group scopes inline flags (match Ab)",
                      faber_regex_matches(scoped_angle, "Ab"), 1);
            check_int("regex angle-named group scopes inline flags (reject aB)",
                      faber_regex_matches(scoped_angle, "aB"), 0);
            {
                faber_regex *ic_lit = faber_regex_literal(&arena, "(?i)\303\251", "");
                faber_regex *ic_cls = faber_regex_literal(&arena, "(?i)[\303\251]", "");
                faber_regex *ic_rng = faber_regex_literal(&arena, "(?i)[\303\200-\303\277]", "");
                faber_regex *ic_neg = faber_regex_literal(&arena, "(?i)[^\303\251]", "");
                faber_regex *ic_sigma = faber_regex_literal(&arena, "(?i)\317\203", "");
                faber_regex *ic_long_s = faber_regex_literal(&arena, "(?i)[a-z]", "");
                faber_regex *ic_sharp_s = faber_regex_literal(&arena, "(?i)\303\237", "");
                check_int("regex icase unicode literal matches uppercase",
                          faber_regex_matches(ic_lit, "\303\211"), 1);
                check_int("regex icase unicode class matches uppercase",
                          faber_regex_matches(ic_cls, "\303\211"), 1);
                check_int("regex icase unicode range matches uppercase",
                          faber_regex_matches(ic_rng, "\303\211"), 1);
                check_int("regex icase negated unicode class excludes uppercase",
                          faber_regex_matches(ic_neg, "\303\211"), 0);
                check_int("regex icase sigma matches final sigma",
                          faber_regex_matches(ic_sigma, "\317\202"), 1);
                check_int("regex icase ascii range matches long s",
                          faber_regex_matches(ic_long_s, "\305\277"), 1);
                check_int("regex icase sharp-s does not full-fold to SS",
                          faber_regex_matches(ic_sharp_s, "SS"), 0);
                {
                    faber_regex *ic_word = faber_regex_literal(&arena, "(?i)\\w", "");
                    faber_regex *ic_nonword = faber_regex_literal(&arena, "(?i)\\W", "");
                    faber_regex *re2_space = faber_regex_literal(&arena, "\\s", "");
                    faber_regex *re2_nonspace = faber_regex_literal(&arena, "\\S", "");
                    faber_regex *re2_space_cls = faber_regex_literal(&arena, "[\\s]", "");
                    check_int("regex icase \\w matches Kelvin sign",
                              faber_regex_matches(ic_word, "\342\204\252"), 1);
                    check_int("regex icase \\w matches long s",
                              faber_regex_matches(ic_word, "\305\277"), 1);
                    check_int("regex icase \\W rejects Kelvin sign",
                              faber_regex_matches(ic_nonword, "\342\204\252"), 0);
                    check_int("regex \\s rejects vertical tab",
                              faber_regex_matches(re2_space, "\v"), 0);
                    check_int("regex \\S matches vertical tab",
                              faber_regex_matches(re2_nonspace, "\v"), 1);
                    check_int("regex [\\s] rejects vertical tab",
                              faber_regex_matches(re2_space_cls, "\v"), 0);
                    {
                        faber_regex *vx_plain = faber_regex_literal(&arena, "(?x)[a b]", "");
                        faber_regex *vx_esc = faber_regex_literal(&arena, "(?x)[a\\ b]", "");
                        faber_regex *vx_cmt = faber_regex_literal(
                            &arena, "(?x)[a # comment\n b]", "");
                        faber_regex *vx_rng = faber_regex_literal(&arena, "(?x)[a - c]", "");
                        faber_regex *vx_trail = faber_regex_literal(&arena, "(?x)[a - ]", "");
                        check_int("regex verbose class matches a",
                                  faber_regex_matches(vx_plain, "a"), 1);
                        check_int("regex verbose class matches b",
                                  faber_regex_matches(vx_plain, "b"), 1);
                        check_int("regex verbose class excludes space",
                                  faber_regex_matches(vx_plain, " "), 0);
                        check_int("regex verbose class escaped space matches",
                                  faber_regex_matches(vx_esc, " "), 1);
                        check_int("regex verbose class comment skips to b",
                                  faber_regex_matches(vx_cmt, "b"), 1);
                        check_int("regex verbose class comment excludes #",
                                  faber_regex_matches(vx_cmt, "#"), 0);
                        check_int("regex verbose class comment excludes space",
                                  faber_regex_matches(vx_cmt, " "), 0);
                        check_int("regex verbose class range matches b",
                                  faber_regex_matches(vx_rng, "b"), 1);
                        check_int("regex verbose class range excludes space",
                                  faber_regex_matches(vx_rng, " "), 0);
                        check_int("regex verbose class range excludes hyphen",
                                  faber_regex_matches(vx_rng, "-"), 0);
                        check_int("regex verbose class trailing dash matches a",
                                  faber_regex_matches(vx_trail, "a"), 1);
                        check_int("regex verbose class trailing dash matches -",
                                  faber_regex_matches(vx_trail, "-"), 1);
                        check_int("regex verbose class trailing dash excludes space",
                                  faber_regex_matches(vx_trail, " "), 0);
                    }
                }
            }
            if (bad_class->error == NULL || strncmp(bad_class->error, "syntax:", 7) != 0) {
                fprintf(stderr, "FAIL regex unclosed class syntax prefix: %s\n",
                        bad_class->error == NULL ? "no error" : bad_class->error);
                failures++;
            }
        }
    }

    /* Lists of genus store pointers and keep the pointed-to objects aliased. */
    {
        int first = 1;
        int second = 2;
        faber_list_test_genus_pointer *pointers = faber_list_test_genus_pointer_of(
            &arena, 2, (faber_test_genus_pointer[]){&first, &second});
        check_int("genus pointer list initial length", pointers->len, 2);
        *faber_list_test_genus_pointer_at(pointers, 0) = 41;
        check_int("genus pointer list alias", first, 41);
        faber_list_test_genus_pointer_set(pointers, 1, &first);
        if (faber_list_test_genus_pointer_at(pointers, 1) != &first) {
            fprintf(stderr, "FAIL genus pointer list indexed replacement\n");
            failures++;
        }
        faber_list_test_genus_pointer_push(&arena, pointers, &second);
        check_int("genus pointer list append length", pointers->len, 3);
        if (faber_list_test_genus_pointer_at(pointers, 2) != &second) {
            fprintf(stderr, "FAIL genus pointer list appended identity\n");
            failures++;
        }
    }

    /* Optional list cells store presence and payload as one value. */
    {
        faber_list_opt_i64 *options = faber_list_opt_i64_of(
            &arena, 2, (faber_opt_i64[]){{0}, {1, INT64_C(3)}});
        faber_opt_i64 read;
        check_int("optional list length", options->len, 2);
        read = faber_list_opt_i64_at(options, 0);
        if (read.has || read.value != 0) {
            fprintf(stderr, "FAIL optional list absent element\n");
            failures++;
        }
        read = faber_list_opt_i64_at(options, 1);
        if (!read.has || read.value != 3) {
            fprintf(stderr, "FAIL optional list present element\n");
            failures++;
        }
        faber_list_opt_i64_push(&arena, options, (faber_opt_i64){0});
        check_int("optional list push length", options->len, 3);
        faber_list_opt_i64_set(options, 0, (faber_opt_i64){1, INT64_C(7)});
        read = faber_list_opt_i64_at(options, 0);
        if (!read.has || read.value != 7) {
            fprintf(stderr, "FAIL optional list replacement\n");
            failures++;
        }
    }

    /* Lists grow past their first chunk and show as the runner does. */
    ints = faber_list_i64_new(&arena, 0);
    for (index = 0; index < 100000; index++) {
        faber_list_i64_push(&arena, ints, index);
    }
    check_int("list len", ints->len, 100000);
    check_int("list at", faber_list_i64_at(ints, 99999), 99999);
    faber_list_i64_set(ints, 0, -5);
    ints->len = 3;
    check_text("list show", faber_list_i64_show(&arena, ints), "[-5, 1, 2]");
    texts = faber_list_text_of(&arena, 2, (faber_text[]){"a", "b\"c"});
    check_text("text show", faber_list_text_show(&arena, texts), "[\"a\", \"b\\\"c\"]");
    flags = faber_list_bool_of(&arena, 2, (bool[]){true, false});
    check_text("bool show", faber_list_bool_show(&arena, flags, "true", "false"), "[true, false]");
    check_text("empty show", faber_list_i64_show(&arena, faber_list_i64_new(&arena, 0)), "[]");
    {
        faber_list_i64 *fixed = faber_list_i64_new_fixed(&arena, 4);
        int64_t removed;
        check_int("fixed zero slot 0", fixed->items[0], 0);
        check_int("fixed zero slot 3", fixed->items[3], 0);
        faber_list_i64_push(&arena, fixed, 10);
        faber_list_i64_push(&arena, fixed, 20);
        faber_list_i64_push(&arena, fixed, 30);
        check_int("fixed remove first", faber_list_i64_remove_first(fixed, &removed), 1);
        check_int("fixed removed first value", removed, 10);
        check_int("fixed first after remove", fixed->items[0], 20);
        check_int("fixed vacated after remove first", fixed->items[2], 0);
        check_int("fixed remove last", faber_list_i64_remove_last(fixed, &removed), 1);
        check_int("fixed removed last value", removed, 30);
        check_int("fixed vacated after remove last", fixed->items[1], 0);
        faber_list_i64_clear(fixed);
        check_int("fixed clear length", fixed->len, 0);
        check_int("fixed clear first slot", fixed->items[0], 0);
        check_int("fixed clear last slot", fixed->items[3], 0);

        texts = faber_list_text_new_fixed(&arena, 2);
        check_int("fixed text empty typed zero", strcmp(texts->items[0], ""), 0);
    }
    /* A bounded literal reserves its declared capacity: the spare cells hold
       typed zero and a later push fills up to the capacity the type names. */
    {
        faber_list_i64 *literal = faber_list_i64_of_fixed_capacity(
            &arena, 2, (int64_t[]){INT64_C(1), INT64_C(2)}, 4);
        check_int("bounded literal length", literal->len, 2);
        check_int("bounded literal capacity", literal->cap, 4);
        check_int("bounded literal zero spare slot", literal->items[3], 0);
        check_int("bounded literal typed zero text",
                  strcmp(faber_list_text_of_fixed_capacity(&arena, 1, (faber_text[]){"a"}, 3)
                             ->items[2],
                         ""),
                  0);
        faber_list_i64_push(&arena, literal, 30);
        faber_list_i64_push(&arena, literal, 40);
        check_text("bounded literal after pushes", faber_list_i64_show(&arena, literal),
                   "[1, 2, 30, 40]");
    }
    bits = faber_list_b8_new(&arena, 0);
    faber_list_b8_push(&arena, bits, 0x00);
    faber_list_b8_push(&arena, bits, 0x0f);
    faber_list_b8_push(&arena, bits, 0xa5);
    faber_list_b8_push(&arena, bits, 0xff);
    check_text("raw bits list show", faber_list_b8_show(&arena, bits),
               "[0x00, 0x0f, 0xa5, 0xff]");

    /* Floats print as the runner prints them. */
    {
        char text[FABER_F64_TEXT];
        double zero = 0.0;
        check_text("f64 0.1+0.2", faber_f64_text(0.1 + 0.2, text), "0.30000000000000004");
        check_text("f64 1/3", faber_f64_text(1.0 / 3.0, text), "0.3333333333333333");
        check_text("f64 1e-7", faber_f64_text(1e-7, text), "0.0000001");
        check_text("f64 -2.5", faber_f64_text(-2.5, text), "-2.5");
        check_text("f64 1.0", faber_f64_text(1.0, text), "1.0");
        check_text("f64 -0.0", faber_f64_text(-0.0, text), "-0.0");
        check_text("f64 big", faber_f64_text(123456789012345680000.0, text), "123456789012345683968.0");
        check_text("f64 1e22", faber_f64_text(1e22, text), "10000000000000000000000.0");
        check_text("f64 inf", faber_f64_text(1.0 / zero, text), "inf");
        check_text("f64 -inf", faber_f64_text(-1.0 / zero, text), "-inf");
        check_text("f64 nan", faber_f64_text(zero / zero, text), "NaN");
        {
            /* The smallest subnormal: "0.", 323 zeros, "5" (checked against
             * `faber run`). */
            char want[330] = "0.";
            memset(want + 2, '0', 323);
            want[325] = '5';
            want[326] = '\0';
            check_text("f64 tiny", faber_f64_text(5e-324, text), want);
        }
        {
            faber_list_f64 *empty = faber_list_f64_new(&arena, 0);
            faber_list_f64 *ordinary =
                faber_list_f64_of(&arena, 2, (double[]){1.5, 2.5});
            faber_list_f64 *cancellation =
                faber_list_f64_of(&arena, 3, (double[]){1.0e16, 1.0, -1.0e16});
            faber_list_f64 *tie =
                faber_list_f64_of(&arena, 2, (double[]){1.0, 0x1p-53});
            faber_list_f64 *above_tie =
                faber_list_f64_of(&arena, 3, (double[]){1.0, 0x1p-53, 0x1p-107});
            faber_list_f64 *subnormal =
                faber_list_f64_of(&arena, 1, (double[]){0x0.0000000000001p-1022});
            faber_list_f32 *singles =
                faber_list_f32_of(&arena, 2, (float[]){1.5F, 2.5F});
            check_text("empty f64 list sum", faber_f64_text(faber_list_f64_sum(empty), text),
                       "0.0");
            check_text("f64 list sum", faber_f64_text(faber_list_f64_sum(ordinary), text),
                       "4.0");
            check_text("exact f64 list cancellation",
                       faber_f64_text(faber_list_f64_sum(cancellation), text), "1.0");
            check_text("f64 list halfway rounds even",
                       faber_f64_text(faber_list_f64_sum(tie), text), "1.0");
            check_text("f64 list above halfway rounds up",
                       faber_f64_text(faber_list_f64_sum(above_tie), text),
                       "1.0000000000000002");
            check_int("f64 list least subnormal",
                      faber_list_f64_sum(subnormal) == 5e-324, 1);
            check_text("f32 list sum", faber_f64_text(faber_list_f32_sum(singles), text),
                       "4.0");
        }
    }
    check_int("fmod -7.5%2", (faber_i128)(faber_fmod_f64(-7.5, 2.0) * 10), 5);
    check_int("fmod 7.5%-2", (faber_i128)(faber_fmod_f64(7.5, -2.0) * 10), -5);
    check_int("nearest 2.5", faber_nearest_i64(2.5), 2);
    check_int("nearest 3.5", faber_nearest_i64(3.5), 4);
    check_int("nearest -2.5", faber_nearest_i64(-2.5), -2);
    check_int("saturate big", faber_nearest_i64(1e300), INT64_MAX);
    check_int("int < float exact", faber_int_lt_float(9007199254740993, 9007199254740992.0), 0);
    check_int("int > float exact", faber_int_gt_float(9007199254740993, 9007199254740992.0), 1);

    /* The set index: growth past the first capacity, duplicate adds, delete
     * compaction with a rebuild, and a re-add after the delete. */
    {
        faber_list_i64 *set = faber_list_i64_new(&arena, 0);
        int64_t sum = 0;
        for (index = 0; index < 100; index++) {
            check_int("set add new", faber_set_i64_add(&arena, set, index * 37 % 100), 1);
        }
        check_int("set add duplicate", faber_set_i64_add(&arena, set, 7), 0);
        check_int("set len", set->len, 100);
        for (index = 0; index < 100; index++) {
            check_int("set has member", faber_set_i64_has(set, index), 1);
        }
        check_int("set has absent", faber_set_i64_has(set, 100), 0);
        check_int("set delete member", faber_set_i64_delete(set, 41), 1);
        check_int("set delete absent", faber_set_i64_delete(set, 41), 0);
        check_int("set len after delete", set->len, 99);
        check_int("set has deleted", faber_set_i64_has(set, 41), 0);
        for (index = 0; index < 100; index++) {
            sum += faber_set_i64_has(set, index);
        }
        check_int("set has all but one", sum, 99);
        check_int("set order keeps first", set->items[0], 0);
        check_int("set order keeps second", set->items[1], 37);
        check_int("set order compacts", set->items[93], 78);
        check_int("set re-add after delete", faber_set_i64_add(&arena, set, 41), 1);
        check_int("set len after re-add", set->len, 100);
        check_int("set re-add is last", set->items[99], 41);
    }

    /* Signed zero shares a bucket (== says they are equal); NaN is never
     * found (== says they are not), so it accumulates and cannot be
     * deleted. */
    {
        faber_list_f64 *set = faber_list_f64_new(&arena, 0);
        double zero = 0.0;
        double negative_zero = -0.0;
        double nan = zero / zero;
        check_int("f64 set add zero", faber_set_f64_add(&arena, set, zero), 1);
        check_int("f64 set add minus zero", faber_set_f64_add(&arena, set, negative_zero), 0);
        check_int("f64 set len one zero", set->len, 1);
        check_int("f64 set has minus zero", faber_set_f64_has(set, negative_zero), 1);
        check_int("f64 set add nan", faber_set_f64_add(&arena, set, nan), 1);
        check_int("f64 set add nan again", faber_set_f64_add(&arena, set, nan), 1);
        check_int("f64 set len with nans", set->len, 3);
        check_int("f64 set has nan", faber_set_f64_has(set, nan), 0);
        check_int("f64 set delete nan", faber_set_f64_delete(set, nan), 0);
        check_int("f64 set len keeps nans", set->len, 3);
    }

    /* The map index: growth past the first capacity, an overwrite in place,
     * delete compaction with a rebuild, and a re-add appended at the end. */
    {
        faber_map_i64_i64 *map = faber_map_i64_i64_new(&arena);
        int64_t value = 0;
        int64_t sum = 0;
        for (index = 0; index < 100; index++) {
            faber_map_i64_i64_put(&arena, map, index * 37 % 100, index);
        }
        faber_map_i64_i64_put(&arena, map, 7, 7777);
        check_int("map len", map->keys->len, 100);
        check_int("map get overwritten", faber_map_i64_i64_get(map, 7, &value), 1);
        check_int("map overwritten value", value, 7777);
        for (index = 0; index < 100; index++) {
            sum += faber_map_i64_i64_has(map, index);
        }
        check_int("map has all", sum, 100);
        check_int("map get absent", faber_map_i64_i64_get(map, 100, &value), 0);
        check_int("map delete member", faber_map_i64_i64_delete(map, 41), 1);
        check_int("map delete absent", faber_map_i64_i64_delete(map, 41), 0);
        check_int("map has deleted", faber_map_i64_i64_has(map, 41), 0);
        check_int("map order keeps first", map->keys->items[0], 0);
        check_int("map order compacts", map->keys->items[93], 78);
        faber_map_i64_i64_put(&arena, map, 41, 4141);
        check_int("map re-add is last", map->keys->items[99], 41);
        check_int("map re-add value", faber_map_i64_i64_get(map, 41, &value), 1);
        check_int("map re-add value read", value, 4141);
    }

    /* Text keys hash their bytes and stay strcmp-equal. */
    {
        faber_map_text_i64 *map = faber_map_text_i64_new(&arena);
        int64_t value = 0;
        faber_map_text_i64_put(&arena, map, "alpha", 1);
        faber_map_text_i64_put(&arena, map, "beta", 2);
        faber_map_text_i64_put(&arena, map, "gamma", 3);
        check_int("text map len", map->keys->len, 3);
        check_int("text map get", faber_map_text_i64_get(map, "beta", &value), 1);
        check_int("text map value", value, 2);
        check_int("text map has", faber_map_text_i64_has(map, "gamma"), 1);
        check_int("text map has absent", faber_map_text_i64_has(map, "delta"), 0);
        check_int("text map delete", faber_map_text_i64_delete(map, "alpha"), 1);
        check_int("text map len after delete", map->keys->len, 2);
        check_int("text map has deleted", faber_map_text_i64_has(map, "alpha"), 0);
    }

    /* The fault wire contract: a registered pair names its stable code, an
     * unknown pair is unregistered, and a fault carries kind + path. */
    check_text("fault code not found", faber_fault_code("IoFault", "NotFound"), "ERR001");
    check_text("fault code cancelled", faber_fault_code("IoFault", "Cancelled"), "ERR015");
    check_int("fault code unknown variant", faber_fault_code("IoFault", "NoSuch") == NULL, 1);
    check_int("fault code unknown family", faber_fault_code("NoSuchFault", "NotFound") == NULL, 1);
    {
        faber_fault fault = faber_fault_of(faber_fault_code("IoFault", "NotFound"), "a.txt");
        check_text("fault kind", fault.kind, "ERR001");
        check_text("fault path", fault.path, "a.txt");
    }

    /* An interleaved delete/has stress over a size that forces index growth:
     * after every delete, a survivor must stay findable and the deleted key
     * must not be (a stale slot would answer wrong). */
    {
        faber_list_i64 *set = faber_list_i64_new(&arena, 0);
        faber_map_i64_i64 *map = faber_map_i64_i64_new(&arena);
        int64_t value = 0;
        for (index = 0; index < 200; index++) {
            faber_set_i64_add(&arena, set, index);
            faber_map_i64_i64_put(&arena, map, index, index * 3);
        }
        check_int("stress len", set->len, 200);
        for (index = 0; index < 199; index++) {
            check_int("stress delete", faber_set_i64_delete(set, index), 1);
            check_int("stress delete again", faber_set_i64_delete(set, index), 0);
            check_int("stress has deleted", faber_set_i64_has(set, index), 0);
            check_int("stress has survivor", faber_set_i64_has(set, 199), 1);
            check_int("stress map delete", faber_map_i64_i64_delete(map, index), 1);
            check_int("stress map has deleted", faber_map_i64_i64_has(map, index), 0);
            check_int("stress map has survivor", faber_map_i64_i64_has(map, 199), 1);
        }
        check_int("stress final len", set->len, 1);
        check_int("stress map final len", map->keys->len, 1);
        check_int("stress map get survivor", faber_map_i64_i64_get(map, 199, &value), 1);
        check_int("stress map survivor value", value, 199 * 3);
    }

    /* The typed integer sort keeps numeric order across extremes and duplicates,
     * returns an independent sorted copy, and sorts the same storage in place. */
    {
        const int64_t unordered[] = {3, -1, 3, INT64_MIN, 0, INT64_MAX, -1};
        const int64_t expected[] = {INT64_MIN, -1, -1, 0, 3, 3, INT64_MAX};
        faber_list_i64 *list = faber_list_i64_of(&arena, 7, unordered);
        faber_list_i64 *sorted = faber_list_i64_sorted(&arena, list);
        int64_t *storage = list->items;
        check_int("i64 sorted copy is independent", sorted != list, 1);
        for (index = 0; index < 7; index++) {
            check_int("i64 sorted copy value", sorted->items[index], expected[index]);
            check_int("i64 sorted source value", list->items[index], unordered[index]);
        }
        faber_list_i64_sort(list);
        check_int("i64 sort keeps storage", list->items == storage, 1);
        for (index = 0; index < 7; index++) {
            check_int("i64 in-place value", list->items[index], expected[index]);
        }
    }

    /* Past the insertion-sort cutoff, compare partitioned input, reversed input,
     * and already sorted input against the original qsort comparator. */
    {
        int64_t unordered[257];
        faber_list_i64 *control;
        faber_list_i64 *list;
        for (index = 0; index < 257; index++) {
            unordered[index] = (index * 73 % 41) - 20;
        }
        control = faber_list_i64_of(&arena, 257, unordered);
        list = faber_list_i64_of(&arena, 257, unordered);
        qsort(control->items, 257, sizeof *control->items, faber_list_i64_compare);
        faber_list_i64_sort(list);
        check_int("i64 partition sort matches qsort",
                  memcmp(list->items, control->items, sizeof unordered), 0);
        faber_list_i64_reverse(list);
        faber_list_i64_sort(list);
        check_int("i64 reversed sort matches qsort",
                  memcmp(list->items, control->items, sizeof unordered), 0);
        faber_list_i64_sort(list);
        check_int("i64 sorted input matches qsort",
                  memcmp(list->items, control->items, sizeof unordered), 0);
    }

    /* Exercise empty and singleton lists, equal keys, and all radix bytes. */
    {
        faber_list_i64 *empty = faber_list_i64_new(&arena, 0);
        const int64_t one[] = {INT64_MIN};
        faber_list_i64 *single = faber_list_i64_of(&arena, 1, one);
        int64_t equal[257];
        int64_t random_values[8193];
        int64_t expected[8193];
        uint64_t state = UINT64_C(0x123456789abcdef0);
        faber_list_i64_sort(empty);
        faber_list_i64_sort(single);
        check_int("i64 empty sort", empty->len, 0);
        check_int("i64 singleton sort", single->items[0], INT64_MIN);
        for (index = 0; index < 257; index++) equal[index] = -7;
        faber_list_i64_sort_items(equal, 257);
        for (index = 0; index < 257; index++) check_int("i64 equal sort", equal[index], -7);
        for (index = 0; index < 8193; index++) {
            state = state * UINT64_C(6364136223846793005) + 1;
            memcpy(&random_values[index], &state, sizeof state);
        }
        random_values[0] = INT64_MIN;
        random_values[1] = INT64_MAX;
        random_values[2] = INT64_MIN;
        memcpy(expected, random_values, sizeof expected);
        qsort(expected, 8193, sizeof *expected, faber_list_i64_compare);
        faber_list_i64_sort_items(random_values, 8193);
        check_int("i64 random sort matches qsort", memcmp(random_values, expected, sizeof expected), 0);
    }

    /* The list-sort proof bench sorts four million LCG values, so cover that
     * scale here: the emitted program's order and checksum come from this path. */
    {
        const int64_t huge_count = INT64_C(4000000);
        int64_t *huge = malloc((size_t)huge_count * sizeof *huge);
        int64_t *oracle = malloc((size_t)huge_count * sizeof *oracle);
        uint64_t state = UINT64_C(0x2545f4914f6cdd1d);
        if (huge == NULL || oracle == NULL) {
            fprintf(stderr, "FAIL i64 huge sort allocation\n");
            failures++;
        } else {
            for (index = 0; index < huge_count; index++) {
                state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
                memcpy(&huge[index], &state, sizeof state);
            }
            memcpy(oracle, huge, (size_t)huge_count * sizeof *oracle);
            qsort(oracle, (size_t)huge_count, sizeof *oracle, faber_list_i64_compare);
            faber_list_i64_sort_items(huge, huge_count);
            check_int("i64 huge sort matches qsort",
                      memcmp(huge, oracle, (size_t)huge_count * sizeof *oracle), 0);
        }
        free(huge);
        free(oracle);
    }

    /* `push_all` reserves once and copies in bulk; a spread of a list into
     * itself duplicates the elements instead of walking forever. */
    {
        int64_t items[300];
        faber_list_i64 *source;
        faber_list_i64 *target;
        int64_t sum = 0;
        for (index = 0; index < 300; index++) {
            items[index] = index;
        }
        source = faber_list_i64_of(&arena, 300, items);
        target = faber_list_i64_new(&arena, 0);
        faber_list_i64_push_all(&arena, target, source);
        check_int("push_all len", target->len, 300);
        for (index = 0; index < 300; index++) {
            sum += target->items[index] == index;
        }
        check_int("push_all contents", sum, 300);
        faber_list_i64_push_all(&arena, target, target);
        check_int("push_all self len", target->len, 600);
        check_int("push_all self first", target->items[0], 0);
        check_int("push_all self last", target->items[599], 299);
        faber_list_i64_push_all(&arena, target, faber_list_i64_new(&arena, 0));
        check_int("push_all empty len", target->len, 600);
    }

    /* Dynamic instant conversion is recoverable and rejects invalid text without trapping. */
    {
        int64_t nanos = 0;
        faber_valor *valid = faber_valor_textus(
            &arena, faber_text_make(&arena, "1979-05-27T07:32:00Z", 20, 20));
        faber_valor *invalid = faber_valor_textus(
            &arena, faber_text_make(&arena, "not-a-datetime", 14, 14));
        check_int("valor instant parse succeeds",
                  faber_instans_try_from_valor(valid, 0, &nanos), true);
        check_int("valor instant epoch seconds", nanos, INT64_C(296638320000000000));
        check_int("valor instant parse failure is recoverable",
                  faber_instans_try_from_valor(invalid, 0, &nanos), false);
    }

    if (failures != 0) {
        fprintf(stderr, "faber_test: %d failed\n", failures);
        return 1;
    }
    printf("faber_test: ok\n");
    return 0;
}
